#include "producer.h"
#include "stream_reader.h"
#include "frame_writer.h"
#include "shm_manager.h"
#include "shm_layout.h"
#include "logger.h"

#include <chrono>
#include <algorithm>
#include <sstream>

namespace producer {

// ============================================================================
// Reconnection constants
// ============================================================================
static constexpr int    RECONNECT_BASE_DELAY_MS  = 1000;    // 1 second
static constexpr int    RECONNECT_MAX_DELAY_MS   = 60000;   // 60 seconds
static constexpr int    RECONNECT_BACKOFF_FACTOR = 2;       // exponential

// ============================================================================
// Monitoring intervals
// ============================================================================
static constexpr auto HEARTBEAT_INTERVAL   = std::chrono::seconds(2);
static constexpr auto STATS_LOG_INTERVAL   = std::chrono::seconds(60);
static constexpr auto STATUS_UPDATE_INTERVAL = std::chrono::seconds(5);

// ============================================================================
// Constructor
// ============================================================================
ProducerManager::ProducerManager(const ProducerConfig& config)
    : config_(config)
{
    LOG_INFO("ProducerManager created | shm='{}' | total_cameras={} | assigned_cameras={}",
             config_.shm_name, config_.total_cameras, config_.cameras.size());

    // Initialize status tracking for each camera
    for (const auto& cam : config_.cameras) {
        camera_statuses_[cam.camera_id] = CameraThreadStatus{};
        camera_statuses_[cam.camera_id].camera_id = cam.camera_id;
    }
}

// ============================================================================
// Destructor — ensure clean shutdown
// ============================================================================
ProducerManager::~ProducerManager() {
    stop();
}

// ============================================================================
// start() — attach to shared memory and launch all camera threads
// ============================================================================
void ProducerManager::start() {
    if (running_.load(std::memory_order_acquire)) {
        LOG_WARN("ProducerManager::start() called but already running");
        return;
    }

    // ------------------------------------------------------------------
    // Attach to shared memory (created by orchestrator or a setup step)
    // ------------------------------------------------------------------
    shm_manager_ = std::make_unique<ShmManager>(config_.shm_name, config_.total_cameras);

    if (!shm_manager_->attach()) {
        // If attach fails, try to create (for standalone testing / first process)
        LOG_WARN("Shared memory '{}' does not exist, attempting to create...", config_.shm_name);
        if (!shm_manager_->create()) {
            throw std::runtime_error("Failed to create or attach to shared memory '" +
                                     config_.shm_name + "'");
        }
        LOG_INFO("Shared memory '{}' created successfully", config_.shm_name);
    } else {
        LOG_INFO("Attached to existing shared memory '{}'", config_.shm_name);
    }

    size_t shm_size = shm::calculateTotalSize(config_.total_cameras);
    LOG_INFO("Shared memory size: {:.2f} MB", static_cast<double>(shm_size) / (1024.0 * 1024.0));

    // ------------------------------------------------------------------
    // Launch camera threads
    // ------------------------------------------------------------------
    running_.store(true, std::memory_order_release);
    stop_requested_.store(false, std::memory_order_release);

    camera_threads_.reserve(config_.cameras.size());

    for (const auto& cam : config_.cameras) {
        camera_threads_.emplace_back(&ProducerManager::cameraThreadFunc, this, cam);

        LOG_INFO("[Camera {}] Thread launched | url='{}' | target_fps={:.1f}",
                 cam.camera_id, cam.rtsp_url, cam.target_fps);
    }

    LOG_INFO("All {} camera threads launched successfully", camera_threads_.size());
}

// ============================================================================
// stop() — signal all threads and wait for them to finish
// ============================================================================
void ProducerManager::stop() {
    if (!running_.load(std::memory_order_acquire)) {
        return;
    }

    LOG_INFO("ProducerManager stopping {} camera threads...", camera_threads_.size());

    // Signal all threads to stop
    stop_requested_.store(true, std::memory_order_release);

    // Wait for all threads to finish
    int joined = 0;
    for (auto& t : camera_threads_) {
        if (t.joinable()) {
            t.join();
            joined++;
        }
    }
    camera_threads_.clear();

    LOG_INFO("All {} camera threads joined", joined);

    // Detach shared memory
    if (shm_manager_) {
        shm_manager_->detach();
        shm_manager_.reset();
    }

    running_.store(false, std::memory_order_release);
    LOG_INFO("ProducerManager stopped cleanly");
}

// ============================================================================
// interruptibleSleep — sleep for duration but wake early on stop signal
// Returns true if full duration elapsed, false if interrupted
// ============================================================================
bool ProducerManager::interruptibleSleep(std::chrono::milliseconds duration) {
    constexpr auto CHECK_INTERVAL = std::chrono::milliseconds(100);

    auto remaining = duration;
    while (remaining > std::chrono::milliseconds(0)) {
        if (stop_requested_.load(std::memory_order_acquire)) {
            return false;  // interrupted
        }

        auto sleep_time = std::min(remaining, CHECK_INTERVAL);
        std::this_thread::sleep_for(sleep_time);
        remaining -= sleep_time;
    }
    return true;  // full duration elapsed
}

// ============================================================================
// cameraThreadFunc — main lifecycle loop for a single camera
//
// Loop structure:
//   while (not stop requested):
//     1. Create StreamReader for this camera
//     2. Try to open RTSP connection
//        - On failure: set ERROR status, exponential backoff, retry
//        - On success: reset backoff, set ACTIVE status
//     3. Enter frame read loop:
//        - readFrame → writeFrame → heartbeat → stats
//        - On read failure: break to reconnection
//     4. Close stream, go back to step 1
// ============================================================================
void ProducerManager::cameraThreadFunc(const CameraConfig& cam_config) {
    const uint32_t cam_id = cam_config.camera_id;

    LOG_INFO("[Camera {}] Thread started | url='{}'", cam_id, cam_config.rtsp_url);

    // ------------------------------------------------------------------
    // Create FrameWriter for this camera's shared memory slot
    // ------------------------------------------------------------------
    FrameWriter writer(shm_manager_->getBase(), cam_id, config_.total_cameras);
    writer.setStatus(shm::STATUS_INACTIVE);
    writer.updateHeartbeat();

    // Frame buffer (reused across reconnections)
    std::vector<uint8_t> frame_buffer(shm::FRAME_SIZE);

    // Reconnection state
    uint32_t reconnect_count = 0;
    int      reconnect_delay_ms = RECONNECT_BASE_DELAY_MS;

    // Timing for periodic operations
    auto last_heartbeat   = std::chrono::steady_clock::now();
    auto last_stats_log   = std::chrono::steady_clock::now();
    auto last_status_update = std::chrono::steady_clock::now();

    // ------------------------------------------------------------------
    // Outer loop: reconnection lifecycle
    // ------------------------------------------------------------------
    while (!stop_requested_.load(std::memory_order_acquire)) {

        // ---- Create fresh StreamReader ----
        StreamReader reader(
            cam_id,
            cam_config.rtsp_url,
            cam_config.target_fps,
            shm::FRAME_WIDTH,
            shm::FRAME_HEIGHT
        );

        // ---- Attempt connection ----
        LOG_INFO("[Camera {}] Connecting... (attempt #{}, backoff={}ms)",
                 cam_id, reconnect_count + 1, reconnect_delay_ms);

        writer.setStatus(shm::STATUS_INACTIVE);
        writer.updateHeartbeat();

        if (!reader.open()) {
            // Connection failed
            LOG_ERROR("[Camera {}] Connection failed", cam_id);
            writer.setStatus(shm::STATUS_ERROR);

            // Update status tracking
            {
                std::lock_guard<std::mutex> lock(status_mutex_);
                camera_statuses_[cam_id].is_connected = false;
                camera_statuses_[cam_id].reconnect_count = reconnect_count;
            }

            // Exponential backoff
            reconnect_count++;
            LOG_INFO("[Camera {}] Retrying in {} ms...", cam_id, reconnect_delay_ms);

            if (!interruptibleSleep(std::chrono::milliseconds(reconnect_delay_ms))) {
                break;  // stop requested during sleep
            }

            // Increase delay for next attempt (capped)
            reconnect_delay_ms = std::min(
                reconnect_delay_ms * RECONNECT_BACKOFF_FACTOR,
                RECONNECT_MAX_DELAY_MS
            );

            // Keep heartbeat alive during reconnection attempts
            writer.updateHeartbeat();
            continue;
        }

        // ---- Connected successfully ----
        reconnect_delay_ms = RECONNECT_BASE_DELAY_MS;  // reset backoff
        writer.setStatus(shm::STATUS_ACTIVE);
        writer.updateHeartbeat();

        LOG_INFO("[Camera {}] Connected | {}x{} @ {:.1f}fps | codec output → {}x{} @ {:.1f}fps",
                 cam_id,
                 reader.getSourceWidth(), reader.getSourceHeight(), reader.getSourceFps(),
                 shm::FRAME_WIDTH, shm::FRAME_HEIGHT, cam_config.target_fps);

        {
            std::lock_guard<std::mutex> lock(status_mutex_);
            camera_statuses_[cam_id].is_connected = true;
            camera_statuses_[cam_id].reconnect_count = reconnect_count;
        }

        // ---- Reset timing for this session ----
        last_heartbeat = std::chrono::steady_clock::now();
        last_stats_log = std::chrono::steady_clock::now();

        // ==============================================================
        // Inner loop: frame reading
        // ==============================================================
        uint64_t session_frames = 0;
        auto session_start = std::chrono::steady_clock::now();

        while (!stop_requested_.load(std::memory_order_acquire)) {
            uint64_t capture_ts = 0;

            // ---- Read next frame (blocks until a processable frame is decoded) ----
            if (!reader.readFrame(frame_buffer.data(), capture_ts)) {
                // Stream disconnected or errored
                LOG_WARN("[Camera {}] Stream disconnected after {} frames in this session",
                         cam_id, session_frames);
                writer.setStatus(shm::STATUS_ERROR);

                {
                    std::lock_guard<std::mutex> lock(status_mutex_);
                    camera_statuses_[cam_id].is_connected = false;
                }

                break;  // break to outer loop → reconnect
            }

            // ---- Write frame to shared memory ----
            writer.writeFrame(frame_buffer.data(), shm::FRAME_SIZE, capture_ts);
            session_frames++;

            // ---- Update status tracking ----
            {
                std::lock_guard<std::mutex> lock(status_mutex_);
                camera_statuses_[cam_id].frames_written++;
                auto now_us = std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                camera_statuses_[cam_id].last_frame_age_ms =
                    static_cast<int64_t>(now_us - capture_ts) / 1000;
            }

            // ---- Periodic heartbeat ----
            auto now = std::chrono::steady_clock::now();
            if (now - last_heartbeat >= HEARTBEAT_INTERVAL) {
                writer.updateHeartbeat();
                last_heartbeat = now;
            }

            // ---- Periodic stats logging ----
            if (now - last_stats_log >= STATS_LOG_INTERVAL) {
                auto stats = reader.getStats();
                auto elapsed = std::chrono::duration<double>(now - session_start).count();
                double effective_fps = (elapsed > 0) ?
                    static_cast<double>(session_frames) / elapsed : 0.0;

                LOG_INFO("[Camera {}] Stats | session_frames={} | effective_fps={:.1f} | "
                         "packets={} | decoded={} | processed={} | skipped={} | "
                         "errors={} | avg_scale={:.2f}ms | seq={}",
                         cam_id, session_frames, effective_fps,
                         stats.packets_read, stats.frames_decoded,
                         stats.frames_processed, stats.frames_skipped,
                         stats.decode_errors, stats.avg_scale_time_ms,
                         writer.getWriteSequence());

                last_stats_log = now;
            }
        }

        // ---- Clean up this session ----
        reader.close();
        reconnect_count++;

        // Small delay before reconnection attempt (avoid spin-loop on rapid disconnects)
        if (!stop_requested_.load(std::memory_order_acquire)) {
            LOG_INFO("[Camera {}] Will reconnect in {} ms", cam_id, RECONNECT_BASE_DELAY_MS);
            interruptibleSleep(std::chrono::milliseconds(RECONNECT_BASE_DELAY_MS));
        }
    }

    // ------------------------------------------------------------------
    // Thread exiting
    // ------------------------------------------------------------------
    writer.setStatus(shm::STATUS_INACTIVE);
    writer.updateHeartbeat();

    auto final_stats = [&]() {
        std::lock_guard<std::mutex> lock(status_mutex_);
        return camera_statuses_[cam_id];
    }();

    LOG_INFO("[Camera {}] Thread exiting | total_frames_written={} | total_reconnects={}",
             cam_id, final_stats.frames_written, reconnect_count);
}

// ============================================================================
// getCameraStatuses — snapshot of all camera thread statuses
// ============================================================================
std::vector<CameraThreadStatus> ProducerManager::getCameraStatuses() const {
    std::lock_guard<std::mutex> lock(status_mutex_);

    std::vector<CameraThreadStatus> result;
    result.reserve(camera_statuses_.size());
    for (const auto& [id, status] : camera_statuses_) {
        result.push_back(status);
    }
    return result;
}

} // namespace producer