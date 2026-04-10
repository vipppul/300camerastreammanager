#include "camera_worker.h"
#include "stream_reader.h"
#include "shm_manager.h"
#include "shm_layout.h"
#include "logger.h"
#include <cmath>
#include <chrono>
#include <cstring>
#include <algorithm>

using steady_clock = std::chrono::steady_clock;

// ─── Constructor / Destructor ────────────────────────────────────

CameraWorkerManager::CameraWorkerManager(const ProducerConfig& config)
    : config_(config)
{
    LOG_INFO("CameraWorkerManager created | shm='%s' | slots=%u | assigned=%zu",
             config_.shm_name.c_str(), config_.num_camera_slots,
             config_.cameras.size());

    for (const auto& cam : config_.cameras) {
        camera_info_[cam.camera_id] = CameraThreadInfo{};
        camera_info_[cam.camera_id].camera_id = cam.camera_id;
    }
}

CameraWorkerManager::~CameraWorkerManager() {
    stop();
}

// ─── start() ─────────────────────────────────────────────────────

bool CameraWorkerManager::start() {
    if (running_.load(std::memory_order_acquire)) {
        LOG_WARN("CameraWorkerManager already running");
        return true;
    }

    // ── Open shared memory ──
    shm_ = std::make_unique<ShmManager>(config_.shm_name, config_.num_camera_slots);

    if (!shm_->open(config_.create_shm)) {
        LOG_ERROR("Failed to open shared memory '%s'", config_.shm_name.c_str());
        shm_.reset();
        return false;
    }

    size_t shm_size = shm_->getTotalSize();
    LOG_INFO("Shared memory ready: %.2f MB (%u slots)%s",
             shm_size / (1024.0 * 1024.0),
             config_.num_camera_slots,
             shm_->wasCreatedByUs() ? " [CREATED]" : " [ATTACHED]");

    // ── Launch camera threads ──
    running_.store(true, std::memory_order_release);
    stop_requested_.store(false, std::memory_order_release);

    threads_.reserve(config_.cameras.size());
    for (const auto& cam : config_.cameras) {
        threads_.emplace_back(&CameraWorkerManager::cameraThreadFunc, this, cam);
        LOG_INFO("Camera %u: thread launched | url='%s' | target_fps=%u",
                 cam.camera_id, cam.rtsp_url.c_str(), cam.target_fps);
    }

    LOG_INFO("All %zu camera threads launched", threads_.size());
    return true;
}

// ─── stop() ──────────────────────────────────────────────────────

void CameraWorkerManager::stop() {
    if (!running_.load(std::memory_order_acquire)) return;

    LOG_INFO("Stopping %zu camera threads...", threads_.size());
    stop_requested_.store(true, std::memory_order_release);

    int joined = 0;
    for (auto& t : threads_) {
        if (t.joinable()) { t.join(); joined++; }
    }
    threads_.clear();
    LOG_INFO("All %d camera threads joined", joined);

    if (shm_) {
        shm_->close();
        shm_.reset();
    }

    running_.store(false, std::memory_order_release);
    LOG_INFO("CameraWorkerManager stopped");
}

// ─── interruptibleSleep() ────────────────────────────────────────

bool CameraWorkerManager::interruptibleSleep(uint32_t milliseconds) {
    const uint32_t check_interval = 100;  // check stop flag every 100ms
    uint32_t remaining = milliseconds;

    while (remaining > 0) {
        if (stop_requested_.load(std::memory_order_acquire)) return false;
        uint32_t sleep_ms = std::min(remaining, check_interval);
        std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
        remaining -= sleep_ms;
    }
    return true;
}

// ─── writeFrameToSlot() — seqlock write protocol ────────────────
/*
 * Seqlock protocol (from shm_layout.h):
 *   Writer: increment write_sequence to ODD (writing in progress),
 *           write data,
 *           increment write_sequence to EVEN (write complete).
 *
 *   Reader: read sequence → if odd, skip (writer active).
 *           Read data.
 *           Re-read sequence → if changed, data may be torn, retry.
 *
 * Memory ordering:
 *   First  fetch_add with ACQ_REL → ensures data writes happen AFTER
 *   Second fetch_add with ACQ_REL → ensures data writes happen BEFORE
 *   On x86_64 these compile to simple MOV+ADD (no MFENCE needed for SPSC)
 */

void CameraWorkerManager::writeFrameToSlot(CameraSlot* slot,
                                            const uint8_t* frame_data,
                                            uint64_t capture_ts) {
    // Determine inactive buffer (opposite of current active)
    uint8_t current_active = shm_atomic_load_u8(&slot->header.active_buffer);
    uint8_t write_to = 1 - current_active;
    uint8_t* dest = (write_to == 0) ? slot->buffer_0 : slot->buffer_1;

    // ── Seqlock BEGIN: sequence → odd (writing) ──
    __atomic_fetch_add(&slot->header.write_sequence, 1, __ATOMIC_ACQ_REL);

    // Write frame data to inactive buffer
    std::memcpy(dest, frame_data, FRAME_SIZE);

    // Update metadata (protected by seqlock — reader will detect torn reads)
    slot->header.capture_timestamp_us = capture_ts;
    slot->header.write_timestamp_us =
        static_cast<uint64_t>(getCurrentTimestampUs());

    // Flip active buffer to point to newly written data
    shm_atomic_store_u8(&slot->header.active_buffer, write_to);

    // ── Seqlock END: sequence → even (stable) ──
    __atomic_fetch_add(&slot->header.write_sequence, 1, __ATOMIC_ACQ_REL);
}

// ─── cameraThreadFunc() — per-camera lifecycle ──────────────────
/*
 * Lifecycle:
 *   1. Get SHM slot pointer
 *   2. OUTER LOOP (until stop):
 *      a. Create StreamReader, attempt connection
 *      b. On failure: set ERROR → backoff → retry
 *      c. On success: set ACTIVE → enter INNER LOOP
 *   3. INNER LOOP (until stop or disconnect):
 *      a. readFrame() → writeFrameToSlot()
 *      b. Periodic heartbeat + stats update
 *   4. On disconnect: close reader → back to OUTER LOOP
 *   5. On stop: set INACTIVE, exit thread
 */

void CameraWorkerManager::cameraThreadFunc(const CameraConfig& cam) {
    const uint32_t cam_id = cam.camera_id;

    // ── Get SHM slot ──
    CameraSlot* slot = shm_->getCameraSlot(cam_id);
    if (!slot) {
        LOG_ERROR("Camera %u: invalid SHM slot index, thread aborting", cam_id);
        return;
    }

    // Initialize slot header
    slot->header.camera_id  = cam_id;
    slot->header.target_fps = cam.target_fps;
    shm_atomic_store_u8(&slot->header.status, CAMERA_STARTING);
    shm_atomic_store_u64(&slot->header.producer_heartbeat_us,
                          static_cast<uint64_t>(getCurrentTimestampUs()));

    // Frame buffer (reused across reconnections)
    std::vector<uint8_t> frame_buf(FRAME_SIZE);

    // Per-thread state
    uint32_t reconnect_count    = 0;
    uint32_t reconnect_delay_ms = cam.reconnect_delay_ms;
    uint64_t total_frames_written = 0;

    // Timing
    const auto heartbeat_interval =
        std::chrono::milliseconds(config_.heartbeat_interval_ms);
    const auto stats_interval =
        std::chrono::seconds(config_.stats_interval_sec);

    auto last_heartbeat   = steady_clock::now();
    auto last_stats_log   = steady_clock::now();
    uint64_t last_capture_ts = 0;

    // ══════════════════════════════════════════════════════════════
    //  OUTER LOOP: reconnection lifecycle
    // ══════════════════════════════════════════════════════════════

    while (!stop_requested_.load(std::memory_order_acquire)) {

        // ── Create fresh StreamReader ──
        StreamReader reader(cam_id, cam.rtsp_url, cam.source_fps,
                           cam.target_fps, FRAME_WIDTH, FRAME_HEIGHT);

        if (reconnect_count > 0) {
            shm_atomic_store_u8(&slot->header.status, CAMERA_RECONNECTING);
        }

        LOG_INFO("Camera %u: connecting (attempt #%u, backoff=%ums)",
                 cam_id, reconnect_count + 1, reconnect_delay_ms);

        // ── Attempt connection ──
        if (!reader.open()) {
            LOG_ERROR("Camera %u: connection failed", cam_id);
            shm_atomic_store_u8(&slot->header.status, CAMERA_ERROR);

            {
                std::lock_guard<std::mutex> lock(info_mutex_);
                camera_info_[cam_id].connected = false;
                camera_info_[cam_id].reconnect_count = reconnect_count;
            }

            // Exponential backoff
            reconnect_count++;
            if (!interruptibleSleep(reconnect_delay_ms)) break;
            reconnect_delay_ms = std::min(reconnect_delay_ms * 2,
                                          cam.max_reconnect_ms);

            // Keep heartbeat alive during reconnect
            shm_atomic_store_u64(&slot->header.producer_heartbeat_us,
                                  static_cast<uint64_t>(getCurrentTimestampUs()));
            continue;
        }

        // ══ Connected successfully ══

        LOG_INFO("Camera %u: connected | src=%dx%d@%.1ffps | "
                 "skip=%d → ~%ufps output",
                 cam_id,
                 reader.getSourceWidth(), reader.getSourceHeight(),
                 reader.getDetectedFps(), reader.getSkipInterval(),
                 cam.target_fps);

        // Reset backoff
        reconnect_delay_ms = cam.reconnect_delay_ms;

        // Update slot with stream info
        slot->header.frame_width  = static_cast<uint32_t>(reader.getSourceWidth());
        slot->header.frame_height = static_cast<uint32_t>(reader.getSourceHeight());
        slot->header.source_fps   = static_cast<uint32_t>(
            std::round(reader.getDetectedFps()));

        shm_atomic_store_u8(&slot->header.status, CAMERA_ACTIVE);
        shm_atomic_store_u64(&slot->header.producer_heartbeat_us,
                              static_cast<uint64_t>(getCurrentTimestampUs()));

        {
            std::lock_guard<std::mutex> lock(info_mutex_);
            camera_info_[cam_id].connected = true;
            camera_info_[cam_id].reconnect_count = reconnect_count;
        }

        // Reset session timing
        last_heartbeat = steady_clock::now();
        last_stats_log = steady_clock::now();
        uint64_t session_frames = 0;
        auto session_start = steady_clock::now();

        // ══════════════════════════════════════════════════════════
        //  INNER LOOP: frame reading
        // ══════════════════════════════════════════════════════════

        while (!stop_requested_.load(std::memory_order_acquire)) {
            uint64_t capture_ts = 0;

            // ── Read next processable frame (blocks inside) ──
            if (!reader.readFrame(frame_buf.data(), capture_ts)) {
                LOG_WARN("Camera %u: stream lost after %lu session frames",
                         cam_id, (unsigned long)session_frames);
                shm_atomic_store_u8(&slot->header.status, CAMERA_ERROR);

                {
                    std::lock_guard<std::mutex> lock(info_mutex_);
                    camera_info_[cam_id].connected = false;
                }
                break;  // → outer loop → reconnect
            }

            // ── Write to shared memory (seqlock) ──
            writeFrameToSlot(slot, frame_buf.data(), capture_ts);
            total_frames_written++;
            session_frames++;
            last_capture_ts = capture_ts;

            // ── Periodic: heartbeat + SHM stats ──
            auto now = steady_clock::now();

            if (now - last_heartbeat >= heartbeat_interval) {
                // Heartbeat
                shm_atomic_store_u64(
                    &slot->header.producer_heartbeat_us,
                    static_cast<uint64_t>(getCurrentTimestampUs()));

                // Sync StreamReader stats → SHM slot
                const StreamStats& rs = reader.getStats();
                shm_atomic_store_u64(&slot->header.total_frames_read,
                                      rs.packets_read);
                shm_atomic_store_u64(&slot->header.total_frames_decoded,
                                      rs.frames_decoded);
                shm_atomic_store_u64(&slot->header.total_frames_written,
                                      total_frames_written);
                shm_atomic_store_u64(&slot->header.total_errors,
                                      rs.decode_errors + rs.read_errors);

                // Update main-thread monitoring info
                {
                    std::lock_guard<std::mutex> lock(info_mutex_);
                    auto& info = camera_info_[cam_id];
                    info.frames_written = total_frames_written;
                    int64_t now_us = getCurrentTimestampUs();
                    info.last_frame_age_ms =
                        (now_us - static_cast<int64_t>(last_capture_ts)) / 1000;
                }

                last_heartbeat = now;
            }

            // ── Periodic: stats logging ──
            if (config_.stats_interval_sec > 0 &&
                now - last_stats_log >= stats_interval) {
                const StreamStats& rs = reader.getStats();
                double elapsed_s = std::chrono::duration<double>(
                    now - session_start).count();
                double effective_fps =
                    (elapsed_s > 0.0) ? session_frames / elapsed_s : 0.0;

                LOG_INFO("Camera %u: fps=%.1f | pkts=%lu dec=%lu "
                         "out=%lu err=%lu | seq=%lu",
                         cam_id, effective_fps,
                         (unsigned long)rs.packets_read,
                         (unsigned long)rs.frames_decoded,
                         (unsigned long)rs.frames_output,
                         (unsigned long)(rs.decode_errors + rs.read_errors),
                         (unsigned long)shm_atomic_load_u64(
                             &slot->header.write_sequence));

                last_stats_log = now;
            }
        }

        // ── Session ended ──
        reader.close();
        if (!stop_requested_.load(std::memory_order_acquire)) {
    reconnect_count++;
}

        if (!stop_requested_.load(std::memory_order_acquire)) {
            LOG_INFO("Camera %u: reconnecting in %ums...",
                     cam_id, cam.reconnect_delay_ms);
            if (!interruptibleSleep(cam.reconnect_delay_ms)) break;
        }
    }

    // ══ Thread exiting ══
    shm_atomic_store_u8(&slot->header.status, CAMERA_INACTIVE);
    shm_atomic_store_u64(&slot->header.producer_heartbeat_us,
                          static_cast<uint64_t>(getCurrentTimestampUs()));

    // Final stats to SHM
    shm_atomic_store_u64(&slot->header.total_frames_written,
                          total_frames_written);

    LOG_INFO("Camera %u: thread exiting | total_written=%lu | reconnects=%u",
             cam_id, (unsigned long)total_frames_written, reconnect_count);
}

// ─── getCameraStatuses() ─────────────────────────────────────────

std::vector<CameraThreadInfo> CameraWorkerManager::getCameraStatuses() const {
    std::lock_guard<std::mutex> lock(info_mutex_);

    std::vector<CameraThreadInfo> result;
    result.reserve(camera_info_.size());
    for (const auto& [id, info] : camera_info_) {
        result.push_back(info);
    }
    return result;
}