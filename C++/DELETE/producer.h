#pragma once

#include <vector>
#include <thread>
#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "config.h"

namespace producer {

class ShmManager;  // forward declaration — defined in your existing shm_manager.h

// ============================================================================
// Per-camera runtime status (for monitoring from main thread)
// ============================================================================
struct CameraThreadStatus {
    uint32_t camera_id         = 0;
    bool     is_connected      = false;
    uint64_t frames_written    = 0;
    uint32_t reconnect_count   = 0;
    int64_t  last_frame_age_ms = 0;   // how old was the last written frame
};

// ============================================================================
// ProducerManager
//
// Manages the lifecycle of multiple camera threads within a single process.
// Each camera gets its own thread running: RTSP read → decode → skip → 
// resize → write to shared memory.
//
// Responsibilities:
//   - Spawns one std::thread per camera
//   - Handles reconnection with exponential backoff on stream failure
//   - Updates heartbeat in shared memory so orchestrator knows we're alive
//   - Logs per-camera statistics periodically
//   - Responds to SIGINT/SIGTERM for graceful shutdown
//
// Typical deployment:
//   - Orchestrator spawns this executable with 15-25 cameras assigned
//   - For 300 cameras: ~15 producer processes, each with 20 cameras
//
// Thread safety: start()/stop() called from main thread only.
//                Internal threads are self-contained.
// ============================================================================
class ProducerManager {
public:
    explicit ProducerManager(const ProducerConfig& config);
    ~ProducerManager();

    // Non-copyable
    ProducerManager(const ProducerManager&) = delete;
    ProducerManager& operator=(const ProducerManager&) = delete;

    /**
     * Attach to shared memory and start all camera threads.
     * Throws std::runtime_error if shared memory attachment fails.
     */
    void start();

    /**
     * Signal all threads to stop and wait for them to join.
     * Blocks until all threads have exited.
     * Safe to call from signal handler context (sets atomic flag).
     */
    void stop();

    /**
     * Check if the producer is currently running.
     */
    bool isRunning() const { return running_.load(std::memory_order_acquire); }

    /**
     * Request stop without waiting (non-blocking, signal-safe).
     */
    void requestStop() { stop_requested_.store(true, std::memory_order_release); }

    /**
     * Get status of all camera threads (for monitoring/logging).
     */
    std::vector<CameraThreadStatus> getCameraStatuses() const;

private:
    /**
     * Main function for each camera thread.
     * Runs the full lifecycle: connect → read loop → disconnect → reconnect.
     * Exits only when stop_requested_ is true.
     */
    void cameraThreadFunc(const CameraConfig& camera_config);

    /**
     * Sleep for the specified duration, but wake up early if stop is requested.
     * Returns true if the full duration elapsed, false if interrupted by stop.
     */
    bool interruptibleSleep(std::chrono::milliseconds duration);

    // Configuration
    ProducerConfig config_;

    // Shared memory manager (created in constructor, attached in start())
    std::unique_ptr<ShmManager> shm_manager_;

    // Camera threads
    std::vector<std::thread> camera_threads_;

    // Control flags
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};

    // Per-camera status tracking (for monitoring)
    mutable std::mutex status_mutex_;
    std::unordered_map<uint32_t, CameraThreadStatus> camera_statuses_;
};

} // namespace producer