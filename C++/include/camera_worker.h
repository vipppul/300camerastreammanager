#pragma once

/*
 * CameraWorkerManager — spawns and manages per-camera threads
 *
 * Each camera gets one std::thread running the lifecycle:
 *   connect → read frames → write to SHM → disconnect → reconnect
 *
 * Responsibilities:
 *   - Open/create shared memory via ShmManager
 *   - Spawn one thread per assigned camera
 *   - Each thread uses StreamReader for RTSP + writes frames to SHM
 *   - Seqlock protocol for lock-free frame writes
 *   - Reconnection with per-camera exponential backoff
 *   - Periodic heartbeat + stats updates in SHM
 *   - Graceful shutdown via atomic stop flag
 *
 * Thread safety:
 *   - start()/stop() from main thread only
 *   - requestStop() is async-signal-safe (sets atomic flag)
 *   - getCameraStatuses() can be called from any thread
 */

#include "config.h"

#include <vector>
#include <thread>
#include <atomic>
#include <mutex>
#include <unordered_map>
#include <memory>
#include <cstdint>

class ShmManager;
struct CameraSlot;

// ─── Per-camera thread status (for main-thread health monitoring) ─

struct CameraThreadInfo {
    uint32_t camera_id        = 0;
    bool     connected        = false;
    uint64_t frames_written   = 0;
    uint32_t reconnect_count  = 0;
    int64_t  last_frame_age_ms = 0;   // age of most recently written frame
};

// ─── CameraWorkerManager ────────────────────────────────────────

class CameraWorkerManager {
public:
    explicit CameraWorkerManager(const ProducerConfig& config);
    ~CameraWorkerManager();

    // Non-copyable
    CameraWorkerManager(const CameraWorkerManager&) = delete;
    CameraWorkerManager& operator=(const CameraWorkerManager&) = delete;

    /// Open shared memory and launch all camera threads.
    /// Returns false if SHM creation/attachment fails.
    bool start();

    /// Signal all threads to stop, then join. Blocks until all threads exit.
    void stop();

    /// Non-blocking stop signal. Safe to call from signal handler.
    void requestStop() {
        stop_requested_.store(true, std::memory_order_release);
    }

    bool isRunning() const {
        return running_.load(std::memory_order_acquire);
    }

    /// Thread-safe snapshot of all camera statuses (for health logging).
    std::vector<CameraThreadInfo> getCameraStatuses() const;

private:
    /// Main function for each camera thread (full connect/read/reconnect lifecycle).
    void cameraThreadFunc(const CameraConfig& cam_config);

    /// Write a frame to SHM using seqlock protocol.
    /// Called from camera thread only (single writer per slot).
    void writeFrameToSlot(CameraSlot* slot,
                          const uint8_t* frame_data,
                          uint64_t capture_timestamp_us);

    /// Sleep for the given duration, but wake early if stop is requested.
    /// Returns true if full duration elapsed, false if interrupted.
    bool interruptibleSleep(uint32_t milliseconds);

    // ── Configuration ──
    ProducerConfig config_;

    // ── Shared memory ──
    std::unique_ptr<ShmManager> shm_;

    // ── Threads ──
    std::vector<std::thread> threads_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};

    // ── Per-camera status tracking (protected by mutex) ──
    mutable std::mutex info_mutex_;
    std::unordered_map<uint32_t, CameraThreadInfo> camera_info_;
};