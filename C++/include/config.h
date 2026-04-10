#pragma once

#include <string>
#include <vector>
#include <cstdint>

// ─── Per-Camera Configuration ────────────────────────────────────

struct CameraConfig {
    uint32_t    camera_id;
    std::string rtsp_url;
    uint32_t    source_fps;          // 0 = auto-detect from stream
    uint32_t    target_fps;          // desired FPS after skip (e.g., 3)
    uint32_t    reconnect_delay_ms;  // initial reconnect delay
    uint32_t    max_reconnect_ms;    // max reconnect delay (backoff cap)
};

// ─── Producer Process Configuration ─────────────────────────────

struct ProducerConfig {
    // Shared memory
    std::string shm_name;            // e.g., "/fire_detection_shm"
    uint32_t    num_camera_slots;    // total slots in SHM (e.g., 300)
    bool        create_shm;         // true = create SHM, false = open existing

    // Cameras assigned to this producer
    std::vector<CameraConfig> cameras;

    // Logging
    std::string log_level;           // "debug", "info", "warn", "error"

    // Monitoring
    uint32_t    stats_interval_sec;  // how often to log stats (0 = disabled)
    uint32_t    heartbeat_interval_ms;

    // Stream defaults
    uint32_t    default_source_fps;
    uint32_t    default_target_fps;
    uint32_t    default_reconnect_delay_ms;
    uint32_t    default_max_reconnect_ms;
};

// ─── Parsing ─────────────────────────────────────────────────────

/*
 * Usage:
 *   ./producer --config cameras.json [--create-shm]
 *
 * The JSON file format:
 *   {
 *     "shm_name": "/fire_detection_shm",
 *     "num_camera_slots": 300,
 *     "log_level": "info",
 *     "stats_interval_sec": 10,
 *     "default_target_fps": 3,
 *     "cameras": [
 *       { "camera_id": 0, "rtsp_url": "rtsp://...", "target_fps": 3 },
 *       ...
 *     ]
 *   }
 */

// Parse command-line arguments and load JSON config.
// Returns true on success, false on error (prints usage to stderr).
bool loadConfig(int argc, char* argv[], ProducerConfig& config);

void printUsage(const char* program_name);