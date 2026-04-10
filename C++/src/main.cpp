#include "camera_worker.h"
#include "config.h"
#include "shm_layout.h"
#include "logger.h"

#include <csignal>
#include <atomic>
#include <memory>
#include <chrono>
#include <thread>
#include <unistd.h>

// ─── Global state for signal handling ────────────────────────────
using steady_clock = std::chrono::steady_clock;
static std::atomic<bool> g_shutdown{false};
static CameraWorkerManager* g_manager = nullptr;

static void signalHandler(int /*signum*/) {
    g_shutdown.store(true, std::memory_order_release);
    if (g_manager) {
        g_manager->requestStop();
    }
    // async-signal-safe write
    const char msg[] = "\n[SIGNAL] Shutdown requested\n";
    (void)write(STDERR_FILENO, msg, sizeof(msg) - 1);
}

// ─── main ────────────────────────────────────────────────────────

int main(int argc, char* argv[]) {

    // ── Parse config + CLI args ──
    ProducerConfig config;
    if (!loadConfig(argc, argv, config)) {
        return 1;  // loadConfig prints usage/errors
    }

    // ── Set log level ──
    setLogLevelFromString(config.log_level);

    // ── Startup banner ──
    LOG_INFO("═══════════════════════════════════════════");
    LOG_INFO("  Fire Detection — Stream Producer v1.0.0");
    LOG_INFO("═══════════════════════════════════════════");
    LOG_INFO("PID: %d", (int)getpid());
    LOG_INFO("SHM: %s (%u slots, %s)",
             config.shm_name.c_str(),
             config.num_camera_slots,
             config.create_shm ? "CREATE" : "ATTACH");
    LOG_INFO("Frame: %ux%ux%u = %u bytes",
             FRAME_WIDTH, FRAME_HEIGHT, FRAME_CHANNELS, FRAME_SIZE);
    LOG_INFO("Slot size: %zu bytes (%.2f MB)",
             (size_t)SLOT_SIZE, SLOT_SIZE / (1024.0 * 1024.0));
    LOG_INFO("Total SHM: %.2f MB",
             calculateShmSize(config.num_camera_slots) / (1024.0 * 1024.0));
    LOG_INFO("Cameras assigned: %zu", config.cameras.size());
    LOG_INFO("Heartbeat: %ums | Stats log: %us",
             config.heartbeat_interval_ms, config.stats_interval_sec);

    for (const auto& cam : config.cameras) {
        LOG_INFO("  Camera %3u | fps=%u→%u | url=%s",
                 cam.camera_id, cam.source_fps, cam.target_fps,
                 cam.rtsp_url.c_str());
    }

    // ── Install signal handlers (before threads) ──
    struct sigaction sa{};
    sa.sa_handler = signalHandler;
    sa.sa_flags   = 0;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    signal(SIGPIPE, SIG_IGN);  // broken RTSP connections

    // ── Create and start manager ──
    auto manager = std::make_unique<CameraWorkerManager>(config);
    g_manager = manager.get();

    if (!manager->start()) {
        LOG_ERROR("Failed to start CameraWorkerManager");
        g_manager = nullptr;
        return 1;
    }

    LOG_INFO("Producer running. Ctrl+C or SIGTERM to stop.");

    // ── Main thread: periodic health monitoring ──
    const uint32_t health_interval_sec = 30;
    auto last_health = steady_clock::now();

    while (!g_shutdown.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::seconds(1));

        auto now = steady_clock::now();
        if (now - last_health >=
            std::chrono::seconds(health_interval_sec)) {

            auto statuses = manager->getCameraStatuses();
            int connected = 0, errored = 0;
            uint64_t total_frames = 0;

            for (const auto& s : statuses) {
                if (s.connected) connected++; else errored++;
                total_frames += s.frames_written;
            }

            LOG_INFO("Health | %d/%zu connected | %d error/reconnecting | "
                     "total_frames=%lu",
                     connected, statuses.size(), errored,
                     (unsigned long)total_frames);

            // Warn on cameras with stale frames
            for (const auto& s : statuses) {
                if (s.connected && s.last_frame_age_ms > 2000) {
                    LOG_WARN("  Camera %u: HIGH FRAME AGE %ld ms",
                             s.camera_id, (long)s.last_frame_age_ms);
                }
            }

            last_health = now;
        }
    }

    // ── Graceful shutdown ──
    LOG_INFO("Shutting down...");
    g_manager = nullptr;
    manager->stop();
    manager.reset();

    LOG_INFO("═══════════════════════════════════════════");
    LOG_INFO("  Producer shutdown complete");
    LOG_INFO("═══════════════════════════════════════════");

    return 0;
}