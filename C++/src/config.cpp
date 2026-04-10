#include "config.h"
#include "logger.h"

#include <nlohmann/json.hpp>
#include <fstream>
#include <cstring>
#include <iostream>

using json = nlohmann::json;

void printUsage(const char* prog) {
    fprintf(stderr,
        "Usage: %s --config <config.json> [OPTIONS]\n"
        "\n"
        "Options:\n"
        "  --config <file>       JSON configuration file (required)\n"
        "  --create-shm          Create shared memory (otherwise open existing)\n"
        "  --log-level <level>   Override log level: debug|info|warn|error\n"
        "  --help                Show this help message\n"
        "\n"
        "JSON config format:\n"
        "  {\n"
        "    \"shm_name\": \"/fire_detection_shm\",\n"
        "    \"num_camera_slots\": 300,\n"
        "    \"log_level\": \"info\",\n"
        "    \"stats_interval_sec\": 10,\n"
        "    \"heartbeat_interval_ms\": 3000,\n"
        "    \"default_target_fps\": 3,\n"
        "    \"default_reconnect_delay_ms\": 2000,\n"
        "    \"default_max_reconnect_ms\": 60000,\n"
        "    \"cameras\": [\n"
        "      {\n"
        "        \"camera_id\": 0,\n"
        "        \"rtsp_url\": \"rtsp://admin:pass@192.168.1.100:554/stream1\",\n"
        "        \"source_fps\": 30,\n"
        "        \"target_fps\": 3\n"
        "      }\n"
        "    ]\n"
        "  }\n",
        prog);
}

bool loadConfig(int argc, char* argv[], ProducerConfig& config) {
    // ─ Defaults ─
    config.shm_name                  = "/fire_detection_shm";
    config.num_camera_slots          = 300;
    config.create_shm                = false;
    config.log_level                 = "info";
    config.stats_interval_sec        = 10;
    config.heartbeat_interval_ms     = 3000;
    config.default_source_fps        = 0;  // auto-detect
    config.default_target_fps        = 3;
    config.default_reconnect_delay_ms = 2000;
    config.default_max_reconnect_ms  = 60000;

    // ─ Parse CLI arguments ─
    std::string config_path;
    std::string cli_log_level;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
            config_path = argv[++i];
        } else if (strcmp(argv[i], "--create-shm") == 0) {
            config.create_shm = true;
        } else if (strcmp(argv[i], "--log-level") == 0 && i + 1 < argc) {
            cli_log_level = argv[++i];
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printUsage(argv[0]);
            return false;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            printUsage(argv[0]);
            return false;
        }
    }

    if (config_path.empty()) {
        fprintf(stderr, "Error: --config is required\n\n");
        printUsage(argv[0]);
        return false;
    }

    // ─ Load JSON config ─
    std::ifstream file(config_path);
    if (!file.is_open()) {
        fprintf(stderr, "Error: cannot open config file: %s\n", config_path.c_str());
        return false;
    }

    json j;
    try {
        j = json::parse(file);
    } catch (const json::parse_error& e) {
        fprintf(stderr, "Error: invalid JSON in %s: %s\n", config_path.c_str(), e.what());
        return false;
    }

    // ─ Read global settings ─
    if (j.contains("shm_name"))
        config.shm_name = j["shm_name"].get<std::string>();
    if (j.contains("num_camera_slots"))
        config.num_camera_slots = j["num_camera_slots"].get<uint32_t>();
    if (j.contains("log_level"))
        config.log_level = j["log_level"].get<std::string>();
    if (j.contains("stats_interval_sec"))
        config.stats_interval_sec = j["stats_interval_sec"].get<uint32_t>();
    if (j.contains("heartbeat_interval_ms"))
        config.heartbeat_interval_ms = j["heartbeat_interval_ms"].get<uint32_t>();
    if (j.contains("default_source_fps"))
        config.default_source_fps = j["default_source_fps"].get<uint32_t>();
    if (j.contains("default_target_fps"))
        config.default_target_fps = j["default_target_fps"].get<uint32_t>();
    if (j.contains("default_reconnect_delay_ms"))
        config.default_reconnect_delay_ms = j["default_reconnect_delay_ms"].get<uint32_t>();
    if (j.contains("default_max_reconnect_ms"))
        config.default_max_reconnect_ms = j["default_max_reconnect_ms"].get<uint32_t>();

    // CLI overrides JSON
    if (!cli_log_level.empty()) {
        config.log_level = cli_log_level;
    }

    // ─ Read camera list ─
    if (!j.contains("cameras") || !j["cameras"].is_array()) {
        fprintf(stderr, "Error: config must contain 'cameras' array\n");
        return false;
    }

    for (const auto& cam_json : j["cameras"]) {
        CameraConfig cam;

        if (!cam_json.contains("camera_id") || !cam_json.contains("rtsp_url")) {
            fprintf(stderr, "Error: each camera must have 'camera_id' and 'rtsp_url'\n");
            return false;
        }

        cam.camera_id  = cam_json["camera_id"].get<uint32_t>();
        cam.rtsp_url   = cam_json["rtsp_url"].get<std::string>();

        cam.source_fps = cam_json.value("source_fps", config.default_source_fps);
        cam.target_fps = cam_json.value("target_fps", config.default_target_fps);
        cam.reconnect_delay_ms = cam_json.value("reconnect_delay_ms",
                                                 config.default_reconnect_delay_ms);
        cam.max_reconnect_ms = cam_json.value("max_reconnect_ms",
                                               config.default_max_reconnect_ms);

        // Validate
        if (cam.camera_id >= config.num_camera_slots) {
            fprintf(stderr, "Error: camera_id %u >= num_camera_slots %u\n",
                    cam.camera_id, config.num_camera_slots);
            return false;
        }
        if (cam.target_fps == 0) {
            fprintf(stderr, "Error: camera_id %u has target_fps=0\n", cam.camera_id);
            return false;
        }

        config.cameras.push_back(std::move(cam));
    }

    if (config.cameras.empty()) {
        fprintf(stderr, "Error: no cameras configured\n");
        return false;
    }

    return true;
}
