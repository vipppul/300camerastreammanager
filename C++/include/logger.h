#pragma once

/*
 * Thread-safe logging using fprintf (POSIX guarantees thread safety).
 * Output goes to stderr so it doesn't interfere with stdout data.
 *
 * Format: [2025-01-15 10:48:50.123456] [INFO ] [T3842] Camera 5: connected
 *
 * Thread ID is hashed to 4 digits for readability (not uniqueness).
 */

#include <cstdio>
#include <ctime>
#include <chrono>
#include <thread>
#include <functional>
#include <string>

enum class LogLevel {
    DEBUG = 0,
    INFO  = 1,
    WARN  = 2,
    ERROR = 3,
};

// Global log level — set once at startup
inline LogLevel g_log_level = LogLevel::INFO;

inline void setLogLevel(LogLevel level) {
    g_log_level = level;
}

inline void setLogLevelFromString(const std::string& level) {
    if (level == "debug") g_log_level = LogLevel::DEBUG;
    else if (level == "info")  g_log_level = LogLevel::INFO;
    else if (level == "warn")  g_log_level = LogLevel::WARN;
    else if (level == "error") g_log_level = LogLevel::ERROR;
}

inline const char* logLevelString(LogLevel level) {
    switch (level) {
        case LogLevel::DEBUG: return "DEBUG";
        case LogLevel::INFO:  return "INFO ";
        case LogLevel::WARN:  return "WARN ";
        case LogLevel::ERROR: return "ERROR";
    }
    return "?????";
}

inline unsigned long threadIdShort() {
    return std::hash<std::thread::id>{}(std::this_thread::get_id()) % 10000;
}

// Core logging macro — thread-safe via fprintf
#define LOG_MSG(level, fmt, ...)                                                  \
    do {                                                                          \
        if ((level) >= g_log_level) {                                             \
            auto _now_tp = std::chrono::system_clock::now();                      \
            auto _now_tt = std::chrono::system_clock::to_time_t(_now_tp);         \
            auto _now_us = std::chrono::duration_cast<std::chrono::microseconds>( \
                _now_tp.time_since_epoch()).count() % 1000000;                    \
            struct tm _tm;                                                        \
            localtime_r(&_now_tt, &_tm);                                          \
            fprintf(stderr,                                                       \
                "[%04d-%02d-%02d %02d:%02d:%02d.%06ld] [%s] [T%04lu] " fmt "\n",  \
                _tm.tm_year + 1900, _tm.tm_mon + 1, _tm.tm_mday,                 \
                _tm.tm_hour, _tm.tm_min, _tm.tm_sec,                              \
                (long)_now_us,                                                    \
                logLevelString(level),                                            \
                threadIdShort(),                                                  \
                ##__VA_ARGS__);                                                   \
            fflush(stderr);                                                       \
        }                                                                         \
    } while (0)

#define LOG_DEBUG(fmt, ...) LOG_MSG(LogLevel::DEBUG, fmt, ##__VA_ARGS__)
#define LOG_INFO(fmt, ...)  LOG_MSG(LogLevel::INFO,  fmt, ##__VA_ARGS__)
#define LOG_WARN(fmt, ...)  LOG_MSG(LogLevel::WARN,  fmt, ##__VA_ARGS__)
#define LOG_ERROR(fmt, ...) LOG_MSG(LogLevel::ERROR, fmt, ##__VA_ARGS__)