cmake_minimum_required(VERSION 3.16)
project(fire_detection_producer VERSION 1.0.0 LANGUAGES CXX)

# ── C++ standard ──────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ── Build type default ────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ── Compiler flags ────────────────────────────────────────────────
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_CXX_FLAGS_DEBUG   "-g -O0 -fsanitize=address,undefined")

# ── Find dependencies ─────────────────────────────────────────────

# FFmpeg
find_package(PkgConfig REQUIRED)
pkg_check_modules(AVFORMAT  REQUIRED libavformat)
pkg_check_modules(AVCODEC   REQUIRED libavcodec)
pkg_check_modules(AVUTIL    REQUIRED libavutil)
pkg_check_modules(SWSCALE   REQUIRED libswscale)

# nlohmann/json — header-only, installed via apt or vcpkg
find_package(nlohmann_json QUIET)
if(NOT nlohmann_json_FOUND)
    # Fallback: look in /usr/include directly (apt install nlohmann-json3-dev)
    find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp
        PATHS /usr/include /usr/local/include
    )
    if(NOT NLOHMANN_JSON_INCLUDE_DIR)
        message(FATAL_ERROR
            "nlohmann/json.hpp not found.\n"
            "Install it with:  sudo apt install nlohmann-json3-dev")
    endif()
    message(STATUS "Found nlohmann/json at: ${NLOHMANN_JSON_INCLUDE_DIR}")
endif()

# ── Source files ──────────────────────────────────────────────────
set(SOURCES
    src/main.cpp
    src/camera_worker.cpp
    src/stream_reader.cpp
    src/shm_manager.cpp
    src/config.cpp
)

# ── Executable ────────────────────────────────────────────────────
add_executable(producer ${SOURCES})

# ── Include directories ───────────────────────────────────────────
target_include_directories(producer PRIVATE
    ${CMAKE_SOURCE_DIR}/include          # your own headers
    ${AVFORMAT_INCLUDE_DIRS}
    ${AVCODEC_INCLUDE_DIRS}
    ${AVUTIL_INCLUDE_DIRS}
    ${SWSCALE_INCLUDE_DIRS}
)

# Add nlohmann path if found via fallback
if(NLOHMANN_JSON_INCLUDE_DIR)
    target_include_directories(producer PRIVATE ${NLOHMANN_JSON_INCLUDE_DIR})
endif()

# ── Link libraries ────────────────────────────────────────────────
target_link_libraries(producer PRIVATE
    ${AVFORMAT_LIBRARIES}
    ${AVCODEC_LIBRARIES}
    ${AVUTIL_LIBRARIES}
    ${SWSCALE_LIBRARIES}
    pthread     # std::thread
    rt          # shm_open, shm_unlink
)

# Link nlohmann if found as a proper package
if(nlohmann_json_FOUND)
    target_link_libraries(producer PRIVATE nlohmann_json::nlohmann_json)
endif()

# ── Compiler flags from pkg-config ───────────────────────────────
target_compile_options(producer PRIVATE
    ${AVFORMAT_CFLAGS_OTHER}
    ${AVCODEC_CFLAGS_OTHER}
    ${AVUTIL_CFLAGS_OTHER}
    ${SWSCALE_CFLAGS_OTHER}
)

# ── Print summary ─────────────────────────────────────────────────
message(STATUS "")
message(STATUS "=== fire_detection_producer ===")
message(STATUS "Build type  : ${CMAKE_BUILD_TYPE}")
message(STATUS "C++ standard: ${CMAKE_CXX_STANDARD}")
message(STATUS "Sources     : ${SOURCES}")
message(STATUS "")