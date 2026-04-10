#pragma once

/*
 * ═══════════════════════════════════════════════════════════════════
 *  SHARED MEMORY LAYOUT — THE CONTRACT BETWEEN C++ AND PYTHON
 * ═══════════════════════════════════════════════════════════════════
 *
 *  This file defines the exact binary layout of the shared memory
 *  segment used to pass video frames from C++ producers to the
 *  Python GPU inference worker.
 *
 *  ┌────────────────────────────────────────────────┐  Offset 0
 *  │  ShmGlobalHeader (256 bytes)                   │
 *  ├────────────────────────────────────────────────┤  Offset 256
 *  │  CameraSlot 0 (2,457,856 bytes)               │
 *  │    ├─ CameraSlotHeader (256 bytes)             │
 *  │    ├─ Buffer 0 (1,228,800 bytes)  ← RGB 640²  │
 *  │    └─ Buffer 1 (1,228,800 bytes)  ← RGB 640²  │
 *  ├────────────────────────────────────────────────┤
 *  │  CameraSlot 1 ...                              │
 *  ├────────────────────────────────────────────────┤
 *  │  ...                                           │
 *  ├────────────────────────────────────────────────┤
 *  │  CameraSlot N-1                                │
 *  └────────────────────────────────────────────────┘
 *
 *  SYNCHRONIZATION: Seqlock pattern (lock-free)
 *    Writer: increment write_sequence to ODD (writing), write data,
 *            increment to EVEN (complete).
 *    Reader: read sequence, if odd → spin/skip, read data,
 *            re-read sequence, if changed → retry.
 *
 *  PYTHON EQUIVALENT (struct.unpack offsets):
 *    Global header:  struct.unpack_from('<QIIIIQ', buffer, 0)
 *    Slot header:    struct.unpack_from('<IBB2xQQQQIIIIQQQQQ', buffer, slot_offset)
 *    Buffer 0:       buffer[slot_offset+256 : slot_offset+256+1228800]
 *    Buffer 1:       buffer[slot_offset+256+1228800 : slot_offset+256+2457600]
 */

#include <cstdint>
#include <cstddef>
#include <chrono>

// ─── Constants ───────────────────────────────────────────────────

constexpr uint64_t SHM_MAGIC_NUMBER   = 0xF17ED37EC72025ULL;
constexpr uint32_t SHM_VERSION        = 1;
constexpr uint32_t MAX_CAMERA_SLOTS   = 512;

constexpr uint32_t FRAME_WIDTH        = 640;
constexpr uint32_t FRAME_HEIGHT       = 640;
constexpr uint32_t FRAME_CHANNELS     = 3;    // RGB24
constexpr uint32_t FRAME_SIZE         = FRAME_WIDTH * FRAME_HEIGHT * FRAME_CHANNELS;
                                               // = 1,228,800 bytes

// ─── Camera Status ───────────────────────────────────────────────

enum CameraStatus : uint8_t {
    CAMERA_INACTIVE      = 0,   // Slot not in use
    CAMERA_ACTIVE        = 1,   // Streaming normally
    CAMERA_ERROR         = 2,   // Stream error occurred
    CAMERA_RECONNECTING  = 3,   // Attempting reconnection
    CAMERA_STARTING      = 4,   // Initial connection in progress
};

// ─── Global Header (256 bytes, offset 0) ─────────────────────────

#pragma pack(push, 1)

struct ShmGlobalHeader {
    uint64_t magic_number;            // Offset  0: 0xF1RED3TECT2025
    uint32_t version;                 // Offset  8: SHM_VERSION
    uint32_t num_camera_slots;        // Offset 12: total slots allocated
    uint32_t frame_width;             // Offset 16: 640
    uint32_t frame_height;            // Offset 20: 640
    uint64_t creation_timestamp_us;   // Offset 24: when SHM was created
    uint8_t  reserved[224];           // Offset 32: pad to 256 bytes
};

static_assert(sizeof(ShmGlobalHeader) == 256,
    "ShmGlobalHeader must be exactly 256 bytes");

// ─── Per-Camera Slot Header (256 bytes) ──────────────────────────

struct CameraSlotHeader {
    // ─ Identity & Status (8 bytes) ─
    uint32_t camera_id;               // Offset  0: unique camera identifier
    uint8_t  status;                  // Offset  4: CameraStatus enum
    uint8_t  active_buffer;           // Offset  5: 0 or 1 (accessed atomically)
    uint8_t  _pad1[2];               // Offset  6: alignment padding

    // ─ Synchronization (16 bytes) ─
    uint64_t write_sequence;          // Offset  8: seqlock counter (even=stable, odd=writing)
    uint64_t read_sequence;           // Offset 16: last sequence read by consumer

    // ─ Timestamps (16 bytes) ─
    uint64_t capture_timestamp_us;    // Offset 24: when frame was captured (approx)
    uint64_t write_timestamp_us;      // Offset 32: when frame was written to SHM

    // ─ Stream Info (16 bytes) ─
    uint32_t frame_width;             // Offset 40: source frame width
    uint32_t frame_height;            // Offset 44: source frame height
    uint32_t source_fps;              // Offset 48: detected source FPS
    uint32_t target_fps;              // Offset 52: configured target FPS

    // ─ Health & Stats (40 bytes) ─
    uint64_t producer_heartbeat_us;   // Offset 56: last heartbeat from producer thread
    uint64_t total_frames_read;       // Offset 64: total packets read from stream
    uint64_t total_frames_decoded;    // Offset 72: total frames decoded
    uint64_t total_frames_written;    // Offset 80: total frames written to SHM
    uint64_t total_errors;            // Offset 88: total errors encountered

    // ─ Padding ─
    uint8_t  _pad2[160];             // Offset 96: pad to 256 bytes
};

static_assert(sizeof(CameraSlotHeader) == 256,
    "CameraSlotHeader must be exactly 256 bytes");

// ─── Full Camera Slot ────────────────────────────────────────────

struct CameraSlot {
    CameraSlotHeader header;                  // 256 bytes
    uint8_t          buffer_0[FRAME_SIZE];    // 1,228,800 bytes
    uint8_t          buffer_1[FRAME_SIZE];    // 1,228,800 bytes
};

static_assert(sizeof(CameraSlot) == 256 + 2 * FRAME_SIZE,
    "CameraSlot size mismatch");

#pragma pack(pop)

// ─── Layout Calculation Helpers ──────────────────────────────────

constexpr size_t SLOT_SIZE = sizeof(CameraSlot);   // 2,457,856

inline constexpr size_t calculateShmSize(uint32_t num_slots) {
    return sizeof(ShmGlobalHeader) + static_cast<size_t>(num_slots) * SLOT_SIZE;
}

inline constexpr size_t cameraSlotOffset(uint32_t slot_index) {
    return sizeof(ShmGlobalHeader) + static_cast<size_t>(slot_index) * SLOT_SIZE;
}

// ─── Atomic Access Helpers (safe for cross-process shared memory) ─

/*
 * On x86_64, aligned 8-byte loads/stores are naturally atomic.
 * We use __atomic builtins (GCC/Clang) with ACQUIRE/RELEASE semantics
 * to prevent compiler reordering and ensure cross-process visibility.
 * These compile to plain MOV on x86 (no lock prefix needed for
 * single-producer single-consumer).
 */

inline void shm_atomic_store_u8(uint8_t* ptr, uint8_t val) {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
}

inline uint8_t shm_atomic_load_u8(const uint8_t* ptr) {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

inline void shm_atomic_store_u64(uint64_t* ptr, uint64_t val) {
    __atomic_store_n(ptr, val, __ATOMIC_RELEASE);
}

inline uint64_t shm_atomic_load_u64(const uint64_t* ptr) {
    return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}

inline uint64_t shm_atomic_fetch_add_u64(uint64_t* ptr, uint64_t val) {
    return __atomic_fetch_add(ptr, val, __ATOMIC_RELEASE);
}

// ─── Timestamp Utility ───────────────────────────────────────────

// inline int64_t getCurrentTimestampUs() {
//     auto now = std::chrono::system_clock::now();
//     return std::chrono::duration_cast<std::chrono::microseconds>(
//         now.time_since_epoch()
//     ).count();
// }

inline uint64_t getCurrentTimestampUs() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()
        ).count()
    );
}