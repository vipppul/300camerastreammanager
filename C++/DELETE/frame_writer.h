#pragma once

#include <cstdint>
#include <cstddef>

namespace shm {
    struct CameraSlot;  // forward declaration
}

namespace producer {

// ============================================================================
// FrameWriter
//
// Writes decoded, resized frames into a camera's shared memory slot
// using a lock-free double-buffering protocol.
//
// Protocol:
//   1. Writer determines which buffer is currently INACTIVE (not being read)
//   2. Writer copies frame data into the INACTIVE buffer
//   3. Writer writes the capture timestamp
//   4. Writer atomically flips active_buffer (0 <-> 1)
//   5. Writer atomically increments write_sequence
//
// The consumer (Python GPU worker) reads:
//   1. Reads active_buffer to know which buffer to read from
//   2. Reads from that buffer (writer is writing to the OTHER one)
//   3. Compares write_sequence vs its own read_sequence to detect new frames
//
// This is a single-producer single-consumer (SPSC) pattern.
// No locks, no contention, no blocking. Uses atomic operations only.
//
// Thread safety: NOT thread-safe between multiple writers.
//                One FrameWriter per camera, used from one thread only.
//                SAFE for concurrent read from a different process.
// ============================================================================
class FrameWriter {
public:
    /**
     * @param shm_base       Pointer to the start of the mapped shared memory region
     * @param camera_id      This camera's ID (used to calculate slot offset)
     * @param total_cameras  Total number of camera slots in shared memory
     */
    FrameWriter(void* shm_base, uint32_t camera_id, uint32_t total_cameras);
    ~FrameWriter() = default;

    // Non-copyable (holds raw pointer into shared memory)
    FrameWriter(const FrameWriter&) = delete;
    FrameWriter& operator=(const FrameWriter&) = delete;

    /**
     * Write a frame to shared memory using double-buffer protocol.
     *
     * @param frame_data   RGB pixel data (must be exactly frame_size bytes)
     * @param frame_size   Size in bytes (must equal FRAME_WIDTH * FRAME_HEIGHT * FRAME_CHANNELS)
     * @param timestamp_us Capture timestamp in microseconds since epoch
     */
    void writeFrame(const uint8_t* frame_data, size_t frame_size, uint64_t timestamp_us);

    /**
     * Update the heartbeat timestamp for this camera's slot.
     * Called periodically so the orchestrator knows this producer is alive.
     */
    void updateHeartbeat();

    /**
     * Set the camera status flag in shared memory.
     * Use shm::STATUS_ACTIVE, STATUS_INACTIVE, STATUS_ERROR.
     */
    void setStatus(uint8_t status);

    /**
     * Get the current write sequence number (atomic read).
     */
    uint64_t getWriteSequence() const;

private:
    shm::CameraSlot* calculateSlotPointer() const;

    void*    shm_base_;
    uint32_t camera_id_;
    uint32_t total_cameras_;

    // Cached pointer to this camera's slot (calculated once in constructor)
    shm::CameraSlot* slot_;
};

} // namespace producer