#include "frame_writer.h"
#include "shm_layout.h"
#include "logger.h"

#include <cstring>
#include <chrono>
#include <stdexcept>

namespace producer {

// ============================================================================
// Constructor — calculate and cache this camera's slot pointer
// ============================================================================
FrameWriter::FrameWriter(void* shm_base, uint32_t camera_id, uint32_t total_cameras)
    : shm_base_(shm_base)
    , camera_id_(camera_id)
    , total_cameras_(total_cameras)
    , slot_(nullptr)
{
    if (!shm_base_) {
        throw std::invalid_argument("FrameWriter: shm_base is null");
    }

    if (camera_id_ >= total_cameras_) {
        throw std::out_of_range(
            "FrameWriter: camera_id " + std::to_string(camera_id_) +
            " >= total_cameras " + std::to_string(total_cameras_)
        );
    }

    // Cache the slot pointer (it never changes)
    slot_ = calculateSlotPointer();

    // ------------------------------------------------------------------
    // Initialize the slot to a clean state
    // This is safe because only ONE producer thread ever writes to a slot
    // ------------------------------------------------------------------
    slot_->camera_id            = camera_id_;
    slot_->status               = shm::STATUS_INACTIVE;
    slot_->active_buffer        = 0;
    slot_->write_sequence       = 0;
    slot_->read_sequence        = 0;
    slot_->capture_timestamp_us = 0;
    slot_->heartbeat_timestamp_us = 0;

    // Zero out both frame buffers
    std::memset(slot_->buffer_0, 0, shm::FRAME_SIZE);
    std::memset(slot_->buffer_1, 0, shm::FRAME_SIZE);

    LOG_DEBUG("[Camera {}] FrameWriter initialized | slot_offset={} bytes | slot_size={} bytes",
              camera_id_,
              reinterpret_cast<uintptr_t>(slot_) - reinterpret_cast<uintptr_t>(shm_base_),
              sizeof(shm::CameraSlot));
}

// ============================================================================
// calculateSlotPointer — compute the memory address of this camera's slot
// ============================================================================
shm::CameraSlot* FrameWriter::calculateSlotPointer() const {
    auto* base = static_cast<uint8_t*>(shm_base_);

    // Skip global header
    base += shm::HEADER_SIZE;

    // Jump to this camera's slot
    base += static_cast<size_t>(camera_id_) * shm::SLOT_SIZE;

    return reinterpret_cast<shm::CameraSlot*>(base);
}

// ============================================================================
// writeFrame — lock-free double-buffer write protocol
//
// Memory ordering rationale (x86_64 specific notes):
//   - x86_64 has strong memory ordering (TSO: Total Store Order)
//   - Stores are never reordered with other stores
//   - Loads are never reordered with other loads
//   - But we use explicit atomics for:
//     1. Correctness on other architectures (ARM, etc.) if ever ported
//     2. Preventing compiler reordering (which IS a real risk)
//     3. Making the intent clear in the code
//
// Protocol:
//   Step 1: Read current active_buffer atomically
//   Step 2: Write frame data to the INACTIVE buffer (the other one)
//   Step 3: Write capture timestamp
//   Step 4: Release fence (ensures steps 2-3 are visible before step 5)
//   Step 5: Atomically flip active_buffer
//   Step 6: Atomically increment write_sequence (signals consumer)
//
// Consumer sees: write_sequence incremented → reads active_buffer →
//                reads from that buffer (which we finished writing before flipping)
// ============================================================================
void FrameWriter::writeFrame(const uint8_t* frame_data, size_t frame_size,
                              uint64_t timestamp_us) {
    // Validate frame size
    if (frame_size != shm::FRAME_SIZE) {
        LOG_ERROR("[Camera {}] Frame size mismatch: got {} expected {}",
                  camera_id_, frame_size, shm::FRAME_SIZE);
        return;
    }

    // Step 1: Which buffer is currently active (being read by consumer)?
    uint8_t current_active = __atomic_load_n(&slot_->active_buffer, __ATOMIC_ACQUIRE);

    // Step 2: Write frame to the INACTIVE buffer (consumer is reading the other one)
    uint8_t write_to = 1 - current_active;
    uint8_t* dest = (write_to == 0) ? slot_->buffer_0 : slot_->buffer_1;
    std::memcpy(dest, frame_data, frame_size);

    // Step 3: Write timestamp
    __atomic_store_n(&slot_->capture_timestamp_us, timestamp_us, __ATOMIC_RELAXED);

    // Step 4: Full release fence — guarantees all writes above (frame data + timestamp)
    // are globally visible BEFORE we flip the active buffer
    __atomic_thread_fence(__ATOMIC_RELEASE);

    // Step 5: Flip active buffer — consumer will now read from the buffer we just wrote
    __atomic_store_n(&slot_->active_buffer, write_to, __ATOMIC_RELEASE);

    // Step 6: Increment sequence — consumer uses this to detect new frames
    __atomic_fetch_add(&slot_->write_sequence, 1, __ATOMIC_RELEASE);
}

// ============================================================================
// updateHeartbeat — producer liveness signal
// ============================================================================
void FrameWriter::updateHeartbeat() {
    auto now = std::chrono::system_clock::now();
    auto us = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            now.time_since_epoch()
        ).count()
    );
    __atomic_store_n(&slot_->heartbeat_timestamp_us, us, __ATOMIC_RELEASE);
}

// ============================================================================
// setStatus — update camera status visible to orchestrator/consumers
// ============================================================================
void FrameWriter::setStatus(uint8_t status) {
    __atomic_store_n(&slot_->status, status, __ATOMIC_RELEASE);
}

// ============================================================================
// getWriteSequence — how many frames have been written (monotonically increasing)
// ============================================================================
uint64_t FrameWriter::getWriteSequence() const {
    return __atomic_load_n(&slot_->write_sequence, __ATOMIC_ACQUIRE);
}

} // namespace producer