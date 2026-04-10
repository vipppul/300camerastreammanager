#pragma once

#include "shm_layout.h"
#include <string>

/*
 * Manages the lifecycle of the POSIX shared memory segment.
 *
 * Two modes:
 *   createOrOpen(true)  — create new SHM (first producer or orchestrator)
 *   createOrOpen(false) — open existing SHM (subsequent producers)
 *
 * Uses O_CREAT|O_EXCL for race-free creation: if another process
 * creates it first, we fall back to open.
 */

class ShmManager {
public:
    ShmManager(const std::string& shm_name, uint32_t num_slots);
    ~ShmManager();

    // Non-copyable, non-movable (owns mmap'd memory)
    ShmManager(const ShmManager&) = delete;
    ShmManager& operator=(const ShmManager&) = delete;

    // Create (if create_new=true) or open existing shared memory.
    // Returns true on success.
    bool open(bool create_new);

    // Close and unmap. Does NOT unlink (orchestrator handles unlink).
    void close();

    bool isOpen() const { return base_ptr_ != nullptr; }

    // Access helpers
    ShmGlobalHeader* getGlobalHeader();
    CameraSlot*      getCameraSlot(uint32_t slot_index);

    size_t getTotalSize() const { return total_size_; }
    bool   wasCreatedByUs() const { return we_created_; }

private:
    void initializeHeader();  // Called only when we create the SHM

    std::string  shm_name_;
    uint32_t     num_slots_;
    size_t       total_size_;
    int          fd_;
    void*        base_ptr_;
    bool         we_created_;
};