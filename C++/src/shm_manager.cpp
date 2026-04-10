#include "shm_manager.h"
#include "logger.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>

ShmManager::ShmManager(const std::string& shm_name, uint32_t num_slots)
    : shm_name_(shm_name)
    , num_slots_(num_slots)
    , total_size_(calculateShmSize(num_slots))
    , fd_(-1)
    , base_ptr_(nullptr)
    , we_created_(false)
{
    if (num_slots > MAX_CAMERA_SLOTS) {
        LOG_ERROR("Requested %u slots exceeds maximum %u", num_slots, MAX_CAMERA_SLOTS);
    }
}

ShmManager::~ShmManager() {
    close();
}

bool ShmManager::open(bool create_new) {
    if (base_ptr_ != nullptr) {
        LOG_WARN("SHM already open, closing first");
        close();
    }

    LOG_INFO("Opening shared memory: name=%s, slots=%u, size=%.2f MB",
             shm_name_.c_str(), num_slots_, total_size_ / (1024.0 * 1024.0));

    if (create_new) {
        // Try exclusive creation first (race-free)
        fd_ = shm_open(shm_name_.c_str(), O_RDWR | O_CREAT | O_EXCL, 0666);
        if (fd_ >= 0) {
            we_created_ = true;
            LOG_INFO("Created new shared memory segment");
        } else if (errno == EEXIST) {
            // Already exists — open it
            LOG_INFO("SHM already exists, opening existing");
            fd_ = shm_open(shm_name_.c_str(), O_RDWR, 0666);
            we_created_ = false;
        }
    } else {
        fd_ = shm_open(shm_name_.c_str(), O_RDWR, 0666);
        we_created_ = false;
    }

    if (fd_ < 0) {
        LOG_ERROR("shm_open failed for '%s': %s", shm_name_.c_str(), strerror(errno));
        return false;
    }

    // If we created it, set the size
    if (we_created_) {
        if (ftruncate(fd_, static_cast<off_t>(total_size_)) < 0) {
            LOG_ERROR("ftruncate failed: %s", strerror(errno));
            ::close(fd_);
            fd_ = -1;
            shm_unlink(shm_name_.c_str());
            return false;
        }
    } else {
        // Verify size of existing SHM
        struct stat st;
        if (fstat(fd_, &st) < 0) {
            LOG_ERROR("fstat failed: %s", strerror(errno));
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        if (static_cast<size_t>(st.st_size) < total_size_) {
            LOG_ERROR("Existing SHM too small: %ld bytes, need %zu bytes",
                      st.st_size, total_size_);
            ::close(fd_);
            fd_ = -1;
            return false;
        }
    }

    // Memory-map the segment
    base_ptr_ = mmap(nullptr, total_size_,
                     PROT_READ | PROT_WRITE,
                     MAP_SHARED,
                     fd_, 0);

    if (base_ptr_ == MAP_FAILED) {
        LOG_ERROR("mmap failed: %s", strerror(errno));
        base_ptr_ = nullptr;
        ::close(fd_);
        fd_ = -1;
        return false;
    }

    // Close fd — mmap holds its own reference, fd is no longer needed
    ::close(fd_);
    fd_ = -1;

    // Initialize or validate header
    if (we_created_) {
        initializeHeader();
        LOG_INFO("Initialized SHM header: magic=0x%lX, version=%u, slots=%u",
                 SHM_MAGIC_NUMBER, SHM_VERSION, num_slots_);
    } else {
        // Validate existing header
        auto* header = getGlobalHeader();
        if (header->magic_number != SHM_MAGIC_NUMBER) {
            LOG_ERROR("SHM magic number mismatch: expected 0x%lX, got 0x%lX",
                      SHM_MAGIC_NUMBER, header->magic_number);
            close();
            return false;
        }
        if (header->version != SHM_VERSION) {
            LOG_ERROR("SHM version mismatch: expected %u, got %u",
                      SHM_VERSION, header->version);
            close();
            return false;
        }
        LOG_INFO("Validated existing SHM: slots=%u, created=%ld",
                 header->num_camera_slots, header->creation_timestamp_us);
    }

    return true;
}

void ShmManager::close() {
    if (base_ptr_ != nullptr) {
        munmap(base_ptr_, total_size_);
        base_ptr_ = nullptr;
        LOG_INFO("Unmapped shared memory");
    }
    // Note: we intentionally do NOT shm_unlink here.
    // The orchestrator (Python) manages the SHM lifecycle.
}

void ShmManager::initializeHeader() {
    // Zero the entire segment
    memset(base_ptr_, 0, total_size_);

    auto* header = getGlobalHeader();
    header->magic_number          = SHM_MAGIC_NUMBER;
    header->version               = SHM_VERSION;
    header->num_camera_slots      = num_slots_;
    header->frame_width           = FRAME_WIDTH;
    header->frame_height          = FRAME_HEIGHT;
    header->creation_timestamp_us = static_cast<uint64_t>(getCurrentTimestampUs());

    // Mark all slots as inactive
    for (uint32_t i = 0; i < num_slots_; i++) {
        auto* slot = getCameraSlot(i);
        slot->header.camera_id     = i;
        slot->header.status        = CAMERA_INACTIVE;
        slot->header.active_buffer = 0;
        slot->header.write_sequence = 0;  // Even = stable
    }
}

ShmGlobalHeader* ShmManager::getGlobalHeader() {
    return reinterpret_cast<ShmGlobalHeader*>(base_ptr_);
}

CameraSlot* ShmManager::getCameraSlot(uint32_t slot_index) {
    if (slot_index >= num_slots_) {
        LOG_ERROR("Slot index %u out of range (max %u)", slot_index, num_slots_);
        return nullptr;
    }
    auto* base = static_cast<uint8_t*>(base_ptr_);
    return reinterpret_cast<CameraSlot*>(base + cameraSlotOffset(slot_index));
}