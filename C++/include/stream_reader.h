#pragma once

/*
 * StreamReader — single RTSP stream ingest + decode + frame-skip + scale
 *
 * Responsibilities:
 *   - Connect to RTSP stream via FFmpeg
 *   - Read ALL packets continuously (keeps TCP connection alive)
 *   - Decode ALL video frames (maintains H.264/H.265 decoder state)
 *   - Apply frame-skip: only scale+output every Nth decoded frame
 *   - Convert YUV → RGB24 and resize to target dimensions via sws_scale
 *
 * What this class does NOT do:
 *   - Shared memory (that's CameraWorkerManager's job)
 *   - Reconnection logic (caller handles that)
 *   - Threading (one instance per thread, not thread-safe)
 *
 * Frame-skip rationale:
 *   We MUST read every packet to prevent RTSP TCP buffer overflow.
 *   We MUST decode every frame to maintain P/B-frame reference chains.
 *   But we only need to do the EXPENSIVE sws_scale on the frames we keep.
 *   Skipping the scale step saves ~60-70% of per-frame CPU cost.
 */

#include <string>
#include <cstdint>

// Forward declarations — keeps FFmpeg headers out of our public interface
struct AVFormatContext;
struct AVCodecContext;
struct SwsContext;
struct AVFrame;
struct AVPacket;

// ─── Stream Statistics ───────────────────────────────────────────

struct StreamStats {
    uint64_t packets_read   = 0;  // video packets read from RTSP
    uint64_t frames_decoded = 0;  // video frames successfully decoded
    uint64_t frames_output  = 0;  // frames that passed skip filter + scaled
    uint64_t decode_errors  = 0;  // decode failures (corrupted packets, etc.)
    uint64_t read_errors    = 0;  // packet read failures
};

// ─── StreamReader ────────────────────────────────────────────────

class StreamReader {
public:
    /**
     * @param camera_id     Unique ID (for logging only, not used for SHM)
     * @param rtsp_url      Full RTSP URL including credentials
     * @param source_fps    Expected source FPS, 0 = auto-detect from stream
     * @param target_fps    Desired output FPS after frame-skip (e.g. 3)
     * @param output_width  Target frame width (e.g. 640)
     * @param output_height Target frame height (e.g. 640)
     */
    StreamReader(uint32_t camera_id,
                 const std::string& rtsp_url,
                 uint32_t source_fps,
                 uint32_t target_fps,
                 int output_width,
                 int output_height);
    ~StreamReader();

    // Non-copyable, non-movable (owns FFmpeg resources)
    StreamReader(const StreamReader&) = delete;
    StreamReader& operator=(const StreamReader&) = delete;

    /// Open RTSP stream, initialize decoder + scaler.
    /// Returns false on failure (caller should retry with backoff).
    bool open();

    /// Close stream, release all FFmpeg resources. Safe to call multiple times.
    void close();

    bool isOpen() const { return is_open_; }

    /**
     * Read the next frame that passes the skip filter.
     *
     * Blocks until a processable frame is decoded, or stream errors out.
     * Internally reads ALL packets and decodes ALL frames (maintaining
     * decoder state), but only scales every Nth frame.
     *
     * @param output_buffer        Pre-allocated, >= output_width * output_height * 3 bytes
     * @param capture_timestamp_us Populated with wall-clock capture time (μs since epoch)
     * @return true  — frame read, decoded, scaled, written to output_buffer
     *         false — stream error or disconnect (caller should reconnect)
     */
    bool readFrame(uint8_t* output_buffer, uint64_t& capture_timestamp_us);

    /// Access statistics (same-thread access only, no synchronization needed)
    const StreamStats& getStats() const { return stats_; }

    /// Source stream properties (valid after successful open())
    int    getSourceWidth()  const { return source_width_; }
    int    getSourceHeight() const { return source_height_; }
    double getDetectedFps()  const { return detected_fps_; }
    int    getSkipInterval() const { return skip_interval_; }

private:
    bool initDecoder();
    bool initScaler();
    void cleanup();
    int  calculateSkipInterval() const;

    // ── Configuration (immutable after construction) ──
    uint32_t    camera_id_;
    std::string rtsp_url_;
    uint32_t    source_fps_;     // 0 = auto-detect
    uint32_t    target_fps_;
    int         output_width_;
    int         output_height_;

    // ── FFmpeg contexts (owned, freed in cleanup()) ──
    AVFormatContext* fmt_ctx_       = nullptr;
    AVCodecContext*  codec_ctx_     = nullptr;
    SwsContext*      sws_ctx_       = nullptr;
    AVFrame*         decoded_frame_ = nullptr;
    AVFrame*         scaled_frame_  = nullptr;
    AVPacket*        packet_        = nullptr;
    uint8_t*         scale_buffer_  = nullptr;

    // ── Detected source properties (set in open()) ──
    int    video_stream_idx_ = -1;
    int    source_width_     = 0;
    int    source_height_    = 0;
    double detected_fps_     = 0.0;
    int    skip_interval_    = 1;    // process every Nth decoded frame

    // ── Runtime state ──
    bool     is_open_       = false;
    uint64_t frame_counter_ = 0;    // total decoded frames (for skip logic)

    // ── Statistics ──
    StreamStats stats_;
};