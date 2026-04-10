#include "stream_reader.h"
#include "logger.h"

extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/error.h>
}

#include <chrono>
#include <cstring>
#include <cmath>
#include <algorithm>

// ─── Helper: FFmpeg error code → string ──────────────────────────

static std::string ffmpegError(int errnum) {
    char buf[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(errnum, buf, sizeof(buf));
    return std::string(buf);
}

// ─── Constructor / Destructor ────────────────────────────────────

StreamReader::StreamReader(uint32_t camera_id,
                           const std::string& rtsp_url,
                           uint32_t source_fps,
                           uint32_t target_fps,
                           int output_width,
                           int output_height)
    : camera_id_(camera_id)
    , rtsp_url_(rtsp_url)
    , source_fps_(source_fps)
    , target_fps_(target_fps)
    , output_width_(output_width)
    , output_height_(output_height)
{
}

StreamReader::~StreamReader() {
    close();
}

// ─── open() ──────────────────────────────────────────────────────

bool StreamReader::open() {
    if (is_open_) {
        close();
    }

    LOG_INFO("Camera %u: opening RTSP stream: %s", camera_id_, rtsp_url_.c_str());

    // ── Step 1: Allocate format context + set RTSP options ──

    fmt_ctx_ = avformat_alloc_context();
    if (!fmt_ctx_) {
        LOG_ERROR("Camera %u: failed to allocate AVFormatContext", camera_id_);
        return false;
    }

    AVDictionary* opts = nullptr;
    av_dict_set(&opts, "rtsp_transport", "tcp",       0);  // TCP for reliability
    av_dict_set(&opts, "stimeout",       "5000000",   0);  // 5s socket timeout (μs)
    av_dict_set(&opts, "timeout",        "5000000",   0);  // 5s I/O timeout
    av_dict_set(&opts, "max_delay",      "500000",    0);  // 500ms max reorder delay
    av_dict_set(&opts, "buffer_size",    "1048576",   0);  // 1MB receive buffer
    av_dict_set(&opts, "fflags",         "nobuffer",  0);  // minimize internal buffering
    av_dict_set(&opts, "flags",          "low_delay", 0);  // favor low latency

    int ret = avformat_open_input(&fmt_ctx_, rtsp_url_.c_str(), nullptr, &opts);
    av_dict_free(&opts);

    if (ret < 0) {
        LOG_ERROR("Camera %u: avformat_open_input failed: %s",
                  camera_id_, ffmpegError(ret).c_str());
        cleanup();
        return false;
    }

    // ── Step 2: Probe stream info ──

    fmt_ctx_->max_analyze_duration = 3 * AV_TIME_BASE;   // 3s max probe
    fmt_ctx_->probesize = 1024 * 1024;                    // 1MB probe

    ret = avformat_find_stream_info(fmt_ctx_, nullptr);
    if (ret < 0) {
        LOG_ERROR("Camera %u: avformat_find_stream_info failed: %s",
                  camera_id_, ffmpegError(ret).c_str());
        cleanup();
        return false;
    }

    // ── Step 3: Init decoder ──

    if (!initDecoder()) {
        cleanup();
        return false;
    }

    // ── Step 4: Init scaler (YUV→RGB + resize) ──

    if (!initScaler()) {
        cleanup();
        return false;
    }

    // ── Step 5: Calculate skip interval ──

    skip_interval_ = calculateSkipInterval();

    // ── Step 6: Allocate reusable packet ──

    packet_ = av_packet_alloc();
    if (!packet_) {
        LOG_ERROR("Camera %u: av_packet_alloc failed", camera_id_);
        cleanup();
        return false;
    }

    // Reset counters for new session
    frame_counter_ = 0;
    stats_ = StreamStats{};

    is_open_ = true;

    LOG_INFO("Camera %u: stream opened | src=%dx%d@%.1ffps | "
             "skip_interval=%d → ~%ufps | codec=%s",
             camera_id_, source_width_, source_height_, detected_fps_,
             skip_interval_, target_fps_,
             avcodec_get_name(codec_ctx_->codec_id));

    return true;
}

// ─── initDecoder() ───────────────────────────────────────────────

bool StreamReader::initDecoder() {
    const AVCodec* codec = nullptr;
    video_stream_idx_ = av_find_best_stream(
        fmt_ctx_, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);

    if (video_stream_idx_ < 0) {
        LOG_ERROR("Camera %u: no video stream found", camera_id_);
        return false;
    }

    if (!codec) {
        LOG_ERROR("Camera %u: no decoder found for codec_id %d",
                  camera_id_,
                  (int)fmt_ctx_->streams[video_stream_idx_]->codecpar->codec_id);
        return false;
    }

    codec_ctx_ = avcodec_alloc_context3(codec);
    if (!codec_ctx_) {
        LOG_ERROR("Camera %u: avcodec_alloc_context3 failed", camera_id_);
        return false;
    }

    AVStream* vstream = fmt_ctx_->streams[video_stream_idx_];

    int ret = avcodec_parameters_to_context(codec_ctx_, vstream->codecpar);
    if (ret < 0) {
        LOG_ERROR("Camera %u: avcodec_parameters_to_context failed: %s",
                  camera_id_, ffmpegError(ret).c_str());
        return false;
    }

    // Decoder threading: 2 threads per stream (slice-based)
    // With 20 cameras per process: 40 decoder threads total, manageable.
    codec_ctx_->thread_count = 2;
    codec_ctx_->thread_type  = FF_THREAD_SLICE;

    // Low-latency decode hints
    codec_ctx_->flags  |= AV_CODEC_FLAG_LOW_DELAY;
    codec_ctx_->flags2 |= AV_CODEC_FLAG2_FAST;

    ret = avcodec_open2(codec_ctx_, codec, nullptr);
    if (ret < 0) {
        LOG_ERROR("Camera %u: avcodec_open2 failed: %s",
                  camera_id_, ffmpegError(ret).c_str());
        return false;
    }

    // Cache source properties
    source_width_  = codec_ctx_->width;
    source_height_ = codec_ctx_->height;

    // Detect source FPS (try multiple methods)
    if (vstream->avg_frame_rate.den > 0 && vstream->avg_frame_rate.num > 0) {
        detected_fps_ = av_q2d(vstream->avg_frame_rate);
    } else if (vstream->r_frame_rate.den > 0 && vstream->r_frame_rate.num > 0) {
        detected_fps_ = av_q2d(vstream->r_frame_rate);
    } else {
        detected_fps_ = 25.0;
        LOG_WARN("Camera %u: could not detect FPS, assuming %.0f",
                 camera_id_, detected_fps_);
    }

    // Sanity clamp
    if (detected_fps_ < 1.0 || detected_fps_ > 120.0) {
        LOG_WARN("Camera %u: suspicious FPS %.1f, clamping to 25",
                 camera_id_, detected_fps_);
        detected_fps_ = 25.0;
    }

    // Allocate reusable decode frame
    decoded_frame_ = av_frame_alloc();
    if (!decoded_frame_) {
        LOG_ERROR("Camera %u: av_frame_alloc (decoded) failed", camera_id_);
        return false;
    }

    return true;
}

// ─── initScaler() ────────────────────────────────────────────────

bool StreamReader::initScaler() {
    scaled_frame_ = av_frame_alloc();
    if (!scaled_frame_) {
        LOG_ERROR("Camera %u: av_frame_alloc (scaled) failed", camera_id_);
        return false;
    }

    int buf_size = av_image_get_buffer_size(
        AV_PIX_FMT_RGB24, output_width_, output_height_, 1);
    if (buf_size < 0) {
        LOG_ERROR("Camera %u: av_image_get_buffer_size failed", camera_id_);
        return false;
    }

    scale_buffer_ = static_cast<uint8_t*>(av_malloc(buf_size));
    if (!scale_buffer_) {
        LOG_ERROR("Camera %u: av_malloc(%d) for scale buffer failed",
                  camera_id_, buf_size);
        return false;
    }

    av_image_fill_arrays(scaled_frame_->data, scaled_frame_->linesize,
                         scale_buffer_, AV_PIX_FMT_RGB24,
                         output_width_, output_height_, 1);

    // SWS_BILINEAR: good speed/quality balance for downscaling
    // (most cameras are 1080p/4K → 640×640)
    sws_ctx_ = sws_getContext(
        source_width_, source_height_, codec_ctx_->pix_fmt,   // source
        output_width_, output_height_, AV_PIX_FMT_RGB24,      // dest
        SWS_BILINEAR, nullptr, nullptr, nullptr);

    if (!sws_ctx_) {
        LOG_ERROR("Camera %u: sws_getContext failed (%dx%d %s → %dx%d RGB24)",
                  camera_id_, source_width_, source_height_,
                  av_get_pix_fmt_name(codec_ctx_->pix_fmt),
                  output_width_, output_height_);
        return false;
    }

    LOG_DEBUG("Camera %u: scaler ready: %dx%d %s → %dx%d RGB24",
              camera_id_, source_width_, source_height_,
              av_get_pix_fmt_name(codec_ctx_->pix_fmt),
              output_width_, output_height_);

    return true;
}

// ─── calculateSkipInterval() ─────────────────────────────────────

int StreamReader::calculateSkipInterval() const {
    // Use configured source_fps, or fall back to detected
    double src = (source_fps_ > 0) ? static_cast<double>(source_fps_) : detected_fps_;

    if (src <= 0.0 || target_fps_ == 0) {
        return 1;  // can't calculate, process every frame
    }

    int interval = static_cast<int>(std::round(src / static_cast<double>(target_fps_)));
    return std::max(interval, 1);
}

// ─── readFrame() — the main decode loop ──────────────────────────
/*
 * Strategy:
 *   1. Read ALL packets from RTSP (keeps connection alive)
 *   2. Send ALL video packets to decoder (maintains reference frame state)
 *   3. Receive decoded frames; only scale+output every Nth one
 *   4. The scale step is the expensive part we skip (saves ~60-70% CPU)
 */

bool StreamReader::readFrame(uint8_t* output_buffer,
                             uint64_t& capture_timestamp_us) {
    if (!is_open_) return false;

    while (true) {
        // ── Read next packet ──
        int ret = av_read_frame(fmt_ctx_, packet_);

        if (ret < 0) {
            if (ret == AVERROR(EAGAIN)) continue;

            if (ret == AVERROR_EOF) {
                LOG_WARN("Camera %u: stream EOF", camera_id_);
            } else {
                LOG_ERROR("Camera %u: av_read_frame error: %s",
                          camera_id_, ffmpegError(ret).c_str());
                stats_.read_errors++;
            }
            return false;  // caller should reconnect
        }

        // Skip non-video packets (audio, data, subtitles)
        if (packet_->stream_index != video_stream_idx_) {
            av_packet_unref(packet_);
            continue;
        }

        stats_.packets_read++;

        // ── Send packet to decoder ──
        // We send EVERY video packet to maintain decoder state.
        // H.264/H.265 P-frames depend on previously decoded reference frames.
        ret = avcodec_send_packet(codec_ctx_, packet_);
        av_packet_unref(packet_);

        if (ret < 0) {
            if (ret == AVERROR(EAGAIN)) {
                // Decoder buffer full — receive_frame below will drain it
            } else if (ret == AVERROR_INVALIDDATA) {
                LOG_DEBUG("Camera %u: corrupted packet skipped", camera_id_);
                stats_.decode_errors++;
                continue;
            } else if (ret == AVERROR_EOF) {
                return false;
            } else {
                LOG_WARN("Camera %u: avcodec_send_packet error: %s",
                         camera_id_, ffmpegError(ret).c_str());
                stats_.decode_errors++;
                continue;
            }
        }

        // ── Receive decoded frames ──
        // One packet may produce 0+ frames (B-frame reordering)
        while (true) {
            ret = avcodec_receive_frame(codec_ctx_, decoded_frame_);

            if (ret == AVERROR(EAGAIN)) break;   // need more packets
            if (ret == AVERROR_EOF)     return false;
            if (ret < 0) {
                LOG_WARN("Camera %u: avcodec_receive_frame error: %s",
                         camera_id_, ffmpegError(ret).c_str());
                stats_.decode_errors++;
                break;
            }

            // Successfully decoded a frame
            frame_counter_++;
            stats_.frames_decoded++;

            // ── Frame skip decision ──
            if ((frame_counter_ % skip_interval_) != 0) {
                av_frame_unref(decoded_frame_);
                continue;  // skip this frame (decoded but not scaled)
            }

            // ════════════════════════════════════════════════
            //  THIS FRAME PASSES THE FILTER — scale + output
            // ════════════════════════════════════════════════

            // Capture timestamp: wall-clock time when we process this frame
            auto now = std::chrono::system_clock::now();
            capture_timestamp_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    now.time_since_epoch()
                ).count()
            );

            // ── sws_scale: YUV→RGB + resize ──
            sws_scale(sws_ctx_,
                      decoded_frame_->data,
                      decoded_frame_->linesize,
                      0, source_height_,
                      scaled_frame_->data,
                      scaled_frame_->linesize);

            // ── Copy to output buffer (strip any stride padding) ──
            const int row_bytes = output_width_ * 3;

            if (scaled_frame_->linesize[0] == row_bytes) {
                // No padding — single fast copy
                std::memcpy(output_buffer, scaled_frame_->data[0],
                            static_cast<size_t>(row_bytes) * output_height_);
            } else {
                // Stride padding present — copy row by row
                for (int y = 0; y < output_height_; y++) {
                    std::memcpy(
                        output_buffer + y * row_bytes,
                        scaled_frame_->data[0] + y * scaled_frame_->linesize[0],
                        row_bytes);
                }
            }

            av_frame_unref(decoded_frame_);
            stats_.frames_output++;
            return true;  // frame delivered
        }
    }
}

// ─── close() / cleanup() ─────────────────────────────────────────

void StreamReader::close() {
    if (is_open_) {
        LOG_DEBUG("Camera %u: closing stream reader", camera_id_);
    }
    cleanup();
    is_open_ = false;
}

void StreamReader::cleanup() {
    if (packet_)        { av_packet_free(&packet_);         packet_        = nullptr; }
    if (sws_ctx_)       { sws_freeContext(sws_ctx_);        sws_ctx_       = nullptr; }
    if (scaled_frame_)  { av_frame_free(&scaled_frame_);    scaled_frame_  = nullptr; }
    if (scale_buffer_)  { av_free(scale_buffer_);           scale_buffer_  = nullptr; }
    if (decoded_frame_) { av_frame_free(&decoded_frame_);   decoded_frame_ = nullptr; }
    if (codec_ctx_)     { avcodec_free_context(&codec_ctx_); codec_ctx_    = nullptr; }
    if (fmt_ctx_)       { avformat_close_input(&fmt_ctx_);   fmt_ctx_      = nullptr; }

    video_stream_idx_ = -1;
    source_width_  = 0;
    source_height_ = 0;
    detected_fps_  = 0.0;
}