#pragma once

#include "jetson_visdrone/video_schedule.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace jetson_visdrone {

enum class VideoDecodeBackend { Jetson, Software };

struct DecodedVideoFrame {
    std::uint64_t frame_id = 0;
    std::int64_t pts_ns = -1;
    std::int64_t duration_ns = -1;
    std::int64_t read_begin_ns = 0;
    std::int64_t read_end_ns = 0;
    std::int64_t scheduled_release_ns = -1;
    std::int64_t decoder_submit_ns = -1;
    std::int64_t decoder_output_ns = -1;
    std::int64_t sample_available_ns = -1;
    int width = 0;
    int height = 0;
    int source_stride_bytes = 0;
    int stride_bytes = 0;
    // Owned packed BGR8. Independent of decoder sample/surface lifetime.
    std::vector<std::uint8_t> bgr;
    // Optional hardware frame owner. Keeps decoder surfaces alive through
    // sampling and preparation; CPU-only users need no NVIDIA SDK types.
    std::shared_ptr<void> native_frame;
};

// One MP4/H.264 source, no dropping, bounded appsink/queue. Optional plan gates
// each AU at decoder input; compressed input may prefetch, decoded frames cannot
// precede their release. read timing alone is wait+copy, NOT decode/E2E.
// Software is an explicit host fallback, never selected automatically.
class VideoDecoder {
public:
    VideoDecoder(const std::string& path, VideoDecodeBackend backend,
                 unsigned timeout_ms = 10000, VideoReleasePlan plan = {}, bool low_latency_no_b_frames = false);
    ~VideoDecoder();
    VideoDecoder(const VideoDecoder&) = delete;
    VideoDecoder& operator=(const VideoDecoder&) = delete;
    // Returns false only at drained EOS; errors/timeouts throw.
    bool read(DecodedVideoFrame& frame);
    const std::string& decoderOutputCaps() const;
    const std::string& applicationCaps() const;
    std::int64_t startTimeNs() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::int64_t videoMonotonicRawNs();

}  // namespace jetson_visdrone
