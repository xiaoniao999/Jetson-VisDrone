#pragma once

#include "jetson_visdrone/video_decoder.hpp"

#include <memory>
#include <optional>

namespace jetson_visdrone {

// Simulation-only APP15 metadata. The driver sequence remains a separate ID.
// Both processes must run on the same host: released_raw_ns is CLOCK_MONOTONIC_RAW.
struct MjpegSourceTag {
    std::uint32_t stream_id = 0;
    std::uint64_t frame_id = 0;
    std::int64_t released_raw_ns = 0;
};

std::vector<std::uint8_t> tagMjpeg(const std::vector<std::uint8_t> &jpeg,
                                   const MjpegSourceTag &tag);
std::optional<MjpegSourceTag> mjpegSourceTag(const std::vector<std::uint8_t> &jpeg);

struct MjpegPacket {
    std::uint64_t capture_id = 0;
    std::uint32_t sequence = 0, flags = 0;
    std::int64_t driver_timestamp_ns = 0;
    std::int64_t received_raw_ns = 0;
    std::int64_t ready_raw_ns = 0; // Owned JPEG copied and kernel buffer requeued.
    std::vector<std::uint8_t> jpeg;
};

struct MjpegFormat {
    unsigned width = 0, height = 0, size_image = 0;
    unsigned interval_numerator = 0, interval_denominator = 0;
    unsigned requested_fps = 0, buffer_count = 0;
    bool frame_interval_supported = false;
};

// Single-plane UVC MJPG capture. read() copies compressed bytes and immediately
// requeues the driver's MMAP buffer; JPEG decoding and inference never own DMA memory.
class MjpegCapture {
  public:
    MjpegCapture(const std::string &device, unsigned requested_fps);
    ~MjpegCapture();
    MjpegCapture(const MjpegCapture &) = delete;
    MjpegCapture &operator=(const MjpegCapture &) = delete;

    bool read(MjpegPacket &packet, unsigned timeout_ms = 100);
    const MjpegFormat &format() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Software JPEG -> owned, packed BGR8. No capture timestamp is silently mapped
// onto RAW: receive time is the default age origin, source tags are opt-in upstream.
// direct_owned decodes into the frame's own vector, avoiding the intermediate
// image allocation and BGR copy. The returned frame still owns immutable pixels.
DecodedVideoFrame decodeMjpeg(const MjpegPacket &packet, bool direct_owned = false);

} // namespace jetson_visdrone
