#pragma once

#include "jetson_visdrone/mjpeg_capture.hpp"

#include <memory>
#include <string>

struct NvBufSurface;

namespace jetson_visdrone {

// One hardware decoder per capture worker. The compressed packet is copied into
// GStreamer-owned storage, so neither V4L2 buffers nor packet.jpeg remain borrowed.
// Decoded frames own an NVMM I420 sample through native_frame; bgr stays empty.
class NvmmMjpegDecoder {
  public:
    explicit NvmmMjpegDecoder(unsigned timeout_ms = 2000);
    ~NvmmMjpegDecoder();
    NvmmMjpegDecoder(const NvmmMjpegDecoder &) = delete;
    NvmmMjpegDecoder &operator=(const NvmmMjpegDecoder &) = delete;

    // A single synchronous request is outstanding per decoder. Failure poisons
    // that decoder: callers must stop the stream rather than reuse a timed-out
    // request whose hardware completion could arrive after the next submission.
    DecodedVideoFrame decode(const MjpegPacket &packet);
    void warmup(const MjpegPacket &packet);
    const std::string &outputCaps() const;

  private:
    struct Impl;
    // A returned native frame keeps Impl alive until its sample is released.
    // This prevents teardown from invalidating a still-borrowed decode surface.
    std::shared_ptr<Impl> impl_;
};

// Borrow the batch-size-one surface while retaining frame.native_frame. The
// caller must finish VIC/CUDA reads before releasing that reference. This maps
// only the NvBufSurface descriptor; it does not download image pixels to CPU.
NvBufSurface *nvmmFrameSurface(const DecodedVideoFrame &frame);

} // namespace jetson_visdrone
