#include "jetson_visdrone/mjpeg_capture.hpp"
#include "jetson_visdrone/execution_trace.hpp"

#include <fcntl.h>
#include <linux/videodev2.h>
#include <opencv2/imgcodecs.hpp>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <system_error>

namespace jetson_visdrone {
namespace {
int callIoctl(int fd, unsigned long request, void *value) {
    int result;
    do {
        result = ioctl(fd, request, value);
    } while (result < 0 && errno == EINTR);
    return result;
}

void checkedIoctl(int fd, unsigned long request, void *value, const char *name) {
    if (callIoctl(fd, request, value) < 0)
        throw std::system_error(errno, std::generic_category(), name);
}

void appendNumber(std::vector<std::uint8_t> &bytes, std::uint64_t number, unsigned count) {
    for (unsigned i = count; i; --i)
        bytes.push_back(number >> ((i - 1) * 8));
}

std::uint64_t readNumber(const std::uint8_t *bytes, unsigned count) {
    std::uint64_t value = 0;
    for (unsigned i = 0; i < count; ++i)
        value = (value << 8) | bytes[i];
    return value;
}
} // namespace

std::vector<std::uint8_t> tagMjpeg(const std::vector<std::uint8_t> &jpeg,
                                   const MjpegSourceTag &tag) {
    if (jpeg.size() < 2 || jpeg[0] != 0xff || jpeg[1] != 0xd8)
        throw std::runtime_error("Simulation input is not JPEG");
    std::vector<std::uint8_t> result{0xff, 0xd8, 0xff, 0xef, 0, 30};
    result.reserve(jpeg.size() + 32);
    const std::string signature = "JVUVC001";
    result.insert(result.end(), signature.begin(), signature.end());
    appendNumber(result, tag.stream_id, 4);
    appendNumber(result, tag.frame_id, 8);
    appendNumber(result, tag.released_raw_ns, 8);
    result.insert(result.end(), jpeg.begin() + 2, jpeg.end());
    return result;
}

std::optional<MjpegSourceTag> mjpegSourceTag(const std::vector<std::uint8_t> &jpeg) {
    // Our sender inserts this segment immediately after SOI. Ordinary camera
    // JPEGs are intentionally not interpreted as simulation metadata.
    if (jpeg.size() < 34 || jpeg[0] != 0xff || jpeg[1] != 0xd8 || jpeg[2] != 0xff ||
        jpeg[3] != 0xef || jpeg[4] != 0 || jpeg[5] != 30 ||
        std::memcmp(jpeg.data() + 6, "JVUVC001", 8) != 0)
        return std::nullopt;
    return MjpegSourceTag{static_cast<std::uint32_t>(readNumber(jpeg.data() + 14, 4)),
                          readNumber(jpeg.data() + 18, 8),
                          static_cast<std::int64_t>(readNumber(jpeg.data() + 26, 8))};
}

struct MjpegCapture::Impl {
    struct Mapping {
        void *address = MAP_FAILED;
        std::size_t length = 0;
    };
    int fd = -1;
    bool streaming = false;
    std::uint64_t captures = 0;
    MjpegFormat negotiated;
    std::vector<Mapping> buffers;

    ~Impl() {
        if (streaming) {
            auto type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
            callIoctl(fd, VIDIOC_STREAMOFF, &type);
        }
        for (const auto &buffer : buffers)
            if (buffer.address != MAP_FAILED)
                munmap(buffer.address, buffer.length);
        if (fd >= 0)
            close(fd);
    }
};

MjpegCapture::MjpegCapture(const std::string &device, unsigned requested_fps)
    : impl_(std::make_unique<Impl>()) {
    auto &state = *impl_;
    state.fd = open(device.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (state.fd < 0)
        throw std::system_error(errno, std::generic_category(), device);

    v4l2_capability capabilities{};
    checkedIoctl(state.fd, VIDIOC_QUERYCAP, &capabilities, "VIDIOC_QUERYCAP");
    auto caps = (capabilities.capabilities & V4L2_CAP_DEVICE_CAPS) ? capabilities.device_caps
                                                                   : capabilities.capabilities;
    if (!(caps & V4L2_CAP_VIDEO_CAPTURE) || !(caps & V4L2_CAP_STREAMING))
        throw std::runtime_error(
            "Device must provide single-plane streaming capture; start loopback sender first");

    v4l2_format format{};
    format.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    format.fmt.pix.width = 1280;
    format.fmt.pix.height = 720;
    format.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    format.fmt.pix.field = V4L2_FIELD_NONE;
    checkedIoctl(state.fd, VIDIOC_S_FMT, &format, "VIDIOC_S_FMT MJPG");
    if (format.fmt.pix.pixelformat != V4L2_PIX_FMT_MJPEG || format.fmt.pix.width != 1280 ||
        format.fmt.pix.height != 720)
        throw std::runtime_error("Device did not negotiate 1280x720 MJPG");
    auto &actual = state.negotiated;
    actual.width = format.fmt.pix.width;
    actual.height = format.fmt.pix.height;
    actual.size_image = format.fmt.pix.sizeimage;
    actual.requested_fps = requested_fps;

    // Some devices cannot set a frame interval. Keep their actual returned
    // interval (or mark it unavailable), rather than pretending they run at 24 Hz.
    v4l2_streamparm parameters{};
    parameters.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (callIoctl(state.fd, VIDIOC_G_PARM, &parameters) == 0) {
        if (parameters.parm.capture.capability & V4L2_CAP_TIMEPERFRAME) {
            parameters.parm.capture.timeperframe = {1, requested_fps};
            checkedIoctl(state.fd, VIDIOC_S_PARM, &parameters, "VIDIOC_S_PARM");
        }
        actual.interval_numerator = parameters.parm.capture.timeperframe.numerator;
        actual.interval_denominator = parameters.parm.capture.timeperframe.denominator;
        actual.frame_interval_supported = actual.interval_numerator && actual.interval_denominator;
    } else if (errno != EINVAL && errno != ENOTTY) {
        throw std::system_error(errno, std::generic_category(), "VIDIOC_G_PARM");
    }

    v4l2_requestbuffers request{};
    request.count = 4;
    request.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    request.memory = V4L2_MEMORY_MMAP;
    checkedIoctl(state.fd, VIDIOC_REQBUFS, &request, "VIDIOC_REQBUFS");
    if (!request.count)
        throw std::runtime_error("Device allocated no capture buffers");
    actual.buffer_count = request.count;
    state.buffers.resize(request.count);
    for (unsigned i = 0; i < request.count; ++i) {
        v4l2_buffer buffer{};
        buffer.type = request.type;
        buffer.memory = request.memory;
        buffer.index = i;
        checkedIoctl(state.fd, VIDIOC_QUERYBUF, &buffer, "VIDIOC_QUERYBUF");
        auto &mapped = state.buffers[i];
        mapped.length = buffer.length;
        mapped.address = mmap(nullptr, buffer.length, PROT_READ | PROT_WRITE, MAP_SHARED, state.fd,
                              buffer.m.offset);
        if (mapped.address == MAP_FAILED)
            throw std::system_error(errno, std::generic_category(), "mmap capture");
        checkedIoctl(state.fd, VIDIOC_QBUF, &buffer, "VIDIOC_QBUF initial");
    }
    auto type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    checkedIoctl(state.fd, VIDIOC_STREAMON, &type, "VIDIOC_STREAMON");
    state.streaming = true;
}

MjpegCapture::~MjpegCapture() = default;
const MjpegFormat &MjpegCapture::format() const {
    return impl_->negotiated;
}

bool MjpegCapture::read(MjpegPacket &packet, unsigned timeout_ms) {
    pollfd descriptor{impl_->fd, POLLIN, 0};
    int ready = poll(&descriptor, 1, static_cast<int>(timeout_ms));
    if (ready == 0 || (ready < 0 && errno == EINTR))
        return false;
    if (ready < 0)
        throw std::system_error(errno, std::generic_category(), "poll capture");
    if (descriptor.revents & (POLLERR | POLLHUP | POLLNVAL))
        throw std::runtime_error("V4L2 device disconnected or capture failed");

    v4l2_buffer buffer{};
    buffer.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buffer.memory = V4L2_MEMORY_MMAP;
    if (callIoctl(impl_->fd, VIDIOC_DQBUF, &buffer) < 0) {
        if (errno == EAGAIN)
            return false;
        throw std::system_error(errno, std::generic_category(), "VIDIOC_DQBUF");
    }
    packet.received_raw_ns = videoMonotonicRawNs();

    // Return the kernel buffer even if copying fails. Only owned JPEG bytes
    // leave this function, so software decode cannot hold up buffer recycling.
    try {
        const auto &mapped = impl_->buffers.at(buffer.index);
        if (buffer.bytesused > mapped.length)
            throw std::runtime_error("Invalid MJPEG bytesused");
        const auto *bytes = static_cast<const std::uint8_t *>(mapped.address);
        packet.jpeg.assign(bytes, bytes + buffer.bytesused);
        packet.capture_id = impl_->captures++;
        packet.sequence = buffer.sequence;
        packet.flags = buffer.flags;
        packet.driver_timestamp_ns =
            static_cast<std::int64_t>(buffer.timestamp.tv_sec) * 1000000000LL +
            buffer.timestamp.tv_usec * 1000LL;
    } catch (...) {
        callIoctl(impl_->fd, VIDIOC_QBUF, &buffer);
        throw;
    }
    checkedIoctl(impl_->fd, VIDIOC_QBUF, &buffer, "VIDIOC_QBUF recycle");
    packet.ready_raw_ns = videoMonotonicRawNs();
    return true;
}

DecodedVideoFrame decodeMjpeg(const MjpegPacket &packet, bool direct_owned) {
    DecodedVideoFrame frame;
    frame.frame_id = packet.capture_id;
    frame.read_begin_ns = packet.received_raw_ns;
    frame.scheduled_release_ns = packet.received_raw_ns;
    frame.decoder_submit_ns = videoMonotonicRawNs();
    cv::Mat image;
    {
        ExecutionTraceScope trace(TraceStage::JpegDecode, packet.capture_id);
        if (direct_owned) {
            // Allocation/initialization is included in decode timing. imdecode
            // may reuse this external Mat, but it never owns the vector memory.
            frame.bgr.resize(1280 * 720 * 3);
            image = cv::Mat(720, 1280, CV_8UC3, frame.bgr.data(), 1280 * 3);
            image = cv::imdecode(packet.jpeg, cv::IMREAD_COLOR, &image);
        } else {
            image = cv::imdecode(packet.jpeg, cv::IMREAD_COLOR);
        }
    }
    frame.decoder_output_ns = videoMonotonicRawNs();
    if (image.empty() || image.cols != 1280 || image.rows != 720 || image.type() != CV_8UC3)
        throw std::runtime_error("JPEG did not decode to 1280x720 BGR8");
    if (direct_owned && image.data != frame.bgr.data())
        throw std::runtime_error("JPEG decoder did not retain the supplied owned image storage");

    ExecutionTraceScope copy_trace(TraceStage::BgrCopy, packet.capture_id);
    frame.width = image.cols;
    frame.height = image.rows;
    frame.source_stride_bytes = static_cast<int>(image.step);
    frame.stride_bytes = image.cols * 3;
    if (!direct_owned) {
        frame.bgr.resize(static_cast<std::size_t>(frame.stride_bytes) * frame.height);
        for (int y = 0; y < frame.height; ++y)
            std::memcpy(frame.bgr.data() + y * frame.stride_bytes, image.ptr(y),
                        frame.stride_bytes);
    }
    frame.sample_available_ns = frame.read_end_ns = videoMonotonicRawNs();
    return frame;
}
} // namespace jetson_visdrone
