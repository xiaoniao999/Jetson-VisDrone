#include "jetson_visdrone/nvmm_mjpeg.hpp"
#include "jetson_visdrone/execution_trace.hpp"

#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <gst/gst.h>
#include <gst/video/video.h>
#include <nvbufsurface.h>

#include <atomic>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace jetson_visdrone {
namespace {

constexpr unsigned source_width = 1280;
constexpr unsigned source_height = 720;
constexpr unsigned source_fps = 24;

std::string capsText(GstCaps *caps) {
    gchar *text = gst_caps_to_string(caps);
    std::string result = text ? text : "";
    g_free(text);
    return result;
}

struct NativeFrame {
    GstSample *sample = nullptr;
    GstBuffer *buffer = nullptr; // Owned by sample.
    GstMapInfo descriptor{};
    bool mapped = false;
    NvBufSurface *surface = nullptr;
    std::shared_ptr<void> decoder_lifetime;

    ~NativeFrame() {
        // Release the surface before the last decoder reference can stop its
        // pipeline. The caller already completed any asynchronous device reads.
        if (mapped)
            gst_buffer_unmap(buffer, &descriptor);
        if (sample)
            gst_sample_unref(sample);
    }
};

} // namespace

struct NvmmMjpegDecoder::Impl {
    GstElement *pipeline = nullptr;
    GstElement *source = nullptr;
    GstElement *sink = nullptr;
    GstBus *bus = nullptr;
    GstPad *parser_output = nullptr;
    unsigned timeout_ms = 0;
    std::uint64_t next_request = 0;
    std::atomic<GstClockTime> pending_pts{GST_CLOCK_TIME_NONE};
    std::mutex request_mutex;
    std::mutex error_mutex;
    std::string callback_error;
    std::string output_caps;
    bool failed = false;

    explicit Impl(unsigned timeout) : timeout_ms(timeout) {}

    ~Impl() {
        if (pipeline)
            gst_element_set_state(pipeline, GST_STATE_NULL);
        if (parser_output)
            gst_object_unref(parser_output);
        if (bus)
            gst_object_unref(bus);
        if (sink)
            gst_object_unref(sink);
        if (source)
            gst_object_unref(source);
        if (pipeline)
            gst_object_unref(pipeline);
    }

    void checkError() {
        {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!callback_error.empty())
                throw std::runtime_error(callback_error);
        }
        // Drain all bus messages during normal operation instead of accumulating
        // state notifications for the entire continuous video run.
        while (GstMessage *message = gst_bus_pop(bus)) {
            if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
                GError *error = nullptr;
                gchar *debug = nullptr;
                gst_message_parse_error(message, &error, &debug);
                std::string detail = error ? error->message : "GStreamer decode failure";
                if (debug)
                    detail += std::string("; ") + debug;
                g_clear_error(&error);
                g_free(debug);
                gst_message_unref(message);
                throw std::runtime_error(detail);
            }
            gst_message_unref(message);
        }
    }

    static GstPadProbeReturn restoreRequestPts(GstPad *, GstPadProbeInfo *info,
                                               gpointer opaque) {
        auto &self = *static_cast<Impl *>(opaque);
        GstBuffer *buffer = GST_PAD_PROBE_INFO_BUFFER(info);
        if (!buffer)
            return GST_PAD_PROBE_OK;

        // jpegparse can synthesize a continuous PTS. With one outstanding
        // request, the decoder input must carry that request's unique marker;
        // pull then verifies the marker before associating pixels with metadata.
        const auto pts = self.pending_pts.load(std::memory_order_acquire);
        if (pts == GST_CLOCK_TIME_NONE) {
            std::lock_guard<std::mutex> lock(self.error_mutex);
            self.callback_error = "JPEG parser produced output without an active request";
            return GST_PAD_PROBE_DROP;
        }
        buffer = gst_buffer_make_writable(buffer);
        if (!buffer) {
            std::lock_guard<std::mutex> lock(self.error_mutex);
            self.callback_error = "Cannot attach request identity to parsed JPEG";
            return GST_PAD_PROBE_DROP;
        }
        GST_PAD_PROBE_INFO_DATA(info) = buffer;
        GST_BUFFER_PTS(buffer) = pts;
        GST_BUFFER_DTS(buffer) = GST_CLOCK_TIME_NONE;
        GST_BUFFER_DURATION(buffer) = GST_SECOND / source_fps;
        return GST_PAD_PROBE_OK;
    }

    void start() {
        static std::once_flag initialized;
        std::call_once(initialized, [] { gst_init(nullptr, nullptr); });

        // Only one packet is pushed before waiting for its output. GStreamer
        // queues also have explicit limits; no extra per-frame color conversion
        // is performed for the frames later skipped by the fixed-rate sampler.
        const char *description =
            "appsrc name=encoded is-live=true format=time block=false "
            "max-buffers=1 max-bytes=0 ! "
            "image/jpeg,width=1280,height=720,framerate=24/1 ! "
            "jpegparse name=parser ! nvv4l2decoder mjpeg=1 num-extra-surfaces=4 ! "
            "video/x-raw(memory:NVMM),format=I420,width=1280,height=720 ! "
            "appsink name=decoded sync=false async=false max-buffers=1 "
            "drop=false enable-last-sample=false";
        GError *error = nullptr;
        pipeline = gst_parse_launch(description, &error);
        if (error) {
            const std::string detail = error->message;
            g_clear_error(&error);
            throw std::runtime_error("Cannot create NVMM JPEG pipeline: " + detail);
        }
        if (!pipeline)
            throw std::runtime_error("Cannot create NVMM JPEG pipeline");
        source = gst_bin_get_by_name(GST_BIN(pipeline), "encoded");
        sink = gst_bin_get_by_name(GST_BIN(pipeline), "decoded");
        GstElement *parser = gst_bin_get_by_name(GST_BIN(pipeline), "parser");
        if (!source || !sink || !parser) {
            if (parser)
                gst_object_unref(parser);
            throw std::runtime_error("NVMM JPEG pipeline is missing a required element");
        }
        parser_output = gst_element_get_static_pad(parser, "src");
        gst_object_unref(parser);
        if (!parser_output)
            throw std::runtime_error("JPEG parser has no output pad");
        gst_pad_add_probe(parser_output, GST_PAD_PROBE_TYPE_BUFFER, restoreRequestPts, this,
                          nullptr);
        bus = gst_element_get_bus(pipeline);
        if (gst_element_set_state(pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
            checkError();
            throw std::runtime_error("NVMM JPEG pipeline could not enter PLAYING");
        }
        // Do not wait for preroll here: live appsrc has not received a packet.
        // The first decode (a startup primer in the runner) has a bounded wait.
    }
};

NvmmMjpegDecoder::NvmmMjpegDecoder(unsigned timeout_ms) {
    if (!timeout_ms)
        throw std::invalid_argument("NVMM JPEG decode timeout must be positive");
    auto instance = std::make_shared<Impl>(timeout_ms);
    instance->start();
    impl_ = std::move(instance);
}

NvmmMjpegDecoder::~NvmmMjpegDecoder() = default;

DecodedVideoFrame NvmmMjpegDecoder::decode(const MjpegPacket &packet) {
    std::lock_guard<std::mutex> request(impl_->request_mutex);
    if (impl_->failed)
        throw std::runtime_error("NVMM JPEG decoder failed earlier; stop this source");
    if (packet.jpeg.empty())
        throw std::invalid_argument("Cannot decode an empty JPEG packet");

    DecodedVideoFrame frame;
    frame.frame_id = packet.capture_id;
    frame.read_begin_ns = packet.received_raw_ns;
    frame.scheduled_release_ns = packet.received_raw_ns;
    frame.decoder_submit_ns = videoMonotonicRawNs();
    try {
        ExecutionTraceScope trace(TraceStage::JpegDecode, packet.capture_id);
        impl_->checkError();
        const GstClockTime request_pts = ++impl_->next_request * GST_SECOND / source_fps;
        impl_->pending_pts.store(request_pts, std::memory_order_release);
        GstBuffer *encoded = gst_buffer_new_allocate(nullptr, packet.jpeg.size(), nullptr);
        if (!encoded)
            throw std::bad_alloc();
        if (gst_buffer_fill(encoded, 0, packet.jpeg.data(), packet.jpeg.size()) != packet.jpeg.size()) {
            gst_buffer_unref(encoded);
            throw std::runtime_error("Cannot copy JPEG into decoder-owned storage");
        }
        GST_BUFFER_PTS(encoded) = request_pts;
        GST_BUFFER_DURATION(encoded) = GST_SECOND / source_fps;
        // push_buffer takes ownership even when the flow result is an error.
        if (gst_app_src_push_buffer(GST_APP_SRC(impl_->source), encoded) != GST_FLOW_OK) {
            impl_->checkError();
            throw std::runtime_error("Hardware JPEG decoder rejected its input");
        }

        auto owned = std::make_shared<NativeFrame>();
        owned->decoder_lifetime = impl_;
        owned->sample = gst_app_sink_try_pull_sample(GST_APP_SINK(impl_->sink),
                                                     GstClockTime(impl_->timeout_ms) * GST_MSECOND);
        frame.decoder_output_ns = videoMonotonicRawNs();
        impl_->checkError();
        if (!owned->sample)
            throw std::runtime_error("Timed out waiting for a hardware JPEG decode result");
        owned->buffer = gst_sample_get_buffer(owned->sample);
        if (!owned->buffer || GST_BUFFER_PTS(owned->buffer) != request_pts)
            throw std::runtime_error("Hardware JPEG output does not match its submitted request");
        impl_->pending_pts.store(GST_CLOCK_TIME_NONE, std::memory_order_release);

        GstCaps *caps = gst_sample_get_caps(owned->sample);
        GstVideoInfo video{};
        if (!caps || !gst_video_info_from_caps(&video, caps) ||
            GST_VIDEO_INFO_WIDTH(&video) != source_width ||
            GST_VIDEO_INFO_HEIGHT(&video) != source_height ||
            GST_VIDEO_INFO_FORMAT(&video) != GST_VIDEO_FORMAT_I420 ||
            !gst_caps_features_contains(gst_caps_get_features(caps, 0), "memory:NVMM")) {
            throw std::runtime_error("Hardware JPEG output is not the required NVMM I420 720p surface");
        }
        if (impl_->output_caps.empty())
            impl_->output_caps = capsText(caps);
        if (!gst_buffer_map(owned->buffer, &owned->descriptor, GST_MAP_READ))
            throw std::runtime_error("Cannot map NVMM surface descriptor");
        owned->mapped = true;
        if (owned->descriptor.size < sizeof(NvBufSurface))
            throw std::runtime_error("NVMM output has an incomplete surface descriptor");
        owned->surface = reinterpret_cast<NvBufSurface *>(owned->descriptor.data);
        if (owned->surface->numFilled != 1 || owned->surface->batchSize != 1 ||
            !owned->surface->surfaceList ||
            owned->surface->surfaceList[0].width != source_width ||
            owned->surface->surfaceList[0].height != source_height) {
            throw std::runtime_error("NVMM output has an unexpected surface shape or batch");
        }

        frame.width = source_width;
        frame.height = source_height;
        frame.source_stride_bytes = static_cast<int>(owned->surface->surfaceList[0].pitch);
        // stride_bytes describes packed BGR in the software path. There is no
        // such host image here; users must explicitly consume native_frame.
        frame.stride_bytes = 0;
        frame.native_frame = std::move(owned);
        frame.sample_available_ns = frame.read_end_ns = videoMonotonicRawNs();
        return frame;
    } catch (...) {
        impl_->failed = true;
        throw;
    }
}

void NvmmMjpegDecoder::warmup(const MjpegPacket &packet) {
    (void)decode(packet);
}

const std::string &NvmmMjpegDecoder::outputCaps() const {
    return impl_->output_caps;
}

NvBufSurface *nvmmFrameSurface(const DecodedVideoFrame &frame) {
    if (!frame.native_frame)
        throw std::invalid_argument("Frame has no hardware decode surface");
    const auto owned = std::static_pointer_cast<NativeFrame>(frame.native_frame);
    return owned->surface;
}

} // namespace jetson_visdrone
