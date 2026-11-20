#include "jetson_visdrone/video_decoder.hpp"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <cstring>
#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <stdexcept>
#include <time.h>

namespace jetson_visdrone {
namespace {
std::string capsText(GstCaps* caps) {
    if (!caps) return {};
    gchar* text = gst_caps_to_string(caps);
    std::string result = text ? text : "";
    g_free(text);
    return result;
}

struct Sample {
    GstSample* value;
    ~Sample() { if (value) gst_sample_unref(value); }
};

struct MappedFrame {
    GstVideoFrame frame{};
    bool mapped = false;
    ~MappedFrame() { if (mapped) gst_video_frame_unmap(&frame); }
};
}  // namespace

std::int64_t videoMonotonicRawNs() {
    timespec value{};
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &value) != 0)
        throw std::runtime_error("CLOCK_MONOTONIC_RAW failed");
    return static_cast<std::int64_t>(value.tv_sec) * 1000000000LL + value.tv_nsec;
}

struct VideoDecoder::Impl {
    GstElement* pipeline = nullptr;
    GstElement* sink = nullptr;
    GstElement* decoder = nullptr;
    GstBus* bus = nullptr;
    unsigned timeout_ms;
    std::uint64_t frame_id = 0;
    std::int64_t previous_pts = -1;
    std::int64_t start_ns = 0;
    std::string decoder_caps;
    std::string app_caps;
    VideoReleasePlan plan;
    GstPad* input_pad = nullptr;
    GstPad* output_pad = nullptr;
    std::mutex timing_mutex;
    std::condition_variable wake;
    bool stopping = false;
    std::string schedule_error;
    std::uint64_t submitted = 0;
    bool prefix_eos_sent = false;
    struct FrameTimes {
        std::int64_t scheduled = -1, submitted = -1, decoded = -1;
    };
    std::map<std::int64_t, FrameTimes> times;

    explicit Impl(unsigned timeout, VideoReleasePlan schedule) : timeout_ms(timeout), plan(schedule) {}
    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(timing_mutex);
            stopping = true;
        }
        wake.notify_all();
        if (pipeline) gst_element_set_state(pipeline, GST_STATE_NULL);
        if (input_pad) gst_object_unref(input_pad);
        if (output_pad) gst_object_unref(output_pad);
        if (bus) gst_object_unref(bus);
        if (decoder) gst_object_unref(decoder);
        if (sink) gst_object_unref(sink);
        if (pipeline) gst_object_unref(pipeline);
    }

    void checkError() {
        {
            std::lock_guard<std::mutex> lock(timing_mutex);
            if (!schedule_error.empty()) throw std::runtime_error(schedule_error);
        }
        // Drain bus messages to prevent unbounded accumulation on long runs.
        while (GstMessage* message = gst_bus_pop(bus)) {
            if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
                GError* error = nullptr;
                gchar* detail = nullptr;
                gst_message_parse_error(message, &error, &detail);
                std::string reason = error ? error->message : "GStreamer error";
                if (detail) reason += std::string("; ") + detail;
                g_clear_error(&error);
                g_free(detail);
                gst_message_unref(message);
                throw std::runtime_error(reason);
            }
            gst_message_unref(message);
        }
    }

    static GstPadProbeReturn inputProbe(GstPad* pad, GstPadProbeInfo* info, gpointer userdata) {
        auto& self = *static_cast<Impl*>(userdata);
        try {
            GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
            std::unique_lock<std::mutex> lock(self.timing_mutex);
            if (self.stopping || !self.schedule_error.empty()) return GST_PAD_PROBE_DROP;
            // A declared prefix is an input scope, not overload-driven dropping.
            // Send EOS after its final accepted AU so codec-internal delayed frames
            // are drained; simply holding the next AU can deadlock a frame-threaded decoder.
            if (self.submitted == self.plan.frames) {
                if (self.prefix_eos_sent) return GST_PAD_PROBE_DROP;
                self.prefix_eos_sent = true;
                lock.unlock();  // EOS may synchronously invoke outputProbe.
                if (!gst_pad_send_event(pad, gst_event_new_eos()))
                    throw std::runtime_error("Cannot drain declared video prefix");
                return GST_PAD_PROBE_DROP;
            }
            if (!buffer || !GST_BUFFER_PTS_IS_VALID(buffer))
                throw std::runtime_error("Scheduled H264 AU is missing PTS");
            const auto pts = static_cast<std::int64_t>(GST_BUFFER_PTS(buffer));
            const auto expected = self.plan.offsetNs(self.submitted);
            if (pts < expected - 1 || pts > expected + 1)
                throw std::runtime_error("H264 AU PTS does not match declared release grid");
            const auto scheduled = self.plan.releaseNs(self.submitted);
            while (!self.stopping) {
                const auto remaining = scheduled - videoMonotonicRawNs();
                if (remaining <= 0) break;
                // wait_for uses its native monotonic clock; always re-evaluate RAW
                // before release, including early/spurious wakeups and cancellation.
                self.wake.wait_for(lock, std::chrono::nanoseconds(
                    std::min<std::int64_t>(remaining, 20000000LL)));
            }
            if (self.stopping) return GST_PAD_PROBE_DROP;
            self.times.emplace(pts, FrameTimes{scheduled, videoMonotonicRawNs(), -1});
            ++self.submitted;
            return GST_PAD_PROBE_OK;
        } catch (const std::exception& error) {
            std::lock_guard<std::mutex> lock(self.timing_mutex);
            self.schedule_error = error.what();
            return GST_PAD_PROBE_DROP;
        }
    }

    static GstPadProbeReturn outputProbe(GstPad*, GstPadProbeInfo* info, gpointer userdata) {
        auto& self = *static_cast<Impl*>(userdata);
        try {
            GstBuffer* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
            if (!buffer || !GST_BUFFER_PTS_IS_VALID(buffer))
                throw std::runtime_error("Scheduled decoder output is missing PTS");
            const auto now = videoMonotonicRawNs();
            std::lock_guard<std::mutex> lock(self.timing_mutex);
            auto it = self.times.find(static_cast<std::int64_t>(GST_BUFFER_PTS(buffer)));
            if (it == self.times.end() || it->second.decoded != -1)
                throw std::runtime_error("Missing or duplicate scheduled decoder output");
            it->second.decoded = now;
            return GST_PAD_PROBE_OK;
        } catch (const std::exception& error) {
            std::lock_guard<std::mutex> lock(self.timing_mutex);
            self.schedule_error = error.what();
            return GST_PAD_PROBE_DROP;
        }
    }
};

VideoDecoder::VideoDecoder(const std::string& path, VideoDecodeBackend backend,
                           unsigned timeout_ms, VideoReleasePlan plan, bool low_latency_no_b_frames)
    : impl_(std::make_unique<Impl>(timeout_ms, plan)) {
    if (path.empty() || !timeout_ms) throw std::invalid_argument("Path and timeout are required");
    if (plan.enabled() && !plan.frames) throw std::invalid_argument("Release plan needs a frame count");
    if (plan.enabled()) plan.releaseNs(plan.frames);
    static std::once_flag init;
    std::call_once(init, [] {
        GError* error = nullptr;
        if (!gst_init_check(nullptr, nullptr, &error)) {
            std::string reason = error ? error->message : "GStreamer init failed";
            g_clear_error(&error);
            throw std::runtime_error(reason);
        }
    });
    const char* decode = backend == VideoDecodeBackend::Jetson
        ? "nvv4l2decoder name=decoder ! video/x-raw(memory:NVMM),format=NV12 ! "
          "nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! "
        : "avdec_h264 name=decoder ! videoconvert ! ";
    // Set source path separately: filenames cannot inject pipeline elements.
    std::string pipeline = "filesrc name=source ! qtdemux ! h264parse ! "
        "video/x-h264,stream-format=byte-stream,alignment=au ! "
        "queue max-size-buffers=2 max-size-bytes=0 max-size-time=0 ! ";
    pipeline += decode;
    pipeline += "video/x-raw,format=BGR ! appsink name=frames sync=false "
                "max-buffers=2 drop=false enable-last-sample=false wait-on-eos=false";
    GError* error = nullptr;
    impl_->pipeline = gst_parse_launch(pipeline.c_str(), &error);
    if (error || !impl_->pipeline) {
        std::string reason = error ? error->message : "Pipeline creation failed";
        g_clear_error(&error);
        throw std::runtime_error(reason);
    }
    GstElement* source = gst_bin_get_by_name(GST_BIN(impl_->pipeline), "source");
    impl_->sink = gst_bin_get_by_name(GST_BIN(impl_->pipeline), "frames");
    impl_->decoder = gst_bin_get_by_name(GST_BIN(impl_->pipeline), "decoder");
    if(low_latency_no_b_frames) {
        const char* property=backend==VideoDecodeBackend::Jetson ? "disable-dpb" : "max-threads";
        if(!g_object_class_find_property(G_OBJECT_GET_CLASS(impl_->decoder),property))
            throw std::runtime_error(std::string("Missing explicit low-latency decoder property: ")+property);
        if(backend==VideoDecodeBackend::Jetson) g_object_set(impl_->decoder,property,TRUE,nullptr);
        else g_object_set(impl_->decoder,property,1,nullptr);
    }
    impl_->bus = gst_element_get_bus(impl_->pipeline);
    g_object_set(source, "location", path.c_str(), nullptr);
    gst_object_unref(source);
    if (plan.enabled()) {
        impl_->input_pad = gst_element_get_static_pad(impl_->decoder, "sink");
        impl_->output_pad = gst_element_get_static_pad(impl_->decoder, "src");
        gst_pad_add_probe(impl_->input_pad, GST_PAD_PROBE_TYPE_BUFFER, Impl::inputProbe, impl_.get(), nullptr);
        gst_pad_add_probe(impl_->output_pad, GST_PAD_PROBE_TYPE_BUFFER, Impl::outputProbe, impl_.get(), nullptr);
    }
    impl_->start_ns = videoMonotonicRawNs();
    if (gst_element_set_state(impl_->pipeline, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
        impl_->checkError();
        throw std::runtime_error("Pipeline failed to start");
    }
}

VideoDecoder::~VideoDecoder() = default;

bool VideoDecoder::read(DecodedVideoFrame& output) {
    const auto begin = videoMonotonicRawNs();
    impl_->checkError();
    Sample sample{gst_app_sink_try_pull_sample(GST_APP_SINK(impl_->sink),
                                              impl_->timeout_ms * GST_MSECOND)};
    const auto sample_available = videoMonotonicRawNs();
    impl_->checkError();
    if (!sample.value) {
        if (gst_app_sink_is_eos(GST_APP_SINK(impl_->sink))) return false;
        throw std::runtime_error("Timed out waiting for decoded frame (not EOS)");
    }
    GstCaps* caps = gst_sample_get_caps(sample.value);
    GstVideoInfo info;
    gst_video_info_init(&info);
    if (!caps || !gst_video_info_from_caps(&info, caps) ||
        GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_BGR)
        throw std::runtime_error("Expected BGR8 application sample");
    GstBuffer* buffer = gst_sample_get_buffer(sample.value);
    if (!buffer || !GST_BUFFER_PTS_IS_VALID(buffer))
        throw std::runtime_error("Decoded frame has no PTS");
    const auto pts = static_cast<std::int64_t>(GST_BUFFER_PTS(buffer));
    if (pts <= impl_->previous_pts)
        throw std::runtime_error("Duplicate or out-of-order decoded PTS");
    MappedFrame mapped;
    mapped.mapped = gst_video_frame_map(&mapped.frame, &info, buffer, GST_MAP_READ);
    if (!mapped.mapped) throw std::runtime_error("Cannot map application BGR frame");
    const int width = GST_VIDEO_FRAME_WIDTH(&mapped.frame);
    const int height = GST_VIDEO_FRAME_HEIGHT(&mapped.frame);
    const int stride = GST_VIDEO_FRAME_PLANE_STRIDE(&mapped.frame, 0);
    const int row_bytes = width * 3;
    if (width <= 0 || height <= 0 || stride < row_bytes)
        throw std::runtime_error("Unsupported BGR dimensions/stride");
    output.bgr.resize(static_cast<std::size_t>(row_bytes) * height);
    const auto* pixels = static_cast<const std::uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&mapped.frame, 0));
    for (int row = 0; row < height; ++row)
        std::memcpy(output.bgr.data() + static_cast<std::size_t>(row) * row_bytes,
                    pixels + static_cast<std::size_t>(row) * stride, row_bytes);
    output.frame_id = impl_->frame_id++;
    output.pts_ns = pts;
    output.duration_ns = GST_BUFFER_DURATION_IS_VALID(buffer)
        ? static_cast<std::int64_t>(GST_BUFFER_DURATION(buffer)) : -1;
    output.width = width;
    output.height = height;
    output.source_stride_bytes = stride;
    output.stride_bytes = row_bytes;
    output.read_begin_ns = begin;
    output.read_end_ns = videoMonotonicRawNs();
    output.sample_available_ns = sample_available;
    if (impl_->plan.enabled()) {
        std::lock_guard<std::mutex> lock(impl_->timing_mutex);
        const auto found = impl_->times.find(pts);
        if (found == impl_->times.end() || found->second.decoded < found->second.submitted)
            throw std::runtime_error("Decoded sample has incomplete schedule timestamps");
        output.scheduled_release_ns = found->second.scheduled;
        output.decoder_submit_ns = found->second.submitted;
        output.decoder_output_ns = found->second.decoded;
        impl_->times.erase(found);
    } else {
        output.scheduled_release_ns = output.decoder_submit_ns = output.decoder_output_ns = -1;
    }
    impl_->previous_pts = pts;
    if (impl_->decoder_caps.empty()) {
        GstPad* pad = gst_element_get_static_pad(impl_->decoder, "src");
        GstCaps* decoder_caps = gst_pad_get_current_caps(pad);
        impl_->decoder_caps = capsText(decoder_caps);
        if (decoder_caps) gst_caps_unref(decoder_caps);
        gst_object_unref(pad);
        impl_->app_caps = capsText(caps);
    }
    return true;
}

const std::string& VideoDecoder::decoderOutputCaps() const { return impl_->decoder_caps; }
const std::string& VideoDecoder::applicationCaps() const { return impl_->app_caps; }
std::int64_t VideoDecoder::startTimeNs() const { return impl_->start_ns; }
}  // namespace jetson_visdrone
