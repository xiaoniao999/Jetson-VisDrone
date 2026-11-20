#include "jetson_visdrone/double_buffered_producer.hpp"
#include "jetson_visdrone/execution_trace.hpp"
#include "jetson_visdrone/mjpeg_capture.hpp"
#include "jetson_visdrone/preparation_pacer.hpp"
#include "jetson_visdrone/realtime_candidates.hpp"
#include "jetson_visdrone/slot_preparation_workers.hpp"
#include "jetson_visdrone/tensorrt_executor.hpp"
#include "jetson_visdrone/video_decoder.hpp"
#include "realtime_metrics.hpp"
#include "realtime_stage_timing.hpp"
#include "realtime_uvc_source.hpp"
#include "reusable_image_preprocess.hpp"
#ifdef JETSON_VISDRONE_HAS_NVMM
#include "jetson_visdrone/nvmm_mjpeg.hpp"
#include "jetson_visdrone/nvmm_preprocess.hpp"
#include "jetson_visdrone/tensorrt_executor_cuda.hpp"
#endif
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <linux/videodev2.h>
#include <map>
#include <set>
#include <thread>
#include <unistd.h>

namespace {
using namespace jetson_visdrone;
using Mailbox = RealtimeCandidates<DecodedVideoFrame>;
constexpr std::size_t sample_input = 3 * 640 * 640, sample_output = 15 * 8400;
constexpr float gray = 114.0f / 255.0f;
struct Stream {
    unsigned id;
    std::string video;
};
struct Options {
    std::string engine, output, execution = "enqueue", h2d_mode = "serial";
    std::string prepare_policy = "eager";
    std::string normalize_mode = "divide";
    std::string memory_policy = "legacy", video_path = "cpu";
    std::vector<Stream> streams;
    unsigned frames = 336, stall_ms = 0, stall_batch = 3, capture_fps = 30, duration_seconds = 6,
             detection_hz = 12, trace_seconds = 0, trace_delay_seconds = 10, prepare_margin_ms = 6,
             prepare_workers = 1;
    bool uvc = false, simulation_tags = false, bounded_logs = false, stage_timing = false;
};
Options parse(int argc, char **argv) {
    Options o;
    auto number = [](const char *value) {
        std::string s(value);
        std::size_t end = 0;
        auto n = std::stoul(s, &end);
        if (s.empty() || s[0] == '-' || end != s.size() || n > 1000000)
            throw std::invalid_argument("Invalid number");
        return unsigned(n);
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (i + 1 == argc)
            throw std::invalid_argument("Missing value");
        if (a == "--video-path") {
            o.video_path = argv[++i];
        } else if (a == "--memory-policy") {
            o.memory_policy = argv[++i];
        } else if (a == "--prepare-workers") {
            o.prepare_workers = number(argv[++i]);
        } else if (a == "--normalize-mode") {
            o.normalize_mode = argv[++i];
        } else if (a == "--prepare-policy") {
            o.prepare_policy = argv[++i];
        } else if (a == "--prepare-margin-ms") {
            o.prepare_margin_ms = number(argv[++i]);
        } else if (a == "--h2d-mode") {
            o.h2d_mode = argv[++i];
        } else if (a == "--trace-seconds") {
            o.trace_seconds = number(argv[++i]);
        } else if (a == "--trace-delay-seconds") {
            o.trace_delay_seconds = number(argv[++i]);
        } else if (a == "--execution") {
            o.execution = argv[++i];
        } else if (a == "--detection-hz") {
            o.detection_hz = number(argv[++i]);
        } else if (a == "--stage-timing") {
            o.stage_timing = number(argv[++i]) != 0;
        } else if (a == "--bounded-logs") {
            o.bounded_logs = number(argv[++i]) != 0;
        } else if (a == "--simulation-tags") {
            o.simulation_tags = number(argv[++i]) != 0;
        } else if (a == "--capture-fps")
            o.capture_fps = number(argv[++i]);
        else if (a == "--duration-seconds")
            o.duration_seconds = number(argv[++i]);
        else if (a == "--engine")
            o.engine = argv[++i];
        else if (a == "--output")
            o.output = argv[++i];
        else if (a == "--frames")
            o.frames = number(argv[++i]);
        else if (a == "--stall-ms")
            o.stall_ms = number(argv[++i]);
        else if (a == "--stall-batch")
            o.stall_batch = number(argv[++i]);
        else if (a == "--stream" || a == "--uvc-stream") {
            const bool uvc = a == "--uvc-stream";
            if (!o.streams.empty() && uvc != o.uvc)
                throw std::invalid_argument("Do not mix file and UVC sources");
            o.uvc = uvc;
            unsigned id = number(argv[++i]);
            if (i + 1 == argc)
                throw std::invalid_argument("--stream ID PATH");
            o.streams.push_back({id, argv[++i]});
        } else
            throw std::invalid_argument("Unknown option " + a);
    }
    if (o.execution != "enqueue" && o.execution != "graph")
        throw std::invalid_argument("--execution must be enqueue or graph");
    if (o.h2d_mode != "serial" && o.h2d_mode != "slots-serial" && o.h2d_mode != "overlap" &&
        o.h2d_mode != "zero-copy")
        throw std::invalid_argument("--h2d-mode must be serial, slots-serial, overlap or zero-copy");
    if ((o.prepare_policy != "eager" && o.prepare_policy != "paced" &&
         o.prepare_policy != "sample-aware" && o.prepare_policy != "sample-ready") ||
        o.prepare_margin_ms > 50)
        throw std::invalid_argument("--prepare-policy eager|paced|sample-aware|sample-ready; --prepare-margin-ms 0..50");
    if (o.video_path != "cpu" && o.video_path != "nvmm")
        throw std::invalid_argument("--video-path cpu|nvmm");
    if (o.video_path == "nvmm" && (!o.uvc || o.h2d_mode != "serial" || o.memory_policy != "compact"))
        throw std::invalid_argument("NVMM requires UVC, serial fixed-context execution and compact memory");
#ifndef JETSON_VISDRONE_HAS_NVMM
    if (o.video_path == "nvmm")
        throw std::invalid_argument("NVMM support was not compiled into this executable");
#endif
    if (o.memory_policy != "legacy" && o.memory_policy != "compact")
        throw std::invalid_argument("--memory-policy legacy|compact");
    if (o.normalize_mode != "divide" && o.normalize_mode != "lookup")
        throw std::invalid_argument("--normalize-mode divide|lookup");
    if (o.prepare_workers != 1 && o.prepare_workers != 2 && o.prepare_workers != 4)
        throw std::invalid_argument("--prepare-workers must be 1, 2 or 4");
    std::set<unsigned> ids;
    for (auto &s : o.streams)
        ids.insert(s.id);
    if (o.engine.empty() || o.output.empty() || !o.frames || o.frames % 2 || o.streams.empty() ||
        o.streams.size() > 4 || ids.size() != o.streams.size() || o.stall_ms > 2000 ||
        !o.detection_hz || o.detection_hz > 24 || !o.capture_fps || o.capture_fps > 120 ||
        !o.duration_seconds || o.duration_seconds > 86400)
        throw std::invalid_argument(
            "Required --engine PATH --output NEW_DIR --frames EVEN_N --stream ID PATH (1..4)");
    if (o.bounded_logs && !o.uvc)
        throw std::invalid_argument("Bounded long-run mode currently requires UVC");
    if (o.uvc)
        o.frames = o.duration_seconds *
                   24; // Defines the window only; capture rate is negotiated independently.
    if (o.simulation_tags && !o.uvc)
        throw std::invalid_argument("Source tags require UVC mode");
    if (o.trace_seconds && (!o.uvc || o.trace_seconds > 30 ||
                            o.trace_delay_seconds + o.trace_seconds >= o.duration_seconds))
        throw std::invalid_argument("Trace must fit inside UVC window and be at most 30 seconds");
    return o;
}
struct Record {
    bool decoded = false, selected = false;
    std::string outcome = "not_decoded";
    std::int64_t pts = -1, release = 0, submit = 0, decode = 0, available = 0, read_end = 0,
                 published = 0;
    std::int64_t tick = -1, selected_at = 0, terminal_at = 0, batch = -1;
};
struct Sampling {
    std::uint64_t tick;
    std::int64_t scheduled, actual;
    unsigned mask;
    bool missed;
};
struct Ledger {
    std::mutex mutex;
    std::array<std::map<std::uint64_t, Record>, 4> rows;
    std::array<unsigned, 4> stream_ids{};
    std::unique_ptr<LogFile> completed;
    std::unique_ptr<RealtimeMetrics> metrics;
    std::size_t pending_peak = 0;
    std::uint64_t decoded_count = 0;

    void enableBounded(const std::filesystem::path &out, std::size_t limit,
                       const std::vector<Stream> &streams, const VideoReleasePlan &window) {
        for (unsigned s = 0; s < streams.size(); ++s)
            stream_ids[s] = streams[s].id;
        completed = std::make_unique<LogFile>(out / "source_frames.csv", limit);
        *completed << "stream_id,slot,frame_id,pts_ns,scheduled_release_ns,decoder_submit_ns,"
                      "decoder_output_ns,read_end_ns,published_ns,selected,sampling_tick,"
                      "sampled_ns,batch_id,outcome,terminal_ns\n";
        metrics = std::make_unique<RealtimeMetrics>(out, limit, streams.size(), window.start_raw_ns,
                                                    window.releaseNs(window.frames));
    }

    void sample(unsigned mask, bool missed) {
        std::lock_guard<std::mutex> lock(mutex);
        if (metrics)
            metrics->sample(mask, missed, videoMonotonicRawNs());
    }

    void finish(const std::filesystem::path &out) {
        std::size_t pending = 0;
        for (const auto &stream : rows)
            pending += stream.size();
        if (metrics) {
            completed->flush();
            metrics->finish(videoMonotonicRawNs(), out, pending_peak, pending);
            if (pending)
                throw std::runtime_error("Unfinished bounded ledger records");
        }
    }

    void decoded(unsigned s, const DecodedVideoFrame &f) {
        std::lock_guard<std::mutex> lock(mutex);
        if (metrics && rows[s].size() >= 64)
            throw std::runtime_error("Pending ledger exceeds bounded pipeline capacity");
        auto &r = rows[s][f.frame_id];
        if (r.decoded)
            throw std::runtime_error("Duplicate decode");
        r.decoded = true;
        r.outcome = "unselected";
        r.pts = f.pts_ns;
        r.release = f.scheduled_release_ns;
        r.submit = f.decoder_submit_ns;
        r.decode = f.decoder_output_ns;
        r.available = f.sample_available_ns;
        r.read_end = f.read_end_ns;
        ++decoded_count;
        std::size_t pending = 0;
        for (const auto &stream : rows)
            pending += stream.size();
        pending_peak = std::max(pending_peak, pending);
        if (metrics)
            metrics->decoded(s, videoMonotonicRawNs());
    }
    void published(unsigned s, const DecodedVideoFrame &f, std::int64_t at) {
        std::lock_guard<std::mutex> lock(mutex);
        rows[s].at(f.frame_id).published = at;
    }
    void selected(unsigned s, const DecodedVideoFrame &f, std::uint64_t tick, std::int64_t at) {
        std::lock_guard<std::mutex> lock(mutex);
        auto &r = rows[s].at(f.frame_id);
        if (r.selected || r.outcome != "unselected")
            throw std::runtime_error("Candidate selected twice");
        r.selected = true;
        r.outcome = "selected";
        r.tick = tick;
        r.selected_at = at;
        if (metrics)
            metrics->selected(s, videoMonotonicRawNs());
    }
    void terminal(unsigned s, const DecodedVideoFrame &f, const char *status, std::int64_t at) {
        std::lock_guard<std::mutex> lock(mutex);
        auto &r = rows[s].at(f.frame_id);
        if (r.outcome != "selected" && r.outcome != "unselected")
            throw std::runtime_error("Candidate terminal counted twice");
        r.outcome = status;
        r.terminal_at = at;
        if (metrics) {
            metrics->terminal(s, status, r.release, at, videoMonotonicRawNs());
            *completed << stream_ids[s] << ',' << s << ',' << f.frame_id << ',' << r.pts << ','
                       << r.release << ',' << r.submit << ',' << r.decode << ',' << r.read_end
                       << ',' << r.published << ',' << r.selected << ',' << r.tick << ','
                       << r.selected_at << ',' << r.batch << ',' << r.outcome << ','
                       << r.terminal_at << '\n';
            // All consumers keep the frame through shared ownership. Only the
            // completed metadata record is retired here, never the image buffer.
            rows[s].erase(f.frame_id);
        }
    }
    void batch(unsigned s, const DecodedVideoFrame &f, std::uint64_t id) {
        std::lock_guard<std::mutex> lock(mutex);
        rows[s].at(f.frame_id).batch = id;
    }
};
void sleepUntil(std::int64_t target, const std::atomic<bool> &stop) {
    while (!stop) {
        auto left = target - videoMonotonicRawNs();
        if (left <= 0)
            return;
        std::this_thread::sleep_for(
            std::chrono::nanoseconds(std::min<std::int64_t>(left, 20000000)));
    }
}
struct Workers {
    std::atomic<bool> &stop;
    Mailbox &box;
    std::vector<std::thread> threads;
    ~Workers() {
        stop = true;
        box.cancel();
        join();
    }
    void join() {
        for (auto &t : threads)
            if (t.joinable())
                t.join();
    }
};
struct Prepared {
    Mailbox::Batch batch;
    std::unique_ptr<PinnedInputBuffer> input;
#ifdef JETSON_VISDRONE_HAS_NVMM
    std::unique_ptr<NvmmBatchPreprocessor> device_input;
#endif
    vision::ImagePreprocessScratch scratch;
    std::array<std::int64_t, 4> pb{}, pe{};
    std::int64_t ready = 0;
    std::uint64_t id = 0;
    unsigned mask = 0, initial_mask = 0, buffer;
    TensorRTExecutor *uploader = nullptr;
    std::int64_t upload_begin = 0, upload_end = 0;
    std::int64_t pace_begin = 0, pace_end = 0, pace_deadline = 0;
    std::int64_t align_sample_target = 0;
    bool align_sample_observed = false;
    AdmissionDecision admission;
    Prepared(Prepared &&) noexcept = default;
    ~Prepared() {
        // Cancellation can leave a prefetched batch that was never consumed.
        // Join/drain its upload before freeing the pinned host allocation.
        if (uploader && input && input->data())
            uploader->drainInputUploads();
    }
    explicit Prepared(unsigned b, bool mapped = false, bool hardware = false) : buffer(b) {
#ifdef JETSON_VISDRONE_HAS_NVMM
        if (hardware) {
            device_input = std::make_unique<NvmmBatchPreprocessor>();
            return;
        }
#endif
        input = std::make_unique<PinnedInputBuffer>(4 * sample_input, mapped);
        std::fill_n(input->data(), input->size(), gray);
    }
};
using Preparation = DoubleBufferedProducer<Prepared>;
struct Result {
    std::optional<Preparation::Lease> lease;
    std::vector<float> output = std::vector<float>(4 * sample_output);
    InferenceTiming timing{};
    std::int64_t checked = 0, submit = 0, complete = 0, snapshot = 0;
    unsigned mask = 0, buffer;
    bool upload_repaired = false;
    double device_input_ms = 0;
    explicit Result(unsigned b) : buffer(b) {}
};
using Results = DoubleBufferedProducer<Result>;
} // namespace

int main(int argc, char **argv) {
    try {
        const auto o = parse(argc, argv);
        const std::filesystem::path out(o.output);
        if (!std::filesystem::create_directory(out))
            throw std::runtime_error("Use a new result directory");
        if (o.trace_seconds)
            std::ofstream(out / "detector_pid.txt") << getpid() << '\n';
        const bool compact_memory = o.memory_policy == "compact";
        const bool hardware = o.video_path == "nvmm";
        TensorRTExecutor executor(o.engine, HostMemoryMode::Pinned, compact_memory);
        if (executor.inputShape() != std::vector<std::int64_t>{4, 3, 640, 640} ||
            executor.outputShape() != std::vector<std::int64_t>{4, 15, 8400})
            throw std::runtime_error("Frozen model shape mismatch");
        const bool mapped = o.h2d_mode == "zero-copy";
        std::array<Prepared, 2> storage{Prepared(0, mapped, hardware), Prepared(1, mapped, hardware)};
        if (o.normalize_mode == "lookup")
            vision::normalizedByteTable(); // Initialize the tiny table before the source window.
        for (unsigned i = 0; i < 5; ++i) {
#ifdef JETSON_VISDRONE_HAS_NVMM
            if (hardware) {
                storage[0].device_input->prepare({}, 0);
                executor.runWithCudaInput({[&](float *target, std::size_t count, cudaStream_t stream) {
                    storage[0].device_input->copyTo(target, count, stream);
                }});
            } else
#endif
                executor.runWithPinnedInput(*storage[0].input);
        }
        if (mapped)
            executor.enableMappedInputSlots(*storage[0].input, *storage[1].input,
                                            o.execution == "graph");
        else if (o.execution == "graph")
            executor.enableCudaGraph();
        if (o.h2d_mode != "serial") {
            if (!mapped)
                executor.enableInputSlots();
            for (auto &buffer : storage)
                buffer.uploader = &executor;
        }
        // Exercise both prepared buffers in the selected execution mode before t0.
        // Capture and first-launch initialization never enter the measured window.
        double warmup_wall_ms = 0;
        for (auto &buffer : storage) {
#ifdef JETSON_VISDRONE_HAS_NVMM
            if (hardware) {
                buffer.device_input->prepare({}, 0);
                warmup_wall_ms += executor.runWithCudaInput({[&](float *target, std::size_t count, cudaStream_t stream) {
                    buffer.device_input->copyTo(target, count, stream);
                }}).wall_ms;
            } else
#endif
            if (o.h2d_mode == "serial")
                warmup_wall_ms += executor.runWithPinnedInput(*buffer.input).wall_ms;
            else {
                executor.uploadInput(buffer.buffer, *buffer.input, 0);
                warmup_wall_ms += executor.runUploadedInput(buffer.buffer, 0).wall_ms;
            }
        }
        const std::size_t log_limit = o.bounded_logs ? 2 * 1024 * 1024 : 0;
        LogFile frames(out / "frames.csv", log_limit), batches(out / "batches.csv", log_limit),
            detections(out / "detections.jsonl", log_limit, false);
        for (auto *f : {&frames, &batches, &detections}) {
            f->exceptions(std::ios::badbit | std::ios::failbit);
            *f << std::setprecision(17);
        }
        frames << "stream_id,slot,frame_id,sampling_tick,batch_id,valid_mask,pts_ns,scheduled_"
                  "release_ns,decoder_submit_ns,decoder_output_ns,read_end_ns,sampled_ns,batch_"
                  "selected_ns,preprocess_begin_ns,preprocess_end_ns,cpu_prepare_end_ns,expiry_"
                  "check_ns,inference_submit_ns,inference_complete_ns,output_snapshot_end_ns,"
                  "result_begin_ns,postprocess_end_ns,result_available_ns,late_result,preparation_"
                  "buffer_id,result_buffer_id,detections\n";
        batches << "batch_id,initial_mask,prepared_mask,submitted_mask,batch_selected_ns,cpu_"
                   "prepare_end_ns,expiry_check_ns,inference_submit_ns,inference_complete_ns,"
                   "output_snapshot_end_ns,result_begin_ns,last_delivery_ns,preparation_buffer_id,"
                   "result_buffer_id,h2d_ms,gpu_inference_ms,d2h_ms,upload_begin_ns,upload_end_ns,"
                   "upload_repaired,pace_begin_ns,pace_end_ns,pace_deadline_ns,"
                   "align_sample_target_ns,align_sample_observed,device_input_ms,"
                   "admission_inference_start_ns,admission_predicted_finish_ns,"
                   "admission_estimated_prepare_ns,admission_sampler_jitter_ns,admission_guard_ns,"
                   "admission_wait_limit_ns,admission_observed_sample_ns,admission_observed_mask,"
                   "admission_wait_outcome\n";
        Ledger ledger;
        StageTiming stages(o.stage_timing);
        std::vector<Sampling> sampling;
        std::unique_ptr<LogFile> sampling_log;
        if (o.bounded_logs) {
            sampling_log = std::make_unique<LogFile>(out / "sampling.csv", log_limit);
            *sampling_log << "tick,scheduled_ns,actual_ns,selected_mask,missed_tick\n";
        } else
            sampling.reserve((std::uint64_t(o.frames) * o.detection_hz + 23) / 24);
        std::atomic<bool> stop{false};
        // Negotiate/open every capture before starting the common observation window.
        // The simulation writer already owns OUTPUT, but waits for start_raw_ns.txt.
        std::array<std::unique_ptr<MjpegCapture>, 4> captures;
        if (o.uvc)
            for (unsigned s = 0; s < o.streams.size(); ++s)
                captures[s] = std::make_unique<MjpegCapture>(o.streams[s].video, o.capture_fps);
#ifdef JETSON_VISDRONE_HAS_NVMM
        std::array<std::unique_ptr<NvmmMjpegDecoder>, 4> hardware_decoders;
        if (hardware) {
            // Consume the existing sender primer before publishing t0. Decoder
            // setup, VIC/CUDA interop and first kernels stay outside measurement.
            std::array<DecodedVideoFrame, 4> primer_frames;
            std::array<const DecodedVideoFrame *, 4> primer_views{};
            for (unsigned slot = 0; slot < o.streams.size(); ++slot) {
                hardware_decoders[slot] = std::make_unique<NvmmMjpegDecoder>();
                MjpegPacket primer;
                if (!captures[slot]->read(primer, 2000))
                    throw std::runtime_error("No MJPEG startup primer for hardware decoder");
                primer_frames[slot] = hardware_decoders[slot]->decode(primer);
                primer_views[slot] = &primer_frames[slot];
            }
            for (auto &buffer : storage)
                buffer.device_input->prepare(primer_views, (1u << o.streams.size()) - 1);
        }
#endif
        const VideoReleasePlan source{videoMonotonicRawNs() + (o.uvc ? 500000000LL : 300000000LL),
                                      o.frames, 24};
        if (o.bounded_logs)
            ledger.enableBounded(out, log_limit, o.streams, source);
        if (o.uvc) {
            std::ofstream ready(out / "start_raw_ns.txt");
            ready.exceptions(std::ios::failbit | std::ios::badbit);
            ready << source.start_raw_ns << '\n';
            std::ofstream negotiated(out / "capture_format.csv");
            negotiated.exceptions(std::ios::failbit | std::ios::badbit);
            negotiated << "stream_id,requested_fps,interval_numerator,interval_denominator,"
                          "interval_known,width,height,size_image,buffers\n";
            for (unsigned s = 0; s < o.streams.size(); ++s) {
                const auto &f = captures[s]->format();
                negotiated << o.streams[s].id << ',' << f.requested_fps << ','
                           << f.interval_numerator << ',' << f.interval_denominator << ','
                           << f.frame_interval_supported << ',' << f.width << ',' << f.height << ','
                           << f.size_image << ',' << f.buffer_count << '\n';
            }
        }
        // Independent rational grid: 14 Hz is not an integer stride of a 24 Hz source.
        const VideoReleasePlan sample{source.start_raw_ns,
                                      (std::uint64_t(o.frames) * o.detection_hz + 23) / 24,
                                      o.detection_hz};
        Mailbox box(
            o.streams.size(), videoMonotonicRawNs,
            [&](unsigned s, const auto &f, const char *reason, std::int64_t at) {
                ledger.terminal(s, f, reason, at);
            },
            [&](unsigned s, const auto &f, std::uint64_t tick, std::int64_t at) {
                ledger.selected(s, f, tick, at);
            },
            [&](unsigned s, const auto &f, std::int64_t at) { ledger.published(s, f, at); });
        std::array<std::string, 4> caps;
        PreparationPacer pacer(o.prepare_policy != "eager", warmup_wall_ms * 500000,
                               std::int64_t(o.prepare_margin_ms) * 1000000, videoMonotonicRawNs);
        const bool sample_ready = o.prepare_policy == "sample-ready";
        const bool sample_aware = o.prepare_policy == "sample-aware" || sample_ready;
        if (sample_aware)
            pacer.alignSampling(sample.start_raw_ns, o.detection_hz, sample.frames, sample_ready);
        Workers workers{stop, box, {}};
        for (unsigned s = 0; s < o.streams.size(); ++s)
            workers.threads.emplace_back([&, s] {
                try {
                    if (o.uvc) {
                        std::function<DecodedVideoFrame(const MjpegPacket &)> decode;
#ifdef JETSON_VISDRONE_HAS_NVMM
                        if (hardware)
                            decode = [&](const MjpegPacket &packet) { return hardware_decoders[s]->decode(packet); };
#endif
                        runUvcSource(
                            *captures[s], o.streams[s].id, source, o.simulation_tags, out, stop,
                            [&](DecodedVideoFrame frame) {
                                ledger.decoded(s, frame);
                                return box.publish(s, std::move(frame));
                            },
                            log_limit, &stages, compact_memory, decode);
                        caps[s] = hardware ? "V4L2 MJPG 1280x720; hardware JPEG -> NVMM/I420"
                                           : "V4L2 MJPG 1280x720; software JPEG -> owned BGR8";
                        return;
                    }
                    VideoDecoder decoder(o.streams[s].video, VideoDecodeBackend::Jetson, 10000,
                                         source, true);
                    for (unsigned i = 0; i < o.frames && !stop; ++i) {
                        DecodedVideoFrame f;
                        if (!decoder.read(f))
                            throw std::runtime_error("Source ended before declared extent");
                        if (f.frame_id != i || f.width != 1280 || f.height != 720)
                            throw std::runtime_error("Unexpected realtime source frame");
                        ledger.decoded(s, f);
                        if (!box.publish(s, std::move(f)))
                            return;
                    }
                    caps[s] = decoder.decoderOutputCaps();
                } catch (...) {
                    box.fail(std::current_exception());
                }
            });
        // Keep the sampling grid independent of capture rate and inference speed.
        workers.threads.emplace_back([&] {
            try {
                for (unsigned i = 0; i < sample.frames && !stop; ++i) {
                    sleepUntil(sample.releaseNs(i), stop);
                    if (stop)
                        return;
                    const auto now = videoMonotonicRawNs();
                    const bool missed = now >= sample.releaseNs(i + 1);
                    const auto mask = missed ? 0 : box.sample(i, now);
                    // Reuse the same completion timestamp for admission and
                    // the sampling ledger, including ticks with no new source.
                    const auto actual = videoMonotonicRawNs();
                    if (sample_aware)
                        pacer.sampled(sample.releaseNs(i), actual, mask);
                    if (sampling_log) {
                        *sampling_log << i << ',' << sample.releaseNs(i) << ',' << actual << ','
                                      << mask << ',' << missed << '\n';
                        ledger.sample(mask, missed);
                    } else
                        sampling.push_back({i, sample.releaseNs(i), actual, mask, missed});
                }
                box.finishSampling();
                if (sample_aware)
                    pacer.finishSampling();
            } catch (...) {
                box.fail(std::current_exception());
            }
        });
        std::uint64_t preparation_id = 0;
        std::unique_ptr<SlotPreparationWorkers> slot_workers;
        std::array<vision::ImagePreprocessScratch, 4> slot_scratch;
        if (!hardware && o.prepare_workers != 1)
            slot_workers = std::make_unique<SlotPreparationWorkers>(o.prepare_workers);
        // Preparation owns one of two input buffers until its result is delivered.
        // Publishers and the fixed-rate sampler never wait for this worker.
        Preparation preparation(
            std::move(storage),
            [&](Prepared &p) {
                p.pace_begin = videoMonotonicRawNs();
                {
                    ExecutionTraceScope pace_trace(TraceStage::PreparationPace, preparation_id);
                    p.pace_deadline = pacer.wait(&p.align_sample_target, &p.align_sample_observed,
                                                &p.admission);
                }
                p.pace_end = videoMonotonicRawNs();
                stages.interval(Stage::PreparationPace, p.pace_begin, p.pace_end);
                // Pop only after pacing: candidates remain replaceable while
                // waiting, instead of aging inside an immutable prepared batch.
                auto b = box.pop();
                if (!b)
                    return false;
                ExecutionTraceScope prepare_trace(TraceStage::PrepareBatch, preparation_id);
                const auto prepare_begin = videoMonotonicRawNs();
                p.batch = std::move(*b);
                p.id = preparation_id++;
                p.initial_mask = p.batch.mask;
                p.mask = p.initial_mask;
                std::array<bool, 4> valid{};
#ifdef JETSON_VISDRONE_HAS_NVMM
                if (hardware) {
                    std::array<const DecodedVideoFrame *, 4> selected{};
                    unsigned valid_mask = 0;
                    const auto at = videoMonotonicRawNs();
                    for (unsigned slot = 0; slot < 4; ++slot) {
                        if (!(p.mask & (1u << slot)))
                            continue;
                        auto &frame = *p.batch.slots[slot]->frame;
                        ledger.batch(slot, frame, p.id);
                        if (realtimeExpired(frame.scheduled_release_ns, at, 150000000)) {
                            ledger.terminal(slot, frame, "expired_before_prepare", at);
                            continue;
                        }
                        selected[slot] = &frame;
                        p.pb[slot] = at;
                        valid[slot] = true;
                        valid_mask |= 1u << slot;
                    }
                    const auto timing = p.device_input->prepare(selected, valid_mask);
                    stages.milliseconds(Stage::VicTransform, timing.vic_ms);
                    stages.milliseconds(Stage::DevicePack, timing.pack_ms);
                    const auto end = videoMonotonicRawNs();
                    for (unsigned slot = 0; slot < 4; ++slot) {
                        if (!valid[slot]) continue;
                        p.pe[slot] = end;
                        // Batch/device preparation overlaps across slots; this
                        // interval is readiness latency, not additive GPU work.
                        stages.interval(Stage::PreprocessSlot, p.pb[slot], end);
                        p.batch.slots[slot]->frame->native_frame.reset();
                    }
                } else
#endif
                {
                    auto prepare_slot = [&](unsigned s) {
                        float *destination = p.input->data() + s * sample_input;
                        if (!(p.mask & (1u << s))) {
                            std::fill_n(destination, sample_input, gray);
                            return;
                        }
                        auto &f = *p.batch.slots[s]->frame;
                        ledger.batch(s, f, p.id);
                        const auto now = videoMonotonicRawNs();
                        if (realtimeExpired(f.scheduled_release_ns, now, 150000000)) {
                            ledger.terminal(s, f, "expired_before_prepare", now);
                            std::fill_n(destination, sample_input, gray);
                            return;
                        }
                        ExecutionTraceScope slot_trace(TraceStage::PreprocessSlot, p.id * 4 + s);
                        p.pb[s] = now;
                        cv::Mat image(f.height, f.width, CV_8UC3, f.bgr.data(), f.stride_bytes);
                        // Each worker owns its scratch and writes only its NCHW slot.
                        // p.mask is immutable during dispatch; combine validity below.
                        auto &scratch = slot_workers ? slot_scratch[s] : p.scratch;
                        vision::preprocessImageInto(image, vision::letterboxGeometry(f.width, f.height),
                                                    destination, scratch, o.normalize_mode == "lookup");
                        p.pe[s] = videoMonotonicRawNs();
                        stages.interval(Stage::PreprocessSlot, p.pb[s], p.pe[s]);
                        valid[s] = true;
                    };
                    if (slot_workers)
                        slot_workers->run(prepare_slot);
                    else
                        for (unsigned s = 0; s < 4; ++s)
                            prepare_slot(s);
                }
                p.mask = 0;
                for (unsigned s = 0; s < 4; ++s)
                    if (valid[s])
                        p.mask |= 1u << s;
                p.ready = videoMonotonicRawNs();
                pacer.prepared(p.ready - prepare_begin);
                stages.interval(Stage::PrepareBatch, prepare_begin, p.ready);
                p.upload_begin = p.upload_end = 0;
                if (o.h2d_mode == "overlap" && p.mask) {
                    // This buffer lease is not reused until its inference/result
                    // finishes. Upload on the copy stream while the other slot runs.
                    p.upload_begin = videoMonotonicRawNs();
                    {
                        ExecutionTraceScope upload_trace(TraceStage::InputUpload, p.id);
                        executor.uploadInput(p.buffer, *p.input, p.id);
                    }
                    p.upload_end = videoMonotonicRawNs();
                }
                return true;
            },
            [&] {
                pacer.cancel();
                box.cancel();
            });
        // A single GPU worker keeps at most one inference running, including when
        // two fixed-address contexts are enabled. CPU postprocessing overlaps
        // the next inference, using a snapshot rather than the executor output buffer.
        std::int64_t previous_submit = 0, previous_complete = 0;
        bool trace_started = false, trace_stopped = false;
        std::int64_t trace_deadline = 0;
        Results results(
            {Result(0), Result(1)},
            [&](Result &r) {
                r.lease.reset();
                // Start/stop between requests: no added device synchronization.
                // Expiry checks below run after any profiler initialization stall.
                const auto trace_now = videoMonotonicRawNs();
                if (o.trace_seconds && !trace_started &&
                    trace_now >= source.start_raw_ns + o.trace_delay_seconds * 1000000000LL) {
                    startExecutionTrace();
                    trace_deadline = videoMonotonicRawNs() + o.trace_seconds * 1000000000LL;
                    trace_started = true;
                }
                if (trace_started && !trace_stopped && trace_now >= trace_deadline) {
                    stopExecutionTrace();
                    trace_stopped = true;
                }
                const auto wait_begin = videoMonotonicRawNs();
                {
                    ExecutionTraceScope wait_trace(TraceStage::WaitPrepared);
                    r.lease = preparation.next();
                }
                const auto acquired = videoMonotonicRawNs();
                if (!r.lease) {
                    if (trace_started && !trace_stopped) {
                        stopExecutionTrace();
                        trace_stopped = true;
                    }
                    return false;
                }
                stages.interval(Stage::WaitPrepared, wait_begin, acquired);
                auto &p = r.lease->value();
                r.mask = p.mask;
                r.submit = r.complete = r.snapshot = 0;
                r.timing = {};
                r.upload_repaired = false;
                r.device_input_ms = 0;
                if (o.stall_ms && p.id == o.stall_batch)
                    std::this_thread::sleep_for(std::chrono::milliseconds(o.stall_ms));
                bool removed;
                do {
                    removed = false;
                    r.checked = videoMonotonicRawNs();
                    for (unsigned s = 0; s < o.streams.size(); ++s)
                        if (r.mask & (1u << s)) {
                            auto &f = *p.batch.slots[s]->frame;
                            if (realtimeExpired(f.scheduled_release_ns, r.checked, 200000000)) {
                                // A prefetched pinned buffer must not be overwritten
                                // while DMA still reads it. Refresh device data after
                                // clearing expired slots, preserving the original TTL.
                                if (o.h2d_mode == "overlap" && !r.upload_repaired) {
                                    executor.waitInputUpload(p.buffer);
                                    r.upload_repaired = true;
                                }
                                ledger.terminal(s, f, "expired_before_inference", r.checked);
                                r.mask &= ~(1u << s);
                                removed = true;
#ifdef JETSON_VISDRONE_HAS_NVMM
                                if (hardware)
                                    p.device_input->patchGray(1u << s);
                                else
#endif
                                    std::fill_n(p.input->data() + s * sample_input, sample_input, gray);
                            }
                        }
                    // Clearing expired slots takes time; re-evaluate remaining members
                    // after that work, before borrowing the input for GPU execution.
                } while (removed && r.mask);
                if (r.mask) {
                    r.submit = videoMonotonicRawNs();
                    pacer.beginInference(r.submit);
                    // In zero-copy mode this publishes the slot generation;
                    // the GPU consumes the CPU-prepared mapped bytes directly.
                    if (o.h2d_mode == "slots-serial" || mapped || r.upload_repaired) {
                        p.upload_begin = videoMonotonicRawNs();
                        {
                            ExecutionTraceScope upload_trace(TraceStage::InputUpload, p.id);
                            executor.uploadInput(p.buffer, *p.input, p.id);
                        }
                        p.upload_end = videoMonotonicRawNs();
                    }
                    {
                        ExecutionTraceScope inference_trace(TraceStage::InferenceCall, p.id);
#ifdef JETSON_VISDRONE_HAS_NVMM
                        if (hardware) {
                            const auto t = executor.runWithCudaInput({[&](float *target, std::size_t count, cudaStream_t stream) {
                                p.device_input->copyTo(target, count, stream);
                            }});
                            r.device_input_ms = t.input_stage_ms;
                            r.timing = {0, t.inference_ms, t.d2h_ms, t.wall_ms};
                            stages.milliseconds(Stage::DeviceInput, t.input_stage_ms);
                        } else
#endif
                        r.timing = o.h2d_mode == "serial"
                                       ? executor.runWithPinnedInput(*p.input)
                                       : executor.runUploadedInput(p.buffer, p.id);
                    }
                    r.complete = videoMonotonicRawNs();
                    pacer.finishInference(r.complete);
                    {
                        ExecutionTraceScope output_trace(TraceStage::OutputCopy, p.id);
                        std::copy_n(executor.output(), r.output.size(), r.output.data());
                    }
                    r.snapshot = videoMonotonicRawNs();
                    stages.interval(Stage::PreparedToSubmit, p.ready, r.submit);
                    stages.interval(Stage::InferenceCall, r.submit, r.complete);
                    stages.milliseconds(Stage::H2d, r.timing.h2d_ms);
                    stages.milliseconds(Stage::GpuInference, r.timing.inference_ms);
                    stages.milliseconds(Stage::D2h, r.timing.d2h_ms);
                    stages.interval(Stage::OutputSnapshot, r.complete, r.snapshot);
                    if (previous_submit) {
                        stages.interval(Stage::InferenceGap, previous_complete, r.submit);
                        stages.interval(Stage::SubmitInterval, previous_submit, r.submit);
                    }
                    previous_submit = r.submit;
                    previous_complete = r.complete;
                }
                return true;
            },
            [&] { preparation.cancel(); });
        unsigned delivered = 0, late = 0, inferred_batches = 0, empty_batches = 0;
        std::int64_t last_delivery = 0;
        while (auto lease = results.next()) {
            auto &r = lease->value();
            auto &p = r.lease->value();
            ExecutionTraceScope result_trace(TraceStage::ResultBatch, p.id);
            const auto result_begin = videoMonotonicRawNs();
            if (r.mask) {
                stages.interval(Stage::ResultWait, r.snapshot, result_begin);
                ++inferred_batches;
            } else
                ++empty_batches;
            for (unsigned s = 0; s < o.streams.size(); ++s)
                if (r.mask & (1u << s)) {
                    auto &candidate = *p.batch.slots[s];
                    auto &f = *candidate.frame;
                    const auto nms_begin = videoMonotonicRawNs();
                    auto objects = [&] {
                        ExecutionTraceScope post_trace(TraceStage::Nms, f.frame_id);
                        return vision::decodeDetections(
                            r.output.data() + s * sample_output, sample_output,
                            vision::letterboxGeometry(f.width, f.height).image, .25f, .7f, 300);
                    }();
                    const auto post = videoMonotonicRawNs();
                    // Delivery timing is kept in a separate status record because JSON
                    // serialization itself is part of the measured result boundary.
                    {
                        ExecutionTraceScope log_trace(TraceStage::DetectionLog, f.frame_id);
                        detections << "{\"stream_id\":" << o.streams[s].id
                                   << ",\"frame_id\":" << f.frame_id
                                   << ",\"sampling_tick\":" << candidate.tick << ",\"slot\":" << s
                                   << ",\"batch_id\":" << p.id << ",\"valid_mask\":" << r.mask
                                   << ",\"scheduled_release_ns\":" << f.scheduled_release_ns
                                   << ",\"detections\":[";
                        for (std::size_t j = 0; j < objects.size(); ++j) {
                            auto &d = objects[j];
                            detections << (j ? "," : "") << "{\"class_id\":" << d.class_id
                                       << ",\"confidence\":" << d.confidence << ",\"box\":[" << d.x1
                                       << ',' << d.y1 << ',' << d.x2 << ',' << d.y2 << "]}";
                        }
                        detections << "]}\n";
                        detections.flush();
                    }
                    last_delivery = videoMonotonicRawNs();
                    stages.interval(Stage::Nms, nms_begin, post);
                    stages.interval(Stage::DetectionLog, post, last_delivery);
                    stages.interval(Stage::DecodeToSample, f.read_end_ns, candidate.selected_ns);
                    stages.interval(Stage::SampleToBatch, candidate.selected_ns,
                                    p.batch.selected_ns);
                    const bool is_late =
                        realtimeExpired(f.scheduled_release_ns, last_delivery, 300000000);
                    ledger.terminal(s, f, is_late ? "late_result" : "fresh_result", last_delivery);
                    ++delivered;
                    if (is_late)
                        ++late;
                    frames << o.streams[s].id << ',' << s << ',' << f.frame_id << ','
                           << candidate.tick << ',' << p.id << ',' << r.mask << ',' << f.pts_ns
                           << ',' << f.scheduled_release_ns << ',' << f.decoder_submit_ns << ','
                           << f.decoder_output_ns << ',' << f.read_end_ns << ','
                           << candidate.selected_ns << ',' << p.batch.selected_ns << ',' << p.pb[s]
                           << ',' << p.pe[s] << ',' << p.ready << ',' << r.checked << ','
                           << r.submit << ',' << r.complete << ',' << r.snapshot << ','
                           << result_begin << ',' << post << ',' << last_delivery << ',' << is_late
                           << ',' << p.buffer << ',' << r.buffer << ',' << objects.size() << '\n';
                }
            batches << p.id << ',' << p.initial_mask << ',' << p.mask << ',' << r.mask << ','
                    << p.batch.selected_ns << ',' << p.ready << ',' << r.checked << ',' << r.submit
                    << ',' << r.complete << ',' << r.snapshot << ',' << result_begin << ','
                    << (r.mask ? last_delivery : 0) << ',' << p.buffer << ',' << r.buffer << ','
                    << r.timing.h2d_ms << ',' << r.timing.inference_ms << ',' << r.timing.d2h_ms
                    << ',' << p.upload_begin << ',' << p.upload_end << ',' << r.upload_repaired
                    << ',' << p.pace_begin << ',' << p.pace_end << ',' << p.pace_deadline
                    << ',' << p.align_sample_target << ',' << p.align_sample_observed << ',' << r.device_input_ms
                    << ',' << p.admission.inference_start_ns << ',' << p.admission.predicted_finish_ns
                    << ',' << p.admission.estimated_prepare_ns << ',' << p.admission.sampler_jitter_ns
                    << ',' << p.admission.guard_ns << ',' << p.admission.wait_limit_ns
                    << ',' << p.admission.observed_sample_ns << ',' << p.admission.observed_mask
                    << ',' << p.admission.wait_outcome << '\n';
            frames.flush();
            batches.flush();
            r.lease.reset();
            stages.interval(Stage::ResultBatch, result_begin, videoMonotonicRawNs());
        }
        workers.join();
        box.rethrowError();
        for (unsigned s = 0; s < o.streams.size(); ++s)
            box.finishSource(s);
        ledger.finish(out);
        stages.finish(out);
        if (o.trace_seconds)
            writeExecutionTrace(out);
        if (!o.bounded_logs) {
            std::ofstream source_ledger(out / "source_frames.csv"),
                sample_ledger(out / "sampling.csv");
            source_ledger.exceptions(std::ios::badbit | std::ios::failbit);
            sample_ledger.exceptions(std::ios::badbit | std::ios::failbit);
            source_ledger
                << "stream_id,slot,frame_id,pts_ns,scheduled_release_ns,decoder_submit_ns,"
                   "decoder_output_ns,read_end_ns,published_ns,selected,sampling_tick,"
                   "sampled_ns,batch_id,outcome,terminal_ns\n";
            for (unsigned s = 0; s < o.streams.size(); ++s)
                for (const auto &row : ledger.rows[s]) {
                    const auto i = row.first;
                    const auto &r = row.second;
                    if (!r.decoded || r.outcome == "selected" || r.outcome == "unselected")
                        throw std::runtime_error("Unaccounted source/candidate at shutdown");
                    source_ledger << o.streams[s].id << ',' << s << ',' << i << ',' << r.pts << ','
                                  << r.release << ',' << r.submit << ',' << r.decode << ','
                                  << r.read_end << ',' << r.published << ',' << r.selected << ','
                                  << r.tick << ',' << r.selected_at << ',' << r.batch << ','
                                  << r.outcome << ',' << r.terminal_at << '\n';
                }
            sample_ledger << "tick,scheduled_ns,actual_ns,selected_mask,missed_tick\n";
            for (auto &t : sampling)
                sample_ledger << t.tick << ',' << t.scheduled << ',' << t.actual << ',' << t.mask
                              << ',' << t.missed << '\n';
        }
        std::ofstream summary(out / "summary.json");
        summary.exceptions(std::ios::badbit | std::ios::failbit);
        summary << "{\"bounded_logs\":" << (o.bounded_logs ? "true" : "false")
                << ",\"log_segment_limit_bytes\":" << log_limit
                << ",\"retained_segments\":3,\"input_backend\":"
                << std::quoted(o.uvc ? "v4l2_mjpeg" : "h264_file") << ",\"age_origin\":"
                << std::quoted(o.uvc ? (o.simulation_tags ? "same_host_tagged_source_schedule"
                                                          : "application_dequeue_raw")
                                     : "reconstructed_source_schedule")
                << ",\"simulation_tags\":" << (o.simulation_tags ? "true" : "false")
                << ",\"completed\":true,\"mode\":"
                << std::quoted(o.uvc ? "realtime_uvc_mjpeg" : "realtime_local_reconstruction")
                << ",\"source_fps\":" << (o.uvc && !o.simulation_tags ? "null" : "24")
                << ",\"detection_fps\":" << o.detection_hz
                << ",\"stage_timing\":" << (o.stage_timing ? "true" : "false")
                << ",\"source_frames_per_stream\":" << o.frames
                << ",\"source_frame_count_is_window_grid_only\":" << (o.uvc ? "true" : "false")
                << ",\"sampling_ticks\":" << sample.frames
                << ",\"t0_raw_ns\":" << source.start_raw_ns
                << ",\"input_window_end_raw_ns\":" << source.releaseNs(o.frames)
                << ",\"last_delivery_raw_ns\":" << last_delivery << ",\"delivered\":" << delivered
                << ",\"late_results\":" << late << ",\"inferred_batches\":" << inferred_batches
                << ",\"empty_batches\":" << empty_batches
                << ",\"candidate_capacity_per_stream\":1,\"latest_decoded_per_stream\":1,"
                   "\"prepared_batch_buffers\":2,\"output_snapshot_buffers\":2,\"batch_wait_ms\":"
                   "10,\"prepare_ttl_ms\":150,\"inference_ttl_ms\":200,\"late_ms\":300"
                << ",\"capture_starved_timeout_ms\":250,\"capture_poll_ms\":50"
                << ",\"stall_ms\":" << o.stall_ms << ",\"stall_batch\":" << o.stall_batch
                << ",\"batch\":4,\"contexts\":" << (o.h2d_mode == "serial" ? 1 : 2)
                << ",\"max_inflight_inference\":1,\"h2d_mode\":" << std::quoted(o.h2d_mode)
                << ",\"prepare_policy\":" << std::quoted(o.prepare_policy)
                << ",\"prepare_margin_ms\":" << o.prepare_margin_ms
                << ",\"normalize_mode\":" << std::quoted(o.normalize_mode)
                << ",\"prepare_workers\":" << o.prepare_workers
                << ",\"effective_cpu_prepare_workers\":" << (hardware ? 0 : o.prepare_workers)
                << ",\"prepared_host_input_bytes\":" << (hardware ? 0 : 2 * 4 * sample_input * sizeof(float))
                << ",\"prepared_device_input_bytes\":" << (hardware ? 2 * 4 * sample_input * sizeof(float) : 0)
                << ",\"memory_policy\":" << std::quoted(o.memory_policy)
                << ",\"video_path\":" << std::quoted(o.video_path)
                << ",\"device_input_transfer\":" << std::quoted(hardware ? "D2D fixed Graph input" : "H2D")
                << ",\"owned_host_input_bytes\":" << (compact_memory ? 0 : 4 * sample_input * sizeof(float))
                << ",\"launch\":" << std::quoted(executor.cudaGraphEnabled() ? "graph" : "enqueue")
                << ",\"graph_scope\":\"inference_only\",\"warmup_enqueue_batches\":5,"
                   "\"warmup_selected_mode_batches\":2,\"low_latency_no_b_frames\":"
                << (o.uvc ? "false" : "true") << ",\"streams\":[";
        for (unsigned s = 0; s < o.streams.size(); ++s)
            summary << (s ? "," : "") << "{\"stream_id\":" << o.streams[s].id << ",\"slot\":" << s
                    << ",\"decoder_caps\":" << std::quoted(caps[s]) << "}";
        summary << "],\"delivery_boundary\":\"complete detection JSONL line flushed; late flag in "
                   "frames/source ledger; no fsync\",\"scope\":\"bounded observation window, not "
                   "physical USB acceptance\"}\n";
        const auto decoded_count = ledger.decoded_count;
        std::cout << "Decoded " << decoded_count << " source frames; delivered " << delivered
                  << ", late " << late << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
