#include "jetson_visdrone/tensorrt_executor.hpp"
#include "jetson_visdrone/video_decoder.hpp"
#include "detection_output.hpp"
#include "image_preprocess.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
std::string quoted(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    return out.str() + '"';
}

std::uint64_t count(const std::string& text) {
    std::size_t end = 0;
    if (text.empty() || text[0] == '-') throw std::invalid_argument("Invalid nonnegative count");
    const auto value = std::stoull(text, &end);
    if (end != text.size()) throw std::invalid_argument("Invalid nonnegative count");
    return value;
}

struct Options {
    std::string engine, video, output;
    std::uint64_t frames = 0, stream_id = 0, warmup = 5;
    bool diagnostic = false;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--diagnostic-first") { o.diagnostic = true; continue; }
        if (i + 1 == argc) throw std::invalid_argument("Missing value for " + arg);
        const std::string value = argv[++i];
        if (arg == "--engine") o.engine = value;
        else if (arg == "--video") o.video = value;
        else if (arg == "--output") o.output = value;
        else if (arg == "--frames") o.frames = count(value);
        else if (arg == "--stream-id") o.stream_id = count(value);
        else if (arg == "--warmup") o.warmup = count(value);
        else throw std::invalid_argument("Unknown option " + arg);
    }
    if (o.engine.empty() || o.video.empty() || o.output.empty() || !o.frames || o.warmup > 1000)
        throw std::invalid_argument("Required: --engine PATH --video PATH --output NEW_DIR --frames N "
                                    "[--stream-id N] [--warmup 5] [--diagnostic-first]");
    return o;
}

void saveRaw(const std::filesystem::path& path, const float* data, std::size_t count) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(float)));
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        const std::filesystem::path out(options.output);
        if (!std::filesystem::create_directory(out))
            throw std::runtime_error("Output directory exists; use a new run directory");
        std::uint64_t decoded = 0, submitted = 0, delivered = 0, peak_backlog = 0;
        std::int64_t last_delivery = 0;
        jetson_visdrone::VideoReleasePlan plan{0, options.frames, 15};
        std::string error, decoder_caps, app_caps;
        const auto load_begin = jetson_visdrone::videoMonotonicRawNs();
        std::int64_t load_end = 0, warmup_end = 0;
        try {
            // Keep existing serial Runtime unchanged; all buffers and addresses are reused.
            jetson_visdrone::TensorRTExecutor executor(options.engine, jetson_visdrone::HostMemoryMode::Pinned);
            if (executor.inputShape() != std::vector<std::int64_t>{4, 3, 640, 640} ||
                executor.outputShape() != std::vector<std::int64_t>{4, 15, 8400})
                throw std::runtime_error("Frozen B4 input/output shape mismatch");
            load_end = jetson_visdrone::videoMonotonicRawNs();
            constexpr std::size_t input_per_sample = 3 * 640 * 640;
            constexpr std::size_t output_per_sample = 15 * 8400;
            // Slots 1..3 stay constant gray; only slot 0 is a delivered frame.
            std::vector<float> batch(executor.inputCount(), 114.0f / 255.0f);
            executor.prepareInput(batch.data(), batch.size());
            for (std::uint64_t i = 0; i < options.warmup; ++i) executor.run();
            warmup_end = jetson_visdrone::videoMonotonicRawNs();
            std::ofstream ledger(out / "frames.csv"), detections(out / "detections.jsonl");
            ledger.exceptions(std::ios::failbit | std::ios::badbit);
            detections.exceptions(std::ios::failbit | std::ios::badbit);
            ledger << std::setprecision(17);
            detections << std::setprecision(9);
            ledger << "stream_id,frame_id,batch_id,valid_mask,pts_ns,scheduled_release_ns,decoder_submit_ns,"
                      "decoder_output_ns,sample_available_ns,read_begin_ns,read_end_ns,preprocess_begin_ns,"
                      "preprocess_end_ns,batch_ready_ns,inference_submit_ns,inference_complete_ns,"
                      "postprocess_end_ns,result_available_ns,h2d_ms,gpu_inference_ms,d2h_ms,"
                      "detections,due_frames_at_delivery,undelivered_due_after_delivery\n";
            // Startup setup/warmup is reported separately. Never reset this origin
            // after decoder construction, a slow frame, or downstream backpressure.
            plan.start_raw_ns = jetson_visdrone::videoMonotonicRawNs() + 200000000LL;
            jetson_visdrone::VideoDecoder decoder(options.video, jetson_visdrone::VideoDecodeBackend::Jetson,
                                                  10000, plan);
            jetson_visdrone::DecodedVideoFrame frame;
            for (std::uint64_t i = 0; i < options.frames; ++i) {
                if (!decoder.read(frame)) throw std::runtime_error("EOF before declared planned frames");
                ++decoded;
                if (frame.frame_id != i || frame.scheduled_release_ns != plan.releaseNs(i) ||
                    frame.width != 1280 || frame.height != 720)
                    throw std::runtime_error("Decoded frame identity/schedule/geometry mismatch");
                cv::Mat image(frame.height, frame.width, CV_8UC3, frame.bgr.data(), frame.stride_bytes);
                const auto preprocess_begin = jetson_visdrone::videoMonotonicRawNs();
                const auto geometry = vision::letterboxGeometry(frame.width, frame.height);
                const auto tensor = vision::preprocessImage(image, geometry);
                const auto preprocess_end = jetson_visdrone::videoMonotonicRawNs();
                if (tensor.size() != input_per_sample) throw std::runtime_error("Unexpected sample size");
                std::copy(tensor.begin(), tensor.end(), batch.begin());
                executor.prepareInput(batch.data(), batch.size());
                const auto ready = jetson_visdrone::videoMonotonicRawNs();
                const auto inference_submit = jetson_visdrone::videoMonotonicRawNs();
                ++submitted;
                const auto timing = executor.run();
                const auto inference_complete = jetson_visdrone::videoMonotonicRawNs();
                const auto objects = vision::decodeDetections(executor.output(), output_per_sample,
                                                              geometry.image, 0.25f, 0.7f, 300);
                const auto postprocess_end = jetson_visdrone::videoMonotonicRawNs();
                detections << "{\"stream_id\":" << options.stream_id << ",\"frame_id\":" << i
                           << ",\"batch_id\":" << i << ",\"valid_mask\":[true,false,false,false],"
                           << "\"width\":1280,\"height\":720,\"pts_ns\":" << frame.pts_ns
                           << ",\"scheduled_release_ns\":" << frame.scheduled_release_ns
                           << ",\"detections\":[";
                for (std::size_t j = 0; j < objects.size(); ++j) {
                    const auto& d = objects[j];
                    detections << (j ? "," : "") << "{\"class_id\":" << d.class_id
                               << ",\"confidence\":" << d.confidence << ",\"box\":["
                               << d.x1 << ',' << d.y1 << ',' << d.x2 << ',' << d.y2 << "]}";
                }
                detections << "]}\n";
                detections.flush();  // complete JSON line visible to a local file consumer (not fsync durability)
                last_delivery = jetson_visdrone::videoMonotonicRawNs();
                const auto due = plan.dueAt(last_delivery);
                peak_backlog = std::max(peak_backlog, due - delivered);  // includes current in-flight frame
                ++delivered;
                ledger << options.stream_id << ',' << i << ',' << i << ",1," << frame.pts_ns << ','
                       << frame.scheduled_release_ns << ',' << frame.decoder_submit_ns << ','
                       << frame.decoder_output_ns << ',' << frame.sample_available_ns << ','
                       << frame.read_begin_ns << ',' << frame.read_end_ns << ',' << preprocess_begin << ','
                       << preprocess_end << ',' << ready << ',' << inference_submit << ',' << inference_complete
                       << ',' << postprocess_end << ',' << last_delivery << ',' << timing.h2d_ms << ','
                       << timing.inference_ms << ',' << timing.d2h_ms << ',' << objects.size() << ','
                       << due << ',' << due - delivered << '\n';
                ledger.flush();
                if (options.diagnostic && i == 0) {
                    saveRaw(out / "first_input_b4.f32", batch.data(), batch.size());
                    saveRaw(out / "first_output_b4.f32", executor.output(), executor.outputCount());
                    if (!cv::imwrite((out / "first_decoded.png").string(), image))
                        throw std::runtime_error("Cannot save first decoded frame");
                    vision::saveAnnotated((out / "first_detection.jpg").string(), image.clone(), objects);
                }
            }
            decoder_caps = decoder.decoderOutputCaps();
            app_caps = decoder.applicationCaps();
        } catch (const std::exception& e) { error = e.what(); }
        std::ofstream summary(out / "summary.json");
        summary.exceptions(std::ios::failbit | std::ios::badbit);
        summary << "{\n  \"scope\":\"single_stream_integration_observation_not_formal_performance\",\n"
                << "  \"engine\":" << quoted(options.engine) << ",\n  \"video\":" << quoted(options.video)
                << ",\n  \"stream_id\":" << options.stream_id << ",\n  \"fps_offered\":15,"
                << "\n  \"batch\":4,\n  \"contexts\":1,\n  \"launch\":\"enqueue\",\n"
                << "  \"valid_mask\":[true,false,false,false],\n  \"filler\":\"RGB114/255 all pixels\",\n"
                << "  \"preprocess\":\"existing CPU OpenCV letterbox\",\n  \"warmup_batches\":" << options.warmup
                << ",\n  \"diagnostic_first\":" << (options.diagnostic ? "true" : "false")
                << ",\n  \"planned_frames\":" << options.frames << ",\n  \"decoded_frames\":" << decoded
                << ",\n  \"submitted_batches\":" << submitted << ",\n  \"delivered_real_frames\":" << delivered
                << ",\n  \"remaining_planned_frames\":" << options.frames - delivered
                << ",\n  \"peak_due_minus_delivered_including_inflight\":" << peak_backlog
                << ",\n  \"schedule_start_raw_ns\":" << plan.start_raw_ns
                << ",\n  \"input_window_end_raw_ns\":" << (plan.enabled() ? plan.releaseNs(options.frames) : 0)
                << ",\n  \"last_delivery_raw_ns\":" << last_delivery
                << ",\n  \"engine_load_begin_raw_ns\":" << load_begin
                << ",\n  \"engine_load_end_raw_ns\":" << load_end
                << ",\n  \"warmup_end_raw_ns\":" << warmup_end
                << ",\n  \"delivery_boundary\":\"complete JSONL line flushed to local file; no fsync durability claim\","
                << "\n  \"compressed_prefetch\":true,\n  \"decoded_before_schedule\":false,"
                << "\n  \"decoder_src_caps\":" << quoted(decoder_caps)
                << ",\n  \"application_caps\":" << quoted(app_caps)
                << ",\n  \"error\":" << quoted(error)
                << ",\n  \"completed\":" << (error.empty() && delivered == options.frames ? "true" : "false")
                << "\n}\n";
        if (!error.empty()) { std::cerr << error << '\n'; return 1; }
        std::cout << "Completed " << delivered << " real frames (3 filler slots excluded per batch)\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
