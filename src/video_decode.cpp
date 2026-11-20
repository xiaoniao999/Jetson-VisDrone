#include "jetson_visdrone/video_decoder.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace {
std::string json(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << c;
    }
    return out.str() + '"';
}

struct Result {
    std::size_t frames = 0;
    std::int64_t first_pts = -1, last_pts = -1, start_ns = 0, end_ns = 0;
    std::uint64_t copied_bytes = 0;
    bool eos = false;
    std::string decoder_caps, app_caps, error;
};

void decode(const std::string& file, jetson_visdrone::VideoDecodeBackend backend,
            const std::filesystem::path& out, std::size_t stream_id,
            std::size_t max_frames, Result& result) {
    try {
        std::ofstream ledger(out / ("stream" + std::to_string(stream_id) + ".csv"));
        ledger.exceptions(std::ios::failbit | std::ios::badbit);
        ledger << "stream_id,frame_id,pts_ns,duration_ns,read_begin_raw_ns,read_end_raw_ns,"
                  "width,height,mapped_stride,owned_stride,owned_bytes\n";
        jetson_visdrone::VideoDecoder decoder(file, backend);
        result.start_ns = decoder.startTimeNs();
        jetson_visdrone::DecodedVideoFrame frame;
        while (!max_frames || result.frames < max_frames) {
            if (!decoder.read(frame)) { result.eos = true; break; }
            // This executable validates the frozen 720p/15 FPS input contract.
            const auto expected_pts = static_cast<std::int64_t>(frame.frame_id * 1000000000ULL / 15);
            if (frame.width != 1280 || frame.height != 720 ||
                std::abs(frame.pts_ns - expected_pts) > 1)
                throw std::runtime_error("Frozen 720p/15FPS input contract mismatch");
            if (!result.frames) {
                result.first_pts = frame.pts_ns;
                // One PPM for inspecting channel order and geometry; outside performance claims.
                std::ofstream preview(out / ("stream" + std::to_string(stream_id) + "_first.ppm"), std::ios::binary);
                preview.exceptions(std::ios::failbit | std::ios::badbit);
                preview << "P6\n" << frame.width << ' ' << frame.height << "\n255\n";
                std::vector<char> rgb(frame.bgr.size());
                for (std::size_t i = 0; i < rgb.size(); i += 3) {
                    rgb[i] = static_cast<char>(frame.bgr[i + 2]);
                    rgb[i + 1] = static_cast<char>(frame.bgr[i + 1]);
                    rgb[i + 2] = static_cast<char>(frame.bgr[i]);
                }
                preview.write(rgb.data(), static_cast<std::streamsize>(rgb.size()));
            }
            ledger << stream_id << ',' << frame.frame_id << ',' << frame.pts_ns << ','
                   << frame.duration_ns << ',' << frame.read_begin_ns << ',' << frame.read_end_ns
                   << ',' << frame.width << ',' << frame.height << ',' << frame.source_stride_bytes
                   << ',' << frame.stride_bytes << ',' << frame.bgr.size() << '\n';
            ++result.frames;
            result.last_pts = frame.pts_ns;
            result.copied_bytes += frame.bgr.size();
        }
        result.decoder_caps = decoder.decoderOutputCaps();
        result.app_caps = decoder.applicationCaps();
        result.end_ns = jetson_visdrone::videoMonotonicRawNs();
    } catch (const std::exception& e) { result.error = e.what(); }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string backend_name, output;
        std::size_t max_frames = 0;
        std::vector<std::string> files;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if ((arg == "--backend" || arg == "--output" || arg == "--max-frames") && i + 1 < argc) {
                const std::string value = argv[++i];
                if (arg == "--backend") backend_name = value;
                else if (arg == "--output") output = value;
                else {
                    std::size_t consumed = 0;
                    if (value.empty() || value[0] == '-') throw std::invalid_argument("Invalid frame limit");
                    max_frames = std::stoull(value, &consumed);
                    if (consumed != value.size()) throw std::invalid_argument("Invalid frame limit");
                }
            } else if (arg.rfind("--", 0) == 0) throw std::invalid_argument("Unknown/incomplete option: " + arg);
            else files.push_back(arg);
        }
        if ((backend_name != "jetson" && backend_name != "software") || output.empty() ||
            files.empty() || files.size() > 4) {
            std::cerr << "Usage: video_decode --backend jetson|software --output NEW_DIR "
                         "[--max-frames N] INPUT.mp4 [up to 4 files]\n";
            return 2;
        }
        if (!std::filesystem::create_directory(output))
            throw std::runtime_error("Output directory exists; choose a new run directory");
        const auto backend = backend_name == "jetson" ? jetson_visdrone::VideoDecodeBackend::Jetson
                                                      : jetson_visdrone::VideoDecodeBackend::Software;
        std::vector<Result> results(files.size());
        std::vector<std::thread> workers;
        // On resource failure, finish already-started threads before propagating.
        try {
            for (std::size_t i = 0; i < files.size(); ++i)
                workers.emplace_back(decode, std::cref(files[i]), backend, std::filesystem::path(output),
                                     i, max_frames, std::ref(results[i]));
        } catch (...) { for (auto& worker : workers) worker.join(); throw; }
        for (auto& worker : workers) worker.join();
        std::ofstream summary(std::filesystem::path(output) / "summary.json");
        summary.exceptions(std::ios::failbit | std::ios::badbit);
        summary << "{\n  \"scope\": \"decode_and_host_BGR_copy_only_no_inference_no_realtime_acceptance\",\n"
                   "  \"backend\": " << json(backend_name) << ",\n  \"max_frames_per_stream\": " << max_frames
                << ",\n  \"read_ahead\": true,\n  \"queue_max_buffers\": 2,\n"
                   "  \"appsink_max_buffers\": 2,\n  \"drop\": false,\n  \"streams\": [\n";
        bool pass = true;
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            pass = pass && r.error.empty() && r.frames > 0;
            summary << (i ? ",\n" : "") << "    {\"stream_id\": " << i << ", \"file\": " << json(files[i])
                    << ", \"frames\": " << r.frames << ", \"eos\": " << (r.eos ? "true" : "false")
                    << ", \"first_pts_ns\": " << r.first_pts << ", \"last_pts_ns\": " << r.last_pts
                    << ", \"pipeline_start_raw_ns\": " << r.start_ns << ", \"end_raw_ns\": " << r.end_ns
                    << ", \"application_copy_bytes\": " << r.copied_bytes
                    << ", \"decoder_src_caps\": " << json(r.decoder_caps)
                    << ", \"application_caps\": " << json(r.app_caps)
                    << ", \"error\": " << json(r.error) << '}';
        }
        summary << "\n  ],\n  \"decode_success\": " << (pass ? "true" : "false") << "\n}\n";
        std::cout << (pass ? "DECODE_COMPLETE " : "DECODE_FAILED ") << output << '\n';
        return pass ? 0 : 1;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
