#include "jetson_visdrone/tensorrt_executor.hpp"
#include "detection_output.hpp"
#include "image_preprocess.hpp"
#include "image_sequence.hpp"
#include "raw_quality_output.hpp"
#ifdef JETSON_VISDRONE_HAS_CUDA_PREPROCESS
#include "jetson_visdrone/tensorrt_executor_cuda.hpp"
#include "cuda_image_preprocess.hpp"
#endif
#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

struct CudaStageTiming {
    double upload_ms = 0;
    double kernel_ms = 0;
    double input_stage_ms = 0;
};
constexpr std::array<std::pair<const char*, double CudaStageTiming::*>, 3> kCudaMetrics = {{
    {"upload_ms", &CudaStageTiming::upload_ms},
    {"kernel_ms", &CudaStageTiming::kernel_ms},
    {"input_stage_ms", &CudaStageTiming::input_stage_ms},
}};

struct ImageResult {
    cv::Mat image;
    vision::LetterboxGeometry geometry;
    std::vector<float> input;
    std::vector<vision::Detection> detections;
    vision::ImageTiming timing;
    CudaStageTiming cuda_timing;
};
struct Record {
    vision::ImageRequestIndex index;
    vision::ImageTiming timing;
    CudaStageTiming cuda_timing;
};
struct LoopTiming {
    double milliseconds = 0;
    std::int64_t start_unix_ns = 0;
    std::int64_t end_unix_ns = 0;
};

std::int64_t unixNanoseconds() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

double milliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

ImageResult processImage(jetson_visdrone::TensorRTExecutor& executor, const std::string& path,
                         bool decode = true) {
    ImageResult result;
    const auto start = Clock::now();
    result.image = cv::imread(path, cv::IMREAD_COLOR);
    if (result.image.empty()) throw std::runtime_error("Cannot read image: " + path);
    const auto read_end = Clock::now();
    result.geometry = vision::letterboxGeometry(result.image.cols, result.image.rows);
    result.input = vision::preprocessImage(result.image, result.geometry);
    const auto preprocess_end = Clock::now();
    executor.prepareInput(result.input.data(), result.input.size());
    const auto prepared = Clock::now();
    const auto inference = executor.run();
    const auto inference_end = Clock::now();
    if (decode) result.detections = vision::decodeDetections(executor.output(), executor.outputCount(), result.geometry.image);
    const auto postprocess_end = Clock::now();
    result.timing = {milliseconds(start, read_end), milliseconds(read_end, preprocess_end),
                     milliseconds(preprocess_end, prepared), inference.h2d_ms,
                     inference.inference_ms, inference.d2h_ms, inference.wall_ms,
                     milliseconds(inference_end, postprocess_end), milliseconds(start, postprocess_end)};
    return result;
}

#ifdef JETSON_VISDRONE_HAS_CUDA_PREPROCESS
// One-time capacity scan, outside warmup and measured requests. Pixels are not
// cached: every request below still reads and decodes its image.
std::size_t sourceCapacity(const std::vector<std::string>& paths) {
    std::size_t capacity = 0;
    for (const auto& path : paths) {
        const auto image = cv::imread(path, cv::IMREAD_COLOR);
        if (image.empty()) throw std::runtime_error("Cannot read image: " + path);
        if (image.total() > std::numeric_limits<std::size_t>::max() / 3) {
            throw std::runtime_error("Source image byte count overflows");
        }
        capacity = std::max(capacity, image.total() * 3);
    }
    return capacity;
}

ImageResult processCudaImage(jetson_visdrone::TensorRTExecutor& executor,
                             vision::CudaImagePreprocessor& preprocess, const std::string& path,
                             bool decode = true) {
    ImageResult result;
    const auto start = Clock::now();
    result.image = cv::imread(path, cv::IMREAD_COLOR);
    if (result.image.empty()) throw std::runtime_error("Cannot read image: " + path);
    const auto read_end = Clock::now();
    result.geometry = vision::letterboxGeometry(result.image.cols, result.image.rows);
    const auto geometry_end = Clock::now();
    preprocess.prepare(result.image, result.geometry);
    const auto prepared = Clock::now();
    const auto inference = executor.runWithCudaInput(jetson_visdrone::CudaInputWriter{
        [&](float* destination, std::size_t count, cudaStream_t stream) {
            preprocess.enqueue(destination, count, stream);
        }});
    const auto inference_end = Clock::now();
    if (decode) result.detections = vision::decodeDetections(executor.output(), executor.outputCount(), result.geometry.image);
    const auto postprocess_end = Clock::now();
    // Completed stream: querying producer events does not introduce a second
    // wait or download the tensor. Profiling bookkeeping is outside request_ms.
    const auto gpu = preprocess.timing();
    result.cuda_timing = {gpu.upload_ms, gpu.kernel_ms, inference.input_stage_ms};
    result.timing = {milliseconds(start, read_end), milliseconds(read_end, geometry_end),
                     milliseconds(geometry_end, prepared), gpu.upload_ms,
                     inference.inference_ms, inference.d2h_ms, inference.wall_ms,
                     milliseconds(inference_end, postprocess_end), milliseconds(start, postprocess_end)};
    return result;
}
#endif

std::string requestName(std::size_t index) {
    std::ostringstream text;
    text << std::setw(4) << std::setfill('0') << index;
    return text.str();
}

void writeCsvString(std::ostream& output, const std::string& value) {
    output << '"';
    for (char character : value) {
        if (character == '"') output << '"';
        output << character;
    }
    output << '"';
}

const char* outputPolicy(const vision::ImageSequenceOptions& options) {
    return options.export_raw ? "raw_outputs_for_quality" :
           (options.benchmark ? "timing_only" : "per_request_artifacts");
}

void saveTimings(const fs::path& path, const vision::ImageSequenceOptions& options,
                 const std::vector<Record>& records) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Cannot open timing CSV: " + path.string());
    file << "request_index,repeat_index,image_index,image_path";
    for (const auto& metric : vision::kImageMetrics) file << ',' << metric.first;
    file << '\n' << std::setprecision(17);
    for (const auto& record : records) {
        file << record.index.request_index << ',' << record.index.repeat_index << ',' << record.index.image_index << ',';
        writeCsvString(file, options.images[record.index.image_index]);
        for (const auto& metric : vision::kImageMetrics) file << ',' << record.timing.*metric.second;
        file << '\n';
    }
    file.close();
    if (!file) throw std::runtime_error("Cannot write timing CSV: " + path.string());
}

void saveCudaTimings(const fs::path& path, const std::vector<Record>& records) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Cannot open CUDA timing CSV: " + path.string());
    file << "request_index,upload_ms,kernel_ms,input_stage_ms\n" << std::setprecision(17);
    for (const auto& record : records) {
        file << record.index.request_index;
        for (const auto& metric : kCudaMetrics) file << ',' << record.cuda_timing.*metric.second;
        file << '\n';
    }
    file.close();
    if (!file) throw std::runtime_error("Cannot write CUDA timing CSV: " + path.string());
}

void saveSummary(const fs::path& path, const vision::ImageSequenceOptions& options,
                  const std::vector<Record>& records, double engine_load_ms,
                  double preprocess_setup_ms, const LoopTiming& loop) {
    if (!std::isfinite(loop.milliseconds) || loop.milliseconds <= 0) {
        throw std::runtime_error("Measured loop duration must be finite and positive");
    }
    const double throughput = static_cast<double>(records.size()) * 1000.0 / loop.milliseconds;
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Cannot open summary: " + path.string());
    file << std::setprecision(17)
         << "{\n  \"version\": 1, \"host_memory\": \"pinned\", \"executor_load_count\": 1,\n"
         << "  \"preprocess_backend\": \"" << options.preprocess_backend << "\",\n"
         << "  \"benchmark_mode\": " << (options.benchmark ? "true" : "false") << ",\n"
         << "  \"output_policy\": \"" << outputPolicy(options) << "\",\n"
         << "  \"warmup_iterations\": " << options.warmup << ", \"repeat\": " << options.repeat
         << ", \"image_count\": " << options.images.size() << ", \"measured_requests\": " << records.size()
         << ",\n  \"engine_load_ms\": " << engine_load_ms
         << ",\n  \"preprocess_setup_ms\": " << preprocess_setup_ms
         << ",\n  \"measured_loop_ms\": " << loop.milliseconds
         << ",\n  \"measured_loop_start_unix_ns\": " << loop.start_unix_ns
         << ",\n  \"measured_loop_end_unix_ns\": " << loop.end_unix_ns
         << ",\n  \"throughput_requests_per_second\": " << throughput
         << ",\n  \"measured_loop_scope\": \"measured requests including result destruction and record bookkeeping; "
            "excludes setup, warmup and final timing files; per-request artifacts and logging follow output_policy\""
         << ",\n  \"percentile_method\": \"nearest-rank\",\n"
         << "  \"timing_scope\": \"decode through postprocess; excludes engine setup, warmup, saving and logging\",\n"
         << "  \"metrics\": {\n";
    std::cout << "Measured request summaries (nearest-rank; excludes setup, warmup, saves and logging):\n";
    for (std::size_t index = 0; index < vision::kImageMetrics.size(); ++index) {
        const auto& metric = vision::kImageMetrics[index];
        std::vector<double> values;
        values.reserve(records.size());
        for (const auto& record : records) values.push_back(record.timing.*metric.second);
        const auto summary = vision::summarizeImageMetric(std::move(values));
        file << "    \"" << metric.first << "\": {\"mean_ms\": " << summary.mean_ms
             << ", \"p50_ms\": " << summary.p50_ms << ", \"p95_ms\": " << summary.p95_ms << '}'
             << (index + 1 == vision::kImageMetrics.size() ? "\n" : ",\n");
        std::cout << "  " << metric.first << ": mean " << summary.mean_ms << ", P50 "
                  << summary.p50_ms << ", P95 " << summary.p95_ms << " ms\n";
    }
    file << "  }";
    if (options.preprocess_backend == "cuda") {
        file << ",\n  \"cuda_metrics\": {\n";
        for (std::size_t index = 0; index < kCudaMetrics.size(); ++index) {
            const auto& metric = kCudaMetrics[index];
            std::vector<double> values;
            values.reserve(records.size());
            for (const auto& record : records) values.push_back(record.cuda_timing.*metric.second);
            const auto stats = vision::summarizeImageMetric(std::move(values));
            file << "    \"" << metric.first << "\": {\"mean_ms\": " << stats.mean_ms
                 << ", \"p50_ms\": " << stats.p50_ms << ", \"p95_ms\": " << stats.p95_ms << '}'
                 << (index + 1 == kCudaMetrics.size() ? "\n" : ",\n");
            std::cout << "  CUDA " << metric.first << ": mean " << stats.mean_ms << ", P50 "
                      << stats.p50_ms << ", P95 " << stats.p95_ms << " ms\n";
        }
        file << "  }";
    }
    std::cout << "Measured loop: " << loop.milliseconds << " ms, throughput " << throughput
              << " requests/s (includes loop bookkeeping; output policy: "
              << outputPolicy(options) << ")\n";
    file << "\n}\n";
    file.close();
    if (!file) throw std::runtime_error("Cannot write summary: " + path.string());
}
}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string(argv[1]) == "--capabilities") {
        std::cout << "preprocess=cpu";
#ifdef JETSON_VISDRONE_HAS_CUDA_PREPROCESS
        std::cout << ",cuda";
#endif
        std::cout << '\n';
        return 0;
    }
    vision::ImageSequenceOptions options;
    try {
        options = vision::parseImageSequenceOptions(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what()
                  << "\nUsage: detect_images <engine> <new-output-dir> <image1> [image2 ...]"
                     " [--warmup N] [--repeat N] [--preprocess cpu|cuda] [--dump-input] [--benchmark|--export-raw]\n";
        return 1;
    }
    try {
#ifndef JETSON_VISDRONE_HAS_CUDA_PREPROCESS
        if (options.preprocess_backend == "cuda") {
            throw std::runtime_error("This build has no CUDA preprocessing; configure with -DJETSON_VISDRONE_CUDA_PREPROCESS=ON");
        }
#endif
        const fs::path output = options.output_dir;
        if (fs::exists(output) || fs::is_symlink(output)) {
            throw std::runtime_error("Output directory already exists; choose a new path: " + output.string());
        }
        if (!fs::is_regular_file(options.engine)) throw std::runtime_error("Cannot open engine: " + options.engine);
        // Fail missing inputs before loading a model or creating result files.
        for (auto& path : options.images) {
            if (!fs::is_regular_file(path)) throw std::runtime_error("Cannot read image: " + path);
            path = fs::canonical(path).string();
        }
        const auto setup_start = Clock::now();
        // The only Executor construction: same context, GPU buffers and stream
        // remain alive through warmup and every measured image below.
        jetson_visdrone::TensorRTExecutor executor(options.engine, jetson_visdrone::HostMemoryMode::Pinned);
        if (executor.inputShape() != std::vector<std::int64_t>({1, 3, 640, 640}) ||
            executor.outputShape() != std::vector<std::int64_t>({1, 15, 8400})) {
            throw std::runtime_error("Expected images [1,3,640,640] and output0 [1,15,8400]");
        }
        const double engine_load_ms = milliseconds(setup_start, Clock::now());
        double preprocess_setup_ms = 0;
#ifdef JETSON_VISDRONE_HAS_CUDA_PREPROCESS
        // Declared after executor: producer resources are released first.
        std::unique_ptr<vision::CudaImagePreprocessor> cuda_preprocess;
        if (options.preprocess_backend == "cuda") {
            const auto preprocess_setup_start = Clock::now();
            cuda_preprocess = std::make_unique<vision::CudaImagePreprocessor>(sourceCapacity(options.images));
            preprocess_setup_ms = milliseconds(preprocess_setup_start, Clock::now());
        }
#endif
        std::vector<Record> records;
        records.reserve(vision::imageRequestCount(options.images.size(), options.repeat));
        if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
        if (!fs::create_directory(output)) {
            throw std::runtime_error("Output directory already exists; choose a new path: " + output.string());
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "Executor loads: 1\nHost memory: pinned\nEngine + buffer setup: " << engine_load_ms << " ms\n"
                  << "Preprocess backend: " << options.preprocess_backend << '\n'
                  << "Preprocess setup (outside requests): " << preprocess_setup_ms << " ms\n"
                  << "Output policy: " << outputPolicy(options) << '\n'
                  << "Images: " << options.images.size() << ", warmup requests: " << options.warmup
                  << ", repeats: " << options.repeat << '\n';
        LoopTiming loop;
        Clock::time_point measured_start;
        vision::runImageSequence(options.images.size(), options.warmup, options.repeat,
            [&](std::size_t image) {
#ifdef JETSON_VISDRONE_HAS_CUDA_PREPROCESS
                if (cuda_preprocess) return processCudaImage(executor, *cuda_preprocess, options.images[image], !options.export_raw);
#endif
                return processImage(executor, options.images[image], !options.export_raw);
            },
            [&](const vision::ImageRequestIndex& index, const ImageResult& result) {
                records.push_back({index, result.timing, result.cuda_timing});
                if (options.benchmark) return;
                const fs::path directory = output / requestName(index.request_index);
                fs::create_directory(directory);
                if (options.export_raw) {
                    vision::saveRawQualityOutput(directory, result.geometry, executor.output(), executor.outputCount());
                } else {
                    vision::saveAnnotated((directory / "annotated.png").string(), result.image.clone(), result.detections);
                    vision::saveJson((directory / "detections.json").string(), result.geometry, result.detections);
                }
                if (options.dump_input) {
                    if (options.preprocess_backend == "cuda") {
                        std::vector<float> diagnostic_input(executor.inputCount());
                        executor.copyDeviceInputToHost(diagnostic_input.data(), diagnostic_input.size());
                        vision::saveInput((directory / "input.bin").string(), diagnostic_input);
                    } else {
                        vision::saveInput((directory / "input.bin").string(), result.input);
                    }
                }
                std::cout << "Request " << index.request_index << ", repeat " << index.repeat_index
                          << ", image " << index.image_index << ": " << options.images[index.image_index]
                          << ", detections " << result.detections.size()
                          << ", request " << result.timing.request_ms << " ms\n";
            },
            [&] {
                // Epoch bounds support aligning board telemetry; elapsed time
                // and throughput use only the monotonic clock.
                loop.start_unix_ns = unixNanoseconds();
                measured_start = Clock::now();
            },
            [&] {
                const auto measured_end = Clock::now();
                loop.end_unix_ns = unixNanoseconds();
                loop.milliseconds = milliseconds(measured_start, measured_end);
            });
        saveTimings(output / "timings.csv", options, records);
        if (options.preprocess_backend == "cuda") saveCudaTimings(output / "cuda_timings.csv", records);
        saveSummary(output / "summary.json", options, records, engine_load_ms, preprocess_setup_ms, loop);
        std::cout << "Saved " << records.size() << " measured requests to: " << output.string() << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 2;
    }
    return 0;
}
