#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace vision {

struct ImageSequenceOptions {
    std::string engine;
    std::string output_dir;
    std::vector<std::string> images;
    std::size_t warmup = 8;
    std::size_t repeat = 1;
    bool dump_input = false;
    bool benchmark = false;
    bool export_raw = false;
    std::string preprocess_backend = "cpu";
};

inline std::size_t parseCount(const std::string& text, const char* option) {
    std::size_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
        throw std::invalid_argument(std::string("Invalid count for ") + option + ": " + text);
    }
    return value;
}

inline std::size_t imageRequestCount(std::size_t image_count, std::size_t repeat) {
    if (image_count == 0 || repeat == 0) {
        throw std::invalid_argument("Provide at least one image and a positive repeat count");
    }
    if (repeat > std::numeric_limits<std::size_t>::max() / image_count) {
        throw std::invalid_argument("Image request count overflows");
    }
    return image_count * repeat;
}

inline ImageSequenceOptions parseImageSequenceOptions(int argc, char* argv[]) {
    if (argc < 4) throw std::invalid_argument("Engine, output directory and images are required");
    ImageSequenceOptions options;
    options.engine = argv[1];
    options.output_dir = argv[2];
    if (options.engine.empty() || options.output_dir.empty()) {
        throw std::invalid_argument("Engine and output paths must not be empty");
    }
    bool has_warmup = false;
    bool has_repeat = false;
    bool has_backend = false;
    for (int index = 3; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--warmup" || argument == "--repeat") {
            bool& already_seen = argument == "--warmup" ? has_warmup : has_repeat;
            if (already_seen || index + 1 >= argc) {
                throw std::invalid_argument("Missing or repeated option: " + argument);
            }
            already_seen = true;
            const auto count = parseCount(argv[++index], argument.c_str());
            if (argument == "--warmup") options.warmup = count;
            else options.repeat = count;
        } else if (argument == "--preprocess") {
            if (has_backend || index + 1 >= argc) {
                throw std::invalid_argument("Missing or repeated --preprocess");
            }
            has_backend = true;
            options.preprocess_backend = argv[++index];
            if (options.preprocess_backend != "cpu" && options.preprocess_backend != "cuda") {
                throw std::invalid_argument("--preprocess must be cpu or cuda");
            }
        } else if (argument == "--dump-input") {
            if (options.dump_input) throw std::invalid_argument("Repeated --dump-input");
            options.dump_input = true;
        } else if (argument == "--benchmark") {
            if (options.benchmark) throw std::invalid_argument("Repeated --benchmark");
            options.benchmark = true;
        } else if (argument == "--export-raw") {
            if (options.export_raw) throw std::invalid_argument("Repeated --export-raw");
            options.export_raw = true;
        } else if (argument.empty() || argument.rfind("--", 0) == 0) {
            throw std::invalid_argument("Unexpected argument: " + argument);
        } else {
            options.images.push_back(argument);
        }
    }
    if (options.benchmark && options.dump_input) {
        throw std::invalid_argument("--benchmark cannot be combined with --dump-input");
    }
    if (options.export_raw && (options.benchmark || options.repeat != 1)) {
        throw std::invalid_argument("--export-raw requires --repeat 1 and cannot use --benchmark");
    }
    imageRequestCount(options.images.size(), options.repeat);
    return options;
}

struct ImageTiming {
    double decode_ms = 0;
    double preprocess_ms = 0;
    double prepare_ms = 0;
    double h2d_ms = 0;
    double inference_ms = 0;
    double d2h_ms = 0;
    double transfer_inference_ms = 0;
    double postprocess_ms = 0;
    double request_ms = 0;
};

inline constexpr std::array<std::pair<const char*, double ImageTiming::*>, 9> kImageMetrics = {{
    {"decode_ms", &ImageTiming::decode_ms},
    {"preprocess_ms", &ImageTiming::preprocess_ms},
    {"prepare_ms", &ImageTiming::prepare_ms},
    {"h2d_ms", &ImageTiming::h2d_ms},
    {"inference_ms", &ImageTiming::inference_ms},
    {"d2h_ms", &ImageTiming::d2h_ms},
    {"transfer_inference_ms", &ImageTiming::transfer_inference_ms},
    {"postprocess_ms", &ImageTiming::postprocess_ms},
    {"request_ms", &ImageTiming::request_ms},
}};

struct ImageRequestIndex {
    std::size_t request_index;
    std::size_t repeat_index;
    std::size_t image_index;
};

// Process uses the same caller-owned session for every image. Warmup runs the
// full image path and discards its result; only measured requests reach save.
// This is serial batch-size-1 processing, not a larger TensorRT model batch.
// Measured hooks bracket the complete loop, including save callbacks and result
// destruction. Warmup results have already been destroyed before begin_measured.
// Exceptions stop immediately; end_measured is called only for a complete loop.
template <class Process, class Save, class BeginMeasured, class EndMeasured>
void runImageSequence(std::size_t image_count, std::size_t warmup,
                      std::size_t repeat, Process&& process, Save&& save,
                      BeginMeasured&& begin_measured, EndMeasured&& end_measured) {
    imageRequestCount(image_count, repeat);
    for (std::size_t index = 0; index < warmup; ++index) {
        process(index % image_count);
    }
    begin_measured();
    std::size_t request = 0;
    for (std::size_t round = 0; round < repeat; ++round) {
        for (std::size_t image = 0; image < image_count; ++image) {
            auto result = process(image);
            save(ImageRequestIndex{request++, round, image}, result);
        }
    }
    end_measured();
}

template <class Process, class Save>
void runImageSequence(std::size_t image_count, std::size_t warmup,
                      std::size_t repeat, Process&& process, Save&& save) {
    runImageSequence(image_count, warmup, repeat, std::forward<Process>(process),
                     std::forward<Save>(save), [] {}, [] {});
}

struct ImageMetricSummary {
    double mean_ms;
    double p50_ms;
    double p95_ms;
};

inline ImageMetricSummary summarizeImageMetric(std::vector<double> values) {
    if (values.empty()) throw std::invalid_argument("Cannot summarize zero image requests");
    double mean = 0;
    std::size_t count = 0;
    for (double value : values) {
        if (!std::isfinite(value) || value < 0) {
            throw std::invalid_argument("Image timings must be finite and nonnegative");
        }
        mean += (value - mean) / static_cast<double>(++count);
    }
    std::sort(values.begin(), values.end());
    // Integer nearest-rank indices: ceil(N*0.50)-1 and ceil(N*0.95)-1.
    return {mean, values[(values.size() - 1) / 2], values[values.size() - values.size() / 20 - 1]};
}

}  // namespace vision
