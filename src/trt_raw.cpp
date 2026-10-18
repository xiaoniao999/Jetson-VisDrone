#include "jetson_visdrone/tensorrt_executor.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

struct Options {
    std::size_t warmup = 0;
    std::size_t runs = 1;
    bool pinned = false;
};

std::size_t parseCount(const char* value, const char* option) {
    const std::string text(value);
    std::size_t count = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(),
                                        count);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
        count > 100000) {
        throw std::invalid_argument(std::string("Invalid ") + option +
                                    " count (expected 0..100000)");
    }
    return count;
}

Options parseOptions(int argc, char* argv[]) {
    if (argc < 4 || (argc - 4) % 2 != 0) {
        throw std::invalid_argument("Usage: trt_raw <engine> <input.bin> "
                                    "<output.bin> [--warmup N] [--runs N] "
                                    "[--host-memory pageable|pinned]");
    }
    Options options;
    bool seen_warmup = false;
    bool seen_runs = false;
    bool seen_host_memory = false;
    for (int i = 4; i < argc; i += 2) {
        const std::string option(argv[i]);
        if (option == "--warmup" && !seen_warmup) {
            options.warmup = parseCount(argv[i + 1], "warmup");
            seen_warmup = true;
        } else if (option == "--runs" && !seen_runs) {
            options.runs = parseCount(argv[i + 1], "runs");
            seen_runs = true;
        } else if (option == "--host-memory" && !seen_host_memory) {
            const std::string mode(argv[i + 1]);
            if (mode != "pageable" && mode != "pinned") {
                throw std::invalid_argument(
                    "--host-memory must be pageable or pinned");
            }
            options.pinned = (mode == "pinned");
            seen_host_memory = true;
        } else {
            throw std::invalid_argument("Unknown or repeated option: " + option);
        }
    }
    if (options.runs == 0) {
        throw std::invalid_argument("--runs must be greater than zero");
    }
    return options;
}

double nearestRank(const std::vector<double>& sorted, double fraction) {
    const auto rank = static_cast<std::size_t>(
        std::ceil(fraction * static_cast<double>(sorted.size())));
    return sorted[std::max<std::size_t>(1, rank) - 1];
}

void printSummary(const char* label, std::vector<double> values) {
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) /
                        static_cast<double>(values.size());
    std::sort(values.begin(), values.end());
    std::cout << label << ": mean " << mean
              << ", P50 " << nearestRank(values, 0.50)
              << ", P95 " << nearestRank(values, 0.95) << " ms\n";
}

std::vector<float> readInput(const std::string& path, std::size_t count) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != static_cast<std::streamoff>(count * sizeof(float))) {
        throw std::runtime_error("Input size does not match engine shape: " + path);
    }
    std::vector<float> values(count);
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(values.data()),
                   static_cast<std::streamsize>(count * sizeof(float)))) {
        throw std::runtime_error("Cannot read input: " + path);
    }
    return values;
}

}  // namespace

int main(int argc, char* argv[]) {
    Options options;
    try {
        options = parseOptions(argc, argv);
    } catch (const std::invalid_argument& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }

    try {
        jetson_visdrone::TensorRTExecutor executor(
            argv[1], options.pinned ? jetson_visdrone::HostMemoryMode::Pinned
                                    : jetson_visdrone::HostMemoryMode::Pageable);
        const auto inputCount = executor.inputCount();
        const auto outputCount = executor.outputCount();
        const auto input = readInput(argv[2], inputCount);
        executor.prepareInput(input.data(), input.size());

        for (std::size_t i = 0; i < options.warmup; ++i) {
            executor.run();
        }
        std::vector<double> h2d_times;
        std::vector<double> inference_times;
        std::vector<double> d2h_times;
        std::vector<double> wall_times;
        h2d_times.reserve(options.runs);
        inference_times.reserve(options.runs);
        d2h_times.reserve(options.runs);
        wall_times.reserve(options.runs);
        for (std::size_t i = 0; i < options.runs; ++i) {
            const jetson_visdrone::InferenceTiming timing = executor.run();
            h2d_times.push_back(timing.h2d_ms);
            inference_times.push_back(timing.inference_ms);
            d2h_times.push_back(timing.d2h_ms);
            wall_times.push_back(timing.wall_ms);
        }

        std::ofstream file(argv[3], std::ios::binary);
        if (!file.write(reinterpret_cast<const char*>(executor.output()),
                        static_cast<std::streamsize>(outputCount * sizeof(float)))) {
            throw std::runtime_error("Cannot write output file");
        }
        std::cout << "Input values: " << inputCount
                  << ", output values: " << outputCount << '\n';
        std::cout << "Saved raw output: " << argv[3] << '\n';
        std::cout << "Host memory: "
                  << (options.pinned ? "pinned" : "pageable") << '\n';
        std::cout << "Warmup iterations: " << options.warmup
                  << ", measured iterations: " << options.runs << '\n';
        std::cout << std::fixed << std::setprecision(3);
        if (options.runs == 1) {
            std::cout << "Single-run CUDA event H2D: " << h2d_times[0]
                      << " ms\n"
                      << "Single-run CUDA event TensorRT interval: "
                      << inference_times[0] << " ms\n"
                      << "Single-run CUDA event D2H: " << d2h_times[0]
                      << " ms\n"
                      << "Single-run host transfer + inference wall time: "
                      << wall_times[0] << " ms\n";
        } else {
            std::cout << "Latency summary (nearest-rank P50/P95):\n";
            printSummary("CUDA event H2D", h2d_times);
            printSummary("CUDA event TensorRT interval", inference_times);
            printSummary("CUDA event D2H", d2h_times);
            printSummary("Host transfer + inference wall time", wall_times);
        }
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 2;
    }
    return 0;
}
