#include "reusable_image_preprocess.hpp"

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

namespace {
constexpr std::size_t elements = 3 * 640 * 640;
using Clock = std::chrono::steady_clock;

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return (values[values.size() / 2 - 1] + values[values.size() / 2]) / 2;
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("preprocess_lookup_test JPEG_DIRECTORY REPORT");
        const auto &table = vision::normalizedByteTable();
        for (unsigned i = 0; i < table.size(); ++i) {
            const float expected = static_cast<float>(i) / 255.0f;
            if (std::memcmp(&expected, &table[i], sizeof(float)))
                throw std::runtime_error("Byte normalization differs");
        }

        std::vector<cv::Mat> images;
        std::vector<float> baseline(elements), candidate(elements);
        vision::ImagePreprocessScratch reference_scratch, candidate_scratch;
        std::size_t compared = 0;
        for (const auto *frame : {"000000.jpg", "000123.jpg", "000240.jpg"}) {
            for (unsigned stream = 0; stream < 4; ++stream) {
                const auto path =
                    std::filesystem::path(argv[1]) / ("stream" + std::to_string(stream)) / frame;
                images.push_back(cv::imread(path.string(), cv::IMREAD_COLOR));
                const auto &image = images.back();
                const auto geometry = vision::letterboxGeometry(image.cols, image.rows);
                vision::preprocessImageInto(image, geometry, baseline.data(), reference_scratch);
                vision::preprocessImageInto(image, geometry, candidate.data(), candidate_scratch,
                                            true);
                if (std::memcmp(baseline.data(), candidate.data(), elements * sizeof(float)))
                    throw std::runtime_error("Prepared tensor differs, including padding/geometry");
                compared += elements;
            }
        }

        // CPU-only screening, not a video FPS claim. Reverse the order each pair
        // to reduce warm-cache/temperature bias; real video measurement follows.
        std::array<std::vector<double>, 2> times;
        std::array<vision::ImagePreprocessScratch, 2> scratch;
        std::vector<float> batch(4 * elements);
        for (unsigned pair = 0; pair < 8; ++pair) {
            for (unsigned step = 0; step < 2; ++step) {
                const unsigned mode = (pair + step) % 2;
                const auto start = Clock::now();
                for (unsigned slot = 0; slot < 4; ++slot) {
                    const auto &image = images[(pair % 3) * 4 + slot];
                    vision::preprocessImageInto(
                        image, vision::letterboxGeometry(image.cols, image.rows),
                        batch.data() + slot * elements, scratch[mode], mode != 0);
                }
                times[mode].push_back(
                    std::chrono::duration<double, std::milli>(Clock::now() - start).count());
            }
        }
        std::ofstream report(argv[2]);
        report.exceptions(std::ios::badbit | std::ios::failbit);
        report << std::setprecision(12)
               << "{\"passed\":true,\"bitwise_equal\":true,\"byte_values\":256,\"images\":12,"
                  "\"compared_values\":"
               << compared
               << ",\"cpu_only\":true,\"divide_median_ms_per_batch\":" << median(times[0])
               << ",\"lookup_median_ms_per_batch\":" << median(times[1]) << ",\"pairs\":[";
        for (unsigned i = 0; i < times[0].size(); ++i)
            report << (i ? "," : "") << '[' << times[0][i] << ',' << times[1][i] << ']';
        report << "]}\n";
        std::cout << "PASS: exact byte normalization and " << compared
                  << " tensor values; CPU batch " << median(times[0]) << " -> " << median(times[1])
                  << " ms\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
