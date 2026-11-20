#include "jetson_visdrone/slot_preparation_workers.hpp"
#include "reusable_image_preprocess.hpp"

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char **argv) {
    try {
        if (argc != 3 && argc != 4)
            throw std::invalid_argument("preprocess_parallel_test JPEG_DIRECTORY REPORT [WORKERS]");
        const unsigned worker_count = argc == 4 ? std::stoul(argv[3]) : 4;
        constexpr std::size_t elements = 3 * 640 * 640;
        std::array<cv::Mat, 4> images;
        std::array<vision::ImagePreprocessScratch, 4> scratch;
        std::vector<float> expected(4 * elements), actual(4 * elements);
        vision::ImagePreprocessScratch reference_scratch;
        for (unsigned slot = 0; slot < 4; ++slot) {
            const auto path =
                std::filesystem::path(argv[1]) / ("stream" + std::to_string(slot)) / "000123.jpg";
            images[slot] = cv::imread(path.string(), cv::IMREAD_COLOR);
            const auto &image = images[slot];
            vision::preprocessImageInto(image, vision::letterboxGeometry(image.cols, image.rows),
                                        expected.data() + slot * elements, reference_scratch, true);
        }
        jetson_visdrone::SlotPreparationWorkers workers(worker_count);
        std::atomic<unsigned> finished{0};
        bool rejected = false;
        try {
            workers.run([&](unsigned slot) {
                ++finished;
                if (slot == 0)
                    throw std::runtime_error("deliberate slot error");
            });
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        if (!rejected || finished != 4)
            throw std::runtime_error("Slot exception did not join all outstanding work");

        // Repeated batches exercise scratch reuse and disjoint slot ownership.
        for (unsigned batch = 0; batch < 3; ++batch) {
            std::fill(actual.begin(), actual.end(), -1.0f);
            workers.run([&](unsigned slot) {
                const auto &image = images[slot];
                vision::preprocessImageInto(image,
                                            vision::letterboxGeometry(image.cols, image.rows),
                                            actual.data() + slot * elements, scratch[slot], true);
            });
            if (std::memcmp(expected.data(), actual.data(), actual.size() * sizeof(float)))
                throw std::runtime_error("Parallel tensor/slot differs from serial preparation");
        }
        std::ofstream report(argv[2]);
        report.exceptions(std::ios::badbit | std::ios::failbit);
        report << "{\"passed\":true,\"bitwise_equal\":true,\"batches\":3,\"slots\":4,"
                  "\"compared_values\":14745600,\"exception_joins_all_slots\":true,\"workers\":"
               << worker_count << "}\n";
        std::cout << "PASS: disjoint slot tensors, scratch reuse, join before exception\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
