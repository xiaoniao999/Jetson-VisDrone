#include "jetson_visdrone/tensorrt_executor.hpp"
#include "reusable_image_preprocess.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <thread>

int main(int argc, char **argv) {
    try {
        if (argc != 4 && argc != 5)
            throw std::invalid_argument(
                "trt_h2d_contract_test ENGINE JPEG_DIRECTORY REPORT [zero-copy]");
        const bool mapped = argc == 5 && std::string(argv[4]) == "zero-copy";
        if (argc == 5 && !mapped)
            throw std::invalid_argument("Expected zero-copy mode");
        using namespace jetson_visdrone;
        TensorRTExecutor executor(argv[1], HostMemoryMode::Pinned);
        constexpr std::size_t slot_size = 3 * 640 * 640;
        if (executor.inputShape() != std::vector<std::int64_t>{4, 3, 640, 640})
            throw std::runtime_error("Expected frozen B4 input");
        std::array<PinnedInputBuffer, 2> inputs{PinnedInputBuffer(executor.inputCount(), mapped),
                                                PinnedInputBuffer(executor.inputCount(), mapped)};
        std::fill_n(inputs[1].data(), inputs[1].size(), 114.0f / 255.0f);
        std::array<std::vector<float>, 3> patterns, reference;
        const char *filenames[] = {"000000.jpg", "000123.jpg", "000240.jpg"};
        vision::ImagePreprocessScratch scratch;
        for (unsigned p = 0; p < patterns.size(); ++p) {
            patterns[p].resize(executor.inputCount());
            for (unsigned s = 0; s < 4; ++s) {
                const auto path =
                    std::filesystem::path(argv[2]) / ("stream" + std::to_string(s)) / filenames[p];
                const auto image = cv::imread(path.string(), cv::IMREAD_COLOR);
                vision::preprocessImageInto(image,
                                            vision::letterboxGeometry(image.cols, image.rows),
                                            patterns[p].data() + s * slot_size, scratch);
            }
        }
        std::fill_n(patterns[2].data() + 3 * slot_size, slot_size, 114.0f / 255.0f);
        for (unsigned p = 0; p < patterns.size(); ++p) {
            std::copy(patterns[p].begin(), patterns[p].end(), inputs[0].data());
            for (unsigned warm = 0; warm < (p ? 1u : 5u); ++warm)
                executor.runWithPinnedInput(inputs[0]);
            reference[p].assign(executor.output(), executor.output() + executor.outputCount());
        }
        if (reference[0] == reference[1] || reference[1] == reference[2])
            throw std::runtime_error("Test patterns did not produce distinct outputs");
        if (mapped)
            executor.enableMappedInputSlots(inputs[0], inputs[1], true);
        else {
            executor.enableCudaGraph();
            executor.enableInputSlots();
        }
        bool wrong_address_rejected = false;
        if (mapped) {
            try {
                executor.uploadInput(0, inputs[1], 0);
            } catch (const std::invalid_argument &) {
                wrong_address_rejected = true;
            }
            if (!wrong_address_rejected)
                throw std::runtime_error("Wrong mapped allocation accepted for captured slot");
        }
        auto upload = [&](unsigned slot, unsigned pattern, std::uint64_t generation) {
            std::copy(patterns[pattern].begin(), patterns[pattern].end(), inputs[slot].data());
            executor.uploadInput(slot, inputs[slot], generation);
        };
        upload(0, 0, 0);
        bool stale_rejected = false;
        try {
            executor.runUploadedInput(0, 999);
        } catch (const std::logic_error &) {
            stale_rejected = true;
        }
        if (!stale_rejected)
            throw std::runtime_error("Stale batch generation was accepted");

        std::size_t compared = 0;
        double max_abs = 0;
        bool bitwise_equal = true;
        std::size_t input_compared = 0;
        std::vector<float> actual_input(mapped ? executor.inputCount() : 0);
        for (unsigned job = 0; job < 12; ++job) {
            const unsigned slot = job % 2;
            unsigned expected = job % 3;
            if (job == 4) {
                // Exercise the expiry-repair rule: finish the old DMA before
                // changing host bytes, then upload the corrected batch again.
                executor.waitInputUpload(slot);
                expected = 2;
                upload(slot, expected, job);
            }
            auto next = std::async(std::launch::async, [&] {
                if (job + 1 < 12) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    upload(1 - slot, (job + 1) % 3, job + 1);
                }
            });
            const auto timing = executor.runUploadedInput(slot, job);
            next.get();
            if (mapped) {
                if (timing.h2d_ms != 0)
                    throw std::runtime_error("Mapped request reported an H2D transfer");
                // Read the actual bound GPU address, not a stale staging buffer.
                // This diagnostic copy is outside all performance measurements.
                executor.copyDeviceInputToHost(actual_input.data(), actual_input.size());
                if (std::memcmp(actual_input.data(), patterns[expected].data(),
                                actual_input.size() * sizeof(float)))
                    throw std::runtime_error("Mapped GPU input differs from the selected batch");
                input_compared += actual_input.size();
            }
            const auto *actual = executor.output();
            bitwise_equal &= std::memcmp(actual, reference[expected].data(),
                                         executor.outputCount() * sizeof(float)) == 0;
            for (std::size_t i = 0; i < executor.outputCount(); ++i) {
                const double error = std::abs(double(actual[i]) - reference[expected][i]);
                max_abs = std::max(max_abs, error);
                if (!std::isfinite(actual[i]) || !std::isfinite(reference[expected][i]) ||
                    error > 1e-5 + 1e-5 * std::abs(reference[expected][i]))
                    throw std::runtime_error("Prefetched batch differs from serial reference");
                ++compared;
            }
        }
        // A cancelled, never-consumed upload must still finish before host free.
        upload(0, 0, 99);
        executor.drainInputUploads();
        std::ofstream report(argv[3]);
        report.exceptions(std::ios::badbit | std::ios::failbit);
        report << "{\"passed\":true,\"patterns\":3,\"batches\":12,\"contexts\":2,"
                  "\"max_inflight_inference\":1,\"repair_exercised\":true,\"stale_generation_"
                  "rejected\":true,"
                  "\"unused_upload_drained\":true,\"compared_values\":"
               << compared << ",\"bitwise_equal\":" << (bitwise_equal ? "true" : "false")
               << ",\"max_absolute_error\":" << max_abs
               << ",\"zero_copy\":" << (mapped ? "true" : "false")
               << ",\"mapped_input_values_compared\":" << input_compared
               << ",\"wrong_address_rejected\":" << (wrong_address_rejected ? "true" : "false")
               << "}\n";
        std::cout
            << "PASS: alternating device slots, prefetched batches and repaired input; max error "
            << max_abs << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
