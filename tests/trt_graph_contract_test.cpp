#include "jetson_visdrone/tensorrt_executor.hpp"
#include "reusable_image_preprocess.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char **argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "trt_graph_contract_test ENGINE JPEG_DIRECTORY REPORT.json");
        using namespace jetson_visdrone;
        TensorRTExecutor executor(argv[1], HostMemoryMode::Pinned);
        constexpr std::size_t slot_size = 3 * 640 * 640;
        if (executor.inputShape() != std::vector<std::int64_t>{4, 3, 640, 640})
            throw std::runtime_error("Expected frozen B4 input");
        std::array<PinnedInputBuffer, 2> inputs{PinnedInputBuffer(executor.inputCount()),
                                                PinnedInputBuffer(executor.inputCount())};
        vision::ImagePreprocessScratch scratch;
        for (unsigned b = 0; b < 2; ++b) {
            for (unsigned slot = 0; slot < 4; ++slot) {
                const auto path = std::filesystem::path(argv[2]) /
                                  ("stream" + std::to_string(slot)) /
                                  (b ? "000123.jpg" : "000000.jpg");
                const auto image = cv::imread(path.string(), cv::IMREAD_COLOR);
                vision::preprocessImageInto(image,
                                            vision::letterboxGeometry(image.cols, image.rows),
                                            inputs[b].data() + slot * slot_size, scratch);
            }
        }
        // Include an inactive gray slot in the second input. The graph must read
        // current tensor contents rather than replaying the last warmup data.
        std::fill_n(inputs[1].data() + 3 * slot_size, slot_size, 114.0f / 255.0f);
        for (unsigned i = 0; i < 5; ++i)
            executor.runWithPinnedInput(inputs[0]);
        std::array<std::vector<float>, 2> reference;
        for (unsigned b = 0; b < 2; ++b) {
            executor.runWithPinnedInput(inputs[b]);
            reference[b].assign(executor.output(), executor.output() + executor.outputCount());
        }
        if (reference[0] == reference[1])
            throw std::runtime_error("Equivalence inputs did not produce distinct outputs");

        executor.enableCudaGraph();
        std::size_t compared = 0;
        double max_abs_error = 0;
        bool bitwise_equal = true;
        for (unsigned b : {0, 1, 0, 1}) {
            executor.runWithPinnedInput(inputs[b]);
            const auto *actual = executor.output();
            bitwise_equal &= std::memcmp(actual, reference[b].data(),
                                         executor.outputCount() * sizeof(float)) == 0;
            for (std::size_t i = 0; i < executor.outputCount(); ++i) {
                const auto error = std::abs(double(actual[i]) - reference[b][i]);
                max_abs_error = std::max(max_abs_error, error);
                if (!std::isfinite(actual[i]) || !std::isfinite(reference[b][i]) ||
                    error > 1e-5 + 1e-5 * std::abs(reference[b][i]))
                    throw std::runtime_error("Graph output differs from enqueue reference");
                ++compared;
            }
        }
        std::ofstream report(argv[3]);
        report.exceptions(std::ios::failbit | std::ios::badbit);
        report << "{\"passed\":true,\"graph_enabled\":" << executor.cudaGraphEnabled()
               << ",\"input_batches\":2,\"graph_replays\":4,\"compared_values\":" << compared
               << ",\"bitwise_equal\":" << (bitwise_equal ? "true" : "false")
               << ",\"max_absolute_error\":" << max_abs_error
               << ",\"absolute_tolerance\":0.00001,\"relative_tolerance\":0.00001}\n";
        std::cout
            << "PASS: alternating pinned inputs, same-engine enqueue/Graph outputs; max error "
            << max_abs_error << '\n';
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
