#include "jetson_visdrone/tensorrt_executor.hpp"
#include "detection_output.hpp"
#include "image_preprocess.hpp"
#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

struct Options {
    std::string image;
    std::string engine;
    std::string annotated;
    std::string json;
    std::string dump_input;
};

Options parseOptions(int argc, char* argv[]) {
    if (argc < 3) throw std::invalid_argument("Image and engine paths are required");
    Options options{argv[1], argv[2], {}, {}, {}};
    for (int i = 3; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--json" || argument == "--dump-input") {
            auto& destination = argument == "--json" ? options.json : options.dump_input;
            if (!destination.empty() || i + 1 >= argc || std::string(argv[i + 1]).empty() ||
                std::string(argv[i + 1]).rfind("--", 0) == 0) {
                throw std::invalid_argument("Missing or repeated option: " + argument);
            }
            destination = argv[++i];
        } else if (argument.rfind("--", 0) == 0 || !options.annotated.empty() || argument.empty()) {
            throw std::invalid_argument("Unexpected argument: " + argument);
        } else {
            options.annotated = argument;
        }
    }
    // Avoid replacing the source image, engine or another output by mistake.
    const std::vector<std::string> paths = {options.image, options.engine, options.annotated,
                                           options.json, options.dump_input};
    for (std::size_t i = 0; i < paths.size(); ++i) {
        for (std::size_t j = i + 1; j < paths.size(); ++j) {
            if (!paths[i].empty() && !paths[j].empty() &&
                std::filesystem::weakly_canonical(paths[i]) ==
                    std::filesystem::weakly_canonical(paths[j])) {
                throw std::invalid_argument("Input and output paths must be distinct");
            }
        }
    }
    return options;
}

double milliseconds(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace

int main(int argc, char* argv[]) {
    Options options;
    try {
        options = parseOptions(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what()
                  << "\nUsage: detect <image> <engine> [annotated.jpg]"
                     " [--json detections.json] [--dump-input diagnostic.bin]\n";
        return 1;
    }
    try {
        const auto start = Clock::now();
        const cv::Mat image = cv::imread(options.image, cv::IMREAD_COLOR);
        if (image.empty()) throw std::runtime_error("Cannot read image: " + options.image);
        const auto read_end = Clock::now();
        const auto geometry = vision::letterboxGeometry(image.cols, image.rows);
        const auto input = vision::preprocessImage(image, geometry);
        const auto preprocess_end = Clock::now();

        jetson_visdrone::TensorRTExecutor executor(options.engine, jetson_visdrone::HostMemoryMode::Pinned);
        if (executor.inputShape() != std::vector<std::int64_t>({1, 3, 640, 640}) ||
            executor.outputShape() != std::vector<std::int64_t>({1, 15, 8400})) {
            throw std::runtime_error("Expected images [1,3,640,640] and output0 [1,15,8400]");
        }
        const auto setup_end = Clock::now();
        executor.prepareInput(input.data(), input.size());
        const auto prepared = Clock::now();
        const auto timing = executor.run();
        const auto inference_end = Clock::now();
        const auto detections = vision::decodeDetections(
            executor.output(), executor.outputCount(), geometry.image);
        const auto postprocess_end = Clock::now();

        if (!options.annotated.empty()) vision::saveAnnotated(options.annotated, image.clone(), detections);
        if (!options.json.empty()) vision::saveJson(options.json, geometry, detections);
        if (!options.dump_input.empty()) vision::saveInput(options.dump_input, input);
        const auto saved = Clock::now();

        std::cout << "Image: " << options.image << " (" << image.cols << "x" << image.rows << ")\n"
                  << "Host memory: pinned\nDetections: " << detections.size() << '\n';
        for (const auto& d : detections) {
            std::cout << "  " << vision::kClassNames[d.class_id] << " (class " << d.class_id
                      << "), confidence " << std::fixed << std::setprecision(3) << d.confidence
                      << ", box (" << std::setprecision(1) << d.x1 << ", " << d.y1 << ") to ("
                      << d.x2 << ", " << d.y2 << ")\n";
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "Image decode: " << milliseconds(start, read_end) << " ms\n"
                  << "CPU preprocess: " << milliseconds(read_end, preprocess_end) << " ms\n"
                  << "Engine + buffer setup: " << milliseconds(preprocess_end, setup_end) << " ms\n"
                  << "Prepare pinned input (CPU copy): " << milliseconds(setup_end, prepared) << " ms\n"
                  << "CUDA event H2D: " << timing.h2d_ms << " ms\n"
                  << "CUDA event TensorRT interval: " << timing.inference_ms << " ms\n"
                  << "CUDA event D2H: " << timing.d2h_ms << " ms\n"
                  << "Host transfer + inference wall time: " << timing.wall_ms << " ms\n"
                  << "CPU postprocess: " << milliseconds(inference_end, postprocess_end) << " ms\n"
                  << "Save outputs: " << milliseconds(postprocess_end, saved) << " ms\n"
                  << "Cold-start total (including setup and saves): " << milliseconds(start, saved) << " ms\n";
        if (!options.annotated.empty()) std::cout << "Saved annotated image: " << options.annotated << '\n';
        if (!options.json.empty()) std::cout << "Saved detections: " << options.json << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 2;
    }
    return 0;
}
