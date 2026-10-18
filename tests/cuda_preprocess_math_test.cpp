#include "cuda_preprocess_math.hpp"
#include "yolo_postprocess.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void contracts() {
    using namespace vision::cuda_preprocess_detail;
    const auto singleton = axisSample(300, 1, 640);
    require(singleton.first == 0 && singleton.second == 0 && singleton.fraction == 0,
            "Single-pixel image must replicate its only source sample");
    const auto left = axisSample(0, 2, 4);
    const auto right = axisSample(3, 2, 4);
    require(left.first == 0 && left.second == 1 && left.fraction == 0 &&
                right.first == 1 && right.second == 1 && right.fraction == 0,
            "Half-pixel interpolation border replication is incorrect");
    require(quantizeNormalize(0.49f) == 0 &&
                quantizeNormalize(0.5f) == 1.0f / 255.0f &&
                quantizeNormalize(255.1f) == 1.0f,
            "Resize must round to uint8 before normalizing");
    const unsigned char bgr[] = {12, 83, 245};
    const auto pixel = letterboxPixel(bgr, 1, 1, 2, 2, 1, 1, 1, 1);
    require(pixel.red == 245.0f / 255.0f && pixel.green == 83.0f / 255.0f &&
                pixel.blue == 12.0f / 255.0f,
            "BGR to RGB channel mapping is incorrect");
    for (const auto& position : std::vector<std::vector<int>>{{0, 1}, {3, 1}, {1, 0}, {1, 3}}) {
        const auto padding = letterboxPixel(bgr, 1, 1, 2, 2, 1, 1, position[0], position[1]);
        require(padding.red == 114.0f / 255.0f && padding.green == padding.red &&
                    padding.blue == padding.red,
                "Letterbox padding must be 114 in every channel");
    }
}
}  // namespace

int main(int argc, char* argv[]) {
    try {
        contracts();
        if (argc == 1) {
            std::cout << "PASS: half-pixel borders, singleton, uint8 quantization and RGB mapping\n";
            return 0;
        }
        if (argc != 5) throw std::invalid_argument("Expected BGR-file width height output-file");
        const int width = std::stoi(argv[2]);
        const int height = std::stoi(argv[3]);
        const auto geometry = vision::letterboxGeometry(width, height);
        const auto bytes = static_cast<std::size_t>(width) * height * 3;
        std::vector<unsigned char> source(bytes);
        std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
        if (!input || input.tellg() != static_cast<std::streamoff>(bytes)) {
            throw std::runtime_error("BGR source fixture has an unexpected size");
        }
        input.seekg(0);
        if (!input.read(reinterpret_cast<char*>(source.data()), static_cast<std::streamsize>(bytes))) {
            throw std::runtime_error("Could not read source fixture");
        }
        constexpr int plane = vision::kInputWidth * vision::kInputHeight;
        std::vector<float> output(3 * plane);
        for (int y = 0; y < vision::kInputHeight; ++y) {
            for (int x = 0; x < vision::kInputWidth; ++x) {
                const auto pixel = vision::cuda_preprocess_detail::letterboxPixel(
                    source.data(), width, height, geometry.resized_width, geometry.resized_height,
                    geometry.image.pad_left, geometry.image.pad_top, x, y);
                const int offset = y * vision::kInputWidth + x;
                output[offset] = pixel.red;
                output[plane + offset] = pixel.green;
                output[2 * plane + offset] = pixel.blue;
            }
        }
        std::ofstream file(argv[4], std::ios::binary);
        if (!file.write(reinterpret_cast<const char*>(output.data()),
                        static_cast<std::streamsize>(output.size() * sizeof(float)))) {
            throw std::runtime_error("Could not write simulated tensor");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
