#include "yolo_postprocess.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void anchor(std::vector<float>& tensor, int index, int cls, float confidence,
            float x = 320, float y = 320, float w = 200, float h = 100) {
    tensor[index] = x;
    tensor[vision::kPredictionCount + index] = y;
    tensor[2 * vision::kPredictionCount + index] = w;
    tensor[3 * vision::kPredictionCount + index] = h;
    tensor[(4 + cls) * vision::kPredictionCount + index] = confidence;
}
void contracts() {
    require(vision::kClassCount == 11 && std::string(vision::kClassNames[0]) == "pedestrian" &&
            std::string(vision::kClassNames[9]) == "motor" &&
            std::string(vision::kClassNames[10]) == "others", "VisDrone class ordering");
    auto g = vision::letterboxGeometry(810, 1080);
    require(g.resized_width == 480 && g.resized_height == 640 &&
            g.image.pad_left == 80 && g.pad_right == 80, "Portrait letterbox");
    g = vision::letterboxGeometry(1280, 721);
    require(g.resized_width == 640 && g.resized_height == 360 &&
            g.image.pad_top == 140 && g.pad_bottom == 140, "Landscape .5 rounding");
    auto tall = vision::letterboxGeometry(721, 1280);
    require(tall.resized_width == 360 && tall.resized_height == 640 &&
            tall.image.pad_left == 140, "Portrait .5 rounding");
    auto odd = vision::letterboxGeometry(1000, 501);
    require(odd.resized_height == 321 && odd.image.pad_top == 159 && odd.pad_bottom == 160,
            "Odd padding split");
    require(vision::roundHalfEven(360.5) == 360 && vision::roundHalfEven(361.5) == 362,
            "Ties to even");
    bool rejected = false;
    try { vision::letterboxGeometry(0, 50); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Invalid dimensions accepted");
    rejected = false;
    try { vision::letterboxGeometry(1, 100000); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Extreme aspect ratio accepted");

    std::vector<float> tensor((4 + vision::kClassCount) * vision::kPredictionCount, 0);
    require(vision::decodeDetections(tensor, g.image).empty(), "Empty result");
    anchor(tensor, 0, 2, 0.9f);
    anchor(tensor, 1, 2, 0.8f);  // Same class duplicate must be removed.
    anchor(tensor, 2, 5, 0.85f); // Different class overlap must remain.
    anchor(tensor, 3, 2, 0.25f); // Threshold is strict >.
    anchor(tensor, 4, 2, 0.99f, 320, 320, std::numeric_limits<float>::quiet_NaN());
    anchor(tensor, 5, 2, std::numeric_limits<float>::infinity());
    anchor(tensor, 6, 2, 0.99f, 320, 320, -10);
    const auto decoded = vision::decodeDetections(tensor, g.image);
    require(decoded.size() == 2 && decoded[0].class_id == 2 && decoded[1].class_id == 5,
            "Class-aware NMS, threshold or invalid values");
    const auto& d = decoded[0];
    require(d.x1 == 440 && d.y1 == 260 && d.x2 == 840 && d.y2 == 460,
            "Original image coordinates");
    require(vision::decodeDetections(tensor, g.image, 0.25f, 0.7f, 0).empty(), "Zero result limit");
    require(vision::decodeDetections(tensor, g.image, 0.25f, 0.7f, 1).size() == 1, "Result limit");
    anchor(tensor, 7, 7, 0.95f, 0, 0, 100, 100);
    const auto clipped = vision::decodeDetections(tensor, g.image);
    require(clipped[0].x1 == 0 && clipped[0].y1 == 0 && clipped[0].y2 == 0, "Boundary clipping");
    anchor(tensor, 8, 10, 0.97f, 400, 400, 50, 50);
    const auto with_others = vision::decodeDetections(tensor, g.image);
    require(with_others[0].class_id == 10, "Checkpoint others channel was lost");
    rejected = false;
    try { vision::decodeDetections(tensor.data(), 1, g.image); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Invalid output size accepted");
    rejected = false;
    std::vector<float> coco_output(84 * vision::kPredictionCount);
    try { vision::decodeDetections(coco_output, g.image); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Legacy COCO output accepted");
    std::cout << "PASS: geometry, ties-to-even, odd padding, class-aware NMS, clipping and invalid values\n";
}
}
int main(int argc, char* argv[]) {
    try {
        if (argc == 1) { contracts(); return 0; }
        if (argc != 4) throw std::invalid_argument("Expected raw-output width height");
        std::vector<float> tensor((4 + vision::kClassCount) * vision::kPredictionCount);
        std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
        const auto bytes = static_cast<std::streamsize>(tensor.size() * sizeof(float));
        if (!input || input.tellg() != bytes) throw std::runtime_error("Invalid output fixture");
        input.seekg(0);
        if (!input.read(reinterpret_cast<char*>(tensor.data()), bytes)) throw std::runtime_error("Read failed");
        const auto g = vision::letterboxGeometry(std::stoi(argv[2]), std::stoi(argv[3]));
        std::cout << std::setprecision(17) << g.image.scale << ' ' << g.resized_width << ' '
                  << g.resized_height << ' ' << g.image.pad_left << ' ' << g.image.pad_top << ' '
                  << g.pad_right << ' ' << g.pad_bottom << '\n';
        for (const auto& d : vision::decodeDetections(tensor, g.image)) {
            std::cout << d.class_id << ' ' << d.confidence << ' ' << d.x1 << ' ' << d.y1 << ' '
                      << d.x2 << ' ' << d.y2 << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
