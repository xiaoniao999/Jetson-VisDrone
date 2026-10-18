#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace vision {

constexpr int kInputWidth = 640;
constexpr int kInputHeight = 640;
constexpr int kClassCount = 11;
constexpr int kPredictionCount = 8400;

// Model indices 0..10 map to annotation categories 1..11 (last: others).
inline constexpr std::array<const char*, kClassCount> kClassNames = {
    "pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
    "awning-tricycle", "bus", "motor", "others"
};

struct LetterboxInfo {
    int original_width;
    int original_height;
    int pad_left;
    int pad_top;
    double scale;
};

struct LetterboxGeometry {
    LetterboxInfo image;
    int resized_width;
    int resized_height;
    int pad_right;
    int pad_bottom;
};

// Python round() uses ties-to-even; std::round() does not. Keep resize and
// padding identical to Ultralytics LetterBox(auto=False, center=True).
inline int roundHalfEven(double value) {
    const auto lower = static_cast<int>(std::floor(value));
    const double fraction = value - lower;
    return lower + (fraction > 0.5 || (fraction == 0.5 && lower % 2 != 0));
}

inline LetterboxGeometry letterboxGeometry(int width, int height) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Image dimensions must be positive");
    }
    const double scale = std::min(static_cast<double>(kInputWidth) / width,
                                  static_cast<double>(kInputHeight) / height);
    const int resized_width = roundHalfEven(width * scale);
    const int resized_height = roundHalfEven(height * scale);
    if (resized_width <= 0 || resized_height <= 0) {
        throw std::invalid_argument("Image aspect ratio is too extreme for 640x640 letterbox");
    }
    const int horizontal = kInputWidth - resized_width;
    const int vertical = kInputHeight - resized_height;
    return {{width, height, horizontal / 2, vertical / 2, scale},
            resized_width, resized_height, horizontal - horizontal / 2,
            vertical - vertical / 2};
}

struct Detection {
    float x1;
    float y1;
    float x2;
    float y2;
    float confidence;
    int class_id;
};

inline float intersectionOverUnion(const Detection& a, const Detection& b) {
    const float left = std::max(a.x1, b.x1);
    const float top = std::max(a.y1, b.y1);
    const float right = std::min(a.x2, b.x2);
    const float bottom = std::min(a.y2, b.y2);
    const float intersection = std::max(0.0f, right - left) *
                               std::max(0.0f, bottom - top);
    const float area_a = std::max(0.0f, a.x2 - a.x1) *
                         std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) *
                         std::max(0.0f, b.y2 - b.y1);
    const float union_area = area_a + area_b - intersection;
    return union_area > 0.0f ? intersection / union_area : 0.0f;
}

// output layout: [1, 4 + 11, 8400], with xywh boxes and per-class scores.
inline std::vector<Detection> decodeDetections(
    const float* output, std::size_t output_count, const LetterboxInfo& image,
    float confidence_threshold = 0.25f, float iou_threshold = 0.7f,
    std::size_t max_detections = 300) {
    if (!output || output_count != static_cast<std::size_t>(4 + kClassCount) *
                             kPredictionCount ||
        !std::isfinite(image.scale) || image.scale <= 0.0 || image.original_width <= 0 ||
        image.original_height <= 0) {
        throw std::invalid_argument("Invalid output tensor or image metadata");
    }
    if (!std::isfinite(confidence_threshold) || confidence_threshold < 0 || confidence_threshold > 1 ||
        !std::isfinite(iou_threshold) || iou_threshold < 0 || iou_threshold > 1) {
        throw std::invalid_argument("Detection thresholds must be in [0,1]");
    }
    if (max_detections == 0) return {};
    std::vector<Detection> candidates;
    candidates.reserve(256);
    for (int i = 0; i < kPredictionCount; ++i) {
        int class_id = 0;
        float confidence = output[4 * kPredictionCount + i];
        for (int cls = 1; cls < kClassCount; ++cls) {
            const float score = output[(4 + cls) * kPredictionCount + i];
            if (score > confidence) {
                confidence = score;
                class_id = cls;
            }
        }
        if (!std::isfinite(confidence) || confidence > 1.0f || !(confidence > confidence_threshold)) {
            continue;
        }
        const float center_x = output[i];
        const float center_y = output[kPredictionCount + i];
        const float width = output[2 * kPredictionCount + i];
        const float height = output[3 * kPredictionCount + i];
        if (!std::isfinite(center_x) || !std::isfinite(center_y) ||
            !std::isfinite(width) || !std::isfinite(height) ||
            width <= 0.0f || height <= 0.0f) {
            continue;
        }
        candidates.push_back({center_x - width / 2.0f,
                              center_y - height / 2.0f,
                              center_x + width / 2.0f,
                              center_y + height / 2.0f,
                              confidence, class_id});
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const Detection& a, const Detection& b) {
                  return a.confidence > b.confidence;
              });
    std::vector<Detection> selected;
    selected.reserve(std::min(candidates.size(), max_detections));
    for (const auto& candidate : candidates) {
        bool suppressed = false;
        for (const auto& kept : selected) {
            if (candidate.class_id == kept.class_id &&
                intersectionOverUnion(candidate, kept) > iou_threshold) {
                suppressed = true;
                break;
            }
        }
        if (suppressed) {
            continue;
        }
        selected.push_back(candidate);
        if (selected.size() == max_detections) {
            break;
        }
    }
    for (auto& result : selected) {
        const float scale = static_cast<float>(image.scale);
        result.x1 = std::clamp((result.x1 - image.pad_left) / scale,
                               0.0f, static_cast<float>(image.original_width));
        result.y1 = std::clamp((result.y1 - image.pad_top) / scale,
                               0.0f, static_cast<float>(image.original_height));
        result.x2 = std::clamp((result.x2 - image.pad_left) / scale,
                               0.0f, static_cast<float>(image.original_width));
        result.y2 = std::clamp((result.y2 - image.pad_top) / scale,
                               0.0f, static_cast<float>(image.original_height));
    }
    return selected;
}

inline std::vector<Detection> decodeDetections(
    const std::vector<float>& output, const LetterboxInfo& image,
    float confidence_threshold = 0.25f, float iou_threshold = 0.7f,
    std::size_t max_detections = 300) {
    return decodeDetections(output.data(), output.size(), image,
                            confidence_threshold, iou_threshold, max_detections);
}

}  // namespace vision
