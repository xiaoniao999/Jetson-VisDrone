#pragma once

#include "yolo_postprocess.hpp"
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace vision {

inline void saveAnnotated(const std::string& path, cv::Mat image,
                          const std::vector<Detection>& detections) {
    for (const auto& detection : detections) {
        const cv::Point top_left(static_cast<int>(std::round(detection.x1)),
                                 static_cast<int>(std::round(detection.y1)));
        const cv::Point bottom_right(static_cast<int>(std::round(detection.x2)),
                                     static_cast<int>(std::round(detection.y2)));
        cv::rectangle(image, top_left, bottom_right, cv::Scalar(0, 255, 0), 2);
        const std::string label = std::string(kClassNames[detection.class_id]) + " " +
                                  cv::format("%.2f", detection.confidence);
        cv::putText(image, label, cv::Point(top_left.x, std::max(20, top_left.y - 5)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 2);
    }
    if (!cv::imwrite(path, image)) throw std::runtime_error("Cannot save annotated image: " + path);
}

inline void saveJson(const std::string& path, const LetterboxGeometry& geometry,
                     const std::vector<Detection>& detections) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Cannot open JSON output: " + path);
    const auto& image = geometry.image;
    file << std::setprecision(17)
         << "{\n  \"width\": " << image.original_width << ", \"height\": " << image.original_height
         << ",\n  \"scale\": " << image.scale
         << ", \"resized\": [" << geometry.resized_width << ", " << geometry.resized_height
         << "],\n  \"padding\": [" << image.pad_left << ", " << image.pad_top << ", "
         << geometry.pad_right << ", " << geometry.pad_bottom
         << "],\n  \"confidence_threshold\": 0.25, \"iou_threshold\": 0.7, \"max_detections\": 300,"
         << "\n  \"detections\": [";
    for (std::size_t i = 0; i < detections.size(); ++i) {
        const auto& d = detections[i];
        file << (i == 0 ? "\n" : ",\n") << "    {\"class_id\": " << d.class_id
             << ", \"confidence\": " << d.confidence << ", \"box\": ["
             << d.x1 << ", " << d.y1 << ", " << d.x2 << ", " << d.y2 << "]}";
    }
    file << "\n  ]\n}\n";
    file.close();
    if (!file) throw std::runtime_error("Cannot write JSON output: " + path);
}

inline void saveInput(const std::string& path, const std::vector<float>& input) {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open diagnostic input: " + path);
    file.write(reinterpret_cast<const char*>(input.data()),
               static_cast<std::streamsize>(input.size() * sizeof(float)));
    file.close();
    if (!file) throw std::runtime_error("Cannot write diagnostic input: " + path);
}

}  // namespace vision
