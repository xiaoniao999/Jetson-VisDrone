#pragma once

#include "yolo_postprocess.hpp"
#include <opencv2/imgproc.hpp>
#include <vector>

namespace vision {

inline std::vector<float> preprocessImage(const cv::Mat& image,
                                           const LetterboxGeometry& geometry) {
    if (image.empty() || image.type() != CV_8UC3 ||
        image.cols != geometry.image.original_width ||
        image.rows != geometry.image.original_height) {
        throw std::invalid_argument("Expected an 8-bit BGR image matching letterbox metadata");
    }
    cv::Mat resized;
    if (image.cols == geometry.resized_width && image.rows == geometry.resized_height) {
        resized = image;
    } else {
        cv::resize(image, resized, cv::Size(geometry.resized_width, geometry.resized_height),
                   0, 0, cv::INTER_LINEAR);
    }
    cv::Mat padded;
    cv::copyMakeBorder(resized, padded, geometry.image.pad_top, geometry.pad_bottom,
                       geometry.image.pad_left, geometry.pad_right, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
    constexpr int plane = kInputWidth * kInputHeight;
    std::vector<float> tensor(3 * plane);
    for (int row = 0; row < kInputHeight; ++row) {
        const auto* pixels = padded.ptr<cv::Vec3b>(row);
        for (int col = 0; col < kInputWidth; ++col) {
            const int offset = row * kInputWidth + col;
            tensor[offset] = static_cast<float>(pixels[col][2]) / 255.0f;
            tensor[plane + offset] = static_cast<float>(pixels[col][1]) / 255.0f;
            tensor[2 * plane + offset] = static_cast<float>(pixels[col][0]) / 255.0f;
        }
    }
    return tensor;
}

}  // namespace vision
