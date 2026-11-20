#pragma once
#include "image_preprocess.hpp"
#include <array>

namespace vision {
// Same resize, letterbox and FP32 division as preprocessImage. Scratch Mats and
// the destination are caller-owned and reused, eliminating the per-frame tensor
// allocation/zero-fill and temporary-tensor -> batch copy. One owner per scratch.
struct ImagePreprocessScratch {
    cv::Mat resized, padded;
};
inline const std::array<float, 256> &normalizedByteTable() {
    // Enumerate the exact original FP32 division for every possible byte.
    // Multiplication by a rounded reciprocal can change bits; this table cannot.
    static const auto values = [] {
        std::array<float, 256> table{};
        for (unsigned i = 0; i < table.size(); ++i)
            table[i] = static_cast<float>(i) / 255.0f;
        return table;
    }();
    return values;
}

inline void preprocessImageInto(const cv::Mat &image, const LetterboxGeometry &geometry,
                                float *tensor, ImagePreprocessScratch &scratch,
                                bool lookup_normalization = false) {
    if (image.empty() || image.type() != CV_8UC3 || !tensor ||
        image.cols != geometry.image.original_width || image.rows != geometry.image.original_height)
        throw std::invalid_argument(
            "Expected BGR image and destination matching letterbox metadata");
    const cv::Mat *resized = &image;
    if (image.cols != geometry.resized_width || image.rows != geometry.resized_height) {
        cv::resize(image, scratch.resized,
                   cv::Size(geometry.resized_width, geometry.resized_height), 0, 0,
                   cv::INTER_LINEAR);
        resized = &scratch.resized;
    }
    cv::copyMakeBorder(*resized, scratch.padded, geometry.image.pad_top, geometry.pad_bottom,
                       geometry.image.pad_left, geometry.pad_right, cv::BORDER_CONSTANT,
                       cv::Scalar(114, 114, 114));
    constexpr int plane = kInputWidth * kInputHeight;
    if (lookup_normalization) {
        const auto &table = normalizedByteTable();
        for (int row = 0; row < kInputHeight; ++row) {
            const auto *pixels = scratch.padded.ptr<cv::Vec3b>(row);
            for (int col = 0; col < kInputWidth; ++col) {
                const int offset = row * kInputWidth + col;
                tensor[offset] = table[pixels[col][2]];
                tensor[plane + offset] = table[pixels[col][1]];
                tensor[2 * plane + offset] = table[pixels[col][0]];
            }
        }
        return;
    }

    for (int row = 0; row < kInputHeight; ++row) {
        const auto *pixels = scratch.padded.ptr<cv::Vec3b>(row);
        for (int col = 0; col < kInputWidth; ++col) {
            const int offset = row * kInputWidth + col;
            tensor[offset] = static_cast<float>(pixels[col][2]) / 255.0f;
            tensor[plane + offset] = static_cast<float>(pixels[col][1]) / 255.0f;
            tensor[2 * plane + offset] = static_cast<float>(pixels[col][0]) / 255.0f;
        }
    }
}
} // namespace vision
