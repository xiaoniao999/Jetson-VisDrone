#pragma once

#include <cstddef>

// The same arithmetic is compiled by nvcc for the kernel and by a normal host
// compiler for independent numerical checks against cv2. It does not use a GPU
// texture sampler: source pixels are tightly packed, interleaved BGR uint8.
#if defined(__CUDACC__)
#define JETSON_VISDRONE_PREPROCESS_HD __host__ __device__
#else
#define JETSON_VISDRONE_PREPROCESS_HD
#endif

namespace vision::cuda_preprocess_detail {

struct AxisSample {
    int first;
    int second;
    float fraction;
};

JETSON_VISDRONE_PREPROCESS_HD inline AxisSample axisSample(int destination, int source_size,
                                                  int resized_size) {
    // Half-pixel centres, with replicated image edges. Calculate the scale in
    // double as OpenCV does; retain float coordinates for the pixel arithmetic.
    float position = static_cast<float>((static_cast<double>(destination) + 0.5) *
                                       (static_cast<double>(source_size) / resized_size) - 0.5);
    if (position < 0.0f) position = 0.0f;
    // Compare in double before converting to int, including very large image
    // dimensions whose final integer coordinate is not representable in float.
    if (static_cast<double>(position) >= static_cast<double>(source_size - 1)) {
        return {source_size - 1, source_size - 1, 0.0f};
    }
    const int first = static_cast<int>(position);
    const int second = first + 1 < source_size ? first + 1 : first;
    return {first, second, position - static_cast<float>(first)};
}

JETSON_VISDRONE_PREPROCESS_HD inline float quantizeNormalize(float value) {
    // CPU INTER_LINEAR produces uint8 before /255. OpenCV's fixed-point SIMD
    // implementations can differ by one level from ideal bilinear rounding.
    int quantized = static_cast<int>(value + 0.5f);
    if (quantized < 0) quantized = 0;
    if (quantized > 255) quantized = 255;
    return static_cast<float>(quantized) / 255.0f;
}

struct RgbPixel {
    float red;
    float green;
    float blue;
};

JETSON_VISDRONE_PREPROCESS_HD inline RgbPixel letterboxPixel(
    const unsigned char* source, int width, int height, int resized_width,
    int resized_height, int pad_left, int pad_top, int x, int y) {
    const int resized_x = x - pad_left;
    const int resized_y = y - pad_top;
    if (resized_x < 0 || resized_y < 0 || resized_x >= resized_width ||
        resized_y >= resized_height) {
        constexpr float padding = 114.0f / 255.0f;
        return {padding, padding, padding};
    }
    const auto horizontal = axisSample(resized_x, width, resized_width);
    const auto vertical = axisSample(resized_y, height, resized_height);
    const std::size_t top_left =
        (static_cast<std::size_t>(vertical.first) * width + horizontal.first) * 3;
    const std::size_t top_right =
        (static_cast<std::size_t>(vertical.first) * width + horizontal.second) * 3;
    const std::size_t bottom_left =
        (static_cast<std::size_t>(vertical.second) * width + horizontal.first) * 3;
    const std::size_t bottom_right =
        (static_cast<std::size_t>(vertical.second) * width + horizontal.second) * 3;
    float channels[3];
    for (int channel = 0; channel < 3; ++channel) {
        const float top = (1.0f - horizontal.fraction) * source[top_left + channel] +
                          horizontal.fraction * source[top_right + channel];
        const float bottom = (1.0f - horizontal.fraction) * source[bottom_left + channel] +
                             horizontal.fraction * source[bottom_right + channel];
        channels[channel] = quantizeNormalize((1.0f - vertical.fraction) * top +
                                             vertical.fraction * bottom);
    }
    return {channels[2], channels[1], channels[0]};
}

}  // namespace vision::cuda_preprocess_detail

#undef JETSON_VISDRONE_PREPROCESS_HD
