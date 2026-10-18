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
                                                  int resized_size, bool vertical = false) {
    // Half-pixel centres, with replicated image edges. Calculate the scale in
    // double as OpenCV does; retain float coordinates for the pixel arithmetic.
    const double scale = static_cast<double>(source_size) / resized_size;
#if defined(__CUDA_ARCH__)
    // Match the separate host multiply/subtract rather than contracting to FMA.
    const float position = static_cast<float>(
        __dadd_rn(__dmul_rn(static_cast<double>(destination) + 0.5, scale), -0.5));
#else
    const volatile double centre = (static_cast<double>(destination) + 0.5) * scale;
    const float position = static_cast<float>(centre - 0.5);
#endif
    if (position < 0.0f) {
        // OpenCV retains the vertical weight and replicates both source rows.
        // Clearing that weight changes its intermediate integer truncation.
        return {0, vertical || source_size == 1 ? 0 : 1,
                vertical ? position + 1.0f : 0.0f};
    }
    // Compare in double before converting to int, including very large image
    // dimensions whose final integer coordinate is not representable in float.
    if (static_cast<double>(position) >= static_cast<double>(source_size - 1)) {
        const float fraction = vertical && static_cast<double>(position) < source_size
                                   ? position - static_cast<float>(source_size - 1) : 0.0f;
        return {source_size - 1, source_size - 1, fraction};
    }
    const int first = static_cast<int>(position);
    const int second = first + 1 < source_size ? first + 1 : first;
    return {first, second, position - static_cast<float>(first)};
}

JETSON_VISDRONE_PREPROCESS_HD inline int interpolationWeight(float fraction) {
    // uint8 INTER_LINEAR uses 11-bit coefficients, rounded to nearest-even.
    // Explicit rounding keeps this independent of the host rounding mode.
    const float scaled = fraction * 2048.0f;
    const int lower = static_cast<int>(scaled);
    const float remainder = scaled - static_cast<float>(lower);
    return lower + (remainder > 0.5f || (remainder == 0.5f && (lower & 1)));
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
    const auto vertical = axisSample(resized_y, height, resized_height, true);
    const int a0 = interpolationWeight(1.0f - horizontal.fraction);
    const int a1 = interpolationWeight(horizontal.fraction);
    const int b0 = interpolationWeight(1.0f - vertical.fraction);
    const int b1 = interpolationWeight(vertical.fraction);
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
        const int top = a0 * source[top_left + channel] + a1 * source[top_right + channel];
        const int bottom = a0 * source[bottom_left + channel] + a1 * source[bottom_right + channel];
        // Preserve OpenCV's uint8 horizontal/vertical intermediate truncation:
        // modules/imgproc/src/resize.cpp, VResizeLinear<uchar, int, short, ...>.
        // The largest product is 2048 * (255 * 2048 >> 4), fitting int32.
        const int quantized = (((b0 * (top >> 4)) >> 16) +
                               ((b1 * (bottom >> 4)) >> 16) + 2) >> 2;
        channels[channel] = static_cast<float>(quantized) / 255.0f;
    }
    return {channels[2], channels[1], channels[0]};
}

}  // namespace vision::cuda_preprocess_detail

#undef JETSON_VISDRONE_PREPROCESS_HD
