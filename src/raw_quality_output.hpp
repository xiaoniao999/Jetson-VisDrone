#pragma once

#include "yolo_postprocess.hpp"
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace vision {

// Raw tensor bytes and geometry only: NMS is performed by the shared host
// decoder. This helper has no CUDA/OpenCV dependency and is tested on the host.
inline void saveRawQualityOutput(const std::filesystem::path& directory,
                                 const LetterboxGeometry& geometry,
                                 const float* values, std::size_t count) {
    static_assert(sizeof(float) == 4, "Quality export requires FP32");
    const std::uint32_t endian_probe = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian_probe) != 1 || !values ||
        count != static_cast<std::size_t>(15 * 8400)) {
        throw std::runtime_error("Quality export requires little-endian FP32 [1,15,8400]");
    }
    for (std::size_t index = 0; index < count; ++index) {
        if (!std::isfinite(values[index])) throw std::runtime_error("Non-finite raw TensorRT output");
    }
    std::ofstream raw(directory / "raw.bin", std::ios::binary);
    raw.write(reinterpret_cast<const char*>(values), static_cast<std::streamsize>(count * sizeof(float)));
    raw.close();
    if (!raw) throw std::runtime_error("Cannot save raw output");
    std::ofstream metadata(directory / "raw.json");
    metadata << std::setprecision(17)
             << "{\"dtype\":\"float32_le\",\"shape\":[1,15,8400],\"nms_applied\":false,"
             << "\"width\":" << geometry.image.original_width << ",\"height\":" << geometry.image.original_height
             << ",\"scale\":" << geometry.image.scale << ",\"resized\":[" << geometry.resized_width << ','
             << geometry.resized_height << "],\"padding\":[" << geometry.image.pad_left << ','
             << geometry.image.pad_top << ',' << geometry.pad_right << ',' << geometry.pad_bottom << "]}\n";
    metadata.close();
    if (!metadata) throw std::runtime_error("Cannot save raw output metadata");
}

}  // namespace vision
