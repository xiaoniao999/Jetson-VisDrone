#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace jetson_visdrone {

inline std::vector<std::uint8_t> preloadJpeg(const std::filesystem::path &path, bool exact) {
    std::ifstream file(path, std::ios::binary | (exact ? std::ios::ate : std::ios::openmode{}));
    if (!file)
        throw std::runtime_error("Cannot read prepared JPEG");
    if (!exact)
        return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};

    // The file length is known before allocation. Avoid per-byte push_back and
    // geometric vector growth while preloading a fixed, immutable replay clip.
    const auto length = file.tellg();
    if (length <= 0)
        throw std::runtime_error("Empty or unreadable prepared JPEG");
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(length)))
        throw std::runtime_error("Incomplete prepared JPEG read");
    return bytes;
}

} // namespace jetson_visdrone
