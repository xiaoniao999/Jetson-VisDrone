#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace jetson_visdrone {

// Integer RAW-clock schedule. Delays never move t0 or later release times.
struct VideoReleasePlan {
    std::int64_t start_raw_ns = 0;  // zero disables pacing
    std::uint64_t frames = 0;      // declared input extent (a prefix is allowed)
    unsigned fps = 15;

    bool enabled() const { return start_raw_ns > 0; }

    std::int64_t offsetNs(std::uint64_t frame) const {
        if (!fps || fps > 1000 || frame > static_cast<std::uint64_t>(
                std::numeric_limits<std::int64_t>::max() / 1000000000LL))
            throw std::invalid_argument("Invalid video schedule range/rate");
        return static_cast<std::int64_t>(frame * 1000000000ULL / fps);
    }

    std::int64_t releaseNs(std::uint64_t frame) const {
        const auto offset = offsetNs(frame);
        if (start_raw_ns < 0 || start_raw_ns > std::numeric_limits<std::int64_t>::max() - offset)
            throw std::invalid_argument("Video schedule clock overflow");
        return start_raw_ns + offset;
    }

    // Use the same rounded release grid, including exactly-on-boundary times.
    std::uint64_t dueAt(std::int64_t now) const {
        std::uint64_t low = 0, high = frames;
        while (low < high) {
            const auto middle = low + (high - low) / 2;
            if (releaseNs(middle) <= now) low = middle + 1;
            else high = middle;
        }
        return low;
    }
};

}  // namespace jetson_visdrone
