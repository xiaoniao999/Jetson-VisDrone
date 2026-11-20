#include "jetson_visdrone/video_schedule.hpp"
#include "realtime_stage_timing.hpp"
#include <iostream>

int main() {
    using namespace jetson_visdrone;
    auto require = [](bool value) {
        if (!value)
            throw std::runtime_error("Stage/sampling contract failed");
    };
    // Non-divisor rates must keep a rational wall-clock grid without drift.
    const VideoReleasePlan sample{1000000000, 120 * 14, 14};
    require(sample.releaseNs(14) == 2000000000);
    require(sample.releaseNs(sample.frames) == 121000000000);
    require(sample.releaseNs(1) == 1071428571);
    require(sample.dueAt(sample.releaseNs(1679)) == 1680);

    StageDistribution stats;
    for (int i = 0; i < 100; ++i)
        stats.add(1.01);
    require(stats.count == 100 && std::abs(stats.sum_ms - 101) < 1e-9);
    require(stats.percentile(.99) == 1.25);
    for (int i = 0; i < 10; ++i)
        stats.add(800);
    require(stats.percentile(.99) == -1 && stats.max_ms == 800);
    bool rejected = false;
    try {
        stats.add(-1);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected && stats.count == 110);
    std::cout << "PASS: independent 14 Hz grid, bounded timing aggregates and overflow\n";
}
