#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <stdexcept>

namespace jetson_visdrone {

// Separate service work from policy/queue waits. Concurrent stages overlap;
// their sums are worker occupancy estimates, not end-to-end latency.
enum class Stage : unsigned {
    CaptureWait,
    PacketCopy,
    SourceToCapture,
    JpegDecode,
    BgrCopy,
    DecodeToSample,
    SampleToBatch,
    PreprocessSlot,
    PrepareBatch,
    WaitPrepared,
    PreparedToSubmit,
    InferenceCall,
    H2d,
    GpuInference,
    D2h,
    OutputSnapshot,
    InferenceGap,
    SubmitInterval,
    ResultWait,
    Nms,
    DetectionLog,
    ResultBatch,
    PreparationPace,
    DeviceInput,
    VicTransform,
    DevicePack,
    Count
};

struct StageDistribution {
    // 0.25 ms upper-bound bins through 500 ms, then an overflow bin.
    std::array<std::uint64_t, 2002> bins{};
    std::uint64_t count = 0;
    double sum_ms = 0, max_ms = 0;

    void add(double ms) {
        if (!std::isfinite(ms) || ms < 0)
            throw std::invalid_argument("Invalid stage duration");
        ++count;
        sum_ms += ms;
        max_ms = std::max(max_ms, ms);
        ++bins[ms > 500 ? 2001 : static_cast<unsigned>(std::ceil(ms * 4))];
    }

    double percentile(double fraction) const {
        const auto target = static_cast<std::uint64_t>(std::ceil(count * fraction));
        std::uint64_t cumulative = 0;
        for (unsigned i = 0; i < bins.size(); ++i) {
            cumulative += bins[i];
            if (cumulative >= target)
                return i == 2001 ? -1 : i * .25;
        }
        return -1;
    }
};

class StageTiming {
    bool enabled_;
    std::mutex mutex_;
    std::array<StageDistribution, static_cast<unsigned>(Stage::Count)> stats_{};

  public:
    explicit StageTiming(bool enabled) : enabled_(enabled) {}

    void milliseconds(Stage stage, double ms) {
        if (!enabled_)
            return;
        std::lock_guard<std::mutex> lock(mutex_);
        stats_[static_cast<unsigned>(stage)].add(ms);
    }

    void interval(Stage stage, std::int64_t begin, std::int64_t end) {
        milliseconds(stage, (end - begin) / 1e6);
    }

    // Called only after all workers have joined. Fixed-size aggregates retain
    // every observation even when detailed CSV logs rotate.
    void finish(const std::filesystem::path &out) {
        if (!enabled_)
            return;
        constexpr const char *names[] = {
            "capture_wait",       "packet_copy_requeue", "source_to_capture",  "jpeg_decode",
            "bgr_owned_copy",     "decode_to_sample",    "sample_to_batch",    "preprocess_slot",
            "prepare_batch",      "wait_prepared",       "prepared_to_submit", "inference_call",
            "h2d_event",          "gpu_inference_event", "d2h_event",          "output_snapshot",
            "inference_gap",      "submit_interval",     "result_queue_wait",  "nms_slot",
            "detection_log_slot", "result_batch", "preparation_pace_wait", "device_input_event",
            "vic_transform_host", "device_pack_event"};
        std::ofstream file(out / "stage_timing.json");
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << std::setprecision(12)
             << "{\"histogram_bin_ms\":0.25,\"overflow_above_ms\":500,\"stages\":{";
        for (unsigned i = 0; i < stats_.size(); ++i) {
            const auto &s = stats_[i];
            file << (i ? "," : "") << std::quoted(names[i]) << ":{\"count\":" << s.count
                 << ",\"sum_ms\":" << s.sum_ms
                 << ",\"mean_ms\":" << (s.count ? s.sum_ms / s.count : 0)
                 << ",\"max_ms\":" << s.max_ms;
            for (auto quantile : {95, 99}) {
                const auto bound = s.percentile(quantile / 100.0);
                file << ",\"p" << quantile << "_upper_ms\":";
                if (!s.count || bound < 0)
                    file << "null";
                else
                    file << bound;
            }
            file << '}';
        }
        file << "}}\n";
    }
};
} // namespace jetson_visdrone
