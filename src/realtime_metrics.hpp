#pragma once

#include "jetson_visdrone/bounded_log.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace jetson_visdrone {

// Fixed memory histogram: ceil(age_ms), 1ms resolution, plus a >1000ms bin.
// Overflow quantiles are null, never reported as an artificially good 1000ms.
struct AgeHistogram {
    std::array<std::uint64_t, 1002> bins{};
    std::uint64_t count = 0;
    std::int64_t sum_ns = 0, max_ns = 0;
    void add(std::int64_t ns) {
        ++count;
        sum_ns += ns;
        max_ns = std::max(max_ns, ns);
        ++bins[std::min<std::int64_t>(1001, std::max<std::int64_t>(0, (ns + 999999) / 1000000))];
    }
    void quantile(std::ostream &out, double fraction) const {
        if (!count) {
            out << "null";
            return;
        }
        const auto target = static_cast<std::uint64_t>(std::ceil(count * fraction));
        std::uint64_t cumulative = 0;
        for (unsigned i = 0; i < bins.size(); ++i) {
            cumulative += bins[i];
            if (cumulative >= target) {
                if (i == 1001)
                    out << "null";
                else
                    out << i;
                return;
            }
        }
    }
    void write(std::ostream &out) const {
        out << "{\"count\":" << count
            << ",\"mean_ms\":" << (count ? double(sum_ns) / count / 1e6 : 0)
            << ",\"max_ms\":" << max_ns / 1e6 << ",\"p95_ms_upper\":";
        quantile(out, .95);
        out << ",\"p99_ms_upper\":";
        quantile(out, .99);
        out << ",\"over_1000ms\":" << bins[1001] << '}';
    }
};

struct StreamMetrics {
    std::uint64_t decoded = 0, selected = 0, fresh = 0, late = 0, planned_skip = 0;
    std::uint64_t overload = 0, expired_prepare = 0, expired_inference = 0, missed_ticks = 0;
    std::uint64_t sampling_slots = 0, empty_slots = 0;
    AgeHistogram ages;
    std::int64_t last_fresh = 0, max_gap_ns = 0;
    void terminal(const char *outcome, std::int64_t origin, std::int64_t at) {
        if (!std::strcmp(outcome, "planned_skip"))
            ++planned_skip;
        else if (!std::strcmp(outcome, "overload_drop"))
            ++overload;
        else if (!std::strcmp(outcome, "expired_before_prepare"))
            ++expired_prepare;
        else if (!std::strcmp(outcome, "expired_before_inference"))
            ++expired_inference;
        else {
            ages.add(at - origin);
            if (!std::strcmp(outcome, "late_result"))
                ++late;
            else {
                ++fresh;
                if (last_fresh)
                    max_gap_ns = std::max(max_gap_ns, at - last_fresh);
                last_fresh = at;
            }
        }
    }
    void write(std::ostream &out, unsigned slot, double seconds) const {
        out << "{\"slot\":" << slot << ",\"decoded\":" << decoded << ",\"selected\":" << selected
            << ",\"fresh\":" << fresh << ",\"late\":" << late
            << ",\"planned_skip\":" << planned_skip << ",\"overload\":" << overload
            << ",\"expired_prepare\":" << expired_prepare
            << ",\"expired_inference\":" << expired_inference
            << ",\"sampling_slots\":" << sampling_slots << ",\"empty_slots\":" << empty_slots
            << ",\"missed_ticks\":" << missed_ticks << ",\"fresh_fps\":";
        if (seconds > 0)
            out << fresh / seconds;
        else
            out << "null";
        out << ",\"max_fresh_gap_ms\":" << max_gap_ns / 1e6 << ",\"all_completed_age\":";
        ages.write(out);
        out << '}';
    }
};

// Calls are serialized by Ledger::mutex. Event windows use the callback clock;
// histogram age still uses the original source time. Only one window + totals
// are resident. The sampling worker advances empty windows even with no input.
class RealtimeMetrics {
  public:
    RealtimeMetrics(const std::filesystem::path &out, std::size_t limit, unsigned streams,
                    std::int64_t start, std::int64_t end)
        : log_(out / "windows.jsonl", limit, false), streams_(streams), start_(start), end_(end) {}
    void advance(std::int64_t now) {
        while (now >= start_ + (index_ + 1) * interval_) {
            emit(interval_);
            ++index_;
            for (unsigned s = 0; s < streams_; ++s) {
                const auto previous = current_[s].last_fresh;
                current_[s] = {};
                current_[s].last_fresh = previous;
            }
        }
    }
    void decoded(unsigned slot, std::int64_t now) {
        advance(now);
        ++current_[slot].decoded;
        ++totals_[slot].decoded;
    }
    void selected(unsigned slot, std::int64_t now) {
        advance(now);
        ++current_[slot].selected;
        ++totals_[slot].selected;
    }
    void terminal(unsigned slot, const char *outcome, std::int64_t origin, std::int64_t at,
                  std::int64_t now) {
        advance(now);
        current_[slot].terminal(outcome, origin, at);
        totals_[slot].terminal(outcome, origin, at);
    }
    void sample(unsigned mask, bool missed, std::int64_t now) {
        advance(now);
        for (unsigned s = 0; s < streams_; ++s)
            for (auto *row : {&current_[s], &totals_[s]}) {
                ++row->sampling_slots;
                if (!(mask & (1u << s)))
                    ++row->empty_slots;
                if (missed)
                    ++row->missed_ticks;
            }
    }
    void finish(std::int64_t now, const std::filesystem::path &out, std::size_t pending_peak,
                std::size_t pending_end) {
        advance(now);
        emit(std::max<std::int64_t>(0, now - start_ - index_ * interval_));
        std::ofstream file(out / "metrics_total.json");
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file << "{\"histogram_resolution_ms\":1,\"pending_records_peak\":" << pending_peak
             << ",\"pending_records_end\":" << pending_end << ",\"streams\":[";
        for (unsigned s = 0; s < streams_; ++s) {
            if (s)
                file << ',';
            totals_[s].write(file, s, 0); // Totals include drain; no misleading input-window FPS.
        }
        file << "]}\n";
    }

  private:
    void emit(std::int64_t span) {
        const auto begin = start_ + index_ * interval_;
        const auto exposure = std::max<std::int64_t>(0, std::min(begin + span, end_) - begin);
        log_ << "{\"window\":" << index_ << ",\"start_raw_ns\":" << begin
             << ",\"observed_seconds\":" << span / 1e9
             << ",\"input_exposure_seconds\":" << exposure / 1e9
             << ",\"complete_input_window\":" << (exposure == interval_ ? "true" : "false")
             << ",\"streams\":[";
        for (unsigned s = 0; s < streams_; ++s) {
            if (s)
                log_ << ',';
            current_[s].write(log_, s, exposure / 1e9);
        }
        log_ << "]}\n";
        log_.flush();
    }
    LogFile log_;
    unsigned streams_;
    std::int64_t start_, end_, index_ = 0;
    static constexpr std::int64_t interval_ = 60000000000LL;
    std::array<StreamMetrics, 4> current_{}, totals_{};
};
} // namespace jetson_visdrone
