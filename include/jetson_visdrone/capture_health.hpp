#pragma once

#include <cstdint>
#include <optional>

namespace jetson_visdrone {

// Measures usable-frame availability, not file-descriptor connectivity. Only a
// validated, decoded new frame may call observe(); timeouts and repeats cannot.
class CaptureHealth {
  public:
    enum class State { Waiting, Streaming, Starved };
    struct Transition {
        State from, to;
        std::int64_t at_ns;
        unsigned recovery;
    };

    explicit CaptureHealth(std::int64_t start_ns, std::int64_t timeout_ns = 250000000)
        : last_usable_ns_(start_ns), timeout_ns_(timeout_ns) {}

    std::optional<Transition> check(std::int64_t now_ns) {
        if (state_ == State::Starved || now_ns - last_usable_ns_ <= timeout_ns_)
            return std::nullopt;
        return transition(State::Starved, now_ns);
    }

    std::optional<Transition> observe(std::int64_t now_ns) {
        last_usable_ns_ = now_ns;
        if (state_ == State::Streaming)
            return std::nullopt;
        if (state_ == State::Starved)
            ++recovery_;
        return transition(State::Streaming, now_ns);
    }

    unsigned recovery() const {
        return recovery_;
    }
    State state() const {
        return state_;
    }
    static const char *name(State state) {
        switch (state) {
        case State::Waiting:
            return "waiting";
        case State::Streaming:
            return "streaming";
        case State::Starved:
            return "starved";
        }
        return "unknown";
    }

  private:
    std::optional<Transition> transition(State next, std::int64_t at_ns) {
        Transition event{state_, next, at_ns, recovery_};
        state_ = next;
        return event;
    }

    State state_ = State::Waiting;
    std::int64_t last_usable_ns_, timeout_ns_;
    unsigned recovery_ = 0;
};

} // namespace jetson_visdrone
