#pragma once

// Host-only test double. This is not a TensorRT/CUDA implementation.
#include <cstddef>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct FakeStream {
    std::vector<std::function<void()>> pending;
};
struct FakeEvent { float time = 0.0f; };

namespace fake_sdk {
enum class Model {
    Valid, WrongNames, Dynamic, WrongType, WrongLocation, WrongFormat,
    Overflow, RuntimeFailure, EngineFailure, ContextFailure, BindFailure
};

struct State {
    std::unordered_map<void*, bool> allocations;
    std::unordered_set<FakeStream*> streams;
    std::unordered_set<FakeEvent*> events;
    std::size_t allocation_calls = 0;
    std::size_t api_calls = 0;
    std::size_t fail_call = 0;
    int runtimes = 0;
    int engines = 0;
    int contexts = 0;
    bool fail_enqueue = false;
    bool lifetime_violation = false;
    float clock_ms = 0.0f;
    Model model = Model::Valid;
};

inline State state;

inline bool failCall() {
    ++state.api_calls;
    return state.fail_call != 0 && state.api_calls == state.fail_call;
}

inline bool hasPending() {
    for (auto* stream : state.streams) {
        if (!stream->pending.empty()) return true;
    }
    return false;
}

inline bool clean() {
    return state.allocations.empty() && state.streams.empty() && state.events.empty() &&
           state.runtimes == 0 && state.engines == 0 && state.contexts == 0 &&
           !state.lifetime_violation;
}
}  // namespace fake_sdk
