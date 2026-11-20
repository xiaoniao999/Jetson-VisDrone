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
    std::vector<std::function<void()>> captured;
    bool capturing = false;
};
struct FakeEvent {
    float time = 0.0f;
    FakeStream* producer = nullptr;
    std::size_t recorded = 0, completed = 0;
};
struct FakeGraph { std::vector<std::function<void()>> work; };
struct FakeGraphExec { std::vector<std::function<void()>> work; };

namespace fake_sdk {
enum class Model {
    Valid, WrongNames, Dynamic, WrongType, WrongLocation, WrongFormat,
    Overflow, RuntimeFailure, EngineFailure, ContextFailure, BindFailure
};

struct State {
    std::unordered_map<void*, bool> allocations;
    std::unordered_set<FakeStream*> streams;
    std::unordered_set<FakeEvent*> events;
    std::unordered_set<FakeGraph*> graphs;
    std::unordered_set<FakeGraphExec*> graph_executables;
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
           state.graphs.empty() && state.graph_executables.empty() &&
           state.runtimes == 0 && state.engines == 0 && state.contexts == 0 &&
           !state.lifetime_violation;
}

inline void enqueue(FakeStream* stream, std::function<void()> task) {
    (stream->capturing ? stream->captured : stream->pending).push_back(std::move(task));
}

// Ordered CPU simulation only. It models event dependencies, not concurrency or
// GPU timings, and deliberately does not claim real CUDA Graph qualification.
inline void drain(FakeStream* stream, const FakeEvent* until = nullptr,
                  std::size_t generation = 0) {
    while (!stream->pending.empty() && (!until || until->completed < generation)) {
        auto task = std::move(stream->pending.front());
        stream->pending.erase(stream->pending.begin());
        task();
    }
}
}  // namespace fake_sdk
