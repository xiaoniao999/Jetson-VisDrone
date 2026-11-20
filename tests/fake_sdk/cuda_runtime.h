#pragma once

#include "state.hpp"
#include <cstdlib>
#include <cstring>

using cudaStream_t = FakeStream*;
using cudaEvent_t = FakeEvent*;
using cudaGraph_t = FakeGraph*;
using cudaGraphExec_t = FakeGraphExec*;
using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorUnknown = 1;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
constexpr unsigned cudaHostAllocDefault = 0;
constexpr unsigned cudaHostAllocMapped = 2;
constexpr unsigned cudaStreamNonBlocking = 1;
constexpr int cudaStreamCaptureModeGlobal = 0;

inline const char* cudaGetErrorString(cudaError_t) { return "injected host-test error"; }
inline cudaError_t cudaSetDevice(int) {
    return fake_sdk::failCall() ? cudaErrorUnknown : cudaSuccess;
}

inline cudaError_t fakeAllocate(void** pointer, std::size_t bytes, bool pinned) {
    if (fake_sdk::failCall()) return cudaErrorUnknown;
    *pointer = std::malloc(bytes);
    if (!*pointer) return cudaErrorUnknown;
    fake_sdk::state.allocations[*pointer] = pinned;
    ++fake_sdk::state.allocation_calls;
    return cudaSuccess;
}
inline cudaError_t cudaMalloc(void** pointer, std::size_t bytes) {
    return fakeAllocate(pointer, bytes, false);
}
inline cudaError_t cudaMallocHost(void** pointer, std::size_t bytes) {
    return fakeAllocate(pointer, bytes, true);
}
inline cudaError_t cudaHostAlloc(void** pointer, std::size_t bytes, unsigned) {
    return fakeAllocate(pointer, bytes, true);
}
inline cudaError_t cudaHostGetDevicePointer(void** device, void* host, unsigned) {
    if (fake_sdk::failCall()) return cudaErrorUnknown;
    const auto found = fake_sdk::state.allocations.find(host);
    if (found == fake_sdk::state.allocations.end() || !found->second) return cudaErrorUnknown;
    *device = host;
    return cudaSuccess;
}
inline cudaError_t fakeFree(void* pointer, bool pinned) {
    auto& state = fake_sdk::state;
    const auto found = state.allocations.find(pointer);
    if (found == state.allocations.end() || found->second != pinned || fake_sdk::hasPending()) {
        state.lifetime_violation = true;
    }
    if (found != state.allocations.end()) state.allocations.erase(found);
    std::free(pointer);
    return cudaSuccess;
}
inline cudaError_t cudaFree(void* pointer) { return fakeFree(pointer, false); }
inline cudaError_t cudaFreeHost(void* pointer) { return fakeFree(pointer, true); }

inline cudaError_t cudaStreamCreate(cudaStream_t* stream) {
    if (fake_sdk::failCall()) return cudaErrorUnknown;
    *stream = new FakeStream;
    fake_sdk::state.streams.insert(*stream);
    return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    if (fake_sdk::failCall()) return cudaErrorUnknown;
    fake_sdk::drain(stream);
    return cudaSuccess;
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned) {
    return cudaStreamCreate(stream);
}
inline cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    if (!stream->pending.empty() || stream->capturing) fake_sdk::state.lifetime_violation = true;
    fake_sdk::state.streams.erase(stream);
    delete stream;
    return cudaSuccess;
}
inline cudaError_t cudaEventCreate(cudaEvent_t* event) {
    if (fake_sdk::failCall()) return cudaErrorUnknown;
    *event = new FakeEvent;
    fake_sdk::state.events.insert(*event);
    return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t event) {
    if (fake_sdk::hasPending()) fake_sdk::state.lifetime_violation = true;
    fake_sdk::state.events.erase(event);
    delete event;
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (fake_sdk::failCall()) return cudaErrorUnknown;
    event->producer = stream;
    const auto generation = ++event->recorded;
    fake_sdk::enqueue(stream, [event, generation] {
        event->time = fake_sdk::state.clock_ms;
        event->completed = generation;
    });
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    if (fake_sdk::failCall()) return cudaErrorUnknown;
    if (event->producer) fake_sdk::drain(event->producer, event, event->recorded);
    return cudaSuccess;
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned) {
    if (fake_sdk::failCall()) return cudaErrorUnknown;
    const auto generation = event->recorded;
    fake_sdk::enqueue(stream, [event, generation] {
        if (event->producer) fake_sdk::drain(event->producer, event, generation);
    });
    return cudaSuccess;
}
inline cudaError_t cudaEventElapsedTime(float* value, cudaEvent_t first, cudaEvent_t last) {
    if (fake_sdk::failCall()) return cudaErrorUnknown;
    *value = last->time - first->time;
    return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* destination, const void* source, std::size_t bytes,
                                   cudaMemcpyKind, cudaStream_t stream) {
    if (fake_sdk::failCall()) return cudaErrorUnknown;
    fake_sdk::enqueue(stream, [destination, source, bytes] {
        std::memcpy(destination, source, bytes);
        fake_sdk::state.clock_ms += 0.1f;
    });
    return cudaSuccess;
}

inline cudaError_t cudaStreamBeginCapture(cudaStream_t stream, int) {
    if (fake_sdk::failCall() || stream->capturing || !stream->pending.empty()) return cudaErrorUnknown;
    stream->capturing = true;
    stream->captured.clear();
    return cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph) {
    const bool failed = fake_sdk::failCall();
    if (!stream->capturing) return cudaErrorUnknown;
    stream->capturing = false;
    if (failed) {
        stream->captured.clear();
        *graph = nullptr;
        return cudaErrorUnknown;
    }
    *graph = new FakeGraph{std::move(stream->captured)};
    fake_sdk::state.graphs.insert(*graph);
    return cudaSuccess;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* executable, cudaGraph_t graph,
                                       unsigned long long) {
    if (fake_sdk::failCall() || !graph) return cudaErrorUnknown;
    *executable = new FakeGraphExec{graph->work};
    fake_sdk::state.graph_executables.insert(*executable);
    return cudaSuccess;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t executable, cudaStream_t stream) {
    if (fake_sdk::failCall() || !executable) return cudaErrorUnknown;
    for (const auto& task : executable->work) fake_sdk::enqueue(stream, task);
    return cudaSuccess;
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t executable) {
    if (fake_sdk::hasPending()) fake_sdk::state.lifetime_violation = true;
    fake_sdk::state.graph_executables.erase(executable);
    delete executable;
    return cudaSuccess;
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    fake_sdk::state.graphs.erase(graph);
    delete graph;
    return cudaSuccess;
}
