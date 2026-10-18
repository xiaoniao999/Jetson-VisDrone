#pragma once

#include "state.hpp"
#include <cstdlib>
#include <cstring>

using cudaStream_t = FakeStream*;
using cudaEvent_t = FakeEvent*;
using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorUnknown = 1;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };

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
    auto work = std::move(stream->pending);
    stream->pending.clear();
    for (auto& task : work) task();
    return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    if (!stream->pending.empty()) fake_sdk::state.lifetime_violation = true;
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
    stream->pending.push_back([event] { event->time = fake_sdk::state.clock_ms; });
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
    stream->pending.push_back([destination, source, bytes] {
        std::memcpy(destination, source, bytes);
        fake_sdk::state.clock_ms += 0.1f;
    });
    return cudaSuccess;
}
