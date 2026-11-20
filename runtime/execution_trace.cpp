#include "jetson_visdrone/execution_trace.hpp"
#include "cuda_check.hpp"

#include <array>
#include <atomic>
#include <cuda_profiler_api.h>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <nvtx3/nvToolsExt.h>
#include <time.h>

namespace jetson_visdrone {
namespace {
constexpr const char *names[] = {
    "Video/CaptureRead",   "Video/JpegDecode",    "Video/BgrCopy",     "Video/PrepareBatch",
    "Video/WaitPrepared",  "Video/InferenceCall", "Video/OutputCopy",  "Video/ResultBatch",
    "Video/Nms",           "Video/DetectionLog",  "Video/InputUpload", "Video/PreparationPace",
    "Video/PreprocessSlot"};
struct Aggregate {
    std::uint64_t count = 0;
    std::int64_t cpu_ns = 0, wall_ns = 0;
};
std::array<Aggregate, static_cast<unsigned>(TraceStage::Count)> totals{};
std::mutex mutex;
std::atomic<bool> active{false};
std::int64_t begin_raw = 0, end_raw = 0;

std::int64_t clockNs(clockid_t clock) {
    timespec now{};
    clock_gettime(clock, &now);
    return std::int64_t(now.tv_sec) * 1000000000LL + now.tv_nsec;
}
} // namespace

ExecutionTraceScope::ExecutionTraceScope(TraceStage stage, std::uint64_t identity)
    : stage_(stage), active_(active.load(std::memory_order_relaxed)) {
    if (!active_)
        return;
    nvtxEventAttributes_t event{};
    event.version = NVTX_VERSION;
    event.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    event.messageType = NVTX_MESSAGE_TYPE_ASCII;
    event.message.ascii = names[static_cast<unsigned>(stage)];
    event.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
    event.payload.ullValue = identity;
    nvtxRangePushEx(&event);
    wall_begin_ = clockNs(CLOCK_MONOTONIC_RAW);
    cpu_begin_ = clockNs(CLOCK_THREAD_CPUTIME_ID);
}

ExecutionTraceScope::~ExecutionTraceScope() {
    if (!active_)
        return;
    const auto cpu = clockNs(CLOCK_THREAD_CPUTIME_ID) - cpu_begin_;
    const auto wall = clockNs(CLOCK_MONOTONIC_RAW) - wall_begin_;
    nvtxRangePop();
    std::lock_guard<std::mutex> lock(mutex);
    auto &row = totals[static_cast<unsigned>(stage_)];
    ++row.count;
    row.cpu_ns += cpu;
    row.wall_ns += wall;
}

void startExecutionTrace() {
    detail::checkCuda(cudaSetDevice(0), "cudaSetDevice trace owner");
    detail::checkCuda(cudaProfilerStart(), "cudaProfilerStart");
    nvtxRangePushA("Video/TraceWindow");
    begin_raw = clockNs(CLOCK_MONOTONIC_RAW);
    active.store(true, std::memory_order_relaxed);
}

void stopExecutionTrace() {
    active.store(false, std::memory_order_relaxed);
    end_raw = clockNs(CLOCK_MONOTONIC_RAW);
    nvtxRangePop();
    detail::checkCuda(cudaProfilerStop(), "cudaProfilerStop");
}

void writeExecutionTrace(const std::filesystem::path &out) {
    // Workers have joined. Scopes entered before stop may finish just after it;
    // retain full CPU durations, and use fully enclosed NVTX ranges for GPU joins.
    std::ofstream file(out / "trace_cpu.json");
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file << std::setprecision(12) << "{\"begin_raw_ns\":" << begin_raw
         << ",\"end_raw_ns\":" << end_raw << ",\"stages\":{";
    for (unsigned i = 0; i < totals.size(); ++i) {
        const auto &row = totals[i];
        file << (i ? "," : "") << std::quoted(names[i]) << ":{\"count\":" << row.count
             << ",\"cpu_ms\":" << row.cpu_ns / 1e6 << ",\"wall_ms\":" << row.wall_ns / 1e6 << '}';
    }
    file << "}}\n";
}
} // namespace jetson_visdrone
