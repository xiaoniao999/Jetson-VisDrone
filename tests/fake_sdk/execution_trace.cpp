// Link-only trace double for SDK-free runtime tests. These tests do not validate
// NVTX, CUDA profiler collection or trace measurements.
#include "jetson_visdrone/execution_trace.hpp"

namespace jetson_visdrone {
ExecutionTraceScope::ExecutionTraceScope(TraceStage stage, std::uint64_t)
    : stage_(stage), active_(false) {}
ExecutionTraceScope::~ExecutionTraceScope() = default;
void startExecutionTrace() {}
void stopExecutionTrace() {}
void writeExecutionTrace(const std::filesystem::path&) {}
} // namespace jetson_visdrone
