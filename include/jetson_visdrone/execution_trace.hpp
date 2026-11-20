#pragma once

#include <cstdint>
#include <filesystem>

namespace jetson_visdrone {

// Optional diagnostic scopes, disabled outside one explicitly requested window.
// CPU time excludes descheduling; wall time includes waits. Nested stages must
// not be added together when estimating total CPU work.
enum class TraceStage : unsigned {
    CaptureRead,
    JpegDecode,
    BgrCopy,
    PrepareBatch,
    WaitPrepared,
    InferenceCall,
    OutputCopy,
    ResultBatch,
    Nms,
    DetectionLog,
    InputUpload,
    PreparationPace,
    PreprocessSlot,
    Count
};

class ExecutionTraceScope {
  public:
    explicit ExecutionTraceScope(TraceStage stage, std::uint64_t identity = 0);
    ~ExecutionTraceScope();
    ExecutionTraceScope(const ExecutionTraceScope &) = delete;
    ExecutionTraceScope &operator=(const ExecutionTraceScope &) = delete;

  private:
    TraceStage stage_;
    bool active_;
    std::int64_t cpu_begin_ = 0, wall_begin_ = 0;
};

// Call start/stop from the serial GPU worker between completed requests.
// Collection ends without terminating the application or changing its policy.
void startExecutionTrace();
void stopExecutionTrace();
void writeExecutionTrace(const std::filesystem::path &out);

} // namespace jetson_visdrone
