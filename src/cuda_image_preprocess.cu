#include "cuda_image_preprocess.hpp"
#include "cuda_preprocess_math.hpp"

#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>

namespace vision {
namespace {

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

__global__ void preprocessKernel(const unsigned char* source, int width, int height,
                                 int resized_width, int resized_height, int pad_left,
                                 int pad_top, float* destination) {
    constexpr int plane = kInputWidth * kInputHeight;
    const int offset = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (offset >= plane) return;
    const auto pixel = cuda_preprocess_detail::letterboxPixel(
        source, width, height, resized_width, resized_height, pad_left, pad_top,
        offset % kInputWidth, offset / kInputWidth);
    destination[offset] = pixel.red;
    destination[plane + offset] = pixel.green;
    destination[2 * plane + offset] = pixel.blue;
}

bool sameGeometry(const LetterboxGeometry& left, const LetterboxGeometry& right) {
    return left.image.original_width == right.image.original_width &&
           left.image.original_height == right.image.original_height &&
           left.image.pad_left == right.image.pad_left &&
           left.image.pad_top == right.image.pad_top && left.image.scale == right.image.scale &&
           left.resized_width == right.resized_width &&
           left.resized_height == right.resized_height && left.pad_right == right.pad_right &&
           left.pad_bottom == right.pad_bottom;
}

}  // namespace

struct CudaImagePreprocessor::Impl {
    explicit Impl(std::size_t capacity) : capacity_bytes(capacity) {
        if (capacity == 0) throw std::invalid_argument("BGR staging capacity must be positive");
        try {
            checkCuda(cudaMallocHost(reinterpret_cast<void**>(&host_source), capacity),
                      "cudaMallocHost preprocessing source");
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&device_source), capacity),
                      "cudaMalloc preprocessing source");
            checkCuda(cudaEventCreate(&upload_start), "cudaEventCreate upload start");
            checkCuda(cudaEventCreate(&upload_end), "cudaEventCreate upload end");
            checkCuda(cudaEventCreate(&kernel_end), "cudaEventCreate kernel end");
        } catch (...) {
            release();
            throw;
        }
    }

    ~Impl() { release(); }

    void release() noexcept {
        // last_stream also covers partial enqueue failures before the completion
        // event could be recorded. Destruction must not free an in-flight source.
        if (submitted) {
            if (completion_recorded) {
                const auto status = cudaEventSynchronize(kernel_end);
                if (status != cudaSuccess) (void)cudaStreamSynchronize(last_stream);
            } else {
                (void)cudaStreamSynchronize(last_stream);
            }
        }
        // Cleanup is best effort and cannot throw during stack unwinding.
        if (kernel_end) (void)cudaEventDestroy(kernel_end);
        if (upload_end) (void)cudaEventDestroy(upload_end);
        if (upload_start) (void)cudaEventDestroy(upload_start);
        if (device_source) (void)cudaFree(device_source);
        if (host_source) (void)cudaFreeHost(host_source);
        kernel_end = nullptr;
        upload_end = nullptr;
        upload_start = nullptr;
        device_source = nullptr;
        host_source = nullptr;
        submitted = false;
    }

    void ensureReusable() {
        if (failed) throw std::logic_error("CUDA preprocessing failed; recreate the preprocessor");
        if (!submitted) return;
        const auto status = cudaEventQuery(kernel_end);
        if (status == cudaErrorNotReady) {
            throw std::logic_error("Previous CUDA preprocessing has not completed");
        }
        if (status != cudaSuccess) {
            failed = true;
            checkCuda(status, "cudaEventQuery preprocessing completion");
        }
        submitted = false;
    }

    std::size_t capacity_bytes;
    unsigned char* host_source = nullptr;
    unsigned char* device_source = nullptr;
    cudaEvent_t upload_start = nullptr;
    cudaEvent_t upload_end = nullptr;
    cudaEvent_t kernel_end = nullptr;
    cudaStream_t last_stream = nullptr;
    LetterboxGeometry geometry{};
    std::size_t source_bytes = 0;
    bool prepared = false;
    bool submitted = false;
    bool completion_recorded = false;
    bool failed = false;
};

CudaImagePreprocessor::CudaImagePreprocessor(std::size_t capacity_bytes)
    : impl_(std::make_unique<Impl>(capacity_bytes)) {}

CudaImagePreprocessor::~CudaImagePreprocessor() = default;

void CudaImagePreprocessor::prepare(const cv::Mat& image, const LetterboxGeometry& geometry) {
    auto& state = *impl_;
    state.ensureReusable();
    state.prepared = false;
    state.completion_recorded = false;
    if (image.empty() || image.type() != CV_8UC3 || image.cols <= 0 || image.rows <= 0) {
        throw std::invalid_argument("Expected a nonempty 8-bit BGR source image");
    }
    if (!sameGeometry(geometry, letterboxGeometry(image.cols, image.rows))) {
        throw std::invalid_argument("CUDA preprocessing requires matching letterbox geometry");
    }
    const auto width = static_cast<std::size_t>(image.cols);
    const auto height = static_cast<std::size_t>(image.rows);
    if (width > state.capacity_bytes / 3 || width * 3 > state.capacity_bytes / height) {
        throw std::invalid_argument("Source image exceeds preallocated BGR staging capacity");
    }
    const std::size_t row_bytes = width * 3;
    for (int row = 0; row < image.rows; ++row) {
        std::memcpy(state.host_source + static_cast<std::size_t>(row) * row_bytes,
                    image.ptr<unsigned char>(row), row_bytes);
    }
    state.geometry = geometry;
    state.source_bytes = row_bytes * height;
    state.prepared = true;
}

void CudaImagePreprocessor::enqueue(float* destination, std::size_t input_count,
                                    cudaStream_t stream) {
    auto& state = *impl_;
    state.ensureReusable();
    if (!state.prepared) throw std::logic_error("Prepare a source image before CUDA enqueue");
    if (!destination || input_count != static_cast<std::size_t>(3) * kInputWidth * kInputHeight) {
        throw std::invalid_argument("Expected CUDA destination [1,3,640,640]");
    }
    state.last_stream = stream;
    state.submitted = true;
    state.completion_recorded = false;
    try {
        checkCuda(cudaEventRecord(state.upload_start, stream), "cudaEventRecord upload start");
        checkCuda(cudaMemcpyAsync(state.device_source, state.host_source, state.source_bytes,
                                  cudaMemcpyHostToDevice, stream),
                  "cudaMemcpyAsync BGR upload");
        checkCuda(cudaEventRecord(state.upload_end, stream), "cudaEventRecord upload end");
        constexpr int threads = 256;
        constexpr int blocks = (kInputWidth * kInputHeight + threads - 1) / threads;
        const auto& geometry = state.geometry;
        preprocessKernel<<<blocks, threads, 0, stream>>>(
            state.device_source, geometry.image.original_width, geometry.image.original_height,
            geometry.resized_width, geometry.resized_height, geometry.image.pad_left,
            geometry.image.pad_top, destination);
        checkCuda(cudaGetLastError(), "CUDA preprocessing kernel launch");
        checkCuda(cudaEventRecord(state.kernel_end, stream), "cudaEventRecord kernel end");
        state.completion_recorded = true;
    } catch (...) {
        state.failed = true;
        throw;
    }
}

CudaPreprocessTiming CudaImagePreprocessor::timing() const {
    const auto& state = *impl_;
    if (state.failed || !state.completion_recorded) {
        throw std::logic_error("No successful CUDA preprocessing timing is available");
    }
    const auto status = cudaEventQuery(state.kernel_end);
    if (status == cudaErrorNotReady) {
        throw std::logic_error("Synchronize CUDA preprocessing before reading timings");
    }
    checkCuda(status, "cudaEventQuery preprocessing timing");
    float upload_ms = 0;
    float kernel_ms = 0;
    checkCuda(cudaEventElapsedTime(&upload_ms, state.upload_start, state.upload_end),
              "cudaEventElapsedTime BGR upload");
    checkCuda(cudaEventElapsedTime(&kernel_ms, state.upload_end, state.kernel_end),
              "cudaEventElapsedTime preprocessing kernel");
    return {upload_ms, kernel_ms};
}

}  // namespace vision
