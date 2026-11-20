#include "jetson_visdrone/nvmm_preprocess.hpp"
#include "jetson_visdrone/nvmm_mjpeg.hpp"

#include <cuda.h>
#include <cudaEGL.h>
#include <cuda_runtime.h>
#include <nvbufsurface.h>
#include <nvbufsurftransform.h>

#include <array>
#include <chrono>
#include <stdexcept>
#include <string>
#include <utility>

namespace jetson_visdrone {
namespace {

constexpr unsigned image_width = 640;
constexpr unsigned image_height = 360;
constexpr unsigned tensor_height = 640;
constexpr unsigned border_top = 140;
constexpr std::size_t plane = image_width * tensor_height;
constexpr std::size_t slot_values = 3 * plane;

void checkCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void checkDriver(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) return;
    const char* message = nullptr;
    cuGetErrorString(status, &message);
    throw std::runtime_error(std::string(operation) + ": " + (message ? message : "CUDA driver error"));
}

void checkSurface(int status, const char* operation) {
    if (status != 0)
        throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
}

double milliseconds(std::chrono::steady_clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

// The VIC surface uses RGBA bytes; only RGB reaches the model. The LUT is
// initialized by host float division, matching the existing exact byte lookup
// rather than introducing a GPU reciprocal-rounding difference.
__global__ void packRgba(const unsigned char* rgba, unsigned pitch,
                         cudaTextureObject_t texture, const float* normalization,
                         float* output, bool gray) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= plane) return;
    const unsigned x = index % image_width;
    const unsigned y = index / image_width;
    uchar4 pixel = make_uchar4(114, 114, 114, 255);
    if (!gray && y >= border_top && y < border_top + image_height) {
        const unsigned image_y = y - border_top;
        pixel = texture ? tex2D<uchar4>(texture, float(x) + 0.5f, float(image_y) + 0.5f)
                        : *reinterpret_cast<const uchar4*>(rgba + image_y * pitch + x * 4);
    }
    output[index] = normalization[pixel.x];
    output[plane + index] = normalization[pixel.y];
    output[2 * plane + index] = normalization[pixel.z];
}

struct RgbaSurface {
    NvBufSurface* surface = nullptr;
    bool egl_mapped = false;
    CUgraphicsResource resource = nullptr;
    CUeglFrame frame{};
    cudaTextureObject_t texture = 0;
};

} // namespace

struct NvmmBatchPreprocessor::Impl {
    std::array<RgbaSurface, 4> rgba;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    std::array<cudaEvent_t, 4> pack_begin{};
    std::array<cudaEvent_t, 4> pack_end{};
    float* tensor = nullptr;
    float* normalization = nullptr;
    unsigned valid_mask = 0;
    std::size_t surface_bytes = 0;
    mutable std::uint64_t copied_bytes = 0;

    Impl() {
        try {
            checkCuda(cudaSetDevice(0), "cudaSetDevice NVMM preparation");
            checkCuda(cudaFree(nullptr), "Initialize CUDA context for EGL interop");
            checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "Create preparation stream");
            checkCuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "Create preparation ready event");
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&tensor), input_count * sizeof(float)),
                      "Allocate prepared device tensor");
            checkCuda(cudaMalloc(reinterpret_cast<void**>(&normalization), 256 * sizeof(float)),
                      "Allocate normalization lookup");

            std::array<float, 256> table{};
            for (unsigned i = 0; i < table.size(); ++i)
                table[i] = static_cast<float>(i) / 255.0f;
            checkCuda(cudaMemcpyAsync(normalization, table.data(), sizeof(table),
                                      cudaMemcpyHostToDevice, stream), "Initialize normalization lookup");

            for (unsigned slot = 0; slot < rgba.size(); ++slot) {
                checkCuda(cudaEventCreate(&pack_begin[slot]), "Create pack begin event");
                checkCuda(cudaEventCreate(&pack_end[slot]), "Create pack end event");
                allocateSurface(rgba[slot]);
                launchPack(slot, true);
            }
            checkCuda(cudaEventRecord(ready, stream), "Record initial gray tensor ready");
            checkCuda(cudaStreamSynchronize(stream), "Finish initial device tensor");
        } catch (...) {
            release();
            throw;
        }
    }

    ~Impl() { release(); }

    void allocateSurface(RgbaSurface& image) {
        NvBufSurfaceCreateParams parameters{};
        parameters.gpuId = 0;
        parameters.width = image_width;
        parameters.height = image_height;
        parameters.colorFormat = NVBUF_COLOR_FORMAT_RGBA;
        parameters.layout = NVBUF_LAYOUT_PITCH;
        parameters.memType = NVBUF_MEM_SURFACE_ARRAY;
        checkSurface(NvBufSurfaceCreate(&image.surface, 1, &parameters), "Create VIC RGBA surface");
        image.surface->numFilled = 1;
        surface_bytes += image.surface->surfaceList[0].dataSize;

        checkSurface(NvBufSurfaceMapEglImage(image.surface, 0), "Map VIC surface as EGLImage");
        image.egl_mapped = true;
        checkDriver(cuGraphicsEGLRegisterImage(&image.resource,
                    static_cast<EGLImageKHR>(image.surface->surfaceList[0].mappedAddr.eglImage),
                    CU_GRAPHICS_MAP_RESOURCE_FLAGS_NONE), "Register EGLImage with CUDA");
        checkDriver(cuGraphicsResourceGetMappedEglFrame(&image.frame, image.resource, 0, 0),
                    "Get CUDA RGBA frame");
        if (image.frame.width != image_width || image.frame.height != image_height ||
                image.frame.planeCount != 1 || image.frame.numChannels != 4 ||
                image.frame.cuFormat != CU_AD_FORMAT_UNSIGNED_INT8)
            throw std::runtime_error("VIC RGBA surface has an unexpected CUDA layout");

        // Pitch surfaces normally map to a device pointer. Support an array
        // mapping too, so the memory handle is interpreted by its actual type.
        if (image.frame.frameType == CU_EGL_FRAME_TYPE_ARRAY) {
            cudaResourceDesc resource{};
            resource.resType = cudaResourceTypeArray;
            resource.res.array.array = reinterpret_cast<cudaArray_t>(image.frame.frame.pArray[0]);
            cudaTextureDesc sampling{};
            sampling.addressMode[0] = cudaAddressModeClamp;
            sampling.addressMode[1] = cudaAddressModeClamp;
            sampling.filterMode = cudaFilterModePoint;
            sampling.readMode = cudaReadModeElementType;
            checkCuda(cudaCreateTextureObject(&image.texture, &resource, &sampling, nullptr),
                      "Create point-sampled RGBA texture");
        } else if (image.frame.frameType != CU_EGL_FRAME_TYPE_PITCH) {
            throw std::runtime_error("Unsupported CUDA EGL frame type");
        }
    }

    void launchPack(unsigned slot, bool gray) {
        const auto& image = rgba[slot];
        const auto* pointer = image.frame.frameType == CU_EGL_FRAME_TYPE_PITCH
                            ? static_cast<const unsigned char*>(image.frame.frame.pPitch[0]) : nullptr;
        packRgba<<<(plane + 255) / 256, 256, 0, stream>>>(pointer, image.frame.pitch,
                     image.texture, normalization, tensor + slot * slot_values, gray);
        checkCuda(cudaGetLastError(), "Launch RGB NCHW pack");
    }

    void release() noexcept {
        // The owning pipeline returns a slot only after its blocking inference
        // request; this synchronization drains preparation, including failures.
        if (stream) cudaStreamSynchronize(stream);
        for (auto& image : rgba) {
            if (image.texture) cudaDestroyTextureObject(image.texture);
            if (image.resource) cuGraphicsUnregisterResource(image.resource);
            if (image.egl_mapped) NvBufSurfaceUnMapEglImage(image.surface, 0);
            if (image.surface) NvBufSurfaceDestroy(image.surface);
            image = {};
        }
        for (auto event : pack_begin) if (event) cudaEventDestroy(event);
        for (auto event : pack_end) if (event) cudaEventDestroy(event);
        if (ready) cudaEventDestroy(ready);
        if (tensor) cudaFree(tensor);
        if (normalization) cudaFree(normalization);
        if (stream) cudaStreamDestroy(stream);
    }
};

NvmmBatchPreprocessor::NvmmBatchPreprocessor() : impl_(std::make_unique<Impl>()) {}
NvmmBatchPreprocessor::~NvmmBatchPreprocessor() = default;
NvmmBatchPreprocessor::NvmmBatchPreprocessor(NvmmBatchPreprocessor&&) noexcept = default;
NvmmBatchPreprocessor& NvmmBatchPreprocessor::operator=(NvmmBatchPreprocessor&&) noexcept = default;

NvmmPreparationTiming NvmmBatchPreprocessor::prepare(
        const std::array<const DecodedVideoFrame*, 4>& frames, unsigned valid_mask) {
    if (valid_mask & ~15u) throw std::invalid_argument("Invalid NVMM preparation slot mask");
    checkCuda(cudaSetDevice(0), "Set preparation CUDA device");
    const auto begin = std::chrono::steady_clock::now();
    NvmmPreparationTiming timing;
    std::array<std::shared_ptr<void>, 4> retained_frames;
    impl_->valid_mask = 0;

    try {
        NvBufSurfTransformConfigParams session{};
        session.compute_mode = NvBufSurfTransformCompute_VIC;
        session.gpu_id = 0;
        checkSurface(NvBufSurfTransformSetSessionParams(&session), "Configure VIC preparation session");

        for (unsigned slot = 0; slot < frames.size(); ++slot) {
            const bool valid = valid_mask & (1u << slot);
            if (valid) {
                if (!frames[slot] || frames[slot]->width != 1280 || frames[slot]->height != 720)
                    throw std::invalid_argument("NVMM preparation requires an owned 1280x720 frame");
                retained_frames[slot] = frames[slot]->native_frame;
                auto* source = nvmmFrameSurface(*frames[slot]);
                NvBufSurfTransformRect source_rect{};
                source_rect.width = 1280;
                source_rect.height = 720;
                NvBufSurfTransformRect destination_rect{};
                destination_rect.width = image_width;
                destination_rect.height = image_height;
                NvBufSurfTransformParams transform{};
                transform.transform_flag = NVBUFSURF_TRANSFORM_CROP_SRC |
                                           NVBUFSURF_TRANSFORM_CROP_DST |
                                           NVBUFSURF_TRANSFORM_FILTER;
                transform.transform_filter = NvBufSurfTransformInter_Bilinear;
                transform.src_rect = &source_rect;
                transform.dst_rect = &destination_rect;

                const auto vic_begin = std::chrono::steady_clock::now();
                checkSurface(NvBufSurfTransform(source, impl_->rgba[slot].surface, &transform),
                             "VIC I420 to resized RGBA");
                timing.vic_ms += milliseconds(std::chrono::steady_clock::now() - vic_begin);
            }

            checkCuda(cudaEventRecord(impl_->pack_begin[slot], impl_->stream), "Record pack begin");
            impl_->launchPack(slot, !valid);
            checkCuda(cudaEventRecord(impl_->pack_end[slot], impl_->stream), "Record pack end");
        }
        checkCuda(cudaEventRecord(impl_->ready, impl_->stream), "Record prepared tensor ready");
        checkCuda(cudaStreamSynchronize(impl_->stream), "Wait for this prepared tensor");
        for (unsigned slot = 0; slot < frames.size(); ++slot) {
            float elapsed = 0;
            checkCuda(cudaEventElapsedTime(&elapsed, impl_->pack_begin[slot], impl_->pack_end[slot]),
                      "Read RGB pack event span");
            timing.pack_ms += elapsed;
        }
        impl_->valid_mask = valid_mask;
        timing.wall_ms = milliseconds(std::chrono::steady_clock::now() - begin);
        return timing;
    } catch (...) {
        // The decoded GstSamples must outlive any already-queued reading work.
        cudaStreamSynchronize(impl_->stream);
        throw;
    }
}

void NvmmBatchPreprocessor::patchGray(unsigned mask) {
    if (mask & ~15u) throw std::invalid_argument("Invalid NVMM gray slot mask");
    checkCuda(cudaSetDevice(0), "Set gray patch CUDA device");
    try {
        for (unsigned slot = 0; slot < 4; ++slot)
            if (mask & (1u << slot)) impl_->launchPack(slot, true);
        checkCuda(cudaEventRecord(impl_->ready, impl_->stream), "Record repaired tensor ready");
        checkCuda(cudaStreamSynchronize(impl_->stream), "Finish gray repair");
        impl_->valid_mask &= ~mask;
    } catch (...) {
        cudaStreamSynchronize(impl_->stream);
        throw;
    }
}

void NvmmBatchPreprocessor::copyTo(float* destination, std::size_t count, void* cuda_stream) const {
    if (!destination || count != input_count)
        throw std::invalid_argument("NVMM device input destination has wrong size");
    auto stream = static_cast<cudaStream_t>(cuda_stream);
    checkCuda(cudaStreamWaitEvent(stream, impl_->ready, 0), "Wait for prepared tensor on inference stream");
    checkCuda(cudaMemcpyAsync(destination, impl_->tensor, input_count * sizeof(float),
                              cudaMemcpyDeviceToDevice, stream), "Copy prepared tensor to fixed Graph input");
    impl_->copied_bytes += input_count * sizeof(float);
}

void NvmmBatchPreprocessor::copyToHost(float* destination, std::size_t count) const {
    if (!destination || count != input_count)
        throw std::invalid_argument("NVMM diagnostic tensor destination has wrong size");
    checkCuda(cudaMemcpyAsync(destination, impl_->tensor, count * sizeof(float),
                              cudaMemcpyDeviceToHost, impl_->stream), "Read diagnostic prepared tensor");
    checkCuda(cudaStreamSynchronize(impl_->stream), "Finish diagnostic tensor readback");
}

void NvmmBatchPreprocessor::copyRgbaToHost(unsigned slot, std::uint8_t* destination,
                                        std::size_t bytes) const {
    if (slot >= 4 || !destination || bytes != rgba_bytes_per_slot || !(impl_->valid_mask & (1u << slot)))
        throw std::invalid_argument("NVMM diagnostic RGBA request is invalid");
    const auto& image = impl_->rgba[slot];
    if (image.frame.frameType == CU_EGL_FRAME_TYPE_ARRAY) {
        checkCuda(cudaMemcpy2DFromArrayAsync(destination, image_width * 4,
                    reinterpret_cast<cudaArray_t>(image.frame.frame.pArray[0]), 0, 0,
                    image_width * 4, image_height, cudaMemcpyDeviceToHost, impl_->stream),
                  "Read diagnostic array RGBA");
    } else {
        checkCuda(cudaMemcpy2DAsync(destination, image_width * 4, image.frame.frame.pPitch[0],
                    image.frame.pitch, image_width * 4, image_height,
                    cudaMemcpyDeviceToHost, impl_->stream), "Read diagnostic pitch RGBA");
    }
    checkCuda(cudaStreamSynchronize(impl_->stream), "Finish diagnostic RGBA readback");
}

std::size_t NvmmBatchPreprocessor::ownedDeviceTensorBytes() const noexcept {
    return input_count * sizeof(float);
}
std::size_t NvmmBatchPreprocessor::rgbaSurfaceBytes() const noexcept { return impl_->surface_bytes; }
std::uint64_t NvmmBatchPreprocessor::deviceCopyBytes() const noexcept { return impl_->copied_bytes; }

} // namespace jetson_visdrone
