#include "jetson_visdrone/buffer_pool.hpp"
#include "jetson_visdrone/tensorrt_executor.hpp"
#include "jetson_visdrone/tensorrt_executor_cuda.hpp"
#include "state.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
template <typename Action> void requireThrows(Action action) {
    bool threw = false;
    try { action(); } catch (const std::exception&) { threw = true; }
    require(threw, "Expected an exception");
}
void reset() {
    require(fake_sdk::clean(), "Leaked resource or lifetime violation");
    fake_sdk::state = {};
}

void checkPool(jetson_visdrone::HostMemoryMode mode) {
    reset();
    {
        jetson_visdrone::BufferPool pool(4, 3, mode, 2);
        require(pool.capacity() == 2 && pool.available() == 2, "Pool capacity mismatch");
        const auto allocated = fake_sdk::state.allocation_calls;
        void* original = nullptr;
        {
            auto first = pool.acquire();
            auto second = pool.acquire();
            require(pool.available() == 0, "Pool should be full");
            requireThrows([&] { pool.acquire(); });
            original = first.deviceInput();
            require(original != second.deviceInput(), "Leases alias device storage");
            first.hostInput()[0] = 9.0f;
            auto moved = std::move(first);
            requireThrows([&] { first.hostInput(); });
            require(moved.hostInput()[0] == 9.0f, "Move lost lease content");
            moved = std::move(second); // Releases old slot before taking the other.
            require(pool.available() == 1, "Move assignment did not release old slot");
        }
        require(pool.available() == 2, "Lease release did not return slots");
        auto reused = pool.acquire();
        require(reused.deviceInput() == original, "Released storage was not reused");
        require(fake_sdk::state.allocation_calls == allocated, "Acquire allocated more memory");
    }
    reset();
    jetson_visdrone::BufferPool::Lease retained;
    {
        jetson_visdrone::BufferPool pool(4, 3, mode);
        retained = pool.acquire();
    }
    require(!fake_sdk::state.allocations.empty(), "Pool destroyed a retained lease's allocations");
    retained.hostInput()[0] = 3.0f;
    retained = {};
    reset();
}

void checkExecutor(const char* path, jetson_visdrone::HostMemoryMode mode) {
    reset();
    {
        jetson_visdrone::TensorRTExecutor executor(path, mode);
        require(executor.inputCount() == 4 && executor.outputCount() == 3, "Tensor count mismatch");
        require(executor.inputShape() == std::vector<std::int64_t>({1, 4}) &&
                executor.outputShape() == std::vector<std::int64_t>({1, 3}),
                "Tensor shape mismatch");
        requireThrows([&] { executor.run(); });
        requireThrows([&] { executor.output(); });
        float input[] = {1.0f, 2.0f, 3.0f, 4.0f};
        requireThrows([&] { executor.prepareInput(nullptr, 4); });
        requireThrows([&] { executor.prepareInput(input, 3); });
        const auto allocated = fake_sdk::state.allocation_calls;
        executor.prepareInput(input, 4);
        input[0] = 100.0f; // Executor must own its prepared input.
        for (int i = 0; i < 5; ++i) {
            executor.run();
            const auto* output = executor.output();
            require(output[0] == 3.0f && output[1] == 5.0f && output[2] == 7.0f,
                    "Wrong output or incomplete synchronization");
        }
        input[0] = -2.0f;
        executor.prepareInput(input, 4);
        requireThrows([&] { executor.output(); });
        executor.run();
        require(executor.output()[0] == -3.0f, "New input was not used");
        require(fake_sdk::state.allocation_calls == allocated, "Request path allocated memory");
    }
    reset();
}

void requirePoisoned(jetson_visdrone::TensorRTExecutor& executor, float* input) {
    int called = 0;
    jetson_visdrone::CudaInputWriter writer{[&](float*, std::size_t, cudaStream_t) { ++called; }};
    requireThrows([&] { executor.prepareInput(input, 4); });
    requireThrows([&] { executor.run(); });
    requireThrows([&] { executor.runWithCudaInput(writer); });
    requireThrows([&] { executor.output(); });
    requireThrows([&] { executor.copyDeviceInputToHost(input, 4); });
    require(called == 0, "Failed Executor invoked a CUDA input writer");
}

void checkCudaInputExecutor(const char* path, jetson_visdrone::HostMemoryMode mode) {
    reset();
    {
        jetson_visdrone::TensorRTExecutor executor(path, mode);
        float cpu[] = {1, 2, 3, 4};
        float diagnostic[4] = {};
        jetson_visdrone::CudaInputWriter empty;
        requireThrows([&] { executor.runWithCudaInput(empty); });
        requireThrows([&] { executor.copyDeviceInputToHost(diagnostic, 4); });
        executor.prepareInput(cpu, 4);
        requireThrows([&] { executor.copyDeviceInputToHost(diagnostic, 4); });
        executor.run();
        // An invalid writer/diagnostic argument must not poison or invalidate
        // a successfully completed CPU request and its reusable input.
        requireThrows([&] { executor.runWithCudaInput(empty); });
        requireThrows([&] { executor.copyDeviceInputToHost(nullptr, 4); });
        requireThrows([&] { executor.copyDeviceInputToHost(diagnostic, 3); });
        executor.run();
        executor.copyDeviceInputToHost(diagnostic, 4);
        for (std::size_t i = 0; i < 4; ++i) {
            require(diagnostic[i] == cpu[i], "CPU device-input diagnostic mismatch");
        }

        // Producer storage is external to the Executor, created before timing.
        void* allocation = nullptr;
        require(cudaMallocHost(&allocation, 4 * sizeof(float)) == cudaSuccess,
                "Cannot create simulated producer staging");
        auto* staging = static_cast<float*>(allocation);
        for (std::size_t i = 0; i < 4; ++i) staging[i] = static_cast<float>((i + 1) * 10);
        const auto allocated = fake_sdk::state.allocation_calls;
        const auto owned_stream = *fake_sdk::state.streams.begin();
        int called = 0;
        bool produced = false;
        jetson_visdrone::CudaInputWriter writer{[&](float* destination, std::size_t count, cudaStream_t stream) {
            ++called;
            require(count == 4 && stream == owned_stream, "Writer received wrong extent or stream");
            require(fake_sdk::state.allocations.count(destination) == 1 &&
                    !fake_sdk::state.allocations.at(destination), "Writer target is not device storage");
            require(cudaMemcpyAsync(destination, staging, count * sizeof(float),
                                    cudaMemcpyHostToDevice, stream) == cudaSuccess,
                    "Cannot queue simulated producer upload");
            // Delayed fake kernel: proves input-stage timing includes upload
            // and processing, and inference consumes the writer's destination.
            stream->pending.push_back([destination, count, &produced] {
                for (std::size_t i = 0; i < count; ++i) destination[i] += 1.0f;
                fake_sdk::state.clock_ms += 0.3f;
                produced = true;
            });
            require(!produced, "Simulated producer did not defer its GPU work");
        }};
        const auto timing = executor.runWithCudaInput(writer);
        require(called == 1 && produced && !fake_sdk::hasPending(),
                "Writer count or completion boundary is wrong");
        require(std::abs(timing.input_stage_ms - 0.4) < 1e-5 &&
                std::abs(timing.inference_ms - 1.0) < 1e-5 &&
                std::abs(timing.d2h_ms - 0.1) < 1e-5 && timing.wall_ms >= 0,
                "CUDA input timing boundaries mismatch");
        require(executor.output()[0] == 23 && executor.output()[1] == 43 && executor.output()[2] == 63,
                "Inference did not consume the produced device input");
        executor.copyDeviceInputToHost(diagnostic, 4);
        for (std::size_t i = 0; i < 4; ++i) {
            require(diagnostic[i] == staging[i] + 1, "Diagnostic copied stale host input");
        }
        // Producer-owned resources can be released before Executor destruction.
        require(cudaFreeHost(staging) == cudaSuccess, "Cannot release producer staging");
        require(!fake_sdk::state.lifetime_violation, "Returned while producer storage was in use");
        requireThrows([&] { executor.run(); }); // CUDA request discarded prepared CPU input.
        require(executor.output()[0] == 23, "Rejected CPU run invalidated completed CUDA output");

        cpu[0] = -2;
        jetson_visdrone::CudaInputWriter changed{[&](float* destination, std::size_t count, cudaStream_t stream) {
            ++called;
            require(stream == owned_stream, "Executor changed stream across CUDA requests");
            require(cudaMemcpyAsync(destination, cpu, count * sizeof(float),
                                    cudaMemcpyHostToDevice, stream) == cudaSuccess,
                    "Cannot queue changed CUDA input");
        }};
        executor.runWithCudaInput(changed);
        require(called == 2 && executor.output()[0] == -3, "New CUDA input was not used");
        executor.prepareInput(cpu, 4);
        requireThrows([&] { executor.output(); });
        requireThrows([&] { executor.copyDeviceInputToHost(diagnostic, 4); });
        cpu[0] = 100; // Returning to CPU mode must retain its ownership contract.
        executor.run();
        require(executor.output()[0] == -3, "CPU prepare did not own input after CUDA request");
        require(fake_sdk::state.allocation_calls == allocated, "CUDA request or diagnostic allocated storage");
    }
    reset();
}

void checkCudaInputFailures(const char* path) {
    // A callback that throws after submitting work must drain that work now,
    // before its producer-owned staging resources can leave scope.
    reset();
    {
        jetson_visdrone::TensorRTExecutor executor(path, jetson_visdrone::HostMemoryMode::Pinned);
        float source[] = {1, 2, 3, 4};
        bool completed = false;
        int called = 0;
        jetson_visdrone::CudaInputWriter writer{[&](float* destination, std::size_t count, cudaStream_t stream) {
            ++called;
            require(cudaMemcpyAsync(destination, source, count * sizeof(float),
                                    cudaMemcpyHostToDevice, stream) == cudaSuccess,
                    "Cannot queue failing producer upload");
            stream->pending.push_back([&] { completed = true; });
            throw std::runtime_error("Injected producer exception");
        }};
        bool original_error = false;
        try { executor.runWithCudaInput(writer); }
        catch (const std::runtime_error& error) {
            original_error = std::string(error.what()) == "Injected producer exception";
        }
        require(original_error && called == 1 && completed && !fake_sdk::hasPending(),
                "Callback exception escaped before completing producer work");
        requirePoisoned(executor, source);
    }
    reset();

    // One injected failure at each CUDA request API, including initial record,
    // producer upload, event recording, D2H, synchronization and elapsed times.
    for (std::size_t failure = 1; failure <= 10; ++failure) {
        {
            jetson_visdrone::TensorRTExecutor executor(path, jetson_visdrone::HostMemoryMode::Pinned);
            float source[] = {1, 2, 3, 4};
            bool produced = false;
            int called = 0;
            jetson_visdrone::CudaInputWriter writer{[&](float* destination, std::size_t count, cudaStream_t stream) {
                ++called;
                if (cudaMemcpyAsync(destination, source, count * sizeof(float),
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    throw std::runtime_error("Injected producer upload failure");
                }
                stream->pending.push_back([&] { produced = true; });
            }};
            fake_sdk::state.fail_call = fake_sdk::state.api_calls + failure;
            requireThrows([&] { executor.runWithCudaInput(writer); });
            require(called == (failure == 1 ? 0 : 1), "Failed request invoked writer more than once");
            require(!fake_sdk::hasPending(), "Failed CUDA request did not immediately drain its stream");
            require(produced == (failure > 2), "Producer completion mismatched submitted work");
            requirePoisoned(executor, source);
        }
        reset();
    }
    {
        jetson_visdrone::TensorRTExecutor executor(path);
        float source[] = {1, 2, 3, 4};
        bool completed = false;
        jetson_visdrone::CudaInputWriter writer{[&](float* destination, std::size_t count, cudaStream_t stream) {
            require(cudaMemcpyAsync(destination, source, count * sizeof(float),
                                    cudaMemcpyHostToDevice, stream) == cudaSuccess,
                    "Cannot queue producer for enqueue failure");
            stream->pending.push_back([&] { completed = true; });
        }};
        fake_sdk::state.fail_enqueue = true;
        requireThrows([&] { executor.runWithCudaInput(writer); });
        require(completed && !fake_sdk::hasPending(), "enqueue failure left producer work pending");
        requirePoisoned(executor, source);
    }
    reset();

    for (std::size_t failure = 1; failure <= 2; ++failure) {
        {
            jetson_visdrone::TensorRTExecutor executor(path);
            float source[] = {1, 2, 3, 4};
            float destination[4] = {};
            executor.prepareInput(source, 4);
            executor.run();
            fake_sdk::state.fail_call = fake_sdk::state.api_calls + failure;
            requireThrows([&] { executor.copyDeviceInputToHost(destination, 4); });
            require(!fake_sdk::hasPending(), "Failed diagnostic left a copy pending");
            if (failure == 2) {
                require(destination[0] == source[0], "Diagnostic exception escaped before draining copy");
            }
            requirePoisoned(executor, source);
        }
        reset();
    }
}

void checkInputSlots(const char* path, bool graph, bool mapped) {
    reset();
    {
        jetson_visdrone::PinnedInputBuffer first(4, mapped), second(4, mapped);
        for (unsigned i = 0; i < 4; ++i) {
            first.data()[i] = static_cast<float>(i + 1);
            second.data()[i] = static_cast<float>(i + 10);
        }
        jetson_visdrone::TensorRTExecutor executor(path, jetson_visdrone::HostMemoryMode::Pinned);
        requireThrows([&] { executor.enableCudaGraph(); });
        if (mapped) {
            executor.enableMappedInputSlots(first, second, graph);
            requireThrows([&] { executor.uploadInput(0, second, 1); });
        } else {
            executor.runWithPinnedInput(first);
            if (graph) executor.enableCudaGraph();
            executor.enableInputSlots();
        }
        require(executor.cudaGraphEnabled() == graph, "Wrong Graph state");
        const auto allocated = fake_sdk::state.allocation_calls;
        executor.uploadInput(0, first, 10);
        executor.uploadInput(1, second, 20);
        requireThrows([&] { executor.runUploadedInput(0, 9); });
        // Running the later upload first forces compute to wait for the copy
        // stream; Graph replay must retain this slot's fixed tensor addresses.
        executor.runUploadedInput(1, 20);
        require(executor.output()[0] == 21.0f, "Second slot consumed stale input");
        executor.runUploadedInput(0, 10);
        require(executor.output()[0] == 3.0f, "First slot aliased the second slot");
        requireThrows([&] { executor.runUploadedInput(0, 10); });
        first.data()[0] = -7.0f;
        executor.uploadInput(0, first, 11);
        executor.waitInputUpload(0);
        executor.runUploadedInput(0, 11);
        require(executor.output()[0] == -13.0f, "Reused slot did not consume the new generation");
        require(!fake_sdk::hasPending(), "Input slot request returned with pending work");
        require(fake_sdk::state.allocation_calls == allocated, "Input slot request allocated storage");
    }
    reset(); // Includes both contexts, captured graphs and mapped host owners.
}

void checkFailures(const char* path) {
    using fake_sdk::Model;
    for (auto model : {Model::WrongNames, Model::Dynamic, Model::WrongType,
                       Model::WrongLocation, Model::WrongFormat, Model::Overflow,
                       Model::RuntimeFailure, Model::EngineFailure, Model::ContextFailure,
                       Model::BindFailure}) {
        reset();
        fake_sdk::state.model = model;
        requireThrows([&] { jetson_visdrone::TensorRTExecutor executor(path); });
        reset();
    }
    // Every CUDA setup call in pinned initialization; later slots test pool rollback.
    for (std::size_t failure = 1; failure <= 10; ++failure) {
        fake_sdk::state.fail_call = failure;
        requireThrows([&] {
            jetson_visdrone::TensorRTExecutor executor(path, jetson_visdrone::HostMemoryMode::Pinned);
        });
        reset();
    }
    fake_sdk::state.fail_call = 7;
    requireThrows([] {
        jetson_visdrone::BufferPool pool(4, 3, jetson_visdrone::HostMemoryMode::Pinned, 2);
    });
    reset();
    for (bool enqueue_failure : {false, true}) {
        {
            jetson_visdrone::TensorRTExecutor executor(path, jetson_visdrone::HostMemoryMode::Pinned);
            float input[] = {1, 2, 3, 4};
            executor.prepareInput(input, 4);
            if (enqueue_failure) fake_sdk::state.fail_enqueue = true;
            else fake_sdk::state.fail_call = fake_sdk::state.api_calls + 3;
            requireThrows([&] { executor.run(); });
            require(!fake_sdk::hasPending(), "Failed CPU request did not drain borrowed input work");
            requireThrows([&] { executor.output(); });
            requireThrows([&] { executor.prepareInput(input, 4); });
            requireThrows([&] { executor.run(); });
        }
        reset(); // Destruction must synchronize before freeing anything.
    }
    requireThrows([] { jetson_visdrone::BufferPool pool(0, 3, jetson_visdrone::HostMemoryMode::Pageable); });
    requireThrows([] { jetson_visdrone::BufferPool pool(4, 3, jetson_visdrone::HostMemoryMode::Pageable, 0); });
    requireThrows([] {
        jetson_visdrone::BufferPool pool(std::numeric_limits<std::size_t>::max(), 3,
                                 jetson_visdrone::HostMemoryMode::Pageable);
    });
    reset();
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Expected a host-test engine fixture path");
        checkPool(jetson_visdrone::HostMemoryMode::Pageable);
        checkPool(jetson_visdrone::HostMemoryMode::Pinned);
        checkExecutor(argv[1], jetson_visdrone::HostMemoryMode::Pageable);
        checkExecutor(argv[1], jetson_visdrone::HostMemoryMode::Pinned);
        checkCudaInputExecutor(argv[1], jetson_visdrone::HostMemoryMode::Pageable);
        checkCudaInputExecutor(argv[1], jetson_visdrone::HostMemoryMode::Pinned);
        checkCudaInputFailures(argv[1]);
        for (bool graph : {false, true})
            for (bool mapped : {false, true})
                checkInputSlots(argv[1], graph, mapped);
        checkFailures(argv[1]);
        std::cout << "PASS: host simulation: reuse, leases, input ownership, Graph/slot ordering and failure cleanup\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
