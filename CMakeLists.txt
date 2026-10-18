cmake_minimum_required(VERSION 3.18)

project(Jetson-VisDrone LANGUAGES CXX)

# TensorRT executables build on Jetson; host-only tests need no SDK.
include(CTest)
if(BUILD_TESTING)
    foreach(contract IN ITEMS vision_contract image_sequence cuda_preprocess_math)
        add_executable(${contract}_test tests/${contract}_test.cpp)
        target_compile_features(${contract}_test PRIVATE cxx_std_17)
        target_include_directories(${contract}_test PRIVATE src)
        add_test(NAME ${contract} COMMAND ${contract}_test)
    endforeach()
endif()
option(JETSON_VISDRONE_REQUIRE_TRT "Fail configuration if CUDA or TensorRT is missing" OFF)
option(JETSON_VISDRONE_REQUIRE_DETECT "Fail configuration if image detection dependencies are missing" OFF)
option(JETSON_VISDRONE_CUDA_PREPROCESS "Build CUDA image preprocessing support in detect_images (requires nvcc)" OFF)
find_package(CUDAToolkit QUIET)
find_package(OpenCV QUIET COMPONENTS core imgcodecs imgproc)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h
          PATH_SUFFIXES aarch64-linux-gnu x86_64-linux-gnu)
find_library(TENSORRT_LIBRARY NAMES nvinfer)

if(CUDAToolkit_FOUND)
    # This probe is ordinary C++; discovering a GPU does not require nvcc,
    # TensorRT or OpenCV. Build it before selecting a CUDA architecture.
    add_executable(cuda_device_info src/cuda_device_info.cpp)
    target_compile_features(cuda_device_info PRIVATE cxx_std_17)
    target_link_libraries(cuda_device_info PRIVATE CUDA::cudart)
endif()

if(CUDAToolkit_FOUND AND TENSORRT_INCLUDE_DIR AND TENSORRT_LIBRARY)
    add_library(jetson_visdrone_runtime STATIC
                runtime/buffer_pool.cpp runtime/tensorrt_executor.cpp)
    target_compile_features(jetson_visdrone_runtime PUBLIC cxx_std_17)
    target_include_directories(jetson_visdrone_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_include_directories(jetson_visdrone_runtime PRIVATE "${TENSORRT_INCLUDE_DIR}")
    target_link_libraries(jetson_visdrone_runtime PRIVATE "${TENSORRT_LIBRARY}" CUDA::cudart)
    add_executable(trt_raw src/trt_raw.cpp)
    target_link_libraries(trt_raw PRIVATE jetson_visdrone_runtime)
    if(OpenCV_FOUND)
        add_executable(detect src/detect.cpp)
        target_compile_features(detect PRIVATE cxx_std_17)
        target_include_directories(detect PRIVATE
                                   ${OpenCV_INCLUDE_DIRS})
        target_link_libraries(detect PRIVATE
                              jetson_visdrone_runtime ${OpenCV_LIBS})
        add_executable(detect_images src/detect_images.cpp)
        target_compile_features(detect_images PRIVATE cxx_std_17)
        target_include_directories(detect_images PRIVATE ${OpenCV_INCLUDE_DIRS})
        target_link_libraries(detect_images PRIVATE jetson_visdrone_runtime ${OpenCV_LIBS})
        if(JETSON_VISDRONE_CUDA_PREPROCESS)
            # FindCUDAToolkit and language detection have separate caches.
            # Reuse nvcc already found by the toolkit, including recovery from
            # an earlier cached CMAKE_CUDA_COMPILER=NOTFOUND. An explicit valid
            # compiler supplied by the caller always takes precedence.
            if(NOT CMAKE_CUDA_COMPILER AND "$ENV{CUDACXX}" STREQUAL ""
               AND CUDAToolkit_NVCC_EXECUTABLE
               AND EXISTS "${CUDAToolkit_NVCC_EXECUTABLE}")
                set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}"
                    CACHE FILEPATH "CUDA compiler" FORCE)
                set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
            elseif(DEFINED CMAKE_CUDA_COMPILER AND NOT CMAKE_CUDA_COMPILER)
                unset(CMAKE_CUDA_COMPILER CACHE)
                unset(CMAKE_CUDA_COMPILER)
            endif()
            include(CheckLanguage)
            check_language(CUDA)
            if(NOT CMAKE_CUDA_COMPILER)
                message(FATAL_ERROR
                    "CUDA compiler detection failed. Set CMAKE_CUDA_COMPILER to the installed nvcc path. "
                    "The probe may also fail because compilation is unsupported; inspect "
                    "${CMAKE_BINARY_DIR}/CMakeFiles/CheckCUDA and the CMake configure/error logs.")
            endif()
            enable_language(CUDA)
            add_library(jetson_visdrone_cuda_preprocess STATIC src/cuda_image_preprocess.cu)
            set_target_properties(jetson_visdrone_cuda_preprocess PROPERTIES
                                  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
            target_include_directories(jetson_visdrone_cuda_preprocess PRIVATE
                                       ${OpenCV_INCLUDE_DIRS} "${CMAKE_CURRENT_SOURCE_DIR}/runtime")
            target_link_libraries(jetson_visdrone_cuda_preprocess PUBLIC CUDA::cudart PRIVATE ${OpenCV_LIBS})
            target_compile_definitions(detect_images PRIVATE JETSON_VISDRONE_HAS_CUDA_PREPROCESS=1)
            target_link_libraries(detect_images PRIVATE jetson_visdrone_cuda_preprocess)
        endif()
    elseif(JETSON_VISDRONE_REQUIRE_DETECT OR JETSON_VISDRONE_CUDA_PREPROCESS)
        message(FATAL_ERROR "detect needs the OpenCV C++ development files")
    else()
        message(STATUS "OpenCV development files not found; skipping detect and detect_images")
    endif()
elseif(JETSON_VISDRONE_REQUIRE_TRT OR JETSON_VISDRONE_REQUIRE_DETECT OR JETSON_VISDRONE_CUDA_PREPROCESS)
    message(FATAL_ERROR "TensorRT targets need the CUDA Toolkit and TensorRT development files")
else()
    message(STATUS "CUDA Toolkit or TensorRT not found; skipping TensorRT targets")
endif()
