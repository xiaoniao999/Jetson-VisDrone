#!/usr/bin/env bash
# Jetson gate: CPU and CUDA preprocessing must each match the unchanged reference.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo 'Usage: bash tools/validate_cuda_preprocess.sh /path/to/model.engine' >&2
    exit 2
fi
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project_dir"
engine=$1
runner="$project_dir/build-jetson/detect_images"
bundle="$project_dir/outputs/image_inputs"
[[ -x "$runner" && -f "$engine" && -f "$bundle/manifest.json" ]] || {
    echo 'Missing detect_images, engine or outputs/image_inputs/manifest.json; build and sync first.' >&2
    exit 2
}
if ! capabilities=$("$runner" --capabilities 2>&1); then
    echo 'detect_images is outdated; configure and build the updated CUDA-enabled target first.' >&2
    exit 2
fi
if [[ "$capabilities" != 'preprocess=cpu,cuda' ]]; then
    echo 'detect_images has no CUDA preprocessing support; rebuild with JETSON_VISDRONE_CUDA_PREPROCESS=ON.' >&2
    exit 2
fi
images=()
for name in scene wide_odd tall_odd blank; do
    [[ -f "$bundle/$name.png" && -f "$bundle/$name.input.bin" ]] || {
        echo "Missing validation asset: $name; prepare and sync image_inputs first." >&2
        exit 2
    }
    images+=("$bundle/$name.png")
done
result=$(mktemp -d "$project_dir/outputs/cuda_preprocess_$(date +%Y%m%d_%H%M%S).XXXXXX")
printf 'Saving CUDA preprocessing validation to: %s\n' "$result"
sha256sum "$engine" "$runner" "$bundle/manifest.json" \
    "$bundle/"*.png "$bundle/"*.input.bin > "$result/assets.sha256"
shopt -s nullglob
sources=(CMakeLists.txt src/*.cpp src/*.hpp src/*.cu include/jetson_visdrone/*.hpp \
         runtime/*.cpp runtime/*.hpp runtime/*.cu tools/prepare_image_validation.py \
         tools/compare_image_detection.py tools/compare_multi_image.py \
         tools/compare_cuda_preprocess.py tools/validate_cuda_preprocess.sh)
sha256sum "${sources[@]}" > "$result/source.sha256"
cp -- "$bundle/manifest.json" "$result/reference.json"
{
    printf 'Validation: CPU/CUDA correctness and persistent Executor reuse; not a monitored benchmark.\n'
    printf 'Both commands: --warmup 8 --repeat 2 --dump-input, separately --preprocess cpu and cuda.\n'
    if [[ -f build-jetson/CMakeCache.txt ]]; then
        grep -E '^(CMAKE_BUILD_TYPE|CMAKE_(CXX|CUDA)_COMPILER|CMAKE_(CXX|CUDA)_FLAGS[^:]*|CMAKE_CUDA_ARCHITECTURES|JETSON_VISDRONE_CUDA_PREPROCESS|OpenCV_DIR|TENSORRT_[^:]*|CUDAToolkit_[^:]*):' \
            build-jetson/CMakeCache.txt || true
        sha256sum build-jetson/CMakeCache.txt
    else
        printf 'CMakeCache.txt unavailable: build type and compiler flags unknown.\n'
    fi
} > "$result/build_configuration.txt"
for backend in cpu cuda; do
    mkdir -- "$result/$backend"
    # Each output session is new. Root logs/hashes are kept outside the session.
    "$runner" "$engine" "$result/$backend/session" "${images[@]}" \
        --preprocess "$backend" --warmup 8 --repeat 2 --dump-input \
        2>&1 | tee "$result/$backend/run.txt"
done
python3 tools/compare_cuda_preprocess.py "$bundle" "$result/cpu/session" "$result/cuda/session" \
    --warmup 8 --repeat 2 2>&1 | tee "$result/compare.txt"
printf 'PASS: CPU and CUDA preprocessing each match unchanged references for four images repeated twice; timing records verified.\n' \
    | tee "$result/COMPLETE.txt"
