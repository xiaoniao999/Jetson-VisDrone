#!/usr/bin/env bash
# Jetson correctness/reuse gate: one Executor processes a repeated four-image sequence.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo 'Usage: bash tools/validate_multi_image.sh /path/to/model.engine' >&2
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
images=()
for name in scene wide_odd tall_odd blank; do
    [[ -f "$bundle/$name.png" && -f "$bundle/$name.input.bin" ]] || {
        echo "Missing validation asset: $name; prepare and sync image_inputs first." >&2
        exit 2
    }
    images+=("$bundle/$name.png")
done
result=$(mktemp -d "$project_dir/outputs/multi_image_$(date +%Y%m%d_%H%M%S).XXXXXX")
printf 'Saving multi-image validation to: %s\n' "$result"
sha256sum "$engine" "$runner" "$bundle/manifest.json" \
    "$bundle/"*.png "$bundle/"*.input.bin > "$result/assets.sha256"
sha256sum CMakeLists.txt src/*.cpp src/*.hpp include/jetson_visdrone/*.hpp \
    runtime/*.cpp runtime/cuda_check.hpp tools/prepare_image_validation.py \
    tools/compare_image_detection.py tools/compare_multi_image.py \
    tools/validate_multi_image.sh > "$result/source.sha256"
cp -- "$bundle/manifest.json" "$result/reference.json"
{
    printf 'Validation: correctness and persistent Executor reuse; not a power/performance benchmark.\n'
    printf 'Command options: --warmup 8 --repeat 2 --dump-input\n'
    if [[ -f build-jetson/CMakeCache.txt ]]; then
        # Preserve the configuration and all configuration-specific optimization flags.
        grep -E '^(CMAKE_BUILD_TYPE|CMAKE_CXX_COMPILER|CMAKE_CXX_FLAGS[^:]*|OpenCV_DIR|TENSORRT_[^:]*|CUDAToolkit_[^:]*):' \
            build-jetson/CMakeCache.txt || true
        sha256sum build-jetson/CMakeCache.txt
    else
        printf 'CMakeCache.txt unavailable: build type and compiler flags unknown.\n'
    fi
} > "$result/build_configuration.txt"
# detect_images requires a new output directory; keep wrapper artifacts outside its session.
"$runner" "$engine" "$result/session" "${images[@]}" --warmup 8 --repeat 2 --dump-input \
    2>&1 | tee "$result/run.txt"
python3 tools/compare_multi_image.py "$bundle" "$result/session" --warmup 8 --repeat 2 \
    2>&1 | tee "$result/compare.txt"
# Invalid input must fail instead of silently processing a previous image's tensor.
if "$runner" "$engine" "$result/missing-image-session" "$result/missing.png" \
    --warmup 0 --repeat 1 > "$result/missing-image.txt" 2>&1; then
    echo 'FAIL: detect_images accepted a missing image' >&2
    exit 1
fi
grep -q 'Cannot read image:' "$result/missing-image.txt"
printf 'PASS: one Executor, four images repeated twice, ONNX references, timing summaries and missing-image rejection.\n' \
    | tee "$result/COMPLETE.txt"
