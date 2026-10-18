#!/usr/bin/env bash
# Jetson only: direct images -> shared Executor -> annotated images and JSON.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo 'Usage: bash tools/validate_image_pipeline.sh /path/to/model.engine' >&2
    exit 2
fi
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project_dir"
engine=$1
runner="$project_dir/build-jetson/detect"
bundle="$project_dir/outputs/image_inputs"
[[ -x "$runner" && -f "$engine" && -f "$bundle/manifest.json" ]] || {
    echo 'Missing detect, engine or outputs/image_inputs/manifest.json; build and sync first.' >&2
    exit 2
}
result=$(mktemp -d "$project_dir/outputs/image_pipeline_$(date +%Y%m%d_%H%M%S).XXXXXX")
printf 'Saving image validation to: %s\n' "$result"
sha256sum "$engine" "$runner" "$bundle/manifest.json" > "$result/assets.sha256"
sha256sum CMakeLists.txt src/detect.cpp src/detection_output.hpp src/image_preprocess.hpp src/yolo_postprocess.hpp \
    include/jetson_visdrone/*.hpp runtime/*.cpp runtime/cuda_check.hpp \
    tools/prepare_image_validation.py tools/compare_image_detection.py \
    tools/validate_image_pipeline.sh > "$result/source.sha256"
cp "$bundle/manifest.json" "$result/reference.json"
for name in scene wide_odd tall_odd blank; do
    mkdir -- "$result/$name"
    "$runner" "$bundle/$name.png" "$engine" "$result/$name/annotated.png" \
        --json "$result/$name/detections.json" --dump-input "$result/$name/input.bin" \
        2>&1 | tee "$result/$name/run.txt"
    python3 tools/compare_image_detection.py "$bundle" "$name" \
        "$result/$name/detections.json" "$result/$name/input.bin" \
        2>&1 | tee "$result/$name/compare.txt"
    [[ -s "$result/$name/annotated.png" ]]
done
# A missing image must fail, rather than run with uninitialized input.
if "$runner" "$result/missing.png" "$engine" > "$result/missing-image.txt" 2>&1; then
    echo 'FAIL: detect accepted a missing image' >&2
    exit 1
fi
grep -q 'Cannot read image:' "$result/missing-image.txt"
printf 'PASS: four image cases, preprocessing, ONNX detections, annotations and missing-image rejection.\n' \
    | tee "$result/COMPLETE.txt"
