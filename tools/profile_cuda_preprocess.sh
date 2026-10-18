#!/usr/bin/env bash
# Short diagnostic timelines. Formal latency comes from unprofiled ABBA runs.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$project_dir/tools/cuda_benchmark_common.sh"
cd -- "$project_dir"
if [[ $# -gt 2 ]]; then
    echo 'Usage: bash tools/profile_cuda_preprocess.sh [ENGINE] [NEW_PROFILE_DIRECTORY]' >&2
    exit 2
fi
engine=${1:-$project_dir/models/visdrone-yolo26x-fp32.engine}
runner="$project_dir/build-jetson/detect_images"
bundle="$project_dir/outputs/image_inputs"
cuda_require_commands nsys nvpmodel python3 sha256sum
[[ -r "$engine" && -x "$runner" ]] || { echo 'Readable engine and built detect_images required.' >&2; exit 1; }
images=()
for name in scene wide_odd tall_odd blank; do
    [[ -r "$bundle/$name.png" ]] || { echo "Missing input: $bundle/$name.png" >&2; exit 1; }
    images+=("$bundle/$name.png")
done
mkdir -p -- "$project_dir/outputs"
if [[ $# == 2 ]]; then
    # A new directory prevents mixing captures and old completion markers.
    mkdir -- "$2"
    result_dir=$(cd -- "$2" && pwd)
else
    result_dir=$(mktemp -d "$project_dir/outputs/nsys_cuda_preprocess_$(date +%Y%m%d_%H%M%S).XXXXXX")
fi
trap 'printf "CUDA profile capture failed at line %s; retained results: %s\n" "$LINENO" "$result_dir" >&2' ERR
echo "Saving CPU/CUDA profiles to: $result_dir"
cuda_profile_preflight "$result_dir/preflight"
{
    date -Is
    uname -a
    id
    echo 'warmup=8 repeat=2 images=4 measured_requests=8 trace=cuda sample=none cpuctxsw=none'
    echo 'Capture includes initialization, warmup, measured loop and cleanup.'
    echo 'Profiler timings are diagnostic. Profiles have no input dumps or per-request outputs.'
    sha256sum "$engine" "$runner" "${images[@]}"
} > "$result_dir/environment.txt"
for backend in cpu cuda; do
    case_dir="$result_dir/$backend"
    mkdir -- "$case_dir"
    nvpmodel -q 2>&1 | tee "$case_dir/power_before.txt"
    command=(nsys profile --trace=cuda --sample=none --cpuctxsw=none
             --output="$case_dir/timeline" "$runner" "$engine" "$case_dir/session"
             "${images[@]}" --preprocess "$backend" --warmup 8 --repeat 2 --benchmark)
    cuda_write_command "$case_dir/command.txt" "${command[@]}"
    date -Is > "$case_dir/start.txt"
    "${command[@]}" 2>&1 | tee "$case_dir/profile.txt"
    date -Is > "$case_dir/end.txt"
    nvpmodel -q 2>&1 | tee "$case_dir/power_after.txt"
    [[ -s "$case_dir/timeline.nsys-rep" && -s "$case_dir/session/summary.json" ]] || {
        echo "Profile or completed session missing: $case_dir" >&2
        exit 1
    }
    python3 - "$case_dir/session/summary.json" "$backend" <<'PY'
import json
import sys
summary = json.load(open(sys.argv[1]))
if summary.get('benchmark_mode') is not True or summary.get('preprocess_backend') != sys.argv[2]:
    raise SystemExit('Profile did not use the requested benchmark backend.')
if summary.get('warmup_iterations') != 8 or summary.get('measured_requests') != 8:
    raise SystemExit('Profile warmup or measured request count is incorrect.')
PY
done
printf 'Both CPU/CUDA timelines captured; export pending.\n' > "$result_dir/CAPTURE_COMPLETE.txt"
bash "$project_dir/tools/export_cuda_preprocess_profile.sh" "$result_dir"
