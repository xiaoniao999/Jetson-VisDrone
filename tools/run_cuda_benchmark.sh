#!/usr/bin/env bash
# One Jetson batch: native device/build, correctness, monitored ABBA, analysis, profiles.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$project_dir/tools/cuda_benchmark_common.sh"
cd -- "$project_dir"
engine=$project_dir/models/visdrone-yolo26x-fp32.engine
profiles=true
engine_set=false
for argument in "$@"; do
    case "$argument" in
        --skip-profile) profiles=false ;;
        -h|--help)
            echo 'Usage: bash tools/run_cuda_benchmark.sh [ENGINE] [--skip-profile]'
            echo 'Default: native build + correctness + 4 x 400 monitored requests + analysis + short Nsight profiles.'
            exit 0 ;;
        --*) echo "Unknown option: $argument" >&2; exit 2 ;;
        *)
            if [[ "$engine_set" == true ]]; then
                echo 'Only one engine path is accepted.' >&2
                exit 2
            fi
            engine=$argument
            engine_set=true ;;
    esac
done
cuda_require_commands cmake python3 nvpmodel tegrastats sudo sha256sum date cmp
if [[ "$profiles" == true ]]; then cuda_require_commands nsys; fi
[[ -r "$engine" ]] || { echo "Unreadable engine: $engine" >&2; exit 1; }
bundle="$project_dir/outputs/image_inputs"
[[ -r "$bundle/manifest.json" ]] || { echo 'Missing outputs/image_inputs/manifest.json; prepare and sync reference assets first.' >&2; exit 1; }
images=()
for name in scene wide_odd tall_odd blank; do
    for extension in png input.bin; do
        [[ -r "$bundle/$name.$extension" ]] || { echo "Missing reference asset: $name.$extension" >&2; exit 1; }
    done
    images+=("$bundle/$name.png")
done
mkdir -p -- "$project_dir/outputs"
result_dir=$(mktemp -d "$project_dir/outputs/cuda_benchmark_$(date +%Y%m%d_%H%M%S).XXXXXX")
echo "Saving CUDA benchmark to: $result_dir"
monitor_job=
monitor_pid_file=
stop_monitor() {
    if [[ -n "$monitor_job" ]]; then
        local target_pid=$monitor_job saved_pid
        if [[ -s "$monitor_pid_file" ]]; then
            IFS= read -r saved_pid < "$monitor_pid_file" || true
            if [[ "$saved_pid" =~ ^[0-9]+$ ]]; then target_pid=$saved_pid; fi
        fi
        # Never use tegrastats --stop or killall: stop only this batch's monitor.
        sudo -n /bin/kill -TERM "$target_pid" 2>/dev/null || true
        wait "$monitor_job" 2>/dev/null || true
        monitor_job=
        monitor_pid_file=
    fi
}
trap stop_monitor EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'printf "CUDA benchmark failed at line %s; partial results retained: %s\n" "$LINENO" "$result_dir" >&2' ERR
if [[ "$profiles" == true ]]; then
    # Check report availability before the long unprofiled workload.
    cuda_profile_preflight "$result_dir/profile_preflight"
fi
date +%z > "$result_dir/telemetry_timezone.txt"
{
    date -Is
    uname -a
    id
    if [[ -r /etc/nv_tegra_release ]]; then cat /etc/nv_tegra_release; fi
    cmake --version
    echo 'warmup=50 repeat=100 images=4 requests_per_round=400 order=cpu,cuda,cuda,cpu'
    echo 'cache_policy=warm_file_cache_decode_each_request tegrastats_interval_ms=100'
    echo 'Administrator access is used only for tegrastats; inference runs as the current user.'
    echo 'The batch does not change power modes or clock settings.'
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-<unset>}"
    printf 'CUDA_MODULE_LOADING=%s\n' "${CUDA_MODULE_LOADING-<unset>}"
} > "$result_dir/environment.txt"
if command -v dpkg-query >/dev/null; then
    dpkg-query -W '-f=${binary:Package}\t${Version}\n' 'libnvinfer*' 'libopencv*' \
        'nvidia-jetpack' 'cuda-cudart-*' > "$result_dir/package_versions.txt" \
        2> "$result_dir/package_versions_errors.txt" || true
else
    echo 'dpkg-query unavailable; package versions not queried.' > "$result_dir/package_versions.txt"
fi

# Device probing needs cudart but does not enable CUDA language or use stale nvcc caches.
probe_build="$project_dir/build-jetson-device-info"
command=(cmake -S "$project_dir" -B "$probe_build" -DCMAKE_BUILD_TYPE=Release
         -DJETSON_VISDRONE_REQUIRE_TRT=OFF -DJETSON_VISDRONE_REQUIRE_DETECT=OFF -DJETSON_VISDRONE_CUDA_PREPROCESS=OFF)
cuda_write_command "$result_dir/probe_configure_command.txt" "${command[@]}"
"${command[@]}" 2>&1 | tee "$result_dir/probe_configure.txt"
cmake --build "$probe_build" --target cuda_device_info -j2 2>&1 | tee "$result_dir/probe_build.txt"
"$probe_build/cuda_device_info" > "$result_dir/device.json" 2> "$result_dir/device_errors.txt"
architecture=$(python3 - "$result_dir/device.json" <<'PY'
import json
import sys
device = json.load(open(sys.argv[1]))
major, minor = device['compute_major'], device['compute_minor']
if type(major) is not int or type(minor) is not int or major < 1 or not 0 <= minor <= 9:
    raise SystemExit('Invalid runtime CUDA compute capability.')
architecture = str(major) + str(minor)
if device['cuda_architecture'] != architecture or device['device_index'] != 0:
    raise SystemExit('Runtime architecture/device record is inconsistent.')
print(architecture)
PY
)
echo "Building CUDA preprocessing for runtime device architecture: $architecture"
build_dir="$project_dir/build-jetson"
command=(cmake -S "$project_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release
         -DJETSON_VISDRONE_REQUIRE_TRT=ON -DJETSON_VISDRONE_REQUIRE_DETECT=ON -DJETSON_VISDRONE_CUDA_PREPROCESS=ON
         "-DCMAKE_CUDA_ARCHITECTURES=$architecture")
cuda_write_command "$result_dir/configure_command.txt" "${command[@]}"
"${command[@]}" 2>&1 | tee "$result_dir/configure.txt"
cmake --build "$build_dir" --target detect_images cuda_device_info -j2 2>&1 | tee "$result_dir/build.txt"
runner="$build_dir/detect_images"
[[ "$("$runner" --capabilities)" == 'preprocess=cpu,cuda' ]] || {
    echo 'Built runner does not report CPU/CUDA support.' >&2; exit 1;
}
cp -- "$build_dir/CMakeCache.txt" "$result_dir/CMakeCache.txt"
grep -E '^(CMAKE_BUILD_TYPE|CMAKE_(CXX|CUDA)_COMPILER|CMAKE_(CXX|CUDA)_FLAGS[^:]*|CMAKE_CUDA_ARCHITECTURES|JETSON_VISDRONE_CUDA_PREPROCESS|OpenCV_DIR|TENSORRT_[^:]*|CUDAToolkit_[^:]*):' \
    "$build_dir/CMakeCache.txt" > "$result_dir/build_configuration.txt"
nvcc_bin=$(python3 - "$build_dir/CMakeCache.txt" <<'PY'
from pathlib import Path
import sys
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.startswith('CMAKE_CUDA_COMPILER:'):
        print(line.split('=', 1)[1])
        break
else:
    raise SystemExit('Native CUDA compiler path missing from build cache.')
PY
)
"$nvcc_bin" --version > "$result_dir/nvcc_version.txt" 2>&1
shopt -s nullglob
sources=(CMakeLists.txt src/*.cpp src/*.hpp src/*.cu include/jetson_visdrone/*.hpp runtime/*.cpp runtime/*.hpp runtime/*.cu tools/*.sh tools/*.py)
sha256sum "${sources[@]}" > "$result_dir/source.sha256"
assets=("$engine" "$runner" "$probe_build/cuda_device_info" "$build_dir/CMakeCache.txt"
        "$bundle/manifest.json" "$bundle/"*.png "$bundle/"*.input.bin)
sha256sum "${assets[@]}" > "$result_dir/assets.sha256"
python3 - "$result_dir" "$architecture" "$profiles" <<'PY'
from datetime import datetime
import json
from pathlib import Path
import sys
directory = Path(sys.argv[1])
order = ['cpu', 'cuda', 'cuda', 'cpu']
plan = dict(version=1, warmup=50, repeat=100, image_count=4, requests_per_round=400,
            order=order, round_order=order, cache_policy='warm_file_cache_decode_each_request',
            cuda_architecture=sys.argv[2], tegrastats_interval_ms=100,
            timezone_offset=datetime.now().astimezone().strftime('%z'),
            profiles_requested=sys.argv[3] == 'true',
            rounds=[dict(id=f'{index:02}_{backend}', path=f'{index:02}_{backend}', backend=backend)
                    for index, backend in enumerate(order, 1)])
(directory / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
PY

# Reuse the unchanged numeric gate before any formal timing. Move its fresh
# directory into this batch, preserving the original location as provenance.
bash "$project_dir/tools/validate_cuda_preprocess.sh" "$engine" 2>&1 | tee "$result_dir/correctness_run.txt"
python3 - "$project_dir" "$result_dir" "$bundle/manifest.json" <<'PY'
import hashlib
import json
from pathlib import Path
import shutil
import sys
project, result, manifest = map(Path, sys.argv[1:])
prefix = 'Saving CUDA preprocessing validation to: '
paths = [line[len(prefix):] for line in (result / 'correctness_run.txt').read_text().splitlines()
         if line.startswith(prefix)]
if len(paths) != 1:
    raise SystemExit('Cannot identify the completed correctness directory.')
source = Path(paths[0]).resolve()
if source.parent != project / 'outputs' or not source.name.startswith('cuda_preprocess_'):
    raise SystemExit('Unexpected correctness output location.')
if not (source / 'COMPLETE.txt').read_text().startswith('PASS:'):
    raise SystemExit('Correctness gate did not complete.')
shutil.move(str(source), str(result / 'correctness'))
record = dict(passed=True, directory='correctness', original_directory=str(source),
              cpu_session='correctness/cpu/session', cuda_session='correctness/cuda/session',
              reference_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
(result / 'correctness.json').write_text(json.dumps(record, indent=2) + '\n')
PY

echo 'Administrator access is needed to record tegrastats GPU/EMC/CPU frequencies, temperature and power.'
sudo -v
tegrastats_bin=$(command -v tegrastats)
index=0
for backend in cpu cuda cuda cpu; do
    index=$((index + 1))
    printf -v round_name '%02d_%s' "$index" "$backend"
    case_dir="$result_dir/$round_name"
    mkdir -- "$case_dir"
    date +%z > "$case_dir/telemetry_timezone.txt"
    nvpmodel -q 2>&1 | tee "$case_dir/power_before.txt"
    monitor_pid_file="$case_dir/tegrastats.pid"
    sudo -n /bin/sh -c 'umask 022; printf "%s\n" "$$" > "$1"; shift; exec "$@"' \
        monitor "$monitor_pid_file" "$tegrastats_bin" --interval 100 --logfile "$case_dir/tegrastats.txt" \
        > "$case_dir/tegrastats_errors.txt" 2>&1 &
    monitor_job=$!
    sleep 0.5
    if ! sudo -n /bin/kill -0 "$monitor_job" 2>/dev/null; then
        echo "tegrastats exited before inference; inspect $case_dir." >&2
        exit 1
    fi
    for pattern in 'GR3D_FREQ[[:space:]]+([0-9]+%[[:space:]]*)?@[0-9\[]' \
                   'EMC_FREQ[[:space:]]+([0-9]+%[[:space:]]*)?@[0-9\[]' \
                   'CPU[[:space:]]+\[.*@[0-9]+' 'cpu@[0-9]+([.][0-9]+)?C' \
                   'gpu@[0-9]+([.][0-9]+)?C' 'VDD_IN[[:space:]]+[0-9]+([.][0-9]+)?(mW|W)'; do
        if ! grep -Eq "$pattern" "$case_dir/tegrastats.txt"; then
            echo "Required frequency/temperature/power field missing; inspect $case_dir/tegrastats.txt." >&2
            exit 1
        fi
    done
    command=("$runner" "$engine" "$case_dir/session" "${images[@]}"
             --preprocess "$backend" --warmup 50 --repeat 100 --benchmark)
    cuda_write_command "$case_dir/command.txt" "${command[@]}"
    date -Is > "$case_dir/start.txt"
    "${command[@]}" 2>&1 | tee "$case_dir/run.txt"
    date -Is > "$case_dir/end.txt"
    nvpmodel -q 2>&1 | tee "$case_dir/power_after.txt"
    stop_monitor
done
sha256sum "${assets[@]}" > "$result_dir/assets_after.sha256"
cmp "$result_dir/assets.sha256" "$result_dir/assets_after.sha256"
sha256sum --check "$result_dir/assets.sha256" > "$result_dir/assets_recheck.txt" 2>&1
sha256sum --check "$result_dir/source.sha256" > "$result_dir/source_recheck.txt" 2>&1
python3 "$project_dir/tools/analyze_cuda_benchmark.py" "$result_dir" 2>&1 | tee "$result_dir/analysis_run.txt"
printf 'PASS: native architecture build, CPU/CUDA correctness, four monitored unprofiled rounds and analysis completed.\n' \
    | tee "$result_dir/PERFORMANCE_COMPLETE.txt"
if [[ "$profiles" == true ]]; then
    bash "$project_dir/tools/profile_cuda_preprocess.sh" "$engine" "$result_dir/profiles"
    sha256sum --check "$result_dir/assets.sha256" > "$result_dir/assets_after_profiles.txt" 2>&1
    printf 'PASS: monitored CPU/CUDA performance experiment and diagnostic profile exports completed.\n' \
        | tee "$result_dir/COMPLETE.txt"
else
    echo 'Unprofiled performance experiment complete. Profiles were explicitly skipped; root COMPLETE.txt is not created.'
fi
echo "Results retained in: $result_dir"
echo 'Pull with: ./tools/sync_jetson.sh pull zhang@192.168.50.2'
