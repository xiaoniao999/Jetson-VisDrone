#!/usr/bin/env bash
# Interactive host entry: sudo authentication stays on the user's terminal.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project"
if [[ ${1:-} == --help || $# -lt 2 || $# -gt 3 ]]; then
    echo 'Usage: bash tools/run_modelopt_int8_performance.sh ENGINE_BATCH NEW_PERFORMANCE_BATCH [--diagnostic-quality-failed]'
    echo 'Requires outputs/ENGINE_BATCH/quality_comparison.json and the shared SSH connection.'
    exit 0
fi
engine_batch=$1
batch=$2
diagnostic_flag=${3:-}
[[ -z "$diagnostic_flag" || "$diagnostic_flag" == --diagnostic-quality-failed ]] || exit 2
for name in "$engine_batch" "$batch"; do
    [[ "$name" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ && "$name" != . && "$name" != .. ]] || exit 2
done
remote=zhang@192.168.50.2
board=/home/zhang/Jetson-VisDrone
socket=/tmp/jetson-visdrone-modelopt.sock
python=${PYTHON:-$project/.venv/bin/python}
local_output="$project/outputs/$batch"
remote_output="$board/outputs/$batch"
[[ -t 0 ]] || { echo 'Run in your interactive terminal for the sudo password.' >&2; exit 2; }
test -f "outputs/$engine_batch/quality_comparison.json"
"$python" - "outputs/$engine_batch/quality_comparison.json" "$diagnostic_flag" <<'PY'
import json, sys
quality = json.load(open(sys.argv[1]))
if quality['status'] != 'pass' and not (quality['status'] == 'review_required'
                                      and sys.argv[2] == '--diagnostic-quality-failed'):
    raise SystemExit('Quality is not accepted; explicitly labelled diagnostic measurement is required.')
PY
test ! -e "$local_output"
mkdir "$local_output"
ssh_base=(ssh -F /dev/null -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
transport="ssh -F /dev/null -S $socket -o BatchMode=yes"
staged=0
pulled=0
cleanup() {
    status=$?
    if [[ "$staged" == 1 && "$pulled" == 0 ]]; then
        mkdir -p "$local_output/pulled"
        rsync -a -e "$transport" "$remote:$remote_output/" "$local_output/pulled/" >> "$local_output/retrieve.log" 2>&1 || true
    fi
    printf 'Full logs and evidence retained: %s\n' "$local_output"
    exit "$status"
}
trap cleanup EXIT
"${ssh_base[@]}" -n "$remote" "set -eu
test ! -e '$remote_output'
mkdir -p '$remote_output/callers' '$remote_output/bundle' '$remote_output/workload'
test -f '$board/outputs/$engine_batch/engine/engine.json'
" > "$local_output/stage_remote.log" 2>&1
staged=1
files=(modelopt_int8_performance.py modelopt_int8_quality.py modelopt_int8_board.py
    fp16_engine_profile.py analyze_cuda_benchmark.py analyze_fp16_project.py
    compare_cuda_preprocess.py compare_multi_image.py compare_image_detection.py
    trt_quality.py visdrone_contract.py)
sources=()
for file in "${files[@]}"; do sources+=("tools/$file"); done
rsync -a -e "$transport" "${sources[@]}" "$remote:$remote_output/callers/" > "$local_output/stage_callers.log" 2>&1
rsync -a -e "$transport" "outputs/$engine_batch/quality_comparison.json" "$remote:$remote_output/" > "$local_output/stage_quality.log" 2>&1
rsync -a -e "$transport" outputs/image_inputs/manifest.json outputs/image_inputs/scene.input.bin "$remote:$remote_output/bundle/" > "$local_output/stage_bundle.log" 2>&1
rsync -a -e "$transport" outputs/pipeline_assets/workload/ "$remote:$remote_output/workload/" > "$local_output/stage_workload.log" 2>&1
echo 'Native paired run ready. Enter sudo password in this terminal when prompted.'
if [[ -n "$diagnostic_flag" ]]; then
    echo 'DIAGNOSTIC ONLY: this INT8 candidate failed quality; timing cannot establish deployment acceptance.'
fi
echo "All measurement output is written to $remote_output/board_session.log and retrieved automatically."
"${ssh_base[@]}" -tt "$remote" "set -eu
cd '$board'
sudo -v
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 '$remote_output/callers/modelopt_int8_performance.py' collect \
  --project '$board' --quality '$remote_output/quality_comparison.json' \
  --fp16-record '$board/outputs/trt_fp16_20261019/engine/engine.json' \
  --int8-record '$board/outputs/$engine_batch/engine/engine.json' \
  --workload '$remote_output/workload' --bundle '$remote_output/bundle' \
  --output '$remote_output/measurement' $diagnostic_flag > '$remote_output/board_session.log' 2>&1
"
mkdir -p "$local_output/pulled"
rsync -a -e "$transport" "$remote:$remote_output/" "$local_output/pulled/" > "$local_output/retrieve.log" 2>&1
pulled=1
"$python" tools/modelopt_int8_performance.py audit --result "$local_output/pulled/measurement" > "$local_output/host_audit.log" 2>&1
cat "$local_output/pulled/measurement/PAIRED_MEASUREMENT_COMPLETE.txt"
