#!/usr/bin/env bash
# Run in the user's terminal solely for the Jetson sudo credential.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project"
if [[ ${1:-} == --help || $# -ne 2 ]]; then
    echo 'Usage: bash tools/run_modelopt_application_performance.sh STUDY_BATCH NEW_PERFORMANCE_BATCH'
    echo 'Requires current native full-val gate; four frozen Engines, pure/application, separate A/B Profiles.'
    exit 0
fi
study=$1
batch=$2
for name in "$study" "$batch"; do
    [[ "$name" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ && "$name" != . && "$name" != .. ]] || exit 2
done
[[ -t 0 ]] || { echo 'Use an interactive terminal for the Jetson sudo password.' >&2; exit 2; }
study_root="$project/outputs/$study"
python=${PYTHON:-$project/.venv/bin/python}
"$python" - "$study_root/performance_quality_gate.json" "$study_root/performance_config.json" <<'PY'
import json,sys
sys.path.insert(0,'tools')
from modelopt_application_performance import validate_gate,LABELS,ORDER
validate_gate(json.load(open(sys.argv[1])))
c=json.load(open(sys.argv[2]));assert c['labels']==LABELS and c['order']==ORDER
PY
board=/home/zhang/Jetson-VisDrone
remote=zhang@192.168.50.2
socket=/tmp/jetson-visdrone-modelopt.sock
local_output="$project/outputs/$batch"
remote_output="$board/outputs/$batch"
ssh_base=(ssh -F /dev/null -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
transport="ssh -F /dev/null -S $socket -o BatchMode=yes"
test ! -e "$local_output"
mkdir "$local_output"
staged=0
pulled=0
cleanup() {
    status=$?
    if [[ "$staged" == 1 && "$pulled" == 0 ]]; then
        mkdir -p "$local_output/pulled"
        rsync -a -e "$transport" "$remote:$remote_output/" "$local_output/pulled/" >> "$local_output/retrieve.log" 2>&1 || true
    fi
    printf 'Full evidence retained: %s\n' "$local_output"
    exit "$status"
}
trap cleanup EXIT
"${ssh_base[@]}" -n "$remote" "set -eu
test ! -e '$remote_output'
test -f '$board/outputs/$study/HISTORICAL_REPLAY_COMPLETE.txt'
test -f '$board/outputs/$study/CURRENT_FULL_EXPORTED.txt'
mkdir -p '$remote_output/callers' '$remote_output/bundle'
" > "$local_output/stage_remote.log" 2>&1
staged=1
files=(modelopt_application_performance.py modelopt_sensitivity_board.py fp16_engine_profile.py
    analyze_cuda_benchmark.py analyze_fp16_project.py compare_cuda_preprocess.py
    compare_multi_image.py compare_image_detection.py trt_quality.py visdrone_contract.py)
sources=()
for file in "${files[@]}"; do sources+=("tools/$file"); done
rsync -a -e "$transport" "${sources[@]}" "$remote:$remote_output/callers/" > "$local_output/stage_callers.log" 2>&1
rsync -a -e "$transport" "$study_root/performance_quality_gate.json" "$study_root/performance_config.json" \
    "$remote:$remote_output/" > "$local_output/stage_gates.log" 2>&1
rsync -a -e "$transport" outputs/image_inputs/manifest.json outputs/image_inputs/scene.input.bin \
    "$remote:$remote_output/bundle/" > "$local_output/stage_bundle.log" 2>&1
echo 'Current native quality gate ready. Enter Jetson sudo password only in this terminal.'
echo 'Four Engines, four rounds per Engine per scope, separate A/B Profiles; full logs will be retrieved.'
"${ssh_base[@]}" -tt "$remote" "set -eu
cd '$board'
sudo -v
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 '$remote_output/callers/modelopt_application_performance.py' collect \
 --project '$board' --config '$remote_output/performance_config.json' \
 --quality-gate '$remote_output/performance_quality_gate.json' \
 --workload '$board/outputs/modelopt_int8_performance_20261023_v1/workload' \
 --bundle '$remote_output/bundle' --output '$remote_output/measurement' > '$remote_output/board_session.log' 2>&1
"
mkdir -p "$local_output/pulled"
rsync -a -e "$transport" "$remote:$remote_output/" "$local_output/pulled/" > "$local_output/retrieve.log" 2>&1
pulled=1
"$python" tools/modelopt_application_performance.py audit --result "$local_output/pulled/measurement" \
    --output "$local_output/host_review" > "$local_output/host_audit.log" 2>&1
cat "$local_output/host_review/DATA_AUDIT_COMPLETE.txt"
