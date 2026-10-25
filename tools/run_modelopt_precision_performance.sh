#!/usr/bin/env bash
# Authentication remains in the user's terminal; all measurement logs are files.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project"
if [[ ${1:-} == --help || $# -lt 3 || $# -gt 4 ]]; then
    echo 'Usage: bash tools/run_modelopt_precision_performance.sh ENGINE_BATCH CANDIDATE NEW_PERFORMANCE_BATCH [COMPARISON_CANDIDATE]'
    echo 'Requires native full-val quality pass; measures paired pure inference and separate candidate Profile only.'
    exit 0
fi
engine_batch=$1
candidate=$2
batch=$3
comparison=${4:-}
names=("$engine_batch" "$candidate" "$batch")
if [[ -n "$comparison" ]]; then names+=("$comparison"); fi
for name in "${names[@]}"; do
    [[ "$name" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ && "$name" != . && "$name" != .. ]] || exit 2
done
[[ -t 0 ]] || { echo 'Run in an interactive terminal for the Jetson sudo password.' >&2; exit 2; }
python=${PYTHON:-$project/.venv/bin/python}
quality="$project/outputs/$engine_batch/board_scores/$candidate/comparison.json"
quality_paths=("$quality")
if [[ -n "$comparison" ]]; then quality_paths+=("$project/outputs/$engine_batch/board_scores/$comparison/comparison.json"); fi
"$python" - "${quality_paths[@]}" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path('tools').resolve()))
from modelopt_precision_performance import quality_gate
for path in sys.argv[1:]:
    q=json.load(open(path)); quality_gate(q,q['engine_sha256'])
PY
remote=zhang@192.168.50.2
board=/home/zhang/Jetson-VisDrone
socket=/tmp/jetson-visdrone-modelopt.sock
local_output="$project/outputs/$batch"
remote_output="$board/outputs/$batch"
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
    printf 'Full evidence retained: %s\n' "$local_output"
    exit "$status"
}
trap cleanup EXIT
"${ssh_base[@]}" -n "$remote" "set -eu
test ! -e '$remote_output'
mkdir -p '$remote_output/callers' '$remote_output/bundle'
test -f '$board/outputs/$engine_batch/variants/$candidate/engine/ENGINE_COMPLETE.txt'
" > "$local_output/stage_remote.log" 2>&1
staged=1
files=(modelopt_precision_performance.py modelopt_sensitivity_board.py
    fp16_engine_profile.py analyze_cuda_benchmark.py analyze_fp16_project.py
    compare_cuda_preprocess.py compare_multi_image.py compare_image_detection.py
    trt_quality.py visdrone_contract.py)
sources=()
for file in "${files[@]}"; do sources+=("tools/$file"); done
rsync -a -e "$transport" "${sources[@]}" "$remote:$remote_output/callers/" > "$local_output/stage_callers.log" 2>&1
rsync -a -e "$transport" "$quality" "$remote:$remote_output/native_quality.json" > "$local_output/stage_quality.log" 2>&1
comparison_flags=''
if [[ -n "$comparison" ]]; then
    rsync -a -e "$transport" "${quality_paths[1]}" "$remote:$remote_output/comparison_quality.json" > "$local_output/stage_comparison_quality.log" 2>&1
    comparison_flags="--comparison-record '$board/outputs/$engine_batch/variants/$comparison/engine/engine.json' --comparison-quality '$remote_output/comparison_quality.json'"
fi
rsync -a -e "$transport" outputs/image_inputs/manifest.json outputs/image_inputs/scene.input.bin "$remote:$remote_output/bundle/" > "$local_output/stage_bundle.log" 2>&1
echo 'Native quality-passing candidate ready. Enter Jetson sudo password only in this terminal.'
echo 'Paired pure inference + separate Profile; full output is logged and automatically retrieved.'
"${ssh_base[@]}" -tt "$remote" "set -eu
cd '$board'
sudo -v
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 '$remote_output/callers/modelopt_precision_performance.py' collect \
  --project '$board' --quality '$remote_output/native_quality.json' \
  --fp16-record '$board/outputs/trt_fp16_20261019/engine/engine.json' \
  --candidate-record '$board/outputs/$engine_batch/variants/$candidate/engine/engine.json' \
  --bundle '$remote_output/bundle' --output '$remote_output/measurement' $comparison_flags > '$remote_output/board_session.log' 2>&1
"
mkdir -p "$local_output/pulled"
rsync -a -e "$transport" "$remote:$remote_output/" "$local_output/pulled/" > "$local_output/retrieve.log" 2>&1
pulled=1
"$python" tools/modelopt_precision_performance.py audit --result "$local_output/pulled/measurement" --output "$local_output/host_review" > "$local_output/host_audit.log" 2>&1
cat "$local_output/host_review/PURE_BUDGET_MEASUREMENT_COMPLETE.txt"
