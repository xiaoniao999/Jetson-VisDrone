#!/usr/bin/env bash
# Test a wheel from outputs in isolated child processes; never pip-install it.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo 'Usage: bash tools/run_opencv_candidate.sh [BATCH]'
    echo 'Default: opencv_candidate_20261019_v1; staged pixel check and GPU four-image smoke only.'
    echo 'The installed Jetson Python environment is not changed.'
    echo 'Set JETSON_HOST to a board SSH destination. Optional: JETSON_PROJECT_DIR and JETSON_PYTHON.'
    exit 0
fi
[[ $# -le 1 ]] || exit 2
batch=${1:-opencv_candidate_20261019_v1}
[[ "$batch" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ && "$batch" != . && "$batch" != .. ]] || exit 2
[[ -t 0 ]] || { echo 'Run the candidate trial in an interactive terminal for SSH password input.' >&2; exit 2; }
remote=${JETSON_HOST:?Set JETSON_HOST to the board SSH destination.}
board=${JETSON_PROJECT_DIR:-Jetson-VisDrone}
board_python=${JETSON_PYTHON:-}
[[ "$remote" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*(@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$ ]] || exit 2
[[ ( "$board" == /* || "$board" == Jetson-VisDrone ) && ! "$board" =~ [^A-Za-z0-9_./-] ]] || exit 2
[[ -z "$board_python" || ( "$board_python" == /* && ! "$board_python" =~ [^A-Za-z0-9_./-] ) ]] || exit 2
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project"
[[ ! -e "outputs/$batch" ]] || { echo 'Local batch exists; preserve evidence and choose a new batch.' >&2; exit 2; }
wheel_name=opencv_python-4.11.0.86-cp37-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
wheel="outputs/python_resize_root_cause_20261019/$wheel_name"
"$project/.venv/bin/python" - "$wheel" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0,'tools')
from validate_opencv_candidate import wheel_check
from trt_quality import read_json
wheel_check(Path(sys.argv[1]),read_json(Path('tools/opencv_resize_candidate.json')))
print('PASS: candidate wheel matches official PyPI SHA256')
PY
echo '[1/3] Sync verified wheel and candidate validation callers'
rsync -av tools/validate_opencv_candidate.py tools/opencv_resize_candidate.json \
    tools/benchmark_python.py tools/compare_image_detection.py "$remote:$board/tools/"
rsync -av "$wheel" "$remote:$board/outputs/pipeline_assets/$wheel_name"
echo '[2/3] Test candidate pixels and four GPU images without pip installation'
candidate_status=0
ssh -t "$remote" "set -eu
cd '$board'
board_python='$board_python'
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
\"\${board_python:-\$HOME/.venvs/jetson-visdrone-gpu/bin/python}\" tools/validate_opencv_candidate.py stage \
    --wheel 'outputs/pipeline_assets/$wheel_name' --bundle outputs/image_inputs \
    --weights outputs/pipeline_assets/best.pt --upstream-source outputs/pipeline_assets/inference.py \
    --output 'outputs/$batch'
" || candidate_status=$?
echo '[3/3] Pull candidate acceptance evidence'
mkdir -p "outputs/$batch"
rsync -av --exclude='/candidate_package/' "$remote:$board/outputs/$batch/" "outputs/$batch/"
if [[ -f "outputs/$batch/CANDIDATE_VALIDATED.txt" ]]; then
    cat "outputs/$batch/CANDIDATE_VALIDATED.txt"
else
    cat "outputs/$batch/candidate.json"
fi
echo "Local evidence: $project/outputs/$batch"
exit "$candidate_status"
