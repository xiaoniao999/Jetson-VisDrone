#!/usr/bin/env bash
# Default: show the reviewed plan. --apply activates only the accepted wheel.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project"
mode=${1:---plan}
[[ $# -le 1 ]] || exit 2
case "$mode" in
    --plan) "$project/.venv/bin/python" tools/validate_opencv_candidate.py activation-plan; exit 0 ;;
    --apply) ;;
    *) echo 'Usage: bash tools/activate_opencv_candidate.sh [--plan|--apply]' >&2; exit 2 ;;
esac
[[ -t 0 ]] || { echo 'Use an interactive terminal for SSH password input.' >&2; exit 2; }
batch=opencv_activation_20261019_v1
[[ ! -e "outputs/$batch" ]] || { echo 'Activation output exists; preserve it and inspect before retrying.' >&2; exit 2; }
[[ -f outputs/opencv_candidate_20261019_v1/CANDIDATE_VALIDATED.txt ]] || {
    echo 'Pull and review the completed candidate trial first.' >&2; exit 2;
}
remote=zhang@192.168.50.2
board=/home/zhang/Jetson-VisDrone
wheel=opencv_python-4.11.0.86-cp37-abi3-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
rsync -av tools/validate_opencv_candidate.py tools/opencv_resize_candidate.json \
    tools/benchmark_python.py tools/compare_image_detection.py "$remote:$board/tools/"
activation_status=0
ssh -t "$remote" "set -eu
cd '$board'
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
'/home/zhang/.venvs/jetson-visdrone-gpu/bin/python' tools/validate_opencv_candidate.py activate --apply \
    --candidate outputs/opencv_candidate_20261019_v1 --wheel 'outputs/pipeline_assets/$wheel' \
    --bundle outputs/image_inputs --weights outputs/pipeline_assets/best.pt \
    --upstream-source outputs/pipeline_assets/inference.py --output 'outputs/$batch'
" || activation_status=$?
mkdir -p "outputs/$batch"
rsync -av "$remote:$board/outputs/$batch/" "outputs/$batch/"
if [[ -f "outputs/$batch/OPENCV_ACTIVATED.txt" ]]; then
    cat "outputs/$batch/OPENCV_ACTIVATED.txt"
elif [[ -f "outputs/$batch/activation.json" ]]; then
    cat "outputs/$batch/activation.json"
fi
echo "Local activation evidence: $project/outputs/$batch"
exit "$activation_status"
