#!/usr/bin/env bash
# Host-side four-image diagnosis only; no installation or performance runs.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    echo 'Usage: bash tools/run_python_diagnosis.sh [BATCH]'
    echo 'Default: python_diagnosis_20261019_v1 on zhang@192.168.50.2'
    echo 'Two GPU passes, one CPU control, CPU NMS replay; no benchmark or installation.'
    exit 0
fi
[[ $# -le 1 ]] || exit 2
batch=${1:-python_diagnosis_20261019_v1}
[[ "$batch" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ && "$batch" != . && "$batch" != .. ]] || exit 2
[[ -t 0 ]] || { echo 'Run diagnosis in an interactive terminal for SSH password input.' >&2; exit 2; }
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project"
[[ ! -e "outputs/$batch" ]] || { echo 'Local batch already exists; preserve evidence and select a new batch.' >&2; exit 2; }
remote=zhang@192.168.50.2
board=/home/zhang/Jetson-VisDrone
echo '[1/3] Sync correctness diagnostic callers'
rsync -av tools/benchmark_python.py tools/diagnose_python_pipeline.py tools/compare_image_detection.py \
    "$remote:$board/tools/"
echo '[2/3] Collect two GPU passes and one CPU control, then replay CPU NMS'
diagnosis_status=0
ssh -t "$remote" "set -eu
cd '$board'
export YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR='$board/outputs/pipeline_assets/ultralytics_config'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
'/home/zhang/.venvs/jetson-visdrone-gpu/bin/python' tools/diagnose_python_pipeline.py \
    --weights outputs/pipeline_assets/best.pt \
    --upstream-source outputs/pipeline_assets/inference.py \
    --bundle outputs/image_inputs --output 'outputs/$batch'
" || diagnosis_status=$?
echo '[3/3] Pull diagnostic evidence (including partial results if collection failed)'
mkdir -p "outputs/$batch"
rsync -av "$remote:$board/outputs/$batch/" "outputs/$batch/"
if [[ -f "outputs/$batch/diagnosis_summary.md" ]]; then
    cat "outputs/$batch/diagnosis_summary.md"
elif [[ -f "outputs/$batch/diagnosis.json" ]]; then
    cat "outputs/$batch/diagnosis.json"
fi
echo "Local evidence: $project/outputs/$batch"
exit "$diagnosis_status"
