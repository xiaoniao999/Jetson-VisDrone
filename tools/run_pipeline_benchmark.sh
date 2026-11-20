#!/usr/bin/env bash
# User-invoked host launcher. Default checks prerequisites; --run starts workloads.
set -euo pipefail
mode=check
with_fp16=0
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --check) mode=check ;;
        --run) mode=run ;;
        --with-fp16) with_fp16=1 ;;
        --help)
            echo 'Usage: bash tools/run_pipeline_benchmark.sh [--check|--run] [--with-fp16] [USER@HOST] [BATCH]'
            echo 'Default mode: --check. Pass USER@HOST or set JETSON_HOST.'
            echo 'Environment: JETSON_PYTHON, JETSON_PROJECT_DIR, VISDRONE_ASSETS, PIPELINE_FP16_BATCH, PYTHON'
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
[[ $# -le 2 ]] || exit 2
if [[ "$mode" == run && ! -t 0 ]]; then
    echo 'Use --run in an interactive terminal: remote sudo needs keyboard input for telemetry.' >&2
    exit 2
fi
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project"
remote=${1:-${JETSON_HOST:?Pass USER@HOST or set JETSON_HOST.}}
batch=${2:-pipeline_20261019_abc}
board=${JETSON_PROJECT_DIR:-Jetson-VisDrone}
board_python=${JETSON_PYTHON:-/usr/bin/python3}
host_python=${PYTHON:-$project/.venv/bin/python}
assets=${VISDRONE_ASSETS:-$project/../visdrone-assets}
fp16_batch=${PIPELINE_FP16_BATCH:-trt_fp16_20261019}
[[ "$remote" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*(@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$ ]] || exit 2
for name in "$batch" "$fp16_batch"; do
    [[ "$name" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ && "$name" != . && "$name" != .. ]] || exit 2
done
[[ ( "$board" == /* || "$board" == Jetson-VisDrone ) && ! "$board" =~ [^A-Za-z0-9_./-] ]] || exit 2
[[ "$board_python" == /* && ! "$board_python" =~ [^A-Za-z0-9_./-] ]] || exit 2
trap 'printf "FAIL at line %s (exit %s); outputs retained.\n" "$LINENO" "$?" >&2' ERR
echo '[1/5] Check local source assets and prepare the sixteen-image workload'
upstream="$assets/code/VisDrone-dataset-python-toolkit/scripts/inference.py"
weights="$assets/models/yolo26x-visdrone/best.pt"
[[ -r "$upstream" && -r "$weights" ]] || { echo 'Missing original Python source/checkpoint' >&2; exit 1; }
if [[ ! -d outputs/pipeline_assets/workload ]]; then
    "$host_python" tools/pipeline_benchmark.py prepare \
        --job outputs/trt_quality_20261019_v2/jobs/val/job.json \
        --assets "$assets" --output outputs/pipeline_assets/workload
fi
if [[ "$with_fp16" == 1 ]]; then
    [[ -r "outputs/$fp16_batch/performance_gate/quality_gate.json" ]] || {
        echo 'Complete FP16 full-quality comparison before adding stage D.' >&2; exit 1;
    }
fi
control=$(mktemp -d /tmp/visdrone-pipeline-ssh.XXXXXX)
socket="$control/control"
cleanup() {
    ssh -n -S "$socket" -o BatchMode=yes -O exit "$remote" >/dev/null 2>&1 || true
    rm -rf -- "$control"
}
trap cleanup EXIT
ssh -n -M -S "$socket" -o ControlPersist=600 -o ConnectTimeout=10 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -f -N "$remote"
ssh_cmd=(ssh -n -S "$socket" -o BatchMode=yes)
transport="ssh -S $socket -o BatchMode=yes"
echo '[2/5] Sync benchmark callers, then check GPU Python dependencies and the board clock'
rsync -av --no-owner --no-group -e "$transport" \
    --exclude='/.git/' --exclude='/.local/' --exclude='/.venv/' --exclude='/.vscode/' \
    --exclude='/build*/' --exclude='/outputs/' --exclude='/runs/' --exclude='/models/' \
    --exclude='__pycache__/' --exclude='*.engine' --exclude='*.pt' "$project/" "$remote:$board/"
host_time=$(date +%s)
"${ssh_cmd[@]}" "$remote" "set -eu
cd '$board'
test -x build-jetson/detect_images
test -f outputs/trt_quality_20261019_v2/engine/engine.json
test ! -e 'outputs/$batch' || test '$mode' = check
mkdir -p outputs/pipeline_assets/ultralytics_config models
'$board_python' -c 'import time; assert abs(time.time()-$host_time) <= 600, \"Jetson clock differs from host; synchronize before benchmarking\"'
YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=\"\$PWD/outputs/pipeline_assets/ultralytics_config\" \
    '$board_python' tools/benchmark_python.py check
"
echo '[3/5] Sync checkpoint, upstream source and fixed inputs (incremental; first transfer can be large)'
rsync -av --no-owner --no-group -e "$transport" "$weights" "$remote:$board/outputs/pipeline_assets/best.pt"
rsync -av --no-owner --no-group -e "$transport" "$upstream" "$remote:$board/outputs/pipeline_assets/inference.py"
rsync -av --no-owner --no-group -e "$transport" models/visdrone-yolo26x.json "$remote:$board/models/visdrone-yolo26x.json"
rsync -av --no-owner --no-group -e "$transport" outputs/image_inputs/ "$remote:$board/outputs/image_inputs/"
rsync -av --no-owner --no-group -e "$transport" outputs/pipeline_assets/workload/ "$remote:$board/outputs/pipeline_assets/workload/"
extra=
if [[ "$with_fp16" == 1 ]]; then
    rsync -av --no-owner --no-group -e "$transport" "outputs/$fp16_batch/performance_gate/quality_gate.json" \
        "$remote:$board/outputs/pipeline_assets/fp16_quality_gate.json"
    extra="--fp16-engine outputs/$fp16_batch/engine/engine.json --quality-gate outputs/pipeline_assets/fp16_quality_gate.json"
fi
echo "[4/5] Jetson $mode: A Python, B C++ CPU preprocessing, C CUDA preprocessing"
output_flag=
if [[ "$mode" == run ]]; then output_flag="--output outputs/$batch"; fi
host_time=$(date +%s)
run_ssh=("${ssh_cmd[@]}")
if [[ "$mode" == run ]]; then run_ssh=(ssh -t -S "$socket" -o BatchMode=yes); fi
"${run_ssh[@]}" "$remote" "set -eu
cd '$board'
export YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR=\"\$PWD/outputs/pipeline_assets/ultralytics_config\"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
'$board_python' tools/pipeline_benchmark.py '$mode' \
    --python '$board_python' --fp32-engine outputs/trt_quality_20261019_v2/engine/engine.json \
    --weights outputs/pipeline_assets/best.pt --upstream-source outputs/pipeline_assets/inference.py \
    --workload outputs/pipeline_assets/workload --host-unix-time '$host_time' $extra $output_flag
"
if [[ "$mode" == check ]]; then
    echo '[5/5] PASS: dependencies, clock, model, engine, implementation and workload checked; no inference benchmark started.'
else
    echo '[5/5] Pull and independently audit the measured outputs'
    mkdir -p "outputs/$batch"
    rsync -av --no-owner --no-group -e "$transport" "$remote:$board/outputs/$batch/" "outputs/$batch/"
    "$host_python" tools/pipeline_benchmark.py audit "outputs/$batch"
fi
