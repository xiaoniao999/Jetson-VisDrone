#!/usr/bin/env bash
# Host launcher: private caller snapshot, existing FP16 only, monitored benchmark then portable audit.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project"
mode=run
if [[ ${1:-} == --plan || ${1:-} == --check ]]; then mode=${1#--}; shift; fi
if [[ ${1:-} == --help || $# -gt 2 ]]; then
    echo 'Usage: bash tools/run_fp16_engine_profile.sh [--plan|--check] [USER@HOST] [NEW_BATCH]'
    echo 'Default runs three existing-FP16 pure-inference rounds and one separate layer profile.'
    echo 'Environment: JETSON_HOST, JETSON_PROJECT_DIR, FP16_BATCH, JETSON_SSH_CONFIG, PYTHON'
    exit 0
fi
remote=${1:-${JETSON_HOST:-}}
batch=${2:-fp16_profile_$(date +%Y%m%d_%H%M%S)}
board=${JETSON_PROJECT_DIR:-Jetson-VisDrone}
engine_batch=${FP16_BATCH:-trt_fp16_20261019}
host_python=${PYTHON:-$project/.venv/bin/python}
ssh_config=${JETSON_SSH_CONFIG:-/dev/null}
if [[ -z ${JETSON_SSH_CONFIG:-} && -r $HOME/.ssh/config ]]; then ssh_config=$HOME/.ssh/config; fi
[[ ( "$mode" == plan && -z "$remote" ) || "$remote" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*(@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$ ]] || { echo "Specify a valid USER@HOST or set JETSON_HOST." >&2; exit 2; }
for name in "$batch" "$engine_batch"; do
    [[ "$name" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ && "$name" != . && "$name" != .. ]] || exit 2
done
[[ ( "$board" == /* || "$board" == Jetson-VisDrone ) && ! "$board" =~ [^A-Za-z0-9_./-] ]] || exit 2
[[ "$ssh_config" == /* && ! "$ssh_config" =~ [^A-Za-z0-9_./-] ]] || exit 2
# Include the analyzer's recursive startup imports in the private snapshot.
files=(fp16_engine_profile.py analyze_cuda_benchmark.py analyze_fp16_project.py
    compare_cuda_preprocess.py compare_multi_image.py compare_image_detection.py
    trt_quality.py visdrone_contract.py run_fp16_engine_profile.sh)
if [[ "$mode" == plan ]]; then
    "$host_python" tools/fp16_engine_profile.py plan
    printf 'Remote: %s\nExisting Engine batch: %s\nNew result batch: %s\n' "${remote:-<choose host>}" "$engine_batch" "$batch"
    exit 0
fi
[[ -t 0 ]] || { echo 'Run in an interactive host terminal; SSH and remote telemetry sudo may ask for a password.' >&2; exit 2; }
for file in "${files[@]}"; do test -r "tools/$file"; done
test -r outputs/image_inputs/scene.input.bin
test -r outputs/image_inputs/manifest.json
test -r "outputs/$engine_batch/performance_gate/quality_gate.json"
test ! -e "outputs/$batch" || { echo "Local batch exists; choose a new name: outputs/$batch" >&2; exit 1; }
control=$(mktemp -d /tmp/visdrone-fp16-profile-ssh.XXXXXX)
socket="$control/control"
ssh_base=(ssh -F "$ssh_config" -S "$socket" -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
transport="ssh -F $ssh_config -S $socket -o IdentitiesOnly=yes -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3"
remote_batch="$board/outputs/$batch"
staged=0
pulled=0
cleanup() {
    status=$?
    if [[ "$staged" == 1 && "$pulled" == 0 ]]; then
        mkdir -p "outputs/$batch"
        rsync -av --no-owner --no-group -e "$transport" "$remote:$remote_batch/" "outputs/$batch/" || true
        echo "Partial evidence retained: outputs/$batch" >&2
    fi
    ssh -F "$ssh_config" -n -S "$socket" -o BatchMode=yes -O exit "$remote" >/dev/null 2>&1 || true
    rm -rf -- "$control"
    exit "$status"
}
trap cleanup EXIT
trap 'printf "FAIL at line %s (exit %s); existing Engine/results retained.\n" "$LINENO" "$?" >&2' ERR
echo '[host 1/4] Connect and stage a new private caller snapshot; no shared core source or Engine replacement'
ssh -F "$ssh_config" -n -M -S "$socket" -o ControlPersist=600 -o ConnectTimeout=10 \
    -o IdentitiesOnly=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -f -N "$remote"
"${ssh_base[@]}" -n "$remote" "set -eu
test -x '$board/build-jetson/cuda_device_info'
test -f '$board/outputs/$engine_batch/engine/model.engine'
test ! -e '$remote_batch'
mkdir -p '$remote_batch/callers' '$remote_batch/bundle'
"
staged=1
sources=()
for file in "${files[@]}"; do sources+=("tools/$file"); done
rsync -av --no-owner --no-group -e "$transport" "${sources[@]}" "$remote:$remote_batch/callers/"
rsync -av --no-owner --no-group -e "$transport" outputs/image_inputs/scene.input.bin outputs/image_inputs/manifest.json \
    "$remote:$remote_batch/bundle/"
rsync -av --no-owner --no-group -e "$transport" "outputs/$engine_batch/performance_gate/quality_gate.json" \
    "$remote:$remote_batch/quality_gate.json"
echo "[host 2/4] Board $mode; live progress is printed, detailed trtexec logs are retained per round"
mkdir -p "outputs/$batch"
host_time=$(date +%s)
option=
if [[ "$mode" == run ]]; then option="--output 'outputs/$batch/measurement'"; fi
"${ssh_base[@]}" -t "$remote" "set -eu
cd '$board'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
export PYTHONDONTWRITEBYTECODE=1
/usr/bin/python3 'outputs/$batch/callers/fp16_engine_profile.py' '$mode' \
  --project . --engine-record 'outputs/$engine_batch/engine/engine.json' \
  --quality-gate 'outputs/$batch/quality_gate.json' --bundle 'outputs/$batch/bundle' \
  --device-probe 'build-jetson/cuda_device_info' --trtexec /usr/bin/trtexec \
  --host-unix-time '$host_time' $option
" | tee "outputs/$batch/board_session.log"
echo '[host 3/4] Pull complete evidence (no Engine binary or dataset transfer)'
mkdir -p "outputs/$batch"
rsync -av --no-owner --no-group -e "$transport" "$remote:$remote_batch/" "outputs/$batch/"
pulled=1
if [[ "$mode" == run ]]; then
    echo '[host 4/4] Independently audit timings, window resources and layer rankings on host'
    "$host_python" tools/fp16_engine_profile.py audit "outputs/$batch/measurement"
    cat "outputs/$batch/measurement/PROFILE_COMPLETE.txt"
    printf 'Report: %s/outputs/%s/measurement/report.md\n' "$project" "$batch"
else
    echo '[host 4/4] PASS: existing FP16 preflight completed; no inference benchmark started.'
fi
