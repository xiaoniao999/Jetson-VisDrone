#!/usr/bin/env bash
# Host entry point. No board work occurs until the user invokes this script.
set -euo pipefail
reuse_engine=0
if [[ ${1:-} == --reuse-engine ]]; then reuse_engine=1; shift; fi
if [[ ${1:-} == --help || $# -gt 2 ]]; then
    echo 'Usage: bash tools/run_trt_fp16_smoke.sh [--reuse-engine] [USER@HOST] [BATCH]'
    echo 'Specify USER@HOST or set JETSON_HOST. Default batch: trt_fp16_20261019'
    echo 'Reuses images from JETSON_QUALITY_IMAGES_BATCH (default: trt_quality_20261019_v2).'
    echo '--reuse-engine requires a completed matching FP16 engine and no existing smoke exports.'
    exit 0
fi
[[ ${1:-} != --* ]] || { echo 'Unknown option' >&2; exit 2; }
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project_dir"
remote=${1:-${JETSON_HOST:?Pass USER@HOST or set JETSON_HOST.}}
batch=${2:-trt_fp16_20261019}
images_batch=${JETSON_QUALITY_IMAGES_BATCH:-trt_quality_20261019_v2}
board=${JETSON_PROJECT_DIR:-Jetson-VisDrone}
host_python=${PYTHON:-$project_dir/.venv/bin/python}
for name in "$batch" "$images_batch"; do
    [[ "$name" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ && "$name" != . && "$name" != .. ]] || exit 2
done
[[ "$remote" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*(@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$ &&
   ( "$board" == /* || "$board" == Jetson-VisDrone ) && ! "$board" =~ [^A-Za-z0-9_./-] ]] || exit 2
trap 'printf "FAIL at line %s (exit %s); existing outputs retained.\n" "$LINENO" "$?" >&2' ERR
echo '[1/5] Check freshly prepared host jobs and sources'
"$host_python" - "$batch" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
from trt_quality import validate_job, verify_sources
for split in ('val', 'test-dev'):
    job = validate_job(Path('outputs') / sys.argv[1] / 'jobs' / split / 'job.json')
    verify_sources(job['source_sha256'])
    print(f'PASS: {split}, {job["image_count"]} images', flush=True)
PY
control_dir=$(mktemp -d /tmp/visdrone-fp16-ssh.XXXXXX)
socket="$control_dir/control"
cleanup() {
    ssh -n -S "$socket" -o BatchMode=yes -O exit "$remote" >/dev/null 2>&1 || true
    rm -rf -- "$control_dir"
}
trap cleanup EXIT
ssh -n -M -S "$socket" -o ControlPersist=600 -o ConnectTimeout=10 \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -f -N "$remote"
ssh_command=(ssh -n -S "$socket" -o BatchMode=yes)
transport="ssh -S $socket -o BatchMode=yes"
echo '[2/5] Check existing board assets, then sync source and new jobs'
"${ssh_command[@]}" "$remote" "set -eu
cd '$board'
test -f models/visdrone-yolo26x.onnx
test -x build-jetson/cuda_device_info
for split in val test-dev; do test -d \"outputs/$images_batch/images/\$split\"; done
if test '$reuse_engine' = 1; then
    test -f 'outputs/$batch/engine/ENGINE_COMPLETE.txt'
    test -f 'outputs/$batch/engine/engine.json'
else
    test ! -e 'outputs/$batch/engine'
fi
test ! -e 'outputs/$batch/exports' || {
    echo 'Existing exports require inspection; this recovery only reuses a completed engine before smoke export.' >&2
    exit 3
}
mkdir -p 'outputs/$batch/jobs'
"
# Match the established sync exclusions. Do not copy models, datasets, local
# environments, build products or historical outputs for this experiment.
rsync -av --no-owner --no-group -e "$transport" \
    --exclude='/.git/' --exclude='/.local/' --exclude='/.venv/' --exclude='/.vscode/' \
    --exclude='/build*/' --exclude='/outputs/' --exclude='/runs/' --exclude='/models/' \
    --exclude='__pycache__/' --exclude='*.engine' --exclude='*.pt' \
    "$project_dir/" "$remote:$board/"
rsync -av --no-owner --no-group -e "$transport" \
    "outputs/$batch/jobs/" "$remote:$board/outputs/$batch/jobs/"
if [[ "$reuse_engine" == 1 ]]; then
    echo '[3/5] Repair CUDA build configuration, validate the existing FP16 engine, export 8 + 8 smoke images'
else
    echo '[3/5] Rebuild the CUDA runner, build mixed FP16, export 8 + 8 smoke images'
fi
"${ssh_command[@]}" "$remote" "set -eu
cd '$board'
architecture=\$(./build-jetson/cuda_device_info | python3 -c 'import json,sys; print(json.load(sys.stdin)[\"cuda_architecture\"])')
case \"\$architecture\" in ''|*[!0-9]*) echo 'Invalid CUDA architecture' >&2; exit 1;; esac
printf 'CUDA architecture cache before configure (device: %s):\\n' \"\$architecture\"
sed -n '/^CMAKE_CUDA_ARCHITECTURES:/p' build-jetson/CMakeCache.txt
cmake -S . -B build-jetson -DCMAKE_BUILD_TYPE=Release \
    -DJETSON_VISDRONE_REQUIRE_TRT=ON -DJETSON_VISDRONE_REQUIRE_DETECT=ON \
    -DJETSON_VISDRONE_CUDA_PREPROCESS=ON -DCMAKE_CUDA_ARCHITECTURES:STRING=\"\$architecture\"
cmake --build build-jetson --target detect_images cuda_device_info -j2
printf 'CUDA architecture cache after configure:\\n'
sed -n '/^CMAKE_CUDA_ARCHITECTURES:/p' build-jetson/CMakeCache.txt
if test '$reuse_engine' = 1; then
    python3 - '$batch' <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
from trt_quality import validate_job, verify_sources, load_engine_record, device_info, require
from visdrone_contract import sha256
batch = Path('outputs') / sys.argv[1]
job = validate_job(batch / 'jobs/val/job.json')
verify_sources(job['source_sha256'])
root, record = load_engine_record(batch / 'engine/engine.json')
require(record['build_profile'] == 'fp16_mixed_fp32_io_no_tf32'
        and record['source_sha256'] == job['source_sha256']
        and record['onnx_sha256'] == job['model_contract']['onnx_sha256'],
        'Existing FP16 engine differs from the prepared job')
require(record['device'] == device_info(Path('build-jetson/cuda_device_info')),
        'Existing engine device/runtime differs')
require(sha256(root / record['engine_file']) == record['engine_sha256'],
        'Existing engine bytes differ from the completed build')
print('PASS: reusing validated FP16 engine ' + record['engine_sha256'], flush=True)
PY
else
    printf 'Building FP16; detailed progress is saved in outputs/$batch/engine/build.log\n'
    python3 tools/trt_quality.py build --precision fp16 \
        --job 'outputs/$batch/jobs/val/job.json' --onnx models/visdrone-yolo26x.onnx \
        --trtexec /usr/bin/trtexec --output 'outputs/$batch/engine'
fi
for split in val test-dev; do
    python3 tools/trt_quality.py run --job \"outputs/$batch/jobs/\$split/job.json\" \
        --images \"outputs/$images_batch/images/\$split\" \
        --engine-record 'outputs/$batch/engine/engine.json' --preprocess cuda --limit 8 \
        --output \"outputs/$batch/exports/\${split}_smoke\"
done
"
echo '[4/5] Pull the smoke outputs'
mkdir -p "outputs/$batch/pulled"
rsync -av --no-owner --no-group -e "$transport" \
    "$remote:$board/outputs/$batch/exports/" "outputs/$batch/pulled/"
echo '[5/5] Host input checks, shared NMS, official-source subset scoring'
for split in val test-dev; do
    "$host_python" tools/score_trt_quality.py --export "outputs/$batch/pulled/${split}_smoke" \
        --output "outputs/$batch/scores/${split}_smoke"
done
printf 'PASS: FP16 smoke gates completed for val and test-dev. Full accuracy and performance remain unmeasured.\n'
