#!/usr/bin/env bash
# Host-side orchestration only; model/raw validation remains in trt_quality.py.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash tools/run_trt_quality_full.sh [--resume] [USER@HOST] [BATCH]

Defaults:
  USER@HOST  Set JETSON_HOST when omitting this argument.
  BATCH      trt_quality_20261019_v2

Environment:
  JETSON_PROJECT_DIR  Remote project (default: Jetson-VisDrone in the remote login directory)
  PYTHON              Host Python (default: PROJECT/.venv/bin/python)
  JETSON_QUALITY_IMAGES_BATCH  Reuse images from another batch (default: BATCH)

Check local smoke gates, upload them and export complete val/test-dev raw outputs.
Use --resume to skip splits that already have EXPORT_COMPLETE.txt.
Incomplete output directories are always preserved and refused.
One shared SSH connection is used. Scoring is a separate host step.
EOF
}

quality_resume=0
if [[ ${1:-} == --resume ]]; then quality_resume=1; shift; fi
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    usage
    exit 0
fi
if [[ $# -gt 2 ]]; then usage >&2; exit 2; fi
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project_dir"
quality_remote=${1:-${JETSON_HOST:?Pass USER@HOST or set JETSON_HOST.}}
quality_batch=${2:-trt_quality_20261019_v2}
quality_images_batch=${JETSON_QUALITY_IMAGES_BATCH:-$quality_batch}
quality_board=${JETSON_PROJECT_DIR:-Jetson-VisDrone}
quality_python=${PYTHON:-$project_dir/.venv/bin/python}
if [[ ! "$quality_remote" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*(@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$ ||
      ! "$quality_batch" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ||
      ! "$quality_images_batch" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*$ ||
      "$quality_images_batch" == . || "$quality_images_batch" == .. ||
      "$quality_batch" == . || "$quality_batch" == .. ||
      ( "$quality_board" != /* && "$quality_board" != Jetson-VisDrone ) || "$quality_board" =~ [^A-Za-z0-9_./-] ]]; then
    echo 'Invalid host, batch name or remote project directory.' >&2
    exit 2
fi
trap 'printf "ERROR: stopped at line %s (exit %s).\n" "$LINENO" "$?" >&2' ERR

printf '[1/4] Check local smoke completion and gate files\n'
"$quality_python" - "outputs/$quality_batch" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
for split in ('val', 'test-dev'):
    directory = root / 'scores' / f'{split}_smoke'
    if not (directory / 'SMOKE_COMPLETE.txt').is_file():
        raise SystemExit(f'Missing completed smoke score: {directory}')
    gate = json.loads((directory / 'smoke_gate.json').read_text())
    if not (gate.get('version') == 1 and gate.get('scope') == 'smoke_subset'
            and gate.get('input_comparison_passed') is True and gate.get('image_count', 0) >= 4):
        raise SystemExit(f'Invalid smoke gate: {directory}')
    print(f'PASS: {split}, {gate["image_count"]} smoke inputs checked', flush=True)
PY

printf '[2/4] Open a shared SSH connection and check remote outputs\n'
# -n prevents SSH from consuming the caller's pasted commands/heredoc. It does
# not disable password authentication, which reads from the controlling TTY.
# Never add -n to rsync's SSH transport: rsync needs that stdin for its protocol.
quality_control_dir=$(mktemp -d /tmp/visdrone-quality-ssh.XXXXXX)
quality_socket="$quality_control_dir/control"
cleanup() {
    ssh -n -S "$quality_socket" -o BatchMode=yes -O exit "$quality_remote" >/dev/null 2>&1 || true
    rm -rf -- "$quality_control_dir"
}
trap cleanup EXIT
ssh -n -M -S "$quality_socket" -o ControlPersist=600 \
    -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -f -N "$quality_remote"
quality_ssh=(ssh -n -S "$quality_socket" -o BatchMode=yes)
"${quality_ssh[@]}" "$quality_remote" "
set -eu
quality_resume=$quality_resume
cd '$quality_board'
test -f tools/trt_quality.py
test -f 'outputs/$quality_batch/engine/engine.json'
test -x build-jetson/detect_images
for quality_split in val test-dev; do
    test -f \"outputs/$quality_batch/jobs/\$quality_split/job.json\"
    if test -f \"outputs/$quality_batch/exports/\${quality_split}_full/EXPORT_COMPLETE.txt\" && test \"\$quality_resume\" = 1; then
        printf 'PASS: %s has a completion marker and will be skipped\n' \"\$quality_split\"
    elif test -e \"outputs/$quality_batch/exports/\${quality_split}_full\"; then
        printf 'STOP: full output already exists: %s\n' \"outputs/$quality_batch/exports/\${quality_split}_full\" >&2
        printf 'Use --resume for completed splits; an incomplete directory requires inspection before rerunning.\n' >&2
        exit 3
    fi
done
mkdir -p 'outputs/$quality_batch/gates'
printf 'PASS: remote preflight\n'
"

printf '[3/4] Upload the two smoke gates\n'
for quality_split in val test-dev; do
    rsync -av --no-owner --no-group \
        -e "ssh -S $quality_socket -o BatchMode=yes" \
        "outputs/$quality_batch/scores/${quality_split}_smoke/smoke_gate.json" \
        "$quality_remote:$quality_board/outputs/$quality_batch/gates/$quality_split.json"
done

printf '[4/4] Export full val and test-dev splits on Jetson\n'
for quality_split in val test-dev; do
    printf 'Checking/running %s; progress log: %s\n' "$quality_split" \
        "$quality_board/outputs/$quality_batch/exports/${quality_split}_full/runner.log"
    "${quality_ssh[@]}" "$quality_remote" "
        set -eu
        cd '$quality_board'
        if test '$quality_resume' = 1 && test -f 'outputs/$quality_batch/exports/${quality_split}_full/EXPORT_COMPLETE.txt'; then
            printf 'SKIP: %s full export already complete\n' '$quality_split'
            exit 0
        fi
        if test -e 'outputs/$quality_batch/exports/${quality_split}_full'; then
            printf 'STOP: existing incomplete output requires inspection: %s\n' 'outputs/$quality_batch/exports/${quality_split}_full' >&2
            exit 3
        fi
        python3 tools/trt_quality.py run \
        --job 'outputs/$quality_batch/jobs/$quality_split/job.json' \
        --images 'outputs/$quality_images_batch/images/$quality_split' \
        --engine-record 'outputs/$quality_batch/engine/engine.json' \
        --preprocess cuda \
        --smoke-gate 'outputs/$quality_batch/gates/$quality_split.json' \
        --output 'outputs/$quality_batch/exports/${quality_split}_full'"
done
printf 'PASS: both full raw exports completed; next pull the exports and score them on the host.\n'
