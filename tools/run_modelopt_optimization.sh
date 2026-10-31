#!/usr/bin/env bash
# Interactive authentication for a fully prepared, quality-qualified experiment.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# == 1 && "$1" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Usage: bash tools/run_modelopt_optimization.sh STUDY_NAME' >&2; exit 2; }
[[ -t 0 ]] || { echo 'Use the VS Code interactive terminal for Jetson sudo authentication.' >&2; exit 2; }
study_name=$1
study_root="$project/outputs/$study_name"
test -f "$study_root/READY_FOR_TERMINAL.json"
test -f "$study_root/QUALITY_REVIEW_COMPLETE.txt"
test ! -e "$study_root/host_review"
python3 - "$study_root" <<'PY'
from pathlib import Path
import json,hashlib,sys
r=Path(sys.argv[1]);p=r.parents[1];ready=json.loads((r/'READY_FOR_TERMINAL.json').read_text())
assert ready['scope']=='approved_graph_tiling_paired_clock_study'
for n,h in ready['host_files'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
PY
remote=zhang@192.168.50.2
board=/home/zhang/Jetson-VisDrone
remote_root="$board/outputs/$study_name"
socket=/tmp/jetson-visdrone-modelopt.sock
ssh_base=(ssh -F /dev/null -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
transport="ssh -F /dev/null -S $socket -o BatchMode=yes"
pull() {
 mkdir -p "$study_root/pulled"
 rsync -a --exclude=model.engine --exclude=model.onnx --exclude=build/ --exclude=build_attempt2/ --exclude=__pycache__/ -e "$transport" "$remote:$remote_root/" "$study_root/pulled/" >> "$study_root/logs/formal_retrieve.log" 2>&1
}
finish() {
 local code=$?
 trap - EXIT
 if ! pull; then
  echo 'Retrieval incomplete; board evidence retained. See logs/formal_retrieve.log.' >&2
  [[ $code != 0 ]] || code=1
 fi
 echo "Evidence retained: $study_root"
 exit "$code"
}
trap finish EXIT
echo 'Enter Jetson sudo password only in this terminal.'
echo 'Qualified enqueue/Graph and tiling controls; device-resident capacity, not video acceptance.'
"${ssh_base[@]}" -tt "$remote" "set -euo pipefail
cd '$board'
test ! -e '$remote_root/measurement'
python3 - '$remote_root' <<'PY'
from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1]);ready=json.loads((r/'READY_FOR_TERMINAL.json').read_text())
for n,h in ready['board_files'].items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h,n
PY
sudo -v
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 -u '$remote_root/callers/modelopt_optimization_collect.py' --project '$board' --study '$remote_root' 2>&1 | tee '$remote_root/logs/formal_session.log'
"
pull
"$project/.venv/bin/python" "$study_root/callers/modelopt_optimization.py" --result "$study_root/pulled/measurement" --output "$study_root/host_review" > "$study_root/logs/host_formal_audit.log" 2>&1
cmp "$study_root/pulled/measurement/review/summary.json" "$study_root/host_review/summary.json"
cat "$study_root/host_review/OPTIMIZATION_RAW_DATA_AUDITED.txt"
