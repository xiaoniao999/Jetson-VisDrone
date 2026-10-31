#!/usr/bin/env bash
# Same-round formal comparison, then separately qualified single-batch counters.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# == 1 && "$1" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Usage: bash tools/run_modelopt_shmem.sh STUDY_NAME' >&2; exit 2; }
[[ -t 0 ]] || { echo 'Run in the interactive VS Code terminal for Jetson sudo authentication.' >&2; exit 2; }
study_name=$1
study="$project/outputs/$study_name"
test -f "$study/READY_FOR_TERMINAL.json"
test -f "$study/QUALITY_REVIEWED.txt"
test ! -e "$study/host_review"
python3 - "$project" "$study" <<'PY'
from pathlib import Path
import hashlib,json,sys
p,r=map(Path,sys.argv[1:]);ready=json.loads((r/'READY_FOR_TERMINAL.json').read_text())
assert ready['scope']=='approved_native_shared_memory_default_64KiB'
for n,h in ready['host_files'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
PY
remote=zhang@192.168.50.2
board=/home/zhang/Jetson-VisDrone
remote_study="$board/outputs/$study_name"
socket=/tmp/jetson-visdrone-modelopt.sock
ssh_base=(ssh -F /dev/null -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
transport="ssh -F /dev/null -S $socket -o BatchMode=yes"
pull() {
 mkdir -p "$study/pulled"
 rsync -a --exclude=model.engine --exclude=model.onnx --exclude=__pycache__/ -e "$transport" "$remote:$remote_study/" "$study/pulled/" >> "$study/logs/formal_retrieve.log" 2>&1
}
finish() {
 local code=$?
 trap - EXIT
 if ! pull; then
  echo 'Retrieval incomplete; board evidence retained. See logs/formal_retrieve.log.' >&2
  [[ $code != 0 ]] || code=1
 fi
 echo "Evidence retained: $study"
 exit "$code"
}
trap finish EXIT
echo 'Default/64KiB fixed-input capacity; separate Profiles and bounded single-batch diagnostics.'
echo 'Enter Jetson sudo password only in this terminal.'
"${ssh_base[@]}" -tt "$remote" "set -euo pipefail
cd '$board'
test ! -e '$remote_study/measurement'
mkdir -p '$remote_study/logs' '$remote_study/counters/logs'
python3 - '$remote_study' <<'PY'
from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1]);ready=json.loads((r/'READY_FOR_TERMINAL.json').read_text())
for n,h in ready['board_files'].items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h,n
PY
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 -u '$remote_study/measurement_callers/modelopt_shmem_collect.py' --project '$board' --study '$remote_study' --preflight-only > '$remote_study/logs/actual_entry_preflight.json' 2> '$remote_study/logs/actual_entry_preflight.stderr'
sudo -v
python3 -u '$remote_study/measurement_callers/modelopt_shmem_collect.py' --project '$board' --study '$remote_study' 2>&1 | tee '$remote_study/logs/formal_session.log'
if test -f '$remote_study/counters/READY_COUNTER_RETRY.json'; then
 python3 -u '$remote_study/prepare_counter_after_formal.py' > '$remote_study/logs/counter_reference.log' 2>&1
 python3 -u '$remote_study/counters/callers/modelopt_shmem_counters.py' --project '$board' --study '$remote_study' --retry '$remote_study/counters' 2>&1 | tee '$remote_study/counters/logs/session.log'
fi
"
pull
"$project/.venv/bin/python" "$study/measurement_callers/modelopt_shmem_study.py" --result "$study/pulled/measurement" --output "$study/host_review" > "$study/logs/host_formal_audit.log" 2>&1
cmp "$study/pulled/measurement/review/summary.json" "$study/host_review/summary.json"
if test -d "$study/pulled/counters/measurement"; then
 "$project/.venv/bin/python" "$study/counters/callers/modelopt_shmem_counters.py" --audit "$study/pulled/counters/measurement" --output "$study/counters/host_review" > "$study/counters/logs/host_audit.log" 2>&1
 cmp "$study/pulled/counters/measurement/review/summary.json" "$study/counters/host_review/summary.json"
fi
cat "$study/host_review/TACTIC_RAW_DATA_AUDITED.txt"
