#!/usr/bin/env bash
# Counter-only repair of an already frozen formal run.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# == 2 && "$1" =~ ^[A-Za-z0-9_-]+$ && "$2" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Usage: bash tools/run_modelopt_counter_retry.sh STUDY RETRY' >&2; exit 2; }
[[ -t 0 ]] || { echo 'Run in the interactive VS Code terminal for Jetson sudo authentication.' >&2; exit 2; }
study="$project/outputs/$1"
retry="$study/$2"
test -f "$retry/READY_COUNTER_RETRY.json"
test ! -e "$retry/host_review"
python3 - "$project" "$retry" <<'PY'
from pathlib import Path
import hashlib,json,sys
p,r=map(Path,sys.argv[1:]);ready=json.loads((r/'READY_COUNTER_RETRY.json').read_text())
assert ready['scope']=='counter_only_target_tracking_repair_no_formal_rerun'
for n,h in ready['host_files'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
PY
remote=zhang@192.168.50.2
board=/home/zhang/Jetson-VisDrone
remote_study="$board/outputs/$1"
remote_retry="$remote_study/$2"
socket=/tmp/jetson-visdrone-modelopt.sock
ssh_base=(ssh -F /dev/null -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
transport="ssh -F /dev/null -S $socket -o BatchMode=yes"
pull() {
 mkdir -p "$retry/pulled"
 rsync -a --exclude=__pycache__/ -e "$transport" "$remote:$remote_retry/" "$retry/pulled/" >> "$retry/logs/retrieve.log" 2>&1
}
finish() {
 local code=$?
 trap - EXIT
 if ! pull; then
  echo 'Retrieval incomplete; board evidence retained. See logs/retrieve.log.' >&2
  [[ $code != 0 ]] || code=1
 fi
 echo "Counter-only evidence retained: $retry"
 exit "$code"
}
trap finish EXIT
echo 'Counter-only repair: original capacity, Profiles, quality and Engines are retained.'
echo 'Enter Jetson sudo password only in this terminal.'
"${ssh_base[@]}" -tt "$remote" "set -euo pipefail
cd '$board'
test ! -e '$remote_retry/measurement'
python3 - '$remote_retry' <<'PY'
from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1]);ready=json.loads((r/'READY_COUNTER_RETRY.json').read_text())
for n,h in ready['board_files'].items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h,n
PY
sudo -v
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 -u '$remote_retry/callers/modelopt_counter_retry.py' --project '$board' --study '$remote_study' --retry '$remote_retry' 2>&1 | tee '$remote_retry/logs/session.log'
"
pull
"$project/.venv/bin/python" "$retry/callers/modelopt_counter_retry.py" --audit "$retry/pulled/measurement" --output "$retry/host_review" > "$retry/logs/host_audit.log" 2>&1
cmp "$retry/pulled/measurement/review/summary.json" "$retry/host_review/summary.json"
cat "$retry/host_review/COUNTER_RETRY_REVIEWED.txt"
