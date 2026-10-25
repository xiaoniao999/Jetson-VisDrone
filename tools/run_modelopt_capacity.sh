#!/usr/bin/env bash
# Interactive authentication only; the approved study and evidence are prepared first.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# == 1 && "$1" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Usage: bash tools/run_modelopt_capacity.sh STUDY_NAME' >&2; exit 2; }
[[ -t 0 ]] || { echo 'Run in the VS Code interactive terminal for Jetson sudo authentication.' >&2; exit 2; }
study_name=$1
study_root="$project/outputs/$study_name"
test -f "$study_root/READY_FOR_TERMINAL.json"
test -f "$study_root/NATIVE_QUALITY_REVIEW_COMPLETE.txt"
test ! -e "$study_root/host_review"
python3 - "$study_root" <<'PY'
from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1]);p=r.parents[1]
ready=json.loads((r/'READY_FOR_TERMINAL.json').read_text())
assert ready['scope']=='approved_stage1_native_capacity'
for name,h in ready['host_files'].items():
 assert hashlib.sha256((p/name).read_bytes()).hexdigest()==h,name
PY
board=/home/zhang/Jetson-VisDrone
remote=zhang@192.168.50.2
socket=/tmp/jetson-visdrone-modelopt.sock
remote_root="$board/outputs/$study_name"
ssh_base=(ssh -F /dev/null -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
transport="ssh -F /dev/null -S $socket -o BatchMode=yes"
pull() {
 mkdir -p "$study_root/pulled"
 rsync -a --exclude=graphs --exclude=engines -e "$transport" "$remote:$remote_root/" "$study_root/pulled/" >> "$study_root/logs/capacity_retrieve.log" 2>&1
 rsync -a --exclude=model.engine -e "$transport" "$remote:$remote_root/engines/" "$study_root/native_builds/" >> "$study_root/logs/capacity_retrieve.log" 2>&1
}
finish() {
 local status=$?
 trap - EXIT
 if ! pull; then
  echo 'Retrieval incomplete; board evidence is retained. See logs/capacity_retrieve.log.' >&2
  [[ $status != 0 ]] || status=1
 fi
 echo "Evidence retained: $study_root"
 exit "$status"
}
trap finish EXIT
echo 'Enter Jetson sudo password only in this terminal.'
echo '36 native capacity rounds, 9 separate Profiles, up to 2 short instrumented timelines.'
echo 'Fixed device-resident inputs; this does not accept four-stream video FPS or latency.'
"${ssh_base[@]}" -tt "$remote" "set -euo pipefail
cd '$board'
test ! -e '$remote_root/measurement'
python3 - '$remote_root' <<'PY'
from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1]);ready=json.loads((r/'READY_FOR_TERMINAL.json').read_text())
for name,h in ready['board_files'].items():
 assert hashlib.sha256((r/name).read_bytes()).hexdigest()==h,name
PY
sudo -v
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
diagnostic_flag=\$(python3 -c \"import json; print('--diagnostic-quality-failed' if json.load(open('$remote_root/READY_FOR_TERMINAL.json'))['diagnostic_quality_failed'] else '')\")
python3 -u '$remote_root/callers/modelopt_capacity_collect.py' --project '$board' --study '$remote_root' \$diagnostic_flag 2>&1 | tee '$remote_root/logs/capacity_session.log'
"
pull
"$project/.venv/bin/python" "$study_root/callers/modelopt_capacity.py" \
 --result "$study_root/pulled/measurement" --output "$study_root/host_review" \
 > "$study_root/logs/capacity_host_audit.log" 2>&1
cmp "$study_root/pulled/measurement/review/summary.json" "$study_root/host_review/summary.json"
cat "$study_root/host_review/CAPACITY_DATA_AUDITED.txt"
