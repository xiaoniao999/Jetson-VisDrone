#!/usr/bin/env bash
# Three qualified native subgraphs; existing monitoring and independent host audit.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# == 1 && "$1" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
[[ -t 0 ]] || { echo 'Run in an interactive terminal for Jetson sudo authentication.' >&2; exit 2; }
study="$project/outputs/$1"
test -f "$study/LOCAL_READY.json"
test ! -e "$study/host_local_review"
python3 - "$project" "$study" <<'PY'
from pathlib import Path
import hashlib,json,sys
p,r=map(Path,sys.argv[1:]);ready=json.loads((r/'LOCAL_READY.json').read_text())
assert ready['scope']=='native_fixed_address_local_subgraph_not_full_engine_or_video'
for n,h in ready['host_files'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
PY
remote=zhang@192.168.50.2
remote_study="/home/zhang/Jetson-VisDrone/outputs/$1"
socket=/tmp/jetson-visdrone-modelopt.sock
ssh_base=(ssh -F /dev/null -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
transport="ssh -F /dev/null -S $socket -o BatchMode=yes"
pull() {
 mkdir -p "$study/pulled"
 rsync -a --exclude=__pycache__/ -e "$transport" "$remote:$remote_study/" "$study/pulled/" >> "$study/logs/local_measurement_retrieve.log" 2>&1
}
finish() {
 local status=$?
 trap - EXIT
 if ! pull; then
  echo 'Retrieval incomplete; board evidence retained. See logs/local_measurement_retrieve.log.' >&2
  [[ $status != 0 ]] || status=1
 fi
 echo "Evidence retained: $study"
 exit "$status"
}
trap finish EXIT
echo 'Native reference / generic Plugin / fixed-address Plugin:12 short local rounds.'
echo 'Enter Jetson sudo password only in this terminal.'
"${ssh_base[@]}" -tt "$remote" "set -euo pipefail
cd /home/zhang/Jetson-VisDrone
test ! -e '$remote_study/local_measurement'
export PYTHONDONTWRITEBYTECODE=1
export LD_PRELOAD='$remote_study/build/libresidual_control.so:$remote_study/build/libresidual_fixed.so'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 -u '$remote_study/callers/modelopt_residual_local.py' --study '$remote_study' --preflight-only > '$remote_study/logs/local_entry_preflight.json' 2> '$remote_study/logs/local_entry_preflight.stderr'
sudo -v
python3 -u '$remote_study/callers/modelopt_residual_local.py' --study '$remote_study' 2>&1 | tee '$remote_study/logs/local_measurement_session.log'
"
pull
"$project/.venv/bin/python" "$study/callers/modelopt_residual_local.py" --result "$study/pulled/local_measurement" --output "$study/host_local_review" > "$study/logs/host_local_audit.log" 2>&1
cmp "$study/pulled/local_measurement/review/summary.json" "$study/host_local_review/summary.json"
cat "$study/host_local_review/LOCAL_RAW_AUDITED.txt"
