#!/usr/bin/env bash
# Qualified Concat neighborhood timing and two bounded custom-kernel diagnostics.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# == 1 && "$1" =~ ^[A-Za-z0-9_-]+$ ]] || exit 2
[[ -t 0 ]] || { echo 'Run in an interactive terminal for Jetson sudo authentication.' >&2; exit 2; }
study="$project/outputs/$1"
test -f "$study/LOCAL_READY.json"
test ! -e "$study/host_local_review"
preload=$(python3 - "$project" "$study" <<'PY'
from pathlib import Path
import hashlib,json,re,sys
p,r=map(Path,sys.argv[1:]);ready=json.loads((r/'LOCAL_READY.json').read_text())
assert ready['scope']=='native_complete_concat_two_branches_and_cv3_not_full_model_or_video'
for n,h in ready['host_files'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
s=json.loads((r/'local_identity.json').read_text())['LD_PRELOAD']
assert re.fullmatch(r'/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so(?::/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so)*',s)
print(s)
PY
)
remote=zhang@192.168.50.2
remote_study="/home/zhang/Jetson-VisDrone/outputs/$1"
socket=/tmp/jetson-visdrone-modelopt.sock
ssh_base=(ssh -F /dev/null -S "$socket" -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
transport="ssh -F /dev/null -S $socket -o BatchMode=yes"
pull() {
 mkdir -p "$study/pulled"
 rsync -a --exclude=__pycache__/ -e "$transport" "$remote:$remote_study/" "$study/pulled/" >> "$study/logs/local_measurement_retrieve.log" 2>&1
}
review_local() {
 if [[ -f "$study/pulled/local_measurement/review/LOCAL_RAW_AUDITED.txt" && ! -e "$study/host_local_review" ]]; then
  "$project/.venv/bin/python" "$study/callers/modelopt_concat_local.py" --result "$study/pulled/local_measurement" --output "$study/host_local_review" > "$study/logs/host_local_audit.log" 2>&1
  cmp "$study/pulled/local_measurement/review/summary.json" "$study/host_local_review/summary.json"
 fi
}
finish() {
 local status=$?
 trap - EXIT
 if ! pull; then
  echo 'Retrieval incomplete; board evidence retained. See logs/local_measurement_retrieve.log.' >&2
  [[ $status != 0 ]] || status=1
 elif ! review_local; then
  echo 'Host local review failed; original evidence retained.' >&2
  [[ $status != 0 ]] || status=1
 fi
 echo "Evidence retained: $study"
 exit "$status"
}
trap finish EXIT
echo 'Concat:8 complete-neighborhood rounds,2 separate Profiles; bounded hardware diagnostics follow.'
echo 'Enter Jetson sudo password only in this terminal.'
"${ssh_base[@]}" -tt "$remote" "set -euo pipefail
cd /home/zhang/Jetson-VisDrone
test ! -e '$remote_study/local_measurement'
test ! -e '$remote_study/counter_measurement'
export PYTHONDONTWRITEBYTECODE=1
export LD_PRELOAD='$preload'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 -u '$remote_study/callers/modelopt_concat_local.py' --study '$remote_study' --preflight-only > '$remote_study/logs/local_entry_preflight.json' 2> '$remote_study/logs/local_entry_preflight.stderr'
sudo -v
python3 -u '$remote_study/callers/modelopt_concat_local.py' --study '$remote_study' 2>&1 | tee '$remote_study/logs/local_measurement_session.log'
python3 -u '$remote_study/callers/modelopt_concat_counters.py' --study '$remote_study' 2>&1 | tee '$remote_study/logs/counter_measurement_session.log'
"
pull
review_local
cat "$study/host_local_review/LOCAL_RAW_AUDITED.txt"
