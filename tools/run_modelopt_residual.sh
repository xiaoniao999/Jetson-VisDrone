#!/usr/bin/env bash
# Existing native RAW collector/auditor, graph-specific qualification and closure.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
[[ $# -ge 1 && $# -le 2 && "$1" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'Usage: bash tools/run_modelopt_residual.sh STUDY_NAME [--diagnostic-quality-failed]' >&2; exit 2; }
diagnostic_flag=${2:-}
[[ -z "$diagnostic_flag" || "$diagnostic_flag" == --diagnostic-quality-failed ]] || exit 2
[[ -t 0 ]] || { echo 'Run in the interactive VS Code terminal for Jetson sudo authentication.' >&2; exit 2; }
study="$project/outputs/$1"
test -f "$study/READY_FOR_TERMINAL.json"
test -f "$study/QUALITY_REVIEWED.txt"
test ! -e "$study/host_review"
python3 - "$project" "$study" "$diagnostic_flag" <<'PY'
from pathlib import Path
import hashlib,json,sys
p,r=map(Path,sys.argv[1:3]);ready=json.loads((r/'READY_FOR_TERMINAL.json').read_text())
assert ready['scope']=='native_original_width_residual_fusion_not_video'
assert bool(ready.get('diagnostic_quality_failed_allowed',False))==bool(sys.argv[3])
for n,h in ready['host_files'].items():assert hashlib.sha256((p/n).read_bytes()).hexdigest()==h,n
PY
remote=zhang@192.168.50.2
board=/home/zhang/Jetson-VisDrone
remote_study="$board/outputs/$1"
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
echo 'One-residual native layout fusion: paired fixed-input capacity and separate Profiles.'
[[ -z "$diagnostic_flag" ]] || echo 'Candidate accuracy failed: diagnostic timings only; candidate cannot be selected.'
echo 'Enter Jetson sudo password only in this terminal.'
"${ssh_base[@]}" -tt "$remote" "set -euo pipefail
cd '$board'
test ! -e '$remote_study/measurement'
mkdir -p '$remote_study/logs'
export LD_PRELOAD='$remote_study/build/libvisdrone_residual.so'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 -u '$remote_study/measurement_callers/modelopt_residual_study.py' --project '$board' --study '$remote_study' $diagnostic_flag --preflight-only > '$remote_study/logs/actual_entry_preflight.json' 2> '$remote_study/logs/actual_entry_preflight.stderr'
sudo -v
python3 -u '$remote_study/measurement_callers/modelopt_residual_study.py' --project '$board' --study '$remote_study' $diagnostic_flag 2>&1 | tee '$remote_study/logs/formal_session.log'
"
pull
"$project/.venv/bin/python" "$study/measurement_callers/modelopt_residual_study.py" --result "$study/pulled/measurement" --output "$study/host_review" > "$study/logs/host_formal_audit.log" 2>&1
cmp "$study/pulled/measurement/review/summary.json" "$study/host_review/summary.json"
cat "$study/host_review/TACTIC_RAW_DATA_AUDITED.txt"
