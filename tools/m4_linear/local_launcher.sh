#!/usr/bin/env bash
set -euo pipefail
mode=${1:-}
case "$mode" in
  '') [[ $# == 0 && -t 0 ]] || { echo 'Run in an interactive terminal for Jetson sudo.' >&2; exit 2; } ;;
  --preflight-only) [[ $# == 1 ]] || exit 2 ;;
  *) echo 'Usage: run_local.sh [--preflight-only]' >&2; exit 2 ;;
esac
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(cd -- "$root/../../.." && pwd)
mkdir -p "$root/logs"
preload=$("$project/.venv/bin/python" - "$project" "$root" <<'PY'
from pathlib import Path
import hashlib,json,re,sys
p,r=map(Path,sys.argv[1:]);ready=json.loads((r/'LOCAL_READY.json').read_text())
for n,h in ready['host_files'].items():
 f=p/n;assert f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==h,n
identity=json.loads((r/'measurement_identity.json').read_text());plan=json.loads((r/'local_plan.json').read_text())
sys.path.insert(0,str(r/'callers'));from modelopt_m4_local import validate_plan
validate_plan(plan);assert identity==plan['identity']
assert ready['scope']==plan['scope'] and ready['hardware_reports']==0
v=identity['LD_PRELOAD'];assert len(identity['libraries'])==7
assert v==':'.join(x['path'] for x in identity['libraries'].values())
assert re.fullmatch(r'/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so(?::/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so)*',v)
print(v)
PY
)
if [[ "$mode" == --preflight-only ]]; then
  echo '{"status":"host_launcher_preflight_pass","no_ssh":true,"no_sudo":true,"no_collection":true}'
  exit 0
fi
transport='ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes'
remote=zhang@192.168.50.2
study=/home/zhang/Jetson-VisDrone/outputs/modelopt_m4_20261030_v1/local_linear_v1
pull() {
  mkdir -p "$root/pulled"
  rsync -a --exclude=__pycache__/ -e "$transport" "$remote:$study/" "$root/pulled/" >> "$root/logs/local_retrieve.log" 2>&1
}
review() {
  if [[ ! -f "$root/pulled/local_measurement/review/LOCAL_RAW_AUDITED.txt" ]]; then
    echo 'Collection incomplete; inspect retained logs. Do not restart.' >&2
    return 1
  fi
  if [[ ! -e "$root/host_local_review" ]]; then
    "$project/.venv/bin/python" "$root/callers/modelopt_m4_local.py" --result "$root/pulled/local_measurement" --output "$root/host_local_review" > "$root/logs/host_local_audit.log" 2>&1
  fi
  cmp "$root/pulled/local_measurement/review/summary.json" "$root/host_local_review/summary.json"
}
finish() {
  local status=$?; trap - EXIT
  if ! pull; then echo 'Retrieval incomplete; board evidence retained.' >&2; [[ $status != 0 ]] || status=1
  elif ! review; then echo 'Host audit incomplete; raw retained.' >&2; [[ $status != 0 ]] || status=1; fi
  echo "Evidence retained: $root"; exit "$status"
}
trap finish EXIT
echo 'Original complete19Conv: B4 C1 eight paired rounds and two independent Profiles.'
echo 'Enter Jetson sudo password only in this terminal; full logs are retained.'
ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -tt "$remote" "set -euo pipefail
cd /home/zhang/Jetson-VisDrone
test ! -e '$study/local_measurement'
export PYTHONDONTWRITEBYTECODE=1
export LD_PRELOAD='$preload'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 '$study/callers/modelopt_m4_local.py' --study '$study' --preflight-only > '$study/entry_local_preflight.json' 2> '$study/entry_local_preflight.stderr'
sudo -v
python3 -u '$study/callers/modelopt_m4_local.py' --study '$study' 2>&1 | tee '$study/local_session.log'
"
