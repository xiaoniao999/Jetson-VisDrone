#!/usr/bin/env bash
set -euo pipefail
mode=${1:-}
case "$mode" in
  '') [[ $# == 0 && -t 0 ]] || { echo 'Run in an interactive terminal for Jetson sudo.' >&2; exit 2; } ;;
  --preflight-only) [[ $# == 1 ]] || exit 2 ;;
  *) echo 'Usage: run_final.sh [--preflight-only]' >&2; exit 2 ;;
esac
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(cd -- "$root/../.." && pwd)
mkdir -p "$root/logs"
preload=$("$project/.venv/bin/python" - "$project" "$root" <<'PY'
from pathlib import Path
import hashlib,json,re,sys
p,r=map(Path,sys.argv[1:]);d=r/'full_model';ready=json.loads((d/'READY_FOR_TERMINAL.json').read_text())
for n,h in ready['host_files'].items():
 f=p/n;assert f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==h,n
gate=json.loads((d/'quality_gate.json').read_text());engines=json.loads((d/'engine_manifest.json').read_text())
assert gate['scope']=='native_next60_full_val_and_context_smoke' and gate['image_count']==548
for label in ['m19_fused_l5','m8_m2unary_l5']:
 for mode in ['enqueue','graph']:
  q=gate['models'][label][mode];assert q['quality_pass'] and q['input_checks_pass'] and q['engine_sha256']==engines[label]['sha256']
  assert all(q['context_checks'][str(c)]['pass_check']for c in [1,2])
 assert gate['models'][label]['graph']['full548_bitexact_to_enqueue']
v=json.loads((d/'runtime_extensions.json').read_text())['LD_PRELOAD']
assert v==gate['LD_PRELOAD']==':'.join(gate['runtime_extension_assets']) and len(gate['runtime_extension_assets'])==13
assert re.fullmatch(r'/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so(?::/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so)*',v)
print(v)
PY
)
if [[ "$mode" == --preflight-only ]]; then
  echo '{"status":"host_preflight_pass","no_ssh":true,"no_sudo":true,"no_collection":true}'
  exit 0
fi
remote=zhang@192.168.50.2
study=/home/zhang/Jetson-VisDrone/outputs/modelopt_next60_20261031_v1/full_model
transport='ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes'
pull() {
  mkdir -p "$root/formal_pull"
  rsync -a --exclude=__pycache__/ -e "$transport" "$remote:$study/measurement/" "$root/formal_pull/" >> "$root/logs/final_retrieve.log" 2>&1
}
review() {
  [[ -f "$root/formal_pull/review/TACTIC_RAW_DATA_AUDITED.txt" ]] || return 1
  if [[ ! -e "$root/full_host_review" ]]; then
    "$project/.venv/bin/python" "$root/full_model/measurement_callers/modelopt_next60_full_study.py" --result "$root/formal_pull" --output "$root/full_host_review" > "$root/logs/full_host_audit.log" 2>&1 || return $?
  fi
  cmp "$root/formal_pull/review/summary.json" "$root/full_host_review/summary.json"
}
finish() {
  local status=$?; trap - EXIT
  if ! pull; then echo 'Retrieval incomplete; board evidence retained. Do not repeat.' >&2; [[ $status != 0 ]] || status=1
  elif ! review; then echo 'Audit incomplete; raw evidence retained. Do not repeat.' >&2; [[ $status != 0 ]] || status=1; fi
  echo "Evidence retained: $root"; exit "$status"
}
trap finish EXIT
echo 'Eight paired B4 C1 CUDA Graph rounds and two independent Profiles, with clock/temperature/power monitoring.'
echo 'One sudo authentication in this terminal. No NCU, rebuilding, quality rerun or deployment replacement.'
ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -tt "$remote" "set -euo pipefail
cd /home/zhang/Jetson-VisDrone
test ! -e '$study/measurement'
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
export LD_PRELOAD='$preload'
python3 '$study/measurement_callers/modelopt_next60_full_study.py' --project /home/zhang/Jetson-VisDrone --study '$study' --preflight-only > '$study/entry_final_preflight.stdout' 2> '$study/entry_final_preflight.stderr'
sudo -v
python3 -u '$study/measurement_callers/modelopt_next60_full_study.py' --project /home/zhang/Jetson-VisDrone --study '$study' 2>&1 | tee '$study/formal_session.log'
"
