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
local_root="$root/local_v1"
mkdir -p "$root/logs"
bundle=$("$project/.venv/bin/python" - "$project" "$root" "$local_root" <<'PY'
from pathlib import Path
import hashlib,json,re,sys
p,r,l=map(Path,sys.argv[1:])
for ready in [json.loads((r/'full_model/READY_FOR_TERMINAL.json').read_text()),json.loads((l/'LOCAL_READY.json').read_text())]:
 for n,h in ready['host_files'].items():
  f=p/n;assert f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==h,n
gate=json.loads((r/'full_model/quality_gate.json').read_text());engines=json.loads((r/'full_model/engine_manifest.json').read_text())
assert gate['scope']=='native_m19_fused_full_val_and_context_smoke' and gate['image_count']==548
for label in ['m613_fused_l5','m19_fused_l5']:
 q=gate['models'][label]['enqueue'];assert q['quality_pass'] and q['input_checks_pass'] and q['engine_sha256']==engines[label]['sha256']
 assert all(q['context_checks'][str(c)]['pass_check'] for c in [1,2])
 g=gate['models'][label]['graph'];assert g['quality_pass'] and g['full548_bitexact_to_enqueue'] and g['engine_sha256']==engines[label]['sha256']
 assert all(g['context_checks'][str(c)]['pass_check'] for c in [1,2])
v=json.loads((r/'full_model/runtime_extensions.json').read_text())['LD_PRELOAD']
assert v==gate['LD_PRELOAD']==':'.join(gate['runtime_extension_assets']) and len(gate['runtime_extension_assets'])==11
i=json.loads((l/'measurement_identity.json').read_text());u=i['LD_PRELOAD'];assert len(i['libraries'])==11 and u==':'.join(x['path']for x in i['libraries'].values())
for value in [v,u]:
 assert re.fullmatch(r'/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so(?::/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so)*',value)
 print(value)
PY
)
mapfile -t preloads <<< "$bundle"
[[ ${#preloads[@]} == 2 ]]
full_preload=${preloads[0]}
local_preload=${preloads[1]}
if [[ "$mode" == --preflight-only ]]; then
  echo '{"status":"combined_host_preflight_pass","no_ssh":true,"no_sudo":true,"no_collection":true}'
  exit 0
fi
remote=zhang@192.168.50.2
study=/home/zhang/Jetson-VisDrone/outputs/modelopt_m19_20261031_v1
local_study=/home/zhang/Jetson-VisDrone/outputs/modelopt_m19_20261031_v1/local_v1
transport='ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes'
pull() {
  mkdir -p "$root/formal_pull" "$local_root/pulled/local_measurement"
  local failed=0
  rsync -a --exclude=__pycache__/ -e "$transport" "$remote:$local_study/local_measurement/" "$local_root/pulled/local_measurement/" >> "$root/logs/final_retrieve.log" 2>&1 || failed=1
  rsync -a --exclude=__pycache__/ -e "$transport" "$remote:$study/full_model/measurement/" "$root/formal_pull/" >> "$root/logs/final_retrieve.log" 2>&1 || failed=1
  return "$failed"
}
review() {
  [[ -f "$local_root/pulled/local_measurement/review/LOCAL_RAW_AUDITED.txt" && -f "$root/formal_pull/review/TACTIC_RAW_DATA_AUDITED.txt" ]] || return 1
  if [[ ! -e "$local_root/host_local_review" ]]; then
    "$project/.venv/bin/python" "$local_root/callers/modelopt_m19_local.py" --result "$local_root/pulled/local_measurement" --output "$local_root/host_local_review" > "$root/logs/model19_host_audit.log" 2>&1 || return $?
  fi
  cmp "$local_root/pulled/local_measurement/review/summary.json" "$local_root/host_local_review/summary.json" || return $?
  if [[ ! -e "$root/full_host_review" ]]; then
    "$project/.venv/bin/python" "$root/full_model/measurement_callers/modelopt_m19_full_study.py" --result "$root/formal_pull" --output "$root/full_host_review" > "$root/logs/full_host_audit.log" 2>&1 || return $?
  fi
  cmp "$root/formal_pull/review/summary.json" "$root/full_host_review/summary.json"
}
finish() {
  local status=$?; trap - EXIT
  if ! pull; then echo 'Retrieval incomplete; board evidence retained. Do not repeat.' >&2; [[ $status != 0 ]] || status=1
  elif ! review; then echo 'Audit incomplete; raw evidence retained. Do not repeat.' >&2; [[ $status != 0 ]] || status=1; fi
  echo "Evidence retained: $root and $local_root"; exit "$status"
}
trap finish EXIT
echo 'Model19 monitored8 rounds +2 Profiles; if passed, full B4 C1 model/launch2x2 sixteen rounds +2 Profiles.'
echo 'One sudo authentication in this terminal. No NCU, rebuilding, quality rerun or deployment replacement.'
ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -tt "$remote" "set -euo pipefail
cd /home/zhang/Jetson-VisDrone
test ! -e '$local_study/local_measurement'
test ! -e '$study/full_model/measurement'
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
export LD_PRELOAD='$local_preload'
python3 '$local_study/callers/modelopt_m19_local.py' --study '$local_study' --preflight-only > '$local_study/entry_final_preflight.stdout' 2> '$local_study/entry_final_preflight.stderr'
export LD_PRELOAD='$full_preload'
python3 '$study/full_model/measurement_callers/modelopt_m19_full_study.py' --project /home/zhang/Jetson-VisDrone --study '$study/full_model' --preflight-only > '$study/full_model/entry_final_preflight.stdout' 2> '$study/full_model/entry_final_preflight.stderr'
sudo -v
export LD_PRELOAD='$local_preload'
python3 -u '$local_study/callers/modelopt_m19_local.py' --study '$local_study' 2>&1 | tee '$local_study/local_session.log'
export LD_PRELOAD='$full_preload'
python3 -u '$study/full_model/measurement_callers/modelopt_m19_full_study.py' --project /home/zhang/Jetson-VisDrone --study '$study/full_model' 2>&1 | tee '$study/full_model/formal_session.log'
"
