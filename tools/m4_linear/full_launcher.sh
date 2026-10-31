#!/usr/bin/env bash
set -euo pipefail
mode=${1:-}
case "$mode" in
  '') [[ $# == 0 && -t 0 ]] || { echo 'Run in an interactive terminal for Jetson sudo.' >&2; exit 2; } ;;
  --preflight-only) [[ $# == 1 ]] || exit 2 ;;
  *) echo 'Usage: run_full.sh [--preflight-only]' >&2; exit 2 ;;
esac
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(cd -- "$root/../.." && pwd)
mkdir -p "$root/logs"
preload=$("$project/.venv/bin/python" - "$project" "$root" <<'PY'
from pathlib import Path
import hashlib,json,re,sys
p,r=map(Path,sys.argv[1:]);a=json.loads((r/'full_model/READY_FOR_TERMINAL.json').read_text());b=json.loads((r/'candidate_counters_v1/COUNTERS_READY.json').read_text())
for manifest in [a,b]:
 for n,h in manifest['host_files'].items():
  f=p/n;assert f.is_file() and hashlib.sha256(f.read_bytes()).hexdigest()==h,n
gate=json.loads((r/'full_model/quality_gate.json').read_text());engines=json.loads((r/'full_model/engine_manifest.json').read_text());plan=json.loads((r/'candidate_counters_v1/ncu_plan.json').read_text())
assert gate['scope']=='native_m4_linear_full_val_and_context_smoke' and gate['image_count']==548
for label in ['s2d_l5','m4_linear_l5']:
 q=gate['models'][label]['enqueue'];assert q['quality_pass'] and q['input_checks_pass'] and q['engine_sha256']==engines[label]['sha256']
 assert all(q['context_checks'][str(c)]['pass_check'] for c in [1,2])
assert plan['engine']['sha256']==engines['m4_linear_l5']['sha256']
v=json.loads((r/'full_model/runtime_extensions.json').read_text())['LD_PRELOAD']
assert v==gate['LD_PRELOAD']==plan['LD_PRELOAD'] and len(plan['libraries'])==7
assert re.fullmatch(r'/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so(?::/home/zhang/Jetson-VisDrone/outputs/[A-Za-z0-9_/-]+\.so)*',v)
print(v)
PY
)
if [[ "$mode" == --preflight-only ]]; then
  echo '{"status":"full_host_preflight_pass","no_ssh":true,"no_sudo":true,"no_collection":true}'
  exit 0
fi
remote=zhang@192.168.50.2
study=/home/zhang/Jetson-VisDrone/outputs/modelopt_m4_20261030_v1
transport='ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes'
pull() {
  mkdir -p "$root/formal_pull" "$root/candidate_counters_v1/pulled"
  rsync -a --exclude=__pycache__/ -e "$transport" "$remote:$study/full_model/measurement/" "$root/formal_pull/" >> "$root/logs/full_retrieve.log" 2>&1 || return $?
  rsync -a --exclude=__pycache__/ -e "$transport" "$remote:$study/candidate_counters_v1/" "$root/candidate_counters_v1/pulled/" >> "$root/logs/full_retrieve.log" 2>&1
}
review() {
  local status=0
  if [[ -f "$root/formal_pull/review/TACTIC_RAW_DATA_AUDITED.txt" ]]; then
    if [[ ! -e "$root/full_host_review" ]]; then
      "$project/.venv/bin/python" "$root/full_model/measurement_callers/modelopt_m4_full_study.py" --result "$root/formal_pull" --output "$root/full_host_review" > "$root/logs/full_host_audit.log" 2>&1 || status=1
    fi
    cmp "$root/formal_pull/review/summary.json" "$root/full_host_review/summary.json" || status=1
  else echo 'Formal comparison incomplete; retained data must be inspected before any repeat.' >&2; status=1; fi
  if [[ -f "$root/candidate_counters_v1/pulled/evidence_measurement/review/COUNTER_RAW_AUDITED.txt" ]]; then
    if [[ ! -e "$root/candidate_counters_v1/host_review" ]]; then
      "$project/.venv/bin/python" "$root/candidate_counters_v1/callers/modelopt_m4_candidate_counters.py" --result "$root/candidate_counters_v1/pulled/evidence_measurement" --output "$root/candidate_counters_v1/host_review" > "$root/logs/counter_host_audit.log" 2>&1 || status=1
    fi
    cmp "$root/candidate_counters_v1/pulled/evidence_measurement/review/summary.json" "$root/candidate_counters_v1/host_review/summary.json" || status=1
  else echo 'Candidate hardware incomplete; formal audit above is retained independently.' >&2; status=1; fi
  return "$status"
}
finish() {
  local status=$?;trap - EXIT
  if ! pull; then echo 'Retrieval incomplete; board raw retained.' >&2; [[ $status != 0 ]] || status=1
  elif ! review; then echo 'Audit incomplete; all successful raw remains retained.' >&2; [[ $status != 0 ]] || status=1; fi
  echo "Evidence retained: $root";exit "$status"
}
trap finish EXIT
echo 'Full-model16 B4 C1/C2 rounds and2 independent Profiles; then one candidate map and one C96 38metric/SASS report.'
echo 'C1 is primary. Enter Jetson sudo password only in this terminal; full logs are retained.'
ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -tt "$remote" "set -euo pipefail
cd /home/zhang/Jetson-VisDrone
test ! -e '$study/full_model/measurement'
test ! -e '$study/candidate_counters_v1/evidence_measurement'
export PYTHONDONTWRITEBYTECODE=1
export LD_PRELOAD='$preload'
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4
python3 '$study/full_model/measurement_callers/modelopt_m4_full_study.py' --project /home/zhang/Jetson-VisDrone --study '$study/full_model' --preflight-only > '$study/full_model/entry_full_preflight.stdout' 2> '$study/full_model/entry_full_preflight.stderr'
python3 '$study/candidate_counters_v1/callers/modelopt_m4_candidate_counters.py' --study '$study/candidate_counters_v1' --preflight-only > '$study/candidate_counters_v1/entry_counter_preflight.stdout' 2> '$study/candidate_counters_v1/entry_counter_preflight.stderr'
sudo -v
python3 -u '$study/full_model/measurement_callers/modelopt_m4_full_study.py' --project /home/zhang/Jetson-VisDrone --study '$study/full_model' 2>&1 | tee '$study/full_model/formal_session.log'
python3 -u '$study/candidate_counters_v1/callers/modelopt_m4_candidate_counters.py' --study '$study/candidate_counters_v1' 2>&1 | tee '$study/candidate_counters_v1/counter_session.log'
"
