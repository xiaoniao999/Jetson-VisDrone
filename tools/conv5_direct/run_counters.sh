#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  '') [[ $# == 0 && -t 0 ]] || { echo 'Run in an interactive terminal for Jetson sudo.' >&2; exit 2; } ;;
  --preflight-only) [[ $# == 1 ]] || exit 2 ;;
  *) echo 'Usage: run_counters.sh [--preflight-only]' >&2; exit 2 ;;
esac
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(cd -- "$root/../.." && pwd)
"$project/.venv/bin/python" - "$root" <<'PY'
from pathlib import Path
import hashlib,json,sys
r=Path(sys.argv[1]);m=json.loads((r/'COUNTERS_READY.json').read_text())
for n,h in m['host_files'].items():assert hashlib.sha256((r/n).read_bytes()).hexdigest()==h,n
assert not(r/'counters_pull/COMPLETE.json').exists(),'Already completed; do not restart'
print('Host counter entry verified')
PY
remote=zhang@192.168.50.2
study=/home/zhang/Jetson-VisDrone/outputs/modelopt_conv5_direct_20261031_v1
transport='ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes'
ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes "$remote" "PYTHONDONTWRITEBYTECODE=1 python3 '$study/counters_input/counters.py' --study '$study' --preflight-only"
if [[ "${1:-}" == --preflight-only ]]; then exit 0; fi
mkdir -p "$root/logs"
finish() {
  local status=$?; trap - EXIT
  mkdir -p "$root/counters_pull"
  if ! rsync -a --exclude=__pycache__/ -e "$transport" "$remote:$study/counters/" "$root/counters_pull/" >> "$root/logs/counter_retrieve.log" 2>&1; then
    echo 'Retrieval incomplete; board artifacts retained.' >&2; [[ $status != 0 ]] || status=1
  fi
  echo "Counter evidence: $root/counters_pull"
  exit "$status"
}
trap finish EXIT
echo 'Two bounded model.5 NCU reports; original and direct-window kernels. No model replacement.'
echo 'Enter Jetson sudo password only in this terminal. Do not run this entry twice.'
ssh -F /dev/null -S /tmp/jetson-visdrone-modelopt.sock -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -tt "$remote" "set -euo pipefail
test ! -e '$study/counters'
sudo -v
PYTHONDONTWRITEBYTECODE=1 python3 -u '$study/counters_input/counters.py' --study '$study' 2>&1 | tee '$study/counter_session.log'
"
