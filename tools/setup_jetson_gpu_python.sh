#!/usr/bin/env bash
# Run on the Jetson after reviewing the plan. Default mode changes nothing.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:---plan}
previous=
usage='Usage: bash tools/setup_jetson_gpu_python.sh [--plan|--install|--resume PREVIOUS_OUTPUT]'
if [[ "$mode" == --resume ]]; then
    [[ $# -eq 2 ]] || { echo "$usage" >&2; exit 2; }
    previous=$2
else
    [[ $# -le 1 ]] || { echo "$usage" >&2; exit 2; }
fi
case "$mode" in
    --plan)
        cat "$project/tools/jetson_gpu_python.json"
        printf '\nInstallation target: %s\n' "${JETSON_GPU_VENV_DIR:-$HOME/.venvs/jetson-visdrone-gpu}"
        echo 'Only --install creates the environment. Missing ensurepip requires apt python3.12-venv.'
        echo 'JETSON_PYPI_INDEX=auto probes official PyPI and three mirrors; --resume reuses a verified partial venv.'
        echo 'GPU primitive checks must pass; this does not certify model correctness or benchmark speed.'
        exit 0 ;;
    --install|--resume) ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
[[ $EUID -ne 0 ]] || { echo 'Run as the regular Jetson user; sudo is only used for apt if needed.' >&2; exit 2; }
unset PYTHONHOME PYTHONPATH
export PYTHONNOUSERSITE=1
system_python=/usr/bin/python3
"$system_python" - <<'PY'
import platform, sys
from pathlib import Path
assert platform.machine() == 'aarch64', 'Install is restricted to the diagnosed ARM64 Jetson'
assert sys.version_info[:2] == (3, 12), 'Expected system Python 3.12'
assert 'VERSION_ID="24.04"' in Path('/etc/os-release').read_text(), 'Expected Ubuntu 24.04'
l4t = Path('/etc/nv_tegra_release').read_text()
assert '# R39 (release), REVISION: 2.1,' in l4t, 'Expected diagnosed L4T 39.2.1; review other versions first'
PY
venv_dir=${JETSON_GPU_VENV_DIR:-$HOME/.venvs/jetson-visdrone-gpu}
[[ "$venv_dir" == /* && ! -L "$venv_dir" ]] || { echo 'Use an absolute venv path without a directory symlink.' >&2; exit 2; }
case "$venv_dir/" in "$project/"*) echo 'Keep the GPU venv outside the project sync directory.' >&2; exit 2 ;; esac
if [[ "$mode" == --resume ]]; then
    [[ "$previous" == /* ]] || previous="$project/$previous"
    "$system_python" "$project/tools/jetson_gpu_install_support.py" check-resume \
        --project "$project" --venv "$venv_dir" --previous "$previous"
else
    [[ ! -e "$venv_dir" ]] || { echo 'Existing venv preserved; use --resume with its prior installation evidence.' >&2; exit 2; }
fi
mkdir -p "$project/outputs"
output=$(mktemp -d "$project/outputs/jetson_gpu_python_XXXXXXXX")
exec > >(tee "$output/install.log") 2>&1
trap 'code=$?; printf "FAIL at line %s (exit %s); preserve %s and %s\n" "$LINENO" "$code" "$output" "$venv_dir"; exit "$code"' ERR
echo "Evidence: $output"
cp "$project/tools/jetson_gpu_python.json" "$project/tools/check_jetson_gpu_python.py" \
    "$project/tools/setup_jetson_gpu_python.sh" "$project/tools/jetson_gpu_install_support.py" "$output/"
if [[ "$mode" == --resume ]]; then printf '%s\n' "$previous" > "$output/resume_from.txt"; fi
"$system_python" - "$output" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
contract = json.loads((out / 'jetson_gpu_python.json').read_text())
(out / 'constraints.txt').write_text(''.join(f'{name}=={version}\n' for name, version in contract['packages'].items()))
(out / 'gpu_wheels.txt').write_text(''.join(f'{wheel["url"]}#sha256={wheel["sha256"]}\n' for wheel in contract['wheels']))
PY
echo '[1/5] Prepare the isolated environment and download route'
if [[ "$mode" == --install ]]; then
    if ! "$system_python" -c 'import ensurepip' >/dev/null 2>&1; then
        sudo apt-get update
        sudo apt-get install --no-install-recommends python3.12-venv
    fi
    "$system_python" -m venv "$venv_dir"
else
    echo "Reusing partial venv: $venv_dir"
fi
pypi_index=${JETSON_PYPI_INDEX:-https://pypi.org/simple}
if [[ "$pypi_index" == auto ]]; then
    "$system_python" "$output/jetson_gpu_install_support.py" select-mirror --output "$output/mirror_selection.json"
    pypi_index=$("$system_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_index"])' "$output/mirror_selection.json")
fi
case "$pypi_index" in
    https://pypi.org/simple|https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple|https://mirrors.aliyun.com/pypi/simple|https://repo.huaweicloud.com/repository/pypi/simple) ;;
    *) echo 'Unsupported index; use auto or one of the four checked HTTPS indexes.' >&2; exit 2 ;;
esac
printf '%s\n' "$pypi_index" > "$output/pypi_index.txt"
echo "Download index: $pypi_index (pinned torch/torchvision URLs remain official)"
python="$venv_dir/bin/python"
pip_run() {
    env -u PIP_EXTRA_INDEX_URL -u PIP_FIND_LINKS -u PIP_NO_INDEX \
        PIP_CONFIG_FILE=/dev/null "$python" -m pip --disable-pip-version-check \
        --no-input "$@"
}
echo '[2/5] Install pinned official GPU wheels and their binary dependencies'
pip_run install --index-url "$pypi_index" --only-binary=:all: \
    --constraint "$output/constraints.txt" --requirement "$output/gpu_wheels.txt" \
    'numpy==2.5.2' --report "$output/gpu_install_report.json"
echo '[3/5] Execute GPU arithmetic, FP32 matmul/convolution and torchvision NMS'
"$python" "$output/check_jetson_gpu_python.py" --output "$output/gpu_core.json"
echo '[4/5] Install the frozen Python detection dependencies, then verify again'
pip_run install --index-url "$pypi_index" --only-binary=:all: \
    --constraint "$output/constraints.txt" 'opencv-python==4.11.0.86' 'ultralytics==8.4.163' \
    --report "$output/detector_install_report.json"
pip_run check
pip_run freeze > "$output/requirements.freeze.txt"
"$python" "$output/check_jetson_gpu_python.py" --output "$output/gpu_final.json"
YOLO_AUTOINSTALL=false YOLO_CONFIG_DIR="$output/ultralytics_config" \
    "$python" "$project/tools/benchmark_python.py" check > "$output/benchmark_dependencies.json"
echo '[5/5] PASS: isolated Python environment and actual GPU primitive checks'
printf '%s\n' "$python" > "$output/python_path.txt"
printf 'PASS: dependencies and actual GPU primitives; detection-model smoke and speed remain pending.\n' \
    > "$output/ENVIRONMENT_READY.txt"
printf 'JETSON_PYTHON=%q\n' "$python"
printf 'Evidence: %s\n' "$output"
