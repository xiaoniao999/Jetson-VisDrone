#!/usr/bin/env bash
# Unit/contract/fake-workflow coverage only, never real GPU acceptance.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export PYTHON=${PYTHON:-$PWD/.venv/bin/python}
bash tools/test_runtime_host.sh
bash tools/test_vision_host.sh
bash tools/test_image_sequence_host.sh
bash tools/test_cuda_preprocess_host.sh
bash tools/test_raw_quality_host.sh
"$PYTHON" -m unittest discover -s tests -p '*_test.py'
