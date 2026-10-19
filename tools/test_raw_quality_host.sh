#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
temporary=$(mktemp -d "${TMPDIR:-/tmp}/visdrone-raw-quality.XXXXXX")
trap 'rm -rf -- "$temporary"' EXIT
"${CXX:-g++}" -std=c++17 -Wall -Wextra -Werror -Isrc tests/raw_quality_output_test.cpp -o "$temporary/test"
"$temporary/test" "$temporary/export"
"${PYTHON:-$PWD/.venv/bin/python}" - "$temporary/export" <<'PY'
import json
from pathlib import Path
import sys
sys.path.insert(0, 'tools')
from trt_quality import geometry
directory = Path(sys.argv[1])
actual = json.loads((directory / 'raw.json').read_text())
assert actual == dict(geometry(1000, 501), dtype='float32_le', shape=[1, 15, 8400], nms_applied=False)
print('PASS: C++ raw geometry/metadata accepted by host quality workflow; no GPU execution')
PY
