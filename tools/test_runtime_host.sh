#!/usr/bin/env bash
# Compile isolated test doubles; production CMake never uses tests/fake_sdk.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/jetson_visdrone-runtime-test.XXXXXX")
trap 'rm -rf -- "$test_dir"' EXIT
cxx=${CXX:-g++}
flags=(-std=c++17 -Wall -Wextra -Werror -g
       -I"$project_dir/include" -I"$project_dir/tests/fake_sdk")
if [[ ${JETSON_VISDRONE_TEST_SANITIZERS:-0} == 1 ]]; then
    flags+=(-fsanitize=address,undefined -fno-omit-frame-pointer)
fi
sources=("$project_dir/runtime/buffer_pool.cpp" "$project_dir/runtime/tensorrt_executor.cpp"
         "$project_dir/tests/fake_sdk/execution_trace.cpp")
"$cxx" "${flags[@]}" "${sources[@]}" "$project_dir/tests/runtime_contract_test.cpp" -o "$test_dir/contracts"
printf 'Host-test fixture, not a real TensorRT engine' > "$test_dir/fixture.engine"
"$test_dir/contracts" "$test_dir/fixture.engine"
"$cxx" "${flags[@]}" "$project_dir/runtime/buffer_pool.cpp" \
    "$project_dir/tests/buffer_pool_external_test.cpp" -o "$test_dir/external_pool"
"$test_dir/external_pool"
"$cxx" "${flags[@]}" "${sources[@]}" "$project_dir/src/trt_raw.cpp" -o "$test_dir/trt_raw"
python3 - "$test_dir" "$project_dir" <<'PYTHON'
from array import array
import json
from pathlib import Path
import shutil
import subprocess
import sys

directory = Path(sys.argv[1])
array('f', [1, 2, 3, 4]).tofile((directory / 'input.bin').open('wb'))
base = [str(directory / 'trt_raw'), str(directory / 'fixture.engine'), str(directory / 'input.bin')]
outputs = []
for mode in ['pageable', 'pinned']:
    output = directory / f'{mode}.bin'
    run = subprocess.run(base + [str(output), '--warmup', '2', '--runs', '3', '--host-memory', mode],
                         capture_output=True, text=True, check=True)
    assert f'Host memory: {mode}' in run.stdout
    assert 'Warmup iterations: 2, measured iterations: 3' in run.stdout
    assert 'Latency summary (nearest-rank P50/P95):' in run.stdout
    assert 'CUDA event TensorRT interval:' in run.stdout
    assert output.read_bytes() == array('f', [3, 5, 7]).tobytes()
    outputs.append(output.read_bytes())
assert outputs[0] == outputs[1]
run = subprocess.run(base + [str(directory / 'single.bin')], capture_output=True, text=True, check=True)
assert 'Host memory: pageable' in run.stdout
assert 'Single-run CUDA event H2D:' in run.stdout
for args in [['--runs', '0'], ['--host-memory', 'invalid'], ['--runs', '1', '--runs', '2']]:
    run = subprocess.run(base + [str(directory / 'invalid.bin')] + args, capture_output=True, text=True)
    assert run.returncode == 1
(directory / 'short.bin').write_bytes(b'1234')
run = subprocess.run([base[0], base[1], str(directory / 'short.bin'), str(directory / 'invalid.bin')],
                     capture_output=True, text=True)
assert run.returncode == 2 and 'Input size does not match engine shape' in run.stderr
print('PASS: host simulation: CLI, output bytes, both memory modes and invalid arguments')

PYTHON
