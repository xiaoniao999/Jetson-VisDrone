#!/usr/bin/env bash
# Pure C++ sequence contracts; no OpenCV, CUDA or TensorRT required.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd -- "$project_dir"
test_dir=$(mktemp -d "${TMPDIR:-/tmp}/jetson_visdrone-image-sequence-test.XXXXXX")
trap 'rm -rf -- "$test_dir"' EXIT
"${CXX:-g++}" -std=c++17 -Wall -Wextra -Werror -I src \
    tests/image_sequence_test.cpp -o "$test_dir/contracts"
"$test_dir/contracts"
