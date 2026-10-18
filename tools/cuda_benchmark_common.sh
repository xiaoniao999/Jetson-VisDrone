#!/usr/bin/env bash
# Shared helpers for the CUDA benchmark and diagnostic profile wrappers.
# Source this file from a script that enables set -euo pipefail.

cuda_require_commands() {
    local tool
    for tool in "$@"; do
        command -v "$tool" >/dev/null || {
            printf 'Required command not found: %s\n' "$tool" >&2
            return 1
        }
    done
}

cuda_write_command() {
    local output=$1
    shift
    { printf '%q ' "$@"; printf '\n'; } > "$output"
}

cuda_profile_preflight() {
    local directory=$1 status=0 report
    mkdir -p -- "$directory"
    nsys --version > "$directory/nsys_version.txt" 2>&1
    # Some Nsight releases return nonzero even when help lists valid reports.
    nsys stats --help-reports > "$directory/available_reports.txt" 2>&1 || status=$?
    printf '%s\n' "$status" > "$directory/report_list_exit_status.txt"
    for report in cuda_api_sum cuda_gpu_kern_sum cuda_gpu_mem_time_sum cuda_gpu_trace; do
        if ! grep -qw "$report" "$directory/available_reports.txt"; then
            printf 'Nsight report unavailable: %s; see %s/available_reports.txt\n' \
                "$report" "$directory" >&2
            return 1
        fi
    done
}

cuda_check_profile_csv() {
    python3 - "$1" <<'PY'
import csv
import math
from pathlib import Path
import sys

directory = Path(sys.argv[1])
for backend in ('cpu', 'cuda'):
    for report in ('cuda_api_sum', 'cuda_gpu_kern_sum', 'cuda_gpu_mem_time_sum',
                   'cuda_gpu_trace'):
        path = directory / backend / (report + '.csv')
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        meaningful = []
        for row in rows:
            numbers = []
            for value in row.values():
                try:
                    numbers.append(float(value))
                except (TypeError, ValueError):
                    pass
            if any(math.isfinite(number) and number > 0 for number in numbers):
                meaningful.append(row)
        if not meaningful:
            raise SystemExit(f'No CUDA data rows in {path}')
        text = path.read_text()
        if report == 'cuda_api_sum' and 'cudaMemcpyAsync' not in text:
            raise SystemExit(f'No asynchronous transfer API records in {path}')
        if backend == 'cuda' and report == 'cuda_gpu_kern_sum' and 'preprocessKernel' not in text:
            raise SystemExit(f'CUDA preprocessing kernel not found in {path}')
print('PASS: CUDA API, kernel, memory and timeline data rows verified for both backends.')
PY
}
