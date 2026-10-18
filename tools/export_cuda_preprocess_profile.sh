#!/usr/bin/env bash
# Re-export existing CPU/CUDA image profiles without rerunning inference.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
source "$project_dir/tools/cuda_benchmark_common.sh"
if [[ $# != 1 ]]; then
    echo 'Usage: bash tools/export_cuda_preprocess_profile.sh PROFILE_DIRECTORY' >&2
    exit 2
fi
result_dir=$(cd -- "$1" && pwd)
trap 'printf "CUDA profile export failed at line %s; retained results: %s\n" "$LINENO" "$result_dir" >&2' ERR
# This marker describes the latest export attempt. Preserve captured reports.
rm -f -- "$result_dir/COMPLETE.txt"
if [[ "$(basename -- "$result_dir")" == profiles && -f "$result_dir/../PERFORMANCE_COMPLETE.txt" ]]; then
    # A failed retry must not leave the enclosing full-batch success marker stale.
    rm -f -- "$result_dir/../COMPLETE.txt"
fi
cuda_require_commands nsys python3 sha256sum
for backend in cpu cuda; do
    [[ -s "$result_dir/$backend/timeline.nsys-rep" ]] || {
        echo "Missing profile: $result_dir/$backend/timeline.nsys-rep" >&2
        exit 1
    }
done
cuda_profile_preflight "$result_dir/export_preflight"
reports=(cuda_api_sum cuda_gpu_kern_sum cuda_gpu_mem_time_sum cuda_gpu_trace)
for backend in cpu cuda; do
    case_dir="$result_dir/$backend"
    stats_input="$case_dir/timeline.nsys-rep"
    sqlite="$case_dir/timeline.sqlite"
    : > "$case_dir/export_commands.txt"
    for report in "${reports[@]}"; do
        command=(nsys stats --quiet --report "$report" --format csv)
        if [[ "$stats_input" == "$case_dir/timeline.nsys-rep" ]]; then
            # Export once with a forced refresh; subsequent reports read SQLite.
            command+=(--force-export=true --sqlite "$sqlite")
        fi
        command+=("$stats_input")
        { printf '%q ' "${command[@]}"; printf '\n'; } >> "$case_dir/export_commands.txt"
        echo "Exporting $backend: $report"
        "${command[@]}" > "$case_dir/$report.csv" 2> "$case_dir/$report.errors.txt"
        [[ -s "$sqlite" ]] || { echo "SQLite export missing: $sqlite" >&2; exit 1; }
        stats_input="$sqlite"
    done
done
cuda_check_profile_csv "$result_dir" | tee "$result_dir/export_check.txt"
sha256sum "$result_dir/"{cpu,cuda}/timeline.nsys-rep > "$result_dir/profile.sha256"
printf 'PASS: CPU/CUDA profiles exported and required CUDA records verified; profiler timings are diagnostic.\n' \
    | tee "$result_dir/COMPLETE.txt"
