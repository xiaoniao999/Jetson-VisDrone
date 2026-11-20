#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
viewer="/opt/nvidia/nsight-compute/2026.4.0/ncu-ui"
default_report="$project_root/outputs/model5_full_20261106_v1/model5_full_20261106.ncu-rep"

# Convenience report shortcut; desktop launchers use the system installation.
if [[ ! -x "$viewer" ]]; then
    printf 'Nsight Compute is not installed. See docs/reports/video-profiling-viewer.md\n' >&2
    exit 1
fi

if (( $# == 0 )); then
    set -- "$default_report"
fi

exec "$viewer" "$@"
