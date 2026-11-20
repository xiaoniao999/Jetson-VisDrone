#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
viewer="/opt/nvidia/nsight-systems/2026.6.1/host-linux-x64/nsys-ui"
default_report="$project_root/outputs/video_h2d_overlap_20261104_v1/board/comparison/overlap_trace/execution.nsys-rep"

# Convenience report shortcut; desktop launchers use the system installation.
if [[ ! -x "$viewer" ]]; then
    printf 'Nsight Systems is not installed. See docs/reports/video-profiling-viewer.md\n' >&2
    exit 1
fi

if (( $# == 0 )); then
    set -- "$default_report"
fi

exec "$viewer" "$@"
