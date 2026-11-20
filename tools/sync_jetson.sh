#!/usr/bin/env bash
# Synchronize project sources to Jetson or bring its experiment outputs back.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: tools/sync_jetson.sh push|pull USER@JETSON_HOST [--dry-run]

Environment:
  JETSON_PROJECT_DIR  Remote project directory (default: Jetson-VisDrone in the remote login directory)

push  Copy project sources, ONNX and VisDrone validation bundle to Jetson.
pull  Copy files in the remote outputs/ directory to local outputs/jetson/.

The script never deletes files on either machine. Run with --dry-run to preview.
EOF
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
    usage >&2
    exit 2
fi

action=$1
remote=$2
dry_run=${3:-}
remote_dir=${JETSON_PROJECT_DIR:-Jetson-VisDrone}
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

if [[ "$action" != push && "$action" != pull ]]; then
    usage >&2
    exit 2
fi
if [[ -n "$dry_run" && "$dry_run" != --dry-run ]]; then
    usage >&2
    exit 2
fi
if [[ ! "$remote" =~ ^[A-Za-z0-9_][A-Za-z0-9_.-]*(@[A-Za-z0-9_][A-Za-z0-9_.-]*)?$ ]]; then
    echo "Invalid Jetson host: $remote" >&2
    exit 2
fi
if [[ ( "$remote_dir" != /* && "$remote_dir" != Jetson-VisDrone ) || "$remote_dir" =~ [^A-Za-z0-9_./-] ]]; then
    echo "JETSON_PROJECT_DIR must be Jetson-VisDrone or a simple absolute path" >&2
    exit 2
fi

rsync_args=(-av --no-owner --no-group)
if [[ "$dry_run" == --dry-run ]]; then
    rsync_args+=(--dry-run)
fi

if [[ "$action" == push ]]; then
    if [[ "$dry_run" != --dry-run ]]; then
        ssh "$remote" "mkdir -p -- '$remote_dir/outputs'"
    fi
    rsync "${rsync_args[@]}" \
        --include='/outputs/' \
        --include='/outputs/image_inputs/***' \
        --exclude='/outputs/***' \
        --exclude='/.venv/***' \
        --exclude='/build*/***' \
        --exclude='/runs/***' \
        --exclude='/.git/***' \
        --exclude='/.local/***' \
        --exclude='/.vscode/***' \
        --exclude='__pycache__/' \
        --exclude='*.engine' \
        --exclude='*.pt' \
        "$project_dir/" "$remote:$remote_dir/"
else
    local_outputs="$project_dir/outputs/jetson"
    if [[ "$dry_run" != --dry-run ]]; then
        mkdir -p -- "$local_outputs"
    fi
    rsync "${rsync_args[@]}" \
        "$remote:$remote_dir/outputs/" "$local_outputs/"
fi
