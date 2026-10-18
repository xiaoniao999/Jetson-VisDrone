#!/usr/bin/env bash
# Explicit, lease-protected reset of this repository's published branch/tag history.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $# -gt 1 || ( $# == 1 && "$1" != --apply ) ]]; then
    echo 'Usage: bash tools/reset_github_history.sh [--apply]' >&2
    exit 2
fi
expected_url=https://github.com/xiaoniao999/Jetson-VisDrone.git
[[ "$(git remote get-url origin)" == "$expected_url" &&
   "$(git remote get-url --push --all origin)" == "$expected_url" ]] || {
    echo 'Refusing to reset an unexpected origin repository.' >&2; exit 1;
}
[[ "$(git branch --show-current)" == main && "$(git rev-list --all --count)" == 1 ]] || {
    echo 'Expected the new single-root main history before publishing.' >&2; exit 1;
}
[[ -z "$(git status --porcelain)" ]] || {
    echo 'Commit or resolve working-tree changes before resetting the remote.' >&2; exit 1;
}
head_info=$(git ls-remote --symref origin HEAD)
default_ref=$(printf '%s\n' "$head_info" | awk '$1 == "ref:" {print $2}')
if [[ -n "$default_ref" && "$default_ref" != refs/heads/main ]]; then
    echo 'Set the GitHub default branch to main before removing the old default branch.' >&2
    exit 1
fi
snapshot=$(git ls-remote --heads --tags origin)
leases=()
refspecs=(HEAD:refs/heads/main)
old_main=
while read -r sha ref; do
    [[ -n "$ref" && "$ref" != *'^{}' ]] || continue
    [[ "$ref" == refs/heads/* || "$ref" == refs/tags/* ]] || {
        echo 'Unexpected ref in remote snapshot' >&2; exit 1;
    }
    if [[ "$ref" == refs/heads/main ]]; then
        old_main=$sha
    else
        leases+=("--force-with-lease=$ref:$sha")
        refspecs+=(":$ref")
    fi
done <<< "$snapshot"
leases+=("--force-with-lease=refs/heads/main:$old_main")
echo "Repository: $expected_url"
echo "New root: $(git rev-parse HEAD)"
printf 'Current remote branch/tag refs:\n%s\n' "$snapshot"
printf 'Proposed refspec: %s\n' "${refspecs[@]}"
if [[ ${1:-} != --apply ]]; then
    echo 'PREVIEW ONLY. --apply will overwrite main and delete the listed old branches/tags.'
    exit 0
fi
git push --atomic "${leases[@]}" origin "${refspecs[@]}"
after=$(git ls-remote --heads --tags origin)
expected="$(git rev-parse HEAD)"$'\trefs/heads/main'
[[ "$after" == "$expected" ]] || {
    echo 'Remote changed, but final refs differ from the expected sole main; inspect manually.' >&2
    exit 1
}
git config branch.main.remote origin
git config branch.main.merge refs/heads/main
echo 'PASS: published branches/tags contain only the new root main.'
echo 'This does not erase GitHub PR refs, caches, forks or other clones.'
