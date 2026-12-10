#!/usr/bin/env bash
# Run a batch of COMPASS reference cases (run_case.sh) and harvest each into a bundle
# (harvest_bundle.py), which records the build's image and commits from settings.sh. Run inside the
# reference's container as `runner`; the script finds its siblings through its own path.
#
# Usage:
#   run_batch.sh <cases.tsv> [work_root] [bundle_root] [results_jsonl]
#
# The roots default to settings.sh's MALI_REFERENCE_WORK_ROOT and MALI_REFERENCE_BUNDLE_ROOT.
# cases.tsv columns (tab-separated; lines starting '#' and blank lines skipped): bundle_name, COMPASS
# test path, then optional namelist KEY=VALUE patches (space-separated, the rest of the line).

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=settings.sh
source "$SCRIPT_DIR/settings.sh"

CASES_TSV="$1"
WORK_ROOT="${2:-$MALI_REFERENCE_WORK_ROOT}"
BUNDLE_ROOT="${3:-$MALI_REFERENCE_BUNDLE_ROOT}"
RESULTS="${4:-$(dirname "$BUNDLE_ROOT")/batch_results.jsonl}"

mkdir -p "$WORK_ROOT" "$BUNDLE_ROOT"

# The case list is read on fd 3, not stdin: compass and mpirun inside the loop would otherwise read
# the rest of the list from stdin, and the loop would stop after one case without an error.
while IFS=$'\t' read -r -u 3 bundle_name test_path patches; do
    [ -z "$bundle_name" ] && continue
    case "$bundle_name" in \#*) continue ;; esac

    work_dir="$WORK_ROOT/$bundle_name"
    echo "=== $bundle_name ($test_path) ==="
    status="pass"
    # shellcheck disable=SC2086
    if ! bash "$SCRIPT_DIR/run_case.sh" "$test_path" "$work_dir" $patches </dev/null; then
        status="fail"
    fi
    python3 "$SCRIPT_DIR/harvest_bundle.py" \
        --work-dir "$work_dir" --test-path "$test_path" \
        --bundle-dir "$BUNDLE_ROOT/$bundle_name" --status "$status" </dev/null
    printf '{"bundle": "%s", "test_path": "%s", "status": "%s"}\n' \
        "$bundle_name" "$test_path" "$status" >>"$RESULTS"
done 3<"$CASES_TSV"
