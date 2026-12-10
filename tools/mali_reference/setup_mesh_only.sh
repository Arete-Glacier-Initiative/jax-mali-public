#!/usr/bin/env bash
# Run only `compass setup` for a test case (no solve) and harvest it, for a case whose solve needs
# more ranks than the box has. For a mesh generated during the run step rather than at setup
# (Humboldt, Thwaites; unlike Greenland), COMPASS gates step resources before any step body runs,
# so this harvests the configuration only, with no mesh: read the bundle's manifest notes before
# assuming a mesh_only bundle holds one.
#
# Usage: setup_mesh_only.sh <compass_test_path> <work_dir> <bundle_dir> <notes>

set -eo pipefail

TEST_PATH="$1"
WORK_DIR="$2"
BUNDLE_DIR="$3"
NOTES="${4:-mesh only; solve not run}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=settings.sh
source "$SCRIPT_DIR/settings.sh"
# shellcheck disable=SC1090
source "$MALI_REFERENCE_CONDA"
conda activate "$MALI_REFERENCE_COMPASS_ENV"

rm -rf "$WORK_DIR"
compass setup -t "$TEST_PATH" -w "$WORK_DIR" -f "$MALI_REFERENCE_COMPASS_CFG"

python3 "$SCRIPT_DIR/harvest_bundle.py" \
    --work-dir "$WORK_DIR" --test-path "$TEST_PATH" \
    --bundle-dir "$BUNDLE_DIR" --status mesh_only --notes "$NOTES"
