#!/usr/bin/env bash
# Set up and run one COMPASS land-ice test case in the reference's container (settings.sh), with
# four changes applied uniformly:
#
#   - OMPI_MCA_hwloc_base_use_hwthreads_as_cpus=1: Open MPI counts physical cores, not logical
#     CPUs, so mpirun undercounts slots on a box with hyperthreads. Harmless where not needed.
#   - config_AM_globalStats_enable on in every generated namelist.landice, with the streams block it
#     needs (patch_streams.py). It writes volume, area and flux time series, and
#     albanyVelocityError, into globalStats.nc.
#   - the output stream topped up to the variables the gates read (patch_streams.py).
#   - [parallel] cores_per_node injected into a derived copy of COMPASS's configuration. The
#     mismipplus family sizes its steps from cell count and reads that option directly (COMPASS
#     .../mismipplus/tasks.py), and the container's configuration does not set it, so `compass
#     setup` dies with NoOptionError. Every other land-ice family declares fixed ntasks.
#
# Run inside the container as `runner`, e.g.
#   docker exec -u runner <container> bash -lc '... run_case.sh ...'
#
# Usage:
#   run_case.sh <compass_test_path> <work_dir> [KEY=VALUE ...]
#
# KEY=VALUE pairs patch namelist.landice after the globalStats patch. Write the value exactly as it
# should appear after `=` in the file, in Fortran quoting ('fct' for a string): it is not
# reinterpreted by the shell, so an extra quote layer becomes literal characters, which MPAS may
# parse as a different value and fall through to another code path without an error. Grep the
# run's log for the option to confirm the value MALI parsed. output_interval=VALUE patches the
# output stream's interval instead.
#
# Exits with COMPASS's own exit code (0 = pass).

set -eo pipefail
# no `-u`: the COMPASS conda environment's activation hooks read unbound variables

TEST_PATH="$1"
shift
WORK_DIR="$1"
shift
PATCHES=("$@")
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# shellcheck source=settings.sh
source "$SCRIPT_DIR/settings.sh"
mali_reference_check_build
# shellcheck disable=SC1090
source "$MALI_REFERENCE_CONDA"
conda activate "$MALI_REFERENCE_COMPASS_ENV"

rm -rf "$WORK_DIR"

# The derived configuration: COMPASS's, plus cores_per_node, inserted after the [parallel] header
# so it lands in that section whatever the section order, without a duplicate-section error.
CFG="$(mktemp /tmp/compass-cfg-XXXXXX.cfg)"
trap 'rm -f "$CFG"' EXIT
cp "$MALI_REFERENCE_COMPASS_CFG" "$CFG"
grep -qE '^[[:space:]]*cores_per_node[[:space:]]*=' "$CFG" ||
    sed -i "/^\[parallel\]/a cores_per_node = $(nproc)" "$CFG"

compass setup -t "$TEST_PATH" -w "$WORK_DIR" -f "$CFG"

find "$WORK_DIR" -name namelist.landice -exec \
    sed -i "s/config_AM_globalStats_enable = .false./config_AM_globalStats_enable = .true./" {} +
find "$WORK_DIR" -name streams.landice -exec \
    python3 "$SCRIPT_DIR/patch_streams.py" {} +

for kv in ${PATCHES[@]+"${PATCHES[@]}"}; do
    key="${kv%%=*}"
    val="${kv#*=}"
    if [ "$key" = "output_interval" ]; then
        find "$WORK_DIR" -name streams.landice -exec \
            python3 "$SCRIPT_DIR/patch_streams.py" --output-interval="$val" {} +
        continue
    fi
    find "$WORK_DIR" -name namelist.landice -exec \
        sed -i -E "s/^([[:space:]]*${key}[[:space:]]*=).*/\1 ${val}/" {} +
done

cd "$WORK_DIR"
export OMPI_MCA_hwloc_base_use_hwthreads_as_cpus=1
set +e
compass run
status=$?
set -e
echo "COMPASS_EXIT_CODE=${status}"
exit "$status"
