#!/usr/bin/env bash
# Run MALI on a staged case directory (a namelist.landice, streams.landice and the files they
# name, e.g. one COMPASS staged or a fixture script wrote) at the build settings.sh selects.
#
# Run inside the build's container as `runner`, e.g.
#   docker exec -u runner <container> bash -lc 'MALI_REFERENCE_BUILD=ff9d3cc150 run_staged.sh ...'
#
# Usage:
#   run_staged.sh <run_dir> <ranks>
#
# With more than one rank the run directory must hold graph.info.part.<ranks> (MALI's block
# decomposition); with one, MALI needs none (the README gives the memory each case needs). Writes
# the run's provenance (mali_reference.json: the build, image digest, MALI commit, recipe and
# pins) and the model's logs in the run directory, prints MALI_EXIT_CODE, and exits with the model's exit code. The caller passes the
# running container's image ID as MALI_REFERENCE_DIGEST.

set -eo pipefail

RUN_DIR="${1:?run dir}"
RANKS="${2:?ranks}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck source=settings.sh
source "$SCRIPT_DIR/settings.sh"
mali_reference_check_build

if [ "$RANKS" -gt 1 ] && [ ! -s "$RUN_DIR/graph.info.part.$RANKS" ]; then
    echo "run_staged.sh: $RUN_DIR has no graph.info.part.$RANKS for $RANKS ranks" >&2
    exit 2
fi

# One I/O task at stride 1 at any rank count, as the backend the banks were first made with set it:
# MALI refuses a stride past the run's ranks, and the I/O layout changes no value written.
nml="$RUN_DIR/namelist.landice"
sed -i -E 's/^(\s*config_pio_num_iotasks\s*=).*/\1 1/; s/^(\s*config_pio_stride\s*=).*/\1 1/' "$nml"
for name in config_pio_num_iotasks config_pio_stride; do
    grep -Eq "^\s*${name}\s*=\s*1\s*$" "$nml" || sed -i -E "s/^&io\s*$/&\n    ${name} = 1/" "$nml"
done

mali_reference_provenance > "$RUN_DIR/mali_reference.json"
cd "$RUN_DIR"
ulimit -s unlimited
export OMPI_MCA_hwloc_base_use_hwthreads_as_cpus=1 OMP_NUM_THREADS=1
set +e
mpirun -np "$RANKS" "$MALI_REFERENCE_MODEL"
status=$?
set -e
echo "MALI_EXIT_CODE=${status}"
exit "$status"
