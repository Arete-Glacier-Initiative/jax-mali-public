"""What the vs-MALI checks share: the reference data's location and the fixtures several read.

A fixture names MALI's run and case by their paths under the data roots.
"""

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any

REFERENCE_DIR = os.environ.get("JAXMALI_REFERENCE_DIR")


#: the law rows' fixtures, the production case's time-dependent pair: the row takes its fixture.
#: name -> the case (its root: `ref` JAXMALI_REFERENCE_DIR), MALI's per-step files and its start
#: state, and the coverage floors. `hist_08` is the production case as the row ran it; `hist08ae05`
#: is the production case under an annual thermal forcing, the record in force at each step the
#: rule's
ISMIP6_LAW_FIXTURES: "dict[str, Any]" = {
    "hist_08": dict(
        case=("ref", "production/hist_08"),
        flux=("ref", "production/hist_08/output/mali_full/output_flux_*.nc"),
        state0=("ref", "production/hist_08/output/mali_full/output_state_2000.nc"),
        min_basins=10,
        min_active=10_000,
    ),
    "hist08ae05": dict(
        case=("ref", "production/hist_08_2y_ae05"),
        flux=("ref", "production/hist_08_2y_ae05/output/output_flux_all_timesteps_*.nc"),
        state0=("ref", "production/hist_08_2y_ae05/output/output_state_2000.nc"),
        min_basins=10,
        min_active=10_000,
    ),
}
