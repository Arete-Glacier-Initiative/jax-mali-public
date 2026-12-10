"""MALI's input file read into the data the composed model starts from.

`model.compose_from_config` takes the namelist's choices and the data they require, and this module
reads that data from an MPAS landice input file. The field names, layouts and units on that file are
MALI's conventions, so the reader is the adapter's, as `output.py` is for MALI's outputs.

It reads the state, geometry and boundary fields: what the model starts from and the thermal
solve's boundary conditions. The mesh is `jaxmali.mesh.io.load_mpas_mesh`'s. The SMB is the forcing
layer's (`jaxmali.forcing.smb.smb_from_file`, `jaxmali.forcing.smb.smb_ice_equivalent` and the
providers), and the ISMIP6 ocean forcing is `jaxmali.forcing.thermal`'s, so that no law is written
twice.

The contract is the composer's, one level down: a field the configuration demands and the file lacks
raises, naming both, never a silent zero. A field the configuration does not demand is not required
(a `None` slot), so the same reader serves every configuration.
"""

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    import netCDF4

    from jaxmali.core.config import Config


class ModelInputs(NamedTuple):
    """The composed model's inputs from its input file, in the model's conventions.

    Layered fields are (n_levels, n_cells), surface first, in the SI and MALI units the file
    carries.
    """

    bed_topography: np.ndarray  # (C,) m
    thickness: np.ndarray  # (C,) m — state0.H, and restore's target
    layer_fractions: np.ndarray  # (L,) layerThicknessFractions
    temperature: "np.ndarray | None"  # (L, C) K, surface-first, when present
    calving_mask: "np.ndarray | None"  # (C,) bool — required iff apply_calving_mask
    surface_air_temperature: "np.ndarray | None"  # (C,) K — required iff source='file'
    basal_heat_flux: "np.ndarray | None"  # (C,) W m^-2 — required iff source='file'


def _demand(g: "netCDF4.Dataset", var: str, option: str) -> np.ndarray:
    if var not in g.variables:
        raise NotImplementedError(
            f"{option} demands the input field {var!r} and "
            f"{g.filepath()} does not carry it — a composed run without it "
            "would silently substitute nothing for a configured input"
        )
    return np.asarray(g[var][:]).squeeze()


def model_inputs(grid_path: str, config: "Config") -> ModelInputs:
    """Read the composed model's inputs from an MPAS landice input file.

    Demands the fields the configuration's choices require, each refusal naming the field and the
    option, and reads the optional ones where present. Record 0 is the input state: a file with a
    Time axis is squeezed, and a file with several records is a forcing file, which `forcing/`
    reads.

    Args:
        grid_path: The input file.
        config: The case's configuration.

    Returns:
        The inputs, each optional one `None` where the configuration does not demand it and the file
        does not carry it.

    Raises:
        NotImplementedError: Where the configuration demands a field the file does not carry.
    """
    import netCDF4

    with netCDF4.Dataset(grid_path) as g:
        bed = np.asarray(g["bedTopography"][:]).squeeze().astype(np.float64)
        thk = np.asarray(g["thickness"][:]).squeeze().astype(np.float64)
        frac = np.asarray(g["layerThicknessFractions"][:]).astype(np.float64)

        temperature = None
        if "temperature" in g.variables:
            # file layout (Time, nCells, nVertLevels) -> ours (L, C), surface-first
            temperature = np.asarray(g["temperature"][:]).squeeze().astype(np.float64).T

        calving_mask = None
        if config.apply_calving_mask:
            calving_mask = _demand(g, "calvingMask", "config_apply_calving_mask = .true.") != 0
        elif "calvingMask" in g.variables:
            calving_mask = np.asarray(g["calvingMask"][:]).squeeze() != 0

        air_t = None
        geo = None
        if config.thermal_solver == "temperature":
            if temperature is None:
                raise NotImplementedError(
                    "config_thermal_solver = 'temperature' demands the input "
                    f"field 'temperature' and {grid_path} does not carry it"
                )
            if config.surface_air_temperature_source == "file":
                air_t = _demand(
                    g,
                    "surfaceAirTemperature",
                    "config_surface_air_temperature_source = 'file'",
                ).astype(np.float64)
            if config.basal_heat_flux_source == "file":
                geo = _demand(g, "basalHeatFlux", "config_basal_heat_flux_source = 'file'").astype(
                    np.float64
                )

    return ModelInputs(
        bed_topography=bed,
        thickness=thk,
        layer_fractions=frac,
        temperature=temperature,
        calving_mask=calving_mask,
        surface_air_temperature=air_t,
        basal_heat_flux=geo,
    )
