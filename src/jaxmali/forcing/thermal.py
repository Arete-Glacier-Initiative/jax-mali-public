"""ISMIP6 ocean thermal forcing ingestion: externally supplied data, read verbatim.

The forcing family's ocean input; the melt law consuming it lives in
:mod:`jaxmali.parameterizations.melt`.

The ``ismip6_TF`` stream carries ``ismip6shelfMelt_3dThermalForcing`` + ``zOcean`` and the
``ismip6_params`` stream carries per-cell ``basin``/``gamma0``/``deltaT``; over single-record
``initial_only`` files ingestion is a verbatim record-0 read. With
``config_ocean_data_extrapolation = .false.`` no extrapolation or sill-blocking algorithm runs (both
stay behind value constraints that refuse; ``mpas_li_ocean_extrap.F`` is not translated).
``ismip6shelfMelt_offset`` and ``zBndsOcean`` are pool state, not file-ingested (MALI's restart
carries the offset identically zero, the Registry default).

The one MALI-side validation on this path is mirrored: zOcean must be non-positive with a negative
minimum (``mpas_li_iceshelf_melt.F:1264-1271``, a hard error there and here).

Gate (tests/benchmarks/test_ingestion.py): the forcing files through this reader are bitwise the
five ``ismip6shelfMelt_*`` fields MALI carried in its restart states, and the melt law fed with the
ingested forcing reproduces MALI's own raw ``floatingBasalMassBal`` per cell, law to law.
"""

import netCDF4
import numpy as np


def _record0(var: netCDF4.Variable) -> np.ndarray:
    return np.asarray(var[:]).squeeze().astype(np.float64)


def ismip6_forcing_from_files(
    tf_path: str, params_path: str, *, tf_record: "int | None" = None
) -> dict[str, np.ndarray]:
    """Read the two ISMIP6 forcing files verbatim, in the files' own layout and units.

    Args:
        tf_path: The thermal-forcing file (the ``ismip6_TF`` stream's).
        params_path: The parameters file (the ``ismip6_params`` stream's).
        tf_record: The TF record the forcing-stream rule selects (`jaxmali.forcing.streams`: an
            ``initial_only`` stream's initial read; a recurring stream's records are read there).
            ``None`` keeps the single-record contract, and a multi-record file refuses.

    Returns:
        ``tf_3d`` (nCells, nISMIP6OceanLayers), ``z_ocean`` (one depth per layer), and ``basin``,
        ``gamma0`` and ``delta_t`` (nCells), by those names.

    Raises:
        NotImplementedError: The TF file holds several records and none is selected.
        ValueError: The ocean layer depths are not non-positive with a negative minimum
            (``mpas_li_iceshelf_melt.F:1264-1271``, MALI's own hard error, mirrored).
    """
    out: dict[str, np.ndarray] = {}
    with netCDF4.Dataset(tf_path) as ds:
        n_time = ds.dimensions["Time"].size if "Time" in ds.dimensions else 1
        if tf_record is not None:
            out["tf_3d"] = np.asarray(ds["ismip6shelfMelt_3dThermalForcing"][tf_record]).astype(
                np.float64
            )
        elif n_time != 1:
            raise NotImplementedError(
                f"{tf_path}: {n_time} time records — which record MALI applies is "
                "the forcing-stream rule's (forcing/streams.py)"
            )
        else:
            out["tf_3d"] = _record0(ds["ismip6shelfMelt_3dThermalForcing"])
        out["z_ocean"] = _record0(ds["ismip6shelfMelt_zOcean"])
    with netCDF4.Dataset(params_path) as ds:
        out["basin"] = _record0(ds["ismip6shelfMelt_basin"])
        out["gamma0"] = _record0(ds["ismip6shelfMelt_gamma0"])
        out["delta_t"] = _record0(ds["ismip6shelfMelt_deltaT"])
    z = out["z_ocean"]
    if z.min() >= 0.0 or z.max() > 0.0:
        raise ValueError(
            "invalid zOcean: layer depths must be non-positive with a "
            "negative minimum (mpas_li_iceshelf_melt.F:1264-1271 — MALI's "
            "own hard error, mirrored)"
        )
    return out
