"""MALI's ``config_basal_mass_bal_float = 'file'`` (unit, 0 solves).

MALI's 'file' is a passthrough: ``floatingBasalMassBal`` as read, no law and no flood fill
(`mpas_li_iceshelf_melt.F:339-341`), applied where the cell is floating ice and nowhere else
(`mpas_li_advection.F:574-582`). The field is a forcing (`forcing.streams.case_forcing`,
MALI's kg m-2 s-1 in, m ice / yr out); the selection is the state's (`melt.bmb_fn_from_config`).
"""

import pathlib
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh

SPY = 31536000.0
RHO_I = 910.0


def _write_stream(path: str, values: np.ndarray, stamps: list[str] | None = None) -> None:
    """Write a ``floatingBasalMassBal`` stream, with its ``xtime`` stamps when given.

    Args:
        path: The file to write.
        values: The records, (Time, nCells), in MALI's kg m-2 s-1.
        stamps: Each record's ``xtime``.
    """
    import netCDF4

    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", values.shape[-1])
        ds.createDimension("StrLen", 64)
        v = ds.createVariable("floatingBasalMassBal", "f8", ("Time", "nCells"))
        v[:] = values
        if stamps is not None:
            x = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
            for i, st in enumerate(stamps):
                x[i, :] = np.array(list(st.ljust(64)), dtype="S1")


def _case(tmp_path: pathlib.Path, melt_interval: str) -> tuple["Config", np.ndarray]:
    """A two-cell case's data half, its `Config` as `case_config_from_template` builds one.

    Single-record SMB, TF and parameters, and a three-record melt stream (quarterly from the 2004
    start).

    Args:
        tmp_path: Where the case's files are written.
        melt_interval: The melt stream's ``input_interval``.

    Returns:
        The case's `Config`, and the melt stream's records.
    """
    import dataclasses

    import netCDF4

    from jaxmali.core.config import config_from_namelist
    from jaxmali.core.streams import streams_from_template

    with netCDF4.Dataset(tmp_path / "smb.nc", "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", 2)
        ds.createVariable("sfcMassBal", "f8", ("Time", "nCells"))[:] = [[1.0e-5, 2.0e-5]]
    with netCDF4.Dataset(tmp_path / "tf.nc", "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", 2)
        ds.createDimension("nISMIP6OceanLayers", 2)
        ds.createVariable(
            "ismip6shelfMelt_3dThermalForcing", "f8", ("Time", "nCells", "nISMIP6OceanLayers")
        )[:] = [[[1.0, 2.0], [3.0, 4.0]]]
        ds.createVariable("ismip6shelfMelt_zOcean", "f8", ("nISMIP6OceanLayers",))[:] = [-50, -150]
    with netCDF4.Dataset(tmp_path / "par.nc", "w") as ds:
        ds.createDimension("nCells", 2)
        ds.createVariable("ismip6shelfMelt_basin", "i4", ("nCells",))[:] = [0, 1]
        ds.createVariable("ismip6shelfMelt_deltaT", "f8", ("nCells",))[:] = [0.1, 0.2]
        ds.createVariable("ismip6shelfMelt_gamma0", "f8", ())[...] = 14500.0
    vals = np.array([[-1.0e-5, 0.0], [-2.0e-5, 0.0], [-3.0e-5, 0.0]])
    stamps = ["2004-01-01_00:00:00", "2004-04-01_00:00:00", "2004-07-01_00:00:00"]
    _write_stream(str(tmp_path / "melt.nc"), vals, stamps)
    (tmp_path / "streams.landice").write_text(
        f"""<streams>
<immutable_stream name="input" type="input" filename_template="grid.nc"
    input_interval="initial_only"/>
<stream name="ismip6_smb" type="input" filename_template="smb.nc" input_interval="initial_only">
    <var name="sfcMassBal"/>
</stream>
<stream name="ismip6_TF" type="input" filename_template="tf.nc" input_interval="initial_only">
    <var name="ismip6shelfMelt_3dThermalForcing"/>
    <var name="ismip6shelfMelt_zOcean"/>
</stream>
<stream name="ismip6_params" type="input" filename_template="par.nc" input_interval="initial_only">
    <var name="ismip6shelfMelt_basin"/>
    <var name="ismip6shelfMelt_deltaT"/>
    <var name="ismip6shelfMelt_gamma0"/>
</stream>
<stream name="floating_melt" type="input" filename_template="melt.nc"
    input_interval="{melt_interval}">
    <var name="floatingBasalMassBal"/>
</stream>
</streams>
"""
    )
    cfg = config_from_namelist(
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\nconfig_sea_level = 0.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
        "config_flowLawExponent = 3.0\nconfig_basal_mass_bal_float = 'file'\n"
        "config_start_time = '2004-01-01_00:00:00'\nconfig_stop_time = '2005-01-01_00:00:00'\n",
        fo_modes={"bmb_flotation_smoothing": "none"},
    )
    streams = streams_from_template(str(tmp_path))["__forcing_streams__"]
    return dataclasses.replace(cfg, forcing_streams=streams), vals


def test_the_FILE_melt_converts_MALIs_units_and_takes_the_record_at_its_STREAMs_clock(
    tmp_path: pathlib.Path,
) -> None:
    """The 'file' melt converts MALI's units and takes the record at its stream's clock.

    By the forcing-stream rule (`forcing.streams.case_forcing`). A quarterly stream is clocked: the
    record in force is the latest at or before its last read time (the start, then each step end
    that crossed its grid), held past the file's end, and each record is the file's kg m-2 s-1 x SPY
    / rho_ice. An ``initial_only`` stream with xtime is the record at the start, read once. It can
    fail: a record taken at the step start instead of the clock, or the conversion skipped (a factor
    of SPY / rho_ice).

    Args:
        tmp_path: Where the case's files are written.
    """
    from jaxmali.forcing.streams import ClockedField, case_forcing

    cfg, vals = _case(tmp_path, "0000-03-00_00:00:00")
    f = case_forcing(cfg)
    assert isinstance(f.melt, ClockedField) and f.streams == (f.melt.stream,)
    day = 86400.0
    # grid Jan 1, Apr 1, Jul 1: a read time of 0 -> record 0; 120 d (after Apr 1) -> record 1;
    # 5 yr -> the last record, held
    for tau, k in ((0.0, 0), (89 * day, 0), (120 * day, 1), (5 * SPY, 2)):
        np.testing.assert_array_equal(np.asarray(f.melt.at(tau)), vals[k] * SPY / RHO_I)
    assert f.smb.__class__.__name__ == "function"  # the initial_only SMB is static
    cfg, vals = _case(tmp_path, "initial_only")
    f = case_forcing(cfg)
    assert f.streams == ()
    np.testing.assert_array_equal(np.asarray(f.melt(3.0)), vals[0] * SPY / RHO_I)


def test_the_FILE_melt_is_applied_on_FLOATING_ice_only(tmp_path: pathlib.Path) -> None:
    """The 'file' melt is applied on floating ice only.

    Three cells (floating, grounded, ice-free) under one uniform melt: only the floating cell takes
    it (MALI's mask: grounded cells take the grounded term, ice-free cells 0). It can fail: a
    provider applying the field everywhere (melting grounded ice and the ocean), or MALI's
    connected-ocean flood fill (which 'file' does not run).

    Args:
        tmp_path: Requested by the row, which builds its fields in memory and does not read it.
    """
    import jax.numpy as jnp

    from jaxmali.core.config import config_from_namelist
    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations.melt import bmb_fn_from_config

    cfg = config_from_namelist(
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\nconfig_sea_level = 0.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
        "config_flowLawExponent = 3.0\nconfig_basal_mass_bal_float = 'file'\n",
        fo_modes={"bmb_flotation_smoothing": "none"},
    )
    bed = np.array([-900.0, 100.0, -900.0])
    h = np.array([300.0, 300.0, 0.0])
    melt = jnp.full(3, -5.0)
    fn = cast(
        "Callable[..., jax.Array]",
        bmb_fn_from_config(cast("Mesh", None), cfg, bed_topography=bed, bmb_file=lambda t: melt),
    )
    got = np.asarray(fn(0.0, ModelState(H=jnp.asarray(h), u_edge=jnp.zeros(2))))
    np.testing.assert_array_equal(got, np.array([-5.0, 0.0, 0.0]))
    with pytest.raises(NotImplementedError, match="supply bmb_file"):
        bmb_fn_from_config(cast("Mesh", None), cfg, bed_topography=bed)


def test_the_FILE_option_is_SUPPORTED_and_its_stream_is_the_one_LISTING_the_field(
    tmp_path: pathlib.Path,
) -> None:
    """'file' is supported, and its stream is the one that lists ``floatingBasalMassBal``.

    'file' is in the supported set the coverage contract checks (it was refused), and the case's
    data half points at the stream that lists ``floatingBasalMassBal``, else the grid. It can fail:
    the constraint left stale (a 'file' case refused), or the melt read from the grid while a stream
    names the file.

    Args:
        tmp_path: Where the streams file is written.
    """
    from jaxmali.core.coverage import CONSTRAINED
    from jaxmali.core.streams import streams_from_template

    assert "file" in cast("set[str]", CONSTRAINED["config_basal_mass_bal_float"])
    streams = """<streams>
<immutable_stream name="input" type="input" filename_template="landice_grid.nc"
    input_interval="initial_only"/>
<stream name="ismip6_smb" type="input" filename_template="smb.nc" input_interval="initial_only">
    <var name="sfcMassBal"/>
</stream>
<stream name="ismip6_TF" type="input" filename_template="tf.nc" input_interval="initial_only">
    <var name="ismip6shelfMelt_3dThermalForcing"/>
</stream>
<stream name="ismip6_params" type="input" filename_template="par.nc" input_interval="initial_only">
    <var name="ismip6shelfMelt_basin"/>
</stream>
<stream name="floating_melt" type="input" filename_template="floating_melt.nc"
    input_interval="0000-03-00_00:00:00">
    <var name="floatingBasalMassBal"/>
</stream>
</streams>
"""
    (tmp_path / "streams.landice").write_text(streams)
    got = streams_from_template(str(tmp_path))
    assert got["__floatingBasalMassBal__"] == str(tmp_path / "floating_melt.nc")
    (tmp_path / "streams.landice").write_text(
        streams.replace('<var name="floatingBasalMassBal"/>', "")
    )
    assert "__floatingBasalMassBal__" not in streams_from_template(str(tmp_path))
