"""MALI's lapse rule and its fields, read by the forcing-stream rule: fast rows, 0 solves.

``li_apply_atm_lapse_rate`` (``mpas_li_advection.F:1119-1178``) corrects the SMB and the air
temperature by ``rate * (upperSurface - surfaceElevationRef)`` at each step's start; a case may
list the fields on streams of any name, which MALI finds by the variable. The rows hold the
forcing's reading by variable, the lapsed fields' derivative in thickness, MALI's refusal of a
negative reference surface, and the thermal step's reading of a provided air temperature.
"""

import dataclasses
import pathlib
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.core.constants import SECONDS_PER_YEAR as SPY

if TYPE_CHECKING:
    from typing import Any, TypedDict

    from jaxmali.core.config import Config
    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations.surface import LapsedField

    _TemperatureProcessOptions = TypedDict(
        "_TemperatureProcessOptions",
        {
            "basal_heat_flux": Any,
            "layer_fractions": np.ndarray | jax.Array,
            "layer_velocity_fn": Any,
        },
    )

RHO_I, RHO_O = 910.0, 1028.0


def _write(
    path: pathlib.Path,
    var: str,
    values: "np.typing.ArrayLike",
    stamps: list[str] | None = None,
    dims: tuple[str, ...] = ("Time", "nCells"),
) -> None:
    import netCDF4

    values = np.asarray(values, dtype=np.float64)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", values.shape[-1])
        ds.createDimension("StrLen", 64)
        ds.createVariable(var, "f8", dims)[:] = values
        if stamps is not None:
            x = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
            for i, st in enumerate(stamps):
                x[i, :] = np.array(list(st.ljust(64)), dtype="S1")


def _lapse_case(
    tmp_path: pathlib.Path,
    *,
    lapse: bool = True,
    sat_listed: bool = True,
    smb_listed: bool = True,
) -> tuple["Config", dict[str, str], dict[str, np.ndarray]]:
    """A two-cell case's data half, with a staged case's stream names.

    A two-cell case's data half with a staged case's stream names (its streams.landice): monthly SMB
    and air temperature from 2008-01 on the gregorian calendar, yearly lapse rates, the reference
    surface once.

    Args:
        tmp_path: Where the case is written.
        lapse: Whether the case sets ``config_apply_smb_sat_lapse_rate``.
        sat_listed: Whether a stream lists the air temperature.
        smb_listed: Whether a stream lists the SMB.

    Returns:
        The configuration, the streams the template reads, and the written fields.
    """
    import netCDF4

    from jaxmali.core.config import config_from_namelist
    from jaxmali.core.streams import streams_from_template

    months = [f"2008-{m:02d}-01_00:00:00" for m in range(1, 13)]
    years = [f"{y}-01-01_00:00:00" for y in (2007, 2008, 2009)]
    smb = np.array([[1.0e-5 * (k + 1), -2.0e-5 * (k + 1)] for k in range(12)])
    sat = np.array([[240.0 + k, 250.0 - k] for k in range(12)])
    rs = np.array([[1.0e-8 * (y + 1), -3.0e-8] for y in range(3)])
    rt = np.array([[-6.5e-3, -8.0e-3 - 1e-4 * y] for y in range(3)])
    _write(tmp_path / "smb.nc", "sfcMassBal", smb, months)
    _write(tmp_path / "sat.nc", "surfaceAirTemperature", sat, months)
    _write(tmp_path / "rs.nc", "sfcMassBalLapseRate", rs, years)
    _write(tmp_path / "rt.nc", "surfaceAirTemperatureLapseRate", rt, years)
    _write(tmp_path / "ref.nc", "surfaceElevationRef", [[1200.0, 0.0]])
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
    monthly = 'input_interval="0000-01-00_00:00:00" reference_time="2000-01-01_00:00:00"'
    yearly = 'input_interval="0001-00-00_00:00:00" reference_time="2000-01-01_00:00:00"'
    smb_var = '<var name="sfcMassBal"/>' if smb_listed else ""
    sat_stream = (
        f"""<stream name="air_temperature" type="input" filename_template="sat.nc" {monthly}>
    <var name="surfaceAirTemperature"/>
</stream>
"""
        if sat_listed
        else ""
    )
    (tmp_path / "streams.landice").write_text(
        f"""<streams>
<immutable_stream name="input" type="input" filename_template="grid.nc"
    input_interval="initial_only"/>
<stream name="smb" type="input" filename_template="smb.nc" {monthly}>
    {smb_var}
</stream>
{sat_stream}<stream name="smb_gradient" type="input" filename_template="rs.nc" {yearly}>
    <var name="sfcMassBalLapseRate"/>
</stream>
<stream name="air_temperature_gradient" type="input" filename_template="rt.nc" {yearly}>
    <var name="surfaceAirTemperatureLapseRate"/>
</stream>
<stream name="thermal_forcing" type="input" filename_template="tf.nc" input_interval="initial_only">
    <var name="ismip6shelfMelt_3dThermalForcing"/>
    <var name="ismip6shelfMelt_zOcean"/>
</stream>
<stream name="ismip6_melt_params" type="input" filename_template="par.nc"
    input_interval="initial_only">
    <var name="ismip6shelfMelt_deltaT"/>
    <var name="ismip6shelfMelt_basin"/>
    <var name="ismip6shelfMelt_gamma0"/>
</stream>
<stream name="reference_surface" type="input" filename_template="ref.nc"
    input_interval="initial_only">
    <var name="surfaceElevationRef"/>
</stream>
</streams>
"""
    )
    flag = ".true." if lapse else ".false."
    cfg = config_from_namelist(
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\nconfig_sea_level = 0.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
        "config_flowLawExponent = 3.0\nconfig_calendar_type = 'gregorian'\n"
        f"config_apply_smb_sat_lapse_rate = {flag}\n"
        "config_start_time = '2008-01-01_00:00:00'\nconfig_stop_time = '2008-07-01_00:00:00'\n",
        fo_modes={"bmb_flotation_smoothing": "none"},
    )
    s = streams_from_template(str(tmp_path))
    cfg = dataclasses.replace(cfg, forcing_streams=s["__forcing_streams__"])
    return cfg, s, dict(smb=smb, sat=sat, rs=rs, rt=rt)


def test_a_cases_forcing_is_found_BY_VARIABLE_and_the_lapse_fields_are_read_by_the_rule(
    tmp_path: pathlib.Path,
) -> None:
    """A case's forcing is found by variable, and the lapse fields are read by the stream rule.

    MALI reads a field from the input stream that lists it, whatever its name, so the case's
    ``smb`` / ``thermal_forcing`` / ``ismip6_melt_params`` are the case's SMB, TF and melt
    parameters (`core.config.REQUIRED_FIELDS`). Under ``config_apply_smb_sat_lapse_rate`` the stream
    rule reads the air temperature (monthly), the two rates (yearly) and the reference surface
    (once), each clocked on its own stream; the record in force is the latest at or before its
    stream's last read time, on the gregorian calendar (2008 is a leap year). Can fail: the by-name
    contract (it refused this case), a rate read on the wrong stream's clock, the air temperature
    left at the grid's, or a lapse bundle built with the option off.

    Args:
        tmp_path: Where the case is written.
    """
    from jaxmali.core.calendar import stamp_seconds
    from jaxmali.forcing.streams import ClockedField, case_forcing

    cfg, s, v = _lapse_case(tmp_path)
    assert s["ismip6_smb"] == str(tmp_path / "smb.nc")
    assert s["ismip6_TF"] == str(tmp_path / "tf.nc")
    assert s["ismip6_params"] == str(tmp_path / "par.nc")
    f = case_forcing(cfg)
    assert isinstance(f.sat, ClockedField) and f.lapse is not None
    lap = f.lapse
    for fld in ("sfc_mass_bal", "smb_rate", "sat_rate"):
        assert isinstance(lap[fld], ClockedField), fld
    np.testing.assert_array_equal(lap["reference"], [1200.0, 0.0])
    names = {st.name for st in f.streams}
    assert names == {
        "smb",
        "air_temperature",
        "smb_gradient",
        "air_temperature_gradient",
    }, names

    def at(month: int, day: int = 1) -> float:
        return float(
            stamp_seconds(f"2008-{month:02d}-{day:02d}_00:00:00", "gregorian")
            - stamp_seconds("2008-01-01_00:00:00", "gregorian")
        )

    # a read on Mar 1 (after the leap February) takes March's record; Feb 29 still February's
    for tau, k in ((0.0, 0), (at(2, 29), 1), (at(3), 2), (at(6, 15), 5)):
        np.testing.assert_array_equal(np.asarray(f.sat.at(tau)), v["sat"][k])
        np.testing.assert_array_equal(np.asarray(lap["sfc_mass_bal"].at(tau)), v["smb"][k])
        np.testing.assert_array_equal(np.asarray(lap["smb_rate"].at(tau)), v["rs"][1])
        np.testing.assert_array_equal(np.asarray(lap["sat_rate"].at(tau)), v["rt"][1])
    # the converted SMB beside it is the record in force too, in m ice/yr
    np.testing.assert_array_equal(np.asarray(f.smb.at(at(3))), v["smb"][2] / RHO_I * SPY)
    # Negative controls: the option off builds no lapse bundle; an unlisted air temperature is
    # the grid's; an SMB no stream lists is refused by its field
    cfg_off, _, _ = _lapse_case(tmp_path, lapse=False)
    assert case_forcing(cfg_off).lapse is None
    cfg_grid, _, _ = _lapse_case(tmp_path, sat_listed=False)
    assert case_forcing(cfg_grid).sat is None
    with pytest.raises(NotImplementedError, match="stream listing sfcMassBal"):
        _lapse_case(tmp_path, smb_listed=False)


def _fields(seed: int = 0) -> dict[str, np.ndarray]:
    """Cells straddling flotation (bed -800 m), both signs of each rate, at production's size class.

    Args:
        seed: The generator's seed.

    Returns:
        5,000 cells' thickness, bed, reference surface, SMB, air temperature and two rates.
    """
    rng = np.random.default_rng(seed)
    n = 5000
    h = rng.uniform(0.0, 3000.0, n)
    h[:50] = 0.0  # ice-free: the surface is the bed
    bed = np.where(np.arange(n) % 2 == 0, -800.0, rng.uniform(-200.0, 1500.0, n))
    return dict(
        h=h,
        bed=bed,
        ref=rng.uniform(0.0, 4000.0, n),
        smb=rng.normal(0.0, 3.0e-5, n),
        rs=rng.normal(0.0, 5.0e-8, n),
        sat=rng.uniform(205.0, 272.0, n),
        rt=rng.normal(-6.5e-3, 2.0e-3, n),
    )


def _lapsed(d: dict[str, np.ndarray]) -> tuple["LapsedField", "LapsedField"]:
    from jaxmali.parameterizations.surface import lapsed_forcing

    cfg = type("C", (), dict(rho_ice=RHO_I, rho_ocean=RHO_O, sea_level=0.0))
    lapse = dict(
        sfc_mass_bal=lambda t: jnp.asarray(d["smb"]),
        smb_rate=lambda t: jnp.asarray(d["rs"]),
        sat_rate=lambda t: jnp.asarray(d["rt"]),
        reference=d["ref"],
    )
    return lapsed_forcing(lapse, sat=d["sat"], bed_topography=d["bed"], config=cast("Any", cfg))


def _read(smb_p: "LapsedField", sat_p: "LapsedField", st: "ModelState") -> tuple[jax.Array, ...]:
    """The lapsed fields at a state.

    The SMB in MALI's units, the air temperature, the SMB in the model's units, and the SMB in
    MALI's units converted.

    Args:
        smb_p: The lapsed SMB.
        sat_p: The lapsed air temperature.
        st: The state.

    Returns:
        The four fields.
    """
    from jaxmali.core.state import forcing_at
    from jaxmali.forcing.smb import smb_ice_equivalent

    return cast(
        "tuple[jax.Array, ...]",
        (
            cast("np.ndarray", smb_p.in_mali_units(st, 0.0)),
            forcing_at(st, sat_p, 0.0),
            forcing_at(st, smb_p, 0.0),
            smb_ice_equivalent(cast("np.ndarray", smb_p.in_mali_units(st, 0.0)), rho_ice=RHO_I),
        ),
    )


def test_the_lapsed_fields_derivative_in_THICKNESS_matches_central_differences() -> None:
    """The lapsed fields' derivative in thickness matches central differences.

    The corrections' only state dependence is the upper surface, so ``d/dH`` is the rate times
    ``ds/dH`` — 1 on grounded ice, ``1 - rho_i/rho_o`` afloat — and AD must give it. Central
    differences on cells at least 50 m from flotation, so no step crosses the switch. Can fail: the
    surface's derivative dropped (a ``stop_gradient`` on the state), or the floating branch's
    flotation depth not differentiated.
    """
    from jaxmali.core.state import ModelState, forcing_at

    d = _fields(1)
    smb_p, sat_p = _lapsed(d)
    margin = np.abs((RHO_I / RHO_O) * d["h"] + d["bed"])
    ok = (d["h"] > 100.0) & (margin > 50.0)
    w = np.where(ok, np.random.default_rng(2).normal(size=d["h"].size), 0.0)

    def j(h: jax.Array, p: "LapsedField") -> jax.Array:
        return jnp.sum(jnp.asarray(w) * forcing_at(ModelState(H=h, u_edge=jnp.zeros(3)), p, 0.0))

    v = np.where(ok, np.random.default_rng(3).normal(size=d["h"].size), 0.0)
    for p in (smb_p, sat_p):
        g = np.asarray(jax.grad(j)(jnp.asarray(d["h"]), p))
        e = 1.0e-2
        fd = (
            float(j(jnp.asarray(d["h"] + e * v), p)) - float(j(jnp.asarray(d["h"] - e * v), p))
        ) / (2 * e)
        an = float(np.dot(g, v))
        assert abs(an - fd) <= 1e-8 * abs(fd), (an, fd)
        assert abs(fd) > 0.0


def test_a_NEGATIVE_reference_surface_is_refused_as_MALI_refuses_it() -> None:
    """A negative reference surface is refused, as MALI refuses it.

    ``mpas_li_advection.F:1163-1167``: MALI stops the run (MPAS_LOG_CRIT) when any
    ``surfaceElevationRef`` is below zero. Can fail: a negative reference accepted.
    """
    d = _fields()
    d["ref"][7] = -1.0
    with pytest.raises(ValueError, match="surfaceElevationRef contains negative values"):
        _lapsed(d)


def test_the_THERMAL_step_reads_a_provided_air_temperature_at_its_state() -> None:
    """The thermal step reads a provided air temperature at its state.

    Wiring: `conservation.energy.temperature_process` handed the air temperature as a provider (the
    lapse rule's field, or a clocked stream) reads it through `forcing_at` at the step's state, and
    a provider returning the static field is that field's step bitwise. Can fail: the provider
    passed through unread (the solve's arithmetic on a function), or read at a different state.
    """
    from jaxmali.conservation.energy import temperature_process
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    mesh = synthetic_planar_mesh(4, 3)
    n = mesh.n_cells
    air = jnp.linspace(240.0, 265.0, n)
    common: _TemperatureProcessOptions = dict(
        basal_heat_flux=jnp.full(n, 0.05),
        layer_fractions=jnp.asarray([0.2, 0.3, 0.5]),
        layer_velocity_fn=lambda m, s, c, t: jnp.zeros((3, mesh.n_edges)),
    )
    state = ModelState(
        H=jnp.full(n, 500.0),
        u_edge=jnp.zeros(mesh.n_edges),
        T=jnp.full((3, n), 250.0),
        basal_T=jnp.full(n, 260.0),
        basal_water=jnp.zeros(n),
    )
    seen = []

    class Lapsed:
        # a step's dt reaches it
        @staticmethod
        def at_state(st: ModelState, t: float, dt: float | None = None) -> jax.Array:
            seen.append(st)
            return air

    from jaxmali.core.config import config_from_namelist

    cfg = config_from_namelist(
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\nconfig_sea_level = 0.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
        "config_flowLawExponent = 3.0\n",
        fo_modes={"bmb_flotation_smoothing": "none"},
    )
    static = temperature_process(surface_air_temperature=air, **common)
    provided = temperature_process(surface_air_temperature=cast("Any", Lapsed()), **common)
    a = static(mesh, cfg, state, None, 0.1, cast("jax.Array", 0.0))
    b = provided(mesh, cfg, state, None, 0.1, cast("jax.Array", 0.0))
    assert seen and seen[0] is state
    np.testing.assert_array_equal(np.asarray(a.T), np.asarray(b.T))
    # the provider's value reaches the solve: a warmer air temperature warms the top layer
    hot = temperature_process(surface_air_temperature=lambda t: air + 5.0, **common)
    c = hot(mesh, cfg, state, None, 0.1, cast("jax.Array", 0.0))
    assert float(jnp.max(cast("jax.Array", c.T)[0] - cast("jax.Array", a.T)[0])) > 0.0
