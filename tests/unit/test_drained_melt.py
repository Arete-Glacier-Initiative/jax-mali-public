"""The drained internal melt's mask, in the two stages both integrators call: fast rows, 0 solves.

`mass.basal_mass_balance_after_advection` in `continuity_process`'s `stage` and
`temperature_process`'s `layered_stage`. MALI subtracts the drained melt from ``basalMassBal`` only
where the column after the advection, ``sum(layerThickness, 1)``, exceeds
``config_thermal_thickness`` (``mpas_li_advection.F:559``, ``:593-602``). The selection and the
thickness it leaves are held to MALI's own: a bank of the drained-melt fixture's MALI run
(``mali_drained_melt``, MALI fab1754df3), every step, at the columns where MALI drops the drained
melt and at columns that carry it. On literal inputs, a grounded slab whose thin cells the step's
own transport thins across the threshold, both stages apply the selection on the column their own
advection left.
"""

import dataclasses
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_fct import bank_grid, module_with

from jaxmali.conservation import energy, mass
from jaxmali.conservation.energy import temperature_process
from jaxmali.conservation.mass import (
    DrainedBasalMassBalance,
    basal_mass_balance_after_advection,
    continuity_process,
)
from jaxmali.conservation.transport import advect_layers, column_sum
from jaxmali.core.config import Config, config_from_namelist
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.mesh.io import edge_field_on_mesh, file_edge_map, load_mpas_mesh
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.synthetic import synthetic_planar_mesh, uniform_flow_on_edges

if TYPE_CHECKING:
    from typing import Any

jax.config.update("jax_enable_x64", True)

_FRAC = np.array([0.1, 0.2, 0.3, 0.4])
_TT = 2.0  # config_thermal_thickness
#: The stage's thickness against MALI's from step 2 on, the drained-melt row's: our layered upwind
#: transport of MALI's recorded column is 1 ulp from MALI's at some cells (6.1e-16 relative)
_TRANSPORT_ULP_CLASS = 1.0e-15
#: The bank row's negative controls: a passage of `mass` and its replacement
_DEFECTS = {
    "drained_everywhere": (
        "    return jnp.where(thickness > config.thermal_thickness, bmb.drained, bmb.undrained)\n",
        "    return bmb.drained\n",
    ),
    "start_column": ("        h_test = column_sum(h_lay)\n", "        h_test = state.H\n"),
}
#: The booking row's negative controls: passages of `energy` and their replacements
_BOOKING_DEFECTS = {
    "consistent_units": (
        '                out["grounded_basal_mass_bal"] - '
        'jnp.sum(out["drained_internal_melt_rate"], axis=0)\n'
        "            ) / config.rho_ice\n",
        '                out["grounded_basal_mass_bal"] / config.rho_ice\n'
        '                - jnp.sum(out["drained_internal_melt_rate"], axis=0)\n            )\n',
    ),
    "undrained_drains": (
        '                out["grounded_basal_mass_bal"] / config.rho_ice * dt_seconds_per_year\n',
        "                melt * dt_seconds_per_year\n",
    ),
}


def _rig() -> tuple[Mesh, ModelState, DrainedBasalMassBalance]:
    """A grounded slab with a thin strip at its inflow edge.

    Every thin cell starts above the threshold (2.4 m) and the step's own outflow thins it to below
    (2.4 -> ~1.9 m), while the thick cells stay above. Drained melt everywhere, accretion in the
    grounded term.

    Returns:
        The mesh, the state, and the basal pair.
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1.0)
    n = mesh.n_cells
    x = np.asarray(mesh.x_cell)
    h0 = np.where(x <= x.min() + 0.5, 2.4, 800.0 + 10.0 * (np.arange(n) % 7))
    u = uniform_flow_on_edges(mesh, 0.5, 0.0)
    state = ModelState(
        H=jnp.asarray(h0),
        u_edge=u,
        T=jnp.full((_FRAC.size, n), 260.0),
        u_layer=jnp.broadcast_to(u, (_FRAC.size, mesh.n_edges)),
    )
    bmb = DrainedBasalMassBalance(
        drained=jnp.full(n, 0.05 - 0.6), undrained=jnp.full(n, 0.05)
    )  # m/yr: grounded freeze-on 0.05, drained 0.6
    return mesh, state, bmb


def _cfg(tt: float) -> Config:
    return dataclasses.replace(
        config_from_namelist(
            "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
            "config_dynamic_thickness = 10.0\n",
            fo_modes={"front_maintenance_smoothing": "none", "bmb_flotation_smoothing": "none"},
        ),
        thermal_thickness=tt,
    )


def _advected(tt: float) -> types.SimpleNamespace:
    """The rig, its stages' inputs, and the layers its own advection leaves.

    Args:
        tt: The thermal thickness.

    Returns:
        The rig, its configuration and step, the stages' inputs, the mass process, the advected
        layers, the selection on their column and the cells the advection thins across the
        threshold.
    """
    mesh, state, bmb = _rig()
    cfg = _cfg(tt)
    dt = 0.4
    bed = jnp.full(mesh.n_cells, 200.0)

    def lay(m: Mesh, s: ModelState, c: object, t: object) -> jax.Array:
        return cast("jax.Array", s.u_layer)

    def zero(t: float) -> jax.Array:
        return jnp.zeros(mesh.n_cells)

    process = continuity_process(
        smb_fn=cast("Callable[[jax.Array], jax.Array] | None", zero),
        bed_topography=bed,
        layer_fractions=_FRAC,
        layer_velocity_fn=lay,
    )
    h_lay, _ = advect_layers(
        mesh,
        cast("jax.Array", _FRAC[:, None] * state.H[None, :]),
        cast("jax.Array", state.u_layer),
        None,
        dt,
    )
    selected = basal_mass_balance_after_advection(bmb, jnp.sum(h_lay, axis=0), cfg)
    crossing = (np.asarray(state.H) > tt) & (np.asarray(h_lay).sum(axis=0) <= tt)
    if tt == _TT:
        assert crossing.sum() >= 3, crossing.sum()  # coverage: the state occurs
    else:
        assert crossing.sum() == 0
    return types.SimpleNamespace(
        mesh=mesh,
        state=state,
        bmb=bmb,
        cfg=cfg,
        dt=dt,
        bed=bed,
        lay=lay,
        zero=zero,
        mass=process,
        selected=selected,
        crossing=crossing,
    )


@pytest.mark.parametrize("tt", [_TT, 0.0], ids=["thin_cells_cross", "threshold_zero"])
def test_the_drained_melt_is_applied_only_where_the_stages_own_advection_leaves_the_column_thicker(
    tt: float,
) -> None:
    """The drained melt is applied only where the stage's own advection leaves the column thicker.

    Both stages apply the selection on the column their own advection left: the thickness
    equation's step and the tracers' mass balance each give what they give with the selection
    handed to them. Can fail: the test read on the step start's thickness, on the thickness after
    the mass balance, or in one stage only; the drained term booked everywhere (the negative
    control below). That the selection is MALI's is the bank row's.

    Args:
        tt: The thermal thickness.
    """
    rig = _advected(tt)
    sources = (jnp.zeros(rig.mesh.n_cells), rig.bmb)
    # the thickness equation's stage: the pair gives what the selection on its column gives
    out = rig.mass.stage(rig.mesh, rig.cfg, rig.state, None, rig.dt, 0.0, sources)
    pinned_h = rig.mass.stage(
        rig.mesh, rig.cfg, rig.state, None, rig.dt, 0.0, (sources[0], rig.selected)
    )
    np.testing.assert_array_equal(np.asarray(out.H), np.asarray(pinned_h.H))
    # the tracers' stage: the same selection reaches apply_mass_balance_layers
    thermal: Any = temperature_process(
        surface_air_temperature=jnp.full(rig.mesh.n_cells, 250.0),
        basal_heat_flux=jnp.full(rig.mesh.n_cells, 0.05),
        layer_fractions=_FRAC,
        layer_velocity_fn=rig.lay,
        smb_fn=rig.zero,
        bed_topography=rig.bed,
    )
    col = thermal.column(rig.mesh, rig.cfg, rig.state, None, rig.dt, 0.0)
    t_out = thermal.layered_stage(
        rig.mesh, rig.cfg, rig.state, None, rig.dt, 0.0, rig.state.T, col, sources
    )
    pinned = thermal.layered_stage(
        rig.mesh,
        rig.cfg,
        rig.state,
        None,
        rig.dt,
        0.0,
        rig.state.T,
        col,
        (sources[0], rig.selected),
    )
    np.testing.assert_array_equal(np.asarray(t_out), np.asarray(pinned))
    # the negative control: the drained form everywhere moves the thickness on the crossing cells,
    # in both stages, and only there
    pre = rig.mass.stage(
        rig.mesh, rig.cfg, rig.state, None, rig.dt, 0.0, (sources[0], rig.bmb.drained)
    )
    differs = np.asarray(pre.H) != np.asarray(out.H)
    assert np.array_equal(differs, rig.crossing), (differs.sum(), rig.crossing.sum())
    t_pre = thermal.layered_stage(
        rig.mesh,
        rig.cfg,
        rig.state,
        None,
        rig.dt,
        0.0,
        rig.state.T,
        col,
        (sources[0], rig.bmb.drained),
    )
    if tt == _TT:
        assert np.any(np.asarray(t_pre) != np.asarray(t_out))
    # a plain array passes through untouched
    assert basal_mass_balance_after_advection(rig.bmb.drained, rig.state.H, rig.cfg) is (
        rig.bmb.drained
    )


@pytest.fixture(scope="module")
def drained_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict, str]:
    """The drained melt's bank: its leaves, its arrays and its patch's grid file.

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.

    Returns:
        The leaves, the arrays and the grid file.
    """
    leaves, a = mali_bank("mali_drained_melt")
    return leaves, a, bank_grid(a, tmp_path_factory.mktemp("drained") / "landice_grid.nc")


def _mali_base(a: dict, step: int) -> np.ndarray:
    """MALI's basal term before the drained melt at a step.

    The grounded or floating term on the step start's mask (``mpas_li_advection.F:571-585``).

    Args:
        a: The bank's arrays.
        step: The step, from 1.

    Returns:
        The base at each cell.
    """
    start = "start" if step == 1 else f"step{step - 1}"
    cm, s = a[f"{start}.cellMask"].astype(np.int64), f"step{step}."
    ice, floating = (cm & 32) != 0, (cm & 4) != 0
    base = np.where(ice & ~floating, a[s + "groundedBasalMassBal"], 0.0)
    return np.where(floating, a[s + "floatingBasalMassBal"], base)


def _mali_split(a: dict, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Where MALI's basal term drops a step's drained melt, and where it carries it.

    The drained form is the base less each level's drained melt (``:593-602``); a column drops the
    drained melt where ``basalMassBal`` is the base.

    Args:
        a: The bank's arrays.
        step: The step, from 1.

    Returns:
        The columns that drop it and those that carry it.
    """
    base, s = _mali_base(a, step), f"step{step}."
    drained, b = a[s + "drainedInternalMeltRate"], a[s + "basalMassBal"]
    sub = base.copy()
    for level in range(drained.shape[1]):
        sub = sub - drained[:, level]
    has = np.any(drained != 0.0, axis=1)
    return has & (b == base) & (b != sub), has & (b == sub)


def _forms(a: dict, step: int, rho: float, per_year: bool) -> dict[str, jax.Array]:
    """The drained-melt row's two forms from MALI's terms: in m of ice per year, or in m/s.

    Args:
        a: The bank's arrays.
        step: The step, from 1.
        rho: The ice density.
        per_year: Whether the forms are per year.

    Returns:
        The drained and undrained forms, by name.
    """
    base = _mali_base(a, step)
    drained = base - a[f"step{step}.drainedInternalMeltRate"].sum(axis=1)
    unit = (lambda x: x / rho * SECONDS_PER_YEAR) if per_year else (lambda x: x / rho)
    return {"drained": jnp.asarray(unit(drained)), "undrained": jnp.asarray(unit(base))}


def _drained_step(
    bank: tuple[dict, dict, str], step: int, ms: types.ModuleType = mass
) -> tuple[np.ndarray, np.ndarray]:
    """The model's selection and continuity stage on MALI's state at a step, on the bank's patch.

    The step is the drained-melt row's: MALI's start (the run's start, or the previous step's
    record) advected by MALI's step velocity, the selection on that column in m of ice per year,
    and the stage in m/s from MALI's start with MALI's applied surface balance.

    Args:
        bank: The bank's leaves, arrays and grid file.
        step: The step, from 1.
        ms: The mass module.

    Returns:
        The selection, and the stage's thickness.
    """
    leaves, a, path = bank
    opt, s = leaves["run"]["options"], f"step{step}."
    cfg = config_from_namelist(
        f"config_ice_density = {opt['config_ice_density']}\n"
        f"config_thermal_thickness = {opt['config_thermal_thickness']}\n"
    )
    mesh, frac = load_mpas_mesh(path), np.asarray(a["mesh.layerThicknessFractions"])
    h0 = jnp.asarray(a["start.thickness" if step == 1 else f"step{step - 1}.thickness"])
    dt = a[s + "deltat"].item()
    u_lay = jnp.asarray(edge_field_on_mesh(a[s + "layerNormalVelocity"], file_edge_map(path)).T)
    h_adv = advect_layers(mesh, cast("jax.Array", frac[:, None] * h0[None, :]), u_lay, None, dt)
    ours = ms.basal_mass_balance_after_advection(
        ms.DrainedBasalMassBalance(**_forms(a, step, cfg.rho_ice, per_year=True)),
        column_sum(h_adv[0]),
        cfg,
    )
    st = ModelState(H=h0, u_edge=jnp.zeros(mesh.n_edges), u_layer=u_lay)
    h_stage = (
        ms.continuity_process(
            bed_topography=np.full(mesh.n_cells, -1.0e4),
            layer_fractions=frac,
            layer_velocity_fn=lambda m, state, c, t: state.u_layer,
        )
        .stage(
            mesh,
            cfg,
            st,
            None,
            dt,
            0.0,
            (
                jnp.asarray(a[s + "sfcMassBalApplied"] / cfg.rho_ice),
                ms.DrainedBasalMassBalance(**_forms(a, step, cfg.rho_ice, per_year=False)),
            ),
        )
        .H
    )
    return np.asarray(ours), np.asarray(h_stage)


def _misses(bank: tuple[dict, dict, str], ms: types.ModuleType = mass) -> list[dict]:
    """Each step's misses at the bank's columns: the selection and the stage against MALI's.

    Args:
        bank: The bank's leaves, arrays and grid file.
        ms: The mass module.

    Returns:
        Per step: MALI's dropped columns, the model's, the selection's largest relative miss where
        MALI carries the drained melt and its exact match where MALI drops it, and the stage's
        largest relative miss of MALI's thickness after the mass balance, at every column and at
        the dropped ones.
    """
    a, rho = bank[1], float(bank[0]["run"]["options"]["config_ice_density"])
    core, rows = a["core"], []
    for step in range(1, sum(k.endswith(".deltat") for k in a) + 1):
        s = f"step{step}."
        ours, h_stage = (x[core] for x in _drained_step(bank, step, ms))
        forms = {k: np.asarray(v)[core] for k, v in _forms(a, step, rho, per_year=True).items()}
        took = (ours == forms["undrained"]) & (ours != forms["drained"])
        dropped, kept = (m[core] for m in _mali_split(a, step))
        mali = (a[s + "basalMassBal"] / rho * SECONDS_PER_YEAR)[core]
        h_mb = (a[s + "thickness"] + a[s + "calvingThickness"])[core]
        stage = np.abs(h_stage - h_mb) / h_mb
        rows.append(
            dict(
                step=step,
                dropped=[int(c) for c in core[dropped]],
                ours=[int(c) for c in core[took & (dropped | kept)]],
                carried_rel=float(
                    (np.abs(ours[kept] - mali[kept]) / np.abs(mali[kept])).max(initial=0.0)
                ),
                dropped_exact=bool(np.array_equal(ours[dropped], mali[dropped])),
                stage_rel=float(stage.max()),
                stage_rel_dropped=float(stage[dropped].max(initial=0.0)),
            )
        )
    return rows


def test_the_drained_melt_mask_is_MALIs_on_its_bank(drained_bank: tuple[dict, dict, str]) -> None:
    """The model's selection and stage on MALI's state are MALI's at every step of its run.

    The drained-melt fixture's MALI run (the bank ``mali_drained_melt``), its twelve steps, at the
    columns where MALI drops the drained melt at some step and at columns that carry it at every
    step, each with its neighbours. At each step from MALI's state the model drops the drained melt
    exactly where MALI does, at MALI's value, and carries it to 1e-12 elsewhere (the drained melt
    summed in another order). Its stage leaves MALI's thickness after the mass balance, bitwise at
    step 1 and within the transport's 1-ulp class from MALI's record after it. Each dropped column
    starts above the thermal thickness and MALI's own budget leaves it at or below.

    Args:
        drained_bank: The bank's leaves, arrays and grid file.
    """
    leaves, a, _path = drained_bank
    opt = leaves["run"]["options"]
    assert opt["config_thermal_calculate_bmb"] == ".true."
    tt, rho = float(opt["config_thermal_thickness"]), float(opt["config_ice_density"])
    rows = _misses(drained_bank)
    print("\n" + "\n".join(str(r) for r in rows))
    for r in rows:
        assert r["ours"] == r["dropped"], r
        assert r["dropped_exact"] and r["carried_rel"] <= 1.0e-12, r
        assert r["stage_rel"] <= _TRANSPORT_ULP_CLASS, r
    assert rows[0]["stage_rel_dropped"] == 0.0 and rows[0]["dropped"], rows[0]
    # what acts: MALI drops the drained melt where its own budget crosses the thermal thickness
    crossed = 0
    for r in rows:
        s, step = f"step{r['step']}.", r["step"]
        h0 = a["start.thickness" if step == 1 else f"step{step - 1}.thickness"]
        applied = a[s + "sfcMassBalApplied"] + a[s + "basalMassBalApplied"]
        h_adv = a[s + "thickness"] + a[s + "calvingThickness"] - applied * a[s + "deltat"] / rho
        assert all(h0[c] > tt >= h_adv[c] for c in r["dropped"]), r
        crossed += len(r["dropped"])
    assert crossed == 18 and a["class.excluded"].size == 16 and a["class.carried"].size, crossed


@pytest.mark.parametrize("defect", list(_DEFECTS))
def test_the_drained_melt_row_is_red_on_a_defect(
    drained_bank: tuple[dict, dict, str], defect: str
) -> None:
    """The drained-melt row is red on each defect.

    The drained form booked everywhere, and the test read on the step start's column. Each change
    is checked to land.

    Args:
        drained_bank: The bank's leaves, arrays and grid file.
        defect: The defect injected.
    """
    rows = _misses(drained_bank, module_with(mass, *_DEFECTS[defect]))
    missed = sum(r["stage_rel"] > _TRANSPORT_ULP_CLASS for r in rows)
    print(f"\n{defect}: {missed} steps' stages missed")
    assert missed > 0, defect


def _booked(
    bank: tuple[dict, dict, str], step: int, en: types.ModuleType = energy
) -> tuple[np.ndarray, np.ndarray]:
    """The temperature process's booking of MALI's grounded and drained melt at a step.

    The process's ``finish`` under ``config_thermal_calculate_bmb``, on a column solve whose
    grounded melt (kg m^-2 s^-1) and drained melt (m/s per level) are MALI's for the step.

    Args:
        bank: The bank's leaves, arrays and grid file.
        step: The step, from 1.
        en: The energy module.

    Returns:
        The booked basal term with the drained melt and without it, in m of ice per year.
    """
    leaves, a, path = bank
    s = f"step{step}."
    cfg = config_from_namelist(
        f"config_ice_density = {leaves['run']['options']['config_ice_density']}\n"
    )
    mesh, frac = load_mpas_mesh(path), np.asarray(a["mesh.layerThicknessFractions"])
    process = en.temperature_process(
        surface_air_temperature=np.zeros(mesh.n_cells),
        basal_heat_flux=np.zeros(mesh.n_cells),
        layer_fractions=frac,
        layer_velocity_fn=lambda m, st, c, t: None,
        calculate_bmb=True,
    )
    out = {
        "grounded_basal_mass_bal": jnp.asarray(a[s + "groundedBasalMassBal"]),
        "drained_internal_melt_rate": jnp.asarray(a[s + "drainedInternalMeltRate"].T),
        "surface_temperature": jnp.zeros(mesh.n_cells),
    }
    st = ModelState(H=jnp.asarray(a[s + "thickness"]), u_edge=jnp.zeros(mesh.n_edges))
    new = process.finish(
        mesh,
        cfg,
        st,
        None,
        a[s + "deltat"].item(),
        0.0,
        (out, None),
        jnp.zeros((frac.size, mesh.n_cells)),
    )
    return np.asarray(new.thermal_bmb), np.asarray(new.thermal_bmb_undrained)


def _booking_misses(bank: tuple[dict, dict, str], en: types.ModuleType = energy) -> list[dict]:
    """Each step's booking against MALI's ``basalMassBal`` at the bank's columns.

    Args:
        bank: The bank's leaves, arrays and grid file.
        en: The energy module.

    Returns:
        Per step: the drained form's largest relative miss where MALI carries the drained melt,
        and whether the undrained form is MALI's where MALI drops it.
    """
    a, rho = bank[1], float(bank[0]["run"]["options"]["config_ice_density"])
    core, rows = a["core"], []
    for step in range(1, sum(k.endswith(".deltat") for k in a) + 1):
        drained, undrained = (x[core] for x in _booked(bank, step, en))
        dropped, kept = (m[core] for m in _mali_split(a, step))
        mali = (a[f"step{step}.basalMassBal"] / rho * SECONDS_PER_YEAR)[core]
        rows.append(
            dict(
                step=step,
                carried=int(kept.sum()),
                drained_rel=float(
                    (np.abs(drained[kept] - mali[kept]) / np.abs(mali[kept])).max(initial=0.0)
                ),
                dropped=int(dropped.sum()),
                undrained_exact=bool(np.array_equal(undrained[dropped], mali[dropped])),
            )
        )
    return rows


def test_the_drained_melt_is_booked_as_MALI_books_it_on_its_bank(
    drained_bank: tuple[dict, dict, str],
) -> None:
    """The temperature process books MALI's grounded and drained melt as MALI's ``basalMassBal``.

    MALI subtracts the drained melt (m/s) from the grounded melt (kg m^-2 s^-1) and applies the
    difference divided by the ice density (``mpas_li_thermal.F:2903``, ``:2942``;
    ``mpas_li_advection.F:596``, ``:1064``). At every step of the bank, from MALI's two terms, the
    process's drained form is MALI's ``basalMassBal`` per year to 1e-12 (the levels summed in
    another order) where MALI carries the drained melt, and its undrained form is MALI's exactly
    where MALI drops it.

    Args:
        drained_bank: The bank's leaves, arrays and grid file.
    """
    rows = _booking_misses(drained_bank)
    print("\n" + "\n".join(str(r) for r in rows))
    for r in rows:
        assert r["drained_rel"] <= 1.0e-12 and r["undrained_exact"], r
    assert all(r["carried"] for r in rows) and sum(r["dropped"] for r in rows) == 18, rows


@pytest.mark.parametrize("defect", list(_BOOKING_DEFECTS))
def test_the_booking_row_is_red_on_a_defect(
    drained_bank: tuple[dict, dict, str], defect: str
) -> None:
    """The booking row is red on each defect.

    The drained melt subtracted after the division by the ice density, and the undrained form
    booked with the drained melt. Each change is checked to land.

    Args:
        drained_bank: The bank's leaves, arrays and grid file.
        defect: The defect injected.
    """
    rows = _booking_misses(drained_bank, module_with(energy, *_BOOKING_DEFECTS[defect]))
    missed = sum(r["drained_rel"] > 1.0e-12 or not r["undrained_exact"] for r in rows)
    print(f"\n{defect}: {missed} steps missed")
    assert missed > 0, defect


def test_the_composer_hands_the_mass_equation_both_forms_and_the_toy_step_refuses_them() -> None:
    """The composer hands the mass equation both forms, and the toy step refuses them.

    `compose_from_config`'s basal provider under ``config_thermal_calculate_bmb`` is the pair (the
    shelf melt on both forms), read off the state's two thermal fields; a state without the
    undrained half is refused, and the fused toy step (no bed) refuses the pair.
    """
    from jaxmali.mesh.synthetic import synthetic_mask_adjacency
    from jaxmali.model import compose_from_config
    from jaxmali.solver.base import velocity_process

    mesh, state, bmb = _rig()
    vel = velocity_process(lambda m, s, c: s.u_edge)
    lines = (
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
        "config_dynamic_thickness = 10.0\nconfig_thermal_solver = 'temperature'\n"
        "config_thermal_calculate_bmb = .true.\n"
    )
    thermal = dict(
        layer_fractions=_FRAC,
        layer_velocity_fn=lambda m, s, c, t: s.u_layer,
        surface_air_temperature=np.full(mesh.n_cells, 250.0),
        basal_heat_flux=np.full(mesh.n_cells, 0.05),
    )

    def zero(t: float) -> jax.Array:
        return jnp.zeros(mesh.n_cells)

    procs = compose_from_config(
        mesh,
        config_from_namelist(lines),
        solver=vel,
        bed_topography=np.full(mesh.n_cells, 200.0),
        smb_fn=cast("Callable[[jax.Array], jax.Array] | None", zero),
        thermal=thermal,
        mask_adjacency=synthetic_mask_adjacency(mesh),
    )
    cont = [p for p in procs if p.__qualname__.split(".")[0] == "continuity_process"][0]
    st = state.with_(thermal_bmb=bmb.drained, thermal_bmb_undrained=bmb.undrained)
    out = cont(mesh, config_from_namelist(lines), st, None, 0.4, cast("jax.Array", 0.0))
    assert np.all(np.isfinite(np.asarray(out.H)))
    with pytest.raises(ValueError, match="thermal_bmb_undrained"):
        cont(
            mesh,
            config_from_namelist(lines),
            st.with_(thermal_bmb_undrained=None),
            None,
            0.4,
            cast("jax.Array", 0.0),
        )
    toy = continuity_process(bmb_fn=cast("Callable[..., jax.Array] | None", lambda t, s: bmb))
    with pytest.raises(NotImplementedError, match="after a stage's advection"):
        toy(mesh, config_from_namelist(lines), state, None, 0.4, cast("jax.Array", 0.0))
