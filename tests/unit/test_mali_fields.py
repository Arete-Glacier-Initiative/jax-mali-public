"""MALI's output variables, formed from a run's records.

Every provider names a variable of MALI's Registry, a declared variable with no provider refuses
before a run, and the providers' arithmetic is MALI's units and layout, on literal records (0
solves, no reference data: `solver/mali/fields.py`).
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from jaxmali.solver.mali import fields, registry
from jaxmali.solver.mali.fields import SCYR, Record, Statics, check_providers, provide

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _RecordOptions = TypedDict(
        "_RecordOptions",
        {
            "books": Any,
            "deltat_s": float,
            "state": Any,
            "t_s": float,
            "u_cells": np.ndarray | None,
            "xtime": str,
        },
    )
    _StaticsOptions = TypedDict(
        "_StaticsOptions",
        {
            "area_cell": np.ndarray,
            "bed": np.ndarray,
            "cells_on_edge": np.ndarray,
            "config": Any,
            "dv_edge": np.ndarray,
            "edge_projection": Any,
            "grid_field": Callable[[str], "np.ndarray | None"],
            "initial_extent": np.ndarray,
            "layer_fractions": np.ndarray,
            "mask_adjacency": Any,
        },
    )
    _GlobalStatsOptionsWithConfigSeaLevel = TypedDict(
        "_GlobalStatsOptionsWithConfigSeaLevel",
        {
            "config_ice_density": float,
            "config_ocean_density": float,
            "config_sea_level": float,
            "deltat": float | None,
        },
    )
    _GlobalStatsOptions = TypedDict(
        "_GlobalStatsOptions",
        {
            "config_ice_density": float,
            "config_ocean_density": float,
            "config_sea_level": float,
            "deltat": float | None,
        },
    )

N, NE, NL = 3, 4, 2  # cells, edges, layers (NL + 1 interfaces)


def _statics(**kw: object) -> Statics:
    cfg = types.SimpleNamespace(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)
    base: _StaticsOptions = dict(
        config=cfg,
        area_cell=np.ones(N),
        dv_edge=np.ones(NE),
        cells_on_edge=np.zeros((NE, 2), np.int64),
        bed=np.zeros(N),
        layer_fractions=np.full(NL, 1.0 / NL),
        mask_adjacency=None,
        initial_extent=np.ones(N, bool),
        edge_projection=None,
        grid_field=lambda name: None,
    )
    base.update(cast("Any", kw))
    return Statics(**base)


def _record(**kw: object) -> Record:
    base: _RecordOptions = dict(
        t_s=172800.0,
        xtime="2000-01-03_00:00:00",
        deltat_s=86400.0,
        state={"H": np.array([100.0, 200.0, 0.0])},
        u_cells=None,
        books=None,
    )
    base.update(cast("Any", kw))
    return Record(**base)


def test_every_PROVIDER_names_a_variable_of_MALIs_REGISTRY() -> None:
    """Every provider names a variable of MALI's Registry."""
    unknown = []
    for name in fields.PROVIDERS:
        try:
            registry.variable(name)
        except KeyError:
            unknown.append(name)
    assert not unknown, f"providers for names MALI's Registry does not hold: {unknown}"


def test_a_declared_variable_with_NO_PROVIDER_REFUSES_before_the_run() -> None:
    # a real Registry variable no provider forms: MALI writes it, so the run would not be MALI's
    """A declared variable with no provider refuses before the run."""
    orphan = next(v for v in sorted(registry.bank()["variables"]) if v not in fields.PROVIDERS)
    with pytest.raises(NotImplementedError, match=orphan):
        check_providers(["thickness", orphan])
    check_providers(["thickness", "deltat"])  # the control: every name provided
    check_providers(["thickness", orphan], analysis=(orphan,))  # an analysis member's own


def test_the_TIME_providers_are_MALIs_units() -> None:
    """The time providers are in MALI's units."""
    st, rec = _statics(), _record()
    assert float(provide("daysSinceStart", st, rec)) == 2.0  # days
    assert float(provide("deltat", st, rec)) == 86400.0  # s
    assert provide("xtime", st, rec) == "2000-01-03_00:00:00"
    # the startup record: no step has set the bounds (MALI's globalStats record 0)
    assert float(provide("allowableDtACFL", st, _record(startup=True, cfl_s=5.0))) == 0.0
    assert float(provide("allowableDtACFL", st, _record(cfl_s=5.0))) == 5.0
    assert float(provide("allowableDtDCFL", st, rec)) == 1.0e11


def test_the_VELOCITY_providers_convert_the_models_m_per_yr_to_MALIs_m_per_s() -> None:
    """The velocity providers convert the model's m/yr to MALI's m/s."""
    u = np.zeros((N, NL + 1, 2))
    u[:, 0, 0], u[:, 0, 1] = 3.0 * SCYR, 4.0 * SCYR  # the top interface, m/yr
    u[:, -1, 0] = 1.0 * SCYR
    st, rec = _statics(), _record(u_cells=u)
    np.testing.assert_array_equal(provide("surfaceSpeed", st, rec), np.full(N, 5.0))
    np.testing.assert_array_equal(
        cast("np.ndarray", provide("uReconstructX", st, rec))[:, 0], np.full(N, 3.0)
    )
    np.testing.assert_array_equal(fields.basal_speed(st, rec), np.full(N, 1.0))
    with pytest.raises(KeyError, match="velocity"):
        provide("surfaceSpeed", st, _record())


def test_the_BOOKS_are_MALIs_units_and_dHdt_is_step_end_to_step_end() -> None:
    """The books are in MALI's units, and dHdt is step end to step end."""
    books = {"sfcMassBalApplied": np.array([1.0, 2.0, 0.0]), "calvingThickness": np.ones(N)}
    st = _statics()
    rec = _record(books=books, prev_H=np.array([99.0, 200.0, 0.0]))
    # an applied rate of ice [m/yr] as MALI books it [kg m^-2 s^-1]
    np.testing.assert_allclose(
        cast("np.ndarray", provide("sfcMassBalApplied", st, rec)),
        books["sfcMassBalApplied"] * 910.0 / SCYR,
        rtol=0,
    )
    np.testing.assert_array_equal(provide("calvingThickness", st, rec), np.ones(N))  # m
    # MALI's dHdt: the change from the old thickness over the step, in m/yr
    np.testing.assert_allclose(
        cast("np.ndarray", provide("dHdt", st, rec)), [SCYR / 86400.0, 0.0, 0.0], rtol=1e-15
    )
    with pytest.raises(KeyError, match="faceMeltingThickness|sfcMassBalApplied"):
        fields.book(_record(), "sfcMassBalApplied")


def test_the_FACE_MELT_provider_is_the_steps_book_and_zero_where_the_step_books_none() -> None:
    """The face-melt provider is the step's book, and zero where the step books none.

    ``faceMeltingThickness`` [m] is the step's book (the face-melt process's ``before - H``,
    ``model.py``), and zero where the step books none: a case with
    ``config_front_mass_bal_grounded = 'none'`` (MALI zeroes the field,
    ``mpas_li_iceshelf_melt.F:176``) and the startup record (no step). Its value per cell is MALI's
    by ``test_vs_mali.py::test_the_face_melt_is_MALIs_on_the_antarctic_n3_fixture``.
    """
    st, fm = _statics(), np.array([0.0, 2.5, 0.0])
    assert fields.needs(["faceMeltingThickness"]) == {"faceMeltingThickness"}
    books = {"faceMeltingThickness": fm, "calvingThickness": np.ones(N)}
    np.testing.assert_array_equal(provide("faceMeltingThickness", st, _record(books=books)), fm)
    for rec in (_record(), _record(books={"calvingThickness": np.ones(N)}), _record(startup=True)):
        np.testing.assert_array_equal(provide("faceMeltingThickness", st, rec), np.zeros(N))


def test_the_COLUMN_fields_are_written_cells_by_levels() -> None:
    """The column fields are written cells by levels."""
    t = np.arange(NL * N, dtype=float).reshape(NL, N) + 250.0  # the model's (levels, cells)
    rec = _record(state={"H": np.ones(N), "T": t, "heat_dissipation": t * 1e-9})
    st = _statics()
    np.testing.assert_array_equal(provide("temperature", st, rec), t.T)
    np.testing.assert_array_equal(provide("heatDissipation", st, rec), (t * 1e-9).T)
    assert registry.variable("temperature")["dimensions"] == ("Time", "nCells", "nVertLevels")
    # the surface temperature at startup: no column has run, MALI holds the Registry default
    np.testing.assert_array_equal(
        provide("surfaceTemperature", st, _record(startup=True)), np.full(N, 273.15)
    )


def test_a_CARRIED_field_refuses_under_an_option_that_would_move_it() -> None:
    """A carried field refuses under an option that would move it."""
    st = _statics(options={"config_uplift_method": "none"}, input_field=lambda name: np.zeros(N))
    np.testing.assert_array_equal(provide("upliftRate", st, _record()), np.zeros(N))
    moved = _statics(options={"config_uplift_method": "data"}, input_field=lambda name: np.zeros(N))
    with pytest.raises(NotImplementedError, match="config_uplift_method"):
        provide("upliftRate", moved, _record())


def test_ANALYSIS_MEMBERS_read_MALIs_cellsOnEdge_and_regional_flux_finds_its_upwind_cell() -> None:
    """The analysis members read MALI's cellsOnEdge, and the regional flux finds its upwind cell.

    The regional grounding-line flux goes to the upwind cell's region (`analysis.upwind_cell`,
    MALI's 1-based `cellsOnEdge`); `fields.mali_cells_on_edge` hands it MALI's convention from the
    frame's 0-based one. Negative control: the frame's own array, passed through unconverted,
    assigns every edge to the cell one below.
    """
    from jaxmali.parameterizations.extent import MASK_GROUNDING_LINE
    from jaxmali.solver.mali.analysis import upwind_cell

    coe = np.asarray([[0, 1], [1, 2], [2, N]])  # the last edge's second cell is off the mesh
    st = _statics(cells_on_edge=coe)
    mali = fields.mali_cells_on_edge(st)
    np.testing.assert_array_equal(mali, [[1, 2], [2, 3], [3, 0]])
    gl = np.full(3, MASK_GROUNDING_LINE)
    nv = np.zeros((3, NL + 1))
    nv[:, 0] = [1.0, -1.0, 1.0]  # edge 0 flows 0 -> 1, edge 1 flows 2 -> 1, edge 2 out of cell 2
    _, up = upwind_cell({"edgeMask": gl, "cellsOnEdge": mali, "normalVelocity": nv})
    np.testing.assert_array_equal(up, [0, 2, 2])
    # on edges whose upwind cell is above 0 the 0-based array misses silently (one below)
    _, wrong = upwind_cell({"edgeMask": gl[1:], "cellsOnEdge": coe[1:], "normalVelocity": nv[1:]})
    np.testing.assert_array_equal(wrong, up[1:] - 1)


def _line_statics(n: int = 6) -> Statics:
    """A line of ``n`` marine cells (bed -1000 m), MALI's mask adjacency (pad slot ``n``).

    Args:
        n: The cell count.

    Returns:
        The line's statics.
    """
    from jaxmali.parameterizations.extent import MaskAdjacency

    left, right = np.arange(n) - 1, np.arange(n) + 1
    coc = np.stack([np.where(left < 0, n, left), np.where(right >= n, n, right)], axis=1)
    coe = np.stack([np.arange(n - 1), np.arange(1, n)], axis=1)
    adj = MaskAdjacency(n, np.full(n, 2), coc, np.zeros((0, 3), np.int64), coe)
    cfg = types.SimpleNamespace(
        rho_ice=910.0,
        rho_ocean=1028.0,
        sea_level=0.0,
        dynamic_thickness=10.0,
        fed_tip_rule="none",
    )
    return Statics(
        config=cfg,
        area_cell=np.full(n, 4.0e6),
        dv_edge=np.full(n - 1, 2.0e3),
        cells_on_edge=coe,
        bed=np.full(n, -1000.0),
        layer_fractions=np.full(NL, 1.0 / NL),
        mask_adjacency=adj,
        initial_extent=np.ones(n, bool),
        edge_projection=None,
        grid_field=lambda name: None,
    )


def _closure_step(dt: float, a: float) -> types.SimpleNamespace:
    """The literal step: face melt, continuity across the grounding line, then calving.

    Args:
        dt: The step, in seconds.
        a: Each cell's area.

    Returns:
        The thickness at each stage, the step's books, and its edges and regions.
    """
    h_prev = np.array([2000.0, 1500.0, 1200.0, 400.0, 5.0, 0.0])
    fm = np.array([0.0, 0.0, 100.0, 0.0, 0.0, 0.0])
    h1 = h_prev - fm
    smb = np.where(h1 > 0.0, 0.365, 0.0)  # m/yr: 1 mm in the step
    bmb = np.array([0.0, 0.0, -3.65, -3.65, -3.65, 0.0])  # the floating cells at h1
    tr = np.array([0.0, -10.0, 10.0, 0.0, 0.0, 0.0])
    h2 = h1 + (smb + bmb) * dt / SCYR + tr
    cal = np.array([0.0, 3.0, 0.0, 0.0, h2[4], 0.0])
    h3 = h2 - cal
    flux = np.zeros(5)
    flux[1] = 10.0 * a / (2.0e3 * dt) * SCYR  # m^2/yr, cell 1 -> cell 2
    region = np.zeros((6, 2), np.int64)
    region[:3, 0] = region[3:, 1] = 1
    nv = np.zeros((5, NL + 1))
    nv[1] = 1.0  # the GL edge's upwind cell is cell 1 (region 0)
    return types.SimpleNamespace(
        h_prev=h_prev,
        fm=fm,
        h1=h1,
        smb=smb,
        bmb=bmb,
        h2=h2,
        cal=cal,
        h3=h3,
        flux=flux,
        region=region,
        nv=nv,
    )


def _assert_the_variant_closes(
    stats: Callable[[str], tuple[dict, dict, dict, dict]],
    misses: Callable[..., tuple[float, float]],
    names: tuple[str, ...],
    k: float,
    a: float,
) -> None:
    """MALI's members miss by the class changes, and the variant closes.

    Args:
        stats: The step's members under a closure rule.
        misses: Each half's miss, from the members.
        names: The closure's global members.
        k: The flux of one metre of ice over the step.
        a: Each cell's area.
    """
    from jaxmali.solver.mali import analysis

    # 1. the default: no member, and MALI's members miss by the class changes, mirrored
    g, r, g0, r0 = stats("mali")
    assert not set(names) & set(g) and not set(analysis.CLOSURE_REGIONAL_MEMBERS) & set(r)
    mg, mf = misses(g, g0)
    assert abs(mg - (-1100.0 - 3.0) * k * a) < 1e-9 * k * a * 4700, mg / (k * a)
    assert abs(mf + mg) < 1e-9 * k * a * 4700, mf / (k * a)
    # 2. the variant closes each half, globally and per region, MALI's members unchanged
    gv, rv, _, _ = stats("per_step")
    assert {n: gv[n] for n in g} == g and all(np.array_equal(rv[n], r[n]) for n in r)
    tol = 1e-12 * k * a * 4700
    assert abs(mg - sum(gv[n] for n in names[:3])) < tol
    assert abs(mf - sum(gv[n] for n in names[3:])) < tol
    rmg, rmf = misses(rv, r0, "regional")
    rn = analysis.CLOSURE_REGIONAL_MEMBERS
    assert np.abs(rmg - sum(rv[n] for n in rn[:3])).max() < tol
    assert np.abs(rmf - sum(rv[n] for n in rn[3:])).max() < tol
    # 3. each stage's term is its class change, mirrored between the halves
    want = dict(zip(names, (-1100.0, 0.0, -3.0, 1100.0, 0.0, 3.0)))
    for n, w in want.items():
        assert abs(gv[n] - w * k * a) < tol, (n, gv[n] / (k * a))
    for i, n in enumerate(rn):
        assert abs(rv[n].sum() - gv[names[i]]) < tol, n


def test_the_BUDGET_CLOSURE_RULE_per_step_CLOSES_each_half_and_each_stage_is_its_CLASS_CHANGE() -> (
    None
):
    """Per step, the budget closure closes each half, each stage's term its class change.

    ``budget_closure_rule`` (``core/variants.py`` FO_MODES), on a literal step of the writer's own
    books (``fields.closure_inputs``, what ``analysis_fields`` adds under the variant). The face
    melt floats a grounded column (cell 2, 1,200 -> 1,100 m below flotation at 1,129.7 m);
    continuity carries 10 m across the grounding-line edge (cells 1 -> 2) with SMB and sub-shelf
    melt; calving removes 3 m of grounded ice (cell 1) and a thin floating cell (4).

    1. Under the default (``mali``) the writer adds no stage input and no member is formed: the
       analysis is MALI's members alone, and MALI's members miss each half by the class changes,
       mirrored (grounded -1,103 k a, the floated column's 1,100 and fab1754df31's unbooked grounded
       calving's 3; k = rho_i / (dt / scyr), a = areaCell).
    2. Under ``per_step`` each half closes per step, globally and per region, MALI's members
       unchanged.
    3. Each stage's term is that stage's class change: the face melt's is the floated column at its
       face-melted thickness (grounded -1,100 k a, floating +1,100 k a); continuity's is 0 (every
       cross-class move is the GL flux, booked); calving's is the grounded calving MALI fab1754df31
       books to the floating half (grounded -3 k a, floating +3 k a).
    """
    import jax

    from jaxmali.solver.mali import analysis

    jax.config.update("jax_enable_x64", True)
    dt, a, rho = 86400.0, 4.0e6, 910.0
    k = rho / (dt / SCYR)
    kw: _GlobalStatsOptionsWithConfigSeaLevel = dict(
        deltat=dt, config_ice_density=rho, config_ocean_density=1028.0, config_sea_level=0.0
    )
    step = _closure_step(dt, a)

    def stats(closure: str) -> tuple[dict, dict, dict, dict]:
        st = _line_statics()
        st.config.budget_closure_rule = closure
        books = dict(
            thicknessBeforeContinuity=step.h1,
            thicknessAfterContinuity=step.h2,
            calvingThickness=step.cal,
            faceMeltingThickness=step.fm,
            sfcMassBalApplied=step.smb,
            basalMassBalApplied=step.bmb,
            layerThicknessEdgeFluxSum=step.flux,
        )
        rec = _record(state={"H": step.h3}, books=books, prev_H=step.h_prev)
        f_edge, _ = fields.grounding_line_flux(st, rec)
        inputs = dict(
            cellMask=fields.masks(st, step.h3, rec, "end")[0],
            thickness=step.h3,
            areaCell=st.area_cell,
            calvingThickness=step.cal,
            faceMeltingThickness=step.fm,
            groundedToFloatingThickness=fields.grounded_to_floating(st, rec),
            sfcMassBalApplied=fields.smb_applied(st, rec),
            groundedSfcMassBalApplied=fields.grounded_smb_applied(st, rec),
            basalMassBalApplied=fields.bmb_applied(st, rec),
            groundedBasalMassBalApplied=fields.grounded_bmb(st, rec),
            floatingBasalMassBalApplied=fields.floating_bmb(st, rec),
            fluxAcrossGroundingLine=f_edge,
            dvEdge=st.dv_edge,
            edgeMask=fields.masks(st, step.h2, rec, "after")[2],
            normalVelocity=step.nv,
            cellsOnEdge=fields.mali_cells_on_edge(st),
            regionCellMasks=step.region,
        )
        if fields.closure_budget(st):
            inputs.update(fields.closure_inputs(st, rec))
        prev = dict(
            cellMask=fields.masks(st, step.h_prev, rec, "step_start")[0],
            thickness=step.h_prev,
            areaCell=st.area_cell,
            regionCellMasks=step.region,
        )
        g, r = analysis.global_stats(inputs, **kw), analysis.regional_stats(inputs, **kw)
        return g, r, analysis.global_stats(prev, **kw), analysis.regional_stats(prev, **kw)

    def misses(m: dict, m0: dict, p: str = "") -> tuple[float, float]:
        name = {"": ("groundedIceVolume", "floatingIceVolume")}.get(
            p, ("regionalGroundedIceVolume", "regionalFloatingIceVolume")
        )
        dvg = k * (m[name[0]] - m0[name[0]])
        dvf = k * (m[name[1]] - m0[name[1]])
        if p:
            s = {
                x: m["regionalSum" + x]
                for x in (
                    "GroundedSfcMassBal",
                    "FloatingSfcMassBal",
                    "GroundedBasalMassBal",
                    "FloatingBasalMassBal",
                    "GroundingLineFlux",
                    "GroundingLineMigrationFlux",
                    "FaceMeltingFlux",
                    "CalvingFlux",
                )
            }
        else:
            s = {
                x: m[y]
                for x, y in (
                    ("GroundedSfcMassBal", "totalGroundedSfcMassBal"),
                    ("FloatingSfcMassBal", "totalFloatingSfcMassBal"),
                    ("GroundedBasalMassBal", "totalGroundedBasalMassBal"),
                    ("FloatingBasalMassBal", "totalFloatingBasalMassBal"),
                    ("GroundingLineFlux", "groundingLineFlux"),
                    ("GroundingLineMigrationFlux", "groundingLineMigrationFlux"),
                    ("FaceMeltingFlux", "totalFaceMeltingFlux"),
                    ("CalvingFlux", "totalCalvingFlux"),
                )
            }
        mg = dvg - (
            s["GroundedSfcMassBal"]
            + s["GroundedBasalMassBal"]
            - s["GroundingLineFlux"]
            - s["FaceMeltingFlux"]
            - s["GroundingLineMigrationFlux"]
        )
        mf = dvf - (
            s["FloatingSfcMassBal"]
            + s["FloatingBasalMassBal"]
            + s["GroundingLineFlux"]
            + s["GroundingLineMigrationFlux"]
            - s["CalvingFlux"]
        )
        return mg, mf

    names = analysis.CLOSURE_GLOBAL_MEMBERS
    _assert_the_variant_closes(stats, misses, names, k, a)
    st = _line_statics()
    st.config.budget_closure_rule = "elsewhere"
    with pytest.raises(ValueError, match="budget_closure_rule"):
        fields.closure_budget(st)
