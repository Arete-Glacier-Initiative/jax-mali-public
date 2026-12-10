"""The per-step closure members on MALI's own run (`fidelity`, 0 solves: MALI ran, we read).

MALI's grounded and floating halves do not close per step: a column that changes class inside a
step moves its volume between the halves, and MALI books that move only as
``groundingLineMigrationFlux``, on the post-continuity masks. ``budget_closure_rule = per_step`` (a
declared variant, ``analysis.closure_members``) adds each half's unbooked flux at the face melt, the
continuity and the calving stage. This row forms those six members (and their regional twins) from
MALI's own per-step fields and its own booked members — MALI's stats files, the members as MALI
wrote them — and holds each half's per-step change in MALI's own volumes to them.

The fixture (the analysis members' loaders, ``test_analysis_members_vs_mali.py``): ``mali_full``,
the production configuration's MALI (``fab1754df31``), 15 years, every step written (31 records).
It has no face melt (``config_front_mass_bal_grounded = 'none'``), so the face-melt stage's members
are zero here; the continuity and calving stages act on every step.

The stages, per step: 0 the previous record (MALI's stored ``thickness`` and ``cellMask``); 1
``H0 - faceMeltingThickness``; 2 ``H + calvingThickness`` (``restoreThickness`` 0, asserted where
stored); 3 the record (stored). Stages 1 and 2's masks are ``extent.mali_masks`` (its bits asserted
against MALI's stored masks by the analysis members' row).

The clauses, every step, both halves, globally and per region:

1. MALI's members alone miss (the negative control, asserted to fire): by more than the band on some
   step, and the grounded half on every step, by -306.5 ... -337.9 Gt/a in each whole year's mean
   from its global stats, and by -359.6 ... -394.9 from the regions' sum (MALI's regional
   grounding-line flux is on the analysis-time edges, its global one on the advection-time edges;
   ``analysis.py``'s regional differences);
2. MALI's members with the six close each half to the summation band ``4 n eps k sum_s sum(a H_s)``
   (the four stages' volumes summed in another order than MALI's);
3. the face-melt and calving stages move volume between the halves only: grounded + floating is 0 to
   the band (the face melt and calving remove ice that is there, booked).

Banked before any assert: ``budget_closure_vs_mali_<fixture>.json`` (per step, Gt/a).
"""

import glob
import json
import os
import types

import numpy as np
import pytest
import test_analysis_members_vs_mali as gs1
from analysis_member_records import fixture_path

from jaxmali.parameterizations import extent
from jaxmali.runtime.records import artifacts_dir
from jaxmali.solver.mali import analysis

pytestmark = pytest.mark.benchmark

EPS = float(np.finfo(np.float64).eps)
SCYR = analysis.SCYR
GT = 1e12
_FIXTURES = ("mali_full",)
_STAGES = ("StepStart", "BeforeContinuity", "AfterContinuity")


def _steps(name: str) -> tuple:
    """MALI's per-step records, each with the previous record's state and MALI's stats at both ends.

    Args:
        name: The fixture.

    Returns:
        ``(steps, cfg, adjacency)``: per step, MALI's fields at the record, the previous record's
        state and MALI's stats at both ends; the configuration; and the mask adjacency.
    """
    if not (os.environ.get("JAXMALI_RUNS_DIR") and os.environ.get("JAXMALI_DATA")):
        pytest.skip("environment: JAXMALI_RUNS_DIR / JAXMALI_DATA not set")
    got = gs1.fixture_records(name)
    recs, cfg = got["records"], got["cfg"]
    assert recs[0]["startup"], "hist_08's first record is the startup write"
    assert cfg["face_melt"] == "none", cfg
    root = fixture_path(gs1.FIXTURES[name]["root"])
    adj = extent.load_mask_adjacency(
        sorted(glob.glob(os.path.join(root, "output_flux_all_timesteps_*.nc")))[0]
    )
    r = recs[0]
    prev = dict(H=r["fields"]["thickness"], cm=r["fields"]["cellMask"])
    prev.update(g=r["mali_global"], r=r["mali_regional"])
    recs = recs[1:]
    steps = []
    for rec in recs:
        steps.append(dict(rec=rec, prev=prev))
        f = rec["fields"]
        prev = dict(
            H=f["thickness"], cm=f["cellMask"], g=rec["mali_global"], r=rec["mali_regional"]
        )
    return steps, cfg, adj


def _mask(adj: extent.MaskAdjacency, h: np.ndarray, bed: np.ndarray, cfg: dict) -> np.ndarray:
    cm, _vm, _em = extent.mali_masks(
        adj,
        h,
        bed,
        rho_ice=cfg["rhoi"],
        rho_ocean=cfg["rhow"],
        sea_level=cfg["sea_level"],
        dynamic_thickness=cfg["dynamic_thickness"],
    )
    return np.asarray(cm)


def _stage_fields(step: dict, cfg: dict, adj: extent.MaskAdjacency) -> dict:
    f = step["rec"]["fields"]
    fm = np.asarray(f.get("faceMeltingThickness", np.zeros_like(f["thickness"])), np.float64)
    h0 = np.asarray(step["prev"]["H"], np.float64)
    h1 = h0 - fm
    h2 = np.asarray(f["thickness"], np.float64) + np.asarray(f["calvingThickness"], np.float64)
    bed = np.asarray(f["bedTopography"], np.float64)
    return {
        "thicknessStepStart": h0,
        "cellMaskStepStart": np.asarray(step["prev"]["cm"]),
        "thicknessBeforeContinuity": h1,
        "cellMaskBeforeContinuity": _mask(adj, h1, bed, cfg),
        "thicknessAfterContinuity": h2,
        "cellMaskAfterContinuity": _mask(adj, h2, bed, cfg),
    }


def _misses(now: dict, before: dict, dt: float, rho: float, regional: bool) -> tuple:
    """Each half's per-step miss under MALI's members alone, from MALI's stats at both ends.

    Args:
        now: MALI's stats at the step's end.
        before: MALI's stats at its start.
        dt: The step, in seconds.
        rho: The ice density.
        regional: Whether the stats are the regional ones.

    Returns:
        The grounded half's miss and the floating half's.
    """
    k = rho / (dt / SCYR)
    p = "regional" if regional else ""

    def m(name: str) -> np.ndarray:
        if regional:
            name = {
                "totalGroundedSfcMassBal": "regionalSumGroundedSfcMassBal",
                "totalFloatingSfcMassBal": "regionalSumFloatingSfcMassBal",
                "totalGroundedBasalMassBal": "regionalSumGroundedBasalMassBal",
                "totalFloatingBasalMassBal": "regionalSumFloatingBasalMassBal",
                "groundingLineFlux": "regionalSumGroundingLineFlux",
                "groundingLineMigrationFlux": "regionalSumGroundingLineMigrationFlux",
                "totalFaceMeltingFlux": "regionalSumFaceMeltingFlux",
                "totalCalvingFlux": "regionalSumCalvingFlux",
            }[name]
        return np.asarray(now.get(name, 0.0), np.float64)

    vg = ("regionalGroundedIceVolume" if p else "groundedIceVolume",)[0]
    vf = ("regionalFloatingIceVolume" if p else "floatingIceVolume",)[0]
    dvg = k * (np.asarray(now[vg], np.float64) - np.asarray(before[vg], np.float64))
    dvf = k * (np.asarray(now[vf], np.float64) - np.asarray(before[vf], np.float64))
    mg = dvg - (
        m("totalGroundedSfcMassBal")
        + m("totalGroundedBasalMassBal")
        - m("groundingLineFlux")
        - m("totalFaceMeltingFlux")
        - m("groundingLineMigrationFlux")
    )
    mf = dvf - (
        m("totalFloatingSfcMassBal")
        + m("totalFloatingBasalMassBal")
        + m("groundingLineFlux")
        + m("groundingLineMigrationFlux")
        - m("totalCalvingFlux")
    )
    return mg, mf


def _step(st: dict, cfg: dict, adj: extent.MaskAdjacency, rho: float) -> types.SimpleNamespace:
    """One step's stages, the six members on MALI's own run, MALI's misses, and the summation band.

    Args:
        st: The step: MALI's record and the previous record's state.
        cfg: The fixture's configuration.
        adj: The mesh's mask adjacency.
        rho: The ice density.

    Returns:
        The record, its time step, its fields with the stages', the six members globally and per
        region, each half's miss globally and per region, the cells' areas and the band.
    """
    rec = st["rec"]
    f, dt = rec["fields"], rec["deltat"]
    k = rho / (dt / SCYR)
    if "restoreThickness" in f:
        assert not np.any(f["restoreThickness"]), "the stages assume no restore"
    stage = _stage_fields(st, cfg, adj)
    fields = {**f, **stage}
    u = analysis.closure_members(fields, rec["mali_global"], deltat=dt, config_ice_density=rho)
    ur = analysis.closure_members(
        fields,
        rec["mali_regional"],
        deltat=dt,
        config_ice_density=rho,
        region=f["regionCellMasks"],
    )
    mg, mf = _misses(rec["mali_global"], st["prev"]["g"], dt, rho, False)
    rmg, rmf = _misses(rec["mali_regional"], st["prev"]["r"], dt, rho, True)
    a = np.asarray(f["areaCell"], np.float64)
    vols = sum(float(np.sum(a * np.abs(stage[f"thickness{s}"]))) for s in _STAGES)
    vols += float(np.sum(a * np.abs(f["thickness"])))
    band = 4.0 * a.size * EPS * k * vols
    return types.SimpleNamespace(
        rec=rec, dt=dt, fields=fields, u=u, ur=ur, mg=mg, mf=mf, rmg=rmg, rmf=rmf, a=a, band=band
    )


def _row(step: types.SimpleNamespace, g_names: tuple, r_names: tuple) -> dict:
    """One step's banked row: MALI's misses, the residuals with the six, the mirror sums, the band.

    Args:
        step: One step's members, misses and band.
        g_names: The six global members' names, the grounded half's three first.
        r_names: The six regional members' names, in the same order.

    Returns:
        The row, in Gt/a where its keys say so.
    """
    row = dict(
        xtime=step.rec["xtime"],
        dt_days=step.dt / 86400.0,
        band_Gt=step.band / GT,
        miss_grounded_Gt=float(step.mg) / GT,
        miss_floating_Gt=float(step.mf) / GT,
        members_Gt={n: step.u[n] / GT for n in g_names},
        resid_grounded=float(step.mg - sum(step.u[n] for n in g_names[:3])),
        resid_floating=float(step.mf - sum(step.u[n] for n in g_names[3:])),
        resid_regional_max=float(
            max(
                np.abs(step.rmg - sum(step.ur[n] for n in r_names[:3])).max(),
                np.abs(step.rmf - sum(step.ur[n] for n in r_names[3:])).max(),
            )
        ),
        regional_miss_max_Gt=float(max(np.abs(step.rmg).max(), np.abs(step.rmf).max())) / GT,
        regional_sum_miss_grounded_Gt=float(np.sum(step.rmg)) / GT,
        regional_miss_grounded_Gt=(np.asarray(step.rmg) / GT).tolist(),
        mirror_face_melt=float(step.u[g_names[0]] + step.u[g_names[3]]),
        mirror_calving=float(step.u[g_names[2]] + step.u[g_names[5]]),
        band=step.band,
    )
    return row


_RUNS: dict = {}


def _run(name: str) -> dict:
    if name in _RUNS:
        return _RUNS[name]
    import jax

    jax.config.update("jax_enable_x64", True)
    steps, cfg, adj = _steps(name)
    rho = cfg["rhoi"]
    g_names, r_names = analysis.CLOSURE_GLOBAL_MEMBERS, analysis.CLOSURE_REGIONAL_MEMBERS
    rows = []
    for st in steps:
        step = _step(st, cfg, adj, rho)
        rows.append(_row(step, g_names, r_names))
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, f"budget_closure_vs_mali_{name}.json"), "w") as fh:
        json.dump(dict(fixture=name, rows=rows), fh, indent=1)
    _RUNS[name] = dict(rows=rows)
    return _RUNS[name]


@pytest.mark.parametrize("name", _FIXTURES)
def test_MALIs_members_alone_MISS_each_half_per_step(name: str) -> None:
    """Clause 1, the negative control: MALI's own members do not close its own halves.

    Args:
        name: The fixture.
    """
    rows = _run(name)["rows"]
    worst = max(
        max(abs(r["miss_grounded_Gt"]), abs(r["miss_floating_Gt"])) / r["band_Gt"] for r in rows
    )
    assert worst > 1e3, f"{name}: MALI's members close its halves to {worst:.3g} bands"
    if name == "mali_full":
        by_year: dict = {}
        for r in rows:  # a step ending at a year's first instant is the year before's
            t = r["xtime"]
            y = int(t[:4]) - (1 if t[5:19] == "01-01_00:00:00" else 0)
            by_year.setdefault(y, []).append(
                (r["dt_days"], r["miss_grounded_Gt"], r["regional_sum_miss_grounded_Gt"])
            )
        days = {y: sum(d for d, _, _ in v) for y, v in by_year.items()}
        assert all(abs(d - 365.0) < 1e-6 for d in days.values()), days
        glob = {y: sum(d * m for d, m, _ in v) / days[y] for y, v in by_year.items()}
        reg = {y: sum(d * m for d, _, m in v) / days[y] for y, v in by_year.items()}
        assert len(glob) == 15 and all(r["miss_grounded_Gt"] < 0.0 for r in rows), glob
        assert max(glob.values()) < -300.0, glob
        # the asserted figures are the regions' sum (-394.9 ... -359.6 by year): MALI's regional
        # grounding-line flux is on the analysis-time edges by upwind cell, its global one on the
        # advection-time edges (analysis.py's regional differences), ~55 Gt/a apart here
        assert round(min(reg.values()), 1) == -394.9 and round(max(reg.values()), 1) == -359.6, reg


@pytest.mark.parametrize("name", _FIXTURES)
def test_the_CLOSURE_members_close_each_half_per_step_on_MALIs_own_run(name: str) -> None:
    """Clauses 2-3: MALI's members with the six close each half, globally and per region.

    The face-melt and calving stages move volume between the halves only.

    Args:
        name: The fixture.
    """
    rows = _run(name)["rows"]
    for r in rows:
        assert abs(r["resid_grounded"]) <= r["band"], (name, r["xtime"], r["resid_grounded"])
        assert abs(r["resid_floating"]) <= r["band"], (name, r["xtime"], r["resid_floating"])
        assert r["resid_regional_max"] <= r["band"], (name, r["xtime"], r["resid_regional_max"])
        assert abs(r["mirror_face_melt"]) <= r["band"], (name, r["xtime"], r["mirror_face_melt"])
        assert abs(r["mirror_calving"]) <= r["band"], (name, r["xtime"], r["mirror_calving"])
