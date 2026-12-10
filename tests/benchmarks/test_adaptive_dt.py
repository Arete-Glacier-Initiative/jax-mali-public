"""Benchmark gates: the adaptive-step law against MALI's own deltat records.

Benchmark gates: our adaptive-dt law against MALI's own deltat records, law to law: our schedule
computed from MALI's states, never MALI's deltat as an input.

Coverage is asserted, not assumed: the exact rows evaluate the law on states carrying MALI's own
``normalVelocity`` (the very field its CFL loop read), so agreement is expected to the whole-second
floor; the one projection row (the 2000 input state carries only ``uReconstructX/Y``) reconstructs
edge-normal velocities from cell values, a different field (0.2 d class), and says so. The first
globalStats record is the t=0 startup write of the initialized deltat (config_dt), not a step:
comparisons start at the records whose daysSinceStart advance. Where mid-run states are not staged
the full-series gate is not substituted with a weaker fixture: it is staged for the large instance
(test_full_series_staged_for_large_instance).
"""

import glob
import json
import os
import subprocess
import types
from typing import cast

import jax
import numpy as np
import pytest
import xarray as xr

jax.config.update("jax_enable_x64", True)
from typing import TYPE_CHECKING

import jax.numpy as jnp

from jaxmali.core.config import config_from_namelist
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.mesh.io import file_edge_map, load_mpas_mesh
from jaxmali.model import adaptive_dt
from jaxmali.runtime.records import artifacts_dir
from jaxmali.validation.conformance import check_run_directory

if TYPE_CHECKING:
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec
    from typing import Any

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh

pytestmark = pytest.mark.benchmark

REFERENCE_DIR = os.environ.get("JAXMALI_REFERENCE_DIR")
_HIST = REFERENCE_DIR and os.path.join(REFERENCE_DIR, "production", "hist_08")
#: The AIS 8 km input grid, under the data root's `inputs/` (`$JAXMALI_DATA`): the
#: reference tree's variable does not cover it (that is MALI's outputs, this is MALI's input
#: bundle).
_DATA_DIR = os.environ.get("JAXMALI_DATA", "")
_AIS_GRID = (
    os.path.join(_DATA_DIR, "inputs", "AIS_8to30km_r01_20220906_muCap.nc") if _DATA_DIR else ""
)


def _ais_grid_or_skip() -> str:
    """The production case's grid, or a skip.

    The rows below read the production case's MESH as well as its outputs, and the two are staged
    from different places, so the grid needs its own guard rather than riding `_HIST`'s.

    Returns:
        The grid's path.
    """
    if not os.path.exists(_AIS_GRID):
        pytest.skip(
            "AIS grid absent — export JAXMALI_DATA=<data root> (the grid is "
            "$JAXMALI_DATA/inputs/AIS_8to30km_r01_20220906_muCap.nc)"
        )
    return _AIS_GRID


def _bank(name: str, payload: object) -> None:
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    path = os.path.join(art, "adaptive_dt_gate.json")
    data = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    data[name] = payload
    with open(path, "w") as f:
        json.dump(data, f, indent=1)


def _layer_midpoints_myr(nv_file: "np.ndarray", fmap: "np.ndarray") -> "jax.Array":
    """MALI's layer velocities at the interface midpoints [m/yr].

    MALI's layer velocities: interface-pair midpoints
    (li_layer_normal_velocity), file edges subset onto mesh edges, m/yr.

    Args:
        nv_file: MALI's ``layerNormalVelocity`` on the file's edges.
        fmap: The file-to-mesh edge map.

    Returns:
        The layer velocities on the mesh's edges.
    """
    nv = nv_file[fmap]  # (E, nIf), m/s
    mid = 0.5 * (nv[:, :-1] + nv[:, 1:]) * SECONDS_PER_YEAR
    return jnp.asarray(np.ascontiguousarray(mid.T))  # (L, E)


def test_hist_sequence_matches_mali_records() -> None:
    """Our CFL step against MALI's recorded deltat at every staged boundary state.

    The sequence gate: for every staged hist boundary state, our law's
    CFL step vs MALI's recorded deltat (exact rows <= 1 s — the states carry
    MALI's own normalVelocity and dt is floored to whole seconds), our
    alignment term vs MALI's recorded remainder steps (pure alarm
    arithmetic), and the projection row at its stated 0.5 d envelope. The
    0.2 d cross-validation from the survey becomes asserted rows here.
    """
    if not (_HIST and os.path.isdir(os.path.join(_HIST, "output"))):
        pytest.skip("hist_08 outputs not staged")
    g = xr.open_dataset(os.path.join(_HIST, "output", "globalStats.nc"))
    days = g["daysSinceStart"].values.squeeze()
    deltat = g["deltat"].values.squeeze()
    _ais_grid_or_skip()
    cfg = config_from_namelist(open(os.path.join(_HIST, "namelist.landice")).read())
    mesh = load_mpas_mesh(_AIS_GRID)
    fmap = np.asarray(file_edge_map(_AIS_GRID))
    interval_s = cast("float", cfg.adaptive_force_interval) * SECONDS_PER_YEAR

    # record i is the step ending at days[i]; its start is days[i] - deltat[i].
    restart_rows = _restart_rows(cfg, days, deltat, fmap, interval_s, mesh)
    # The projection row: the 2000 input state has uReconstruct only.
    _bank_projection_row(cfg, deltat, fmap, mesh, restart_rows.rows, restart_rows.starts_s)
    # Coverage asserted: the gate must have real rows to be evidence.
    # 2 alignment pairs is all the staged run contains: 2003's remainder
    # step was never taken (the test run ends mid-interval at day 1368).
    assert restart_rows.exact >= 3 and restart_rows.aligned >= 2, (
        f"coverage lost: exact={restart_rows.exact} aligned={restart_rows.aligned}"
    )
    for r in restart_rows.rows:
        if r["kind"] == "exact":
            assert abs(r["diff_s"]) <= 1.0, f"{r['year']}: exact row off by {r['diff_s']:.1f} s"
        elif r["kind"] == "alignment":
            assert abs(r["diff_s"]) <= 1.0, f"{r['year']}: alignment off by {r['diff_s']:.1f} s"
        else:
            assert abs(r["diff_s"]) <= 0.5 * 86400.0, (
                f"projection row off by {r['diff_s'] / 86400:.3f} d (envelope 0.5 d — the "
                "reconstructed-cell-velocity field, not MALI's edge field; stated, not widened)"
            )


def _restart_rows(
    cfg: "Config",
    days: "np.ndarray",
    deltat: "np.ndarray",
    fmap: "np.ndarray",
    interval_s: "float",
    mesh: "Mesh",
) -> "types.SimpleNamespace":
    """Our step against MALI's at each restart, and the exact and aligned counts.

    Args:
        cfg: The case's configuration.
        days: MALI's day of each step's end.
        deltat: MALI's steps [s].
        fmap: The file's edge map onto the mesh's edges.
        interval_s: The forcing interval [s].
        mesh: The case's mesh.

    Returns:
        A namespace: ``aligned``, the restarts whose step our alignment arithmetic reproduces;
        ``exact``, the restarts whose step our rule gives exactly; ``rows``, each restart's row: our
        step against MALI's; ``starts_s``, MALI's step starts [s].
    """
    starts_s = days * 86400.0 - deltat
    rows, exact, aligned = cast("list[dict[str, Any]]", []), 0, 0
    for year, fname in (
        (2001, "rst.2001-01-01.nc"),
        (2002, "rst.2002-01-01.nc"),
        (2003, "rst.2003-01-01.nc"),
    ):
        path = os.path.join(cast("str", _HIST), "output", fname)
        if not os.path.exists(path):
            continue
        t_s = (year - 2000) * interval_s
        (idx,) = np.where(np.abs(starts_s - t_s) < 1.0)
        if idx.size != 1:
            continue
        with xr.open_dataset(path) as ds:
            nv = ds["normalVelocity"].values[0]
            u_layer = _layer_midpoints_myr(nv, fmap)
        state = ModelState(
            H=jnp.zeros(mesh.n_cells), u_edge=jnp.zeros(mesh.n_edges), u_layer=u_layer
        )
        ours = float(adaptive_dt(mesh, state, cfg, jnp.asarray(t_s)))
        mali = float(deltat[idx[0]])
        rows.append(dict(year=year, kind="exact", ours_s=ours, mali_s=mali, diff_s=ours - mali))
        exact += 1
        # The remainder step MALI took next: pure alignment arithmetic.
        nxt = idx[0] + 1
        if nxt < len(deltat):
            to_next = (np.floor((t_s + mali) / interval_s) + 1.0) * interval_s - (t_s + mali)
            rows.append(
                dict(
                    year=year,
                    kind="alignment",
                    ours_s=float(to_next),
                    mali_s=float(deltat[nxt]),
                    diff_s=float(to_next - deltat[nxt]),
                )
            )
            aligned += 1
    return types.SimpleNamespace(aligned=aligned, exact=exact, rows=rows, starts_s=starts_s)


def _bank_projection_row(
    cfg: "Config",
    deltat: "np.ndarray",
    fmap: "np.ndarray",
    mesh: "Mesh",
    rows: "list[dict[str, Any]]",
    starts_s: "np.ndarray",
) -> "None":
    """Add the projection row from the grid's velocity, bank the rows and print them.

    Args:
        cfg: The case's configuration.
        deltat: MALI's steps [s].
        fmap: The file's edge map onto the mesh's edges.
        mesh: The case's mesh.
        rows: Each restart's row: our step against MALI's.
        starts_s: MALI's step starts [s].
    """
    with xr.open_dataset(_AIS_GRID) as ds:
        ux, uy = ds["uReconstructX"].values[0], ds["uReconstructY"].values[0]
        ang = ds["angleEdge"].values.squeeze()[fmap]
    coe = np.asarray(mesh.cells_on_edge)
    un = np.cos(ang)[:, None] * 0.5 * (ux[coe[:, 0]] + ux[coe[:, 1]]) + np.sin(ang)[
        :, None
    ] * 0.5 * (uy[coe[:, 0]] + uy[coe[:, 1]])
    u_layer = jnp.asarray(np.ascontiguousarray((un * SECONDS_PER_YEAR).T))
    state = ModelState(H=jnp.zeros(mesh.n_cells), u_edge=jnp.zeros(mesh.n_edges), u_layer=u_layer)
    ours0 = float(adaptive_dt(mesh, state, cfg, jnp.asarray(0.0)))
    (idx0,) = np.where(np.abs(starts_s - 0.0) < 1.0)
    real0 = idx0[deltat[idx0] > 86400.0 * 40]  # skip the 31 d startup artifact
    mali0 = float(deltat[real0[0]])
    rows.append(
        dict(year=2000, kind="projection", ours_s=ours0, mali_s=mali0, diff_s=ours0 - mali0)
    )
    _bank("hist_sequence", rows)
    for r in rows:
        print(
            f"\n{r['year']} {r['kind']:10s} ours {r['ours_s'] / 86400:.4f} d  "
            f"mali {r['mali_s'] / 86400:.4f} d  diff {r['diff_s']:.3f} s"
        )


def test_bundle_first_step_matches_mali() -> None:
    """Gate 1 on the staged adaptive bundles.

    The law on the bundle's initial state (output record 0 carries the t=0 solve's normalVelocity)
    vs MALI's first real deltat record. spin_up_gl (scalar deltat: solve-only bundle) and eismint2
    (no normalVelocity in its output stream) are skipped with their reasons — and coverage is
    asserted so silent skips cannot hollow the gate.
    """
    if not REFERENCE_DIR:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    candidates = ["mismipplus_8000m_spin100_gl"]
    evaluated = 0
    rows: list[dict[str, Any]] = []
    for name in candidates:
        dirs = glob.glob(
            os.path.join(
                REFERENCE_DIR,
                "jaxmali-reference",
                "*",
                "bundles",
                name,
                "landice",
                "*",
                "*",
                "*",
                "run_model",
            )
        )
        if not dirs:
            continue
        run = dirs[0]
        grid = os.path.join(run, "landice_grid.nc")
        cfg = config_from_namelist(open(os.path.join(run, "namelist.landice")).read())
        mesh = load_mpas_mesh(grid)
        fmap = np.asarray(file_edge_map(grid))
        with xr.open_dataset(os.path.join(run, "output.nc")) as ds:
            nv = ds["normalVelocity"].values[0]
        with xr.open_dataset(os.path.join(run, "globalStats.nc")) as gs:
            deltat = gs["deltat"].values.squeeze()
        u_layer = _layer_midpoints_myr(nv, fmap)
        state = ModelState(
            H=jnp.zeros(mesh.n_cells), u_edge=jnp.zeros(mesh.n_edges), u_layer=u_layer
        )
        ours = float(adaptive_dt(mesh, state, cfg, jnp.asarray(0.0)))
        mali = float(deltat[1])  # record 0 is the startup write of config_dt
        rows.append(dict(bundle=name, ours_s=ours, mali_s=mali, diff_s=ours - mali))
        evaluated += 1
    _bank("bundle_first_step", rows)
    for r in rows:
        print(
            f"\n{r['bundle']}: ours {r['ours_s'] / 86400:.4f} d  "
            f"mali {r['mali_s'] / 86400:.4f} d  diff {r['diff_s']:.3f} s"
        )
    assert evaluated >= 1, "no adaptive bundle evaluated — the gate is vacuous"
    for r in rows:
        assert abs(r["diff_s"]) <= 1.0, f"{r['bundle']}: first step off by {r['diff_s']:.1f} s"


#: FO-vs-MALI thickness agreement over the production transient. A free-running comparison measures
#: accumulated divergence, which is a different question from the same-state velocity agreement
#: (9.96e-12 relative, `test_fo_convergence_probe.py`): that one isolates the SOLVE, this one
#: integrates every difference between the two models' process stacks over 15 years.
#:
#: The bands are derived from the measured noise floor, per RECORD and per quantity, never a round
#: number. Fixed bands (50 / 50 / 200 m and 3.0e-05) sat 5,800x above what a pair of arms reads
#: (0.0086 m against 50 m), so a 129x regression (the driver solving the first step's velocity on
#: the wrong geometry, 1.111 m at year 15) passed at 45x: an instrument that cannot fail on its
#: target is not evidence.
#:
#: The floor is a pair's own measurement against MALI, banked with its provenance at
#: `tests/baselines/banked/hist08_acceptance_floor.json` (its `arms`): two independent solver stacks
#: (FO/PETSc and Albany, at one commit) run the same composed model over
#: the same 15 years, and each sits within 8.6e-03 m of MALI pointwise, ~1e-10 on the integrals,
#: with every area exactly MALI's. The band at record k is `FLOOR_FACTOR` times (the worse of the
#: two arms at record k plus the pair's mutual spread at record k).
#:
#: The spread term. A third arm read 1.987e-04 m at record 5 against a two-arm band of 1.906e-04
#: (2.08x a floor of 9.5e-05), with records 1-4 on the floor to the printed digit. Localised at 0
#: solves: a discrete basal-temperature switch, ±0.01 K at 4 cells at record 2 growing to 54 cells
#: at record 5, the energy step's 0.01 K back-off from the pressure-melting point (MALI's own
#: `mpas_li_thermal.F:604` `pmptemp_bed - pmpt_offset`, and the `< 0.001` PMP test at :2344/:2649),
#: flipped by the np=16 repeat noise (1e-12 m/yr) at cells where the grounded melt sits at zero. Two
#: arms of one model carry exactly this class against each other (6 → 19 → 37 → 52 → … → 297 cells
#: over 15 years, 9.5e-05 m apart at record 5 and 1.8e-03 at record 15), so an arm's distance from
#: MALI is the shared systematic part plus one draw of that class, and two arms' distances to MALI
#: under-sample the draw. The pair's mutual distance is the draw's measured size, so it enters the
#: band additively; 2x the sum fails the 129x regression by 53x at record 15 and the third arm reads
#: 0.52 at record 5. A floor of exactly 0 (the three areas at every record, and record 0 itself)
#: bands to 0 and is asserted equal: the area curves are bitwise MALI's, a status flip is ~1e-5
#: relative, and nothing sits in between. `ULP_CUSHION` is the one exception and it is not a
#: tolerance: the globalStats relatives at the floor read 1.65e-16 and 3.30e-16 (one and two ULP of
#: a 1e13 m2 sum), so a floor BELOW the summation's own rounding cannot be doubled into a band.
#:
#: Per RECORD, not per run: a 3-record (2-year) arm is judged against records 0-2 of the same floor,
#: where it reads 2.5e-06 and 9.3e-05 m, so a 2-year arm is judged 1,000x more sharply than a
#: 15-year final-record band ever could, which is where the gate's sensitivity belongs.
#:
#: The BANK is cross-checked against the artifacts by the gate itself
#: (`test_the_acceptance_floor_is_the_pairs_own_measurement`): a transcription is not a citation.
#:
#: Blind to: a compensating spatial error that cancels in an integral, which is exactly why the
#: pointwise assertion stays beside the integral ones; and to any divergence smaller than the floor,
#: which is what a floor means.
_FLOOR_PATH = os.path.join(
    os.path.dirname(__file__), "..", "baselines", "banked", "hist08_acceptance_floor.json"
)
FLOOR_FACTOR = 2.0
_RATCHET_PATH = os.path.join(
    os.path.dirname(__file__), "..", "baselines", "banked", "hist08_acceptance_ratchet.json"
)
ULP_CUSHION = 1.0e-15
#: The case is selectable too (the forward's own bar under a time-dependent forcing):
#: `JAXMALI_HIST_CASE=<case>` points the full-series row at another case of `_ACCEPTANCE_CASES`,
#: judged against its floor (formed from its own pair as the production case's was, recomputed by
#: the cross-check row below) and its ratchet where it has one. The default is `hist_08`.
#: ``records`` is the floor's record count; ``staged_arm`` whether the case stages a
#: default arm under its `output/`.
_ACCEPTANCE_CASES: "dict[str, Any]" = {
    "hist_08": dict(floor=_FLOOR_PATH, ratchet=_RATCHET_PATH, staged_arm=True, records=16),
    # the production case two years under an annual ocean and SMB forcing, MALI's run
    # banked in the case's `output/`
    "hist_08_2y_ae05": dict(
        floor=os.path.join(
            os.path.dirname(__file__),
            "..",
            "baselines",
            "banked",
            "hist08ae05_acceptance_floor.json",
        ),
        ratchet=None,
        staged_arm=False,
        records=3,
    ),
}
_RHO_I, _RHO_SW, _OCEAN_AREA = 910.0, 1028.0, 3.62e14
GS_QUANTITIES = (
    "totalIceVolume",
    "volumeAboveFloatation",
    "groundedIceVolume",
    "groundedIceArea",
)
PAPER_QUANTITIES = ("vol", "vaf", "vol_grd", "vol_flt", "area_grd", "area_flt", "area_tot")


def _remnant_band(floor: dict) -> float:
    """The draw class's evolved envelope.

    ``FLOOR_FACTOR`` x the worst basal-temperature disagreement either floor arm carried at any
    record.

    Args:
        floor: The floor bank.

    Returns:
        The band [K].
    """
    worst = 0.0
    for rec in floor["records"]:
        tb = rec.get("basal_temperature", {}).get("max_dTb_K", {})
        worst = max(worst, *(float(v) for v in tb.values())) if tb else worst
    return FLOOR_FACTOR * worst


def _load_floor(path: str = _FLOOR_PATH) -> dict:
    with open(path) as f:
        return json.load(f)


def _floor_at(floor: dict, k: int, group: "str | None", q: str) -> float:
    """The floor for quantity ``q`` at record ``k``: the worse of the two arms.

    Args:
        floor: The floor bank.
        k: The record.
        group: The quantity's group, or None for a top-level quantity.
        q: The quantity.

    Returns:
        The floor.
    """
    rec = floor["records"][k]
    vals = rec[group][q] if group else rec[q]
    return max(float(v) for v in vals.values())


def _spread_at(floor: dict, k: int, group: "str | None", q: str) -> float:
    """The floor pair's mutual distance for ``q`` at record ``k``.

    The measured size of the discrete-switch class (see the band derivation above).

    Args:
        floor: The floor bank.
        k: The record.
        group: The quantity's group, or None for a top-level quantity.
        q: The quantity.

    Returns:
        The distance.
    """
    rec = floor["records"][k]["pair_spread"]
    return float(rec[group][q] if group else rec[q])


def _band(floor: dict, k: int, group: "str | None", q: str, cushion: float = 0.0) -> float:
    total = _floor_at(floor, k, group, q) + _spread_at(floor, k, group, q)
    return max(FLOOR_FACTOR * total, cushion)


def _arm_series(z: "np.lib.npyio.NpzFile") -> tuple:
    """An arm's thickness and basal temperature on the floor's record axis, the annual records.

    Args:
        z: The arm's final state.

    Returns:
        ``(thickness, basal temperature, days)``.
    """
    tb = np.asarray(z["basal_temperature"]) if "basal_temperature" in z.files else None
    return np.asarray(z["thickness"]), tb, np.asarray(z["t_years"], dtype=float) * 365.0


def _mali_records(hist: str) -> "tuple[np.ndarray, np.ndarray, list, bool] | None":
    """MALI's own thickness records and their instants, FULL run preferred.

    output/output_state_2000.nc is the reference bundle as staged, four annual records
    (2000-2003), while `output/mali_full/` holds the 15-year run produced beside the FO arm
    (2000/_2005/_2010/_2015, five records each). Comparing a 15-year series against a 4-record
    excerpt would silently truncate to 4 and report agreement over a quarter of the trajectory, so
    the full run wins when it is present. Plain `open_dataset` per file, not `open_mfdataset`:
    `open_mfdataset` requires dask unconditionally, and without it this physics row would fail on an
    environment error. The ordering is asserted rather than assumed, because that assert is the
    whole content of `combine="by_coords"`.

    Args:
        hist: The case directory.

    Returns:
        ``(thickness, days, states, full run)``, or None where unstaged.
    """
    full = sorted(glob.glob(os.path.join(hist, "output", "mali_full", "output_state_*.nc")))
    states = full or sorted(glob.glob(os.path.join(hist, "output", "output_state_*.nc")))
    states = [p for p in states if "jaxmali" not in os.path.basename(p)]
    if not states:
        return None
    _H, _d, _T = [], [], []
    for path in states:
        with xr.open_dataset(path) as ds:
            _H.append(np.asarray(ds["thickness"].values))
            _d.append(np.asarray(ds["daysSinceStart"].values))
            _T.append(
                np.asarray(ds["basalTemperature"].values)
                if "basalTemperature" in ds
                else np.full(_H[-1].shape, np.nan)
            )
    H_mali = np.concatenate(_H, axis=0)
    days_mali = np.concatenate(_d, axis=0)
    _MALI_TB[0] = np.concatenate(_T, axis=0)
    assert np.all(np.diff(days_mali) > 0), (
        f"MALI's records are not in increasing time order after a filename-sorted "
        f"concatenation: daysSinceStart {days_mali.tolist()[:12]} — `by_coords` was "
        "doing more than sorting the filenames and this replacement is not equivalent"
    )
    return H_mali, days_mali, states, bool(full)


#: MALI's own `basalTemperature` per record, read beside the thickness by
#: `_mali_records` (K, (n_records, nCells)); NaN where a file lacks it.
_MALI_TB: list = [None]
#: The switch class's threshold: a basal-temperature difference above this is a discrete event (the
#: 0.01 K back-off and what the flux row does after it), below it the continuous flux-row response.
_TB_SWITCH_K = 5.0e-3
#: MALI's own back-off: a temperate bed whose film exhausts under freeze-on is set 0.01 K below the
#: pressure-melting point (`mpas_li_thermal.F:2933-2936`, `energy.vertical_temperature_solve`), and
#: whether the film is zero is decided by the last bit of `w - deltat*(w/deltat)`.
_BACKOFF_K = 0.01


def _dedupe_steps(t_days: np.ndarray) -> np.ndarray:
    """Row indices of the per-step series with one row per step instant.

    Arms banked by an older prescribed path carry every step twice.

    Args:
        t_days: Each row's instant [days].

    Returns:
        The rows.
    """
    keep, seen = [], set()
    for i, ti in enumerate(np.round(np.asarray(t_days, dtype=float), 6).tolist()):
        if ti not in seen:
            seen.add(ti)
            keep.append(i)
    return np.asarray(keep, dtype=np.int64)


def _exhaustions_per_record(
    z: "np.lib.npyio.NpzFile", n_records: int
) -> "list | tuple[list[np.ndarray], list[np.ndarray]] | None":
    """The cells whose basal water film was exhausted in each record's step.

    Per record k, the cells whose basal water film exhausted under supply-limited freeze-on in
    the step that produced the record, or None when the arm banked no per-step film (the driver
    banks `step_basal_water` and the per-record `basal_water`; older arms do not).

    The mechanism this names. MALI limits freeze-on to the water present
    (``gbmb = min(gbmb, w/deltat)``, `mpas_li_thermal.F:2848-2851`) and backs the bed off the
    pressure-melting point by 0.01 K when the film it leaves is exactly zero (`:2933-2936`); on the
    supply-limited branch that film is ``w - deltat*(w/deltat)``, exactly 0 or a ±1e-19 residue by
    the last bits of ``w`` (16.9 % of uniform draws at the production case's steps). A perturbation
    of ``w`` of one ULP re-draws it (measured at five cells), so two realisations of one model (two
    np=16 runs of ours at the 1e-12 m floor, or MALI's own two runs of this case,
    `test_MALIs_own_two_runs...`) land on either branch at an exhausting cell with no third value.
    The row therefore partitions its basal-temperature verdict: an exhausting cell may sit exactly
    0.01 K from MALI (the draw), every other cell is held to the floor band as before.

    The predicate is the supply-limited branch itself (``gbmb·dt == w_in`` to 1e-9 relative with
    ``gbmb > 0`` and ``w_in > 0``), read from the arm's own banked melt and film, not from the
    film's final value, so a film that merely came close to exhausting is not admitted.

    Returns ``(at_record, lineage)``: per record, the cells that exhausted in the step that produced
    it (where a difference is exactly the 0.01 K back-off) and the cells that exhausted in an
    earlier step, the lineage, where the two branches have had time to evolve apart. The lineage
    must be per step: a cell that exhausts mid-year (3790 at step 16, 58918 at step 28) is
    0.09-0.10 K from MALI at the next record, not 0.01, and never a draw at a record.

    Args:
        z: The arm's final state.
        n_records: The record count.

    Returns:
        Each record's exhausted cells, or None without a per-step film.
    """
    for key in ("step_basal_water", "step_thermal_bmb", "step_t_days", "basal_water", "t_years"):
        if key not in z.files:
            return None
    w = np.asarray(z["step_basal_water"])
    bmb = np.asarray(z["step_thermal_bmb"])
    if w.ndim != 2 or w.shape[0] == 0 or bmb.shape != w.shape:
        return None
    rows = _dedupe_steps(z["step_t_days"])
    t_days = np.asarray(z["step_t_days"], dtype=float)[rows]
    w, bmb = w[rows], bmb[rows]
    w0 = np.asarray(z["basal_water"])
    if w0.ndim != 2 or w0.shape[0] == 0:
        return None
    # the record axis' instants (`_arm_series`'), annual
    t_rec = np.asarray(z["t_years"], dtype=float) * 365.0
    # the supply-limited exhaustion at every step, once
    per_step = np.zeros(w.shape, dtype=bool)
    for j in range(w.shape[0]):
        w_in = w[j - 1] if j > 0 else w0[0]
        dt_yr = (t_days[j] - (t_days[j - 1] if j > 0 else 0.0)) / 365.0
        consumed = bmb[j] * dt_yr
        per_step[j] = (
            (bmb[j] > 0.0)
            & (w_in > 0.0)
            & (np.abs(consumed - w_in) <= 1e-9 * np.maximum(w_in, 1e-300))
        )
    out, lineage = [], []
    for k in range(n_records):
        if k == 0:
            out.append(np.zeros(w.shape[1], dtype=bool))
            lineage.append(np.zeros(w.shape[1], dtype=bool))
            continue
        idx = np.flatnonzero(t_days <= t_rec[k] + 1e-6)
        if idx.size == 0:
            out.append(np.zeros(w.shape[1], dtype=bool))
            lineage.append(np.zeros(w.shape[1], dtype=bool))
            continue
        j = int(idx[-1])
        # the lineage is the exhaustions strictly before the producing step: a cell that
        # exhausts only in the producing step is a draw (exactly 0.01 K) or a switch
        lineage.append(per_step[:j].any(axis=0))
        w_in = w[j - 1] if j > 0 else w0[0]
        # the banked `thermal_bmb` is the state's, in m/yr of ice (`energy.py`:
        # `melt * dt_seconds_per_year`), and the model's clock is 365-day years
        dt_yr = (t_days[j] - (t_days[j - 1] if j > 0 else 0.0)) / 365.0
        consumed = bmb[j] * dt_yr  # m of ice frozen on in this step
        supply_limited = (
            (bmb[j] > 0.0)
            & (w_in > 0.0)
            & (np.abs(consumed - w_in) <= 1e-9 * np.maximum(w_in, 1e-300))
        )
        out.append(supply_limited)
    return out, lineage


def _draw_partition(
    dtb: np.ndarray,
    iced: np.ndarray,
    exhausted: "np.ndarray | None",
    lineage: "np.ndarray | None",
    band: float,
) -> dict:
    """Split one record's basal temperature error into the row's classes.

    Split one record's |Tb - Tb_MALI| over MALI's iced cells into the classes the row judges
    separately; returns the per-class numbers and the draw cells.

    * ``draw``: an exhausting cell (this record's producing step) whose difference is the back-off's
      0.01 K to within ``band``; the two realisations sit on the two branches. Its magnitude is
      asserted exactly (``draw_dev_K``), its count bounded by the exhaustion count by construction
      and reported.
    * ``remnant``: a cell of the lineage (it exhausted at some step up to this record) that is not a
      draw and not inside the band: the two branches' later evolution (the pinned bed stays at the
      melting point while the backed-off one solves its flux row), which reaches 0.09-0.10 K within
      a year on the production case and is what the floor pair itself carried as the "switch class"
      (records 6/9/10). Bounded by the floor pair's own class envelope, never by the kick's 0.01 K.
    * everything else is ``outside``, held to the floor band exactly as before.

    A record without an exhaustion census (``exhausted is None``) has one class.

    Args:
        dtb: ``|Tb - Tb_MALI|`` per cell [K].
        iced: MALI's iced cells.
        exhausted: The cells that exhausted in the record's step, or None.
        lineage: The cells that exhausted at any step so far, or None.
        band: The back-off's band [K].

    Returns:
        Each class's numbers and the draw cells.
    """
    n = dtb.shape[0]
    cells = np.flatnonzero(iced)
    d = dtb[iced]
    if exhausted is None:
        return {
            "max_dTb_K": float(d.max()),
            "n_dTb_switch": float((d > _TB_SWITCH_K).sum()),
            "draw_cells": [],
        }
    ex = exhausted[iced]
    is_draw = ex & (np.abs(d - _BACKOFF_K) <= band)
    lin_mask = np.zeros(n, dtype=bool) if lineage is None else np.asarray(lineage, dtype=bool)
    is_rem = lin_mask[iced] & ~is_draw & (d > band)
    outside = ~is_draw & ~is_rem
    d_out = d[outside]
    return {
        "max_dTb_K": float(d_out.max()) if d_out.size else 0.0,
        "n_dTb_switch": float((d_out > _TB_SWITCH_K).sum()),
        "draw_dev_K": float(np.abs(d[is_draw] - _BACKOFF_K).max()) if is_draw.any() else 0.0,
        "n_draw": float(is_draw.sum()),
        "n_exhausted": float(ex.sum()),
        "remnant_K": float(d[is_rem].max()) if is_rem.any() else 0.0,
        "n_remnant": float(is_rem.sum()),
        "draw_cells": [int(c) for c in cells[is_draw]],
    }


def _grid_fields(hist: str) -> tuple:
    with xr.open_dataset(os.path.join(hist, "landice_grid.nc")) as ds:
        bed = np.asarray(ds["bedTopography"].values).squeeze().astype(np.float64)
        area = np.asarray(ds["areaCell"].values).ravel().astype(np.float64)
    return bed, area


def _gate_integrals(H: np.ndarray, bed: np.ndarray, area: np.ndarray) -> dict:
    """globalStats-class quantities in MALI's units (m3, m2), from one field.

    Args:
        H: The thickness per cell [m].
        bed: The bed elevation per cell [m].
        area: Each cell's area [m^2].

    Returns:
        The integrals [m^3, m^2].
    """
    hf = np.maximum(-bed, 0.0) * (_RHO_SW / _RHO_I)
    ice = H > 0.0
    grd = ice & ~((_RHO_I * H < _RHO_SW * np.maximum(-bed, 0.0)) & ice)
    return {
        "totalIceVolume": float((H * area).sum()),
        "volumeAboveFloatation": float((np.maximum(H - hf, 0.0) * area)[grd].sum()),
        "groundedIceVolume": float((H * area)[grd].sum()),
        "groundedIceArea": float(area[grd].sum()),
    }


def _paper_integrals(H: np.ndarray, bed: np.ndarray, area: np.ndarray) -> dict:
    """The acceptance integrals of each arm's fields.

    The acceptance integrals: Gt for volumes, km2 for areas, the same integral from each arm's
    own field (so a VAF convention difference cannot masquerade as a model difference).

    Args:
        H: The thickness per cell [m].
        bed: The bed elevation per cell [m].
        area: Each cell's area [m^2].

    Returns:
        The integrals [Gt, km^2].
    """
    gt = _RHO_I / 1.0e12
    ice = H > 0.0
    flt = ((_RHO_I * H) < (_RHO_SW * np.maximum(-bed, 0.0))) & ice
    grd = ice & ~flt
    hf = np.maximum(-bed, 0.0) * (_RHO_SW / _RHO_I)
    vaf = np.maximum(H - hf, 0.0)
    return dict(
        vol=float((H * area).sum()) * gt,
        vaf=float((vaf * area)[grd].sum()) * gt,
        vol_grd=float((H * area)[grd].sum()) * gt,
        vol_flt=float((H * area)[flt].sum()) * gt,
        area_grd=float(area[grd].sum()) / 1e6,
        area_flt=float(area[flt].sum()) / 1e6,
        area_tot=float(area[ice].sum()) / 1e6,
    )


def _vaf_to_mm_sle(vaf_gt: float) -> float:
    return vaf_gt / (_RHO_I / 1.0e12) / _OCEAN_AREA * _RHO_I / _RHO_SW * 1000.0


def _globalstats(hist: str) -> tuple | None:
    """MALI's globalStats beside its records.

    The full run's where it is staged (the production case's `mali_full/`), else the case's own
    `output/` (a case whose MALI run is its output).

    Args:
        hist: The case directory.

    Returns:
        ``(days, values)`` of MALI's globalStats, or None.
    """
    gs_path = os.path.join(hist, "output", "mali_full", "globalStats.nc")
    if not os.path.exists(gs_path) and not os.path.isdir(os.path.join(hist, "output", "mali_full")):
        gs_path = os.path.join(hist, "output", "globalStats.nc")
    if not os.path.exists(gs_path):
        return None
    with xr.open_dataset(gs_path) as ds:
        gs_day = np.asarray(ds["daysSinceStart"].values).ravel()
        gsv = {q: np.asarray(ds[q].values).ravel() for q in GS_QUANTITIES}
    return gs_day, gsv


def _measure_arm(
    H_ours: "np.ndarray",
    H_mali: "np.ndarray | list[np.ndarray]",
    days_mali: "np.ndarray | list[np.ndarray]",
    bed: "np.ndarray",
    area: "np.ndarray",
    gs: tuple | None,
    Tb_ours: "np.ndarray | None" = None,
    Tb_mali: "np.ndarray | None" = None,
    exhausted: list | None = None,
) -> list:
    """Every acceptance quantity, per comparable record, for one arm.

    The one computation the gate, the floor bank and its cross-check all share.
    ``Tb_ours``/``Tb_mali`` add the basal-temperature row: the max |ΔTb| over MALI's iced cells and
    the count above `_TB_SWITCH_K`. ``exhausted`` is the per-record film-exhaustion census
    (`_exhaustions_per_record`); with it the basal-temperature row is partitioned by
    `_draw_partition` (the draw class judged on its exact 0.01 K, the rest on the floor), and
    without it (an older arm, or the floor bank's own reading) the row is the one-class reading.

    Args:
        H_ours: The arm's thickness per record and cell [m].
        H_mali: MALI's thickness per record and cell [m].
        days_mali: MALI's records' instants [days].
        bed: The bed elevation per cell [m].
        area: Each cell's area [m^2].
        gs: MALI's globalStats, or None.
        Tb_ours: The arm's basal temperature per record and cell [K], or None.
        Tb_mali: MALI's basal temperature per record and cell [K], or None.
        exhausted: The per-record film-exhaustion census, or None.

    Returns:
        Each comparable record's quantities.
    """
    n = min(H_ours.shape[0], cast("np.ndarray", H_mali).shape[0])
    p0_ours, p0_mali = (
        _paper_integrals(H_ours[0], bed, area),
        _paper_integrals(H_mali[0], bed, area),
    )
    rows = []
    for k in range(n):
        row: dict[str, Any] = {"record": k, "max_dH_m": float(np.abs(H_ours[k] - H_mali[k]).max())}
        if gs is not None:
            gs_day, gsv = gs
            j = int(np.argmin(np.abs(gs_day - days_mali[k])))
            if abs(gs_day[j] - days_mali[k]) <= 1e-6:
                g = _gate_integrals(H_ours[k], bed, area)
                row["globalstats_rel"] = {
                    q: abs(g[q] - float(gsv[q][j])) / abs(float(gsv[q][j])) for q in GS_QUANTITIES
                }
        p_ours, p_mali = (
            _paper_integrals(H_ours[k], bed, area),
            _paper_integrals(H_mali[k], bed, area),
        )
        row["change_from_record0"] = {
            q: abs((p_ours[q] - p0_ours[q]) - (p_mali[q] - p0_mali[q])) for q in PAPER_QUANTITIES
        }
        row["sle_mm"] = {
            "ours": _vaf_to_mm_sle(p_ours["vaf"] - p0_ours["vaf"]),
            "mali": _vaf_to_mm_sle(p_mali["vaf"] - p0_mali["vaf"]),
        }
        if Tb_ours is not None and Tb_mali is not None and not np.isnan(Tb_mali[k]).all():
            iced = H_mali[k] > 0.0
            dtb_full = np.abs(Tb_ours[k] - Tb_mali[k])
            _add_basal_partition(dtb_full, exhausted, iced, k, row)
        rows.append(row)
    return rows


def _add_basal_partition(
    dtb_full: "np.ndarray",
    exhausted: "list[Any] | None",
    iced: "np.ndarray",
    k: "int",
    row: "dict[str, Any]",
) -> "None":
    """Add the record's basal temperature partition to its row.

    Args:
        dtb_full: The record's basal temperature misfit to MALI's on every cell [K].
        exhausted: The per-record film-exhaustion census, or None.
        iced: Where MALI's record holds ice.
        k: The record.
        row: The record's row.
    """
    ex_k = None if exhausted is None else exhausted[0][k]
    lin_k = None if exhausted is None else exhausted[1][k]
    part = _draw_partition(dtb_full, iced, ex_k, lin_k, _TB_SWITCH_K)
    part.pop("draw_cells")
    row["basal_temperature"] = part


def test_full_series_staged_for_large_instance() -> None:
    """Gate 3, explicitly staged not substituted.

    Stepping the production transient on our own schedule against MALI's states needs AIS-scale
    velocity solves (the large instance). This row activates when those artifacts exist; until then
    it skips with this reason rather than passing on a fixture that cannot fail on the defect.

    What it asserts once staged, in the order that localises a failure:

    1. **The schedule**, before any field: our adaptive dt must reproduce MALI's own `deltat`
       records. `model.adaptive_dt` is gated EXACT against the production case's first three years
       (0.000 s off), and a schedule that drifts makes every thickness comparison a comparison at
       different times, which would read as a physics divergence.
    2. **The config delta is declared**, read off the banked run rather than assumed, so a
       trajectory produced with a different process stack cannot be silently compared against MALI's
       full one.
    3. **H(t) per output year**, against a per-RECORD band derived from the floor (`FLOOR_FACTOR` x
       (the worse of the floor pair's two arms + their mutual spread) at that record, `_band`).
    4. **The integrals**, per record, against MALI's own globalStats, five orders more sensitive
       than `max |dH|` (the cross-arm floor is 1e-12 relative), and the reported quantities (ΔVAF in
       Gt and mm SLE, the volumes, the three areas as changes from record 0, integrated the same way
       from each arm's field), every one banded from the floor.

    Raises:
        ValueError: If ``JAXMALI_HIST_CASE`` names a case with no declared floor.
    """
    # The arm under test is selectable. The default is the staged 15-year artifact;
    # `JAXMALI_HIST_TRAJECTORY=<npz>` points the same assertions at another arm of the case (the
    # 2-year gate arm every driver change is proved on), so a shorter arm is judged by the row of
    # record rather than by a script that re-implements its bands. `n` below is the min over the two
    # record axes, so a 3-record arm compares 3 records against records 0-2 of the floor.
    staged_arm = _staged_arm()
    # the floor's record axis: the annual records
    arm_fields = _arm_fields(staged_arm.acc, staged_arm.ours)

    # (2) The delta travels with the numbers.
    mali_on_schedule = _mali_on_schedule(
        arm_fields.H_ours,
        arm_fields.Tb_series,
        staged_arm.acc,
        arm_fields.dts_ours,
        staged_arm.hist,
        staged_arm.ours,
        arm_fields.t_ours,
    )
    # The film-exhaustion census: which cells' basal water exhausted under supply-limited freeze-on
    # in the step producing each record: the cells where MALI's own 0.01 K back-off is a draw on the
    # film's last bit, and where MALI's own two runs of this case differ from each other (the oracle
    # row below).
    exhausted, per_step, rows = _measured_rows(
        mali_on_schedule.H_mali,
        arm_fields.H_ours,
        mali_on_schedule.Tb_ours,
        mali_on_schedule.area,
        mali_on_schedule.bed,
        mali_on_schedule.days_mali,
        staged_arm.hist,
        staged_arm.ours,
    )

    # Every verdict is computed and banked before any assert, so a red row still
    # leaves the evidence behind: (quantity, record, value, band, ratio).
    verdicts = []
    for r in rows:
        k = r["record"]
        verdicts.append(
            ("max_dH_m", k, r["max_dH_m"], _band(mali_on_schedule.floor, k, None, "max_dH_m"))
        )
        for q, v in r.get("globalstats_rel", {}).items():
            verdicts.append(
                (
                    f"gs:{q}",
                    k,
                    v,
                    _band(mali_on_schedule.floor, k, "globalstats_rel", q, ULP_CUSHION),
                )
            )
        for q, v in r["change_from_record0"].items():
            verdicts.append(
                (f"d0:{q}", k, v, _band(mali_on_schedule.floor, k, "change_from_record0", q))
            )
        # The basal temperature against MALI'S own: the one field no other acceptance assertion is a
        # function of, banded from the floor like the rest.
        tbr = r.get("basal_temperature", {})
        if tbr and "basal_temperature" in mali_on_schedule.floor["records"][k]:
            for q in ("max_dTb_K", "n_dTb_switch"):
                verdicts.append(
                    (f"tb:{q}", k, tbr[q], _band(mali_on_schedule.floor, k, "basal_temperature", q))
                )
            if "n_draw" in tbr:
                # the draw class: exactly the back-off, to the floor's own Tb band
                _append_tb_verdicts(mali_on_schedule.floor, k, tbr, verdicts)
    per_step_summary = _per_step_summary(
        staged_arm.case, mali_on_schedule.floor, mali_on_schedule.n, per_step
    )
    _bank(
        f"{per_step_summary.stem}_full_series",
        {
            "records": mali_on_schedule.n,
            "config_delta": mali_on_schedule.delta,
            "max_dH_m_per_record": [v for _, v in per_step],
            "days_mali": mali_on_schedule.days_mali[: mali_on_schedule.n].tolist(),
            "t_ours_yr": arm_fields.t_ours[: mali_on_schedule.n].tolist(),
        },
    )
    _bank(
        f"{per_step_summary.stem}_acceptance",
        {
            "arm": staged_arm.marker,
            "case": staged_arm.case,
            "floor": staged_arm.acc["floor"],
            "floor_factor": FLOOR_FACTOR,
            "final_m": per_step[-1][1],
            "mean_m": per_step_summary.mean_dh,
            "max_m": per_step_summary.max_dh,
            "mean_band_m": per_step_summary.mean_band,
            "max_band_m": per_step_summary.max_band,
            "verdicts": [
                {"quantity": q, "record": k, "value": v, "band": b, "ratio": (v / b if b else None)}
                for q, k, v, b in verdicts
            ],
            "rows": rows,
        },
    )
    print("\nhist_08 FULL SERIES FO vs MALI: " + "  ".join(f"r{k} {v:.3e} m" for k, v in per_step))
    final_band = _band(mali_on_schedule.floor, mali_on_schedule.n - 1, None, "max_dH_m")
    print(
        f"\nhist_08 ACCEPTANCE: final {per_step[-1][1]:.3e} m (band {final_band:.3e}) | "
        f"mean {per_step_summary.mean_dh:.3e} m (band {per_step_summary.mean_band:.3e}) | "
        f"max {per_step_summary.max_dh:.3e} m (band {per_step_summary.max_band:.3e})"
    )
    worst: dict[Any, Any] = {}
    for q, k, v, b in verdicts:
        ratio = v / b if b > 0 else (0.0 if v == 0.0 else float("inf"))
        if q not in worst or ratio > worst[q][0]:
            worst[q] = (ratio, k, v, b)
    print(
        "hist_08 WORST value/band per quantity: "
        + "  ".join(f"{q} {r[0]:.2e}@r{r[1]}" for q, r in worst.items())
    )
    _print_last_record(exhausted, mali_on_schedule.n, rows)

    # The verdicts. Record 0 first — the two runs must start from the same state.
    assert per_step[0][1] == 0.0, (
        f"record 0 already differs by {per_step[0][1]:.3e} m — the two runs do not "
        "start from the same state"
    )
    reds: "list[str]" = []
    for q, k, v, b in verdicts:
        _red_outside_band(b, k, q, reds, v)
    assert not reds, (
        f"{len(reds)} of {len(verdicts)} acceptance verdicts above the floor's band "
        f"(x{FLOOR_FACTOR}, {staged_arm.acc['floor']}):\n  " + "\n  ".join(reds[:24])
    )
    # Mean and max over the compared records, because a fix that relocates a divergence improves the
    # final record and moves the peak the other way (a gain read on the final record alone).
    # Subsumed by the per-record verdicts above and kept as the printed summary's own asserts,
    # derived from the floor.
    #
    # The ratchet: the band at record 2 is 1.867e-04 m, and a tree carrying a known defect (a 2001
    # sliver event) read 9.310e-05 there, 0.50 of band, a PASS. A row that passes on the defect it
    # just lost is not evidence, so each record is also held at or below `factor` x the fixed tree's
    # own reading, banked with its provenance in hist08_acceptance_ratchet.json. Re-banked only with
    # a declared behaviour change and the reason beside it.
    _assert_ratchet_and_means(
        staged_arm.acc,
        mali_on_schedule.days_mali,
        staged_arm.marker,
        per_step_summary.max_band,
        per_step_summary.max_dh,
        per_step_summary.mean_band,
        per_step_summary.mean_dh,
        mali_on_schedule.n,
        per_step,
        per_step_summary.stem,
    )


def _staged_arm() -> "types.SimpleNamespace":
    """The case's floor and its staged arm, the arm's provenance checked before its physics.

    Returns:
        A namespace: ``acc``, the case's acceptance entry; ``case``, the case's name; ``hist``, the
        case's MALI run directory, or None where no reference is set; ``marker``, the arm's
        trajectory file; ``ours``, the arm's trajectory.

    Raises:
        ValueError: If the case declares no acceptance floor.
    """
    case = os.environ.get("JAXMALI_HIST_CASE", "hist_08")
    if case not in _ACCEPTANCE_CASES:
        raise ValueError(f"JAXMALI_HIST_CASE={case!r}: no floor declared (_ACCEPTANCE_CASES)")
    acc = _ACCEPTANCE_CASES[case]
    hist = REFERENCE_DIR and os.path.join(REFERENCE_DIR, "production", case)
    marker = os.environ.get("JAXMALI_HIST_TRAJECTORY") or (
        acc["staged_arm"] and hist and os.path.join(hist, "output", "jaxmali_hist_trajectory.npz")
    )
    if not (marker and os.path.exists(marker)):
        pytest.skip("hist trajectory artifacts not staged (large-instance gate)")
    if not os.path.exists(acc["floor"]):
        pytest.skip(
            "fixture: the fixture has no acceptance floor banked for the selected case — it is "
            "formed from the case's own pair (an FO arm and an Albany arm), as hist_08's was"
        )
    print(f"\n{case} arm under test: {marker}")
    # ---- The fixture's provenance is checked before its PHYSICS ------------
    # what this guard prevents: an arm written at an earlier model commit than its floor is a
    # pre-fix trajectory judged against a post-fix floor, and the row then reports physics: one such
    # pair read 49 of 224 verdicts above the band, loudest on exactly the two quantities the
    # intervening fixes moved (the first step's geometry and the basal-temperature arithmetic).
    #
    # The incommensurable pair is refused by name rather than judged, so the gate never reports
    # the wrong cause. It is a `fixture` disposition, not
    # a tolerance: the row runs and passes on any arm produced at or after the floor. One filename,
    # through the module that declares the contract: the driver writes `meta.txt`, the name
    # `RUN_CONTRACT` requires, and this asks `check_run_directory` for the commit rather than
    # carrying a second parser.
    _arm_sha = check_run_directory(os.path.dirname(marker))["commit"]
    if not _arm_sha:
        pytest.skip(
            "fixture: the arm carries no provenance this floor can read — its run "
            "directory has no `meta.txt` with a `commit <sha>` line, so a verdict "
            "could not say which tree produced the trajectory. Every arm produced "
            "since writes one from the driver itself; an older one owes "
            "a re-run: python -m jaxmali.runtime.launch 16 examples/run_case.py "
            "<...>/production/hist_08 --out-dir <dir>"
        )
    if _arm_sha:
        # Three dirnames and an absolute pathspec, and the first draft had neither:
        # `<repo>/tests/benchmarks/f.py` -> two dirnames is `<repo>/tests`, and a git pathspec
        # resolves against the CWD — so `tests/baselines/...` looked for
        # `<repo>/tests/tests/baselines/...`, returned empty, and the guard below was skipped
        # silently. A control that passes by never running is no control.
        _repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        _floor_sha = subprocess.run(
            [
                "git",
                "log",
                "-1",
                "--format=%H",
                "--",
                os.path.abspath(acc["floor"]),
            ],
            cwd=_repo,
            capture_output=True,
            text=True,
        ).stdout.strip()
        _known = (
            subprocess.run(
                ["git", "cat-file", "-e", f"{_arm_sha}^{{commit}}"], cwd=_repo, capture_output=True
            ).returncode
            == 0
        )
        if _floor_sha and _known:
            _stale = (
                subprocess.run(
                    ["git", "merge-base", "--is-ancestor", _floor_sha, _arm_sha],
                    cwd=_repo,
                    capture_output=True,
                ).returncode
                != 0
            )
            _n = subprocess.run(
                [
                    "git",
                    "rev-list",
                    "--count",
                    f"{_arm_sha}..{_floor_sha}",
                    "--",
                    os.path.join(_repo, "src", "jaxmali"),
                    os.path.join(_repo, "examples", "run_case.py"),
                ],
                cwd=_repo,
                capture_output=True,
                text=True,
            ).stdout.strip()
            # An arm older than its floor's COMMIT is judged when no MODEL COMMIT lies between: the
            # hazard this guard names is a comparison across model fixes, and a floor is banked
            # after its own pair by construction, so refusing every older arm refuses every arm the
            # floor's own tree produced. Judged when the arm is an ancestor of the floor's commit
            # (one line, not a side branch carrying its own changes) and no commit between them
            # touches `src/jaxmali` or the driver; refused otherwise
            _arm_in_floor = (
                subprocess.run(
                    ["git", "merge-base", "--is-ancestor", _arm_sha, _floor_sha],
                    cwd=_repo,
                    capture_output=True,
                ).returncode
                == 0
            )
            print(
                f"  arm commit {_arm_sha[:7]}, floor banked at {_floor_sha[:7]}, "
                f"{_n} model commits (src/jaxmali and the driver) between them"
            )
            if _stale and not (_arm_in_floor and _n == "0"):
                pytest.skip(
                    f"fixture: the fixture has no arm this floor can judge — the staged "
                    f"trajectory was written at {_arm_sha[:7]} and the acceptance floor beside "
                    f"it was banked at {_floor_sha[:7]}, with {_n} model commits in "
                    "between, so a verdict would be a comparison across known model fixes. It "
                    "owes a 15-year hist_08 arm on the current tree: "
                    "python -m jaxmali.runtime.launch 16 examples/run_case.py "
                    "<...>/production/hist_08 --out-dir <dir> (the case's own 15 years, about "
                    "48 min), then re-stage "
                    "output/. Any arm at or after the floor is judged normally."
                )

    ours = np.load(marker, allow_pickle=False)
    return types.SimpleNamespace(acc=acc, case=case, hist=hist, marker=marker, ours=ours)


def _arm_fields(
    acc: "dict",
    ours: "np.lib.npyio.NpzFile",
) -> "types.SimpleNamespace":
    """The arm's thickness and basal temperature series, its times and its steps.

    Args:
        acc: The case's acceptance entry.
        ours: The arm's trajectory.

    Returns:
        A namespace: ``H_ours``, the arm's thickness per record [m]; ``Tb_series``, the arm's basal
        temperature per record [K]; ``dts_ours``, the arm's steps [yr]; ``t_ours``, the arm's step
        ends [yr]; ``t_rec_ours``, the arm's record times [yr].
    """
    H_ours, Tb_series, t_rec_ours = _arm_series(ours)  # (n_records, nCells)
    t_ours = np.asarray(ours["t_years"])
    dts_ours = np.asarray(ours["dts_years"])
    return types.SimpleNamespace(
        H_ours=H_ours,
        Tb_series=Tb_series,
        dts_ours=dts_ours,
        t_ours=t_ours,
        t_rec_ours=t_rec_ours,
    )


def _mali_on_schedule(
    H_ours: "np.ndarray",
    Tb_series: "np.ndarray",
    acc: "dict",
    dts_ours: "np.ndarray",
    hist: "None | str",
    ours: "np.lib.npyio.NpzFile",
    t_ours: "np.ndarray",
) -> "types.SimpleNamespace":
    """MALI's series on our schedule, the schedule checked first, with the bed, area and floor.

    Args:
        H_ours: The arm's thickness per record [m].
        Tb_series: The arm's basal temperature per record [K].
        acc: The case's acceptance entry.
        dts_ours: The arm's steps [yr].
        hist: The case's MALI run directory, or None where no reference is set.
        ours: The arm's trajectory.
        t_ours: The arm's step ends [yr].

    Returns:
        A namespace: ``H_mali``, MALI's thickness per record [m]; ``Tb_ours``, the arm's basal
        temperature per record [K]; ``area``, the cells' areas [m^2]; ``bed``, the bed topography
        [m]; ``days_mali``, MALI's day of each record; ``delta``, the arm's thickness change from
        MALI's per record [m]; ``floor``, the case's acceptance floor; ``n``, the record count both
        runs hold.
    """
    delta = json.loads(str(ours["config_delta"]))
    assert set(delta) <= {"thermal_solver"}, (
        f"this trajectory was produced with an undeclared config delta {delta} — "
        "a comparison against MALI's full stack is not defined for it"
    )

    mali = _mali_records(cast("str", hist))
    if mali is None:
        pytest.skip("MALI's own output_state_*.nc not staged beside the trajectory")
    H_mali, days_mali, states, full = mali

    # (1) The schedule first. Our force intervals must close on MALI's own
    # annual boundary, or the fields below are compared at different times.
    closed = dts_ours.cumsum()
    for yr in range(1, min(len(t_ours), len(days_mali))):
        near = np.min(np.abs(closed - yr))
        assert near < 1.0e-6, (
            f"our schedule does not close year {yr}: nearest cumulative time is "
            f"{near:.3e} yr away — every H comparison below would be at a "
            "different instant"
        )

    n = min(H_ours.shape[0], H_mali.shape[0])
    assert n >= 2, f"only {n} comparable records"
    floor = _load_floor(acc["floor"])
    assert n <= len(floor["records"]), (
        f"{n} records to judge but the floor bank carries {len(floor['records'])} — "
        "a longer arm needs a longer floor, captured from a pair of the floor's kind"
    )
    # And say which MALI it is. A row that compared 4 of 16 records and passed
    # would read exactly like one that compared all 16.
    print(
        f"\nMALI side: {len(states)} file(s), {H_mali.shape[0]} records "
        f"({'FULL RUN' if full else 'the staged 4-record excerpt'}); "
        f"FO side: {H_ours.shape[0]}; comparing {n}"
    )
    bed, area = _grid_fields(cast("str", hist))
    Tb_ours = Tb_series
    return types.SimpleNamespace(
        H_mali=H_mali,
        Tb_ours=Tb_ours,
        area=area,
        bed=bed,
        days_mali=days_mali,
        delta=delta,
        floor=floor,
        n=n,
    )


def _measured_rows(
    H_mali: "np.ndarray",
    H_ours: "np.ndarray",
    Tb_ours: "np.ndarray",
    area: "np.ndarray",
    bed: "np.ndarray",
    days_mali: "np.ndarray",
    hist: "None | str",
    ours: "np.lib.npyio.NpzFile",
) -> "tuple[list[Any] | tuple[list, list] | None, list[tuple[Any, Any]], list[Any]]":
    """Each record's rows against MALI's, the exhaustions and the per-step thickness misfit.

    Args:
        H_mali: MALI's thickness per record [m].
        H_ours: The arm's thickness per record [m].
        Tb_ours: The arm's basal temperature per record [K].
        area: The cells' areas [m^2].
        bed: The bed topography [m].
        days_mali: MALI's day of each record.
        hist: The case's MALI run directory, or None where no reference is set.
        ours: The arm's trajectory.

    Returns:
        ``exhausted``, the basal film's exhaustion count per record, or None where the arm carries
        no census; ``per_step``, each record's largest thickness misfit [m]; ``rows``, each record's
        row against MALI's.
    """
    exhausted = _exhaustions_per_record(ours, min(H_ours.shape[0], H_mali.shape[0]))
    rows = _measure_arm(
        H_ours,
        H_mali,
        days_mali,
        bed,
        area,
        _globalstats(cast("str", hist)),
        Tb_ours,
        _MALI_TB[0],
        cast(
            "list[Any] | None",
            cast("list[Any] | tuple[list[np.ndarray], list[np.ndarray]]", exhausted),
        ),
    )
    per_step = [(r["record"], r["max_dH_m"]) for r in rows]
    return exhausted, per_step, rows


def _append_tb_verdicts(
    floor: "dict[Any, Any]",
    k: "int",
    tbr: "dict",
    verdicts: "list[tuple[str, Any, Any, float]]",
) -> "None":
    """Append the record's basal temperature verdicts beside their bands.

    Args:
        floor: The case's acceptance floor.
        k: The record.
        tbr: The record's basal temperature reads.
        verdicts: Each record's verdicts: the quantity, the record, the value and the band.
    """
    verdicts.append(
        (
            "tb:draw_dev_K",
            k,
            tbr["draw_dev_K"],
            _band(floor, k, "basal_temperature", "max_dTb_K"),
        )
    )
    # the count is bounded by the record's exhaustion count by construction;
    # it is banked and printed, never a band
    verdicts.append(("tb:n_draw", k, tbr["n_draw"], max(tbr["n_exhausted"], 0.0)))
    # the two branches' later evolution: bounded by the floor pair's own
    # class envelope — the largest basal-temperature disagreement the two
    # arms of one model carried against MALI at any record (0.102 K at
    # record 10, cell 3790, the same cell and value this arm reads)
    verdicts.append(("tb:remnant_K", k, tbr["remnant_K"], _remnant_band(floor)))


def _per_step_summary(
    case: "str",
    floor: "dict[Any, Any]",
    n: "int",
    per_step: "list[tuple[Any, Any]]",
) -> "types.SimpleNamespace":
    """The per-step thickness misfit's mean and maximum, their bands, and the file stem.

    Args:
        case: The case's name.
        floor: The case's acceptance floor.
        n: The record count both runs hold.
        per_step: Each record's largest thickness misfit [m].

    Returns:
        A namespace: ``max_band``, the band of the largest per-step thickness misfit [m];
        ``max_dh``, the largest per-step thickness misfit [m]; ``mean_band``, the mean of the
        per-step bands [m]; ``mean_dh``, the mean per-step thickness misfit [m]; ``stem``, the
        case's file stem.
    """
    mean_dh = float(np.mean([v for _, v in per_step]))
    max_dh = float(np.max([v for _, v in per_step]))
    mean_band = float(np.mean([_band(floor, k, None, "max_dH_m") for k in range(n)]))
    max_band = float(max(_band(floor, k, None, "max_dH_m") for k in range(n)))
    stem = "hist" if case == "hist_08" else case
    return types.SimpleNamespace(
        max_band=max_band, max_dh=max_dh, mean_band=mean_band, mean_dh=mean_dh, stem=stem
    )


def _print_last_record(
    exhausted: "list[Any] | tuple[list[np.ndarray], list[np.ndarray]] | None",
    n: "int",
    rows: "list[Any]",
) -> "None":
    """Print the run's basal temperature per record and its volume above flotation.

    Args:
        exhausted: The basal film's exhaustion count per record, or None where the arm carries no
            census.
        n: The record count both runs hold.
        rows: Each record's row against MALI's.
    """
    last = rows[-1]
    if "basal_temperature" in last:
        print(
            "hist_08 BASAL T vs MALI per record (outside the draw class): "
            + "  ".join(
                f"r{r['record']} {r['basal_temperature']['max_dTb_K']:.3e}K/"
                f"{int(r['basal_temperature']['n_dTb_switch'])}"
                for r in rows
                if "basal_temperature" in r
            )
        )
        if exhausted is not None:
            print(
                "hist_08 THE DRAW CLASS per record (draws / exhaustions, remnants): "
                + "  ".join(
                    f"r{r['record']} {int(r['basal_temperature']['n_draw'])}/"
                    f"{int(r['basal_temperature']['n_exhausted'])}, "
                    f"{int(r['basal_temperature']['n_remnant'])} at "
                    f"{r['basal_temperature']['remnant_K']:.2e}K"
                    for r in rows
                    if "basal_temperature" in r and "n_draw" in r["basal_temperature"]
                )
            )
        else:
            print(
                "hist_08 NO FILM-EXHAUSTION CENSUS: this arm banked no per-step basal water, so a "
                "0.01 K draw at an exhausting cell reads as a divergence (re-stage from an arm "
                "run since the change)"
            )
    sle_o, sle_m = last["sle_mm"]["ours"], last["sle_mm"]["mali"]
    print(
        f"hist_08 ΔVAF at r{n - 1}: SLE ours {sle_o:+.6f} mm  MALI {sle_m:+.6f} mm  "
        f"err {sle_o - sle_m:+.6f} mm"
    )


def _red_outside_band(
    b: "float",
    k: "int",
    q: "str",
    reds: "list[Any] | list[str]",
    v: "float",
) -> "None":
    """Name a record's quantity outside its band.

    Args:
        b: The verdict's band.
        k: The record.
        q: The verdict's quantity.
        reds: The verdicts outside their bands.
        v: The verdict's value.
    """
    if b == 0.0:
        ok = v == 0.0
    else:
        ok = v <= b
    if not ok:
        reds.append(f"r{k} {q}: {v:.4e} against band {b:.4e} ({v / b if b else float('inf'):.1f}x)")


def _assert_ratchet_and_means(
    acc: "dict",
    days_mali: "np.ndarray",
    marker: "str",
    max_band: "float",
    max_dh: "float",
    mean_band: "float",
    mean_dh: "float",
    n: "int",
    per_step: "list[tuple[Any, Any]]",
    stem: "str",
) -> "None":
    """Assert the ratchet's per-record bound, and the per-step means and maxima in band.

    Args:
        acc: The case's acceptance entry.
        days_mali: MALI's day of each record.
        marker: The arm's trajectory file.
        max_band: The band of the largest per-step thickness misfit [m].
        max_dh: The largest per-step thickness misfit [m].
        mean_band: The mean of the per-step bands [m].
        mean_dh: The mean per-step thickness misfit [m].
        n: The record count both runs hold.
        per_step: Each record's largest thickness misfit [m].
        stem: The case's file stem.
    """
    if acc["ratchet"] and os.path.exists(acc["ratchet"]):
        with open(acc["ratchet"]) as f:
            ratchet = json.load(f)
        r_days = [float(x) for x in ratchet["days_mali"]]
        r_vals = [float(x) for x in ratchet["max_dH_m_per_record"]]
        r_fac = float(ratchet["factor"])
        shared = [
            k for k in range(min(n, len(r_days))) if abs(r_days[k] - float(days_mali[k])) < 1e-6
        ]
        ratchet_rows = [(k, per_step[k][1], r_fac * r_vals[k]) for k in shared]
        _bank(
            f"{stem}_ratchet",
            {"arm": marker, "ratchet": acc["ratchet"], "rows": ratchet_rows},
        )
        print(
            "hist_08 RATCHET vs the fixed tree's own reading: "
            + "  ".join(f"r{k} {v:.3e} <= {lim:.3e}" for k, v, lim in ratchet_rows)
        )
        over = [(k, v, lim) for k, v, lim in ratchet_rows if v > lim]
        assert not over, (
            f"the trajectory regressed past the ratchet at records {over} — {ratchet['reason']}"
        )
    assert mean_dh <= mean_band, f"MEAN over {n} records {mean_dh:.4e} m above {mean_band:.4e}"
    assert max_dh <= max_band, f"MAX over {n} records {max_dh:.4e} m above {max_band:.4e}"


@pytest.mark.parametrize("case", sorted(_ACCEPTANCE_CASES))
def test_the_acceptance_floor_is_the_pairs_own_measurement(case: str) -> None:
    """The acceptance floor's bank is the pair's own measurement.

    The BANK is a second copy of a measured array, so the gate cross-checks it against the
    artifacts it was transcribed from: a transcription of a printout is not a citation.

    Recomputes every number in the case's floor bank from its two arms and MALI's own records with
    the gate's own integrator (`_measure_arm`), and asserts them equal: bitwise for the exact zeros,
    1e-9 relative otherwise. Skips with the `fixture` disposition when the arms are not staged
    under the data root's `artifacts/`.

    Per case: every floor `_ACCEPTANCE_CASES` declares is cross-checked against its own pair and its
    own MALI run, `hist_08`'s against the full 16-record run and the others against MALI's run in
    the case's `output/`.

    Args:
        case: The acceptance case.
    """
    acc = _ACCEPTANCE_CASES[case]
    staged_pair = _staged_pair(acc, case)
    gs = _globalstats(staged_pair.hist)
    assert gs is not None, "globalStats.nc absent — the floor's integral half cannot be recomputed"

    checked, worst = 0, 0.0
    # each arm on the floor's record axis (`_arm_series`: annual, or record 0 and every step)
    _cross_check_floor(acc, checked, gs, staged_pair, worst)


def _cross_check_floor(
    acc: dict, checked: int, gs: tuple, staged_pair: "types.SimpleNamespace", worst: float
) -> None:
    """The floor's bank recomputed from the pair, each number asserted equal to it.

    The pair's spread at each banked record, from both arms at once (the mutual max |dH| and the
    arms' own integrals differenced in the floor's units), then each arm's rows by the gate's own
    integrator (`_measure_arm`): bitwise where the bank holds an exact zero, 1e-9 relative
    otherwise. The count reproduced and the worst relative difference are printed.

    Args:
        acc: The acceptance case's declaration (`_ACCEPTANCE_CASES`).
        checked: The banked numbers reproduced before this call.
        gs: MALI's global stats: the days and the values (`_globalstats`).
        staged_pair: The staged pair (`_staged_pair`).
        worst: The worst relative difference before this call.
    """
    pair_series = _pair_series(staged_pair.arms)
    # The pair spread, recomputed from both arms at once: the mutual max |dH|, and
    # the two arms' own integrals differenced in the floor's units.
    (_n_a, H_a), (_n_b, H_b) = list(pair_series.fields.items())[:2]
    gs_day, gsv = gs
    for k, banked in enumerate(staged_pair.floor["records"]):
        pairs, want = _pair_spreads(
            H_a,
            H_b,
            staged_pair.area,
            banked,
            staged_pair.bed,
            staged_pair.days_mali,
            gs_day,
            gsv,
            k,
        )
        if "basal_temperature" in want:
            dpair = _pair_tb_spread(staged_pair.H_mali, _n_a, _n_b, k, pair_series.tbs)
            pairs += [
                (float(dpair.max()), want["basal_temperature"]["max_dTb_K"]),
                (float((dpair > _TB_SWITCH_K).sum()), want["basal_temperature"]["n_dTb_switch"]),
            ]
        for g, w in pairs:
            checked += 1
            if w == 0.0:
                assert g == 0.0, ("pair_spread", k, g, w)
            else:
                rel = abs(g - w) / abs(w)
                worst = max(worst, rel)
                assert rel <= 1e-9, ("pair_spread", k, g, w, rel)
    for name, H in pair_series.fields.items():
        rows = _measure_arm(
            H,
            staged_pair.H_mali,
            staged_pair.days_mali,
            staged_pair.bed,
            staged_pair.area,
            gs,
            pair_series.tbs[name],
            pair_series.Tb_mali,
        )
        assert len(rows) == len(staged_pair.floor["records"]), (
            name,
            len(rows),
            len(staged_pair.floor["records"]),
        )
        for r, banked in zip(rows, staged_pair.floor["records"]):
            pairs = [(r["max_dH_m"], banked["max_dH_m"][name])]
            pairs += [
                (r["globalstats_rel"][q], banked["globalstats_rel"][q][name]) for q in GS_QUANTITIES
            ]
            pairs += [
                (r["change_from_record0"][q], banked["change_from_record0"][q][name])
                for q in PAPER_QUANTITIES
            ]
            if "basal_temperature" in banked:
                pairs += [
                    (r["basal_temperature"][q], banked["basal_temperature"][q][name])
                    for q in ("max_dTb_K", "n_dTb_switch")
                ]
            for got, want in pairs:
                checked += 1
                if want == 0.0:
                    assert got == 0.0, (name, r["record"], got, want)
                else:
                    rel = abs(got - want) / abs(want)
                    worst = max(worst, rel)
                    assert rel <= 1e-9, (name, r["record"], got, want, rel)
    print(f"\nfloor cross-check: {checked} banked numbers reproduced, worst rel {worst:.2e}")
    assert checked >= 3 * acc["records"] * (1 + len(GS_QUANTITIES) + len(PAPER_QUANTITIES))


def _staged_pair(
    acc: "dict",
    case: "str",
) -> "types.SimpleNamespace":
    """The pair's arms, MALI's series and the case's bed, area and floor, or skip.

    Args:
        acc: The case's acceptance entry.
        case: The acceptance case.

    Returns:
        A namespace: ``H_mali``, MALI's thickness per record [m]; ``area``, the cells' areas [m^2];
        ``arms``, the pair's arms' trajectory files, by name; ``bed``, the bed topography [m];
        ``days_mali``, MALI's day of each record; ``floor``, the case's acceptance floor; ``hist``,
        the case's MALI run directory.
    """
    import importlib.util
    import pathlib

    hist = REFERENCE_DIR and os.path.join(REFERENCE_DIR, "production", case)
    if not hist:
        pytest.skip("hist trajectory artifacts not staged (large-instance gate)")
    if not os.path.exists(acc["floor"]):
        pytest.skip(
            "fixture: the fixture has no acceptance floor banked for the selected case — it is "
            "formed from the case's own pair (an FO arm and an Albany arm), as hist_08's was"
        )
    floor = _load_floor(acc["floor"])
    # The arms live under the data root's `artifacts/` (`conftest.data_root`, `$JAXMALI_DATA`).
    _spec = importlib.util.spec_from_file_location(
        "_jaxmali_tests_conftest_floor", pathlib.Path(__file__).resolve().parents[1] / "conftest.py"
    )
    _ct = importlib.util.module_from_spec(cast("ModuleSpec", _spec))
    cast("Loader | Any", cast("ModuleSpec", _spec).loader).exec_module(_ct)
    root = pathlib.Path(_ct.data_root() or "/nonexistent") / "artifacts"
    arms = {name: root / spec["artifact"] for name, spec in floor["arms"].items()}
    missing = [str(p) for p in arms.values() if not p.exists()]
    mali = _mali_records(hist)
    if missing or mali is None:
        pytest.skip(f"the floor's arms are not staged: {missing or 'MALI records absent'}")
    H_mali, days_mali, _states, full = mali
    if case == "hist_08":
        assert full, "the floor was measured against the FULL 16-record MALI run, not the excerpt"
    assert H_mali.shape[0] == acc["records"] == len(floor["records"]), (
        f"{case}: MALI carries {H_mali.shape[0]} records, the floor {len(floor['records'])}, "
        f"the declaration {acc['records']}"
    )
    bed, area = _grid_fields(hist)
    return types.SimpleNamespace(
        H_mali=H_mali,
        area=area,
        arms=arms,
        bed=bed,
        days_mali=days_mali,
        floor=floor,
        hist=hist,
    )


def _pair_series(arms: "dict[Any, Any]") -> "types.SimpleNamespace":
    """Each arm's thickness and basal temperature series, and MALI's basal temperature.

    Args:
        arms: The pair's arms' trajectory files, by name.

    Returns:
        A namespace: ``Tb_mali``, MALI's basal temperature per record [K]; ``fields``, each arm's
        thickness per record, by name [m]; ``tbs``, each arm's basal temperature per record, by name
        [K].
    """
    series = {n_: _arm_series(np.load(p_, allow_pickle=False)) for n_, p_ in arms.items()}
    fields = {n_: s_[0] for n_, s_ in series.items()}
    tbs = {n_: s_[1] for n_, s_ in series.items()}
    Tb_mali = _MALI_TB[0]
    return types.SimpleNamespace(Tb_mali=Tb_mali, fields=fields, tbs=tbs)


def _pair_spreads(
    H_a: "np.ndarray",
    H_b: "np.ndarray",
    area: "np.ndarray",
    banked: "dict",
    bed: "np.ndarray",
    days_mali: "np.ndarray",
    gs_day: "np.ndarray",
    gsv: "dict",
    k: "int",
) -> "tuple":
    """One record's spreads between the pair's arms, each beside its banked value.

    Args:
        H_a: The pair's first arm's thickness per record [m].
        H_b: The pair's second arm's thickness per record [m].
        area: The cells' areas [m^2].
        banked: The record's banked spreads.
        bed: The bed topography [m].
        days_mali: MALI's day of each record.
        gs_day: The global stats' days.
        gsv: The global stats' values.
        k: The record.

    Returns:
        ``pairs``, the record's spreads between the pair's arms; ``want``, the record's banked
        spreads, by quantity.
    """
    j = int(np.argmin(np.abs(gs_day - days_mali[k])))
    ga, gb = _gate_integrals(H_a[k], bed, area), _gate_integrals(H_b[k], bed, area)
    pa, pb = _paper_integrals(H_a[k], bed, area), _paper_integrals(H_b[k], bed, area)
    p0a, p0b = _paper_integrals(H_a[0], bed, area), _paper_integrals(H_b[0], bed, area)
    want = banked["pair_spread"]
    pairs = [(float(np.abs(H_a[k] - H_b[k]).max()), want["max_dH_m"])]
    pairs += [
        (abs(ga[q] - gb[q]) / abs(float(gsv[q][j])), want["globalstats_rel"][q])
        for q in GS_QUANTITIES
    ]
    pairs += [
        (abs((pa[q] - p0a[q]) - (pb[q] - p0b[q])), want["change_from_record0"][q])
        for q in PAPER_QUANTITIES
    ]
    return pairs, want


def _pair_tb_spread(
    H_mali: "np.ndarray",
    _n_a: "str",
    _n_b: "str",
    k: "int",
    tbs: "dict[Any, Any]",
) -> "np.ndarray":
    """The pair's basal temperature spread on the record's iced cells.

    Args:
        H_mali: MALI's thickness per record [m].
        _n_a: The pair's first arm's name.
        _n_b: The pair's second arm's name.
        k: The record.
        tbs: Each arm's basal temperature per record, by name [K].

    Returns:
        The pair's basal temperature spread on the record's iced cells [K].
    """
    (t_a, t_b) = (tbs[_n_a][k], tbs[_n_b][k])
    iced = H_mali[k] > 0.0
    dpair = np.abs(t_a - t_b)[iced]
    return dpair


def test_the_cfl_is_malis_velocity_at_THIS_record_over_the_whole_15_year_run() -> None:
    """The read point, at production scale and with an external oracle.

    0 solves, MALI's own arrays on both sides.

    ``test_hist_sequence_matches_mali_records`` gates the law at three restart states and passes. It
    cannot see which velocity the law is fed, because at each of those states there is only one on
    offer. This row supplies both and asserts which one MALI used:

    * for every annual record ``k``, our ``adaptive_dt`` on the ``normalVelocity`` MALI wrote at
      RECORD ``k`` reproduces the ``deltat`` MALI then took: 15 records, whole-second agreement (max
      |diff| 0.000 s);
    * the same law on record ``k-1``'s velocity does not. That is the coverage assertion, and it is
      what indicts a loop that reads the CFL from the carried (previous-geometry) velocity: worst
      114.3 d (9,872,198 s), median 26.2 d, over the 14 records where both are available.
    """
    mali_step_ledger = _mali_step_ledger()

    rows, prev_u = [], None
    for path in mali_step_ledger.states:
        with xr.open_dataset(path) as ds:
            days = np.asarray(ds["daysSinceStart"].values).ravel()
            nv = np.asarray(ds["normalVelocity"].values)
        for i, day in enumerate(days):
            t_s = float(day) * 86400.0
            # MALI's own next step: the first record it wrote strictly after this one.
            j = np.searchsorted(mali_step_ledger.step_day, day + 1.0e-6)
            if j >= len(mali_step_ledger.step_dt):
                continue
            u_now = _layer_midpoints_myr(nv[i], mali_step_ledger.fmap)
            st = ModelState(
                H=jnp.zeros(mali_step_ledger.mesh.n_cells),
                u_edge=jnp.zeros(mali_step_ledger.mesh.n_edges),
                u_layer=u_now,
            )
            ours = float(
                adaptive_dt(mali_step_ledger.mesh, st, mali_step_ledger.cfg, jnp.asarray(t_s))
            )
            stale = None
            if prev_u is not None:
                st_p = ModelState(
                    H=jnp.zeros(mali_step_ledger.mesh.n_cells),
                    u_edge=jnp.zeros(mali_step_ledger.mesh.n_edges),
                    u_layer=prev_u,
                )
                stale = float(
                    adaptive_dt(mali_step_ledger.mesh, st_p, mali_step_ledger.cfg, jnp.asarray(t_s))
                )
            rows.append(
                dict(
                    day=float(day),
                    mali_s=float(mali_step_ledger.step_dt[j]),
                    ours_s=ours,
                    diff_s=ours - float(mali_step_ledger.step_dt[j]),
                    stale_s=stale,
                    stale_diff_s=None
                    if stale is None
                    else stale - float(mali_step_ledger.step_dt[j]),
                )
            )
            prev_u = u_now
    _bank("hist_cfl_read_point", rows)
    for r in rows:
        sd = "  —" if r["stale_diff_s"] is None else f"{r['stale_diff_s'] / 86400:+8.3f} d"
        print(
            f"\nday {r['day']:7.1f}  MALI {cast('float', r['mali_s']) / 86400:8.4f} d  "
            f"ours(this rec) {cast('float', r['ours_s']) / 86400:8.4f} d  "
            f"diff {r['diff_s']:8.3f} s  |  stale-read diff {sd}"
        )
    assert len(rows) >= 15, f"coverage lost: only {len(rows)} annual records compared"
    worst = max(abs(cast("float", r["diff_s"])) for r in rows)
    stale_worst = max(abs(r["stale_diff_s"]) for r in rows if r["stale_diff_s"] is not None)
    print(
        f"\nCFL READ POINT: this-record worst {worst:.2f} s | "
        f"previous-record worst {stale_worst:.0f} s ({stale_worst / 86400:.1f} d)"
    )
    # Coverage first: the two candidate velocities must be distinguishable, or
    # the assertion below cannot fail on the read point.
    assert stale_worst > 86400.0, (
        f"MALI's own consecutive records give CFL steps within {stale_worst:.0f} s of "
        "each other — this run cannot tell the two read points apart"
    )
    for r in rows:
        assert abs(cast("float", r["diff_s"])) <= 1.0, (
            f"day {r['day']:.1f}: our CFL law on MALI's OWN normalVelocity at THIS "
            f"record gives {cast('float', r['ours_s']) / 86400:.4f} d against MALI's realised "
            f"{cast('float', r['mali_s']) / 86400:.4f} d ({r['diff_s']:.1f} s) — MALI sets deltat "
            "from the velocity solved at this geometry (fe_rk.F:258 / :639)"
        )


def _mali_step_ledger() -> "types.SimpleNamespace":
    """MALI's realised step ledger from its per-step stream, with the case's mesh.

    Returns:
        A namespace: ``cfg``, the case's configuration; ``fmap``, the file's edge map onto the
        mesh's edges; ``mesh``, the case's mesh; ``states``, MALI's state per record; ``step_day``,
        MALI's step ends [day]; ``step_dt``, MALI's steps [s].
    """
    if not (_HIST and os.path.isdir(os.path.join(_HIST, "output", "mali_full"))):
        pytest.skip("hist_08 15-year MALI run (output/mali_full) not staged")
    states = sorted(glob.glob(os.path.join(_HIST, "output", "mali_full", "output_state_*.nc")))
    fluxes = sorted(
        glob.glob(os.path.join(_HIST, "output", "mali_full", "output_flux_all_timesteps_*.nc"))
    )
    if not (states and fluxes):
        pytest.skip("MALI's 15-year state/flux streams not staged")
    _ais_grid_or_skip()
    cfg = config_from_namelist(open(os.path.join(_HIST, "namelist.landice")).read())
    mesh = load_mpas_mesh(_AIS_GRID)
    fmap = np.asarray(file_edge_map(_AIS_GRID))

    # MALI's realised step ledger, from its own per-timestep stream.
    step_day: list[np.ndarray] | np.ndarray
    step_dt: list[np.ndarray] | np.ndarray
    step_day, step_dt = [], []
    for path in fluxes:
        with xr.open_dataset(path) as ds:
            step_day.append(np.asarray(ds["daysSinceStart"].values).ravel())
            step_dt.append(np.asarray(ds["deltat"].values).ravel())
    step_day = np.concatenate(step_day)
    step_dt = np.concatenate(step_dt)
    order = np.argsort(step_day)
    step_day, step_dt = step_day[order], step_dt[order]
    return types.SimpleNamespace(
        cfg=cfg, fmap=fmap, mesh=mesh, states=states, step_day=step_day, step_dt=step_dt
    )


# ============================================================================= The draw class:
# MALI'S own TWO RUNS of this case differ by it
# =============================================================================


def test_MALIs_own_two_runs_of_hist08_differ_by_the_draw_class_at_year_2() -> None:
    """**The external oracle for the basal-temperature divergence**, 0 solves.

    MALI's two runs of the production case that are staged side by side (the 4-record bundle,
    output/output_state_2000.nc, and the 15-year run, output/mali_full/output_state_2000.nc) are
    compared record by record.

    What it establishes, and why the acceptance row's Tb verdict is partitioned: the two MALI runs
    start bitwise equal (record 0), sit at MALI's own run-to-run floor at year 1 (thickness
    ~1e-12 m, Tb ~1e-13 K), and at year 2 differ by exactly 0.01 K at one grounded cell (8875) with
    the thickness still at the floor: MALI's own back-off (`mpas_li_thermal.F:2933-2936`) decided by
    the film's last bit (`:2852`). Our np=16 arms flip the same cell the same way. So a 0.01 K
    difference at a film-exhaustion cell is not a fidelity defect of this model: MALI does not
    reproduce itself there. When a staged arm carries the film census, every MALI-vs-MALI switch
    cell is asserted to be one of our exhaustion cells at the producing step: the class is the same
    class.
    """
    if not _HIST:
        pytest.skip("hist trajectory artifacts not staged (large-instance gate)")
    a_path = os.path.join(_HIST, "output", "output_state_2000.nc")
    b_path = os.path.join(_HIST, "output", "mali_full", "output_state_2000.nc")
    if not (os.path.exists(a_path) and os.path.exists(b_path)):
        pytest.skip("fixture: MALI's second run of hist_08 is not staged (output/mali_full/)")
    with xr.open_dataset(a_path) as a, xr.open_dataset(b_path) as b:
        Ta, Tb_ = np.asarray(a["basalTemperature"].values), np.asarray(b["basalTemperature"].values)
        Ha, Hb = np.asarray(a["thickness"].values), np.asarray(b["thickness"].values)
    n = min(Ta.shape[0], Tb_.shape[0])
    assert n >= 3, f"only {n} shared records"
    rows: list[dict[str, Any]] = []
    for k in range(n):
        iced = Ha[k] > 0.0
        d = np.abs(Ta[k] - Tb_[k])
        sw = np.flatnonzero((d > _TB_SWITCH_K) & iced)
        rows.append(
            dict(
                record=k,
                max_dTb_K=float(d[iced].max()),
                max_dH_m=float(np.abs(Ha[k] - Hb[k]).max()),
                switch_cells=[int(c) for c in sw],
                switch_dev_K=float(np.abs(d[sw] - _BACKOFF_K).max()) if sw.size else 0.0,
            )
        )
    _bank("mali_vs_mali_draw_class", {"rows": rows})
    print(
        "\nMALI vs MALI (4-record bundle vs 15-year run): "
        + "  ".join(
            f"r{r['record']} dTb {r['max_dTb_K']:.2e}K dH {r['max_dH_m']:.2e}m "
            f"switches {r['switch_cells']}"
            for r in rows
        )
    )
    # Coverage: two different runs (a nonzero year-1 thickness difference), from one state
    _assert_draw_class(rows)


def _assert_draw_class(
    rows: "list[dict[str, Any]]",
) -> "None":
    """Assert MALI's two runs differ at year 2 by the draw class alone.

    Args:
        rows: The year-2 rows of MALI's two runs.
    """
    assert rows[0]["max_dTb_K"] == 0.0 and rows[0]["max_dH_m"] == 0.0, (
        "the two runs do not share record 0"
    )
    assert 0.0 < rows[1]["max_dH_m"] < 1e-9, (
        f"year 1 differs by {rows[1]['max_dH_m']:.3e} m — not two runs at MALI's floor"
    )
    assert rows[1]["max_dTb_K"] < 1e-9, f"year 1 Tb differs by {rows[1]['max_dTb_K']:.3e} K"
    # The draw: at year 2 MALI differs from itself by exactly the back-off at a nonempty set
    r2 = rows[2]
    assert r2["switch_cells"], "MALI's two runs agree at year 2 — the oracle has nothing to show"
    assert r2["switch_dev_K"] <= 1e-9, (
        "a MALI-vs-MALI switch at year 2 is not the 0.01 K back-off: "
        f"dev {r2['switch_dev_K']:.3e} K"
    )
    assert r2["max_dH_m"] < 1e-9, f"year 2 thickness differs by {r2['max_dH_m']:.3e} m"
    # The class is the same class: with a staged arm carrying the film census, MALI's own
    # switch cells are film-exhaustion cells of ours at the producing step
    marker = os.environ.get("JAXMALI_HIST_TRAJECTORY") or os.path.join(
        cast("str", _HIST), "output", "jaxmali_hist_trajectory.npz"
    )
    if os.path.exists(marker):
        z = np.load(marker, allow_pickle=False)
        ex = _exhaustions_per_record(z, 3)
        if ex is not None:
            ex = ex[0]
            not_ours = [c for c in r2["switch_cells"] if not ex[2][c]]
            print(
                f"our exhaustion cells at the year-2 step: {int(ex[2].sum())}; "
                f"MALI's switches outside them: {not_ours}"
            )
            assert not not_ours, (
                f"MALI's own year-2 switch cells {not_ours} are not film-exhaustion cells of the "
                "staged arm — the draw class does not explain them"
            )


def test_the_draw_partition_admits_only_the_back_off_at_an_exhausting_cell() -> None:
    """The classifier's negative controls.

    A 0.01 K difference at a cell that did not exhaust its film is outside the draw class (and
    counts as a switch); a 0.012 K difference at an exhausting cell is not a draw either; a 0.01 K
    difference at an exhausting cell is one, exactly; and a remnant is a lineage cell above the band
    that is no longer at the back-off.
    """
    n = 10
    iced = np.ones(n, dtype=bool)
    ex = np.zeros(n, dtype=bool)
    ex[[2, 3, 4]] = True
    d = np.zeros(n)
    d[2] = _BACKOFF_K  # a draw
    d[3] = _BACKOFF_K + 2.0e-3  # exhausting, but not the back-off
    d[5] = _BACKOFF_K  # the back-off at a non-exhausting cell
    d[7] = 3.0e-3  # a remnant of an earlier draw
    band = 1.0e-6
    lin = np.zeros(n, dtype=bool)
    lin[7] = True  # an earlier-step exhaustion — the lineage excludes the producing step's
    part = _draw_partition(d, iced, ex, lin, band)
    assert part["draw_cells"] == [2] and part["n_draw"] == 1.0 and part["draw_dev_K"] == 0.0
    assert part["n_dTb_switch"] == 2.0, part  # cells 3 and 5 are switches outside the class
    assert part["max_dTb_K"] == _BACKOFF_K + 2.0e-3
    assert part["n_remnant"] == 1.0 and part["remnant_K"] == 3.0e-3
    # without a census there is one class and nothing is admitted
    one = _draw_partition(d, iced, None, None, band)
    assert one["n_dTb_switch"] == 3.0 and "n_draw" not in one
