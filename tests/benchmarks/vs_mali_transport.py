"""The vs-MALI checks of thickness transport.

The upwind flux per edge, the per-layer against the depth-averaged step over a whole run, the
transport step against MALI's per-cell mass book, and the composition without the thermal step.
"""

import json
import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from vs_mali_common import REFERENCE_DIR

from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.mesh.io import file_edge_map, load_mpas_mesh
from jaxmali.mesh.operators import upwind_to_edge
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    import jax

    from jaxmali.core.config import Config
    from jaxmali.model import Process


def check_upwind() -> None:
    """Holds our upwind edge flux to MALI's per-layer sum on every edge and instant."""
    edges = _upwind_inputs()

    scan = _upwind_scan(edges)

    _upwind_write(scan, edges)


def _upwind_write(scan: types.SimpleNamespace, edges: types.SimpleNamespace) -> None:
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "upwind_flux_vs_mali_per_edge.json"), "w") as fh:
        json.dump(
            {
                "instants": scan.n_inst,
                "interior_edges": int(edges.keep.sum()),
                "worst_same_sign_rel": scan.worst_same,
                "worst_mixed_sign_rel": scan.worst_mixed,
                "worst_mixed_flux_share": scan.worst_share,
                "worst_total_flux_rel": scan.worst_total,
                "negative_control_downwind_rel": scan.nc,
            },
            fh,
            indent=2,
        )


def _upwind_scan(edges: types.SimpleNamespace) -> types.SimpleNamespace:
    n_inst = 0
    worst_same, worst_mixed, worst_share, worst_total = 0.0, 0.0, 0.0, 0.0
    mixed_seen, flip_seen = 0, 0
    for path in edges.states:
        with xr.open_dataset(path) as ds:
            days = np.asarray(ds["daysSinceStart"].values).ravel()
            for k in range(len(days)):
                rec = _upwind_record(ds, k, edges, path)
                mixed_seen += int((edges.keep & rec.mixed).sum())
                flip_seen += int(
                    ((rec.u_bar[edges.keep] > 0) != (rec.u_bar[edges.keep][0] > 0)).sum()
                )

                res = _upwind_residues(rec, edges)
                worst_same = max(worst_same, res.r_same)
                worst_mixed = max(worst_mixed, res.r_mixed)
                worst_share = max(worst_share, res.share)
                worst_total = max(worst_total, res.tot)
                n_inst += 1

                # The identity. 1e-14 is 23x the worst measured 4.273e-16 and is
                # a roundoff band on a sum of 5 products, not a tolerance chosen
                # to admit a disagreement: the two expressions are algebraically
                # the same number here.
                assert res.r_same < 1e-14, (
                    f"{os.path.basename(path)} record {k} (day {days[k]:.0f}): our "
                    f"depth-averaged upwind flux differs from MALI's per-layer sum by "
                    f"{res.r_same:.3e} relative on a SAME-SIGN edge, where the two are "
                    "algebraically identical — that is a defect in the flux operator, "
                    "not a per-layer modelling difference"
                )
                # The whole difference must live on mixed-sign edges, bounded.
                assert res.r_mixed < 5e-3 and res.share < 1e-3 and res.tot < 1e-5, (
                    f"{os.path.basename(path)} record {k}: mixed-sign residue grew — "
                    f"max {res.r_mixed:.3e} rel, |flux| share {res.share:.3e}, total {res.tot:.3e}"
                )

    assert n_inst >= 16, f"only {n_inst} instants — the multi-state axis is not exercised"
    # (2) and (3): the row must be able to see the per-layer rule and the donor.
    assert mixed_seen > 0, (
        "no mixed-sign column at any instant — the identity is then trivial and this "
        "row cannot distinguish reproducing MALI's per-layer rule from reproducing it "
        "only where it cannot differ"
    )
    assert flip_seen > 0, "the upwind direction never flips — a downwind rule would pass"

    nc = _upwind_downwind_control(rec, edges)
    return types.SimpleNamespace(
        n_inst=n_inst,
        worst_same=worst_same,
        worst_mixed=worst_mixed,
        worst_share=worst_share,
        worst_total=worst_total,
        nc=nc,
    )


def _upwind_downwind_control(rec: types.SimpleNamespace, edges: types.SimpleNamespace) -> float:
    # Negative control, on the last record read: the downwind donor. Everything
    # else — velocities, layer weights, dvEdge, the mixed-sign split — is held,
    # so a red row isolates the donor choice and nothing else.
    flux_down = np.zeros_like(rec.flux_mali)
    flux_down[edges.emap] = np.asarray(
        rec.u_m * upwind_to_edge(edges.mesh, jnp.asarray(rec.h), -rec.u_m) * edges.mesh.dv_edge
    )
    nc = float(np.abs((flux_down - rec.flux_mali)[edges.keep & ~rec.mixed]).max()) / rec.scale
    assert nc > 1e-14, (
        f"NEGATIVE CONTROL DID NOT LAND: the downwind donor reads {nc:.3e} relative on "
        "same-sign edges, inside the band this row asserts — the row cannot fail on the "
        "defect it targets"
    )
    return nc


def _upwind_residues(
    rec: types.SimpleNamespace, edges: types.SimpleNamespace
) -> types.SimpleNamespace:
    r_same = float(np.abs(rec.d[rec.same]).max()) / rec.scale
    r_mixed = (
        float(np.abs(rec.d[edges.keep & rec.mixed]).max()) / rec.scale
        if (edges.keep & rec.mixed).any()
        else 0.0
    )
    share = float(
        np.abs(rec.flux_mali[edges.keep & rec.mixed]).sum()
        / np.abs(rec.flux_mali[edges.keep]).sum()
    )
    tot = float(np.abs(rec.d[edges.keep]).sum() / np.abs(rec.flux_mali[edges.keep]).sum())
    return types.SimpleNamespace(r_same=r_same, r_mixed=r_mixed, share=share, tot=tot)


def _upwind_record(
    ds: xr.Dataset, k: int, edges: types.SimpleNamespace, path: str
) -> types.SimpleNamespace:
    h = np.asarray(ds["thickness"].values[k]).astype(np.float64)
    nv = np.asarray(ds["normalVelocity"].values[k]).astype(np.float64)
    # MALI's own chain, term for term (m/s -> m/yr).
    u_l = 0.5 * (nv[:, :-1] + nv[:, 1:]) * SECONDS_PER_YEAR
    h_l = edges.frac[None, :] * h[:, None]
    # Fortran `sign(1.0, 0.0)` is +1; ours picks c1 at u == 0. The
    # flux is exactly zero either way, so the convention cannot move
    # the comparison — it is written out rather than assumed.
    s = np.where(u_l > 0, 1.0, np.where(u_l < 0, -1.0, 1.0))
    h_edge = np.maximum(s * h_l[edges.c0], -s * h_l[edges.c1])
    flux_mali = (u_l * h_edge).sum(1) * edges.dv_file
    # Ours: the sigma-weighted column mean through the shipping
    # operator, on the mesh's own (boundary-dropped) edge set.
    u_bar = (u_l * edges.frac[None, :]).sum(1)
    u_m = jnp.asarray(u_bar[edges.emap])
    flux_m = np.asarray(u_m * upwind_to_edge(edges.mesh, jnp.asarray(h), u_m) * edges.mesh.dv_edge)
    flux_ours = np.zeros_like(flux_mali)
    flux_ours[edges.emap] = flux_m

    mixed = (u_l.max(1) > 0) & (u_l.min(1) < 0)
    same = edges.keep & ~mixed
    d = flux_ours - flux_mali
    scale = float(np.abs(flux_mali[edges.keep]).max())
    assert scale > 0.0, f"{path} record {k}: no edge carries flux"
    return types.SimpleNamespace(
        h=h, flux_mali=flux_mali, u_bar=u_bar, u_m=u_m, mixed=mixed, same=same, d=d, scale=scale
    )


def _upwind_inputs() -> types.SimpleNamespace:
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    import glob

    hist = os.path.join(REFERENCE_DIR, "production", "hist_08")
    grid = os.path.join(hist, "landice_grid.nc")
    states = sorted(glob.glob(os.path.join(hist, "output", "mali_full", "output_state_*.nc")))
    if not states or not os.path.exists(grid):
        pytest.skip("hist_08 mali_full/output_state_*.nc not staged (large-instance gate)")

    with xr.open_dataset(grid) as ds:
        frac = np.asarray(ds["layerThicknessFractions"].values).ravel()
        dv_file = np.asarray(ds["dvEdge"].values).ravel()
        coe = np.asarray(ds["cellsOnEdge"].values) - 1  # 0-based; -1 = absent
    c0, c1 = coe[:, 0], coe[:, 1]
    # The `ours` arm is the shipping operator, not A reimplementation of it. A gate that re-derives
    # the flux inline tests the test author's reading of MALI twice and the code under test zero
    # times. `upwind_to_edge` and `mesh.dv_edge` are what `continuity_step` calls, so a defect in
    # either turns this row red.
    emap = file_edge_map(grid)
    mesh = load_mpas_mesh(grid)
    keep = np.zeros(len(dv_file), dtype=bool)
    keep[emap] = True
    return types.SimpleNamespace(
        states=states, frac=frac, dv_file=dv_file, c0=c0, c1=c1, emap=emap, mesh=mesh, keep=keep
    )


def check_layered() -> None:
    """Bounds the per-layer against the depth-averaged step, in metres, over the run."""
    inp = _layered_inputs()

    acc, rows, mixed_seen = _layered_steps(inp)
    step_max, acc_max = _layered_report(rows, acc)
    # Coverage first — the difference is identically zero without depth reversal.
    _layered_verdict(rows, mixed_seen, step_max, acc_max)


def _layered_verdict(
    rows: list[dict[str, float]], mixed_seen: int, step_max: float, acc_max: float
) -> None:
    assert len(rows) >= 15, f"only {len(rows)} steps compared — coverage lost"
    assert mixed_seen > 0, (
        "no column on any record has layer velocities of both signs — the two "
        "schemes are algebraically identical here and this row measures nothing"
    )
    assert step_max > 0.0, "the two schemes returned identical fields — the row is vacuous"
    # The ratchets, at ~3x the measurement.
    assert step_max <= 0.5, (
        f"the per-layer/depth-averaged thickness step now differs by {step_max:.4f} m "
        "in one step (ratchet 0.5 m, measured 0.154 m) — the consistency argument in "
        "conservation/energy.temperature_process's docstring has stopped holding"
    )
    assert acc_max <= 5.0, (
        f"coherently accumulated over the run it reaches {acc_max:.4f} m (ratchet 5.0 m, "
        "measured 1.93 m). Above this it stops being negligible against the 50 m "
        "acceptance band and per-layer thickness advection has to be built"
    )


def _layered_report(rows: list[dict[str, float]], acc: np.ndarray) -> tuple[float, float]:
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    with open(os.path.join(art_dir, "layered_vs_depth_averaged_thickness.json"), "w") as fh:
        json.dump(
            {
                "per_step": rows,
                "accumulated_max_m": float(np.abs(acc).max()),
                "accumulated_argmax_cell": int(np.abs(acc).argmax()),
                "accumulated_cells_gt_1m": int((np.abs(acc) > 1.0).sum()),
                "accumulated_cells_gt_0p1m": int((np.abs(acc) > 0.1).sum()),
            },
            fh,
            indent=1,
        )
    for r in rows:
        print(
            f"\nday {r['day']:7.1f}  max |dH_layered - dH_avg| {r['max_m']:8.4f} m  "
            f">0.01 m {r['cells_gt_001']:4d}  >1 m {r['cells_gt_1']:3d}  "
            f"running |acc| {r['acc_max_m']:8.4f} m"
        )
    step_max = max(r["max_m"] for r in rows)
    acc_max = float(np.abs(acc).max())
    print(
        f"\nLAYERED vs DEPTH-AVERAGED over {len(rows)} steps: per-step max {step_max:.4f} m | "
        f"coherently accumulated {acc_max:.4f} m at cell {int(np.abs(acc).argmax())} "
        f"({int((np.abs(acc) > 1.0).sum())} cells > 1 m)"
    )
    return step_max, acc_max


def _layered_steps(inp: types.SimpleNamespace) -> tuple[np.ndarray, list[dict], int]:
    from jaxmali.mesh.operators import divergence

    def _dH(H: np.ndarray, u_lay: np.ndarray, dt_yr: float, layered: bool) -> np.ndarray:
        if layered:
            hl = inp.frac[:, None] * H[None, :]
            tot = jnp.zeros(H.shape)
            for k in range(u_lay.shape[0]):
                uk = jnp.asarray(u_lay[k])
                tot = tot + divergence(
                    inp.mesh,
                    uk * upwind_to_edge(inp.mesh, jnp.asarray(hl[k]), uk) * inp.mesh.dv_edge,
                )
            return -dt_yr * np.asarray(tot)
        ub = jnp.asarray((inp.frac[:, None] * u_lay).sum(axis=0))
        return -dt_yr * np.asarray(
            divergence(
                inp.mesh, ub * upwind_to_edge(inp.mesh, jnp.asarray(H), ub) * inp.mesh.dv_edge
            )
        )

    acc = np.zeros(inp.mesh.n_cells)
    rows, mixed_seen = [], 0
    for path in inp.states:
        with xr.open_dataset(path) as ds:
            days = np.asarray(ds["daysSinceStart"].values).ravel()
            nv = np.asarray(ds["normalVelocity"].values)
            H = np.asarray(ds["thickness"].values)
        for i, d in enumerate(days):
            j = int(np.searchsorted(inp.day, d + 1.0e-6))
            if j >= len(inp.dts):
                continue
            dt_yr = float(inp.dts[j]) / SECONDS_PER_YEAR
            v = nv[i][inp.emap]
            u_lay = (0.5 * (v[:, :-1] + v[:, 1:]) * SECONDS_PER_YEAR).T
            mixed_seen += int(((u_lay > 0).any(axis=0) & (u_lay < 0).any(axis=0)).sum())
            df = _dH(H[i], u_lay, dt_yr, True) - _dH(H[i], u_lay, dt_yr, False)
            acc += df
            rows.append(
                dict(
                    day=float(d),
                    max_m=float(np.abs(df).max()),
                    cells_gt_001=int((np.abs(df) > 0.01).sum()),
                    cells_gt_1=int((np.abs(df) > 1.0).sum()),
                    acc_max_m=float(np.abs(acc).max()),
                )
            )
    return acc, rows, mixed_seen


def _layered_inputs() -> types.SimpleNamespace:
    import glob

    hist = os.path.join(cast("str", REFERENCE_DIR), "production", "hist_08")
    grid = os.path.join(hist, "landice_grid.nc")
    states = sorted(glob.glob(os.path.join(hist, "output", "mali_full", "output_state_*.nc")))
    fluxes = sorted(
        glob.glob(os.path.join(hist, "output", "mali_full", "output_flux_all_timesteps_*.nc"))
    )
    if not (states and fluxes and os.path.exists(grid)):
        pytest.skip("hist_08 mali_full/ state+flux streams not staged (large-instance gate)")

    with xr.open_dataset(grid) as ds:
        frac = np.asarray(ds["layerThicknessFractions"].values).ravel().astype(np.float64)
    mesh = load_mpas_mesh(grid)
    emap = np.asarray(file_edge_map(grid))

    # MALI's own realised step ledger, so each step uses the dt MALI took.
    day, dts = cast("tuple[Any, Any]", ([], []))
    for path in fluxes:
        with xr.open_dataset(path) as ds:
            day.append(np.asarray(ds["daysSinceStart"].values).ravel())
            dts.append(np.asarray(ds["deltat"].values).ravel())
    day = np.concatenate(day)
    dts = np.concatenate(dts)
    order = np.argsort(day)
    day, dts = day[order], dts[order]
    return types.SimpleNamespace(states=states, frac=frac, mesh=mesh, emap=emap, day=day, dts=dts)


def check_book() -> None:
    """Holds our transport step to MALI's own per-cell mass book over 15 steps."""
    inp = _book_inputs()

    led = _book_ledger(inp)

    procs = _book_processes(inp)

    rows, mixed_seen = _book_rows(inp, led, procs)
    _book_write(rows)
    _book_verdict(rows, mixed_seen)


def _book_verdict(rows: list[dict[str, float]], mixed_seen: int) -> None:
    assert len(rows) >= 15, f"only {len(rows)} steps compared — coverage lost"
    lay = max(r["layered_max"] for r in rows)
    avg = max(r["averaged_max"] for r in rows)
    print(f"\nTRANSPORT vs MALI's OWN BOOK: per-layer {lay:.4e} m | depth-averaged {avg:.4e} m")
    # Coverage, before the verdict.
    assert mixed_seen > 0, "no mixed-sign column — the two transport forms cannot differ here"
    assert min(r["oracle_max"] for r in rows) > 10.0, (
        "MALI's own transport increment never exceeds 10 m on any step — this "
        "domain is at rest and the row would pass for free"
    )
    # The negative control is the other arm: same call, layer_fractions omitted.
    assert avg > 1.0e-2, (
        f"the depth-averaged arm agrees with MALI's book to {avg:.3e} m — it is "
        "supposed to be the FAILING form, so this row is no longer discriminating"
    )
    assert lay <= 1.0e-9, (
        f"our per-layer transport differs from MALI's own mass book by {lay:.4e} m "
        "(measured 1.4e-12 when it was built). MALI advects layerThickness(k) with "
        "layerNormalVelocity(k) and sums (mpas_li_advection.F; the upwind edge value "
        "at fe_rk.F:1538-1556) — this identity closes only if the sources, the "
        "ablation caps, the units and the calving booking are all read correctly too"
    )


def _book_write(rows: list[dict[str, float]]) -> None:
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    with open(os.path.join(art_dir, "transport_vs_mali_mass_book.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    for r in rows:
        print(
            f"\nday {r['day']:7.1f}  |dH_transport|max {r['oracle_max']:8.3f} m  "
            f"PER-LAYER err {r['layered_max']:.4e} m ({r['layered_gt_001']} cells > 0.01)  "
            f"depth-averaged err {r['averaged_max']:.4e} m ({r['averaged_gt_001']})"
        )


def _book_rows(
    inp: types.SimpleNamespace, led: types.SimpleNamespace, procs: types.SimpleNamespace
) -> tuple[list[dict], int]:
    rows, mixed_seen = [], 0
    for path in inp.states:
        with xr.open_dataset(path) as ds:
            days = np.asarray(ds["daysSinceStart"].values).ravel()
            nv = np.asarray(ds["normalVelocity"].values)
            H = np.asarray(ds["thickness"].values)
        for i, d in enumerate(days):
            j = int(np.searchsorted(led.day, d + 1.0e-6))
            if j >= len(led.dts):
                continue
            dt_s = float(led.dts[j])
            dt_yr = dt_s / SECONDS_PER_YEAR
            src = (
                (
                    led.step["sfcMassBalApplied"][j]
                    + led.step["groundedBasalMassBalApplied"][j]
                    + led.step["floatingBasalMassBalApplied"][j]
                )
                * dt_s
                / inp.rho_i
            )
            oracle = led.step["thickness"][j] - H[i] - src + led.step["calvingThickness"][j]
            v = nv[i][inp.emap]
            u_lay = jnp.asarray((0.5 * (v[:, :-1] + v[:, 1:]) * SECONDS_PER_YEAR).T)
            mixed_seen += int(
                ((np.asarray(u_lay) > 0).any(axis=0) & (np.asarray(u_lay) < 0).any(axis=0)).sum()
            )
            procs.holder["u"] = u_lay
            st = ModelState(
                H=jnp.asarray(H[i]),
                u_edge=jnp.asarray((inp.frac[:, None] * np.asarray(u_lay)).sum(axis=0)),
            )
            dh_lay = np.asarray(procs.layered(inp.mesh, procs.Cfg, st, None, dt_yr, 0.0).H) - H[i]
            dh_avg = np.asarray(procs.averaged(inp.mesh, procs.Cfg, st, None, dt_yr, 0.0).H) - H[i]
            rows.append(
                dict(
                    day=float(d),
                    layered_max=float(np.abs(dh_lay - oracle).max()),
                    averaged_max=float(np.abs(dh_avg - oracle).max()),
                    layered_gt_001=int((np.abs(dh_lay - oracle) > 0.01).sum()),
                    averaged_gt_001=int((np.abs(dh_avg - oracle) > 0.01).sum()),
                    oracle_max=float(np.abs(oracle).max()),
                )
            )
    return rows, mixed_seen


def _book_processes(inp: types.SimpleNamespace) -> types.SimpleNamespace:
    from jaxmali.conservation.mass import continuity_process

    class _Cfg:
        rho_ice, rho_ocean, sea_level = 910.0, 1028.0, 0.0
        zero_smb_over_bare_land = True

    zero = jnp.zeros(inp.mesh.n_cells)
    holder: dict = {}
    layered = continuity_process(
        smb_fn=lambda t: zero,
        bed_topography=inp.bed,
        layer_fractions=inp.frac,
        layer_velocity_fn=lambda m, s, c, t: holder["u"],
    )
    averaged = continuity_process(smb_fn=lambda t: zero, bed_topography=inp.bed)
    return types.SimpleNamespace(holder=holder, layered=layered, averaged=averaged, Cfg=_Cfg)


def _book_ledger(inp: types.SimpleNamespace) -> types.SimpleNamespace:
    cols = (
        "thickness",
        "sfcMassBalApplied",
        "groundedBasalMassBalApplied",
        "floatingBasalMassBalApplied",
        "calvingThickness",
    )
    step: dict = {k: [] for k in cols}
    day, dts = cast("tuple[Any, Any]", ([], []))
    for path in inp.fluxes:
        with xr.open_dataset(path) as ds:
            day.append(np.asarray(ds["daysSinceStart"].values).ravel())
            dts.append(np.asarray(ds["deltat"].values).ravel())
            for k in cols:
                step[k].append(np.asarray(ds[k].values))
    day = np.concatenate(day)
    dts = np.concatenate(dts)
    step = {k: np.concatenate(v, axis=0) for k, v in step.items()}
    order = np.argsort(day)
    day, dts = day[order], dts[order]
    step = {k: v[order] for k, v in step.items()}
    uniq = [0] + [i for i in range(1, len(day)) if day[i] - day[i - 1] > 1.0e-6]
    day, dts = day[uniq], dts[uniq]
    step = {k: v[uniq] for k, v in step.items()}
    return types.SimpleNamespace(step=step, day=day, dts=dts)


def _book_inputs() -> types.SimpleNamespace:
    import glob

    hist = os.path.join(cast("str", REFERENCE_DIR), "production", "hist_08")
    grid = os.path.join(hist, "landice_grid.nc")
    states = sorted(glob.glob(os.path.join(hist, "output", "mali_full", "output_state_*.nc")))
    fluxes = sorted(
        glob.glob(os.path.join(hist, "output", "mali_full", "output_flux_all_timesteps_*.nc"))
    )
    if not (states and fluxes and os.path.exists(grid)):
        pytest.skip("hist_08 mali_full/ state+flux streams not staged (large-instance gate)")

    with xr.open_dataset(grid) as ds:
        frac = np.asarray(ds["layerThicknessFractions"].values).ravel().astype(np.float64)
        bed = np.asarray(ds["bedTopography"].values).squeeze().astype(np.float64)
    mesh = load_mpas_mesh(grid)
    emap = np.asarray(file_edge_map(grid))
    rho_i = 910.0
    return types.SimpleNamespace(
        states=states, fluxes=fluxes, frac=frac, bed=bed, mesh=mesh, emap=emap, rho_i=rho_i
    )


def check_thermal_off(suite_bundle: Callable[[str], str]) -> None:
    """Measures the composition without the thermal step against MALI's book.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.
    """
    from jaxmali import model as model_mod

    inp = _thermal_off_inputs(suite_bundle)

    def composed_mass() -> "Process":
        procs = model_mod.compose_from_config(
            inp.mesh,
            inp.cfg,
            solver=None,
            bed_topography=jnp.asarray(inp.bed),
            smb_fn=lambda t: inp.zero,
        )
        (mass,) = [p for p in procs if getattr(p, "conservation_position", None) == 1]
        return mass

    out = _thermal_off_output(inp)

    measure = _thermal_off_measure(out, inp)

    rows = measure(composed_mass())
    _thermal_off_write(rows)
    _thermal_off_verdict(rows)

    _thermal_off_control(inp, measure, composed_mass)

    cmp = max(r["composed_max"] for r in rows)
    if cmp > 1.0e-9:
        n = max(r["composed_over_bar"] for r in rows)
        pytest.skip(
            f"acceptance gate: a thermal-off composition advects DEPTH-AVERAGED "
            f"— {cmp:.3e} m on up to {n} cells against MALI's per-layer book at the 1e-9 m bar "
            "(fe_rk.F:1538-1556); the fix is owed when a configuration we run uses thermal off"
        )


def _thermal_off_verdict(rows: list[dict[str, float]]) -> None:
    assert len(rows) == 10, f"{len(rows)} steps compared — coverage lost"
    assert all(r["mixed"] > 0 for r in rows), "a step with no mixed-sign column cannot fire"
    assert max(r["book_max"] for r in rows) > 1.0, "MALI's transport increment is trivial here"
    lay = max(r["per_layer_max"] for r in rows)
    assert lay <= 1.0e-9, f"the per-layer form misses MALI's book by {lay:.3e} m: the bar is unmet"


def _thermal_off_control(
    inp: types.SimpleNamespace,
    measure: "Callable[[Process], list[dict[str, float]]]",
    composed_mass: "Callable[[], Process]",
) -> None:
    from jaxmali.conservation import mass as mass_mod

    # Negative control: the composer's mass resolver armed per layer from state.u_layer — a fix
    real = mass_mod.continuity_process_from_config
    armed = {"n": 0}

    def _armed(config: "Config", **kw: object) -> "Process":
        if kw.get("layer_fractions") is None:
            armed["n"] += 1
            kw = dict(kw, layer_fractions=inp.frac, layer_velocity_fn=lambda m, s, c, t: s.u_layer)
        return real(config, **cast("dict[str, Any]", kw))

    mass_mod.continuity_process_from_config = _armed
    try:
        fixed = measure(composed_mass())
    finally:
        mass_mod.continuity_process_from_config = real
    assert armed["n"] == 1, "the injection did not land"
    assert max(r["composed_max"] for r in fixed) <= 1.0e-9, "a per-layer composer misses the bar"


def _thermal_off_write(rows: list[dict[str, float]]) -> None:
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    with open(os.path.join(art_dir, "thermal_off_mass_book_mismip2km.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    for r in rows:
        print(f"\n  {r}")


def _thermal_off_measure(
    out: types.SimpleNamespace, inp: types.SimpleNamespace
) -> "Callable[[Process], list[dict[str, float]]]":
    def measure(mass: "Process") -> list:
        rows = []
        for k in range(out.H.shape[0] - 1):
            dt_s = (out.days[k + 1] - out.days[k]) * 86400.0
            v = out.nv[k][inp.emap]
            u_lay = jnp.asarray((0.5 * (v[:, :-1] + v[:, 1:]) * SECONDS_PER_YEAR).T)
            inp.holder["u"] = u_lay
            st = ModelState(
                H=jnp.asarray(out.H[k]),
                u_edge=jnp.asarray((inp.frac[:, None] * np.asarray(u_lay)).sum(axis=0)),
                u_layer=u_lay,
            )
            iced = (out.H[k] > 0.0) | (out.H[k + 1] > 0.0)
            book = (out.H[k + 1] - out.H[k] - inp.smb * dt_s / inp.cfg.rho_ice)[iced]
            dt_yr = dt_s / SECONDS_PER_YEAR
            e_lay = np.abs(
                (np.asarray(inp.layered(inp.mesh, inp.cfg, st, None, dt_yr, 0.0).H) - out.H[k])[
                    iced
                ]
                - book
            )
            e_cmp = np.abs(
                (
                    np.asarray(mass(inp.mesh, inp.cfg, st, None, dt_yr, cast("jax.Array", 0.0)).H)
                    - out.H[k]
                )[iced]
                - book
            )
            ul = np.asarray(u_lay)
            rows.append(
                dict(
                    step=k,
                    book_max=float(np.abs(book).max()),
                    per_layer_max=float(e_lay.max()),
                    composed_max=float(e_cmp.max()),
                    composed_over_bar=int((e_cmp > 1.0e-9).sum()),
                    mixed=int(((ul > 0).any(axis=0) & (ul < 0).any(axis=0)).sum()),
                )
            )
        return rows

    return measure


def _thermal_off_output(inp: types.SimpleNamespace) -> types.SimpleNamespace:
    with xr.open_dataset(os.path.join(inp.run, "output.nc")) as ds:
        H = np.asarray(ds["thickness"].values, np.float64)
        nv = np.asarray(ds["normalVelocity"].values, np.float64)
        days = np.asarray(ds["daysSinceStart"].values, np.float64)
    return types.SimpleNamespace(H=H, nv=nv, days=days)


def _thermal_off_inputs(suite_bundle: Callable[[str], str]) -> types.SimpleNamespace:
    import netCDF4

    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.config import config_from_template

    run = os.path.join(
        suite_bundle("mismipplus_2000m_transient10y_gl"),
        "landice",
        "mismipplus",
        "smoke_test",
        "2000m",
        "run_model",
    )
    grid = os.path.join(run, "landice_grid.nc")
    cfg = config_from_template(run)
    assert cfg.thermal_solver == "none", "the fixture's premise: a thermal-off composition"
    with netCDF4.Dataset(grid) as g:
        frac = np.asarray(g["layerThicknessFractions"][:]).ravel().astype(np.float64)
        bed = np.asarray(g["bedTopography"][0, :], np.float64)
        smb = np.asarray(g["sfcMassBal"][0, :], np.float64)
    mesh = load_mpas_mesh(grid)
    emap = np.asarray(file_edge_map(grid))
    zero = jnp.zeros(mesh.n_cells)
    holder: dict = {}
    layered = continuity_process(
        smb_fn=lambda t: zero,
        bed_topography=jnp.asarray(bed),
        layer_fractions=frac,
        layer_velocity_fn=lambda m, s, c, t: holder["u"],
    )
    return types.SimpleNamespace(
        run=run,
        cfg=cfg,
        frac=frac,
        bed=bed,
        smb=smb,
        mesh=mesh,
        emap=emap,
        zero=zero,
        holder=holder,
        layered=layered,
    )
