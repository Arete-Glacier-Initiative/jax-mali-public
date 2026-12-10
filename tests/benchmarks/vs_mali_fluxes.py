"""The vs-MALI checks of the global mass-balance fluxes against MALI's ``globalStats`` series.

The 'mismip' melt law's flux, the applied SMB under MALI's ablation cap, the ISMIP6 melt law's flux
on its single-basin fixture, and the grounded basal melt at the production case.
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

from jaxmali.conservation.mass import continuity_step
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.mesh.io import edge_field_on_mesh, file_edge_map, load_mpas_mesh
from jaxmali.parameterizations import extent
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

_BMB_BUNDLE = "mismipplus_2000m_bmbmismip10y_gl"


_BMB_RUN_DIR = "landice/mismipplus/smoke_test/2000m/run_model"


_BMB_EXPECTATIONS = dict(
    # Prediction stated before the first run: this comparison is pure algebra —
    # our closure evaluated at MALI's own recorded state vs the field MALI
    # integrated, no advection in the loop — so agreement should be at the
    # 1e-10-relative class, limited only by the lowerSurface convention and
    # f64 summation order.
    coverage_floating_min=100,  # floating cells; a grounded-only fixture cannot test this
    coverage_flux_gt_yr=0.5,  # |totalFloatingBasalMassBal| must actually fire
    rel_gate=1e-8,
    # Last measured, first run: 9.135e-16; the pure-algebra prediction held exactly (ours and MALI
    # both -311.1296 Gt/yr at min).
    last_measured_rel=9.135e-16,
    # Vacuousness on the raw-vs-applied axis, checked and stated: globalStats books
    # floatingBasalMassBalApplied, and this gate compares the raw law against it, so the 9.1e-16
    # agreement is also the measurement that no cell melted out on this bundle (raw == applied to
    # machine precision; the mismip law tapers as H -> 0, so the cap never engages). This gate does
    # Not exercise the applied limiting; the ismip6 law gate below does, and asserts it as coverage
    # (coverage_meltout).
)


def check_mismip(suite_bundle: Callable[[str], str]) -> None:
    """Holds the 'mismip' melt law's flux to MALI's floating basal mass balance.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.
    """
    s = _mismip_inputs(suite_bundle)

    # Coverage, asserted first (the 8 km variant failed here: thin ice, drafts
    # above z0, melt 0.009 Gt/yr max — see cases/physics_fixtures.tsv).
    n_floating = _mismip_coverage(s)

    rel = _mismip_series(s, n_floating)
    assert rel < s.exp["rel_gate"], (
        f"melt series disagrees by rel {rel:.3e} (gate {s.exp['rel_gate']}) — "
        "attribute before touching the gate"
    )


def _mismip_series(s: types.SimpleNamespace, n_floating: int) -> float:
    from jaxmali.parameterizations.melt import mismip_basal_melt

    rho = dict(rho_ice=s.cfg.rho_ice, rho_ocean=s.cfg.rho_ocean, sea_level=s.cfg.sea_level)
    n_steps = s.thickness.shape[0] - 1
    ours = np.array(
        [
            float(
                jnp.sum(
                    mismip_basal_melt(jnp.asarray(s.thickness[k]), s.bed, **rho) * s.mesh.area_cell
                )
            )
            * s.cfg.rho_ice
            / 1e12
            for k in range(n_steps)
        ]
    )
    theirs = s.mali_bmb[1 : n_steps + 1]

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(os.path.join(art_dir, "bmb_flux_series.npz"), ours=ours, mali=theirs)

    rel = np.abs(ours - theirs).max() / max(np.abs(theirs).max(), 1e-300)
    print(
        f"\nmismip BMB flux vs globalStats, {n_steps} yr: ours min {ours.min():.4f} Gt/yr, "
        f"MALI min {theirs.min():.4f}, worst rel {rel:.3e} ({n_floating} floating cells)"
    )
    return rel


def _mismip_coverage(s: types.SimpleNamespace) -> int:
    from jaxmali.parameterizations import extent

    adj = extent.load_mask_adjacency(os.path.join(s.run, "landice_grid.nc"))
    cell0 = extent.mali_masks(
        adj,
        s.h0,
        s.bed,
        rho_ice=s.cfg.rho_ice,
        rho_ocean=s.cfg.rho_ocean,
        sea_level=s.cfg.sea_level,
        dynamic_thickness=s.cfg.dynamic_thickness,
    )[0]
    n_floating = int(((cell0 & extent.MASK_FLOATING) != 0).sum())
    assert n_floating >= s.exp["coverage_floating_min"], f"only {n_floating} floating cells"
    assert np.abs(s.mali_bmb).max() > s.exp["coverage_flux_gt_yr"], (
        f"bundle melt max {np.abs(s.mali_bmb).max():.3f} Gt/yr — the law never fires here"
    )
    return n_floating


def _mismip_inputs(suite_bundle: Callable[[str], str]) -> types.SimpleNamespace:
    from jaxmali.core.config import config_from_template

    exp = _BMB_EXPECTATIONS
    run = os.path.join(suite_bundle(_BMB_BUNDLE), *_BMB_RUN_DIR.split("/"))
    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    cfg = config_from_template(run)
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as grid:
        bed = grid["bedTopography"].values.squeeze().astype(np.float64)
        h0 = grid["thickness"].values.squeeze().astype(np.float64)
    with xr.open_dataset(os.path.join(run, "output.nc")) as ds:
        thickness = ds["thickness"].values
    with xr.open_dataset(os.path.join(run, "globalStats.nc")) as gs:
        mali_bmb = gs["totalFloatingBasalMassBal"].values / 1e12  # kg/yr -> Gt/yr
    return types.SimpleNamespace(
        exp=exp, run=run, mesh=mesh, cfg=cfg, bed=bed, h0=h0, thickness=thickness, mali_bmb=mali_bmb
    )


_C1_EXPECTATIONS = dict(
    # Prediction stated before the first run: mask + cap evaluated at MALI's
    # own states is near-pure algebra, except on the sentinel boundary cells,
    # where the applied value is -(advected eps)/dt and our transported eps
    # differs from MALI's at the machinery class (~1e-7 m) — so rel ~1e-7..1e-9
    # against a 12.9 Gt/yr scale. Gate at 1e-6.
    coverage_flux_gt_yr=1.0,
    rel_gate=1e-6,
    # Last measured, first run: 5.399e-13 (better than the ~1e-7 prediction: the sentinel-cell eps
    # differences sit below the machinery class); ours and MALI both max 12.8784 Gt/yr.
    last_measured_rel=5.399e-13,
)


def check_applied_smb(suite_bundle: Callable[[str], str]) -> None:
    """Holds our applied SMB's flux to MALI's ``totalSfcMassBal`` series.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.
    """
    s = _applied_smb_inputs(suite_bundle)
    assert np.abs(s.mali_smb).max() > s.exp["coverage_flux_gt_yr"], "applied SMB never fires"

    n_steps, ours, theirs = _applied_smb_series(s)

    rel = _applied_smb_report(ours, theirs, n_steps)
    assert rel < s.exp["rel_gate"], (
        f"applied-SMB series disagrees by rel {rel:.3e} (gate {s.exp['rel_gate']}) — "
        "attribute before touching the gate"
    )


def _applied_smb_report(ours: np.ndarray, theirs: np.ndarray, n_steps: int) -> float:
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(os.path.join(art_dir, "applied_smb_flux_series.npz"), ours=ours, mali=theirs)

    rel = np.abs(ours - theirs).max() / max(np.abs(theirs).max(), 1e-300)
    print(
        f"\napplied-SMB flux vs totalSfcMassBal, {n_steps} yr: ours max {ours.max():.4f} "
        f"Gt/yr, MALI max {theirs.max():.4f}, worst rel {rel:.3e}"
    )
    return rel


def _applied_smb_series(s: types.SimpleNamespace) -> tuple[int, np.ndarray, np.ndarray]:
    n_steps = s.thickness.shape[0] - 1
    bed_j = jnp.asarray(s.bed)
    ours: Any = []
    for k in range(n_steps):
        h_k = s.thickness[k]
        # The application mask at the step's state ...
        masked = jnp.where(
            (h_k <= 0.0) & (bed_j < s.cfg.sea_level) & (s.smb_raw > 0.0), 0.0, s.smb_raw
        )
        # ... then transport, then the cap at the post-transport column (M7c1).
        h_t = continuity_step(s.mesh, h_k, s.u_bar[k], jnp.zeros(s.mesh.n_cells), dt=1.0)
        applied = jnp.maximum(masked, -h_t / 1.0)
        ours.append(float(jnp.sum(applied * s.mesh.area_cell)) * s.cfg.rho_ice / 1e12)
    ours = np.array(ours)
    theirs = s.mali_smb[1 : n_steps + 1]
    return n_steps, ours, theirs


def _applied_smb_inputs(suite_bundle: Callable[[str], str]) -> types.SimpleNamespace:
    from jaxmali.core.config import config_from_template

    exp = _C1_EXPECTATIONS
    run = os.path.join(suite_bundle(_BMB_BUNDLE), *_BMB_RUN_DIR.split("/"))
    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    cfg = config_from_template(run)
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as grid:
        fractions = grid["layerThicknessFractions"].values.squeeze()
        bed = grid["bedTopography"].values.squeeze().astype(np.float64)
        smb_raw = jnp.asarray(grid["sfcMassBal"].values.squeeze() / cfg.rho_ice * SECONDS_PER_YEAR)
    with xr.open_dataset(os.path.join(run, "output.nc")) as ds:
        thickness = jnp.asarray(ds["thickness"].values)
        u_iface = cast(
            "Any",
            edge_field_on_mesh(
                ds["normalVelocity"], file_edge_map(os.path.join(run, "landice_grid.nc"))
            ),
        ).values
    u_layer = 0.5 * (u_iface[:, :, :-1] + u_iface[:, :, 1:])
    u_bar = jnp.asarray((u_layer @ fractions) * SECONDS_PER_YEAR)
    with xr.open_dataset(os.path.join(run, "globalStats.nc")) as gs:
        mali_smb = gs["totalSfcMassBal"].values / 1e12
    return types.SimpleNamespace(
        exp=exp,
        mesh=mesh,
        cfg=cfg,
        bed=bed,
        smb_raw=smb_raw,
        thickness=thickness,
        u_bar=u_bar,
        mali_smb=mali_smb,
    )


_ISMIP6_BUNDLE = "mismipplus_2000m_bmbismip6_10y_gl"


_ISMIP6_RUN_DIR = "landice/mismipplus/smoke_test/2000m/run_model"


_ISMIP6_EXPECTATIONS = dict(
    # Per-cell comparison against MALI's raw floatingBasalMassBal field (in the output stream by
    # authoring), our law at the record-(k-1) state vs the field written at record k. The first
    # (integral-only) fixture proved the accumulator distinction: globalStats books the applied flux
    # (mpas_li_global_stats.F:408), which diverges from the raw law once cells melt out
    # (mpas_li_advection.F:1052-1070 hands leftover ablation back) — measured onset year 5,
    # raw-vs-applied integral gap growing to 1.1 Gt/yr (rel 7e-3) by year 10, while years 1-4 agreed
    # at 1e-15. Our stepping applies the same cap; the law gate compares law-to-law.
    coverage_floating_min=100,
    coverage_flux_gt_yr=0.5,  # |totalFloatingBasalMassBal| must fire
    # The interpolation must be exercised: some draft below the shallowest
    # layer center (the 8 km mismip harvest failed exactly this class).
    coverage_draft_below_z0=True,
    # The nonlocal PATH must be able to fail (fixture-relevance): the
    # basin-mean TF differs from local TF by at least this margin somewhere —
    # a constant-TF fixture passes even if the mean is wrongly local.
    coverage_mean_local_margin_k=0.15,
    # The melt-out limiting must also be exercised (it is the reason this
    # gate is per-cell): raw != applied somewhere in the series.
    coverage_meltout=True,
    rel_gate=1e-8,
    # First run: per-cell worst rel 2.796e-16 over 10 yr x 56k cells (consumption 1.645e-15,
    # accounting 3.619e-15, margin 0.222 K, 3383 floating): machine precision; the law is exact.
    last_measured_rel=2.796e-16,
)


def check_ismip6_flux(suite_bundle: Callable[[str], str]) -> None:
    """Holds the ISMIP6 melt law's flux to MALI's on the single-basin fixture.

    Args:
        suite_bundle: Resolves a reference bundle's name to its directory.
    """
    inp = _ismip6_flux_grid(suite_bundle)
    out = _ismip6_flux_output(inp)

    cov = _ismip6_flux_coverage(inp, out)

    fields = _ismip6_flux_fields(inp, out, cov)

    rel0, rel_acct = _ismip6_flux_books(fields, out, inp)

    # The law gate, per cell, every year.
    rel = _ismip6_flux_report(fields, rel0, rel_acct, cov)
    assert rel < inp.exp["rel_gate"], (
        f"melt field disagrees by rel {rel:.3e} (gate {inp.exp['rel_gate']}) — attribute first"
    )
    if inp.exp["last_measured_rel"] is not None:
        assert rel <= 10 * inp.exp["last_measured_rel"]


def _ismip6_flux_report(
    fields: types.SimpleNamespace, rel0: float, rel_acct: float, cov: types.SimpleNamespace
) -> float:
    scale = np.abs(fields.theirs).max()
    rel = np.abs(fields.ours - fields.theirs).max() / max(scale, 1e-300)
    print(
        f"\nismip6 BMB law field vs MALI, {fields.n_steps} yr per-cell: worst rel {rel:.3e} "
        f"(consumption rel {rel0:.3e}, accounting rel {rel_acct:.3e}, "
        f"margin {cov.margin:.3f} K, {cov.n_floating} floating)"
    )
    return rel


def _ismip6_flux_books(
    fields: types.SimpleNamespace, out: types.SimpleNamespace, inp: types.SimpleNamespace
) -> tuple[float, float]:
    # Consumption: the law on the authored fields at the authored grid state must equal the flux
    # MALI applied in year 1 (globalStats record 1; record 0 is the startup write, measured 0.0 —
    # and no cell melts out in year 1, so raw == applied there).
    ours0 = float((fields.ours[0] * fields.area).sum()) * SECONDS_PER_YEAR / 1e12
    rel0 = abs(ours0 - out.mali_bmb[1]) / max(abs(out.mali_bmb[1]), 1e-300)
    assert rel0 < inp.exp["rel_gate"], (
        f"CONSUMPTION check failed: ours {ours0:.6f} Gt/yr at the authored state vs "
        f"MALI year-1 {out.mali_bmb[1]:.6f} (rel {rel0:.3e}) — MALI did not consume the "
        f"authored fields, or the law differs"
    )

    # Accounting identity: globalStats books the applied flux, exactly.
    rel_acct = (
        np.abs(fields.applied_gt[1:] - out.mali_bmb[1:]).max() / np.abs(out.mali_bmb[1:]).max()
    )
    assert rel_acct < inp.exp["rel_gate"], (
        f"applied-field integral disagrees with globalStats by rel {rel_acct:.3e} — "
        "the accumulator is not floatingBasalMassBalApplied as read"
    )
    if inp.exp["coverage_meltout"]:
        meltout_gap = np.abs(out.raw_field - out.applied_field).max()
        assert meltout_gap > 0.0, (
            "raw == applied everywhere — the melt-out limiting is unexercised and this "
            "gate degenerates to the integral form; extend the run or thin the shelf"
        )
    return rel0, rel_acct


def _ismip6_flux_fields(
    inp: types.SimpleNamespace, out: types.SimpleNamespace, cov: types.SimpleNamespace
) -> types.SimpleNamespace:
    from jaxmali.parameterizations.melt import ismip6_basal_melt

    def our_melt_kg_m2_s(h: np.ndarray) -> np.ndarray:
        melt = ismip6_basal_melt(
            jnp.asarray(h),
            inp.bed,
            delta_t=inp.delta_t,
            gamma0=inp.gamma0,
            offset=inp.offset,
            **out.law_kw,
        )  # m(ice)/yr
        return np.asarray(melt) * inp.cfg.rho_ice / SECONDS_PER_YEAR

    area = np.asarray(inp.mesh.area_cell)
    n_steps = out.thickness.shape[0] - 1
    # The field written at record k is the melt computed during the step from
    # the record-(k-1) state.
    ours = np.stack([our_melt_kg_m2_s(out.thickness[k]) for k in range(n_steps)])
    theirs = out.raw_field[1 : n_steps + 1]
    applied_gt = (out.applied_field * area).sum(axis=1) * SECONDS_PER_YEAR / 1e12

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "bmb_ismip6_law_fields.npz"),
        ours=ours,
        mali_raw=theirs,
        mali_applied=out.applied_field,
        globalstats_gt_yr=out.mali_bmb,
        margin_k=cov.margin,
        tf_draft=cov.tf_draft,
        mean_tf=cov.mean_tf,
    )
    return types.SimpleNamespace(
        area=area, n_steps=n_steps, ours=ours, theirs=theirs, applied_gt=applied_gt
    )


def _ismip6_flux_coverage(
    inp: types.SimpleNamespace, out: types.SimpleNamespace
) -> types.SimpleNamespace:
    from jaxmali.parameterizations.melt import ismip6_tf_at_draft

    # Coverage, all asserted before any comparison.
    adj = extent.load_mask_adjacency(os.path.join(inp.run, "landice_grid.nc"))
    cell0 = extent.mali_masks(
        adj, inp.h0, inp.bed, dynamic_thickness=inp.cfg.dynamic_thickness, **out.rho
    )[0]
    n_floating = int(((cell0 & extent.MASK_FLOATING) != 0).sum())
    assert n_floating >= inp.exp["coverage_floating_min"], f"only {n_floating} floating cells"
    assert np.abs(out.mali_bmb).max() > inp.exp["coverage_flux_gt_yr"], (
        f"bundle melt max {np.abs(out.mali_bmb).max():.3f} Gt/yr — the law never fires here"
    )
    tf_draft, mean_tf, active = ismip6_tf_at_draft(jnp.asarray(inp.h0), inp.bed, **out.law_kw)
    tf_draft, mean_tf, active = np.asarray(tf_draft), np.asarray(mean_tf), np.asarray(active)
    if inp.exp["coverage_draft_below_z0"]:
        lower = np.maximum(
            inp.bed, out.rho["sea_level"] - inp.h0 * (inp.cfg.rho_ice / inp.cfg.rho_ocean)
        )
        assert lower[active].min() < inp.z_ocean[0], (
            "no draft below the shallowest layer center — interpolation unexercised"
        )
    margin = np.abs(tf_draft[active] - mean_tf[inp.basin[active]]).max()
    assert margin >= inp.exp["coverage_mean_local_margin_k"], (
        f"basin-mean vs local TF margin {margin:.3f} K below "
        f"{inp.exp['coverage_mean_local_margin_k']} — the NONLOCAL path cannot fail on "
        f"this fixture (constant-TF class); re-author with a stronger gradient"
    )
    return types.SimpleNamespace(
        n_floating=n_floating, tf_draft=tf_draft, mean_tf=mean_tf, margin=margin
    )


def _ismip6_flux_output(inp: types.SimpleNamespace) -> types.SimpleNamespace:
    with xr.open_dataset(os.path.join(inp.run, "output.nc")) as ds:
        thickness = ds["thickness"].values
        raw_field = ds["floatingBasalMassBal"].values  # the law, kg/m^2/s
        applied_field = ds["floatingBasalMassBalApplied"].values
    with xr.open_dataset(os.path.join(inp.run, "globalStats.nc")) as gs:
        mali_bmb = gs["totalFloatingBasalMassBal"].values / 1e12  # kg/yr -> Gt/yr

    rho = dict(rho_ice=inp.cfg.rho_ice, rho_ocean=inp.cfg.rho_ocean, sea_level=inp.cfg.sea_level)
    law_kw = dict(
        mesh=inp.mesh,
        tf_3d=inp.tf_3d,
        z_ocean=inp.z_ocean,
        basin=inp.basin,
        n_basins=int(inp.basin.max()) + 1,
        **rho,
    )
    return types.SimpleNamespace(
        thickness=thickness,
        raw_field=raw_field,
        applied_field=applied_field,
        mali_bmb=mali_bmb,
        rho=rho,
        law_kw=law_kw,
    )


def _ismip6_flux_grid(suite_bundle: Callable[[str], str]) -> types.SimpleNamespace:
    from jaxmali.core.config import config_from_template

    exp = _ISMIP6_EXPECTATIONS
    run = os.path.join(suite_bundle(_ISMIP6_BUNDLE), *_ISMIP6_RUN_DIR.split("/"))
    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    cfg = config_from_template(run)
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as grid:
        bed = grid["bedTopography"].values.squeeze().astype(np.float64)
        h0 = grid["thickness"].values.squeeze().astype(np.float64)
        # The forcing exactly as MALI read it — from the grid, not a sidecar.
        tf_3d = np.ascontiguousarray(
            grid["ismip6shelfMelt_3dThermalForcing"].values.squeeze().T
        )  # file (nCells, nLayers) -> law (nLayers, nCells)
        z_ocean = grid["ismip6shelfMelt_zOcean"].values
        basin = grid["ismip6shelfMelt_basin"].values.astype(np.int32)
        delta_t = float(grid["ismip6shelfMelt_deltaT"].values[0])
        gamma0 = float(grid["ismip6shelfMelt_gamma0"].values)
        offset = grid["ismip6shelfMelt_offset"].values
    return types.SimpleNamespace(
        exp=exp,
        run=run,
        mesh=mesh,
        cfg=cfg,
        bed=bed,
        h0=h0,
        tf_3d=tf_3d,
        z_ocean=z_ocean,
        basin=basin,
        delta_t=delta_t,
        gamma0=gamma0,
        offset=offset,
    )


#: The grounded-basal-melt sibling's expectations, each with its provenance.
_HIST_GBMB = dict(
    # MALI's own applied fraction of its grounded cells, counted from `groundedBasalMassBalApplied`
    # at year 15: 18,330 of 39,549 = 46.3 % (area-weighted 45.6 %). 53.7 % of MALI's grounded cells
    # get exactly zero, because on a frozen bed MALI's basal flux row balances the budget by
    # construction and the melt is zero without any mask.
    mali_applied_fraction=0.463,
    fraction_tol=0.03,
    # Per-record domain total, ours against MALI's. The band is a ratchet at the pre-fix
    # measurement's own scale, kept as it was: clause (2b) in the row asserts the agreement two
    # implementations of the same law on the same state reach.
    total_ratio_tol=0.06,
    # The binning is the point and it is not decoration. A domain total of 1.17x
    # hid a 2.34x on ice faster than 500 m/yr, because 98 % of the grounded cells
    # move slower than 100 m/yr and dominate the sum. The frictional and strain
    # heating terms both scale with speed, so a defect in either is a
    # SPEED-dependent one and only a speed-binned comparison can see it.
    speed_bins_m_yr=((0.0, 20.0), (20.0, 100.0), (100.0, 500.0), (500.0, 1.0e9)),
    band_ratio_tol=0.10,
    min_cells_per_band=100,
)


def check_gbmb() -> None:
    """Holds our grounded basal melt to MALI's, per record, per cell and by ice speed."""
    paths = _gbmb_paths()

    ours = _gbmb_ours(paths)

    mali = _gbmb_mali(paths)

    rows = _gbmb_rows(ours, mali)

    _gbmb_report(rows)

    # (1) the applied set.
    _gbmb_verdict(rows, ours)


def _gbmb_verdict(rows: "list[dict[str, Any]]", ours: types.SimpleNamespace) -> None:
    for r in rows:
        assert abs(r["mali_frac"] - ours.exp["mali_applied_fraction"]) < ours.exp["fraction_tol"], (
            f"day {r['day']}: MALI's own applied fraction {r['mali_frac']:.3f} is not the "
            f"banked {ours.exp['mali_applied_fraction']} — the reference moved, re-derive"
        )
        assert abs(r["ours_frac"] - r["mali_frac"]) < ours.exp["fraction_tol"], (
            f"day {r['day']}: we apply grounded melt on {r['ours_frac']:.1%} of grounded "
            f"cells against MALI's {r['mali_frac']:.1%}. MALI's basal FLUX row zeroes the "
            "melt on a frozen bed without any mask (mpas_li_thermal.F:2333-2368); a "
            "fraction near 100 % means that switch is not being reproduced"
        )
    # (2) the domain total.
    for r in rows:
        assert abs(r["ratio"] - 1.0) < ours.exp["total_ratio_tol"], (
            f"day {r['day']}: our grounded thermal sink is {r['ratio']:.4f}x MALI's "
            f"({r['ours_gt_yr']:.2f} vs {r['mali_gt_yr']:.2f} Gt/yr)"
        )
    # (2b) the tight assertion, beside (2)'s 6 % band, which stays as it was. With `tb[j]` paired to
    # the record it was written at (the axis note above), the two implementations of MALI's own law
    # on MALI's own state agree at **1.79e-07** on the domain total, **8.28e-07** in the worst speed
    # band and **1.77e-04** on the applied fraction, measured on the banked trajectory and ratcheted
    # here at ~50x.
    tot = max(abs(r["ratio"] - 1.0) for r in rows)
    frac = max(abs(r["ours_frac"] - r["mali_frac"]) for r in rows)
    band = max(
        abs(b["ratio"] - 1.0)
        for r in rows
        for b in r["bands"]
        if b["n"] >= ours.exp["min_cells_per_band"]
    )
    print(
        f"\nGROUNDED BMB, record-aligned: worst |ratio-1| total {tot:.3e} | "
        f"band {band:.3e} | applied-fraction {frac:.3e}"
    )
    assert tot <= 1.0e-5, (
        f"the domain total is {tot:.3e} from MALI's own, record for record (ratchet "
        "1e-5, measured 1.79e-07). Both sides evaluate the SAME law at the SAME "
        "state, so anything above roundoff here is a real divergence"
    )
    assert band <= 1.0e-4, (
        f"the worst populated speed band is {band:.3e} from MALI's (ratchet 1e-4, "
        "measured 8.28e-07) — a speed-dependent residue is the signature both live "
        "terms in the basal budget (friction, strain heating) leave"
    )
    assert frac <= 1.0e-3, (
        f"the APPLIED SET differs from MALI's by {frac:.3e} of grounded cells "
        "(ratchet 1e-3, measured 1.77e-04) — the PMP/flux switch decides membership"
    )

    # (3) the SPEED bins — the assertion the total cannot make.
    for r in rows:
        for b in r["bands"]:
            if b["n"] < ours.exp["min_cells_per_band"]:
                continue
            assert abs(b["ratio"] - 1.0) < ours.exp["band_ratio_tol"], (
                f"day {r['day']}, ice speed [{b['lo']:.0f},{b['hi']:.0f}) m/yr "
                f"({b['n']} cells): our grounded melt is {b['ratio']:.4f}x MALI's "
                f"({b['ours']:.4e} vs {b['mali']:.4e} m3/yr) while the DOMAIN total is "
                f"{r['ratio']:.4f}x. Both live terms in the basal energy budget scale "
                "with speed (frictional heating, and the strain heating that drives the "
                "internal PMP capping), so a speed-dependent ratio localises which"
            )


def _gbmb_report(rows: "list[dict[str, Any]]") -> None:
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "hist_grounded_bmb_gate.json"), "w") as fh:
        json.dump({"rows": rows}, fh, indent=1)

    # Coverage first.
    assert len(rows) >= 5, f"only {len(rows)} matched records — the row is near-vacuous"
    assert all(abs(r["mali_gt_yr"]) > 1.0 for r in rows), (
        "MALI applies under 1 Gt/yr of grounded basal melt somewhere in this series — "
        "the term is inert and this fixture cannot gate it"
    )
    for r in rows:
        print(
            f"\nday {r['day']:8.1f}: applied frac ours {r['ours_frac']:.3f} MALI "
            f"{r['mali_frac']:.3f} | total ours {r['ours_gt_yr']:8.2f} MALI "
            f"{r['mali_gt_yr']:8.2f} Gt/yr  ratio {r['ratio']:.4f}  | bands "
            + " ".join(f"[{b['lo']:.0f},{b['hi']:.0f}) {b['ratio']:.3f}" for b in r["bands"])
        )


def _gbmb_rows(
    ours: types.SimpleNamespace, mali: types.SimpleNamespace
) -> list[dict[str, float | list]]:
    def grounded_of(H: np.ndarray) -> np.ndarray:
        ice = H > 0.0
        return ice & ~(
            (
                ours.cfg.rho_ice * H
                < ours.cfg.rho_ocean * np.maximum(ours.cfg.sea_level - ours.bed, 0.0)
            )
            & ice
        )

    k2myr = SECONDS_PER_YEAR / ours.cfg.rho_ice
    rows = []
    for i in range(min(ours.tb.shape[0], len(ours.t_days))):
        day = round(float(ours.t_days[i]), 3)
        if day not in mali.ref:
            continue
        H_mali, gm = _gbmb_mali_at(mali, day, k2myr)
        grd_m = grounded_of(H_mali)
        grd_o = grounded_of(ours.H_ours[min(i + 1, ours.H_ours.shape[0] - 1)])
        sp = mali.sp_by_day[min(mali.sp_by_day, key=lambda d: abs(d - day))]
        o_tot = float((ours.tb[i] * ours.area)[grd_o].sum())
        m_tot = float((gm * ours.area)[grd_m].sum())
        bands = []
        for lo, hi in ours.exp["speed_bins_m_yr"]:
            qo = grd_o & (sp >= lo) & (sp < hi)
            qm = grd_m & (sp >= lo) & (sp < hi)
            bo, bm = float((ours.tb[i] * ours.area)[qo].sum()), float((gm * ours.area)[qm].sum())
            bands.append(
                dict(
                    lo=lo, hi=hi, n=int(qm.sum()), ours=bo, mali=bm, ratio=(bo / bm) if bm else 0.0
                )
            )
        rows.append(
            dict(
                day=day,
                ours_frac=float((grd_o & (ours.tb[i] != 0.0)).sum() / max(grd_o.sum(), 1)),
                mali_frac=float((grd_m & (gm != 0.0)).sum() / max(grd_m.sum(), 1)),
                ours_gt_yr=o_tot * ours.cfg.rho_ice / 1e12,
                mali_gt_yr=m_tot * ours.cfg.rho_ice / 1e12,
                ratio=(o_tot / m_tot) if m_tot else 0.0,
                bands=bands,
            )
        )
    return rows


def _gbmb_mali_at(
    mali: types.SimpleNamespace, day: float, k2myr: float
) -> tuple[np.ndarray, np.ndarray]:
    gm_kg, H_mali = mali.ref[day]
    gm = gm_kg * k2myr  # m/yr
    return H_mali, gm


def _gbmb_mali(paths: types.SimpleNamespace) -> types.SimpleNamespace:
    import glob

    import netCDF4

    # MALI's per-step applied field and thickness, keyed by day.
    ref = {}
    for path in paths.fluxes:
        with netCDF4.Dataset(path) as ds:
            days = np.asarray(ds["daysSinceStart"][:]).ravel()
            for k in range(len(days)):
                ref[round(float(days[k]), 3)] = (
                    np.asarray(ds["groundedBasalMassBalApplied"][k]).astype(np.float64),
                    np.asarray(ds["thickness"][k]).astype(np.float64),
                )
    # MALI's surface speed, for the binning — nearest annual state to each record.
    sp_by_day = {}
    for path in sorted(glob.glob(os.path.join(paths.mali, "output_state_*.nc"))):
        with netCDF4.Dataset(path) as ds:
            days = np.asarray(ds["daysSinceStart"][:]).ravel()
            for k in range(len(days)):
                sp_by_day[float(days[k])] = (
                    np.asarray(ds["surfaceSpeed"][k]).astype(np.float64) * SECONDS_PER_YEAR
                )
    assert sp_by_day, "no MALI state carries surfaceSpeed — the binning cannot be built"
    return types.SimpleNamespace(ref=ref, sp_by_day=sp_by_day)


def _gbmb_ours(paths: types.SimpleNamespace) -> types.SimpleNamespace:
    import netCDF4

    from jaxmali.core.config import config_from_template

    exp = _HIST_GBMB
    cfg = config_from_template(paths.hist)
    with netCDF4.Dataset(paths.grid) as ds:
        bed = np.asarray(ds["bedTopography"][:]).squeeze().astype(np.float64)
        area = np.asarray(ds["areaCell"][:]).ravel().astype(np.float64)

    tb = np.asarray(paths.ours_npz["thermal_bmb_series"])  # (n_rec, nCells) m/yr
    H_ours = np.asarray(paths.ours_npz["thickness"])
    # The RECORD axis, not the step axis. `thermal_bmb_series` is written by the run's
    # `checkpoint()`, once per forcing interval, so entry j is the state at the end of year j+1;
    # `step_t_days` is the per-step axis and has roughly twice as many entries. Pairing `tb[j]` with
    # `step_t_days[j]` would compare our year-j melt against MALI's j-th step and still pass the 6 %
    # band, because the quantity is nearly constant (-28.7 to -35.4 Gt/yr); on MALI's schedule the
    # shift reads as MALI's day-260.4 record (essentially no grounded melt yet, -0.006 Gt/yr)
    # against our year-1 field.
    #
    # The geometry index (`H_ours[i + 1]` below) reads record j+1 the same way. The record axis is
    # Strictly tighter than the step axis, and clause (2b) below asserts the agreement it makes
    # visible.
    _t_years = np.asarray(paths.ours_npz["t_years"])
    t_days = np.rint(_t_years[1:] * 365.0)
    return types.SimpleNamespace(
        exp=exp, cfg=cfg, bed=bed, area=area, tb=tb, H_ours=H_ours, t_days=t_days
    )


def _gbmb_paths() -> types.SimpleNamespace:
    import glob

    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    hist = os.path.join(REFERENCE_DIR, "production", "hist_08")
    npz_path = os.path.join(hist, "output", "jaxmali_hist_trajectory.npz")
    mali = os.path.join(hist, "output", "mali_full")
    fluxes = sorted(glob.glob(os.path.join(mali, "output_flux_all_timesteps_*.nc")))
    grid = os.path.join(hist, "landice_grid.nc")
    if not (os.path.exists(npz_path) and fluxes and os.path.exists(grid)):
        pytest.skip("hist_08 trajectory / mali_full flux stream not staged")

    ours_npz = np.load(npz_path, allow_pickle=True)
    if "thermal_bmb_series" not in ours_npz.files or ours_npz["thermal_bmb_series"].size == 0:
        pytest.skip(
            "acceptance gate: the staged hist_08 15-year arm banks no per-record "
            "`thermal_bmb_series` field, so our grounded melt cannot be compared per "
            "cell. The run banks it, and the arm that produces it is ONE deliberate AIS "
            "run (~33 solves), scheduled once after the fix rather than per commit: "
            "`python -m jaxmali.runtime.launch 16 examples/run_case.py <case> --out-dir <dir>` "
            "on hist_08's case set to 15 years, thermal on and ksp_pc_side=right"
        )
    return types.SimpleNamespace(hist=hist, mali=mali, fluxes=fluxes, grid=grid, ours_npz=ours_npz)
