"""The BMB flotation staircase gate: host-only, zero solves.

The 'mismip' melt is continuous at the flotation crossing (cavity height -> 0 => melt -> 0:
kink-class, its docstring says so), but the production law (ismip6, -1288 Gt/yr in production) is a
genuine jump: melt at the crossing is ``-gamma0*cste*(TF(bed)+dT)*|meanTF+dT| + offset``,
generically nonzero, gated by ``jnp.where(active, melt, 0)``. A grounded grounding-line cell
thinning across flotation switches tens of m/yr of melt on discontinuously; ``jax.grad`` through the
``where`` carries only the branch derivative, so a transient inversion's gradient never predicts the
switch. Coherent along the GL under melt-driven thinning.

Both laws are pure JAX closures, so this gate costs milliseconds and no container: the objective is
the area-integrated melt M(H), the probe is the GLP/mask-gate three-row instrument, plus a cross-law
negative control: the same probe on the 'mismip' law must read ~1.0, proving the instrument
distinguishes jump-class from kink-class laws rather than flagging every flotation crossing.

Fixture, physically: the authored gradient-TF ismip6 bundle's last record. Ten years of quadratic-TF
melt have pulled grounded GL cells to within a few metres of flotation (5 cells cross under a
coherent 5 m thinning), and the TF gradient makes the crossing melt values nonzero (asserted: a
zero-TF fixture would make the jump vacuous).

Acceptance twin: the declared smooth active-fraction variant of the melt gating (JAX-side, ours to
declare), held by the acceptance row below to its kernel's derived capacity.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr
from smooth_melt_arms import (
    bank_and_print_the_acceptance,
    default_and_smooth_arms,
    defective_and_fixed_objectives,
    fill_and_derived_capacity,
    full_step_prediction,
    injected_basin_means,
    realised_shares_and_ramp_positions,
    twice_and_once_shares,
)

if TYPE_CHECKING:
    from typing import Any

pytestmark = pytest.mark.benchmark

# Registry-parameterized: a variant whose acceptance is measured on one state is not accepted, so
# the selection comes from the registry and the gate reports which bundles it ran and which it
# skipped, with the reason (filtered probes are findings).
#
# The predicate, physically: this gate needs the ismip6 melt law's input fields (3-d thermal
# forcing, zOcean, basin, gamma0, deltaT, offset) present on the mesh, which only the bmbismip6
# harvest carries; the 'mismip' law is the cross-law control and needs no extra fields, so it runs
# on every candidate.
_BUNDLE_PREDICATE = "carries ismip6shelfMelt_* input fields on landice_grid.nc"
_ISMIP6_FIELDS = (
    "ismip6shelfMelt_3dThermalForcing",
    "ismip6shelfMelt_zOcean",
    "ismip6shelfMelt_basin",
    "ismip6shelfMelt_deltaT",
    "ismip6shelfMelt_gamma0",
    "ismip6shelfMelt_offset",
)


def _candidate_bundles() -> list[str]:
    """Registry entries that could carry this gate's physics.

    Mismipplus grounding-line bundles with a BMB law in the harvest. Membership is derived from the
    registry, never a hand-kept list: a new bmb bundle joins the sweep by being registered.

    Returns:
        The entries' names, sorted.
    """
    from jaxmali.reference import REGISTRY

    return sorted(n for n in REGISTRY if "mismipplus" in n and "bmb" in n)


def _bundle_ids() -> list[str]:
    cands = _candidate_bundles()
    assert cands, "no mismipplus bmb bundle in the REGISTRY — the sweep is vacuous"
    return cands


_EXPECTATIONS = dict(
    blind_eps=0.05,
    cross_eps=5.0,
    min_cross_flips=3,  # 5 grounded cells cross under -5 m on the banked record
    min_jump_melt_m_yr=1.0,  # the crossing melt must be a real jump, not ~0
    # structure of this staircase, sharper than GLP's: grounded cells carry
    # no melt gradient at all, so the blindness is total — analytic = 0
    # exactly against a real FD jump. The gate asserts that structure:
    # blind = both zero; cross = analytic's share of the actual change ~0
    # while |fd| clears a floor; control = ratio ~1; and the cross-law
    # discriminator = the kink-class 'mismip' ramp is an order below the
    # jump-class ismip6 secant on the same probe.
    predicted_share_band=5.0e-2,  # |analytic/fd| on the crossing probe
    control_band=5.0e-2,
    # Measured: mismip ramp = 0.137 of the ismip6 jump on the same probe (kink vs jump); bound at
    # ~2x the measured share.
    mismip_vs_ismip6_max=0.25,
)


def load(suite_bundle: Callable[[str], str], bundle: str) -> tuple:
    """A bundle's mesh, final thickness, bed, densities and ISMIP6 law inputs.

    Skips when the bundle's grid carries no ISMIP6 forcing: the selection is a finding, and its
    class is the fixture's, a staged case that carries them.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle's name.

    Returns:
        ``(mesh, h0, bed, rho, law_kw)``.
    """
    from jaxmali.core.config import config_from_template
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.reference import REGISTRY

    # the run dir comes from the registry's own field (`Case.run_subdir`), not a hardcoded string
    run = os.path.join(suite_bundle(bundle), *REGISTRY[bundle].run_subdir.split("/"))
    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    cfg = config_from_template(run)
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as g:
        missing = [f for f in _ISMIP6_FIELDS if f not in g]
        if missing:
            # Reported, not silently dropped: the selection is a finding. And the message carries
            # its class: this is `fixture`, not `environment`; no command on this box puts
            # ismip6shelfMelt_* fields onto this bundle's `landice_grid.nc`, so what it owes is a
            # different staged case, not an invocation.
            pytest.skip(
                f"fixture has no ismip6 forcing: {bundle} lacks {missing} "
                f"({_BUNDLE_PREDICATE}) — owes a staged case that carries them"
            )
        bed = g["bedTopography"].values.squeeze().astype(np.float64)
        tf_3d = np.ascontiguousarray(g["ismip6shelfMelt_3dThermalForcing"].values.squeeze().T)
        z_ocean = g["ismip6shelfMelt_zOcean"].values
        basin = g["ismip6shelfMelt_basin"].values.astype(np.int32)
        delta_t = float(g["ismip6shelfMelt_deltaT"].values[0])
        gamma0 = float(g["ismip6shelfMelt_gamma0"].values)
        offset = g["ismip6shelfMelt_offset"].values.squeeze().astype(np.float64)
    with xr.open_dataset(os.path.join(run, "output.nc")) as ds:
        h0 = ds["thickness"].values[-1].astype(np.float64)
    rho = dict(rho_ice=cfg.rho_ice, rho_ocean=cfg.rho_ocean, sea_level=cfg.sea_level)
    law_kw = dict(
        mesh=mesh,
        tf_3d=jnp.asarray(tf_3d),
        z_ocean=jnp.asarray(z_ocean),
        basin=basin,
        delta_t=delta_t,
        gamma0=gamma0,
        offset=jnp.asarray(offset),
        n_basins=int(basin.max()) + 1,
        **rho,
    )
    return mesh, h0, bed, rho, law_kw


@pytest.mark.parametrize("bundle", _bundle_ids())
def test_ismip6_flotation_staircase_vs_mismip_kink(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """Check the ISMIP6 melt's flotation switch-on is a staircase its gradient cannot see.

    A blind probe of grounded cells reads zero on both sides, an interior control reads AD/FD near
    one, the crossing probe's gradient predicts none of a real jump, and the MISMIP law's kink is an
    order below the ISMIP6 jump on the same probe.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle's name.
    """
    exp = _EXPECTATIONS
    laws = _the_melt_laws(bundle, suite_bundle)

    # Coherent thinning of the grounded near-flotation GL band.
    active0, d, near = _the_band_probe_and_active_set(exp, laws)

    # Coverage 0 (the row that found a real bug on first firing): the melt
    # gradient must be finite everywhere — the raw interpolation denominator
    # was 0/0 on non-active cells and where-poisoned dM/dH to NaN on 3,200
    # cells (melt.py carries the fix and this row keeps it fixed).
    ctrl, d_ctrl = _the_interior_control(active0, laws, near)

    # Coverage: the crossing cells' melt-on values are a real jump.
    _assert_the_crossing_is_a_real_jump(active0, exp, laws, near)

    rows = _the_four_probes(active0, d, d_ctrl, exp, laws)

    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        # Keyed by bundle: a fixed name would overwrite every run but the last once the gate is
        # parameterized
        os.path.join(art_dir, f"bmb_staircase_gate_{bundle}.npz"),
        **{f"{k}_{f}": v for k, r in rows.items() for f, v in r.items()},
        near_cells=near,
        control_cell=ctrl,
    )
    summary = {
        k: (f"share={v['share']:.4f}", f"fd={v['fd']:.3e}", f"flips={v['flips']}")
        for k, v in rows.items()
    }
    print(f"\nBMB staircase gate: {summary}")

    scale = abs(rows["cross"]["fd"])
    assert rows["blind"]["flips"] == 0 and rows["control"]["flips"] == 0
    assert rows["cross"]["flips"] >= exp["min_cross_flips"]
    # Blind: grounded cells carry no melt gradient and nothing crosses —
    # both sides are exact zeros (relative to the crossing scale).
    assert (
        abs(rows["blind"]["analytic"]) <= 1e-9 * scale and abs(rows["blind"]["fd"]) <= 1e-9 * scale
    )
    # Control: a fully-active floating cell — the gradient is real and right.
    assert abs(rows["control"]["share"] - 1.0) <= exp["control_band"], rows["control"]
    # The staircase: a real jump the gradient predicts none of.
    assert scale > 0.0, "no actual melt change at the crossing — vacuous"
    assert abs(rows["cross"]["share"]) <= exp["predicted_share_band"], (
        f"the gradient predicts {rows['cross']['share']:.3f} of the crossing's actual "
        "change — the total-blindness structure changed; re-derive the gate"
    )
    # Cross-law discriminator: the kink-class 'mismip' ramp is an order below
    # the jump-class ismip6 secant on the same probe.
    assert abs(rows["mismip_cross"]["fd"]) <= exp["mismip_vs_ismip6_max"] * scale, rows[
        "mismip_cross"
    ]


def _the_four_probes(
    active0: np.ndarray, d: np.ndarray, d_ctrl: np.ndarray, exp: dict, laws: types.SimpleNamespace
) -> "dict[str, dict[str, Any]]":
    """The blind, crossing, control and MISMIP probes' AD, FD and flips.

    Args:
        active0: The active set at h0.
        d: The coherent thinning direction.
        d_ctrl: The interior control's direction.
        exp: The gate's expectations.
        laws: The bundle's state and melt laws.

    Returns:
        ``rows``.
    """
    rows = {}
    for name, fn, direction, eps in (
        ("blind", laws.m_ismip6, d, exp["blind_eps"]),
        ("cross", laws.m_ismip6, d, exp["cross_eps"]),
        ("control", laws.m_ismip6, d_ctrl, exp["cross_eps"]),
        ("mismip_cross", laws.m_mismip, d, exp["cross_eps"]),
    ):
        g = np.asarray(jax.grad(fn)(jnp.asarray(laws.h0)))
        analytic = float(np.dot(g, direction))
        fd = (
            float(fn(jnp.asarray(laws.h0 + eps * direction)))
            - float(fn(jnp.asarray(laws.h0 - eps * direction)))
        ) / (2 * eps)
        flips = int((laws.active_set(laws.h0 + eps * direction) != active0).sum())
        share = analytic / fd if fd != 0.0 else float("nan")
        rows[name] = dict(eps=eps, flips=flips, analytic=analytic, fd=fd, share=share)
    return rows


def _assert_the_crossing_is_a_real_jump(
    active0: np.ndarray, exp: dict, laws: types.SimpleNamespace, near: np.ndarray
) -> None:
    """Assert the crossing cells switch on with a real melt jump.

    Args:
        active0: The active set at h0.
        exp: The gate's expectations.
        laws: The bundle's state and melt laws.
        near: The near-flotation band's cells.
    """
    from jaxmali.parameterizations.melt import ismip6_basal_melt

    h_crossed = laws.h0.copy()
    h_crossed[near] -= exp["cross_eps"]
    melt_after = np.asarray(ismip6_basal_melt(jnp.asarray(h_crossed), laws.bed, **laws.law_kw))
    flipped = np.flatnonzero(laws.active_set(h_crossed) & ~active0)
    assert flipped.size >= exp["min_cross_flips"], f"only {flipped.size} cells cross"
    assert np.abs(melt_after[flipped]).max() >= exp["min_jump_melt_m_yr"], (
        "the crossing melt is ~0 — the jump is vacuous on this fixture"
    )


def _the_interior_control(
    active0: np.ndarray, laws: types.SimpleNamespace, near: np.ndarray
) -> tuple:
    """The most melt-sensitive active cell the probe does not flip, and its direction.

    Args:
        active0: The active set at h0.
        laws: The bundle's state and melt laws.
        near: The near-flotation band's cells.

    Returns:
        ``(ctrl, d_ctrl)``.
    """
    g_full = np.asarray(jax.grad(laws.m_ismip6)(jnp.asarray(laws.h0)))
    assert np.isfinite(g_full).all(), f"{np.isnan(g_full).sum()} NaNs in dM/dH"

    # Interior control: the most melt-sensitive active cell that does not
    # flip under the probe (selected by |g|, so it is sensitive by
    # construction — a draft-insensitive deep cell would make the row vacuous).
    stays = active0.copy()
    stays[near] = False
    candidates = np.flatnonzero(stays & (np.abs(g_full) > 0))
    ctrl = int(candidates[np.argmax(np.abs(g_full[candidates]))])
    d_ctrl = np.zeros_like(laws.h0)
    d_ctrl[ctrl] = 1.0
    return ctrl, d_ctrl


def _the_band_probe_and_active_set(exp: dict, laws: types.SimpleNamespace) -> tuple:
    """The near-flotation band, its coherent thinning and the active set at h0.

    Args:
        exp: The gate's expectations.
        laws: The bundle's state and melt laws.

    Returns:
        ``(active0, d, near)``.
    """
    flot = laws.rho["rho_ice"] * laws.h0 + laws.rho["rho_ocean"] * np.minimum(
        laws.bed - laws.rho["sea_level"], 0.0
    )
    near = np.flatnonzero((flot > 0) & (flot < laws.rho["rho_ice"] * exp["cross_eps"]))
    d = np.zeros_like(laws.h0)
    d[near] = -1.0
    active0 = laws.active_set(laws.h0)
    return active0, d, near


def _the_melt_laws(bundle: str, suite_bundle: Callable[[str], str]) -> types.SimpleNamespace:
    """The bundle's state, the ISMIP6 and MISMIP melt integrals and the active set.

    Args:
        bundle: The bundle's name.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``active_set``, ``bed``, ``h0``, ``law_kw``, ``m_ismip6``, ``m_mismip``, ``rho``, by name.
    """
    from jaxmali.parameterizations.melt import (
        ismip6_basal_melt,
        ismip6_tf_at_draft,
        mismip_basal_melt,
    )

    mesh, h0, bed, rho, law_kw = load(suite_bundle, bundle)
    area = np.asarray(mesh.area_cell)

    def m_ismip6(h: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(jnp.asarray(area) * ismip6_basal_melt(h, bed, **law_kw))

    def m_mismip(h: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(jnp.asarray(area) * mismip_basal_melt(h, bed, **rho))

    def active_set(h: np.ndarray) -> np.ndarray:
        _, _, active = ismip6_tf_at_draft(
            jnp.asarray(h),
            bed,
            mesh=law_kw["mesh"],
            tf_3d=law_kw["tf_3d"],
            z_ocean=law_kw["z_ocean"],
            basin=law_kw["basin"],
            n_basins=law_kw["n_basins"],
            **rho,
        )
        return np.asarray(active)

    return types.SimpleNamespace(
        active_set=active_set,
        bed=bed,
        h0=h0,
        law_kw=law_kw,
        m_ismip6=m_ismip6,
        m_mismip=m_mismip,
        rho=rho,
    )


@pytest.mark.parametrize("bundle", _bundle_ids())
def test_smooth_melt_gating_recovers_the_crossing_derivative(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """Acceptance for the declared smooth melt-gating variant.

    The defect: on the coherent grounding-line crossing this row's characterization arm measures,
    the default ISMIP6 gradient predicts **none** of the melt switch-on. Localised to the active
    set, and not to the flotation half: on the five crossing cells ``connected_ocean_mask`` reads
    exactly ``[0 0 0 0 0]``, so ``active`` is identically zero and ``dM/dH`` exactly zero however
    smooth the flotation half is. A grounded cell crossing into flotation must also become
    ocean-connected.

    The fix, and its form was determined rather than chosen:

    * the acceptance contract rules out flotation-only smoothing outright, because the probe's own
      cells read connectivity 0;
    * the hard-limit requirement fixes the form: ``flood_fill``'s recursion with or -> max and and
      -> multiply, which is the flood fill at boolean input
      (``test_flood_fill_fraction_reduces_to_the_boolean_fill_and_differentiates``);
    * MALI's source fixes what grows: ``mpas_li_iceshelf_melt.F:340-389`` grows through floating
      ice, so the smooth fill grows through the flotation fraction, the same quantity, not a new
      one;
    * the no-knob convention fixes the width: connectivity inherits ``floating_fraction``'s
      ``config_dynamic_thickness`` rather than adding a second parameter, and the loop's trip count
      is measured by ``flood_fill_hops``, not picked;
    * the fidelity default keeps ``width=None`` bitwise boolean.

    The closing arm is a coherent finite step against the **realised** objective, because the form
    is blindness and AD-vs-FD is inadmissible for it: both arms evaluate the same forward, so they
    move together and cannot see a forward whose discretization destroyed the term. The realised
    objective is the hard model, the one a projection actually runs:

        share = (g_smooth · d) / [J_hard(h0 + eps d) - J_hard(h0 - eps d)] / 2 eps

    The default (boolean) gradient's share is **exactly 0**: total blindness, asserted.

    **The variant's share is the kernel's capacity, and the capacity is derived, not observed.** On
    these cells `flood_fill_fraction` returns exactly the cell's own flotation fraction (asserted
    below, `active/frac² == 1`), so `active = frac²` with `frac = rho(t)`, the ramp at the cell's
    position `t`. Then

        d(active)/d(thinning) = 2 rho rho' / w,

    while the realised step's secant over the probe window `2 eps = w` is exactly `1/w` per unit
    melt. So the share is `2 rho(t) rho'(t)`, melt-weighted over the crossing cells: a property of
    the kernel and not of this implementation, which is why the criterion is "the variant delivers
    the ramp's own slope", not "the share is 1". The C2 quintic's capacity at these cells is the
    banked **0.814939** (a logistic's is 0.217985, its peak 8/27); the share is asserted to equal
    the derived capacity within 5 %.

    The kernel's own derivative: the membership fraction applied twice (the negative control below)
    turns the variant's gradient wrong-signed. With it applied once, the smooth objective's AD/FD is
    1 to 1e-4 at eps = 1e-3 and 1e-2 m (asserted: inside the linear regime a departure is a
    derivative error), and the full-step ratio is held to the quintic's derived curvature, computed
    in-row.

    The external element is twofold: the default arm, whose gradient is exactly zero on these cells,
    a number the smooth implementation cannot produce and did not choose; and the derived kernel
    capacity, computed from the cells' ramp positions with no reference to the gradient code at all.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle's name.
    """
    exp = _EXPECTATIONS
    band = _the_crossing_band(bundle, exp, suite_bundle)

    arms = default_and_smooth_arms(band, exp)

    # ---- the closing arm: the coherent step against the realised objective ----
    # The realised objective is the hard model — the one a projection runs. This is
    # the only admissible instrument for blindness form, and it is what the
    # characterization arm measured for the default (share ~ 0).
    real = realised_shares_and_ramp_positions(arms, band, exp)
    cap = fill_and_derived_capacity(band, real)
    # The full-step AD/FD expectation is derived in-row, not banded: the quintic
    # saturates over the +-cross_eps step (t moves by +-eps/width = +-1, so every
    # crossing cell spans the whole support), and the centred slope against the
    # saturated secant is real curvature, not a defect. Per cell the secant of
    # active = rho^2 over +-1 in t is (rho(t+1)^2 - rho(t-1)^2)/2; the AD reads
    # 2 rho rho'. The sigmoid's shallow slope made this ratio ~1.015; asserting
    # that number against the quintic would be banding a different kernel.
    ratio_fullstep_pred = full_step_prediction(band, cap, exp, real)

    bank_and_print_the_acceptance(arms, band, bundle, cap, real)

    # Coverage first: the crossing band must exist and the default must be blind on it
    assert band.near.size >= exp["min_cross_flips"], f"only {band.near.size} crossing cells"
    assert np.abs(arms.g_hard[band.near]).max() == 0.0, (
        f"the DEFAULT arm's gradient is {np.abs(arms.g_hard[band.near]).max():.3e} on the "
        "crossing cells, not exactly zero — the defect this variant fixes is not "
        "present on this fixture, so the row proves nothing"
    )
    assert np.abs(arms.active_hard[band.near]).max() == 0.0, (
        "the default active set is nonzero on the crossing cells, so connectivity is "
        "not the binding gate here and the localisation this fix rests on is wrong"
    )

    # (1) the defect is fixed: the smooth arm has a real derivative there
    assert np.abs(arms.g_soft[band.near]).max() > 0.0, (
        "the smooth arm's gradient is STILL exactly zero on the crossing cells — "
        "smoothing flotation without connectivity is the failure mode"
    )
    # (2) the closing assert — the coherent step against the realised objective.
    #     A floor first, so the calibration arm cannot pass vacuously on two small
    #     numbers: the quintic's melt-weighted capacity at these cells' banked
    #     positions is 0.815 (asserted below), so anything below 0.10 means the
    #     variant is not delivering even the ramp's own slope.
    assert real.share_soft > 0.10, (
        f"the variant's coherent-step share of the REALISED jump is {real.share_soft:.6f}. "
        "The default reads 0 exactly, so a share this small — or of the wrong SIGN — "
        "is the variant failing to see the switch-on it exists for. The "
        "instance read -0.010926, from the membership fraction being applied twice"
    )
    # (3) the calibration: the share is the kernel's derived capacity, so the gap to
    #     1 is the logistic's shape and not a defect. The prediction is computed from
    #     the cells' geometry, not from the gradient.
    assert np.allclose(cap.active_over_frac_sq, 1.0, atol=1.0e-9), (
        f"active/frac^2 = {np.round(cap.active_over_frac_sq, 4).tolist()} — the fill no "
        "longer returns the cell's own fraction on the crossing band, so "
        "`active = frac^2` is the wrong model of the kernel and the derived capacity "
        "below is invalid"
    )
    assert cap.capacity == pytest.approx(0.814939, abs=2.0e-2), (
        f"derived kernel capacity {cap.capacity:.6f} vs the 0.814939 BANKED BEFORE the "
        "kernel migration (derived at 0 solves from the sigmoid-era artifact's "
        "positions). A drift here means the cells moved or the kernel is not the "
        "declared quintic — not a tolerance question"
    )
    assert abs(real.share_soft / cap.capacity - 1.0) <= 5.0e-2, (
        f"share {real.share_soft:.6f} vs derived kernel capacity {cap.capacity:.6f} "
        f"(ratio {real.share_soft / cap.capacity:.4f}). These must agree: the capacity is "
        "2*rho*rho' from the cells' ramp positions alone, and a disagreement "
        "means the variant's gradient is not the ramp's own slope"
    )
    # (4) and the AD is self-consistent over the full physical step, not just the linear
    #     regime: a double-applied fraction reads -6.90 at 5 m.
    for eps in (1.0e-3, 1.0e-2):
        assert abs(arms.ratios[eps] - 1.0) < 1.0e-4, (
            f"smooth-kernel AD/FD = {arms.ratios[eps]:.8f} at eps={eps} m, which is inside "
            "the linear regime — this is a DERIVATIVE error, not curvature"
        )
    assert abs(arms.ratios[exp["cross_eps"]] / ratio_fullstep_pred - 1.0) <= 1.5e-1, (
        f"AD/FD at the full {exp['cross_eps']} m step is {arms.ratios[exp['cross_eps']]:.6f} "
        f"against the DERIVED expectation {ratio_fullstep_pred:.6f} (the quintic's "
        "centred slope over its own saturated secant at these cells' positions — "
        "real curvature, computed in-row, never banded). The sigmoid-era 1.015 is "
        "retired with the kernel; a large departure from the DERIVED value means "
        "the ramp's width or form moved, or a nonlocal term competes again"
    )


def _the_crossing_band(
    bundle: str, exp: dict, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The bundle's state, the gating width and the crossing band's thinning.

    Args:
        bundle: The bundle's name.
        exp: The gate's expectations.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``area``, ``bed``, ``d``, ``h0``, ``law_kw``, ``near``, ``rho``, ``width``, by name.
    """
    mesh, h0, bed, rho, law_kw = load(suite_bundle, bundle)
    area = np.asarray(mesh.area_cell)
    width = 10.0  # config_dynamic_thickness on every staged deck; not a free knob

    flot = rho["rho_ice"] * h0 + rho["rho_ocean"] * np.minimum(bed - rho["sea_level"], 0.0)
    near = np.flatnonzero((flot > 0) & (flot < rho["rho_ice"] * exp["cross_eps"]))
    d = np.zeros_like(h0)
    d[near] = -1.0
    return types.SimpleNamespace(
        area=area, bed=bed, d=d, h0=h0, law_kw=law_kw, near=near, rho=rho, width=width
    )


def test_smooth_melt_negative_control_a_twice_applied_fraction_flips_the_sign(
    suite_bundle: Callable[[str], str],
) -> None:
    """The nc for the closing arm, and it is the defect itself reconstructed.

    The defect: ``ismip6_tf_at_draft`` applying the membership fraction twice, once as
    ``tf_draft = tf_draft * a``, and again through ``mean = Sum(area*a*tf_draft) / Sum(area*a)``,
    which is ``Sum(area*a^2*TF) / Sum(area*a)`` and is not a weighted mean of anything. MALI's is
    ``Sum_active(area*TFdraft) / Sum_active(area)`` (``mpas_li_iceshelf_melt.F:1327-1329,1345``), so
    the fraction belongs in the weight, not in the quantity averaged. Both extra factors are
    idempotent on booleans, which is why every gate on the default path passes over it.

    Why the consequence is large and not small: the basin mean is nonlocal. Five partially-active
    cells therefore move melt across the entire basin, with the opposite sign to their own
    switch-on, and the basin dwarfs five cells. So this is not a scaling error: the variant's
    gradient points the wrong way.

    The reconstruction redoes stage 3 by hand from ``ismip6_tf_at_draft``'s returns rather than
    reverting the source, and the injection is asserted to have landed (an nc that did not apply
    looks exactly like an nc that did not fire).

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    exp = _EXPECTATIONS
    bundle = _bundle_ids()[0]
    case = _the_control_case(bundle, exp, suite_bundle)
    j_defective, j_fixed = defective_and_fixed_objectives(case)

    d = _the_coherent_thinning(case)

    # The injection landed: the two basin means actually differ under the variant.
    inj = injected_basin_means(case, j_defective)

    share_bad, share_good = twice_and_once_shares(case, d, j_defective, j_fixed)

    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"bmb_smooth_nc_twice_applied_{bundle}.npz"),
        share_bad=share_bad,
        share_good=share_good,
        mean_drift=inj.drift,
        mean_ok=inj.mean_ok,
        mean_bad=inj.mean_bad,
    )
    print(
        f"\nBMB smooth NC [{bundle}]: basin-mean drift {inj.drift:.4f} K; coherent-step "
        f"share {share_bad:+.6f} (fraction applied TWICE) vs {share_good:+.6f} (once)"
    )

    assert share_bad < 0.0, (
        f"the doubly-applied fraction gives share {share_bad:+.6f}, not negative — the "
        "sign inversion this control records is not reproduced, so the closing arm's "
        "floor is not demonstrably load-bearing"
    )
    assert share_good > 0.10 and share_good / abs(share_bad) > 5.0, (
        f"share {share_good:+.6f} (once) vs {share_bad:+.6f} (twice): the correct form "
        "must be both positively signed and an order larger, or the NC is not a "
        "discriminator"
    )


def _the_coherent_thinning(case: types.SimpleNamespace) -> np.ndarray:
    """The coherent thinning of the near-flotation band.

    Args:
        case: The bundle's state, width and step.

    Returns:
        ``d``.
    """
    flot = case.rho["rho_ice"] * case.h0 + case.rho["rho_ocean"] * np.minimum(
        case.bed - case.rho["sea_level"], 0.0
    )
    near = np.flatnonzero((flot > 0) & (flot < case.rho["rho_ice"] * case.eps_c))
    d = np.zeros_like(case.h0)
    d[near] = -1.0
    return d


def _the_control_case(
    bundle: str, exp: dict, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The first bundle's state, the gating width, the step and the basins.

    Args:
        bundle: The bundle's name.
        exp: The gate's expectations.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``area``, ``basin``, ``bed``, ``eps_c``, ``h0``, ``law_kw``, ``n_basins``, ``rho``,
        ``width``, by name.
    """
    mesh, h0, bed, rho, law_kw = load(suite_bundle, bundle)
    area = np.asarray(mesh.area_cell)
    width, eps_c = 10.0, exp["cross_eps"]
    basin = np.asarray(law_kw["basin"])
    n_basins = law_kw["n_basins"]
    return types.SimpleNamespace(
        area=area,
        basin=basin,
        bed=bed,
        eps_c=eps_c,
        h0=h0,
        law_kw=law_kw,
        n_basins=n_basins,
        rho=rho,
        width=width,
    )


@pytest.mark.parametrize("bundle", _bundle_ids())
def test_the_hop_bound_covers_this_gates_states_and_the_fill_is_converged(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The bound's premise, asserted on the ISMIP6 consumer.

    `flood_fill_hop_bound` is a state-independent bound, and its docstring leaves the gates'
    visited-state assertion to measure the smooth grow set. There are two consumers in `src/`, the
    mismip provider (`mismip_bmb_provider`) and the ismip6 weight (`_ismip6_tf_draft_and_weight`);
    `tests/petsc/test_fo_bmb_variant.py` makes the check for the MISMIP law, and this row makes it
    for the ismip6 law, whose crossing cells the acceptance row rests on.

    And the set matters. A check on the boolean grow set `(h > 0) & (lower > bed)` measures a set
    the differentiable fill does not propagate through. The smooth fill grows through the flotation
    fraction, whose support (`frac > 0`) also takes the grounded cells within half a width of
    flotation, so a gate asserting the boolean count against the bound could pass while the fill
    needed more.

    Three arms:

    1. Validity: the bound covers the smooth grow set at every state this gate visits (h0 and both
       coherent-step arms), with the margin reported.
    2. Convergence: the melt field and its gradient at the shipped bound are bitwise those at 3x the
       bound. Not a tolerance: the recursion is exactly idempotent at its fixed point, so anything
       but 0.0 means the shipped bound truncates.
    3. The undershoot control: at half the required count the gradient must move, or arm 2 proves
       nothing about the bound (a fill that converged in 3 hops would pass arm 2 at any bound).

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle's name.
    """
    exp = _EXPECTATIONS
    case = _the_hop_case(bundle, exp, suite_bundle)

    d = _the_coherent_thinning(case)

    # ---- arm 1: validity on the smooth grow set, at every visited state ------
    needed, worst = _the_hops_each_visited_state_needs(case, d)

    # ---- arms 2 and 3: convergence, and the undershoot that proves arm 2 -----
    d_grad, d_melt, nc = _the_bitwise_and_undershoot_deltas(case, worst)

    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"bmb_hop_bound_{bundle}.npz"),
        bound=case.bound,
        needed=np.array([needed[k] for k in sorted(needed)]),
        needed_keys=np.array(sorted(needed)),
        n_cells=int(case.mesh.n_cells),
        d_melt=d_melt,
        d_grad=d_grad,
        undershoot_hops=max(1, worst // 2),
        undershoot_grad_delta=nc,
    )
    print(
        f"\nBMB hop bound [{bundle}]: {int(case.mesh.n_cells)} cells, bound {case.bound}; SMOOTH "
        f"grow set needs {needed} (worst {worst}, margin {case.bound / max(worst, 1):.2f}x); "
        f"bitwise vs 3x bound melt {d_melt:.3e} grad {d_grad:.3e}; undershoot at "
        f"{max(1, worst // 2)} hops moves the gradient by {nc:.3e}"
    )

    assert case.bound >= worst, (
        f"[{bundle}] the fill needs {worst} hops on the SMOOTH grow set at a state this "
        f"gate visits ({needed}) and the mesh-derived bound is {case.bound}. Connectivity is "
        "being TRUNCATED, so every derivative this module measures is wrong for a "
        "reason nothing else would attribute"
    )
    assert d_melt == 0.0 and d_grad == 0.0, (
        f"[{bundle}] tripling the bound moves the melt by {d_melt:.3e} and its gradient "
        f"by {d_grad:.3e}. The recursion is exactly idempotent at its fixed point, so "
        "anything but 0.0 means the SHIPPED bound has not reached it"
    )
    assert nc > 0.0, (
        f"[{bundle}] halving the trip count to {max(1, worst // 2)} left the gradient "
        "BITWISE unchanged, so the fill converges long before the bound and arm 2 "
        "cannot distinguish a sufficient bound from any bound at all"
    )


def _the_bitwise_and_undershoot_deltas(case: types.SimpleNamespace, worst: int) -> tuple:
    """The melt and gradient changes at three times the bound and at half the need.

    Args:
        case: The bundle's state, width and step.
        worst: The most hops any visited state needs.

    Returns:
        ``(d_grad, d_melt, nc)``.
    """
    import jaxmali.mesh.operators as ops
    from jaxmali.parameterizations.melt import ismip6_basal_melt

    def melt_and_grad(hops: int) -> tuple:
        orig = ops.flood_fill_hop_bound
        ops.flood_fill_hop_bound = cast("Any", lambda _m: hops)
        try:
            kw = dict(case.law_kw)
            kw["smooth_flotation_width"] = case.width
            m = np.asarray(ismip6_basal_melt(jnp.asarray(case.h0), case.bed, **kw))
            g = np.asarray(
                jax.grad(
                    lambda h: jnp.sum(jnp.asarray(case.area) * ismip6_basal_melt(h, case.bed, **kw))
                )(jnp.asarray(case.h0))
            )
            return m, g
        finally:
            ops.flood_fill_hop_bound = orig

    m_ship, g_ship = melt_and_grad(case.bound)
    m_over, g_over = melt_and_grad(3 * case.bound)
    m_under, g_under = melt_and_grad(max(1, worst // 2))
    d_melt = float(np.abs(m_ship - m_over).max())
    d_grad = float(np.abs(g_ship - g_over).max())
    nc = float(np.abs(g_ship - g_under).max())
    return d_grad, d_melt, nc


def _the_hops_each_visited_state_needs(case: types.SimpleNamespace, d: np.ndarray) -> tuple:
    """The hops the smooth grow set needs at h0 and both step arms.

    Args:
        case: The bundle's state, width and step.
        d: The coherent thinning direction.

    Returns:
        ``(needed, worst)``.
    """
    from jaxmali.mesh.operators import flood_fill_hops
    from jaxmali.parameterizations.extent import floating_fraction

    needed = {}
    for tag, hh in (
        ("h0", case.h0),
        ("h0+eps*d", case.h0 + case.eps_c * d),
        ("h0-eps*d", case.h0 - case.eps_c * d),
    ):
        frac = np.asarray(
            floating_fraction(jnp.asarray(hh), case.bed, width=case.width, **case.rho)
        )
        seed = (hh <= 0.0) & (case.bed < case.rho["sea_level"])
        needed[tag] = int(flood_fill_hops(case.mesh, seed, jnp.asarray(frac > 0.0)))
    worst = max(needed.values())
    return needed, worst


def _the_hop_case(
    bundle: str, exp: dict, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The bundle's state, the gating width, the step and the mesh's hop bound.

    Args:
        bundle: The bundle's name.
        exp: The gate's expectations.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``area``, ``bed``, ``bound``, ``eps_c``, ``h0``, ``law_kw``, ``mesh``, ``rho``, ``width``,
        by name.
    """
    from jaxmali.mesh.operators import flood_fill_hop_bound

    mesh, h0, bed, rho, law_kw = load(suite_bundle, bundle)
    area = np.asarray(mesh.area_cell)
    width, eps_c = 10.0, exp["cross_eps"]
    bound = flood_fill_hop_bound(mesh)
    return types.SimpleNamespace(
        area=area,
        bed=bed,
        bound=bound,
        eps_c=eps_c,
        h0=h0,
        law_kw=law_kw,
        mesh=mesh,
        rho=rho,
        width=width,
    )
