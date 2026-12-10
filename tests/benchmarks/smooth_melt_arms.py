"""The smooth melt-gating variant's arms on the crossing band, and its negative control's defect.

The acceptance row's arms: the default and smooth gradients of the area-integrated ISMIP6 melt,
each arm's share of the realised jump under a coherent thinning, the smooth fill's active set on
the band and the quintic kernel's derived capacity and full-step curvature. The negative control's:
the melt integral with the membership fraction applied twice, the basin means it moves, and the
shares of the twice- and once-applied forms. `test_bmb_staircase.py`'s rows drive them.
"""

import os
import types
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np


def bank_and_print_the_acceptance(
    arms: types.SimpleNamespace,
    band: types.SimpleNamespace,
    bundle: str,
    cap: types.SimpleNamespace,
    real: types.SimpleNamespace,
) -> None:
    """Bank and print the acceptance row's arms, shares and capacity.

    Args:
        arms: The default and smooth arms.
        band: The bundle's state and the crossing band.
        bundle: The bundle's name.
        cap: The fill and the derived capacity.
        real: The realised shares and the ramp positions.
    """
    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"bmb_smooth_acceptance_{bundle}.npz"),
        g_hard=arms.g_hard,
        g_soft=arms.g_soft,
        near=band.near,
        direction=band.d,
        width=band.width,
        analytic_soft=arms.a_soft,
        eps=np.array(sorted(arms.ratios)),
        ratio=np.array([arms.ratios[e] for e in sorted(arms.ratios)]),
        active_hard_on_near=arms.active_hard[band.near],
        fd_realised=real.fd_realised,
        share_soft=real.share_soft,
        share_hard=real.share_hard,
        capacity=cap.capacity,
        sigma=real.sigma,
        active_over_frac_sq=cap.active_over_frac_sq,
        melt_after=cap.melt_after,
    )
    print(
        f"\nBMB smooth acceptance [{bundle}], width {band.width} m, {band.near.size} crossing "
        f"cells: "
        f"COHERENT-STEP share vs the REALISED objective {real.share_hard:.6f} (default) -> "
        f"{real.share_soft:.6f} (variant), derived kernel capacity {cap.capacity:.6f}, "
        f"kernel max 8/27 = {8 / 27:.6f}; |g| on band {np.abs(arms.g_hard[band.near]).max():.4e} "
        f"-> "
        f"{np.abs(arms.g_soft[band.near]).max():.4e}; own AD/FD "
        + ", ".join(f"eps={e:g}:{arms.ratios[e]:.6f}" for e in sorted(arms.ratios))
    )


def full_step_prediction(
    band: types.SimpleNamespace, cap: types.SimpleNamespace, exp: dict, real: types.SimpleNamespace
) -> object:
    """The quintic's centred slope over its saturated secant, melt-weighted.

    Args:
        band: The bundle's state and the crossing band.
        cap: The fill and the derived capacity.
        exp: The gate's expectations.
        real: The realised shares and the ramp positions.

    Returns:
        ``ratio_fullstep_pred``.
    """
    de = exp["cross_eps"] / band.width
    t_hi = np.clip(real.t_pos + de, 0.0, 1.0)
    t_lo = np.clip(real.t_pos - de, 0.0, 1.0)
    rho_hi = t_hi**3 * (10.0 + t_hi * (-15.0 + 6.0 * t_hi))
    rho_lo = t_lo**3 * (10.0 + t_lo * (-15.0 + 6.0 * t_lo))
    secant = (rho_hi**2 - rho_lo**2) / (2.0 * de)
    ratio_fullstep_pred = float(
        np.sum(cap.wgt * 2.0 * real.rho_k * real.rhop_k) / np.sum(cap.wgt * secant)
    )
    return ratio_fullstep_pred


def fill_and_derived_capacity(
    band: types.SimpleNamespace, real: types.SimpleNamespace
) -> types.SimpleNamespace:
    """The smooth fill's active set on the band, and the kernel's derived capacity.

    Args:
        band: The bundle's state and the crossing band.
        real: The realised shares and the ramp positions.

    Returns:
        ``active_over_frac_sq``, ``capacity``, ``melt_after``, ``wgt``, by name.
    """
    from jaxmali.parameterizations.melt import ismip6_basal_melt, ismip6_tf_at_draft

    _, _, active_soft = ismip6_tf_at_draft(
        jnp.asarray(band.h0),
        band.bed,
        mesh=band.law_kw["mesh"],
        tf_3d=band.law_kw["tf_3d"],
        z_ocean=band.law_kw["z_ocean"],
        basin=band.law_kw["basin"],
        n_basins=band.law_kw["n_basins"],
        smooth_flotation_width=band.width,
        **band.rho,
    )
    # active = frac * conn; conn == frac on this band, so active / frac^2 == 1
    active_over_frac_sq = np.asarray(active_soft)[band.near] / real.sigma**2
    h_crossed = band.h0.copy()
    h_crossed[band.near] -= real.eps_c
    melt_after = np.asarray(ismip6_basal_melt(jnp.asarray(h_crossed), band.bed, **band.law_kw))[
        band.near
    ]
    wgt = band.area[band.near] * melt_after
    capacity = float(np.sum(wgt * 2.0 * real.rho_k * real.rhop_k) / np.sum(wgt))
    return types.SimpleNamespace(
        active_over_frac_sq=active_over_frac_sq, capacity=capacity, melt_after=melt_after, wgt=wgt
    )


def realised_shares_and_ramp_positions(
    arms: types.SimpleNamespace, band: types.SimpleNamespace, exp: dict
) -> types.SimpleNamespace:
    """Each arm's share of the realised jump, and the crossing cells' ramp positions.

    Args:
        arms: The default and smooth arms.
        band: The bundle's state and the crossing band.
        exp: The gate's expectations.

    Returns:
        ``eps_c``, ``fd_realised``, ``rho_k``, ``rhop_k``, ``share_hard``, ``share_soft``,
        ``sigma``, ``t_pos``, by name.
    """
    eps_c = exp["cross_eps"]
    fd_realised = (
        float(arms.objective(jnp.asarray(band.h0 + eps_c * band.d), None))
        - float(arms.objective(jnp.asarray(band.h0 - eps_c * band.d), None))
    ) / (2 * eps_c)
    share_soft = arms.a_soft / fd_realised
    share_hard = float(np.dot(arms.g_hard, band.d)) / fd_realised

    # ---- the derived kernel capacity — the external element -------------------
    # Computed from the cells' ramp positions alone, with no reference to the gradient code:
    # active = frac * conn, conn == frac here (asserted), so d(active)/d(thinning) = 2 rho rho' / w
    # against a realised secant of 1/w. The melt-weighted mean of that is the share the variant can
    # deliver.
    #
    # The kernel is the C2 quintic, and the value this reads was banked before the kernel changed,
    # derived at 0 solves from this row's own sigmoid-era artifact (`bmb_smooth_acceptance_*.npz`):
    # positions t from the banked sigma via t = clip(logit(sigma) + 1/2, 0, 1), kernel
    # 2*rho(t)*rho'(t), melt-weighted -> **0.814939** against the sigmoid's 0.217985: the 3.7x the
    # quintic's centred slope buys at these cells' positions. The formula was validated by
    # reproducing the banked sigmoid capacity exactly from the same arrays. Asserted below against
    # the banked prediction.
    h_flot = (band.rho["rho_ocean"] / band.rho["rho_ice"]) * (band.rho["sea_level"] - band.bed)
    t_pos = np.clip((h_flot - band.h0)[band.near] / band.width + 0.5, 0.0, 1.0)
    rho_k = t_pos**3 * (10.0 + t_pos * (-15.0 + 6.0 * t_pos))
    rhop_k = 30.0 * t_pos**2 * (1.0 - t_pos) ** 2
    sigma = rho_k  # the fraction at each crossing cell, kernel-agnostic name below
    return types.SimpleNamespace(
        eps_c=eps_c,
        fd_realised=fd_realised,
        rho_k=rho_k,
        rhop_k=rhop_k,
        share_hard=share_hard,
        share_soft=share_soft,
        sigma=sigma,
        t_pos=t_pos,
    )


def default_and_smooth_arms(band: types.SimpleNamespace, exp: dict) -> types.SimpleNamespace:
    """The melt objective, both arms' gradients, the default active set and the AD/FD ratios.

    Args:
        band: The bundle's state and the crossing band.
        exp: The gate's expectations.

    Returns:
        ``a_soft``, ``active_hard``, ``g_hard``, ``g_soft``, ``objective``, ``ratios``, by name.
    """
    from jaxmali.parameterizations.melt import ismip6_basal_melt, ismip6_tf_at_draft

    def objective(h: jnp.ndarray, w: float | None) -> jnp.ndarray:
        kw = dict(band.law_kw)
        if w is not None:
            kw["smooth_flotation_width"] = w
        return jnp.sum(jnp.asarray(band.area) * ismip6_basal_melt(h, band.bed, **kw))

    g_hard = np.asarray(jax.grad(lambda h: objective(h, None))(jnp.asarray(band.h0)))
    g_soft = np.asarray(jax.grad(lambda h: objective(h, band.width))(jnp.asarray(band.h0)))
    a_soft = float(np.dot(g_soft, band.d))

    # connectivity on the crossing cells in the default arm — the localisation
    _, _, active_hard = ismip6_tf_at_draft(
        jnp.asarray(band.h0),
        band.bed,
        mesh=band.law_kw["mesh"],
        tf_3d=band.law_kw["tf_3d"],
        z_ocean=band.law_kw["z_ocean"],
        basin=band.law_kw["basin"],
        n_basins=band.law_kw["n_basins"],
        **band.rho,
    )
    active_hard = np.asarray(active_hard)

    ratios = {}
    for eps in (1.0e-3, 1.0e-2, 1.0, exp["cross_eps"]):
        fd = (
            float(objective(jnp.asarray(band.h0 + eps * band.d), band.width))
            - float(objective(jnp.asarray(band.h0 - eps * band.d), band.width))
        ) / (2 * eps)
        ratios[eps] = a_soft / fd if fd != 0.0 else float("nan")
    return types.SimpleNamespace(
        a_soft=a_soft,
        active_hard=active_hard,
        g_hard=g_hard,
        g_soft=g_soft,
        objective=objective,
        ratios=ratios,
    )


def twice_and_once_shares(
    case: types.SimpleNamespace, d: np.ndarray, j_defective: Callable, j_fixed: Callable
) -> tuple:
    """The twice- and once-applied fractions' shares of the realised jump.

    Args:
        case: The bundle's state, width and step.
        d: The coherent thinning direction.
        j_defective: The melt integral with the fraction applied twice.
        j_fixed: The melt integral with the fraction applied once.

    Returns:
        ``(share_bad, share_good)``.
    """
    a_bad = float(
        np.dot(np.asarray(jax.grad(lambda h: j_defective(h)[0])(jnp.asarray(case.h0))), d)
    )
    a_good = float(
        np.dot(np.asarray(jax.grad(lambda h: j_fixed(h, case.width))(jnp.asarray(case.h0))), d)
    )
    fd_realised = (
        float(j_fixed(jnp.asarray(case.h0 + case.eps_c * d), None))
        - float(j_fixed(jnp.asarray(case.h0 - case.eps_c * d), None))
    ) / (2 * case.eps_c)
    share_bad, share_good = a_bad / fd_realised, a_good / fd_realised
    return share_bad, share_good


def injected_basin_means(
    case: types.SimpleNamespace, j_defective: Callable
) -> types.SimpleNamespace:
    """Assert the doubly weighted basin mean departs from the correct one.

    Args:
        case: The bundle's state, width and step.
        j_defective: The melt integral with the fraction applied twice.

    Returns:
        ``drift``, ``mean_bad``, ``mean_ok``, by name.
    """
    _v, mean_ok, mean_bad = j_defective(case.h0)
    mean_ok, mean_bad = np.asarray(mean_ok), np.asarray(mean_bad)
    live = np.abs(mean_ok) > 0
    drift = float(np.abs(mean_bad[live] - mean_ok[live]).max())
    assert drift > 1.0e-6, (
        f"the injection did not land — the doubly-weighted basin mean differs from "
        f"the correct one by only {drift:.3e} K, so this control proves nothing"
    )
    return types.SimpleNamespace(drift=drift, mean_bad=mean_bad, mean_ok=mean_ok)


def defective_and_fixed_objectives(case: types.SimpleNamespace) -> tuple:
    """The melt integral with the fraction applied twice, and with it applied once.

    Args:
        case: The bundle's state, width and step.

    Returns:
        ``(j_defective, j_fixed)``.
    """
    from jaxmali.core.constants import SECONDS_PER_YEAR
    from jaxmali.parameterizations.melt import (
        CP_SEAWATER,
        LATENT_HEAT_ICE,
        ismip6_basal_melt,
        ismip6_tf_at_draft,
    )

    cste = (case.rho["rho_ocean"] * CP_SEAWATER / (case.rho["rho_ice"] * LATENT_HEAT_ICE)) ** 2

    def j_defective(h: jnp.ndarray) -> tuple:
        """The defective form: the fraction applied to TF as well as to the melt.

        Args:
            h: The thickness.

        Returns:
            ``(melt integral, correct basin means, doubly weighted basin means)``.
        """
        tf_raw, mean_ok, a = ismip6_tf_at_draft(
            jnp.asarray(h),
            case.bed,
            mesh=case.law_kw["mesh"],
            tf_3d=case.law_kw["tf_3d"],
            z_ocean=case.law_kw["z_ocean"],
            basin=case.law_kw["basin"],
            n_basins=case.n_basins,
            smooth_flotation_width=case.width,
            **case.rho,
        )
        tf_twice = tf_raw * a  # <-- the first extra factor
        w = jnp.asarray(case.area) * a
        sum_a = jax.ops.segment_sum(w, jnp.asarray(case.basin), num_segments=case.n_basins)
        mean_bad = jnp.where(  # <-- the second: a^2 in the numerator, a in the denominator
            sum_a > 0.0,
            jax.ops.segment_sum(w * tf_twice, jnp.asarray(case.basin), num_segments=case.n_basins)
            / jnp.maximum(sum_a, 1e-30),
            0.0,
        )
        melt = (
            -case.law_kw["gamma0"]
            * cste
            * (tf_twice + case.law_kw["delta_t"])
            * jnp.abs(mean_bad[jnp.asarray(case.basin)] + case.law_kw["delta_t"])
        )
        melt = melt + jnp.asarray(case.law_kw["offset"]) * SECONDS_PER_YEAR / case.rho["rho_ice"]
        return jnp.sum(jnp.asarray(case.area) * melt * a), mean_ok, mean_bad

    def j_fixed(h: jnp.ndarray, w: float | None) -> jnp.ndarray:
        kw = dict(case.law_kw)
        if w is not None:
            kw["smooth_flotation_width"] = w
        return jnp.sum(jnp.asarray(case.area) * ismip6_basal_melt(h, case.bed, **kw))

    return j_defective, j_fixed
