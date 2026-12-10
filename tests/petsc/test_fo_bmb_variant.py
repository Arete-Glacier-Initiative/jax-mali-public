"""The smooth BMB gating variant on the FO transient path, and whether it is safe to turn on.

Why this module exists. The proportional-connectivity melt variant can be landed inert and
gradient-accepted host-side, but it is safe to turn on only once it is exercised on the FO transient
path (`test_fo_transient.py`, `test_fo_composition.py`). `mismip_bmb_provider` is the provider the
FO transient and composition rows run (the ISMIP6 input fields exist on one staged bundle, 2 km,
11562 cells); it takes `smooth_flotation_width` as `ismip6_basal_melt` does, and this module is its
firing row.

The fixture, physically: the 8 km sibling is refuted for this row. The obvious choice is
`mismipplus_8000m_bmbmismip10y_gl`, which `test_fo_composition.py` already runs at 1105 cells. It
cannot work: the 'mismip' law is `-OMEGA * tanh(h_cavity/H0) * max(Z0 - z_draft, 0)` with
`Z0 = -100 m` (`mpas_li_iceshelf_melt.F:302`), and that bundle's 867 floating cells all sit at
`z_draft = -89.30 m` — a uniform 100 m slab that never reaches the cutoff — so the melt law is
identically zero on its initial state, both arms, measured. The 2 km sibling spans `z_draft` from
-636.47 to -47.41 m and is live on 3162 cells. The cheap fixture would produce a passing row that
measured nothing at all.

Cost, as measured: FOBackend constructs in 0.22 s and one cold forward solve is 51.63 s at 4.53 GB
RSS on this mesh (254k dofs, replicated assembly). That is why the step count is small and the arms
are ordered cheapest-first: arms 1 and 2 cost zero solves and would catch an inert implementation
before any solve is spent.
"""

import os
import time
import types
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.core.config import Config
    from jaxmali.model import Trajectory

pytestmark = [pytest.mark.petsc, pytest.mark.gradient]
pytest.importorskip("petsc4py")

_BUNDLE = "mismipplus_2000m_bmbmismip10y_gl"
_DT, _N_STEPS = 0.25, 2
# Measured host-side on this fixture's initial state (arm 2 recomputes them):
_EXPECT = dict(
    # No floor on the cells newly live from zero: under the compact kernel that count is exactly 0
    # on this fixture, for two physics reasons asserted in arm 2. The MISMIP law's GL switch-on is
    # second order (`lower` sits on the bed branch and h_cavity = 0, so value and slope both vanish
    # at a grounded band cell), and the shelf is singly connected (no membership for the
    # connectivity ramp to smooth). A ramp with a tail reads a nonzero count here, and it is a tail
    # artifact: a flood fill leaking through grounded ice at e^{-excess/w} tail fractions, and
    # floating connected cells at a fraction of 0.98 rather than 1, which give every shelf cell a
    # spurious nonlocal derivative through the connectivity path product. The first-order mechanism
    # this variant exists for lives in the ISMIP6 law: `test_bmb_staircase.py`'s acceptance row,
    # share 0.810843.
    min_traj_rel=1.0e-8,  # the variant must move the trajectory; measured 3.8e-5 on melt
    fd_rel=5.0e-2,  # FD-vs-adjoint through the FO transient across the variant's path
    h_eps=1.0e-3,  # relative step; the objective is the volume change (see below)
)


@pytest.fixture(scope="module")
def rig(suite_bundle: Callable[[str], str]) -> Iterator[dict]:
    """The 2 km case's mesh, configuration and initial fields, and an FO backend in MALI's modes.

    Args:
        suite_bundle: Finds a staged reference bundle by name.

    Yields:
        The mesh, configuration, backend and solver, and the initial thickness, bed, friction and
        layer fractions.
    """
    import netCDF4 as nc

    from jaxmali.core.config import config_from_template
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.reference import REGISTRY
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    root = suite_bundle(_BUNDLE)
    run = os.path.join(root, *REGISTRY[_BUNDLE].run_subdir.split("/"))
    grid = os.path.join(run, "landice_grid.nc")
    if not os.path.exists(grid):
        pytest.skip(f"{_BUNDLE} not staged: no landice_grid.nc at {run}")
    mesh = load_mpas_mesh(grid)
    cfg = config_from_template(run)
    with nc.Dataset(grid) as ds:
        h0 = np.asarray(ds["thickness"][0], dtype=np.float64)
        bed = np.asarray(ds["bedTopography"][0], dtype=np.float64)
        mu0 = np.asarray(ds["muFriction"][0], dtype=np.float64)
        fractions = np.asarray(ds["layerThicknessFractions"][:], dtype=np.float64)
    be = FOBackend(run)
    be.static = _pin_mali_modes(be.static)  # MALI's config, explicit
    yield dict(
        mesh=mesh, cfg=cfg, be=be, slv=FOSolver(be), h0=h0, bed=bed, mu0=mu0, fractions=fractions
    )
    be.close()


def _rho(cfg: "Config") -> dict[str, float]:
    return dict(rho_ice=cfg.rho_ice, rho_ocean=cfg.rho_ocean, sea_level=cfg.sea_level)


def _artifact(name: str, **arrays: np.ndarray) -> None:
    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


def _liveness(rig: dict) -> dict:
    """Arm 2's derivative census at the rig's initial state, one definition that both rows call.

    Read from the artifact the row above banks, the transient-path row would be order-dependent: a
    run with `--ff` on a shared `.pytest_cache` reorders a row in ``lastfailed`` before its writer,
    where it fails on the missing file and re-records itself. Two small `grad`s cost seconds; a read
    of a sibling's side effect costs a tier.

    Args:
        rig: The module's fixture: the 2 km case's mesh, configuration, backend and initial fields.

    Returns:
        The two gradients of total melt, the cells whose derivative is newly live, changed or in the
        band, and the two totals.
    """
    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations import extent as _ex
    from jaxmali.parameterizations.melt import mismip_basal_melt, mismip_bmb_provider

    mesh, cfg, h0, bed = rig["mesh"], rig["cfg"], rig["h0"], rig["bed"]
    rho = _rho(cfg)
    h = jnp.asarray(h0)
    width = cfg.dynamic_thickness

    def total_melt(hh: jax.Array, w: float | None) -> jax.Array:
        s = ModelState(H=hh, u_edge=jnp.zeros(mesh.n_edges))
        return jnp.sum(
            mismip_bmb_provider(mesh, bed, **cast("dict[str, Any]", rho), smooth_flotation_width=w)(
                0.0, s
            )
            * mesh.area_cell
        )

    m_hard, m_soft = float(total_melt(h, None)), float(total_melt(h, width))
    g_hard = np.asarray(jax.grad(lambda x: total_melt(x, None))(h))
    g_soft = np.asarray(jax.grad(lambda x: total_melt(x, width))(h))
    frac_here = np.asarray(_ex.floating_fraction(h, bed, width=width, **rho))
    melt_here = np.asarray(mismip_basal_melt(h, bed, **rho))
    band_live = (frac_here > 0.0) & (frac_here < 1.0) & (melt_here != 0.0)
    return dict(
        g_hard=g_hard,
        g_soft=g_soft,
        newly_live=np.flatnonzero((g_hard == 0.0) & (g_soft != 0.0)),
        changed_live=np.flatnonzero(g_soft != g_hard),
        band_live=np.flatnonzero(band_live),
        melt_hard=np.array([m_hard]),
        melt_soft=np.array([m_soft]),
    )


def _assert_the_default_is_the_boolean_gating(rig: dict) -> None:
    """Arm 1: with no width, the provider is bitwise the boolean gating, against a second statement.

    Args:
        rig: The module's fixture: the 2 km case's mesh, configuration, backend and initial fields.
    """
    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations.melt import (
        connected_ocean_mask,
        mismip_basal_melt,
        mismip_bmb_provider,
    )

    mesh, cfg, h0, bed = rig["mesh"], rig["cfg"], rig["h0"], rig["bed"]

    rho = _rho(cfg)
    h = jnp.asarray(h0)
    st = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges))

    # ---- Arm 1: bitwise at the default ------------------------------------
    got = np.asarray(mismip_bmb_provider(mesh, bed, **cast("dict[str, Any]", rho))(0.0, st))
    ref = np.asarray(
        mismip_basal_melt(h, bed, **rho)
        * connected_ocean_mask(mesh, h, bed, **rho).astype(jnp.float64)
    )
    assert np.array_equal(got, ref), (
        "the default path is NOT bitwise the boolean gating it replaced: max|d| = "
        f"{np.abs(got - ref).max():.6e}. The variant must be inert until selected — "
        "fidelity is the default and this edit is not allowed to move it"
    )
    assert np.abs(ref).max() > 0.0, (
        f"{_BUNDLE}: the 'mismip' melt law is identically zero on this fixture's "
        "initial state, so arm 1 compares two zeros and arm 2 cannot fire. This is "
        "exactly the 8 km sibling's defect (z_draft -89.30 m vs Z0 -100 m) — pick a "
        "fixture whose shelf reaches the melt cutoff"
    )


def test_the_variant_is_inert_by_default_and_live_when_selected(rig: dict) -> None:
    """Arms 1 and 2 at zero solves, run first: inert by default, and live when selected.

    Arm 1, the hard limit: `smooth_flotation_width=None` must be bitwise the boolean gating, because
    that is the shipping default and a behaviour-adjacent edit is gated bitwise rather than by
    "suite green". The reference is written out independently here —
    `mismip_basal_melt * connected_ocean_mask` — rather than imported, so the claim is against a
    second statement of the same composition (the external element).

    Arm 2, non-vacuity, and it is the one that could fail: a variant that changes nothing is this
    variant's own failure mode. Smoothing flotation while `connected_ocean_mask` reads exactly 0
    leaves `active` identically zero, and the whole smoothing does nothing. So the assertion is not
    "the variant runs" but "cells acquire a derivative they did not have", counted.

    Args:
        rig: The module's fixture: the 2 km case's mesh, configuration, backend and initial fields.
    """
    _assert_the_default_is_the_boolean_gating(rig)

    # ---- Arm 2: the variant creates derivative where there was none -------
    live = _liveness(rig)
    m_hard, m_soft = float(live["melt_hard"][0]), float(live["melt_soft"][0])
    g_hard, g_soft = live["g_hard"], live["g_soft"]
    newly = (g_hard == 0.0) & (g_soft != 0.0)
    changed = g_soft != g_hard
    # The derived floor: every floating-side band cell with nonzero melt must have
    # a changed derivative (the product rule on melt*frac with frac strictly
    # inside (0,1)), so the band census computed at this state is the floor — a
    # property of the construction, never a fitted count.
    band_live = np.zeros(g_hard.size, dtype=bool)
    band_live[live["band_live"]] = True
    _artifact("fo_bmb_variant_liveness.npz", **live)
    print(
        f"\nBMB variant liveness [{_BUNDLE}]: melt {m_hard:.6e} -> {m_soft:.6e} "
        f"(rel {abs(m_soft - m_hard) / abs(m_hard):.3e}); d/dH live "
        f"{int((g_hard != 0).sum())} -> {int((g_soft != 0).sum())} cells, "
        f"CHANGED {int(changed.sum())} (band floor {int(band_live.sum())}), "
        f"newly-from-zero {int(newly.sum())}"
    )
    assert int(changed.sum()) >= int(band_live.sum()) > 0, (
        f"only {int(changed.sum())} cells CHANGED derivative under the variant against "
        f"a band census of {int(band_live.sum())} — the fraction is not reaching the "
        "melt product, which is the first smooth-BMB attempt's exact failure mode "
        "(smoothing a half whose companion factor is already zero)"
    )
    # The from-zero count is exactly 0 here, positively asserted with its two physics reasons (see
    # _EXPECT's note): the MISMIP law's GL switch-on is second-order, and the shelf is singly
    # connected. If this ever reads nonzero the fixture's topology or the law changed: investigate,
    # do not celebrate, since a tail artifact reads the same way.
    assert int(newly.sum()) == 0, (
        f"{int(newly.sum())} cells acquired a d(melt)/dH from exactly zero on a "
        "fixture whose law has a second-order GL switch-on and a singly-connected "
        "shelf — either real new physics (a connectivity band appeared) or a tail "
        "regression. Classify before trusting either way"
    )
    assert abs(m_soft - m_hard) / abs(m_hard) > _EXPECT["min_traj_rel"], (
        f"the variant moves total melt by only {abs(m_soft - m_hard) / abs(m_hard):.3e} "
        "— indistinguishable from the boolean, so the transient arms below would "
        "compare two identical trajectories"
    )


def _transient_rig(rig: dict) -> types.SimpleNamespace:
    """The transient row's case, with its two closures: one trajectory, and the dynamic-ice mask.

    Args:
        rig: The module's fixture: the 2 km case's mesh, configuration, backend and initial fields.

    Returns:
        ``mesh``, ``cfg``, ``bed``, ``rho``, ``width``, ``h0`` and ``h0_j``; ``run``, one trajectory
        and its volume change; and ``dynamic_of``, the dynamic-ice mask at a thickness.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.state import ModelState
    from jaxmali.model import compose, forward
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks
    from jaxmali.parameterizations.melt import mismip_bmb_provider
    from jaxmali.solver.base import velocity_process

    mesh, cfg, be, slv = rig["mesh"], rig["cfg"], rig["be"], rig["slv"]
    h0, bed = rig["h0"], rig["bed"]
    rho = _rho(cfg)
    # `muFriction` must be in params, and this is a contract not a convenience: `DiagnosticSolver`
    # builds the differentiable node only when a traced `muFriction` is present, and otherwise
    # installs a `bwd` that raises, asking for a traced `muFriction`. Measured: without
    # it this row dies in the adjoint after 186 s of forward work. The H cotangent comes back
    # regardless (`pullback_specs` leads with `h_spec`), so passing mu buys the whole adjoint, not
    # just mu's part of it.
    params = {
        "muFriction": jnp.asarray(rig["mu0"]),
        "layer_thickness_fractions": rig["fractions"],
    }
    width = cfg.dynamic_thickness
    area = jnp.asarray(mesh.area_cell)
    h0_j = jnp.asarray(h0)

    def dynamic_of(h: jax.Array | np.ndarray) -> np.ndarray:
        cm, _, _ = mali_masks(
            be.static.adj,
            np.asarray(h),
            bed,
            rho_ice=cfg.rho_ice,
            rho_ocean=cfg.rho_ocean,
            sea_level=cfg.sea_level,
            dynamic_thickness=cfg.dynamic_thickness,
        )
        return (np.asarray(cm).astype(np.int64) & MASK_DYNAMIC_ICE) != 0

    def run(h_start: jax.Array, w: float | None) -> "tuple[Trajectory, jax.Array]":
        """One trajectory and its volume change.

        The objective is the volume change, not the volume: H0 is a constant so the gradient is
        identical while the FD baseline drops by orders and the cancellation noise with it —
        `test_fo_transient.py`'s ``_EXPECT["mu_eps"]`` note is the measurement behind that choice.

        Args:
            h_start: The initial thickness.
            w: The variant's flotation width, or None for the boolean gating.

        Returns:
            The trajectory, and the area-weighted thickness change at its end.
        """
        cont = continuity_process(
            bed_topography=bed,
            bmb_fn=mismip_bmb_provider(
                mesh, bed, **cast("dict[str, Any]", rho), smooth_flotation_width=w
            ),
        )
        procs = compose(
            solver=velocity_process(lambda m, s, c: slv.solve(m, s, params)),
            conservation=(cont,),
        )
        st0 = ModelState(H=h_start, u_edge=jnp.zeros(mesh.n_edges), solver_seed=slv.initial_seed())
        traj = forward(mesh, cfg, st0, None, procs, dt=_DT, n_steps=_N_STEPS)
        return traj, jnp.sum(area * (traj.state.H - h0_j))

    return types.SimpleNamespace(
        mesh=mesh,
        cfg=cfg,
        bed=bed,
        rho=rho,
        width=width,
        h0=h0,
        h0_j=h0_j,
        run=run,
        dynamic_of=dynamic_of,
    )


def _hop_census(
    rg: types.SimpleNamespace, traj_hard: "Trajectory", traj_soft: "Trajectory"
) -> types.SimpleNamespace:
    """The smooth fill's hops at each state the trajectory visits, within the mesh's bound.

    Args:
        rg: The transient row's case and closures.
        traj_hard: The trajectory under the boolean gating.
        traj_soft: The trajectory under the variant.

    Returns:
        ``bound``, the mesh-derived hop bound, and ``visited``, the hops each state needs.
    """
    # The hop bound's sufficiency, asserted at the states the trajectory visits, on the set the
    # smooth fill actually propagates through: `floating_fraction > 0`, not the boolean grow set
    # `(h > 0) & (lower > bed)`.
    #
    # The two can differ by far. Under a ramp that is positive everywhere (the sigmoid), the
    # growable set is the full cell graph, and on the sibling 2 km fixture the boolean set measured
    # 41 hops against the smooth set's 219: a check on the boolean set passes at any bound above 41
    # while the fill needs five times that.
    from jaxmali.mesh.operators import flood_fill_hop_bound, flood_fill_hops
    from jaxmali.parameterizations.extent import floating_fraction

    bound = flood_fill_hop_bound(rg.mesh)
    visited = []
    for h_state in (rg.h0_j, traj_hard.state.H, traj_soft.state.H):
        hh = jnp.asarray(h_state)
        bd = jnp.asarray(rg.bed)
        frac = floating_fraction(hh, bd, width=rg.width, **rg.rho)
        visited.append(flood_fill_hops(rg.mesh, (hh <= 0.0) & (bd < rg.cfg.sea_level), frac > 0.0))
    assert max(visited) <= bound, (
        f"the smooth fill needs {max(visited)} hops at a state this trajectory visits "
        f"(all: {visited}) but the mesh-derived bound is {bound}. The fill is "
        "TRUNCATING, so connectivity is under-reported far from open water and every "
        "derivative below is wrong for a reason nothing else would attribute"
    )
    return types.SimpleNamespace(bound=bound, visited=visited)


def _fd_and_adjoint(rig: dict, rg: types.SimpleNamespace) -> types.SimpleNamespace:
    """The adjoint and a central difference of the volume change, along the variant's cells.

    Args:
        rig: The module's fixture: the 2 km case's mesh, configuration, backend and initial fields.
        rg: The transient row's case and closures.

    Returns:
        ``g``, the adjoint; ``d``, the direction; ``fd`` and ``ad``, the two derivatives, and their
        ``ratio``; ``eps``, the step; and ``flips``, the dynamic-mask flips under each FD arm.
    """
    g = np.asarray(jax.grad(lambda h: rg.run(h, rg.width)[1])(rg.h0_j))
    # Computed, not read from the sibling's artifact: see `_liveness`.
    live = _liveness(rig)["changed_live"]
    # The changed set, not the from-zero set, which is empty here (see _EXPECT): the
    # variant's first-order content on this fixture is the band cells whose derivative it
    # modulates.
    assert live.size > 0, "arm 2 recorded no changed-derivative cells — arm 4 has no direction"
    d = np.zeros_like(rg.h0)
    d[live] = np.sign(g[live])
    assert np.count_nonzero(d) > 0, (
        "the adjoint is exactly zero on EVERY changed-derivative cell, so the "
        "direction collapses: the variant's derivative does not survive the "
        "transient chain"
    )
    dj = jnp.asarray(d)
    eps = _EXPECT["h_eps"] * float(np.abs(rg.h0[live]).max())
    tp, vp = rg.run(rg.h0_j + eps * dj, rg.width)
    tm, vm = rg.run(rg.h0_j - eps * dj, rg.width)
    fd = float((vp - vm) / (2.0 * eps))
    ad = float(np.dot(g, d))
    ratio = ad / fd if fd != 0.0 else float("inf")
    d0 = rg.dynamic_of(rg.h0)
    flips = [int((rg.dynamic_of(t.state.H) != d0).sum()) for t in (tp, tm)]
    return types.SimpleNamespace(g=g, d=d, fd=fd, ad=ad, ratio=ratio, eps=eps, flips=flips)


def test_the_variant_is_safe_and_differentiable_on_the_fo_transient_path(rig: dict) -> None:
    """Arms 3 and 4: the variant is safe and differentiable on the FO solver, in a transient run.

    Two things are asserted that no host-side row can see, because both are about the variant
    meeting the solver:

    Arm 3, safety: the composed stack — FO velocity solve, continuity, the variant's melt source —
    completes `_N_STEPS` steps with H finite and >= 0. The risk is specific: the variant changes a
    source term inside the prognostic loop, so it moves H, which moves the dynamic mask, which
    regenerates the FEM grid the solver assembles on. Nothing host-side exercises that chain.

    Arm 4, the gradient: FD-vs-adjoint through the trajectory, along a direction supported on the
    cells whose derivative the variant changed. The direction matters and is the row's key design
    choice — `test_fo_transient.py` deliberately differentiates `muFriction` to avoid re-measuring
    the cell-mask staircase, and that choice is exactly wrong here: `muFriction` does not touch the
    melt gating, so the row would pass while measuring nothing about the variant. Perturbing H along
    that set is what exercises the path the variant created.

    And the staircase that choice re-exposes is guarded, not ignored: perturbing H can move the
    dynamic mask and re-measure the known 1.65x cell-mask misprediction. The flip set is asserted
    stable across both FD arms, so this row fails loudly rather than degrading into that
    measurement.

    Args:
        rig: The module's fixture: the 2 km case's mesh, configuration, backend and initial fields.
    """
    rg = _transient_rig(rig)

    # ---- Arm 3: safety, both arms -----------------------------------------
    t0 = time.perf_counter()
    traj_hard, v_hard = rg.run(rg.h0_j, None)
    t_hard = time.perf_counter() - t0
    t0 = time.perf_counter()
    traj_soft, v_soft = rg.run(rg.h0_j, rg.width)
    t_soft = time.perf_counter() - t0
    for label, tr in (("hard", traj_hard), ("variant", traj_soft)):
        h = np.asarray(tr.state.H)
        assert np.all(np.isfinite(h)), f"{label}: H went non-finite on the FO transient path"
        assert h.min() >= 0.0, f"{label}: H reached {h.min():.6e} < 0"

    hops = _hop_census(rg, traj_hard, traj_soft)
    rel = float(abs(v_soft - v_hard) / max(abs(v_hard), 1e-300))
    assert rel > _EXPECT["min_traj_rel"], (
        f"the two trajectories' volume change differs by only {rel:.3e} — the variant "
        "is inert ON THE SOLVER PATH even though arm 2 showed it live in the melt "
        "field alone, which would be a finding about the coupling, not a pass"
    )

    # ---- Arm 4: FD vs adjoint, on the direction the variant created --------
    fd_ad = _fd_and_adjoint(rig, rg)
    _artifact(
        "fo_bmb_variant_transient.npz",
        g=fd_ad.g,
        direction=fd_ad.d,
        fd=np.array([fd_ad.fd]),
        adjoint=np.array([fd_ad.ad]),
        ratio=np.array([fd_ad.ratio]),
        eps=np.array([fd_ad.eps]),
        vol_hard=np.array([float(v_hard)]),
        vol_soft=np.array([float(v_soft)]),
        wall=np.array([t_hard, t_soft]),
        flips=np.array(fd_ad.flips),
    )
    print(
        f"BMB variant on the FO transient [{_BUNDLE}]: {_N_STEPS} x {_DT} yr; "
        f"wall hard {t_hard:.2f} s / variant {t_soft:.2f} s; volume change "
        f"{float(v_hard):.6e} -> {float(v_soft):.6e} (rel {rel:.3e}); "
        f"adjoint {fd_ad.ad:.6e} vs FD {fd_ad.fd:.6e} -> ratio {fd_ad.ratio:.6f}; "
        f"mask flips under the FD arms {fd_ad.flips}; hop bound {hops.bound} "
        f"vs measured {hops.visited}"
    )
    # The staircase guard, read before the ratio (a moved flip set would make the
    # ratio a measurement of the cell-mask staircase instead).
    assert fd_ad.flips[0] == fd_ad.flips[1], (
        f"the two FD arms see different dynamic-mask flip counts {fd_ad.flips}: the "
        "perturbation moved the mask, so this ratio is re-measuring the 1.65x "
        "cell-mask staircase rather than the melt variant's derivative. "
        "Shrink h_eps or move the direction off the threshold band"
    )
    assert abs(fd_ad.ratio - 1.0) <= _EXPECT["fd_rel"], (
        f"adjoint/FD = {fd_ad.ratio:.6f} on the direction the variant CREATED "
        f"(adjoint {fd_ad.ad:.6e}, FD {fd_ad.fd:.6e}, eps {fd_ad.eps:.3e}). The variant's new "
        "derivative does not survive the FO transient adjoint, which is precisely "
        "what no host-side instrument could rule out"
    )
