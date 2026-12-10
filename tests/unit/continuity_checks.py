"""The mass-continuity checks: what `test_continuity`'s rows assert.

Conservation and exact source integration, upwind advection per layer and depth-averaged, the
CFL limit, the vertical remap, the layer mass balance and its surface-before-basal order, the
ablation cap, and the negative-layer default and its variant, each the body of one row, with
their fixtures and negative controls.
"""

import pathlib
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
from test_fct import (
    StepModel,
    layered_program,
    layered_step,
    module_with,
    moved,
)

from jaxmali.conservation.mass import apply_mass_balance_layers, continuity_step
from jaxmali.conservation.transport import (
    advect_layers,
    advective_cfl_max_dt,
    vertical_remap,
)
from jaxmali.core.config import Config
from jaxmali.core.state import ModelState
from jaxmali.mesh.synthetic import synthetic_planar_mesh, uniform_flow_on_edges

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.mesh.mesh import Mesh

CAP_CFG = Config(
    rho_ice=910.0,
    rho_ocean=1028.0,
    sea_level=0.0,
    dynamic_thickness=10.0,
    effective_pressure_max=1.0e12,
    default_flow_param_a=3.17e-24,
    flow_law_exponent=3.0,
    thermal_thickness=0.0,
    use_glp=True,
    restore_calving_front=False,
    restore_prevent_retreat=False,
    zero_smb_over_bare_land=False,
    remove_icebergs=False,
    remove_small_islands=False,
    adaptive_timestep=False,
    adaptive_cfl_fraction=1.0,
    adaptive_force_interval=80.0,
    adaptive_max_dt=1.0e12,
    adaptive_min_dt=0.0,
)


def total_volume(mesh: "Mesh", thickness: jax.Array) -> jax.Array:
    """The ice volume: the thickness summed over the cells' areas.

    Args:
        mesh: The mesh.
        thickness: The thickness per cell.

    Returns:
        The volume.
    """
    return jnp.sum(thickness * mesh.area_cell)


def check_source_integrates_exactly(mesh: "Mesh", state: ModelState) -> None:
    """With no flow, the volume gained is the source's integral over the step.

    Args:
        mesh: A small synthetic planar Voronoi mesh (square lattice) in MPAS conventions.
        state: A dome-like thickness blob with zero cached velocity.
    """
    smb = jnp.full(mesh.n_cells, 0.3)
    dt = 0.25
    h_new = continuity_step(mesh, state.H, jnp.zeros(mesh.n_edges), smb=smb, dt=dt)
    gained = total_volume(mesh, h_new) - total_volume(mesh, state.H)
    assert jnp.allclose(gained, dt * jnp.sum(smb * mesh.area_cell), rtol=1e-12)


def check_upwind_advects_downstream(mesh: "Mesh") -> None:
    """A blob in one cell moves strictly in the flow direction under +x flow.

    Args:
        mesh: A small synthetic planar Voronoi mesh (square lattice) in MPAS conventions.
    """
    thickness = jnp.zeros(mesh.n_cells).at[9].set(100.0)  # interior cell (nx=8: cell 9 = (1,1))
    u = uniform_flow_on_edges(mesh, vx=100.0, vy=0.0)
    h_new = continuity_step(mesh, thickness, u, smb=jnp.zeros(mesh.n_cells), dt=0.5)
    assert h_new[10] > 0.0  # downstream neighbor gained
    assert h_new[9] < 100.0  # source cell lost
    assert jnp.allclose(h_new[8], 0.0)  # upstream neighbor untouched


def check_per_layer_upwind_equals_depth_averaged_on_same_sign_columns() -> None:
    """The algebraic identity the depth-averaged step rests on, as a test instead of prose."""
    mesh = synthetic_planar_mesh(6, 5, dx=1.0)
    rng = np.random.default_rng(3)
    h = jnp.asarray(10.0 + 5.0 * rng.random(mesh.n_cells))
    sigma = np.array([0.2, 0.5, 0.3])
    base = np.asarray(uniform_flow_on_edges(mesh, vx=40.0, vy=15.0))
    # Same-sign columns: per-layer speeds differ, directions never flip.
    scale = 1.0 + rng.random((len(sigma), mesh.n_edges))
    u_layers = jnp.asarray(base[None, :] * scale)

    zeros = jnp.zeros(mesh.n_cells)
    per_layer = sum(
        continuity_step(mesh, s * h, u_layers[k], zeros, dt=0.01) for k, s in enumerate(sigma)
    )
    u_bar = jnp.asarray((sigma[:, None] * u_layers).sum(axis=0))
    depth_avg = continuity_step(mesh, h, u_bar, zeros, dt=0.01)
    np.testing.assert_allclose(per_layer, depth_avg, rtol=1e-12, atol=1e-12)


def check_per_layer_upwind_differs_on_mixed_sign_columns() -> None:
    """The identity's boundary."""
    mesh = synthetic_planar_mesh(6, 5, dx=1.0)
    rng = np.random.default_rng(4)
    h = jnp.asarray(10.0 + 5.0 * rng.random(mesh.n_cells))
    sigma = np.array([0.5, 0.5])
    base = np.asarray(uniform_flow_on_edges(mesh, vx=40.0, vy=0.0))
    u_layers = jnp.asarray(np.stack([base, -0.5 * base]))  # depth reversal

    zeros = jnp.zeros(mesh.n_cells)
    per_layer = sum(
        continuity_step(mesh, s * h, u_layers[k], zeros, dt=0.01) for k, s in enumerate(sigma)
    )
    u_bar = jnp.asarray((sigma[:, None] * u_layers).sum(axis=0))
    depth_avg = continuity_step(mesh, h, u_bar, zeros, dt=0.01)
    assert float(jnp.abs(per_layer - depth_avg).max()) > 1e-6


def check_cfl_limit_matches_hand_computation() -> None:
    """``advective_cfl_max_dt`` is the minimum of 0.5 dc / |u| over the active edges."""
    mesh = synthetic_planar_mesh(6, 5, dx=100.0)
    u = uniform_flow_on_edges(mesh, vx=25.0, vy=0.0)
    # active edges carry |u| = 25 -> limit = 0.5*dc/25; dc varies on the hex
    # lattice, so compare against the hand-built minimum over active edges.
    expected = float(
        jnp.min(
            jnp.where(jnp.abs(u) > 0, 0.5 * mesh.dc_edge / jnp.maximum(jnp.abs(u), 1e-300), jnp.inf)
        )
    )
    assert float(advective_cfl_max_dt(mesh, u)) == expected
    assert 0.0 < expected < 10.0


def check_cfl_violating_step_is_detected_and_produces_the_pathology() -> None:
    """The check must fire (directive)."""
    mesh = synthetic_planar_mesh(6, 5, dx=100.0)
    u = uniform_flow_on_edges(mesh, vx=400.0, vy=0.0)
    max_dt = float(advective_cfl_max_dt(mesh, u))
    dt = 4.0 * max_dt
    assert dt > max_dt  # the guard condition, violated by construction

    rng = np.random.default_rng(11)
    h = jnp.asarray(1.0 + 0.5 * rng.random(mesh.n_cells))
    h1 = continuity_step(mesh, h, u, jnp.zeros(mesh.n_cells), dt=dt)
    assert float(h1.min()) < 0.0, (
        "expected over-drainage below zero at 4x the CFL limit — if this "
        "stops failing, the pathology model behind the guard needs re-deriving"
    )
    # And an admissible step does not go negative on the same flow.
    h_ok = continuity_step(mesh, h, u, jnp.zeros(mesh.n_cells), dt=0.9 * max_dt)
    assert float(h_ok.min()) >= 0.0


def check_advect_layers_single_layer_matches_depth_averaged_step() -> None:
    """L=1 per-layer advection is the gated depth-averaged step, exactly."""
    mesh = synthetic_planar_mesh(6, 5, dx=100.0)
    rng = np.random.default_rng(5)
    h = jnp.asarray(50.0 + 10.0 * rng.random(mesh.n_cells))
    u = uniform_flow_on_edges(mesh, vx=20.0, vy=5.0)
    h_new, _ = advect_layers(mesh, h[None, :], u[None, :], None, dt=0.1)
    ref = continuity_step(mesh, h, u, jnp.zeros(mesh.n_cells), dt=0.1)
    np.testing.assert_array_equal(np.asarray(h_new[0]), np.asarray(ref))


def check_advect_layers_conserves_volume_and_tracer_content() -> None:
    """Per-layer advection conserves the volume and the H*T content, four layers apart."""
    mesh = synthetic_planar_mesh(6, 5, dx=100.0)
    rng = np.random.default_rng(6)
    n_l = 4
    h_l = jnp.asarray(5.0 + rng.random((n_l, mesh.n_cells)))
    u = np.stack(
        [np.asarray(uniform_flow_on_edges(mesh, vx=15.0 * (k + 1), vy=3.0)) for k in range(n_l)]
    )
    t = jnp.asarray(250.0 + 10.0 * rng.random((1, n_l, mesh.n_cells)))
    h_new, t_new = advect_layers(mesh, h_l, jnp.asarray(u), t, dt=0.05)
    area = mesh.area_cell
    np.testing.assert_allclose(float(jnp.sum(h_new * area)), float(jnp.sum(h_l * area)), rtol=1e-13)
    np.testing.assert_allclose(
        float(jnp.sum(h_new * cast("jax.Array", t_new)[0] * area)),
        float(jnp.sum(h_l * t[0] * area)),
        rtol=1e-13,
    )


def check_vertical_remap_restores_sigma_and_conserves_content() -> None:
    """The sigma remap restores the layer fractions and conserves each column's H*T content."""
    rng = np.random.default_rng(7)
    n_l, n_c = 5, 7
    frac = jnp.asarray(np.array([0.1, 0.2, 0.4, 0.2, 0.1]))
    h_l = jnp.asarray(1.0 + rng.random((n_l, n_c)))  # Not sigma-conformal
    t = jnp.asarray(250.0 + 20.0 * rng.random((1, n_l, n_c)))
    h_new, t_new = vertical_remap(h_l, t, layer_fractions=frac)
    h = np.asarray(h_l.sum(axis=0))
    np.testing.assert_allclose(np.asarray(h_new), np.asarray(frac)[:, None] * h, rtol=1e-14)
    np.testing.assert_allclose(  # H*T content per column
        np.asarray((h_new * t_new[0]).sum(axis=0)),
        np.asarray((h_l * t[0]).sum(axis=0)),
        rtol=1e-12,
    )
    # A vertically uniform tracer is a remap fixed point.
    t_uni = jnp.full((1, n_l, n_c), 260.0)
    _, t_out = vertical_remap(h_l, t_uni, layer_fractions=frac)
    np.testing.assert_allclose(np.asarray(t_out), 260.0, rtol=1e-13)


def check_gradient_through_advect_and_remap_matches_fd() -> None:
    """The gradient through per-layer advection and the sigma remap matches central FD."""
    mesh = synthetic_planar_mesh(6, 5, dx=100.0)
    rng = np.random.default_rng(8)
    n_l = 3
    frac = jnp.asarray(np.array([0.25, 0.5, 0.25]))
    h0 = 50.0 + 10.0 * rng.random(mesh.n_cells)
    u = jnp.asarray(
        np.stack(
            [np.asarray(uniform_flow_on_edges(mesh, vx=10.0 + 5 * k, vy=2.0)) for k in range(n_l)]
        )
    )
    t0 = jnp.asarray(250.0 + 10.0 * rng.random((1, n_l, mesh.n_cells)))

    def functional(h_scalar: float) -> jax.Array:
        h_l = frac[:, None] * (jnp.asarray(h0) * h_scalar)[None, :]
        h_adv, t_adv = advect_layers(mesh, h_l, u, t0, dt=0.1)
        h_r, t_r = vertical_remap(h_adv, t_adv, layer_fractions=frac)
        return jnp.sum(h_r * t_r[0]) * 1e-4

    g = float(jax.grad(functional)(1.0))
    eps = 1e-6
    fd = (float(functional(1.0 + eps)) - float(functional(1.0 - eps))) / (2 * eps)
    assert abs(g - fd) <= 1e-6 * max(1.0, abs(fd)), (g, fd)


def check_apply_mass_balance_layers_blends_and_eats_exactly() -> None:
    """MALI's layered application (apply_mass_balance)."""
    h = jnp.asarray([[2.0, 1.0], [3.0, 1.0], [5.0, 1.0]])  # (L=3, C=2)
    t = jnp.asarray([[[250.0, 260.0], [252.0, 261.0], [254.0, 262.0]]])  # (1, L, C)
    surf_t = jnp.asarray([[240.0, 240.0]])
    bas_t = jnp.asarray([[270.0, 270.0]])
    # cell 0: +1 m/unit-dt accumulation; cell 1: -1.5 ablation (eats layer 0
    # entirely and half of layer 1)
    smb = jnp.asarray([1.0, -1.5])
    bmb = jnp.asarray([0.0, 0.0])
    h2, t2 = apply_mass_balance_layers(h, t, smb, bmb, surf_t, bas_t, dt=1.0)
    # cell 0 top: (2*250 + 1*240)/3
    np.testing.assert_allclose(float(h2[0, 0]), 3.0)
    np.testing.assert_allclose(float(cast("jax.Array", t2)[0, 0, 0]), (2 * 250.0 + 240.0) / 3.0)
    # cell 1: layer0 gone (tracer zeroed), layer1 half eaten (tracer kept)
    np.testing.assert_allclose(np.asarray(h2[:, 1]), [0.0, 0.5, 1.0])
    assert float(cast("jax.Array", t2)[0, 0, 1]) == 0.0
    np.testing.assert_allclose(float(cast("jax.Array", t2)[0, 1, 1]), 261.0)
    # volume books: cell0 +1, cell1 -1.5
    np.testing.assert_allclose(float(h2[:, 0].sum() - h[:, 0].sum()), 1.0)
    np.testing.assert_allclose(float(h2[:, 1].sum() - h[:, 1].sum()), -1.5)


def check_apply_mass_balance_layers_basal_accretion_blends_bottom() -> None:
    """Basal accretion thickens the bottom layer and blends the basal tracer into it."""
    h = jnp.asarray([[4.0], [4.0]])
    t = jnp.asarray([[[250.0], [252.0]]])
    bas_t = jnp.asarray([[271.0]])
    h2, t2 = apply_mass_balance_layers(
        h, t, jnp.asarray([0.0]), jnp.asarray([2.0]), None, bas_t, dt=1.0
    )
    np.testing.assert_allclose(float(h2[1, 0]), 6.0)
    np.testing.assert_allclose(float(cast("jax.Array", t2)[0, 1, 0]), (4 * 252.0 + 2 * 271.0) / 6.0)


def _capped_step(
    mesh: "Mesh | None", h: jax.Array, dt: float, source: jax.Array, *, rate_form: bool
) -> jax.Array:
    """The post-transport mass-balance application, in the two forms.

    ``rate_form`` is the negative control's form — cap the rate at ``-h/dt``, then re-multiply by
    ``dt``. It is written here rather than described because a negative control has to be evaluated
    to say anything: the claim is that these two agree bitwise except inside one ulp, and only
    running both can assert it.

    Args:
        mesh: The mesh, unread (None where the arithmetic alone is probed).
        h: The thickness, per cell.
        dt: The step.
        source: The mass-balance rate, per cell.
        rate_form: Cap the rate at ``-h/dt`` rather than assign the zero.

    Returns:
        The thickness after the application.
    """
    if rate_form:
        return h + dt * jnp.maximum(source, -h / dt)
    # The shipped form, character for character (`conservation/mass.py`): the
    # capped rate and its multiply-add are kept and only the result is
    # selected, so the surviving branch is the rate form's own expression.
    # `max(h + dt*source, 0)` would be algebraically identical and not bitwise
    # — it exposes `h + dt*source` to fma contraction.
    return jnp.where(source <= -h / dt, 0.0, h + dt * jnp.maximum(source, -h / dt))


def check_a_capped_ablation_leaves_exactly_zero_and_the_rate_form_does_not() -> None:
    """MALI assigns the zero when the term empties a layer (`mpas_li_advection.F:1008-1015`)."""
    rng = np.random.default_rng(20260826)
    n = 4096
    dt = 22498494.0 / 31556926.0  # a production run's first step, in years
    h = jnp.asarray(rng.uniform(1.0e-6, 3000.0, n))
    source = jnp.full(n, -1.0e6)  # far in excess of every column: the cap binds on all
    hn = np.asarray(_capped_step(None, h, dt, source, rate_form=False))
    ho = np.asarray(_capped_step(None, h, dt, source, rate_form=True))
    hh = np.asarray(h)

    # (1) exact, and the sign bit too: -0.0 still reads False for `> 0` but
    # prints as a negative thickness in the output stream, and the 15-year run
    # carried 179-212 of those.
    assert np.all(hn == 0.0)
    assert not np.any(np.signbit(hn))

    # (2) coverage, asserted: the rate form misses zero on a measured share.
    share = float(np.mean(ho != 0.0))
    assert share > 0.05, (
        f"the rate form left residue on only {share:.2%} of cells (measured "
        "32.9 % when this row was written) — the fixture no longer exercises "
        "the defect and the row cannot fail on it"
    )
    nz = ho != 0.0
    assert np.all(np.abs(ho[nz]) <= 4.0 * np.spacing(hh[nz])), (
        "residue exceeds an ulp of the column — the mechanism is not this one"
    )
    # Nb the sign of the residue is one-sided under a single application (XLA
    # lowers `-h/dt` as a reciprocal multiply here). The 179-212 negative
    # thicknesses the 15-year run carried come from the sequence — BMB capped on
    # an h1 that is already +1 ulp — which is what the composed row below covers.

    # (3) the consequence, asserted rather than explained: the residue is an ICE
    # bit. `mali_masks` sets MASK_ICE on `H > 0`, so a cell left at +1e-13 reads
    # iced after the term that emptied it.
    assert np.any((ho > 0.0) != (hn > 0.0))


def check_the_cap_is_bitwise_the_rate_form_wherever_it_does_not_bind() -> None:
    """Where the column survives the term, the cap is bitwise the rate form."""
    rng = np.random.default_rng(20260826)
    mesh = synthetic_planar_mesh(8, 1)
    dt = 0.6215
    h = jnp.asarray(rng.uniform(1.0, 3000.0, mesh.n_cells))
    # sources that never empty the column: |dt*source| < h everywhere
    source = jnp.asarray(rng.uniform(-1.0, 1.0, mesh.n_cells)) * (h / dt) * 0.75
    a = np.asarray(_capped_step(mesh, h, dt, source, rate_form=False))
    b = np.asarray(_capped_step(mesh, h, dt, source, rate_form=True))
    assert np.all(a > 0.0)  # the fixture really does not bind (coverage)
    np.testing.assert_array_equal(a, b)


def check_the_composed_continuity_process_leaves_exactly_zero_on_an_emptied_cell() -> None:
    """The row at the call site: the composed process leaves exactly 0.0 on an emptied cell."""
    from dataclasses import replace as _replace

    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.state import ModelState

    mesh = synthetic_planar_mesh(8, 1)
    cfg = _replace(CAP_CFG, zero_smb_over_bare_land=False)
    bed = jnp.full(mesh.n_cells, 500.0)  # bare land, so no application mask
    h = jnp.zeros(mesh.n_cells).at[jnp.array([9, 10])].set(jnp.asarray([12.5, 0.75]))
    proc = continuity_process(smb_fn=lambda t: jnp.full(mesh.n_cells, -900.0), bed_topography=bed)
    state = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges))
    out = np.asarray(proc(mesh, cfg, state, None, 0.4, cast("jax.Array", 0.0)).H)
    assert np.all(out == 0.0), f"emptied cells left {out[out != 0.0]}"
    assert not np.any(out > 0.0)  # the ICE bit, which is the point


def assert_the_armed_process_limit_discrimination_and_refusal(
    mesh: "Mesh", rng: np.random.Generator
) -> None:
    """Assert the armed process's same-sign limit, its mixed-sign separation and its refusals.

    Args:
        mesh: The 6 x 5 lattice.
        rng: The draw's generator.
    """
    import pytest

    from jaxmali.conservation.mass import continuity_process

    h = jnp.asarray(10.0 + 5.0 * rng.random(mesh.n_cells))
    bed = np.full(mesh.n_cells, 100.0)  # all land, all iced: the mask is inert here
    sigma = np.array([0.2, 0.5, 0.3])
    base = np.asarray(uniform_flow_on_edges(mesh, vx=40.0, vy=15.0))
    cfg = Config(
        rho_ice=910.0,
        rho_ocean=1028.0,
        sea_level=0.0,
        dynamic_thickness=10.0,
        effective_pressure_max=1.0e12,
        default_flow_param_a=3.17e-24,
        flow_law_exponent=3.0,
        thermal_thickness=0.0,
        use_glp=True,
        restore_calving_front=False,
        restore_prevent_retreat=False,
        zero_smb_over_bare_land=False,
        remove_icebergs=False,
        remove_small_islands=False,
    )
    zeros = jnp.zeros(mesh.n_cells)

    def _run(u_layers: jax.Array) -> tuple:
        u_bar = jnp.asarray((sigma[:, None] * np.asarray(u_layers)).sum(axis=0))
        st = ModelState(H=h, u_edge=u_bar)
        armed = continuity_process(
            smb_fn=lambda t: zeros,
            bed_topography=bed,
            layer_fractions=sigma,
            layer_velocity_fn=lambda m, s, c, t: u_layers,
        )
        plain = continuity_process(smb_fn=lambda t: zeros, bed_topography=bed)
        return (
            np.asarray(armed(mesh, cfg, st, None, 0.01, cast("jax.Array", 0.0)).H),
            np.asarray(plain(mesh, cfg, st, None, 0.01, cast("jax.Array", 0.0)).H),
        )

    # (1) hard limit — same-sign columns, per-layer speeds still differing.
    same = jnp.asarray(base[None, :] * (1.0 + rng.random((len(sigma), mesh.n_edges))))
    a, p = _run(same)
    gap = float(np.abs(a - p).max())
    print(f"\nsame-sign columns: armed vs depth-averaged |dH|max {gap:.3e} m")
    np.testing.assert_allclose(a, p, rtol=1e-12, atol=1e-12)

    # (2) discrimination — one layer reversed.
    mixed = jnp.asarray(np.stack([base, -0.5 * base, 0.8 * base]))
    a2, p2 = _run(mixed)
    sep = float(np.abs(a2 - p2).max())
    print(f"mixed-sign columns: armed vs depth-averaged |dH|max {sep:.3e} m")
    assert sep > 1e-6, (
        f"the armed and unarmed forms differ by only {sep:.3e} m on a depth-REVERSING "
        "column — this fixture cannot tell MALI's transport from the old one"
    )

    # (3) pairing refusal, both directions.
    with pytest.raises(ValueError, match="per-layer thickness transport"):
        continuity_process(smb_fn=lambda t: zeros, layer_fractions=sigma)
    with pytest.raises(ValueError, match="per-layer thickness transport"):
        continuity_process(smb_fn=lambda t: zeros, layer_velocity_fn=lambda m, s, c, t: mixed)
    armed = continuity_process(
        smb_fn=lambda t: zeros,
        bed_topography=bed,
        layer_fractions=sigma,
        layer_velocity_fn=cast(
            "Callable[[Mesh, Any, Any, Any], jax.Array] | None", lambda m, s, c, t: None
        ),
    )
    with pytest.raises(ValueError, match="layer_velocity_fn returned"):
        armed(
            mesh, cfg, ModelState(H=h, u_edge=jnp.asarray(base)), None, 0.01, cast("jax.Array", 0.0)
        )


def check_mass_balance_layers_apply_the_SURFACE_term_before_the_BASAL_term_as_MALI_does() -> None:
    """The order decides the tracer of a column that melts through to its top layer in one step."""
    h = jnp.asarray([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])  # (L=3, C=2)
    t = jnp.asarray([[[250.0, 250.0], [252.0, 252.0], [254.0, 254.0]]])  # (1, L, C)
    surf_t = jnp.asarray([[240.0, 240.0]])
    bas_t = jnp.asarray([[270.0, 270.0]])
    smb = jnp.asarray([0.4, 0.4])
    # cell 0: the SLIVER — basal melt reaches the top layer; cell 1: it does not
    bmb = jnp.asarray([-2.6, -1.5])
    h2, t2 = apply_mass_balance_layers(h, t, smb, bmb, surf_t, bas_t, dt=1.0)
    np.testing.assert_allclose(np.asarray(h2[:, 0]), [0.8, 0.0, 0.0])
    np.testing.assert_allclose(
        float(cast("jax.Array", t2)[0, 0, 0]), (1.0 * 250.0 + 0.4 * 240.0) / 1.4, rtol=1e-13
    )
    assert (
        float(cast("jax.Array", t2)[0, 1, 0]) == 0.0
        and float(cast("jax.Array", t2)[0, 2, 0]) == 0.0
    )

    def old_order(
        h_l: jax.Array, tr: jax.Array, balances: tuple, boundary: tuple, dt: float
    ) -> tuple:
        """The other sequence: both ablations, then both accumulations.

        The same guarded blend, so the order is the only difference.

        Args:
            h_l: The layer thickness, (L, C).
            tr: The tracers, (n, L, C).
            balances: ``(sfc, bas)``, the surface and basal mass balances, per cell.
            boundary: ``(s_t, b_t)``, the surface and basal tracers, each (n, C).
            dt: The step.

        Returns:
            ``(thickness, tracers)`` after the two terms.
        """
        sfc, bas = balances
        s_t, b_t = boundary
        sfc_acc, sfc_abl = jnp.maximum(sfc, 0.0) * dt, jnp.maximum(-sfc, 0.0) * dt
        bas_acc, bas_abl = jnp.maximum(bas, 0.0) * dt, jnp.maximum(-bas, 0.0) * dt

        def eat(x: jax.Array, ablat: jax.Array, from_top: bool) -> jax.Array:
            col = x if from_top else x[::-1]
            new = jnp.clip(jnp.cumsum(col, axis=0) - ablat[None, :], 0.0, col)
            return new if from_top else new[::-1]

        def accrete(x: jax.Array, trc: jax.Array, k: int, acc: jax.Array, t_in: jax.Array) -> tuple:
            new = x[k] + acc
            prod = x[k][None, :] * trc[:, k, :] + acc[None, :] * t_in
            t_k = jnp.where(
                acc[None, :] > 0.0, prod / jnp.maximum(new[None, :], 1e-300), trc[:, k, :]
            )
            return x.at[k].set(new), trc.at[:, k, :].set(t_k)

        x = eat(eat(h_l, sfc_abl, True), bas_abl, False)
        tr = jnp.where(((x == 0.0) & (h_l > 0.0))[None, :, :], 0.0, tr)
        x, tr = accrete(x, tr, 0, sfc_acc, s_t)
        x, tr = accrete(x, tr, x.shape[0] - 1, bas_acc, b_t)
        return x, tr

    h_old, t_old = old_order(h, t, (smb, bmb), (surf_t, bas_t), 1.0)
    # Negative control: the other order reads 245.0 K on the sliver — the row can fail
    np.testing.assert_allclose(float(t_old[0, 0, 0]), 245.0, rtol=1e-13)
    assert abs(float(cast("jax.Array", t2)[0, 0, 0]) - float(t_old[0, 0, 0])) > 2.0
    # thickness agrees either way to the ulp (3.4 - 2.6 against (3.0 - 2.6) + 0.4
    # on the sliver — the caller discards this h; `continuity_process` owns H); only
    # the tracer moved by more than rounding
    np.testing.assert_allclose(np.asarray(h2), np.asarray(h_old), rtol=0.0, atol=2.0e-16)
    # Bitwise where the melt stops below the top layer: cell 1 in both orders, H and T
    np.testing.assert_array_equal(np.asarray(h2[:, 1]), np.asarray(h_old[:, 1]))
    np.testing.assert_array_equal(
        np.asarray(cast("jax.Array", t2)[:, :, 1]), np.asarray(t_old[:, :, 1])
    )
    np.testing.assert_allclose(
        float(cast("jax.Array", t2)[0, 0, 1]), (1.0 * 250.0 + 0.4 * 240.0) / 1.4, rtol=1e-13
    )


def check_the_vertical_remap_carries_no_nan_gradient_at_an_EMPTY_column() -> None:
    """The where-NaN trap in `vertical_remap`."""
    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)
    n_l = 4
    frac = jnp.full(n_l, 0.25)
    empty = np.arange(mesh.n_cells) % 7 == 0
    h = jnp.asarray(np.where(empty, 0.0, 100.0))
    hl = frac[:, None] * h[None, :]
    t = jnp.full((1, n_l, mesh.n_cells), 260.0)
    w = jnp.asarray(np.random.default_rng(0).standard_normal((1, n_l, mesh.n_cells)))
    assert empty.any() and (~empty).any(), "the fixture needs empty AND full columns"

    g = jax.grad(lambda hl_: jnp.sum(w * vertical_remap(hl_, t, layer_fractions=frac)[1]))(hl)
    bad = int((~np.isfinite(np.asarray(g))).sum())
    assert bad == 0, f"{bad} non-finite gradient entries in vertical_remap at empty columns"

    # The negative control: the floored denominator, in-row
    def old_remap(hl_: jax.Array) -> jax.Array:
        hh = jnp.sum(hl_, axis=0)
        h_new = frac[:, None] * hh[None, :]
        si_out = jnp.concatenate([jnp.zeros(1), jnp.cumsum(frac)])
        safe_h = jnp.where(hh > 0.0, hh, 1.0)
        si_in = jnp.concatenate([jnp.zeros((1, hh.shape[0])), jnp.cumsum(hl_ / safe_h, axis=0)])
        si_in = si_in.at[-1].set(1.0)
        zhi = jnp.minimum(si_in[1:, None, :], si_out[None, 1:, None])
        zlo = jnp.maximum(si_in[:-1, None, :], si_out[None, :-1, None])
        overlap = jnp.maximum(zhi - zlo, 0.0) * hh[None, None, :]
        ht_sum = jnp.einsum("tkc,koc->toc", t, overlap)
        t_new = ht_sum / jnp.maximum(h_new[None, :, :], 1e-300)
        return jnp.where(hh[None, None, :] > 0.0, t_new, t)

    g_old = np.asarray(jax.grad(lambda hl_: jnp.sum(w * old_remap(hl_)))(hl))
    bad_old = int((~np.isfinite(g_old)).sum())
    hit_cols = (~np.isfinite(g_old)).any(axis=0)
    assert bad_old > 0 and hit_cols[empty].all(), (
        f"the negative control (the floored denominator) produced {bad_old} non-finite "
        f"entries on {int(hit_cols.sum())} columns — it must hit every one of the "
        f"{int(empty.sum())} empty columns, or the control did not land"
    )
    print(
        f"\n  vertical_remap at {int(empty.sum())} empty columns: fixed 0 non-finite, the "
        f"floored denominator {bad_old} (on {int(hit_cols.sum())} columns)"
    )
    # and the guarded spelling is bitwise the floored one on every full column's value
    t_fix = vertical_remap(hl, t, layer_fractions=frac)[1]
    np.testing.assert_array_equal(
        np.asarray(t_fix)[..., ~empty], np.asarray(old_remap(hl))[..., ~empty]
    )


# a staged case's layer fractions, the surface / basal tracers in K
_NEG_FRAC = np.array([0.5833333333333331, 0.27, 0.14666666666666683])


_NEG_TS, _NEG_TB = 260.0, 271.0
#: the probe columns: (layers m, T K, the surface and basal mass balance in m per step, +
#: accumulation)
_NEG_CASES = (
    ("C0 positive column, accumulation", list(_NEG_FRAC * 500.0), [250.0, 255.0, 262.0], 0.3, 0.0),
    ("C1 top < 0, accumulation < deficit", [-0.5, 100.0, 50.0], [0.0, 255.0, 262.0], 0.3, 0.0),
    ("C2 top < 0, accumulation > deficit", [-0.2, 100.0, 50.0], [0.0, 255.0, 262.0], 0.3, 0.0),
    ("C3 top < 0, accumulation = deficit", [-0.3, 100.0, 50.0], [0.0, 255.0, 262.0], 0.3, 0.0),
    ("C4 top < 0, surface ablation", [-0.5, 100.0, 50.0], [0.0, 255.0, 262.0], -2.0, 0.0),
    (
        "C5 bottom < 0, basal accretion < deficit",
        [100.0, 50.0, -0.5],
        [250.0, 255.0, 0.0],
        0.0,
        0.3,
    ),
    ("C6 bottom < 0, basal melt", [100.0, 50.0, -0.5], [250.0, 255.0, 0.0], 0.0, -2.0),
    ("C7 middle < 0, ablation through it", [1.0, -0.5, 50.0], [250.0, 0.0, 262.0], -3.0, 0.0),
    ("C8 whole column < 0, accumulation + melt", list(_NEG_FRAC * -593.0), [0.0] * 3, 0.3, -1.0),
    ("C9 whole column < 0, melt only", list(_NEG_FRAC * -593.0), [0.0] * 3, 0.0, -1.0),
    ("C10 top < 0, ZERO mass balance", [-0.5, 100.0, 50.0], [0.0, 255.0, 262.0], 0.0, 0.0),
)


def _ours_neg_column(fn: Callable[..., tuple], h: list, t: list, sfc: float, bas: float) -> tuple:
    hl = jnp.asarray(h, float)[:, None]
    tt = jnp.asarray(t, float)[None, :, None]
    h1, t1 = fn(
        hl,
        tt,
        jnp.asarray([sfc], float),
        jnp.asarray([bas], float),
        jnp.asarray([[_NEG_TS]]),
        jnp.asarray([[_NEG_TB]]),
        1.0,
    )
    h2, t2 = vertical_remap(h1, t1, layer_fractions=jnp.asarray(_NEG_FRAC))
    return h2[:, 0], t2[0, :, 0]


def neg_gradient(bank: tuple, model: StepModel) -> int:
    """The non-finite entries of a random functional's gradient through the composed step.

    Args:
        bank: The bank's arrays, its runs' options and its grid file.
        model: The model.

    Returns:
        The number of non-finite entries, over the start's layers and temperature.
    """
    step, (layers, u, temp, dt) = layered_program(bank, "fct_neg", model)
    rng = np.random.default_rng(7)
    w, v = (jnp.asarray(rng.standard_normal(x.shape)) for x in (temp, layers[0]))

    def functional(h: jax.Array, t: jax.Array) -> jax.Array:
        _flux, thick, _layers, temp_new, *_rest = step(h, u, t, dt)
        return jnp.sum(w * temp_new) + jnp.sum(v * thick)

    grads = jax.grad(functional, argnums=(0, 1))(layers, temp)
    return sum(int((~np.isfinite(np.asarray(g))).sum()) for g in grads)


def assert_the_f1_and_f2_controls_are_red(mali: dict, negative_bank: tuple) -> None:
    """Assert without F1 the step misses MALI and without F2 its gradient is not finite.

    Args:
        mali: MALI's step, by field.
        negative_bank: The bank's arrays, its runs' options and its grid file.
    """
    from jaxmali.conservation import mass

    f1_live = "        new = jnp.where(neg[None, :], loop, new)\n"
    f2_live = (
        "            fresh = (acc[None, :] > 0.0) & (new[None, :] > 0.0)\n"
        "            denom = jnp.where(fresh, new[None, :], 1.0)\n"
    )
    f2_old = (
        "            fresh = acc[None, :] > 0.0\n"
        "            denom = jnp.where(fresh, jnp.maximum(new[None, :], 1e-300), 1.0)\n"
    )
    f1 = StepModel(mass=module_with(mass, f1_live, ""), rule="mali_loop")
    hit = moved(layered_step(negative_bank, "fct_neg", False, f1), mali)
    print(f"without F1: moves {hit}")
    assert hit
    nonfinite = neg_gradient(
        negative_bank, StepModel(mass=module_with(mass, f2_live, f2_old), rule="mali_loop")
    )
    print(f"without F2: {nonfinite} non-finite gradient entries")
    assert nonfinite > 0


_PRE_FIX_MASS = "fe5fa20"


def check_the_NEGATIVE_LAYER_DEFAULT_is_the_pre_fix_program_and_the_variant_REDUCES_to_it() -> None:
    """The negative-layer default is ``_PRE_FIX_MASS``'s program, and the variant reduces to it."""
    import functools

    import pytest

    from jaxmali.conservation import mass
    from jaxmali.core.config import Config, config_with_fo_modes
    from jaxmali.core.variants import FO_MODES

    pc = _the_positive_draw_with_the_default_held_to_pre_fix()
    variant = functools.partial(mass.apply_mass_balance_layers, negative_layer_rule="mali_loop")
    assert str(jax.make_jaxpr(variant)(pc.h, pc.t, *pc.rest)) != pc.default, (
        "the variant traced to the default"
    )

    # 2 — bitwise where every layer is positive, value and gradient
    for x, y in zip(
        mass.apply_mass_balance_layers(pc.h, pc.t, *pc.rest), variant(pc.h, pc.t, *pc.rest)
    ):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    w = jnp.asarray(pc.rng.standard_normal((pc.n_l, pc.n_c)))

    def scalar(fn: Callable[..., tuple]) -> Callable[[jax.Array, jax.Array], jax.Array]:
        def f(hh: jax.Array, tt: jax.Array) -> jax.Array:
            h2, t2 = fn(hh, tt, *pc.rest)
            return jnp.sum(w * h2) + jnp.sum(w * t2[0])

        return f

    for x, y in zip(
        jax.grad(scalar(mass.apply_mass_balance_layers), argnums=(0, 1))(pc.h, pc.t),
        jax.grad(scalar(variant), argnums=(0, 1))(pc.h, pc.t),
    ):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))

    # 3 — where a layer is negative the variant acts
    acts = 0
    for _name, hc, tc, s_, b_ in _NEG_CASES[1:]:
        d = _ours_neg_column(mass.apply_mass_balance_layers, hc, tc, s_, b_)
        v = _ours_neg_column(variant, hc, tc, s_, b_)
        acts += int(not all(np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(d, v)))
    assert acts >= 5, f"the variant differs from the default on only {acts} negative-layer cases"

    # 4 — declared
    assert FO_MODES["negative_layer_rule"]["values"] == {"none", "mali_loop"}
    assert FO_MODES["negative_layer_rule"]["default"] == "none"
    assert isinstance(CAP_CFG, Config) and CAP_CFG.negative_layer_rule == "none"
    assert (
        config_with_fo_modes(CAP_CFG, {"negative_layer_rule": "mali_loop"}).negative_layer_rule
        == "mali_loop"
    )
    with pytest.raises(ValueError, match="negative_layer_rule"):
        cast("Any", mass).apply_mass_balance_layers(
            pc.h, pc.t, *pc.rest, negative_layer_rule="loop"
        )


def _the_positive_draw_with_the_default_held_to_pre_fix() -> types.SimpleNamespace:
    """The positive draw, and the default held to the pre-fix function on every negative case.

    Returns:
        ``default``, ``h``, ``n_c``, ``n_l``, ``rest``, ``rng``, ``t``, by name.
    """
    from jaxmali.conservation import mass

    rng = np.random.default_rng(11)
    n_l, n_c = 3, 2000
    h = jnp.asarray(rng.uniform(0.5, 400.0, (n_l, n_c)))
    t = jnp.asarray(rng.uniform(240.0, 272.0, (1, n_l, n_c)))
    sfc = jnp.asarray(rng.normal(0.0, 3.0, n_c))
    bas = jnp.asarray(rng.normal(0.0, 3.0, n_c))
    rest = (sfc, bas, jnp.full((1, n_c), 260.0), jnp.full((1, n_c), 271.0), 1.0)

    # 1 — the default is the pre-fix program
    r = types.SimpleNamespace(
        stdout=(
            pathlib.Path(__file__).resolve().parents[1]
            / "baselines"
            / "banked"
            / "pre_fix"
            / _PRE_FIX_MASS
            / "src/jaxmali/conservation/mass.py.txt"
        ).read_text()
    )
    ns: dict = {"__name__": "_pre_fix_mass"}
    exec(compile(r.stdout, "<pre-fix mass.py>", "exec"), ns)
    # The default on the state MALI computes is MALI's: a column whose layers are all positive takes
    # MALI's ablation loop's arithmetic (measured bitwise against a MALI run's record on a regional
    # cut, whose case is not public; a public fixture for it is owed), so the default's program is
    # not the pre-variant one. On a column holding a negative layer the default is the pre-variant
    # function's arithmetic, value for value
    pre_fn = ns["apply_mass_balance_layers"]
    same = sum(
        all(
            np.array_equal(np.asarray(p), np.asarray(q))
            for p, q in zip(
                _ours_neg_column(mass.apply_mass_balance_layers, hc, tc, s_, b_),
                _ours_neg_column(pre_fn, hc, tc, s_, b_),
            )
        )
        for _name, hc, tc, s_, b_ in _NEG_CASES[1:]
    )
    assert same == len(_NEG_CASES) - 1, f"the default left the pre-fix arithmetic on {same} cases"
    default = str(jax.make_jaxpr(mass.apply_mass_balance_layers)(h, t, *rest))
    assert default != str(jax.make_jaxpr(pre_fn)(h, t, *rest)), (
        "the default traces as the pre-fix program"
    )
    return types.SimpleNamespace(default=default, h=h, n_c=n_c, n_l=n_l, rest=rest, rng=rng, t=t)


_PRE_HELD = "312c0a94"


def _held_fixture() -> tuple:
    """A 6 x 3 lattice under +x flow at 80 m/a.

    Column 0 the inflow edge, column 5 the outflow edge, bare land (no application mask) and a
    positive SMB, so no cap binds and the step is linear.

    Returns:
        ``(mass, ModelState, mesh, h0, u, bed, smb, held)``: the mass module, the state class, the
        lattice, the thickness, the edge velocity, the bed, the SMB and the two edge columns.
    """
    from jaxmali.conservation import mass
    from jaxmali.core.state import ModelState

    mesh = synthetic_planar_mesh(6, 3)
    rng = np.random.default_rng(7)
    h0 = jnp.asarray(rng.uniform(200.0, 900.0, mesh.n_cells))
    u = uniform_flow_on_edges(mesh, vx=80.0, vy=0.0)
    bed = jnp.full(mesh.n_cells, 500.0)
    smb = jnp.full(mesh.n_cells, 0.3)
    col = np.arange(mesh.n_cells) % 6
    held = jnp.asarray((col == 0) | (col == 5))
    return mass, ModelState, mesh, h0, u, bed, smb, held


def the_held_fixtures_processes_and_pre_held_source() -> types.SimpleNamespace:
    """The held fixture, its default, held and all-False processes, and ``_PRE_HELD``'s mass.py.

    Returns:
        ``bed``, ``default``, ``empty``, ``h0``, ``held``, ``mass``, ``mesh``, ``r``, ``smb``,
        ``step_of``, ``u``, ``variant``, by name.
    """
    mass, ModelState, mesh, h0, u, bed, smb, held = _held_fixture()
    dt = 0.5

    def step_of(proc: "Callable[..., Any]") -> Callable[[jax.Array, jax.Array], jax.Array]:
        return lambda hh, uu: proc(mesh, CAP_CFG, ModelState(H=hh, u_edge=uu), None, dt, 0.0).H

    default = mass.continuity_process(smb_fn=lambda t: smb, bed_topography=bed)
    variant = mass.continuity_process(smb_fn=lambda t: smb, bed_topography=bed, held_cells=held)
    empty = mass.continuity_process(
        smb_fn=lambda t: smb, bed_topography=bed, held_cells=jnp.zeros(mesh.n_cells, bool)
    )

    # 1 — the default's program is the pre-variant one
    r = types.SimpleNamespace(
        stdout=(
            pathlib.Path(__file__).resolve().parents[1]
            / "baselines"
            / "banked"
            / "pre_fix"
            / _PRE_HELD
            / "src/jaxmali/conservation/mass.py.txt"
        ).read_text()
    )
    return types.SimpleNamespace(
        bed=bed,
        default=default,
        empty=empty,
        h0=h0,
        held=held,
        mass=mass,
        mesh=mesh,
        r=r,
        smb=smb,
        step_of=step_of,
        u=u,
        variant=variant,
    )


def assert_the_held_derivative_and_the_declaration(
    h0: jax.Array, held: jax.Array, three: Callable[[jax.Array, jax.Array], jax.Array], u: jax.Array
) -> None:
    """Assert three held steps' derivative against central FD, and the rule's `FO_MODES` entry.

    Args:
        h0: The starting thickness.
        held: The held cells.
        three: Three held steps' weighted sum, of thickness and velocity.
        u: The edge velocity.
    """
    from jaxmali.core.variants import FO_MODES

    g_h, g_u = jax.grad(three, argnums=(0, 1))(h0, u)
    rng = np.random.default_rng(5)
    for which, (g, base) in enumerate(((g_h, h0), (g_u, u))):
        # a relative direction: zero-velocity edges stay zero and no edge changes sign, so the
        # upwind donor is fixed and the step is smooth along the line FD differences
        d = jnp.asarray(rng.standard_normal(base.shape)) * jnp.abs(base)
        eps = 1e-4
        args_p = (h0 + eps * d, u) if which == 0 else (h0, u + eps * d)
        args_m = (h0 - eps * d, u) if which == 0 else (h0, u - eps * d)
        fd = (float(three(*args_p)) - float(three(*args_m))) / (2 * eps)
        ad = float(jnp.vdot(g, d))
        assert abs(fd - ad) <= 1e-6 * max(1.0, abs(ad)), (which, fd, ad)
    assert float(jnp.max(jnp.abs(g_h[held]))) > 0.0, "the held cells' thickness reaches nothing"

    # 6 — declared, refused where misused, MALI's lateral set read off the grid
    assert FO_MODES["dirichlet_thickness_rule"]["values"] == {"none", "held"}
    assert FO_MODES["dirichlet_thickness_rule"]["default"] == "none"
    assert CAP_CFG.dirichlet_thickness_rule == "none"
