"""Gates for the composable step and trajectory exposure.

The acceptance criterion is structural: adding a process requires no edit to ``forward``:
temperature, calving and hydrology become additive. Trajectory observation is a design requirement
(final-state-only inversion is rank-deficient), so the observable is caller-supplied.
"""

import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
from composable_step_arms import (
    HARD_FO_MODES,
    cfg_lines,
    check_the_composed_bmb_reaches_the_equation_as_grounded_PLUS_floating,
    check_the_drained_internal_melt_is_booked_the_way_MALI_books_it,
    check_thermal_boundary_field_provenance_is_the_configs,
    composer_rig,
    the_composed_step_without_and_with_accumulation,
    the_depth_reversing_layered_column,
)

from jaxmali.conservation.mass import continuity_process
from jaxmali.core.config import Config, config_from_namelist
from jaxmali.core.controls import Controls
from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.synthetic import (
    synthetic_mask_adjacency,
    synthetic_planar_mesh,
    uniform_flow_on_edges,
)
from jaxmali.model import forward, run
from jaxmali.solver.base import velocity_process

if TYPE_CHECKING:
    from typing import Any

    import jax

    from jaxmali.model import Process

_CFG = config_from_namelist(
    "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
    "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
    "config_flowLawExponent = 3.0\n",
    # these rows assert MALI's boolean semantics: the FO modes pin 'none'
    # through the FO-owned channel, outside the MALI namelist namespace
    fo_modes={"front_maintenance_smoothing": "none", "bmb_flotation_smoothing": "none"},
)


def _setup() -> tuple:
    mesh = synthetic_planar_mesh(6, 5)
    state0 = ModelState(H=jnp.full(mesh.n_cells, 100.0), u_edge=jnp.zeros(mesh.n_edges))
    controls = Controls(smb=jnp.full(mesh.n_cells, 0.5))
    return mesh, state0, controls


def test_composed_step_reproduces_run_bitwise() -> None:
    """The two standard processes reproduce `run`'s loop bitwise: composition adds no numerics."""
    mesh, state0, controls = _setup()

    def vel(m: Mesh, s: ModelState, c: Config) -> jnp.ndarray:
        return uniform_flow_on_edges(m, 10.0, 0.0)

    legacy = run(
        mesh,
        lambda m, s: uniform_flow_on_edges(m, 10.0, 0.0),
        state0,
        smb=controls.smb,
        dt=0.1,
        n_steps=4,
    )
    traj = forward(
        mesh,
        _CFG,
        state0,
        controls,
        (velocity_process(vel), continuity_process()),
        dt=0.1,
        n_steps=4,
    )
    np.testing.assert_array_equal(np.asarray(traj.state.H), np.asarray(legacy.state.H))
    np.testing.assert_array_equal(np.asarray(traj.observed), np.asarray(legacy.volume))


def test_adding_a_process_requires_no_edit() -> None:
    """A third process composes by passing a longer tuple, ``forward`` itself untouched.

    The third process is a toy post-advection extent guard, the front-maintenance shape.
    """
    mesh, state0, controls = _setup()

    def vel(m: Mesh, s: ModelState, c: Config) -> jnp.ndarray:
        return uniform_flow_on_edges(m, 10.0, 0.0)

    def extent_guard(
        m: Mesh, _config: Config, state: ModelState, _c: Controls, _dt: float, _t: "jax.Array"
    ) -> ModelState:
        # the apply_calving_mask shape: project H onto an allowed extent
        return state.with_(H=jnp.where(jnp.arange(m.n_cells) == 0, 0.0, state.H))

    base = forward(
        mesh,
        _CFG,
        state0,
        controls,
        (velocity_process(vel), continuity_process()),
        dt=0.1,
        n_steps=3,
    )
    guarded = forward(
        mesh,
        _CFG,
        state0,
        controls,
        (velocity_process(vel), continuity_process(), extent_guard),
        dt=0.1,
        n_steps=3,
    )
    assert float(guarded.state.H[0]) == 0.0  # the guard applied every step
    assert not np.array_equal(np.asarray(guarded.state.H), np.asarray(base.state.H))


def test_trajectory_observable_is_caller_supplied() -> None:
    """Observation times/quantities belong to the caller.

    A pytree observable (volume and per-cell H) comes back scan-stacked over steps.
    """
    mesh, state0, controls = _setup()

    def vel(m: Mesh, s: ModelState, c: Config) -> jnp.ndarray:
        return uniform_flow_on_edges(m, 10.0, 0.0)

    traj = forward(
        mesh,
        _CFG,
        state0,
        controls,
        (velocity_process(vel), continuity_process()),
        dt=0.1,
        n_steps=5,
        observe=lambda m, s: {"volume": jnp.sum(s.H * m.area_cell), "H": s.H},
    )
    assert traj.observed["volume"].shape == (5,)
    assert traj.observed["H"].shape == (5, mesh.n_cells)
    # the last observation is the final state — no off-by-one
    np.testing.assert_array_equal(np.asarray(traj.observed["H"][-1]), np.asarray(traj.state.H))


def test_smb_t_conservation_exact() -> None:
    """Volume is conserved exactly under a time-varying SMB provider with advection on.

    ``sum(H A)_final == sum(H A)_0 + sum_t dt sum(smb_t A)`` to f64 round-off. The identity also
    pins the provider's time indexing: each step must draw the field of its own epoch, so an
    off-by-one shows up as a conservation violation, not a silent shift.
    """
    from jaxmali.forcing.smb import piecewise_constant_smb

    mesh, state0, _ = _setup()
    controls = Controls()
    rng = np.random.default_rng(7)
    epochs = jnp.asarray([0.0, 0.25, 0.4])
    fields = jnp.asarray(rng.standard_normal((3, mesh.n_cells)))
    smb_fn = piecewise_constant_smb(epochs, fields)

    def vel(m: Mesh, s: ModelState, c: Config) -> jnp.ndarray:
        return uniform_flow_on_edges(m, 10.0, 0.0)

    dt, n_steps = 0.1, 6
    traj = forward(
        mesh,
        _CFG,
        state0,
        controls,
        (velocity_process(vel), continuity_process(smb_fn=smb_fn)),
        dt=dt,
        n_steps=n_steps,
    )
    area = np.asarray(mesh.area_cell)
    expected = float(np.sum(np.asarray(state0.H) * area))
    for k in range(n_steps):
        expected += dt * float(np.sum(np.asarray(smb_fn(k * dt)) * area))
    final = float(np.sum(np.asarray(traj.state.H) * area))
    np.testing.assert_allclose(final, expected, rtol=1e-14)


def test_restart_is_bitwise_and_time_correct(tmp_path: Path) -> None:
    """A run stopped, checkpointed and resumed is the continuous run, bitwise, time included.

    The restart gate's pure-loop half: stop at step k, checkpoint, resume with the continued time
    axis, and the result is bitwise identical to the continuous run. The forcing epoch changes right
    after the restart point, so a resumed run that rewinds time (t0 forgotten) fails loudly rather
    than subtly.

    Args:
        tmp_path: A temporary directory, for the checkpoint.
    """
    from jaxmali.core.state import ModelState as MS
    from jaxmali.forcing.smb import piecewise_constant_smb

    mesh, state0, _ = _setup()
    controls = Controls()
    rng = np.random.default_rng(11)
    smb_fn = piecewise_constant_smb(
        jnp.asarray([0.0, 0.35]), jnp.asarray(rng.standard_normal((2, mesh.n_cells)))
    )

    # u = 1 m/yr keeps the resumed half admissible (checkpointed u_edge is
    # concrete, so the CFL pre-flight sees it; 10 m/yr puts dt=0.1 at 2x the
    # bound, an inadmissible fixture the guard refuses).
    def vel(m: Mesh, s: ModelState, c: Config) -> jnp.ndarray:
        return uniform_flow_on_edges(m, 1.0, 0.0)

    processes = (velocity_process(vel), continuity_process(smb_fn=smb_fn))

    full = forward(mesh, _CFG, state0, controls, processes, dt=0.1, n_steps=6)

    first = forward(mesh, _CFG, state0, controls, processes, dt=0.1, n_steps=3)
    path = str(tmp_path / "checkpoint.npz")
    first.state.save(path)
    resumed = forward(mesh, _CFG, MS.load(path), controls, processes, dt=0.1, n_steps=3, t0=3 * 0.1)
    np.testing.assert_array_equal(np.asarray(resumed.state.H), np.asarray(full.state.H))
    np.testing.assert_array_equal(np.asarray(resumed.state.u_edge), np.asarray(full.state.u_edge))
    np.testing.assert_array_equal(
        np.concatenate([np.asarray(first.observed), np.asarray(resumed.observed)]),
        np.asarray(full.observed),
    )
    # The negative control: rewinding time (t0=0) crosses the wrong forcing
    # epoch and must not reproduce the continuous run.
    rewound = forward(mesh, _CFG, MS.load(path), controls, processes, dt=0.1, n_steps=3)
    assert not np.array_equal(np.asarray(rewound.state.H), np.asarray(full.state.H))


def test_calving_mask_process_matches_mali_semantics() -> None:
    """mask_calving (mpas_li_calving.F).

    Floating + masked -> calved entirely; grounded under the mask keeps its ice; floating outside
    the mask keeps its ice. Flotation is evaluated at the current (post-advection) thickness.
    """
    from jaxmali.parameterizations.front import calving_mask_process

    mesh, _, controls = _setup()
    n = mesh.n_cells
    bed = np.full(n, -500.0)  # deep marine bed: thin ice floats
    bed[2] = 100.0  # cell 2 grounded on land
    h = np.full(n, 100.0)  # 100 m on -500 m bed: floating everywhere marine
    mask = np.zeros(n)
    mask[1] = 1.0  # floating + masked -> calves
    mask[2] = 1.0  # grounded + masked -> keeps its ice

    process = calving_mask_process(mask, bed)
    state = ModelState(H=jnp.asarray(h), u_edge=jnp.zeros(mesh.n_edges))
    out = process(mesh, _CFG, state, controls, 0.1, cast("jax.Array", 0.0))
    assert float(out.H[1]) == 0.0
    assert float(out.H[2]) == 100.0
    assert float(out.H[3]) == 100.0  # floating, unmasked: untouched


# ---- the composition expresses the categories --------------------------


def test_compose_matches_hand_ordering_bitwise() -> None:
    """The category composition and the hand-ordered tuple make the same step, bitwise.

    Compose the same physics both ways (the hand-ordered tuple every call site uses, and the
    category composition, handed deliberately misordered within each category), and one step must
    produce identical output. Identical means every hand-ordered call site orders as MALI does;
    different would mean one composes wrong, a finding, never a tolerance.
    """
    import jax

    from jaxmali.conservation.energy import temperature_process
    from jaxmali.model import compose
    from jaxmali.parameterizations.front import calving_mask_process

    mesh, state0, controls = _setup()
    n_l = 3
    frac = jnp.full(n_l, 1.0 / n_l)
    state0 = state0.with_(T=jnp.full((n_l, mesh.n_cells), 260.0))
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 10.0, 0.0))
    temp = temperature_process(
        surface_air_temperature=jnp.full(mesh.n_cells, 255.0),
        basal_heat_flux=jnp.full(mesh.n_cells, 0.05),
        layer_fractions=frac,
        layer_velocity_fn=lambda m, s, c, t: jnp.broadcast_to(s.u_edge, (n_l, m.n_edges)),
    )
    cont = continuity_process()
    mask = np.ones(mesh.n_cells)
    mask[:2] = 0.0
    calv = calving_mask_process(mask, np.full(mesh.n_cells, -500.0))

    hand = (vel, temp, cont, calv)
    composed = compose(
        solver=vel,
        conservation=(cont, temp),  # misordered on purpose: compose must fix it
        parameterizations=(calv,),
    )
    assert composed == hand, "compose did not reproduce MALI's step order"

    out_hand = forward(mesh, _CFG, state0, controls, hand, dt=0.1, n_steps=1)
    out_comp = forward(mesh, _CFG, state0, controls, composed, dt=0.1, n_steps=1)
    for a, b in zip(jax.tree.leaves(out_hand), jax.tree.leaves(out_comp)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_compose_refuses_undeclared_and_orders_the_front_family() -> None:
    """The ordering contract fails loudly.

    A conservation member without a declared position is refused (never appended); the li_calve_ice
    family comes out in MALI's order regardless of input order, with integrator-side members
    (restore, position None) after the family.
    """
    import pytest

    from jaxmali.model import compose
    from jaxmali.parameterizations.front import (
        calving_mask_process,
        remove_icebergs_process,
        remove_small_islands_process,
        restore_calving_front_process,
    )

    bed = np.full(5, -500.0)
    calv = calving_mask_process(np.ones(5), bed)
    bergs = remove_icebergs_process(bed)
    islands = remove_small_islands_process(bed)
    restore = restore_calving_front_process(np.ones(5), bed)

    ordered = compose(parameterizations=(restore, bergs, calv, islands))
    assert ordered == (calv, islands, bergs, restore)

    def undeclared(
        _mesh: Mesh,
        _config: Config,
        state: ModelState,
        _controls: Controls,
        _dt: float,
        _t: float,
    ) -> ModelState:
        return state

    with pytest.raises(ValueError, match="conservation_position"):
        compose(
            conservation=cast(
                "tuple[Process, ...]",
                (undeclared,),
            )
        )


def test_preflight_cfl_guard_fires_and_passes() -> None:
    """The pre-flight CFL guard refuses a dt past the advective bound; an admissible dt passes.

    A state0 carrying a velocity fast enough that dt exceeds the advective bound refuses loudly,
    mirroring MALI's hard error, and an admissible dt passes; a zero-velocity cold start is vacuous
    by construction (no admissibility information).
    """
    import pytest

    from jaxmali.conservation.transport import advective_cfl_max_dt

    mesh, state0, controls = _setup()
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 10.0, 0.0))
    fast = state0.with_(u_edge=jnp.full(mesh.n_edges, 1.0e4))
    bound = float(advective_cfl_max_dt(mesh, fast.u_edge))
    with pytest.raises(ValueError, match="advective CFL bound"):
        forward(mesh, _CFG, fast, controls, (vel,), dt=bound * 2.0, n_steps=1)
    with pytest.raises(ValueError, match="advective CFL bound"):
        run(mesh, lambda m, s: s.u_edge, fast, jnp.zeros(mesh.n_cells), dt=bound * 2.0, n_steps=1)
    # Admissible dt passes with the same fast state; cold zero-u start passes.
    forward(mesh, _CFG, fast, controls, (vel,), dt=bound * 0.5, n_steps=1)
    forward(mesh, _CFG, state0, controls, (vel,), dt=0.1, n_steps=1)


def test_smb_bmb_split_identity_and_gradients() -> None:
    """The SMB/BMB split's identity rows, and its gradient path split with it.

    Bitwise where the expressions are identical (the toy path's fused add; the control route vs the
    provider route on the MALI path), and FD-vs-adjoint for dJ/dSMB and dJ/dBMB separately
    (independent invertibility is the split's purpose).
    """
    import jax

    fx = _the_split_fixture_with_its_identities_asserted()

    procs = (fx.vel, continuity_process(bed_topography=fx.bed))

    def cost(smb: jnp.ndarray, bmb: jnp.ndarray) -> jnp.ndarray:
        traj = forward(
            fx.mesh, _CFG, fx.state0, Controls(smb=smb, bmb=bmb), procs, dt=0.1, n_steps=4
        )
        return jnp.sum(traj.state.H**2)

    g_smb, g_bmb = jax.grad(cost, argnums=(0, 1))(fx.a, fx.b)
    rng = np.random.default_rng(4)
    for name, grad, argnum in (("SMB", g_smb, 0), ("BMB", g_bmb, 1)):
        d = jnp.asarray(rng.standard_normal(fx.mesh.n_cells))
        eps = 1e-4
        args_p, args_m = [fx.a, fx.b], [fx.a, fx.b]
        args_p[argnum] = args_p[argnum] + eps * d
        args_m[argnum] = args_m[argnum] - eps * d
        fd = (cost(*args_p) - cost(*args_m)) / (2 * eps)
        ad = jnp.vdot(grad, d)
        assert abs(float(ad - fd)) <= 1e-6 * max(abs(float(fd)), 1.0), (
            f"dJ/d{name}: AD {float(ad):.10e} vs FD {float(fd):.10e}"
        )
    # Where the mask is inert the two gradients coincide (both terms enter
    # additively — equality there is correct); at the masked bare-ocean cells
    # they must differ: dJ/dSMB sees the zeroing, dJ/dBMB does not.
    # At the masked cells the two gradients differ: step 1 is masked for SMB
    # only (the freeze-on then builds ice, so later steps apply both terms
    # symmetrically — the missing step-1 contribution is the asymmetry).
    gs, gb = np.asarray(g_smb), np.asarray(g_bmb)
    assert (gs[:2] != gb[:2]).all(), "mask asymmetry invisible to the gradients"
    np.testing.assert_array_equal(gs[2:], gb[2:])


def _the_split_fixture_with_its_identities_asserted() -> types.SimpleNamespace:
    """The split's fixture, its toy-path and MALI-path identities asserted bitwise.

    Returns:
        ``a``, ``b``, ``bed``, ``mesh``, ``state0``, ``vel``, by name.
    """
    mesh, state0, _ = _setup()
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 1.0, 0.0))
    rng = np.random.default_rng(3)
    a = jnp.asarray(0.4 + 0.1 * rng.random(mesh.n_cells))
    b = jnp.asarray(-0.2 * rng.random(mesh.n_cells))  # melt: <= 0
    bed = np.full(mesh.n_cells, 100.0)  # grounded, H>0: caps inert
    # Two bare ocean cells arm the application mask — the physics that makes
    # the two controls genuinely different fields: positive SMB is zeroed
    # there (mpas_li_advection.F:969-981) while BMB is not. The basal term
    # at those cells is positive (freeze-on): a negative one is capped by
    # the empty column and both gradients die at zero — melt on no ice is
    # nothing, correctly.
    bed[:2] = -500.0
    state0 = state0.with_(H=state0.H.at[:2].set(0.0))
    b = b.at[:2].set(0.3)

    # Toy path: the split is the fused net source bitwise (one fused add).
    procs_toy = (vel, continuity_process())
    split = forward(mesh, _CFG, state0, Controls(smb=a, bmb=b), procs_toy, dt=0.1, n_steps=4)
    fused = forward(mesh, _CFG, state0, Controls(smb=a + b), procs_toy, dt=0.1, n_steps=4)
    np.testing.assert_array_equal(np.asarray(split.state.H), np.asarray(fused.state.H))

    # MALI path: the control route reproduces the provider route bitwise (same
    # expressions by construction). Fused-net is not bitwise here: sequential
    # capping (SMB on the column, BMB on the remainder, MALI's own order) is a
    # different fp association ((h+dt*a)+dt*b vs h+dt*(a+b), 1.4e-14 per step,
    # compounded through upwind switching), semantics, not a defect.
    procs_ctl = (vel, continuity_process(bed_topography=bed))
    procs_fn = (vel, continuity_process(bed_topography=bed, bmb_fn=lambda t, s: b))
    via_control = forward(mesh, _CFG, state0, Controls(smb=a, bmb=b), procs_ctl, dt=0.1, n_steps=4)
    via_provider = forward(mesh, _CFG, state0, Controls(smb=a), procs_fn, dt=0.1, n_steps=4)
    np.testing.assert_array_equal(np.asarray(via_control.state.H), np.asarray(via_provider.state.H))
    return types.SimpleNamespace(a=a, b=b, bed=bed, mesh=mesh, state0=state0, vel=vel)


# ---------------------------------------------------------------------------
# the config-driven composer. The Process tuple is the model, so what builds it from a namelist is
# the model definition, and the guarantee is refusal, never a silent no-op: every option the
# composer cannot serve raises naming the option. The production twin of this walk (the real
# production namelist) lives in test_config.py, fidelity tier.
# ---------------------------------------------------------------------------


def test_compose_from_config_builds_the_flagged_membership() -> None:
    """Flags on compose their processes; flags off leave them out.

    Asserted by factory qualname, so the check reads the tuple the caller gets.
    """
    from jaxmali.model import compose_from_config

    mesh, bed, vel, smb = composer_rig()
    cfg_all = config_from_namelist(
        fo_modes=HARD_FO_MODES,
        text=cfg_lines(
            config_remove_icebergs=".true.",
            config_remove_small_islands=".true.",
            config_restore_calving_front=".true.",
            config_apply_calving_mask=".true.",
            config_basal_mass_bal_float="'mismip'",
        ),
    )
    procs = compose_from_config(
        mesh,
        cfg_all,
        solver=vel,
        bed_topography=bed,
        smb_fn=smb,
        calving_mask=np.zeros(mesh.n_cells, dtype=bool),
        initial_thickness=np.full(mesh.n_cells, 100.0),
        mask_adjacency=synthetic_mask_adjacency(mesh),
    )
    names = [p.__qualname__.split(".")[0] for p in procs]
    assert names == [
        "velocity_process",
        "continuity_process",
        "calving_mask_process",  # li_calve_ice order: mask -> islands -> bergs
        "remove_small_islands_process",
        "remove_icebergs_process",
        "restore_calving_front_process",
    ], names

    cfg_min = config_from_namelist(cfg_lines())
    procs_min = compose_from_config(mesh, cfg_min, solver=vel, bed_topography=bed, smb_fn=smb)
    names_min = [p.__qualname__.split(".")[0] for p in procs_min]
    assert names_min == ["velocity_process", "continuity_process"], names_min


def test_compose_from_config_refuses_with_the_option_named() -> None:
    """The guarantee half: an option the composer cannot serve raises naming the option.

    Such an option is a value with no build, or a served value whose data is missing. A composed
    model must never silently no-op what the namelist turned on.
    """
    import pytest

    from jaxmali.model import compose_from_config

    mesh, bed, vel, smb = composer_rig()

    cases = [
        # (namelist overrides, extra composer kwargs, the option the message must name)
        ({}, {"smb_fn": None}, "config_smb_source"),
        (
            {"config_basal_mass_bal_float": "'ismip6'"},
            {},
            "config_basal_mass_bal_float",
        ),
        ({"config_apply_calving_mask": ".true."}, {}, "config_apply_calving_mask"),
        ({"config_restore_calving_front": ".true."}, {}, "config_restore_calving_front"),
        ({"config_thermal_solver": "'temperature'"}, {}, "config_thermal_solver"),
        ({"config_thermal_solver": "'enthalpy'"}, {}, "config_thermal_solver"),
        ({"config_calving": "'von_Mises_stress'"}, {}, "config_calving"),
        (
            {
                "config_restore_calving_front": ".true.",
                "config_restore_calving_front_prevent_retreat": ".true.",
            },
            {"initial_thickness": np.full(mesh.n_cells, 100.0)},
            "config_restore_calving_front_prevent_retreat",
        ),
    ]
    for overrides, extra, option in cases:
        cfg = config_from_namelist(cfg_lines(**overrides))
        kwargs: dict[str, Any] = dict(solver=vel, bed_topography=bed, smb_fn=smb)
        kwargs.update(cast("dict[str, Any]", extra))
        with pytest.raises(NotImplementedError) as exc:
            compose_from_config(mesh, cfg, **kwargs)
        assert option in str(exc.value), f"the refusal for {option} does not name it: {exc.value}"

    # The adjacency datum. Both removals select on `mali_masks`' two-stage dynamic bit, whose
    # demotion stage needs grid adjacency the `Mesh` pytree does not carry. Withholding it must
    # refuse by option name rather than run the superset dynamic set: the near-miss it exists to
    # prevent is hundreds of extra dynamic cells at a production start and MALI's init-removed cells
    # missed.
    #
    # And the positive arm is here too, because a refusal row alone cannot tell "refuses without it"
    # from "refuses always": supplying adjacency composes.
    cfg_rm = config_from_namelist(
        cfg_lines(config_remove_small_islands=".true.", config_remove_icebergs=".true.")
    )
    with pytest.raises(NotImplementedError) as exc:
        compose_from_config(mesh, cfg_rm, solver=vel, bed_topography=bed, smb_fn=smb)
    assert "config_remove_small_islands" in str(exc.value)
    assert "mask_adjacency" in str(exc.value), exc.value
    ok = compose_from_config(
        mesh,
        cfg_rm,
        solver=vel,
        bed_topography=bed,
        smb_fn=smb,
        mask_adjacency=synthetic_mask_adjacency(mesh),
    )
    assert [p.__qualname__.split(".")[0] for p in ok] == [
        "velocity_process",
        "continuity_process",
        "remove_small_islands_process",
        "remove_icebergs_process",
    ]


def test_compose_from_config_refuses_a_thermal_calculate_bmb_override() -> None:
    """The config owns calculate_bmb; a dict override could silently disagree with the namelist."""
    import pytest

    from jaxmali.model import compose_from_config

    mesh, bed, vel, smb = composer_rig()
    cfg = config_from_namelist(cfg_lines(config_thermal_solver="'temperature'"))
    with pytest.raises(ValueError, match="calculate_bmb"):
        compose_from_config(
            mesh,
            cfg,
            solver=vel,
            bed_topography=bed,
            smb_fn=smb,
            thermal={"calculate_bmb": True},
        )


def test_thermal_boundary_field_provenance_is_the_configs() -> None:
    """The boundary fields' source options resolve in energy's own resolver.

    'constant' builds the field from the config's value (supplying it too refuses: the config owns
    it); 'file' demands the field naming its source option; 'lapse' refuses by name (unbuilt).
    """
    check_thermal_boundary_field_provenance_is_the_configs()


def test_the_composed_bmb_reaches_the_equation_as_grounded_PLUS_floating() -> None:
    """The composer's BMB closure delivers grounded plus floating basal melt to the equation.

    When the namelist configures both basal sources, both reach the thickness equation, measured as
    the volume the continuity process actually moves, not as the presence of a factory in a tuple.

    Why this row exists, and why at this layer. The composition chain has four links: the option is
    read (the reader's supported/constrained tables, untriaged keys raise), the process is built
    (each ``*_from_config``'s refusal-by-name contract), the order is right
    (``conservation_position``, undeclared members refused), and the term's value reaches an
    equation. The first three have their own rows; this row holds the fourth. Two kinds of defect
    live in exactly that link: a units factor dropped at the call site (right module, right law,
    correct factory), and a term read and computed every step (``config_thermal_calculate_bmb``
    read, ``thermal_bmb`` computed) and never summed into the source.

    Both are invisible to thickness L2, because that norm is dominated by the cells where the term
    is zero. This row is a volume identity instead, so it cannot be diluted that way.

    The isolation is the point: the continuity process is run alone on a state carrying a known
    ``thermal_bmb``, so what is measured is the composer's closure (``model.py``'s ``bmb_fn``) and
    nothing else: not the thermal solve, not the ordering.

    Negative controls, both directions, each dropping one term and asserted to move the volume by
    exactly that term's own contribution: turning ``config_thermal_calculate_bmb`` off must lose the
    grounded part, and ``config_basal_mass_bal_float = 'none'`` must lose the floating part. A row
    that only asserted "both are present" would pass on a closure that returned either one twice.
    """
    check_the_composed_bmb_reaches_the_equation_as_grounded_PLUS_floating()


def test_the_drained_internal_melt_is_booked_the_way_MALI_books_it() -> None:
    """The composed temperature process books its column solve's grounded and drained melt.

    On thick, warm-based, strain-heated grounded columns, where both basal terms are alive and the
    frictional half of the basal budget moves the grounded melt, the composed process's
    ``thermal_bmb`` is the temperature process's booking (``finish``) of the column solve on the
    row's inputs. That booking is MALI's: ``test_drained_melt``'s
    ``test_the_drained_melt_is_booked_as_MALI_books_it_on_its_bank`` holds it to MALI's
    ``basalMassBal``, the drained melt (m/s) subtracted from the grounded melt (kg m^-2 s^-1) and
    the difference divided by the ice density. The drained term is nonzero where interior ice
    reaches the pressure-melting point, in fast-flowing ice.

    The row is blind to the drained term's size at production scale and to its accumulation;
    ``benchmarks/test_vs_mali.py``'s ``test_grounded_bmb_flux_reproduces_global_stats`` reads them
    on MALI's production run.
    """
    check_the_drained_internal_melt_is_booked_the_way_MALI_books_it()


def test_the_temperature_step_mixes_new_surface_ice_at_MALIS_SURFACE_TRACER() -> None:
    """The composed temperature step blends new surface ice at MALI's surface tracer.

    MALI's advection sets ``surfaceTracers = min(surfaceAirTemperature, 0 degC)``
    (``mpas_li_advection.F:1262``) and applies the mass balance to the layered tracer between the
    per-layer advection and the remap (``:617``, body ``:960-1092``), so accumulation enters the top
    layer at that temperature. The row runs the same step without and with accumulation, on a
    column whose advection is inert, and the step with it is the model's layered mass balance
    (`conservation.mass.apply_mass_balance_layers`) and remap applied to the step without it, new
    ice entering at MALI's surface tracer. ``fct_step``'s bank row holds that blend to MALI's.
    Coverage: the new ice is colder than the column by more than 5 K, and the blend moves the
    column's mean by more than 1e-3 K.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.conservation.mass import apply_mass_balance_layers
    from jaxmali.conservation.transport import vertical_remap

    mix = the_composed_step_without_and_with_accumulation()
    davg_on = (mix.T_on * mix.frac[:, None]).sum(0)

    # the model's layered mass balance and remap on the step without accumulation, new ice at
    # MALI's surface tracer
    acc = mix.acc_rate * mix.dt
    t_surf_new = np.minimum(mix.air, 273.15)
    h2, t2 = apply_mass_balance_layers(
        jnp.asarray(mix.frac[:, None] * mix.H[None, :]),
        jnp.asarray(mix.T_off)[None],
        jnp.full(mix.mesh.n_cells, mix.acc_rate),
        jnp.zeros(mix.mesh.n_cells),
        jnp.asarray(t_surf_new)[None],
        jnp.asarray(mix.T_off[-1])[None],
        mix.dt,
    )
    si = np.concatenate([[0.0], np.cumsum(mix.frac)])
    t_on_model = np.asarray(
        vertical_remap(
            h2, t2, layer_fractions=jnp.asarray(mix.frac), layer_interface_sigma=jnp.asarray(si)
        )[1][0]
    )
    expected = (t_on_model * mix.frac[:, None]).sum(0) - mix.davg_off

    # Coverage asserted before the verdict: the fixture must actually accumulate, and the new ice
    # must be cold enough that the identity is separable from arithmetic noise. Otherwise the row is
    # satisfied by zero.
    assert acc > 0.0, "no accumulation — the row cannot fail on the mixing"
    assert np.all(t_surf_new < mix.davg_off - 5.0), (
        f"new surface ice ({t_surf_new[0]:.2f} K) is not materially colder than the "
        f"column ({mix.davg_off[0]:.2f} K) — the mixing term is degenerate here"
    )
    assert np.abs(expected).min() > 1.0e-3, (
        f"the predicted mixing is only {np.abs(expected).min():.3e} K — too small "
        "for this row to discriminate its presence"
    )

    got = davg_on - mix.davg_off
    print(
        f"\nnew-ice mixing: expected {expected[0]:+.6e} K  got {got[0]:+.6e} K  "
        f"(ratio {got[0] / expected[0]:.4f}; acc {acc} m at {t_surf_new[0]:.2f} K "
        f"into a {mix.davg_off[0]:.2f} K column)"
    )
    np.testing.assert_allclose(mix.T_on, t_on_model, rtol=1.0e-12, atol=0.0)
    # the mean's change is a difference of two means near 263 K: 1e-9 holds its cancellation
    assert np.allclose(got, expected, rtol=1e-9, atol=0.0), (
        f"the composed temperature step moved the column by {got[0]:+.6e} K where the layered "
        f"mass balance at MALI's surface tracer gives {expected[0]:+.6e} K"
    )


def test_the_thermal_resolver_refuses_when_it_cannot_meet_its_mass_balance_obligation() -> None:
    """A supported option whose obligation cannot be met raises, as an unsupported option does.

    The obligation's runtime half. ``config_thermal_solver = 'temperature'`` obligates MALI's
    four-operation tracer path (``core/config.CONFIG_OBLIGATIONS``). Its third operation, the mass
    balance applied to the layered tracer, needs the surface source, and composing without it does
    not fail: it silently runs a three-operation model. That is the 'silently partial' state the
    obligation table exists to make impossible.

    The negative control is the other direction, asserted in the same row: with the source supplied
    the resolver must compose, or the refusal is just a blanket that would also reject a valid
    model.
    """
    import jax.numpy as jnp
    import numpy as np
    import pytest

    from jaxmali.conservation.energy import temperature_process_from_config

    mesh, bed, vel, smb = composer_rig()
    n_layers = 4
    cfg = config_from_namelist(
        fo_modes=HARD_FO_MODES,
        text=cfg_lines(
            config_thermal_solver="'temperature'",
            config_thermal_calculate_bmb=".false.",
        ),
    )
    thermal = dict(
        layer_fractions=np.full(n_layers, 1.0 / n_layers),
        layer_velocity_fn=lambda m, s, c, t: jnp.zeros((n_layers, m.n_edges)),
        surface_air_temperature=np.full(mesh.n_cells, 263.15),
        basal_heat_flux=np.full(mesh.n_cells, 0.05),
    )
    assert cfg.smb_source == "file", (
        f"this fixture runs config_smb_source = {cfg.smb_source!r}; the refusal below "
        "is only owed on the 'file' path and the row cannot fire"
    )
    with pytest.raises(NotImplementedError, match="mass balance to the LAYERED TRACER"):
        temperature_process_from_config(mesh, cfg, thermal=dict(thermal), smb_fn=None)

    # Negative control: supplied, it composes.
    proc = temperature_process_from_config(
        mesh,
        cfg,
        thermal=dict(thermal),
        smb_fn=lambda t: jnp.zeros(mesh.n_cells),
        bed_topography=bed,
    )
    assert proc is not None and proc.__qualname__.split(".")[0] == "temperature_process", (
        "with the source supplied the resolver must compose the temperature process — "
        "a refusal that also rejects a valid model is a blanket, not a contract"
    )


def test_the_composer_arms_malis_per_layer_transport_exactly_where_the_layer_velocities_are() -> (
    None
):
    """The composer arms MALI's per-layer transport exactly where the layer velocities are.

    The wiring's coverage. Per-layer transport in ``continuity_process`` that the composer never
    arms is computed and never applied. This row checks the wiring, not the operator: the operator
    has its own rows in ``test_continuity.py`` and its production oracle in ``test_vs_mali.py``.

    Both directions, because each fails differently:

    * with ``config_thermal_solver = 'temperature'`` and a thermal dict carrying
      ``layer_velocity_fn``, the composed continuity must advect per layer, shown by stepping it on
      a depth-reversing column and requiring it to separate from the depth-averaged form. A composer
      that dropped the arming would agree exactly and this row would be the only thing to notice;
    * with ``'none'`` there are no layer velocities and the composed continuity must be bitwise the
      depth-averaged process, because that configuration's banked results must not move.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.model import compose_from_config

    rev = the_depth_reversing_layered_column()

    def _continuity(procs: tuple) -> Callable[..., ModelState]:
        hits = [p for p in procs if p.__qualname__.split(".")[0] == "continuity_process"]
        assert len(hits) == 1, f"expected one continuity process, got {len(hits)}"
        return hits[0]

    cfg_t = config_from_namelist(
        fo_modes=HARD_FO_MODES,
        text=cfg_lines(
            config_thermal_solver="'temperature'", config_thermal_calculate_bmb=".true."
        ),
    )
    procs_t = compose_from_config(
        rev.mesh,
        cfg_t,
        solver=rev.vel,
        bed_topography=rev.bed,
        smb_fn=rev.smb,
        thermal=dict(
            layer_fractions=rev.frac,
            layer_velocity_fn=lambda m, s, c, t: rev.st.u_layer,
            floating_mask_fn=lambda m, s, c: jnp.zeros(m.n_cells, dtype=bool),
            surface_air_temperature=rev.air_t,
            basal_heat_flux=rev.geo,
        ),
    )
    plain = continuity_process(smb_fn=rev.smb, bed_topography=rev.bed)
    armed_H = np.asarray(_continuity(procs_t)(rev.mesh, cfg_t, rev.st, None, 0.01, 0.0).H)
    plain_H = np.asarray(plain(rev.mesh, cfg_t, rev.st, None, 0.01, cast("jax.Array", 0.0)).H)
    sep = float(np.abs(armed_H - plain_H).max())
    print(f"\ncomposer ARMED per-layer transport: |dH| vs depth-averaged {sep:.4e} m")
    assert sep > 1.0e-6, (
        f"the composed continuity agrees with the depth-averaged form to {sep:.3e} m on "
        "a DEPTH-REVERSING column — compose_from_config is not arming MALI's per-layer "
        "transport, so the fix is computed and never applied"
    )

    # The other direction: no thermal solver, no layer velocities, bitwise the depth-averaged step.
    cfg_n = config_from_namelist(
        fo_modes=HARD_FO_MODES, text=cfg_lines(config_thermal_solver="'none'")
    )
    procs_n = compose_from_config(
        rev.mesh, cfg_n, solver=rev.vel, bed_topography=rev.bed, smb_fn=rev.smb
    )
    st_n = ModelState(H=rev.H, u_edge=rev.u_bar)
    none_H = np.asarray(_continuity(procs_n)(rev.mesh, cfg_n, st_n, None, 0.01, 0.0).H)
    ref_H = np.asarray(plain(rev.mesh, cfg_n, st_n, None, 0.01, cast("jax.Array", 0.0)).H)
    np.testing.assert_array_equal(
        none_H,
        ref_H,
        err_msg=(
            "config_thermal_solver = 'none' composes no layer velocities, so its "
            "continuity step must be BITWISE the depth-averaged one — every banked "
            "velocity-only result depends on that"
        ),
    )
