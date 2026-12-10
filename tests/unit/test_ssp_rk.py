"""MALI's SSP Runge-Kutta step (`model.ssp_rk_process`, `conservation.transport.ssp_combine`).

Unit, 0 solves.

Two references the integrator does not supply:

* MALI's own steps (the bank ``mali_ssp_rk``, ``175ca1c47b``): the FCT fixture's mass-balance case
  stepped by ``runge_kutta`` at each of MALI's weight tables, which the model's step reproduces
  from MALI's start, bitwise;
* the schemes' stability polynomials, derived from MALI's weight tables by hand (below): for a
  linear transport ``A = dt L`` an SSP step is ``R(A) h0``, with ``R`` = 1 + z + z²/2 (RK2), + z³/6
  (RK3), + z⁴/48 (the 4-stage RK3). ``A`` is probed from the forward-Euler stage alone, so the stage
  count, the substep weights and the combination weights are all held to MALI's.
"""

import dataclasses
import math
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_fct import assert_step_premises, layered_program, module_with, read_bank

from jaxmali import model as M
from jaxmali.conservation import transport as T
from jaxmali.conservation.energy import temperature_process
from jaxmali.conservation.mass import continuity_process
from jaxmali.core.config import Config, config_from_namelist
from jaxmali.core.coverage import check_coverage
from jaxmali.core.state import ModelState
from jaxmali.mesh.synthetic import synthetic_planar_mesh, uniform_flow_on_edges
from jaxmali.model import SSP_RK_TABLES, ssp_rk_process
from jaxmali.solver.base import velocity_process

if TYPE_CHECKING:
    from typing import Any, TypedDict

    from jaxmali.conservation.transport import FCTGeometry
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Process

    _ComposeFromConfigOptions = TypedDict(
        "_ComposeFromConfigOptions",
        {
            "bed_topography": np.ndarray | jax.Array,
            "mask_adjacency": Any,
            "smb_fn": Callable[[jax.Array], jax.Array] | None,
        },
    )

jax.config.update("jax_enable_x64", True)

_CFG = config_from_namelist(
    "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
    "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
    "config_flowLawExponent = 3.0\n",
    fo_modes={"front_maintenance_smoothing": "none", "bmb_flotation_smoothing": "none"},
)
_FRAC = np.array([0.05, 0.1, 0.15, 0.3, 0.4])


@pytest.fixture(name="rk_bank", scope="module")
def _rk_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict, str]:
    """MALI's SSP-RK steps on the FCT fixture, beside its thermal run (`test_fct.read_bank`).

    Each run's velocity solver is ``'none'``, so no solve runs between its stages; the option is
    left out of the options the model's configuration reads, which refuses it for a run.

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.

    Returns:
        The arrays, each run's options but its velocity solver, and the grid file.
    """
    a, options, grid = read_bank(mali_bank, tmp_path_factory.mktemp("ssp_rk"), "mali_ssp_rk")
    solver = "config_velocity_solver"
    assert {o[solver] for o in options.values()} == {"'none'"}
    return a, {r: {k: v for k, v in o.items() if k != solver} for r, o in options.items()}, grid


def _rk_runs(options: dict) -> list[str]:
    """The bank's runs stepped by ``runge_kutta``.

    Args:
        options: Each run's options.

    Returns:
        The runs.
    """
    return [r for r, o in options.items() if o["config_time_integration"] == "'runge_kutta'"]


def _rk_step(
    bank: tuple, run: str, jit: bool = False, model: types.ModuleType = M
) -> types.SimpleNamespace:
    """The model's SSP-RK step of ``run`` from MALI's start, with each stage's state.

    ``model.ssp_rk_process`` at the run's table, each stage the FCT step's row's composed step
    (`test_fct.layered_program`) at the stage's ``dt``: the thermal column the thermal run's, as
    MALI's column solve runs before the stages (``fe_rk.F:300``), and no solve between the stages,
    the run's velocity solver being ``'none'``. Each stage's layers are formed from its thickness
    and held, as MALI stores them before its advection reads them (``mpas_li_setup.F:684``), and
    the velocity is an argument of the compiled step, as the state's is in production's scan.

    Args:
        bank: The bank's arrays, its runs' options and its grid file.
        run: The run.
        jit: Whether the step is compiled, ``dt`` traced, as production's scan runs it.
        model: The module whose ``ssp_rk_process`` builds the step.

    Returns:
        The thickness and temperature after the step, the start's, each stage's before its
        combination, and the run's table, as ``thickness``, ``temperature``, ``start``,
        ``stages`` and ``table``.
    """
    a, cfg, table = _rk_run(bank, run)
    step, (_layers, u, temp, dt) = layered_program(bank, run)
    frac = a["mesh.layerThicknessFractions"]

    def program(h0: jax.Array, t0: jax.Array, dt_: jax.Array, u_: jax.Array) -> tuple:
        stage_h, stage_t = [], []

        def column(*_: object) -> tuple[dict, None]:
            return {"temperature": t0}, None

        def finish(_mesh: None, _config: Config, state: ModelState, *rest: jax.Array) -> ModelState:
            return state.with_(T=rest[-1])

        def layered_stage(
            _mesh: None,
            _config: Config,
            s: ModelState,
            _controls: None,
            dt_k: jax.Array,
            *_: object,
            step_sources: None,
        ) -> jax.Array:
            assert step_sources is None
            stage_t.append(step(T.held(frac[:, None] * s.H[None, :]), u_, s.T, dt_k)[3])
            return stage_t[-1]

        def stage(
            _mesh: None,
            _config: Config,
            s: ModelState,
            _controls: None,
            dt_k: jax.Array,
            *_: object,
        ) -> ModelState:
            stage_h.append(step(T.held(frac[:, None] * s.H[None, :]), u_, s.T, dt_k)[1])
            return s.with_(H=stage_h[-1])

        process = model.ssp_rk_process(
            thermal=types.SimpleNamespace(
                column=column,
                finish=finish,
                surface_sources=lambda *_: None,
                layered_stage=layered_stage,
            ),
            mass=types.SimpleNamespace(sources=lambda *_: None, stage=stage),
            solver=_identity(),
            layer_fractions=frac,
            order=table[0],
            stages=table[1],
        )
        out = process(None, cfg, ModelState(H=h0, u_edge=u_[0], T=t0, u_layer=u_), None, dt_, 0.0)
        return out.H, out.T, stage_h, stage_t

    h0 = jnp.asarray(a[f"{run}.0.thickness"])
    h, temperature, stage_h, stage_t = (jax.jit(program) if jit else program)(h0, temp, dt, u)
    return types.SimpleNamespace(
        thickness=np.asarray(h),
        temperature=np.asarray(temperature),
        start=(np.asarray(h0), np.asarray(temp)),
        stages=[(np.asarray(x), np.asarray(y)) for x, y in zip(stage_h, stage_t, strict=True)],
        table=table,
    )


def _rk_run(bank: tuple, run: str) -> tuple:
    """Read a run's arrays, configuration and weight table from the bank.

    Args:
        bank: The bank's arrays, its runs' options and its grid file.
        run: The run.

    Returns:
        The bank's arrays, the run's configuration and its table, ``(order, stages)``.
    """
    a, options, _grid = bank
    cfg = config_from_namelist("".join(f"{k} = {v}\n" for k, v in options[run].items()))
    table = (cfg.rk_order, 2 if cfg.rk_order == 2 else cfg.rk3_stages)
    return a, cfg, table


def _rk_misses(bank: tuple, run: str, ours: types.SimpleNamespace) -> tuple[int, int]:
    """The values at which the model's step is not MALI's.

    Args:
        bank: The bank's arrays, its runs' options and its grid file.
        run: The run.
        ours: The model's step (`_rk_step`).

    Returns:
        The thickness values and the temperature values not MALI's, bitwise.
    """
    a = bank[0]
    return (
        int((ours.thickness != a[f"{run}.1.thickness"]).sum()),
        int((ours.temperature != a[f"{run}.1.temperature"].T).sum()),
    )


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_the_SSP_RK_step_is_MALIs_on_its_bank(rk_bank: tuple[dict, dict, str], jit: bool) -> None:
    """The model's SSP-RK step is MALI's, bitwise, at each of MALI's weight tables.

    The bank is MALI's own step of the FCT fixture's mass-balance case (``175ca1c47b``) by
    ``runge_kutta`` at order 2, and at order 3 with 3 and with 4 stages, its velocity solver
    ``'none'`` so each stage transports with the start's velocity. MALI writes no stage, so the
    step's record holds the combination. From MALI's start, through the stages the FCT step's row
    holds to MALI, the model's thickness and temperature are MALI's, bitwise.

    The fixture exercises the combination: each weight MALI's tables combine with, and at each
    combination columns with ice in both, only at the start, only at the stage, and in neither,
    where the temperature is the stage's; the start's temperature differs from the stage's
    wherever they combine.

    Args:
        rk_bank: The bank's arrays, its runs' options and its grid file.
        jit: Whether the step is compiled, ``dt`` traced.
    """
    _a, options, _grid = rk_bank
    misses, tables, weights = {}, set(), set()
    branches = dict.fromkeys(("both", "start", "stage", "neither", "differing"), 0)
    for run in _rk_runs(options):
        ours = _rk_step(rk_bank, run, jit)
        misses[run] = _rk_misses(rk_bank, run, ours)
        tables.add(ours.table)
        h0, t0 = ours.start
        for k in range(1, min(3, ours.table[1])):
            weights.add(SSP_RK_TABLES[ours.table][1][k])
            hk, tk = ours.stages[k]
            branches["both"] += int(((h0 > 0) & (hk > 0)).sum())
            branches["start"] += int(((h0 > 0) & (hk == 0)).sum())
            branches["stage"] += int(((h0 == 0) & (hk > 0)).sum())
            branches["neither"] += int(((h0 == 0) & (hk == 0)).sum())
            branches["differing"] += int(((t0 != tk) & ((h0 > 0) | (hk > 0))[None, :]).sum())
    print(
        f"SSP-RK bank ({'jit' if jit else 'eager'}): values not MALI's (thickness, temperature)"
        f" {misses}; tables {sorted(tables)}, weights combined {sorted(weights)}; columns at the"
        f" combinations {branches}"
    )
    for run in misses:
        assert_step_premises(rk_bank, run)
    assert tables == set(SSP_RK_TABLES)
    assert all(branches.values()), branches
    assert all(m == (0, 0) for m in misses.values()), misses


#: Each mechanism of the step broken: the module changed, and its passages and replacements
_RK_DEFECTS = {
    "the_weights_exchanged": (T, ("w, v = weight, 1.0 - weight", "w, v = 1.0 - weight, weight")),
    "the_temperature_unweighted_by_thickness": (
        T,
        (
            'held(w * t_prev) * lay_prev) + held(held(v * cast("jax.Array", t_stage)) * lay_stage)',
            'held(w * t_prev) * lay) + held(held(v * cast("jax.Array", t_stage)) * lay)',
        ),
    ),
    "the_empty_column_the_starts_temperature": (
        T,
        (
            'jnp.where(pos, lay, 1.0), cast("jax.Array", t_stage))',
            "jnp.where(pos, lay, 1.0), t_prev)",
        ),
    ),
    "the_RK3_weights_exchanged": (
        M,
        ("(1.0, 3.0 / 4.0, 1.0 / 3.0)", "(1.0, 1.0 / 3.0, 3.0 / 4.0)"),
    ),
    "the_last_of_four_stages_combined": (
        M,
        ("            if 0 < k < 3:\n", "            if 0 < k:\n"),
    ),
}


@pytest.mark.parametrize("defect", sorted(_RK_DEFECTS))
def test_the_SSP_RK_row_is_red_on_a_defect(
    rk_bank: tuple[dict, dict, str], defect: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bank row is red on each mechanism of the step broken.

    The combination's weights and its thickness-weighted temperature with the empty column's
    branch (`transport.ssp_combine`, in place of the model's), RK3's table, and the 4-stage RK3's
    last stage left uncombined (in the step's loop).

    Args:
        rk_bank: The bank's arrays, its runs' options and its grid file.
        defect: The mechanism broken.
        monkeypatch: Puts the changed combination in the model's place.
    """
    module, edits = _RK_DEFECTS[defect]
    changed = module_with(module, *edits)
    if module is T:
        monkeypatch.setattr(M, "ssp_combine", changed.ssp_combine)
    model = M if module is T else changed
    misses = {
        run: _rk_misses(rk_bank, run, _rk_step(rk_bank, run, model=model))
        for run in _rk_runs(rk_bank[1])
    }
    print(f"{defect}: values not MALI's (thickness, temperature) {misses}")
    assert any(sum(m) for m in misses.values()), misses


def _rig(n_l: int = len(_FRAC)) -> tuple:
    """Build a grounded slab on the planar mesh, uniform flow, zero sources: a stage linear in H.

    Args:
        n_l: The number of layers.

    Returns:
        The mesh, the state, and the mass and thermal processes.
    """
    mesh = synthetic_planar_mesh(6, 5)
    rng = np.random.default_rng(3)
    h0 = jnp.asarray(rng.uniform(800.0, 1200.0, mesh.n_cells))
    u = uniform_flow_on_edges(mesh, 0.4, 0.15)  # unit spacing: CFL 0.16 at dt 0.4
    state = ModelState(
        H=h0,
        u_edge=u,
        T=jnp.asarray(rng.uniform(250.0, 265.0, (n_l, mesh.n_cells))),
        u_layer=jnp.broadcast_to(u, (n_l, mesh.n_edges)),
    )
    bed = jnp.full(mesh.n_cells, 200.0)

    def zero(t: float) -> jax.Array:
        return jnp.zeros(mesh.n_cells)

    def lay(m: object, s: ModelState, c: object, t: float) -> jax.Array:
        return cast("jax.Array", s.u_layer)

    mass = continuity_process(
        smb_fn=cast("Callable[[jax.Array], jax.Array] | None", zero),
        bed_topography=bed,
        layer_fractions=_FRAC,
        layer_velocity_fn=lay,
    )
    thermal = temperature_process(
        surface_air_temperature=jnp.full(mesh.n_cells, 250.0),
        basal_heat_flux=jnp.full(mesh.n_cells, 0.05),
        layer_fractions=_FRAC,
        layer_velocity_fn=lay,
        smb_fn=zero,
        bed_topography=bed,
    )
    return mesh, state, mass, thermal


def _identity() -> Callable:
    """Build the velocity process that keeps the state's velocity, holding the stage masks.

    Returns:
        The process.
    """
    vel = velocity_process(lambda m, s, c: s.u_edge)
    cast("Any", vel).stage_masks = "none"
    return vel


#: MALI's tables' stability polynomials, z = dt L (derived in the module docstring)
_R = {
    (2, 2): (1.0, 1.0, 1.0 / 2.0),
    (3, 3): (1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0),
    (3, 4): (1.0, 1.0, 1.0 / 2.0, 1.0 / 6.0, 1.0 / 48.0),
}


@pytest.mark.parametrize("scheme", sorted(_R), ids=lambda s: f"rk{s[0]}_{s[1]}stage")
def test_the_RK_step_is_its_schemes_stability_polynomial_on_a_linear_transport(
    scheme: tuple[int, int],
) -> None:
    """Check one SSP step's thickness against its scheme's stability polynomial.

    The thickness after one SSP step against ``R(A) h0``, ``A`` probed from the forward-Euler
    stage at the scheme's substep (``dt`` or ``dt / 2``): the oracle knows MALI's tables only
    through ``R``, which the tables must produce.

    Args:
        scheme: The order and the number of stages.
    """
    r = _polynomial_rig(scheme)
    h0 = np.asarray(r.state.H)
    base = r.stage(h0)
    n = h0.size
    p = np.stack([r.stage(h0 + np.eye(n)[i] * 50.0) - base for i in range(n)], axis=1) / 50.0
    # linear: the probe at h0 reproduces the step at h0, and a second amplitude agrees
    np.testing.assert_allclose(p @ h0, base, rtol=1e-12)
    a = (p - np.eye(n)) / r.sub  # A = dt L
    expect, term = np.zeros(n), h0.copy()
    for c in _R[scheme]:
        expect, term = expect + c * term, a @ term
    rk = ssp_rk_process(
        thermal=r.thermal,
        mass=r.mass,
        solver=_identity(),
        layer_fractions=_FRAC,
        order=r.order,
        stages=r.stages,
    )
    out = rk(r.mesh, _CFG, r.state, None, r.dt, cast("jax.Array", 0.0))
    got = np.asarray(out.H)
    rel = np.max(np.abs(got - expect)) / np.max(np.abs(expect - h0))
    assert rel < 1e-10, rel
    # coverage: the scheme is distinguishable from its neighbours at this dt
    for other in _R:
        if other != scheme and len(_R[other]) != len(_R[scheme]):
            alt, term = np.zeros(n), h0.copy()
            for c in _R[other]:
                alt, term = alt + c * term, a @ term
            assert np.max(np.abs(got - alt)) / np.max(np.abs(expect - h0)) > 1e3 * rel
    assert out.mask_thickness is None


def _polynomial_rig(scheme: tuple[int, int]) -> types.SimpleNamespace:
    """Build the slab, the scheme's substep and the forward-Euler stage at it.

    Args:
        scheme: The order and the number of stages.

    Returns:
        The slab (`_rig`), the step, the order, the stages, the substep and the stage of a
        thickness.
    """
    mesh, state, mass, thermal = _rig()
    dt = 0.4
    order, stages = scheme
    sub = SSP_RK_TABLES[scheme][0][0]
    src = mass.sources(mesh, _CFG, state, None, 0.0)

    def stage(h: np.ndarray) -> np.ndarray:
        return np.asarray(
            mass.stage(mesh, _CFG, state.with_(H=jnp.asarray(h)), None, dt * sub, 0.0, src).H
        )

    return types.SimpleNamespace(
        mesh=mesh,
        state=state,
        mass=mass,
        thermal=thermal,
        dt=dt,
        order=order,
        stages=stages,
        sub=sub,
        stage=stage,
    )


def test_the_RK_stages_solve_on_the_step_starts_masks_after_removing_icebergs() -> None:
    """Check the stages solve on the step start's masks after removing icebergs.

    The solver and the iceberg removal are called after every stage but the last
    (``fe_rk.F:538-560``), in that order, on the stage's state, the solve holding the step's
    start in ``mask_thickness``; a refreshed velocity reaches the next stage.
    """
    mesh, state, mass, thermal = _rig()
    calls = []

    def spy_solver(
        m: "Mesh", _config: Config, s: ModelState, _controls: object, _dt: float, _t: float
    ) -> ModelState:
        calls.append(
            (
                "solve",
                np.asarray(s.H).copy(),
                None if s.mask_thickness is None else np.asarray(s.mask_thickness).copy(),
            )
        )
        u = uniform_flow_on_edges(m, 0.4 + 1e-4 * float(jnp.mean(s.H)), 0.15)
        return s.with_(u_edge=u, u_layer=jnp.broadcast_to(u, cast("jax.Array", s.u_layer).shape))

    def spy_bergs(
        _m: object, _config: Config, s: ModelState, _controls: object, _dt: float, _t: float
    ) -> ModelState:
        calls.append(("bergs", np.asarray(s.H).copy(), None))
        return s

    cast("Any", spy_solver).stage_masks = "held"
    h0 = np.asarray(state.H)
    stepped = {}
    for scheme in sorted(_R):
        calls.clear()
        rk = ssp_rk_process(
            thermal=thermal,
            mass=mass,
            solver=cast("Process", spy_solver),
            layer_fractions=_FRAC,
            order=scheme[0],
            stages=scheme[1],
            remove_icebergs=cast(
                "Process | None",
                spy_bergs,
            ),
        )
        out = stepped[scheme] = rk(mesh, _CFG, state, None, 0.4, cast("jax.Array", 0.0))
        n = scheme[1]
        assert [c[0] for c in calls] == ["bergs", "solve"] * (n - 1), calls
        for b, s in zip(calls[0::2], calls[1::2]):
            np.testing.assert_array_equal(b[1], s[1])
            np.testing.assert_array_equal(s[2], h0)
        assert out.mask_thickness is None
        # a stage's solve sees the stage's thickness, not the start's
        assert not np.array_equal(calls[1][1], h0)
    # the refreshed velocity reaches the next stage: with the identity solver the step differs
    fixed = ssp_rk_process(
        thermal=thermal, mass=mass, solver=_identity(), layer_fractions=_FRAC, order=3, stages=3
    )(mesh, _CFG, state, None, 0.4, cast("jax.Array", 0.0))
    assert not np.array_equal(np.asarray(fixed.H), np.asarray(stepped[(3, 3)].H))


def test_an_RK_stages_FCT_masks_are_the_step_starts() -> None:
    """Check an RK stage's FCT masks are the step start's.

    ``fct_layer_step`` reads its masks at ``state.mask_thickness`` (MALI sets them once a
    step, ``fe_rk.F:333-342``): the dynamic function sees the held thickness, not the stage's.
    """
    seen = []

    def dynamic(s: ModelState) -> jax.Array:
        seen.append(np.asarray(s.H).copy())
        return s.H > 10.0

    scheme = T.FCTScheme(
        geometry=cast("FCTGeometry", None), dynamic_fn=dynamic, order=3, coef_3rd_order=0.25
    )
    h, held = jnp.array([5.0, 20.0]), jnp.array([20.0, 5.0])
    s = ModelState(H=h, u_edge=jnp.zeros(1), mask_thickness=held)
    with pytest.raises((AttributeError, TypeError)):  # no geometry; the masks were read first
        T.fct_layer_step(
            cast("Mesh", None), scheme, s, cast("jax.Array", None), cast("jax.Array", None), 1.0
        )
    np.testing.assert_array_equal(seen[0], np.asarray(held))
    seen.clear()
    with pytest.raises((AttributeError, TypeError)):
        T.fct_layer_step(
            cast("Mesh", None),
            scheme,
            s.with_(mask_thickness=None),
            cast("jax.Array", None),
            cast("jax.Array", None),
            1.0,
        )
    np.testing.assert_array_equal(seen[0], np.asarray(h))


def test_the_RK_steps_gradient_matches_central_differences() -> None:
    """Check the RK step's gradient against central differences.

    d/dH0 and d/dT0 of a weighted sum of one RK3 step's thickness and temperature, AD
    against central FD (f64), through the column solve, the stages and the combination.
    """
    mesh, state, mass, thermal = _rig()
    rk = ssp_rk_process(
        thermal=thermal, mass=mass, solver=_identity(), layer_fractions=_FRAC, order=3, stages=3
    )
    rng = np.random.default_rng(11)
    wh = jnp.asarray(rng.normal(size=mesh.n_cells))
    wt = jnp.asarray(rng.normal(size=state.T.shape))

    def f(h: jax.Array, t: jax.Array) -> jax.Array:
        out = rk(mesh, _CFG, state.with_(H=h, T=t), None, 0.4, cast("jax.Array", 0.0))
        return jnp.sum(wh * out.H) + jnp.sum(wt * cast("jax.Array", out.T))

    gh, gt = jax.grad(f, argnums=(0, 1))(state.H, state.T)
    _assert_the_gradient_is_fd(f, gh, gt, state, rng)


def _assert_the_gradient_is_fd(
    f: Callable, gh: jax.Array, gt: jax.Array, state: ModelState, rng: np.random.Generator
) -> None:
    """Check the gradient along a random direction of each argument against central FD.

    Args:
        f: The weighted sum of a thickness and a temperature.
        gh: Its gradient in the thickness.
        gt: Its gradient in the temperature.
        state: The state differentiated at.
        rng: The generator the directions are drawn from.
    """
    for g, x, eps, which in ((gh, state.H, 1e-3, 0), (gt, state.T, 1e-4, 1)):
        d = jnp.asarray(rng.normal(size=cast("jax.Array", x).shape))
        args: list[Any] = [state.H, state.T]
        args[which] = cast("jax.Array", x) + eps * d
        fp = f(*args)
        args[which] = cast("jax.Array", x) - eps * d
        fm = f(*args)
        fd = (fp - fm) / (2 * eps)
        ad = jnp.sum(g * d)
        assert abs(float(fd - ad)) <= 1e-7 * max(1.0, abs(float(ad))), (which, float(fd), float(ad))
    assert float(jnp.max(jnp.abs(gh))) > 0 and float(jnp.max(jnp.abs(gt))) > 0


def test_the_RK_step_refuses_a_solver_that_does_not_declare_its_stage_masks() -> None:
    """Check the RK step refuses a solver that does not declare its stage masks."""
    mesh, state, mass, thermal = _rig()
    with pytest.raises(NotImplementedError, match="stage_masks"):
        ssp_rk_process(
            thermal=thermal,
            mass=mass,
            solver=velocity_process(lambda m, s, c: s.u_edge),
            layer_fractions=_FRAC,
            order=3,
            stages=3,
        )


def test_the_census_reads_the_integrator_and_refuses_what_it_does_not_build() -> None:
    """Check the census reads the integrator's options and refuses those it does not build."""
    text = (
        "config_time_integration = 'runge_kutta'\nconfig_rk_order = 3\nconfig_rk3_stages = 3\n"
        "config_update_velocity_before_calving = .false.\n"
    )
    check_coverage(text)
    cfg = config_from_namelist(text)
    assert (cfg.time_integration, cfg.rk_order, cfg.rk3_stages) == ("runge_kutta", 3, 3)
    assert config_from_namelist("").time_integration == "forward_euler"
    for bad in (
        "config_update_velocity_before_calving = .true.\n",
        "config_rk_order = 4\n",
        "config_rk3_stages = 5\n",
        "config_time_integration = 'leapfrog'\n",
    ):
        with pytest.raises(NotImplementedError, match="outside the coverage contract"):
            check_coverage(bad)


def test_compose_from_config_builds_the_RK_step_and_refuses_what_it_does_not_build() -> None:
    """Check `compose_from_config` builds the RK step and refuses what it does not build."""
    from jaxmali.mesh.synthetic import synthetic_mask_adjacency
    from jaxmali.model import compose_from_config

    mesh = synthetic_planar_mesh(6, 5)
    bed = np.full(mesh.n_cells, 200.0)

    def zero(t: float) -> jax.Array:
        return jnp.zeros(mesh.n_cells)

    thermal = dict(
        layer_fractions=_FRAC,
        layer_velocity_fn=lambda m, s, c, t: s.u_layer,
        surface_air_temperature=np.full(mesh.n_cells, 250.0),
        basal_heat_flux=np.full(mesh.n_cells, 0.05),
    )
    lines = (
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
        "config_dynamic_thickness = 10.0\nconfig_thermal_solver = 'temperature'\n"
        "config_time_integration = 'runge_kutta'\nconfig_rk_order = 3\n"
    )
    cfg = config_from_namelist(lines + "config_remove_icebergs = .true.\n")
    kw: _ComposeFromConfigOptions = dict(
        bed_topography=bed, smb_fn=cast("Any", zero), mask_adjacency=synthetic_mask_adjacency(mesh)
    )
    procs = compose_from_config(mesh, cfg, solver=_identity(), thermal=thermal, **kw)
    names = [p.__qualname__.split(".")[0] for p in procs]
    assert names == ["velocity_process", "ssp_rk_process", "remove_icebergs_process"], names
    cfg_cold = config_from_namelist(lines.replace("'temperature'", "'none'"))
    with pytest.raises(NotImplementedError, match="a thermal step"):
        compose_from_config(mesh, cfg_cold, solver=_identity(), thermal=None, **kw)
    cfg_r = config_from_namelist(lines + "config_restore_calving_front = .true.\n")
    with pytest.raises(NotImplementedError, match="config_restore_calving_front"):
        compose_from_config(
            mesh,
            cfg_r,
            solver=_identity(),
            thermal=thermal,
            initial_thickness=np.ones(mesh.n_cells),
            **kw,
        )
    with pytest.raises(NotImplementedError, match="stage_masks"):
        compose_from_config(
            mesh, cfg, solver=velocity_process(lambda m, s, c: s.u_edge), thermal=thermal, **kw
        )


def test_the_4_stage_RK3_doubles_the_advective_bound_and_no_other_integrator_does() -> None:
    """Check the 4-stage RK3 doubles the advective bound, and no other integrator does.

    MALI's 4-stage SSP-RK3 takes "a CFL number of 2" (``fe_rk.F:881-886``): the advective
    bound doubles before the CFL fraction, in the adaptive proposal and in the record the
    fixed-dt abort reads (``:1002``). Forward Euler, RK2 and the 3-stage RK3 take it as it is.
    """
    from jaxmali.model import adaptive_dt_unaligned, cfl_bound_s

    mesh, state, _, _ = _rig()
    base = config_from_namelist(
        "config_adaptive_timestep = .true.\nconfig_adaptive_timestep_CFL_fraction = 0.5\n"
        "config_max_adaptive_timestep = 3.0e15\n"
    )
    variant = {
        k: dataclasses.replace(base, time_integration=t, rk_order=o, rk3_stages=n)
        for k, (t, o, n) in {
            "fe": ("forward_euler", 3, 4),
            "rk2": ("runge_kutta", 2, 4),
            "rk3": ("runge_kutta", 3, 3),
            "rk3_4": ("runge_kutta", 3, 4),
        }.items()
    }
    raw = float(cfl_bound_s(mesh, state)[0])
    assert raw < 1.0e10, raw  # the flow moves: the bound is not the no-moving-ice cap
    rec = {k: float(cfl_bound_s(mesh, state, c)[0]) for k, c in variant.items()}
    prop = {k: float(adaptive_dt_unaligned(mesh, state, c)) for k, c in variant.items()}
    assert rec["rk3_4"] == 2.0 * raw and all(rec[k] == raw for k in ("fe", "rk2", "rk3")), rec
    assert prop["rk3_4"] == math.floor(2.0 * raw * 0.5), (prop, raw)
    assert all(prop[k] == math.floor(raw * 0.5) for k in ("fe", "rk2", "rk3")), (prop, raw)


def test_the_RK_steps_face_melt_runs_first_and_the_combination_undoes_it_in_proportion() -> None:
    """Check the face melt runs first, and the combination undoes it in proportion.

    The face melt (``face_melt``, ``fe_rk.F:288``) runs once, before the column solve: the
    column, the held masks and the first stage read its thickness, the combination the step
    START's (``Prev``'s layers, ``prepare_advection``, ``:862``). On a linear transport ``S`` the
    RK3 step is then ``R(A) h0 - S^3 m / 6``: the melt ``m`` is kept in proportion 1/6, undone in
    proportion 5/6. Can FAIL: the melt after the column, the masks held at the start, the
    combination with the melted thickness (which keeps ``R(A) m``), a second melt per stage.
    """
    mesh, state, mass, thermal = _rig()
    n = mesh.n_cells
    m = jnp.zeros(n).at[3].set(30.0).at[7].set(55.0).at[11].set(12.0)
    calls = []

    def melt(
        _msh: object, _config: Config, s: ModelState, _controls: object, _dt: float, _t: float
    ) -> ModelState:
        calls.append(("melt", np.asarray(s.H).copy()))
        return s.with_(H=s.H - m, face_melt_cfl_s=jnp.asarray(1234.0))

    cast("Any", melt).initial_face_melt_cfl_s = 1.0e16
    col = thermal.column

    def column(msh: object, config: Config, s: ModelState, *a: object) -> tuple:
        calls.append(("column", np.asarray(s.H).copy()))
        return col(msh, config, s, *a)

    thermal.column = column  # the process is a closure: its stage halves are attributes

    def spy_solver(
        _msh: object, _config: Config, s: ModelState, _controls: object, _dt: float, _t: float
    ) -> ModelState:
        calls.append(("solve", np.asarray(s.mask_thickness).copy()))
        return s

    cast("Any", spy_solver).stage_masks = "held"
    try:
        rk = ssp_rk_process(
            thermal=thermal,
            mass=mass,
            solver=cast("Process", spy_solver),
            layer_fractions=_FRAC,
            order=3,
            stages=3,
            face_melt=cast("Process | None", melt),
        )
        assert cast("Any", rk).initial_face_melt_cfl_s == 1.0e16
        state1 = state.with_(face_melt_cfl_s=jnp.asarray(1.0e16))
        out = rk(mesh, _CFG, state1, None, 0.4, cast("jax.Array", 0.0))
    finally:
        thermal.column = col
    h0 = np.asarray(state.H)
    assert [c[0] for c in calls] == ["melt", "column", "solve", "solve"], [c[0] for c in calls]
    np.testing.assert_array_equal(calls[0][1], h0)
    np.testing.assert_array_equal(calls[1][1], h0 - np.asarray(m))
    for c in calls[2:]:
        np.testing.assert_array_equal(c[1], h0 - np.asarray(m))
    assert float(cast("jax.Array", out.face_melt_cfl_s)) == 1234.0 and out.mask_thickness is None
    # the proportion: against the step without the melt, on the probed linear stage S = I + A
    plain = ssp_rk_process(
        thermal=thermal, mass=mass, solver=_identity(), layer_fractions=_FRAC, order=3, stages=3
    )(mesh, _CFG, state, None, 0.4, cast("jax.Array", 0.0))
    s_mat = _melted_steps_linear_stage(mass, mesh, state, h0, n)
    _assert_the_melt_is_kept_in_proportion(s_mat, m, plain, out)


def _melted_steps_linear_stage(
    mass: Callable, mesh: object, state: ModelState, h0: np.ndarray, n: int
) -> np.ndarray:
    """Probe the slab's forward-Euler stage at the step's ``dt``, a linear map.

    Args:
        mass: The mass process.
        mesh: The mesh.
        state: The slab's state.
        h0: Its thickness.
        n: Its cell count.

    Returns:
        The stage's matrix.
    """
    src = cast("Any", mass).sources(mesh, _CFG, state, None, 0.0)

    def stage(h: np.ndarray) -> np.ndarray:
        return np.asarray(
            cast("Any", mass)
            .stage(mesh, _CFG, state.with_(H=jnp.asarray(h)), None, 0.4, 0.0, src)
            .H
        )

    base = stage(h0)
    s_mat = np.stack([stage(h0 + np.eye(n)[i] * 50.0) - base for i in range(n)], axis=1) / 50.0
    return s_mat


def _assert_the_melt_is_kept_in_proportion(
    s_mat: np.ndarray, m: jax.Array, plain: ModelState, out: ModelState
) -> None:
    """Check the step keeps the face melt in proportion 1/6 on the linear stage.

    Args:
        s_mat: The stage's matrix.
        m: The face melt.
        plain: The step without the melt.
        out: The step with it.
    """
    kept = s_mat @ s_mat @ s_mat @ np.asarray(m) / 6.0
    got = np.asarray(plain.H) - np.asarray(out.H)
    np.testing.assert_allclose(got, kept, rtol=1e-9, atol=1e-9 * float(np.max(m)))
    assert np.sum(got) < 0.2 * float(np.sum(m))  # 5/6 of the melt undone, not kept


def test_the_RK_PREV_RULE_after_face_melt_REMOVES_what_it_books_and_is_MALIs_without_one() -> None:
    """Check the after-face-melt rule removes what it books, and is MALI's without a face melt.

    Under ``rk_prev_rule = after_face_melt`` the combination reads the face-melted thickness
    (``model.rk_combination_start``), so on the linear stage ``S`` the RK3 step is
    ``R(S) (h0 - m)``: it removes ``R(S) m = (1/3 + S/2 + S^3/6) m``, whose sum is ``m``'s where
    ``S`` conserves mass, against the default's ``S^3 m / 6`` (MALI's, the row above). With no face
    melt, or a face melt that removes nothing, the two rules are one step bitwise. Can FAIL: the
    variant combining with the start (it keeps ``S^3 m / 6``), or moving a step the face melt did
    not touch.
    """
    mesh, state, mass, thermal = _rig()
    n = mesh.n_cells
    m = jnp.zeros(n).at[3].set(30.0).at[7].set(55.0).at[11].set(12.0)
    var = dataclasses.replace(_CFG, rk_prev_rule="after_face_melt")
    assert _CFG.rk_prev_rule == "before_face_melt"

    def melt_of(amount: jax.Array) -> Callable:
        def melt(
            _msh: object, _config: Config, s: ModelState, _controls: object, _dt: float, _t: float
        ) -> ModelState:
            return s.with_(H=s.H - amount, face_melt_cfl_s=jnp.asarray(1234.0))

        cast("Any", melt).initial_face_melt_cfl_s = 1.0e16
        return melt

    def step(cfg: Config, face_melt: Callable | None) -> ModelState:
        rk = ssp_rk_process(
            thermal=thermal,
            mass=mass,
            solver=_identity(),
            layer_fractions=_FRAC,
            order=3,
            stages=3,
            face_melt=face_melt,
        )
        s0 = state if face_melt is None else state.with_(face_melt_cfl_s=jnp.asarray(1.0e16))
        return rk(mesh, cfg, s0, None, 0.4, cast("jax.Array", 0.0))

    for fm in (None, melt_of(jnp.zeros(n))):  # the hard limit: no face melt acts
        a, b = step(_CFG, fm), step(var, fm)
        assert np.array_equal(np.asarray(a.H), np.asarray(b.H)), fm
        assert np.array_equal(np.asarray(a.T), np.asarray(b.T)), fm
    plain = step(_CFG, None)
    out_d, out_v = step(_CFG, melt_of(m)), step(var, melt_of(m))
    s_mat = _rk_prev_linear_stage(mass, mesh, state, n)
    _assert_the_variant_removes_what_it_books(m, s_mat, plain, out_v, out_d)


def _rk_prev_linear_stage(mass: Callable, mesh: object, state: ModelState, n: int) -> np.ndarray:
    """Probe the slab's forward-Euler stage at the step's ``dt``, a linear map.

    Args:
        mass: The mass process.
        mesh: The mesh.
        state: The slab's state.
        n: Its cell count.

    Returns:
        The stage's matrix.
    """
    src = cast("Any", mass).sources(mesh, _CFG, state, None, 0.0)

    def stage(h: np.ndarray) -> np.ndarray:
        return np.asarray(
            cast("Any", mass)
            .stage(mesh, _CFG, state.with_(H=jnp.asarray(h)), None, 0.4, 0.0, src)
            .H
        )

    h0 = np.asarray(state.H)
    base = stage(h0)
    s_mat = np.stack([stage(h0 + np.eye(n)[i] * 50.0) - base for i in range(n)], axis=1) / 50.0
    return s_mat


def _assert_the_variant_removes_what_it_books(
    m: jax.Array, s_mat: np.ndarray, plain: ModelState, out_v: ModelState, out_d: ModelState
) -> None:
    """Check the variant removes ``R(S) m``, the default ``S^3 m / 6``.

    Args:
        m: The face melt.
        s_mat: The stage's matrix.
        plain: The step without a face melt.
        out_v: The variant's step with it.
        out_d: The default's step with it.
    """
    mm = np.asarray(m)
    removed = mm / 3.0 + s_mat @ mm / 2.0 + s_mat @ s_mat @ s_mat @ mm / 6.0
    got_v = np.asarray(plain.H) - np.asarray(out_v.H)
    got_d = np.asarray(plain.H) - np.asarray(out_d.H)
    np.testing.assert_allclose(got_v, removed, rtol=1e-9, atol=1e-9 * float(np.max(mm)))
    np.testing.assert_allclose(got_d, s_mat @ s_mat @ s_mat @ mm / 6.0, rtol=1e-9, atol=1e-7)
    # where the stage conserves (its columns sum to one) the variant removes the face melt's sum
    conserving = bool(np.allclose(s_mat.sum(axis=0), 1.0, rtol=0, atol=1e-12))
    if conserving:
        np.testing.assert_allclose(np.sum(got_v), np.sum(mm), rtol=1e-12)
    assert np.sum(got_v) > 0.8 * float(np.sum(mm)) > 4.0 * np.sum(got_d), (
        np.sum(got_v),
        np.sum(got_d),
        float(np.sum(mm)),
        conserving,
    )


def test_the_face_melt_CFL_bound_enters_the_adaptive_step_as_MALIs_term() -> None:
    """Check the face melt's CFL bound enters the adaptive step as MALI's term.

    ``min(proposed, faceMeltingCFL_fraction * faceMeltingCFLdt)`` under
    ``config_adaptive_timestep_include_face_melting`` with a face melt on (``fe_rk.F:1419-1425``),
    before the floor; inert without one, without the flag, or with no bound carried.
    """
    from jaxmali.model import adaptive_dt_unaligned

    mesh, state, _, _ = _rig()
    base = config_from_namelist(
        "config_adaptive_timestep = .true.\nconfig_adaptive_timestep_CFL_fraction = 0.5\n"
        "config_max_adaptive_timestep = 3.0e15\nconfig_front_mass_bal_grounded = 'uniform'\n"
        "config_adaptive_timestep_faceMeltingCFL_fraction = 0.75\n"
    )
    free = float(adaptive_dt_unaligned(mesh, state, base))
    bound = 0.5 * free
    with_b = state.with_(face_melt_cfl_s=jnp.asarray(bound + 0.3))
    assert float(adaptive_dt_unaligned(mesh, with_b, base)) == math.floor(0.75 * (bound + 0.3))
    loose = state.with_(face_melt_cfl_s=jnp.asarray(1.0e16))
    assert float(adaptive_dt_unaligned(mesh, loose, base)) == free
    off = dataclasses.replace(base, adaptive_include_face_melting=False)
    none = dataclasses.replace(base, front_mass_bal_grounded="none")
    for c in (off, none):
        assert float(adaptive_dt_unaligned(mesh, with_b, c)) == free
    assert float(adaptive_dt_unaligned(mesh, state, base)) == free  # no bound carried
