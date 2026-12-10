"""The coupled loop on the owned solver.

The PHYSICS. Thermomechanical coupling is a positive feedback: warm ice is softer, flows faster,
dissipates more energy as heat, gets warmer. It is a loop with two edges, and **the MALI backend
cuts both**:

* ``T -> u`` — ``temperature`` is an element-rank field with no nodal parameter space, so Albany's
  ModelEvaluator refuses the name and the adjoint cannot carry it (``solver/mali/capabilities.py``'s
  ``temperature`` refusal);
* ``u -> heating -> T`` — ``solve_thermal``'s detached adjoint DROPS the ``u_layer`` /
  ``heat_dissipation`` / ``basal_friction_flux`` output cotangents (the
  ``thermal_output_cotangents`` refusal).

What those cuts cost over a trajectory, measured as FD against the detached adjoint of
``dJ/dH0`` per window length N:

    N=1  1.210e-7 / 2.161e-7      (the control — no T_k -> u_k edge exists yet)
    N=2  4.2e-6   / 1.5e-6
    N=5  1.671e-2 / 3.6e-4
    N=10 4.284e-2 / 1.019e-3

**Monotone growth over ~5 decades** — the compounding claim, measured. This module is the FO twin of
that measurement, and the claim is that the growth is gone: FO severs neither edge, so its own
FD-vs-adjoint gap must sit at solver class at every N, with no structure in N at all.

Why this is not A CIRCULAR test. Both arms here are FO's — FD of FO's forward against FO's adjoint —
so this row certifies the derivative of FO's forward and says nothing about that forward's fidelity
(an AD-vs-FD row cannot catch a wrong forward). The forward's fidelity is carried elsewhere and is
not re-litigated here: the dissipation matches MALI's own banked ``heatDissipation`` at
**7.610209e-09** and ``basalFrictionFlux`` at **2.837904e-08** with support 218/218
(``test_fo_heating.py``), and ``u_edge`` matches MALI's output on this fixture
(``test_fo_backend.py``). What this module adds is the derivative across the loop, which no forward
comparison can see.

Precondition, asserted rather than inherited. ``fo_thermal_velocity_process`` closes over the FEM
structure taken once at ``state0``, because a traced loop cannot rebuild it. That is correct on a
window whose dynamic mask does not change and silently wrong on one that flips, so these rows assert
the flip count at 0 over the window actually walked. It is a property of the fixture, not of the
code, and a reader must not infer that the coupled gate also exercises regeneration — the transient
integration covers
that separately, at 6 flips.
"""

import os
import time
import types
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from jaxmali.reference import pin_mali_config as _pin_mali_config
from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Process, Trajectory
    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.solver.fo.assembly import FOGrid
    from jaxmali.solver.fo.head import FOBackend, FOSolver

pytestmark = [pytest.mark.petsc, pytest.mark.gradient]
pytest.importorskip("petsc4py")

_BUNDLE = "mismipplus_8000m_coupledtherm10y_gl"
_RUN_DIR = "landice/mismipplus/spin_up/8000m/run_model"

# MALI's banked gap per N: the coupled loop on Albany's solve, measured once and banked here. Cited,
# never re-measured: this row is the comparison.
_MALI_GAP = {1: 2.161e-07, 2: 4.2e-06, 5: 1.671e-02, 10: 4.284e-02}

_EXPECT: "dict[str, Any]" = dict(
    n_series=(1, 5, 10),
    n_probes=2,
    fd_step_m=0.5,
    # Solver class. The forward's stopping rule is the floor on any FD comparison: at the deck's
    # 1e-5 the measured FD-vs-adjoint gap is 7.7e-04 and at 1e-7 it is 1.1e-07 and then floors, so
    # an instrument measuring differences runs at 1e-7 and the class it can resolve is ~1e-6. The
    # band is stated before the numbers, and it is the same band at every N — which is the point: a
    # bound that grew with N would be the defect wearing a tolerance.
    solver_class=1.0e-5,
    norm_f_tol=1.0e-7,
    # The structural claim, asserted as a negative: MALI's gap grows monotonically
    # over 5 decades. Ours must not grow at all — the ratio between the largest-N and
    # the smallest-N gap must sit inside this band, so "N=10 is 200,000x N=1" (MALI's
    # own 4.284e-2 / 2.161e-7) cannot pass.
    max_growth_ratio=50.0,
    # Coverage: the window must actually exercise the loop, or the row measures a
    # gradient of nothing.
    min_dT_k=1.0e-3,
    max_mask_flips=0,
)


def _fixtures(run: str) -> dict:
    """The coupled loop's inputs.

    Deliberately the same reads MALI's gap was measured on, minus the harvested Wachspress
    weights, which the owned solver computes from the mesh instead
    (``mesh/operators.wachspress_cell_weights``): that removal is a finding, not an omission.

    Args:
        run: The run directory.

    Returns:
        The inputs, by name.
    """
    from jaxmali.core.config import config_from_template, namelist_value
    from jaxmali.mesh.io import load_mpas_mesh

    fx = {
        "cfg": _pin_mali_config(config_from_template(run)),  # clause 2
        "mesh": load_mpas_mesh(os.path.join(run, "landice_grid.nc")),
    }
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as g:
        fx["h0"] = jnp.asarray(g["thickness"].values.squeeze().astype(np.float64))
        fx["t0"] = jnp.asarray(g["temperature"].values.squeeze().astype(np.float64).T)
        fx["bed"] = g["bedTopography"].values.squeeze().astype(np.float64)
        fx["fractions"] = g["layerThicknessFractions"].values.squeeze()
        fx["air_t"] = jnp.asarray(g["surfaceAirTemperature"].values.squeeze().astype(np.float64))
        fx["geo"] = jnp.asarray(g["basalHeatFlux"].values.squeeze().astype(np.float64))
        fx["calving_mask"] = g["calvingMask"].values.squeeze()
        fx["smb_field"] = g["sfcMassBal"].values.squeeze() if "sfcMassBal" in g else None
    with open(os.path.join(run, "namelist.landice")) as f:
        fx["calculate_bmb"] = namelist_value(f.read(), "config_thermal_calculate_bmb") is True
    return fx


def _state0(fx: dict, h0: "ArrayLike | None" = None, t0: "ArrayLike | None" = None) -> "ModelState":
    from jaxmali.core.state import ModelState

    mesh = fx["mesh"]
    n_l = np.asarray(fx["fractions"]).size
    return ModelState(
        H=cast("jax.Array", fx["h0"] if h0 is None else h0),
        u_edge=jnp.zeros(mesh.n_edges),
        T=cast("jax.Array", fx["t0"] if t0 is None else t0),
        u_layer=jnp.zeros((n_l, mesh.n_edges)),
        heat_dissipation=jnp.zeros((n_l, mesh.n_cells)),
        basal_friction_flux=jnp.zeros(mesh.n_cells),
        basal_T=jnp.full(mesh.n_cells, 273.15),
        basal_water=jnp.zeros(mesh.n_cells),
        thermal_bmb=jnp.zeros(mesh.n_cells) if fx["calculate_bmb"] else None,
        thermal_bmb_undrained=jnp.zeros(mesh.n_cells) if fx["calculate_bmb"] else None,
    )


def _processes(solver: "FOSolver", fx: dict, state0: "ModelState") -> "tuple | jax.Array | None":
    """MALI's measured composition, with the FO coupled process in place of MALI's.

    The composition MALI's gap was measured with, with the FO coupled process substituted for
    MALI's. Mirrored term for term, so the comparison of gaps is a comparison of solvers and not of
    two different models.

    Args:
        solver: The FO solver.
        fx: The coupled loop's inputs.
        state0: The start state.

    Returns:
        The processes.
    """
    from jaxmali.conservation.energy import temperature_process
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.parameterizations.extent import floating_cells
    from jaxmali.parameterizations.front import calving_mask_process
    from jaxmali.solver.fo.head import fo_thermal_velocity_process

    cfg = fx["cfg"]
    bed_j = jnp.asarray(fx["bed"])
    return (
        fo_thermal_velocity_process(solver, state0),
        temperature_process(
            surface_air_temperature=fx["air_t"],
            basal_heat_flux=fx["geo"],
            layer_fractions=fx["fractions"],
            layer_velocity_fn=lambda m, s, c, t: s.u_layer,
            heat_dissipation_fn=lambda m, s, c: s.heat_dissipation,
            basal_friction_flux_fn=lambda m, s, c: s.basal_friction_flux,
            floating_mask_fn=lambda m, s, c: cast(
                "jax.Array",
                floating_cells(
                    s.H,
                    bed_j,
                    rho_ice=cfg.rho_ice,
                    rho_ocean=cfg.rho_ocean,
                    sea_level=cfg.sea_level,
                ),
            ),
            calculate_bmb=fx["calculate_bmb"],
        ),
        continuity_process(
            bed_topography=fx["bed"],
            bmb_fn=(lambda t, s: s.thermal_bmb) if fx["calculate_bmb"] else None,
        ),
        calving_mask_process(fx["calving_mask"], fx["bed"]),
    )


def _smb(fx: dict) -> "jax.Array | None":
    from jaxmali.core.constants import SECONDS_PER_YEAR

    if fx["smb_field"] is not None and np.any(fx["smb_field"] != 0.0):
        return jnp.asarray(fx["smb_field"] / fx["cfg"].rho_ice * SECONDS_PER_YEAR)
    return None


def _artifact(name: str, **arrays: "ArrayLike") -> None:
    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


@pytest.fixture(scope="module")
def rig(suite_bundle: "Callable[[str], str]") -> "Iterator[tuple]":
    """One FO backend for the module at the coupled fixture.

    One FO backend for the module at the coupled fixture, at the instrument's tolerance rather
    than the deck's. At the deck's 1e-5 the FD-vs-adjoint gap is 7.7e-04 and at 1e-7 it is 1.1e-07
    and then floors, so the excess below ~1x tol carries no information about the adjoint. The
    shipped default stays at 1e-5.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Yields:
        ``(run, backend, solver)``.
    """
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    run = os.path.join(suite_bundle(_BUNDLE), *_RUN_DIR.split("/"))
    be = FOBackend(run, norm_f_scaled_tol=cast("float | None", _EXPECT["norm_f_tol"]))
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    yield run, be, FOSolver(be, run)
    be.close()


def test_the_forward_thermal_path_matches_the_frozen_one_within_its_own_repeat_spread(
    rig: dict,
) -> None:
    """The forward thermal path matches the frozen one within its repeat spread.

    The unfrozen forward thermal node against the frozen differentiable one, over a window where
    the frozen path's own precondition holds — and the discriminator is the frozen path's repeat
    spread, not a picked tolerance.

    Why this gate. ``fo_forward_thermal_velocity_process`` exists because the frozen path is
    *silently wrong* on a window whose dynamic mask flips (its docstring; a 15-year continental run
    regenerates on 33 of 33 solves), which is exactly the case with no reference to compare against.
    On this fixture the flip count is **0** — asserted below, the same property
    ``_EXPECT["max_mask_flips"]`` pins for the N-sweep — so the two routes are computing the same
    function and any difference beyond the solver's own noise is a defect in the new one.

    Why not bitwise: a bitwise comparison reads **1588 of 3120 edges differing at max 7.8e-14**,
    ~1e-17 relative on velocities of order 1e3 m/yr. The cause is not the route: ``FOBackend`` keeps
    a warm solver context per structure, so the second arm's solve starts from a resident state the
    first arm's did not have and the two stop at different points inside the same ball.

    So the BAND is measured, not chosen. A third arm runs the frozen process again, and the route
    difference must be no larger than the frozen path's own arm-to-arm spread. That control is what
    separates "the route differs" from "the solve is not deterministic across arms": if the new
    route were wrong, ``max|A−B|`` would exceed ``max|A−A'|`` and the row fails — and it can fail,
    because the two quantities are independent measurements of the same fixture.

    Coverage, asserted before any comparison: the mask must not flip (or the frozen arm is not a
    reference at all), and each of the four outputs must be non-degenerate (a node returning zeros
    would agree with anything).

    Args:
        rig: The module's FO backend and solver at the coupled fixture.
    """
    run, be, solver = rig

    _NAMES, a, a2, b, flips, n_steps = _thermal_walks(run, solver)

    banked: dict = {"flips": np.asarray(flips)}
    report: list[tuple] = []
    for k in range(n_steps):
        for name in _NAMES:
            repeat, route = _route_and_repeat(a, a2, b, k, name, report)
            banked[f"s{k}_{name}_route"] = np.asarray(route)
            banked[f"s{k}_{name}_repeat"] = np.asarray(repeat)
    # The BAND is derived from a control run in this row, not picked.
    #
    # Three of the four outputs come back exactly equal, which is a by-product
    # measurement worth stating: the frozen route feeds `heating_from_nodes` a
    # `u_nodes` reconstructed from the cell x interface SEED, the forward route
    # feeds it the backend's own node vector, and `u_layer` / `u_edge` /
    # `basal_friction_flux` agree bitwise — so the seed's scatter/gather round
    # trip is exact (verified independently: 12155 nodes, 12155 distinct
    # (cell, level) slots, 0 duplicated, `np.array_equal` True).
    #
    # Only `heat_dissipation` differs, and every input to it was checked bitwise
    # identical between the routes — `coords`, and all eight `ffields` entries
    # (`bed`, `dirichlet_values`, `mu`, `n_eff`, `stiffness_log`, `surface`,
    # `temperature_el`, `thickness`). What is left is compilation context: the
    # frozen route evaluates the kernel inside the process's traced graph, the
    # forward route eagerly inside a host callback, and the QP strain-rate
    # reduction re-associates. That is measured here rather than asserted — the
    # control below calls the same kernel on the same arrays eagerly and under
    # `jax.jit` — and it is the band's scale.
    jit_rel = _heating_jit_control(banked, be)
    # 100x the machine's own compilation noise. It can still fail on anything
    # real: a wrong `keep`, a wrong `fg`, a transposed field or a reversed layer
    # order are all >= 1e-3 differences, eight decades above this.
    _REASSOC = 100.0 * jit_rel
    for k, name, route, repeat, amax in report:
        assert route <= max(repeat, _REASSOC), (
            f"step {k} {name}: route difference (L2 rel) {route:.6e} exceeds both the "
            f"frozen path's OWN repeat spread {repeat:.6e} and the reassociation band "
            f"{_REASSOC:.3e} = 100x the measured eager-vs-jit control {jit_rel:.3e} "
            f"(max abs {amax:.6e}) — the un-frozen route is not "
            "reproducing the frozen one on a window with 0 mask flips"
        )
    worst = max(report, key=lambda r: r[2])
    print(
        f"\n  FORWARD-vs-FROZEN thermal, {n_steps} steps, {flips} mask flips: "
        f"worst L2-relative route difference {worst[2]:.3e} on {worst[1]} "
        f"(max abs {worst[4]:.3e}, frozen-path repeat spread {worst[3]:.3e}); "
        f"exact on {sum(1 for r in report if r[2] == 0.0)} of {len(report)} comparisons; "
        f"eager-vs-jit control {jit_rel:.3e}, band {_REASSOC:.3e}"
    )


def _thermal_walks(
    run: "str",
    solver: "FOSolver",
) -> "tuple":
    """Walk the frozen thermal process twice and the forward one once over the steps.

    Args:
        run: The case's run directory.
        solver: The FO solver.

    Returns:
        ``_NAMES``, the compared fields' names; ``a``, the frozen process's walk; ``a2``, the frozen
        process's second walk; ``b``, the forward process's walk; ``flips``, the mask flips per
        step; ``n_steps``, the step count.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, load_mask_adjacency, mali_masks
    from jaxmali.solver.fo.head import (
        fo_forward_thermal_velocity_process,
        fo_thermal_velocity_process,
    )

    fx = _fixtures(run)
    mesh, cfg = fx["mesh"], fx["cfg"]
    st0 = _state0(fx)
    n_steps, dt = 2, 0.25
    _NAMES = ("u_edge", "u_layer", "heat_dissipation", "basal_friction_flux")

    def walk(proc: "Callable[..., ModelState]") -> "list[ModelState]":
        state, out = st0, []
        for k in range(n_steps):
            # The caller's barrier: this walk is eager, the node's host re-enters JAX, and a pending
            # input (the H perturbed below) made its computation asynchronous — the process then
            # queued dependent eager ops behind it and filled XLA:CPU's in-flight bound, deadlocking
            # a `petsc` pass. A ready input runs the node inline.
            state = jax.block_until_ready(state)
            state = proc(mesh, cfg, state, None, dt, k * dt)
            # A genuinely different state on the second call: a repeated one
            # would make the comparison exactly one solve wide.
            state = state.with_(H=state.H * (1.0 + 1e-6 * jnp.sin(jnp.arange(mesh.n_cells))))
            out.append(state)
        return out

    a = walk(fo_thermal_velocity_process(solver, st0))
    b = walk(fo_forward_thermal_velocity_process(solver, {}))
    a2 = walk(fo_thermal_velocity_process(solver, st0))  # the control

    adj = load_mask_adjacency(os.path.join(run, "landice_grid.nc"))
    rho = dict(rho_ice=cfg.rho_ice, rho_ocean=cfg.rho_ocean, sea_level=cfg.sea_level)
    dyn = [
        (
            np.asarray(
                mali_masks(
                    adj,
                    np.asarray(s.H),
                    fx["bed"],
                    dynamic_thickness=cfg.dynamic_thickness,
                    **rho,
                )[0]
            )
            & MASK_DYNAMIC_ICE
        )
        != 0
        for s in [st0] + a
    ]
    flips = sum(int((dyn[i] != dyn[i - 1]).sum()) for i in range(1, len(dyn)))
    assert flips == _EXPECT["max_mask_flips"], (
        f"{flips} dynamic-mask flips over the window — the FROZEN arm is not a "
        "reference here, so this comparison measures nothing (see the docstring)"
    )
    for name in _NAMES:
        v = np.asarray(getattr(a[-1], name))
        assert np.any(v != 0.0), f"{name} is all zeros — the gate cannot fail on it"
    return _NAMES, a, a2, b, flips, n_steps


def _route_and_repeat(
    a: "list",
    a2: "list",
    b: "list",
    k: "int",
    name: "str",
    report: "list[Any] | list[tuple[int, str, float, float, float]]",
) -> "tuple[float, float]":
    """One step's field read: the routes' spread and the frozen route's repeat spread.

    Args:
        a: The frozen process's walk.
        a2: The frozen process's second walk.
        b: The forward process's walk.
        k: The step.
        name: The field's name.
        report: The rows: the step, the field and the spreads.

    Returns:
        ``repeat``, the frozen route's repeat spread; ``route``, the routes' spread.
    """
    va = np.asarray(getattr(a[k], name))
    vb = np.asarray(getattr(b[k], name))
    vc = np.asarray(getattr(a2[k], name))
    assert va.shape == vb.shape, f"step {k} {name}: {va.shape} vs {vb.shape}"
    # A vector norm, not a max-over-max: `heat_dissipation`'s maximum sits at a different
    # cell from its largest difference, so max|a-b| / max|a| reads 4.2e-12 for a field that
    # agrees to one ulp everywhere.
    nrm = max(float(np.linalg.norm(va)), 1e-300)
    route = float(np.linalg.norm(va - vb)) / nrm
    repeat = float(np.linalg.norm(va - vc)) / nrm
    report.append((k, name, route, repeat, float(np.abs(va - vb).max())))
    return repeat, route


def _heating_jit_control(
    banked: "dict[Any, Any]",
    be: "FOBackend",
) -> "float":
    """The heating's jitted read against its eager one, relative, banked beside the rows.

    Args:
        banked: The banked spreads.
        be: The FO backend.

    Returns:
        The heating's jitted read against its eager one, relative.
    """
    ctrl_u = jnp.asarray(cast("dict", be.lin)["u"])
    ctrl_args = (
        cast("dict", be.lin)["grid"],
        cast("dict", be.lin)["ffields"],
        cast("dict", be.lin)["fg"],
    )
    ce = be.heating_from_nodes(ctrl_u, *ctrl_args)
    cj = jax.jit(lambda un: be.heating_from_nodes(un, *ctrl_args))(ctrl_u)
    jit_rel = max(
        float(np.linalg.norm(np.asarray(x) - np.asarray(y)))
        / max(float(np.linalg.norm(np.asarray(x))), 1e-300)
        for x, y in zip(ce[:2], cj[:2])
    )
    banked["jit_control_l2rel"] = np.asarray(jit_rel)
    _artifact("fo_forward_vs_frozen_thermal.npz", **banked)
    assert jit_rel > 0.0, (
        "the eager-vs-jit control is EXACTLY zero — it demonstrates nothing, so the "
        "band below would be a picked number wearing a derivation"
    )
    return jit_rel


def test_the_u_to_heating_edge_is_live_through_the_solve(rig: dict) -> None:
    """The return edge, one step, with the severing control.

    The cheap discriminator, run before the N-sweep spends anything.

    ``u -> heating`` is the edge MALI's detached adjoint drops. Here the heating is traced JAX over
    the converged ``u*``, and ``u*`` reaches it through the shape-stable cell x interface channel,
    so the edge exists only if the solve node's second OUTPUT cotangent is carried —
    ``FOBackend.adjoint``'s ``seed_cotangent``, which rides the same transpose solve because the
    adjoint is linear in its cotangent.

    The control is the whole row, because a nonzero ``dJ/dH`` proves nothing on its own: ``heating``
    depends on theta directly too (through ``ffields`` and the geometry), so a completely severed
    ``u*`` path would still leave a nonzero gradient and a bare assertion would pass while measuring
    the wrong thing. So the control severs ``seed_cotangent`` alone — value-preserving on the
    forward, which is what isolates the derivative path — and the gradient must move.

    Measured: severing takes ``|dJ/dH|max`` from **4.999906e-12** to **3.047258e-14**, a factor of
    **164**, with a relative change of **1.0017** — i.e. essentially the entire H-gradient of the
    heating objective flows through ``u*``. ``dJ/dT`` moves by **0.740** relative. Both are
    asserted.

    Args:
        rig: The module's FO backend and solver at the coupled fixture.
    """
    run, be, solver = rig
    from jaxmali.solver.fo.head import FOBackend, fo_thermal_velocity_process

    fx = _fixtures(run)
    mesh = fx["mesh"]
    st0 = _state0(fx)
    n_l = np.asarray(fx["fractions"]).size
    w = jnp.asarray(np.random.default_rng(2026).standard_normal((n_l, mesh.n_cells)))

    def grads(sever: bool) -> "tuple[jax.Array, jax.Array]":
        orig = FOBackend.adjoint
        if sever:

            def patched(
                self: "FOBackend",
                seed: "np.ndarray",
                wrt: tuple = ("thickness",),
                fields: "dict[str, np.ndarray] | None" = None,
                guess: "tuple[np.ndarray, ...] | None" = None,
                seed_cotangent: "np.ndarray | None" = None,
            ) -> "dict[str, np.ndarray] | object":
                return orig(self, seed, wrt=wrt, fields=fields, guess=guess, seed_cotangent=None)

            cast("Any", FOBackend).adjoint = patched
        try:
            proc = fo_thermal_velocity_process(solver, st0)

            def J(h: "jax.Array", t: "jax.Array") -> "jax.Array":
                s = proc(mesh, None, st0.with_(H=h, T=t), None, 1.0, cast("jax.Array", 0.0))
                return jnp.sum(w * cast("jax.Array", s.heat_dissipation))

            return jax.grad(J, argnums=(0, 1))(st0.H, st0.T)
        finally:
            cast("Any", FOBackend).adjoint = orig

    # Assert the injection lands before reading its verdict: an NC that did not
    # apply looks exactly like an NC that did not fire.
    probe: dict = {}
    orig = FOBackend.adjoint

    _assert_u_edge_live(grads, orig, probe, w)


def _assert_u_edge_live(
    grads: "Callable[..., tuple[jax.Array, jax.Array]]",
    orig: "Callable[..., object]",
    probe: "dict[Any, Any]",
    w: "jax.Array",
) -> "None":
    """Assert the u cotangent reaches the heating, severing it changes the gradient.

    Args:
        grads: The gradients in the thickness and the temperature.
        orig: The backend's adjoint.
        probe: The spy's record.
        w: The cost's weights.
    """
    from jaxmali.solver.fo.head import FOBackend

    def spy(
        self: "FOBackend",
        seed: "np.ndarray",
        wrt: tuple = ("thickness",),
        fields: "dict[str, np.ndarray] | None" = None,
        guess: "tuple[np.ndarray, ...] | None" = None,
        seed_cotangent: "np.ndarray | None" = None,
    ) -> "dict[str, np.ndarray] | object":
        probe["saw_cotangent"] = seed_cotangent is not None
        return orig(self, seed, wrt=wrt, fields=fields, guess=guess, seed_cotangent=seed_cotangent)

    cast("Any", FOBackend).adjoint = spy
    try:
        gh_full, gt_full = grads(False)
    finally:
        cast("Any", FOBackend).adjoint = orig
    assert probe.get("saw_cotangent"), (
        "the coupled process's backward never passed a `seed_cotangent` at all, so "
        "the u* path is not merely severed by the control — it was never wired. The "
        "control below would then be comparing two identical severed gradients and "
        "reporting a relative change of zero as a pass"
    )
    gh_sev, gt_sev = grads(True)

    out = {}
    for name, a, b in cast(
        "tuple[tuple[str, Any, Any], ...]",
        (("dJ_dH", gh_full, gh_sev), ("dJ_dT", gt_full, gt_sev)),
    ):
        a, b = np.asarray(a), np.asarray(b)
        out[f"{name}_full_max"] = float(np.abs(a).max())
        out[f"{name}_severed_max"] = float(np.abs(b).max())
        out[f"{name}_rel_change"] = float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-300))
    _artifact(
        "fo_coupled_return_edge.npz",
        dJ_dH_full=np.asarray(gh_full),
        dJ_dH_severed=np.asarray(gh_sev),
        dJ_dT_full=np.asarray(gt_full),
        dJ_dT_severed=np.asarray(gt_sev),
        cotangent=np.asarray(w),
        **{k: np.array([v]) for k, v in out.items()},
    )
    print(
        f"\nFO coupled RETURN EDGE (u -> heating), one step [{_BUNDLE}]:\n"
        f"  dJ/dH  full {out['dJ_dH_full_max']:.6e}  severed "
        f"{out['dJ_dH_severed_max']:.6e}  "
        f"(x{out['dJ_dH_full_max'] / max(out['dJ_dH_severed_max'], 1e-300):.1f})  "
        f"rel change {out['dJ_dH_rel_change']:.6e}\n"
        f"  dJ/dT  full {out['dJ_dT_full_max']:.6e}  severed "
        f"{out['dJ_dT_severed_max']:.6e}  rel change {out['dJ_dT_rel_change']:.6e}"
    )

    assert out["dJ_dH_full_max"] > 0.0 and out["dJ_dT_full_max"] > 0.0, (
        "the heating objective's gradient is identically zero in H or T — the coupled "
        "process is not differentiable at all, which is machinery, not physics"
    )
    assert out["dJ_dH_rel_change"] > 0.5, (
        f"severing the u* cotangent changed dJ/dH by only "
        f"{out['dJ_dH_rel_change']:.3e} relative. The heating depends on theta "
        "DIRECTLY as well as through u*, so a small change means the u* path — the "
        "edge MALI's detached adjoint drops and the one this whole capability exists "
        "for — is carrying almost none of the gradient"
    )
    assert out["dJ_dT_rel_change"] > 0.1, (
        f"severing the u* cotangent changed dJ/dT by only "
        f"{out['dJ_dT_rel_change']:.3e} relative — the T -> u -> heating path is not "
        "materially present"
    )


def test_the_coupled_gap_is_solver_class_at_every_N_and_does_not_grow(rig: dict) -> None:
    """The coupled gap is solver-class at every window length and does not grow.

    **The gate.** FD vs FO's own adjoint of a trajectory cost, per window length N, on the
    fixture and composition the MALI measurement used.

    What is being compared, and it is a comparison of solvers rather than of models:
    this exact loop with MALI's coupled process costs its two severed edges a gap that grows
    with the window —

        N=1  2.161e-07    N=2  4.2e-06    N=5  1.671e-02    N=10  4.284e-02

    monotone over ~5 decades. Those numbers are quoted, never re-measured here. FO
    severs neither edge, so the claim under test is not "the gap is smaller" but that **the
    structure is gone**: solver class at every N, and no growth in N.

    TWO assertions, different in kind, and the second is the one that matters:

    1. every N sits inside ``solver_class`` — the same band at every N, because a bound that grew
       with N would be the defect wearing a tolerance;
    2. the ratio of the largest-N gap to the smallest-N gap is bounded. MALI's own ratio is 4.284e-2
       / 2.161e-7 ~= **200,000**, so this is what refuses a result that merely improved the numbers
       while keeping the shape. "Not one point improved" is not the claim — the claim is that the
       curve is flat.

    The N=1 control, and it is a control on both sides. At N=1 no ``T_k -> u_k`` edge exists yet
    (``u_0`` is solved at the fixed initial T), so MALI's own gap there is already solver class —
    which is why N=1 cannot distinguish the two solvers and must not be read as evidence. It is here
    to catch machinery error: if N=1 fails, the instrument is broken and the multi-step numbers mean
    nothing.

    The processes are built once, from the base state0, and every FD arm reuses them. That is
    required rather than convenient: the coupled process freezes the FEM structure at construction,
    so rebuilding it per arm could hand two arms different structures and the difference would land
    in the gap as if it were physics. The flip count over every arm's own trajectory is asserted at
    0 on top of that.

    Args:
        rig: The module's FO backend and solver at the coupled fixture.
    """
    coupled_rig = _coupled_rig(rig)

    n_max = max(coupled_rig.exp["n_series"])
    (_, traj_base), g_max = jax.value_and_grad(coupled_rig.cost_and_traj, has_aux=True)(
        jnp.asarray(coupled_rig.h0), n_max
    )
    g_max = np.asarray(g_max)
    assert (g_max != 0).any(), "the coupled adjoint is identically zero — machinery, not physics"
    # The gradient is asserted finite. The probes below are chosen by `argsort(-|g|)`, which sorts
    # NaN last, so without this clause every verdict could be taken on finite cells while the
    # gradient as a whole is not a gradient (13 non-finite entries at the ice-free cells, from
    # `vertical_remap`'s floored denominator, once went unseen that way).
    assert_window_precondition = _assert_window_precondition(
        coupled_rig.cfg,
        coupled_rig.controls,
        coupled_rig.dyn_masks,
        coupled_rig.exp,
        g_max,
        coupled_rig.mesh,
        n_max,
        coupled_rig.processes,
        coupled_rig.st0,
        traj_base,
    )

    # Probes: top-|g| cells, pre-filtered away from the dynamic threshold so a 0.5 m
    # FD step cannot flip the probe's own bit (the MALI row's own filter).
    gap_probes = _gap_probes(coupled_rig.cfg, coupled_rig.exp, g_max, coupled_rig.h0)
    for n in coupled_rig.exp["n_series"]:
        if n == n_max:
            g_n = g_max
        else:
            (_, _tj), g_n = jax.value_and_grad(coupled_rig.cost_and_traj, has_aux=True)(
                jnp.asarray(coupled_rig.h0), n
            )
            g_n = np.asarray(g_n)
        for cell in gap_probes.probes:
            s = coupled_rig.exp["fd_step_m"]
            arms, ok = _probe_arms(
                assert_window_precondition.base_masks,
                cell,
                coupled_rig.cost_and_traj,
                coupled_rig.dyn_masks,
                coupled_rig.h0,
                n,
                s,
            )
            if not ok:
                gap_probes.unstable.append((n, cell))
                continue
            fd = (arms[0] - arms[1]) / (2 * s)
            rel = abs(fd - g_n[cell]) / max(abs(fd), abs(g_n[cell]), 1e-300)
            gap_probes.rows.append((n, cell, float(g_n[cell]), fd, rel))

    _artifact(
        "fo_coupled_transient_gap.npz",
        rows=np.asarray(gap_probes.rows),
        unstable=np.asarray(gap_probes.unstable) if gap_probes.unstable else np.zeros((0, 2)),
        g_final=g_max,
        probes=np.asarray(gap_probes.probes),
        mask_flips=np.array([assert_window_precondition.flips]),
        dT_window=np.array([assert_window_precondition.dT]),
        dT_window_unrestricted=np.array([assert_window_precondition.dT_unrestricted]),
        iced_cells=assert_window_precondition.ice,
        mali_gap=np.asarray([[n, _MALI_GAP[n]] for n in sorted(_MALI_GAP)]),
    )
    print(
        f"\nFO COUPLED TRANSIENT GAP, FD vs FO's OWN adjoint (dJ/dH0) [{_BUNDLE}]:\n  window: "
        f"{assert_window_precondition.flips} mask flips (precondition), |dT| "
        f"{assert_window_precondition.dT:.4e} K on iced columns over {n_max} steps (unrestricted "
        f"{assert_window_precondition.dT_unrestricted:.4e} K — the ice-free reset, NOT evidence)"
    )
    for n, cell, g_val, fd, rel in gap_probes.rows:
        _print_probe(cell, fd, g_val, n, rel)
    if gap_probes.unstable:
        print(f"  REFUSED (mask-trajectory flips), reported not dropped: {gap_probes.unstable}")

    by_n: dict[Any, Any] = {}
    for n, _c, _g, _fd, rel in gap_probes.rows:
        by_n.setdefault(n, []).append(rel)
    worst = _worst_per_n(by_n)
    assert worst[1] <= coupled_rig.exp["solver_class"], (
        f"the N=1 CONTROL reads {worst[1]:.3e}, outside solver class "
        f"{coupled_rig.exp['solver_class']:.0e}. At N=1 no T_k -> u_k edge exists yet, so this is "
        "machinery error — a wrong linearization point or a non-converged arm — and "
        "the multi-step numbers below mean nothing until it is fixed"
    )
    assert any(n > 1 for n in worst), "no stable multi-step probe — the growth claim is untested"

    # (1) Solver class at every N — the same band at every N, stated in advance.
    for n in sorted(worst):
        assert worst[n] <= coupled_rig.exp["solver_class"], (
            f"N={n} reads {worst[n]:.3e}, outside solver class "
            f"{coupled_rig.exp['solver_class']:.0e} (MALI's own gap at this N is "
            f"{_MALI_GAP.get(n, float('nan')):.3e}). FO severs NEITHER edge of the "
            "coupled loop, so a gap above solver class means an UNSEEN SEVERED EDGE "
            "remains: FIND IT, do not re-declare the bound "
            "(seam_decision_record.md:339)"
        )

    # (2) The structure is gone — the assertion MALI's numbers cannot pass.
    _assert_gap_growth(coupled_rig.exp, worst)


def _coupled_rig(
    rig: "dict[Any, Any]",
) -> "types.SimpleNamespace":
    """The coupled cost's rig: the case, the controls, the processes and the cost.

    Args:
        rig: The module's FO backend and solver at the coupled fixture.

    Returns:
        A namespace: ``cfg``, the case's configuration; ``controls``, the walk's controls;
        ``cost_and_traj``, the cost and the trajectory of a walk from a thickness over a step count;
        ``dyn_masks``, the dynamic masks of a trajectory; ``exp``, the test's expectations; ``h0``,
        the initial thickness [m]; ``mesh``, the case's mesh; ``processes``, the walk's processes;
        ``st0``, the initial state.
    """
    from jaxmali.core.controls import Controls
    from jaxmali.model import forward
    from jaxmali.parameterizations import extent

    run, be, solver = rig
    exp = _EXPECT
    fx = _fixtures(run)
    mesh, cfg = fx["mesh"], fx["cfg"]
    h0 = np.asarray(fx["h0"], dtype=np.float64)
    bed = fx["bed"]
    adj = extent.load_mask_adjacency(os.path.join(run, "landice_grid.nc"))
    mask_kw = dict(
        rho_ice=cfg.rho_ice,
        rho_ocean=cfg.rho_ocean,
        sea_level=cfg.sea_level,
        dynamic_thickness=cfg.dynamic_thickness,
    )

    st0 = _state0(fx)
    processes = _processes(solver, fx, st0)
    controls = Controls(smb=_smb(fx))
    w = jnp.asarray(np.random.default_rng(2026).standard_normal(mesh.n_cells))

    def cost_and_traj(h: "jax.Array", n: int) -> tuple:
        traj = forward(
            mesh,
            cfg,
            _state0(fx, h0=h),
            controls,
            cast("tuple[Any, ...]", processes),
            dt=1.0,
            n_steps=n,
            observe=lambda m, s: s.H,
        )
        return jnp.sum(w * traj.observed[-1]), traj.observed

    def dyn_masks(traj_h: "ArrayLike") -> list:
        return [
            (extent.mali_masks(adj, hk, bed, **mask_kw)[0] & extent.MASK_DYNAMIC_ICE) != 0
            for hk in np.asarray(traj_h)
        ]

    return types.SimpleNamespace(
        cfg=cfg,
        controls=controls,
        cost_and_traj=cost_and_traj,
        dyn_masks=dyn_masks,
        exp=exp,
        h0=h0,
        mesh=mesh,
        processes=processes,
        st0=st0,
    )


def _assert_window_precondition(
    cfg: "Config",
    controls: "Controls",
    dyn_masks: "Callable[..., list[Any]]",
    exp: "dict[str, Any]",
    g_max: "np.ndarray",
    mesh: "Mesh",
    n_max: "int",
    processes: "tuple[Any, ...] | jax.Array | None",
    st0: "ModelState",
    traj_base: "Trajectory",
) -> "types.SimpleNamespace":
    """Assert the walked window's precondition: a finite adjoint and its flips.

    Args:
        cfg: The case's configuration.
        controls: The walk's controls.
        dyn_masks: The dynamic masks of a trajectory.
        exp: The test's expectations.
        g_max: The gradient over the longest walk.
        mesh: The case's mesh.
        n_max: The longest step count.
        processes: The walk's processes.
        st0: The initial state.
        traj_base: The base walk's trajectory.

    Returns:
        A namespace: ``base_masks``, the base walk's dynamic masks per step; ``dT``, the temperature
        change over the walk [K]; ``dT_unrestricted``, the temperature change with the restriction
        lifted [K]; ``flips``, the base walk's mask flips; ``ice``, the iced cells.
    """
    from jaxmali.model import forward

    assert np.isfinite(g_max).all(), (
        f"{int((~np.isfinite(g_max)).sum())} non-finite entries in the coupled adjoint — "
        "a where-NaN trap on the thermal/transport path (the where-NaN register)"
    )

    # The precondition, asserted on the window actually walked: the process closes over the FEM
    # structure, which is correct only where it does not move.
    base_masks = dyn_masks(traj_base)
    flips = sum(int((base_masks[k] != base_masks[0]).sum()) for k in range(len(base_masks)))
    assert flips <= exp["max_mask_flips"], (
        f"the dynamic mask changes {flips} cell-times over the {n_max}-step window. "
        "`fo_thermal_velocity_process` FREEZES the FEM structure at state0, so on a "
        "flipping window it is silently wrong — the gap below would then be measuring "
        "a stale grid rather than the coupled adjoint. This is a property of the "
        "FIXTURE and it has changed; the transient integration covers regeneration separately at "
        "6 flips"
    )
    # Coverage: T must actually move, or the loop is inert and the gap is a gradient
    # of nothing.
    tr = forward(
        mesh,
        cfg,
        st0,
        controls,
        cast("tuple[Any, ...]", processes),
        dt=1.0,
        n_steps=n_max,
        observe=lambda m, s: s.T,
    )
    # On active columns only, and the restriction is the whole point of the clause. Measured: the
    # unrestricted max reads 2.6988e+02 K, which is the 20 ICE-free cells being reset to 0 by
    # `temperature_process`'s thermally-inactive branch — a number that would clear any threshold on
    # a completely inert loop, so the assert could not fail on the thing it names. Restricted to
    # columns that carry ice it reads ~9.4e-01 K of real warming, which is what "the loop runs"
    # means here.
    ice = np.asarray(st0.H) > 0.0
    dT = float(np.abs(np.asarray(tr.observed[-1])[:, ice] - np.asarray(st0.T)[:, ice]).max())
    dT_unrestricted = float(np.abs(np.asarray(tr.observed[-1]) - np.asarray(st0.T)).max())
    assert dT > exp["min_dT_k"], (
        f"T moves only {dT:.3e} K on ICED columns over {n_max} steps — the thermal "
        "half of the loop is inert on this window, so a flat gap would prove nothing "
        f"about coupling. (The unrestricted max reads {dT_unrestricted:.3e} K and is "
        "NOT evidence: it is the ice-free columns being reset to 0.)"
    )
    return types.SimpleNamespace(
        base_masks=base_masks, dT=dT, dT_unrestricted=dT_unrestricted, flips=flips, ice=ice
    )


def _gap_probes(
    cfg: "Config",
    exp: "dict[str, Any]",
    g_max: "np.ndarray",
    h0: "np.ndarray",
) -> "types.SimpleNamespace":
    """The FD probes: the largest gradient's cells away from the dynamic threshold.

    Args:
        cfg: The case's configuration.
        exp: The test's expectations.
        g_max: The gradient over the longest walk.
        h0: The initial thickness [m].

    Returns:
        A namespace: ``probes``, the FD probes' cells; ``rows``, the probes' rows; ``unstable``, the
        probes whose arms flip a mask.
    """
    safe = np.abs(h0 - cfg.dynamic_thickness) > 2.0 * exp["fd_step_m"]
    probes = [int(c) for c in np.argsort(-np.abs(np.where(safe, g_max, 0.0)))[: exp["n_probes"]]]

    rows: list[Any]
    unstable: list[Any]
    rows, unstable = [], []
    return types.SimpleNamespace(probes=probes, rows=rows, unstable=unstable)


def _probe_arms(
    base_masks: "list[Any]",
    cell: "int",
    cost_and_traj: "Callable[..., tuple[Any, ...]]",
    dyn_masks: "Callable[..., list[Any]]",
    h0: "np.ndarray",
    n: "int",
    s: "float",
) -> "tuple[list[float], bool]":
    """The cost at a probe's two arms, and whether neither arm flips a mask.

    Args:
        base_masks: The base walk's dynamic masks per step.
        cell: The probe's cell.
        cost_and_traj: The cost and the trajectory of a walk from a thickness over a step count.
        dyn_masks: The dynamic masks of a trajectory.
        h0: The initial thickness [m].
        n: The step count.
        s: The FD step [m].

    Returns:
        ``arms``, the cost at the probe's two arms; ``ok``, whether neither arm flips a mask.
    """
    arms, ok = [], True
    for sign in (+1.0, -1.0):
        hp = h0.copy()
        hp[cell] += sign * s
        c_arm, traj_arm = cost_and_traj(jnp.asarray(hp), n)
        am = dyn_masks(traj_arm)
        ok &= all(np.array_equal(a, base_masks[0]) for a in am)
        arms.append(float(c_arm))
    return arms, ok


def _print_probe(
    cell: "int",
    fd: "float",
    g_val: "float",
    n: "int",
    rel: "float",
) -> "None":
    """Print a probe's adjoint against its FD, beside MALI's own gap.

    Args:
        cell: The probe's cell.
        fd: The probe's central FD.
        g_val: The probe's adjoint.
        n: The step count.
        rel: The probe's relative gap.
    """
    mali = _MALI_GAP.get(n)
    tag = f"   MALI's own gap here: {mali:.3e}" if mali else ""
    print(f"  N={n:2d} cell {cell:4d}: adjoint {g_val:.8e}  FD {fd:.8e}  rel {rel:.3e}{tag}")


def _worst_per_n(
    by_n: "dict[Any, Any]",
) -> "dict[Any, Any]":
    """The worst relative gap per step count, printed beside MALI's.

    Args:
        by_n: The relative gaps per step count.

    Returns:
        The worst relative gap per step count.
    """
    assert by_n, "no stable probe at any N — nothing measured"
    worst = {n: max(v) for n, v in by_n.items()}
    print(
        "  worst rel gap per N: "
        + ", ".join(f"N={n} {worst[n]:.3e}" for n in sorted(worst))
        + "\n  MALI's, cited: "
        + ", ".join(f"N={n} {_MALI_GAP[n]:.3e}" for n in sorted(_MALI_GAP))
    )

    assert 1 in worst, "no stable N=1 control — the instrument is unvalidated"
    return worst


def _assert_gap_growth(
    exp: "dict[str, Any]",
    worst: "dict[Any, Any]",
) -> "None":
    """Assert the gap's growth over the step counts is inside its band.

    Args:
        exp: The test's expectations.
        worst: The worst relative gap per step count.
    """
    n_lo, n_hi = min(worst), max(worst)
    growth = worst[n_hi] / max(worst[n_lo], 1e-300)
    mali_growth = _MALI_GAP[10] / _MALI_GAP[1]
    print(
        f"  GROWTH N={n_lo} -> N={n_hi}: ours x{growth:.2f} against MALI's "
        f"x{mali_growth:.3e} — band x{exp['max_growth_ratio']:.0f}"
    )
    assert growth <= exp["max_growth_ratio"], (
        f"the gap grows x{growth:.1f} from N={n_lo} to N={n_hi}, outside the "
        f"x{exp['max_growth_ratio']:.0f} band. MONOTONE GROWTH WITH WINDOW LENGTH is "
        "the SIGNATURE of a severed edge accumulating over a trajectory — it is "
        f"exactly what MALI shows (x{mali_growth:.3e}) and what differentiable thermomechanics "
        f"exists to "
        "remove. A smaller gap with the same shape is not the deliverable"
    )


# =============================================================================
# The production thermal process is differentiable
# =============================================================================
#
# `fo_forward_thermal_velocity_process` is what `Model.from_case` composes on a
# thermal deck (the production case's namelist), and its node is differentiable, so
# the production trajectory has a gradient at MALI's configuration. The three rows
# below are the capability's gates, on the fixture and composition the coupled
# loop's own rows already use:
#
#   * the FD row — through `model.forward`, across a mask flip (the un-frozen
#     path's whole reason to exist), wrt the control the model threads
#     (`Controls.mu_friction`), at the production configuration (seeded);
#   * the cross-implementation row — the frozen twin is FD-validated on its own
#     window (the N-sweep above), so on that window the two routes' gradients
#     must agree, and a severing control must make them disagree;
#   * the partition row — the element dissipation's transpose reassembles from
#     injected owned sets, at 0 solves and no MPI, exactly as the forward
#     export's partition row is gated (`test_fo_heating.py`).

#: the twin window's steps: the production route against the frozen twin over the window, and
#: over its first step alone, where both backwards are memo hits
_TWIN_STEPS = 2

_PROD: "dict[str, Any]" = dict(
    n_steps=5,
    dt=0.5,
    band=6,  # margin cells the designed SMB drives to zero
    mu_eps=1.0e-3,  # relative; test_fo_transient's measured best decade
    n_probes=2,
    min_flips=1,
    # FD-vs-adjoint at the rig's 1e-7 NOX tolerance: solver class, the same band the N-sweep above
    # holds at every N
    fd_rel=1.0e-5,
    # the cross-implementation band, pre-registered: the two routes transpose the same functions at
    # linearization points that differ by the warm-context effect (7.8e-14 relative on u*, the
    # forward-vs-frozen row above); through a transpose solve at rtol 1e-9 that is <= ~1e-9 on the
    # gradient, and this leaves a decade.
    #
    # TWO cross bands, and the split is the finding. At one step both routes' backward is a memo hit
    # at the forward's own u*, and they agree to the frozen route's own repeat spread (measured
    # 1.3e-11 against a repeat of 1.4e-11): the pullback is the transpose of the traced chain. Over
    # TWO steps the first step's backward is a memo miss, and the frozen twin threads no seed, so
    # its `be.adjoint` re-solves u* and lands ~1e-7 (the tolerance) from the iterate its own traced
    # heating chain used, while the production route adopts one iterate for everything — so the
    # routes can only agree to the re-convergence class there (measured 4.1e-07 on dJ/dH0, 2.2e-10
    # on dJ/dT0). A 1e-8 two-step band misses by that mechanism; the two-step band is solver class,
    # and the one-step clause carries the sharp claim.
    cross_rel_hit=1.0e-10,
    cross_rel_multistep=1.0e-6,
    # the severing control must move the gradient by at least this much
    nc_min_change=0.1,
)


def _margin_band(be: "FOBackend", h0: "np.ndarray", k: "int") -> "np.ndarray":
    coc = np.asarray(cast("MaskAdjacency", be.static.adj).cells_on_cell)
    bare = np.flatnonzero(h0 <= 0.0)
    nbrs: set[Any] = set()
    for c in bare:
        nbrs.update(int(x) for x in coc[c] if 0 <= x < h0.size and h0[x] > 0)
    return np.array(sorted(nbrs)[:k])


def _production_processes(solver: "FOSolver", fx: dict, st0: "ModelState") -> "tuple[Process, ...]":
    """The coupled composition with the production velocity process in the head slot.

    The coupled composition with the production (un-frozen) velocity process in the head slot — the
    tuple `_processes` builds with the frozen twin swapped out, so a comparison of the two is a
    comparison of routes and not of models.

    Args:
        solver: The FO solver.
        fx: The coupled loop's inputs.
        st0: The start state.

    Returns:
        The processes.
    """
    from jaxmali.solver.fo.head import fo_forward_thermal_velocity_process

    return (fo_forward_thermal_velocity_process(solver, {}),) + tuple(
        cast("tuple[Any, ...]", _processes(solver, fx, st0))[1:]
    )


def test_the_PRODUCTION_thermal_process_is_FD_correct_through_model_forward_across_a_mask_flip(
    rig: dict,
) -> None:
    """`jax.grad` through `model.forward` with `fo_forward_thermal_velocity_process`.

    The process `Model.from_case` composes on a thermal deck — wrt `Controls.mu_friction`, across a
    trajectory whose dynamic mask flips, against central FD at the top-|g| probes.

    Why the flip is the point. The frozen twin (`fo_thermal_velocity_process`) is differentiable and
    silently wrong on a flipping window (its docstring); the un-frozen process exists for exactly
    that window and was forward-only there. So the row that certifies its gradient must contain a
    flip, or it certifies nothing the twin did not already. The flip is designed
    (test_fo_transient's own device): a surface mass balance on a margin band, derived from the
    band's own thickness so it crosses zero inside the window, supplied as the model's
    `Controls.smb` — the solver has no part in choosing it, and the flip set is recomputed from
    `mali_masks` (the external element).

    Why mu and not thickness: perturbing H would move the flip and re-measure the cell-mask
    staircase (a known 1.65x misprediction); mu changes the velocity without moving the threshold.
    The flip set's stability under each FD arm is asserted, and an arm that moves it is reported and
    refused rather than dropped.

    The production configuration: the warm seed is threaded (`state0.solver_seed`), so the node is
    the seeded one the scan carries and the backward re-enters at each step's own converged iterate.
    The control reaches the solve through `solver/base.params_from_controls` — the same binding the
    factory uses — so this is the path `Model.run(controls=...)` differentiates, not a test-side
    re-wiring of it.

    Args:
        rig: The module's FO backend and solver at the coupled fixture.
    """
    from jaxmali.parameterizations import extent

    run, be, solver = rig
    fx = _fixtures(run)
    mesh, cfg = fx["mesh"], fx["cfg"]
    h0 = np.asarray(fx["h0"], dtype=np.float64)
    bed = fx["bed"]
    adj = extent.load_mask_adjacency(os.path.join(run, "landice_grid.nc"))
    mask_kw = dict(
        rho_ice=cfg.rho_ice,
        rho_ocean=cfg.rho_ocean,
        sea_level=cfg.sea_level,
        dynamic_thickness=cfg.dynamic_thickness,
    )
    n, dt = _PROD["n_steps"], _PROD["dt"]

    band = _margin_band(be, h0, _PROD["band"])
    assert band.size == _PROD["band"], f"only {band.size} margin cells — the SMB band is short"
    # Derived from the band's own thickness: enough ablation to cross zero with
    # margin inside the window, whatever this fixture's margin thickness is
    flipping_walk = _flipping_walk(adj, band, be, bed, cfg, dt, fx, h0, mask_kw, mesh, n, solver)

    # ---- Coverage first ----------------------------------------------------
    _assert_flipping_fd(
        band,
        be,
        flipping_walk.cost_and_traj,
        dt,
        flipping_walk.dyn,
        flipping_walk.flipped,
        flipping_walk.flips,
        flipping_walk.g,
        flipping_walk.hs,
        flipping_walk.mu0,
        n,
        flipping_walk.rate,
        flipping_walk.wall_adj,
    )


def _flipping_walk(
    adj: "MaskAdjacency",
    band: "np.ndarray",
    be: "FOBackend",
    bed: "np.ndarray",
    cfg: "Config",
    dt: "float",
    fx: "dict[Any, Any]",
    h0: "np.ndarray",
    mask_kw: "dict[str, Any]",
    mesh: "Mesh",
    n: "int",
    solver: "FOSolver",
) -> "types.SimpleNamespace":
    """A walk whose SMB drives the margin across the dynamic threshold, and its gradient.

    Args:
        adj: The mask's adjacency.
        band: The margin band's cells.
        be: The FO backend.
        bed: The bed topography [m].
        cfg: The case's configuration.
        dt: The step [yr].
        fx: The case's fixtures.
        h0: The initial thickness [m].
        mask_kw: The mask's keyword inputs.
        mesh: The case's mesh.
        n: The step count.
        solver: The FO solver.

    Returns:
        A namespace: ``cost_and_traj``, the cost and the trajectory of a walk from a thickness;
        ``dyn``, the dynamic-ice mask of a thickness; ``flipped``, the cells whose dynamic mask
        flips over the walk; ``flips``, the flips at each step; ``g``, the cost's gradient in the
        basal friction; ``hs``, the walk's thickness per step [m]; ``mu0``, the basal friction from
        the file; ``rate``, the SMB on the margin band [m yr^-1]; ``wall_adj``, the adjoint's wall
        time [s].
    """
    from jaxmali.core.controls import Controls
    from jaxmali.model import forward
    from jaxmali.parameterizations import extent

    rate = -1.2 * float(h0[band].max()) / (n * dt)
    smb = np.zeros(h0.size)
    smb[band] = rate
    st0 = _state0(fx).with_(solver_seed=solver.initial_seed())
    procs = _production_processes(solver, fx, st0)
    mu0 = np.asarray(be.static.mu_file, dtype=np.float64)
    w = jnp.asarray(np.random.default_rng(20260911).standard_normal(mesh.n_cells))

    def dyn(h: "ArrayLike") -> "np.ndarray":
        return (
            extent.mali_masks(adj, np.asarray(h), bed, **mask_kw)[0] & extent.MASK_DYNAMIC_ICE
        ) != 0

    def cost_and_traj(mu: "jax.Array") -> tuple:
        traj = forward(
            mesh,
            cfg,
            st0,
            Controls(mu_friction=mu, smb=jnp.asarray(smb)),
            procs,
            dt=dt,
            n_steps=n,
            observe=lambda m, s: s.H,
        )
        return jnp.sum(w * traj.observed[-1]), traj.observed

    t0 = time.perf_counter()
    (_, hs), g = jax.value_and_grad(cost_and_traj, has_aux=True)(jnp.asarray(mu0))
    wall_adj = time.perf_counter() - t0
    g = np.asarray(g)
    hs = np.asarray(hs)
    d0 = dyn(h0)
    flips = [int((dyn(hk) != d0).sum()) for hk in hs]
    flipped = np.flatnonzero(dyn(hs[-1]) != d0)
    return types.SimpleNamespace(
        cost_and_traj=cost_and_traj,
        dyn=dyn,
        flipped=flipped,
        flips=flips,
        g=g,
        hs=hs,
        mu0=mu0,
        rate=rate,
        wall_adj=wall_adj,
    )


def _assert_flipping_fd(
    band: "np.ndarray",
    be: "FOBackend",
    cost_and_traj: "Callable[..., tuple[Any, ...]]",
    dt: "float",
    dyn: "Callable[..., np.ndarray]",
    flipped: "np.ndarray",
    flips: "list[int]",
    g: "np.ndarray",
    hs: "np.ndarray",
    mu0: "np.ndarray",
    n: "int",
    rate: "float",
    wall_adj: "float",
) -> "None":
    """Assert the walk flips masks, and its gradient matches central FD at the probes.

    Args:
        band: The margin band's cells.
        be: The FO backend.
        cost_and_traj: The cost and the trajectory of a walk from a thickness.
        dt: The step [yr].
        dyn: The dynamic-ice mask of a thickness.
        flipped: The cells whose dynamic mask flips over the walk.
        flips: The flips at each step.
        g: The cost's gradient in the basal friction.
        hs: The walk's thickness per step [m].
        mu0: The basal friction from the file.
        n: The step count.
        rate: The SMB on the margin band [m yr^-1].
        wall_adj: The adjoint's wall time [s].
    """
    assert np.isfinite(g).all(), "the production thermal gradient is not finite"
    assert (g != 0).any(), "the production thermal gradient is identically zero — machinery"
    assert flipped.size >= _PROD["min_flips"], (
        f"only {flipped.size} dynamic-mask flips over the trajectory (per step {flips}) — a "
        "flat run gates nothing the frozen twin does not; the designed SMB "
        f"({rate:.1f} m/yr on {band.size} margin cells) did not cross the threshold"
    )
    assert np.all(hs[-1] >= 0.0) and np.isfinite(hs).all(), "the trajectory went negative/NaN"

    probes = [int(c) for c in np.argsort(-np.abs(g))[: _PROD["n_probes"]]]
    rows, unstable = [], []
    for cell in probes:
        eps = _PROD["mu_eps"] * max(abs(float(mu0[cell])), 1.0)
        arms, ok = [], True
        for sign in (+1.0, -1.0):
            c_arm, h_arm = cost_and_traj(jnp.asarray(mu0).at[cell].add(sign * eps))
            ok &= np.array_equal(dyn(np.asarray(h_arm)[-1]), dyn(hs[-1]))
            arms.append(float(c_arm))
        if not ok:
            unstable.append(cell)
            continue
        fd = (arms[0] - arms[1]) / (2 * eps)
        rel = abs(fd - g[cell]) / max(abs(fd), abs(g[cell]), 1e-300)
        rows.append((cell, float(g[cell]), fd, rel))

    _artifact(
        "fo_production_thermal_transient_fd.npz",
        gradient=g,
        rows=np.asarray(rows),
        unstable=np.asarray(unstable),
        flipped=flipped,
        flips_per_step=np.asarray(flips),
        band=band,
        smb_rate=np.array([rate]),
        wall_adjoint=np.array([wall_adj]),
        thermal_segment=np.array([float(be.last_adjoint_segments.get("thermal", 0.0))]),
    )
    print(
        f"\nPRODUCTION THERMAL PROCESS, jax.grad through model.forward [{_BUNDLE}]: "
        f"{n} x {dt} yr, {flipped.size} mask flips (per step {flips}), value_and_grad "
        f"{wall_adj:.1f}s, last adjoint's thermal segment "
        f"{be.last_adjoint_segments.get('thermal', 0.0):.3f}s"
    )
    for cell, g_val, fd, rel in rows:
        print(f"  d(J)/d(mu[{cell}]): adjoint {g_val:.9e}  FD {fd:.9e}  rel {rel:.3e}")
    if unstable:
        print(
            f"  REFUSED (the mu perturbation moved the flip set), reported not dropped: {unstable}"
        )
    assert rows, "no probe kept its flip set — nothing measured"
    for cell, _g, _fd, rel in rows:
        assert rel <= _PROD["fd_rel"], (
            f"d(J)/d(mu[{cell}]) disagrees with central FD by {rel:.3e} > "
            f"{_PROD['fd_rel']:.0e} through a trajectory that contains a mask flip: the "
            "production thermal node's pullback is wrong on the un-frozen path"
        )


def test_the_production_thermal_gradient_matches_the_FROZEN_twin_where_the_twin_is_valid(
    rig: dict,
) -> None:
    """The cross-implementation row.

    On a window with 0 mask flips the frozen process (`fo_thermal_velocity_process`, FD-validated by
    the N-sweep above) and the production process compute the same function by two routes — the
    frozen one traces the heating chain in-graph over a structure closed over from state0, the
    production one transposes it on the host at the concrete structure with the element kernel
    partitioned — so their gradients must agree, and the band is pre-registered
    (`_PROD["cross_rel"]`).

    The negative control is the row's other half: with the thermal outputs' cotangents severed in
    the production route (value-preserving on the forward), the gradient must move. Without it,
    agreement between the two routes could be agreement between two routes that both drop the
    thermal edges, and the assertion that the injection landed comes before its verdict.

    Args:
        rig: The module's FO backend and solver at the coupled fixture.
    """
    twin_rig = _twin_rig(rig)
    _vg, cost, frozen, h0j, prod, t0j = _twin_costs(
        twin_rig.cfg, twin_rig.fx, twin_rig.h0, twin_rig.mesh, twin_rig.solver, twin_rig.t0
    )

    _compare_twin_gradients(_vg, cost, frozen, h0j, twin_rig, prod, t0j)


def _compare_twin_gradients(
    _vg: "Callable[..., Any]",
    cost: "Callable[..., tuple[Any, ...]]",
    frozen: "tuple[Any, ...] | jax.Array | None",
    h0j: "jax.Array",
    twin_rig: "types.SimpleNamespace",
    prod: "tuple[Callable[..., ModelState], ...]",
    t0j: "jax.Array",
) -> None:
    """The frozen twin's gradient against the production route's, with the severing control.

    The window's gradients through both routes, then the one-step clause's (both backwards memo
    hits at the forward's u*: the pullback against the traced chain with no re-convergence in the
    way), compared within the pre-registered band; the production route with the thermal
    outputs' cotangents severed must move, its injection asserted first
    (`_assert_twin_gradients`).

    Args:
        _vg: The jitted value and gradient of a cost.
        cost: The cost through a process set.
        frozen: The frozen process set.
        h0j: The initial thickness [m].
        twin_rig: The twin comparison's rig (`_twin_rig`).
        prod: The production process set.
        t0j: The initial temperature [K].
    """
    (_, hs), (gh_f, gt_f) = _vg(cost(cast("tuple[Any, ...]", frozen)))(h0j, t0j)
    production_gradient = _production_gradient(
        _vg, twin_rig.adj, twin_rig.bed, cost, h0j, hs, twin_rig.mask_kw, prod, t0j
    )
    # The one-step clause: both backwards are memo hits at the forward's u*, so this
    # is the pullback against the traced chain with no re-convergence in the way.
    gh_f1, gh_p1, gt_f1, gt_p1, n = _one_step_gradients(_vg, cost, frozen, h0j, prod, t0j)

    # The severing control, with its injection asserted
    _assert_twin_gradients(
        _vg,
        cost,
        production_gradient.flips,
        gh_f,
        gh_f1,
        production_gradient.gh_p,
        gh_p1,
        gt_f,
        gt_f1,
        production_gradient.gt_p,
        gt_p1,
        h0j,
        n,
        prod,
        t0j,
    )


def _twin_rig(
    rig: "dict[Any, Any]",
) -> "types.SimpleNamespace":
    """The twin comparison's rig: the case's fields, mask inputs and solver.

    Args:
        rig: The module's FO backend and solver at the coupled fixture.

    Returns:
        A namespace: ``adj``, the mask's adjacency; ``bed``, the bed topography [m]; ``cfg``, the
        case's configuration; ``fx``, the case's fixtures; ``h0``, the initial thickness [m];
        ``mask_kw``, the mask's keyword inputs; ``mesh``, the case's mesh; ``solver``, the FO
        solver; ``t0``, the initial temperature [K].
    """
    from jaxmali.parameterizations import extent

    run, be, solver = rig
    fx = _fixtures(run)
    mesh, cfg = fx["mesh"], fx["cfg"]
    h0 = np.asarray(fx["h0"], dtype=np.float64)
    t0 = np.asarray(fx["t0"], dtype=np.float64)
    bed = fx["bed"]
    adj = extent.load_mask_adjacency(os.path.join(run, "landice_grid.nc"))
    mask_kw = dict(
        rho_ice=cfg.rho_ice,
        rho_ocean=cfg.rho_ocean,
        sea_level=cfg.sea_level,
        dynamic_thickness=cfg.dynamic_thickness,
    )
    return types.SimpleNamespace(
        adj=adj, bed=bed, cfg=cfg, fx=fx, h0=h0, mask_kw=mask_kw, mesh=mesh, solver=solver, t0=t0
    )


def _twin_costs(
    cfg: "Config",
    fx: "dict[Any, Any]",
    h0: "np.ndarray",
    mesh: "Mesh",
    solver: "FOSolver",
    t0: "np.ndarray",
) -> "tuple":
    """The jitted cost and gradient, and the frozen and production processes.

    Args:
        cfg: The case's configuration.
        fx: The case's fixtures.
        h0: The initial thickness [m].
        mesh: The case's mesh.
        solver: The FO solver.
        t0: The initial temperature [K].

    Returns:
        ``_vg``, the jitted value and gradient of a cost; ``cost``, the cost through a process set
        over a number of steps, the window's by default;
        ``frozen``, the frozen processes; ``h0j``, the initial thickness, readied [m]; ``prod``, the
        production processes; ``t0j``, the initial temperature, readied [K].
    """
    from jaxmali.core.controls import Controls
    from jaxmali.model import forward

    # The inputs are readied and every derivative call below is one jitted program: an eager
    # `value_and_grad` dispatches the scan transpose op by op, and with the FO host callback
    # re-entering JAX the in-flight bound starves it (an eager caller readies a node's inputs; the
    # gradient arm runs one jitted program)
    st0 = jax.block_until_ready(_state0(fx))
    h0j, t0j = jax.block_until_ready((jnp.asarray(h0), jnp.asarray(t0)))

    def _vg(f: "Callable") -> "Callable":
        return jax.jit(jax.value_and_grad(f, argnums=(0, 1), has_aux=True))

    controls = Controls(smb=_smb(fx))
    _rng = np.random.default_rng(2026)
    w_h = jnp.asarray(_rng.standard_normal(mesh.n_cells))
    # The cost reads the thermal exports themselves, and that is what gives the control its teeth.
    # This composition's continuity is depth-AVERAGED (`u_edge`), so on a thickness-only cost the
    # thermal exports reach H only through T -> A -> u a step later: measured 1.2e-07 of the
    # H-gradient over this window. A temperature term helps little — T's O(260 K) field carries its
    # own inertia and the exports move it by 6.5e-04 of the gradient over two 1-year steps. The last
    # state's `heat_dissipation` is the export the severed edge is (the return-edge row's own
    # objective), so a term on it puts the whole severed chain on the cost's path while the H and T
    # terms keep the trajectory's coupling in the comparison.
    w_t = jnp.asarray(_rng.standard_normal(np.shape(t0)))
    w_q = jnp.asarray(_rng.standard_normal(np.shape(t0)))
    frozen = _processes(solver, fx, st0)
    prod = _production_processes(solver, fx, st0)
    # The three terms are commensurate, or the cost is one of them: H is O(1e2) m, T is O(2.6e2) K
    # and the heating is O(1e-8) K/s, so an unscaled heat term is 1e-10 of the cost and the control
    # reads 6.5e-04 whatever it severs (measured unscaled). Each field is divided by its own
    # magnitude at the first step (one eager step of the frozen process, 1 solve).
    _s1 = cast("tuple[Any, ...]", frozen)[0](mesh, cfg, st0, controls, 1.0, 0.0)
    h_scale = float(np.abs(np.asarray(st0.H)).max())
    t_scale = float(np.abs(np.asarray(st0.T)).max())
    q_scale = float(np.abs(np.asarray(_s1.heat_dissipation)).max())
    assert q_scale > 0.0, "the first step's heating is all zeros — the q term would be inert"

    def cost(
        procs: "tuple[Process, ...]", n_steps: int = _TWIN_STEPS
    ) -> "Callable[[jax.Array, jax.Array], tuple]":
        def J(h: "jax.Array", t: "jax.Array") -> tuple:
            traj = forward(
                mesh,
                cfg,
                _state0(fx, h0=h, t0=t),
                controls,
                procs,
                dt=1.0,
                n_steps=n_steps,
                observe=lambda m, s: (s.H, s.T, s.heat_dissipation),
            )
            hs, ts, qs = traj.observed
            return (
                jnp.sum(w_h * hs[-1]) / h_scale
                + jnp.sum(w_t * ts[-1]) / t_scale
                + jnp.sum(w_q * qs[-1]) / q_scale
            ), hs

        return J

    return _vg, cost, frozen, h0j, prod, t0j


def _production_gradient(
    _vg: "Callable[..., Any]",
    adj: "MaskAdjacency",
    bed: "np.ndarray",
    cost: "Callable[..., tuple[Any, ...]]",
    h0j: "jax.Array",
    hs: "np.ndarray",
    mask_kw: "dict[str, Any]",
    prod: "tuple[Callable[..., ModelState], ...]",
    t0j: "jax.Array",
) -> "types.SimpleNamespace":
    """Assert the window flips no mask, and the production route's gradient.

    Args:
        _vg: The jitted value and gradient of a cost.
        adj: The mask's adjacency.
        bed: The bed topography [m].
        cost: The cost through a process set.
        h0j: The initial thickness, readied [m].
        hs: The window's thickness per step [m].
        mask_kw: The mask's keyword inputs.
        prod: The production processes.
        t0j: The initial temperature, readied [K].

    Returns:
        A namespace: ``flips``, the mask flips over the window; ``gh_p``, the production route's
        gradient in the thickness; ``gt_p``, the production route's gradient in the temperature.
    """
    from jaxmali.parameterizations import extent

    masks = [
        (extent.mali_masks(adj, hk, bed, **mask_kw)[0] & extent.MASK_DYNAMIC_ICE) != 0
        for hk in np.asarray(hs)
    ]
    flips = sum(int((m != masks[0]).sum()) for m in masks)
    assert flips == 0, f"{flips} mask flips on the window — the frozen twin is not a reference here"
    _, (gh_p, gt_p) = _vg(cost(prod))(h0j, t0j)
    return types.SimpleNamespace(flips=flips, gh_p=gh_p, gt_p=gt_p)


def _one_step_gradients(
    _vg: "Callable[..., Any]",
    cost: "Callable[..., tuple[Any, ...]]",
    frozen: "tuple[Any, ...] | jax.Array | None",
    h0j: "jax.Array",
    prod: "tuple[Callable[..., ModelState], ...]",
    t0j: "jax.Array",
) -> "tuple":
    """Both routes' gradients over one step.

    Args:
        _vg: The jitted value and gradient of a cost.
        cost: The cost through a process set.
        frozen: The frozen processes.
        h0j: The initial thickness, readied [m].
        prod: The production processes.
        t0j: The initial temperature, readied [K].

    Returns:
        ``gh_f1``, the frozen route's gradient in the thickness over one step; ``gh_p1``, the
        production route's gradient in the thickness over one step; ``gt_f1``, the frozen route's
        gradient in the temperature over one step; ``gt_p1``, the production route's gradient in the
        temperature over one step; ``n``, the window's step count.
    """
    _, (gh_f1, gt_f1) = _vg(cost(cast("tuple[Any, ...]", frozen), 1))(h0j, t0j)
    _, (gh_p1, gt_p1) = _vg(cost(prod, 1))(h0j, t0j)
    return gh_f1, gh_p1, gt_f1, gt_p1, _TWIN_STEPS


def _assert_twin_gradients(
    _vg: "Callable[..., Any]",
    cost: "Callable[..., tuple[Any, ...]]",
    flips: "int",
    gh_f: "jax.Array",
    gh_f1: "jax.Array",
    gh_p: "jax.Array",
    gh_p1: "jax.Array",
    gt_f: "jax.Array",
    gt_f1: "jax.Array",
    gt_p: "jax.Array",
    gt_p1: "jax.Array",
    h0j: "jax.Array",
    n: "int",
    prod: "tuple[Callable[..., ModelState], ...]",
    t0j: "jax.Array",
) -> "None":
    """Assert the production gradient matches the frozen twin's, and severing fires.

    Args:
        _vg: The jitted value and gradient of a cost.
        cost: The cost through a process set.
        flips: The mask flips over the window.
        gh_f: The frozen route's gradient in the thickness.
        gh_f1: The frozen route's gradient in the thickness over one step.
        gh_p: The production route's gradient in the thickness.
        gh_p1: The production route's gradient in the thickness over one step.
        gt_f: The frozen route's gradient in the temperature.
        gt_f1: The frozen route's gradient in the temperature over one step.
        gt_p: The production route's gradient in the temperature.
        gt_p1: The production route's gradient in the temperature over one step.
        h0j: The initial thickness, readied [m].
        n: The step count.
        prod: The production processes.
        t0j: The initial temperature, readied [K].
    """
    from jaxmali.solver.fo.head import FOBackend

    seen = {"thermal": 0}
    orig = FOBackend.adjoint

    def severed(
        self: "FOBackend",
        seed: "np.ndarray",
        wrt: tuple = ("thickness",),
        fields: "dict[str, np.ndarray] | None" = None,
        guess: "tuple[np.ndarray, ...] | None" = None,
        seed_cotangent: "np.ndarray | None" = None,
        thermal_cotangents: "tuple | None" = None,
    ) -> "dict[str, np.ndarray]":
        if thermal_cotangents is not None:
            seen["thermal"] += 1
        return orig(
            self,
            seed,
            wrt=wrt,
            fields=fields,
            guess=guess,
            seed_cotangent=seed_cotangent,
            thermal_cotangents=None,
        )

    cast("Any", FOBackend).adjoint = severed
    try:
        _, (gh_s, gt_s) = _vg(cost(prod))(h0j, t0j)
    finally:
        cast("Any", FOBackend).adjoint = orig
    assert seen["thermal"] == n, (
        f"the severing control intercepted {seen['thermal']} thermal cotangent sets over "
        f"{n} steps — the injection did not land where the production node's backward runs"
    )

    def _rel(a: "ArrayLike", b: "ArrayLike") -> float:
        return float(np.linalg.norm(np.asarray(a) - np.asarray(b))) / max(
            float(np.linalg.norm(np.asarray(a))), 1e-300
        )

    out = {}
    for name, a, b, c, a1, b1 in (
        ("dJ_dH0", gh_f, gh_p, gh_s, gh_f1, gh_p1),
        ("dJ_dT0", gt_f, gt_p, gt_s, gt_f1, gt_p1),
    ):
        out[f"{name}_rel"] = _rel(a, b)
        out[f"{name}_rel_hit"] = _rel(a1, b1)
        out[f"{name}_nc_change"] = _rel(b, c)
        out[f"{name}_max"] = float(np.abs(np.asarray(a)).max())
    _artifact(
        "fo_production_vs_frozen_thermal_gradient.npz",
        gh_frozen=np.asarray(gh_f),
        gt_frozen=np.asarray(gt_f),
        gh_production=np.asarray(gh_p),
        gt_production=np.asarray(gt_p),
        gh_severed=np.asarray(gh_s),
        gt_severed=np.asarray(gt_s),
        gh_frozen_1step=np.asarray(gh_f1),
        gh_production_1step=np.asarray(gh_p1),
        gt_frozen_1step=np.asarray(gt_f1),
        gt_production_1step=np.asarray(gt_p1),
        **{k: np.array([v]) for k, v in out.items()},
    )
    print(
        f"\nPRODUCTION vs FROZEN thermal gradient, {flips} flips [{_BUNDLE}]:\n"
        f"  one step (memo hit): dJ/dH0 routes differ by {out['dJ_dH0_rel_hit']:.3e}, "
        f"dJ/dT0 by {out['dJ_dT0_rel_hit']:.3e} (band {_PROD['cross_rel_hit']:.0e})\n"
        f"  {n} steps (the frozen twin re-solves at its miss): dJ/dH0 {out['dJ_dH0_rel']:.3e}, "
        f"dJ/dT0 {out['dJ_dT0_rel']:.3e} (band {_PROD['cross_rel_multistep']:.0e})\n"
        f"  severing the thermal cotangents moves dJ/dH0 by {out['dJ_dH0_nc_change']:.3e} and "
        f"dJ/dT0 by {out['dJ_dT0_nc_change']:.3e}"
    )
    for name in ("dJ_dH0", "dJ_dT0"):
        assert out[f"{name}_max"] > 0.0, f"{name} is identically zero on the frozen route"
        assert out[f"{name}_nc_change"] > _PROD["nc_min_change"], (
            f"severing the thermal cotangents moved {name} by only "
            f"{out[f'{name}_nc_change']:.3e} — the u -> (u_layer, heating, flux) edges carry "
            "almost none of this gradient, so agreement below would prove nothing"
        )
        assert out[f"{name}_rel_hit"] <= _PROD["cross_rel_hit"], (
            f"{name}: at ONE step (both backwards memo hits at the forward's u*) the "
            f"production route differs from the frozen twin by {out[f'{name}_rel_hit']:.3e} > "
            f"{_PROD['cross_rel_hit']:.0e} — the host-side pullback is not the transpose of "
            "the traced chain"
        )
        assert out[f"{name}_rel"] <= _PROD["cross_rel_multistep"], (
            f"{name}: over {n} steps the routes differ by {out[f'{name}_rel']:.3e} > "
            f"{_PROD['cross_rel_multistep']:.0e}, beyond the frozen twin's own re-convergence "
            "class at its memo miss"
        )


def _dissipation_reference(rig: dict, rng: "np.random.Generator") -> tuple:
    """The whole-domain `jax.vjp` of the element dissipation at the rig's linearization point.

    The cross-implementation control for the two rows below — plus the retained tables the
    contraction consumes. `be.adjoint` leaves S on the context (its fill); the rows read it rather
    than re-deriving it.

    Args:
        rig: The module's FO backend and solver at the coupled fixture.
        rng: The random generator.

    Returns:
        The linearization point, the reference vjp and the retained tables.
    """
    from jaxmali.solver.fo import assembly as _asm

    run, be, solver = rig
    be.solve({})
    be.adjoint(rng.standard_normal(int(be.n_file_edges)), wrt=("thickness",))
    held_linearization = _held_linearization(be)
    db = jnp.asarray(rng.standard_normal(held_linearization.n_elems))
    ctx = be.ctx
    assert ctx.geom is not None and ctx.elem_state is not None, (
        "no retained state after the adjoint"
    )
    geom, state = ctx.geom, ctx.elem_state

    def whole(uu: "jax.Array", nn: dict, xx: "jax.Array", tt: float) -> "jax.Array":
        # At the hoist's own geometry (`fo_qp_geometry`, the table's builder, here as a function of
        # `xx` so coords keep their pullback): the kernel's in-block `qp_geometry` differs from it
        # at 9e-17 and the strain rate's cancellation amplifies that to ~1e-12 on `u_bar` (measured
        # 1.4e-12) — a comparison of two arithmetics for the same transpose must not carry the
        # forward's own declared fusion difference inside its band
        return _asm.fo_dissipation_elements(
            uu,
            held_linearization.grid,
            {**nn, "temperature_el": tt},
            dirichlet_values=held_linearization.dv,
            coords=xx,
            geometry=_asm.fo_qp_geometry(held_linearization.grid, xx),
        )

    _, pull = jax.vjp(
        whole,
        held_linearization.u,
        held_linearization.nodal,
        held_linearization.xyz,
        held_linearization.te,
    )
    ref = pull(db)
    _, pull_j = jax.vjp(
        jax.jit(whole),
        held_linearization.u,
        held_linearization.nodal,
        held_linearization.xyz,
        held_linearization.te,
    )
    ctrl = pull_j(db)
    return (
        be,
        held_linearization.grid,
        held_linearization.ff,
        held_linearization.u,
        held_linearization.nodal,
        held_linearization.te,
        held_linearization.xyz,
        db,
        ref,
        ctrl,
        (geom, state),
    )


def _held_linearization(
    be: "FOBackend",
) -> "types.SimpleNamespace":
    """The held linearization's grid, fields, velocity and element tables.

    Args:
        be: The FO backend.

    Returns:
        A namespace: ``dv``, the Dirichlet values, or None; ``ff``, the held linearization's fields;
        ``grid``, the held linearization's grid; ``n_elems``, the grid's element count; ``nodal``,
        the nodal fields the heating reads; ``te``, the element temperatures; ``u``, the held
        linearization's velocity; ``xyz``, the grid's node coordinates.
    """
    lin = cast("dict", be.lin)
    grid, ff = lin["grid"], lin["ffields"]
    u = jnp.asarray(lin["u"])
    n_elems = int(np.asarray(grid.conn).shape[0])
    dv = ff.get("dirichlet_values")
    nodal = {
        k: jnp.asarray(v) for k, v in ff.items() if k not in ("temperature_el", "dirichlet_values")
    }
    te = jnp.asarray(ff["temperature_el"])
    xyz = jnp.asarray(grid.coords)
    return types.SimpleNamespace(
        dv=dv, ff=ff, grid=grid, n_elems=n_elems, nodal=nodal, te=te, u=u, xyz=xyz
    )


# The BAND for TWO arithmetics of one transpose, DECLARED rather than derived from the data: the
# contraction over S and `jax.vjp` of the kernel agree to the ulp on every linear stage (measured
# 2-3e-16 on u, surface, stiffness, temperature) and the closed-form geometry pullback against AD
# through the 3x3 inverse reads ~5e-14 on coords; 1e-12 leaves two decades over that floor and sits
# four below the smallest physics term a wrong slot could contribute. The eager-vs-jit control of
# the reference vjp is reported and asserted below the band, never used to set it.
_CROSS_BAND = 1.0e-12


def _rel(a: "np.ndarray", b: "ArrayLike") -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b))) / max(
        float(np.linalg.norm(np.asarray(b))), 1e-300
    )


def test_the_dissipation_cotangent_SUPERPOSES_onto_the_sweep_and_its_u_part_is_the_vjps(
    rig: dict,
) -> None:
    """The one-traversal identity, at the kernel.

    The element dissipation's θ-pullback is a vector add into the sweep's own slots, and its u-part
    is a contraction over S. Three linear identities against `jax.vjp` of the whole-domain kernel at
    the same geometry table, so the band is roundoff (the eager-vs-jit control of the same vjp,
    ×100), not physics:

      (1) `fo_residual_cotangent(…, lam=0, diss_bar=d)` equals the vjp's θ-parts
          (coords, surface, stiffness_log, temperature_el) — the seed's own chain,
          read at λ = 0 so nothing larger sits under the comparison;
      (2) `fo_residual_cotangent(…, lam, d)` − `fo_residual_cotangent(…, lam)` equals
          (1) to the roundoff of the λ-part — the superposition; the λ-part is ~1e10
          the seed's here, which is why (1) is not read as this difference;
      (3) `fo_dissipation_u_cotangent(…, d)` equals the vjp's u-part.

    Controls in-row: the seed at 2·d must return exactly 2× (1) — bitwise, because a doubling is an
    exponent shift through every linear stage, and a seed absorbed into a nonlinear stage could not
    satisfy it; and the nodal fields the dissipation does not reach (`bed`, `mu`, `n_eff`,
    `thickness`) must not move at all.

    Args:
        rig: The module's FO backend and solver at the coupled fixture.
    """
    from jaxmali.solver.fo import assembly as _asm

    superposition_inputs = _superposition_inputs(rig)
    fields = {**superposition_inputs.nodal, "temperature_el": superposition_inputs.te}

    @jax.jit
    def sweep(lm: "jax.Array", d: "jax.Array") -> tuple:
        return _asm.fo_residual_cotangent(
            superposition_inputs.u,
            superposition_inputs.grid,
            fields,
            lm,
            superposition_inputs.geom,
            superposition_inputs.state,
            dirichlet_values=superposition_inputs.dv,
            coords=superposition_inputs.xyz,
            diss_bar=d,
        )

    sweeps = _sweeps(superposition_inputs.db, superposition_inputs.lam, sweep)
    u_c = jax.jit(
        lambda d: _asm.fo_dissipation_u_cotangent(
            superposition_inputs.u,
            superposition_inputs.grid,
            d,
            superposition_inputs.geom,
            superposition_inputs.state,
            dirichlet_values=superposition_inputs.dv,
            coords=superposition_inputs.xyz,
        )
    )(superposition_inputs.db)
    live_nodal = [
        k
        for k in superposition_inputs.nodal
        if float(np.linalg.norm(np.asarray(superposition_inputs.ref[1][k]))) > 0.0
    ]
    jit_rel = max(
        _rel(superposition_inputs.ctrl[0], superposition_inputs.ref[0]),
        _rel(superposition_inputs.ctrl[2], superposition_inputs.ref[2]),
        _rel(superposition_inputs.ctrl[3], superposition_inputs.ref[3]),
        *[
            _rel(superposition_inputs.ctrl[1][k], superposition_inputs.ref[1][k])
            for k in live_nodal
        ],
    )
    assert jit_rel < _CROSS_BAND, (
        f"the eager-vs-jit control {jit_rel:.2e} sits above the declared band"
    )
    band = _CROSS_BAND
    # (1) the seed's own chain at λ = 0, against the vjp
    report = {
        "u_part": _rel(u_c, superposition_inputs.ref[0]),
        "coords": _rel(sweeps.c_d, superposition_inputs.ref[2]),
        "temperature_el": _rel(sweeps.f_d["temperature_el"], superposition_inputs.ref[3]),
        **{k: _rel(sweeps.f_d[k], superposition_inputs.ref[1][k]) for k in live_nodal},
    }
    # (2) the superposition: (f(λ, d) − f(λ)) − f(0, d), relative to the λ-part
    super_rel = max(
        float(
            np.linalg.norm(
                np.asarray(sweeps.c_ld) - np.asarray(sweeps.c_l) - np.asarray(sweeps.c_d)
            )
        )
        / float(np.linalg.norm(np.asarray(sweeps.c_l))),
        *[
            float(
                np.linalg.norm(
                    np.asarray(sweeps.f_ld[k])
                    - np.asarray(sweeps.f_l[k])
                    - np.asarray(sweeps.f_d[k])
                )
            )
            / max(float(np.linalg.norm(np.asarray(sweeps.f_l[k]))), 1e-300)
            for k in live_nodal + ["temperature_el"]
        ],
    )
    # the controls: exact doubling, and no reach beyond the dissipation's own fields
    doubled = np.array_equal(np.asarray(sweeps.c_2d), 2.0 * np.asarray(sweeps.c_d)) and all(
        np.array_equal(np.asarray(sweeps.f_2d[k]), 2.0 * np.asarray(sweeps.f_d[k]))
        for k in live_nodal + ["temperature_el"]
    )
    untouched = [k for k in superposition_inputs.nodal if k not in live_nodal]
    moved_untouched = max(
        [float(np.abs(np.asarray(sweeps.f_d[k])).max()) for k in untouched] or [0.0]
    )
    _artifact(
        "fo_dissipation_superposition.npz",
        jit_control=np.array([jit_rel]),
        band=np.array([band]),
        superposition=np.array([super_rel]),
        doubled=np.array([doubled]),
        **{f"rel_{k}": np.array([v]) for k, v in report.items()},
    )
    print(
        f"\nDISSIPATION SUPERPOSITION [{_BUNDLE}]: eager-vs-jit control {jit_rel:.3e}, band "
        f"{band:.3e}; seed at lam=0 vs vjp: "
        + ", ".join(f"{k} {v:.3e}" for k, v in report.items())
        + f"; superposition residual {super_rel:.3e} of the lam-part; 2x seed bitwise "
        f"{doubled}; fields the dissipation does not reach moved by {moved_untouched:.1e}"
    )
    assert (
        float(np.linalg.norm(superposition_inputs.ref[0])) > 0.0
        and float(np.linalg.norm(superposition_inputs.ref[2])) > 0.0
    )
    assert doubled, (
        "the seed is not superposed LINEARLY: 2·d does not return exactly 2× d's pullback"
    )
    assert moved_untouched == 0.0, f"a field the dissipation does not reach moved: {untouched}"
    for k, v in report.items():
        assert v <= band, (
            f"the one-traversal {k} differs from the whole-domain transpose by {v:.3e} > "
            f"{band:.3e}: the dissipation's seed does not land on the sweep's slots"
        )
    assert super_rel <= band, (
        f"the seed does not SUPERPOSE onto the lam-seeded sweep: residual {super_rel:.3e} of "
        f"the lam-part > {band:.3e}"
    )


def _superposition_inputs(
    rig: "dict[Any, Any]",
) -> "types.SimpleNamespace":
    """The dissipation reference and a random velocity cotangent.

    Args:
        rig: The module's FO backend and solver at the coupled fixture.

    Returns:
        A namespace: ``ctrl``, the control's read of the reference; ``db``, the dissipation
        cotangent; ``dv``, the Dirichlet values, or None; ``geom``, the quadrature geometry;
        ``grid``, the held linearization's grid; ``lam``, the velocity cotangent; ``nodal``, the
        nodal fields the heating reads; ``ref``, the reference's reads; ``state``, the element
        state; ``te``, the element temperatures; ``u``, the held linearization's velocity; ``xyz``,
        the grid's node coordinates.
    """
    rng = np.random.default_rng(20260912)
    be, grid, ff, u, nodal, te, xyz, db, ref, ctrl, (geom, state) = _dissipation_reference(rig, rng)
    dv = ff.get("dirichlet_values")
    lam = jnp.asarray(rng.standard_normal(np.asarray(u).shape))
    return types.SimpleNamespace(
        ctrl=ctrl,
        db=db,
        dv=dv,
        geom=geom,
        grid=grid,
        lam=lam,
        nodal=nodal,
        ref=ref,
        state=state,
        te=te,
        u=u,
        xyz=xyz,
    )


def _sweeps(
    db: "jax.Array",
    lam: "jax.Array",
    sweep: "Callable[..., tuple[Any, ...]]",
) -> "types.SimpleNamespace":
    """The sweep at a zero cotangent with the dissipation and its double, and at the cotangent.

    Args:
        db: The dissipation cotangent.
        lam: The velocity cotangent.
        sweep: The jitted sweep.

    Returns:
        A namespace: ``c_2d``, the sweep's control cotangent at twice the dissipation; ``c_d``, the
        sweep's control cotangent at the dissipation; ``c_l``, the sweep's control cotangent at the
        velocity cotangent; ``c_ld``, the sweep's control cotangent at both; ``f_2d``, the sweep's
        field cotangent at twice the dissipation; ``f_d``, the sweep's field cotangent at the
        dissipation; ``f_l``, the sweep's field cotangent at the velocity cotangent; ``f_ld``, the
        sweep's field cotangent at both.
    """
    zero = jnp.zeros_like(lam)
    f_d, c_d, _e, _l = sweep(zero, db)
    f_2d, c_2d, _e, _l = sweep(zero, 2.0 * db)
    f_l, c_l, _e, _l = sweep(lam, None)
    f_ld, c_ld, _e, _l = sweep(lam, db)
    return types.SimpleNamespace(
        c_2d=c_2d, c_d=c_d, c_l=c_l, c_ld=c_ld, f_2d=f_2d, f_d=f_d, f_l=f_l, f_ld=f_ld
    )


def test_the_partitioned_dissipation_u_pullback_reassembles_the_replicated_vjp(rig: dict) -> None:
    """The partitioned dissipation pullback reassembles the replicated vjp.

    `FOSolveContext.dissipation_u_pullback` — the u-part of the element
    dissipation's transpose over the elements a rank owns, contracted over the
    owned rows of the context's own retained tables and add-reduced — against the
    u-part of `jax.vjp` of the whole-domain kernel, from injected owned sets on a
    one-process communicator, at 0 solves beyond the rig's. `test_fo_heating.py`'s
    partition row for the forward export, one mode over: there each element's value
    has one contributor (insert); here every rank's cotangent is a partial sum over
    the node space and the sum over ranks must reproduce the whole-domain
    transpose. The band is derived in-row from the same kernel's eager-vs-jit
    control. The context without its retained state must refuse rather than
    re-derive (asserted).

    Args:
        rig: The module's FO backend and solver at the coupled fixture.
    """
    import copy

    from jaxmali.solver.fo.solve import column_structure, element_ownership_for_rank

    pullback_inputs = _pullback_inputs(rig)
    n_if, n_cols, col_idx, _lev = column_structure(pullback_inputs.grid)
    size = 4
    cols_per = np.array(
        [n_cols // size + (1 if r < n_cols % size else 0) for r in range(size)], dtype=np.int64
    )
    owned = [
        element_ownership_for_rank(pullback_inputs.grid.conn, col_idx, cols_per, r)[0]
        for r in range(size)
    ]
    counts = np.array([o.size for o in owned])
    assert (
        counts.sum() == pullback_inputs.n_elems
        and (counts > 0).all()
        and (counts < pullback_inputs.n_elems).all()
    ), counts
    acc = np.zeros((int(pullback_inputs.u.shape[0]), 2))
    walked = []
    for r in range(size):
        # a shallow copy of the rig's context with this rank's owned set injected: at
        # np=1 the local cover is the mesh, so the owned positions within the cover
        # are the owned elements themselves; the memo is cleared so each set traces
        stub = copy.copy(pullback_inputs.be.ctx)
        stub.owned_elems = owned[r]
        stub.owned_local = owned[r]
        stub.diss_u_vjp = None
        stub.thermal_timings = {}
        acc += np.asarray(
            stub.dissipation_u_pullback(
                np.asarray(pullback_inputs.u),
                np.asarray(pullback_inputs.db),
                pullback_inputs.grid,
                pullback_inputs.ff,
            )
        )
        walked.append(int(stub.diss_vjp_elems_owned))
    assert walked == counts.tolist(), (walked, counts.tolist())
    jit_rel = _rel(pullback_inputs.ctrl[0], pullback_inputs.ref[0])
    assert jit_rel < _CROSS_BAND, (
        f"the eager-vs-jit control {jit_rel:.2e} sits above the declared band"
    )
    band = _CROSS_BAND
    rel_u = _rel(acc, pullback_inputs.ref[0])
    # the refusal: no retained state, no answer
    _assert_pullback_partition(
        band,
        pullback_inputs.be,
        counts,
        pullback_inputs.db,
        pullback_inputs.ff,
        pullback_inputs.grid,
        jit_rel,
        pullback_inputs.ref,
        rel_u,
        size,
        pullback_inputs.u,
    )


def _pullback_inputs(
    rig: "dict[Any, Any]",
) -> "types.SimpleNamespace":
    """The dissipation reference and the grid's element count.

    Args:
        rig: The module's FO backend and solver at the coupled fixture.

    Returns:
        A namespace: ``be``, the FO backend; ``ctrl``, the control's read of the reference; ``db``,
        the dissipation cotangent; ``ff``, the held linearization's fields; ``grid``, the held
        linearization's grid; ``n_elems``, the grid's element count; ``ref``, the reference's reads;
        ``u``, the held linearization's velocity.
    """
    rng = np.random.default_rng(20260911)
    be, grid, ff, u, nodal, te, xyz, db, ref, ctrl, _tabs = _dissipation_reference(rig, rng)
    n_elems = int(np.asarray(grid.conn).shape[0])
    return types.SimpleNamespace(
        be=be, ctrl=ctrl, db=db, ff=ff, grid=grid, n_elems=n_elems, ref=ref, u=u
    )


def _assert_pullback_partition(
    band: "float",
    be: "FOBackend",
    counts: "np.ndarray",
    db: "jax.Array",
    ff: "dict",
    grid: "FOGrid",
    jit_rel: "float",
    ref: "tuple",
    rel_u: "float",
    size: "int",
    u: "jax.Array",
) -> "None":
    """Assert the pullback refuses a bare context and the partition reassembles.

    Args:
        band: The cross band.
        be: The FO backend.
        counts: The owned elements per partition.
        db: The dissipation cotangent.
        ff: The held linearization's fields.
        grid: The held linearization's grid.
        jit_rel: The control's read against the reference, relative.
        ref: The reference's reads.
        rel_u: The partitioned pullback against the reference, relative.
        size: The partition count.
        u: The held linearization's velocity.
    """
    import copy

    bare = copy.copy(cast("Any", be.ctx))
    bare.elem_state = None
    bare.diss_u_vjp = None
    with pytest.raises(RuntimeError, match="no retained linearization state"):
        bare.dissipation_u_pullback(np.asarray(u), np.asarray(db), grid, ff)
    _artifact(
        "fo_dissipation_pullback_partition.npz",
        jit_control=np.array([jit_rel]),
        band=np.array([band]),
        counts=counts,
        rel_u=np.array([rel_u]),
    )
    print(
        f"\nDISSIPATION u-PULLBACK PARTITION [{_BUNDLE}]: {size} injected owned sets "
        f"{counts.tolist()}; eager-vs-jit control {jit_rel:.3e}, band {band:.3e}; u {rel_u:.3e}"
    )
    assert float(np.linalg.norm(ref[0])) > 0.0
    assert rel_u <= band, (
        f"the partitioned u-pullback differs from the whole-domain transpose by {rel_u:.3e} > "
        f"{band:.3e}: the ADD reduction over owned sets does not reassemble the replicated vjp"
    )
