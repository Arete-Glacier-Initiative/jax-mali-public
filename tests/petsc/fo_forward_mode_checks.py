"""The forward-mode rows' rigs and checks on the FO solver (`test_fo_forward_mode`).

On humboldt3km, the composed tangent and HVP against the backend's own operators, with their
Newton solves and PCSetUp events counted (gates 3 and 4); on the mismipplus 8 km rig, the variant
lanes' configurations and objectives and the central differences the composed derivatives are held
to (gate 6); and the bundles, bands, step and helpers the rows share.
"""

import os
import time
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.core.state import ModelState
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from typing import Any

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Trajectory
    from jaxmali.solver.fo.head import FOBackend, FOSolver
    from jaxmali.solver.fo.solve import FOSolveContext

HUM = "assemblytruth_humboldt3km"
MISMIP_BUNDLE = "mismipplus_8000m_bmbmismip10y_gl"
DIRECTION_SEED = 20260914
_TANGENT_BAND = 1e-12  # the tangent rows' own band (test_fo_adjoint's)
_HVP_BAND = 1e-10  # the HVP rows' own band (test_fo_adjoint's)
TRACED_NAMES = ("thickness", "muFriction", "stiffnessFactor")  # the engine's traced params


def bank_artifact(name: str, **arrays: np.ndarray | float) -> None:
    """Bank arrays to `$JAXMALI_ARTIFACTS_DIR` as one ``.npz``.

    Args:
        name: The file's name.
        **arrays: The arrays and numbers banked, by name.
    """
    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


def max_rel(a: np.ndarray | jax.Array, b: np.ndarray | jax.Array) -> float:
    """The largest difference relative to the reference's largest magnitude.

    Args:
        a: The value compared.
        b: The reference.

    Returns:
        ``max|a - b| / max|b|``, its denominator floored at 1e-300.
    """
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def norm_rel_of(a: np.ndarray | jax.Array, b: np.ndarray | jax.Array) -> float:
    """The 2-norm of the difference relative to the reference's: a vector norm, never a ratio.

    Args:
        a: The value compared.
        b: The reference.

    Returns:
        ``||a - b|| / ||b||``, its denominator floored at 1e-300.
    """
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def _counting(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, int], Callable[[], int | None]]:
    """Count `FOSolveContext.solve` (a Newton solve) and PETSc's PCSetUp events.

    Args:
        monkeypatch: pytest's patcher, which wraps `FOSolveContext.solve` with the counter.

    Returns:
        ``(counts, pcsetup)``: the Newton-solve count, and a reader of PCSetUp's count.
    """
    import petsc4py

    petsc4py.init([])
    from petsc4py import PETSc

    from jaxmali.solver.fo.solve import FOSolveContext

    PETSc.Log.begin()
    counts = {"newton_solves": 0}
    orig = FOSolveContext.solve

    def counting_solve(self: object, *a: object, **k: object) -> object:
        counts["newton_solves"] += 1
        return orig(cast("FOSolveContext", self), *cast("Any", a), **cast("dict[str, Any]", k))

    monkeypatch.setattr(FOSolveContext, "solve", counting_solve)

    def pcsetup() -> int | None:
        try:
            return int(PETSc.Log.Event("PCSetUp").getPerfInfo().get("count", 0))
        except Exception:  # logging unavailable is not a failure
            return None

    return counts, pcsetup


def _node_fn(
    slv: "FOSolver", mesh: "Mesh"
) -> Callable[[tuple[jax.Array, ...]], tuple[jax.Array, tuple]]:
    """`theta -> (u_edge, seed_out)` through the engine, seeded from the cold seed.

    Args:
        slv: The FO solver whose node is composed.
        mesh: The humboldt3km mesh.

    Returns:
        The node function of the traced parameters ``(h, mu, s)``.
    """
    seed0 = slv.initial_seed()

    def u(theta: tuple[jax.Array, ...]) -> tuple[jax.Array, tuple]:
        h, mu, s = theta
        st = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges), solver_seed=seed0)
        return cast(
            "tuple[jax.Array, tuple]", slv.solve(mesh, st, {"muFriction": mu, "stiffnessFactor": s})
        )

    return u


def _direction(
    theta: tuple[jax.Array, ...], rng: np.random.Generator, scale: float = 1e-3
) -> tuple[jax.Array, ...]:
    return tuple(
        jnp.asarray(rng.standard_normal(np.shape(p)) * scale * (1.0 + np.abs(p))) for p in theta
    )


def the_composed_and_direct_tangents_counted(
    hum: dict, monkeypatch: pytest.MonkeyPatch
) -> types.SimpleNamespace:
    """The composed tangent against the direct one, with its Newton solves and setups counted.

    Args:
        hum: The humboldt3km fixture (`hum`).
        monkeypatch: pytest's patcher, which installs the Newton-solve counter.

    Returns:
        ``J_lin``, ``dseed_direct``, ``du_direct``, ``first_vs_repeat``,
        ``newton_in_first_tangent``, ``newton_in_jvp``, ``cold_primal``, ``composed_jvp``,
        ``direct_tangent``, ``hum_rig``, ``pc_first_derivative``, ``pc_in_jvp``, ``w_file``,
        ``where_jvp``, by name.
    """
    hum_rig = _the_hum_rig_with_five_parameters_live(hum)
    cold_primal = _the_direction_counters_and_cold_primal(
        hum_rig.be, hum_rig.mesh, monkeypatch, hum_rig.slv, hum_rig.th0
    )
    du_first = np.asarray(
        hum_rig.be.tangent(
            cold_primal.v_dict, fields=cold_primal.fields, guess=hum_rig.be.last_seed
        )
    )
    newton_in_first_tangent, pc_first_derivative = _the_first_tangents_newton_and_setups(
        cold_primal.counts, cold_primal.pc_b, cold_primal.pcsetup
    )
    composed_jvp = _the_composed_jvp_timed_and_counted(
        hum_rig.be, cold_primal.pcsetup, hum_rig.th0, cold_primal.u_fn, cold_primal.v
    )
    newton_in_jvp = cold_primal.counts["newton_solves"]
    where_jvp = [r.get("where") for r in hum_rig.be.solve_log[composed_jvp.n_log_jvp :]]
    pc_in_jvp = (
        None
        if composed_jvp.pc0 is None or composed_jvp.pc1 is None
        else composed_jvp.pc1 - composed_jvp.pc0
    )
    direct_tangent = _the_direct_tangent_repeat_timed_and_counted(
        hum_rig.be, cold_primal.counts, cold_primal.fields, cold_primal.pcsetup, cold_primal.v_dict
    )
    dseed_direct, du_direct, first_vs_repeat = _the_direct_tangent_on_edges_and_first_vs_repeat(
        hum_rig.be, direct_tangent.du_file, du_first, cold_primal.file_map
    )

    # ---- (b) the HVP at a fixed seed: composed jvp(grad) vs FOBackend.hvp ----------
    J_lin, w_file = _the_linear_functional_and_its_file_weight(
        cold_primal.file_map, hum_rig.mesh, cold_primal.n_file, cold_primal.rng, cold_primal.u_fn
    )
    return types.SimpleNamespace(
        J_lin=J_lin,
        dseed_direct=dseed_direct,
        du_direct=du_direct,
        first_vs_repeat=first_vs_repeat,
        newton_in_first_tangent=newton_in_first_tangent,
        newton_in_jvp=newton_in_jvp,
        cold_primal=cold_primal,
        composed_jvp=composed_jvp,
        direct_tangent=direct_tangent,
        hum_rig=hum_rig,
        pc_first_derivative=pc_first_derivative,
        pc_in_jvp=pc_in_jvp,
        w_file=w_file,
        where_jvp=where_jvp,
    )


def the_hvps_at_a_fixed_seed_and_of_a_misfit(
    J_lin: Callable[[tuple[jax.Array, ...]], jax.Array],
    cold_primal: types.SimpleNamespace,
    hum_rig: types.SimpleNamespace,
    w_file: np.ndarray,
) -> types.SimpleNamespace:
    """The composed HVP at a fixed seed, the backend's direct pieces, and a misfit's HVP.

    Args:
        J_lin: The linear functional ``<w, u>`` of the node's edge velocity.
        cold_primal: What :func:`_the_direction_counters_and_cold_primal` hands on.
        hum_rig: What :func:`_the_hum_rig_with_five_parameters_live` hands on.
        w_file: The functional's weight on the backend's file edges.

    Returns:
        ``Hv_direct``, ``Hv_mis``, ``calls_lin``, ``calls_mis``, ``g_direct``, ``newton_in_hvp``,
        ``newton_in_misfit``, ``composed_hvp``, ``obs``, ``pc_in_hvp``, ``where_hvp``,
        ``where_mis``, by name.
    """
    n_tan0, n_adj0, n_hvp0 = hum_rig.be.n_tangents, hum_rig.be.n_adjoints, hum_rig.be.n_hvps
    cold_primal.counts["newton_solves"] = 0
    composed_hvp = _the_composed_hvp_at_a_fixed_seed(
        J_lin, hum_rig.be, cold_primal.pcsetup, hum_rig.th0, cold_primal.v
    )
    calls_lin = (
        hum_rig.be.n_tangents - n_tan0,
        hum_rig.be.n_adjoints - n_adj0,
        hum_rig.be.n_hvps - n_hvp0,
    )
    newton_in_hvp = cold_primal.counts["newton_solves"]
    where_hvp = [r.get("where") for r in hum_rig.be.solve_log[composed_hvp.n_log_hvp :]]
    pc_in_hvp = (
        None
        if composed_hvp.pc2 is None or composed_hvp.pc3 is None
        else composed_hvp.pc3 - composed_hvp.pc2
    )
    g_direct = hum_rig.be.adjoint(
        w_file, wrt=TRACED_NAMES, fields=cold_primal.fields, guess=hum_rig.be.last_seed
    )
    Hv_direct = hum_rig.be.hvp(
        w_file,
        cold_primal.v_dict,
        wrt=TRACED_NAMES,
        fields=cold_primal.fields,
        guess=hum_rig.be.last_seed,
    )

    # ---- (c) a misfit's HVP: the Gauss-Newton half rides the cotangent's tangent ---
    obs = np.asarray(cold_primal.u0) + 0.05 * np.abs(
        np.asarray(cold_primal.u0)
    ) * cold_primal.rng.standard_normal(np.shape(cold_primal.u0))

    def J_misfit(t: tuple[jax.Array, ...]) -> jax.Array:
        return 0.5 * jnp.sum((cold_primal.u_fn(t)[0] - jnp.asarray(obs)) ** 2)

    Hv_mis, calls_mis, newton_in_misfit, where_mis = _the_composed_misfit_hvp_and_its_host_calls(
        J_misfit, hum_rig.be, cold_primal.counts, hum_rig.th0, cold_primal.v
    )
    return types.SimpleNamespace(
        Hv_direct=Hv_direct,
        Hv_mis=Hv_mis,
        calls_lin=calls_lin,
        calls_mis=calls_mis,
        g_direct=g_direct,
        newton_in_hvp=newton_in_hvp,
        newton_in_misfit=newton_in_misfit,
        composed_hvp=composed_hvp,
        obs=obs,
        pc_in_hvp=pc_in_hvp,
        where_hvp=where_hvp,
        where_mis=where_mis,
    )


def the_misfits_hvp_from_the_backends_two_pieces(
    du_direct: np.ndarray,
    cold_primal: types.SimpleNamespace,
    hum_rig: types.SimpleNamespace,
    obs: np.ndarray,
) -> "dict[str, Any]":
    """A misfit's HVP from the backend's pieces: `hvp` at the cotangent, `adjoint` at its tangent.

    Args:
        du_direct: The direct tangent on the mesh's edges.
        cold_primal: What :func:`_the_direction_counters_and_cold_primal` hands on.
        hum_rig: What :func:`_the_hum_rig_with_five_parameters_live` hands on.
        obs: The synthetic observations the misfit reads.

    Returns:
        ``Hv_mis_direct``.
    """
    ct_file = _scatter(cold_primal.n_file, cold_primal.file_map, np.asarray(cold_primal.u0) - obs)
    hv_fixed = hum_rig.be.hvp(
        ct_file,
        cold_primal.v_dict,
        wrt=TRACED_NAMES,
        fields=cold_primal.fields,
        guess=hum_rig.be.last_seed,
    )
    dct_file = _scatter(
        cold_primal.n_file, cold_primal.file_map, du_direct
    )  # d/deps (u - obs) = du
    gn_half = hum_rig.be.adjoint(
        dct_file, wrt=TRACED_NAMES, fields=cold_primal.fields, guess=hum_rig.be.last_seed
    )
    Hv_mis_direct = {n: hv_fixed[n] + gn_half[n] for n in TRACED_NAMES}
    return Hv_mis_direct


def _the_hum_rig_with_five_parameters_live(hum: dict) -> types.SimpleNamespace:
    """The humboldt3km backend, mesh, primitive solver and point, with all five parameters live.

    Args:
        hum: The humboldt3km fixture (`hum`).

    Returns:
        ``be``, ``live``, ``mesh``, ``slv``, ``th0``, by name.
    """
    be, mesh, theta = hum["be"], hum["mesh"], hum["theta"]
    slv = hum["primitive"]
    names5 = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
    live = tuple(n for n in names5 if theta[n] is not None)
    assert len(live) == 5, live  # coverage: the fixture's whole parameter set is live

    th0 = tuple(jnp.asarray(theta[n], dtype=jnp.float64) for n in TRACED_NAMES)
    return types.SimpleNamespace(be=be, live=live, mesh=mesh, slv=slv, th0=th0)


def _the_direction_counters_and_cold_primal(
    be: "FOBackend",
    mesh: "Mesh",
    monkeypatch: pytest.MonkeyPatch,
    slv: "FOSolver",
    th0: tuple[jax.Array, ...],
) -> types.SimpleNamespace:
    """Draw the direction, install the counters and solve the cold primal, counting its setups.

    Args:
        be: The FO backend the node runs on.
        mesh: The humboldt3km mesh.
        monkeypatch: pytest's patcher, which installs the Newton-solve counter.
        slv: The primitive node's FO solver.
        th0: The traced parameters (`TRACED_NAMES`) at the fixture's state.

    Returns:
        ``counts``, ``fields``, ``file_map``, ``n_file``, ``n_solve_ref``, ``pc_b``, ``pc_primal``,
        ``pcsetup``, ``rng``, ``u0``, ``u_fn``, ``v``, ``v_dict``, by name.
    """
    rng = np.random.default_rng(DIRECTION_SEED)
    v = _direction(th0, rng)
    v_dict = {n: np.asarray(d) for n, d in zip(TRACED_NAMES, v)}
    fields = {n: np.asarray(p) for n, p in zip(TRACED_NAMES, th0)}
    u_fn = _node_fn(slv, mesh)
    file_map = slv.get_file_map()
    n_file = int(be.n_file_edges)

    counts, pcsetup = _counting(monkeypatch)

    # ---- (a) the tangent: composed jvp vs FOBackend.tangent, and the host counted ----
    # the primal on its own first: One cold solve from the zero seed, and its PCSetUp
    # count is the comparator every composed program below is held to (each program
    # re-solves the same cold primal, deterministically, and the derivative work must
    # add no setup)
    pc_a = pcsetup()
    u0, seed0 = jax.jit(u_fn)(th0)
    pc_b = pcsetup()
    n_solve_ref = counts["newton_solves"]
    pc_primal = None if pc_a is None or pc_b is None else pc_b - pc_a
    # ...and the first derivative solve at a fresh state pays one PCSetUp by design (`solve.py`: the
    # refill rebuilds the preconditioner on the retained J so that lambda is a function of the
    # state, never of the history; a first adjoint reads 0 forward, 1 J, 1 PCSetUp); measured here
    # standalone so the composed programs are held to the same accounting rather than to a slogan
    counts["newton_solves"] = 0
    return types.SimpleNamespace(
        counts=counts,
        fields=fields,
        file_map=file_map,
        n_file=n_file,
        n_solve_ref=n_solve_ref,
        pc_b=pc_b,
        pc_primal=pc_primal,
        pcsetup=pcsetup,
        rng=rng,
        u0=u0,
        u_fn=u_fn,
        v=v,
        v_dict=v_dict,
    )


def _the_first_tangents_newton_and_setups(
    counts: dict[str, int], pc_b: int | None, pcsetup: Callable[[], int | None]
) -> tuple:
    """The first standalone tangent's Newton solves and PCSetUp events, the Newton count reset.

    Args:
        counts: The Newton-solve count `_counting` installs.
        pc_b: The PCSetUp count after the cold primal; ``None`` without logging.
        pcsetup: Reads PETSc's PCSetUp count; ``None`` without logging.

    Returns:
        ``(newton_in_first_tangent, pc_first_derivative)``.
    """
    pc_c = pcsetup()
    pc_first_derivative = None if pc_b is None or pc_c is None else pc_c - pc_b
    newton_in_first_tangent = counts["newton_solves"]
    counts["newton_solves"] = 0
    return newton_in_first_tangent, pc_first_derivative


def _the_composed_jvp_timed_and_counted(
    be: "FOBackend",
    pcsetup: Callable[[], int | None],
    th0: tuple[jax.Array, ...],
    u_fn: Callable[[tuple[jax.Array, ...]], tuple[jax.Array, tuple]],
    v: tuple[jax.Array, ...],
) -> types.SimpleNamespace:
    """The composed ``jax.jvp`` under jit, timed, with its PCSetUp bracket and solve-log mark.

    Args:
        be: The FO backend the node runs on.
        pcsetup: Reads PETSc's PCSetUp count; ``None`` without logging.
        th0: The traced parameters (`TRACED_NAMES`) at the fixture's state.
        u_fn: The node function, parameters to ``(u_edge, seed_out)`` (`_node_fn`).
        v: The parameter direction (`_direction`).

    Returns:
        ``dseed``, ``du_edge``, ``n_log_jvp``, ``pc0``, ``pc1``, ``wall_jvp``, by name.
    """
    pc0 = pcsetup()
    n_log_jvp = len(be.solve_log)
    t0 = time.perf_counter()
    (u1, seed1), (du_edge, dseed) = jax.jit(lambda t, d: jax.jvp(u_fn, (t,), (d,)))(th0, v)
    wall_jvp = time.perf_counter() - t0
    pc1 = pcsetup()
    return types.SimpleNamespace(
        dseed=dseed, du_edge=du_edge, n_log_jvp=n_log_jvp, pc0=pc0, pc1=pc1, wall_jvp=wall_jvp
    )


def _the_direct_tangent_repeat_timed_and_counted(
    be: "FOBackend",
    counts: dict[str, int],
    fields: dict[str, np.ndarray],
    pcsetup: Callable[[], int | None],
    v_dict: dict[str, np.ndarray],
) -> types.SimpleNamespace:
    """The direct `FOBackend.tangent` repeat at the same state, timed, Newton and setups counted.

    Args:
        be: The FO backend the node runs on.
        counts: The Newton-solve count `_counting` installs.
        fields: The traced parameters by name: the linearization point.
        pcsetup: Reads PETSc's PCSetUp count; ``None`` without logging.
        v_dict: The parameter direction by name.

    Returns:
        ``du_file``, ``newton_in_direct``, ``pc_in_direct_repeat``, ``tan_segments``,
        ``wall_direct``, by name.
    """
    tan_segments = dict(be.last_tangent_segments)
    # the direct call at the same state (memo hit): no Newton, no setup
    counts["newton_solves"] = 0
    pc_r0 = pcsetup()
    t0 = time.perf_counter()
    du_file = np.asarray(be.tangent(v_dict, fields=fields, guess=be.last_seed))
    wall_direct = time.perf_counter() - t0
    pc_r1 = pcsetup()
    pc_in_direct_repeat = None if pc_r0 is None or pc_r1 is None else pc_r1 - pc_r0
    newton_in_direct = counts["newton_solves"]
    return types.SimpleNamespace(
        du_file=du_file,
        newton_in_direct=newton_in_direct,
        pc_in_direct_repeat=pc_in_direct_repeat,
        tan_segments=tan_segments,
        wall_direct=wall_direct,
    )


def _the_direct_tangent_on_edges_and_first_vs_repeat(
    be: "FOBackend", du_file: np.ndarray, du_first: np.ndarray, file_map: np.ndarray
) -> tuple:
    """The direct tangent and its seed channel on the edges, and the repeat against the first.

    Args:
        be: The FO backend the node runs on.
        du_file: The direct tangent repeat on the file's edges.
        du_first: The first standalone tangent on the file's edges.
        file_map: The engine's edge-to-file-edge map (`FOSolver.get_file_map`).

    Returns:
        ``(dseed_direct, du_direct, first_vs_repeat)``.
    """
    first_vs_repeat = max_rel(du_file, du_first)  # two linearizations of one theta, reported
    dseed_direct = np.asarray(be.last_tangent_seed)
    du_direct = du_file[file_map]
    return dseed_direct, du_direct, first_vs_repeat


def _the_linear_functional_and_its_file_weight(
    file_map: np.ndarray,
    mesh: "Mesh",
    n_file: int,
    rng: np.random.Generator,
    u_fn: Callable[[tuple[jax.Array, ...]], tuple[jax.Array, tuple]],
) -> tuple:
    """The linear functional ``<w, u>`` of a random edge weight, and the weight on file edges.

    Args:
        file_map: The engine's edge-to-file-edge map (`FOSolver.get_file_map`).
        mesh: The humboldt3km mesh.
        n_file: The backend's file-edge count.
        rng: The generator seeded with `DIRECTION_SEED`.
        u_fn: The node function, parameters to ``(u_edge, seed_out)`` (`_node_fn`).

    Returns:
        ``(J_lin, w_file)``.
    """
    w = rng.standard_normal(int(mesh.n_edges))
    w_file = _scatter(n_file, file_map, w)

    def J_lin(t: tuple[jax.Array, ...]) -> jax.Array:
        return jnp.vdot(jnp.asarray(w), u_fn(t)[0])

    return J_lin, w_file


def _the_composed_hvp_at_a_fixed_seed(
    J_lin: Callable[[tuple[jax.Array, ...]], jax.Array],
    be: "FOBackend",
    pcsetup: Callable[[], int | None],
    th0: tuple[jax.Array, ...],
    v: tuple[jax.Array, ...],
) -> types.SimpleNamespace:
    """The composed ``jax.jvp(jax.grad)`` of the linear functional, with its setups and log mark.

    Args:
        J_lin: The linear functional ``<w, u>`` of the parameters.
        be: The FO backend the node runs on.
        pcsetup: Reads PETSc's PCSetUp count; ``None`` without logging.
        th0: The traced parameters (`TRACED_NAMES`) at the fixture's state.
        v: The parameter direction (`_direction`).

    Returns:
        ``Hv_lin``, ``g_lin``, ``n_log_hvp``, ``pc2``, ``pc3``, by name.
    """
    pc2 = pcsetup()
    n_log_hvp = len(be.solve_log)
    g_lin, Hv_lin = jax.jit(lambda t, d: jax.jvp(jax.grad(J_lin), (t,), (d,)))(th0, v)
    pc3 = pcsetup()
    return types.SimpleNamespace(Hv_lin=Hv_lin, g_lin=g_lin, n_log_hvp=n_log_hvp, pc2=pc2, pc3=pc3)


def _the_composed_misfit_hvp_and_its_host_calls(
    J_misfit: Callable[[tuple[jax.Array, ...]], jax.Array],
    be: "FOBackend",
    counts: dict[str, int],
    th0: tuple[jax.Array, ...],
    v: tuple[jax.Array, ...],
) -> tuple:
    """The composed misfit HVP with its host calls, Newton solves and solve-log ``where``.

    Args:
        J_misfit: The misfit ``0.5 |u - obs|^2`` of the parameters.
        be: The FO backend the node runs on.
        counts: The Newton-solve count `_counting` installs.
        th0: The traced parameters (`TRACED_NAMES`) at the fixture's state.
        v: The parameter direction (`_direction`).

    Returns:
        ``(Hv_mis, calls_mis, newton_in_misfit, where_mis)``.
    """
    n_tan0, n_adj0, n_hvp0 = be.n_tangents, be.n_adjoints, be.n_hvps
    counts["newton_solves"] = 0
    n_log_mis = len(be.solve_log)
    g_mis, Hv_mis = jax.jit(lambda t, d: jax.jvp(jax.grad(J_misfit), (t,), (d,)))(th0, v)
    calls_mis = (be.n_tangents - n_tan0, be.n_adjoints - n_adj0, be.n_hvps - n_hvp0)
    newton_in_misfit = counts["newton_solves"]
    where_mis = [r.get("where") for r in be.solve_log[n_log_mis:]]
    return Hv_mis, calls_mis, newton_in_misfit, where_mis


def evict_the_memo_and_count_the_tangents_newton(
    be: "FOBackend",
    counts: dict[str, int],
    fields: dict[str, np.ndarray],
    v_dict: dict[str, np.ndarray],
) -> tuple:
    """Evict the memo and count the Newton solves and steps of a tangent from no guess.

    Args:
        be: The FO backend the node runs on.
        counts: The Newton-solve count `_counting` installs.
        fields: The traced parameters by name: the linearization point.
        v_dict: The parameter direction by name.

    Returns:
        ``(newton_after_eviction, newton_steps_nc)``.
    """
    be.lin, be.lin_key = None, None
    assert be.lin is None  # the injection landed
    counts["newton_solves"] = 0
    n_log = len(be.solve_log)
    be.tangent(v_dict, fields=fields, guess=None)
    newton_after_eviction = counts["newton_solves"]
    newton_steps_nc = int(be.solve_log[-1]["newton"]) if len(be.solve_log) > n_log else -1
    return newton_after_eviction, newton_steps_nc


def assert_the_composed_products_in_their_bands(
    g_rel: float, hv_mis_rel: float, hv_rel: float, seed_rel: float, tan_rel: float
) -> None:
    """Assert gate 3: the tangent, seed, gradient and both HVPs within their bands.

    Args:
        g_rel: The composed gradient against `FOBackend.adjoint`.
        hv_mis_rel: The composed misfit HVP against the backend's two linear pieces.
        hv_rel: The composed fixed-seed HVP against `FOBackend.hvp`.
        seed_rel: The composed tangent's seed channel against the backend's.
        tan_rel: The composed tangent against `FOBackend.tangent`.
    """
    assert tan_rel < _TANGENT_BAND, tan_rel
    assert seed_rel < _TANGENT_BAND, seed_rel
    assert g_rel < _TANGENT_BAND, g_rel
    assert hv_rel < _HVP_BAND, hv_rel
    assert hv_mis_rel < _HVP_BAND, hv_mis_rel


def the_retention_expectations_held_on_the_jvp(
    n_solve_ref: int,
    newton_in_direct: int,
    newton_in_jvp: int,
    pc_first_derivative: int | None,
    where_jvp: list[str | None],
) -> tuple:
    """The primal count, forward record and setups the retention expects, asserted on the jvp.

    Args:
        n_solve_ref: Newton solves in the cold primal.
        newton_in_direct: Newton solves in the direct tangent repeat.
        newton_in_jvp: Newton solves in the composed jvp.
        pc_first_derivative: PCSetUp events in the first standalone tangent, or ``None``.
        where_jvp: The solve log's ``where`` per forward call in the composed jvp.

    Returns:
        ``(derivative_setups_inside, expect_where, primal)``.
    """
    from jaxmali.solver.fo.solve import solution_retention, store_install

    held = solution_retention() == "hold_across_calls"
    primal = 0 if held else 1
    expect_where = ["store"] if held else [None]
    # And A store hit at the held state is served in place: the linearization and its PC survive the
    # composed program's forward, so the derivative inside it re-fills nothing and sets up no PC,
    # saving a 0.335 s re-fill per product. Under `always` (the replaced spelling) the hit
    # re-installs and the derivative pays the one setup again.
    in_place = held and store_install() == "skip_when_held"
    derivative_setups_inside = 0 if in_place else pc_first_derivative
    assert n_solve_ref >= 1
    assert where_jvp == expect_where and newton_in_jvp == primal, (where_jvp, newton_in_jvp)
    assert newton_in_direct == 0, newton_in_direct
    return derivative_setups_inside, expect_where, primal


def assert_the_host_calls_and_the_eviction_control(
    calls_lin: tuple[int, int, int], calls_mis: tuple[int, int, int], newton_after_eviction: int
) -> None:
    """Assert the HVPs' host calls and that the evicted memo's tangent re-converges.

    Args:
        calls_lin: Host calls (tangent, adjoint, hvp) of the fixed-seed HVP.
        calls_mis: Host calls (tangent, adjoint, hvp) of the misfit HVP.
        newton_after_eviction: Newton solves of the tangent after the eviction.
    """
    assert calls_lin == (0, 1, 1), calls_lin
    assert calls_mis == (1, 1, 1), calls_mis
    # the negative control: with the memo evicted the tangent has to re-converge
    assert newton_after_eviction >= 1, newton_after_eviction


def _scatter(n_file: int, file_map: np.ndarray, cot_edge: np.ndarray) -> np.ndarray:
    out = np.zeros(n_file, dtype=np.float64)
    np.add.at(out, np.asarray(file_map), np.asarray(cot_edge, dtype=np.float64))
    return out


RIG_STEPS = 3


RIG_DT_YEARS = 1.0  # the bundle's own dt (years)


def lane_of(
    rig: dict, slv: "FOSolver", mu0: jax.Array, kind: str
) -> "tuple[Config, int, float, float]":
    """A variant lane's configuration on this rig.

    The fixed-dt lane and the through lane, both on a schedule the CFL sets. The rig's own step (1
    yr) is the force interval. At the rig's own CFL fraction the start proposal is 14.8 yr, so the
    alignment step takes every interval whole (n = 1) and a lane there walks the plain schedule: it
    cannot fail on the step. The lane's CFL fraction is therefore scaled so the start proposal is
    0.4 of the interval: three CFL-set steps per year, [0.4, 0.4, 0.2] at the start and moving with
    the state. Then

    * ``held``: the adaptive scan at that fraction with the default derivative (the through lane's
      control, and the schedule the fixed lane is held against);
    * ``fixed``: n from the rule's formula at that start, n = ceil(interval / proposal) = 3 and
      dt = ceil(interval / n) whole seconds (pinned by `test_dt_control`): three equal steps, which
      differ from the CFL's (asserted by the row), and admissible under MALI's abort (the raw
      bound is the proposal over the lane's fraction, ~18 yr);
    * ``through``: the adaptive scan at that fraction with ``dt_derivative="through"``.

    One startup solve reads the proposal.

    Args:
        rig: The mismipplus 8 km rig (`rig`).
        slv: The FO solver the startup solve runs on.
        mu0: The control: the rig's ``muFriction``.
        kind: The lane: ``"held"``, ``"fixed"`` or ``"through"``.

    Returns:
        The lane's ``(cfg_lane, n, dt_s, proposal_s)``, the last two in seconds.
    """
    import dataclasses
    import math

    from jaxmali.core.constants import SECONDS_PER_YEAR
    from jaxmali.model import adaptive_dt_unaligned
    from jaxmali.solver.base import velocity_process

    assert kind in ("held", "fixed", "through"), kind
    mesh, cfg, be = rig["mesh"], rig["cfg"], rig["be"]
    cfg_a = dataclasses.replace(cfg, adaptive_timestep=True, adaptive_force_interval=RIG_DT_YEARS)
    st0 = ModelState(
        H=jnp.asarray(np.asarray(be.static.h_file, dtype=np.float64)),
        u_edge=jnp.zeros(mesh.n_edges),
        solver_seed=slv.initial_seed(),
    )
    vel = velocity_process(lambda m, s, c: slv.solve(m, s, {"muFriction": mu0}))
    solved = vel(mesh, cfg_a, st0, None, 0.0, cast("jax.Array", 0.0))
    interval_s = RIG_DT_YEARS * SECONDS_PER_YEAR
    prop_rig = float(adaptive_dt_unaligned(mesh, solved, cfg_a))
    frac = float(cfg_a.adaptive_cfl_fraction) * (0.4 * interval_s / prop_rig)
    cfg_l = dataclasses.replace(cfg_a, adaptive_cfl_fraction=frac)
    prop = float(adaptive_dt_unaligned(mesh, solved, cfg_l))
    assert 0.3 * interval_s < prop < 0.5 * interval_s, (prop_rig, prop, frac)
    n = max(1, math.ceil(interval_s / prop - 1e-9))
    return cfg_l, n, float(math.ceil(interval_s / n)), prop


def objective_of(
    rig: dict,
    slv: "FOSolver",
    lane: "tuple[Config, int, float, float] | None" = None,
    kind: str = "fixed",
) -> tuple[Callable[[jax.Array], jax.Array], np.ndarray]:
    """The row's objective on the plain fixed-step walk, or on a variant lane.

    The plain walk is ``lane=None``; a variant lane is `lane_of`'s tuple with its ``kind``. The
    objective is half the area-weighted squared thickness change over the walk (zero SMB).
    ``objective.walk(mu)`` returns the Trajectory the objective reads, and ``objective.cost_of``
    reads it, so a lane's schedule is readable without a second code path.

    Args:
        rig: The mismipplus 8 km rig (`rig`).
        slv: The FO solver whose node the walk composes.
        lane: `lane_of`'s ``(cfg_lane, n, dt_s, proposal_s)``; ``None`` is the plain walk.
        kind: The lane: ``"fixed"``, ``"held"`` or ``"through"``; read only with a lane.

    Returns:
        ``(objective, mu)``: the objective of ``muFriction``, and the rig's ``muFriction``.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.model import compose, forward

    mesh, cfg, be = rig["mesh"], rig["cfg"], rig["be"]
    h0 = np.asarray(be.static.h_file, dtype=np.float64)
    bed = np.asarray(be.static.bed_file, dtype=np.float64)
    area = jnp.asarray(np.asarray(mesh.area_cell))
    cont = continuity_process(smb_fn=lambda t: jnp.zeros(h0.size), bed_topography=bed)
    from jaxmali.solver.base import velocity_process

    def walk(mu: jax.Array) -> "Trajectory":
        vel = velocity_process(lambda m, s, c: slv.solve(m, s, {"muFriction": mu}))
        procs = compose(solver=vel, conservation=(cont,))
        st0 = ModelState(
            H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges), solver_seed=slv.initial_seed()
        )
        if lane is None:
            return forward(mesh, cfg, st0, None, procs, dt=RIG_DT_YEARS, n_steps=RIG_STEPS)
        cfg_l, n, dt_s, _prop = lane
        if kind == "fixed":
            return forward(
                mesh,
                cfg_l,
                st0,
                None,
                procs,
                n_intervals=RIG_STEPS,
                steps_per_interval=n,
                dt_fixed=jnp.asarray(dt_s),
            )
        return forward(
            mesh,
            cfg_l,
            st0,
            None,
            procs,
            n_intervals=RIG_STEPS,
            steps_per_interval=8,
            dt_derivative="through" if kind == "through" else "held",
        )

    def cost_of(traj: "Trajectory") -> jax.Array:
        # The squared redistribution, not the volume change: with zero SMB this rig
        # conserves volume (measured — d(volume)/dmu read a central FD of 6e-7 m^3
        # of pure rounding against a ~1e8 m^3 baseline, and the jvp and <g, v> both
        # read ~0), so a conserved objective differentiates nothing
        return 0.5 * jnp.sum(area * (traj.state.H - jnp.asarray(h0)) ** 2)

    def objective(mu: jax.Array) -> jax.Array:
        return cost_of(walk(mu))

    cast("Any", objective).walk = walk
    cast("Any", objective).cost_of = cost_of
    return objective, np.asarray(be.static.mu_file, dtype=np.float64)


def the_lanes_arms_and_their_central_fd(
    arms: tuple, at: tuple, lane_objective: types.SimpleNamespace
) -> types.SimpleNamespace:
    """The lane's walks and limiting edges, unpacked, with the central difference of its cost.

    Args:
        arms: ``(base_l, tp, tm, eb, ep, em)``: the lane's base walk and its plus and minus arms,
            and the limiting edges of each.
        at: ``(mu_c, shift, w)``: the control the lane differentiates at, its offset from mu0 in
            directions, and the FD step.
        lane_objective: What :func:`_the_lane_objective_and_its_fd_context` hands on.

    Returns:
        ``base_l``, ``eb``, ``em``, ``ep``, ``mu_c``, ``lane_fd``, ``shift``, ``tm``, ``tp``, ``w``,
        by name.
    """
    base_l, tp, tm, eb, ep, em = arms
    mu_c, shift, w = at
    J0u, Jp_l, Jm_l = (float(lane_objective.obj_l.cost_of(t)) for t in (base_l, tp, tm))
    lane_fd = _the_lanes_central_fd_of_cost_and_gradient(Jm_l, Jp_l, mu_c, lane_objective, w)
    return types.SimpleNamespace(
        base_l=base_l,
        eb=eb,
        em=em,
        ep=ep,
        mu_c=mu_c,
        lane_fd=lane_fd,
        shift=shift,
        tm=tm,
        tp=tp,
        w=w,
    )


def the_lanes_misses_and_schedule_motion(
    lane_fd: types.SimpleNamespace,
    lane_routes: types.SimpleNamespace,
    sm: np.ndarray,
    sp: np.ndarray,
    w: jax.Array,
) -> types.SimpleNamespace:
    """The lane's misses against the FD and how far the FD arms moved the schedule.

    Args:
        lane_fd: What :func:`_the_lanes_central_fd_of_cost_and_gradient` hands on.
        lane_routes: What :func:`_the_lanes_routes_counted_and_the_held_gradient` hands on.
        sm: The minus arm's live schedule (years).
        sp: The plus arm's live schedule (years).
        w: The lane's FD step.

    Returns:
        ``gv_rel_l``, ``held_rel_l``, ``hvp_M_l``, ``jvp_rel_l``, ``moved_s``, ``side``, by name.
    """
    gv_rel_l, jvp_rel_l, side = _the_lanes_tangent_and_gv_against_the_fd(
        lane_routes.dJ_l, lane_fd.fd_l, lane_routes.g_l, w
    )
    hvp_M_l = norm_rel_of(lane_routes.Hv_l, lane_fd.Hv_fd_l)
    held_rel_l = abs(float(np.dot(lane_routes.g_held_c, np.asarray(w))) - lane_fd.fd_l) / max(
        abs(lane_fd.fd_l), 1e-300
    )
    moved_s = float(np.abs(sp - sm).sum() * 31536000.0) if sp.shape == sm.shape else float("nan")
    return types.SimpleNamespace(
        gv_rel_l=gv_rel_l,
        held_rel_l=held_rel_l,
        hvp_M_l=hvp_M_l,
        jvp_rel_l=jvp_rel_l,
        moved_s=moved_s,
        side=side,
    )


def _the_lanes_central_fd_of_cost_and_gradient(
    Jm_l: float, Jp_l: float, mu_c: jax.Array, lane_objective: types.SimpleNamespace, w: jax.Array
) -> types.SimpleNamespace:
    """The lane's central differences: of its cost, and of its gradient for the HVP.

    Args:
        Jm_l: The lane's cost at the minus arm.
        Jp_l: The lane's cost at the plus arm.
        mu_c: The control the lane differentiates at.
        lane_objective: What :func:`_the_lane_objective_and_its_fd_context` hands on.
        w: The lane's FD step.

    Returns:
        ``Hv_fd_l``, ``fd_l``, by name.
    """
    gm_l, gp_l = _the_lanes_gradient_at_the_fd_arms(
        lane_objective.ctx, mu_c, lane_objective.obj_l, w
    )
    fd_l = (Jp_l - Jm_l) / 2.0
    Hv_fd_l = (gp_l - gm_l) / 2.0
    return types.SimpleNamespace(Hv_fd_l=Hv_fd_l, fd_l=fd_l)


def the_rigs_objectives_on_both_node_kinds(rig: dict) -> types.SimpleNamespace:
    """The rig's objective on the default and primitive nodes, its control and the generator.

    Args:
        rig: The mismipplus 8 km rig (`rig`).

    Returns:
        ``be``, ``mu0``, ``obj``, ``obj_default``, ``rng``, by name.
    """
    be = rig["be"]
    obj_default, mu0 = objective_of(rig, rig["default"])
    obj, _ = objective_of(rig, rig["primitive"])
    mu0 = cast("Any", jnp.asarray(mu0))
    rng = np.random.default_rng(DIRECTION_SEED)
    return types.SimpleNamespace(be=be, mu0=mu0, obj=obj, obj_default=obj_default, rng=rng)


def the_central_fd_of_the_objective(
    dJ: jax.Array,
    g: np.ndarray,
    mu0: jax.Array,
    obj: Callable[[jax.Array], jax.Array],
    v: jax.Array,
) -> types.SimpleNamespace:
    """Central FD of the objective along ``v``, against the tangent and ``<g, v>``.

    Args:
        dJ: The objective's tangent along ``v``.
        g: The primitive node's gradient at ``mu0``.
        mu0: The control: the rig's ``muFriction``.
        obj: The primitive node's objective (`objective_of`).
        v: The direction in ``muFriction``.

    Returns:
        ``Jm``, ``Jp``, ``fd``, ``gv_rel``, ``jvp_rel``, by name.
    """
    Jp, Jm = float(obj(mu0 + v)), float(obj(mu0 - v))
    fd = (Jp - Jm) / 2.0
    jvp_rel = abs(float(dJ) - fd) / max(abs(fd), 1e-300)
    # the same direction read off the gradient: <g, v> — a third route, the adjoint's
    gv_rel = abs(float(np.dot(g, np.asarray(v))) - float(dJ)) / max(abs(float(dJ)), 1e-300)
    return types.SimpleNamespace(Jm=Jm, Jp=Jp, fd=fd, gv_rel=gv_rel, jvp_rel=jvp_rel)


def _the_lanes_gradient_at_the_fd_arms(
    ctx: "AbstractContextManager[Any]",
    mu_c: jax.Array,
    obj_l: Callable[[jax.Array], jax.Array],
    w: jax.Array,
) -> tuple:
    """The lane's gradient at the two FD arms, in the lane's FD context.

    Args:
        ctx: The FD context: the unfloored patch on the through lane, else a null one.
        mu_c: The control the lane differentiates at.
        obj_l: The lane's objective (`objective_of`).
        w: The lane's probe direction.

    Returns:
        ``(gm_l, gp_l)``.
    """
    with ctx:
        gp_l = np.asarray(jax.grad(obj_l)(mu_c + w))
        gm_l = np.asarray(jax.grad(obj_l)(mu_c - w))
    return gm_l, gp_l


def _the_lanes_tangent_and_gv_against_the_fd(
    dJ_l: jax.Array, fd_l: float, g_l: np.ndarray, w: jax.Array
) -> tuple:
    """The lane's tangent and ``<g, w>`` against its central FD, and the FD's side.

    Args:
        dJ_l: The lane's tangent along ``w``.
        fd_l: The lane's central FD along ``w``.
        g_l: The lane's gradient at ``mu_c``.
        w: The lane's probe direction.

    Returns:
        ``(gv_rel_l, jvp_rel_l, side)``.
    """
    side = "central"
    jvp_rel_l = abs(float(dJ_l) - fd_l) / max(abs(fd_l), 1e-300)
    gv_rel_l = abs(float(np.dot(g_l, np.asarray(w))) - float(dJ_l)) / max(abs(float(dJ_l)), 1e-300)
    return gv_rel_l, jvp_rel_l, side
