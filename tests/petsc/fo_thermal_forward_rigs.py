"""The thermal forward-mode rows' rig: the coupled-thermal MISMIP+ case and its builders.

The bundle, the solver's two heads over one backend, the composed thermal transient's cost,
and the norms and banking the rows in `test_fo_thermal_forward_mode` share.
"""

import json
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
    from typing import Any

    from jaxmali.solver.fo.head import FOBackend, FOSolver
    from jaxmali.solver.fo.solve import FOSolveContext

THERMAL_BUNDLE = "mismipplus_8000m_coupledtherm10y_gl"


THERMAL_RUN_DIR = "landice/mismipplus/spin_up/8000m/run_model"


THERMAL_SEED = 20260915


NORM_F_TOL = 1.0e-9


_IDENTITY_BAND = 1.0e-9


_SYMMETRY_BAND = 1.0e-9


_FD_TANGENT_BAND = 1.0e-6


_FD_HVP_BAND = 1.0e-5


_CHANNELS = ("u_edge", "u_layer", "heat", "flux", "seed")


def bank_thermal_artifact(name: str, **arrays: object) -> None:
    """Bank arrays as an ``.npz`` under the artifacts directory.

    Args:
        name: The file's name.
        **arrays: The arrays, by name.
    """
    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


def norm_rel(a: np.ndarray | jax.Array, b: np.ndarray | jax.Array) -> float:
    """The relative 2-norm difference of ``a`` from ``b``.

    Args:
        a: The array compared.
        b: The reference array.

    Returns:
        ``|a - b| / |b|``, the denominator floored at 1e-300.
    """
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def thermal_outs(rig: dict, slv: "FOSolver") -> Callable[[jax.Array, jax.Array, jax.Array], tuple]:
    """The thermal solve's outputs as a function of thickness, temperature and friction.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        slv: The FO solver head.

    Returns:
        ``f(h, t, mu)``, the head's ``solve_thermal`` at that state.
    """
    mesh, seed0 = rig["mesh"], rig["seed0"]

    def f(h: jax.Array, t: jax.Array, mu: jax.Array) -> tuple:
        st = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges), T=t, solver_seed=seed0)
        return slv.solve_thermal(mesh, st, {"muFriction": mu})

    return f


def _cell_mask_at(
    be: "FOBackend", h: np.ndarray | jax.Array, t0: jax.Array, mu0: jax.Array
) -> np.ndarray:
    theta = be.theta(
        {
            "thickness": np.asarray(h),
            "temperature": np.asarray(t0).T,
            "muFriction": np.asarray(mu0),
        }
    )
    return np.asarray(be.edge_semantics(theta)[1]).astype(np.float64)


def _mask_stable_support(rig: dict) -> tuple[np.ndarray, np.ndarray]:
    """The mask-stable support: the cells a thickness perturbation may touch.

    The filtered set is computed and returned rather than assumed: the cells a thickness
    perturbation may touch without moving ``mali_masks``' own cell mask. The rule is the fixture's,
    read off it rather than picked: drop every cell at ``thickness == 0`` (they sit on the
    ``thickness > 0`` predicate), every cell thinner than 1 m, and close the set twice under cell
    adjacency because the mask is a neighbour rule.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``(good, moved)``: the support, and the cells that flip under a probe direction, both banked
        by the caller.
    """
    be, h0 = rig["be"], np.asarray(rig["h0"])
    base = _cell_mask_at(be, h0, rig["t0"], rig["mu0"])
    r = np.random.default_rng(THERMAL_SEED)
    v = r.standard_normal(h0.shape) * 1e-4 * (1.0 + np.abs(h0))
    moved = np.union1d(
        np.flatnonzero(_cell_mask_at(be, h0 + 0.1 * v, rig["t0"], rig["mu0"]) != base),
        np.flatnonzero(_cell_mask_at(be, h0 - 0.1 * v, rig["t0"], rig["mu0"]) != base),
    )
    coc = np.asarray(be.static.adj.cells_on_cell)
    bad = set(int(c) for c in moved) | set(int(c) for c in np.flatnonzero(h0 <= 1.0))
    for _ in range(2):
        for c in list(bad):
            bad.update(int(x) for x in coc[c] if 0 <= x < h0.size)
    return np.array(sorted(set(range(h0.size)) - bad)), moved


def check_the_primitive_THERMAL_nodes_forward_and_transpose_are_the_default_nodes_BITWISE(
    rig: dict,
) -> None:
    """Gate 3: the primitive thermal node's forward and transpose are the default's, bitwise.

    Args:
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    heads = _both_heads_outputs_and_the_default_first_gradient(rig)
    g_repeat = jax.jit(jax.grad(heads.cost(rig["default"], 4), argnums=(0, 1, 2)))(
        heads.h0, heads.t0, heads.mu0
    )
    g_prim = jax.jit(jax.grad(heads.cost(rig["primitive"], 4), argnums=(0, 1, 2)))(
        heads.h0, heads.t0, heads.mu0
    )

    fwd_first = [norm_rel(heads.o_first[i], heads.o_repeat[i]) for i in range(5)]
    fwd_prim = [norm_rel(heads.o_prim[i], heads.o_repeat[i]) for i in range(5)]
    rev_first = [norm_rel(heads.g_first[i], g_repeat[i]) for i in range(3)]
    rev_prim = [norm_rel(g_prim[i], g_repeat[i]) for i in range(3)]

    bank_thermal_artifact(
        "fo_thermal_forward_mode_bitwise.npz",
        fwd_primitive_vs_default_repeat=np.array(fwd_prim),
        fwd_default_first_vs_repeat=np.array(fwd_first),
        rev_primitive_vs_default_repeat=np.array(rev_prim),
        rev_default_first_vs_repeat=np.array(rev_first),
        **{f"prim_{_CHANNELS[i]}": np.asarray(heads.o_prim[i]) for i in range(5)},
        **{f"default_{_CHANNELS[i]}": np.asarray(heads.o_repeat[i]) for i in range(5)},
    )
    print(
        f"\ngate 3 [{THERMAL_BUNDLE}]: forward primitive-vs-default-repeat "
        + " ".join(f"{_CHANNELS[i]} {fwd_prim[i]:.3e}" for i in range(5))
        + "; transpose "
        + " ".join(f"{n} {rev_prim[i]:.3e}" for i, n in enumerate(("dH", "dT", "dmu")))
        + "; the default's OWN first-vs-repeat floor forward "
        + " ".join(f"{fwd_first[i]:.3e}" for i in range(5))
        + " reverse "
        + " ".join(f"{rev_first[i]:.3e}" for i in range(3))
    )
    assert (
        heads.be.capabilities.derivative_modes
        and "forward" in heads.be.capabilities.derivative_modes
    )
    for i in range(5):
        assert fwd_prim[i] == 0.0, (_CHANNELS[i], fwd_prim[i])
    for i, n in enumerate(("dH", "dT", "dmu")):
        assert rev_prim[i] == 0.0, (n, rev_prim[i])
    # Coverage: the comparison can distinguish, i.e. the channels are not all zero
    for i in range(5):
        assert float(np.max(np.abs(heads.o_repeat[i]))) > 0.0, _CHANNELS[i]
    for i, n in enumerate(("dH", "dT", "dmu")):
        assert float(np.max(np.abs(g_repeat[i]))) > 0.0, n


def _both_heads_outputs_and_the_default_first_gradient(rig: dict) -> types.SimpleNamespace:
    """Both heads' outputs, a channel-weighted cost and the default node's first gradient.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``cost``, ``g_first``, ``h0``, ``mu0``, ``o_first``, ``o_prim``, ``o_repeat``,
        ``t0``, by name.
    """
    be = rig["be"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    f_def = jax.jit(thermal_outs(rig, rig["default"]))
    f_prim = jax.jit(thermal_outs(rig, rig["primitive"]))

    o_first = f_def(h0, t0, mu0)
    o_repeat = f_def(h0, t0, mu0)
    o_prim = f_prim(h0, t0, mu0)
    assert len(o_prim) == 5, f"the seeded thermal node carries five channels, got {len(o_prim)}"

    rng = np.random.default_rng(THERMAL_SEED)
    w = [
        jnp.asarray(rng.standard_normal(np.shape(x)) / max(1.0, float(np.max(np.abs(x)))))
        for x in o_repeat
    ]

    def cost(slv: "FOSolver", n_ct: int) -> Callable[[jax.Array, jax.Array, jax.Array], jax.Array]:
        def f(h: jax.Array, t: jax.Array, mu: jax.Array) -> jax.Array:
            o = thermal_outs(rig, slv)(h, t, mu)
            return cast("jax.Array", sum(jnp.vdot(w[i], o[i]) for i in range(n_ct)))

        return f

    # the default node drops `seed_out`'s cotangent, so the comparable functional is
    # the one over its four channels; the seed channel is the primitive's own
    # superset and is gated by the transpose identity below
    g_first = jax.jit(jax.grad(cost(rig["default"], 4), argnums=(0, 1, 2)))(h0, t0, mu0)
    return types.SimpleNamespace(
        be=be,
        cost=cost,
        g_first=g_first,
        h0=h0,
        mu0=mu0,
        o_first=o_first,
        o_prim=o_prim,
        o_repeat=o_repeat,
        t0=t0,
    )


def check_a_STIFFNESS_control_REACHES_the_thermal_node_on_BOTH_node_kinds(
    monkeypatch: pytest.MonkeyPatch, rig: dict
) -> None:
    """The thermal node traces the stiffness control, on both node kinds.

    Args:
        monkeypatch: The ``monkeypatch`` parameter.
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    from jaxmali.solver import base as solver_base
    from jaxmali.solver.fo.head import FOSolver

    stiff = _the_stiffness_pair_and_the_engine_nodes_reading(rig)
    for kind in ("default", "primitive"):
        slv = rig[kind]
        u1 = np.asarray(stiff.thermal_out(slv, stiff.s1)[0])
        g_th = np.asarray(
            jax.grad(lambda s, slv=slv: 0.5 * jnp.sum(stiff.w * stiff.thermal_out(slv, s)[0] ** 2))(
                stiff.s1
            )
        )
        stiff.rows[kind] = dict(
            fwd_vs_engine=norm_rel(u1, stiff.u_eng1),
            moved_from_s0=norm_rel(u1, stiff.u_eng0),
            grad_vs_engine=norm_rel(g_th, stiff.g_eng),
            grad_norm=float(np.linalg.norm(g_th)),
        )
    # 3. the heating channel along log s, against central FD on the node's own forward
    d = jnp.asarray(stiff.r.standard_normal(stiff.s0.shape))
    w2 = jnp.asarray(stiff.r.uniform(0.5, 1.5, (int(stiff.t0.shape[0]), int(stiff.t0.shape[1]))))

    def j_heat(s: jax.Array) -> jax.Array:
        return jnp.sum(w2 * stiff.thermal_out(rig["default"], s)[2])

    gd = float(jnp.sum(jax.grad(j_heat)(stiff.s1) * stiff.s1 * d))
    eps = 1.0e-4
    fd = (
        float(j_heat(stiff.s1 * jnp.exp(eps * d))) - float(j_heat(stiff.s1 * jnp.exp(-eps * d)))
    ) / (2 * eps)
    stiff.rows["heat_fd"] = dict(analytic=gd, fd=fd, rel=abs(gd - fd) / max(abs(fd), 1e-300))
    # 4. forward mode through the primitive node
    _, du = jax.jvp(
        lambda s: stiff.thermal_out(rig["primitive"], s)[0], (stiff.s1,), (stiff.s1 * d,)
    )
    up = np.asarray(stiff.thermal_out(rig["primitive"], stiff.s1 * jnp.exp(eps * d))[0])
    um = np.asarray(stiff.thermal_out(rig["primitive"], stiff.s1 * jnp.exp(-eps * d))[0])
    stiff.rows["jvp_fd"] = norm_rel(du, (up - um) / (2 * eps))
    _bank_and_assert_the_stiffness_rows(stiff.rows)

    # Negative control: the replaced behaviour — the control table without stiffness
    monkeypatch.setattr(solver_base, "CONTROL_TO_SOLVER_FIELD", (("mu_friction", "muFriction"),))
    assert solver_base.CONTROL_TO_SOLVER_FIELD == (("mu_friction", "muFriction"),), "no injection"
    old = FOSolver(stiff.be, rig["run"])
    u_old = np.asarray(stiff.thermal_out(old, stiff.s1)[0])
    assert norm_rel(u_old, stiff.u_eng1) > 1e-3 and norm_rel(u_old, stiff.u_eng0) <= 1e-10, (
        "the negative control did not fire: the replaced node reached the stiffness"
    )


def _the_stiffness_pair_and_the_engine_nodes_reading(rig: dict) -> types.SimpleNamespace:
    """The stiffness pair, the thermal forward of a stiffness, and the engine node's readings.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``g_eng``, ``r``, ``rows``, ``s0``, ``s1``, ``t0``, ``thermal_out``, ``u_eng0``,
        ``u_eng1``, ``w``, by name.
    """
    be, mesh, seed0 = rig["be"], rig["mesh"], rig["seed0"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    s0 = jnp.asarray(np.asarray(be.static.stiff_file, dtype=np.float64))
    r = np.random.default_rng(THERMAL_SEED + 298)
    s1 = s0 * jnp.exp(0.15 * jnp.asarray(r.standard_normal(s0.shape)))
    w = jnp.asarray(r.uniform(0.5, 1.5, mesh.n_edges))
    st = ModelState(H=h0, u_edge=jnp.zeros(mesh.n_edges), T=t0, solver_seed=seed0)

    def engine_u(s: jax.Array) -> jax.Array:
        return rig["default"].solve(mesh, st, {"muFriction": mu0, "stiffnessFactor": s})[0]

    def thermal_out(slv: "FOSolver", s: jax.Array) -> tuple:
        return slv.solve_thermal(mesh, st, {"muFriction": mu0, "stiffnessFactor": s})

    u_eng1, u_eng0 = np.asarray(engine_u(s1)), np.asarray(engine_u(s0))
    g_eng = np.asarray(jax.grad(lambda s: 0.5 * jnp.sum(w * engine_u(s) ** 2))(s1))
    rows: dict[Any, Any] = {}
    return types.SimpleNamespace(
        be=be,
        g_eng=g_eng,
        r=r,
        rows=rows,
        s0=s0,
        s1=s1,
        t0=t0,
        thermal_out=thermal_out,
        u_eng0=u_eng0,
        u_eng1=u_eng1,
        w=w,
    )


def _bank_and_assert_the_stiffness_rows(rows: dict) -> None:
    """Bank and print the stiffness rows, and assert their four clauses on both node kinds.

    Args:
        rows: Each node kind's readings against the engine, and the heating and jvp FD readings.
    """
    bank_thermal_artifact("s298_thermal_stiffness.npz", rows=np.asarray(json.dumps(rows)))
    print(f"\nstiffness through the thermal node [{THERMAL_BUNDLE}]: {json.dumps(rows)}")
    for kind in ("default", "primitive"):
        k = rows[kind]
        assert k["moved_from_s0"] > 1e-3, (kind, k)
        assert k["fwd_vs_engine"] <= 1e-10, (kind, k)
        assert k["grad_norm"] > 0.0 and k["grad_vs_engine"] <= 1e-8, (kind, k)
    assert rows["heat_fd"]["rel"] <= _FD_HVP_BAND, rows["heat_fd"]
    assert rows["jvp_fd"] <= _FD_TANGENT_BAND, rows["jvp_fd"]


def check_the_thermal_TANGENT_is_the_exact_transpose_of_the_thermal_pullback(
    monkeypatch: pytest.MonkeyPatch, rig: dict
) -> None:
    """Gate 4's first oracle, and the strong one: ``<w, J v> == <Jᵀ w, v>`` per channel.

    Args:
        monkeypatch: The ``monkeypatch`` parameter.
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    tlin = _the_primitive_jvp_with_its_newton_solves_counted(monkeypatch, rig)
    wall_jvp = time.perf_counter() - tlin.t_a
    newton_in_jvp = tlin.counts["newton"]
    segs = dict(tlin.be.last_tangent_segments)

    # the velocity channel against the baseline the block starts from
    fields = {
        "thickness": np.asarray(tlin.h0),
        "temperature": np.asarray(tlin.t0).T,
        "muFriction": np.asarray(tlin.mu0),
    }
    dth = {
        "thickness": np.asarray(tlin.v[0]),
        "temperature": np.ascontiguousarray(np.asarray(tlin.v[1]).T),
        "muFriction": np.asarray(tlin.v[2]),
    }
    tlin.counts["newton"] = 0
    du_file = np.asarray(tlin.be.tangent(dth, fields=fields, guess=tlin.be.last_seed))
    newton_in_direct = tlin.counts["newton"]
    velocity_rel = norm_rel(tlin.do[0], du_file[rig["primitive"].get_file_map()])

    rows = []
    for k in range(len(tlin.o0)):

        def cost_k(h: jax.Array, t: jax.Array, mu: jax.Array, _k: int = k) -> jax.Array:
            return jnp.vdot(tlin.w[_k], tlin.f(h, t, mu)[_k])

        gk = jax.jit(jax.grad(cost_k, argnums=(0, 1, 2)))(*tlin.th)
        fwd = float(jnp.vdot(tlin.w[k], tlin.do[k]))
        rev = float(sum(jnp.vdot(gk[i], tlin.v[i]) for i in range(3)))
        rows.append((fwd, rev, abs(fwd - rev) / max(abs(rev), 1e-300)))

    bank_thermal_artifact(
        "fo_thermal_tangent_transpose_identity.npz",
        forward=np.array([r[0] for r in rows]),
        reverse=np.array([r[1] for r in rows]),
        rel=np.array([r[2] for r in rows]),
        velocity_composed_vs_backend=velocity_rel,
        newton_in_jvp=newton_in_jvp,
        newton_in_direct_tangent=newton_in_direct,
        wall_jvp=wall_jvp,
        tangent_segments=np.array(
            [segs.get(k, np.nan) for k in ("jvp", "linear", "output_jvp", "thermal")]
        ),
        **{f"tangent_{_CHANNELS[k]}": np.asarray(tlin.do[k]) for k in range(len(tlin.o0))},
    )
    print(
        f"\ngate 4/5 [{THERMAL_BUNDLE}]: transpose identity "
        + " ".join(f"{_CHANNELS[k]} {rows[k][2]:.3e}" for k in range(len(rows)))
        + f"; velocity channel vs FOBackend.tangent {velocity_rel:.3e}; Newton in jvp "
        f"{newton_in_jvp}, in the direct tangent {newton_in_direct}; jvp wall "
        f"{wall_jvp:.2f}s, segments {segs}"
    )
    # the identity, per channel
    for k in range(len(rows)):
        assert rows[k][2] < _IDENTITY_BAND, (_CHANNELS[k], rows[k])
        # Coverage: a channel whose functional is zero cannot fail the identity
        assert abs(rows[k][1]) > 0.0, _CHANNELS[k]
    # the velocity channel is the baseline's, bitwise
    assert velocity_rel == 0.0, velocity_rel
    # gate 5: the composed tangent adds no forward solve beyond the program's primal
    assert newton_in_jvp == 1, newton_in_jvp
    assert newton_in_direct == 0, newton_in_direct
    # ...and the thermal channels cost one traversal, not a second linear solve
    assert segs["thermal"] > 0.0 and segs["linear"] >= 0.0


def _the_primitive_jvp_with_its_newton_solves_counted(
    monkeypatch: pytest.MonkeyPatch, rig: dict
) -> types.SimpleNamespace:
    """The primitive node's jvp along a random direction, with its Newton solves counted.

    Args:
        monkeypatch: Patches `FOSolveContext.solve` with a counting wrapper.
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``counts``, ``do``, ``f``, ``h0``, ``mu0``, ``o0``, ``t0``, ``t_a``, ``th``, ``v``,
        ``w``, by name.
    """
    be = rig["be"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    # The row's precondition: gate 5 counts the primal's own Newton solve, so no u* may be stored
    # for this state at entry. Selected after the composed-scan rows, the rig's module-scoped store
    # serves it and the row reads 0 Newton (measured); alone it passes. The store rows' own idiom
    # clears it.
    be.u_store.clear()
    th = (h0, t0, mu0)
    f = thermal_outs(rig, rig["primitive"])
    o0 = jax.jit(f)(th[0], th[1], th[2])
    rng = np.random.default_rng(THERMAL_SEED)
    w = [
        jnp.asarray(rng.standard_normal(np.shape(x)) / max(1.0, float(np.max(np.abs(x)))))
        for x in o0
    ]
    v = (
        jnp.asarray(rng.standard_normal(np.shape(h0)) * 1e-3 * (1.0 + np.abs(h0))),
        jnp.asarray(rng.standard_normal(np.shape(t0)) * 1e-3),
        jnp.asarray(rng.standard_normal(np.shape(mu0)) * 1e-3 * (1.0 + np.abs(mu0))),
    )

    from jaxmali.solver.fo.solve import FOSolveContext

    counts = {"newton": 0}
    orig = FOSolveContext.solve

    def counting_solve(self: "FOSolveContext", *a: object, **k: object) -> object:
        counts["newton"] += 1
        return orig(self, *cast("Any", a), **cast("dict[str, Any]", k))

    monkeypatch.setattr(FOSolveContext, "solve", counting_solve)

    counts["newton"] = 0
    t_a = time.perf_counter()
    _, do = jax.jit(lambda t_, d_: jax.jvp(lambda a, b, c: f(a, b, c), t_, d_))(th, v)
    return types.SimpleNamespace(
        be=be, counts=counts, do=do, f=f, h0=h0, mu0=mu0, o0=o0, t0=t0, t_a=t_a, th=th, v=v, w=w
    )


def check_the_thermal_TANGENT_and_HVP_against_FD_on_a_MASK_STABLE_support(rig: dict) -> None:
    """Gate 4's independent oracle, with the fixture's own staircase filtered out and reported.

    Args:
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    ms = _the_weighted_cost_and_a_mask_stable_direction(rig)

    ana = _the_tangent_and_hvp_along_the_direction(ms.cost, ms.f, ms.th, ms.v)
    for eps in (1.0, 0.3, 0.1):
        arms_o, arms_g = {}, {}
        for s in (+1.0, -1.0):
            arm = tuple(ms.th[i] + s * eps * ms.v[i] for i in range(3))
            ana.flips[(eps, s)] = int(
                (_cell_mask_at(ms.be, arm[0], ms.t0, ms.mu0) != ms.base_mask).sum()
            )
            arms_o[s] = jax.jit(ms.f)(*arm)
            arms_g[s] = jax.jit(jax.grad(ms.cost, argnums=(0, 1, 2)))(*arm)
        tan = []
        for k in range(len(ms.o0)):
            fd = (np.asarray(arms_o[+1.0][k]) - np.asarray(arms_o[-1.0][k])) / (2.0 * eps)
            tan.append(norm_rel(fd, ana.do[k]))
        fdg = [np.asarray((arms_g[+1.0][i] - arms_g[-1.0][i]) / (2.0 * eps)) for i in range(3)]
        m_h = (
            float(np.linalg.norm(np.concatenate([(a - b).ravel() for a, b in zip(fdg, ana.an_h)])))
            / ana.den_h
        )
        ana.sweep[eps] = (tan, m_h)

    # the HVP's own exact check: the Hessian of a scalar is symmetric
    v2 = _a_second_mask_stable_direction(ms.good, ms.h0, ms.mu0, ms.t0)
    hsym = _the_hessians_symmetry(ms.cost, ana.hv, ms.th, ms.v, v2)

    best = min(ana.sweep, key=lambda e: ana.sweep[e][1])
    bank_thermal_artifact(
        "fo_thermal_tangent_hvp_fd.npz",
        mask_stable_support=ms.good,
        filtered_cells=ms.moved,
        thickness_at_filtered=np.asarray(ms.h0)[ms.moved],
        eps=np.array(sorted(ana.sweep)),
        tangent_M=np.array([ana.sweep[e][0] for e in sorted(ana.sweep)]),
        hvp_M=np.array([ana.sweep[e][1] for e in sorted(ana.sweep)]),
        flips=np.array([ana.flips[(e, s)] for e in sorted(ana.sweep) for s in (+1.0, -1.0)]),
        symmetry_a=hsym.sym_a,
        symmetry_b=hsym.sym_b,
        symmetry_rel=hsym.sym_rel,
        hvp=np.concatenate([x.ravel() for x in ana.an_h]),
    )
    print(
        f"\ngate 4 FD [{THERMAL_BUNDLE}]: FILTERED {ms.moved.size} cells "
        f"(thickness {np.unique(np.asarray(ms.h0)[ms.moved])}) — the support is {ms.good.size} of "
        f"{np.shape(ms.h0)[0]}; mask flips on every arm {sorted(set(ana.flips.values()))}; "
        f"HVP symmetry {hsym.sym_rel:.3e}"
    )
    for eps in sorted(ana.sweep, reverse=True):
        tan, m_h = ana.sweep[eps]
        print(
            f"   eps={eps:<5}: tangent "
            + " ".join(f"{_CHANNELS[k]} {tan[k]:.2e}" for k in range(len(tan)))
            + f" | HVP M {m_h:.3e}"
        )

    # Coverage: the census must be able to fail, and it did on the unfiltered direction
    assert ms.moved.size > 0, (
        "the filtered set is empty — this fixture's staircase is what conditions the "
        "arm, and a row that filters nothing is not the row that was written"
    )
    assert set(ana.flips.values()) == {0}, ana.flips
    assert ana.den_h > 0.0
    tan_best, m_best = ana.sweep[best]
    for k in range(len(tan_best)):
        assert tan_best[k] < _FD_TANGENT_BAND, (_CHANNELS[k], best, tan_best[k])
    assert m_best < _FD_HVP_BAND, (best, m_best)
    assert hsym.sym_rel < _SYMMETRY_BAND, hsym.sym_rel


def _the_weighted_cost_and_a_mask_stable_direction(rig: dict) -> types.SimpleNamespace:
    """A channel-weighted cost and a direction whose thickness part is on the mask-stable support.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``base_mask``, ``be``, ``cost``, ``f``, ``good``, ``h0``, ``moved``, ``mu0``, ``o0``,
        ``t0``, ``th``, ``v``, by name.
    """
    be = rig["be"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    th = (h0, t0, mu0)
    f = thermal_outs(rig, rig["primitive"])
    good, moved = _mask_stable_support(rig)
    base_mask = _cell_mask_at(be, h0, t0, mu0)

    o0 = jax.jit(f)(*th)
    rng = np.random.default_rng(THERMAL_SEED)
    w = [
        jnp.asarray(rng.standard_normal(np.shape(x)) / max(1.0, float(np.max(np.abs(x)))))
        for x in o0
    ]

    def cost(h: jax.Array, t: jax.Array, mu: jax.Array) -> jax.Array:
        o = f(h, t, mu)
        return cast("jax.Array", sum(jnp.vdot(w[i], o[i]) for i in range(len(o))))

    r = np.random.default_rng(77)
    dh = np.zeros(np.shape(h0))
    dh[good] = r.standard_normal(good.size) * 1e-3 * (1.0 + np.abs(np.asarray(h0)[good]))
    v = (
        jnp.asarray(dh),
        jnp.asarray(r.standard_normal(np.shape(t0)) * 1e-3),
        jnp.asarray(r.standard_normal(np.shape(mu0)) * 1e-3 * (1.0 + np.abs(np.asarray(mu0)))),
    )
    return types.SimpleNamespace(
        base_mask=base_mask,
        be=be,
        cost=cost,
        f=f,
        good=good,
        h0=h0,
        moved=moved,
        mu0=mu0,
        o0=o0,
        t0=t0,
        th=th,
        v=v,
    )


def _the_tangent_and_hvp_along_the_direction(
    cost: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
    f: Callable[[jax.Array, jax.Array, jax.Array], tuple],
    th: tuple[jax.Array, jax.Array, jax.Array],
    v: tuple[jax.Array, jax.Array, jax.Array],
) -> types.SimpleNamespace:
    """The tangent and the HVP along the direction, with empty sweep and flip-census tables.

    Args:
        cost: The channel-weighted cost of ``(h, t, mu)``.
        f: The primitive head's outputs of ``(h, t, mu)``.
        th: The point, ``(h0, t0, mu0)``.
        v: The direction, its thickness part on the mask-stable support.

    Returns:
        ``an_h``, ``den_h``, ``do``, ``flips``, ``hv``, ``sweep``, by name.
    """
    _, do = jax.jit(lambda t_, d_: jax.jvp(lambda a, b, c: f(a, b, c), t_, d_))(th, v)
    hv = jax.jit(lambda t_, d_: jax.jvp(jax.grad(cost, argnums=(0, 1, 2)), t_, d_))(th, v)[1]
    an_h = [np.asarray(x) for x in hv]
    den_h = float(np.linalg.norm(np.concatenate([x.ravel() for x in an_h])))

    sweep: dict[Any, Any] = {}
    flips: dict[Any, Any] = {}
    return types.SimpleNamespace(an_h=an_h, den_h=den_h, do=do, flips=flips, hv=hv, sweep=sweep)


def _a_second_mask_stable_direction(
    good: np.ndarray, h0: jax.Array, mu0: jax.Array, t0: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """A second direction, its thickness part on the mask-stable support.

    Args:
        good: The mask-stable support's cells.
        h0: The initial thickness.
        mu0: The initial basal friction.
        t0: The initial temperature, layers by cells.

    Returns:
        ``v2``.
    """
    r2 = np.random.default_rng(78)
    dh2 = np.zeros(np.shape(h0))
    dh2[good] = r2.standard_normal(good.size) * 1e-3 * (1.0 + np.abs(np.asarray(h0)[good]))
    v2 = (
        jnp.asarray(dh2),
        jnp.asarray(r2.standard_normal(np.shape(t0)) * 1e-3),
        jnp.asarray(r2.standard_normal(np.shape(mu0)) * 1e-3 * (1.0 + np.abs(np.asarray(mu0)))),
    )
    return v2


def _the_hessians_symmetry(
    cost: Callable[[jax.Array, jax.Array, jax.Array], jax.Array],
    hv: tuple,
    th: tuple[jax.Array, jax.Array, jax.Array],
    v: tuple[jax.Array, jax.Array, jax.Array],
    v2: tuple[jax.Array, jax.Array, jax.Array],
) -> types.SimpleNamespace:
    """The Hessian's symmetry: ``<v2, H v>`` against ``<v, H v2>``, and their relative gap.

    Args:
        cost: The channel-weighted cost of ``(h, t, mu)``.
        hv: The HVP along ``v``.
        th: The point, ``(h0, t0, mu0)``.
        v: The first direction.
        v2: The second direction.

    Returns:
        ``sym_a``, ``sym_b``, ``sym_rel``, by name.
    """
    hv2 = jax.jit(lambda t_, d_: jax.jvp(jax.grad(cost, argnums=(0, 1, 2)), t_, d_))(th, v2)[1]
    sym_a = float(sum(jnp.vdot(v2[i], hv[i]) for i in range(3)))
    sym_b = float(sum(jnp.vdot(v[i], hv2[i]) for i in range(3)))
    sym_rel = abs(sym_a - sym_b) / max(abs(sym_a), 1e-300)
    return types.SimpleNamespace(sym_a=sym_a, sym_b=sym_b, sym_rel=sym_rel)


def check_jvp_and_jvp_of_grad_COMPOSE_through_the_production_thermal_scan(
    composed: dict, rig: dict
) -> None:
    """Gate 7 — the capability, and the reason this module exists.

    Args:
        composed: The production thermal composition over both node kinds.
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    cap = _the_trajectory_cost_and_both_nodes_gradients(composed, rig)
    grad_rel = norm_rel(cap.g_prim, cap.g_repeat)

    # Which branch each step'S tangent took: the output map is applied to `du` directly when `keep`
    # is a constant, and `keep_traced` is evaluated per call — so the row reads the backend's record
    # across the scan rather than assuming the branch the unit row measured at one state.
    # `n_branch0` because the rig's backend is module-scoped.
    n_branch0 = len(cap.be.tangent_branches)
    t_a = time.perf_counter()
    j0, dj = jax.jit(lambda m, d: jax.jvp(cap.cost(rig["primitive"]), (m,), (d,)))(cap.mu0, cap.v)
    wall_jvp = time.perf_counter() - t_a
    jvp_branches = list(cap.be.tangent_branches[n_branch0:])
    gv = float(jnp.vdot(cap.g_prim, cap.v))
    jvp_vs_adjoint = abs(float(dj) - gv) / max(abs(gv), 1e-300)

    hvpfd = _the_trajectory_hvp_and_its_central_fd(cap.cost, dj, cap.mu0, rig, cap.v)

    bank_thermal_artifact(
        "fo_thermal_scan_capability.npz",
        objective=float(j0),
        jvp=float(dj),
        adjoint_gv=gv,
        fd_objective=hvpfd.fd_j,
        jvp_vs_adjoint=jvp_vs_adjoint,
        jvp_vs_fd=hvpfd.jvp_vs_fd,
        hvp=np.asarray(hvpfd.hv),
        hvp_vs_fd=hvpfd.hvp_vs_fd,
        grad_primitive_vs_default_repeat=grad_rel,
        grad_default_first_vs_repeat=cap.grad_floor,
        n_steps=cap.n_steps,
        eps=hvpfd.eps,
        wall_jvp=wall_jvp,
        wall_jvp_of_grad=hvpfd.wall_hvp,
    )
    print(
        f"\ngate 7 [{THERMAL_BUNDLE}, {cap.n_steps} composed steps]: the default node RAISES; "
        f"grad primitive-vs-default-repeat {grad_rel:.3e} (the default's own floor "
        f"{cap.grad_floor:.3e}); jvp {float(dj):.9e} vs the adjoint's <g,v> {jvp_vs_adjoint:.3e} "
        f"and vs central FD {hvpfd.jvp_vs_fd:.3e}; jvp(grad) vs FD of the gradient M "
        f"{hvpfd.hvp_vs_fd:.3e}; walls jvp {wall_jvp:.1f}s, jvp(grad) {hvpfd.wall_hvp:.1f}s"
    )
    # Coverage: the objective must actually depend on mu, or every rel below is 0/0
    assert abs(gv) > 0.0 and float(np.linalg.norm(np.asarray(hvpfd.hv))) > 0.0
    assert cap.be.n_tangents > 0 and cap.be.n_hvps > 0, (cap.be.n_tangents, cap.be.n_hvps)
    # the scan's tangent took the `apply` branch at every step — one entry per
    # composed step for the jvp, and nothing in the whole row traced `keep` or fell
    # back to the replaced `jvp` spelling
    print(f"  tangent branches through the jvp scan: {jvp_branches}")
    assert len(jvp_branches) == cap.n_steps and set(jvp_branches) == {"apply"}, jvp_branches
    assert set(cap.be.tangent_branches[n_branch0:]) == {"apply"}, cap.be.tangent_branches[
        n_branch0:
    ]
    assert grad_rel == 0.0, (grad_rel, cap.grad_floor)
    assert jvp_vs_adjoint < _IDENTITY_BAND, jvp_vs_adjoint
    assert hvpfd.jvp_vs_fd < _FD_TANGENT_BAND, hvpfd.jvp_vs_fd
    assert hvpfd.hvp_vs_fd < _FD_HVP_BAND, hvpfd.hvp_vs_fd


def _the_trajectory_cost_and_both_nodes_gradients(
    composed: dict, rig: dict
) -> types.SimpleNamespace:
    """The trajectory cost per head, the default's jvp refusal, and both nodes' gradients.

    Args:
        composed: The production thermal composition: its configuration, processes and state.
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``cost``, ``g_prim``, ``g_repeat``, ``grad_floor``, ``mu0``, ``n_steps``, ``v``, by
        name.
    """
    from jaxmali.core.controls import Controls
    from jaxmali.model import forward

    be, mesh = rig["be"], rig["mesh"]
    cfg, procs, state0 = composed["cfg"], composed["procs"], composed["state0"]
    n_steps, dt = 3, 0.5
    w = jnp.asarray(np.random.default_rng(THERMAL_SEED).standard_normal(mesh.n_cells))

    def cost(slv: "FOSolver") -> Callable[[jax.Array], jax.Array]:
        p = procs(slv)

        def f(mu: jax.Array) -> jax.Array:
            traj = forward(
                mesh,
                cfg,
                state0,
                Controls(mu_friction=mu),
                p,
                dt=dt,
                n_steps=n_steps,
                observe=lambda m, s: s.H,
            )
            return jnp.sum(w * traj.observed[-1])

        return f

    mu0 = rig["mu0"]
    r = np.random.default_rng(31)
    v = jnp.asarray(r.standard_normal(np.shape(mu0)) * 1e-3 * (1.0 + np.abs(np.asarray(mu0))))

    with pytest.raises(TypeError, match="forward-mode autodiff"):
        jax.jvp(cost(rig["default"]), (mu0,), (v,))

    g_first = jax.jit(jax.grad(cost(rig["default"])))(mu0)
    g_repeat = jax.jit(jax.grad(cost(rig["default"])))(mu0)
    g_prim = jax.jit(jax.grad(cost(rig["primitive"])))(mu0)
    grad_floor = norm_rel(g_first, g_repeat)
    return types.SimpleNamespace(
        be=be,
        cost=cost,
        g_prim=g_prim,
        g_repeat=g_repeat,
        grad_floor=grad_floor,
        mu0=mu0,
        n_steps=n_steps,
        v=v,
    )


def _the_trajectory_hvp_and_its_central_fd(
    cost: "Callable[[FOSolver], Callable[[jax.Array], jax.Array]]",
    dj: jax.Array,
    mu0: jax.Array,
    rig: dict,
    v: jax.Array,
) -> types.SimpleNamespace:
    """The primitive node's jvp of the gradient, timed, and central FD of the cost and gradient.

    Args:
        cost: Builds the trajectory cost of the friction through a head.
        dj: The primitive node's jvp of the cost along ``v``.
        mu0: The initial basal friction.
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        v: The friction direction.

    Returns:
        ``eps``, ``fd_j``, ``hv``, ``hvp_vs_fd``, ``jvp_vs_fd``, ``wall_hvp``, by name.
    """
    t_a = time.perf_counter()
    _, hv = jax.jit(lambda m, d: jax.jvp(jax.grad(cost(rig["primitive"])), (m,), (d,)))(mu0, v)
    wall_hvp = time.perf_counter() - t_a

    eps = 0.3
    fp = float(jax.jit(cost(rig["primitive"]))(mu0 + eps * v))
    fm = float(jax.jit(cost(rig["primitive"]))(mu0 - eps * v))
    fd_j = (fp - fm) / (2.0 * eps)
    jvp_vs_fd = abs(fd_j - float(dj)) / max(abs(fd_j), 1e-300)
    gp = np.asarray(jax.jit(jax.grad(cost(rig["primitive"])))(mu0 + eps * v))
    gm = np.asarray(jax.jit(jax.grad(cost(rig["primitive"])))(mu0 - eps * v))
    hvp_vs_fd = norm_rel((gp - gm) / (2.0 * eps), hv)
    return types.SimpleNamespace(
        eps=eps, fd_j=fd_j, hv=hv, hvp_vs_fd=hvp_vs_fd, jvp_vs_fd=jvp_vs_fd, wall_hvp=wall_hvp
    )


def composed_cost(rig: dict, composed: dict, slv: "FOSolver") -> Callable[[jax.Array], jax.Array]:
    """A random linear functional of the composed thermal transient's final state.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        composed: The production thermal composition: its configuration, processes and state.
        slv: The FO solver head the composition's velocity runs on.

    Returns:
        The cost as a function of the friction control.
    """
    from jaxmali.core.controls import Controls
    from jaxmali.model import forward

    mesh = rig["mesh"]
    cfg, procs, state0 = composed["cfg"], composed["procs"], composed["state0"]
    w = jnp.asarray(np.random.default_rng(THERMAL_SEED).standard_normal(mesh.n_cells))
    p = procs(slv)

    def f(mu: jax.Array) -> jax.Array:
        traj = forward(
            mesh,
            cfg,
            state0,
            Controls(mu_friction=mu),
            p,
            dt=0.5,
            n_steps=3,
            observe=lambda m, s: s.H,
        )
        return jnp.sum(w * traj.observed[-1])

    return f


def the_first_refill_call_and_its_fill_count(
    bwd: types.SimpleNamespace, call: Callable
) -> types.SimpleNamespace:
    """The composed call under the refill retention, and the fill log's length before it.

    Args:
        bwd: The composed call from a released context
            (`_the_composed_call_from_a_released_context`).
        call: The jitted composed ``jvp(grad)``.

    Returns:
        ``f1``, ``g_re1``, ``hv_re1``, ``refills``, by name.
    """
    from jaxmali.solver.fo.solve import JACOBIAN_RETENTION_ENV

    os.environ[JACOBIAN_RETENTION_ENV] = "refill"
    f1 = len(bwd.ctx.fill_log)
    g_re1, hv_re1 = call(bwd.mu0, bwd.v)
    jax.block_until_ready(hv_re1)
    refills: dict[Any, Any] = {}
    return types.SimpleNamespace(f1=f1, g_re1=g_re1, hv_re1=hv_re1, refills=refills)


def assert_the_fused_call_is_the_two_calls_in_either_order(
    bwd: types.SimpleNamespace, seeds: types.SimpleNamespace
) -> None:
    """Assert the fused adjoint-jvp is the adjoint and the HVP bitwise, run first or last.

    Args:
        bwd: The composed call from a released context
            (`_the_composed_call_from_a_released_context`).
        seeds: The fused calls' inputs at the initial state
            (`_the_fused_calls_inputs_at_the_initial_state`).
    """
    g_a = bwd.be.adjoint(seeds.seed, **seeds.kw)
    hv_a = bwd.be.hvp(
        seeds.seed, seeds.vd, seed_dot=seeds.dseed, thermal_cotangents_dot=seeds.dcots, **seeds.kw
    )
    g_f, hv_f = bwd.be.adjoint_jvp(
        seeds.seed, seeds.vd, seed_dot=seeds.dseed, thermal_cotangents_dot=seeds.dcots, **seeds.kw
    )
    # order B: the fused call first, on a fresh linearization (the memo evicted), then the two
    bwd.be.lin, bwd.be.lin_key = None, None
    assert bwd.be.lin is None  # the eviction landed
    g_f2, hv_f2 = bwd.be.adjoint_jvp(
        seeds.seed, seeds.vd, seed_dot=seeds.dseed, thermal_cotangents_dot=seeds.dcots, **seeds.kw
    )
    g_b = bwd.be.adjoint(seeds.seed, **seeds.kw)
    hv_b = bwd.be.hvp(
        seeds.seed, seeds.vd, seed_dot=seeds.dseed, thermal_cotangents_dot=seeds.dcots, **seeds.kw
    )
    for n in seeds.wrt:
        assert np.array_equal(np.asarray(g_f[n]), np.asarray(g_a[n])), n
        assert np.array_equal(np.asarray(hv_f[n]), np.asarray(hv_a[n])), n
        assert np.array_equal(np.asarray(g_f2[n]), np.asarray(g_b[n])), n
        assert np.array_equal(np.asarray(hv_f2[n]), np.asarray(hv_b[n])), n
    # and the two linearizations of one theta agree at the fresh-context class or better
    for n in seeds.wrt:
        assert norm_rel(g_f2[n], g_f[n]) < 1e-9 and norm_rel(hv_f2[n], hv_f[n]) < 1e-9, n


def restore_the_jacobian_retention(prev: str | None) -> None:
    """Restore the Jacobian retention's environment setting to its value at entry.

    Args:
        prev: The retention setting at entry; None where it is unset.
    """
    from jaxmali.solver.fo.solve import JACOBIAN_RETENTION_ENV

    if prev is None:
        os.environ.pop(JACOBIAN_RETENTION_ENV, None)
    else:
        os.environ[JACOBIAN_RETENTION_ENV] = prev
