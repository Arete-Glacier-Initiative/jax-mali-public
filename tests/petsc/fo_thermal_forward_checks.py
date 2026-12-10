"""The thermal forward-mode rows' checks: tangents, second order and the derivative stores.

Each check is one row's body in `test_fo_thermal_forward_mode`, over the rig in
`fo_thermal_forward_rigs`.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fo_thermal_forward_rigs import (
    THERMAL_BUNDLE,
    THERMAL_SEED,
    assert_the_fused_call_is_the_two_calls_in_either_order,
    bank_thermal_artifact,
    composed_cost,
    norm_rel,
    restore_the_jacobian_retention,
    the_first_refill_call_and_its_fill_count,
)

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext


def check_the_composed_backward_step_is_ONE_callback_TWO_transposes_and_NO_tangent_solve(
    composed: dict, rig: dict
) -> None:
    """The composed backward's structure, and the fused call's order independence.

    Args:
        composed: The production thermal composition over both node kinds.
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    bwd = _the_composed_call_from_a_released_context(composed, rig)
    for r in bwd.log:
        if r["key"] not in bwd.keys:
            bwd.keys.append(r["key"])
    backward_tangent_solves, by_caller, n, per_key = _bank_the_per_state_solve_counts(
        bwd.calls, bwd.keys, bwd.log
    )
    for r in bwd.fills:
        by_caller[r["caller"]] = by_caller.get(r["caller"], 0) + 1
    print(
        f"  fills by caller: {by_caller}; (caller, state, u) "
        f"{[(r['caller'], r['key'][:8], r['u'][:8]) for r in bwd.fills]}"
    )
    # ...and since the addendum's J retention the n - 1 backward adopts are restores:
    # the forward tangent's fill at each state is kept and put back, S recomputed
    assert by_caller.get("ensure", 0) == n and by_caller.get("restore", 0) == n - 1, by_caller
    assert by_caller.get("adopt", 0) == 0 and by_caller.get("solve", 0) == 0, by_caller
    assert len(bwd.fills) == 2 * n - 1, len(bwd.fills)
    # Retained vs refill, bitwise: the same composed call with the store bypassed. Two
    # warm repeats per spelling, because the row's first composed call carries the fresh
    # context's one-ulp first solve (the memo's "compare against a repeat"): each
    # spelling's own repeat floor is printed, and the cross is asserted bitwise.

    call = jax.jit(lambda m, d: jax.jvp(jax.grad(bwd.f), (m,), (d,)))
    g_ret1, hv_ret1 = call(bwd.mu0, bwd.v)
    ret = _the_warm_retained_repeat_and_its_restored_jacobian(bwd.be, call, bwd.ctx, bwd.mu0, bwd.v)
    try:
        rf = the_first_refill_call_and_its_fill_count(bwd, call)
        for r in bwd.ctx.fill_log[rf.f1 :]:
            rf.refills[r["caller"]] = rf.refills.get(r["caller"], 0) + 1
        rfl = _the_warm_refill_repeat(call, bwd.ctx, bwd.mu0, bwd.v)
    finally:
        restore_the_jacobian_retention(ret.prev)
    print(f"  retained solves (state, T/N, rhs, out, ksp): {ret.solves_ret}")
    print(f"  refill   solves (state, T/N, rhs, out, ksp): {rfl.solves_re}")
    print(f"  refill fills (caller, state, u): {rfl.fills_re}")
    floors = dict(
        retained=(norm_rel(ret.g_ret2, g_ret1), norm_rel(ret.hv_ret2, hv_ret1)),
        refill=(norm_rel(rfl.g_re2, rf.g_re1), norm_rel(rfl.hv_re2, rf.hv_re1)),
        cross=(norm_rel(rfl.g_re2, ret.g_ret2), norm_rel(rfl.hv_re2, ret.hv_ret2)),
    )
    n_diff = (
        int(np.sum(np.asarray(ret.g_ret2) != np.asarray(rfl.g_re2))),
        int(np.sum(np.asarray(ret.hv_ret2) != np.asarray(rfl.hv_re2))),
    )
    print(
        f"  refill fills by caller: {rf.refills}; repeat floors (theta_bar, Hv) retained "
        f"{floors['retained'][0]:.2e}/{floors['retained'][1]:.2e}, refill "
        f"{floors['refill'][0]:.2e}/{floors['refill'][1]:.2e}; retained-vs-refill "
        f"{floors['cross'][0]:.2e}/{floors['cross'][1]:.2e} ({n_diff} entries differ)"
    )
    assert rf.refills.get("adopt", 0) == n - 1 and rf.refills.get("restore", 0) == 0, rf.refills
    assert np.array_equal(np.asarray(ret.g_ret2), np.asarray(rfl.g_re2)), (
        f"theta_bar differs between retained and refill: {floors}"
    )
    assert np.array_equal(np.asarray(ret.hv_ret2), np.asarray(rfl.hv_re2)), (
        f"Hv differs between retained and refill: {floors}"
    )
    _assert_two_transposes_and_one_tangent_per_state(
        backward_tangent_solves, bwd.calls, bwd.keys, n, per_key
    )
    seeds = _the_fused_calls_inputs_at_the_initial_state(bwd.be, bwd.log, bwd.mu0, rig, bwd.v)
    # order A: the standalone operators first, then the fused call
    assert_the_fused_call_is_the_two_calls_in_either_order(bwd, seeds)


def _the_composed_call_from_a_released_context(composed: dict, rig: dict) -> types.SimpleNamespace:
    """One composed jvp(grad) from a released context, and its logs and host-call counts.

    Args:
        composed: The production thermal composition: its configuration, processes and state.
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``calls``, ``ctx``, ``f``, ``fills``, ``keys``, ``log``, ``mu0``, ``v``, by name.
    """
    be = rig["be"]
    f = composed_cost(rig, composed, rig["primitive"])
    mu0 = rig["mu0"]
    v = jnp.asarray(
        np.random.default_rng(31).standard_normal(np.shape(mu0))
        * 1e-3
        * (1.0 + np.abs(np.asarray(mu0)))
    )
    # The row's precondition, established rather than assumed: the fill counts below are those of a
    # scan whose states the context holds none of at entry. The rig's backend is module-scoped, and
    # a u* store hit at the state the context holds is served in place — no install, so the forward
    # tangent there finds J current and logs no `ensure`, and the backward at that state then
    # `adopt`s instead of `restore`s. In file order the composed-scan row before this one leaves the
    # context at its step-3 state and the precondition holds by accident; selected after the FD rows
    # alone (`-k`) the context holds state0 and the row reads {ensure: 2, restore: 1, adopt: 1} — a
    # row-order artifact, not a fill. Release the held linearization so the measurement is the same
    # in any order.
    be.lin = None
    be.lin_key = None
    # ...and the stores: selected after the composed-scan rows, the context's J store and the
    # backend's u* store still hold this scan's states from them, and the row reads {restore: 5}
    # with no `ensure` (measured); alone it passes. The file's own idiom (the gradient-only and
    # store rows) clears both.
    be.u_store.clear()
    if be.ctx is not None:
        be.ctx.jac_store.clear()
    ctx = be.ctx
    n0 = len(ctx.linear_solve_log) if ctx is not None else 0
    f0 = len(ctx.fill_log) if ctx is not None else 0
    c0 = (be.n_tangents, be.n_adjoints, be.n_hvps, be.n_fused, be.n_tangent_reuses)
    g, hv = jax.jit(lambda m, d: jax.jvp(jax.grad(f), (m,), (d,)))(mu0, v)
    jax.block_until_ready(hv)
    ctx = be.ctx
    log = list(ctx.linear_solve_log)[n0:]
    fills = list(ctx.fill_log)[f0:]
    calls = tuple(
        b - a
        for a, b in zip(
            c0, (be.n_tangents, be.n_adjoints, be.n_hvps, be.n_fused, be.n_tangent_reuses)
        )
    )
    keys: list[Any] = []
    return types.SimpleNamespace(
        be=be, calls=calls, ctx=ctx, f=f, fills=fills, keys=keys, log=log, mu0=mu0, v=v
    )


def _bank_the_per_state_solve_counts(calls: tuple[int, ...], keys: list, log: list[dict]) -> tuple:
    """Count the transposes and tangent solves per state, and bank and print them.

    Args:
        calls: The host calls the composed call made: tangent, adjoint, HVP, fused and stash hits.
        keys: The state keys, in the order the log first visits them.
        log: The composed call's linear-solve log rows.

    Returns:
        ``(backward_tangent_solves, by_caller, n, per_key)``.
    """
    per_key = {
        k: (
            sum(1 for r in log if r["key"] == k and r["transpose"]),
            sum(1 for r in log if r["key"] == k and not r["transpose"]),
        )
        for k in keys
    }
    # the forward's tangent solves come before the first transpose; the backward's after
    first_t = next(i for i, r in enumerate(log) if r["transpose"])
    backward_tangent_solves = sum(1 for r in log[first_t:] if not r["transpose"])
    bank_thermal_artifact(
        "fo_composed_backward_structure.npz",
        per_key_transposes=np.array([per_key[k][0] for k in keys]),
        per_key_tangents=np.array([per_key[k][1] for k in keys]),
        backward_tangent_solves=backward_tangent_solves,
        calls=np.array(calls),
        n_steps=3,
    )
    print(
        f"\ncomposed backward [{THERMAL_BUNDLE}, 3 steps]: per state (transposes, tangent "
        f"solves) {per_key}; tangent solves after the first transpose {backward_tangent_solves}; "
        f"host (tangent, adjoint, hvp, fused, stash hits) {calls}"
    )
    n = 3
    # The fill count, asserted from the fill log: one `ensure` fill per forward tangent (the SNES
    # never assembles at u*, so the tangent fills at every step) and one `adopt` fill per backward
    # miss (the last step hits the memo) — 2n - 1 per composed call, and the fusion moves none of
    # them. The backward fills sit at the same theta as a forward one; retaining a step's
    # linearization across the gap is the `hold_across_sweeps` spelling, off by default on memory.
    by_caller: dict[Any, Any] = {}
    return backward_tangent_solves, by_caller, n, per_key


def _the_warm_retained_repeat_and_its_restored_jacobian(
    be: "FOBackend",
    call: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    ctx: "FOSolveContext",
    mu0: jax.Array,
    v: jax.Array,
) -> types.SimpleNamespace:
    """A warm retained repeat, and its restored Jacobian against a fresh fill at the memo's root.

    Args:
        be: The module's FO backend.
        call: The jitted composed jvp(grad), ``(mu, v) -> (gradient, Hv)``.
        ctx: The backend's FO solve context.
        mu0: The initial basal friction.
        v: The friction direction.

    Returns:
        ``g_ret2``, ``hv_ret2``, ``prev``, ``solves_ret``, by name.
    """
    from jaxmali.solver.fo.solve import JACOBIAN_RETENTION_ENV

    s1 = len(ctx.linear_solve_log)
    f1r = len(ctx.fill_log)
    g_ret2, hv_ret2 = call(mu0, v)
    jax.block_until_ready(hv_ret2)
    fills_ret = [(r["caller"], r["key"][:8], r["u"][:8]) for r in ctx.fill_log[f1r:]]
    # The restored J at the last-visited state against A fresh fill at the memo'S own u*
    key_last = cast("bytes", be.lin_key)
    u_last = np.asarray(cast("dict[Any, Any]", be.lin)["u"])
    j_restored = ctx.mat.getValuesCSR()[2].copy()
    s_restored = tuple(np.asarray(a) for a in cast("tuple[Any, ...]", ctx.elem_state))
    stored_last = ctx.jac_store.pop(key_last)
    ctx.jac_state_key = None
    ctx.ensure_derivative_fill(u_last, key_last)
    j_filled = ctx.mat.getValuesCSR()[2].copy()
    s_filled = tuple(np.asarray(a) for a in cast("tuple[Any, ...]", ctx.elem_state))
    j_check = (
        bool(np.array_equal(j_restored, j_filled)),
        float(np.max(np.abs(j_restored - j_filled)) / np.max(np.abs(j_filled))),
        int(np.sum(j_restored != j_filled)),
        all(np.array_equal(a, b) for a, b in zip(s_restored, s_filled)),
        bool(np.array_equal(stored_last[0], j_filled)),
        ctx.fill_log[-1]["u"][:8],
    )
    ctx.jac_store[key_last] = stored_last
    print(f"  warm retained fills (caller, state, u): {fills_ret}")
    print(
        f"  restored J vs a fresh fill at the memo's u* [state {key_last.hex()[:8]}]: bitwise "
        f"{j_check[0]}, rel {j_check[1]:.2e}, {j_check[2]} entries differ; S bitwise {j_check[3]}; "
        f"the STORED values vs the fresh fill bitwise {j_check[4]}; fill u {j_check[5]}"
    )
    solves_ret = [
        (r["key"][:8], "T" if r["transpose"] else "N", r["rhs"][:8], r["out"][:8], r["ksp"])
        for r in ctx.linear_solve_log[s1:]
    ]
    prev = os.environ.get(JACOBIAN_RETENTION_ENV)
    return types.SimpleNamespace(g_ret2=g_ret2, hv_ret2=hv_ret2, prev=prev, solves_ret=solves_ret)


def _the_warm_refill_repeat(
    call: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    ctx: "FOSolveContext",
    mu0: jax.Array,
    v: jax.Array,
) -> types.SimpleNamespace:
    """A warm repeat of the composed call under ``refill``, with its solves and fills.

    Args:
        call: The jitted composed jvp(grad), ``(mu, v) -> (gradient, Hv)``.
        ctx: The backend's FO solve context.
        mu0: The initial basal friction.
        v: The friction direction.

    Returns:
        ``fills_re``, ``g_re2``, ``hv_re2``, ``solves_re``, by name.
    """
    s2 = len(ctx.linear_solve_log)
    f2 = len(ctx.fill_log)
    g_re2, hv_re2 = call(mu0, v)
    jax.block_until_ready(hv_re2)
    solves_re = [
        (r["key"][:8], "T" if r["transpose"] else "N", r["rhs"][:8], r["out"][:8], r["ksp"])
        for r in ctx.linear_solve_log[s2:]
    ]
    fills_re = [(r["caller"], r["key"][:8], r["u"][:8]) for r in ctx.fill_log[f2:]]
    return types.SimpleNamespace(fills_re=fills_re, g_re2=g_re2, hv_re2=hv_re2, solves_re=solves_re)


def _assert_two_transposes_and_one_tangent_per_state(
    backward_tangent_solves: int, calls: tuple[int, ...], keys: list, n: int, per_key: dict
) -> None:
    """Assert two transposes and one tangent solve per state, and none in the backward.

    Args:
        backward_tangent_solves: The tangent solves after the first transpose.
        calls: The host calls the composed call made: tangent, adjoint, HVP, fused and stash hits.
        keys: The state keys, in the order the log first visits them.
        n: The composed step count.
        per_key: Per state key, its transpose and tangent solve counts.
    """
    assert len(keys) == n, keys
    assert all(t == 2 for t, _ in per_key.values()), per_key
    assert all(u == 1 for _, u in per_key.values()), per_key  # the forward's, one each
    assert backward_tangent_solves == 0, backward_tangent_solves
    assert calls == (n, n, n, n, n), calls


def _the_fused_calls_inputs_at_the_initial_state(
    be: "FOBackend", log: list[dict], mu0: jax.Array, rig: dict, v: jax.Array
) -> types.SimpleNamespace:
    """Solve at the initial state, and draw the seed, the thermal cotangents and their tangents.

    Args:
        be: The module's FO backend.
        log: The composed call's linear-solve log rows.
        mu0: The initial basal friction.
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        v: The friction direction.

    Returns:
        ``dcots``, ``dseed``, ``kw``, ``seed``, ``vd``, ``wrt``, by name.
    """
    assert all(r["memo_hit"] is False for r in log if r["transpose"]), (
        "a transpose was served twice"
    )

    # ---- order independence at one state: fused == adjoint() + hvp(), either order ----
    h0, t0 = rig["h0"], rig["t0"]
    fields = {
        "thickness": np.asarray(h0),
        "temperature": np.asarray(t0).T,
        "muFriction": np.asarray(mu0),
    }
    be.solve(fields)
    seed0 = be.last_seed
    n_file = int(be.n_file_edges)
    n_l, n_c = int(np.shape(t0)[0]), int(np.shape(t0)[1])
    rng = np.random.default_rng(THERMAL_SEED)
    seed = rng.standard_normal(n_file)
    cots = (
        rng.standard_normal((n_l, n_file)),
        rng.standard_normal((n_c, n_l)),
        rng.standard_normal(n_c),
    )
    dseed = rng.standard_normal(n_file)
    dcots = (
        rng.standard_normal((n_l, n_file)),
        rng.standard_normal((n_c, n_l)),
        rng.standard_normal(n_c),
    )
    vd = {"muFriction": np.asarray(v)}
    wrt = ("thickness", "temperature", "muFriction")
    kw = dict(wrt=wrt, fields=fields, guess=seed0, thermal_cotangents=cots)
    return types.SimpleNamespace(dcots=dcots, dseed=dseed, kw=kw, seed=seed, vd=vd, wrt=wrt)


def the_gradient_after_asserting_the_directed_retention(
    ctx: "FOSolveContext", f: Callable[[jax.Array], jax.Array], mu0: jax.Array
) -> object:
    """A gradient-only walk's gradient, its store asserted empty and a tangent walk's not.

    Args:
        ctx: The backend's FO solve context.
        f: The trajectory cost of the friction through the primitive head.
        mu0: The initial basal friction.

    Returns:
        ``g``.
    """
    ctx.jac_store.clear()
    f0 = len(ctx.fill_log)
    g = jax.jit(jax.grad(f))(mu0)
    jax.block_until_ready(g)
    fills = [(r["caller"], r["key"][:8]) for r in ctx.fill_log[f0:]]
    held = ctx.jac_store_bytes()
    n_states = len({r["key"] for r in ctx.fill_log[f0:]})
    # ...and the forward tangent beside it does retain: the store is directed, not off
    f1 = len(ctx.fill_log)
    v = jnp.asarray(np.random.default_rng(7).standard_normal(np.shape(mu0)) * 1e-3)
    jax.block_until_ready(jax.jit(lambda m, d: jax.jvp(f, (m,), (d,)))(mu0, v))
    held_after_tangent = ctx.jac_store_bytes()
    fills_t = [(r["caller"], r["key"][:8]) for r in ctx.fill_log[f1:]]
    bank_thermal_artifact(
        "fo_retention_is_directed.npz",
        gradient_only_store_bytes=held,
        gradient_only_fills=np.array([c for c, _ in fills]),
        tangent_store_bytes=held_after_tangent,
        n_states=n_states,
    )
    print(
        f"\n  gradient-only: {len(fills)} fills over {n_states} states {fills}, store "
        f"{held / 1e6:.1f} MB; after a forward tangent: store {held_after_tangent / 1e6:.1f} MB "
        f"({len(ctx.jac_store)} states), fills {fills_t}"
    )
    assert n_states >= 2 and fills, fills
    assert held == 0, f"a gradient-only composition retained {held / 1e6:.1f} MB"
    assert all(c != "restore" for c, _ in fills), fills
    # One retained J per forward-tangent fill: the directed retention's true statement. A u* store
    # hit at the state the context holds is served in place, so after an earlier row's tangent sweep
    # has put the roots in the store and the gradient walk's backward has left the context at the
    # first state, the tangent walk's first solve fills nothing there and retains n - 1 (in file
    # order it reads {ensure: 2}, not 3). Alone (a store with no roots) it fills and retains at
    # every state. Both are the design.
    n_ensure_t = sum(1 for c, _ in fills_t if c == "ensure")
    assert held_after_tangent > 0 and len(ctx.jac_store) == n_ensure_t, (
        held_after_tangent,
        len(ctx.jac_store),
        fills_t,
    )
    assert n_states - 1 <= n_ensure_t <= n_states, (n_ensure_t, n_states, fills_t)
    how = "the first state served IN PLACE" if n_ensure_t == n_states - 1 else "every state filled"
    print(f"  tangent walk: {n_ensure_t} ensure fills over {n_states} states ({how})")
    return g


def the_two_backward_shapes_warm_repeats(
    be: "FOBackend", composed: dict, mu0: jax.Array, rig: dict, run: str
) -> tuple:
    """Each backward shape's two warm repeats of the composed jvp(grad), with its host calls.

    Args:
        be: The module's FO backend.
        composed: The production thermal composition: its configuration, processes and state.
        mu0: The initial basal friction.
        rig: The module's FO backend, its two heads, the mesh and the initial fields.
        run: The run directory.

    Returns:
        ``(counts, out)``.
    """
    from jaxmali.solver.fo.head import FOSolver
    from jaxmali.solver.fo.solve import BACKWARD_FUSION_ENV

    v = jnp.asarray(
        np.random.default_rng(31).standard_normal(np.shape(mu0))
        * 1e-3
        * (1.0 + np.abs(np.asarray(mu0)))
    )
    out, counts = {}, {}
    prev = os.environ.get(BACKWARD_FUSION_ENV)
    try:
        for spell in ("fused", "separate"):
            os.environ[BACKWARD_FUSION_ENV] = spell
            slv = FOSolver(be, run, node_kind="primitive")  # the node reads the resolver at build
            f = composed_cost(rig, composed, slv)
            if be.ctx is None:
                # A fresh context'S first SOLVE is one ulp off every repeat (the memo's
                # "compare against a repeat"): run alone, this row's first composed call
                # would be that solve and its "warm repeat" would read the cold-vs-warm
                # 9e-12 — measured, with the fill log's root digests naming the two
                # roots. One forward takes the context past it; the reps are repeats.
                jax.block_until_ready(jax.jit(f)(mu0))
            reps = []
            for _ in range(2):
                c0 = (be.n_tangents, be.n_adjoints, be.n_hvps, be.n_fused)
                c_ = be.ctx  # None before the rig's first solve: a fresh context
                f0 = len(c_.fill_log) if c_ is not None else 0
                s0 = len(c_.linear_solve_log) if c_ is not None else 0
                g, hv = jax.jit(lambda m, d: jax.jvp(jax.grad(f), (m,), (d,)))(mu0, v)
                reps.append((np.asarray(g), np.asarray(hv)))
                fl = [
                    (r["caller"], r["key"][:8], r["u"][:8])
                    for r in cast("FOSolveContext", be.ctx).fill_log[f0:]
                ]
                sl = [
                    (r["key"][:8], "T" if r["transpose"] else "N", r["rhs"][:8], r["out"][:8])
                    for r in cast("FOSolveContext", be.ctx).linear_solve_log[s0:]
                ]
                counts[spell] = tuple(
                    b - a for a, b in zip(c0, (be.n_tangents, be.n_adjoints, be.n_hvps, be.n_fused))
                )
                print(
                    f"  [{spell} rep {len(reps)}] counts {counts[spell]}; fills {fl}; solves {sl}"
                )
            out[spell] = reps
    finally:
        if prev is None:
            os.environ.pop(BACKWARD_FUSION_ENV, None)
        else:
            os.environ[BACKWARD_FUSION_ENV] = prev
    return counts, out


def check_a_held_linearization_reaches_the_split_backward_step(composed: dict, rig: dict) -> None:
    """A held linearization of the gradient reaches the split backward step by partial evaluation.

    Args:
        composed: The production thermal composition over both node kinds.
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    from jaxmali.solver.fo.head import FOSolver
    from jaxmali.solver.fo.solve import BACKWARD_FUSION_ENV

    be, run = rig["be"], rig["run"]
    mu0 = rig["mu0"]
    v = jnp.asarray(
        np.random.default_rng(31).standard_normal(np.shape(mu0))
        * 1e-3
        * (1.0 + np.abs(np.asarray(mu0)))
    )
    prev = os.environ.get(BACKWARD_FUSION_ENV)
    os.environ[BACKWARD_FUSION_ENV] = "fused"
    try:
        slv = FOSolver(be, run, node_kind="primitive")
        f = composed_cost(rig, composed, slv)
        pr = _the_fused_and_held_products_and_their_host_calls(be, f, mu0, v)
    finally:
        if prev is None:
            os.environ.pop(BACKWARD_FUSION_ENV, None)
        else:
            os.environ[BACKWARD_FUSION_ENV] = prev
    rep = {
        "fused_g": norm_rel(pr.fused[1][0], pr.fused[0][0]),
        "fused_hv": norm_rel(pr.fused[1][1], pr.fused[0][1]),
        "held_g": norm_rel(pr.held[1][0], pr.held[0][0]),
        "held_hv": norm_rel(pr.held[1][1], pr.held[0][1]),
        "held_second_apply": norm_rel(pr.held[1][2], pr.held[1][1]),
    }
    cross_g = norm_rel(pr.held[1][0], pr.fused[1][0])
    cross_hv = norm_rel(pr.held[1][1], pr.fused[1][1])
    stale_hv = norm_rel(pr.hv_stale, pr.fused[1][1])
    bank_thermal_artifact(
        "fo_held_linearization_vs_fused.npz",
        g_fused=pr.fused[1][0],
        hv_fused=pr.fused[1][1],
        g_held=pr.held[1][0],
        hv_held=pr.held[1][1],
        hv_stale=pr.hv_stale,
        cross_g=cross_g,
        cross_hv=cross_hv,
        stale_hv=stale_hv,
        **{f"counts_{k}": np.asarray(c) for k, c in pr.counts.items()},
    )
    print(
        f"\nheld linearization [{THERMAL_BUNDLE}, 3 steps]: host (tangent, adjoint, hvp, "
        f"fused) {pr.counts}; warm repeats {rep}; held-vs-fused g {cross_g:.3e} hv {cross_hv:.3e}; "
        f"a STALE linearization's hv {stale_hv:.3e}; product executables {pr.app_fn._cache_size()}"
    )
    n = 3
    floor = 1e-9  # The row ABOVE'S transpose floor, not a new number
    assert pr.counts["fused"] == (n, n, n, n), pr.counts
    assert pr.counts["linearize"] == (0, n, 0, 0), pr.counts
    for phase in ("apply", "apply_again"):
        assert pr.counts[phase] == (n, 0, n, 0), pr.counts
    assert all(r == 0.0 for r in rep.values()), rep
    # bitwise is not claimed for either half (measured 4.09e-12 / 3.89e-12; the docstring
    # says where it enters) — and no disagreement is required either: the floor is the clause
    assert cross_g < floor, cross_g
    assert cross_hv < floor, cross_hv
    # ...and the same clause misses on a linearization that was never refreshed
    assert not stale_hv < floor, (
        f"a linearization held from another control read {stale_hv:.3e} against the "
        f"{floor:g} floor — the clause above cannot fail on the defect it guards"
    )
    assert float(np.max(np.abs(pr.fused[1][1]))) > 0.0
    assert pr.app_fn._cache_size() == 1, pr.app_fn._cache_size()


def _the_fused_and_held_products_and_their_host_calls(
    be: "FOBackend", f: Callable[[jax.Array], jax.Array], mu0: jax.Array, v: jax.Array
) -> types.SimpleNamespace:
    """The fused call's and the held linearization's products and host calls, and a stale one's.

    Args:
        be: The module's FO backend.
        f: The trajectory cost of the friction through the primitive head.
        mu0: The initial basal friction.
        v: The friction direction.

    Returns:
        ``app_fn``, ``counts``, ``fused``, ``held``, ``hv_stale``, by name.
    """
    if be.ctx is None:
        jax.block_until_ready(jax.jit(f)(mu0))  # past the fresh context's cold solve

    def census() -> tuple[int, int, int, int]:
        return (be.n_tangents, be.n_adjoints, be.n_hvps, be.n_fused)

    def delta(c0: tuple[int, int, int, int]) -> tuple[int, ...]:
        return tuple(b - a for a, b in zip(c0, census()))

    fused_fn = jax.jit(lambda m, d: jax.jvp(jax.grad(f), (m,), (d,)))
    lin_fn = jax.jit(lambda m: jax.linearize(jax.grad(f), m))
    app_fn = jax.jit(lambda push, d: push(d))
    fused, held, counts = [], [], {}
    for _ in range(2):
        c0 = census()
        g, hv = fused_fn(mu0, v)
        fused.append((np.asarray(g), np.asarray(hv)))
        counts["fused"] = delta(c0)
    for _ in range(2):
        c0 = census()
        g, push = lin_fn(mu0)
        g = np.asarray(jax.block_until_ready(g))
        counts["linearize"] = delta(c0)
        c0 = census()
        hv1 = np.asarray(app_fn(push, v))
        counts["apply"] = delta(c0)
        c0 = census()
        hv2 = np.asarray(app_fn(push, v))
        counts["apply_again"] = delta(c0)
        held.append((g, hv1, hv2))
    # The negative control: a linearization held from another control, applied here
    _, push_stale = lin_fn(mu0 * 1.01)
    hv_stale = np.asarray(app_fn(push_stale, v))
    return types.SimpleNamespace(
        app_fn=app_fn, counts=counts, fused=fused, held=held, hv_stale=hv_stale
    )


def forward_rows(be: "FOBackend", s0: int) -> tuple[list[dict], list[dict]]:
    """The forward calls a composed call issued, and its linearization re-solves apart.

    The forward calls are every `solve_log` row the call appended except a backward
    linearization's own re-solve (`where: linearization`), which a threaded backward never issues
    on this rig and is counted separately.

    Args:
        be: The module's FO backend.
        s0: The solve log's length before the call.

    Returns:
        ``(forward, linearization)``: the call's forward rows, and its linearization re-solves.
    """
    rows = be.solve_log[s0:]
    return [r for r in rows if r.get("where") != "linearization"], [
        r for r in rows if r.get("where") == "linearization"
    ]


def check_a_REPEAT_composed_call_at_one_theta_SOLVES_NOTHING_and_is_the_solved_one_BITWISE(
    composed: dict, rig: dict
) -> None:
    """`fo_solution_retention`'s `gated_by` row: a repeat composed call at one θ solves nothing.

    Args:
        composed: The production thermal composition over both node kinds.
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    from jaxmali.solver.fo.solve import SOLUTION_RETENTION_ENV

    be, mu0 = rig["be"], rig["mu0"]
    f = composed_cost(rig, composed, rig["primitive"])
    call = jax.jit(lambda m, d: jax.jvp(jax.grad(f), (m,), (d,)))
    r = np.random.default_rng(262)
    dirs = _two_cg_directions(mu0, r)
    if be.ctx is None:
        # past a fresh context's cold first solve (compare against a repeat)
        jax.block_until_ready(jax.jit(f)(mu0))
    be.u_store.clear()
    hits0 = be.n_u_store_hits

    seq = _three_calls_at_one_control_then_resolve(be, call, mu0, dirs.v1, dirs.v2)
    g4, hv4 = call(mu0, dirs.v2)
    jax.block_until_ready(hv4)
    rows4, _ = forward_rows(be, seq.s)
    os.environ[SOLUTION_RETENTION_ENV] = "hold_across_calls"

    def counts(rows: list[dict]) -> list[tuple[str, int, int]]:
        return [(r.get("where", "solve"), int(r["newton"]), int(r["ksp"])) for r in rows]

    exact = dict(
        g2_vs_g1=bool(np.array_equal(np.asarray(seq.g2), np.asarray(seq.g1))),
        g3_vs_g1=bool(np.array_equal(np.asarray(seq.g3), np.asarray(seq.g1))),
        hv3_vs_hv1=bool(np.array_equal(np.asarray(seq.hv3), np.asarray(seq.hv1))),
        hv2_vs_hv4=bool(np.array_equal(np.asarray(seq.hv2), np.asarray(hv4))),
        g4_vs_g1=bool(np.array_equal(np.asarray(g4), np.asarray(seq.g1))),
    )
    rels = dict(
        g2_vs_g1=norm_rel(seq.g2, seq.g1),
        hv3_vs_hv1=norm_rel(seq.hv3, seq.hv1),
        hv2_vs_hv4=norm_rel(seq.hv2, hv4),
        g4_vs_g1=norm_rel(g4, seq.g1),
    )
    bank_thermal_artifact(
        "fo_u_star_store_repeat.npz",
        rows1=np.array(counts(seq.rows1), dtype=object),
        rows2=np.array(counts(seq.rows2), dtype=object),
        rows4=np.array(counts(rows4), dtype=object),
        held_bytes=seq.held_bytes,
        root_bytes=seq.root_bytes,
        hits=be.n_u_store_hits - hits0,
        **{f"exact_{k}": v for k, v in exact.items()},
        **{f"rel_{k}": v for k, v in rels.items()},
    )
    print(
        f"\nu* store [{THERMAL_BUNDLE}, {dirs.n} steps]: call 1 {counts(seq.rows1)} "
        f"(+{len(seq.lin1)} "
        f"linearization re-solves), store {seq.held_bytes / 1e6:.2f} MB = "
        f"{seq.held_bytes / max(seq.root_bytes, 1):.1f} roots; call 2 {counts(seq.rows2)} "
        f"(+{len(seq.lin2)}); "
        f"call 3 {counts(seq.rows3)}; the resolve control {counts(rows4)}; bitwise {exact}; "
        f"rel {rels}"
    )
    # Coverage: the objective moves with mu and the control really solves
    assert float(np.linalg.norm(np.asarray(seq.hv1))) > 0.0
    assert len(seq.rows1) == dirs.n and all(r.get("where") is None for r in seq.rows1), counts(
        seq.rows1
    )
    assert seq.held_bytes == dirs.n * seq.root_bytes, (seq.held_bytes, seq.root_bytes)
    # The gate: the second call's forward is served at every step, not one
    assert len(seq.rows2) == dirs.n and not seq.lin2, (counts(seq.rows2), len(seq.lin2))
    assert all(
        r.get("where") == "store" and r["newton"] == 0 and r["ksp"] == 0 for r in seq.rows2
    ), counts(seq.rows2)
    assert len(seq.rows3) == dirs.n and all(r.get("where") == "store" for r in seq.rows3), counts(
        seq.rows3
    )
    assert be.n_u_store_hits - hits0 == 2 * dirs.n
    # The negative control: the replaced shape re-solves at every step on this rig
    assert len(rows4) == dirs.n and all(r.get("where") is None for r in rows4), counts(rows4)
    assert sum(1 for r in rows4 if r["newton"] > 0) >= dirs.n - 1, counts(rows4)
    # Bitwise — not banded
    assert exact["g2_vs_g1"] and exact["g3_vs_g1"] and exact["hv3_vs_hv1"], (exact, rels)
    assert exact["hv2_vs_hv4"], (exact, rels)


def _two_cg_directions(mu0: jax.Array, r: np.random.Generator) -> types.SimpleNamespace:
    """Two CG directions in the friction, scaled to it, and the composed step count.

    Args:
        mu0: The initial basal friction.
        r: The random generator the directions are drawn from.

    Returns:
        ``n``, ``v1``, ``v2``, by name.
    """
    scale = 1e-3 * (1.0 + np.abs(np.asarray(mu0)))
    v1 = jnp.asarray(r.standard_normal(np.shape(mu0)) * scale)
    v2 = jnp.asarray(r.standard_normal(np.shape(mu0)) * scale)
    n = 3
    return types.SimpleNamespace(n=n, v1=v1, v2=v2)


def _three_calls_at_one_control_then_resolve(
    be: "FOBackend",
    call: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    mu0: jax.Array,
    v1: jax.Array,
    v2: jax.Array,
) -> types.SimpleNamespace:
    """Three composed calls at one control and their forward rows, then the store set to resolve.

    Args:
        be: The module's FO backend.
        call: The jitted composed jvp(grad), ``(mu, v) -> (gradient, Hv)``.
        mu0: The initial basal friction.
        v1: The first CG direction.
        v2: The second CG direction.

    Returns:
        ``g1``, ``g2``, ``g3``, ``held_bytes``, ``hv1``, ``hv2``, ``hv3``, ``lin1``, ``lin2``,
        ``root_bytes``, ``rows1``, ``rows2``, ``rows3``, ``s``, by name.
    """
    from jaxmali.solver.fo.solve import SOLUTION_RETENTION_ENV

    s = len(be.solve_log)
    g1, hv1 = call(mu0, v1)
    jax.block_until_ready(hv1)
    rows1, lin1 = forward_rows(be, s)
    held_bytes = be.u_store_bytes()
    root_bytes = int(np.asarray(be.last_u_nodes).nbytes)

    s = len(be.solve_log)
    g2, hv2 = call(mu0, v2)
    jax.block_until_ready(hv2)
    rows2, lin2 = forward_rows(be, s)

    s = len(be.solve_log)
    g3, hv3 = call(mu0, v1)
    jax.block_until_ready(hv3)
    rows3, _ = forward_rows(be, s)

    os.environ[SOLUTION_RETENTION_ENV] = "resolve"
    s = len(be.solve_log)
    return types.SimpleNamespace(
        g1=g1,
        g2=g2,
        g3=g3,
        held_bytes=held_bytes,
        hv1=hv1,
        hv2=hv2,
        hv3=hv3,
        lin1=lin1,
        lin2=lin2,
        root_bytes=root_bytes,
        rows1=rows1,
        rows2=rows2,
        rows3=rows3,
        s=s,
    )


def the_complete_keys_three_lookups(rig: dict) -> types.SimpleNamespace:
    """Retain a root from zero, then look it up from half the root, at a moved state and as held.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``fields``, ``half``, ``moved_served``, ``other_start_served``, ``retain_from``,
        ``same_served``, ``served_last``, ``u_half``, ``u_zero``, ``zero``, by name.
    """
    be = rig["be"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    fields = {
        "thickness": np.asarray(h0),
        "temperature": np.asarray(t0).T,
        "muFriction": np.asarray(mu0),
    }
    moved = dict(fields, muFriction=np.asarray(mu0) * (1.0 + 1e-3))
    v = {"muFriction": np.asarray(mu0) * 1e-3}
    zero = rig["be"].initial_seed()

    def served_last() -> bool:
        return be.solve_log[-1].get("where") == "store"

    def retain_from(seed: tuple[np.ndarray, ...]) -> tuple[np.ndarray, tuple]:
        be.u_store.clear()
        be.solve(fields, seed=seed)
        be.tangent(v, fields=fields)
        return np.asarray(be.last_u_nodes).copy(), be.last_seed

    # the complete key
    u_zero, root_seed = retain_from(zero)
    half = (np.asarray(root_seed[0]) * 0.5,)
    be.solve(fields, seed=half)
    other_start_served = served_last()
    u_half = np.asarray(be.last_u_nodes).copy()
    be.solve(moved, seed=zero)
    moved_served = served_last()
    be.solve(fields, seed=zero)
    same_served = served_last()
    return types.SimpleNamespace(
        be=be,
        fields=fields,
        half=half,
        moved_served=moved_served,
        other_start_served=other_start_served,
        retain_from=retain_from,
        same_served=same_served,
        served_last=served_last,
        u_half=u_half,
        u_zero=u_zero,
        zero=zero,
    )


def the_store_install_protocol(rig: dict) -> types.SimpleNamespace:
    """The store-install protocol at the initial state, past a fresh context's cold first solve.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``cold_rel``, ``fields``, ``hit_then_tangent``, ``out``, ``prev``, ``protocol``,
        ``v``, ``zero``, by name.
    """
    from jaxmali.solver.fo.solve import STORE_INSTALL_ENV

    be = rig["be"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    fields = {
        "thickness": np.asarray(h0),
        "temperature": np.asarray(t0).T,
        "muFriction": np.asarray(mu0),
    }
    moved = dict(fields, muFriction=np.asarray(mu0) * (1.0 + 1e-3))
    v = {"muFriction": np.asarray(mu0) * 1e-3}
    zero = be.initial_seed()
    key = be.theta_key(be.theta(fields))
    # A fresh context'S first SOLVE is one ulp off every repeat (the rows above step past
    # it for the same reason). Run alone, this row's first solve was that solve, and the
    # first spelling's roots then differed from the second's — clause 3 failed on the
    # context's own cold start, not on the spelling. Stepped past, and the cold number is
    # printed rather than dropped: it is the floor a cross-run comparison would have read.
    cold_rel = float("nan")
    if be.ctx is None:
        be.u_store.clear()
        be.solve(fields, seed=zero)
        u_cold = np.asarray(be.last_u_nodes).copy()
        be.solve(fields, seed=zero)
        cold_rel = norm_rel(u_cold, np.asarray(be.last_u_nodes))

    def hit_then_tangent() -> tuple[bool, int, int, np.ndarray, np.ndarray]:
        """One forward at `fields` from `zero`, then the tangent behind it.

        Returns:
            Whether the forward was served from the store, the in-place serves it counted, the
            fills the pair cost, the root, and the tangent.
        """
        f0, ip0 = len(be.ctx.fill_log), be.n_u_store_in_place
        be.solve(fields, seed=zero)
        served = be.solve_log[-1].get("where") == "store"
        root = np.asarray(be.last_u_nodes).copy()
        tan = np.asarray(be.tangent(v, fields=fields)).copy()
        return served, be.n_u_store_in_place - ip0, len(be.ctx.fill_log) - f0, root, tan

    def protocol() -> tuple[tuple, tuple, tuple, bool, np.ndarray]:
        be.u_store.clear()
        be.solve(fields, seed=zero)
        be.tangent(v, fields=fields)  # the directed insert: the store now holds this root
        at_held = hit_then_tangent()
        be.solve(moved, seed=zero)  # The context moves
        after_move = hit_then_tangent()
        # 4. another start's root under the same theta key
        half = (np.asarray(be.last_seed[0]) * 0.5,)
        be.solve(fields, seed=half)
        u_half = np.asarray(be.last_u_nodes).copy()
        landed = bool(
            be.lin is not None
            and be.lin_key == key
            and np.array_equal(be.lin["u"], u_half)
            and not np.array_equal(u_half, at_held[3])
        )
        wrong_root = hit_then_tangent()
        return at_held, after_move, wrong_root, landed, u_half

    prev = os.environ.get(STORE_INSTALL_ENV)
    out: dict[Any, Any] = {}
    return types.SimpleNamespace(
        be=be,
        cold_rel=cold_rel,
        fields=fields,
        hit_then_tangent=hit_then_tangent,
        out=out,
        prev=prev,
        protocol=protocol,
        v=v,
        zero=zero,
    )


def pinned_mpiexec() -> str:
    """The pinned PETSc build's ``mpiexec``, skipping where the build has none.

    Returns:
        The launcher's path.
    """
    import petsc4py

    path = os.path.join(petsc4py.get_config()["PETSC_DIR"], "bin", "mpiexec")
    if not os.path.exists(path):
        pytest.skip("pinned mpiexec not found — serial PETSc build")
    return path
