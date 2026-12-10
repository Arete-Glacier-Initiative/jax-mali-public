"""The thermal forward-mode rows' probes: the store's hits, the np = 2 partition, the heads.

Each check is one row's body in `test_fo_thermal_forward_mode`, over the rig in
`fo_thermal_forward_rigs`.
"""

import os
import time
import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fo_thermal_forward_checks import (
    pinned_mpiexec,
    the_store_install_protocol,
)
from fo_thermal_forward_rigs import (
    THERMAL_BUNDLE,
    THERMAL_SEED,
    bank_thermal_artifact,
    norm_rel,
    thermal_outs,
)

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.head import FOBackend


def check_a_STORE_HIT_at_the_HELD_state_installs_NOTHING_and_one_after_the_context_MOVED_does(
    rig: dict,
) -> None:
    """`fo_store_install`'s `gated_by` row: a store hit at the held state installs nothing.

    Args:
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    from jaxmali.solver.fo.solve import STORE_INSTALL_ENV

    inst = the_store_install_protocol(rig)
    try:
        for spell in ("always", "skip_when_held"):
            os.environ[STORE_INSTALL_ENV] = spell
            inst.out[spell] = inst.protocol()
        # 5. The second control: a theta-only predicate, on the wrong-root injection
        os.environ[STORE_INSTALL_ENV] = "skip_when_held"
        real = inst.be.context_holds
        try:
            inst.be.context_holds = lambda k, u: inst.be.lin is not None and k == inst.be.lin_key
            inst.be.u_store.clear()
            inst.be.solve(inst.fields, seed=inst.zero)
            inst.be.tangent(inst.v, fields=inst.fields)
            half = (np.asarray(inst.be.last_seed[0]) * 0.5,)
            inst.be.solve(inst.fields, seed=half)
            nc = inst.hit_then_tangent()
        finally:
            inst.be.context_holds = real
            inst.be.u_store.clear()
    finally:
        if inst.prev is None:
            os.environ.pop(STORE_INSTALL_ENV, None)
        else:
            os.environ[STORE_INSTALL_ENV] = inst.prev

    a, s = inst.out["always"], inst.out["skip_when_held"]
    names = ("at the held state", "after the context moved", "at another start's root")
    nc_tan = norm_rel(nc[4], s[2][4])
    bank_thermal_artifact(
        "fo_store_install.npz",
        **{
            f"{sp}_{i}_{q}": np.asarray(inst.out[sp][i][j])
            for sp in inst.out
            for i in range(3)
            for j, q in ((0, "served"), (1, "in_place"), (2, "fills"))
        },
        roots_differ=int(np.sum(s[4] != s[0][3])),
        nc_in_place=nc[1],
        nc_tangent_rel=nc_tan,
    )
    print(f"\nstore install [{THERMAL_BUNDLE}] (served, in place, fills of the pair):")
    for i, n in enumerate(names):
        print(f"   {n:26s} always {a[i][:3]}   skip_when_held {s[i][:3]}")
    print(
        f"   roots from the two starts differ at {int(np.sum(s[4] != s[0][3]))} entries; "
        f"theta-only predicate: in place {nc[1]}, its tangent off the correct one by {nc_tan:.3e}; "
        f"the fresh context's cold solve against its repeat {inst.cold_rel:.3e} (stepped past)"
    )
    # 1. the held state
    assert a[0][0] and a[0][1] == 0 and a[0][2] >= 1, a[0][:3]  # the replaced behaviour re-fills
    assert s[0][:3] == (True, 1, 0), s[0][:3]  # served, in place, and the pair fills nothing
    # 2. after the context moved: a hit, not in place, and the pair fills — both spellings
    for sp in (a, s):
        assert sp[1][0] and sp[1][1] == 0 and sp[1][2] >= 1, sp[1][:3]
    # 3. motion: roots and tangents bitwise across the spellings, at all three points
    for i, n in enumerate(names):
        assert np.array_equal(a[i][3], s[i][3]), f"{n}: the served root moved"
        assert np.array_equal(a[i][4], s[i][4]), f"{n}: the tangent moved"
    # 4. the injection landed, and the complete key refuses it
    assert a[3] and s[3], "the wrong-root injection did not land — clause 4 proves nothing"
    assert s[2][0] and s[2][1] == 0 and s[2][2] >= 1, s[2][:3]
    assert np.array_equal(s[2][3], s[0][3]), "the hit did not return the HELD root"
    # 5. the control applied (it was served in place) and it is wrong
    assert nc[1] == 1, f"the theta-only predicate was not taken ({nc[:3]}): nothing was controlled"
    assert not np.array_equal(nc[4], s[2][4]), (
        "a theta-only in-place serve returned the correct tangent — the root clause guards nothing"
    )


def check_the_thermal_tangent_and_second_order_REASSEMBLE_across_a_np2_partition(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """The served world against the replicated one at np=2, with the probe's four thermal arms on.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
        tmp_path: The ``tmp_path`` parameter.
    """
    import subprocess
    import sys

    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    probe = os.path.join(repo, "tests", "harness", "fo_served_probe.py")
    root = suite_bundle("assemblytruth_humboldt3km")
    env = dict(os.environ)
    env["JAXMALI_PROBE_THERMAL"] = "1"
    env.setdefault("JAXMALI_ARTIFACTS_DIR", str(tmp_path))
    out = {}
    for name, flags in (("served", ()), ("replicated", ("--replicated",))):
        path = str(tmp_path / f"{name}.npz")
        proc = subprocess.run(
            [pinned_mpiexec(), "-n", "2", sys.executable, probe, root, path, *flags],
            capture_output=True,
            text=True,
            timeout=1500,
            env=env,
        )
        assert proc.returncode == 0, (
            f"the {name} probe at np=2 failed (rc {proc.returncode}):\n"
            f"{proc.stdout[-2500:]}\n{proc.stderr[-3000:]}"
        )
        out[name] = np.load(path, allow_pickle=True)
    srv, rep = out["served"], out["replicated"]

    insert = {}
    for k in ("t_th", "t_th_lay", "t_th_heat", "t_th_flux"):
        a, b = np.asarray(srv[k]), np.asarray(rep[k])
        assert a.shape == b.shape and a.size > 1, (k, a.shape, b.shape)
        insert[k] = float(np.max(np.abs(a - b)))
    add = {}
    for k in ("hv_th", "g3t_thickness"):
        a, b = np.asarray(srv[k]), np.asarray(rep[k])
        add[k] = float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))

    walls = {str(k): float(v) for k, v in zip(srv["walls_keys"], srv["walls"])}
    bank_thermal_artifact(
        "fo_thermal_partition_np2.npz",
        **{f"insert_{k}": v for k, v in insert.items()},
        **{f"add_{k}": v for k, v in add.items()},
        walls_keys=np.array(list(walls)),
        walls=np.array([walls[k] for k in walls]),
        thermal_tan_seg_s=np.asarray(srv["thermal_tan_seg_s"]),
        thermal_hvp_seg_s=np.asarray(srv["thermal_hvp_seg_s"]),
    )
    print(
        "\npartition [humboldt3km, np=2]: INSERT (bitwise) "
        + " ".join(f"{k} {v:.3e}" for k, v in insert.items())
        + "; ADD (relative) "
        + " ".join(f"{k} {v:.3e}" for k, v in add.items())
        + "; walls tangent "
        + " ".join(
            f"{k} {walls.get(k, float('nan')):.3f}s"
            for k in ("tangent_hit_warm", "tangent_thermal_hit_warm")
        )
        + ", HVP "
        + " ".join(
            f"{k} {walls.get(k, float('nan')):.3f}s"
            for k in ("hvp_hit_warm", "hvp_thermal_hit_warm")
        )
    )
    for k, v in insert.items():
        assert v == 0.0, (
            f"{k} differs across the np=2 partition by {v:.3e} — the element tangent is "
            "INSERT-gathered and must reassociate nothing"
        )
    # the add-reduced half: held to the class the established thermal adjoint reads on
    # the same arm, with a decade of room, rather than to a number picked here
    ceiling = max(10.0 * add["g3t_thickness"], 1e-10)
    assert add["hv_th"] < ceiling, (add, ceiling)


def check_the_SUPERPOSED_dissipation_second_order_IS_the_standalone_traversal(rig: dict) -> None:
    """The superposed dissipation second order against the standalone traversal, at round-off.

    Args:
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    import jaxmali.solver.fo.solve as SOLVE

    sop = _the_second_order_spellings_inputs(rig)
    try:
        for tag, spelling in (
            ("superposed_first", "superposed"),
            ("superposed", "superposed"),
            ("standalone_first", "standalone"),
            ("standalone", "standalone"),
            ("superposed_repeat", "superposed"),
        ):
            os.environ["JAXMALI_FO_THERMAL_SO"] = spelling
            assert SOLVE.thermal_second_order_spelling() == spelling, "the selector is not read"
            # a fresh adjoint at the same state before each arm, so the two spellings
            # differ only in where the dissipation's second-order term is evaluated
            sop.be.adjoint(sop.cot, wrt=sop.wrt, fields=sop.fields, thermal_cotangents=sop.tcots)
            t_a = time.perf_counter()
            d = sop.be.hvp(
                sop.cot, sop.v, wrt=sop.wrt, fields=sop.fields, thermal_cotangents=sop.tcots
            )
            sop.walls[tag] = time.perf_counter() - t_a
            sop.out[tag] = {k: np.asarray(x) for k, x in d.items()}
            sop.segs[tag] = dict(sop.be.last_hvp_segments)
    finally:
        if sop.prev is None:
            os.environ.pop("JAXMALI_FO_THERMAL_SO", None)
        else:
            os.environ["JAXMALI_FO_THERMAL_SO"] = sop.prev

    cross = {k: norm_rel(sop.out["superposed"][k], sop.out["standalone"][k]) for k in sop.wrt}
    repeat = {
        k: norm_rel(sop.out["superposed"][k], sop.out["superposed_repeat"][k]) for k in sop.wrt
    }
    own = sop.segs["standalone"].get("thermal_standalone_second_order", float("nan"))
    bank_thermal_artifact(
        "fo_thermal_second_order_spelling.npz",
        **{f"cross_{k}": cross[k] for k in sop.wrt},
        **{f"repeat_{k}": repeat[k] for k in sop.wrt},
        walls_keys=np.array(list(sop.walls)),
        walls=np.array([sop.walls[k] for k in sop.walls]),
        standalone_own_segment_s=own,
        superposed_stage2_s=sop.segs["superposed"].get("stage2", np.nan),
        superposed_stage3_s=sop.segs["superposed"].get("stage3", np.nan),
        standalone_stage2_s=sop.segs["standalone"].get("stage2", np.nan),
        standalone_stage3_s=sop.segs["standalone"].get("stage3", np.nan),
        **{f"hvp_{k}": sop.out["superposed"][k] for k in sop.wrt},
    )
    print(
        f"\nsecond-order spelling [{THERMAL_BUNDLE}]: superposed-vs-standalone "
        + " ".join(f"{k} {cross[k]:.3e}" for k in sop.wrt)
        + "; the superposed arm's own repeat "
        + " ".join(f"{repeat[k]:.3e}" for k in sop.wrt)
        + f"; WARM walls superposed {sop.walls['superposed']:.3f}s vs standalone "
        f"{sop.walls['standalone']:.3f}s, of which the standalone's OWN traversal is "
        f"{own:.3f}s and the superposed has none (stage2+stage3 "
        f"{sop.segs['superposed'].get('stage2', 0) + sop.segs['superposed'].get('stage3', 0):.3f}s "
        f"against "
        f"{sop.segs['standalone'].get('stage2', 0) + sop.segs['standalone'].get('stage3', 0):.3f}s)"
    )
    # Coverage: the term must be big enough for the comparison to mean anything
    for k in sop.wrt:
        assert float(np.max(np.abs(sop.out["superposed"][k]))) > 0.0, k
    assert own > 0.0, (
        "the standalone arm reports no traversal of its own — the selector did not "
        "reach `FOBackend.hvp`, so this row compared one spelling with itself"
    )
    # the superposed arm is deterministic, which is what makes the cross number the
    # spelling's and not the run's
    for k in sop.wrt:
        assert repeat[k] == 0.0, (k, repeat[k])
    # and the two spellings agree at the add-reduce class: they evaluate the same
    # algebra in different traversal orders, so bitwise is not available and 1e-10 is
    for k in sop.wrt:
        assert cross[k] < 1.0e-10, (k, cross[k], repeat[k])


def _the_second_order_spellings_inputs(rig: dict) -> types.SimpleNamespace:
    """The HVP's inputs at the initial state, empty result tables and the selector at entry.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``cot``, ``fields``, ``out``, ``prev``, ``segs``, ``tcots``, ``v``, ``walls``,
        ``wrt``, by name.
    """
    be = rig["be"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    fields = {
        "thickness": np.asarray(h0),
        "temperature": np.asarray(t0).T,
        "muFriction": np.asarray(mu0),
    }
    rng = np.random.default_rng(THERMAL_SEED)
    cot = rng.standard_normal(int(be.n_file_edges))
    n_lay = int(np.asarray(be.static.ltf).size)
    tcots = (
        rng.standard_normal((n_lay, int(be.n_file_edges))),
        rng.standard_normal((np.shape(h0)[0], n_lay)),
        rng.standard_normal(np.shape(h0)[0]),
    )
    v = {"muFriction": rng.standard_normal(np.shape(mu0)) * 1e-3 * (1.0 + np.abs(np.asarray(mu0)))}
    wrt = ("thickness", "temperature", "muFriction")

    out, walls, segs = cast("tuple[dict[Any, Any], dict[Any, Any], dict[Any, Any]]", ({}, {}, {}))
    prev = os.environ.get("JAXMALI_FO_THERMAL_SO")
    return types.SimpleNamespace(
        be=be,
        cot=cot,
        fields=fields,
        out=out,
        prev=prev,
        segs=segs,
        tcots=tcots,
        v=v,
        walls=walls,
        wrt=wrt,
    )


def check_the_composed_thermal_HVP_IS_FOBackend_hvp_at_a_fixed_cotangent(rig: dict) -> None:
    """The composed thermal HVP is `FOBackend.hvp` at a fixed cotangent, bitwise.

    Args:
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    hvc = _the_composed_hvp_of_a_linear_cost(rig)
    # The backend works in file-edge space and `solve_thermal` returns the MESH's
    # interior subset (`FOSolver._convention_for`'s gather), so the two edge-indexed
    # cotangents are scattered back — the transpose of the gather the node applies,
    # with the dropped boundary edges left at exactly zero because they carry no
    # protocol-visible velocity
    fmap = np.asarray(rig["primitive"].get_file_map())
    n_file = int(hvc.be.n_file_edges)

    def _to_file(cot: jax.Array) -> np.ndarray:
        out = np.zeros((*np.shape(cot)[:-1], n_file), dtype=np.float64)
        out[..., fmap] = np.asarray(cot)
        return out

    tcots = (
        _to_file(hvc.w[1]),
        np.ascontiguousarray(np.asarray(hvc.w[2]).T),
        np.asarray(hvc.w[3]),
    )
    hv_backend = hvc.be.hvp(
        _to_file(hvc.w[0]),
        hvc.v_backend,
        wrt=hvc.wrt,
        fields=hvc.fields,
        guess=hvc.be.last_seed,
        thermal_cotangents=tcots,
    )
    order = ("thickness", "temperature", "muFriction")
    rel = {}
    for i, nm in enumerate(order):
        a = np.asarray(hvc.hv_composed[i])
        b = np.asarray(hv_backend[nm])
        if nm == "temperature":
            b = np.ascontiguousarray(b.T)
        rel[nm] = norm_rel(a, b)

    bank_thermal_artifact(
        "fo_thermal_hvp_vs_backend.npz",
        **{f"rel_{k}": v_ for k, v_ in rel.items()},
        **{f"composed_{nm}": np.asarray(hvc.hv_composed[i]) for i, nm in enumerate(order)},
    )
    print(
        f"\nHVP vs FOBackend.hvp [{THERMAL_BUNDLE}, fixed cotangent]: "
        + " ".join(f"{k} {v_:.3e}" for k, v_ in rel.items())
    )
    # Coverage: a zero operator agrees with anything
    for i, nm in enumerate(order):
        assert float(np.max(np.abs(np.asarray(hvc.hv_composed[i])))) > 0.0, nm
    for nm in order:
        assert rel[nm] == 0.0, (nm, rel[nm])


def _the_composed_hvp_of_a_linear_cost(rig: dict) -> types.SimpleNamespace:
    """The composed HVP of a cost linear in the four channels, and the backend's inputs for it.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``fields``, ``hv_composed``, ``v_backend``, ``w``, ``wrt``, by name.
    """
    be = rig["be"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    th = (h0, t0, mu0)
    f = thermal_outs(rig, rig["primitive"])
    o0 = jax.jit(f)(*th)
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
    wrt = ("thickness", "temperature", "muFriction")

    def linear_cost(h: jax.Array, t: jax.Array, mu: jax.Array) -> jax.Array:
        # Linear in the node's four channels — the functional `FOBackend.hvp` computes
        # the Hessian of, at the cotangent set below
        o = f(h, t, mu)
        return cast("jax.Array", sum(jnp.vdot(w[i], o[i]) for i in range(4)))

    _, hv_composed = jax.jit(
        lambda t_, d_: jax.jvp(jax.grad(linear_cost, argnums=(0, 1, 2)), t_, d_)
    )(th, v)

    # the backend's own, at the same state and the same direction — the composed
    # program has just left the memo there, which is what makes this a comparison of
    # two spellings rather than of two linearizations
    fields = {
        "thickness": np.asarray(h0),
        "temperature": np.asarray(t0).T,
        "muFriction": np.asarray(mu0),
    }
    v_backend = {
        "thickness": np.asarray(v[0]),
        "temperature": np.ascontiguousarray(np.asarray(v[1]).T),
        "muFriction": np.asarray(v[2]),
    }
    return types.SimpleNamespace(
        be=be, fields=fields, hv_composed=hv_composed, v_backend=v_backend, w=w, wrt=wrt
    )


def check_the_backward_steps_OUTPUT_MAP_TANGENT_is_COMPILED_and_is_the_eager_ZERO_bitwise(
    monkeypatch: pytest.MonkeyPatch, rig: dict
) -> None:
    """The backward step's output-map tangent is compiled, and is the eager zero bitwise.

    Args:
        monkeypatch: The ``monkeypatch`` parameter.
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    from jax._src.interpreters import partial_eval as pe

    from jaxmali.solver.fo import head as head_mod

    be = rig["be"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    fields = {
        "thickness": np.asarray(h0),
        "temperature": np.asarray(t0).T,
        "muFriction": np.asarray(mu0),
    }
    be.solve(fields)
    pot = _the_output_map_tangent_inputs_after_the_compiled_check(be)
    n_l, n_c = int(np.shape(t0)[0]), int(np.shape(t0)[1])
    n_file = int(be.n_file_edges)
    cots = (
        pot.rng.standard_normal((n_l, n_file)),
        pot.rng.standard_normal((n_c, n_l)),
        pot.rng.standard_normal(n_c),
    )
    vd = {"muFriction": pot.rng.standard_normal(np.shape(mu0)) * 1e-3}
    be.adjoint_jvp(
        np.asarray(pot.seed),
        vd,
        seed_dot=pot.rng.standard_normal(n_file),
        wrt=("thickness", "temperature", "muFriction"),
        fields=fields,
        guess=be.last_seed,
        thermal_cotangents=cots,
    )
    assert be.pull_out_tangent_memo is not None

    def inputs_read() -> list[bool]:
        jx = jax.make_jaxpr(
            lambda u_, du_, s_, k_: jax.jvp(
                lambda un: head_mod.pull_out_of(be, un, pot.fg, k_, s_), (u_,), (du_,)
            )[1]
        )(pot.u, pot.du, pot.seed, jnp.asarray(pot.keep))
        return [bool(x) for x in pe.dce_jaxpr(jx.jaxpr, [True])[1]]

    assert not any(inputs_read())
    orig = head_mod.FOBackend.u_edge_from_nodes
    monkeypatch.setattr(
        head_mod.FOBackend, "u_edge_from_nodes", lambda self, x, f, k: orig(self, x * x, f, k)
    )
    assert head_mod.FOBackend.u_edge_from_nodes is not orig  # the injection landed
    assert any(inputs_read())


def _the_output_map_tangent_inputs_after_the_compiled_check(
    be: "FOBackend",
) -> types.SimpleNamespace:
    """Assert the compiled output-map tangent is the eager zero bitwise, and return its inputs.

    Args:
        be: The module's FO backend.

    Returns:
        ``du``, ``fg``, ``keep``, ``rng``, ``seed``, ``u``, by name.
    """
    from jaxmali.solver.fo import head as head_mod

    lin = be.lin
    fg, keep, u = (
        cast("dict[Any, Any]", lin)["fg"],
        cast("dict[Any, Any]", lin)["keep"],
        jnp.asarray(cast("dict[Any, Any]", lin)["u"]),
    )
    rng = np.random.default_rng(THERMAL_SEED)
    seed = jnp.asarray(rng.standard_normal(int(be.n_file_edges)))
    du = jnp.asarray(rng.standard_normal(np.shape(u)))
    eager = np.asarray(
        jax.jvp(lambda un: head_mod.pull_out_of(be, un, fg, keep, seed), (u,), (du,))[1]
    )
    be.pull_out_tangent_memo = cast("Any", None)
    c1 = np.asarray(be.pull_out_tangent(u, du, seed, keep, fg))
    m1 = be.pull_out_tangent_memo
    c2 = np.asarray(be.pull_out_tangent(u, 2.0 * du, -seed, keep, fg))
    assert m1 is not None and be.pull_out_tangent_memo is m1
    assert np.array_equal(c1.view(np.int64), eager.view(np.int64))
    assert not np.any(c1.view(np.int64)) and not np.any(c2.view(np.int64))  # +0.0, every bit

    # the fused backward step's default path takes the compiled term
    be.pull_out_tangent_memo = cast("Any", None)
    return types.SimpleNamespace(du=du, fg=fg, keep=keep, rng=rng, seed=seed, u=u)


def check_the_thermal_head_second_order_DROPS_its_LINEAR_term_and_is_the_whole_Phi_head_BITWISE(
    monkeypatch: pytest.MonkeyPatch, rig: dict
) -> None:
    """The thermal head's second order drops its linear term and is ``Phi_head``'s, bitwise.

    Args:
        monkeypatch: The ``monkeypatch`` parameter.
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    from jax._src.interpreters import partial_eval as pe

    from jaxmali.solver.fo import head as head_mod

    at0 = _the_held_linearization_at_the_initial_state(rig)
    n_l, n_c = int(np.shape(at0.t0)[0]), int(np.shape(at0.t0)[1])
    n_file = int(at0.be.n_file_edges)
    rng = np.random.default_rng(THERMAL_SEED)
    cots = (
        rng.standard_normal((n_l, n_file)),
        rng.standard_normal((n_c, n_l)),
        rng.standard_normal(n_c),
    )
    du = rng.standard_normal(at0.u.shape)
    dtheta = {"muFriction": rng.standard_normal(np.shape(at0.mu0)) * 1e-3}
    args = (
        cots,
        at0.u,
        du,
        dtheta,
        at0.theta,
        at0.grid,
        at0.ffields,
        at0.fg,
        at0.keep,
        at0.cell_m,
        at0.sel,
    )
    a_u, a_t = at0.be.thermal_head_second_order(*args)
    b_u, b_t = at0.be.thermal_head_second_order(*args, eager=True)
    assert np.array_equal(a_u.view(np.int64), b_u.view(np.int64))
    assert set(a_t) == set(b_t)
    for nm in a_t:
        assert np.array_equal(
            np.asarray(a_t[nm]).view(np.int64), np.asarray(b_t[nm]).view(np.int64)
        ), nm
    assert np.any(a_u) and any(np.any(a_t[nm]) for nm in a_t)

    ulay_bar = jnp.asarray(cots[0])

    def inputs_read() -> list[bool]:
        jx = jax.make_jaxpr(
            lambda u_, du_: jax.jvp(
                jax.grad(
                    lambda x: jnp.vdot(ulay_bar, at0.be.u_layers_from_nodes(x, at0.fg, at0.keep))
                ),
                (u_,),
                (du_,),
            )[1]
        )(jnp.asarray(at0.u), jnp.asarray(du))
        return [bool(x) for x in pe.dce_jaxpr(jx.jaxpr, [True])[1]]

    assert not any(inputs_read())
    orig = head_mod.FOBackend.u_layers_from_nodes
    monkeypatch.setattr(
        head_mod.FOBackend, "u_layers_from_nodes", lambda self, x, f, k: orig(self, x * x, f, k)
    )
    assert head_mod.FOBackend.u_layers_from_nodes is not orig  # the injection landed
    assert any(inputs_read())


def _the_held_linearization_at_the_initial_state(rig: dict) -> types.SimpleNamespace:
    """Solve at the initial state and read the held linearization: grid, fields, masks, root.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``cell_m``, ``ffields``, ``fg``, ``grid``, ``keep``, ``mu0``, ``sel``, ``t0``,
        ``theta``, ``u``, by name.
    """
    be = rig["be"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    fields = {
        "thickness": np.asarray(h0),
        "temperature": np.asarray(t0).T,
        "muFriction": np.asarray(mu0),
    }
    be.solve(fields)
    lin = be.lin
    grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
    keep, cell_m, sel, u = lin["keep"], lin["cell_m"], lin["sel"], np.asarray(lin["u"])
    theta = be.theta(fields)
    return types.SimpleNamespace(
        be=be,
        cell_m=cell_m,
        ffields=ffields,
        fg=fg,
        grid=grid,
        keep=keep,
        mu0=mu0,
        sel=sel,
        t0=t0,
        theta=theta,
        u=u,
    )


def check_the_fused_backward_step_SHARES_one_theta_state_pullback_and_it_is_two_fresh_ones_BITWISE(
    monkeypatch: pytest.MonkeyPatch, rig: dict
) -> None:
    """The fused backward step shares one θ-state pullback, and it is two fresh ones bitwise.

    Args:
        monkeypatch: The ``monkeypatch`` parameter.
        rig: One FO backend for the module and two heads over it: the default node and the
            primitive.
    """
    from jaxmali.solver.fo import head as head_mod

    lin0 = _the_held_linearization_and_fields_at_the_initial_state(rig)
    n_l, n_c = int(np.shape(lin0.t0)[0]), int(np.shape(lin0.t0)[1])
    n_file = int(lin0.be.n_file_edges)
    rng = np.random.default_rng(THERMAL_SEED)

    def draw() -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return rng.standard_normal(n_file), (
            rng.standard_normal((n_l, n_file)),
            rng.standard_normal((n_c, n_l)),
            rng.standard_normal(n_c),
        )

    calls = [draw(), draw()]
    rest = (lin0.u, lin0.theta, lin0.grid, lin0.ffields, lin0.fg, lin0.keep, lin0.cell_m, lin0.sel)
    shared: dict = {}
    a = [lin0.be.head_pullback(s, c, *rest, state_pull=shared) for s, c in calls]
    b = [lin0.be.head_pullback(s, c, *rest) for s, c in calls]
    assert len(shared) == 1
    for x, y in zip(a, b):
        assert np.array_equal(np.asarray(x[0]).view(np.int64), np.asarray(y[0]).view(np.int64))
        assert set(x[1]) == set(y[1]) and x[1]
        for nm in x[1]:
            assert np.array_equal(
                np.asarray(x[1][nm]).view(np.int64), np.asarray(y[1][nm]).view(np.int64)
            ), nm
        assert np.array_equal(np.asarray(x[2]).view(np.int64), np.asarray(y[2]).view(np.int64))

    seen = []
    real = head_mod.FOBackend.head_pullback

    def spy(
        self: "FOBackend", *args: object, state_pull: dict | None = None, **kw: object
    ) -> tuple:
        out = cast("Any", real)(self, *args, state_pull=state_pull, **cast("dict[str, Any]", kw))
        seen.append(state_pull)
        return out

    def fused() -> list:
        seen.clear()
        seed, cots = draw()
        lin0.be.adjoint_jvp(
            seed,
            {"muFriction": rng.standard_normal(np.shape(lin0.mu0)) * 1e-3},
            seed_dot=rng.standard_normal(n_file),
            thermal_cotangents_dot=draw()[1],
            wrt=("thickness", "temperature", "muFriction"),
            fields=lin0.fields,
            guess=lin0.be.last_seed,
            thermal_cotangents=cots,
        )
        return list(seen)

    monkeypatch.setattr(head_mod.FOBackend, "head_pullback", spy)
    got = fused()
    assert len(got) == 2 and got[0] is not None and got[0] is got[1] and len(got[0]) == 1, got
    chain = head_mod.FOBackend.cotangent_chain
    monkeypatch.setattr(
        head_mod.FOBackend,
        "cotangent_chain",
        lambda self, *a, state_pull=None, **k: chain(self, *a, **k),
    )
    assert head_mod.FOBackend.cotangent_chain is not chain  # the injection landed
    got = fused()
    assert not (len(got) == 2 and got[0] is not None and got[0] is got[1]), got


def _the_held_linearization_and_fields_at_the_initial_state(rig: dict) -> types.SimpleNamespace:
    """The initial state's fields, solved, and the held linearization: grid, masks and root.

    Args:
        rig: The module's FO backend, its two heads, the mesh and the initial fields.

    Returns:
        ``be``, ``cell_m``, ``ffields``, ``fg``, ``fields``, ``grid``, ``keep``, ``mu0``, ``sel``,
        ``t0``, ``theta``, ``u``, by name.
    """
    be = rig["be"]
    h0, t0, mu0 = rig["h0"], rig["t0"], rig["mu0"]
    fields = {
        "thickness": np.asarray(h0),
        "temperature": np.asarray(t0).T,
        "muFriction": np.asarray(mu0),
    }
    be.solve(fields)
    lin = be.lin
    grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
    keep, cell_m, sel, u = lin["keep"], lin["cell_m"], lin["sel"], np.asarray(lin["u"])
    theta = be.theta(fields)
    return types.SimpleNamespace(
        be=be,
        cell_m=cell_m,
        ffields=ffields,
        fg=fg,
        fields=fields,
        grid=grid,
        keep=keep,
        mu0=mu0,
        sel=sel,
        t0=t0,
        theta=theta,
        u=u,
    )
