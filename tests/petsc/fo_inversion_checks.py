"""The inversion rows' store, trust-region and twin-gate checks: products, fill logs and walks."""

import json
import os
import re
import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
from fo_inversion_twins import (
    HELD_VALUES,
    REPO,
    cpu_list,
    run,
    the_gauss_newton_arms,
    the_live_steps_per_interval,
    the_shared_arms_walks_and_kinds,
    walk_record,
)

if TYPE_CHECKING:
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec
    from re import Match
    from typing import Any


def assert_the_store_spellings_products(walked: types.SimpleNamespace, pr_f: list) -> None:
    """Assert the products under the first-visit, per-state, held and scope spellings.

    Args:
        walked: What :func:`the_arms_walks_banked_and_asserted` hands on.
        pr_f: The first-visit arm's product records.
    """
    fills_f, first_f, got_f, refills_f = _the_first_visit_products_and_fill_log(
        walked.gn_arms.arms, pr_f, walked.s_live
    )
    for f in fills_f:
        k = (f["key"], f["u"])
        if f["caller"] != "restore":
            refills_f += int(k in first_f)
            first_f.add(k)
    res_p = _the_per_state_run_after_the_first_visit(
        walked.gn_arms.arms, fills_f, got_f, walked.hist, refills_f
    )
    _, _, pr_p = walk_record(res_p)
    _assert_the_per_state_products(pr_f, pr_p, res_p, walked.s_live)
    # ...And under every held set: the J path bitwise `shared`'s, every product still served (2S − 2
    # serves, 0 restores, 0 rebuilds), and the fills exactly where the set does not hold J — none
    # under a set holding `jacobian`, one per serve under `none` (the serve re-fills the context's
    # own `mat` at the served root); under the `control` scope the products are unchanged (the
    # current control's entries are the kept ones) and the store dropped the earlier controls'
    # entries

    _products = _the_products_reader()

    for v in HELD_VALUES:
        fills, got_h = _the_held_spellings_run_and_products(
            _products, walked.gn_arms.arms, walked.hist, walked.s_live, v
        )
        assert got_h == [(fills, 0, 2 * walked.s_live - 2, 0)] * len(pr_p), (v, got_h)
    # The scopes that drop (keyed on the control): every product is still served — a walk's S states
    # are one control's entries — the path is bitwise, and the drops are EXACT: the arm walks its
    # start and one trial per step, every trial accepted (asserted: a rejection under `current`
    # would re-fill, and the product clause would say so), so `control` drops a walk's S entries
    # when the walk two after it arrives and `current` when the next one does
    n_walks = len(walk_record(res_p)[0])
    for v, lag in (("control", 2), ("current", 1)):
        got_c, res_c = _the_scope_spellings_run_and_products(
            _products, walked.gn_arms.arms, walked.hist, n_walks, v
        )
        assert got_c == [(0, 0, 2 * walked.s_live - 2, 0)] * len(pr_p), (v, got_c)
        assert int(res_c["lin_store_inserts"]) == int(res_p["lin_store_inserts"]), v
        assert int(res_c["lin_store_evictions"]) == walked.s_live * max(n_walks - lag, 0) > 0, (
            v,
            int(res_c["lin_store_evictions"]),
            n_walks,
        )
    shipped = _the_shipped_scopes_run_and_products(
        _products, walked.gn_arms.arms, walked.hist, res_p
    )
    assert shipped.got_s == [(0, 0, 2 * walked.s_live - 2, 0)] * len(pr_p), shipped.got_s
    _assert_the_store_ratchet_and_its_control(n_walks, res_p, shipped.res_s, walked.s_live)


def the_arms_walks_banked_and_asserted(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> types.SimpleNamespace:
    """Bank each arm's walks, assert their kinds and counts, and read the shared path.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.

    Returns:
        ``hist``, ``gn_arms``, ``s_live``, by name.
    """
    gn_arms = the_gauss_newton_arms(suite_bundle, tmp_path)
    for name, res in gn_arms.arms.items():
        np.savez(
            os.path.join(gn_arms.art, f"fo_twin_transient_walks_{name}.npz"),
            **{k: v for k, v in res.items() if k != "stdout"},
        )
    s_live = the_live_steps_per_interval(gn_arms.arms)
    for name, res in gn_arms.arms.items():
        walks, grads, prods = walk_record(res)
        print(
            f"\n  {name}: {len(walks)} walks {[w['kind'] for w in walks]}, solves "
            f"{int(res['solves'])}, newton {int(res['newton'])}, J {float(res['cost']):.15e}, "
            f"rebuilds/product {[p['tangent_miss'] + p['adjoint_miss'] for p in prods]}, "
            f"linearization s/product {[round(p['linearization_s'], 3) for p in prods]}"
        )
        assert str(res["gn_forward"]) == name.split("_")[0]
        # every walk is a whole forward of S solves
        assert [w["solves"] for w in walks] == [s_live] * len(walks), walks
    accepted, by_key, grads, kinds, prods, walks = the_shared_arms_walks_and_kinds(gn_arms.arms)
    assert int(gn_arms.arms["shared"]["solves"]) == s_live * len(walks)
    for g in grads:
        w = by_key[g["walk"]]  # (i): the gradient's walk is a walk this loop made...
        assert g["J"] == w["J"], (g, w)  # ...and its f is that walk's J, bitwise
    hist = np.asarray(gn_arms.arms["shared"]["history"])
    assert hist[:, 1].tolist() == [g["J"] for g in grads]
    for p in prods:  # (ii): every product applies the push its gradient was read from
        assert p["walk"] == grads[p["evaluation"] - 1]["walk"], (p, grads)
    # (iii) one walk per accepted step: trials only, one per outer step (no rejection here)
    _assert_the_separate_forwards_walks(accepted, gn_arms.arms, kinds, s_live)

    # 3 — the rebuilds, and the bounded switch's best case
    for name in ("shared", "shared_hold", "shared_first"):
        _, _, pr = walk_record(gn_arms.arms[name])
        assert [p["tangent"] + p["adjoint"] for p in pr] == [2 * s_live] * len(pr), name
        assert [p["tangent_miss"] + p["adjoint_miss"] for p in pr] == [2 * s_live - 2] * len(pr), (
            name,
            pr,
        )
    hist_h = np.asarray(gn_arms.arms["shared_hold"]["history"])
    assert np.array_equal(hist_h[:, 1], hist[:, 1]), "the J store moved the path"
    return types.SimpleNamespace(hist=hist, gn_arms=gn_arms, s_live=s_live)


def _assert_the_separate_forwards_walks(
    accepted: int, arms: dict, kinds: list, s_live: int
) -> None:
    """Assert the separate-forward spelling's walks: one held walk per accepted step.

    Args:
        accepted: The accepted steps.
        arms: Each arm's result record, by arm.
        kinds: The shared arm's walk kinds.
        s_live: The live steps per forcing interval.
    """
    assert kinds.count("trial") == int(arms["shared"]["n_iters"]) == accepted

    # Negative control — separate: three walks per accepted step, three trajectories
    w_s, g_s, p_s = walk_record(arms["separate"])
    k_s = [w["kind"] for w in w_s]
    assert k_s == ["gradient", "held"] + ["trial", "gradient", "held"] * (accepted - 1) + [
        "trial",
        "gradient",
    ], k_s
    per_step = [
        sum(w["solves"] for w in w_s if w["evaluation"] == e and w["kind"] != "held")
        + sum(w["solves"] for w in w_s if w["evaluation"] == e + 1 and w["kind"] == "held")
        for e in range(1, accepted)
    ]
    assert per_step == [3 * s_live] * (accepted - 1), per_step
    trial_j = {w["z"]: w["J"] for w in w_s if w["kind"] == "trial"}
    grad_j = {w["z"]: w["J"] for w in w_s if w["kind"] == "gradient" and w["z"] in trial_j}
    assert len(grad_j) == accepted, (grad_j, trial_j)
    moved = {z: abs(grad_j[z] - trial_j[z]) / abs(trial_j[z]) for z in grad_j}
    print(f"  separate: |J(gradient walk) - J(trial walk)| / J per accepted control: {moved}")
    assert max(moved.values()) > 0.0, (
        "the separation's negative control did not fire: f is the trial's J"
    )
    assert not ({p["walk"] for p in p_s} & {g["walk"] for g in g_s}), (
        "a separate product applied its gradient's own walk"
    )


def the_held_arms_fill_log(arms: dict) -> tuple:
    """The held arm's fill log, with its first-seen set and re-fill counter empty.

    Args:
        arms: Each arm's result record, by arm.

    Returns:
        ``(fills, first_seen, refills)``.
    """
    fills = json.loads(str(arms["shared_hold"]["fill_log"]))
    assert fills and {f["caller"] for f in fills} >= {"restore"}, {f["caller"] for f in fills}
    first_seen, refills = cast("tuple[set[Any], int]", (set(), 0))
    return fills, first_seen, refills


def _the_first_visit_products_and_fill_log(arms: dict, pr_f: list, s_live: int) -> tuple:
    """The first-visit store's products and fill log, with its re-fill counter at zero.

    Args:
        arms: Each arm's result record, by arm.
        pr_f: The first-visit arm's product records.
        s_live: The live steps per forcing interval.

    Returns:
        ``(fills_f, first_f, got_f, refills_f)``.
    """
    got_f = [(p["fills"], p["restores"]) for p in pr_f]
    assert got_f == [(0, 2 * s_live - 2)] * len(pr_f), got_f
    fills_f = json.loads(str(arms["shared_first"]["fill_log"]))
    first_f, refills_f = cast("tuple[set[Any], int]", (set(), 0))
    return fills_f, first_f, got_f, refills_f


def _the_per_state_run_after_the_first_visit(
    arms: dict, fills_f: list, got_f: list, hist: np.ndarray, refills_f: int
) -> "dict[str, Any]":
    """Assert the first-visit store's re-fills, then read the per-state store's run.

    Args:
        arms: Each arm's result record, by arm.
        fills_f: The first-visit arm's fill log.
        got_f: The first-visit arm's products, ``(fills, restores)`` each.
        hist: The shared arm's history.
        refills_f: The first-visit arm's re-fills.

    Returns:
        ``res_p``.
    """
    print(f"  shared_first: products {got_f}, {refills_f} RE-fills (pre-registered 0)")
    assert refills_f == 0, (refills_f, fills_f)

    # 6 — under `per_state` every product serves its 2S − 2 one-slot misses from the per-state store
    # — (fills, restores, serves, rebuilds) = (0, 0, 2S − 2, 0) on every product, the first at a
    # control included (the trial walk's adjoint sweep inserted every state) — and the J path is
    # bitwise `shared`'s. The two turnaround calls are head hits already served (no `held` row): the
    # serve count is read off the context's own fill log
    res_p = arms["shared_per_state"]
    assert str(res_p["stack_fo_linearization_retention"]) == "per_state", res_p[
        "stack_fo_linearization_retention"
    ]
    hist_p = np.asarray(res_p["history"])
    assert np.array_equal(hist_p[:, 1], hist[:, 1]), "the per-state store moved the path"
    return res_p


def _assert_the_per_state_products(pr_f: list, pr_p: list, res_p: dict, s_live: int) -> None:
    """Assert the per-state store's products against the first-visit store's.

    Args:
        pr_f: The first-visit arm's product records.
        pr_p: The per-state arm's product records.
        res_p: The per-state arm's result record.
        s_live: The live steps per forcing interval.
    """
    got_p = [
        (
            p["fills"],
            p["restores"],
            p["serves"],
            p["tangent_miss"] + p["adjoint_miss"] - p["tangent_served"] - p["adjoint_served"],
        )
        for p in pr_p
    ]
    print(f"  shared_per_state: products (fills, restores, serves, rebuilds) {got_p}")
    assert got_p == [(0, 0, 2 * s_live - 2, 0)] * len(pr_p), got_p
    assert len(pr_p) == len(pr_f), (len(pr_p), len(pr_f))
    assert int(res_p["lin_store_hits"]) >= sum(p["serves"] for p in pr_p) > 0, (
        int(res_p["lin_store_hits"]),
        got_p,
    )


def _the_products_reader() -> "Callable[[dict[Any, Any]], list[Any]]":
    """The reader of a run's products: fills, restores, serves and rebuilds per product.

    Returns:
        ``_products``.
    """

    def _products(res: dict) -> list:
        _, _, pr = walk_record(res)
        return [
            (
                p["fills"],
                p["restores"],
                p["serves"],
                p["tangent_miss"] + p["adjoint_miss"] - p["tangent_served"] - p["adjoint_served"],
            )
            for p in pr
        ]

    return _products


def _the_held_spellings_run_and_products(
    _products: Callable[[dict], list], arms: dict, hist: np.ndarray, s_live: int, v: str
) -> tuple:
    """The run under one held spelling, its path and its products, with the fills it owes.

    Args:
        _products: The reader of a run's products.
        arms: Each arm's result record, by arm.
        hist: The shared arm's history.
        s_live: The live steps per forcing interval.
        v: The spelling.

    Returns:
        ``(fills, got_h)``.
    """
    from jaxmali.solver.fo.solve import parse_linearization_held

    res_h = arms[f"shared_held_{v}"]
    assert str(res_h["stack_fo_linearization_held"]) == v, res_h["stack_fo_linearization_held"]
    assert np.array_equal(np.asarray(res_h["history"])[:, 1], hist[:, 1]), (
        f"held={v} moved the path"
    )
    got_h = _products(res_h)
    print(f"  shared_held_{v}: products (fills, restores, serves, rebuilds) {got_h}")
    fills = 0 if "jacobian" in parse_linearization_held(v) else 2 * s_live - 2
    return fills, got_h


def _the_scope_spellings_run_and_products(
    _products: Callable[[dict], list], arms: dict, hist: np.ndarray, n_walks: int, v: str
) -> tuple:
    """The run under one scope spelling, its path and its products.

    Args:
        _products: The reader of a run's products.
        arms: Each arm's result record, by arm.
        hist: The shared arm's history.
        n_walks: The walks the arm made.
        v: The spelling.

    Returns:
        ``(got_c, res_c)``.
    """
    res_c = arms[f"shared_scope_{v}"]
    assert str(res_c["stack_fo_linearization_scope"]) == v
    assert np.array_equal(np.asarray(res_c["history"])[:, 1], hist[:, 1]), (
        f"scope={v} moved the path"
    )
    got_c = _products(res_c)
    print(
        f"  shared_scope_{v}: products {got_c}; evictions "
        f"{int(res_c['lin_store_evictions'])} of {int(res_c['lin_store_inserts'])} inserts "
        f"over {n_walks} walks"
    )
    return got_c, res_c


def _the_shipped_scopes_run_and_products(
    _products: Callable[[dict], list], arms: dict, hist: np.ndarray, res_p: dict
) -> types.SimpleNamespace:
    """The shipped transient configuration's run, its path and its products.

    Args:
        _products: The reader of a run's products.
        arms: Each arm's result record, by arm.
        hist: The shared arm's history.
        res_p: The per-state arm's result record.

    Returns:
        ``got_s``, ``res_s``, by name.
    """
    assert int(res_p["lin_store_evictions"]) == 0, "the `all` scope dropped an entry"

    # 7 — the memory ratchet's count half: The shipped transient configuration, run with no store
    # flag, resolves `shared` + `per_state` + `lean` + `current` (the composition's,
    # `study.linearization_store_for`), walks the same path bit for bit, serves every product — and
    # its store ends holding one control's S states, every earlier walk's entries dropped.
    # `_store_ratchet_defects` is the judge; its negative control is the store at `all` / `all` (the
    # arm above): it must read red on the held set, on the scope and on the entries it ends holding
    # (every walk's), so a default that drifts back — or a scope that stops dropping — cannot pass
    # this row.
    res_s = arms["shared_shipped"]
    assert str(res_s["gn_forward"]) == "shared", res_s["gn_forward"]
    assert str(res_s["stack_fo_linearization_retention"]) == "per_state"
    assert np.array_equal(np.asarray(res_s["history"])[:, 1], hist[:, 1]), (
        "the shipped transient configuration moved the path"
    )
    got_s = _products(res_s)
    print(
        f"  shipped: held {res_s['stack_fo_linearization_held']} scope "
        f"{res_s['stack_fo_linearization_scope']}; products {got_s}; store ends with "
        f"{int(res_s['lin_store_entries'])} entries / {int(res_s['lin_store_bytes'])} B "
        f"({int(res_s['lin_store_evictions'])} of {int(res_s['lin_store_inserts'])} inserts "
        f"dropped) against all/all's {int(res_p['lin_store_entries'])} entries / "
        f"{int(res_p['lin_store_bytes'])} B"
    )
    return types.SimpleNamespace(got_s=got_s, res_s=res_s)


def _assert_the_store_ratchet_and_its_control(
    n_walks: int, res_p: dict, res_s: dict, s_live: int
) -> None:
    """Assert the store ratchet passes the shipped run and fails the all-scope control.

    Args:
        n_walks: The walks the arm made.
        res_p: The per-state arm's result record.
        res_s: The shipped arm's result record.
        s_live: The live steps per forcing interval.
    """
    assert _store_ratchet_defects(res_s, s_live, n_walks) == [], _store_ratchet_defects(
        res_s, s_live, n_walks
    )
    red = _store_ratchet_defects(res_p, s_live, n_walks)
    print(f"  the ratchet on all/all (negative control): {red}")
    assert {"held", "scope", "entries", "drops"} <= {axis for axis, _ in red}, red


def _store_ratchet_defects(res: dict, s_live: int, n_walks: int) -> list:
    """Pure.

    Every way an arm's per-state store holds more than the shipped transient configuration declares,
    as ``(axis, message)`` — the held set and the scope the arm ran (its record's labels against
    `study.LINEARIZATION_HELD` and `study.LINEARIZATION_SCOPE`), the entries the store ends holding
    (one control's ``s_live`` states under the one-control scope) and the drops it made (every
    earlier walk's ``s_live`` entries). ``[]`` is PASS.

    Args:
        res: The arm's result record.
        s_live: The live steps per forcing interval.
        n_walks: The walks the arm made.

    Returns:
        Each defect as ``(axis, message)``; empty when the store holds no more.
    """
    from jaxmali.inversion import study

    out = []
    held, scope = str(res["stack_fo_linearization_held"]), str(res["stack_fo_linearization_scope"])
    if held != study.LINEARIZATION_HELD:
        out.append(
            ("held", f"the arm held {held!r}, the shipped set is {study.LINEARIZATION_HELD!r}")
        )
    if scope != study.LINEARIZATION_SCOPE:
        out.append(
            (
                "scope",
                f"the arm's scope was {scope!r}, the shipped one {study.LINEARIZATION_SCOPE!r}",
            )
        )
    entries, drops = int(res["lin_store_entries"]), int(res["lin_store_evictions"])
    if entries > s_live:
        out.append(
            ("entries", f"the store ends holding {entries} entries, more than a control's {s_live}")
        )
    want = s_live * (n_walks - 1)
    if drops != want:
        out.append(("drops", f"{drops} entries dropped, not the {want} of the earlier walks"))
    return out


def assert_the_resumed_legs_trust_region_state(a: dict, b2: dict, b3: dict, final_b1: dict) -> None:
    """Assert each leg's final trust-region state and where the resumed legs began.

    Args:
        a: Leg a result record (uninterrupted).
        b2: Leg B2's result record (resumed).
        b3: Leg B3's result record (resumed again).
        final_b1: Leg B1's final trust-region state.
    """
    fa, f2, f3 = (json.loads(str(r["trust_region_state"])) for r in (a, b2, b3))
    print(
        f"\n  A final {fa}\n  B1 final {final_b1}\n  B2 final {f2} (resumed from "
        f"{int(b2['resumed_from_step'][0])})\n  B3 final {f3} (resumed from "
        f"{int(b3['resumed_from_step'][0])})"
    )
    # EXACT: where B2 started, how far it went, and the region it ends in
    assert int(b2["resumed_from_step"][0]) == 2 and int(b2["n_iters"]) == 3, (
        int(b2["resumed_from_step"][0]),
        int(b2["n_iters"]),
    )
    assert f2["k"] == 3 and fa["k"] == 3, (f2["k"], fa["k"])
    assert f2["delta"] == fa["delta"], (f2["delta"], fa["delta"])
    assert len(f2["improving"]) == len(fa["improving"]), (f2["improving"], fa["improving"])
    # the path-dependence class: one walk's seed differs (the resumed leg's first walk
    # starts from the case's seed, the straight run's from the previous walk's carry)
    band = 1e-5
    for x, y in zip(f2["improving"], fa["improving"]):
        assert abs(x - y) <= band * abs(y), (f2["improving"], fa["improving"])
    j2 = np.asarray(b2["history"])[:, 1]
    ja = np.asarray(a["history"])[:, 1]
    assert abs(j2[-1] - ja[-1]) <= band * abs(ja[-1]), (j2, ja)
    # Negative control: the controls alone — the loop starts over at the resumed cost (its
    # history forgot the start: `cost0` is B1's final cost, not the arm's), and `--iters` is a
    # Per-leg count there where under `carry` it is the total cap: B3 takes three more steps
    # where B2 takes one
    assert int(b3["resumed_from_step"][0]) == 0, int(b3["resumed_from_step"][0])
    assert f3["cost0"] != fa["cost0"], (f3["cost0"], fa["cost0"])
    assert abs(f3["cost0"] - final_b1["best"]) <= band * abs(final_b1["best"]), (
        f3["cost0"],
        final_b1["best"],
    )
    assert f2["cost0"] == fa["cost0"], (f2["cost0"], fa["cost0"])
    h2, h3 = np.asarray(b2["history"]), np.asarray(b3["history"])
    assert h2.shape[0] - 1 == 1 and h3.shape[0] - 1 == 3, (h2.shape, h3.shape)
    assert f3["k"] == 3, f3["k"]


TWIN_GATE_REPLACED = {
    "flags": ["--gn-forward", "separate", "--linearization-retention", "single"],
    "env": {"JAXMALI_FO_JACOBIAN_RETENTION": "refill"},
}


_TWIN_GATE_COMMON = (
    "--invert",
    "gauss-newton",
    "--prior",
    "case",
    "--node-kind",
    "primitive",
    "--iters",
    "3",
)


TWIN_GATE_BANK = os.path.join(REPO, "tests", "baselines", "banked", "twin_gate.json")


def _l3_domain_of_cpu0() -> str:
    """CPU 0's L3 domain as the kernel lists it (the level-3 cache's ``shared_cpu_list``).

    One L3's cores and their siblings; ``""`` where the kernel does not list it.

    Returns:
        The CPU list, or an empty string where the kernel lists none.
    """
    base = "/sys/devices/system/cpu/cpu0/cache"
    for index in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        try:
            with open(os.path.join(base, index, "level")) as fh:
                if fh.read().strip() != "3":
                    continue
            with open(os.path.join(base, index, "shared_cpu_list")) as fh:
                return fh.read().strip()
        except OSError:
            continue
    return ""


TWIN_GATE_PIN = os.environ.get("JAXMALI_TWIN_GATE_PIN") or _l3_domain_of_cpu0()


TWIN_GATE_MIN_BOOTS = 2


def twin_gate_boots(repeats: list) -> set:
    """Pure: the boots a ratchet's repeats were read on (each repeat's transient arm's meta).

    Args:
        repeats: The ratchet's repeats.

    Returns:
        The boot ids.
    """
    return {r["transient"]["boot"] for r in repeats}


def twin_gate_reading(res: dict, out_dir: str, s: int) -> dict:
    """One arm's reading off the driver's own record — no new instrument.

    Per accepted step, per product and per state; counts exact, walls warm: a process's first walk,
    first step and first product carry its compile (on the twin: start walk 33.6 s against trials
    15-19 s, product 0 7.1 s against 2.5-2.8 s), so every wall statistic is over the units after
    them. The op-log segments, the linearization's split, are banked beside, as
    diagnosis.

    Args:
        res: The arm's result record.
        out_dir: The arm's output directory.
        s: The live steps per forcing interval.

    Returns:
        The reading: commit, boot, configuration, and the per-step, per-product and per-walk reads.
    """
    twin_gate_run = _the_twin_gate_arms_history_and_walks(res)
    for k in range(1, twin_gate_run.k_steps + 1):
        d = twin_gate_run.h[k] - twin_gate_run.h[k - 1]
        twin_gate_run.steps.append(
            {
                "counts": {
                    "solves": int(d[3]),
                    "newton": int(d[4]),
                    "ksp": int(d[5] + d[6]),
                    "ksp_linear": int(d[6]),
                    "evaluations": sum(g["evaluation"] == k for g in twin_gate_run.grads),
                    "walks": sum(w["evaluation"] == k for w in twin_gate_run.walks),
                    "products": sum(p["evaluation"] == k for p in twin_gate_run.prods),
                    "cg": int(twin_gate_run.inner["n_cg"][k - 1]),
                    "accepted": int(twin_gate_run.inner["accepted"][k - 1]),
                },
                "wall_s": float(d[2]),
            }
        )
    products = [
        {
            "counts": {
                "evaluation": p["evaluation"],
                "tangent": p["tangent"],
                "adjoint": p["adjoint"],
                # a rebuild is a one-slot miss the per-state store did not serve
                "rebuilds": p["tangent_miss"]
                + p["adjoint_miss"]
                - p.get("tangent_served", 0)
                - p.get("adjoint_served", 0),
                "serves": p.get("serves", 0),
                "fills": p["fills"],
                "restores": p["restores"],
                "ksp_linear": p["ksp_linear"],
            },
            "wall_s": p["wall_s"],
            "linearization_s": p["linearization_s"],
        }
        for p in twin_gate_run.prods
    ]
    walk_rows = [
        {
            "counts": {
                "kind": w["kind"],
                "solves": w["solves"],
                "newton": w["newton"],
                "ksp": w["ksp_newton"] + w["ksp_linear"],
            },
            "wall_s": w["wall_s"],
        }
        for w in twin_gate_run.walks
    ]
    warm_p = products[1:]
    per_state = {
        "product_s": float(np.median([p["wall_s"] for p in warm_p])) / s,
        "linearization_s": float(np.median([p["linearization_s"] for p in warm_p])) / s,
        "walk_s": float(np.median([w["wall_s"] for w in walk_rows[1:]])) / s,
    }
    segments = {}
    for log in ("oplog_tangent_log", "oplog_adjoint_log"):
        rows = json.loads(str(res[log]))
        for hit in (False, True):
            rr = [r for r in rows if bool(r.get("memo_hit")) == hit]
            if not rr:
                continue
            keys = sorted(
                {
                    k
                    for r in rr
                    for k, v in r.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
            )
            segments[f"{log[6:-4]}_{'hit' if hit else 'miss'}"] = {
                "n": len(rr),
                **{k: float(np.median([float(r.get(k, 0.0)) for r in rr])) for k in keys},
            }
    meta = open(os.path.join(out_dir, "meta.txt")).read()
    from jaxmali.runtime.records import (
        INNER_SOLVE_MARKER,
        JAC_RETAIN_MARKER,
        OPERATOR_CONFIGURATION_MARKER,
        OUTER_LOOP_MARKER,
        STORE_BOUNDS_MARKER,
        parse_configuration_line,
    )

    commit = re.search(r"^commit (\S+)", meta, re.M)
    boot = re.search(r"^boot: (\S+)", meta, re.M)
    obs = [ln for ln in meta.splitlines() if ln.startswith("observations: ")]
    config = {
        "gn_forward": str(res["gn_forward"]),
        "operator_configuration": parse_configuration_line(meta, OPERATOR_CONFIGURATION_MARKER),
        "inner_solve": parse_configuration_line(meta, INNER_SOLVE_MARKER),
        "outer_loop": parse_configuration_line(meta, OUTER_LOOP_MARKER),
        "store_bounds_mb": {
            k: int(v)
            for k, v in cast(
                "dict[Any, Any]", parse_configuration_line(meta, STORE_BOUNDS_MARKER)
            ).items()
        },
        "normalisation": cast("Match[str]", re.search(r"normalisation=(\S+)", obs[-1])).group(1)
        if obs
        else None,
        # the velocity support the arm ran, from its meta — an arm without the line ran `unmasked`,
        # the only operator before the per-state support
        "velocity_support": (re.search(r"^velocity support: (\S+)", meta, re.M) or [0, "unmasked"])[
            1
        ],
        # an arm without the line ran `directed`, the only behaviour there was
        "jacobian_retain": (
            re.search(rf"^{re.escape(JAC_RETAIN_MARKER)} (\S+)", meta, re.M) or [0, "directed"]
        )[1],
        "states": s,
        # the CPU mask the child ran under, and the pin that placed it — the instrument asserts the
        # pin landed (the injection check) before any wall is read
        "affinity": int(cast("Match[str]", re.search(r"mask (\d+)\)", meta)).group(1)),
        "pin": TWIN_GATE_PIN,
    }
    assert config["affinity"] == len(cpu_list(TWIN_GATE_PIN)), (
        f"the twin gate's child saw a mask of {config['affinity']} CPUs where the pin "
        f"{TWIN_GATE_PIN!r} names {len(cpu_list(TWIN_GATE_PIN))}: the pin did not land"
    )
    return {
        "commit": commit.group(1) if commit else None,
        "boot": boot.group(1) if boot else None,
        "config": config,
        "steps": twin_gate_run.steps,
        "products": products,
        "walks": walk_rows,
        "per_state": per_state,
        "segments": segments,
        "wall_s": float(res["wall"]),
        # What the per-state store holds when the arm ends, EXACT: the entries (one control's S
        # states under the shipped scope), its inserts / drops / hits, and the bytes of the
        # components sized off the objects themselves (the fields, the binding, J and the coarse
        # copy; the PC's carry an RSS delta and are not a count)
        "store": {
            k: int(res[f"lin_store_{k}"])
            for k in (
                "entries",
                "inserts",
                "evictions",
                "hits",
                "bytes_fields",
                "bytes_binding",
                "bytes_jacobian",
                "bytes_coarse",
            )
            if f"lin_store_{k}" in res
        },
    }


def _the_twin_gate_arms_history_and_walks(res: dict) -> types.SimpleNamespace:
    """The arm's history, inner columns, walks and accepted-step count, for its reading.

    Args:
        res: The driver's result record.

    Returns:
        ``grads``, ``h``, ``inner``, ``k_steps``, ``prods``, ``steps``, ``walks``, by name.
    """
    h = np.asarray(res["history"], float)
    inner = dict(zip([str(c) for c in res["inner_columns"]], np.asarray(res["inner"], float).T))
    walks, grads, prods = walk_record(res)
    k_steps = int(res["n_iters"])
    assert h.shape[0] == k_steps + 1, "a REJECTED step: the twin gate reads per ACCEPTED step"
    steps: list[Any] = []
    return types.SimpleNamespace(
        grads=grads, h=h, inner=inner, k_steps=k_steps, prods=prods, steps=steps, walks=walks
    )


def twin_gate_counts(reading: dict) -> dict:
    """The reading's EXACT half.

    Every count per step, per product and per walk — and the per-state store's end-of-arm reading (a
    reading banked before the key reads ``None``, which no candidate's does).

    Args:
        reading: One arm's reading.

    Returns:
        The counts of its steps, products and walks.
    """
    return {
        "steps": [r["counts"] for r in reading["steps"]],
        "products": [r["counts"] for r in reading["products"]],
        "walks": [r["counts"] for r in reading["walks"]],
        "store": reading.get("store"),
    }


def twin_gate_session(snapshot: dict, transient: dict) -> dict:
    """A session.

    The transient reading beside the same session's snapshot twin, and the gated walls — each a
    ratio to the snapshot's per-step cost on the same box and boot (the mean wall of its warm
    accepted steps), so the box's speed cancels (measured: a +3.48 % cross-boot offset at np=16 on
    identical code). Per warm accepted step and per state.

    **The unit is the snapshot's step, not its product, and the BANK's own repeats chose it** (set
    before any candidate was read): over the first reading's three warm repeats the snapshot's warm
    product median moved **10.5 %** (0.641-0.708 s) — a ~0.7 s unit — against **1.1 %** for its warm
    steps' total (12.47-12.61 s) and 5.0 % for the transient's own product, so a per-product
    normaliser gave the product a 16 % band of which two thirds was the denominator's. ``reads``
    keeps item 1(c)'s quantity — the product per state against the snapshot's product — as a read
    beside the verdict, never gated here.

    Args:
        snapshot: The snapshot twin's reading.
        transient: The transient twin's reading.

    Returns:
        The two readings with their ratios and reads.
    """
    unit = float(np.mean([s["wall_s"] for s in snapshot["steps"][1:]]))
    ratios = {
        "product_per_state": transient["per_state"]["product_s"] / unit,
        "walk_per_state": transient["per_state"]["walk_s"] / unit,
    }
    for k in range(2, len(transient["steps"]) + 1):
        ratios[f"step_{k}"] = transient["steps"][k - 1]["wall_s"] / unit
    reads = {
        "snapshot_step_s": unit,
        "product_per_state_over_snapshot_product": transient["per_state"]["product_s"]
        / snapshot["per_state"]["product_s"],
    }
    return {"snapshot": snapshot, "transient": transient, "ratios": ratios, "reads": reads}


def twin_gate_band(values: list) -> tuple:
    """Pure.

    ``(lo, hi, band)`` of a wall's banked repeats — ``band = hi / lo - 1``, the repeats' own
    relative spread. At least two, or there is no band.

    Args:
        values: The repeats' values.

    Returns:
        ``(lo, hi, spread)``: the least, the greatest and their relative spread.
    """
    assert len(values) >= 2, f"a band needs at least two repeats, got {len(values)}"
    lo, hi = min(values), max(values)
    return lo, hi, hi / lo - 1.0


def _twin_gate_config(c: dict) -> dict:
    """A reading's resolved configuration, its operator record read as the arm ran it.

    The record is read by `operator_configuration_ran` (a key the record predates ran its `before`),
    so a key the spelling table gained after the bank (the held set and scope, the moved
    `fo_jacobian_retain`) compares as the value the banked arm ran rather than as a move (otherwise
    the twin gate reads red with every count and wall untouched). **The outer loop the same way**
    (`study.outer_loop_ran`: a key the record predates ran `PRE_OUTER_LOOP`'s value): otherwise the
    `discontinuity` key turns the twin gate Red with every count and wall inside the ratchet.

    Args:
        c: The reading's configuration.

    Returns:
        The configuration with its operator record as the arm ran it.
    """
    from jaxmali.core.config import operator_configuration_ran
    from jaxmali.inversion.study import outer_loop_ran

    out = dict(c)
    if "operator_configuration" in out:
        out["operator_configuration"] = operator_configuration_ran(out["operator_configuration"])
    if "outer_loop" in out:
        out["outer_loop"] = outer_loop_ran(out["outer_loop"])
    return out


def twin_gate_verdict(repeats: list, cand: dict) -> list:
    """Pure.

    Every defect of a candidate session against the banked repeats, as ``(axis, message)``; ``[]``
    is PASS. Axes: ``configuration`` (the reading's resolved configuration, its operator record read
    as the arm ran it), ``counts`` (EXACT, both arms — a moved snapshot is a moved control) and
    ``wall`` (each gated ratio inside ``[lo / (1 + band), hi * (1 + band)]`` of the repeats; under
    the band is an improvement, reported to be re-banked, never a failure).

    Args:
        repeats: The ratchet's repeats.
        cand: The candidate's configuration.

    Returns:
        Each defect, as a message; empty when the ratchet holds.
    """
    out = []
    ref = repeats[0]
    for arm in ("snapshot", "transient"):
        rc, cc = _twin_gate_config(ref[arm]["config"]), _twin_gate_config(cand[arm]["config"])
        if cc != rc:
            moved = sorted(k for k in rc if cc.get(k) != rc[k])
            out.append(("configuration", f"{arm}: the configuration moved on {moved}"))
        got, want = twin_gate_counts(cand[arm]), twin_gate_counts(ref[arm])
        for part in ("steps", "products", "walks", "store"):
            if got[part] != want[part]:
                out.append(("counts", f"{arm} {part}: {got[part]} != banked {want[part]}"))
    for q in ref["ratios"]:
        lo, hi, band = twin_gate_band([r["ratios"][q] for r in repeats])
        v = cand["ratios"].get(q)
        if v is None:
            out.append(("wall", f"{q}: not read"))
        elif v > hi * (1.0 + band):
            out.append(
                ("wall", f"{q} {v:.4f} > {hi:.4f} x (1 + {band:.4f}) — banked [{lo:.4f}, {hi:.4f}]")
            )
    return out


def _twin_gate_busy_pct(dt: float = 2.0) -> float:
    """The box's CPU busy fraction over ``dt``, from `/proc/stat`.

    It is `tests/harness/fast_box.py`'s settle measure (user + nice + system + irq + softirq +
    steal over the total).

    Args:
        dt: The interval read [s].

    Returns:
        The busy percentage.
    """
    import time

    def snap() -> tuple:
        v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
        busy = v[0] + v[1] + v[2] + v[5] + v[6] + v[7]
        return busy, busy + v[3] + v[4]

    b1, t1 = snap()
    time.sleep(dt)
    b2, t2 = snap()
    return 100.0 * (b2 - b1) / max(t2 - t1, 1)


def _twin_gate_settle() -> float:
    """Wait for a settled box and return its busy percentage, or fail.

    An unsettled wall is not a measurement, and a skip would let the tier read green with the
    gate unscored.

    Returns:
        The settled box's busy percentage.

    Raises:
        AssertionError: The box does not settle.
    """
    import importlib.util
    import time

    spec = importlib.util.spec_from_file_location(
        "_fast_box_twin_gate", os.path.join(REPO, "tests", "harness", "fast_box.py")
    )
    fb = importlib.util.module_from_spec(cast("ModuleSpec", spec))
    cast("Loader", cast("ModuleSpec", spec).loader).exec_module(fb)
    t0 = time.monotonic()
    while True:
        busy = _twin_gate_busy_pct()
        if busy < fb.SETTLED_BUSY_PCT:
            return busy
        if time.monotonic() - t0 > fb.SETTLE_WAIT_S:
            raise AssertionError(
                f"NOT SETTLED: the box is {busy:.2f} % busy after {fb.SETTLE_WAIT_S} s (settled < "
                f"{fb.SETTLED_BUSY_PCT} %) — the twin gate is a `timing` row, run it ALONE"
            )


def twin_gate_arm(case: str, out_dir: str, spec: dict, *extra: str) -> tuple:
    """Run one twin-gate arm on a settled box, pinned, and read its record.

    Args:
        case: The case directory.
        out_dir: The arm's output directory.
        spec: The arm's settings: flags and environment.
        *extra: The arm's further driver arguments.

    Returns:
        ``(res, busy)``: the arm's record and the box's busy percentage before it.
    """
    busy = _twin_gate_settle()
    res = run(
        case,
        out_dir,
        *_TWIN_GATE_COMMON,
        *extra,
        *spec["flags"],
        env=spec["env"],
        pin=TWIN_GATE_PIN,
    )
    return res, busy
