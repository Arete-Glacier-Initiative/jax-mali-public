"""The trust-region bars' checks: each banked bar against the configuration the code resolves.

A bar is a banked inversion at a method's shipped configuration. The snapshot bars are the humboldt
twin's (`SNAPSHOT_BANK`) and the transient bar its 2-year transient twin's (`TRANSIENT_BANK`),
each with its arm's meta banked beside it. These functions read a bar's columns, its meta, its
operator configuration and its transient key, and return the defects a row asserts empty.
"""

import hashlib
import os
import pathlib
import re
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.runtime.records import (
    GN_FORWARD_MARKER,
    INNER_SOLVE_MARKER,
    JAC_RETAIN_MARKER,
    LIN_STORE_MARKER,
    OPERATOR_CONFIGURATION_MARKER,
    OUTER_LOOP_MARKER,
    STORE_BOUNDS_MARKER,
    parse_configuration_line,
)

if TYPE_CHECKING:
    from typing import Any, TypedDict

    import jax

    _SurfaceVelocityProblemOptions = TypedDict(
        "_SurfaceVelocityProblemOptions",
        {
            "cell_area": Any,
            "cells_on_edge": Any,
            "dc_edge": Any,
            "dv_edge": Any,
            "err_u": Any,
            "err_v": Any,
            "observed": Any,
            "prior": Any,
            "u_obs": Any,
            "v_obs": Any,
        },
    )
    _LinearizationRetentionForOptions = TypedDict(
        "_LinearizationRetentionForOptions",
        {"globalization": str | None, "linearization": str | None},
    )


#: the snapshot bars' bank: each trust-region method's bar on the humboldt twin, its spread over
#: boots, the resolution they hold and each arm's meta
SNAPSHOT_BANK = (
    pathlib.Path(__file__).resolve().parents[1]
    / "baselines"
    / "banked"
    / "trust_region_bars_twin.json"
)
#: the transient bar's bank: Gauss–Newton's bar on the humboldt 2-year twin, its spread over
#: boots, the resolution they hold, the memory ratchet's same-boot control and each arm's meta
TRANSIENT_BANK = SNAPSHOT_BANK.with_name("trust_region_bars_transient_twin.json")
#: the run a snapshot bar is: the twin at np 1 from the prior to J <= 0.5
BAR_RUN = (1, 0.5)
#: a bar's integer figures, each with the field of its meta's `invert:` line it is transcribed from
_INVERT_FIELDS = (
    ("iters", "iters"),
    ("evaluations", "grad"),
    ("hvp", "hvp"),
    ("newton", "newton"),
    ("ksp", "ksp"),
    ("negcurv", "negcurv"),
    ("second_order", "second_order"),
    ("fallback", "fallback"),
)


def newton_misfit_form_defaults() -> set:
    """Every default of the Newton product's spelling of eq. 6, read where it is set.

    Every site that defaults the Newton product's spelling of eq. 6: the two `problem.py` entry
    points' signatures, and the driver's parameter and its flag, read by AST — a default moved at
    any one of them must move the bar with it.

    Returns:
        Each default value found.
    """
    import ast
    import inspect

    from jaxmali.inversion.problem import SurfaceVelocityProblem

    found = {
        inspect.signature(getattr(SurfaceVelocityProblem, f)).parameters["misfit_form"].default
        for f in ("hessian_operator", "hessian_linearize")
    }
    repo = pathlib.Path(__file__).resolve().parents[2]
    tree = ast.parse(
        (repo / "examples" / "run_case.py").read_text()
        + "\n"
        + (repo / "src" / "jaxmali" / "inversion" / "run.py").read_text()
        + "\n"
        + (repo / "src" / "jaxmali" / "runtime" / "run.py").read_text()
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_run_inversion":
            args = node.args.args + node.args.kwonlyargs
            defaults: list[ast.expr | None] = [None] * (
                len(node.args.args) - len(node.args.defaults)
            )
            defaults += list(node.args.defaults) + list(node.args.kw_defaults)
            for a, d in zip(args, defaults):
                if a.arg == "newton_misfit_form":
                    found.add(ast.literal_eval(cast("ast.expr", d)))
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "_flag"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "--newton-misfit-form"
        ):
            found.add(ast.literal_eval(node.args[1]) if len(node.args) > 1 else None)
    # the flag's default is the experiment configuration's field
    import dataclasses

    from jaxmali.inversion.study import OptimizerOptions

    found |= {
        f.default
        for f in dataclasses.fields(OptimizerOptions)
        if f.metadata.get("flag") == "--newton-misfit-form"
    }
    return found


def bar_defects(bars: dict, misfit_defaults: "set | None" = None) -> list:
    """Every trust-region method's bar at its shipped configuration, its operator proved.

    Every trust-region method has a bar at its shipped configuration, operator proved — and
    Newton-CG's bar ran the Newton product's shipped spelling of eq. 6.

    Args:
        bars: The bank's bars, by method.
        misfit_defaults: The Newton product's defaults in place of the tree's, or None to read them.

    Returns:
        The defects, one string each.
    """
    import dataclasses

    from jaxmali.inversion.study import TRUST_REGION_METHODS, TrustRegionConfig

    out = []
    if set(bars) != set(TRUST_REGION_METHODS):
        out.append(f"methods {sorted(bars)} != {sorted(TRUST_REGION_METHODS)}")
    for m, bar in bars.items():
        want = {k: str(v) for k, v in dataclasses.asdict(TrustRegionConfig.for_method(m)).items()}
        diff = _column_diff(want, bar["inner_solve"])
        if diff:
            out.append(f"{m}: the bar {bar['arm']} ran another configuration on {diff}")
        if (bar["second_order"] > 0) != (m == "newton-cg"):
            out.append(f"{m}: second_order {bar['second_order']} is not {m}'s operator")
        if (bar["np"], bar["stop_cost"]) != BAR_RUN or bar["J"] > bar["stop_cost"]:
            out.append(f"{m}: not the twin's arm at np {BAR_RUN[0]} to J <= {BAR_RUN[1]}")
    if "newton-cg" in bars:
        shipped = newton_misfit_form_defaults() if misfit_defaults is None else misfit_defaults
        ran = bars["newton-cg"].get("newton_misfit_form")
        if shipped != {ran}:
            out.append(
                f"newton-cg: the bar {bars['newton-cg']['arm']} ran newton_misfit_form {ran!r}, "
                f"the shipped default is {sorted(map(str, shipped))}"
            )
    # The outer loop: registered beside the column, so held to the bar by its own clause: an entry
    # without `outer_loop` ran `PRE_OUTER_LOOP`, and an entry without `forcing` ran `column`
    # (`study.outer_loop_ran`)
    from jaxmali.inversion.study import TRUST_REGION_LOOP, outer_loop_ran

    for m, bar in bars.items():
        ran = outer_loop_ran(bar.get("outer_loop"))
        if ran != TRUST_REGION_LOOP.get(m):
            out.append(
                f"{m}: the bar {bar['arm']} ran the outer loop {ran}, the method's registered "
                f"one is {TRUST_REGION_LOOP.get(m)}"
            )
    return out


def meta_defects(bank: dict) -> list:
    """Every snapshot bar and spread entry against its arm's banked meta.

    A transcription is a second copy of a measured record, so each figure is held to the arm's own
    `meta.txt`, banked beside it: the counts, the cost, the wall, the boot, the commit, the
    rank count, the inner solve, the outer loop and the Newton product's spelling of eq. 6.

    Args:
        bank: The snapshot bars' bank.

    Returns:
        The defects, one string each, led by the arm.
    """
    entries = list(bank["bars"].values()) + [a for v in bank["spread"].values() for a in v]
    out = []
    for e in entries:
        meta = bank["metas"].get(e["arm"])
        if meta is None:
            out.append(f"{e['arm']}: no banked meta")
            continue
        out += [f"{e['arm']}: {d}" for d in _entry_meta_defects(e, meta)]
    return out


def _entry_meta_defects(e: dict, meta: str) -> list:
    """One entry's figures against its meta.

    Args:
        e: The bar or spread entry.
        meta: Its arm's banked meta.

    Returns:
        The defects, one string each.
    """
    from jaxmali.inversion.study import outer_loop_ran

    out = []
    if hashlib.sha256(meta.encode()).hexdigest() != e["meta_sha256"]:
        out.append("the meta is not the one the arm wrote")
    inv = [ln for ln in meta.splitlines() if ln.startswith("invert: ")]
    if not inv:
        return [*out, "the meta has no invert line"]
    rec = dict(kv.split("=", 1) for kv in inv[-1][len("invert: ") :].split())
    out += [
        f"{k} {e[k]} is not the meta's {rec[f]}" for k, f in _INVERT_FIELDS if int(rec[f]) != e[k]
    ]
    if (float(rec["wall_s"]), float(rec["J"])) != (e["wall_s"], e["J"]):
        out.append(
            f"wall and J {e['wall_s']}, {e['J']} are not the meta's {rec['wall_s']}, {rec['J']}"
        )
    ran = {
        "boot": set(re.findall(r"^boot: (\S+)", meta, re.M)) == {e["boot"]},
        "commit": re.search(rf"^commit {e['commit']}\b", meta, re.M) is not None,
        "rank count": re.search(rf"^run config: np={e['np']}\b", meta, re.M) is not None,
        "inner solve": parse_configuration_line(meta, INNER_SOLVE_MARKER) == e["inner_solve"],
        "outer loop": outer_loop_ran(parse_configuration_line(meta, OUTER_LOOP_MARKER))
        == outer_loop_ran(e.get("outer_loop")),
        "Newton product": re.findall(r"^newton misfit form: (\S+)", meta, re.M)[-1:]
        == [e["newton_misfit_form"]],
    }
    return out + [f"the {k} is not the meta's" for k, ok in ran.items() if not ok]


#: a meta's boot line
_BOOT = r"^boot: (\S+)"
#: the per-state store's counters a transient bar transcribes from its meta's `lin store:` line
_STORE_COUNTS = ("entries", "inserts", "evictions", "hits")
#: the memory readings a transient arm's meta records: the summed peak and what the store held
_MEMORY_READINGS = ("peak_rss_sum_mb", "store")


def transient_meta_defects(bank: dict) -> list:
    """Every transient bar and spread entry against its arm's banked meta, its memory too.

    The figures `meta_defects` holds, and the transient key's measured readings (`_transient_meta`):
    the step capacity, the observations line, the velocity support, the store bounds, the walk
    spelling, the retain direction, the operator configuration, and the memory (the summed peak,
    what the per-state store held and one control's states). The memory ratchet's same-boot control
    and its readings are held to their arms' metas the same way (`_memory_meta_defects`).

    Args:
        bank: The transient bar's bank.

    Returns:
        The defects, one string each, led by the arm.
    """
    out = meta_defects(bank)
    metas = bank["metas"]
    entries = list(bank["bars"].values()) + [a for v in bank["spread"].values() for a in v]
    for e in (e for e in entries if e["arm"] in metas):
        held = {**e, "memory": {k: e["memory"][k] for k in _MEMORY_READINGS}}
        out += [
            f"{e['arm']}: the {k} is not the meta's"
            for k, v in _transient_meta(metas[e["arm"]]).items()
            if held[k] != v
        ]
    for e in bank["bars"].values():
        out += _memory_meta_defects(e["memory"], metas)
    return out


def _memory_meta_defects(memory: dict, metas: dict) -> list:
    """A bar's memory ratchet against its arms' metas: the same-boot control and the readings.

    Args:
        memory: The bar's memory entry.
        metas: The bank's metas, by arm.

    Returns:
        The defects, one string each, led by the arm.
    """
    out = []
    rep = memory["replaced"]
    meta = metas.get(rep["arm"], "")
    if hashlib.sha256(meta.encode()).hexdigest() != rep["meta_sha256"]:
        out.append(f"{rep['arm']}: the meta is not the one the arm wrote")
    if {k: rep[k] for k in _MEMORY_READINGS} != _transient_meta(meta)["memory"]:
        out.append(f"{rep['arm']}: the memory is not the meta's")
    rat = memory["ratchets"][-1]
    for arm, boot, mb in zip(rat["arms"], rat["boots"], rat["readings_mb"], strict=True):
        meta = metas.get(arm, "")
        read = (_transient_meta(meta)["memory"]["peak_rss_sum_mb"], re.findall(_BOOT, meta, re.M))
        if read != (mb, [boot]):
            out.append(f"{arm}: the ratchet's reading is not the meta's")
    return out


def _transient_meta(meta: str) -> dict:
    """The transient key's readings a meta records, as a transient bar transcribes them.

    Args:
        meta: An arm's banked meta.

    Returns:
        Each reading by the bar's key, ``memory`` the summed peak and what the store held.
    """
    inv = [ln for ln in meta.splitlines() if ln.startswith("invert: ")][-1:]
    rec = dict(kv.split("=", 1) for ln in inv for kv in ln[len("invert: ") :].split())
    lin = parse_configuration_line(meta, LIN_STORE_MARKER) or {}
    bounds = parse_configuration_line(meta, STORE_BOUNDS_MARKER) or {}

    def last(pattern: str) -> "str | None":
        return (re.findall(pattern, meta, re.M) or [None])[-1]

    peak, capacity = last(r"^peak_rss_sum_mb: (\S+)"), last(r"--step-capacity (\d+)")
    return {
        "step_capacity": int(capacity) if capacity else None,
        "observations_line": last(r"^(observations: .*)$"),
        "velocity_support": last(r"^velocity support: (\S+)"),
        "store_bounds_mb": {k: int(v) for k, v in bounds.items()},
        "gn_forward": last(rf"^{GN_FORWARD_MARKER} (\S+)"),
        "jacobian_retain": last(rf"^{JAC_RETAIN_MARKER} (\S+)"),
        "operator_configuration": parse_configuration_line(meta, OPERATOR_CONFIGURATION_MARKER),
        "memory": {
            "peak_rss_sum_mb": float(peak) if peak else None,
            "store": {
                "held": lin.get("lin_store_held"),
                "scope": lin.get("lin_store_scope"),
                **{k: int(lin.get(f"lin_store_{k}", -1)) for k in _STORE_COUNTS},
                "states_per_walk": int(rec.get("solves", 0)) // max(int(rec.get("grad", 1)), 1),
            },
        },
    }


#: What invalidates a transient cost figure: the transient bar's key, wider than the snapshot bar's.
#: Each entry is a quantity the per-product / per-evaluation wall, the counts or the memory depend
#: on; the `fast` detector holds the ones the code decides, and the case decides the rest (the
#: files' hashes), which no row here reads.
TRANSIENT_BAR_KEY: dict = {
    "inner_solve": "the method's column — every product count and the step path (as the snapshot)",
    "outer_loop": "the globalization and the re-solve spelling — the outer count (as the snapshot)",
    "operator_configuration": "every FO derivative spelling — on a transient each product is a "
    "tangent AND an adjoint SWEEP over S states, so a spelling's per-step cost is multiplied by S",
    "store_bounds_mb": "the u* store, the tangent stash and the J store hold a FEW states and a "
    "transient walks S of them: whether a re-walk or a backward step is served depends on S x "
    "bytes-per-state against the bound (the snapshot never reaches one)",
    "step_checkpoint": "reverse mode's per-slot checkpoint decides what the backward re-computes "
    "and what rank 0 holds — the memory slope and the adjoint sweep's wall",
    "normalisation": "the misfit's time normalisation sets J's scale, the prior's balance and so "
    "the descent path and every count",
    "velocity_support": "which (cell or pixel, epoch) the velocity term observes: "
    "the per-state `dynamic` support drops what the scored walk holds off its dynamic ice, so J, "
    "its gradient and the descent path move with it — a code-decided refinement of `epochs`' "
    "observed set (a record without the key ran `unmasked`, the only operator before the key)",
    "step_capacity": "the COMPILED slots per interval: dead slots cost no solve but every slot's "
    "checkpoint is stacked — the memory term m x C",
    "case_files_sha256": "the window (start/stop), the adaptive rule (CFL fraction, dt bounds), "
    "the forcing and the grid: S per model-year and the Newton per step (fidelity row)",
    "epochs": "which epochs at which offsets: the observed set per epoch and so J and the path",
    "stop_rule": "the arm's stop: the outer count",
    "np": "the decomposition: every wall",
    "gn_forward": "which walk serves f, g and H: `separate` makes 3S forward solves "
    "per accepted step and `shared` S — the solves, the Newton and every per-step wall",
    "jacobian_retain": "which derivative fills the J store keeps (`directed` or "
    "`first_visit`): under `hold_across_sweeps` it decides whether a product's backward sweep "
    "re-fills J at every state — the fills, and the per-state wall of every product after the "
    "first (it was outside this key)",
    "memory": "the arm's summed peak RSS and what its per-state store held: the store "
    "is what a product per state at the serve's price is bought with, and until this key the bar "
    "carried no memory at all — 23.3 GB under `single` became 99-121 GB with nothing gated; the "
    "figure is held under a RATCHET (`_transient_memory_defects`)",
}


def _transient_memory_defects(memory: dict, *, states_per_walk: int) -> list:
    """Check a transient bar's memory entry against its ratchet.

    ``memory`` is a bar's entry: ``peak_rss_sum_mb`` (the peak summed over its ranks), ``store``
    (what its per-state store held when it ended) and ``ratchets`` — an append-only list (a
    superseded ceiling stays), the last its ceiling in MB with the readings it was set from. A
    defect is:

    * the summed peak above the ceiling;
    * the store ending with more entries than one control's ``states_per_walk`` states;
    * a ceiling that is not derived: it is the banked readings' maximum times one plus their own
      relative spread (the twin gate's band rule, `twin_gate_band`), and the readings span at least
      two boots (a band read on one boot carries no boot term and fails a fraction of sessions on
      any tree).

    Args:
        memory: A bar's memory entry.
        states_per_walk: One control's states.

    Returns:
        The defects, one string each; empty where the ratchet holds.
    """
    out = []
    rat = (memory.get("ratchets") or [{}])[-1]
    if not rat.get("ceiling_mb"):
        return ["the memory entry carries no ratchet"]
    readings = [float(v) for v in rat["readings_mb"]]
    band = max(readings) / min(readings) - 1.0
    if len(readings) < 2 or len(set(rat["boots"])) < 2:
        out.append(f"the ratchet's readings span {len(set(rat['boots']))} boot(s), fewer than 2")
    if abs(float(rat["ceiling_mb"]) - max(readings) * (1.0 + band)) > 0.05:
        out.append(
            f"the ceiling {rat['ceiling_mb']} MB is not max{readings} x (1 + their spread "
            f"{band:.5f}) — typed, not derived"
        )
    peak = float(memory["peak_rss_sum_mb"])
    if peak > float(rat["ceiling_mb"]):
        out.append(
            f"summed peak {peak:.1f} MB above the ratchet's {float(rat['ceiling_mb']):.1f} MB"
        )
    entries = int(memory["store"]["entries"])
    if entries > int(states_per_walk):
        out.append(
            f"the store ended holding {entries} entries, more than one control's "
            f"{states_per_walk} states"
        )
    return out


#: Inner-solve values that act only after a rejected step: `predicted` and `predicted_held` differ
#: only in the CG re-solve that follows a rejection (`fit_newton_cg`'s rejection branch: `predicted`
#: drops the forcing reference there), so a bar whose legs rejected nothing ran the same arithmetic
#: under either and is held equal here. The premise is each leg's own `run.log`: no `rho` at or
#: below the acceptance threshold (the twin gate's twins hold theirs by their own exact counts).
_REJECTION_ONLY_VALUES: dict = {"cg_forcing_ref": frozenset({"predicted", "predicted_held"})}


def _column_diff(want: dict, ran: dict) -> list:
    """The column keys a record ran differently from ``want``, a rejection-only pair held equal.

    Args:
        want: The column the code resolves.
        ran: The record's column.

    Returns:
        The keys, sorted.
    """

    def same(k: str) -> bool:
        a, b = want.get(k), ran.get(k)
        return a == b or {a, b} <= _REJECTION_ONLY_VALUES.get(k, frozenset())

    return sorted(k for k in set(want) | set(ran) if not same(k))


#: operator-configuration keys the bar carries as a column of its own (compared by name)
_COLUMN_KEYS = frozenset({"fo_jacobian_retain"})


#: Spellings that act only on a failed warm solve (`fo_failed_solve_krylov`): a bar whose legs had
#: no failed solve ran the same arithmetic under either value, so they are not a configuration move
#: for it. The premise is every transient leg's own `run.log`: it records no DIVERGED_ reason.
_FAILURE_ONLY_KEYS = frozenset({"fo_failed_solve_krylov"})


def transient_bar_defects(
    transient: dict,
    *,
    normalisation: "str | None" = None,
    velocity_support: "str | None" = None,
) -> list:
    """Every transient bar at the configuration the code resolves, on the keys the code decides.

    The keys are those of `TRANSIENT_BAR_KEY` that the code decides; ``normalisation`` and
    ``velocity_support`` override the objective's own readings (the negative controls). A record
    without ``velocity_support`` ran `unmasked` (`_ran_support`).

    Args:
        transient: The bank's transient bars, by method.
        normalisation: The time normalisation in place of the objective's, or None.
        velocity_support: The velocity support in place of the objective's, or None.

    Returns:
        The defects, one string each.
    """
    import dataclasses

    from jaxmali.inversion.study import TrustRegionConfig
    from jaxmali.solver.fo import head, solve

    live_bounds = {
        "u_store": head.U_STORE_MB,
        "tangent_stash": head.TANGENT_STASH_MB,
        # the resolved bound (a registered setting), so a run-level override is a different
        # configuration from the constant the bar ran at
        "jac_store": solve.jacobian_store_mb(),
        # the per-state linearization store's bound, resolved the same way
        "lin_store": int(solve.linearization_store_mb()),
    }
    out = []
    for m, bar in transient.items():
        # `velocity_support` has a `before` value (`_ran_support`), so a record may lack it
        missing = sorted(set(TRANSIENT_BAR_KEY) - set(bar) - {"velocity_support"})
        if missing:
            out.append(f"{m}: the transient bar carries no {missing}")
            continue
        arms = "+".join(leg["arm"] for leg in bar["legs"])
        want = {k: str(v) for k, v in dataclasses.asdict(TrustRegionConfig.for_method(m)).items()}
        # The operator configuration the composition resolves: the per-state linearization store is
        # the composition's default, not the table's. A transient Gauss–Newton run is built with
        # `linearization_retention_for`'s answer, so the live configuration is read at that answer,
        # and a default that moves turns this red.
        #
        # And what the store holds, for which controls: `linearization_store_for`'s answer for the
        # same composition (`lean` / `current` on a transient, the table's on a snapshot), so a bar
        # measured under another held set or scope turns this red

        _composed_ops = _composed_operator_configuration(m, want)

        live_ops = _composed_ops(True)
        diff = _column_diff(want, bar["inner_solve"])
        bar_ops = _bar_operator_configuration(arms, bar, diff, m, out)
        # `fo_jacobian_retain` is a spelling (in `active_spellings`, so in the live record) and the
        # bar carries it as its own column, `jacobian_retain`, compared one clause down: one key,
        # one detector
        ops = sorted(
            k
            for k in (set(live_ops) | set(bar_ops)) - _COLUMN_KEYS - _FAILURE_ONLY_KEYS
            if live_ops.get(k) != bar_ops.get(k)
        )
        _append_operator_and_bound_defects(bar, live_bounds, m, ops, out)
        objective = _append_objective_and_walk_defects(bar, m, normalisation, out, velocity_support)
        out += [
            f"{m}: memory — {d}"
            for d in _transient_memory_defects(
                objective.mem, states_per_walk=int(objective.mem["store"]["states_per_walk"])
            )
        ]
        # The twin gate's ratchet: the twin's last reading ran the shipped defaults plus what its
        # candidate declares (the walk spelling, and the environment it adds, which the twin gate
        # itself holds) — so every key the code decides is held here under that declared
        # environment, and a default that moves turns this red before the gate is run
        for r in (bar.get("twin") or {}).get("readings", [])[-1:]:
            declared = r["candidate"].get("env", {})
            saved = {k: os.environ.get(k) for k in declared}
            os.environ.update(declared)
            try:
                # the twin's arms are built by the same composition (the twin gate declares the
                # candidate's flags; the store spelling it names is the composition's) — and what
                # the store holds is resolved per arm: the transient arm's is the composition's, the
                # snapshot arm's the table's
                twin_ops_by_arm = {
                    "snapshot": _composed_ops(False),
                    "transient": _composed_ops(True),
                }
            finally:
                for k, v in saved.items():
                    _restore_env(k, v)
            for arm in ("snapshot", "transient"):
                cfg = r["repeats"][0][arm]["config"]
                ops = _twin_operator_diff(arm, cfg, twin_ops_by_arm)
                if ops:
                    out.append(f"{m} twin {arm}: the operator configuration moved on {ops}")
                diff = _column_diff(want, cfg["inner_solve"])
                if diff:
                    out.append(f"{m} twin {arm}: ran another column on {diff}")
                _append_twin_loop_and_bound_defects(arm, cfg, live_bounds, m, out)
                if arm == "transient" and cfg["normalisation"] != objective.read:
                    out.append(f"{m} twin {arm}: the time normalisation moved")
                if _ran_support(cfg) != objective.support:
                    out.append(f"{m} twin {arm}: the velocity support moved")
    return out


def _composed_operator_configuration(m: str, want: dict) -> Callable[[bool], dict]:
    """Build the operator configuration the composition resolves for a method, per arm.

    Args:
        m: The method.
        want: The method's resolved column, as strings.

    Returns:
        The method's operator configuration for a transient arm (``True``) or a snapshot one.
    """
    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.inversion import study
    from jaxmali.inversion.study import TRUST_REGION_LOOP
    from jaxmali.solver.factory import operator_configuration

    def _composed_ops(transient_: bool, m_: str = m, want_: dict = want) -> dict:
        _kw: _LinearizationRetentionForOptions = dict(
            globalization=TRUST_REGION_LOOP.get(m_, {}).get("globalization"),
            linearization=want_.get("linearization"),
        )
        _ret = study.linearization_retention_for(m_, None, **_kw)
        _held, _scope = study.linearization_store_for(
            m_, _ret, None, None, transient=transient_, **_kw
        )
        return operator_configuration(
            "primitive",
            derivative_pc=FO_SPELLINGS["fo_derivative_preconditioner"]["default"],
            linearization_retention=_ret,
            linearization_held=_held,
            linearization_scope=_scope,
        )

    return _composed_ops


def _bar_operator_configuration(arms: str, bar: dict, diff: list, m: str, out: list) -> dict:
    """Append the bar's column and outer-loop defects and read its operator configuration.

    Args:
        arms: The bar's legs' arm names, joined.
        bar: The transient bar.
        diff: The column keys the bar ran differently.
        m: The method.
        out: The defects, appended to.

    Returns:
        The operator configuration the bar ran.
    """
    from jaxmali.core.config import operator_configuration_ran
    from jaxmali.inversion.study import TRUST_REGION_LOOP, outer_loop_ran

    if diff:
        out.append(f"{m}: the transient bar {arms} ran another column on {diff}")
    if outer_loop_ran(bar["outer_loop"]) != TRUST_REGION_LOOP.get(m):
        out.append(f"{m}: the transient bar {arms} ran another outer loop")
    # a key the record lacks ran the spelling's `before` value (`outer_loop_ran`'s rule)
    bar_ops = operator_configuration_ran(bar["operator_configuration"])
    return bar_ops


def _append_operator_and_bound_defects(
    bar: dict, live_bounds: dict, m: str, ops: list, out: list
) -> None:
    """Append the bar's operator-configuration and store-bound defects.

    Args:
        bar: The transient bar.
        live_bounds: The store bounds the code resolves.
        m: The method.
        ops: The operator keys the bar ran differently.
        out: The defects, appended to.
    """
    if ops:
        out.append(f"{m}: the operator configuration moved on {ops}")
    if bar["store_bounds_mb"] != live_bounds:
        out.append(f"{m}: the store bounds moved: {bar['store_bounds_mb']} != {live_bounds}")


def _append_objective_and_walk_defects(
    bar: dict, m: str, normalisation: str | None, out: list, velocity_support: str | None
) -> types.SimpleNamespace:
    """Append the bar's checkpoint, objective, operator and walk defects.

    Args:
        bar: The transient bar.
        m: The method.
        normalisation: The time normalisation in place of the objective's, or None.
        out: The defects, appended to.
        velocity_support: The velocity support in place of the objective's, or None.

    Returns:
        ``mem``, ``read``, ``support``, by name.
    """
    from jaxmali import model
    from jaxmali.inversion import study
    from jaxmali.solver.fo import solve

    if bool(bar["step_checkpoint"]) != bool(model.STEP_CHECKPOINT):
        out.append(f"{m}: the step checkpoint moved")
    read = normalisation if normalisation is not None else objective_time_normalisation()
    if bar["normalisation"] != read:
        out.append(
            f"{m}: the objective's time normalisation is {read!r}, the bar ran "
            f"{bar['normalisation']!r}"
        )
    support = velocity_support or objective_velocity_support()
    if _ran_support(bar) != support:
        out.append(
            f"{m}: the objective's velocity support is {support!r}, the bar ran "
            f"{_ran_support(bar)!r}"
        )
    if (bar["second_order"] > 0) != (m == "newton-cg"):
        out.append(f"{m}: second_order {bar['second_order']} is not {m}'s operator")
    if bar["gn_forward"] != study.GN_FORWARD:
        out.append(
            f"{m}: the walk spelling is {study.GN_FORWARD!r}, the bar ran {bar['gn_forward']!r}"
        )
    # the retain direction is a registered setting the process resolves: the bar ran one, the
    # code resolves one, and they must agree
    if bar["jacobian_retain"] != solve.jacobian_retain():
        out.append(
            f"{m}: the J store's retain direction is {solve.jacobian_retain()!r}, the bar "
            f"ran {bar['jacobian_retain']!r}"
        )
    # The memory ratchet: the bar's summed peak under its ceiling, its store ending with one
    # control's states
    mem = bar["memory"]
    return types.SimpleNamespace(mem=mem, read=read, support=support)


def _restore_env(k: str, v: str | None) -> None:
    """Restore one environment variable to its saved value, unset where it was unset.

    Args:
        k: The variable's name.
        v: Its saved value, or None where it was unset.
    """
    if v is None:
        os.environ.pop(k, None)
    else:
        os.environ[k] = v


def _twin_operator_diff(arm: str, cfg: dict, twin_ops_by_arm: dict) -> list[str]:
    """Find the operator keys a twin arm ran differently from the composition's.

    Args:
        arm: The twin arm, ``snapshot`` or ``transient``.
        cfg: The arm's banked configuration.
        twin_ops_by_arm: The composition's operator configuration per arm.

    Returns:
        The operator keys, sorted.
    """
    from jaxmali.core.config import operator_configuration_ran

    twin_ran = operator_configuration_ran(cfg["operator_configuration"])
    twin_ops = twin_ops_by_arm[arm]
    # `_FAILURE_ONLY_KEYS` as above: the twin gate's own exact half (`twin_gate_counts`, every count
    # per step, product and walk equal to the banked repeat's) holds its premise —
    # a twin walk whose warm solve failed would retry under FGMRES and move a count
    ops = sorted(
        k
        for k in (set(twin_ops) | set(twin_ran)) - _COLUMN_KEYS - _FAILURE_ONLY_KEYS
        if twin_ops.get(k) != twin_ran.get(k)
    )
    return ops


def _append_twin_loop_and_bound_defects(
    arm: str, cfg: dict, live_bounds: dict, m: str, out: list
) -> None:
    """Append a twin arm's outer-loop, store-bound and retain-direction defects.

    Args:
        arm: The twin arm, ``snapshot`` or ``transient``.
        cfg: The arm's banked configuration.
        live_bounds: The store bounds the code resolves.
        m: The method.
        out: The defects, appended to.
    """
    from jaxmali.inversion.study import TRUST_REGION_LOOP, outer_loop_ran
    from jaxmali.solver.fo import solve

    if outer_loop_ran(cfg["outer_loop"]) != TRUST_REGION_LOOP.get(m):
        out.append(f"{m} twin {arm}: ran another outer loop")
    if cfg["store_bounds_mb"] != live_bounds:
        out.append(f"{m} twin {arm}: the store bounds moved")
    if cfg.get("jacobian_retain") != solve.jacobian_retain():
        out.append(f"{m} twin {arm}: the J store's retain direction moved")


def _ran_support(record: dict) -> str:
    """The velocity support a banked record ran: its own, or `unmasked` without the key.

    Args:
        record: The banked record.

    Returns:
        The support's spelling.
    """
    return record.get("velocity_support", "unmasked")


def objective_velocity_support() -> str:
    """Read the objective's velocity support: `SurfaceVelocityProblem`'s default.

    Read off the objective, never declared; every problem class inherits it.

    Returns:
        The default's spelling.
    """
    from jaxmali.inversion.problem import SurfaceVelocityProblem

    return cast("str", SurfaceVelocityProblem.__dataclass_fields__["velocity_support"].default)


def objective_time_normalisation() -> str:
    """Read the objective's time normalisation off two identical epochs' misfit.

    Read off the objective, never declared: ``time_mean`` when two identical epochs score as one,
    ``sum`` when they score twice, else ``other``. Literal inputs, milliseconds.

    Returns:
        ``time_mean``, ``sum`` or ``other``.
    """
    from jaxmali.inversion.problem import SurfaceVelocityProblem

    n = 3
    one: _SurfaceVelocityProblemOptions = dict(
        u_obs=np.ones(n),
        v_obs=np.zeros(n),
        err_u=np.full(n, 2.0),
        err_v=np.full(n, 2.0),
        observed=np.ones(n, bool),
        cell_area=np.ones(n),
        prior=np.zeros((2, n)),
        cells_on_edge=np.asarray([[0, 1], [1, 2]]),
        dc_edge=np.ones(2),
        dv_edge=np.ones(2),
    )
    two = {
        **one,
        **{k: np.stack([one[k]] * 2) for k in ("u_obs", "v_obs", "err_u", "err_v", "observed")},
    }
    from jaxmali.inversion.observations import with_support

    # the default observable: every cell on the dynamic ice
    uv = with_support(
        jnp.asarray(np.stack([np.full(n, 2.0), np.ones(n)], axis=1)),
        cast("jax.Array", np.ones(n, bool)),
    )
    a = float(SurfaceVelocityProblem(**one).misfit(uv))
    b = float(SurfaceVelocityProblem(**cast("dict[str, Any]", two)).misfit(jnp.stack([uv, uv])))
    return "time_mean" if b == a else ("sum" if b == 2.0 * a else "other")


def assert_the_remaining_controls_fire(
    fired: Callable, monkeypatch: pytest.MonkeyPatch, transient: dict
) -> None:
    """Assert the fusion, column, walk, retain-direction and memory controls each fire.

    Args:
        fired: Asserts a control's defects name it on the bar and on the twin.
        monkeypatch: Installs each control.
        transient: The bank's transient bars.
    """
    import jaxmali.inversion.study as study
    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.solver.fo import solve

    monkeypatch.undo()
    monkeypatch.setenv("JAXMALI_FO_BACKWARD_FUSION", "separate")
    fired(transient_bar_defects(transient), "operator configuration", "fo_backward_fusion")
    monkeypatch.undo()
    flipped = {**study.TRUST_REGION_METHODS["gauss-newton"], "max_cg": 30}
    monkeypatch.setitem(study.TRUST_REGION_METHODS, "gauss-newton", flipped)
    fired(transient_bar_defects(transient), "another column", "max_cg")
    monkeypatch.undo()
    # the walk spelling is the bar's key; the twin's is the candidate the twin gate declares and
    # holds: the control moves the default to the other spelling, whichever ships
    other = next(s for s in study.GN_FORWARDS if s != study.GN_FORWARD)
    monkeypatch.setattr(study, "GN_FORWARD", other)
    fired(transient_bar_defects(transient), "walk spelling", twin_arms=[])
    monkeypatch.undo()
    # the J store's retain direction is the bar's key too
    other_retain = next(
        v for v in FO_SPELLINGS["fo_jacobian_retain"]["values"] if v != solve.jacobian_retain()
    )
    # the twin's arms carry the direction they ran too, so both fire with the bar
    monkeypatch.setenv(FO_SPELLINGS["fo_jacobian_retain"]["env"], other_retain)
    fired(transient_bar_defects(transient), "retain direction")
    monkeypatch.undo()
    # The memory ratchet's negative controls, shown to land. The bar carries the replaced store's
    # reading (`all` / `all`) on its boot: judged as if it were the bar, it is red on what the
    # store holds (more than one control's states). On this case the store's bytes are inside the
    # boots' band (the replaced reading's peak is under the ceiling), so the summed peak's control
    # is the bar's own peak raised above its ceiling. Each injection is asserted before its verdict
    # is read
    mem = transient["gauss-newton"]["memory"]
    s_walk = int(mem["store"]["states_per_walk"])
    assert _transient_memory_defects(mem, states_per_walk=s_walk) == []
    rep, above = mem["replaced"], float(mem["ratchets"][-1]["ceiling_mb"]) + 0.1
    assert rep["store"]["entries"] > s_walk and above > float(mem["peak_rss_sum_mb"]), rep
    for reading, clause in (
        (rep, "more than one control"),
        ({"peak_rss_sum_mb": above, "store": mem["store"]}, "above the ratchet"),
    ):
        as_bar = {**mem, "peak_rss_sum_mb": reading["peak_rss_sum_mb"], "store": reading["store"]}
        red = _transient_memory_defects(as_bar, states_per_walk=s_walk)
        assert any(clause in d for d in red), red
    # ...and the ceiling is derived (its readings' maximum times one plus their band), never typed
    typed = {**mem, "ratchets": [{**mem["ratchets"][-1], "ceiling_mb": above}]}
    assert any("typed" in d for d in _transient_memory_defects(typed, states_per_walk=s_walk))
