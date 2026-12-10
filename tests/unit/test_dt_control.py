"""The fixed-dt optimizer: MALI's fixed-dt mode, held for an outer iterate.

The fixed-dt optimizer: MALI's own fixed-dt mode, held for an outer iterate, the step set from
each walk's CFL record. The model's one argument (``dt_fixed``) and the driver's rule. 0 solves: the
synthetic adaptive fixture (`test_adaptive_stepping.schedule_fixture`'s mesh and laws, a velocity
that moves with the state) and the driver's source.
"""

import math
import pathlib
from typing import TYPE_CHECKING, Never, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.conservation.mass import continuity_process
from jaxmali.core.config import Config
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.mesh.operators import cell_to_edge
from jaxmali.mesh.synthetic import synthetic_planar_mesh, uniform_flow_on_edges
from jaxmali.model import forward

if TYPE_CHECKING:
    from collections.abc import Callable
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec
    from pathlib import Path
    from re import Match
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.core.controls import Controls
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Trajectory


def _cfg() -> "Config":
    # `test_adaptive_stepping.stepping_config`'s configuration: MALI's adaptive rule on, an
    # 80-year interval
    return Config(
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
        adaptive_timestep=True,
        adaptive_cfl_fraction=1.0,
        adaptive_force_interval=80.0,
        adaptive_max_dt=1.0e12,
        adaptive_min_dt=0.0,
    )


_MESH = synthetic_planar_mesh(6, 5, dx=1000.0)
_NI, _CAP = 2, 16


def _vel(m: "Mesh", s: "ModelState", c: "Controls | None") -> "jax.Array":
    return (
        uniform_flow_on_edges(m, 9.7, 0.0)
        * ((jnp.mean(s.H) / 100.0) ** 3)
        * (1.0 + 0.02 * (cell_to_edge(m, s.H) - 100.0))
    )


_H0 = jnp.full(_MESH.n_cells, 100.0) + 5.0 * jnp.sin(jnp.arange(_MESH.n_cells) * 0.7)


def _run(dt_s: "jax.Array | None" = None, h0: "ArrayLike" = _H0) -> "Trajectory":
    from jaxmali.solver.base import velocity_process

    procs = (
        velocity_process(_vel),
        continuity_process(smb_fn=lambda t: jnp.full(_MESH.n_cells, 0.07)),
    )
    st0 = ModelState(
        H=cast("jax.Array", h0),
        u_edge=_vel(_MESH, ModelState(H=cast("jax.Array", h0), u_edge=cast("Any", None)), None),
    )
    return forward(
        _MESH,
        _cfg(),
        st0,
        None,
        procs,
        n_intervals=_NI,
        steps_per_interval=_CAP,
        t0=0.0,
        observe=lambda m, s: s.H,
        dt_fixed=dt_s,
    )


def test_the_FIXED_step_ceil_interval_over_n_closes_each_interval_in_n_steps_no_REMAINDER() -> None:
    """``dt_fixed`` replaces the CFL proposal in every slot's head and keeps MALI's alignment.

    The driver's step is ``ceil(interval / n)`` whole seconds: ``n`` steps close each interval — no
    remainder step — for any ``n``, including those where ``interval / n`` is not a whole second
    (the last step is aligned a few seconds short). NC: ``floor`` leaves a remainder of a few
    seconds, an ``n + 1``-th step; and without ``dt_fixed`` the schedule is the CFL's, not ``n``
    equal steps; a step needing more slots than the capacity is refused; and a step above the walk's
    own advective bound is refused as MALI's fixed-dt mode refuses it.
    """
    interval_s = cast("float", _cfg().adaptive_force_interval) * SECONDS_PER_YEAR
    # The steps are admissible ones: MALI's fixed-dt mode aborts a step above the step's own raw
    # advective bound (`fe_rk.F:988-994`, mirrored by `model.postflight_adaptive`), and this
    # fixture's bound falls to ~17.7 yr as the ice thickens, so n <= 6 (steps of 13.3 yr and
    # longer... 20 yr at n = 4) is REFUSED on this walk (asserted below as MALI's error) and the n
    # read here start at 7 (11.4 yr)
    cfl = _run()
    bound_min_s = float(np.asarray(cfl.cfl_bound)[np.asarray(cfl.live).astype(bool)].min())
    bound_min_s *= SECONDS_PER_YEAR
    assert [n for n in (7, 11, 13) if interval_s % n], "no n leaves a fractional second to round up"
    for n in (7, 11, 13):
        assert math.ceil(interval_s / n) <= bound_min_s, (n, bound_min_s)
        t = _run(jnp.asarray(float(math.ceil(interval_s / n))))
        assert list(np.asarray(t.steps_per_interval)) == [n, n], n
        live = np.asarray(t.live).astype(bool)
        assert np.unique(np.rint(np.asarray(t.dts)[live] * SECONDS_PER_YEAR)).size <= 2
    short = _run(jnp.asarray(float(math.floor(interval_s / 7))))
    assert list(np.asarray(short.steps_per_interval)) == [8, 8], "floor's remainder step"
    sched = np.rint(np.asarray(cfl.dts)[np.asarray(cfl.live).astype(bool)] * SECONDS_PER_YEAR)
    assert np.unique(sched).size > 2, sched
    with pytest.raises(ValueError, match="capacity"):
        _run(jnp.asarray(float(math.ceil(interval_s / (_CAP + 1)))))
    with pytest.raises(ValueError, match="Advective CFL violation"):
        _run(jnp.asarray(float(math.ceil(interval_s / 4))))


def test_a_STOPPED_fixed_step_walk_hands_its_monitor_an_EMPTY_interval_the_DRIVER_returns_on() -> (
    None
):
    """MALI's fixed-dt CFL abort stops the walk at its first step above the bound.

    MALI's fixed-dt CFL abort stops the walk at its first step above the bound
    (`model._forward_adaptive`'s ``stopped`` carry), so a later interval reaches the monitor with no
    live step. A monitor that reads ``ends[-1]`` there raises an IndexError, which comes back from
    XLA as a CpuCallback error in place of the refusal. The model half: a monitor sees the empty
    interval and the run still raises MALI's error. The driver half: its `_monitor` returns on
    ``not m.any()`` before it reads ``ends[-1]``. Can FAIL: the control — a monitor indexing the
    empty interval — loses the refusal.
    """
    interval_s = cast("float", _cfg().adaptive_force_interval) * SECONDS_PER_YEAR
    seen = []

    def guarded(
        t_ends: "np.ndarray",
        dts: "np.ndarray",
        live: "np.ndarray",
        observed: object,
        rec: object,
        cfl_b: "np.ndarray | None" = None,
        cfl_e: "np.ndarray | None" = None,
    ) -> None:
        m = np.asarray(live).astype(bool)
        seen.append(int(m.sum()))
        if not m.any():
            return

    def unguarded(
        t_ends: "np.ndarray",
        dts: "np.ndarray",
        live: "np.ndarray",
        observed: object,
        rec: object,
        cfl_b: "np.ndarray | None" = None,
        cfl_e: "np.ndarray | None" = None,
    ) -> None:
        m = np.asarray(live).astype(bool)
        _ = [float(x) for x in np.asarray(t_ends)[m]][-1]

    def run(monitor: "Callable[..., None] | None") -> "Trajectory":
        from jaxmali.solver.base import velocity_process

        procs = (
            velocity_process(_vel),
            continuity_process(smb_fn=lambda t: jnp.full(_MESH.n_cells, 0.07)),
        )
        st0 = ModelState(
            H=_H0, u_edge=_vel(_MESH, ModelState(H=_H0, u_edge=cast("Any", None)), None)
        )
        return forward(
            _MESH,
            _cfg(),
            st0,
            None,
            procs,
            n_intervals=_NI,
            steps_per_interval=_CAP,
            t0=0.0,
            observe=lambda m, s: s.H,
            dt_fixed=jnp.asarray(float(math.ceil(interval_s / 2))),
            monitor=monitor,
        )

    with pytest.raises(ValueError, match="Advective CFL violation"):
        run(guarded)
    jax.effects_barrier()
    assert len(seen) == _NI and seen[0] >= 1 and seen[-1] == 0, seen
    with pytest.raises(Exception) as lost:
        run(unguarded)
    jax.effects_barrier()
    assert "Advective CFL violation" not in str(lost.value), "the control did not lose the refusal"
    src = (
        (pathlib.Path(__file__).resolve().parents[2] / "examples/run_case.py").read_text()
        + "\n"
        + (pathlib.Path(__file__).resolve().parents[2] / "src/jaxmali/inversion/run.py").read_text()
        + "\n"
        + (pathlib.Path(__file__).resolve().parents[2] / "src/jaxmali/runtime/run.py").read_text()
    )
    body = src[src.index("    def _monitor(") :]
    guard, read = body.index("        if not m.any():"), body.index("        t_years = ends[-1]")
    assert guard < read and "            return\n" in body[guard:read]


def test_the_FIXED_step_gradient_is_Js_derivative_at_every_eps_where_the_adaptive_one_is_not() -> (
    None
):
    """At a fixed step the schedule cannot move, so the adjoint is the derivative of J itself.

    AD against central FD agrees at every eps on a fixture where J is smooth (no masks, no switches;
    0 solves), and the realised schedule moves 0 s. On a real case J is piecewise at such probes (an
    FD arm crosses dynamic-bit switches), which this row separates from a gradient defect. Control:
    the adaptive path on the same fixture and the same probes — whose adjoint holds the schedule
    (`test_adaptive_stepping`'s constant-gap row) — moves its schedule at the widest eps and misses
    FD there by > 100x the fixed path's gap.
    """
    interval_s = cast("float", _cfg().adaptive_force_interval) * SECONDS_PER_YEAR
    # n = 7 (11.4 yr): admissible under MALI's abort on this fixture (the bound falls to ~17.7 yr);
    # a 20-yr step is refused (the row above)
    dt = jnp.asarray(float(math.ceil(interval_s / 7)))
    d = jnp.asarray(np.random.default_rng(9).standard_normal(_MESH.n_cells))

    def cost(h: "jax.Array", dt_s: "jax.Array") -> "jax.Array":
        return jnp.sum(_run(dt_s, h).state.H ** 2)

    def sched(dt_s: "jax.Array", h: "jax.Array") -> "np.ndarray":
        t = _run(dt_s, h)
        return np.rint(np.asarray(t.dts)[np.asarray(t.live).astype(bool)] * SECONDS_PER_YEAR)

    gaps = {}
    for label, dt_s in (("fixed", dt), ("adaptive", None)):
        ad = float(jnp.vdot(jax.grad(cost)(_H0, dt_s), d))
        base = sched(cast("jax.Array", dt_s), _H0)
        rows = []
        for eps in (1e-2, 1e-4, 1e-6):
            fd = float(
                (
                    cost(_H0 + eps * d, cast("jax.Array", dt_s))
                    - cost(_H0 - eps * d, cast("jax.Array", dt_s))
                )
                / (2 * eps)
            )
            moved = sum(
                float(np.abs(sched(cast("jax.Array", dt_s), _H0 + s * eps * d) - base).sum())
                if sched(cast("jax.Array", dt_s), _H0 + s * eps * d).shape == base.shape
                else np.inf
                for s in (1, -1)
            )
            rows.append((eps, moved, abs(ad - fd) / max(abs(fd), 1.0)))
        gaps[label] = rows
        print(
            f"\n  {label}: " + "  ".join(f"eps {e:g} moved {m:g} s rel {r:.2e}" for e, m, r in rows)
        )
    for eps, moved, rel in gaps["fixed"]:
        assert moved == 0.0 and rel <= 1e-6, (eps, moved, rel)
    eps, moved, rel = gaps["adaptive"][0]
    assert moved > 0.0 and rel > 100.0 * gaps["fixed"][0][2], gaps


def test_the_MODEL_states_the_declared_fixed_step_and_the_POLICY_states_the_same_one() -> None:
    """A declared n's step is the model's.

    A declared n's step is the model's (`model.fixed_step_s`, `--dt-fixed-n`); the optimizer's
    policy (`inversion.walks.FixedStep.dt_s`) is the same ``ceil(interval / n)`` whole seconds on
    its own n — the two agree to the bit at every n, and each closes the 80-year interval in n steps
    with no remainder below one second.
    """
    from jaxmali.inversion.walks import FixedStep
    from jaxmali.model import fixed_step_s

    cfg = _cfg()
    for n in (1, 2, 3, 7, 13, 33, 100):
        want = float(
            math.ceil(float(cast("float", cfg.adaptive_force_interval)) * SECONDS_PER_YEAR / n)
        )
        got = fixed_step_s(cfg, n)
        pol = FixedStep(n, config=cfg, capacity=256, n_intervals=_NI).dt_s
        assert got == want == pol, (n, got, want, pol)
        assert 0.0 <= n * got - cast("float", cfg.adaptive_force_interval) * SECONDS_PER_YEAR < n, (
            n,
            got,
        )
    src = _fixed_dt_src()
    assert '_fwd_dt = {"dt_fixed": jnp.asarray(fixed_step_s(cfg_run, int(dt_fixed_n)))}' in src
    # the forward's fixed step takes an inversion walk's declared CFL rule
    assert (
        'if xcfg.step.dt_cfl is not None:\n            _fwd_dt["dt_cfl"] = xcfg.step.dt_cfl' in src
    )


def _fixed_dt_src() -> str:
    """The fixed-dt machinery's text.

    The driver's flags, construction and walks, and the step policy it constructs
    (`inversion/walks.py`).

    Returns:
        The text.
    """
    root = pathlib.Path(__file__).resolve().parents[2]
    return "\n".join(
        (root / p).read_text()
        for p in (
            "examples/run_case.py",
            "src/jaxmali/inversion/walks.py",
            "src/jaxmali/inversion/run.py",
            "src/jaxmali/runtime/run.py",
        )
    )


def test_the_DRIVERs_FIXED_rule_takes_n_from_the_ACCEPTED_walk_and_drops_the_estimate() -> None:
    """The driver's `--dt-control fixed`.

    The step ``ceil(interval / n)``; the first ``n`` from MALI's adaptive step at the start state
    (one startup solve), declared by ``--dt-n``, or carried across legs; at an accepted point ``n``
    from the accepted walk's smallest adaptive step (MALI's proposal, the CFL capped at its
    maximum), a change re-walking the point once before its gradient; only a forward that fails is
    refused (a walk above its own advective bound is a failed forward, MALI's abort), and n_next is
    the ratchet max(n, the record's). NC: nothing of the replaced estimator remains: no defect, no
    drain, no `DtRule`, no `--dt-eta`.
    """
    src = _fixed_dt_src()
    for needle in (
        'if (dt_control or "cfl") not in ("cfl", "fixed"):',
        "return float(math.ceil(self.interval_s / self.n))",
        # the n formula the variant lanes transcribe (`test_adaptive_stepping`'s two FD rows,
        # `test_fo_forward_mode`'s gate 6, `test_fo_front_variants`'s transient gradient)
        "return max(1, math.ceil(self.interval_s / float(step_s) - 1e-9))",
        "float(self._cfg.adaptive_cfl_fraction) * bound, float(self._cfg.adaptive_max_dt) / _SPY",
        # the record's own n is kept, and n_next is the ratchet (n never falls) under `ratchet`, the
        # replaced default (`--dt-step-rule ratchet`)
        "n_record = self._n_for(float(prop.min()) * _SPY)",
        '"n_next": max(self.n, n_record) if self.rule == "ratchet" else self.n,',
        'elif _dtc is not None and _dtc.set_n(w["dt"]["n_next"], "accepted"):',
        # `--dt-hold` holds n0 for the whole run (MALI's fixed-dt mode, its abort the guard): n_next
        # is n itself, so `set_n` never moves it (the constructor also takes `--dt-cfl`, pinned by
        # the CFL-rule row below, and the step rule)
        "dt_hold = xcfg.step.dt_hold",
        '_dt_rule = "hold" if dt_hold else (dt_step_rule or "retry")',
        "                rule=_dt_rule,\n",
        "--dt-hold holds the fixed-dt optimizer's n; it needs --dt-control fixed",
        'w = self._walk_linearized(z, "rewalk")',
        'j, s, uv, push, g = cast("Callable[..., Any]", self.lin_cost)(\n'
        "                z, seed_in, self.step.dt_arg()\n"
        "            )",
        '_n0 = int(_resume_state["dt_n"])',
        "dt_n = None if xcfg.step.dt_n is None else int(xcfg.step.dt_n)",
        # the forward run's fixed step, for the gradient triple
        "dt_fixed_n = xcfg.step.dt_fixed_n",
        "**_fwd_dt,",
    ):
        assert needle in src, needle
    for gone in ("thickness_defect", "outflow_rate", "DtRule", "--dt-eta", "drain", "dwr"):
        assert gone not in src, gone


def test_the_MINIMISER_START_walks_the_FITs_step_and_only_ADAPTIVE_spellings_omit_it() -> None:
    """The driver's walks under `--dt-control fixed`.

    Every `_run(...)` call in the driver passes a step (its third positional argument or ``dt_s=``)
    except inside the two adaptive spellings, `surface_of` and `surface_and_seed`, the walks of a
    `--dt-control cfl` fit. Can FAIL: a stepless `_run` call outside them; the coverage: at least
    three of the driver's calls are seen.
    """
    import ast

    root = pathlib.Path(__file__).resolve().parents[2]
    tree = ast.parse(
        (root / "examples/run_case.py").read_text()
        + "\n"
        + (root / "src/jaxmali/inversion/run.py").read_text()
        + "\n"
        + (root / "src/jaxmali/runtime/run.py").read_text()
    )
    adaptive = {"surface_of", "surface_and_seed"}
    parent: dict = {}
    for node in ast.walk(tree):
        for ch in ast.iter_child_nodes(node):
            parent[ch] = node

    def enclosing(node: "ast.AST") -> str | None:
        while node in parent:
            node = parent[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node.name
        return None

    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_run"
    ]
    assert len(calls) >= 3, len(calls)  # the coverage: the driver's walks are all seen
    stepless = [
        (c.lineno, enclosing(c))
        for c in calls
        if len(c.args) < 3 and not any(k.arg == "dt_s" for k in c.keywords)
    ]
    assert stepless and {f for _, f in stepless} <= adaptive, stepless


def test_the_DRIVERs_CFL_rule_REFUSES_by_default_and_RECORDS_under_dt_cfl_record() -> None:
    """The driver's CFL rule refuses by default and records under dt_cfl_record.

    The driver's `--dt-cfl`: a held step over its own raw advective bound is REFUSED under
    `abort` (the default, MALI's fixed-dt abort) and recorded under `record` — the held step is the
    run's choice with no means of shortening it. The raise is reachable only off the record branch,
    the default resolves to `abort`, the flag needs `--dt-control fixed`, and the meta says which.
    NC: the refusal map still names the model's string, so `abort` costs the trial.
    """
    import ast
    import re

    from jaxmali.model import CFL_VIOLATION

    src = _fixed_dt_src()
    rules = next(
        n.value
        for n in ast.parse(src).body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "DT_CFL_RULES"
    )
    assert ast.literal_eval(rules) == ("abort", "record")
    for needle in (
        "dt_cfl = xcfg.step.dt_cfl",
        'if (dt_cfl or "abort") not in DT_CFL_RULES:',
        "--dt-cfl is the fixed-dt optimizer's CFL rule; it needs --dt-control fixed",
        '                cfl=dt_cfl or "abort",\n',
        '        cfl: str = "abort",\n',
        "dt control: CFL overs RECORDED, not refused (--dt-cfl record)",
    ):
        assert needle in src, needle
    # `record` steps past MALI's refusal, so it needs the declared negative-layer variant from the
    # case, refused before any walk is built, and only there
    guard = 'if dt_cfl == "record" and cfg.negative_layer_rule != "mali_loop":'
    assert src.count(guard) == 1, guard
    assert src.index(guard) < src.index("_dtc_holder[0] = FixedStep(\n")
    assert "must declare `negative_layer_rule = mali_loop`" in src[src.index(guard) :][:600]
    # ... and only there: under `abort` a fixed-dt restart that re-derives n never runs past MALI's
    # refusal; it is only differentiated before the refusal fires, which is the ordering row's
    # subject, not a departure
    assert src.count("cfg.negative_layer_rule") == 1, "the variant is required off `record`"
    # the raise sits in the walk's in-PROGRAM check, reachable only off `record`, and nowhere else;
    # the post-program reading only records
    chk = src.index(
        'def check_record(self, dts: "ArrayLike", live: "ArrayLike", bound: "ArrayLike")'
        " -> np.float64:"
    )
    cond = src.index('if over.size and self.cfl != "record":', chk)
    rai = src.index('f"{CFL_VIOLATION}: the fixed step', cond)
    end = src.index("def reading(self, bank: dict, kind: str) -> dict:", chk)
    assert chk < cond < rai < end and src.count('f"{CFL_VIOLATION}: the fixed step') == 1
    rec = src.index('if over_bound.size and self.cfl == "record":')
    ret = src.index("return out", rec)
    assert "raise" not in src[rec:ret], src[rec:ret]
    refusals = cast("Match[str]", re.search(r"^STATE_REFUSALS = \((.*)\)$", src, re.M)).group(1)
    assert f'"{CFL_VIOLATION}"' in refusals, refusals


def _driver() -> tuple:
    import importlib.util

    path = pathlib.Path(__file__).resolve().parents[2] / "examples" / "run_case.py"
    spec = importlib.util.spec_from_file_location("fo_transient_run_dt", path)
    mod = importlib.util.module_from_spec(cast("ModuleSpec", spec))
    cast("Loader | Any", cast("ModuleSpec", spec).loader).exec_module(mod)
    return mod, path.read_text() + "\n" + (
        path.parents[1] / "src/jaxmali/inversion/run.py"
    ).read_text() + "\n" + (path.parents[1] / "src/jaxmali/runtime/run.py").read_text()


def test_the_STEP_RULE_retry_REPEATS_a_refused_step_SHORTER_and_LENGTHENS_by_a_TRIAL() -> None:
    """The driver's two step decisions and their wiring.

    1. `dt_retry_n`: a walk refused by its own CFL record repeats at the record's n, at least one
       more step; past the compiled capacity, None (the one terminal case);
    2. `dt_lengthen_n`: at an accepted point at most 2x (half the steps, rounded up), only where the
       record allows the tried step, never below the floor a failed lengthen set;
    3. the wiring: `retry` is the default of `--dt-control fixed`, `ratchet` and `hold` selectable,
       `record` refused with `retry`; a CFL-refused trial raises `optimize.TimeStepRefused` after
       shortening n (not +inf); a base walk refused by its step repeats; a lengthen is a trial kept
       only on the longer walk's own record, the walk in hand (its seed restored) serving otherwise
       and the floor raised; the loop reads the step as its objective's epoch under `retry` only.

    NC: the replaced ratchet path is still the `+inf` refusal below the retry branch.
    """
    from jaxmali.inversion import walks as mod

    src = _fixed_dt_src()
    assert mod.DT_STEP_RULES == ("retry", "ratchet", "hold")
    # 1
    assert mod.dt_retry_n(13, 17, 256) == 17
    assert mod.dt_retry_n(13, 13, 256) == 14 and mod.dt_retry_n(13, 9, 256) == 14
    assert mod.dt_retry_n(13, 300, 256) is None and mod.dt_retry_n(256, 1, 256) is None
    # 2
    assert mod.dt_lengthen_n(12, 6, 1) == 6 and mod.dt_lengthen_n(13, 7, 1) == 7
    assert mod.dt_lengthen_n(12, 2, 1) == 6, "at most 2x per accepted point"
    assert mod.dt_lengthen_n(12, 7, 1) is None, "the record does not allow the tried step"
    assert mod.dt_lengthen_n(12, 2, 9) == 9 and mod.dt_lengthen_n(12, 2, 12) is None
    assert mod.dt_lengthen_n(1, 1, 1) is None
    # 3
    for needle in (
        "dt_step_rule = xcfg.step.dt_step_rule",
        '_dt_rule = "hold" if dt_hold else (dt_step_rule or "retry")',
        'if _dt_rule == "retry" and dt_cfl == "record":',
        'if refused == CFL_VIOLATION and _dtc is not None and _dtc.rule == "retry":',
        'f"{n_old} -> {n_new} steps per interval",',
        'restore=lambda: _dtc.set_n(n_old, "the trial FAILED at the shorter step: restored"),',
        "n_new = dt_retry_n(n_old, n_rec, self.capacity)",
        'w = self._walk_base(z, "start" if keep is None else "base")',
        'elif _dtc is not None and _dtc.rule == "retry":',
        "w = self._lengthen(z, w)",
        "n_try = dt_lengthen_n(\n"
        '            cast("FixedStep", _dtc).n, w["dt"]["n_record"],'
        ' cast("FixedStep", _dtc).floor\n'
        "        )",
        'if w2["dt"]["n_record"] > n_try:',
        'cast("FixedStep", _dtc).floor = max(cast("FixedStep", _dtc).floor, n_try + 1)',
        'self.seed[0] = w["seed_out"]',
        '"seed_out": s,',
        "(lambda: _dtc_holder[0].n)",
        'if (_dtc_holder[0] is not None and _dtc_holder[0].rule == "retry")',
        'floor=int((_resume_state or {}).get("dt_floor", 1)),',
    ):
        assert needle in src, needle
    # NC: the replaced path — a refusal that is not the retry branch's is +inf, as it was
    tri = src.index('if refused == CFL_VIOLATION and _dtc is not None and _dtc.rule == "retry":')
    inf = src.index('return float("inf")', tri)
    assert src.index("if refused is not None:", tri) < inf


def test_the_walks_CFL_record_is_checked_BEFORE_its_backward_and_is_BITWISE_where_it_passes() -> (
    None
):
    """The gate in the MODEL.

    `model.cfl_gate` makes the walk's outputs depend on a host check of its own record — the
    driver's `check_record`, handed to the model as `cfl_record` — so a refusal fires before the
    transpose runs; where the check passes the outputs are the walk's bitwise, value and gradient.
    The backward's marker consumes the cotangent, as the walk's adjoint callbacks do (a marker with
    no input is scheduled anywhere). Negative control: the order the driver had — the program, then
    its record read on the host — has run the backward when the refusal fires, so a NaN in the
    backward fires first.
    """
    from jaxmali.model import cfl_gate

    mod, src = _driver()
    seen = []

    @jax.custom_vjp
    def walk(x: "jax.Array") -> "jax.Array":
        return jnp.sin(x)

    def fwd(x: "jax.Array") -> tuple:
        return jnp.sin(x), x

    def bwd(x: "jax.Array", ct: "jax.Array") -> tuple:
        jax.debug.callback(lambda c: seen.append("backward"), ct)
        return (ct * jnp.cos(x),)

    walk.defvjp(fwd, bwd)

    def ok(*record: object) -> "np.float64":
        return np.float64(0.0)

    def refuse(*record: object) -> Never:
        raise RuntimeError("Advective CFL violation: refused")

    x = jnp.linspace(0.1, 1.0, 7)

    def J(x: "jax.Array", check: "Callable[..., object] | None") -> "jax.Array":
        rec = (x, x > 0.0, x)
        (out,) = cast(
            "tuple[jax.Array]",
            cfl_gate(
                (walk(x),),
                rec,
                rec,
                abort=False,
                record=cast("Callable[..., None] | None", check),
                where="fixed",
            ),
        )
        return jnp.sum(out**2)

    v0, g0 = jax.value_and_grad(lambda x: jnp.sum(walk(x) ** 2))(x)
    v1, g1 = jax.jit(jax.value_and_grad(lambda x: J(x, ok)))(x)
    assert float(v1) == float(v0) and np.array_equal(np.asarray(g1), np.asarray(g0))
    seen.clear()
    with pytest.raises(Exception, match="Advective CFL violation"):
        jax.block_until_ready(jax.jit(jax.value_and_grad(lambda x: J(x, refuse)))(x))
    jax.effects_barrier()
    assert seen == [], f"the backward ran before the refusal: {seen}"
    # Negative control: the replaced order — the program, then the record read after it
    seen.clear()
    jax.block_until_ready(jax.jit(jax.value_and_grad(lambda x: jnp.sum(walk(x) ** 2)))(x))
    jax.effects_barrier()
    with pytest.raises(RuntimeError, match="Advective CFL violation"):
        refuse(np.asarray(x))
    assert seen == ["backward"], f"NC: the replaced order did not run its backward ({seen})"
    # the driver hands the model its CFL rule and its check; it gates nothing itself
    assert '"dt_cfl": _dtc_holder[0].cfl,' in src
    assert '"cfl_record": _dtc_holder[0].check_record,' in src
    assert "gate_on_record" not in src


def test_a_HELD_OPENING_steps_FIRST_closes_by_its_REMAINDER_and_reduces_to_the_HELD_walk() -> None:
    """A held opening step first closes by its remainder and reduces to the held walk.

    The opening step (`--dt-opening mali`): an ``(opening, held)`` pair holds a shorter opening
    step at the walk's first slot and the held step at every other (`model.held_step_s`); the head
    aligns each to the force grid, so the opening interval closes with a remainder step and every
    later interval is the held walk's ``n`` equal steps. The hard limit: an opening at or above the
    held step is the held walk bitwise (trajectory, schedule and CFL record), and a scalar step is
    returned untouched (no operation added to the held program). The policy holds the opening beside
    ``n`` (`FixedStep.opening_s`: the pair, one more slot) and the driver wires it at both entries.
    Can FAIL: without the pair the first step is the held one (asserted below), and a capacity one
    short of the opening interval's slots is refused.
    """
    from jaxmali.model import held_step_s

    interval_s = cast("float", _cfg().adaptive_force_interval) * SECONDS_PER_YEAR
    n = 7
    held = float(math.ceil(interval_s / n))
    opening = float(round(5.0 * SECONDS_PER_YEAR))
    base = _run(jnp.asarray(held))
    t = _run(jnp.asarray([opening, held]))
    live = np.asarray(t.live).astype(bool).reshape(_NI, _CAP)
    dts = np.rint(np.asarray(t.dts).reshape(_NI, _CAP) * SECONDS_PER_YEAR)
    first = dts[0][live[0]]
    want0 = 1 + math.ceil((interval_s - opening) / held - 1e-9)
    assert list(np.asarray(t.steps_per_interval)) == [want0, n] == [8, 7]
    assert first[0] == opening and np.all(first[1:-1] == held), first
    assert 0 < first[-1] < held and first.sum() == interval_s, first
    assert np.all(dts[1][live[1]][:-1] == held), dts[1]
    # the control: the held walk's first step is the held one
    b0 = np.rint(np.asarray(base.dts).reshape(_NI, _CAP) * SECONDS_PER_YEAR)[0][0]
    assert b0 == held != opening
    # The hard limit: an opening at or above the held step is the held walk, bitwise
    same = _run(jnp.asarray([held + 1.0e6, held]))
    for f in ("dts", "live", "cfl_bound", "cfl_edge"):
        assert np.array_equal(np.asarray(getattr(same, f)), np.asarray(getattr(base, f))), f
    assert np.array_equal(np.asarray(same.state.H), np.asarray(base.state.H))
    x = jnp.asarray(held)
    assert held_step_s(x, 0.0, 0.0) is x
    # the opening interval's slots are a capacity premise
    _assert_opening_policy(held, n, opening, want0)


def _assert_opening_policy(
    held: "float",
    n: "int",
    opening: "float",
    want0: "int",
) -> "None":
    """Assert a capacity too small is refused, and the opening's policy in the driver.

    Args:
        held: The held step [s].
        n: The held steps per interval.
        opening: The opening step [s].
        want0: The steps the opening's interval takes.
    """
    from jaxmali.inversion.walks import DT_OPENINGS, FixedStep

    with pytest.raises(ValueError, match="capacity"):
        forward(
            _MESH,
            _cfg(),
            ModelState(
                H=_H0, u_edge=_vel(_MESH, ModelState(H=_H0, u_edge=cast("Any", None)), None)
            ),
            None,
            (),
            n_intervals=_NI,
            steps_per_interval=n,
            t0=0.0,
            dt_fixed=jnp.asarray([opening, held]),
        )
    # the policy: the opening held beside n, one more slot, carried in the record
    assert DT_OPENINGS == ("hold", "mali")
    rec: list[Any] = []
    pol = FixedStep(
        n, opening_s=opening, config=_cfg(), capacity=_CAP, n_intervals=_NI, write=rec.append
    )
    assert np.array_equal(np.asarray(pol.dt_arg()), [opening, held])
    assert (
        pol.slots_needed(n) == want0
        and FixedStep(n, config=_cfg(), capacity=_CAP, n_intervals=_NI).slots_needed(n) == n
    )
    assert (
        np.asarray(FixedStep(n, config=_cfg(), capacity=_CAP, n_intervals=_NI).dt_arg()).shape == ()
    )
    small = FixedStep(n - 1, opening_s=opening, config=_cfg(), capacity=want0 - 1, n_intervals=_NI)
    with pytest.raises(SystemExit, match="capacity"):
        small.set_n(n, "t")
    pol.set_n(n + 1, "t")
    assert rec and rec[-1]["opening_s"] == opening
    # the driver: the inversion holds MALI's adaptive step at the start, the forward builds the pair
    src = _fixed_dt_src()
    # (`walks.walk_opening`: `mali` derives through `initial_n`'s second value)
    assert "opening_s=_open_s," in src and "_open_s = walk_opening(" in src
    assert "lambda: initial_n(" in src and "\n                )[1],\n                say," in src
    assert '[min(_open_s, float(_fwd_dt["dt_fixed"])), float(_fwd_dt["dt_fixed"])]' in src


def test_BOTH_ENTRIES_hold_a_BANKED_opening_as_its_leg_did_and_refuse_any_other_spelling() -> None:
    """A run at a leg's accepted point steps as the point's walk did.

    `--dt-opening mali` re-derives the opening at the run's own start (`initial_n` at z0), so at
    point k >= 1 it is not the leg's schedule; `mali:<seconds>` holds the value the leg banked
    (`<tag>_dt_control.json`'s ``opening_s``). TWO entries hold it: the inversion entry, for an
    ``--iters 0`` walk, where `FixedStep` then carries the leg's own pair; and the plain forward,
    whose pair is the leg's `FixedStep.dt_arg()` in the driver's own expression. This row asserts
    both wirings. Can FAIL: a pair from a re-derived opening differs from the leg's (asserted, on
    both entries); every spelling but ``hold``, ``mali`` and ``mali:<whole seconds>`` is refused;
    either entry re-deriving before it reads the banked value; and the driver checks the spelling
    once, in `_body` before the inversion branches, so no literal refusal of an opening survives
    beside a wiring row that reads its text.
    """
    import inspect

    from jaxmali.inversion.walks import DT_OPENINGS, FixedStep, held_opening_s
    from jaxmali.model import fixed_step_s

    assert DT_OPENINGS == ("hold", "mali")
    assert held_opening_s("hold") is None and held_opening_s("mali") is None
    assert held_opening_s("mali:4811511") == 4811511.0
    # the merge: no entry-dependent refusal is left to select
    assert list(inspect.signature(held_opening_s).parameters) == ["spelling"]
    for bad in (
        "mali:",
        "mali:x",
        "mali:-5",
        "mali:0",
        "mali:4811511.5",
        "mali:inf",
        "hold:5",
        "5",
    ):
        with pytest.raises(SystemExit, match="--dt-opening"):
            held_opening_s(bad)
    n, banked, rederived = 5, 4811511.0, 4816559.0
    leg = FixedStep(n, opening_s=banked, config=_cfg(), capacity=_CAP, n_intervals=_NI)
    # the inversion entry: `FixedStep` from the banked spelling carries the leg's pair
    held = FixedStep(
        n,
        opening_s=held_opening_s(f"mali:{banked:.0f}"),
        config=_cfg(),
        capacity=_CAP,
        n_intervals=_NI,
    )
    assert np.array_equal(np.asarray(held.dt_arg()), np.asarray(leg.dt_arg()))
    # the plain forward: the pair in the driver's own expression, from the banked spelling
    held_s = fixed_step_s(_cfg(), n)
    _open_s = held_opening_s(f"mali:{banked:.0f}")
    pair = jnp.asarray([min(cast("float", _open_s), float(held_s)), float(held_s)])
    assert np.array_equal(np.asarray(pair), np.asarray(leg.dt_arg())), (pair, leg.dt_arg())
    # the control: the opening re-derived at another point is not the leg's schedule, either way
    other = FixedStep(n, opening_s=rederived, config=_cfg(), capacity=_CAP, n_intervals=_NI)
    assert not np.array_equal(np.asarray(other.dt_arg()), np.asarray(leg.dt_arg()))
    other_pair = jnp.asarray([min(rederived, float(held_s)), float(held_s)])
    assert not np.array_equal(np.asarray(other_pair), np.asarray(leg.dt_arg()))
    # the driver: one run-wide gate, before the inversion branches, and no literal refusal
    text: Path | str = (
        pathlib.Path(__file__).resolve().parents[2].joinpath("examples", "run_case.py")
    )
    text = (
        cast("Path", text).read_text()
        + "\n"
        + pathlib.Path(__file__)
        .resolve()
        .parents[2]
        .joinpath("src/jaxmali/inversion/run.py")
        .read_text()
        + "\n"
        + pathlib.Path(__file__)
        .resolve()
        .parents[2]
        .joinpath("src/jaxmali/runtime/run.py")
        .read_text()
    )
    gate = "_open_banked = held_opening_s(xcfg.step.dt_opening)\n"
    assert text.count(gate) == 1
    assert text.index(gate) < text.index("    if invert:\n        return run_inversion(")
    for literal in (
        'not in ("hold", "mali")',
        "not in DT_OPENINGS",
        "held_opening_s(xcfg.step.dt_opening, invert",
    ):
        assert literal not in text, literal
    # the inversion entry checks the spelling on entry and resolves the opening through
    # `walks.walk_opening` (so the run script gains no code), which holds the banked value without
    # the startup solve and derives only for `mali`
    from jaxmali.inversion.walks import walk_opening

    assert text.count("    held_opening_s(dt_opening)\n") == 1
    assert text.count("_open_s = walk_opening(\n                dt_opening,") == 1
    calls, lines = [], []

    def derive() -> float:
        calls.append(1)
        return rederived

    def say(msg: dict, flush: bool = False) -> None:
        lines.append(msg)

    assert walk_opening("hold", derive, say) is None and not calls and not lines
    assert walk_opening(f"mali:{banked:.0f}", derive, say) == banked and not calls
    assert lines == [
        "  dt-control: the OPENING held at the source leg's banked value, "
        f"{banked / 86400:.3f} d (--dt-opening mali:{banked:.0f})"
    ]
    assert walk_opening("mali", derive, say) == rederived and calls == [1]
    assert lines[-1] == (
        "  dt-control: the OPENING held at MALI's adaptive step at the start, "
        f"{rederived / 86400:.3f} d (--dt-opening mali)"
    )
    with pytest.raises(SystemExit, match="--dt-opening"):
        walk_opening("mali:x", derive, say)
    # the plain forward holds the banked value before it would re-derive
    i_fwd = text.index(
        "if _open_banked is not None:\n                        # the opening a source leg banked"
    )
    assert "_open_s = _open_banked" in text[i_fwd : i_fwd + 300]
    assert i_fwd < text.index("_st0 = jax.jit(", i_fwd)
    assert '[min(_open_s, float(_fwd_dt["dt_fixed"])), float(_fwd_dt["dt_fixed"])]' in text


def test_a_forward_STACKING_NOTHING_hands_its_monitor_the_same_fields_and_same_state() -> None:
    """A forward that stacks nothing hands its monitor the same fields and state.

    ``stack=False`` keeps each interval's per-slot observables and its record out of the scan's
    outputs (a centuries-long forward allocates no whole-run buffer of fields); they reach the
    monitor only. On the adaptive fixture, against the default: the final state, the schedule and
    every field the monitor receives are bitwise, the trajectory's ``observed`` and
    ``interval_observed`` are ``None``, and the variant refuses a run with no monitor, a prescribed
    schedule and the record-0 diagnostic. Can FAIL: a field dropped before the monitor, a state the
    variant steps differently, a stack kept.
    """
    from jaxmali.solver.base import velocity_process

    procs = (
        velocity_process(_vel),
        continuity_process(smb_fn=lambda t: jnp.full(_MESH.n_cells, 0.07)),
    )
    st0 = ModelState(H=_H0, u_edge=_vel(_MESH, ModelState(H=_H0, u_edge=cast("Any", None)), None))

    def run(stack: bool, monitor: bool = True, **kw: object) -> "tuple[Trajectory, list]":
        seen = []

        def mon(
            t_ends: "np.ndarray",
            dts: "np.ndarray",
            live: "np.ndarray",
            observed: object,
            rec: object,
            cfl_b: "np.ndarray | None" = None,
            cfl_e: "np.ndarray | None" = None,
        ) -> None:
            seen.append([np.asarray(a).copy() for a in (t_ends, dts, live, observed, rec)])

        tr = forward(
            _MESH,
            _cfg(),
            st0,
            None,
            procs,
            **(cast("dict[str, Any]", {"n_intervals": _NI} if "dts" not in kw else {})),
            **(cast("dict[str, Any]", {"steps_per_interval": _CAP} if "dts" not in kw else {})),
            t0=0.0,
            observe=lambda m, s: s.H,
            observe_interval=lambda m, s: s.H * 2.0,
            monitor=mon if monitor else None,
            stack=stack,
            **cast("dict[str, Any]", kw),
        )
        jax.effects_barrier()
        return tr, seen

    ref, seen_ref = run(True)
    got, seen_got = run(False)
    assert ref.observed is not None and ref.interval_observed is not None
    assert got.observed is None and got.interval_observed is None
    assert np.asarray(ref.observed).shape == (_NI * _CAP, _MESH.n_cells)
    for a, b in ((ref.state.H, got.state.H), (ref.dts, got.dts), (ref.t_ends, got.t_ends)):
        assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
    assert np.asarray(ref.live).tobytes() == np.asarray(got.live).tobytes()
    assert len(seen_ref) == len(seen_got) == _NI
    for x, y in zip(seen_ref, seen_got):
        assert all(p.tobytes() == q.tobytes() for p, q in zip(x, y))
    # Coverage: the fixture steps more than once an interval, and the fields move
    assert int(np.asarray(ref.live).sum()) > _NI
    assert not np.array_equal(seen_ref[0][3][0], seen_ref[-1][3][-1])
    with pytest.raises(ValueError, match="none is given"):
        run(False, monitor=False)
    with pytest.raises(ValueError, match="adaptive scan's"):
        forward(
            _MESH, _cfg(), st0, None, procs, n_intervals=0, steps_per_interval=_CAP, stack=False
        )
    src = (
        (pathlib.Path(__file__).resolve().parents[2] / "examples/run_case.py").read_text()
        + "\n"
        + (pathlib.Path(__file__).resolve().parents[2] / "src/jaxmali/inversion/run.py").read_text()
        + "\n"
        + (pathlib.Path(__file__).resolve().parents[2] / "src/jaxmali/runtime/run.py").read_text()
    )
    assert src.count("observe_step=_mo.observe_step,") == 1  # the forward's one run call
    at = src.index("observe_step=_mo.observe_step,")
    assert "stack=False," in src[at : src.index("**_fwd_dt,", at)]


def test_the_production_forward_closes_an_interval_PAST_its_capacity_bitwise_a_wider_one() -> None:
    """``stack=False`` (the production forward) has no step capacity.

    Its interval is a while loop over chunks of the stacked scan's slots, run until the interval
    closes. On the adaptive fixture at a capacity BELOW an interval's steps, which the stacked
    forward refuses (asserted: the capacity binds here), the production forward closes every
    interval. Its final state, its live schedule and every live field its monitor receives are
    bitwise the stacked forward's at ``_CAP``, which never binds, with one monitor call an interval
    and an interval that took more than one chunk. MALI's min-step hard error still ends it: a
    minimum above the fixture's steps is refused, not looped on. Can FAIL: a chunk that re-runs or
    drops a step, a monitor call per chunk, an interval left short, a loop that does not end. A
    schedule wider than the capacity returns no padding mask, so the driver's host check (which
    reshapes by its ``step_capacity`` and runs only on a mask) is skipped and the model's
    post-flight decides.
    """
    import dataclasses

    from jaxmali.solver.base import velocity_process

    procs = (
        velocity_process(_vel),
        continuity_process(smb_fn=lambda t: jnp.full(_MESH.n_cells, 0.07)),
    )
    st0 = ModelState(H=_H0, u_edge=_vel(_MESH, ModelState(H=_H0, u_edge=cast("Any", None)), None))

    def run(stack: bool, cap: int, cfg: "Config | None" = None) -> "tuple[Trajectory, list]":
        seen = []

        def mon(
            t_ends: "np.ndarray",
            dts: "np.ndarray",
            live: "np.ndarray",
            observed: object,
            rec: object,
            cfl_b: "np.ndarray | None" = None,
            cfl_e: "np.ndarray | None" = None,
        ) -> None:
            seen.append([np.asarray(a).copy() for a in (t_ends, dts, live, observed, rec)])

        tr = forward(
            _MESH,
            cfg or _cfg(),
            st0,
            None,
            procs,
            n_intervals=_NI,
            steps_per_interval=cap,
            t0=0.0,
            observe=lambda m, s: s.H,
            observe_interval=lambda m, s: s.H * 2.0,
            monitor=mon,
            stack=stack,
        )
        jax.effects_barrier()
        return tr, seen

    ref, seen_ref = run(True, _CAP)
    need = int(np.asarray(ref.steps_per_interval).max())
    assert need >= 2, need  # coverage: an interval steps more than once
    small = need - 1
    with pytest.raises(ValueError, match="capacity|did not close"):
        run(True, small)  # the stacked forward: the capacity binds on this fixture
    got, seen_got = run(False, small)
    assert np.asarray(got.state.H).tobytes() == np.asarray(ref.state.H).tobytes()
    assert list(np.asarray(got.steps_per_interval)) == list(np.asarray(ref.steps_per_interval))
    # the schedule is wider than the capacity (an interval took more than one chunk), so the
    # trajectory returns no padding mask: live slots are those with a step
    assert got.live is None
    lr = np.asarray(ref.live).astype(bool)
    lg = np.asarray(got.dts) > 0.0
    for a, b in ((ref.dts, got.dts), (ref.t_ends, got.t_ends), (ref.cfl_bound, got.cfl_bound)):
        assert np.asarray(a)[lr].tobytes() == np.asarray(b)[lg].tobytes()
    width = lg.size // _NI
    assert width > small and width % small == 0, (width, small)
    assert len(seen_ref) == len(seen_got) == _NI
    for x, y in zip(seen_ref, seen_got):
        mx, my = x[2].astype(bool), y[2].astype(bool)
        for i in (0, 1, 3):
            assert x[i][mx].tobytes() == y[i][my].tobytes(), i
        assert x[4].tobytes() == y[4].tobytes()
    # the driver's host closure check reshapes by its step_capacity and runs only on a mask
    _assert_live_read()
    # MALI's min-step hard error ends the loop: a minimum above every proposal halts each interval
    # after its first chunk (without the halt an interval runs its chunks to its close, here two),
    # and the post-flight raises MALI's error
    halted = []

    def mon_halt(
        t_ends: "np.ndarray",
        dts: "np.ndarray",
        live: "np.ndarray",
        observed: object,
        rec: object,
        cfl_b: "np.ndarray | None" = None,
        cfl_e: "np.ndarray | None" = None,
    ) -> None:
        halted.append(np.asarray(live).size)

    interval_s = cast("float", _cfg().adaptive_force_interval) * SECONDS_PER_YEAR
    with pytest.raises(ValueError, match="config_min_adaptive_timestep"):
        forward(
            _MESH,
            dataclasses.replace(_cfg(), adaptive_min_dt=interval_s),
            st0,
            None,
            procs,
            n_intervals=_NI,
            steps_per_interval=small,
            t0=0.0,
            observe=lambda m, s: s.H,
            monitor=mon_halt,
            stack=False,
        )
    jax.effects_barrier()
    assert halted == [small] * _NI, halted


def _assert_live_read() -> "None":
    """Assert the driver reads the trajectory's live steps."""
    src = (
        (pathlib.Path(__file__).resolve().parents[2] / "examples/run_case.py").read_text()
        + "\n"
        + (pathlib.Path(__file__).resolve().parents[2] / "src/jaxmali/inversion/run.py").read_text()
        + "\n"
        + (pathlib.Path(__file__).resolve().parents[2] / "src/jaxmali/runtime/run.py").read_text()
    )
    at = src.index("_cap = step_capacity")
    assert 'if getattr(traj, "live", None) is not None:' in src[at - 600 : at]
