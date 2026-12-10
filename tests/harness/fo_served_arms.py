"""The served-vs-replicated probe's arms: each step of its scripted FO sequence.

The solves, the margin move, the adjoints at the hit, threaded and missed, the tangents and
HVPs at the hit, at the moved state and on the inversion's support, the thermal arms, the
heating after a serve, the failed solve's retry and the context's close. Each takes the
probe's arm runner, which times and counts it, and the backend it drives; `fo_served_probe`
runs them in order.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.solver.fo.assembly import FOStatic
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext


def solve_and_take_the_first_derivatives(
    _run: Callable[[str, Callable[[], object]], object],
    be: "FOBackend",
    h0: np.ndarray,
    st: "FOStatic",
) -> types.SimpleNamespace:
    """Steps 1 to 7: the solves, the adjoints (hit, threaded, missed) and the hit's tangent and HVP.

    Args:
        _run: The arm runner, which times and counts each arm.
        be: The FO backend the sequence drives.
        h0: The file state's thickness.
        st: The backend's static fields.

    Returns:
        The threaded ledger's columns, the unrebound heating's flag, the hit's tangent and HVP, the
        margin move's state and adjoints, the direction, the missed adjoint, the two states, the
        unrebound heating, the margin, the warm start, the threaded ledger, and the first two
        velocities, by name.
    """
    _unrebound, h2, h3, hx2, margin, seed2, u1, u2 = _solve_cold_and_warm_and_move_the_margin(
        _run, be, h0, st
    )
    at_margin = _solve_across_the_margin_and_take_the_adjoints(_run, be, h0, h3, st)
    # 6c. The production regime: A1 at a threaded u*. Under a scan the backward's theta moves every
    #     step, so every transient backward step, and every inversion iterate, is a first adjoint at
    #     a state whose own u* the carry threads in as `guess`: a memo miss with no solve (the
    #     structure rebuilt, the state adopted in the fused fill, the premise confirmed, one
    #     transpose, one sweep). `adjoint_hit` above is a first adjoint at the solve's own installed
    #     state and carries the executables' compiles; this is the regime the cost model has to
    #     price. Alternating states so each call misses; the last is at h3 so `adjoint_miss` below
    #     stays a miss.
    _THR_COLS, thr_adopted, thr_seg = _start_the_threaded_ledger()
    for _tag, _hh, _sd in (
        ("adjoint_threaded_h2", h2, seed2),
        ("adjoint_threaded_h3", h3, at_margin.seed3),
        ("adjoint_threaded_h2b", h2, seed2),
        ("adjoint_threaded_h3b", h3, at_margin.seed3),
    ):
        _run(
            _tag,
            cast(
                "Callable[[], object]",
                lambda hh=_hh, sd=_sd: be.adjoint(
                    at_margin.cot,
                    wrt=("thickness", "muFriction"),
                    fields={"thickness": hh},
                    guess=sd,
                ),
            ),
        )
        _record_the_threaded_arm(_THR_COLS, _tag, be, thr_adopted, thr_seg)
    # 6. adjoint at the previous state (memo miss -> rebind + re-converge)
    g2 = _run(
        "adjoint_miss",
        lambda: be.adjoint(at_margin.cot, wrt=("thickness",), fields={"thickness": h2}),
    )
    # 7. tangent at that state (memo hit)
    dh = at_margin.rng.standard_normal(h0.shape) * 0.1
    at_hit = _tangent_and_hvp_at_the_hit(_run, be, at_margin.cot, dh, h2)
    return types.SimpleNamespace(
        thr_columns=_THR_COLS,
        unrebound=_unrebound,
        at_hit=at_hit,
        at_margin=at_margin,
        dh=dh,
        g2=g2,
        h2=h2,
        h3=h3,
        hx2=hx2,
        margin=margin,
        seed2=seed2,
        thr_adopted=thr_adopted,
        thr_seg=thr_seg,
        u1=u1,
        u2=u2,
    )


def moved_state_and_inversion_support(
    _run: Callable[[str, Callable[[], object]], object],
    at_margin: types.SimpleNamespace,
    be: "FOBackend",
    dh: np.ndarray,
    h3: np.ndarray,
) -> types.SimpleNamespace:
    """Steps 7d and 7e: the tangent and HVP at the moved state, and on the inversion's support.

    Args:
        _run: The arm runner, which times and counts each arm.
        at_margin: The margin move's state and adjoints.
        be: The FO backend the sequence drives.
        dh: The direction.
        h3: The moved state.

    Returns:
        The moved state's HVP, its warm repeat and its tangent, and the support's arms, by name.
    """
    be.adjoint(at_margin.cot, wrt=("thickness",), fields={"thickness": h3}, guess=at_margin.seed3)
    hv3, hv3n, t3 = _tangent_and_hvp_at_the_moved_state(_run, be, at_margin.cot, dh, h3)
    # 7e. The inversion's own support (a gate's registered parameter set is part of its coverage).
    #     Every tangent and HVP step above moves thickness, the parameter that drives the geometry
    #     chain, and the inversion runs wrt = (muFriction, stiffnessFactor), on which the
    #     coordinates are dead and the retained HVP spelling's saving lives (-13 % on five
    #     parameters, -39 % on these two). A thickness-only probe measures the one path the
    #     inversion never takes, on the one parameter that conceals the effect. Both sets are
    #     banked; the thickness set keeps the reading comparable to earlier arms. At h3 (the current
    #     point): the first tangent and HVP on this support, the HVP's warm repeat; then at h2, a
    #     state the ms kernels have not run at, the moved-state reading.
    support = _tangent_and_hvp_on_the_inversion_support(_run, be, at_margin.cot, h3, at_margin.rng)
    return types.SimpleNamespace(
        hv3=hv3,
        hv3n=hv3n,
        support=support,
        t3=t3,
    )


def thermal_arms(
    _run: Callable[[str, Callable[[], object]], object],
    at_margin: types.SimpleNamespace,
    be: "FOBackend",
    dh: np.ndarray,
    h2: np.ndarray,
) -> types.SimpleNamespace:
    """Step 7f: the thermal node's tangent and HVP at the hit, zeros unless its flag is set.

    The flag is ``JAXMALI_PROBE_THERMAL=1``.

    Args:
        _run: The arm runner, which times and counts each arm.
        at_margin: The margin move's state and adjoints.
        be: The FO backend the sequence drives.
        dh: The direction.
        h2: The hit's state.

    Returns:
        The thermal HVP, the thermal tangent's four channels, and the HVP's and the tangent's
        segments, by name.
    """
    if os.environ.get("JAXMALI_PROBE_THERMAL", "0") == "1":
        t_th, t_th_flux, t_th_heat, t_th_lay, thermal_tan_seg = _thermal_tangent_at_the_hit(
            _run, be, dh, h2
        )
        hv_th = _run(
            "hvp_thermal_hit",
            lambda: cast(
                "dict[str, np.ndarray]",
                be.hvp(
                    at_margin.cot,
                    {"thickness": dh},
                    wrt=("thickness",),
                    fields={"thickness": h2},
                    thermal_cotangents=at_margin.tcots,
                ),
            )["thickness"],
        )
        thermal_hvp_seg = dict(getattr(be, "last_hvp_segments", {}) or {})
        _run(
            "hvp_thermal_hit_warm",
            lambda: cast(
                "dict[str, np.ndarray]",
                be.hvp(
                    at_margin.cot,
                    {"thickness": dh},
                    wrt=("thickness",),
                    fields={"thickness": h2},
                    thermal_cotangents=at_margin.tcots,
                ),
            )["thickness"],
        )
        thermal_hvp_seg_warm = dict(getattr(be, "last_hvp_segments", {}) or {})
    else:
        thermal_tan_seg = thermal_hvp_seg = thermal_hvp_seg_warm = {}
        t_th = t_th_lay = t_th_heat = t_th_flux = hv_th = np.zeros(1)
    return types.SimpleNamespace(
        hv_th=hv_th,
        t_th=t_th,
        t_th_flux=t_th_flux,
        t_th_heat=t_th_heat,
        t_th_lay=t_th_lay,
        thermal_hvp_seg=thermal_hvp_seg,
        thermal_hvp_seg_warm=thermal_hvp_seg_warm,
        thermal_tan_seg=thermal_tan_seg,
    )


def _solve_cold_and_warm_and_move_the_margin(
    _run: Callable[[str, Callable[[], object]], object],
    be: "FOBackend",
    h0: np.ndarray,
    st: "FOStatic",
) -> tuple:
    """Solve cold, then warm at a moved state (steps 1, 2 and 2b), and move a margin cell.

    Args:
        _run: Runs and times one arm by name, recording its counts and segments.
        be: The FO backend the sequence drives.
        h0: The file state's thickness.
        st: The backend's static.

    Returns:
        ``(_unrebound, h2, h3, hx2, margin, seed2, u1, u2)``.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_MARGIN, mali_masks

    u1 = _run("solve1_cold", lambda: be.solve({}, seed=None))
    # 2. warm at a moved state with the same mask (every h > 0 scaled)
    h2 = h0.copy()
    h2[h2 > 0.0] *= 1.001
    u2 = _run("solve2_warm", lambda: be.solve({"thickness": h2}, seed=be.last_seed))
    seed2 = be.last_seed  # u*(h2) on the seed channel — what a scan backward threads
    # 2b. Off by default (`JAXMALI_PROBE_UNREBOUND_HEATING=1`; a default run's sequence is
    #    untouched): the heating export at h2, whose structure keys match the cold solve's, so the
    #    head did not rebind and the context still holds the cold solve's grid object: the driving
    #    rank's verdict fails and the export takes its payload branch (`fo_heating_payload`), a
    #    walk's second state's.
    _unrebound = os.environ.get("JAXMALI_PROBE_UNREBOUND_HEATING", "0") == "1"
    if _unrebound:
        hx2 = _run("heating_unrebound", lambda: be.heating({"thickness": h2}))
    else:
        hx2 = {"heat_dissipation": np.zeros(1), "basal_friction_flux": np.zeros(1)}
    # 3. warm across a margin move: zero one dynamic-margin cell so the lateral set
    #    and the constraint set move while the fixed capacity keeps the structure
    cm, _vm, _em = mali_masks(
        cast("MaskAdjacency", st.adj),
        h2,
        np.asarray(st.bed_file),
        sea_level=st.sea_level,
        dynamic_thickness=st.dynamic_thickness,
        rho_ice=st.params["rho_ice"],
        rho_ocean=st.params["rho_ocean"],
    )
    margin = np.flatnonzero((np.asarray(cm).astype(np.int64) & MASK_DYNAMIC_MARGIN) != 0)
    h3 = h2.copy()
    if margin.size:
        h3[margin[margin.size // 2]] = 0.0
    return _unrebound, h2, h3, hx2, margin, seed2, u1, u2


def _solve_across_the_margin_and_take_the_adjoints(
    _run: Callable[[str, Callable[[], object]], object],
    be: "FOBackend",
    h0: np.ndarray,
    h3: np.ndarray,
    st: "FOStatic",
) -> types.SimpleNamespace:
    """Solve across the margin move, then take its heating and adjoints (steps 3 to 6b).

    Args:
        _run: Runs and times one arm by name, recording its counts and segments.
        be: The FO backend the sequence drives.
        h0: The file state's thickness.
        h3: The thickness across the margin move (step 3).
        st: The backend's static.

    Returns:
        ``cot``, ``g3``, ``g3t``, ``hx``, ``primal_walls``, ``rng``, ``seed3``, ``tcots``,
        ``thermal_seg``, ``thermal_split``, ``u3``, by name.
    """
    u3 = _run("solve3_margin", lambda: be.solve({"thickness": h3}, seed=be.last_seed))
    seed3 = be.last_seed
    # 4. heating at the last state
    hx = _run("heating", lambda: be.heating({"thickness": h3}))
    # 5. adjoint at the same state (memo hit)
    rng = np.random.default_rng(20260907)
    cot = rng.standard_normal(int(be.n_file_edges))
    g3 = _run(
        "adjoint_hit",
        lambda: be.adjoint(cot, wrt=("thickness", "muFriction"), fields={"thickness": h3}),
    )
    # A2, the warm repeat: the cost a transient backward pays. `adjoint_hit` above is the
    # process's first adjoint, so it carries the one-time XLA compilation of the sweep and the
    # output closure; the np=1 ratchet separates these two regimes (A1 4.8793 s against A2
    # 0.7606 s, 6.415x). Same state, same controls, no rebuild: a memo hit twice over.
    _run(
        "adjoint_hit_warm",
        lambda: be.adjoint(cot, wrt=("thickness", "muFriction"), fields={"thickness": h3}),
    )
    # Per control, warm — ours contracts the cotangent against lambda before reaching
    # the parameters, so one sweep serves every name and the slope is the claim.
    _run("adjoint_hit_1ctl", lambda: be.adjoint(cot, wrt=("thickness",), fields={"thickness": h3}))
    _run(
        "adjoint_hit_4ctl",
        lambda: be.adjoint(
            cot,
            wrt=("thickness", "muFriction", "bedTopography", "stiffnessFactor"),
            fields={"thickness": h3},
        ),
    )
    # 5b. The thermal outputs' cotangents: on a thermal deck the production process differentiates
    #     `u_layer`, `heat_dissipation` and `basal_friction_flux` beside `u_edge`; their pullback
    #     rides the same transpose solve, and the element dissipation's transpose is a served
    #     command (`dissipation_u_vjp` for its u-part; its θ-part rides the `sweep` command) whose
    #     Add-reduced result must be bitwise across shapes. Same state, same memo hit, a fixed
    #     random cotangent set.
    n_lay = int(np.asarray(st.ltf).size)
    tcots = (
        rng.standard_normal((n_lay, int(be.n_file_edges))),
        rng.standard_normal((h0.size, n_lay)),
        rng.standard_normal(h0.size),
    )
    g3t = _run(
        "adjoint_thermal_hit",
        lambda: be.adjoint(
            cot, wrt=("thickness", "muFriction"), fields={"thickness": h3}, thermal_cotangents=tcots
        ),
    )
    thermal_seg = dict(getattr(be, "last_adjoint_segments", {}) or {})
    thermal_split = dict(getattr(getattr(be, "ctx", None), "thermal_timings", {}) or {})
    # ---- the sweep's two-point scaling probe -----------------------------------
    # diagnostic only, off by default, and its gradient is deliberately wrong.
    #
    # The partitioned sweep divides 6.9x rather than 16x, and the split says the residual is the
    # kernel (96.5 %) rather than the transport (0.3 %) or the add reduction (3.2 %). The remaining
    # candidate is the half of the closure that is not partitioned: `fo_state_fields` maps theta to
    # full-mesh nodal fields on every rank, which is what keeps the per-adjoint payload at ~12 MB
    # instead of ~105. Arithmetic can only infer its share; two points measure it. Running the same
    # sweep on half this rank's owned elements gives `G + H/2` against the real arm's `G + H`, so G
    # and H fall straight out, and G is exactly the quantity a decision to partition the state map
    # needs.
    #
    # The halved set is not a partition of unity, so the gradient it returns is meaningless and is
    # discarded. That is why it is an env-gated diagnostic and not a regime: nothing may read the
    # halved arms' values.
    #
    # And it is read warm, because a cold halved arm measures a compile it forces: one read
    # **12.042 s** of kernel for half the elements against **7.069 s** for all of them. Clearing
    # `sweep_fn` forces a re-trace at a new element count and the XLA compile lands inside the
    # kernel tick. A repeat at the same shape is a memo hit, so `adjoint_half_warm` is the `G + H/2`
    # term this exists for and `cold - warm` is the compile.
    if os.environ.get("JAXMALI_SWEEP_SCALING"):
        _ctx = cast("FOSolveContext", be.ctx)
        _saved = (np.asarray(_ctx.owned_local).copy(), np.asarray(_ctx.owned_elems).copy())
        try:
            _half = _saved[0][: _saved[0].size // 2]
            _ctx.owned_local, _ctx.owned_elems = _half, _saved[1][: _saved[1].size // 2]
            _ctx.sweep_fn = _ctx.sweep_key = None
            for _tag in ("adjoint_half_cold", "adjoint_half_warm"):
                _run(
                    _tag,
                    lambda: be.adjoint(
                        cot, wrt=("thickness", "muFriction"), fields={"thickness": h3}
                    ),
                )
        finally:
            _ctx.owned_local, _ctx.owned_elems = _saved
            _ctx.sweep_fn = _ctx.sweep_key = None
    # 6b. The cost model's denominator: the theta-residual primal on each rank's owned elements at
    #     the h3 linearization point, warm, 0 solves: what `sweep / primal` is judged against. Taken
    #     before the memo miss below moves the linearization.
    primal_walls = _run("sweep_primal", lambda: be.sweep_primal_walls({"thickness": h3}))
    return types.SimpleNamespace(
        cot=cot,
        g3=g3,
        g3t=g3t,
        hx=hx,
        primal_walls=primal_walls,
        rng=rng,
        seed3=seed3,
        tcots=tcots,
        thermal_seg=thermal_seg,
        thermal_split=thermal_split,
        u3=u3,
    )


def _start_the_threaded_ledger() -> tuple:
    """Start the threaded regime's ledger: its columns, and its segments and premises by arm.

    Returns:
        ``(_THR_COLS, thr_adopted, thr_seg)``.
    """
    thr_seg: dict = {}
    thr_adopted: dict = {}
    _THR_COLS = (
        "grid_at_state",
        "rebind",
        "adopt_install",
        "adopt_project",
        "adopt_start_iterate",
        "adopt_jacobian",
        "adopt_residual",
        "adopt_gather",
        "adopt_norm",
    )
    return _THR_COLS, thr_adopted, thr_seg


def _record_the_threaded_arm(
    _THR_COLS: tuple[str, ...],
    _tag: str,
    be: "FOBackend",
    thr_adopted: dict[str, bool],
    thr_seg: dict[str, list[float]],
) -> None:
    """Record a threaded arm's head phases and adopt buckets, and whether it adopted its state.

    Args:
        _THR_COLS: The ledger's columns: the head's phases and the context's adopt buckets.
        _tag: The arm's name.
        be: The FO backend the sequence drives.
        thr_adopted: Whether each threaded arm adopted its state, by arm.
        thr_seg: Each threaded arm's segments, by arm.
    """
    _ph = dict(be.phase_s)
    _tk = dict(cast("FOSolveContext", be.ctx).timings)
    thr_seg[_tag] = [
        float(_ph.get(c, 0.0))
        if c in ("grid_at_state", "rebind")
        else float(_tk.get(c, (0.0, 0))[0])
        for c in _THR_COLS
    ]
    thr_adopted[_tag] = bool(getattr(be, "last_adopted", False))


def _tangent_and_hvp_at_the_hit(
    _run: Callable[[str, Callable[[], object]], object],
    be: "FOBackend",
    cot: np.ndarray,
    dh: np.ndarray,
    h2: np.ndarray,
) -> types.SimpleNamespace:
    """Take the tangent and the HVP at the memo hit, first and warm (steps 7, 7b and 7c).

    Args:
        _run: Runs and times one arm by name, recording its counts and segments.
        be: The FO backend the sequence drives.
        cot: The fixed random cotangent of the velocity.
        dh: The thickness direction.
        h2: The moved state's thickness (step 2).

    Returns:
        ``hv2``, ``hv2w``, ``t2``, ``t2w``, by name.
    """
    t2 = _run("tangent_hit", lambda: be.tangent({"thickness": dh}, fields={"thickness": h2}))
    # 7b. The HVP at the same hit, priced at np>1: three served linear solves and the three
    #     partitioned residual stages.
    hv2 = _run(
        "hvp_hit",
        lambda: cast(
            "dict[str, np.ndarray]",
            be.hvp(cot, {"thickness": dh}, wrt=("thickness",), fields={"thickness": h2}),
        )["thickness"],
    )
    # 7c. The warm repeats: `tangent_hit` and `hvp_hit` are each kernel's first call at this
    #     structure and carry its XLA compile (measured at np=2 on humboldt: 6.7 s of a 7.2 s
    #     tangent, 20 s of a 20.7 s HVP), the same A1/A2 split the adjoint has. These are the
    #     recurring costs, and they are compared bitwise against the first calls.
    t2w = _run("tangent_hit_warm", lambda: be.tangent({"thickness": dh}, fields={"thickness": h2}))
    hv2w = _run(
        "hvp_hit_warm",
        lambda: cast(
            "dict[str, np.ndarray]",
            be.hvp(cot, {"thickness": dh}, wrt=("thickness",), fields={"thickness": h2}),
        )["thickness"],
    )
    return types.SimpleNamespace(hv2=hv2, hv2w=hv2w, t2=t2, t2w=t2w)


def _tangent_and_hvp_at_the_moved_state(
    _run: Callable[[str, Callable[[], object]], object],
    be: "FOBackend",
    cot: np.ndarray,
    dh: np.ndarray,
    h3: np.ndarray,
) -> tuple:
    """Take the tangent and the HVP at the moved state, and the HVP's next call there (step 7d).

    Args:
        _run: Runs and times one arm by name, recording its counts and segments.
        be: The FO backend the sequence drives.
        cot: The fixed random cotangent of the velocity.
        dh: The thickness direction.
        h3: The thickness across the margin move (step 3).

    Returns:
        ``(hv3, hv3n, t3)``.
    """
    t3 = _run("tangent_moved", lambda: be.tangent({"thickness": dh}, fields={"thickness": h3}))
    hv3 = _run(
        "hvp_moved",
        lambda: cast(
            "dict[str, np.ndarray]",
            be.hvp(cot, {"thickness": dh}, wrt=("thickness",), fields={"thickness": h3}),
        )["thickness"],
    )
    hv3n = _run(
        "hvp_moved_next",
        lambda: cast(
            "dict[str, np.ndarray]",
            be.hvp(cot, {"thickness": dh}, wrt=("thickness",), fields={"thickness": h3}),
        )["thickness"],
    )
    return hv3, hv3n, t3


def _tangent_and_hvp_on_the_inversion_support(
    _run: Callable[[str, Callable[[], object]], object],
    be: "FOBackend",
    cot: np.ndarray,
    h3: np.ndarray,
    rng: np.random.Generator,
) -> types.SimpleNamespace:
    """Take the tangent and the HVP on the inversion's support, and the HVP's repeat (step 7e).

    Args:
        _run: Runs and times one arm by name, recording its counts and segments.
        be: The FO backend the sequence drives.
        cot: The fixed random cotangent of the velocity.
        h3: The thickness across the margin move (step 3).
        rng: The sequence's random generator.

    Returns:
        ``hv_ms``, ``hv_ms_w``, ``t_ms``, ``v_ms``, ``wrt_ms``, by name.
    """
    st = be.static
    mu0 = np.asarray(st.mu_file, dtype=np.float64)
    sf0 = np.asarray(st.stiff_file, dtype=np.float64)
    v_ms = {
        "muFriction": rng.standard_normal(mu0.shape) * 1e-3 * (1.0 + np.abs(mu0)),
        "stiffnessFactor": rng.standard_normal(sf0.shape) * 1e-3 * (1.0 + np.abs(sf0)),
    }
    wrt_ms = ("muFriction", "stiffnessFactor")
    t_ms = _run("tangent_hit_ms", lambda: be.tangent(v_ms, fields={"thickness": h3}))
    hv_ms = _run(
        "hvp_hit_ms",
        lambda: cast(
            "dict[str, np.ndarray]", be.hvp(cot, v_ms, wrt=wrt_ms, fields={"thickness": h3})
        )["muFriction"],
    )
    hv_ms_w = _run(
        "hvp_hit_warm_ms",
        lambda: cast(
            "dict[str, np.ndarray]", be.hvp(cot, v_ms, wrt=wrt_ms, fields={"thickness": h3})
        )["muFriction"],
    )
    return types.SimpleNamespace(hv_ms=hv_ms, hv_ms_w=hv_ms_w, t_ms=t_ms, v_ms=v_ms, wrt_ms=wrt_ms)


def _thermal_tangent_at_the_hit(
    _run: Callable[[str, Callable[[], object]], object],
    be: "FOBackend",
    dh: np.ndarray,
    h2: np.ndarray,
) -> tuple:
    """Take the thermal tangent at the memo hit, first and warm, with its channels (step 7f).

    Args:
        _run: Runs and times one arm by name, recording its counts and segments.
        be: The FO backend the sequence drives.
        dh: The thickness direction.
        h2: The moved state's thickness (step 2).

    Returns:
        ``(t_th, t_th_flux, t_th_heat, t_th_lay, thermal_tan_seg)``.
    """
    t_th = _run(
        "tangent_thermal_hit",
        lambda: be.tangent({"thickness": dh}, fields={"thickness": h2}, thermal=True),
    )
    thermal_tan_seg = dict(getattr(be, "last_tangent_segments", {}) or {})
    # the three thermal channels' tangents — the add/insert reductions' outputs,
    # which is what a served-vs-replicated row has to compare
    t_th_lay, t_th_heat, t_th_flux = (
        np.asarray(a) for a in cast("tuple[Any, ...]", be.last_tangent_thermal)
    )
    _run(
        "tangent_thermal_hit_warm",
        lambda: be.tangent({"thickness": dh}, fields={"thickness": h2}, thermal=True),
    )
    return t_th, t_th_flux, t_th_heat, t_th_lay, thermal_tan_seg


def heating_at_a_fresh_state_after_the_serve(
    _run: Callable[[str, Callable[[], object]], object],
    _unrebound: bool,
    be: "FOBackend",
    h2: np.ndarray,
    seed2: tuple[np.ndarray, ...] | None,
) -> dict:
    """Under both flags, solve a fresh state of h2's keys and export its heating (step 7h).

    Args:
        _run: Runs and times one arm by name, recording its counts and segments.
        _unrebound: Whether the unrebound heating arms run (``JAXMALI_PROBE_UNREBOUND_HEATING=1``).
        be: The FO backend the sequence drives.
        h2: The moved state's thickness (step 2).
        seed2: The moved state's converged seed.

    Returns:
        ``hx2c``.
    """
    if _unrebound and os.environ.get("JAXMALI_PROBE_SERVED_THERMAL", "0") == "1":
        h2c = h2.copy()
        h2c[h2c > 0.0] *= 1.0002
        _run("solve_unrebound", lambda: be.solve({"thickness": h2c}, seed=seed2))
        hx2c = cast(
            "dict[str, np.ndarray]",
            _run("heating_unrebound_served", lambda: be.heating({"thickness": h2c})),
        )
    else:
        hx2c = {"heat_dissipation": np.zeros(1), "basal_friction_flux": np.zeros(1)}
    return hx2c


def retry_a_failed_solve_and_rebuild_the_context(
    _fail_next: list[bool],
    _run: Callable[[str, Callable[[], object]], object],
    be: "FOBackend",
    h3: np.ndarray,
    seen_spellings: list,
) -> types.SimpleNamespace:
    """Retry a solve reported failed (step 7b), force a context rebuild (8) and read the ledger.

    Args:
        _fail_next: The failed-attempt injection's flag, armed here and cleared where it lands.
        _run: Runs and times one arm by name, recording its counts and segments.
        be: The FO backend the sequence drives.
        h3: The thickness across the margin move (step 3).
        seen_spellings: The context's ``(tangent, hvp)`` spelling pair, as the arms kept it.

    Returns:
        ``log``, ``retry``, ``served_bcast``, ``sm``, ``solve_wall``, ``spellings``, ``u4``, ``u5``,
        by name.

    Raises:
        RuntimeError: Where the failed-attempt injection did not land.
    """
    h5 = h3.copy()
    h5[h5 > 0.0] *= 1.0005
    _fail_next[0] = True
    retry0 = (be.krylov_retries, be.krylov_rescues, be.cold_fallbacks)
    # the declared variant (the default `gmres` goes cold), on every rank that runs the head: rank 0
    # alone in the served shape, each rank in the replicated one
    _krylov_env = os.environ.get("JAXMALI_FO_FAILED_SOLVE_KRYLOV")
    os.environ["JAXMALI_FO_FAILED_SOLVE_KRYLOV"] = "fgmres"
    try:
        u5 = _run("solve5_retry", lambda: be.solve({"thickness": h5}, seed=be.last_seed))
    finally:
        if _krylov_env is None:
            os.environ.pop("JAXMALI_FO_FAILED_SOLVE_KRYLOV")
        else:
            os.environ["JAXMALI_FO_FAILED_SOLVE_KRYLOV"] = _krylov_env
    if _fail_next[0]:
        raise RuntimeError("fo_served_probe: step 7b's injection did not land")
    retry = [
        be.krylov_retries - retry0[0],
        be.krylov_rescues - retry0[1],
        be.cold_fallbacks - retry0[2],
    ]
    # 8. the forced rebuild: erase the head's pattern key so `construct` reads
    #    "the structure moved" — close the context, drop the pattern, build afresh
    be.pat_key = None
    u4 = _run("solve4_rebuilt", lambda: be.solve({"thickness": h3}, seed=be.last_seed))
    log = list(be.solve_log)
    sm = [r.get("structure_moved") or {} for r in log]
    served_bcast = sum(
        float((r.get("timings") or {}).get("served_bcast", [0.0, 0])[0]) for r in log
    )
    solve_wall = sum(float((r.get("timings") or {}).get("total", [0.0, 0])[0]) for r in log)
    # What this arm actually built, read before `close` drops the context. Read after
    # `_run("close", ...)`, where `be.ctx` is None, every arm would bank `[]`, and a reader seeing
    # `spellings` would conclude the arm was witnessed. It refuses an empty pair rather than
    # writing one.
    spellings = list(seen_spellings)
    return types.SimpleNamespace(
        log=log,
        retry=retry,
        served_bcast=served_bcast,
        sm=sm,
        solve_wall=solve_wall,
        spellings=spellings,
        u4=u4,
        u5=u5,
    )


def close_and_unwrap_the_context(
    _orig: tuple[Callable[..., object], ...],
    _run: Callable[[str, Callable[[], object]], object],
    be: "FOBackend",
    rank: int,
    spellings: list,
) -> None:
    """Refuse an arm with no spelling pair, close the backend (step 9) and unwrap the context.

    Args:
        _orig: The context's solve, Jacobian fill and linear solve, unwrapped.
        _run: Runs and times one arm by name, recording its counts and segments.
        be: The FO backend the sequence drives.
        rank: The rank.
        spellings: The context's ``(tangent, hvp)`` spelling pair.

    Raises:
        RuntimeError: Where rank 0's context reports no ``(tangent, hvp)`` spelling pair.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    if rank == 0 and len(spellings) != 2:
        raise RuntimeError(
            "fo_served_probe: the context reports no (tangent, hvp) spelling pair, so "
            "this arm cannot be attributed to a spelling by anything but its TAG. The "
            "probe runs adjoints, so `_sweep_kernels` must have run: this is a defect, "
            f"not a configuration (got {spellings!r})"
        )
    _run("close", be.close)
    (
        cast("Any", FOSolveContext).solve,
        cast("Any", FOSolveContext).form_jacobian,
        cast("Any", FOSolveContext).linear_solve,
    ) = _orig
