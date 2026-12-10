"""Gate the transient adjoint on the production case against central finite differences.

The 2-year production gradient is judged at 0 solves from three banked runs.

What is gated, and why it is three runs rather than one. The driver's `--gradient` mode runs the
production trajectory, `Model.from_case(<2-year case>).run(...)`: one traced scan, the FO thermal
process, MALI's adaptive schedule, under `jax.value_and_grad` over `Controls.mu_friction` with
`inversion.thickness_misfit` against MALI's own year-2 record, and banks `theta_bar`. The oracle is
central finite differences of the same driver on the same box: two more runs at
`mu -> mu * (1 +/- eps * s)` along the driver's own smooth direction `s(x, y)`, so the directional
derivative `theta_bar . (mu * s)` is compared with `(J+ - J-) / 2 eps`.

Three things are asserted before the number, because each alone makes the number meaningless:

1. Provenance: the three runs ran one commit, clean, at the same Newton tolerance (the instrument's:
   1e-9, the f64 assembly floor: every solve runs its last quadratic step, where at 1e-7 a solve may
   stop one step short; recorded as `fo tolerance override:` in every `meta.txt`; the deck's 1e-5 is
   a 7.7e-04 FD floor, which would swamp the adjoint), the gradient run at eps = 0 and the FD runs
   at +/-eps against the same objective target, on the gradient run's own realised schedule;
2. The flip set: the dynamic mask at every banked record and every step is identical across the
   three runs (recomputed from each run's thickness with `mali_masks`, the model's own closure), or
   the FD is measuring the cell-mask staircase rather than the adjoint; and the basal thermal state
   sits on one branch across the runs: no grounded melt turning on or off, no basal temperature
   moving by the 0.01 K back-off's scale (at eps >= 5e-6 along the pre-registered direction one
   cell's back-off flips, worth 1e-8..1e-5 of J, and the quotient divides it by eps);
3. Coverage: `theta_bar` is finite and nonzero on most iced cells.

The band is pre-registered at 1e-4 on the directional derivative, expectation ~1e-6: the coupled
rows read 1.2-3.2e-07 at the same tolerance on the 8 km coupled fixture through 6 mask flips
(`tests/petsc/test_fo_coupled_thermal.py`), and the production 2-year trajectory is 4 steps at
98,341 cells with a restore-front and a thermal solve on every step: a decade of headroom for the
longer chain, and two decades from the deck-tolerance floor that would say the tolerance was wrong.
At eps = 2e-6, the largest switch-free eps along this direction, the gate reads 6.45e-10. At the
pre-registered eps = 1e-3 the quotient misses by 1.8e-2, and every eps down to 5e-6 misses on the
side that crosses a switch, while every switch-free one-sided quotient agrees to <= 3.7e-5.

The backward's cost is reported, not ceilinged: the gradient run banks every adjoint's segments
(`adjoint_log`) and the whole `value_and_grad` wall.

Run: JAXMALI_HIST_GRADIENT_ARMS=<gradient dir>:<plus dir>:<minus dir>, each a run directory of the
driver (`meta.txt` + `<tag>_hist_trajectory.npz`).
"""

import glob
import hashlib
import json
import os
import re
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from jaxmali.core.config import Config, case_config_from_template
from jaxmali.parameterizations.extent import (
    MASK_DYNAMIC_ICE,
    MaskAdjacency,
    load_mask_adjacency,
    mali_masks,
)
from jaxmali.runtime.records import artifacts_dir
from jaxmali.validation.conformance import check_run_directory

if TYPE_CHECKING:
    from typing import Any

    import jax

    from jaxmali.core.state import ModelState
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Model
    from jaxmali.solver.fo.head import FOSolver

_ARMS = os.environ.get("JAXMALI_HIST_GRADIENT_ARMS", "")

_EXPECT = dict(
    fd_rel=1.0e-4,  # pre-registered; expectation ~1e-6 (see the module docstring)
    min_nonzero_share=0.5,  # of the iced cells at record 0
)


def _arm(d: str) -> tuple[np.lib.npyio.NpzFile, str, str]:
    npz = sorted(glob.glob(os.path.join(d, "*_hist_trajectory.npz")))
    assert npz, f"{d}: no *_hist_trajectory.npz"
    meta = open(os.path.join(d, "meta.txt")).read()
    return np.load(npz[0], allow_pickle=True), meta, check_run_directory(d)["commit"]


def _meta(meta: str, key: str) -> str | None:
    m = re.search(rf"^{re.escape(key)}\s*(.*)$", meta, re.M)
    return m.group(1).strip() if m else None


def _dyn_masks(
    z: np.lib.npyio.NpzFile, adj: MaskAdjacency, cfg: Config, hs: np.ndarray | None = None
) -> list[np.ndarray]:
    """The dynamic-ice mask at every record of ``hs``, recomputed with the model's own closure.

    The mask is the dynamic bit of `mali_masks`' cell mask, from the arm's own thickness and bed.

    Args:
        z: The arm's trajectory bank: its ``bed``, and its yearly ``thickness`` records.
        adj: The mesh's mask adjacency.
        cfg: The case's configuration: the densities, the sea level and the dynamic thickness.
        hs: The thickness records to read; the yearly ``thickness`` records where None.

    Returns:
        One boolean array over the cells per record, true where the ice is dynamic.
    """
    bed = np.asarray(z["bed"])
    out = []
    for h in np.asarray(z["thickness"]) if hs is None else np.asarray(hs):
        cm = mali_masks(
            adj,
            h,
            bed,
            rho_ice=cfg.rho_ice,
            rho_ocean=cfg.rho_ocean,
            sea_level=cfg.sea_level,
            dynamic_thickness=cfg.dynamic_thickness,
        )[0]
        out.append((np.asarray(cm).astype(np.int64) & MASK_DYNAMIC_ICE) != 0)
    return out


def _steps(z: np.lib.npyio.NpzFile, key: str) -> np.ndarray | None:
    """The per-step series ``key`` of a run, one row per step instant.

    Rows are deduplicated by their ``step_t_days``, so a bank whose path appended a step twice reads
    it once.

    Args:
        z: The run's trajectory bank.
        key: The series' name.

    Returns:
        The series' rows, one per distinct step instant; None where the run banks no such
        two-dimensional series (a non-thermal deck).
    """
    if key not in z.files:
        return None
    a = np.asarray(z[key])
    if a.ndim != 2 or a.shape[0] == 0:
        return None
    t = np.asarray(z["step_t_days"])
    keep, seen = [], set()
    for i, ti in enumerate(np.round(t, 6).tolist()):
        if ti not in seen:
            seen.add(ti)
            keep.append(i)
    return a[keep]


# The basal state machine's switches: a cell whose grounded basal melt turns on or off, or whose
# basal temperature moves by more than the 0.01 K back-off's own scale, between two runs: MALI's own
# branches (`conservation/energy.py`'s column, `mpas_li_thermal.F:2925-2936`), across which a
# difference quotient measures the branch change and not the derivative.
_TB_SWITCH_K = 5.0e-3


def _thermal_switches(
    zg: np.lib.npyio.NpzFile, z: np.lib.npyio.NpzFile
) -> tuple[list[tuple[str, int, int]], list[tuple[str, int, int]]]:
    """Census the cells where an arm and the gradient arm sit on different basal branches.

    Per record of every thermal series both arms bank (yearly and, when present, per step), a cell
    switches where its grounded basal melt turns on or off, or where its basal temperature moves by
    at least `_TB_SWITCH_K`.

    The basal temperature at the last instant is reported, not asserted. The composed step is MALI's
    — velocity, the thermal solve, then thickness (energy before mass, fe_rk.F:291 vs :1193) — so
    the melt banked at an instant is applied in the step that ends there and is asserted at every
    record, while the basal temperature banked at the final instant feeds no later solve and cannot
    reach the misfit. The back-off predicate is a knife-edge at np=16: two runs of one tree differ
    by 0.01 K at a single cell (42708, 8875) of the final record, the run-to-run floor and not a
    perturbation's branch, and a census that asserted it would fail on noise.

    Args:
        zg: The gradient arm's trajectory bank.
        z: A finite-difference arm's trajectory bank.

    Returns:
        ``(asserted, reported)``, each a list of ``(series, record, n_cells)``: every switch but the
        final instant's basal temperature, and that one's.
    """
    asserted, reported = cast("tuple[list[Any], list[Any]]", ([], []))
    pairs = [
        ("thermal_bmb_series", "thermal_bmb_series", "melt"),
        ("basal_temperature", "basal_temperature", "Tb"),
        ("step_thermal_bmb", "step_thermal_bmb", "melt/step"),
        ("step_basal_temperature", "step_basal_temperature", "Tb/step"),
    ]
    for kg, kz, label in pairs:
        if label.endswith("/step"):
            a, b = _steps(zg, kg), _steps(z, kz)
        else:
            if kg not in zg.files or kz not in z.files:
                continue
            a, b = np.asarray(zg[kg]), np.asarray(z[kz])
        if a is None or b is None or a.ndim != 2 or b.ndim != 2:
            continue
        n = min(a.shape[0], b.shape[0])
        for r in range(n):
            if label.startswith("melt"):
                moved = int(((a[r] != 0.0) != (b[r] != 0.0)).sum())
            else:
                moved = int((np.abs(a[r] - b[r]) >= _TB_SWITCH_K).sum())
            if moved:
                (reported if (r == n - 1 and label.startswith("Tb")) else asserted).append(
                    (label, r, moved)
                )
    return asserted, reported


def test_the_2y_hist08_production_gradient_agrees_with_central_FD_and_holds_the_flip_set() -> None:
    """The 2-year production gradient agrees with central FD, on one flip set and branch.

    The gate of the module's docstring, read from the three arms ``JAXMALI_HIST_GRADIENT_ARMS``
    names: their provenance (one clean commit, one Newton tolerance, the FD arms at +/-eps on the
    gradient arm's realised schedule and objective target); the dynamic mask, at every record and
    every step, and the basal thermal state identical across the arms; `theta_bar` finite and
    nonzero on most iced cells; and then the directional derivative against the central quotient.
    The arrays, the switches and the backward's cost are banked as ``hist08_2y_gradient_gate.npz``
    and printed before the asserts.
    """
    arms = _load_the_three_arms_and_assert_their_provenance()
    # The schedule is held: the adjoint differentiates the realised-schedule model (d(dt)/d(theta)
    # is zero almost everywhere through MALI's whole-second floor), while an FD run that re-chooses
    # its adaptive schedule differentiates the schedule too. On the production case at eps = 1e-3
    # the +/- runs move their first step by +/-6.5e3 s and their third by +/-7.1e3 s, and the
    # difference quotient disagrees with the adjoint by 1.9e-03: the schedule term, not the adjoint.
    # So the FD runs take the gradient run's own banked schedule (`--dt-schedule`), and this clause
    # asserts they did: their realised dts are the gradient run's, exactly.
    for z, name in ((arms.zp, "P+"), (arms.zm, "P-")):
        assert np.array_equal(np.asarray(z["dts_years"]), np.asarray(arms.zg["dts_years"])), (
            f"{name}'s realised schedule is not the gradient arm's: "
            f"{(np.asarray(z['dts_years']) - np.asarray(arms.zg['dts_years'])) * 31536000.0} s. "
            "An FD arm that re-chooses its adaptive schedule measures the schedule's "
            "response as well as the model's; run it on the gradient arm's banked "
            "`<tag>_dt_schedule.json`"
        )

    # ---- 2. The flip set, identical across the three arms --------------------
    records = _mask_moves_at_the_records(arms.fd_case, arms.zg, arms.zp, arms.zm)
    moved_steps = _mask_moves_at_the_steps(arms.fd_case, arms.zg, arms.zp, arms.zm)
    # ---- 2b. The basal thermal state, on one branch across the three arms -------
    grad = _gradient_and_switches(arms.zg, arms.zm, arms.zp)
    s = np.asarray(arms.zg["fd_direction"], dtype=np.float64)
    share = _nonzero_share_of_iced_cells(grad.g, arms.zg)
    dd = float(np.dot(grad.g, grad.mu0 * s))
    quotient = _central_fd_and_backward_cost(dd, arms.fd_case.eps_p, arms.zg, arms.zm, arms.zp)
    digest = hashlib.sha256(np.ascontiguousarray(grad.g).tobytes()).hexdigest()[:16]
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "hist08_2y_gradient_gate.npz"),
        theta_bar=grad.g,
        directional=np.array([dd]),
        fd=np.array([quotient.fd]),
        rel=np.array([quotient.rel]),
        objectives=np.array([quotient.jg, quotient.jp, quotient.jm]),
        eps=np.array([arms.fd_case.eps_p]),
        flips_along=np.array(records.flips_along),
        moved=np.array(records.moved) if records.moved else np.zeros((0, 2)),
        moved_steps=np.array(moved_steps) if moved_steps else np.zeros((0, 2)),
        switches=np.array(
            [f"{arm} {lab} r{r} {n}" for arm, sw in grad.switches.items() for lab, r, n in sw]
        ),
        switches_final=np.array(
            [f"{arm} {lab} r{r} {n}" for arm, sw in grad.switches_final.items() for lab, r, n in sw]
        ),
        adjoint_walls=np.array(quotient.adj_walls),
        value_and_grad_wall_s=np.array([quotient.vg_wall]),
        forward_wall_s=np.array([quotient.fwd_wall]),
        commit=np.array([arms.cg]),
    )
    print(
        f"\nhist_08 2-year PRODUCTION GRADIENT [{arms.cg}] at tolerance {arms.tols[0] or 'deck'}:\n"
        f"  J(mu0) {quotient.jg:.9e}  J+ {quotient.jp:.9e}  J- {quotient.jm:.9e}  eps "
        f"{arms.fd_case.eps_p:g}\n"
        f"  theta_bar . (mu s) = {dd:.9e}   central FD = {quotient.fd:.9e}   rel "
        f"{quotient.rel:.3e}\n"
        f"  theta_bar: sha256 {digest}, |g|max {np.abs(grad.g).max():.4e}, nonzero on "
        f"{100 * share:.1f} % of iced cells\n"
        f"  flips along the gradient arm per record {records.flips_along}; moved across arms: "
        f"{records.moved or 'none'} (records), {moved_steps or 'none'} (steps)\n"
        f"  basal thermal switches across arms before the final instant: "
        f"{ {k: v for k, v in grad.switches.items() if v} or 'none' }; at the final instant "
        f"(the basal temperature there feeds no later solve, REPORTED): "
        f"{ {k: v for k, v in grad.switches_final.items() if v} or 'none' }\n"
        f"  backward: value_and_grad {quotient.vg_wall:.1f} s = forward intervals "
        f"{quotient.fwd_wall:.1f} s + "
        f"{len(quotient.alog)} adjoints {sum(quotient.adj_walls):.1f} s (mean segments "
        + ", ".join(f"{k} {v:.2f}" for k, v in quotient.seg.items())
        + ") + the scan's own reverse"
    )
    assert not records.moved and not moved_steps, (
        f"the FD arms MOVED the dynamic mask at records {records.moved} / steps {moved_steps} "
        "— the difference quotient is measuring the cell-mask staircase, not the adjoint (the "
        "refusal); halve eps"
    )
    assert not any(grad.switches.values()), (
        f"the FD arms sit on different branches of the basal thermal state: {grad.switches} — the "
        "difference quotient is measuring a melt switch or the 0.01 K back-off, not the "
        "adjoint (at this direction the switch-free interval is |eps| <= 2e-6); "
        "halve eps"
    )
    assert share >= _EXPECT["min_nonzero_share"], (
        f"theta_bar is zero on {100 * (1 - share):.0f} % of iced cells"
    )
    assert quotient.rel <= _EXPECT["fd_rel"], (
        f"the production gradient's directional derivative {dd:.6e} disagrees with central "
        f"FD {quotient.fd:.6e} by {quotient.rel:.3e} > {_EXPECT['fd_rel']:.0e} on the 2-year "
        f"hist_08 trajectory"
    )


def _load_the_three_arms_and_assert_their_provenance() -> types.SimpleNamespace:
    """Load the gradient arm and the two FD arms, and assert they are one clean run set.

    The three arms are the directories ``JAXMALI_HIST_GRADIENT_ARMS`` names; they are one clean
    commit at one Newton tolerance, and the FD pair are the gradient arm's +/-eps runs.

    Returns:
        The namespace of the arms' banks ``zg``, ``zp`` and ``zm``, their commit ``cg``, their
        tolerances ``tols`` and the FD case ``fd_case``.
    """
    if _ARMS.count(":") != 2:
        pytest.skip(
            "environment: the hist_08 gradient arms are not staged — on 16 cores: "
            "JAXMALI_FO_NORM_F_TOL=1e-7 python -m jaxmali.runtime.launch 16 examples/run_case.py "
            "<case> --out-dir <g> --gradient ; ... --perturb 1e-3 ; ... --perturb -1e-3 ; then "
            "JAXMALI_HIST_GRADIENT_ARMS=<g>:<p>:<m>"
        )
    dirs = _ARMS.split(":")
    (zg, mg, cg), (zp, mp, cp), (zm, mm, cm_) = (_arm(d) for d in dirs)

    # ---- 1. Provenance ------------------------------------------------------
    assert cg and cg == cp == cm_, f"the three arms are not one commit: {cg} {cp} {cm_}"
    for m, d in ((mg, dirs[0]), (mp, dirs[1]), (mm, dirs[2])):
        assert _meta(m, "dirty:") == "0 paths", f"{d}: {_meta(m, 'dirty:')}"
    tols = [_meta(m, "fo tolerance override:") for m in (mg, mp, mm)]
    assert tols[0] == tols[1] == tols[2], f"Newton tolerances differ across the arms: {tols}"
    fd_case = _assert_the_fd_pair_and_load_the_case(mg, zg, zm, zp)
    return types.SimpleNamespace(zg=zg, zp=zp, zm=zm, cg=cg, tols=tols, fd_case=fd_case)


def _mask_moves_at_the_records(
    fd_case: types.SimpleNamespace,
    zg: np.lib.npyio.NpzFile,
    zp: np.lib.npyio.NpzFile,
    zm: np.lib.npyio.NpzFile,
) -> types.SimpleNamespace:
    """Census the dynamic mask at every yearly record of the three arms.

    Args:
        fd_case: The FD case: the mask adjacency ``adj`` and the configuration ``cfg``.
        zg: The gradient arm's bank.
        zp: The + arm's bank.
        zm: The - arm's bank.

    Returns:
        The namespace of ``flips_along``, the cells flipped along the gradient arm per record,
        and ``moved``, the records where the FD arms' masks differ from it with the count.
    """
    # at every yearly record and at every step (the step census is what finds a branch: the yearly
    # records can miss a switch that flips back)
    masks = [_dyn_masks(z, fd_case.adj, fd_case.cfg) for z in (zg, zp, zm)]
    n_rec = min(len(m) for m in masks)
    assert n_rec >= 2, "fewer than two records banked — no trajectory to judge"
    moved = []
    for r in range(n_rec):
        if not (
            np.array_equal(masks[0][r], masks[1][r]) and np.array_equal(masks[0][r], masks[2][r])
        ):
            n_moved = int((masks[0][r] != masks[1][r]).sum()) + int(
                (masks[0][r] != masks[2][r]).sum()
            )
            moved.append((r, n_moved))
    flips_along = [int((masks[0][r] != masks[0][0]).sum()) for r in range(n_rec)]
    return types.SimpleNamespace(flips_along=flips_along, moved=moved)


def _mask_moves_at_the_steps(
    fd_case: types.SimpleNamespace,
    zg: np.lib.npyio.NpzFile,
    zp: np.lib.npyio.NpzFile,
    zm: np.lib.npyio.NpzFile,
) -> list[tuple[int, int]]:
    """Census the dynamic mask at every step of the three arms, where the steps are banked.

    The step census finds a branch that the yearly records miss: a switch that flips back.

    Args:
        fd_case: The FD case: the mask adjacency ``adj`` and the configuration ``cfg``.
        zg: The gradient arm's bank.
        zp: The + arm's bank.
        zm: The - arm's bank.

    Returns:
        The steps where the FD arms' masks differ from the gradient arm's, with the count.
    """
    steps = [_steps(z, "step_thickness") for z in (zg, zp, zm)]
    moved_steps = []
    if all(s is not None for s in steps):
        n_step = min(cast("np.ndarray", s).shape[0] for s in steps)
        smasks = [
            _dyn_masks(z, fd_case.adj, fd_case.cfg, hs=cast("np.ndarray", s)[:n_step])
            for z, s in zip((zg, zp, zm), steps)
        ]
        for r in range(n_step):
            n_moved = int((smasks[0][r] != smasks[1][r]).sum()) + int(
                (smasks[0][r] != smasks[2][r]).sum()
            )
            if n_moved:
                moved_steps.append((r, n_moved))
    return moved_steps


def _assert_the_fd_pair_and_load_the_case(
    mg: str, zg: np.lib.npyio.NpzFile, zm: np.lib.npyio.NpzFile, zp: np.lib.npyio.NpzFile
) -> types.SimpleNamespace:
    """Assert the arms' FD steps and objective target, and load the case and its adjacency.

    Args:
        mg: The gradient arm's ``meta.txt``.
        zg: The gradient arm's trajectory bank.
        zm: The minus arm's trajectory bank.
        zp: The plus arm's trajectory bank.

    Returns:
        ``adj``, ``cfg``, ``eps_p``, by name.
    """
    assert _meta(mg, "gradient:") and " eps=0 " in f" {_meta(mg, 'gradient:')} ", _meta(
        mg, "gradient:"
    )
    eps_p = float(np.asarray(zp["fd_eps"])[0])
    eps_m = float(np.asarray(zm["fd_eps"])[0])
    assert eps_p > 0.0 and eps_m == -eps_p, (eps_p, eps_m)
    assert float(np.asarray(zg["fd_eps"])[0]) == 0.0
    tg = str(np.asarray(zg["objective_target"]))
    assert tg == str(np.asarray(zp["objective_target"])) == str(np.asarray(zm["objective_target"]))
    case = _meta(mg, "case")
    assert case and os.path.isdir(case), case
    cfg = case_config_from_template(case)
    adj = load_mask_adjacency(cfg.grid_path)
    return types.SimpleNamespace(adj=adj, cfg=cfg, eps_p=eps_p)


def _gradient_and_switches(
    zg: np.lib.npyio.NpzFile, zm: np.lib.npyio.NpzFile, zp: np.lib.npyio.NpzFile
) -> types.SimpleNamespace:
    """Census the arms' basal thermal switches and read the gradient arm's gradient.

    Args:
        zg: The gradient arm's trajectory bank.
        zm: The minus arm's trajectory bank.
        zp: The plus arm's trajectory bank.

    Returns:
        ``g``, ``mu0``, ``switches``, ``switches_final``, by name.
    """
    _sw = {"P+": _thermal_switches(zg, zp), "P-": _thermal_switches(zg, zm)}
    switches = {k: v[0] for k, v in _sw.items()}
    switches_final = {k: v[1] for k, v in _sw.items()}

    # ---- 3. The number --------------------------------------------------------
    g = np.asarray(zg["theta_bar"], dtype=np.float64)
    mu0 = np.asarray(zg["control_mu"], dtype=np.float64)
    return types.SimpleNamespace(g=g, mu0=mu0, switches=switches, switches_final=switches_final)


def _nonzero_share_of_iced_cells(g: np.ndarray, zg: np.lib.npyio.NpzFile) -> float:
    """Assert the gradient is finite, and measure where it is nonzero on the iced cells.

    Args:
        g: The gradient, ``theta_bar``.
        zg: The gradient arm's trajectory bank, whose first ``thickness`` record sets the iced
            cells.

    Returns:
        The share of the cells iced at record 0 where the gradient is nonzero.
    """
    assert np.isfinite(g).all(), f"{int((~np.isfinite(g)).sum())} non-finite entries in theta_bar"
    iced = np.asarray(zg["thickness"])[0] > 0.0
    share = float((g[iced] != 0.0).mean())
    return share


def _central_fd_and_backward_cost(
    dd: float,
    eps_p: float,
    zg: np.lib.npyio.NpzFile,
    zm: np.lib.npyio.NpzFile,
    zp: np.lib.npyio.NpzFile,
) -> types.SimpleNamespace:
    """Form the central difference quotient and read the gradient arm's backward cost.

    Args:
        dd: The gradient's directional derivative, ``theta_bar . (mu * s)``.
        eps_p: The plus arm's eps.
        zg: The gradient arm's trajectory bank.
        zm: The minus arm's trajectory bank.
        zp: The plus arm's trajectory bank.

    Returns:
        ``adj_walls``, ``alog``, ``fd``, ``fwd_wall``, ``jg``, ``jm``, ``jp``, ``rel``, ``seg``,
        ``vg_wall``, by name.
    """
    jp, jm = float(np.asarray(zp["objective"])[0]), float(np.asarray(zm["objective"])[0])
    jg = float(np.asarray(zg["objective"])[0])
    fd = (jp - jm) / (2.0 * eps_p)
    rel = abs(dd - fd) / max(abs(dd), abs(fd), 1e-300)

    # ---- the backward's cost, reported ---------------------------------------
    alog = json.loads(str(np.asarray(zg["adjoint_log"])))
    vg_wall = float(np.asarray(zg["value_and_grad_wall_s"])[0])
    fwd_wall = float(np.sum(np.asarray(zg["wall_s"])))
    adj_walls = [float(r.get("wall", 0.0)) for r in alog]
    seg = {
        k: float(np.mean([float(r.get(k, 0.0)) for r in alog]))
        for k in ("output_vjp", "thermal", "linear", "sweep")
    }
    return types.SimpleNamespace(
        adj_walls=adj_walls,
        alog=alog,
        fd=fd,
        fwd_wall=fwd_wall,
        jg=jg,
        jm=jm,
        jp=jp,
        rel=rel,
        seg=seg,
        vg_wall=vg_wall,
    )


# -----------------------------------------------------------------------------
# the scan's reverse-mode residuals are per-slot checkpointed
# -----------------------------------------------------------------------------
_HIST_2Y = os.environ.get("JAXMALI_REFERENCE_DIR") and os.path.join(
    os.environ["JAXMALI_REFERENCE_DIR"], "production", "hist_08_2y"
)


def _scan_residual_bytes(jaxpr: "jax.extend.core.Jaxpr") -> tuple[int, int]:
    """Count the bytes the top-level scans stack and the callback eqns of a traced gradient.

    The residual stacks are the top-level scans' outputs. The `pure_callback` eqns are counted
    anywhere in the program, a `cond`'s branches included.

    Args:
        jaxpr: The traced ``value_and_grad`` program.

    Returns:
        ``(bytes stacked by the top-level scans, pure_callback eqns anywhere)``.
    """
    nbytes = _aval_byte_counter()

    tot = 0
    for eqn in jaxpr.jaxpr.eqns:
        if eqn.primitive.name == "scan":
            tot += sum(nbytes(v) for v in eqn.outvars)

    n_cb = [0]

    def walk(j: "jax.extend.core.Jaxpr") -> None:
        for eqn in j.eqns:
            if eqn.primitive.name == "pure_callback":
                n_cb[0] += 1
            for v in eqn.params.values():
                # a `cond` carries its branches as a tuple of closed jaxprs — the node
                # sits under one, so a walker without this case counts 0 and cannot fail
                vs = v if isinstance(v, (tuple, list)) else (v,)
                for w in vs:
                    if hasattr(w, "jaxpr"):
                        walk(w.jaxpr)
                    elif hasattr(w, "eqns"):
                        walk(w)

    walk(jaxpr.jaxpr)
    return tot, n_cb[0]


def _aval_byte_counter() -> Callable[["jax.extend.core.Var"], int]:
    """A counter of the bytes a jaxpr variable holds.

    Returns:
        A function of a variable: its abstract value's element count times its item size.
    """

    def nbytes(v: "jax.extend.core.Var") -> int:
        a: Any = v.aval
        return int(np.prod(a.shape)) * np.dtype(a.dtype).itemsize

    return nbytes


def test_the_production_gradients_scan_residuals_are_checkpointed_and_no_solve_is_recomputed() -> (
    None
):
    """The adjoint's rank-0 memory is the scan's residuals, and the checkpoint cuts it tenfold.

    0 solves: the production gradient is traced at the production case's own size, and the stacked
    residuals are read off the jaxpr.

    Reverse mode through `model._forward_adaptive`'s scan stacks every slot's intermediates over the
    compiled capacity (8 x 2 intervals for 4 live steps): 7.2 GB, five (2, 8, 5, 5, n_cells) layer
    matrices from the vertical remap, per-layer edge fields, the thermal column's rows, against a
    3.0 GB forward. `model.STEP_CHECKPOINT` puts each slot body under `jax.checkpoint` with a policy
    that saves the solver node's outputs (the `custom_vjp_call`) and rematerialises the rest, so a
    slot keeps its carry and the node's products.

    Three clauses, each with the count that makes it falsifiable:

    1. the residual stack per slot is under 80 MB with the checkpoint, and
    2. the negative control (`STEP_CHECKPOINT=False`, injection asserted by the flag read back
       through the module) stacks at least five times more: the instrument can fail;
    3. the number of `pure_callback` eqns in the differentiated program is the same with and without
       the checkpoint: a policy that saves only `pure_callback` re-enters the node in the backward
       (5 -> 10 solve-log entries on the coupled fixture), and that shape adds callback eqns.
    """
    import dataclasses

    import jax.numpy as jnp

    from jaxmali.core.controls import Controls
    from jaxmali.inversion import thickness_misfit
    from jaxmali.model import Model

    if not _HIST_2Y or not os.path.isdir(_HIST_2Y):
        pytest.skip("fixture: the hist_08_2y case is not staged (JAXMALI_REFERENCE_DIR)")
    model = Model.from_case(_HIST_2Y, backend="fo")
    slv, mesh, cfg = model.solver, model.mesh, model.config
    state = dataclasses.replace(model.state0, solver_seed=slv.initial_seed())
    thermal_on = cfg.thermal_solver != "none"
    mu = jnp.asarray(np.asarray(slv.backend.static.mu_file, dtype=np.float64))
    h_target = jnp.asarray(np.asarray(state.H))

    def _obs(m: "Mesh", st_: "ModelState") -> tuple:
        out: tuple[Any, ...] = (jnp.sum(st_.H * m.area_cell), st_.H)
        if thermal_on:
            out = out + (st_.basal_T, st_.basal_water)
        if st_.thermal_bmb is not None:
            out = out + (st_.thermal_bmb,)
        return out

    def objective(m: "jax.Array") -> tuple:
        tr = model.run(observe=_obs, state0=state, controls=Controls(mu_friction=m))
        return thickness_misfit(tr.state.H, h_target, cell_area=mesh.area_cell), tr

    _assert_the_checkpoint_cuts_the_residuals(model, mu, objective, slv)


def _assert_the_checkpoint_cuts_the_residuals(
    model: "Model", mu: "jax.Array", objective: "Callable[[jax.Array], tuple]", slv: "FOSolver"
) -> None:
    """Trace the gradient with and without the step checkpoint, and assert what it saves.

    The flag is set through the module and read back before each trace, restored afterwards, and the
    solver is closed.

    Args:
        model: The production case's model.
        mu: The friction control the gradient is taken at.
        objective: The thickness misfit of a run at a control, with the run as its auxiliary output.
        slv: The model's FO solver.
    """
    import jax

    import jaxmali.model as M

    n_slots = model.n_intervals * M.DEFAULT_STEP_CAPACITY
    saved = M.STEP_CHECKPOINT
    try:
        M.STEP_CHECKPOINT = True
        assert M.STEP_CHECKPOINT is True
        jp_on = jax.make_jaxpr(jax.value_and_grad(objective, has_aux=True))(mu)
        b_on, cb_on = _scan_residual_bytes(jp_on)
        M.STEP_CHECKPOINT = False
        assert M.STEP_CHECKPOINT is False, "the negative control did not APPLY"
        jp_off = jax.make_jaxpr(jax.value_and_grad(objective, has_aux=True))(mu)
        b_off, cb_off = _scan_residual_bytes(jp_off)
    finally:
        M.STEP_CHECKPOINT = saved
        slv.close()
    per_on, per_off = b_on / n_slots / 1e6, b_off / n_slots / 1e6
    print(
        f"\nscan residuals per slot: checkpointed {per_on:.1f} MB, unchecked {per_off:.1f} MB "
        f"({b_off / max(b_on, 1):.1f}x) over {n_slots} slots; pure_callback eqns {cb_on} / {cb_off}"
    )
    assert per_off >= 300.0, (
        f"the control stacks only {per_off:.1f} MB per slot — the instrument is blind"
    )
    assert per_on <= 80.0, f"{per_on:.1f} MB of residuals per slot with the checkpoint on"
    assert b_off >= 5 * b_on, f"the checkpoint saves only {b_off / max(b_on, 1):.2f}x"
    assert cb_off >= 2, (
        f"the walker found {cb_off} pure_callback eqns — it is not reaching the node"
    )
    assert cb_on == cb_off, (
        f"{cb_on} pure_callback eqns with the checkpoint against {cb_off} without: the policy "
        "let the backward re-enter the solver node (a solve per step, recomputed)"
    )
