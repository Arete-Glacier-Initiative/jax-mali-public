"""The Newton product certified by A Taylor test.

The Newton method's Hessian-vector product is ``jvp(grad J)`` through the primitive node
(`inversion/problem.hessian_operator(newton=True)`), the log10 control's chain included. The
backend's ``hvp`` is gated against finite differences on its own fixture; the composed operator the
method runs, chain included, is certified at the run's own state by this instrument: at one state
``z0`` and a unit direction ``v``, the gradient's Taylor remainder

    r(eps) = || g(z0 + eps v) - g(z0) - eps H v ||

is O(eps^2) (log-log slope 2) when ``H v`` is the Hessian applied to ``v``, and O(eps) (slope 1)
once a term the product is MISSING dominates the second-order one. The criterion is scale-free: no
band is chosen after seeing a number.

**And it carries its own coverage.** The defect it targets is the log10 chain's own curvature
``ln10 · g_I ⊙ v`` dropped by a hand chain rule (``g_I`` the misfit's z-gradient: eq. 7 is quadratic
in ``z``, so the regularization contributes ``T`` and no chain term). The defect's remainder
(``H v − c`` in place of ``H v``) is computed from the same gradients, so every run reports whether
the instrument could have seen that defect at this state: a gate that cannot fail on the defect it
targets is not evidence.

`--invert newton-cg --certify-hessian` runs it; `report` re-reads a banked certification's rows (0
solves).
"""

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from jax.typing import ArrayLike

LN10 = math.log(10.0)
#: The ladder, pre-registered: eps = 2^-k, k = 0..K_MAX, on a unit direction. A first step of length
#: 1 along CG's first direction was accepted at rho 1.000, so the unit scale sits inside the
#: quadratic model's range at the prior.
K_MAX = 4
#: the slope the correct product must reach, and the slope the defect must stay under, on
#: each of the last ``N_PAIRS`` consecutive pairs — O(eps^2) against O(eps)
GREEN_SLOPE = 1.8
DEFECT_SLOPE = 1.3
N_PAIRS = 2
#: the smooth random direction's seed (pre-registered)
SEED = 284


def ladder(k_max: int = K_MAX) -> tuple:
    """``eps = 2^-k`` for ``k = 0..k_max``, largest first.

    Args:
        k_max: The ladder's last exponent.

    Returns:
        The steps ``2^-k``, largest first.
    """
    return tuple(2.0**-k for k in range(k_max + 1))


def chain_term(g_misfit: "np.ndarray", v: "ArrayLike") -> np.ndarray:
    """``ln10 · g_I ⊙ v``: the log10 control's own curvature applied to ``v``.

    Args:
        g_misfit: The misfit's gradient.
        v: The direction.

    Returns:
        ``ln10 g_I v``.
    """
    return LN10 * np.asarray(g_misfit, dtype=np.float64) * np.asarray(v, dtype=np.float64)


def _remainders(g0: "np.ndarray", grads: list, eps: tuple, hv: "np.ndarray") -> np.ndarray:
    """Pure: ``|| g(z0 + eps v) - g(z0) - eps hv ||`` per ``eps``, in the ladder's order.

    Args:
        g0: The gradient at ``z0``.
        grads: The gradients at ``z0 + eps v``, one per ladder point.
        eps: The ladder's steps, largest first.
        hv: The Hessian's product along ``v``.

    Returns:
        The Taylor remainder per ladder point.
    """
    g0 = np.asarray(g0, dtype=np.float64)
    hv = np.asarray(hv, dtype=np.float64)
    return np.array(
        [
            float(np.linalg.norm(np.asarray(g, dtype=np.float64) - g0 - e * hv))
            for g, e in zip(grads, eps)
        ]
    )


def slopes(eps: np.ndarray | tuple, r: "np.ndarray") -> np.ndarray:
    """log-log slope between consecutive ladder points.

    Args:
        eps: The ladder's steps, largest first.
        r: The remainders, in the ladder's order.

    Returns:
        The slope between each consecutive pair.
    """
    eps = np.asarray(eps, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    return np.log(r[:-1] / r[1:]) / np.log(eps[:-1] / eps[1:])


def verdict(
    g0: "np.ndarray",
    grads: list,
    eps: tuple,
    hv: "np.ndarray",
    c: "np.ndarray",
    *,
    hgn: "np.ndarray | None" = None,
    v: "ArrayLike | None" = None,
) -> dict:
    """Pure: the certification of one direction.

    ``hc1``: the product's remainder reaches slope >= ``GREEN_SLOPE`` on each of the last
    ``N_PAIRS`` pairs; ``hc2``, the COVERAGE: the defect's (``hv - c``) remainder stays at slope <=
    ``DEFECT_SLOPE`` on the same pairs. ``hgn`` (Gauss–Newton's product at the same ``(z0, v)``) is
    a reading only.

    Args:
        g0: The gradient at ``z0``.
        grads: The gradients at ``z0 + eps v``, one per ladder point.
        eps: The ladder's steps, largest first.
        hv: The Hessian's product along ``v``.
        c: The log10 chain's own curvature along ``v`` (``chain_term``).
        hgn: Gauss-Newton's product at the same ``(z0, v)``, or None.
        v: The direction.

    Returns:
        The certification's remainders, slopes and verdicts, by name.
    """
    hv = np.asarray(hv, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    r = _remainders(g0, grads, eps, hv)
    r_d = _remainders(g0, grads, eps, hv - c)
    r_0 = _remainders(g0, grads, eps, np.zeros_like(hv))
    s = slopes(eps, r)
    s_d = slopes(eps, r_d)
    out = {
        "eps": [float(e) for e in eps],
        "r": r.tolist(),
        "r_defect": r_d.tolist(),
        "r_first_order": r_0.tolist(),
        "slopes": s.tolist(),
        "slopes_defect": s_d.tolist(),
        "hc1": bool(np.all(s[-N_PAIRS:] >= GREEN_SLOPE)),
        "hc2": bool(np.all(s_d[-N_PAIRS:] <= DEFECT_SLOPE)),
        "hv_norm": float(np.linalg.norm(hv)),
        "chain_norm": float(np.linalg.norm(c)),
        "chain_share": float(np.linalg.norm(c) / max(np.linalg.norm(hv), 1e-300)),
    }
    if hgn is not None:
        hgn = np.asarray(hgn, dtype=np.float64)
        d = hv - hgn
        out.update(
            gn_norm=float(np.linalg.norm(hgn)),
            newton_minus_gn_over_gn=float(np.linalg.norm(d) / max(np.linalg.norm(hgn), 1e-300)),
            chain_over_newton_minus_gn=float(np.linalg.norm(c) / max(np.linalg.norm(d), 1e-300)),
            r_gauss_newton=_remainders(g0, grads, eps, hgn).tolist(),
        )
    if v is not None:
        out.update(split(hv, c, v, hgn=hgn))
    return out


def split(
    hv: "np.ndarray",
    c: "np.ndarray",
    v: "ArrayLike",
    *,
    hgn: "np.ndarray | None" = None,
    u: "ArrayLike | None" = None,
    du: "ArrayLike | None" = None,
) -> dict:
    """Pure: the curvature along ``v``, split.

    ``vᵀH_N v = vᵀH_GN v`` (>= 0 by construction) ``+ vᵀc`` (the log10 chain's own curvature)
    ``+ the rest`` (the forward's second-order term). For a local power law ``u ∝ θ^q`` the chain's
    form is ``(ln10)² r F q`` and the forward's ``(ln10)² r F q(q−1)``, so their RATIO is ``q − 1``
    whatever the residual: the ratio reads the forward's local sensitivity (physics), the magnitude
    reads the residual (progress), reported separately. ``q_eff = ratio + 1``. With the observation
    ``u`` and its tangent ``du`` along ``v``, the per-cell log–log sensitivity is read beside it
    (`_cell_q`).

    Args:
        hv: The Hessian's product along ``v``.
        c: The log10 chain's own curvature along ``v`` (``chain_term``).
        v: The direction.
        hgn: Gauss-Newton's product at the same ``(z0, v)``, or None.
        u: The speed at ``z0``, or None.
        du: The speed's derivative along ``v``, or None.

    Returns:
        The curvature's three forms, their ratio and ``q_eff``, by name.
    """
    hv = np.asarray(hv, dtype=np.float64)
    c = np.asarray(c, dtype=np.float64)
    vv = np.asarray(v, dtype=np.float64).ravel()
    q_n = float(vv @ hv.ravel())
    q_c = float(vv @ c.ravel())
    out = {"q_newton": q_n, "q_chain": q_c}
    if hgn is not None:
        q_gn = float(vv @ np.asarray(hgn, dtype=np.float64).ravel())
        q_f = q_n - q_gn - q_c
        ratio = q_f / q_c if q_c != 0.0 else float("nan")
        out.update(
            q_gauss_newton=q_gn,
            q_forward_second_order=q_f,
            ratio_forward_over_chain=ratio,
            q_eff=ratio + 1.0,
        )
    if u is not None and du is not None:
        out.update(_cell_q(u, du, v))
    return out


def _cell_q(u: "ArrayLike", du: "ArrayLike", v: "ArrayLike") -> dict:
    """The per-cell log-log sensitivity of the speed along a direction.

    Pure: the per-cell log–log sensitivity along ``v``, ``q_i = d ln|u_i| / (ln10 · v_k,i)`` with
    ``k`` the control that dominates the direction at cell ``i`` (friction ``k = 0`` or stiffness
    ``k = 1``), weighted by the direction's energy there (``v_0,i² + v_1,i²``). ``u``, ``du``:
    ``(n_cells, 2)`` observation and its tangent; ``v``: ``(2, n_cells)``. A local reading of a
    non-local response (a Stokes velocity feels its neighbours' controls), so the weighted quantiles
    are the statement, not any one cell.

    Args:
        u: The speed at ``z0``.
        du: The speed's derivative along ``v``.
        v: The direction.

    Returns:
        The weighted percentiles of the per-cell sensitivity, by name.
    """
    u = np.asarray(u, dtype=np.float64)
    du = np.asarray(du, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64).reshape(2, -1)
    s2 = np.sum(u * u, axis=1)
    dln = np.where(s2 > 0.0, np.sum(u * du, axis=1) / np.where(s2 > 0.0, s2, 1.0), 0.0)
    k = (np.abs(v[1]) > np.abs(v[0])).astype(int)
    vk = v[k, np.arange(v.shape[1])]
    w = v[0] ** 2 + v[1] ** 2
    ok = (s2 > 0.0) & (np.abs(vk) > 0.0)
    q = np.where(ok, dln / (LN10 * np.where(ok, vk, 1.0)), np.nan)

    def wq(mask: "np.ndarray") -> list[float]:
        m = mask & ok & np.isfinite(q)
        if not m.any() or w[m].sum() <= 0.0:
            return [float("nan")] * 3
        order = np.argsort(q[m])
        cw = np.cumsum(w[m][order]) / w[m].sum()
        return [float(q[m][order][np.searchsorted(cw, p)]) for p in (0.1, 0.5, 0.9)]

    total = float(w.sum()) or 1.0
    return {
        "cell_q_p10_p50_p90": wq(np.ones_like(ok)),
        "cell_q_friction_p10_p50_p90": wq(k == 0),
        "cell_q_stiffness_p10_p50_p90": wq(k == 1),
        "weight_friction": float(w[k == 0].sum() / total),
        "weight_unresponsive": float(w[ok & (np.abs(q) < 0.1)].sum() / total),
    }


def report_split(rows: dict) -> str:
    """One line per direction: the three curvature forms, the ratio, ``q_eff`` and the cell q.

    Args:
        rows: Each direction's result, by name.

    Returns:
        The report's text.
    """
    lines = []
    for name, r in rows.items():
        if "q_gauss_newton" not in r:
            continue
        cq = r.get("cell_q_p10_p50_p90", [float("nan")] * 3)
        lines.append(
            f"split {name}: q_N {r['q_newton']:+.4e} = GN {r['q_gauss_newton']:+.4e} + chain "
            f"{r['q_chain']:+.4e} + forward {r['q_forward_second_order']:+.4e}  ratio "
            f"{r['ratio_forward_over_chain']:+.3f}  q_eff {r['q_eff']:+.3f}  cell q p10/50/90 "
            f"{cq[0]:+.3f}/{cq[1]:+.3f}/{cq[2]:+.3f}  friction weight "
            f"{r.get('weight_friction', float('nan')):.2f}  unresponsive "
            f"{r.get('weight_unresponsive', float('nan')):.2f}"
        )
    return "\n".join(lines)


def report(rows: dict) -> str:
    """One line per direction and ladder point, the way the row and the driver print it.

    Args:
        rows: Each direction's result, by name.

    Returns:
        The report's text.
    """
    lines = []
    for name, v in rows.items():
        lines.append(
            f"certify {name}: hc1 {v['hc1']} hc2 {v['hc2']}  |Hv| {v['hv_norm']:.4e}  "
            f"|c|/|Hv| {v['chain_share']:.3e}"
            + (
                f"  |Hv-Hgn v|/|Hgn v| {v['newton_minus_gn_over_gn']:.3e}"
                f"  |c|/|(H-Hgn)v| {v['chain_over_newton_minus_gn']:.3e}"
                if "gn_norm" in v
                else ""
            )
        )
        for k, e in enumerate(v["eps"]):
            s = f"{v['slopes'][k - 1]:+.3f}" if k else "     —"
            sd = f"{v['slopes_defect'][k - 1]:+.3f}" if k else "     —"
            lines.append(
                f"  eps {e:.5f}  r {v['r'][k]:.4e} (slope {s})  defect {v['r_defect'][k]:.4e} "
                f"(slope {sd})  first-order {v['r_first_order'][k]:.4e}"
            )
    return "\n".join(lines)
