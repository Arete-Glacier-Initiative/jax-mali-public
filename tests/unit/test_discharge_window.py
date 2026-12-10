"""A discharge window's cost terms, held on a toy set built here.

`observations.split_precision` gives a basin's total and its measured values one precision, and
`observations.window_series_weight` puts a window's per-year values in the fit. The rows hold both
on four basins built from `ROWS`: one row and no balance row, balance rows alone, measured rows and
no balance row, and measured rows beside a balance row. A basin with no balance row costs its rows
independently at their σ, a basin wholly of balance rows costs its total's term alone, and a basin
with both costs its total and its measured rows conditioned on their sum. Over the window, a
zero-mean change costs its deviations at σ per year and a flat change costs the one-entry window
term. 0 solves; each row's negative control is red.
"""

import numpy as np

from jaxmali.inversion import observations as ob

#: Each toy basin's rows: a measured row or a balance row, at its σ. A basin's total is the sum of
#: every row; its measured rows are values of their own only where there are two or more of them.
ROWS: dict[str, tuple[tuple[str, float], ...]] = {
    "one_row": (("measured", 0.8),),
    "balance_only": (("balance", 1.2), ("balance", 1.6)),
    "measured_only": (("measured", 0.5), ("measured", 0.7)),
    "mixed": (("measured", 0.4), ("measured", 0.9), ("measured", 0.3), ("balance", 1.1)),
}
#: The window's per-year entries.
N_YEARS = 7


def _toy_set() -> tuple[np.ndarray, list[dict]]:
    """The toy set's values' σ and each basin's total and measured values.

    Returns:
        The σ ``(n,)`` and the split, one entry per basin of `ROWS`.
    """
    sigma: list[float] = []
    split = []
    for basin, rows in ROWS.items():
        total = len(sigma)
        sigma.append(float(np.sqrt(sum(s**2 for _, s in rows))))
        measured = [s for kind, s in rows if kind == "measured"]
        index = list(range(len(sigma), len(sigma) + len(measured))) if len(measured) > 1 else []
        sigma.extend(measured if index else [])
        split.append({"basin": basin, "total": total, "measured": index})
    return np.asarray(sigma), split


def _basin_residual(
    entry: dict, sigma: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, float]:
    """One basin's residual over the set, and the cost the split's form gives it.

    Args:
        entry: The basin's split entry.
        sigma: The set's σ.
        rng: The row's generator.

    Returns:
        The residual ``(n,)``, zero off the basin, and its cost: the rows independent where the
        basin has no balance row, the total's term alone where it has no measured value, and
        otherwise the total's term plus the measured rows conditioned on their sum.
    """
    rows = ROWS[entry["basin"]]
    z = rng.normal(size=len(rows))
    row_sigma = np.array([s for _, s in rows])
    is_measured = np.array([kind == "measured" for kind, _ in rows])
    r = np.zeros(sigma.size)
    r[entry["total"]] = z.sum()
    if entry["measured"]:
        r[entry["measured"]] = z[is_measured]
    if is_measured.all():
        return r, float(np.sum(z**2 / row_sigma**2))
    s_total = z.sum() ** 2 / sigma[entry["total"]] ** 2
    if not entry["measured"]:
        return r, float(s_total)
    zm, vm = z[is_measured], row_sigma[is_measured] ** 2
    return r, float(s_total + np.sum(zm**2 / vm) - zm.sum() ** 2 / vm.sum())


def _split_defects(precision: np.ndarray, sigma: np.ndarray, split: list) -> list[str]:
    """Where a precision over the toy set misses the split's costs.

    Each basin alone, and all four together (the basins independent), on three draws, at 1e-12.

    Args:
        precision: The precision ``(n, n)`` under test.
        sigma: The set's σ.
        split: The set's split.

    Returns:
        One line per miss, led by the basin's name.
    """
    rng = np.random.default_rng(6)
    out = []
    for _ in range(3):
        drawn = [(e["basin"], *_basin_residual(e, sigma, rng)) for e in split]
        every = np.sum([r for _, r, _ in drawn], axis=0)
        drawn.append(("all", every, float(np.sum([w for _, _, w in drawn]))))
        for basin, r, want in drawn:
            got = float(r @ precision @ r)
            if abs(got / want - 1.0) > 1e-12:
                out.append(f"{basin}: {got!r} against {want!r}")
    return out


def _unconditioned(sigma: np.ndarray, split: list) -> np.ndarray:
    """The split's precision with its measured rows not conditioned on their sum.

    The defect the split row targets: a basin's measured sum is counted in its total's term and
    again in its rows'.

    Args:
        sigma: The set's σ.
        split: The set's split.

    Returns:
        The precision ``(n, n)``.
    """
    p = np.zeros((sigma.size, sigma.size))
    for e in split:
        p[e["total"], e["total"]] += 1.0 / sigma[e["total"]] ** 2
        p[e["measured"], e["measured"]] += 1.0 / sigma[e["measured"]] ** 2
    return p


def test_a_SPLIT_basin_with_no_balance_costs_its_rows_and_a_balance_basin_its_total_alone() -> None:
    """A basin with no balance row costs its rows, and one wholly of balance rows its total alone.

    On the toy set: the one-row basin costs its row at its σ, the measured-only basin its two rows
    independently, the balance-only basin its total's term alone, and the mixed basin its total's
    term plus its measured rows conditioned on their sum; all four together cost the sum (1e-12).
    Negative control: the measured rows not conditioned on their sum (`_unconditioned`) misses the
    measured-only and mixed basins and no other.
    """
    sigma, split = _toy_set()
    precision = ob.split_precision(sigma, split)
    assert [e["measured"] for e in split] == [[], [], [3, 4], [6, 7, 8]], split
    assert _split_defects(precision, sigma, split) == []
    # Negative control
    bad = _unconditioned(sigma, split)
    assert not np.allclose(bad, precision), "the control's precision is the split's"
    missed = {d.split(":")[0] for d in _split_defects(bad, sigma, split)}
    assert missed == {"measured_only", "mixed", "all"}, missed


def _series_defects(weight: np.ndarray, lam: np.ndarray) -> list[str]:
    """Where a time weight misses the series's costs over the toy set's values.

    The precision is ``weight ⊗ lam``, entry-major. On every value, a zero-mean change (a trend
    ``t − t̄``, and the last entry minus the first) must cost ``d · d`` times the value's one-entry
    precision, and a flat change the one-entry precision itself (1e-12).

    Args:
        weight: The time weight ``(N_YEARS, N_YEARS)`` under test.
        lam: The one-entry precision over the values.

    Returns:
        One line per miss, naming the value and the change.
    """
    p = np.kron(weight, lam)
    t = np.arange(N_YEARS, dtype=float)
    shapes = {
        "trend": t - t.mean(),
        "last − first": np.r_[-1.0, np.zeros(N_YEARS - 2), 1.0],
        "flat": np.ones(N_YEARS),
    }
    out = []
    for v in range(lam.shape[0]):
        for name, d in shapes.items():
            x = np.kron(d, np.eye(lam.shape[0])[v])
            want = (1.0 if name == "flat" else float(d @ d)) * lam[v, v]
            got = float(x @ p @ x)
            if abs(got / want - 1.0) > 1e-12:
                out.append(f"value {v}, {name}: {got!r} against {want!r}")
    return out


def test_a_SERIES_zero_mean_change_costs_its_deviations_and_a_flat_one_the_window_term() -> None:
    """A zero-mean change costs its deviations at σ per year, and a flat change the window term.

    The time series in the fit, on every basin total and measured value of the toy set: under
    ``window_series_weight ⊗ Λ``, ``Λ`` the split's one-entry precision, a zero-mean change over the
    window costs ``Σ_t d_t²`` times the value's precision, and a flat change the one-entry term; a
    total's precision is ``1 / σ²``. Negative control: the window's one-entry form (the window mean
    at σ) costs every zero-mean change 0, so it misses each value's two zero-mean changes and no
    flat one.
    """
    sigma, split = _toy_set()
    lam = ob.split_precision(sigma, split)
    for e in split:
        assert abs(lam[e["total"], e["total"]] * sigma[e["total"]] ** 2 - 1.0) < 1e-12, e
    assert _series_defects(ob.window_series_weight(N_YEARS), lam) == []
    # Negative control
    one_entry = np.full((N_YEARS, N_YEARS), 1.0 / N_YEARS**2)
    missed = _series_defects(one_entry, lam)
    assert len(missed) == 2 * sigma.size and not any("flat" in m for m in missed), missed
