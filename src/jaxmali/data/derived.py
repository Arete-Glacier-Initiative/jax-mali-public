"""Observation sets formed from others: the derived forms a comparison or a prior reads.

A rate set's change at instants (`change_from_rates`) and over its windows (`change_over_windows`),
a level series' rates (`rates_from_levels`) and its change since a reference epoch
(`change_since`), a monthly set's window means (`window_means`), the start surface's prior staged
from the products that carried it back (`carried_back_surface`), and a velocity set screened of its
single-epoch spikes (`screen_spikes`). Each takes `observations.ObservationSet` and returns one, its
error terms carried by the rule each states.
"""

from __future__ import annotations

import dataclasses
import types
from typing import TYPE_CHECKING, cast

import numpy as np

from jaxmali.data.grids import Epoch
from jaxmali.data.observations import ObservationSet

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt


# ---- derived sets: a rate series to a change target; monthly sets to window means --------------
def _interp_columns(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """``np.interp(x, xp, fp[:, c])`` for every column ``c`` at once, in numpy's own arithmetic.

    At ``xp[j] <= x < xp[j + 1]`` the slope ``(fp[j+1] − fp[j]) / (xp[j+1] − xp[j])`` times
    ``x − xp[j]`` plus ``fp[j]``, a knot's own value at a knot, the last value at or past the end
    (``x`` never precedes ``xp[0]`` here). So it is the per-column loop's bits, on ``(len(x), n)``.

    Args:
        x: The points.
        xp: The knots, ascending.
        fp: ``(len(xp), n)``, the values at the knots.

    Returns:
        ``(len(x), n)``, the interpolated values.
    """
    j = np.clip(np.searchsorted(xp, x, side="right") - 1, 0, len(xp) - 2)
    out = np.empty((len(x), fp.shape[1]))
    for k, (xk, jk) in enumerate(zip(x, j)):
        if xk >= xp[-1]:
            out[k] = fp[-1]
        elif xk == xp[jk]:
            out[k] = fp[jk]
        else:
            out[k] = (fp[jk + 1] - fp[jk]) / (xp[jk + 1] - xp[jk]) * (xk - xp[jk]) + fp[jk]
    return out


def _rate_integral(
    tc: np.ndarray, r: np.ndarray, s: np.ndarray, ok: np.ndarray, inst: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The change since the start at each instant, the trapezoid on a rate curve's samples.

    Args:
        tc: The samples' times [years from the case start], ascending.
        r: ``(len(tc), n_cells)``, the rates.
        s: ``(len(tc), n_cells)``, the rates' errors.
        ok: ``(len(tc), n_cells)``, where a sample is valid.
        inst: The instants [years from the case start].

    Returns:
        The changes, their errors (each accumulated as fully correlated, ``∫ σ_r dt``) and where
        each is valid: every sample the integral touches valid, and the error positive; each
        ``(len(inst), n_cells)``.

    Raises:
        ValueError: An instant leaves the samples' span, or the samples start after the case start.
    """
    inst = np.asarray(inst, float)
    if inst.min() < tc[0] - 1e-9 or inst.max() > tc[-1] + 1e-9:
        raise ValueError(f"instants {inst} leave the rate samples' span [{tc[0]}, {tc[-1]}]")
    if tc[0] > 0.0 + 1e-9:
        raise ValueError(f"the rate samples start at {tc[0]} years, after the case start")
    vals, sig, val = [], [], []
    for t in inst:
        # nodes: the case start, every sample centre inside (0, t), and t, each with r and σ
        # linearly interpolated from the samples
        knots = np.concatenate([[0.0], tc[(tc > 0.0) & (tc < t)], [t]])
        # the samples the integral touches: from the last at or before the start to the first at
        # or after t (the linear interpolation's brackets at the two ends)
        i0 = max(int(np.searchsorted(tc, 0.0, side="right")) - 1, 0)
        i1 = min(int(np.searchsorted(tc, t, side="left")), len(tc) - 1)
        used = slice(i0, i1 + 1)
        ri = _interp_columns(knots, tc, r)
        si = _interp_columns(knots, tc, s)
        w = np.diff(knots)[:, None]
        vals.append(np.sum(0.5 * (ri[1:] + ri[:-1]) * w, axis=0))
        sig.append(np.sum(0.5 * (si[1:] + si[:-1]) * w, axis=0))
        val.append(np.all(ok[used], axis=0))
    valid = np.asarray(val)
    sig_a = np.asarray(sig)
    valid &= sig_a > 0.0
    return np.asarray(vals), sig_a, valid


def change_from_rates(
    rates: ObservationSet, instants: npt.ArrayLike, *, name: str = ""
) -> ObservationSet:
    """A ``surface_elevation_change`` set at ``instants`` from a rate set sampling a smooth curve.

    The ``surface_elevation_rate`` set's epochs sample a smooth rate curve r(t) at their centres:
    ``Δs(t) = ∫_{start}^{t} r dt`` by the trapezoid on the samples (linear between centres), and the
    error accumulated as fully correlated, ``∫ σ_r dt``: neighbouring samples of a smooth curve are
    not independent. A cell is valid at an instant only where every sample the integral touches is
    valid.

    Args:
        rates: The rate set.
        instants: Whole or fractional years from the case start.
        name: The new set's name (empty: the rate set's, with ``_change``).

    Returns:
        The change set.

    Raises:
        ValueError: ``rates`` is not a rate set.
    """
    if rates.quantity != "surface_elevation_rate":
        raise ValueError(f"{rates.name}: {rates.quantity} is not a rate set")
    tc = np.asarray([e.centre for e in rates.epochs], float) - rates.case_start_year
    order = np.argsort(tc)
    tc = tc[order]
    r = rates.values[0][order]
    s = rates.sigma[0][order]
    ok = rates.valid[order]
    inst = np.asarray(instants, float)
    vals, sig_a, valid = _rate_integral(tc, r, s, ok, inst)
    y0 = rates.case_start_year
    eps = tuple(Epoch(y0, y0 + float(t), f"{y0 + float(t):g}") for t in inst)
    src = {
        **rates.source,
        "derived": f"change_from_rates({rates.name}): trapezoid on r(t), σ fully correlated",
    }
    return ObservationSet(
        name=name or f"{rates.name}_change",
        quantity="surface_elevation_change",
        values=np.where(valid, np.asarray(vals), 0.0)[None],
        sigma_terms={"formal": np.where(valid, sig_a, 1.0)[None]},
        valid=valid,
        epochs=eps,
        operator="change",
        instants=inst,
        case_start_year=rates.case_start_year,
        cell_area=rates.cell_area,
        source=src,
        footprint=rates.footprint,
    )


def rates_from_levels(
    levels: ObservationSet, windows: list[Epoch], *, min_count: int, name: str = ""
) -> ObservationSet:
    """A ``surface_elevation_rate`` set from a level series: its weighted slope per window.

    A level series is monthly elevations, or an anomaly: the slope is the same. Per window and cell
    the slope fits the valid levels whose epoch centre falls in it (weights ``1/σ²``), its error
    ``sqrt(1 / Σ w (t − t̄_w)²)``: independent epochs, the product's σ as stated. Valid where at
    least ``min_count`` levels are and they span at least half the window (the caller's declared
    rule; a slope from levels bunched at one end is a different estimand). An assessment's tool: a
    staged target is the levels themselves, and a rate of them is the same data.

    Args:
        levels: The level series.
        windows: The windows, each a rate epoch.
        min_count: The fewest valid levels a window's slope needs.
        name: The new set's name (empty: the level set's, with ``_rate``).

    Returns:
        The rate set.
    """
    lv = _level_series(levels)
    for w in windows:
        k = np.nonzero((lv.t >= w.start) & (lv.t < w.end))[0]
        ok = levels.valid[k]
        wt = np.where(ok, 1.0 / lv.sig[k] ** 2, 0.0)
        sw = wt.sum(axis=0)
        tk = lv.t[k][:, None]
        tbar = np.where(sw > 0, (wt * tk).sum(axis=0) / np.where(sw > 0, sw, 1.0), 0.0)
        dt = tk - tbar[None]
        sxx = (wt * dt**2).sum(axis=0)
        sxy = (wt * dt * np.where(ok, levels.values[0][k], 0.0)).sum(axis=0)
        tt = np.where(ok, tk, np.nan)
        span = np.nanmax(tt, axis=0, initial=-np.inf) - np.nanmin(tt, axis=0, initial=np.inf)
        good = (ok.sum(axis=0) >= min_count) & (span >= 0.5 * (w.end - w.start)) & (sxx > 0)
        lv.out_v.append(np.where(good, sxy / np.where(good, sxx, 1.0), 0.0))
        lv.out_s.append(np.where(good, np.sqrt(1.0 / np.where(good, sxx, 1.0)), 1.0))
        lv.out_ok.append(good)
    src = {
        **levels.source,
        "derived": f"rates_from_levels({levels.name}, min_count={min_count}): WLS slope, "
        "w = 1/σ², σ_slope = sqrt(1/Σw(t-t̄)²), span ≥ half the window",
    }
    return ObservationSet(
        name=name or f"{levels.name}_rate",
        quantity="surface_elevation_rate",
        values=np.asarray(lv.out_v)[None],
        sigma_terms={"formal": np.asarray(lv.out_s)[None]},
        valid=np.asarray(lv.out_ok),
        epochs=tuple(windows),
        operator="rate",
        instants=np.full(len(windows), np.nan),
        case_start_year=levels.case_start_year,
        cell_area=levels.cell_area,
        source=src,
        footprint=levels.footprint,
    )


def _level_series(levels: ObservationSet) -> types.SimpleNamespace:
    """A level series' epoch centres and first-component errors, and empty accumulators.

    Args:
        levels: The level series.

    Returns:
        ``t`` the epochs' centres, ``sig`` the errors, and the slope, error and validity
        accumulators ``out_v``, ``out_s`` and ``out_ok``.

    Raises:
        ValueError: ``levels`` is not a level series.
    """
    if levels.quantity not in ("surface_elevation", "surface_elevation_anomaly"):
        raise ValueError(f"{levels.name}: {levels.quantity} is not a level series")
    t = np.asarray([e.centre for e in levels.epochs], float)
    sig = levels.sigma[0]
    out_v, out_s, out_ok = cast(
        "tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]", ([], [], [])
    )
    return types.SimpleNamespace(out_ok=out_ok, out_s=out_s, out_v=out_v, sig=sig, t=t)


def window_means(
    monthly: ObservationSet, windows: list[Epoch], *, min_count: int, name: str = ""
) -> ObservationSet:
    """A ``window_mean`` set from a monthly one: per window, the mean of its valid months.

    Per window, the mean of the months whose centre falls in it and that are valid at the cell,
    valid where at least ``min_count`` are (the caller's declared rule: ``min_count`` = the number
    of months in the window is "complete windows only", the threshold-free choice); the error of the
    mean taken over independent months, ``sqrt(Σ σ_m²) / n``. How an averaging period should enter a
    cost's error and weight is not settled here: this is the comparison's rule.

    Args:
        monthly: The monthly set.
        windows: The windows.
        min_count: The fewest valid months a window's mean needs.
        name: The new set's name (empty: the monthly set's, with ``_window_mean``).

    Returns:
        The window-mean set.
    """
    centres = np.asarray([e.centre for e in monthly.epochs], float)
    sig = monthly.sigma
    out_v, out_s, out_ok, out_n = [], [], [], []
    for w in windows:
        k = np.nonzero((centres >= w.start) & (centres < w.end))[0]
        ok = monthly.valid[k]
        n = ok.sum(axis=0)
        num = np.where(ok[None], monthly.values[:, k], 0.0).sum(axis=1)
        var = np.where(ok[None], sig[:, k] ** 2, 0.0).sum(axis=1)
        good = n >= min_count
        out_v.append(np.where(good, num / np.maximum(n, 1), 0.0))
        out_s.append(np.where(good, np.sqrt(var) / np.maximum(n, 1), 1.0))
        out_ok.append(good)
        out_n.append(n)
    src = {
        **monthly.source,
        "derived": f"window_means({monthly.name}, min_count={min_count}): mean of valid months, "
        "σ = sqrt(Σσ²)/n (independent months)",
        "months_per_window": [
            int(len(np.nonzero((centres >= w.start) & (centres < w.end))[0])) for w in windows
        ],
    }
    return ObservationSet(
        name=name or f"{monthly.name}_window_mean",
        quantity=monthly.quantity,
        values=np.stack(out_v, axis=1),
        sigma_terms={"formal": np.stack(out_s, axis=1)},
        valid=np.asarray(out_ok),
        epochs=tuple(windows),
        operator="window_mean",
        instants=np.asarray([w.centre - monthly.case_start_year for w in windows], float),
        case_start_year=monthly.case_start_year,
        cell_area=monthly.cell_area,
        source=src,
        footprint=monthly.footprint,
    )


#: The reference level's error in a change since it, a declared option of `change_since`: ``none``
#: (each entry its own stated error only, the first form) or ``shared``, the level's own error, the
#: window mean's of independent values (`window_means`' rule, ``√Σσ² / n``), one draw per value
#: carried into every later entry (a ``shared`` term, so the value's covariance is
#: ``D + σ_ref² 11ᵀ``)
REFERENCE_ERRORS: tuple[str, ...] = ("none", "shared")


def change_since(
    levels: ObservationSet,
    t_ref: float,
    *,
    min_count: Callable[[int], int],
    kept: tuple[float, int],
    reference_error: str = "none",
) -> ObservationSet:
    """A level or anomaly series as the change since a reference epoch.

    The value's form as a change since a reference epoch (the change since the walk's start, or
    since the product's own first epoch): the series less its level at ``t_ref``, a
    ``surface_elevation_anomaly`` set whose ``reference_year`` is ``t_ref``. The level is the mean
    of the series' valid values over ``[t_ref − ½, t_ref + ½)`` at the cell, valid where at least
    ``min_count(m)`` of the window's ``m`` epochs are. An entry is valid where it and the level are;
    each error term as stated. ``reference_error`` (`REFERENCE_ERRORS`): ``none`` adds nothing for
    the level's own error; ``shared`` adds it as a ``reference`` term, one draw per value shared by
    every entry of it.

    Args:
        levels: The level or anomaly series.
        t_ref: The reference epoch [year].
        min_count: The fewest valid epochs the level needs, of the window's ``m``: ``min_count(m)``.
        kept: ``(keep_from, case_start_year)``: the first epoch kept [year], and the case's start
            year the instants count from.
        reference_error: One of `REFERENCE_ERRORS`.

    Returns:
        The anomaly set.

    Raises:
        ValueError: ``levels`` is not a level series, or ``reference_error`` is not one of
            `REFERENCE_ERRORS`.
    """
    keep_from, case_start_year = kept
    if levels.quantity not in ("surface_elevation", "surface_elevation_anomaly"):
        raise ValueError(f"{levels.name}: {levels.quantity} is not a level series")
    if reference_error not in REFERENCE_ERRORS:
        raise ValueError(f"reference_error {reference_error!r}: one of {REFERENCE_ERRORS}")
    c = np.asarray([e.centre for e in levels.epochs])
    win = (c >= t_ref - 0.5) & (c < t_ref + 0.5)
    m = int(win.sum())
    v = np.where(levels.valid[win], levels.values[0][win], np.nan)
    n = np.isfinite(v).sum(0)
    lev = np.where(
        n >= min_count(m), np.nansum(np.where(np.isfinite(v), v, 0.0), 0) / np.maximum(n, 1), np.nan
    )
    k = np.flatnonzero(np.asarray([e.start for e in levels.epochs]) >= keep_from - 1e-6)
    ok = levels.valid[k] & np.isfinite(lev)[None]
    vals = np.where(ok, levels.values[0][k] - np.where(np.isfinite(lev), lev, 0.0)[None], 0.0)[None]
    src = {
        **levels.source,
        "reference_year": str(float(t_ref)),
        "reference_rule": (
            f"the product's level at {t_ref}: its mean over [{t_ref - 0.5}, {t_ref + 0.5}) at "
            f"the cell, at least {min_count(m)} of {m} epochs"
        ),
        "reference_cells": int(np.isfinite(lev).sum()),
    }
    terms = {kk: np.where(ok[None], s[:, k], 1.0) for kk, s in levels.sigma_terms.items()}
    shared: tuple[str, ...] = ()
    if reference_error == "shared":
        s_ref = _reference_sigma(levels, win, n)
        terms["reference"] = np.where(ok[None], s_ref[None, None], 1.0)
        shared = ("reference",)
        src["reference_error"] = (
            "shared: the level's own error, sqrt(sum sigma^2)/n over its window's values "
            "(window_means' rule), one draw per value in every later entry"
        )
    return dataclasses.replace(
        levels,
        name=levels.name,
        quantity="surface_elevation_anomaly",
        values=vals,
        sigma_terms=terms,
        valid=ok,
        epochs=tuple(levels.epochs[i] for i in k),
        instants=np.asarray([levels.epochs[i].start - case_start_year for i in k]),
        case_start_year=case_start_year,
        source=src,
        shared=shared,
    )


def _reference_sigma(levels: ObservationSet, win: np.ndarray, n: np.ndarray) -> np.ndarray:
    """The reference level's error: the window mean's of its independent values, ``√Σσ² / n``.

    Args:
        levels: The level series.
        win: The epochs in the level's window.
        n: Each cell's count of valid epochs in it.

    Returns:
        The level's error per cell.
    """
    sg = np.where(levels.valid[win], levels.sigma[0][win], 0.0)
    s_ref = np.sqrt(np.sum(sg**2, 0)) / np.maximum(n, 1)
    return s_ref


def change_over_windows(rates: ObservationSet, *, name: str = "") -> ObservationSet:
    """A rate set as the change over each window: its values and errors times the window's length.

    The value's form as a change over each window (a product's multi-year rates, each applied as the
    change over its window): a ``surface_elevation_change`` set whose model value is the change
    between the window's ends.

    Args:
        rates: The rate set.
        name: The new set's name (empty: the rate set's, with ``_window_change``).

    Returns:
        The change set.

    Raises:
        ValueError: ``rates`` is not a rate set.
    """
    if rates.quantity != "surface_elevation_rate":
        raise ValueError(f"{rates.name}: {rates.quantity} is not a rate set")
    span = np.asarray([e.end - e.start for e in rates.epochs])
    return dataclasses.replace(
        rates,
        name=name or rates.name,
        quantity="surface_elevation_change",
        operator="change",
        values=np.where(rates.valid[None], rates.values * span[None, :, None], 0.0),
        sigma_terms={
            k: np.where(rates.valid[None], s * span[None, :, None], 1.0)
            for k, s in rates.sigma_terms.items()
        },
        instants=np.asarray([e.end - rates.case_start_year for e in rates.epochs]),
        source={
            **rates.source,
            "derived": "the rate x its window's length: the change over each window, sigma x the "
            "length (the e3b-form addendum: each 5-year rate applied as the change over its "
            "window)",
        },
    )


#: The single-epoch spike: a velocity value's speed against the same value's nearest valid epochs
#: before and after, an excursion and back. No glacier's annual speed triples and returns, and
#: 1,000 m/yr is two orders above a velocity product's stated error. A change that persists has a
#: fast neighbour and is kept (a rule against the median of the other epochs would screen a
#: sustained speed-up)
SPIKE_RATIO = 3.0
SPIKE_EXCESS = 1000.0  # m/yr


def carried_back_surface(
    start: tuple[npt.ArrayLike, npt.ArrayLike],
    sets: dict,
    *,
    places: tuple[tuple, tuple],
    constants: tuple[float, float, float, float],
    carried_floating: npt.ArrayLike | None = None,
) -> dict:
    """The start surface's prior, staged: a carried-back surface at its error, with its shares.

    The start-surface control's prior is a carried-back surface at its measured error, and the
    products' shared errors enter as shared. The case's start, ``thickness`` and ``bed``, has the
    carried-back surface as its surface: ``b + H`` grounded, ``(1 − ρi/ρw) H`` where it floats
    (MALI's flotation criterion, grounded iff ``ρi H > −ρw b``), 0 off the ice.

    The error is three named terms per iced cell [m]: ``rema`` (the surface elevation model's
    processing spread), ``firn`` (the firn models' spread) and ``carry``, the carry-back's, read
    from the product that carried the surface there:

    * the grounded place's ``(set, start_label, from_label)``: the difference of two entries of one
      value, ``h(start) − h(from)``. The set's ``shared`` draw is in both and cancels, and each
      entry's own draws stay, so σ_carry is the hypot of the two entries' own σ.
    * the floating place's ``(set, from_label)``: the set's anomaly at ``from`` (from the set's own
      reference), subtracted. σ_carry is that entry's total, its shared draw included.

    A cell of the place with no value valid at those entries takes the place's median carry (the
    carry-back filled it), and it shares nothing. The place is where the carry-back took each
    product: ``carried_floating`` (the cells it carried by the floating product, by the carry's own
    flotation of the source case), else the start's floating cells.

    The shares, one per product: the prior's error at a value's cell and the product's entries draw
    from the same errors. ``share_<set>_own`` ``(n_epochs, n_values)`` is the covariance [m²] with
    each entry's own draws: +σ_own² at ``start`` and −σ_own² at ``from`` grounded, −σ_own² at
    ``from`` floating. ``share_<set>_shared`` ``(n_values,)`` is the covariance with the set's
    shared draw: −σ_shared² floating, where the reference enters the subtracted anomaly with the
    opposite sign. ``share_<set>_labels`` holds the set's epoch labels and ``share_<set>_cells``
    each value's cell, which the cost checks against the fitted set's. A share is read at its
    value's cell, so each value must hold one cell and each cell at most one value.

    Args:
        start: ``(thickness, bed)``: the case's start thickness and bed [m].
        sets: The products, by set name.
        places: ``(grounded, floating)``: each place's product and entries, as above.
        constants: ``(sigma_rema, sigma_firn, rho_ice, rho_ocean)``: the elevation model's and the
            firn models' spreads [m], and the ice and ocean densities flotation is read with [kg
            m⁻³].
        carried_floating: The cells the carry-back carried by the floating product (None: the
            start's floating cells).

    Returns:
        The inputs a start-surface prior reads: ``surface``, ``surface_sigma`` (1.0 off the ice),
        each term as ``surface_sigma_<term>``, ``share_sets`` and each share's arrays.

    Raises:
        ValueError: The two places name one product.
    """
    thickness, bed = start
    grounded, floating = places
    sigma_rema, sigma_firn, rho_ice, rho_ocean = constants
    geo = _start_geometry(bed, rho_ice, rho_ocean, thickness)
    if grounded[0] == floating[0]:
        raise ValueError(f"{grounded[0]}: one product per place, so one share per set")
    out: dict = {
        "surface": np.where(geo.flo, (1.0 - geo.r) * geo.h, np.where(geo.iced, geo.b + geo.h, 0.0))
    }
    c_flo = geo.flo if carried_floating is None else geo.iced & np.asarray(carried_floating, bool)
    carry = np.full(geo.h.size, np.nan)
    names = []
    for place, spec in ((geo.iced & ~c_flo, grounded), (c_flo, floating)):
        prod = _place_product(place, sets, spec)
        _carry_place(carry, out, place, spec, prod)
        names.append(prod.name)
    terms = {
        "rema": np.where(geo.iced, float(sigma_rema), 0.0),
        "carry": np.where(geo.iced, carry, 0.0),
        "firn": np.where(geo.iced, float(sigma_firn), 0.0),
    }
    out["surface_sigma"] = np.where(
        geo.iced, np.sqrt(sum(np.square(s) for s in terms.values())), 1.0
    )
    out.update({f"surface_sigma_{k}": v for k, v in terms.items()})
    out["share_sets"] = np.asarray(names)
    return out


def _carry_place(
    carry: np.ndarray, out: dict, place: np.ndarray, spec: tuple, prod: types.SimpleNamespace
) -> None:
    """One place's carry: its σ on the cells it carried, its median elsewhere, and its shares.

    Args:
        carry: The carry's σ per cell [m], filled here at the place.
        out: The staged arrays, given the product's shares here.
        place: The place's cells.
        spec: The place's product and entries.
        prod: The product's read (`_place_product`).

    Raises:
        ValueError: The place names other than two or three entries, or no value of it carries the
            surface.
    """
    shv = np.zeros(prod.n_v)
    valid = np.asarray(prod.obs.valid, bool)
    if len(spec) == 3:
        k0, k1 = prod.labels.index(str(spec[1])), prod.labels.index(str(spec[2]))
        ok = prod.on & valid[k0] & valid[k1]
        c2 = prod.s_own2[k0] + prod.s_own2[k1]
        prod.own[k0] = np.where(ok, prod.s_own2[k0], 0.0)
        prod.own[k1] = np.where(ok, -prod.s_own2[k1], 0.0)
    elif len(spec) == 2:
        k1 = prod.labels.index(str(spec[1]))
        ok = prod.on & valid[k1]
        c2 = prod.s_own2[k1] + prod.s_sh2[k1]
        prod.own[k1] = np.where(ok, -prod.s_own2[k1], 0.0)
        shv = np.where(ok, -prod.s_sh2[k1], 0.0)
    else:
        raise ValueError(f"{prod.name}: (set, start, from) for a difference, (set, from) else")
    carry[prod.cell_of[ok]] = np.sqrt(c2[ok])
    if not (place & np.isfinite(carry)).any():
        raise ValueError(f"{prod.name}: no value of its place carries the surface")
    carry[place & ~np.isfinite(carry)] = np.median(carry[place & np.isfinite(carry)])
    out[f"share_{prod.name}_own"] = prod.own
    out[f"share_{prod.name}_shared"] = shv
    out[f"share_{prod.name}_labels"] = np.asarray(prod.labels)
    out[f"share_{prod.name}_cells"] = prod.cell_of


def _start_geometry(
    bed: npt.ArrayLike, rho_ice: float, rho_ocean: float, thickness: npt.ArrayLike
) -> types.SimpleNamespace:
    """The start's thickness and bed as arrays, its iced and floating cells, and ``ρi/ρw``.

    Args:
        bed: The bed [m].
        rho_ice: The ice density [kg m⁻³].
        rho_ocean: The ocean density [kg m⁻³].
        thickness: The thickness [m].

    Returns:
        ``h`` and ``b``, ``r`` the density ratio, and the ``iced`` and floating (``flo``) cells.
    """
    h = np.asarray(thickness, float)
    b = np.asarray(bed, float)
    r = float(rho_ice) / float(rho_ocean)
    iced = h > 0.0
    flo = iced & (r * h <= -b)
    return types.SimpleNamespace(b=b, flo=flo, h=h, iced=iced, r=r)


def _place_product(place: np.ndarray, sets: dict, spec: tuple) -> types.SimpleNamespace:
    """A place's product: its set, epoch labels, each value's cell and its own and shared variances.

    Args:
        place: The place's cells.
        sets: The products, by set name.
        spec: The place's product and entries.

    Returns:
        The set's ``name`` and set ``obs``, its ``labels``, value count ``n_v``, each value's cell
        ``cell_of``, whether each value is on the place (``on``), the own and shared variances of
        each entry (``s_own2``, ``s_sh2``) and the own shares to fill (``own``).

    Raises:
        ValueError: A value holds other than one cell, or a cell more than one value.
    """
    name = str(spec[0])
    obs = sets[name]
    labels = [e.label for e in obs.epochs]
    n_v = int(obs.values.shape[-1])
    if obs.footprint is None:
        cell_of = np.arange(n_v)
    else:
        fp = obs.footprint
        if (np.bincount(np.asarray(fp.row), minlength=fp.n_values) != 1).any():
            raise ValueError(f"{name}: a share is read at its value's cell, one per value")
        cell_of = np.zeros(n_v, int)
        cell_of[np.asarray(fp.row)] = np.asarray(fp.cell)
    if np.unique(cell_of).size != cell_of.size or cell_of.size != n_v:
        raise ValueError(f"{name}: a cell holds more than one value")
    own_names = [k for k in obs.sigma_terms if k not in obs.shared]
    s_own2 = sum(np.square(np.asarray(obs.sigma_terms[k], float)[0]) for k in own_names)
    s_sh2 = sum(np.square(np.asarray(obs.sigma_terms[k], float)[0]) for k in obs.shared)
    s_sh2 = np.zeros_like(s_own2) if not obs.shared else s_sh2
    on = place[cell_of]
    own = np.zeros_like(s_own2)
    return types.SimpleNamespace(
        cell_of=cell_of,
        labels=labels,
        n_v=n_v,
        name=name,
        obs=obs,
        on=on,
        own=own,
        s_own2=s_own2,
        s_sh2=s_sh2,
    )


def screen_spikes(
    obs: ObservationSet, *, ratio: float = SPIKE_RATIO, excess: float = SPIKE_EXCESS
) -> tuple[ObservationSet, dict]:
    """A velocity set without its single-epoch spikes, and the census of what was screened.

    A filtered value is a finding: every one is listed. A value-epoch is a spike when its speed
    exceeds ``ratio`` × the larger speed of the same value's nearest valid epochs before and after
    it and that speed by more than ``excess`` [m/yr]. A value-epoch without a valid epoch on each
    side is kept: a step and a spike cannot be told apart there. The screened entries leave
    ``valid`` (`ObservationSet.where`'s convention); the rule and the count are added to ``source``.

    Args:
        obs: The velocity set.
        ratio: The spike's least ratio to its neighbours' larger speed.
        excess: The spike's least excess over that speed [m/yr].

    Returns:
        The screened set, and the census: the rule and each screened value-epoch.

    Raises:
        ValueError: ``obs`` is not a velocity set.
    """
    if obs.quantity != "surface_velocity":
        raise ValueError(f"{obs.name}: {obs.quantity} is not a velocity set")
    sp = np.where(obs.valid, np.hypot(obs.values[0], obs.values[1]), np.nan)
    n_e = sp.shape[0]
    # each value-epoch's nearest valid epoch before and after (forward / backward fill)
    before = np.full(sp.shape, np.nan)
    after = np.full(sp.shape, np.nan)
    for e in range(1, n_e):
        before[e] = np.where(np.isfinite(sp[e - 1]), sp[e - 1], before[e - 1])
    for e in range(n_e - 2, -1, -1):
        after[e] = np.where(np.isfinite(sp[e + 1]), sp[e + 1], after[e + 1])
    nb = np.fmax(before, after)
    with np.errstate(invalid="ignore"):
        spike = (
            obs.valid
            & np.isfinite(before)
            & np.isfinite(after)
            & (sp > ratio * nb)
            & (sp - nb > excess)
        )
    rule = (
        f"a value-epoch whose speed exceeds {ratio:g} x the larger of the value's nearest valid "
        f"epochs before and after, and that speed by more than {excess:g} m/yr"
    )
    listed = [
        {
            "epoch": obs.epochs[int(e)].label,
            "value": int(c),
            "speed": float(sp[e, c]),
            "neighbours": [float(before[e, c]), float(after[e, c])],
        }
        for e, c in zip(*np.nonzero(spike))
    ]
    census = {"rule": rule, "screened": int(spike.sum()), "values": listed}
    out = obs.where(~spike)
    return (
        dataclasses.replace(
            out, source={**obs.source, "spike_screen": {"rule": rule, "screened": len(listed)}}
        ),
        census,
    )
