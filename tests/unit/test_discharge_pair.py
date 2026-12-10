"""The effective-discharge operator and the discharge pair's cost terms, on literal inputs.

0 solves, no model. The set path a cost's effective-discharge pair takes: the operator
(`inversion.observations.effective_discharge`: the grounded applied SMB booked on the cells grounded
at each slot's start or above sea level, less the change of the mass above flotation over the
window), a set's frame and its time rule, the per-region set's time operator and model offset, the
pair's joint covariance and the two terms' precisions (`inversion.observations.cell_sets`), and the
observable each term reads from a walk (`inversion.observations.cell_sets_observable`). None of
these is a MALI law: each value is computed here by hand, from the operator's statement, on six
cells where every clause acts (a land cell with no ice, a cell that grounds and one that floats
within the walk, a floating cell outside every footprint). Each defect, injected into the module's
source, reads red.
"""

import types
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from jaxmali.data.grids import Epoch, Footprint
from jaxmali.data.observations import ObservationSet
from jaxmali.inversion import observations as ob

RHO = {"rho_ice": 910.0, "rho_ocean": 1028.0, "sea_level": 0.0}
AREA = np.array([2.0e8, 1.5e8, 1.0e8, 3.0e8, 2.5e8, 1.0e8])
BED = np.array([50.0, -100.0, -400.0, -300.0, -200.0, -100.0])
H0 = np.array([0.0, 300.0, 420.0, 600.0, 250.0, 80.0])
#: the thickness after each of the three one-year slots: cell 2 grounds after the first slot and
#: floats again after the third, cell 3 floats after the first
H = np.array(
    [
        [0.0, 290.0, 500.0, 320.0, 260.0, 80.0],
        [0.0, 280.0, 520.0, 300.0, 270.0, 80.0],
        [0.0, 275.0, 380.0, 290.0, 280.0, 80.0],
    ]
)
#: each slot's applied SMB [m/yr of ice], a different value each year on every booked cell
SMB = np.array(
    [
        [0.5, 0.3, 0.2, -0.1, 0.4, 0.9],
        [0.6, 0.1, 0.25, 0.2, -0.3, 0.9],
        [0.4, 0.2, 0.3, 0.15, 0.1, 0.9],
    ]
)
WALK = {"t_ends": np.array([1.0, 2.0, 3.0]), "dts": np.ones(3), "live": np.ones(3, bool)}
#: the per-region set's two values and the per-basin set's total and two measured values
REGIONS = ([0, 1, 2], [3, 4])
BASINS = ([0, 1, 2, 3, 4], [0, 1, 2], [3, 4])
#: the region set's frame: the footprint entry of cell 1 (its first value's second cell)
FRAMED_CELL = 1
#: the per-region set's time operator over its two entries, not symmetric, and its fill covariance
TIME_A = np.array([[0.75, 0.25], [0.4, 0.6]])
FILL = np.array(
    [
        [0.04, 0.01, 0.0, 0.0],
        [0.01, 0.09, 0.0, 0.02],
        [0.0, 0.0, 0.05, 0.0],
        [0.0, 0.02, 0.0, 0.08],
    ]
)
OFFSET = np.array([[0.3, -0.2], [0.1, 0.05]])
SIGMA_REGION = np.array([[0.5, 0.7], [0.6, 0.8]])
SIGMA_BASIN = np.array([1.0, 0.4, 0.3])
SCALE = {"regions": 1.5, "basins": 2.0}
CONFIG = types.SimpleNamespace(**RHO)


def _footprint(values: tuple, overlap: bool = False) -> Footprint:
    """An area-weighted footprint of the given cells per value.

    Args:
        values: Each value's cells.
        overlap: Whether the values overlap.

    Returns:
        The footprint.
    """
    cells = np.concatenate([np.asarray(v) for v in values])
    weight = np.concatenate([AREA[v] / AREA[v].sum() for v in values])
    ptr = np.concatenate([[0], np.cumsum([len(v) for v in values])])
    return Footprint(ptr=ptr, cell=cells, weight=weight, n_cells=AREA.size, overlap=overlap)


def _grounded_bit(state: np.ndarray) -> np.ndarray:
    """The cells whose SMB is booked at a slot starting on ``state``.

    Args:
        state: The thickness at the slot's start.

    Returns:
        Grounded ice, or a bed above sea level.
    """
    floats = (state > 0.0) & (RHO["rho_ice"] * state <= RHO["rho_ocean"] * -BED)
    return ((state > 0.0) & ~floats) | (BED > 0.0)


def _d_eff_by_hand(smb: np.ndarray, values: tuple, windows: np.ndarray) -> np.ndarray:
    """Each value's effective discharge over each window, from the operator's statement.

    The windows are whole years on the walk's one-year slots, so a window's mean weighs each slot
    inside it alike and the state at year ``s`` is the one after slot ``s``.

    Args:
        smb: Each slot's applied SMB per cell.
        values: Each value's cells.
        windows: Each epoch's window in model years.

    Returns:
        ``(n_epochs, n_values)`` [Gt/yr].
    """
    states = np.concatenate([H0[None], H], axis=0)
    hf = np.maximum(0.0, -BED * RHO["rho_ocean"] / RHO["rho_ice"])
    out = np.zeros((len(windows), len(values)))
    for i, cells in enumerate(values):
        booked = [
            sum(AREA[c] * smb[k, c] * _grounded_bit(states[k])[c] for c in cells) * 910.0 / 1e12
            for k in range(3)
        ]
        vaf = [
            sum(AREA[c] * max(states[j, c] - hf[c], 0.0) for c in cells) * 910.0 / 1e12
            for j in range(4)
        ]
        for e, (a, b) in enumerate(np.asarray(windows, int)):
            out[e, i] = np.mean(booked[a:b]) - (vaf[b] - vaf[a]) / (b - a)
    return out


def _operator(module: types.ModuleType, smb: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """The module's effective discharge of the region values on the literal walk.

    Args:
        module: The observations module.
        smb: Each slot's applied SMB per cell.
        windows: Each epoch's window in model years.

    Returns:
        ``(n_epochs, n_values)`` [Gt/yr].
    """
    fp = _footprint(REGIONS)
    area = np.array([AREA[v].sum() for v in REGIONS])
    return np.asarray(
        module.effective_discharge(smb, H0, H, BED, fp, area, **WALK, windows=windows, **RHO)
    )


def _sets(region_source: "dict | None" = None, basin_source: "dict | None" = None) -> dict:
    """The per-region and per-basin effective-discharge sets on the six cells.

    Args:
        region_source: Entries replacing the region set's source, or None.
        basin_source: Entries replacing the basin set's source, or None.

    Returns:
        The two sets, by name.
    """
    epochs = (Epoch(2005.0, 2006.0, "2005"), Epoch(2006.0, 2007.0, "2006"))
    labels = ["2005", "2006"]
    region = {
        "regions": ["r0", "r1"],
        "joint": {"cross": {"rule": "gap", "cov": {"r0": 0.0, "r1": 0.0}}},
        "time_operator": {"epochs": labels, "matrix": TIME_A, "fill_covariance": FILL},
        "frame_time": {"rule": "window_mean", "epochs": labels},
        "model_offset": OFFSET,
    }
    basin = {
        "groups": [{"label": "b"}, {"label": "b0"}, {"label": "b1"}],
        "split": [{"basin": "b", "total": 0, "measured": [1, 2]}],
        "window_error": {"entries": labels},
    }
    region.update(region_source or {})
    basin.update(basin_source or {})
    frame = np.zeros(5, bool)
    frame[FRAMED_CELL] = True
    common: dict[str, Any] = {
        "quantity": "effective_discharge",
        "epochs": epochs,
        "operator": "window_mean",
        "instants": np.full(2, np.nan),
        "case_start_year": 2005,
    }
    return {
        "regions": ObservationSet(
            name="regions",
            values=np.array([[[1.0, 2.0], [1.5, 2.5]]]),
            sigma_terms={"formal": SIGMA_REGION[None]},
            valid=np.ones((2, 2), bool),
            cell_area=np.array([AREA[v].sum() for v in REGIONS]),
            source=region,
            footprint=_footprint(REGIONS),
            frame=frame,
            **common,
        ),
        "basins": ObservationSet(
            name="basins",
            values=np.array([[[3.0, 1.0, 2.0], [3.5, 1.5, 2.0]]]),
            sigma_terms={"formal": np.broadcast_to(SIGMA_BASIN, (1, 2, 3)).copy()},
            valid=np.ones((2, 3), bool),
            cell_area=np.array([AREA[v].sum() for v in BASINS]),
            source=basin,
            footprint=_footprint(BASINS, overlap=True),
            **common,
        ),
    }


def _region_observable_by_hand() -> np.ndarray:
    """The per-region term's model values on the walk, from the operator's statement.

    Its frame's SMB is not booked; the frame's time rule takes the walk's mean of that SMB over the
    entries out of each entry; the time operator maps the entries; the offset is added.

    Returns:
        ``(n_epochs, n_values)`` [Gt/yr].
    """
    windows = np.array([[0.0, 1.0], [1.0, 2.0]])
    book = np.ones(AREA.size)
    book[FRAMED_CELL] = 0.0
    framed = _d_eff_by_hand(SMB * book, REGIONS, windows)
    frame_smb = _d_eff_by_hand(SMB * (1.0 - book), REGIONS, windows) - _d_eff_by_hand(
        0.0 * SMB, REGIONS, windows
    )
    value = framed + frame_smb - frame_smb.mean(axis=0, keepdims=True)
    return TIME_A @ value + OFFSET


def _precisions_by_hand() -> tuple:
    """The two terms' precisions, from the pair's statement.

    The basin term: the window series' weight (the mean at σ, the deviations at σ per year) times
    the split's precision (the total at its σ, the measured values conditioned on their sum), over
    the basin scale squared. The region term: the inverse of its covariance, its σ² plus the time
    operator's fill, times the region scale squared.

    Returns:
        The basin term's precision and the region term's.
    """
    n = 2
    mean = np.full((n, n), 1.0 / n)
    series = mean / n + (np.eye(n) - mean)
    split = np.zeros((3, 3))
    split[0, 0] = 1.0 / SIGMA_BASIN[0] ** 2
    v = SIGMA_BASIN[1:] ** 2
    split[1:, 1:] = np.diag(1.0 / v) - 1.0 / v.sum()
    basin = np.kron(series, split) / SCALE["basins"] ** 2
    region = np.linalg.inv(SCALE["regions"] ** 2 * (np.diag(SIGMA_REGION.reshape(-1) ** 2) + FILL))
    return basin, region


def _pair(module: types.ModuleType) -> tuple:
    """The module's two terms, their census and their observables on the literal walk.

    Args:
        module: The observations module.

    Returns:
        The terms, the census, and each term's observable by name.
    """
    terms, census = module.cell_sets(_sets(), sigma_scale=SCALE, run_end=3.0)
    observable = module.cell_sets_observable(
        terms,
        **WALK,
        dynamic0=None,
        dynamic=np.ones((3, AREA.size), bool),
        h0=H0,
        h=H,
        bed=BED,
        config=CONFIG,
        smb=SMB,
    )
    return terms, census, {k: np.asarray(v) for k, v in observable.items()}


def _operator_misses(module: types.ModuleType) -> list:
    """Where the module's operator departs from its statement on the literal walk.

    Args:
        module: The observations module.

    Returns:
        The misses, empty when the operator is its statement.
    """
    windows = np.array([[0.0, 2.0], [1.0, 3.0], [0.0, 3.0]])
    got = _operator(module, SMB, windows)
    want = _d_eff_by_hand(SMB, REGIONS, windows)
    miss = np.abs(got - want) > 1e-12 * np.abs(want).max()
    return [
        f"window {e} value {i}: {got[e, i]!r} against {want[e, i]!r}"
        for e, i in zip(*miss.nonzero())
    ]


def _pair_misses(module: types.ModuleType) -> list:
    """Where the module's pair departs from its statement on the literal sets and walk.

    Args:
        module: The observations module.

    Returns:
        The misses, empty when the pair is its statement.
    """
    (tb, ti), _census, obs = _pair(module)
    basin, region = _precisions_by_hand()
    windows = np.array([[0.0, 1.0], [1.0, 2.0]])
    checks = {
        "basin precision": (np.asarray(tb.precision), basin),
        "region precision": (np.asarray(ti.precision), region),
        "basin observable": (obs["basins"][0], _d_eff_by_hand(SMB, BASINS, windows)),
        "region observable": (obs["regions"][0], _region_observable_by_hand()),
    }
    return [
        f"{k}: {np.abs(got - want).max():.3g} off, scale {np.abs(want).max():.3g}"
        for k, (got, want) in checks.items()
        if got.shape != want.shape or not np.allclose(got, want, rtol=1e-12, atol=0.0)
    ]


def test_the_effective_discharge_is_the_booked_grounded_smb_less_the_vaf_change() -> None:
    """Check the operator is its statement on a walk where every clause acts.

    On the literal walk the land cell with no ice is booked, cell 2 is booked from the second slot
    (grounded at its start) and cell 3 only in the first, and cell 3 floats below flotation, where
    the mass above flotation is clamped at zero. Each clause's effect is asserted to be nonzero, so
    the row could see it go.
    """
    states = np.concatenate([H0[None], H], axis=0)
    assert _grounded_bit(states[0])[0] and H0[0] == 0.0 and SMB[:, 0].all()
    bits = np.array([_grounded_bit(s) for s in states[:3]])
    assert bits[:, 2].tolist() == [False, True, True]
    assert bits[:, 3].tolist() == [True, False, False]
    hf = -BED[3] * RHO["rho_ocean"] / RHO["rho_ice"]
    assert (H[:, 3] < hf).all() and H0[3] > hf
    assert not _operator_misses(ob), _operator_misses(ob)
    # the operator is linear in the SMB: a slot's SMB moves only the windows over that slot
    windows = np.array([[0.0, 2.0], [1.0, 3.0]])
    bump = np.zeros_like(SMB)
    bump[2, 4] = 1.0
    moved = _operator(ob, SMB + bump, windows) - _operator(ob, SMB, windows)
    assert moved[0].tolist() == [0.0, 0.0] and moved[1, 1] > 0.0 and moved[1, 0] == 0.0


def test_the_pair_is_its_joint_covariance_and_each_term_reads_its_frame_time_and_offset() -> None:
    """Check the pair's precisions and its observables are their statement on literal sets.

    The basin term comes first and the region term is conditioned on it, through a cross
    covariance of 0, so each precision is its own set's statement; each observable is the walk's
    value through the set's frame, frame time rule, time operator and offset. The census names
    what entered.
    """
    (tb, ti), census, obs = _pair(ob)
    assert (tb.name, ti.name) == ("basins", "regions")
    assert census["regions"]["conditioned_on"] == "basins" and census["basins"]["enters"]
    assert obs["regions"].shape == (2, 2, 2) and (obs["regions"][1] == 1.0).all()
    assert not _pair_misses(ob), _pair_misses(ob)
    # the frame's clauses act: without the frame the region values move
    windows = np.array([[0.0, 1.0], [1.0, 2.0]])
    unframed = TIME_A @ _d_eff_by_hand(SMB, REGIONS, windows) + OFFSET
    assert np.abs(unframed - obs["regions"][0]).max() > 1e-3


_FRAME_ERROR = {
    "cross": {"rule": "gap", "cov": {"r0": 0.0, "r1": 0.0}},
    "frame_error": {"autocovariance": 0.5},
}
_REVERSED_TIME = {"epochs": ["2006", "2005"], "matrix": TIME_A, "fill_covariance": FILL}
_REFUSALS: dict[str, tuple[Any, Any, type[Exception]]] = {
    "a nonzero cross covariance": (
        {"joint": {"cross": {"rule": "gap", "cov": {"r0": 0.1, "r1": 0.0}}}},
        None,
        NotImplementedError,
    ),
    "a frame error's autocovariance": ({"joint": _FRAME_ERROR}, None, ValueError),
    "a booked-SMB set": ({"observable": "booked_smb"}, None, ValueError),
    "a time operator on other entries": ({"time_operator": _REVERSED_TIME}, None, ValueError),
    "an unknown frame time rule": (
        {"frame_time": {"rule": "annual", "epochs": ["2005", "2006"]}},
        None,
        ValueError,
    ),
    "a time operator on the basins": (None, {"time_operator": _REVERSED_TIME}, ValueError),
    "a basin set without its split": (None, {"split": None}, ValueError),
    "a window series on other entries": (None, {"window_error": {"entries": ["2005"]}}, ValueError),
}


@pytest.mark.parametrize("case", sorted(_REFUSALS))
def test_the_pair_refuses_what_it_does_not_build(case: str) -> None:
    """Check the pair refuses each source it does not build.

    Args:
        case: The source, by what it departs in.
    """
    region, basin, error = _REFUSALS[case]
    with pytest.raises(error):
        ob.cell_sets(_sets(region, basin), sigma_scale=SCALE, run_end=3.0)


def test_the_pair_takes_no_value_weight() -> None:
    """Check a value weight on either set is refused, the pair weighing only by its covariance."""
    for name, n in (("regions", 2), ("basins", 3)):
        with pytest.raises(ValueError, match="value weight"):
            ob.cell_sets(_sets(), sigma_scale={name: {"scale": 1.0, "value_weight": [1.0] * n}})


#: each defect: the module's passage and its replacement, and the row it reads red on
_DEFECTS: dict[str, tuple[tuple[str, ...], Callable[[types.ModuleType], list]]] = {
    "the grounded bit at the slot's end": (
        ("hs = jax.lax.stop_gradient(hh[:-1])", "hs = jax.lax.stop_gradient(hh[1:])"),
        _operator_misses,
    ),
    "the land cells unbooked": (
        ("(grounded | (b > float(sea_level)))", "(grounded | (b > 1e9))"),
        _operator_misses,
    ),
    "the mass above flotation unclamped": (
        ("above = jnp.maximum(jnp.asarray(h) - hf, 0.0)", "above = jnp.asarray(h) - hf"),
        _operator_misses,
    ),
    "the frame's cells booked": (
        ("np.asarray(obs.frame, bool)]] = 0.0", "np.asarray(obs.frame, bool)]] = 1.0"),
        _pair_misses,
    ),
    "the frame time rule the identity": (
        ("return np.full((n, n), 1.0 / n)", "return np.eye(n)"),
        _pair_misses,
    ),
    "the time operator transposed": (("    return a, f\n", "    return a.T, f\n"), _pair_misses),
    "the offset subtracted": (
        ('vals = vals + jnp.asarray(m["offset"])', 'vals = vals - jnp.asarray(m["offset"])'),
        _pair_misses,
    ),
    "the fill left out of the region covariance": (
        (
            "cii = cii + _time_operator(region, kr)[1]",
            "cii = cii + 0.0 * _time_operator(region, kr)[1]",
        ),
        _pair_misses,
    ),
    "the region scale left out": (
        ("cii, cir = s_i**2 * cii, s_i * s_r * cir", "cii, cir = cii, s_i * s_r * cir"),
        _pair_misses,
    ),
    "the basin years independent": (
        ("pr = np.kron(window_series_weight(len(kb)),", "pr = np.kron(np.eye(len(kb)),"),
        _pair_misses,
    ),
}


@pytest.mark.parametrize("defect", sorted(_DEFECTS))
def test_the_set_path_rows_are_red_on_a_defect(defect: str) -> None:
    """Check each defect, injected into the module's source, is red on its row.

    Args:
        defect: The defect.
    """
    from test_fct import module_with

    edit, misses = _DEFECTS[defect]
    changed: types.ModuleType = module_with(ob, *edit)
    red = misses(changed)
    print(f"\n{defect}: {red}")
    assert red, f"{defect} reads green"
