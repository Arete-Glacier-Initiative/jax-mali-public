"""The observation sets' calibration split and the window bounds' representation (0 solves).

Literal inputs, no model. `inversion.observations.set_split` assigns each epoch of a staged set to
the calibration span, the held-out period or neither. `inversion.observations.SLIVER`, the shortest
overlap by which a window reads a step, is held against the representation error of the decimal-year
window bounds the staged sets carry, measured in exact rational arithmetic (`fractions.Fraction`).
"""

from fractions import Fraction as Fr

import numpy as np

from jaxmali.data.grids import Epoch
from jaxmali.data.observations import ObservationSet
from jaxmali.inversion import observations as ob

N = 4


def _set(quantity: str, epochs: list[Epoch]) -> ObservationSet:
    """Stage a set of zeros on four cells, one component, with a formal error of 0.5.

    Args:
        quantity: The set's quantity, which is also its name.
        epochs: Its epochs.

    Returns:
        The set, its model value each epoch's window mean.
    """
    n_e = len(epochs)
    return ObservationSet(
        name=quantity,
        quantity=quantity,
        values=np.zeros((1, n_e, N)),
        sigma_terms={"formal": np.full((1, n_e, N), 0.5)},
        valid=np.ones((n_e, N), bool),
        epochs=tuple(epochs),
        operator="window_mean",
        instants=np.full(n_e, np.nan),
        case_start_year=2005,
        cell_area=np.ones(N),
        source={},
    )


def test_the_SPLIT_assigns_each_window_and_a_straddling_one_is_HELD_OUT() -> None:
    """The split: [2005, 2015) is calibration and [2015, 2026] is held out.

    A window ending at 2015.0 is calibration and the 2015.0 instant is not, since it is the
    held-out period's t0. A window across 2015.0 is held out, and one beginning before 2005 is
    outside. It can fail: a straddling epoch scored in sample, an instant at the boundary fitted,
    a window ending at the close dropped.
    """
    obs = _set(
        "surface_elevation_change",
        [
            Epoch(2005.0, 2006.0, "a"),
            Epoch(2015.0, 2015.0, "b"),
            Epoch(2014.5, 2015.5, "c"),
            Epoch(2015.0, 2016.0, "d"),
            Epoch(2003.0, 2019.0, "e"),
        ],
    )
    # the 2015.0 instant is the held-out period's t0: the calibration's data runs up to the close,
    # so only windows ending there count
    assert ob.set_split(obs).tolist() == [
        "calibration",
        "held_out",
        "held_out",
        "held_out",
        "outside",
    ]
    # the calibration run reaches 2016.0, so the 2014.5-2015.5 window (it starts inside the span and
    # ends inside the run) is fitted; the 2015.0-2016.0 one starts at the close and stays held out;
    # a run ending before the window's close leaves it held out
    assert ob.set_split(obs, run_end=2016.0).tolist() == [
        "calibration",
        "held_out",
        "calibration",
        "held_out",
        "outside",
    ]
    # a window ending at the close is calibration (December 2014's month)
    dec = _set("surface_elevation", [Epoch(2014 + 11 / 12, 2015.0, "dec")])
    assert ob.set_split(dec).tolist() == ["calibration"]
    assert ob.set_split(obs, run_end=2015.4).tolist()[2] == "held_out"


def test_a_window_bounds_REPRESENTATION_SLIVER_is_far_below_the_shortest_overlap_READ() -> None:
    """`SLIVER` is at least 1000 times the window bounds' representation error, and under a second.

    Every decimal-year window bound the staged sets carry (``Y + k/12``, ``Y + k/4``, ``Y + k/365``
    for Y = 1995 … 2300) is within 2.2e-13 yr of the value it stands for, exactly, in rationals.
    It can fail: a `SLIVER` at the round-off's scale (a sliver then counts as a read step), or one
    so large a genuine overlap is dropped.
    """
    worst = Fr(0)
    for y in range(1995, 2301, 7):
        for d in (12, 4, 365):
            for k in range(0, d + 1, max(1, d // 12)):
                worst = max(worst, abs(Fr(float(y) + k / d) - (Fr(y) + Fr(k, d))))
    assert worst <= Fr(22, 10**14), float(worst)
    assert ob.SLIVER >= 1000 * float(worst) and ob.SLIVER < 1.0 / 365.0 / 86400.0
