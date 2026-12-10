"""The FO head's lower surface at an SSP-RK stage, on MALI's 2 km MISMIP+ transient.

0 solves. At an SSP-RK stage MALI solves the velocity with the step start's masks
(``li_velocity_solve`` with ``updateMask = .false.``, ``mpas_li_velocity.F:337-340``), so
``li_update_geometry`` takes the lower surface's floating test from the held cell mask while the
thickness is the stage's (``mpas_li_advection.F:822-838``). The FO head carries that bit on its
geometry selection (`parameterizations.extent.fem_geometry_selection`'s ``floating``), and the
columns it hands the extrusion (`parameterizations.extent.fem_geometry_columns`) read it there.

The fixture is MALI's own run of COMPASS's MISMIP+ at 2 km, ten years at a yearly step with a
grounding line that moves: between its first two records three cells cross flotation, and four
between its last two. MALI's record ``k`` gives the held masks and the next record's thickness a
state MALI reached from them on whose cells the floating bit changed, so the two bits differ
exactly where the held bit acts. MALI writes no stage's geometry, so the lower surface's law
(`parameterizations.extent.lower_surface`) is held to MALI's ``lowerSurface`` on every record,
bitwise, and the stage's columns are held to that law at MALI's held bit.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from netCDF4 import Dataset

from jaxmali.parameterizations import extent
from jaxmali.parameterizations.extent import (
    MASK_FLOATING,
    MIN_THICKNESS_M,
    fem_geometry_columns,
    fem_geometry_selection,
    floating_cells,
    load_mask_adjacency,
    lower_surface,
)
from jaxmali.reference import resolve

_BUNDLE = "mismipplus_2000m_transient10y_gl"
_RHO: dict[str, Any] = {"rho_ice": 910.0, "rho_ocean": 1028.0}
#: the record pairs whose floating bit changes on some cell, and those cells, from MALI's output
_CROSSINGS = {(0, 1): [1630, 1907, 2725], (9, 10): [2453, 4131, 7515, 9512]}


@pytest.fixture(scope="module")
def mali_run() -> dict:
    """MALI's records of the 2 km MISMIP+ transient, with the mesh's mask adjacency.

    Returns:
        The thickness, bed, lower surface and cell mask per record, and the adjacency.
    """
    run = resolve(_BUNDLE)
    if run is None:
        pytest.skip(f"the reference bundle {_BUNDLE} is not staged")
    with Dataset(f"{run}/output.nc") as g:
        out: dict[str, Any] = {
            "thickness": np.asarray(g["thickness"][:], float),
            "bed": np.asarray(g["bedTopography"][0], float),
            "lower": np.asarray(g["lowerSurface"][:], float),
            "mask": np.asarray(g["cellMask"][:], np.int64),
        }
    out["adj"] = load_mask_adjacency(f"{run}/landice_grid.nc")
    return out


def _stage_misses(mali_run: dict, k: int, held: bool = True) -> tuple:
    """The columns at record ``k + 1``'s thickness under record ``k``'s masks, against the law.

    Args:
        mali_run: MALI's records.
        k: The record whose masks are held.
        held: Whether the selection carries the held floating bit (False: the stage's own).

    Returns:
        The base cells where the columns' elevation departs from the law at the held bit, and the
        base cells.
    """
    h, bed, mask = mali_run["thickness"][k + 1], mali_run["bed"], mali_run["mask"][k]
    bit = (mask & MASK_FLOATING) != 0
    sel = fem_geometry_selection(
        mali_run["adj"], h, bed, mask, floating=bit if held else None, **_RHO
    )
    _, elev = fem_geometry_columns(mali_run["adj"], h, bed, mask, selection=sel, **_RHO)
    base = ~(sel.orphan | sel.nonmarine)
    base[np.asarray(sel.extension.target)] = False
    law = np.asarray(lower_surface(h, bed, floating=bit, **_RHO))
    want = law / 1000.0 + np.maximum(h / 1000.0, MIN_THICKNESS_M / 1000.0)
    # the columns' arithmetic and this sum differ by an ulp of a kilometre on some cells
    return np.flatnonzero(base & (np.abs(np.asarray(elev) - want) > 1e-15)), base


def test_the_lower_surface_is_MALIs_on_every_record_and_its_floating_bit_the_masks(
    mali_run: dict,
) -> None:
    """Check the law is MALI's ``lowerSurface`` bitwise, and its bit MALI's mask's, per record.

    The control: the law at an ocean density of 1027 reads red on the floating cells.

    Args:
        mali_run: MALI's records.
    """
    h, bed = mali_run["thickness"], mali_run["bed"]
    for k in range(h.shape[0]):
        own = np.asarray(lower_surface(h[k], bed, **_RHO))
        assert np.array_equal(own, mali_run["lower"][k]), k
        bit = (mali_run["mask"][k] & MASK_FLOATING) != 0
        iced = h[k] > 0.0
        assert np.array_equal(bit[iced], np.asarray(floating_cells(h[k], bed, **_RHO))[iced]), k
        assert not bit[~iced].any(), k
    for (a, b), cells in _CROSSINGS.items():
        changed = floating_cells(h[a], bed, **_RHO) != floating_cells(h[b], bed, **_RHO)
        assert np.flatnonzero(changed & (h[b] > 0.0)).tolist() == cells, (a, b)
    wrong = np.asarray(lower_surface(h[0], bed, rho_ice=910.0, rho_ocean=1027.0))
    red = int((wrong != mali_run["lower"][0]).sum())
    print(f"\nthe law at rho_ocean 1027 departs from MALI's lowerSurface on {red} cells")
    assert red > 100


def test_the_FO_columns_take_the_held_floating_bit_at_a_stage(mali_run: dict) -> None:
    """Check the columns read the held bit, and miss the law on exactly the crossings without it.

    Args:
        mali_run: MALI's records.
    """
    for (a, _b), cells in _CROSSINGS.items():
        misses, base = _stage_misses(mali_run, a)
        assert misses.tolist() == [], (a, misses)
        assert base[cells].all(), "a crossing cell is off the columns' base branch"
        plain, _ = _stage_misses(mali_run, a, held=False)
        print(f"\nrecord {a}'s masks: the stage's own bit misses the law on {plain.tolist()}")
        assert plain.tolist() == cells, (a, plain)
    h, bed, mask = mali_run["thickness"][1], mali_run["bed"], mali_run["mask"][0]
    bit = (mask & MASK_FLOATING) != 0
    sel = fem_geometry_selection(mali_run["adj"], h, bed, mask, floating=bit, **_RHO)
    with pytest.raises(ValueError, match="rides the selection"):
        fem_geometry_columns(mali_run["adj"], h, bed, mask, selection=sel, floating=bit, **_RHO)


def test_the_stage_row_is_red_on_columns_that_drop_the_held_bit(
    mali_run: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the stage row reads red where the columns' lower surface drops the held bit.

    The injection: `parameterizations.extent.lower_surface`, as the columns call it, given no
    floating bit; its call is counted, so the injection is seen to land.

    Args:
        mali_run: MALI's records.
        monkeypatch: Replaces the law the columns call.
    """
    calls: list = []
    law: Callable = extent.lower_surface

    def dropped(*args: object, **kw: object) -> object:
        calls.append(kw.get("floating") is not None)
        return law(*args, **{**kw, "floating": None})

    monkeypatch.setattr(extent, "lower_surface", dropped)
    misses = {a: _stage_misses(mali_run, a)[0].tolist() for a, _b in _CROSSINGS}
    print(f"\nthe columns without the held bit miss the law on {misses}")
    assert any(calls), "the columns did not call the law with the held bit"
    assert all(misses[a] == cells for (a, _b), cells in _CROSSINGS.items()), misses
