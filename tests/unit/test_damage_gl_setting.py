"""MALI's grounding-line damage under ``config_damage_gl_setting = 'extrapolate'`` (0 solves).

On literal cells. MALI's own run under the setting holds the rule in ``tests/unit/test_damage.py``
(the bank ``mali_damage_gl_extrapolate``); these cells add the branch MALI's masks do not form.

MALI applies the rule in two routines, ``li_calculate_damage`` (``mpas_li_calving.F:3700-3727``) and
``li_finalize_damage_after_advection`` (``:3892-3924``). Each grounding-line cell takes the mean
damage of its floating neighbours over its ``nEdgesOnCell`` slots, in slot order, and 0 where it has
none. Every other cell keeps its damage. The row states each branch's value by hand.

The fixture's cells exercise each branch of the rule:
- a grounding-line cell with three floating neighbours, one of them not dynamic (the rule counts
  every floating cell);
- a grounding-line cell whose other neighbours are ice-free or grounded;
- a padded slot;
- a grounding-line cell with no floating neighbour.

MALI's own mask rule does not form that last cell, since its grounding line is a grounded cell with
a floating dynamic neighbour (``mpas_li_mask.F:470-485``). The branch is MALI's code, so the row
holds it.

One difference from MALI's text cannot be reached. MALI's floating test reads the floating bit
alone; ours reads the floating bit on ice. MALI sets that bit only on ice
(``mpas_li_mask.F:369-375``), so the two agree on every mask MALI forms, and the fixture uses only
such masks.

The negative control on the same cells: ``'nye'`` disagrees with the rule's values.
"""

import types
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.core.config import config_from_namelist
from jaxmali.parameterizations import damage

if TYPE_CHECKING:
    from jaxmali.parameterizations.front_geometry import FrontGeometry

jax.config.update("jax_enable_x64", True)

_ICE, _FLOATING, _DYNAMIC, _GL = 32, 4, 2, 256  # `mpas_li_mask.F:37-46`
_GLC = _ICE | _DYNAMIC | _GL  # grounded ice at the grounding line
_FD = _ICE | _FLOATING | _DYNAMIC  # floating, dynamic
_FN = _ICE | _FLOATING  # floating, not dynamic
_GI = _ICE | _DYNAMIC  # grounded, inland
_N = 8  # the cells; slot value _N pads a cell's cellsOnCell past its nEdgesOnCell
_COC = [
    [1, 2, 3, _N],  # 0: grounding line; floating 1, 2 and 3 (3 not dynamic)
    [0, 4, _N, _N],  # 1: floating
    [0, 5, _N, _N],  # 2: floating
    [0, 6, _N, _N],  # 3: floating, not dynamic
    [1, 5, 6, _N],  # 4: grounding line; floating 1, ice-free 5, grounded 6
    [2, 4, 7, _N],  # 5: ice-free
    [3, 4, 7, _N],  # 6: grounded, inland
    [5, 6, _N, _N],  # 7: grounding line with no floating neighbour
]
_MASK = [_GLC, _FD, _FD, _FN, _GLC, 0, _GI, _GLC]


def _geom() -> types.SimpleNamespace:
    """Stand in for the front geometry with the two arrays the rule reads.

    Returns:
        ``cells_on_cell`` and ``valid``, a missing neighbour's slot holding ``_N``.
    """
    coc = np.asarray(_COC, np.int64)
    return types.SimpleNamespace(cells_on_cell=coc, valid=coc < _N)


def test_config_damage_gl_setting_EXTRAPOLATE_is_MALIs_rule_in_both_routines() -> None:
    """``'extrapolate'`` is MALI's rule in both routines: each branch's value, stated by hand.

    The negative control, ``'nye'``, disagrees with it on these cells.
    """
    cfg = config_from_namelist("config_damage_gl_setting = 'extrapolate'\n")
    assert cfg.damage_gl_setting == "extrapolate"
    geom, cm = _geom(), jnp.asarray(_MASK, jnp.int32)
    d0 = np.asarray([0.31, 0.2, 0.45, 0.6, 0.27, 0.9, 0.5, 0.42])

    # li_finalize_damage_after_advection: grounded and ice-free cells zeroed, then each
    # grounding-line cell the mean of its floating neighbours, in slot order
    out = np.asarray(
        damage.finalize_damage(
            cast("FrontGeometry", geom),
            jnp.asarray(d0),
            jnp.zeros(_N),
            jnp.zeros(_N),
            cm,
            preserve=False,
            gl_setting=cfg.damage_gl_setting,
        )
    )
    print(f"\nfinalize: {out.tolist()}")
    # each branch: three floating (one not dynamic), one, none
    assert out[0] == (0.2 + 0.45 + 0.6) / 3 and out[4] == 0.2 and out[7] == 0.0

    # li_calculate_damage: the floating cells' damage is the routine's own, and each
    # grounding-line cell is MALI's mean of it
    h = np.where(np.asarray(_MASK) & _ICE, 400.0, 0.0)
    st = damage.calculate_damage(
        cast("FrontGeometry", geom),
        jnp.asarray(d0),
        jnp.zeros(_N),
        jnp.asarray(h),
        cm,
        jnp.full(_N, 1.0e-9),
        jnp.full(_N, 5.0e4),
        jnp.full(_N, 1.0e4),
        jnp.full(_N, -1.0e-4),
        1.0e6,
        flow_law_exponent=3.0,
        rho_ice=910.0,
        rho_ocean=1028.0,
        preserve_threshold=0.0,
        gl_setting=cfg.damage_gl_setting,
    )
    got = np.asarray(st.damage)
    floating = (np.asarray(_MASK) & _FLOATING) == _FLOATING
    print(f"calculate: {got.tolist()}")
    # each grounding-line cell is the mean of the routine's own floating damage, in slot order
    assert got[0] == (got[1] + got[2] + got[3]) / 3 and got[4] == got[1] and got[7] == 0.0
    assert np.all(got[floating] > 0.0) and got[0] > 0.0 and got[4] > 0.0

    # the negative control disagrees with the rule's values on these cells
    nye = np.asarray(
        damage.finalize_damage(
            cast("FrontGeometry", geom),
            jnp.asarray(d0),
            jnp.zeros(_N),
            jnp.zeros(_N),
            cm,
            preserve=False,
            gl_setting="nye",
        )
    )
    assert not np.array_equal(nye, out)
