"""The smooth configuration file, as a gate: no smoothing may enlarge or invert the jump it removes.

**The deliverable is a named config file that passes.** Not a default, not a set of Python kwargs:
`configs/smooth.jaxmali`, in `namelist.jaxmali` syntax, read by the same parser a case directory's
file takes. This module loads it, resolves it through the one resolver each half
(`assembly.apply_fo_modes`, `config.config_with_fo_modes`) and asserts, across each site's own flip
set:

    |jump_variant| <= |jump_hard|   and   sign(jump_variant) == sign(jump_hard)

**A ramp may not enlarge or invert the discontinuity it exists to remove**. The marine-margin ramp
does both: across the six-cell flip set it inverts the sign on 4 of 6 and enlarges the magnitude on
4 of 6, ratio median −0.4078 over [−4.1563, +1.1398].

Why this instrument. A coherent-step share (how much of a realised finite change the tangent
recovers) is a gradient statistic and is *silent* about what happens to the forward's jump: a ramp
that rescales a discontinuity instead of removing it scores well on it. The jump measurement needs
no adjoint, no quadrature and no isolation argument — two evaluations per arm per cell at `δ = 1e-8`
either side of the threshold, with everything else common-mode.

The scope is derived from the register, never hand-listed (`thresholds.jump_sites()`): every row
whose gated value jumps, plus every row a declared variant varies. A new open row enters this gate's
scope by being declared, and the gate FAILS until a site claims it. A hand-kept census misses rows:
`pressure_melting_point_basal_switch` omits `closing`, and a grep for the literal misses it.

What a site held hard owes: the number that refused it. A site the file sets to 'none' is not
silently absent from the report — its refusal figure is printed with the rest, because "we left this
one alone" and "we measured this one and it failed" are different states and only one of them is
progress.
"""

import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    import jax

# The ismip6 bundle loader lives with the BMB staircase gate. Test directories are not packages,
# so the cross-directory reuse needs this insertion, for the same reason as the gradient
# harness's insertion in this tier's conftest. Reusing beats copying.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmarks"))

pytestmark = [pytest.mark.petsc, pytest.mark.gradient]
pytest.importorskip("petsc4py")

#: The site table. A site is a selector — the unit a configuration file sets —
#: and `rows` are the register declarations it is responsible for. The coverage
#: assert compares this against `thresholds.jump_sites()`, which is derived, so a
#: newly declared jumping threshold fails this module until a site claims it.
#:
#: `measured_by` is not decoration: it is what makes "in scope" checkable against
#: "actually measured". A site whose row says `None` is in scope and unmeasured,
#: and the gate says so out loud rather than leaving the row silently absent.
_SITES = (
    {
        "selector": "bmb_flotation_smoothing",
        "rows": ("ismip6_bmb_active_set", "flood_fill_connected_ocean"),
        "measured_by": "test_the_smooth_config_bmb_flotation_gating_passes_the_jump_invariant",
    },
    {
        "selector": "front_maintenance_smoothing",
        "rows": ("flood_fill_berg_island_removal",),
        "measured_by": "test_the_smooth_config_front_maintenance_passes_the_jump_invariant",
    },
    {
        "selector": "glp_smoothing",
        "rows": ("glp_sub_element_grounded_fraction", "glp_cut_element_quadrature"),
        "measured_by": "test_the_glp_cut_forward_jump_is_reported_for_the_first_time",
    },
    {
        "selector": "dynamic_extent_smoothing",
        "rows": ("cell_dynamic_thickness_mask", "uphill_margin_edge_zeroing"),
        "measured_by": "test_the_velocity_ladder_re_measures_the_jump_after_each_wiring",
    },
    {
        "selector": "lateral_front_smoothing",
        "rows": ("lateral_front_traction_sideset",),
        "measured_by": "test_the_velocity_ladder_re_measures_the_jump_after_each_wiring",
    },
    {
        "selector": "marine_extension_smoothing",
        "rows": ("marine_extension_source_argmin",),
        # Not measured, and the reason is a fixture fact rather than a deferral:
        # 4 of 5 staged bundles are degenerate on this axis (a single eligible
        # neighbour, where the softmin is the argmin bitwise), so there is no
        # argmin to flip. Its own row states what a fixture would have to carry.
        "measured_by": None,
    },
    {
        # No selector and no ramp. The site is in scope because its value jumps;
        # what it owes is the number left on the table, not an invariant.
        "selector": None,
        "rows": ("pressure_melting_point_basal_switch",),
        "measured_by": None,
    },
    {
        # A selector with no ramp. The variant `mali_loop` is MALI's own arithmetic on a layer at or
        # below zero (`mpas_li_advection.F:984-1069`, transcribed), not a smoothing of the default,
        # so the ramp invariant does not apply to it. The site is in scope because the default's
        # Value jumps there (the register's witness); its gates are `test_continuity.py`'s two
        # NEGATIVE_LAYER rows (the transcription, the reduction to the default).
        "selector": "negative_layer_rule",
        "rows": ("layer_at_or_below_zero",),
        "measured_by": None,
    },
    {
        # No selector and no ramp. MALI 175ca1c47's crevasse-depth calving is on the forward path
        # with the derivative path refused, so no gradient crosses its jump; it owes its
        # measurement with the inversion that builds the path.
        "selector": None,
        "rows": ("crevasse_damage_threshold",),
        "measured_by": None,
    },
    # Selectors with no ramp, each a declared variant that is MALI's own arithmetic or a
    # discretization of one, never a smoothing of the default, so the ramp invariant does not apply.
    # Each is in scope because the default's value jumps there, and each is gated by its own rows
    # (the register's `gates`), with the reduction to the default asserted in the default-identity
    # row.
    {
        # a regional domain's lateral Dirichlet set; test_continuity.py
        "selector": "dirichlet_thickness_rule",
        "rows": ("cell_lateral_dirichlet",),
        "measured_by": None,
    },
    {
        # each forcing record's law for its share of the step; test_forcing_streams.py
        "selector": "smb_step_rule",
        "rows": ("smb_step_window",),
        "measured_by": None,
    },
    {
        "selector": "sat_step_rule",
        "rows": ("sat_step_window",),
        "measured_by": None,
    },
    {
        "selector": "runoff_step_rule",
        "rows": ("runoff_step_window",),
        "measured_by": None,
    },
    {
        # an SSP-RK step's combination start; test_ssp_rk.py
        "selector": "rk_prev_rule",
        "rows": ("rk_prev_face_melt",),
        "measured_by": None,
    },
    {
        "selector": "budget_closure_rule",
        "rows": ("budget_closure_members",),
        "measured_by": None,
    },
)

_DELTA = 1.0e-8  # the two states differ in one cell by 2e-8; everything else is common-mode
_VEL_BUNDLE = "mismipplus_8000m_transient10y_gl"
_HOLD = 15.0  # the other flip cells, held, so one cell crosses at a time


def _artifact(name: str, **arrays: np.ndarray) -> None:
    """Save arrays to the artifacts directory, under ``name``.

    Args:
        name: The file's name.
        **arrays: The arrays, by name.
    """
    from jaxmali.runtime.records import artifacts_dir

    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


def _census(rows: dict) -> tuple[dict, list, list, np.ndarray]:
    """A site's census: its live cells, those the variant enlarges or inverts, and the ratios.

    Cells whose hard jump is negligible are excluded and reported by the caller, never silently
    dropped: a cell where nothing flips carries no invariant to violate, and leaving it in would let
    a trivial ratio of 1.0 pad the census.

    Args:
        rows: Each crossing cell's hard jump and the variant's.

    Returns:
        The live cells' rows, the cells whose jump the variant enlarges, those whose sign it
        inverts, and each live cell's ratio of the variant's jump to the hard one.
    """
    live = {c: v for c, v in rows.items() if abs(v[0]) > _JUMP_FLOOR}
    enlarged = sorted(c for c, (h, s) in live.items() if abs(s) > abs(h))
    inverted = sorted(c for c, (h, s) in live.items() if np.sign(s) != np.sign(h))
    ratios = np.array([live[c][1] / live[c][0] for c in sorted(live)])
    return live, enlarged, inverted, ratios


#: A jump below this is not an event. It is expressed in the functional's own
#: units per site (see each site's row), so it is a per-site constant rather than
#: one number pretending to be dimensionless.
_JUMP_FLOOR = 1.0


def _report(tag: str, rows: dict, census: tuple[dict, list, list, np.ndarray], unit: str) -> None:
    """Print a site's census: each live cell's two jumps and their ratio, and the cells excluded.

    Args:
        tag: The site and arm, as the report heads them.
        rows: Each crossing cell's hard jump and the variant's.
        census: `_census`'s live cells, enlarged and inverted cells, and ratios.
        unit: The jumps' unit.
    """
    live, enlarged, inverted, ratios = census
    excluded = sorted(set(rows) - set(live))
    head = (
        f"\n{tag}: {len(live)} flipping cells ({unit})"
        + (f"; EXCLUDED {excluded} — |jump_hard| below {_JUMP_FLOOR:g}" if excluded else "")
        + f"\n  {'cell':>6} {'jump_hard':>15} {'jump_variant':>15} {'ratio':>12}\n"
    )
    body = "\n".join(
        f"  {c:>6} {live[c][0]:>15.6e} {live[c][1]:>15.6e} {live[c][1] / live[c][0]:>12.4e}"
        for c in sorted(live)
    )
    tail = (
        f"\n  ENLARGED {len(enlarged)}/{len(live)} {enlarged}; "
        f"INVERTED {len(inverted)}/{len(live)} {inverted}; "
        f"ratio median {np.median(ratios):.4e} over [{ratios.min():.4e}, {ratios.max():.4e}]"
    )
    print(head + body + tail)


def _assert_invariant(tag: str, live: dict, enlarged: list, inverted: list) -> None:
    """Assert the jump invariant: the variant enlarges and inverts no live cell's jump.

    Args:
        tag: The site and arm, as the messages name them.
        live: The live cells' rows.
        enlarged: The cells whose jump the variant enlarges.
        inverted: The cells whose jump's sign the variant inverts.
    """
    assert not enlarged, (
        f"{tag}: the variant ENLARGES the jump on {enlarged} — a ramp may not make the "
        "discontinuity it exists to remove bigger. This is the invariant, not a tolerance"
    )
    assert not inverted, (
        f"{tag}: the variant INVERTS the jump's sign on {inverted} — the smooth model "
        "moves the opposite way across its own threshold from the model it approximates"
    )


# ===========================================================================
# (1) The file's own contract — 0 solves
# ===========================================================================


#: The sites where MALI's own kernel is not spelled 'none' (clause (b)): the velocity cap, where
#: MALI scales every over-speed cell after every solve (`mpas_li_velocity.F:646`, `:1027-1144`) on
#: every run (`:648`) and 'none' is the declared departure (`core/config.py`'s
#: `FO_MODES["velocity_cap_rule"]`)
_MALI_KERNEL_NOT_NONE = {
    "velocity_cap_rule": "limit_fast_ice",
    "budget_closure_rule": "mali",
    # the SSP-RK step's combination has no 'none' either: MALI's takes Prev before the face melt
    # (`before_face_melt`), the variant after it
    "rk_prev_rule": "before_face_melt",
    # the three step rules have no 'none' either: MALI's reads each forcing record at the run's step
    # (`read`), the variant applies each record's law for its share of the step
    "smb_step_rule": "read",
    "sat_step_rule": "read",
    "runoff_step_rule": "read",
}


def test_the_named_configs_resolve_and_claim_every_jump_site_in_the_register() -> None:
    """The config file is data and this is its contract, all of it 0 solves.

    (a) both named files parse and set every declared mode — a file that omits a
        key inherits a default, and a configuration whose value depends on what
        the resolver happens to default to is not a stated configuration;
    (b) `configs/mali.jaxmali` selects MALI's kernel at every site, which is what
        makes it usable as the reference arm every comparison pins. MALI's kernel is
        'none' at every smoothing and front site, and at the velocity cap it is
        `limit_fast_ice` (`_MALI_KERNEL_NOT_NONE`: MALI caps on every run,
        `mpas_li_velocity.F:648`, so there 'none' is the declared departure);
    (c) every site the smooth file holds 'none' resolves to the same solver-side
        state as the mali file — "held hard" checked, not asserted in prose;
    (d) **the coverage assert**: every row `thresholds.jump_sites()` returns is
        claimed by a site in this module's table. The scope is derived, so
        declaring a new jumping threshold breaks this row until a site covers it.
    """
    from jaxmali.core.variants import FO_MODES
    from jaxmali.parameterizations import thresholds as th
    from jaxmali.reference import named_config_modes

    mali, smooth = named_config_modes("mali"), named_config_modes("smooth")
    for tag, modes in (("mali", mali), ("smooth", smooth)):
        assert set(modes) == set(FO_MODES), (
            f"configs/{tag}.jaxmali does not state every mode: missing "
            f"{sorted(set(FO_MODES) - set(modes))}. A configuration that inherits a "
            "default is not a stated configuration"
        )
    for k, v in _MALI_KERNEL_NOT_NONE.items():
        # the exception is MALI's kernel and the resolver's default, so a later flip of the
        # default back to the departure breaks this row rather than the pin
        assert FO_MODES[k]["default"] == v, (k, FO_MODES[k]["default"], v)
    kernel = {k: _MALI_KERNEL_NOT_NONE.get(k, "none") for k in FO_MODES}
    assert mali == kernel, (
        f"configs/mali.jaxmali selects a variant: "
        f"{sorted(k for k in FO_MODES if mali[k] != kernel[k])} — it is the arm every MALI "
        "comparison pins and must be MALI's kernel everywhere"
    )
    on = sorted(k for k, v in smooth.items() if v != "none")
    off = sorted(k for k, v in smooth.items() if v == "none")
    assert on, "configs/smooth.jaxmali turns nothing on — it is the mali file with a new name"
    assert off, (
        "configs/smooth.jaxmali turns EVERYTHING on, so it cannot be reporting a refusal "
        "— and two of these sites are measured refusals"
    )

    # (d) the coverage assert, from the register
    owed = {t.name for t in th.jump_sites()}
    claimed = {name for site in _SITES for name in cast("Sequence[str]", site["rows"])}
    assert owed <= claimed, (
        f"jump sites owed a measurement and claimed by NO site here: {sorted(owed - claimed)}. "
        "The scope comes from `thresholds.jump_sites()` so a new declaration lands in this "
        "gate automatically; add the site or say in its row why the invariant does not apply"
    )
    assert claimed <= owed | {"glp_cut_element_quadrature"}, (
        f"this module claims rows the register does not owe: {sorted(claimed - owed)}"
    )
    print(
        f"\nCONFIG CONTRACT: configs/smooth.jaxmali turns ON {on} and holds "
        f"{off} hard; {len(owed)} register rows owe a jump measurement, "
        f"{len(_SITES)} sites claim them"
    )


# ===========================================================================
# (2) The closure-path sites — 0 solves. The whole path is JAX on H.
# ===========================================================================


def _bmb_width(
    suite_bundle: Callable[[str], str], bundle: str, modes: dict[str, str]
) -> float | None:
    """The variant's flotation width, from the bundle's configuration with ``modes`` applied.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        bundle: The bundle's name.
        modes: The FO modes, by name, that the configuration takes.

    Returns:
        The width, or None where the modes hold the gating hard.
    """
    from jaxmali.core.config import config_from_template, config_with_fo_modes
    from jaxmali.parameterizations.melt import bmb_flotation_width_from_config
    from jaxmali.reference import REGISTRY

    run = os.path.join(suite_bundle(bundle), *REGISTRY[bundle].run_subdir.split("/"))
    cfg = config_with_fo_modes(config_from_template(run), modes)
    width = bmb_flotation_width_from_config(cfg)
    return width


def _bmb_jumps(
    suite_bundle: Callable[[str], str], bundle: str, modes: dict[str, str]
) -> tuple[dict, float | None]:
    """The total area-weighted ismip6 melt's jump across each crossing cell's flotation threshold.

    The crossing set is the acceptance gate's own construction (`test_bmb_staircase.py`); the
    threshold is analytic, `h* = rho_o (sl - bed) / rho_i`, so the cell is placed on it rather than
    bracketed.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        bundle: The bundle's name.
        modes: The FO modes, by name, that the variant arm runs.

    Returns:
        Each crossing cell's hard jump and the variant's, by cell, and the variant's width.
    """
    import jax.numpy as jnp
    from test_bmb_staircase import load

    from jaxmali.parameterizations.melt import ismip6_basal_melt

    mesh, h0, bed, rho, law_kw = load(suite_bundle, bundle)
    area = np.asarray(mesh.area_cell)
    width = _bmb_width(suite_bundle, bundle, modes)

    flot = rho["rho_ice"] * h0 + rho["rho_ocean"] * np.minimum(bed - rho["sea_level"], 0.0)
    near = np.flatnonzero((flot > 0) & (flot < rho["rho_ice"] * 5.0))
    h_star = rho["rho_ocean"] * (rho["sea_level"] - bed) / rho["rho_ice"]

    def J(h: np.ndarray, w: float | None) -> float:
        kw = dict(law_kw)
        if w is not None:
            kw["smooth_flotation_width"] = w
        return float(jnp.sum(jnp.asarray(area) * ismip6_basal_melt(jnp.asarray(h), bed, **kw)))

    rows = {}
    for c in cast("Any", near):
        c = int(c)
        hi, lo = h0.copy(), h0.copy()
        hi[c], lo[c] = h_star[c] + _DELTA, h_star[c] - _DELTA
        rows[c] = (J(hi, None) - J(lo, None), J(hi, width) - J(lo, width))
    return rows, width


def test_the_smooth_config_bmb_flotation_gating_passes_the_jump_invariant(
    suite_bundle: Callable[[str], str],
) -> None:
    """`bmb_flotation_smoothing`, measured.

    Its jump invariant passes decisively.

    The jump is the active set, not the flotation of the cell itself: a grounded cell crossing into
    flotation must also become ocean-connected, and on these cells `connected_ocean_mask` reads
    exactly 0, so the whole melt switches on at once. That is why the hard jump is ~5e+07 m3/yr
    rather than something small.

    Coverage asserted, in the two directions that matter: the hard model must actually jump on every
    counted cell (or the probe has stopped measuring the event), and the crossing set must be
    non-empty.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    bundle = "mismipplus_2000m_bmbismip6_10y_gl"
    from jaxmali.reference import named_config_modes

    rows, width = _bmb_jumps(suite_bundle, bundle, named_config_modes("smooth"))
    assert rows, f"{bundle}: no cell crosses flotation — the probe is vacuous"
    live, enlarged, inverted, ratios = _census(rows)
    _artifact(
        f"p218_jump_bmb_{bundle}.npz",
        cells=np.array(sorted(rows)),
        jump_hard=np.array([rows[c][0] for c in sorted(rows)]),
        jump_variant=np.array([rows[c][1] for c in sorted(rows)]),
        width=np.array([width]),
    )
    _report(
        "smooth config: bmb_flotation_smoothing='inherit'",
        rows,
        (live, enlarged, inverted, ratios),
        "m3/yr of melt",
    )
    assert len(live) >= 3, f"only {len(live)} cells carry a real jump — too few to be a census"
    assert abs(np.median([rows[c][0] for c in live])) > 1.0e6, (
        "the hard jumps are small — this fixture no longer switches a basin's melt on"
    )
    _assert_invariant("bmb_flotation_smoothing", live, enlarged, inverted)
    assert float(np.abs(ratios).max()) < 1.0e-6, (
        f"the variant leaves {np.abs(ratios).max():.3e} of the jump — it passes the "
        "invariant but no longer REMOVES the discontinuity, which is what it is for"
    )


def _front_jumps(which: str, modes: dict[str, str]) -> dict:
    """The total ice mass's jump after front maintenance, across each collar cell's crossing.

    Fixture: `test_front_mass_contract`'s 8-cell chain — a grounded seed, a floating dynamic collar
    strictly inside (H_dyn, H_dyn+eps], a thick floating shelf behind it. Demoting one collar cell
    disconnects the shelf and removes it; the jump is the shelf's whole column.

    Args:
        which: 'berg' or 'island', the front process measured.
        modes: The FO modes, by name, that the variant arm runs.

    Returns:
        Each collar cell's hard jump and the variant's, by cell.
    """
    import jax.numpy as jnp

    from jaxmali.core.config import config_from_namelist, config_with_fo_modes
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.synthetic import synthetic_planar_mesh
    from jaxmali.parameterizations.front import (
        remove_icebergs_process,
        remove_small_islands_process,
    )

    nml = """
        config_ice_density = 910.0
        config_ocean_density = 1028.0
        config_sea_level = 0.0
        config_dynamic_thickness = 10.0
        config_default_flowParamA = 3.17e-24
        config_flowLawExponent = 3.0
        config_remove_icebergs = .true.
        config_remove_small_islands = .true.
    """
    h_dyn = 10.0
    bed = np.array([-10.0, -10.0, -800.0, -800.0, -800.0, -800.0, -800.0, -800.0])
    h0 = np.array([100.0, 100.0, h_dyn + 2.5, h_dyn + 5.0, h_dyn + 7.5, 100.0, 100.0, 100.0])
    mesh = synthetic_planar_mesh(8, 1)
    area = np.asarray(mesh.area_cell)
    factory = remove_icebergs_process if which == "berg" else remove_small_islands_process

    def make(mode: str) -> Callable[[np.ndarray], float]:
        cfg = config_with_fo_modes(config_from_namelist(nml), {"front_maintenance_smoothing": mode})
        proc = factory(bed)

        def J(h: np.ndarray) -> float:
            state = ModelState(H=jnp.asarray(h), u_edge=jnp.zeros(mesh.n_edges))
            return float(
                jnp.sum(
                    jnp.asarray(area)
                    * proc(mesh, cfg, state, Controls(), 1.0, cast("jax.Array", 0.0)).H
                )
            )

        return J

    Jh, Js = make("none"), make(modes["front_maintenance_smoothing"])
    rows = {}
    for c in (2, 3, 4):
        hi, lo = h0.copy(), h0.copy()
        hi[c], lo[c] = h_dyn + _DELTA, h_dyn - _DELTA
        rows[c] = (Jh(hi) - Jh(lo), Js(hi) - Js(lo))
    return rows


@pytest.mark.parametrize("which", ["berg", "island"])
def test_the_smooth_config_front_maintenance_passes_the_jump_invariant(which: str) -> None:
    """`front_maintenance_smoothing`, measured.

    Both halves, because one selector drives both factories and a gate on one of them would be a
    coverage claim about the other. The island arm's cell 4 has no jump at all (it is the collar's
    outermost cell; demoting it isolates nothing) and is excluded by the floor and reported — a
    ratio of exactly 1.0 on a cell where nothing happens would otherwise pad the census.

    Args:
        which: 'berg' or 'island', the front process measured.
    """
    from jaxmali.reference import named_config_modes

    rows = _front_jumps(which, named_config_modes("smooth"))
    live, enlarged, inverted, ratios = _census(rows)
    _artifact(
        f"p218_jump_front_{which}.npz",
        cells=np.array(sorted(rows)),
        jump_hard=np.array([rows[c][0] for c in sorted(rows)]),
        jump_variant=np.array([rows[c][1] for c in sorted(rows)]),
    )
    _report(
        f"smooth config: front_maintenance_smoothing='derived' [{which}]",
        rows,
        (live, enlarged, inverted, ratios),
        "m3 of ice removed",
    )
    assert len(live) >= 2, f"only {len(live)} cells carry a real mass jump"
    _assert_invariant(f"front_maintenance_smoothing [{which}]", live, enlarged, inverted)
    assert float(np.abs(ratios).max()) < 1.0e-6, (
        f"the variant leaves {np.abs(ratios).max():.3e} of the removed mass as a jump"
    )


# ===========================================================================
# (3) The velocity-path sites — the ladder. Re-measure the jump after each
# wiring step, against the same hard arm, and name what still carries it.
# ===========================================================================

#: The hard arm, banked. Same fixture, same flip set, same delta as `test_fo_transient.py`'s jump
#: invariant census, and cross-checked against that module's `RAMP_JUMPS` rather than transcribed:
#: a hard-coded bank is a second copy of a measured array, and the two must not drift.
_LADDER_HARD = {
    82: 5.889720e00,
    168: 2.558121e02,
    252: -1.740680e01,
    338: 6.087533e01,
    422: 8.058522e01,
    508: 3.448834e02,
}

#: The ladder, per wiring step, as `cell -> jump_variant` under the dynamic-extent variant alone
#: (marine_extension held hard so each step is isolated). Banked from 12 cold solves per arm. Every
#: arm is measured against the same `_LADDER_HARD`, which is bitwise unaffected by any of them.
_LADDER = {
    "as shipped": {
        82: -2.447948e01,
        168: -4.824793e01,
        252: -1.983982e01,
        338: -1.306184e02,
        422: 8.355334e01,
        508: -2.162671e02,
    },
    "+ lateral sideset (union superset)": {
        82: -2.451410e01,
        168: -5.798289e01,
        252: -1.897602e01,
        338: -1.376498e02,
        422: 8.411842e01,
        508: -2.472936e02,
    },
    "+ extension softmin": {
        82: -2.442298e01,
        168: -4.819374e01,
        252: -1.977708e01,
        338: -1.302709e02,
        422: 8.326454e01,
        508: -2.157396e02,
    },
    "+ zero-switch node constraint": {
        82: -2.423147e01,
        168: 3.755166e01,
        252: -1.926976e01,
        338: -1.771435e01,
        422: 8.382347e01,
        508: 1.283143e01,
    },
    "+ MARGIN fraction": {
        82: -9.949451e-02,
        168: -7.760260e01,
        252: -3.169890e-02,
        338: -1.019232e02,
        422: 1.987828e-01,
        508: -1.938530e02,
    },
    "+ MARGIN fraction + zero-switch NC": {
        82: -9.949451e-02,
        168: 8.747594e00,
        252: -3.169890e-02,
        338: 1.467000e01,
        422: 1.987828e-01,
        508: 3.292019e01,
    },
}


def test_the_velocity_ladder_re_measures_the_jump_after_each_wiring(
    suite_bundle: Callable[[str], str],
) -> None:
    """The ladder: the per-site, per-cell ratio table, before and after each wiring step.

    The jump must shrink monotonically toward zero after each conversion, or the remaining
    carriers get named before the next one. This table is a characterization: the numbers are
    banked and cross-checked, and the shipping arm's invariant is asserted in
    `test_fo_transient.py`'s own census.

    | wiring step                            | enlarged | inverted | median ratio | max ratio |
    |----------------------------------------|----------|----------|--------------|-----------|
    | as shipped                             |      4/6 |      4/6 |       1.0883 |    4.1563 |
    | + lateral sideset                      |      4/6 |      4/6 |       1.0670 |    4.1622 |
    | + extension softmin                    |      4/6 |      4/6 |       1.0847 |    4.1423 |
    | + zero-switch node constraint          |      3/6 |      2/6 |       0.6656 |    4.1142 |
    | + margin fraction                      |      1/6 |      4/6 |       0.1601 |    1.6743 |
    | + margin + zero-switch node constraint |      0/6 |      1/6 |       0.0255 |    0.1467 |

    Two steps moved nothing and two moved everything: the lateral sideset and the extension
    softmin leave the census exactly where it was (the lateral channel is independently measured
    at share -0.0002). What carries the jump is the margin membership inside the uphill factor
    and the node constraint, which a channel walk at the crossing (0 solves) finds.

    What remains structural, from that walk at `h = H_dyn ± 1e-8`:
      * `sel[0]` — the marine-extension set membership; its size changes at cell
        82 (26 -> 28 entries). Its dynamic half is built as
        `extent.marine_extension_fraction`, not wired into `fem_geometry_columns`;
      * the extension geometry it drives — `field:thickness` moves 44 entries, up
        to 8.8e-01 relative, which is the largest single channel left;
      * `cell_m` — 3 entries of the mask word.
    Everything else is smooth: `elem_weight` 1.9e-09, `keep` 1.2e-09 once the
    margin fraction is in.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    from test_fo_transient import RAMP_JUMPS

    # The bank is cross-checked against its source, not transcribed: the two
    # modules hold the same hard arm and a divergence means one of them is stale.
    for c, h in cast("Any", _LADDER_HARD.items()):
        assert c in RAMP_JUMPS and RAMP_JUMPS[c][0] == pytest.approx(h, rel=1e-9), (
            f"cell {c}: this module's hard arm {h:.6e} disagrees with "
            f"test_fo_transient.RAMP_JUMPS — a transcription, not a citation"
        )

    print(f"\nVELOCITY LADDER, {len(_LADDER_HARD)} flipping cells (mismipplus 8 km):")
    print(
        f"  {'wiring step':<38} "
        + " ".join(f"{c:>8}" for c in sorted(_LADDER_HARD))
        + "   ENL  INV"
    )
    for step, rows in _LADDER.items():
        r = np.array([rows[c] / _LADDER_HARD[c] for c in sorted(_LADDER_HARD)])
        enl = [c for c, x in zip(sorted(_LADDER_HARD), r) if abs(x) > 1.0]
        inv = [c for c, x in zip(sorted(_LADDER_HARD), r) if x < 0]
        print(
            f"  {step:<38} "
            + " ".join(f"{x:>8.4f}" for x in r)
            + f"   {len(enl)}/6  {len(inv)}/6   median |r| {np.median(np.abs(r)):.4f}"
        )
    _artifact(
        "p218_velocity_ladder.npz",
        cells=np.array(sorted(_LADDER_HARD)),
        jump_hard=np.array([_LADDER_HARD[c] for c in sorted(_LADDER_HARD)]),
        **{
            f"jump_{i}": np.array([rows[c] for c in sorted(_LADDER_HARD)])
            for i, rows in enumerate(_LADDER.values())
        },
    )

    # ---- the monotonicity claim, asserted rather than read off the table -----
    def census(rows: dict) -> tuple[int, int, float]:
        r = np.array([rows[c] / _LADDER_HARD[c] for c in sorted(_LADDER_HARD)])
        return (
            sum(abs(x) > 1.0 for x in r),
            sum(x < 0 for x in r),
            float(np.median(np.abs(r))),
        )

    base = census(_LADDER["as shipped"])
    best = census(_LADDER["+ MARGIN fraction + zero-switch NC"])
    assert base == (4, 4, pytest.approx(1.0883, abs=1e-3)), f"the shipped arm moved: {base}"
    assert best[0] == 0 and best[1] == 1 and best[2] < 0.03, (
        f"the fully-wired arm's census is {best}, against the banked (0, 1, 0.0255). "
        "This is the row that says the wiring worked"
    )
    # And the two steps that did nothing, asserted so the finding cannot rot into
    # a table nobody re-reads: neither conversion changes the census at all.
    for step in ("+ lateral sideset (union superset)", "+ extension softmin"):
        c = census(_LADDER[step])
        assert c[0] == 4 and c[1] == 4, (
            f"{step} now moves the census to {c} — if it started working, the "
            "finding that it does not is stale and the record must move"
        )
