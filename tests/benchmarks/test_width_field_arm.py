"""The field arm: every ramp site swept against MALI's own law.

A file of its own, and why. The closest instrument is `tests/unit/test_velocity_inputs.py`, which
carries the variants' bitwise hard-limit rows at law level, but in the fast tier on synthetic
meshes; the field arm needs a staged bundle with a real marine margin, because a fixture with no
cells near a threshold cannot fail. `tests/petsc/test_fo_transient.py` owns the trajectory sweep and
costs 130 s of solves. This row is the third thing: law level, all sites, 0 solves.

What it measures, per site per width:

* **Set match**: `(m > 1/2) == MALI's boolean`, expected exact at every width, and asserted. The
  kernel holds it by construction (a centred monotone ramp has `rho(0) = 1/2`, so `0.5 > 0.5` is
  False exactly as MALI's `0 > 0` is); this row holds it for the kernel as composed at each site,
  where the wrappers, the demotion product and each logical or taken as a `max` could break it
  unseen by that argument.
* **Field divergence**: `||m - boolean||`. Its fitted order is the result, not a pass criterion:
  asserting an order would encode the answer in the instrument, and the sweep exists to find what
  each construction costs.
* **Band occupancy**: the count of fractional entries, the cheap discriminator, which decides
  whether the divergence can fall.

Coverage is asserted, because a law-level sweep is the easiest vacuous gate to write: the boolean
must be non-trivial (neither all-on nor all-off), and the band occupied at the widest width. A site
that reads identically zero is reported as inert on this fixture rather than passing quietly: the
sites a gate cannot see are the ones most likely to carry physics it should.

The bitwise reference is each site's own boolean, never a better kernel. For GLP that is
`albany_grounded`, the `hard` mode, not `cut`. `cut` is a different integral (the exact sub-element
geometry), and can never be a bitwise target for a ramp: it is the mode more exact than MALI, and
its 0.3988 m against MALI's trajectory is a chosen departure, not an error to converge away.
"""

import math
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import Any, TypedDict

    import jax

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.parameterizations.extent import MarineExtension

    _Densities = TypedDict("_Densities", {"rho_ice": float, "rho_ocean": float})

pytestmark = [pytest.mark.benchmark]

_BUNDLE = "assemblytruth_humboldt3km"
#: Ten octaves. The widest is the domain bound `2 * H_dyn`. The narrow end clears every site's
#: occupancy: at seven octaves three sites keep occupancy 1, which reads as a latch (a cell exactly
#: on the threshold reads rho(0) = 1/2 at every width) but is not one; there is no tie. On the
#: banked fields the arguments at those cells are -1.383140863637e-01 (cell 1773, shared by
#: `floating_fraction` and `albany_grounded_fraction`, whose arguments are exact negatives of each
#: other) and +4.949268288638e-02 (cell 202, `front_fractions`): small but nonzero, none exactly
#: 0.0 in f64, and none on a round input. The occupancy count counts `0 < m < 1` strictly, so a
#: cell at m = 0.0017 (essentially saturated) reads as fractional; two more octaves clear them all.
_WIDTHS = (
    20.0,
    10.0,
    5.0,
    2.5,
    1.25,
    0.625,
    0.3125,
    0.15625,
    0.078125,
    0.0390625,
)

#: The one site whose output is not a membership fraction. The softmin returns the selected fields
#: (thickness, elevation) of the extension's source cell, not a fraction in [0, 1], so `m > 1/2`
#: has no meaning there, and the set arm does not apply rather than passing. Its discrete
#: analogue, that the softmin's dominant weight picks the argmin's source, is what the softmin's
#: own row in `test_velocity_inputs.py` gates; this row measures the field.
_SET_ARM_NA = {
    "marine_extension_softmin_fields": (
        "output is a SELECTED FIELD (the source cell's thickness), not a membership "
        "fraction, so there is no `m > 1/2` to compare against a boolean. The selection "
        "itself is gated by the softmin's own row in test_velocity_inputs.py"
    ),
}

#: The sites whose band is empty on this fixture at every width: reported, never passed silently,
#: each with the fixture that would exercise it.
_INERT_HERE = {
    "marine_extension_fraction": (
        "the bed ramp gates `-bed` and humboldt's extension set has no cell within half a "
        "width of bed = 0, so the ramp is identically the boolean at every width. It owes "
        "a fixture whose extension candidates straddle the shoreline; the marine-extension "
        "inversion row "
        "already records that 4 of 5 staged bundles are degenerate on this axis"
    ),
}


def _sites(
    grid_path: str, mesh: "Mesh", cfg: "Config"
) -> dict[str, tuple[Callable[[], np.ndarray], Callable[[float], np.ndarray]]]:
    """Every registered ramp site's boolean law and smooth law, at the grid file's state.

    No solver is constructed: the laws are pure `(mesh, state, config) -> field`, so the row reads
    its state from the grid file, which also keeps it out of the `petsc` tier.

    Args:
        grid_path: The bundle's grid file.
        mesh: Its mesh.
        cfg: The bundle's configuration.

    Returns:
        Each site's name, to its boolean law and its smooth law at a width.
    """
    import netCDF4

    from jaxmali.parameterizations import extent as E
    from jaxmali.parameterizations import front as F

    adj = E.load_mask_adjacency(grid_path)
    with netCDF4.Dataset(grid_path) as ds:
        h = np.asarray(ds["thickness"][0, :], dtype=np.float64)
        bed = np.asarray(ds["bedTopography"][0, :], dtype=np.float64)
    rho: _Densities = dict(rho_ice=cfg.rho_ice, rho_ocean=cfg.rho_ocean)
    sl, hd = cfg.sea_level, cfg.dynamic_thickness
    cm, _vm, em = E.mali_masks(adj, h, bed, sea_level=sl, dynamic_thickness=hd, **rho)
    dyn = (np.asarray(cm).astype(np.int64) & E.MASK_DYNAMIC_ICE) != 0
    marg = (np.asarray(em).astype(np.int64) & E.MASK_DYNAMIC_MARGIN) != 0
    dynf = jnp.asarray(dyn, dtype=jnp.float64)

    def _ext() -> "MarineExtension":
        """The marine extension at the grid file's state.

        Returns:
            Each extended cell's source.
        """
        return E.marine_extension_map(
            adj, jnp.asarray(h), cast("np.ndarray", jnp.asarray(bed)), cm, **rho
        )

    return {
        "dynamic_fraction": (
            lambda: np.asarray(dyn, dtype=np.float64),
            lambda w: np.asarray(
                E.dynamic_fraction(
                    jnp.asarray(h),
                    dynamic_thickness=hd,
                    width=w,
                    adj=adj,
                    bed_topography=jnp.asarray(bed),
                    sea_level=sl,
                    **rho,
                )
            ),
        ),
        "demotion_fraction": (
            lambda: np.asarray(
                E.demotion_boolean(jnp.asarray(h), adj, jnp.asarray(bed), sea_level=sl, **rho),
                dtype=np.float64,
            ),
            lambda w: np.asarray(
                E.demotion_fraction(
                    jnp.asarray(h), adj, jnp.asarray(bed), width=w, sea_level=sl, **rho
                )
            ),
        ),
        "floating_fraction": (
            lambda: np.asarray(
                E.floating_cells(jnp.asarray(h), jnp.asarray(bed), sea_level=sl, **rho),
                dtype=np.float64,
            ),
            lambda w: np.asarray(
                E.floating_fraction(jnp.asarray(h), jnp.asarray(bed), sea_level=sl, width=w, **rho)
            ),
        ),
        "albany_grounded_fraction": (
            lambda: np.asarray(
                E.albany_grounded(jnp.asarray(h), jnp.asarray(bed), **rho), dtype=np.float64
            ),
            lambda w: np.asarray(
                E.albany_grounded_fraction(jnp.asarray(h), jnp.asarray(bed), width=w, **rho)
            ),
        ),
        "marine_extension_fraction": (
            lambda: np.asarray(E.marine_extension_fraction(adj, dynf, jnp.asarray(bed))),
            lambda w: np.asarray(E.marine_extension_fraction(adj, dynf, jnp.asarray(bed), width=w)),
        ),
        "uphill_margin_fraction": (
            lambda: np.asarray(
                E.uphill_margin_edges(
                    adj,
                    jnp.asarray(h),
                    jnp.asarray(bed),
                    cast("jax.Array", cm),
                    cast("jax.Array", em),
                    sea_level=sl,
                    **rho,
                ),
                dtype=np.float64,
            ),
            lambda w: np.asarray(
                E.uphill_margin_fraction(
                    adj, jnp.asarray(h), jnp.asarray(bed), dynf, marg, sea_level=sl, width=w, **rho
                )
            ),
        ),
        "marine_extension_softmin_fields": (
            lambda: np.asarray(
                E.extended_margin_fields(
                    jnp.asarray(h), jnp.asarray(bed), _ext(), sea_level=sl, **rho
                )[0]
            ),
            lambda w: np.asarray(
                E.marine_extension_softmin_fields(
                    adj,
                    jnp.asarray(h),
                    jnp.asarray(bed),
                    _ext(),
                    cm,
                    sea_level=sl,
                    width=w,
                    **rho,
                )[0]
            ),
        ),
        # `front_geometry.dynamic_bit` is the one spelling of rank 2's dynamic leaf (stage 1;
        # `mali_masks` has two), and both arms route through it, which is what
        # `thresholds.RAMP_SITES` names: the two lambdas below reach it through its callers with
        # `adj=None`, which is the registered site (the toy path's stage-1 ramp; the two-stage form
        # with adjacency is `dynamic_fraction`'s own row, swept separately above).
        "dynamic_bit": (
            lambda: np.asarray(
                F.front_masks(jnp.asarray(h), jnp.asarray(bed), cfg)[2], dtype=np.float64
            ),
            lambda w: np.asarray(
                F.front_fractions(mesh, jnp.asarray(h), jnp.asarray(bed), cfg, width=w)[2]
            ),
        ),
    }


def _sweep(sites: dict) -> dict:
    """Each site's boolean, and its smooth law against it at every width.

    Args:
        sites: Each site's two laws (`_sites`).

    Returns:
        Each site's name, to its boolean and, per width, the width, whether the sets match, the
        mean and largest divergence, and the band's occupancy.
    """
    rows = {}
    for name, (boolean, smooth) in sites.items():
        b = boolean()
        per = []
        for w in _WIDTHS:
            m = smooth(w)
            per.append(
                (
                    w,
                    bool(((m > 0.5) == (b > 0.5)).all()),
                    float(np.abs(m - b).sum() / b.size),
                    float(np.abs(m - b).max()),
                    int(((m > 0.0) & (m < 1.0)).sum()),
                )
            )
        rows[name] = (b, per)
    return rows


def _bank(rows: dict) -> None:
    """Write the sweep to the run's artifacts.

    Args:
        rows: The sweep (`_sweep`).
    """
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"p214_field_arm_{_BUNDLE}.npz"),
        widths=np.array(_WIDTHS),
        **cast(
            "dict[str, Any]",
            {
                f"{k}__{f}": np.array([r[i] for r in v[1]])
                for k, v in rows.items()
                for i, f in enumerate(("w", "set", "l1", "linf", "occ"))
            },
        ),
    )


def _report(rows: dict) -> None:
    """Print the sweep: each site's measures per width, its fitted order, and where it is exact.

    The order is the slope of the mean divergence against the width, on a log-log fit over the
    widths where it is nonzero; it is reported, never asserted.

    Args:
        rows: The sweep (`_sweep`).
    """
    report = []
    for name, (b, per) in rows.items():
        live = [(w, l1) for w, _s, l1, _li, _o in per if l1 > 0]
        fit = float("nan")
        if len(live) >= 3:
            xs = [math.log(w) for w, _ in live]
            ys = [math.log(v) for _, v in live]
            n = len(xs)
            mx, my = sum(xs) / n, sum(ys) / n
            fit = sum((a - mx) * (c - my) for a, c in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
        zeros = [w for w, _s, l1, _li, _o in per if l1 == 0.0]
        bitwise_at = max(zeros) if zeros else float("nan")
        report.append(
            f"\n  {name}  (boolean ON {int((b > 0.5).sum())} of {b.size}, "
            f"FITTED ORDER {fit:.4f} — the RESULT, not a criterion; "
            f"BITWISE at w <= {bitwise_at:g})\n"
            + f"    {'w':>8} {'set':>8} {'L1/N':>11} {'Linf':>11} {'occ':>5}\n"
            + "\n".join(
                f"    {w:>8.4f} {'EXACT' if s else 'DIFFERS':>8} {l1:>11.3e} {li:>11.3e} {o:>5d}"
                for w, s, l1, li, o in per
            )
        )
    print(
        f"\nFIELD ARM on {_BUNDLE}, {len(rows)} ramp sites x {len(_WIDTHS)} widths, "
        "0 solves:" + "".join(report)
    )


def _set_arm(rows: dict) -> None:
    """Clause 1, the set arm: `m > 1/2` is MALI's boolean at every width, where the arm applies.

    Args:
        rows: The sweep (`_sweep`).
    """
    for name, (_b, per) in rows.items():
        if name in _SET_ARM_NA:
            continue
        bad = [w for w, s, *_ in per if not s]
        assert not bad, (
            f"{name}: `m > 1/2` differs from MALI's boolean at widths {bad}. The kernel is "
            "centred and monotone so this holds structurally (the ramp census) — a failure here "
            "means the SITE's composition breaks it (a wrapper, the demotion product, an "
            "OR->max), which the structural argument cannot see. Every 'bitwise set' claim about "
            "this site is void until it is fixed"
        )

    assert set(_SET_ARM_NA) <= set(rows), (
        f"a SET-arm exemption names a site that is not swept: "
        f"{sorted(set(_SET_ARM_NA) - set(rows))}"
    )
    for name, why in _SET_ARM_NA.items():
        assert len(why) > 80, f"{name}: SET arm exempted with no stated reason"


def _coverage(rows: dict) -> list[str]:
    """Clause 2, coverage: the sweep can measure something at every site.

    A membership site's boolean is neither all-on nor all-off, and its band is occupied at the
    widest width, or the site is declared inert here with the fixture it owes.

    Args:
        rows: The sweep (`_sweep`).

    Returns:
        The sites inert on this fixture.
    """
    inert = []
    for name, (b, per) in rows.items():
        if name in _SET_ARM_NA:
            # not a membership fraction, so "all-on" is meaningless here: its coverage is that
            # the extension set exists and that the widths move the selected field, otherwise
            # the sweep measures an inactive law
            assert b.size > 0, f"{name}: the extension set is empty on {_BUNDLE}"
            assert per[0][2] > 0.0, (
                f"{name}: the widest width moves the selected field by exactly 0, so the "
                "softmin is degenerate on this fixture and the sweep measures nothing"
            )
            continue
        on = int((b > 0.5).sum())
        assert 0 < on < b.size, (
            f"{name}: MALI's boolean is {'all-on' if on else 'all-off'} on {_BUNDLE} "
            f"({on} of {b.size}), so the ramp has no threshold to straddle here"
        )
        if per[0][4] == 0:
            inert.append(name)
    assert set(inert) == set(_INERT_HERE), (
        f"the inert-site set moved to {sorted(inert)}, declared {sorted(_INERT_HERE)}. A "
        "site whose band is EMPTY at the widest width measures nothing on this fixture, "
        "and it must be REPORTED with the fixture it owes rather than passing quietly"
    )
    for name in inert:
        assert len(_INERT_HERE[name]) > 80, f"{name}: inert here with no fixture named"
    return inert


def _reaches_bitwise(rows: dict) -> None:
    """Clause 3: every active site reaches its boolean exactly within the swept range.

    This is the strongest statement the row makes, stronger than any order: the error does not
    merely converge, it terminates, since compact support makes the ramp exactly the boolean once
    the band empties. No argument on this fixture is exactly zero, so no cell latches on a tie; the
    order summarises the approach, and this is the result.

    Args:
        rows: The sweep (`_sweep`).
    """
    not_bitwise = []
    for name, (_b, per) in rows.items():
        if name in _INERT_HERE:
            continue  # identically the boolean at every width; nothing to reach
        if not any(l1 == 0.0 for _w, _s, l1, _li, _o in per):
            not_bitwise.append((name, per[-1][2]))
    assert not not_bitwise, (
        "these sites never reach EXACTLY zero within the swept range: "
        + ", ".join(f"{n} (L1/N {v:.3e} at the narrow end)" for n, v in not_bitwise)
        + ". Compact support guarantees termination once the band empties, so either "
        "the range is still too wide for some cell — which is what the "
        "extension found and what made the 'tie' reading wrong — or a ramp on that "
        "path is not compactly supported"
    )


def test_the_field_arm_sweeps_every_ramp_site_against_malis_own_law(
    suite_bundle: Callable[[str], str],
) -> None:
    """Every ramp site against MALI's own law: the sets match exactly, the divergence is reported.

    Each site's smooth law is swept over the widths against its boolean (`_sweep`), the sweep is
    banked and printed with each site's fitted order, and four clauses hold: the set arm
    (`_set_arm`), coverage (`_coverage`), every active site reaching its boolean exactly
    (`_reaches_bitwise`), and the register and the sweep covering the same sites.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    from jaxmali.core.config import config_from_template
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.parameterizations import thresholds as th

    root = suite_bundle(_BUNDLE)
    if not os.path.exists(os.path.join(root, "landice_grid.nc")):
        pytest.skip(f"{_BUNDLE} not staged: no landice_grid.nc at {root}")
    grid = os.path.join(root, "landice_grid.nc")
    mesh = load_mpas_mesh(grid)
    cfg = config_from_template(root)
    sites = _sites(grid, mesh, cfg)
    rows = _sweep(sites)
    _bank(rows)
    _report(rows)
    _set_arm(rows)
    inert = _coverage(rows)
    _reaches_bitwise(rows)

    # (4) the register and the sweep cover the same sites
    swept = set(rows)
    registered = {r.func for r in th.RAMP_SITES}
    assert swept == registered, (
        f"the field arm sweeps {sorted(swept)} and the register holds {sorted(registered)}. "
        "A registered ramp with no sweep is a width nobody has priced"
    )
    print(
        f"\n  INERT ON THIS FIXTURE (reported, not passed): {sorted(inert)} — "
        + "; ".join(f"{k}: {v[:90]}..." for k, v in _INERT_HERE.items())
    )
