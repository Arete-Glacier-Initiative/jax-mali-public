"""The MovingTop geometry-consistency gate.

With ``ice_thickness`` registered, Albany's ``Adjust Surface Height`` rebuilds the mesh node-wise
from the ``(thickness, bed)`` pair we hand it. Two failure modes, different in kind, different
instruments:

- **Off, so no path** is a configuration failure, for the code that builds Albany's deck to guard.
  Not this file's job.
- **On but inconsistent** is a numerical failure no configuration check can see: the deck is right
  and the values disagree, so the adjoint linearises a state the forward never solved
  (marine-extension nodes off by tens of metres without the ``movingtop_consistent_bed`` shim).
  This gate asserts the invariant directly: the elevation the mesh updater rebuilds from the
  marshaled thickness and the bed we actually feed (``marshal.movingtop_surface`` on the shim's
  output) reproduces MALI's marshaled elevation, to a bound, on every staged Albany fixture.

Why coverage is asserted rather than assumed: the inconsistency reads structurally zero on MISMIP+ —
its calving front is all-floating, so every idealised fixture passes no matter what, which is
exactly how the original bug stayed hidden. The marine-margin row therefore asserts the fixture has
marine-extension nodes the shim actually rewrites, and runs the negative control: with the shim
disabled (true bed fed to the mirror) the gate must go red there. Host-side numpy throughout — no
container; the mirrors themselves are pinned to Albany by a bitwise forward
(``movingtop_consistent_bed``'s docstring).
"""

import glob
import json
import os
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import xarray as xr

from jaxmali.core.config import Config, config_from_template
from jaxmali.parameterizations import extent
from jaxmali.runtime.records import artifacts_dir
from jaxmali.solver.mali import marshal

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _MarineExtensionMapOptions = TypedDict(
        "_MarineExtensionMapOptions", {"rho_ice": float, "rho_ocean": float, "sea_level": float}
    )

pytestmark = pytest.mark.benchmark

REFERENCE_DIR = os.environ.get("JAXMALI_REFERENCE_DIR")

# The shim's own consistency threshold: post-shim reconstruction is exact by
# construction (s = bed_src + H_src bit-identical to MALI's lower_src + H_src).
_RECON_BOUND_M = 1.0e-6
# Negative-control floor: the unshimmed inconsistency reaches tens of metres; anything above 1 m is
# unambiguously the failure mode, not round-off.
_NEGATIVE_FLOOR_M = 1.0


def _fixture_runs() -> list[tuple[str, str]]:
    """Every staged fixture Albany solves: a run dir holding the deck, the namelist and the grid.

    Bundles and templates both (humboldt is a template; the marine-margin fixture must not be
    exempt, that is the fixture-cannot-fail shape this gate exists to kill).

    Returns:
        Each fixture's name and run directory.
    """
    if REFERENCE_DIR is None:
        return []
    roots = glob.glob(
        os.path.join(REFERENCE_DIR, "jaxmali-reference", "*", "bundles", "*")
    ) + glob.glob(os.path.join(REFERENCE_DIR, "jaxmali-reference", "*", "templates", "*"))
    runs: dict[Any, Any] = {}
    for root in sorted(roots):
        decks = glob.glob(os.path.join(root, "**", "albany_input.yaml"), recursive=True)
        for deck in sorted(decks):
            d = os.path.dirname(deck)
            if os.path.exists(os.path.join(d, "landice_grid.nc")) and os.path.exists(
                os.path.join(d, "namelist.landice")
            ):
                runs.setdefault(os.path.basename(root), d)
                break
    return sorted(runs.items())


def _fed_bed(
    run: str,
) -> tuple[Config, np.ndarray, np.ndarray, dict, np.ndarray, extent.MarineExtension, np.ndarray]:
    """The bed the shim gives Albany for one fixture, by masks, then extension, then shim.

    Args:
        run: The fixture's run directory.

    Returns:
        The case's configuration, its thickness and bed, the densities and sea level, the cell mask,
        the marine extension and the bed fed.
    """
    cfg = config_from_template(run)
    grid = os.path.join(run, "landice_grid.nc")
    adj = extent.load_mask_adjacency(grid)
    with xr.open_dataset(grid) as g:
        h = g["thickness"].values.squeeze().astype(np.float64)
        bed = g["bedTopography"].values.squeeze().astype(np.float64)
        diri = (
            np.ascontiguousarray(g["dirichletVelocityMask"].values.squeeze(), dtype=np.int32)
            if "dirichletVelocityMask" in g
            else None
        )
    rho: _MarineExtensionMapOptions = dict(
        rho_ice=cfg.rho_ice, rho_ocean=cfg.rho_ocean, sea_level=cfg.sea_level
    )
    cell_mask, _, _ = extent.mali_masks(
        adj, h, bed, dynamic_thickness=cfg.dynamic_thickness, dirichlet_mask=diri, **rho
    )
    ext = extent.marine_extension_map(adj, h, bed, cell_mask, **rho)
    bed_fed = marshal.movingtop_consistent_bed((h, bed, ext), **rho)
    return cfg, h, bed, cast("dict[str, Any]", rho), cell_mask, ext, bed_fed


def _marshaled_pair(
    h: np.ndarray, bed: np.ndarray, ext: extent.MarineExtension, rho: dict, cell_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MALI's marshaled pair per FEM cell, and the cells the invariant checks.

    The pair is (H, lower+H) on dynamic ice, the extension's clamped copy at marine targets
    (eps=1.0, the shim's own frame, gated by the humboldt bitwise forward). The non-marine extension
    ring is excluded with its reason: it extends to constants with no H-dependence, and the adjoint
    zeroes it after routing.

    Args:
        h: The thickness.
        bed: The bed.
        ext: The marine extension.
        rho: The densities and sea level.
        cell_mask: The cell mask.

    Returns:
        The marshaled thickness and elevation, and the checked cells.
    """
    thick_m = h.copy()
    elev_m = np.asarray(extent.lower_surface(h, bed, **rho)) + h
    if ext.target.size:
        thick_e, elev_e = extent.extended_margin_fields(h, bed, ext, eps=1.0, **rho)
        thick_m[ext.target] = np.asarray(thick_e)
        elev_m[ext.target] = np.asarray(elev_e)
    check = (np.asarray(cell_mask, dtype=np.int64) & extent.MASK_DYNAMIC_ICE) != 0
    check[ext.target] = True
    return thick_m, elev_m, check


def _reconstruction(run: str) -> dict:
    """The invariant's numbers for one fixture, by the pipeline that gives Albany its bed.

    The pipeline is masks, then the marine extension, then the shim. The numbers are the marshaled
    ``(thickness, elevation)`` per FEM cell, the rebuilt elevation from (marshaled thickness, fed
    bed), and the same with the shim disabled (true bed) for the negative control.

    Args:
        run: The fixture's run directory.

    Returns:
        The checked and extension cells' counts, the shimmed cells' count, and the largest residual
        with the shim and without it.
    """
    cfg, h, bed, rho, cell_mask, ext, bed_fed = _fed_bed(run)
    thick_m, elev_m, check = _marshaled_pair(h, bed, ext, rho, cell_mask)

    r = dict(rho_ice=cfg.rho_ice, rho_ocean=cfg.rho_ocean)
    resid_shim = np.abs(marshal.movingtop_surface(thick_m, bed_fed, **r) - elev_m)
    resid_true = np.abs(marshal.movingtop_surface(thick_m, bed, **r) - elev_m)
    return dict(
        n_checked=int(check.sum()),
        n_extension=int(ext.target.size),
        n_shimmed=int((bed_fed != bed).sum()),
        max_resid_shim_m=float(resid_shim[check].max()),
        max_resid_unshimmed_m=float(resid_true[check].max()),
    )


def _bank(name: str, res: dict) -> None:
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    # one file per fixture: the fixtures run on separate workers
    with open(os.path.join(art_dir, f"movingtop_invariant_{name}.json"), "w") as f:
        json.dump(res, f, indent=1)


_CASES = _fixture_runs()


@pytest.mark.parametrize("name,run", _CASES, ids=[n for n, _ in _CASES])
def test_movingtop_reconstruction_consistent(name: str, run: str) -> None:
    """The invariant, on every staged Albany fixture.

    The elevation the mesh updater rebuilds from the (thickness, bed) pair the backend feeds equals
    MALI's marshaled elevation on the checked FEM cells.

    Args:
        name: The fixture.
        run: Its run directory.
    """
    res = _reconstruction(run)
    _bank(name, res)
    print(
        f"\n{name}: checked {res['n_checked']} cells, extension {res['n_extension']}, "
        f"shimmed {res['n_shimmed']}, max resid {res['max_resid_shim_m']:.3e} m "
        f"(unshimmed {res['max_resid_unshimmed_m']:.3e})"
    )
    assert res["max_resid_shim_m"] <= _RECON_BOUND_M, (
        f"{name}: MovingTop rebuilds an elevation {res['max_resid_shim_m']:.3e} m off "
        "MALI's marshaled one — the adjoint would linearise a state the forward "
        "never solved (the ON-but-inconsistent failure mode)"
    )


def test_movingtop_shim_is_load_bearing_on_humboldt() -> None:
    """Coverage and the negative control, on the one staged fixture where the failure mode is live.

    The fixture has a real marine margin over locally deepening bed. It must have shim-rewritten
    extension nodes (a vacuous pass here means the gate lost its teeth), and disabling the shim must
    send the reconstruction red.
    """
    cases = dict(_CASES)
    run = cases.get("humboldt-3km")
    if run is None:
        pytest.skip("humboldt-3km template not staged under the reference dir")
    res = _reconstruction(run)
    _bank("humboldt-3km(control)", res)
    assert res["n_extension"] > 0, "humboldt lost its marine-extension nodes"
    assert res["n_shimmed"] > 0, (
        "the consistency shim rewrites NOTHING on humboldt — the gate is vacuous "
        "and the ON-but-inconsistent failure mode is uncovered"
    )
    assert res["max_resid_unshimmed_m"] > _NEGATIVE_FLOOR_M, (
        "negative control failed: with the shim disabled the reconstruction still "
        f"agrees ({res['max_resid_unshimmed_m']:.3e} m) — the gate could not detect "
        "the failure it exists for"
    )
    assert res["max_resid_shim_m"] <= _RECON_BOUND_M
