"""The four disjoint cell sets of a bundle's marine extension, and a misfit's decomposition on them.

Set 1 is the extension targets whose MovingTop surface misses the extended elevation, set 2 the
other targets, set 3 the extension sources that are not targets, set 4 every other cell. A misfit's
decomposition gives each set's additive share and its hop profile from the extension; the bed's
claims on it are checked by `check_bed_decomposition`, which the cross-adjoint rows and their
negative controls drive.
"""

import os
from typing import TYPE_CHECKING

import numpy as np

from jaxmali.reference import pin_mali_modes as _pin_mali_modes

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.parameterizations.extent import FemGeometrySelection
    from jaxmali.solver.fo.head import FOBackend

EXT_ANCHOR_FLOOR = 0.75  # bed's |d| on the 56 extension cells; measured 0.8379
SET1_CONTRAST = 2.0  # set-1 vs set-2 per-cell mean; measured 3.406


def ext_sets(root: str) -> tuple:
    """The four disjoint cell sets — the one implementation of the predicate.

    `set1.size > 0` is the cross-adjoint rows' `_has_inconsistent_targets`, which delegates here
    rather than reimplementing it: two copies of a predicate that scopes a refusal is exactly the
    shape that lets a refusal outlive its cause on one side only.

    Args:
        root: The bundle's directory.

    Returns:
        ``(set1, set2, set3, set4)``: set1 the MovingTop-inconsistent extension targets, set2 the
        other targets, set3 the extension sources that are not themselves targets, set4 every
        other cell.
    """
    from jaxmali.solver.fo.head import FOBackend

    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    try:
        theta = be.theta(None)
        _keep, cell_m, sel = be.edge_semantics(theta)
        bad, src, tgt = _the_moving_top_misses(be, sel, theta)
        n = int(cell_m.size)
    finally:
        be.close()
    set1, set2 = tgt[bad], tgt[~bad]
    set3 = np.setdiff1d(src, tgt)
    on_ext = np.zeros(n, bool)
    on_ext[tgt] = True
    on_ext[set3] = True
    return set1, set2, set3, np.flatnonzero(~on_ext)


def _the_moving_top_misses(be: "FOBackend", sel: "FemGeometrySelection", theta: dict) -> tuple:
    """The extension's targets and sources, and the targets whose MovingTop surface misses.

    Args:
        be: The FO backend.
        sel: The edge semantics' selection.
        theta: The bundle's state.

    Returns:
        ``(bad, src, tgt)``.
    """
    from jaxmali.parameterizations.extent import extended_margin_fields
    from jaxmali.solver.mali.marshal import movingtop_surface

    ext = sel.extension
    tgt, src = np.asarray(ext.target), np.unique(np.asarray(ext.source))
    p, sea = be.static.params, be.static.sea_level
    rho = dict(rho_ice=p["rho_ice"], rho_ocean=p["rho_ocean"])
    thick, elev = extended_margin_fields(
        theta["thickness"], theta["bedTopography"], ext, sea_level=sea, **rho
    )
    s_mt = movingtop_surface(np.asarray(thick), theta["bedTopography"][tgt], **rho)
    bad = np.abs(s_mt - np.asarray(elev)) > 1.0e-6
    return bad, src, tgt


def hop_from_extension(root: str, sets: tuple) -> np.ndarray:
    """Graph distance from the extension set over edge adjacency; 0 on it.

    Separated from `ext_sets` because it is the only part that needs the grid
    file, and the refusal's predicate must not acquire a dependency it does not
    need.

    Args:
        root: The bundle's directory.
        sets: The four cell sets.

    Returns:
        Each cell's hop distance from the extension, 0 on it.
    """
    set1, set2, set3, set4 = sets
    n = int(set1.size + set2.size + set3.size + set4.size)
    on_ext = np.zeros(n, bool)
    for s in (set1, set2, set3):
        on_ext[s] = True
    adj = _cell_adjacency(n, root)
    hop = _hops_from(adj, n, on_ext)
    return hop


def _hops_from(adj: list, n: int, on_ext: np.ndarray) -> np.ndarray:
    """Breadth-first hop counts from the extension cells.

    Args:
        adj: Each cell's neighbours.
        n: The cell count.
        on_ext: Whether each cell is on the extension.

    Returns:
        ``hop``.
    """
    hop = np.full(n, -1)
    hop[on_ext] = 0
    frontier, h = list(np.flatnonzero(on_ext)), 0
    while frontier:
        h += 1
        nxt = []
        for c in frontier:
            for j in adj[c]:
                if hop[j] < 0:
                    hop[j] = h
                    nxt.append(j)
        frontier = nxt
    return hop


def _cell_adjacency(n: int, root: str) -> "list[list[Any]]":
    """Each cell's neighbours across the grid's edges.

    Args:
        n: The cell count.
        root: The bundle's directory.

    Returns:
        ``adj``.
    """
    from jaxmali.mesh.io import load_mpas_mesh

    mesh = load_mpas_mesh(os.path.join(root, "landice_grid.nc"))
    coe = np.asarray(mesh.cells_on_edge)
    adj: list[list[Any]] = [[] for _ in range(n)]
    for a, b in coe:
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].append(b)
            adj[b].append(a)
    return adj


def decompose(d: np.ndarray, sets: tuple) -> dict | None:
    """Additive shares of Sum|d| over the four sets, plus the hop profile.

    Args:
        d: A misfit per cell.
        sets: The four cell sets and the hop distances.

    Returns:
        The total, each set's share, the anchor, the set means and the hop bands, or None where the
        misfit is zero.
    """
    (set1, set2, set3, set4), hop = sets
    tot = float(d.sum())
    if tot <= 0.0:
        return None
    sh = {
        k: float(d[s].sum()) / tot
        for k, s in (("set1", set1), ("set2", set2), ("set3", set3), ("set4", set4))
    }
    tail = d[hop >= 1]
    bands = [
        float(d[(hop >= lo) & (hop <= hi)].sum()) / tot
        for lo, hi in ((1, 1), (2, 4), (5, 9), (10, 19), (20, 10**6))
    ]
    return dict(
        total=tot,
        share=sh,
        anchor=sh["set1"] + sh["set2"] + sh["set3"],
        mean1=float(d[set1].mean()) if set1.size else 0.0,
        mean2=float(d[set2].mean()) if set2.size else 0.0,
        bands=bands,
        tail_within_4=(float(tail[hop[hop >= 1] <= 4].sum()) / float(tail.sum()))
        if tail.sum() > 0
        else 0.0,
        uniform_hop0=float(set1.size + set2.size + set3.size) / float(hop.size),
    )


def check_bed_decomposition(
    dec: dict, floor: float = EXT_ANCHOR_FLOOR, contrast: float = SET1_CONTRAST
) -> None:
    """The bed claims, factored out so the negative controls can drive them.

    Args:
        dec: The bed's decomposition.
        floor: The extension anchor's floor.
        contrast: The inconsistent targets' contrast floor.
    """
    assert dec["anchor"] >= floor, (
        f"bed's |ours-mali| is only {dec['anchor']:.4f} on the 56 marine-extension "
        f"cells, below the recorded {floor:.2f} (measured 0.8379). The divergence is "
        "no longer anchored on the mechanism's own footprint, so either the mechanism "
        "moved or the bank did — the record reasons FROM this anchoring"
    )
    r = dec["mean1"] / dec["mean2"] if dec["mean2"] > 0 else float("inf")
    assert r >= contrast, (
        f"set-1 (MovingTop-inconsistent targets) per-cell mean {dec['mean1']:.4f} is only "
        f"{r:.3f}x set-2's {dec['mean2']:.4f}, below {contrast:.1f} (measured 3.406). "
        "The predicate `_has_inconsistent_targets` selects on exactly this contrast; "
        "without it the predicate does not discriminate and the refusal it scopes is "
        "selecting an arbitrary cell set"
    )
