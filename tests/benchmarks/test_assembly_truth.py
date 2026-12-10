"""The assembly-truth instrument.

Bundles ``assemblytruth_{dome2km,mismip8km}`` carry Albany's own assembled system per Newton
iterate: exact ``(sol-k, rhs-k)`` pairs (``x_k``, ``F(x_k)``, written in the same call under shared
counters, ``Albany_Application.cpp:1466-1511``), pruned ``jac-k`` fills, the row-gid map files, and
the extruded FEM mesh (``IceSheet.exo``). FEM development iterates against these banked files with
no container in the loop; this gate proves the instrument itself:

1. the triple count is asserted (an empty bank cannot pass);
2. the DOF decode is a proven bijection: exactly one ordering hypothesis (layer-major vs cell-major
   node gids) decodes every row gid onto ``active cells x interfaces x 2 components`` with full
   coverage and no duplicates, the decoded cell set equals ``mali_masks``' Albany-active set, and
   re-encoding reproduces the gid array bitwise: the round-trip;
3. the converged pair behaves like one (last |F| well below first |F|).
"""

import glob
import os
import types
from collections.abc import Callable

import numpy as np
import pytest
import xarray as xr

pytestmark = pytest.mark.benchmark

_BUNDLES = (
    "assemblytruth_dome2km",
    "assemblytruth_mismip8km",
    "assemblytruth_humboldt3km",
    "assemblytruth_shelf_carved",
)


def _read_mm_vector(path: str) -> np.ndarray:
    from jaxmali.solver.mali import dofmap

    return np.asarray(dofmap.read_mm_array(path))


def _bank(suite_bundle: Callable[[str], str], bundle_name: str) -> types.SimpleNamespace:
    """A bundle's bank: its pairs and fills, counted, its FEM cells and its rows' gids.

    Args:
        suite_bundle: The fixture that stages a bundle and gives its path.
        bundle_name: The bundle.

    Returns:
        The pairs' and fills' files, the cells, the interfaces, the FEM cells and the rows' gids.
    """
    from jaxmali.core.config import config_from_template
    from jaxmali.parameterizations.extent import (
        load_mask_adjacency,
        mali_masks,
    )

    root = suite_bundle(bundle_name)
    sols = sorted(glob.glob(os.path.join(root, "sol-*.mm")))
    rhss = sorted(glob.glob(os.path.join(root, "rhs-*.mm")))
    jacs = sorted(glob.glob(os.path.join(root, "jac-*.mm")))
    assert len(sols) >= 2 and len(sols) == len(rhss), "the bank must hold >= 2 (sol, rhs) pairs"
    assert len(jacs) >= 2, "the bank must hold >= 2 Jacobian fills"

    grid = os.path.join(root, "landice_grid.nc")
    cfg = config_from_template(root)
    with xr.open_dataset(grid) as g:
        h = g["thickness"].values.squeeze().astype(np.float64)
        bed = g["bedTopography"].values.squeeze().astype(np.float64)
        n_cells = g.sizes["nCells"]
        n_if = g.sizes["nVertLevels"] + 1
    _, vertex_m, _ = mali_masks(
        load_mask_adjacency(grid),
        h,
        bed,
        rho_ice=cfg.rho_ice,
        rho_ocean=cfg.rho_ocean,
        sea_level=cfg.sea_level,
        dynamic_thickness=cfg.dynamic_thickness,
    )
    # The FEM node set: triangulation vertices' cells (active + the extension
    # ring), decoded by the same helper the adjoint's dgdp path uses.
    from jaxmali.solver.mali import dofmap

    active = np.sort(np.unique(np.asarray(dofmap.fem_vertex_cells(grid, vertex_m))))

    map_raw = _read_mm_vector(os.path.join(root, "rhs_map-000.mm"))
    gids = map_raw[0::2].astype(np.int64)  # interleaved (gid, pid), the dgdp convention
    return types.SimpleNamespace(
        sols=sols, rhss=rhss, jacs=jacs, n_cells=n_cells, n_if=n_if, active=active, gids=gids
    )


@pytest.mark.parametrize("bundle_name", _BUNDLES)
def test_dof_decode_is_a_bijection(suite_bundle: Callable[[str], str], bundle_name: str) -> None:
    """The DOF decode is a bijection, and the bank's converged pair behaves like one.

    Args:
        suite_bundle: The fixture that stages a bundle and gives its path.
        bundle_name: The bundle.
    """
    bank = _bank(suite_bundle, bundle_name)
    n_rows = bank.gids.size
    assert n_rows == 2 * bank.active.size * bank.n_if, (
        f"{bundle_name}: {n_rows} rows vs 2 x {bank.active.size} FEM cells x {bank.n_if} interfaces"
    )

    comp = bank.gids % 2
    node = bank.gids // 2  # 0-based FEM node gid
    stride = int(bank.active.max()) + 1  # the dgdp convention (`solver.fo.assembly`)

    def decode(hypothesis: str) -> tuple[np.ndarray, np.ndarray]:
        if hypothesis == "layer_major":  # node = il * stride + cell (the dgdp decode)
            il, cell = np.divmod(node, stride)
            return il, cell
        il = node % bank.n_if  # cell-major: node = cell * n_if + il
        cell = node // bank.n_if
        return il, cell

    verdicts = {}
    for hyp in ("layer_major", "cell_major"):
        il, cell = decode(hyp)
        ok = (
            (il < bank.n_if).all()
            and (cell < bank.n_cells).all()
            and np.unique(np.stack([cell, il, comp]), axis=1).shape[1] == n_rows
            and np.array_equal(np.unique(cell), bank.active)
        )
        verdicts[hyp] = bool(ok)
    assert sum(verdicts.values()) == 1, f"ordering not uniquely decoded: {verdicts}"
    hyp = next(k for k, v in verdicts.items() if v)

    # Round-trip: re-encode the decoded triples -> the gid array, bitwise.
    il, cell = decode(hyp)
    node_re = il * stride + cell if hyp == "layer_major" else cell * bank.n_if + il
    np.testing.assert_array_equal(bank.gids, node_re * 2 + comp)

    # The converged pair behaves like one: last |F| well below first |F|.
    f_first = np.abs(_read_mm_vector(bank.rhss[0])).max()
    f_last = np.abs(_read_mm_vector(bank.rhss[-1])).max()
    assert f_last < 1e-3 * f_first, (f_first, f_last)

    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    with open(os.path.join(art_dir, f"assembly_truth_{bundle_name}.json"), "w") as f:
        import json

        json.dump(
            dict(
                ordering=hyp,
                n_rows=int(n_rows),
                n_active=int(bank.active.size),
                pairs=len(bank.sols),
                jacs=[os.path.basename(j) for j in bank.jacs],
                f_first=float(f_first),
                f_last=float(f_last),
            ),
            f,
            indent=1,
        )
    print(f"\n{bundle_name}: ordering={hyp}, rows={n_rows}, |F| {f_first:.3e} -> {f_last:.3e}")
