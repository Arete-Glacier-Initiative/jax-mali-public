"""The COO assembly path, against the CSR one.

The finding this row pins: `setValuesCOO` does not gate bitwise against CSR on CPU. The pattern is
identical entry for entry, but PETSc's COO reduction sums each slot in its own (pairwise) order, so
its values differ at round-off: the same disqualification as `np.add.reduceat`, which sums each
segment pairwise, not left-to-right. The consequence: adopting COO for the fill would degrade the
bitwise np-invariance standard to a tolerance, so the device route remains the sorted-segment
`segment_sum` (bitwise, already built and gated) feeding `setValuesCSR`; COO stays available for a
future PETSc-side-device fill where the bitwise standard has already been ceded.

The stream construction mirrors the pattern build's own rule
(`jacobian.build_fo_jacobian_vectorised`): a constrained row keeps only its diagonal (pairs dropped
via PETSc's negative-index convention), a constrained column keeps its slot in free rows with the
contribution zeroed.
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.assembly import FOGrid
    from jaxmali.solver.fo.jacobian import FOJacobian

pytestmark = pytest.mark.benchmark
petsc4py = pytest.importorskip("petsc4py")

_BUNDLE = "assemblytruth_mismip8km"


def _csr(
    suite_bundle: Callable[[str], str],
) -> tuple["FOGrid", "FOJacobian", np.ndarray, np.ndarray, np.ndarray, int]:
    """The bank's grid and Jacobian pattern, its blocks at a random velocity, and their CSR values.

    Args:
        suite_bundle: The fixture that stages a bundle and gives its path.

    Returns:
        The grid, the pattern, the volume and basal blocks, the CSR values and the dof count.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.fo.jacobian import (
        build_fo_jacobian,
        fo_jacobian_blocks,
        scatter_blocks,
    )

    root = suite_bundle(_BUNDLE)
    grid, fields = fo_grid_from_bank(root)
    dv = fields.get("dirichlet_values")
    f0 = {k: np.asarray(v) for k, v in fields.items() if k != "dirichlet_values"}
    jac = build_fo_jacobian(grid)
    rng = np.random.default_rng(7)
    u = 1.0e-2 * rng.standard_normal((np.asarray(grid.coords).shape[0], 2))
    j_vol, j_bas = fo_jacobian_blocks(jnp.asarray(u), grid, f0, dirichlet_values=dv)
    j_vol, j_bas = np.asarray(j_vol), np.asarray(j_bas)
    data_csr = scatter_blocks(jac, j_vol, j_bas, solve_diagonal=None, node_constraint=None)
    n = jac.n_dofs
    return grid, jac, j_vol, j_bas, data_csr, n


def _pairs(grid: "FOGrid", n: int) -> types.SimpleNamespace:
    """The COO stream's element pairs, volume and basal, and the Dirichlet dofs.

    Args:
        grid: The FO grid.
        n: The dof count.

    Returns:
        The volume and basal blocks' row and column dofs, and the constrained dofs' mask.
    """
    from jaxmali.solver.fo.assembly import WEDGE_BOTTOM

    conn = np.asarray(grid.conn)
    dofs = np.stack([2 * conn, 2 * conn + 1], axis=2).reshape(conn.shape[0], 12)
    ii_v = np.repeat(dofs, 12, axis=1).ravel()
    jj_v = np.tile(dofs, (1, 12)).ravel()
    bnodes = conn[np.asarray(grid.basal_elems)][:, np.asarray(WEDGE_BOTTOM)]
    bdofs = np.stack([2 * bnodes, 2 * bnodes + 1], axis=2).reshape(bnodes.shape[0], 6)
    ii_b = np.repeat(bdofs, 6, axis=1).ravel()
    jj_b = np.tile(bdofs, (1, 6)).ravel()

    diri_dof = np.zeros(n, dtype=bool)
    dn = np.asarray(grid.dirichlet_nodes, dtype=np.int64)
    if dn.size and len(grid.dirichlet_comps):
        comps = np.asarray(list(grid.dirichlet_comps), dtype=np.int64)
        diri_dof[(2 * dn[:, None] + comps[None, :]).ravel()] = True
    return types.SimpleNamespace(ii_v=ii_v, jj_v=jj_v, ii_b=ii_b, jj_b=jj_b, diri_dof=diri_dof)


def _coo_values(
    pairs: types.SimpleNamespace, jac: "FOJacobian", j_vol: np.ndarray, j_bas: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The COO stream under the pattern build's rule, assembled by PETSc and read back as CSR.

    Args:
        pairs: The element pairs and the constrained dofs.
        jac: The pattern.
        j_vol: The volume blocks.
        j_bas: The basal blocks.
        n: The dof count.

    Returns:
        PETSc's row pointer, column indices and values.
    """
    from petsc4py import PETSc

    dump_v = np.asarray(jac.pos_volume).ravel() == jac.indices.size
    dump_b = np.asarray(jac.pos_basal).ravel() == jac.indices.size
    ii = np.concatenate([pairs.ii_v, pairs.ii_b])
    jj = np.concatenate([pairs.jj_v, pairs.jj_b])
    vals = np.concatenate(
        [np.where(dump_v, 0.0, j_vol.ravel()), np.where(dump_b, 0.0, j_bas.ravel())]
    )
    row_con = pairs.diri_dof[ii]
    ii = np.where(row_con, -1, ii)
    jj = np.where(row_con, -1, jj)
    rows_d = np.flatnonzero(pairs.diri_dof)
    ii = np.concatenate([ii, rows_d]).astype(np.int32)
    jj = np.concatenate([jj, rows_d]).astype(np.int32)
    vals = np.concatenate([vals, np.zeros(rows_d.size)])

    m = PETSc.Mat().createAIJ((n, n), comm=PETSc.COMM_SELF)
    m.setPreallocationCOO(cast("Any", ii), cast("Any", jj))
    m.setValuesCOO(cast("Any", vals), addv=True)
    m.assemble()
    ip, jx, vv = m.getValuesCSR()
    m.destroy()
    return ip, jx, vv


@pytest.mark.petsc
def test_coo_pattern_is_exact_and_its_reduction_is_not_bitwise(
    suite_bundle: Callable[[str], str],
) -> None:
    """The COO pattern is CSR's entry for entry, and its values are not CSR's bitwise.

    Args:
        suite_bundle: The fixture that stages a bundle and gives its path.
    """
    grid, jac, j_vol, j_bas, data_csr, n = _csr(suite_bundle)
    pairs = _pairs(grid, n)
    ip, jx, vv = _coo_values(pairs, jac, j_vol, j_bas, n)

    d = np.abs(vv - data_csr)
    scale = float(np.abs(data_csr).max())
    same_pat = np.array_equal(np.asarray(jac.indptr), ip) and np.array_equal(
        np.asarray(jac.indices), jx
    )
    print(
        f"\nCOO vs CSR [{_BUNDLE}]: pattern identical {same_pat}, "
        f"max|dvalue| {d.max():.3e} ({d.max() / scale:.3e} of scale), "
        f"bitwise {np.array_equal(vv, data_csr)}"
    )
    # the pattern is exact, entry for entry, both arrays
    np.testing.assert_array_equal(np.asarray(jac.indptr), ip)
    np.testing.assert_array_equal(np.asarray(jac.indices), jx)
    # the values agree to reduction-order noise only...
    assert d.max() <= 1e-9 * scale, f"COO values diverge beyond reduction noise: {d.max():.3e}"
    # ...and are not bitwise: the disqualification, pinned so a future PETSc
    # that becomes bitwise re-opens the route deliberately rather than silently.
    assert not np.array_equal(vv, data_csr), (
        "PETSc's COO reduction has become BITWISE with np.add.at — the "
        "disqualification this row records no longer holds; re-decide the fill "
        "route on the new fact"
    )
