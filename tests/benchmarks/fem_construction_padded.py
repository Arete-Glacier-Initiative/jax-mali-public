"""The padded grid's gates: what `test_fem_construction`'s padded rows assert.

The culled assembly's negative control, the column structure, the weighted Jacobian and the
padded solves,
each the body of one row, with their setups and negative controls.
"""

import glob
import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from fem_construction_capacity import (
    S2_BUNDLE,
    capacity_grid,
    strip_padding,
)
from fem_construction_census import (
    CULLED_ASSEMBLY_REL,
    JACOBIAN_WEIGHT_JV_REL,
)

from jaxmali.reference import pin_mali_grid as _pin_mali_grid
from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    import jax

    from jaxmali.mesh.fem import DualTopology
    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.solver.fo.assembly import FOGrid, FOStatic
    from jaxmali.solver.fo.jacobian import FOJacobian


def check_culled_assembly_negative_control_padding_that_contributes_is_caught(
    suite_bundle: Callable[[str], str],
) -> None:
    """The nc, and it is what makes the culled-assembly row evidence rather than a formality.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.mali import dofmap as dm

    inj = _the_unweighted_padding_injection_and_node_maps(suite_bundle)
    i0 = np.array([inj.gpos[2 * int(g)] for g in inj.gid0[inj.k0]])
    i1 = np.array([inj.gpos[2 * int(g) + 1] for g in inj.gid0[inj.k0]])
    sol = np.asarray(dm.read_mm_array(sorted(glob.glob(os.path.join(inj.root, "sol-*.mm")))[0]))
    u1 = np.zeros((np.asarray(inj.g1.node_gid0).size, 2))
    u1[inj.k1, 0], u1[inj.k1, 1] = sol[i0], sol[i1]
    rb = np.asarray(
        fo_residual(
            cast("jax.Array", u1), inj.gb, inj.fb, dirichlet_values=inj.fb.get("dirichlet_values")
        )
    )
    rn = np.asarray(
        fo_residual(
            cast("jax.Array", u1), inj.nc, inj.f1, dirichlet_values=inj.f1.get("dirichlet_values")
        )
    )
    scale = float(np.abs(rb).max())
    hit = float(np.abs(rn[inj.k1] - rb[inj.k1]).max()) / scale
    print(f"\nG1 NC: un-weighted padding moves the answer by {hit:.3e} of scale")
    assert hit > 1e3 * CULLED_ASSEMBLY_REL, (
        f"the negative control only reached {hit:.3e} of scale against a "
        f"{CULLED_ASSEMBLY_REL:.0e} band — a band this NC barely clears is a band that was fitted"
    )


def _the_unweighted_padding_injection_and_node_maps(
    suite_bundle: Callable[[str], str],
) -> types.SimpleNamespace:
    """The dome2km capacity grids, the weight-1 padding injection (asserted landed), node maps.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``f1``, ``fb``, ``g1``, ``gb``, ``gid0``, ``gpos``, ``k0``, ``k1``, ``nc``, ``root``, by
        name.
    """
    from jaxmali.solver.mali import dofmap as dm

    root = suite_bundle("assemblytruth_dome2km")
    g0, f0, g1, f1 = capacity_grid(root)
    gb, fb, _keep = strip_padding(g1, f1)
    import dataclasses

    nc = dataclasses.replace(g1, elem_weight=np.ones_like(np.asarray(g1.elem_weight)))
    assert (np.asarray(nc.elem_weight) == 1.0).all() and (
        np.asarray(g1.elem_weight) == 0.0
    ).any(), "the injection did not land — there is no padding to un-weight"

    real = np.asarray(g1.node_real)
    gid0 = np.asarray(g0.node_gid0)
    k0 = np.argsort(gid0, kind="stable")
    k1 = np.flatnonzero(real)[np.argsort(np.asarray(g1.node_gid0)[real], kind="stable")]
    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gpos = {int(g): i for i, g in enumerate(gids)}
    return types.SimpleNamespace(
        f1=f1, fb=fb, g1=g1, gb=gb, gid0=gid0, gpos=gpos, k0=k0, k1=k1, nc=nc, root=root
    )


def _divisor_trial_structure(gid: np.ndarray) -> tuple | None:
    """The divisor-trial inference of a grid's (level, column) structure: a regression fixture.

    It takes the smallest divisor of ``gid.max() + 1`` that gives a bijective, level-complete
    structure.

    Args:
        gid: The grid's node gids.

    Returns:
        ``(n_if, n_cols)``, or None when it cannot factorize.
    """
    n_nodes = gid.size
    for n_if in [k for k in range(2, 64) if (int(gid.max()) + 1) % k == 0]:
        s = (int(gid.max()) + 1) // n_if
        lev, cell = np.divmod(gid, s)
        bijective = np.unique(np.stack([lev, cell]), axis=1).shape[1] == n_nodes
        if lev.max() == n_if - 1 and bijective:
            cols = np.unique(cell)
            if cols.size * n_if == n_nodes:
                return n_if, int(cols.size)
    return None


def check_the_column_structure_is_declared_and_matches_the_grid_file(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """The declared (level, column) structure agrees with the file on all three construction paths.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static
    from jaxmali.solver.fo.solve import column_structure

    root = suite_bundle(bundle)
    st = fo_static(root)
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    n_if_file = int(st.n_if)  # nVertLevels + 1, straight from the netCDF

    g0, _f0, fg = cast("tuple", fo_grid_at_state(st, capacity_vertices=None))
    g1, results = _the_padded_grid_and_each_paths_column_structure(bundle, g0, n_if_file, root)

    # ---- the declared structure is the FEM construction's own --------------
    assert np.array_equal(column_structure(g0)[3], np.asarray(fg.node_level))
    assert np.array_equal(column_structure(g0)[2], np.searchsorted(fg.columns, fg.node_cell)), (
        f"[{bundle}] the culled column index is not the construction's `columns` map"
    )

    # ---- coverage: the padded grid really has no gid structure to find -----
    gid_pad = np.asarray(g1.node_gid0)
    n_neg = int((gid_pad < 0).sum())
    assert n_neg > 0, (
        f"[{bundle}] the padded grid carries no gid -1 markers, so the "
        "fixed-capacity half of this row measures nothing"
    )
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"p29_g0_{bundle}.npz"),
        n_if_file=n_if_file,
        culled=np.array(results["culled"]),
        padded=np.array(results["padded"]),
        bank=np.array(results["bank"]),
        n_padded_gids=n_neg,
    )
    print(
        f"\nG0 [{bundle}]: file n_if={n_if_file} | culled {results['culled'][0]}x"
        f"{results['culled'][1]} | padded {results['padded'][0]}x{results['padded'][1]} "
        f"({n_neg} gid -1) | bank {results['bank'][0]}x{results['bank'][1]}"
    )


def _the_padded_grid_and_each_paths_column_structure(
    bundle: str, g0: "FOGrid", n_if_file: int, root: str
) -> tuple:
    """The padded grid, and each path's declared column structure asserted against the file.

    Args:
        bundle: The assembly bank.
        g0: The culled grid.
        n_if_file: The grid file's vertical interface count.
        root: The bundle's directory.

    Returns:
        ``(g1, results)``.
    """
    from jaxmali.solver.fo.assembly import fo_grid_from_bank
    from jaxmali.solver.fo.solve import column_structure

    _g0b, _f0b, g1, _f1 = capacity_grid(root)
    gbank, _fbank = fo_grid_from_bank(root)
    gbank = _pin_mali_grid(gbank)  # clause 2: MALI's config, explicit

    results = {}
    for tag, grid in (("culled", g0), ("padded", g1), ("bank", gbank)):
        n_if, n_cols, col_idx, lev = column_structure(grid)
        results[tag] = (n_if, n_cols)
        n_nodes = int(np.asarray(grid.node_gid0).size)
        assert n_if == n_if_file, (
            f"[{bundle}/{tag}] the column structure says {n_if} vertical interfaces "
            f"and the grid file says {n_if_file}. The structure is DECLARED by the "
            "construction; a disagreement here is the construction lying about its "
            "own extrusion, not a recovery failure"
        )
        assert n_cols * n_if == n_nodes, f"[{bundle}/{tag}] {n_cols} x {n_if} != {n_nodes}"
        # every (column, level) slot filled exactly once — the permutation's and
        # the line smoother's shared precondition
        seen = np.zeros(n_cols * n_if, dtype=bool)
        seen[col_idx * n_if + lev] = True
        assert seen.all(), f"[{bundle}/{tag}] ragged columns"
    return g1, results


def check_column_structure_negative_control_the_divisor_trial_still_gets_it_wrong(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """The nc: the divisor trial cannot factorize the padded grid and is wrong on two culled ones.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    _WRONG_ON = {"assemblytruth_dome2km", "assemblytruth_shelf_carved"}

    root = suite_bundle(bundle)
    st = fo_static(root)
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    n_if_file = int(st.n_if)
    g0, _f0, _fg = cast("tuple", fo_grid_at_state(st, capacity_vertices=None))
    _g0b, _f0b, g1, _f1 = capacity_grid(root)

    # padded: the trial has no answer at all (gid -1 breaks every factorization)
    assert (np.asarray(g1.node_gid0) < 0).any(), "injection did not land: no padded gids"
    assert _divisor_trial_structure(np.asarray(g1.node_gid0)) is None, (
        f"[{bundle}] the divisor trial factorized a gid space containing -1 — the "
        "fixed-capacity blocker this row records is not reproduced"
    )

    # culled: it answers, and on two bundles the answer is wrong
    got = _divisor_trial_structure(np.asarray(g0.node_gid0))
    assert got is not None, f"[{bundle}] the trial found no structure on the culled grid"
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"p29_g0_nc_{bundle}.npz"),
        trial=np.array(got),
        n_if_file=n_if_file,
        wrong=bundle in _WRONG_ON,
    )
    print(f"\nG0 NC [{bundle}]: divisor trial {got[0]}x{got[1]} vs file n_if={n_if_file}")
    if bundle in _WRONG_ON:
        assert got[0] != n_if_file, (
            f"[{bundle}] the divisor trial now AGREES with the file ({got[0]}). This "
            "row is the regression fixture for a silent wrong answer; if the fixture "
            "stopped reproducing it, the fixture is what needs fixing, not the code"
        )
        assert got[0] == 2 and got[1] * 2 == int(np.asarray(g0.node_gid0).size), (
            f"[{bundle}] the trial's wrong answer changed shape: {got}"
        )
    else:
        assert got[0] == n_if_file, (
            f"[{bundle}] the trial disagrees here too ({got[0]} vs {n_if_file}) — then the defect "
            "was never bundle-specific and the column-structure row's coverage note is wrong"
        )


def _jv_from_blocks(
    grid: "FOGrid", j_vol: np.ndarray, j_bas: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """J·v assembled from the element blocks, by an independent scatter.

    It is written here rather than reused from `jacobian.scatter_blocks`, so the arm does not
    compare the implementation with itself.

    Args:
        grid: The padded grid.
        j_vol: The volume element blocks.
        j_bas: The basal element blocks.
        v: The direction, per node and component.

    Returns:
        J·v, per node and component.
    """
    from jaxmali.solver.fo import assembly as _asm

    conn = np.asarray(grid.conn)
    bn = conn[np.asarray(grid.basal_elems)][:, np.array(_asm.WEDGE_BOTTOM)]
    out = np.zeros_like(v)
    cv = np.einsum("eicjd,ejd->eic", np.asarray(j_vol), v[conn])
    np.add.at(out, conn.ravel(), cv.reshape(-1, 2))
    cb = np.einsum("eicjd,ejd->eic", np.asarray(j_bas), v[bn])
    np.add.at(out, bn.ravel(), cb.reshape(-1, 2))
    # The constraint's identity term is not in the blocks: `scatter_blocks` plants
    # it, as it does the hard SDBC diagonal. The element blocks carry
    # `(1-w_out)*dF/du_eff*(1-w_in)`; the row is that plus `w*I`. Omitting it here
    # reads 3.5 of scale, which is the constrained rows' whole content.
    if grid.node_constraint is not None:
        out = out + np.asarray(grid.node_constraint)[:, None] * v
    return out


def check_the_jacobian_applies_the_capacity_weight(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """Padded elements contribute exactly zero to J, and J is dF/du.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    _g0, _f0, g1, f1 = capacity_grid(root := suite_bundle(bundle))
    blk = _the_padded_jacobian_blocks_and_the_residual_jvp(bundle, f1, g1)
    jv_blk = _jv_from_blocks(g1, blk.j_vol, blk.j_bas, blk.v)
    free = np.ones_like(blk.jv_ad, dtype=bool)
    for c in tuple(g1.dirichlet_comps):
        free[np.asarray(g1.dirichlet_nodes), c] = False
    arm_b = float(np.abs(jv_blk[free] - blk.jv_ad[free]).max())
    jv_scale = float(np.abs(blk.jv_ad[free]).max())

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"p29_g2_{bundle}.npz"),
        arm_a=blk.arm_a,
        arm_b=arm_b,
        j_scale=blk.j_scale,
        jv_scale=jv_scale,
        n_pad_el=blk.n_pad,
        j_vol_pad_max=float(np.abs(blk.j_vol[blk.pad]).max()),
    )
    print(
        f"\nG2 [{bundle}]: {blk.n_pad} padded elements | ARM A (padded blocks, EXACT) "
        f"{blk.arm_a:.3e} of |J|max {blk.j_scale:.3e} | ARM B (J·v vs jvp) {arm_b:.3e} "
        f"= {arm_b / jv_scale:.2e} of scale"
    )
    assert blk.arm_a == 0.0, (
        f"[{bundle}] a padded element contributes {blk.arm_a:.3e} to the Jacobian. The "
        "residual excludes it, so J is the Jacobian of a different function than F "
        "and Newton has no descent direction"
    )
    assert arm_b <= JACOBIAN_WEIGHT_JV_REL * jv_scale, (
        f"[{bundle}] J·v disagrees with the residual's jvp by {arm_b / jv_scale:.3e} "
        "of scale — the element blocks are not dF/du"
    )

    # ---- arm C: the assembled operator, on the constrained rows and columns --
    # The correctness claim that the capacity constraint leaves the operator's
    # action identical to the hard Dirichlet construction is asserted here, on the
    # operator, rather than through a KSP count. Two exact statements, both on the
    # assembled CSR rather than on the blocks:
    #   * a constrained row is exactly the identity row;
    #   * a real row holds exactly zero in every constrained column.
    # What the constraint does change is the pattern — those entries are present
    # as explicit zeros, because under the ramp they will not be zero — and that
    # is a preconditioner question, banded in the padded-solve row with its cause named.
    from jaxmali.solver.fo.jacobian import (
        build_fo_jacobian,
        constraint_diagonals,
        scatter_blocks,
    )

    jac = build_fo_jacobian(g1)
    jac = jac._replace(constraint_diag_pos=constraint_diagonals(jac, g1))
    # The weight is passed, not read from the context: the constrained-dof set is static and the
    # weights are not, so the fill takes them explicitly. Here g1 is the current state, so its own
    # copy is the context's value, which keeps this row bitwise.
    data = scatter_blocks(
        jac, blk.j_vol, blk.j_bas, solve_diagonal=1.0, node_constraint=g1.node_constraint
    )
    _assert_arm_c_on_the_constrained_rows_and_columns(bundle, data, g1, jac)


def _the_padded_jacobian_blocks_and_the_residual_jvp(
    bundle: str, f1: dict, g1: "FOGrid"
) -> types.SimpleNamespace:
    """The padded grid's Jacobian blocks, arm A's padded maximum, and the residual's jvp along v.

    Args:
        bundle: The assembly bank.
        f1: The padded grid's fields.
        g1: The padded grid.

    Returns:
        ``arm_a``, ``j_bas``, ``j_scale``, ``j_vol``, ``jv_ad``, ``n_pad``, ``pad``, ``v``, by name.
    """
    import jax

    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.fo.jacobian import fo_jacobian_blocks

    w = np.asarray(g1.elem_weight)
    n_pad = int((w == 0).sum())
    assert n_pad > 0, f"[{bundle}] no padding — this row measures nothing"
    dv = f1.get("dirichlet_values")
    coords = np.asarray(g1.coords)
    rng = np.random.default_rng(20260821)
    u = 1.0e-2 * rng.standard_normal((coords.shape[0], 2))

    j_vol, j_bas = fo_jacobian_blocks(
        cast("jax.Array", u), g1, f1, dirichlet_values=dv, coords=cast("jax.Array | None", coords)
    )
    j_vol, j_bas = np.asarray(j_vol), np.asarray(j_bas)
    assert np.isfinite(j_vol).all() and np.isfinite(j_bas).all(), (
        f"[{bundle}] the padded Jacobian is not finite — a zero-measure wedge "
        "reached a divide the capacity weight cannot rescue (0 * NaN is NaN)"
    )

    # ---- arm A: exactly zero on the padding --------------------------------
    pad = w == 0.0
    arm_a = float(np.abs(j_vol[pad]).max())
    bas_w = w[np.asarray(g1.basal_elems)]
    arm_a = max(arm_a, float(np.abs(j_bas[bas_w == 0.0]).max()) if (bas_w == 0.0).any() else 0.0)
    j_scale = float(np.abs(j_vol).max())

    # ---- arm B: J·v is the residual's own jvp ------------------------------
    v = rng.standard_normal((coords.shape[0], 2))
    for c in tuple(g1.dirichlet_comps):
        v[np.asarray(g1.dirichlet_nodes), c] = 0.0  # SDBC dofs are not free
    _, jv_ad = jax.jvp(
        lambda uu: fo_residual(
            uu, g1, f1, dirichlet_values=dv, coords=cast("jax.Array | None", coords)
        ),
        (u,),
        (v,),
    )
    jv_ad = np.asarray(jv_ad)
    return types.SimpleNamespace(
        arm_a=arm_a,
        j_bas=j_bas,
        j_scale=j_scale,
        j_vol=j_vol,
        jv_ad=jv_ad,
        n_pad=n_pad,
        pad=pad,
        v=v,
    )


def _assert_arm_c_on_the_constrained_rows_and_columns(
    bundle: str, data: np.ndarray, g1: "FOGrid", jac: "FOJacobian"
) -> None:
    """Print and assert arm C: constrained rows are identity rows, constrained columns zero.

    Args:
        bundle: The assembly bank.
        data: The assembled CSR values.
        g1: The padded grid.
        jac: The padded grid's Jacobian pattern, its constrained diagonals placed.
    """
    ncw = np.asarray(g1.node_constraint)
    con_dof = np.zeros(2 * ncw.size, dtype=bool)
    con_dof[0::2] = ncw == 1.0
    con_dof[1::2] = ncw == 1.0
    diri_dof = np.zeros_like(con_dof)
    for c in tuple(g1.dirichlet_comps):
        diri_dof[2 * np.asarray(g1.dirichlet_nodes) + c] = True
    rows = np.repeat(np.arange(con_dof.size), np.diff(jac.indptr))
    cols = np.asarray(jac.indices)
    on_con_row = con_dof[rows] & ~diri_dof[rows]
    diagonal = rows == cols
    off_row = (
        float(np.abs(data[on_con_row & ~diagonal]).max()) if (on_con_row & ~diagonal).any() else 0.0
    )
    diag_row = data[on_con_row & diagonal]
    in_con_col = con_dof[cols] & ~con_dof[rows] & ~diri_dof[rows]
    off_col = float(np.abs(data[in_con_col]).max()) if in_con_col.any() else 0.0
    print(
        f"    ARM C [{bundle}]: constrained rows — off-diagonal {off_row:.3e}, "
        f"diagonal in [{diag_row.min():.6f}, {diag_row.max():.6f}] over "
        f"{diag_row.size} dofs; real rows' constrained columns {off_col:.3e}"
    )
    assert int(on_con_row.sum()) > 0 and int(in_con_col.sum()) > 0, (
        f"[{bundle}] no constrained rows or columns in the pattern — arm C is vacuous"
    )
    assert off_row == 0.0 and off_col == 0.0, (
        f"[{bundle}] the constraint does not zero what it must: constrained rows carry "
        f"{off_row:.3e} off-diagonal and real rows carry {off_col:.3e} in constrained "
        "columns. The operator's action is then NOT the hard construction's"
    )
    assert np.array_equal(diag_row, np.ones_like(diag_row)), (
        f"[{bundle}] a constrained row's diagonal is not exactly 1 "
        f"([{diag_row.min()}, {diag_row.max()}]) — the row is not the identity"
    )


def check_jacobian_weight_negative_control_an_unweighted_jacobian_is_caught(
    suite_bundle: Callable[[str], str],
) -> None:
    """The nc, and it is the defect itself, reconstructed: weight the residual and not the Jacobian.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    bundle = "assemblytruth_dome2km"
    _g0, _f0, g1, f1 = capacity_grid(suite_bundle(bundle))
    hit = _the_unweighted_jacobians_miss_of_the_jvp(f1, g1)
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"jacobian_weight_nc_{bundle}.npz"), hit=hit, band=JACOBIAN_WEIGHT_JV_REL
    )
    print(f"\nG2 NC: an unweighted Jacobian misses dF/du by {hit:.3e} of scale")
    assert hit > 1e3 * JACOBIAN_WEIGHT_JV_REL, (
        f"the negative control only reached {hit:.3e} of scale against a "
        f"{JACOBIAN_WEIGHT_JV_REL:.0e} band — a band this NC barely clears is a fitted band"
    )


def _the_unweighted_jacobians_miss_of_the_jvp(f1: dict, g1: "FOGrid") -> float:
    """The relative miss of an unweighted Jacobian's J·v against the weighted residual's jvp.

    Args:
        f1: The padded grid's fields.
        g1: The padded grid.

    Returns:
        ``hit``.
    """
    import dataclasses

    import jax

    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.fo.jacobian import fo_jacobian_blocks

    w = np.asarray(g1.elem_weight)
    nc = dataclasses.replace(g1, elem_weight=np.ones_like(w))
    assert (w == 0.0).any() and (np.asarray(nc.elem_weight) == 1.0).all(), (
        "the injection did not land — there is no padding to un-weight"
    )
    dv = f1.get("dirichlet_values")
    coords = np.asarray(g1.coords)
    rng = np.random.default_rng(20260821)
    u = 1.0e-2 * rng.standard_normal((coords.shape[0], 2))
    v = rng.standard_normal((coords.shape[0], 2))
    for c in tuple(g1.dirichlet_comps):
        v[np.asarray(g1.dirichlet_nodes), c] = 0.0

    # J without the weight (the defect) vs the residual's jvp with it (the truth)
    j_vol, j_bas = fo_jacobian_blocks(
        cast("jax.Array", u), nc, f1, dirichlet_values=dv, coords=cast("jax.Array | None", coords)
    )
    _, jv_ad = jax.jvp(
        lambda uu: fo_residual(
            uu, g1, f1, dirichlet_values=dv, coords=cast("jax.Array | None", coords)
        ),
        (u,),
        (v,),
    )
    jv_ad = np.asarray(jv_ad)
    jv_blk = _jv_from_blocks(g1, np.asarray(j_vol), np.asarray(j_bas), v)
    free = np.ones_like(jv_ad, dtype=bool)
    for c in tuple(g1.dirichlet_comps):
        free[np.asarray(g1.dirichlet_nodes), c] = False
    hit = float(np.abs(jv_blk[free] - jv_ad[free]).max()) / float(np.abs(jv_ad[free]).max())
    return hit


def check_two_states_through_one_padded_context_use_the_current_weights(
    suite_bundle: Callable[[str], str],
) -> None:
    """Two states through one padded context assemble with the current state's weights.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    pytest.importorskip("petsc4py")
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    root = suite_bundle("assemblytruth_humboldt3km")
    st = fo_static(root)
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    ab = _state_a_and_a_thinning_inside_the_ramp_band(st)
    flips = int((np.asarray(ab.ca) != np.asarray(ab.cb)).sum())
    assert flips == 0, f"the probe flips {flips} mask words — pick a smaller step"

    gb, fb, _fgb = cast("tuple", fo_grid_at_state(st, thickness=ab.hb, dyn_extent_width=ab.w))
    key_a = ab.ga.conn.tobytes() + ab.ga.dirichlet_nodes.tobytes() + ab.ga.lateral_elems.tobytes()
    key_b = gb.conn.tobytes() + gb.dirichlet_nodes.tobytes() + gb.lateral_elems.tobytes()
    assert key_a == key_b, "the two states do not share a context — the row is vacuous"
    dw = float(np.abs(np.asarray(gb.elem_weight) - ab.wa).max())
    assert dw > 0.0, "the probe moved no weight — the row cannot see a freeze"

    d_nc, d_ok = _the_retained_and_frozen_contexts_misses(ab.fa, fb, ab.ga, gb)
    print(
        f"\ntwo-states-one-padded-context: retained-vs-fresh {d_ok:.3e}, "
        f"frozen-weights NC {d_nc:.3e} (weights moved {dw:.3e} on {ab.band.size} elems)"
    )
    assert d_ok == 0.0, (
        f"a retained context handed the CURRENT weights differs from a fresh one by "
        f"{d_ok:.3e} — the per-call weight handoff is not reaching the kernels"
    )
    assert d_nc > 0.0, (
        "withholding the second state's weights moved NOTHING — the probe cannot see "
        "the freeze and this row cannot fail on the defect it targets"
    )


def _state_a_and_a_thinning_inside_the_ramp_band(st: "FOStatic") -> types.SimpleNamespace:
    """State A's grid at the derived width, and state B: a 1 cm thinning inside the ramp band.

    Args:
        st: The humboldt3km static.

    Returns:
        ``band``, ``ca``, ``cb``, ``fa``, ``ga``, ``hb``, ``w``, ``wa``, by name.
    """
    from jaxmali.parameterizations.extent import mali_masks
    from jaxmali.solver.fo.assembly import fo_grid_at_state

    w = float(st.dynamic_thickness)
    h0 = np.asarray(st.h_file, dtype=np.float64)

    def masks(hh: np.ndarray) -> tuple:
        return mali_masks(
            cast("MaskAdjacency", st.adj),
            hh,
            st.bed_file,
            sea_level=st.sea_level,
            dynamic_thickness=st.dynamic_thickness,
            rho_ice=st.params["rho_ice"],
            rho_ocean=st.params["rho_ocean"],
        )

    # State B: a coherent thinning inside the ramp band that flips no mask bit —
    # asserted, because a flip would change `ctx_key` and rebuild the context,
    # which is exactly the case this row must not degenerate into.
    ga, fa, fga = cast("tuple", fo_grid_at_state(st, dyn_extent_width=w))
    wa = np.asarray(ga.elem_weight)
    band = np.flatnonzero((wa > 1e-12) & (wa < 1.0 - 1e-12))
    assert band.size > 0, "humboldt carries no fractional elements — fixture cannot fail"
    hb = h0.copy()
    dyn_cells = np.unique(np.asarray(fga.tri_cells)[band % fga.tri_cells.shape[0]])
    # Small enough to flip no mask word (a 0.5 m step flips 6 on humboldt —
    # marginal cells sit within centimetres of their thresholds), large enough
    # to move the C2 ramp: the weight delta is asserted > 0 below.
    hb[dyn_cells] -= 0.01
    ca, _va, _ea = masks(h0)
    cb, _vb, _eb = masks(hb)
    return types.SimpleNamespace(band=band, ca=ca, cb=cb, fa=fa, ga=ga, hb=hb, w=w, wa=wa)


def _the_retained_and_frozen_contexts_misses(
    fa: dict, fb: dict, ga: "FOGrid", gb: "FOGrid"
) -> tuple:
    """The retained context's and the frozen-weights nc's residual misses against a fresh one.

    Args:
        fa: State A's fields.
        fb: State B's fields.
        ga: State A's grid.
        gb: State B's grid.

    Returns:
        ``(d_nc, d_ok)``.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo.solve import FOSolveContext

    u_probe = np.zeros((np.asarray(ga.node_gid0).size, 2))

    def weights_of(g: "FOGrid") -> dict:
        return dict(
            elem_weight=g.elem_weight,
            node_constraint=g.node_constraint,
            lateral_weight=g.lateral_weight,
        )

    # Retained context: state A installed, then state B handed over per-call.
    ctx = FOSolveContext(ga)
    ctx.install_weights(weights_of(ga))
    ctx.set_fields(fa)
    cast("Any", ctx).dv = (
        None if fa.get("dirichlet_values") is None else jnp.asarray(fa["dirichlet_values"])
    )
    ctx.install_weights(weights_of(gb))
    ctx.set_fields(fb)
    cast("Any", ctx).dv = (
        None if fb.get("dirichlet_values") is None else jnp.asarray(fb["dirichlet_values"])
    )
    ctx.coords = jnp.asarray(gb.coords)

    def resid(c: FOSolveContext) -> np.ndarray:
        return np.asarray(
            # `lat_nodes` is a traced argument: the lateral sideset is data rather than structure,
            # so a direct caller passes it.
            c.residual_jit(
                jnp.asarray(u_probe),
                c.fields,
                c.dv,
                c.coords,
                c.ew,
                c.nc,
                c.lw,
                c.lat_nodes,
                c.lat_valid,
                # The per-state QP geometry: the callable takes it as an argument, so a direct
                # caller must supply the same one the SNES path does: `install_geometry` derives it
                # from `coords`.
                c.geom if c.geom is not None else c.geom_jit(c.coords),
            )
        )

    r_retained = resid(ctx)
    # The nc: state B's fields and coords, state A's weights.
    ctx.install_weights(weights_of(ga))
    r_frozen = resid(ctx)
    ctx.close()

    ctx2 = FOSolveContext(gb)
    ctx2.install_weights(weights_of(gb))
    ctx2.set_fields(fb)
    cast("Any", ctx2).dv = (
        None if fb.get("dirichlet_values") is None else jnp.asarray(fb["dirichlet_values"])
    )
    ctx2.coords = jnp.asarray(gb.coords)
    r_fresh = resid(ctx2)
    ctx2.close()

    d_ok = float(np.abs(r_retained - r_fresh).max())
    d_nc = float(np.abs(r_frozen - r_fresh).max())
    return d_nc, d_ok


def check_the_fixed_capacity_mesh_solves(
    bundle: str, project_rigid: bool, rel_band: float, suite_bundle: Callable[[str], str]
) -> None:
    """The fixed-capacity mesh solves to the culled answer at equal Newton and per-step KSP counts.

    Args:
        bundle: The ``bundle`` parameter.
        project_rigid: The ``project_rigid`` parameter.
        rel_band: The ``rel_band`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    sv = _the_culled_and_padded_solves(bundle, suite_bundle)
    d = (sv.ub - sv.ua).reshape(-1)
    du_raw = float(np.abs(d).max())
    if project_rigid:
        xy = np.asarray(sv.g0.coords)[sv.idx, :2]
        basis = np.zeros((3, d.size))
        basis[0, 0::2] = 1.0
        basis[1, 1::2] = 1.0
        basis[2, 0::2] = -(xy[:, 1] - xy[:, 1].mean())
        basis[2, 1::2] = xy[:, 0] - xy[:, 0].mean()
        q, _ = np.linalg.qr(basis.T)
        d = d - q @ (q.T @ d)
    du = float(np.abs(d).max())
    u_scale = float(np.abs(sv.ua).max())
    pad_u = float(np.abs(sv.rb.u[~sv.real]).max())

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"p29_g3_{bundle}.npz"),
        u_culled=sv.ra.u,
        u_padded=sv.rb.u,
        node_real=sv.real,
        du=du,
        du_raw=du_raw,
        u_scale=u_scale,
        pad_u=pad_u,
        newton=np.array([sv.ra.newton_iterations, sv.rb.newton_iterations]),
        ksp=np.array([sv.ra.ksp_iterations, sv.rb.ksp_iterations]),
        fnorm=np.array([sv.ra.f_norm_scaled, sv.rb.f_norm_scaled]),
    )
    print(
        f"\nG3 [{bundle}]: culled {sv.ra.newton_iterations}N/{sv.ra.ksp_iterations}K -> "
        f"padded {sv.rb.newton_iterations}N/{sv.rb.ksp_iterations}K | real-node |Δu| "
        f"{du:.3e} of {u_scale:.4f} = {du / u_scale:.2e} | padded |u| {pad_u:.3e}"
    )

    assert sv.rb.converged, (
        f"[{bundle}] the fixed-capacity mesh did not converge (reason {sv.rb.reason}, "
        f"fnorm {sv.rb.f_norm_scaled:.3e}). This is the capability, not an instrument"
    )
    assert sv.ra.converged, f"[{bundle}] the CULLED reference solve did not converge"
    assert pad_u == 0.0, (
        f"[{bundle}] a padded node carries {pad_u:.3e} m/yr — non-dynamic ice must be "
        "exactly at rest at the hard limit, and it is a homogeneous Dirichlet row"
    )
    assert du <= rel_band * u_scale, (
        f"[{bundle}] padded and culled solves disagree by {du / u_scale:.3e} of scale "
        f"(raw {du_raw:.3e} m/yr) — the padding is changing the answer"
    )
    assert sv.rb.newton_iterations == sv.ra.newton_iterations, (
        f"[{bundle}] Newton {sv.ra.newton_iterations} -> {sv.rb.newton_iterations}. The "
        "padded system is the culled one direct-summed with an identity block, so the "
        "nonlinear path is identical by construction"
    )
    # ---- KSP: equal per-step counts, not A bound on the total ------------------
    # A bound on the padded total over the whole nonlinear solve
    # (`rb.ksp_iterations <= ra.ksp_iterations`) is at the wrong scope. The per-step series show
    # why:
    #
    #   dome2km      culled [0, 4, 4, 4, 4, 4, 4, 3]   padded [0, 4, 4, 4, 4, 4, 4, 4]
    #   humboldt3km  culled [0, 3, 4, 5, 5, 5, 5, 5, 5]  padded [0, 3, 4, 5, 5, 5, 5, 5, 5]
    #
    # Every matched step is equal. dome's totals differ by its last step, the one at which SNES's
    # stopping test fires: the two arms' final residuals are 2.2566e-05 and 4.1012e-05, both
    # converged, and an inexact Newton method picks each step's linear tolerance from the residual
    # history. So a total over a nonlinear solve is not a statement about the operator, as a Newton
    # count is not: the assertion available is about J, which is a property of the code.
    #
    # What is asserted is strictly stronger on the matched steps: elementwise equality of the
    # per-step counts, not an inequality on their sum. It fails on the defect it targets: padding
    # without the gamg explicit-zero filter (dome's padded total 32 against 28) spreads four extra
    # iterations across the steps, so it fires on the first of them.
    print(
        f"KSP/step [{bundle}] culled {[int(v) for v in sv.ra.ksp_history]} "
        f"padded {[int(v) for v in sv.rb.ksp_history]}"
    )
    # Coverage: the series must exist and be long enough to carry the claim, or
    # the elementwise compare below runs over nothing and cannot fail.
    assert len(sv.ra.ksp_history) == len(sv.rb.ksp_history) >= 3, (
        f"[{bundle}] KSP history {len(sv.ra.ksp_history)} vs {len(sv.rb.ksp_history)} — "
        "the per-step series is missing or the solves took too few steps for this "
        "row to compare anything"
    )
    matched_a = [int(v) for v in sv.ra.ksp_history[:-1]]
    matched_b = [int(v) for v in sv.rb.ksp_history[:-1]]
    assert matched_b == matched_a, (
        f"[{bundle}] the padded solve does DIFFERENT Krylov work at a matched iterate: per-step "
        f"culled {matched_a} vs padded {matched_b}. The padded operator is the culled one plus an "
        "identity block (the culled-assembly row asserts the assembly is bitwise, the "
        "Jacobian-weight row's arm C asserts the action, and the recipe's gamg zero-filter keeps "
        "the aggregation graph the culled one), so every step before SNES's stopping test fires "
        "must cost the same. A difference here means the explicit-zero filter stopped landing — "
        "measure which level degraded, do not band this"
    )
    # The final step is reported, not excused. It is excluded from the equality
    # above because SNES stops there and the two arms' stopping tests are not the
    # same problem; what the row asserts about it is the thing that matters and it
    # is asserted above — both solves converged, at equal Newton counts, to real-
    # node answers agreeing within `rel_band`.
    print(
        f"KSP/step [{bundle}] final step culled {int(sv.ra.ksp_history[-1])} "
        f"padded {int(sv.rb.ksp_history[-1])}; totals {sv.ra.ksp_iterations} / "
        f"{sv.rb.ksp_iterations}"
    )


def _the_culled_and_padded_solves(
    bundle: str, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The culled and padded solves from rest, and both real-node velocities in culled order.

    Args:
        bundle: The assembly bank.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``g0``, ``idx``, ``ra``, ``rb``, ``real``, ``ua``, ``ub``, by name.
    """
    from jaxmali.solver.fo.solve import fo_solve

    pytest.importorskip("petsc4py")
    # `capacity_grid`'s first pair is the culled state grid
    # (`fo_grid_from_construction` == `fo_grid_at_state(fo_static(...))`).
    g0, f0, g1, f1 = capacity_grid(suite_bundle(bundle))
    f0 = {k: np.asarray(v) for k, v in f0.items()}

    out = {}
    for tag, g, f in (("culled", g0, f0), ("padded", g1, f1)):
        u0 = np.zeros((np.asarray(g.coords).shape[0], 2))
        out[tag] = fo_solve(g, f, u0, dirichlet_values=f.get("dirichlet_values"))

    ra, rb = out["culled"], out["padded"]
    real = np.asarray(g1.node_real)
    pos = {int(x): i for i, x in enumerate(np.asarray(g0.node_gid0))}
    idx = np.array([pos[int(x)] for x in np.asarray(g1.node_gid0)[real]])
    ua, ub = ra.u[idx], rb.u[real]
    return types.SimpleNamespace(g0=g0, idx=idx, ra=ra, rb=rb, real=real, ua=ua, ub=ub)


_S2_DT, _S2_STEPS, _S2_RATE, _S2_BAND = 0.5, 5, -60.0, 6


def s2_trajectory(st: "FOStatic", h0: np.ndarray) -> tuple:
    """`test_fo_transient.py`'s designed thinning.

    The same 6-cell margin band at the same rate, so the two rows are measuring one trajectory.

    Args:
        st: The run's static.
        h0: The starting thickness, per cell.

    Returns:
        ``(band, traj)``: the thinned cells, and the thickness at every step, start first.
    """
    coc = np.asarray(cast("MaskAdjacency", st.adj).cells_on_cell)
    nbrs: set[Any] = set()
    for c in np.flatnonzero(h0 <= 0.0):
        nbrs.update(int(x) for x in coc[c] if 0 <= x < h0.size and h0[x] > 0)
    band = np.array(sorted(nbrs)[:_S2_BAND])
    traj, h = [h0.copy()], h0.copy()
    for _ in range(_S2_STEPS):
        h = h.copy()
        h[band] = np.maximum(h[band] + _S2_RATE * _S2_DT, 0.0)
        traj.append(h.copy())
    return band, traj


def the_union_capacity_and_its_lateral_sides(root: str) -> types.SimpleNamespace:
    """The designed thinning's union capacity and its per-state margin sides and pairs.

    Args:
        root: The bundle's directory.

    Returns:
        ``cap``, ``nlay``, ``ntri``, ``pairs``, ``per_state``, ``st``, ``traj``, by name.
    """
    import netCDF4 as nc

    from jaxmali.mesh.fem import capacity_one_ring
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks
    from jaxmali.reference import REGISTRY
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    run = os.path.join(root, *REGISTRY[S2_BUNDLE].run_subdir.split("/"))
    st = fo_static(run)
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    with nc.Dataset(os.path.join(run, "landice_grid.nc")) as ds:
        h0 = np.asarray(ds["thickness"][0], dtype=np.float64)
    _band, traj = s2_trajectory(st, h0)

    def vmask(hh: np.ndarray) -> np.ndarray:
        return mali_masks(
            cast("MaskAdjacency", st.adj),
            hh,
            st.bed_file,
            sea_level=st.sea_level,
            dynamic_thickness=st.dynamic_thickness,
            rho_ice=st.params["rho_ice"],
            rho_ocean=st.params["rho_ocean"],
        )[1]

    cap = np.unique(
        np.concatenate(
            [
                capacity_one_ring(
                    cast("DualTopology", st.topo).cells_on_vertex,
                    vmask(hh),
                    dynamic_bit=MASK_DYNAMIC_ICE,
                    n_cells=int(np.asarray(cast("DualTopology", st.topo).x_cell).size),
                )
                for hh in traj
            ]
        )
    )
    per_state, pairs, ntri, nlay = cast(
        "tuple[list[Any], set[Any], Any, Any]", ([], set(), None, None)
    )
    for hh in traj:
        g, _f, fg = cast("tuple", fo_grid_at_state(st, thickness=hh, capacity_vertices=cap))
        ntri = fg.tri_cells.shape[0]
        nlay = int(np.asarray(g.conn).shape[0]) // ntri
        le = np.asarray(g.lateral_elems)[: np.asarray(g.lateral_elems).size // nlay]
        ls = np.asarray(g.lateral_sides)[: np.asarray(g.lateral_sides).size // nlay]
        per_state.append(le.size * nlay)  # FULL side count, all layers
        pairs.update(zip(le.tolist(), ls.tolist()))
    return types.SimpleNamespace(
        cap=cap, nlay=nlay, ntri=ntri, pairs=pairs, per_state=per_state, st=st, traj=traj
    )
