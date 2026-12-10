"""The assembly rows' checks of the FEM grid: extension, GLP modes, patterns and blocks.

The marine extension's footprint, the three GLP modes, the rank-restricted and vectorised
Jacobian patterns, the hoisted quadrature geometry and the element block's bitwise result,
each one row's body in `test_fo_assembly`, with the frozen and live grids they build.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fo_assembly_checks import (
    ASSEMBLY_BUNDLES,
    EXTENSION_FOOTPRINT,
    assert_the_area_modes_shift_and_keep_the_forward,
    the_marine_extension_at_the_template_state,
)

from jaxmali.reference import pin_mali_grid as _pin_mali_grid
from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.assembly import FOGrid
    from jaxmali.solver.fo.jacobian import FOJacobian


def check_marine_extension_defect_footprint_is_computed_not_narrated(
    suite_bundle: Callable[[str], str],
) -> None:
    """The marine-extension defect's footprint, recomputed per fixture and asserted.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    import numpy as np

    from jaxmali.parameterizations.extent import extended_margin_fields, lower_surface
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.mali.marshal import movingtop_surface

    measured, mismatches = {}, []
    for bundle in ASSEMBLY_BUNDLES:
        be = FOBackend(suite_bundle(bundle))
        be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
        try:
            mext = the_marine_extension_at_the_template_state(be)
            if mext.tgt.size == 0:
                measured[bundle] = (0, 0, 0)
                continue
            thick, elev = extended_margin_fields(
                mext.h, mext.bed, mext.ext, sea_level=mext.sea, **mext.rho
            )
            s_mt = movingtop_surface(np.asarray(thick), mext.bed[mext.tgt], **mext.rho)
            bad = np.abs(s_mt - np.asarray(elev)) > 1.0e-6
            measured[bundle] = (int(mext.tgt.size), int(np.unique(mext.src).size), int(bad.sum()))

            # The derived predicate, asserted rather than assumed.
            lower = np.asarray(lower_surface(mext.h, mext.bed, sea_level=mext.sea, **mext.rho))
            elev_src = lower[mext.src] + mext.h[mext.src]
            arms = np.stack(
                [
                    mext.h[mext.src],
                    elev_src - mext.bed[mext.tgt],
                    (mext.p["rho_ocean"] / (mext.p["rho_ocean"] - mext.p["rho_ice"])) * elev_src,
                ]
            )
            grounded_src = (
                mext.p["rho_ice"] * mext.h[mext.src]
                + mext.p["rho_ocean"] * np.minimum(mext.bed[mext.src] - mext.sea, 0.0)
                > 0.0
            )
            predicted = (np.argmin(arms, 0) == 0) & grounded_src
            if not np.array_equal(predicted, bad):
                off = np.flatnonzero(predicted != bad)
                mismatches.append((bundle, mext.tgt[off].tolist()))
        finally:
            be.close()

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "mali_extension_defect_footprint.npz"),
        **cast("dict[str, Any]", {b: np.array(v) for b, v in measured.items()}),
    )
    print(
        "\nmarine-extension footprint (targets, sources, MovingTop-inconsistent): "
        + "; ".join(f"{b}: {v}" for b, v in measured.items())
    )

    assert not mismatches, (
        "the DERIVED predicate for MovingTop inconsistency (the H_src arm binds AND the "
        f"source is grounded) disagrees with the measurement at {mismatches}. "
        "the solver-limits record reasons FROM that predicate about which nodes "
        "carry the defect, so a mismatch invalidates the register entry, not just this row."
    )
    assert any(v[2] > 0 for v in measured.values()), (
        "NO staged bundle carries a MovingTop-inconsistent extension target, so the "
        f"defect is unobservable on this fixture set: {measured}. The extension being "
        "present is NOT enough — it is live on every bundle here and the inconsistency is "
        "not. Stage a fixture with a grounded-source binding margin, or the register entry "
        "is being carried on evidence the suite can no longer produce."
    )
    assert measured == EXTENSION_FOOTPRINT, (
        f"the marine-extension footprint MOVED: {measured} vs recorded {EXTENSION_FOOTPRINT}. "
        "the solver-limits record's table and every per-cell number in the record are quoted "
        "against these counts — re-derive the register, do not edit this constant to match."
    )


def check_the_three_glp_modes_are_wired_and_the_ste_forward_is_bitwise(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """The three GLP kernels, asserted at the assembly: zero solves.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    import dataclasses

    from jaxmali.parameterizations import extent as _extent

    gmodes = _the_glp_mode_grids_and_their_residuals(bundle, suite_bundle)

    g_hard = np.asarray(jax.grad(lambda hh: gmodes.loss(gmodes.hard_g, hh))(gmodes.h))
    g_smooth = np.asarray(jax.grad(lambda hh: gmodes.loss(gmodes.smooth_g, hh))(gmodes.h))
    g_ste = np.asarray(jax.grad(lambda hh: gmodes.loss(gmodes.ste_g, hh))(gmodes.h))
    r_area = np.asarray(gmodes.resid(gmodes.area_g, gmodes.h))
    r_area_ste = np.asarray(gmodes.resid(gmodes.area_ste_g, gmodes.h))
    g_area_ste = np.asarray(jax.grad(lambda hh: gmodes.loss(gmodes.area_ste_g, hh))(gmodes.h))

    # (1) the reference form, written independently
    b_q = jnp.asarray(gmodes.fields["bed"])
    hard_bool = _extent.albany_grounded(
        gmodes.h, b_q, rho_ice=gmodes.grid.rho_ice, rho_ocean=gmodes.grid.rho_ocean
    )
    factor_where = np.asarray(jnp.where(hard_bool, 1.0, 0.0))
    factor_mul = np.asarray(hard_bool.astype(gmodes.h.dtype))

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"fo_glp_modes_{bundle}.npz"),
        r_hard=gmodes.r_hard,
        r_smooth=gmodes.r_smooth,
        r_ste=gmodes.r_ste,
        g_hard=g_hard,
        g_smooth=g_smooth,
        g_ste=g_ste,
    )
    ste_fwd_bitwise = np.array_equal(gmodes.r_ste.view(np.int64), gmodes.r_hard.view(np.int64))
    smooth_shift = float(
        np.abs(gmodes.r_smooth - gmodes.r_hard).max() / max(np.abs(gmodes.r_hard).max(), 1e-300)
    )
    ste_grad_shift = float(np.abs(g_ste - g_hard).max() / max(np.abs(g_hard).max(), 1e-300))
    print(
        f"\nGLP modes [{bundle}]: STE forward bitwise={ste_fwd_bitwise}; "
        f"smooth residual shift {smooth_shift:.4e}; STE gradient shift "
        f"{ste_grad_shift:.4e}; hard factor bitwise vs where="
        f"{np.array_equal(factor_where.view(np.int64), factor_mul.view(np.int64))}"
    )

    # (1) multiplication is bitwise the where, for a boolean gate on a non-negative beta
    assert np.array_equal(factor_where.view(np.int64), factor_mul.view(np.int64))

    # (2) smooth must move the residual
    assert smooth_shift > 1.0e-8, (
        f"the smooth kernel shifts the residual by only {smooth_shift:.3e} — a "
        "variant that does nothing, which is the BMB variant's failure mode"
    )

    # (3) ste: forward bitwise hard, gradient different
    assert ste_fwd_bitwise, (
        "the STE forward is not bitwise the hard kernel, so u* would move and the "
        "same-forward-two-gradients comparison the arm exists for is void"
    )
    assert ste_grad_shift > 1.0e-8, (
        f"the STE gradient differs from hard's by only {ste_grad_shift:.3e} — the "
        "stop_gradient is severing the wrong term and the arm carries no new "
        "derivative at all"
    )

    # (5) The specification's construction needs no width and still works, the
    # property that distinguishes it from the ramp. `area` shifts the residual;
    # `area_ste`'s forward is bitwise hard while its gradient moves.
    assert_the_area_modes_shift_and_keep_the_forward(
        g_area_ste, g_hard, r_area, r_area_ste, gmodes.r_hard
    )

    # (4) config failures raise
    with pytest.raises(ValueError, match="glp_width"):
        gmodes.resid(dataclasses.replace(gmodes.grid, glp_mode="smooth", glp_width=None), gmodes.h)
    with pytest.raises(ValueError, match="unsupported glp_mode"):
        gmodes.resid(dataclasses.replace(gmodes.grid, glp_mode="softish", glp_width=10.0), gmodes.h)


def _the_glp_mode_grids_and_their_residuals(
    bundle: str, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The grid under each GLP mode, the residual and its loss in H, and three modes' residuals.

    Args:
        bundle: The assembly-truth bundle's name.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``area_g``, ``area_ste_g``, ``fields``, ``grid``, ``h``, ``hard_g``, ``loss``, ``r_hard``,
        ``r_smooth``, ``r_ste``, ``resid``, ``smooth_g``, ``ste_g``, by name.
    """
    import dataclasses

    from jaxmali.solver.fo import fo_grid_from_bank, fo_residual

    grid, fields = fo_grid_from_bank(suite_bundle(bundle))
    grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
    assert grid.use_glp, f"{bundle}: config_use_glp is off — this row is vacuous"
    assert grid.glp_mode == "hard", (
        f"the bank's deck selects glp_mode={grid.glp_mode!r}; fidelity must be the "
        "DEFAULT, so a bank arriving in a variant mode is a config-wiring bug"
    )
    n_nodes = grid.coords.shape[0]
    rng = np.random.default_rng(20260819)
    u = jnp.asarray(rng.normal(scale=50.0, size=(n_nodes, 2)))
    dv = fields.get("dirichlet_values")
    h = jnp.asarray(fields["thickness"])

    def resid(g: "FOGrid", hh: jax.Array) -> jax.Array:
        f2 = dict(fields)
        f2["thickness"] = hh
        return fo_residual(u, g, f2, dirichlet_values=dv)

    hard_g = grid
    smooth_g = dataclasses.replace(grid, glp_mode="smooth", glp_width=10.0)
    ste_g = dataclasses.replace(grid, glp_mode="ste", glp_width=10.0)
    # The specification's modes: no width, so glp_width is irrelevant to them
    area_g = dataclasses.replace(grid, glp_mode="area", glp_width=None)
    area_ste_g = dataclasses.replace(grid, glp_mode="area_ste", glp_width=None)

    r_hard = np.asarray(resid(hard_g, h))
    r_smooth = np.asarray(resid(smooth_g, h))
    r_ste = np.asarray(resid(ste_g, h))

    def loss(g: "FOGrid", hh: jax.Array) -> jax.Array:
        return jnp.sum(resid(g, hh) ** 2)

    return types.SimpleNamespace(
        area_g=area_g,
        area_ste_g=area_ste_g,
        fields=fields,
        grid=grid,
        h=h,
        hard_g=hard_g,
        loss=loss,
        r_hard=r_hard,
        r_smooth=r_smooth,
        r_ste=r_ste,
        resid=resid,
        smooth_g=smooth_g,
        ste_g=ste_g,
    )


def check_the_rank_restricted_pattern_is_the_full_pattern_restricted_to_owned_rows(
    bundle: str, size: int, suite_bundle: Callable[[str], str]
) -> None:
    """The restricted pattern build's correctness, at 0 solves and with no MPI.

    Args:
        bundle: The ``bundle`` parameter.
        size: The ``size`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo import assembly as _asm
    from jaxmali.solver.fo.jacobian import constraint_diagonals
    from jaxmali.solver.fo.solve import element_ownership_for_rank

    colcut = _the_production_column_cut_and_the_full_pattern(bundle, size, suite_bundle)
    rows_seen = 0
    ghost_fracs = []
    off_unowned = []
    for rank in range(size):
        _owned, incident, _halo = element_ownership_for_rank(
            colcut.grid.conn, colcut.col_idx, colcut.cols_per, rank
        )
        rpat = _the_ranks_restricted_pattern(
            colcut.col_idx, colcut.col_start, colcut.grid, incident, rank
        )
        rows_seen += rpat.rows.size
        ghost_fracs.append(1.0 - _owned.size / max(incident.size, 1))
        off_unowned.append(int((~rpat.own_dof[np.asarray(rpat.loc.indices)]).sum()))

        # (1) rows this rank does not own carry nothing, including Dirichlet ones,
        #     which would otherwise claim a diagonal slot belonging to another row.
        _assert_only_owned_rows_carry_entries(colcut.counts_full, rpat.loc, rpat.own_dof, rank)
        # (2) the column lists themselves, concatenated in canonical row order
        g_of_l = _the_slot_map_with_the_column_lists_asserted(
            colcut.full, rpat.loc, rank, rpat.rows
        )
        for field, elems_of in (
            ("pos_volume", np.asarray(colcut.grid.conn)[incident]),
            (
                "pos_basal",
                np.asarray(colcut.grid.conn)[np.asarray(colcut.grid.basal_elems)[rpat.keep_basal]][
                    :, list(_asm.WEDGE_BOTTOM)
                ],
            ),
        ):
            ref = np.asarray(getattr(colcut.full, field))[
                incident if field == "pos_volume" else rpat.keep_basal
            ]
            got = np.asarray(getattr(rpat.loc, field))
            assert got.shape == ref.shape, f"rank {rank}: {field} shape {got.shape} vs {ref.shape}"
            r_dof = 2 * elems_of[:, :, None, None, None] + np.arange(2)[None, None, :, None, None]
            owned_entry = rpat.own_dof[np.broadcast_to(r_dof, ref.shape)]
            assert np.array_equal(g_of_l[got][owned_entry], ref[owned_entry]), (
                f"rank {rank}: {field} disagrees with the full build on an owned row"
            )
            assert (got[~owned_entry] == rpat.loc.indices.size).all(), (
                f"rank {rank}: {field} keeps a slot for a row this rank does not own"
            )
        # (4) the Dirichlet diagonals: the owned subset, same order
        assert np.array_equal(
            g_of_l[np.asarray(rpat.loc.diri_diag_pos)],
            np.asarray(colcut.full.diri_diag_pos)[
                rpat.own_dof[np.asarray(colcut.full.indices)[colcut.full.diri_diag_pos]]
            ],
        ), f"rank {rank}: the Dirichlet diagonal slots differ"
        # (5) The capacity constraint diagonals, which are live here and not a
        #     hypothetical: both bundles are the shipping padded build
        #     (`node_constraint` 77 nonzero on mismip8km, 756 on dome2km), so
        #     `constraint_diagonals` returns a real set. Under a restricted pattern
        #     the rows this rank does not own carry no entries at all, and the
        #     function's "every non-Dirichlet dof has a diagonal" assert (the one
        #     that catches the per-(node, component) skip) would fire on them; the
        #     mask is what keeps that assert a real check instead of a casualty.
        #     Asserted as equality against the full build's owned subset, because
        #     `(cd_full is None) == (cd_loc is None)` is satisfied by any two
        #     non-empty sets and is not evidence.
        cd_full = constraint_diagonals(colcut.full, colcut.grid)
        cd_loc = constraint_diagonals(rpat.loc, colcut.grid, own_dof=rpat.own_dof)
        _assert_the_constraint_diagonals_are_the_owned_subset(
            cd_full, cd_loc, g_of_l, rpat.own_dof, rank
        )
        # (6) the restriction key round-trips, and refuses a neighbour's
        assert rpat.loc.restricted_to(rpat.own_node, incident, rpat.keep_basal)
        assert not rpat.loc.restricted_to(~rpat.own_node, incident, rpat.keep_basal)
        assert colcut.full.local_from is None and not colcut.full.restricted_to(
            rpat.own_node, incident, rpat.keep_basal
        )

    # Coverage asserted, per rank, on the ghost column. A non-empty ghost element set cannot be
    # asked of every rank: rank 0 never has one, because `owner` is `el_ranks.min(axis=1)` and
    # rank 0 therefore owns every element touching a rank-0 column. The quantity that reaches the
    # restriction's hard case is the ghost column: an owned row whose column list contains dofs
    # this rank does not own, which exists only because the adjacency is built from the incident
    # cover rather than the owned set. That is the one thing a restriction could plausibly get
    # wrong while passing every equality above, so it is what is asserted, per rank.
    assert rows_seen == colcut.full.n_dofs, (
        f"the {size} ranks' owned rows cover {rows_seen} of {colcut.full.n_dofs} dofs — "
        "the cut is not a partition, so the equalities above are not a proof"
    )
    assert min(off_unowned) > 0, (
        f"size={size}: a rank's owned rows reach no column it does not own "
        f"({off_unowned}) — the restriction's hard case is never exercised here"
    )
    assert max(ghost_fracs) > 0.0, (
        f"size={size} produced no ghost elements at all ({ghost_fracs}) — the cut "
        "is not actually cutting the mesh"
    )
    print(
        f"\nrestricted pattern [{bundle}, size={size}]: {colcut.full.n_dofs} dofs partitioned, "
        f"ghost elements {100 * min(ghost_fracs):.2f}-{100 * max(ghost_fracs):.2f} %, "
        f"unowned columns per rank {min(off_unowned)}-{max(off_unowned)} — exact"
    )


def _the_production_column_cut_and_the_full_pattern(
    bundle: str, size: int, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The grid at its file state, its columns in production order, their cut and full pattern.

    Args:
        bundle: The assembly-truth bundle's name.
        size: The rank count of the cut.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``col_idx``, ``col_start``, ``cols_per``, ``counts_full``, ``full``, ``grid``, by name.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static
    from jaxmali.solver.fo.jacobian import build_fo_jacobian
    from jaxmali.solver.fo.solve import column_structure, spatial_column_order

    static = _pin_mali_modes(fo_static(suite_bundle(bundle)))
    grid, _, _ = cast("tuple", fo_grid_at_state(static))
    n_if, n_cols, col_idx, lev = column_structure(grid)
    # The production column order, not the file's: `FOSolveContext` permutes with
    # `spatial_column_order`, and a gate that asks the file order measures a
    # partition nothing ships.
    col_first0 = np.argsort(col_idx * n_if + lev)[::n_if]
    new_of_old = np.empty(n_cols, dtype=np.int64)
    new_of_old[spatial_column_order(np.asarray(grid.coords)[col_first0, :2])] = np.arange(n_cols)
    col_idx = new_of_old[col_idx]

    full = build_fo_jacobian(grid)
    cols_per = [n_cols // size + (1 if r < n_cols % size else 0) for r in range(size)]
    col_start = np.concatenate([[0], np.cumsum(cols_per)])
    counts_full = np.diff(np.asarray(full.indptr))
    return types.SimpleNamespace(
        col_idx=col_idx,
        col_start=col_start,
        cols_per=cols_per,
        counts_full=counts_full,
        full=full,
        grid=grid,
    )


def _the_ranks_restricted_pattern(
    col_idx: np.ndarray, col_start: np.ndarray, grid: "FOGrid", incident: np.ndarray, rank: int
) -> types.SimpleNamespace:
    """One rank's owned nodes and dofs, its incident basal sides and its restricted pattern.

    Args:
        col_idx: Each node's column, in production order.
        col_start: Each rank's first column, the column count last.
        grid: The grid at its file state.
        incident: The elements incident to the rank's owned columns.
        rank: The rank.

    Returns:
        ``keep_basal``, ``loc``, ``own_dof``, ``own_node``, ``rows``, by name.
    """
    from jaxmali.solver.fo.assembly import subset_elements
    from jaxmali.solver.fo.jacobian import build_fo_jacobian

    _lg, _lf, keep_basal, _kl = subset_elements(grid, {}, incident)
    own_node = (col_idx >= col_start[rank]) & (col_idx < col_start[rank + 1])
    own_dof = np.repeat(own_node, 2)
    loc = build_fo_jacobian(grid, own_node=own_node, elems=incident, basal_sel=keep_basal)
    rows = np.flatnonzero(own_dof)
    return types.SimpleNamespace(
        keep_basal=keep_basal, loc=loc, own_dof=own_dof, own_node=own_node, rows=rows
    )


def _assert_only_owned_rows_carry_entries(
    counts_full: np.ndarray, loc: "FOJacobian", own_dof: np.ndarray, rank: int
) -> None:
    """Assert unowned rows carry no entries and each owned row the full build's count.

    Args:
        counts_full: Each row's entry count in the full build.
        loc: The rank's restricted pattern.
        own_dof: Whether the rank owns each dof.
        rank: The rank.
    """
    counts_loc = np.diff(np.asarray(loc.indptr))
    assert (counts_loc[~own_dof] == 0).all(), f"rank {rank}: unowned rows carry entries"
    assert np.array_equal(counts_loc[own_dof], counts_full[own_dof]), (
        f"rank {rank}: an owned row's entry count differs from the full build's"
    )


def _the_slot_map_with_the_column_lists_asserted(
    full: "FOJacobian", loc: "FOJacobian", rank: int, rows: np.ndarray
) -> np.ndarray:
    """Each local slot's full-build slot, the owned rows' column lists asserted the full build's.

    Args:
        full: The full build's pattern.
        loc: The rank's restricted pattern.
        rank: The rank.
        rows: The rank's owned dofs, ascending.

    Returns:
        ``g_of_l``.
    """
    want = np.concatenate(
        [np.asarray(full.indices)[full.indptr[r] : full.indptr[r + 1]] for r in rows]
    )
    assert np.array_equal(np.asarray(loc.indices), want), (
        f"rank {rank}: the owned rows' column lists differ from the full build's"
    )
    # (3) Positions. Map local canonical slots back to global ones and compare
    #     where the row is owned; assert the rest go to the dump, as a rebase of
    #     the full pattern sends them.
    g_of_l = np.empty(loc.indices.size + 1, dtype=np.int64)
    g_of_l[: loc.indices.size] = np.concatenate(
        [np.arange(full.indptr[r], full.indptr[r + 1]) for r in rows]
    )
    g_of_l[loc.indices.size] = np.asarray(full.indices).size  # dump -> dump
    return g_of_l


def _assert_the_constraint_diagonals_are_the_owned_subset(
    cd_full: tuple | None, cd_loc: tuple | None, g_of_l: np.ndarray, own_dof: np.ndarray, rank: int
) -> None:
    """Assert the capacity constraint diagonals are the full build's owned subset, slot for slot.

    Args:
        cd_full: The full build's constraint diagonals (positions, dofs), or None.
        cd_loc: The rank's constraint diagonals (positions, dofs), or None.
        g_of_l: Each local slot's full-build slot, the dump last.
        own_dof: Whether the rank owns each dof.
        rank: The rank.
    """
    assert (cd_full is None) == (cd_loc is None)
    if cd_full is not None:
        pos_f, dofs_f = (np.asarray(x) for x in cd_full)
        pos_l, dofs_l = (np.asarray(x) for x in cast("tuple[Any, ...]", cd_loc))
        keep = own_dof[dofs_f]
        assert keep.any(), f"rank {rank}: no capacity-constrained dof is owned here"
        assert np.array_equal(dofs_l, dofs_f[keep]), (
            f"rank {rank}: the constrained dof set is not the full build's owned subset"
        )
        assert np.array_equal(g_of_l[pos_l], pos_f[keep]), (
            f"rank {rank}: a constrained diagonal lands in a different CSR slot"
        )


def check_vectorised_jacobian_pattern_is_exactly_the_loop_reference(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """The CSR pattern build is exact integer equality against the retained loop reference.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    import time

    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static
    from jaxmali.solver.fo.jacobian import (
        build_fo_jacobian_loops,
        build_fo_jacobian_vectorised,
    )

    static = fo_static(suite_bundle(bundle))
    static = _pin_mali_modes(static)  # clause 2: MALI's config, explicit
    grid, _, _ = cast("tuple", fo_grid_at_state(static))

    t0 = time.perf_counter()
    ref = build_fo_jacobian_loops(grid)
    t_ref = time.perf_counter() - t0
    t0 = time.perf_counter()
    new = build_fo_jacobian_vectorised(grid)
    t_new = time.perf_counter() - t0

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"fo_jacobian_vectorised_{bundle}.npz"),
        n_dofs=new.n_dofs,
        nnz=new.indices.size,
        t_loops=t_ref,
        t_vectorised=t_new,
        n_elem=np.asarray(grid.conn).shape[0],
    )
    print(
        f"\njacobian pattern [{bundle}]: n_dofs {new.n_dofs}, nnz {new.indices.size}; "
        f"loops {t_ref:.3f}s -> vectorised {t_new:.3f}s = {t_ref / max(t_new, 1e-9):.1f}x"
    )

    # Coverage asserted: an empty grid would make every equality below vacuous.
    assert new.indices.size > 500_000, f"only {new.indices.size} nonzeros — not a real pattern"
    assert np.asarray(new.pos_volume).size > 1_000_000, "pos_volume is too small to be real"

    # Exact integer equality, field by field: not a tolerance.
    #
    # The position arrays' dtypes differ by design, and requiring them to match is a defect. The
    # live path's `pos_volume`/`pos_basal` are int32 (413 MB at AIS; memory is the binding
    # constraint) and the retained loop reference is int64, correctly, because an instrument that
    # inherits the optimization it is checking is not independent. `np.array_equal` compares
    # values, not dtypes, so the equality still binds, and the dtype is asserted on its own.
    #
    # Asserting the live dtype positively is strictly stronger than requiring the two to match: a
    # match would pass if both sides silently widened back to int64, losing the whole saving with
    # nothing firing, whereas the positive assertion catches exactly that.
    _POSITION_FIELDS = ("pos_volume", "pos_basal")
    for field in ("indptr", "indices", "pos_volume", "pos_basal", "diri_diag_pos"):
        a = np.asarray(getattr(ref, field))
        b = np.asarray(getattr(new, field))
        assert a.shape == b.shape, f"{field}: shape {a.shape} vs {b.shape}"
        if field in _POSITION_FIELDS:
            assert b.dtype == np.int32, (
                f"{field} is {b.dtype} on the LIVE path, not int32 — the narrowing has "
                "been lost and pos_volume is back to 787 MB at AIS, where memory (not time) "
                "is the binding constraint. The bound is checked at jacobian.py:144, so a "
                "legitimate widening RAISES there; a silent one lands here"
            )
            assert a.dtype == np.int64, (
                f"the loop REFERENCE's {field} is {a.dtype}, not int64 — the reference has "
                "inherited the live path's narrowing and is no longer an independent check "
                "of the positions' range"
            )
        else:
            assert a.dtype == b.dtype, f"{field}: dtype {a.dtype} vs {b.dtype}"
        assert np.array_equal(a, b), (
            f"{field}: {int((a != b).sum())} of {a.size} entries differ — the CSR "
            "pattern is not identical, so the assembled Jacobian would scatter to the "
            "wrong places"
        )
    assert ref.n_dofs == new.n_dofs

    # And the vectorisation must not regress: the point is the speedup.
    assert t_new < t_ref, f"vectorised {t_new:.3f}s is not faster than loops {t_ref:.3f}s"
    assert t_ref / max(t_new, 1e-9) > 4.0, (
        f"only {t_ref / max(t_new, 1e-9):.1f}x — measured 13.3x/14.8x when this landed, "
        "so a fall to under 4x means a Python loop has crept back in"
    )


def check_the_hoisted_qp_geometry_is_bitwise_and_the_residual_cannot_gate_it(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """``geometry=`` reproduces the in-kernel geometry exactly, on both outputs.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo import fo_grid_from_bank, fo_residual
    from jaxmali.solver.fo.jacobian import fo_jacobian_blocks

    root = suite_bundle(bundle)
    grid, fields = fo_grid_from_bank(root)
    grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
    hgeo = _the_traced_and_hoisted_geometry_outputs(fields, grid)
    r_blk_c = np.asarray(
        fo_residual(hgeo.u, grid, fields, dirichlet_values=hgeo.dv, geometry=hgeo.geom_blk)
    )
    jv_blk = np.asarray(fo_jacobian_blocks(hgeo.u, grid, fields, dirichlet_values=hgeo.dv)[0])

    # ---- Arm 2's injection, before the asserts (it is what the artifact is for)
    pois = _the_volume_blocks_with_one_entry_perturbed(hgeo.jv_t)
    a_traced, a_cached = hgeo.action(hgeo.jv_t, hgeo.jb_t), hgeo.action(hgeo.jv_c, hgeo.jb_c)
    a_poison = hgeo.action(pois.jv_poisoned, hgeo.jb_t)
    np.savez(
        os.path.join(pois.art_dir, f"fo_geometry_hoist_{bundle}.npz"),
        residual_traced=hgeo.r_traced,
        residual_cached=hgeo.r_cached,
        jaction_traced=a_traced,
        jaction_cached=a_cached,
        jaction_poisoned=a_poison,
        qp_grad_absmax=np.abs(np.asarray(hgeo.geom[0])).max(),
        qp_grad_blocked_absdiff=np.abs(
            np.asarray(hgeo.geom_blk[0]) - np.asarray(hgeo.geom[0])
        ).max(),
        qp_meas_absmax=np.abs(np.asarray(hgeo.geom[1])).max(),
        n_qp=np.asarray(hgeo.geom[1]).shape[1],
        poisoned_entry=np.array([pois.i_max, pois.before]),
    )
    print(
        f"\ngeometry hoist [{bundle}]: {hgeo.conn.shape[0]} elements x "
        f"{np.asarray(hgeo.geom[1]).shape[1]} QPs   "
        f"residual bitwise={np.array_equal(hgeo.r_traced, hgeo.r_cached)}  "
        f"j_vol bitwise={np.array_equal(hgeo.jv_t, hgeo.jv_c)}  "
        f"j_bas bitwise={np.array_equal(hgeo.jb_t, hgeo.jb_c)}"
    )

    # ---- Arm 1: bitwise, both outputs ------------------------------------
    assert np.array_equal(hgeo.r_traced, hgeo.r_cached), (
        f"residual moved: max |Δ| {np.abs(hgeo.r_traced - hgeo.r_cached).max():.3e}"
    )
    assert np.array_equal(hgeo.jv_t, hgeo.jv_c), (
        f"volume blocks moved: max |Δ| {np.abs(hgeo.jv_t - hgeo.jv_c).max():.3e}"
    )
    assert np.array_equal(hgeo.jb_t, hgeo.jb_c), "basal blocks moved"

    # ---- Arm 2: the residual is blind to a Jacobian-only defect ----------
    # Coverage asserted, not reported: the number proving the Jacobian arm can
    # fail is the J·v shift, and the number proving it is needed is the residual's
    # zero.
    shift = float(np.abs(a_poison - a_traced).max())
    assert shift > 0.0, (
        "the J·v action did not move under a perturbed block entry — this arm "
        "cannot fail on the defect it exists for"
    )
    assert np.array_equal(hgeo.r_traced, hgeo.r_cached), (
        "the residual arm moved under a JACOBIAN-only injection, which would mean "
        "the two are not separable and this coverage claim is wrong"
    )
    print(
        f"  coverage: one block entry at 1e-9 relative shifts J·v by {shift:.3e} "
        f"and the residual by exactly 0.0"
    )

    # ---- Arm 3: what the production lowering costs, measured --------------
    # `ELEM_BLOCK` is a lowering choice, so it reassociates the per-element
    # quadrature sum. The bound is on the relative size of that against the
    # field's own scale, and it is asserted rather than reported.
    from jaxmali.solver.fo.assembly import ELEM_BLOCK

    assert ELEM_BLOCK is not None and hgeo.conn.shape[0] > ELEM_BLOCK, (
        f"this arm is vacuous: ELEM_BLOCK={ELEM_BLOCK} against {hgeo.conn.shape[0]} "
        "elements, so no chunk boundary is crossed and the blocked path is the "
        "unblocked one"
    )
    # The geometry table's own lowering, measured: the term arm 3 carries because the table itself
    # is blocked.
    rel_g = float(
        np.abs(np.asarray(hgeo.geom_blk[0]) - np.asarray(hgeo.geom[0])).max()
        / max(np.abs(np.asarray(hgeo.geom[0])).max(), 1e-300)
    )
    rel_r = float(
        np.abs(hgeo.r_blk - hgeo.r_traced).max() / max(np.abs(hgeo.r_traced).max(), 1e-300)
    )
    rel_rc = float(np.abs(r_blk_c - hgeo.r_cached).max() / max(np.abs(hgeo.r_cached).max(), 1e-300))
    rel_j = float(np.abs(jv_blk - hgeo.jv_t).max() / max(np.abs(hgeo.jv_t).max(), 1e-300))
    print(
        f"  ELEM_BLOCK={ELEM_BLOCK} vs unblocked, relative: residual {rel_r:.2e} "
        f"(hoisted {rel_rc:.2e}), volume blocks {rel_j:.2e}, qp_geometry table {rel_g:.2e}"
    )
    assert max(rel_r, rel_rc, rel_j, rel_g) <= 1.0e-12, (
        f"blocking moved the answer by more than reassociation explains: "
        f"residual {rel_r:.3e} / {rel_rc:.3e}, blocks {rel_j:.3e}, table {rel_g:.3e}"
    )


def _the_traced_and_hoisted_geometry_outputs(fields: dict, grid: "FOGrid") -> types.SimpleNamespace:
    """The residual and Jacobian blocks with in-kernel and hoisted geometry, and a J·v action.

    Args:
        fields: The bundle's nodal fields.
        grid: The bundle's pinned grid.

    Returns:
        ``action``, ``conn``, ``dv``, ``geom``, ``geom_blk``, ``jb_c``, ``jb_t``, ``jv_c``,
        ``jv_t``, ``r_blk``, ``r_cached``, ``r_traced``, ``u``, by name.
    """
    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.fo.assembly import fo_qp_geometry
    from jaxmali.solver.fo.jacobian import fo_jacobian_blocks

    dv = fields.get("dirichlet_values")
    conn = np.asarray(grid.conn)
    n_nodes = int(np.asarray(grid.coords).shape[0])
    # A nonzero, non-uniform u: at u = 0 the viscous block's structure is
    # degenerate (the largest volume-block entry is exactly 0.0 there, measured),
    # and a probe that cannot separate entries cannot localise a defect either.
    rng = np.random.default_rng(20260825)
    u = rng.normal(size=(n_nodes, 2)) * 50.0
    v = rng.normal(size=(n_nodes, 2))

    def action(jv: np.ndarray, jb: np.ndarray) -> np.ndarray:
        out = np.zeros((n_nodes, 2))
        np.add.at(out, conn, np.einsum("eacbd,ebd->eac", np.asarray(jv), v[conn]))
        bn = conn[np.asarray(grid.basal_elems)][:, [0, 2, 1]]
        np.add.at(out, bn, np.einsum("eacbd,ebd->eac", np.asarray(jb), v[bn]))
        return out

    # Two tables. `fo_qp_geometry` takes `elem_block` and defaults to the shipping block, so the two
    # arms below must ask for the lowering each of them is about: arm 1 the unblocked table, arm 3
    # the production one. Handed the blocked table, arm 1 reports that its two sides are not at the
    # same lowering ("the table differs on every element"), not a defect in the hoist.
    geom = fo_qp_geometry(grid, elem_block=None)
    geom_blk = fo_qp_geometry(grid)
    # Arm 1 is evaluated unblocked, and that is where the claim belongs. The hoist's claim is that
    # moving u-independent arithmetic out of the kernel changes nothing, a property of the kernel.
    # `ELEM_BLOCK` changes how the element axis is lowered (`lax.map`'s scan-over-chunks against one
    # wide `vmap`), and the two code paths carry different numbers of mapped operands (5 against 7),
    # so XLA schedules their chunks differently and the last bits move. Asserting bitwise at
    # `elem_block=None` keeps the hoist's claim at full strength; arm 3 then states what the
    # production lowering costs, measured rather than assumed. Widening arm 1 instead would hide
    # both.
    r_traced = np.asarray(
        fo_residual(cast("jax.Array", u), grid, fields, dirichlet_values=dv, elem_block=None)
    )
    r_cached = np.asarray(
        fo_residual(
            cast("jax.Array", u), grid, fields, dirichlet_values=dv, geometry=geom, elem_block=None
        )
    )
    jv_t, jb_t = fo_jacobian_blocks(
        cast("jax.Array", u), grid, fields, dirichlet_values=dv, elem_block=None
    )
    jv_c, jb_c = fo_jacobian_blocks(
        cast("jax.Array", u), grid, fields, dirichlet_values=dv, geometry=geom, elem_block=None
    )
    jv_t, jb_t = np.asarray(jv_t), np.asarray(jb_t)
    jv_c, jb_c = np.asarray(jv_c), np.asarray(jb_c)
    # Arm 3's arrays: the shipping lowering, same two paths.
    r_blk = np.asarray(fo_residual(cast("jax.Array", u), grid, fields, dirichlet_values=dv))
    return types.SimpleNamespace(
        action=action,
        conn=conn,
        dv=dv,
        geom=geom,
        geom_blk=geom_blk,
        jb_c=jb_c,
        jb_t=jb_t,
        jv_c=jv_c,
        jv_t=jv_t,
        r_blk=r_blk,
        r_cached=r_cached,
        r_traced=r_traced,
        u=u,
    )


def _the_volume_blocks_with_one_entry_perturbed(jv_t: np.ndarray) -> types.SimpleNamespace:
    """The volume blocks with their largest entry moved 1e-9 relative, the move asserted.

    Args:
        jv_t: The volume blocks, in-kernel geometry, unblocked.

    Returns:
        ``art_dir``, ``before``, ``i_max``, ``jv_poisoned``, by name.
    """
    flat = jv_t.ravel().copy()
    i_max = int(np.argmax(np.abs(flat)))
    before = float(flat[i_max])
    flat[i_max] = before * (1.0 + 1.0e-9)
    assert flat[i_max] != before, (
        "NC DID NOT APPLY: the perturbed entry did not move. A zero entry is a "
        "no-op injection and reads exactly like a control that fired."
    )
    jv_poisoned = flat.reshape(jv_t.shape)

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    return types.SimpleNamespace(
        art_dir=art_dir, before=before, i_max=i_max, jv_poisoned=jv_poisoned
    )


def the_frozen_and_live_weight_grids(root: str) -> types.SimpleNamespace:
    """The file-state grid, a candidate velocity, and grids under a frozen and a live weight.

    Args:
        root: The dome bundle's run directory.

    Returns:
        ``coords``, ``dv``, ``fields``, ``g0``, ``g_frozen``, ``g_live``, ``n_disagree``, ``ne``,
        ``nn``, ``u``, ``w_live``, by name.
    """
    import dataclasses

    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    static = fo_static(root)
    h0 = np.asarray(static.h_file, dtype=np.float64)
    g0, fields, _fg = cast("tuple", fo_grid_at_state(static, thickness=h0))
    ne = int(np.asarray(g0.conn).shape[0])
    nn = int(np.asarray(g0.coords).shape[0])
    u = jnp.asarray(np.random.default_rng(20260908).normal(0.0, 50.0, size=(nn, 2)))
    dv = fields.get("dirichlet_values")
    coords = jnp.asarray(g0.coords)

    # TWO capacity weights that differ on a large, disjoint-ish set of elements —
    # the shape a state change produces under a fixed capacity.
    w_frozen = np.ones(ne)
    w_frozen[::7] = 0.0
    w_live = np.ones(ne)
    w_live[::5] = 0.0
    n_disagree = int((w_frozen != w_live).sum())
    assert n_disagree > ne // 10, (
        f"the two weights disagree on only {n_disagree} of {ne} elements — the row "
        "cannot distinguish a frozen weight from a live one"
    )

    g_frozen = dataclasses.replace(g0, elem_weight=w_frozen)
    g_live = dataclasses.replace(g0, elem_weight=w_live)
    return types.SimpleNamespace(
        coords=coords,
        dv=dv,
        fields=fields,
        g0=g0,
        g_frozen=g_frozen,
        g_live=g_live,
        n_disagree=n_disagree,
        ne=ne,
        nn=nn,
        u=u,
        w_live=w_live,
    )


def the_frozen_and_live_constraint_grids(
    g0: "FOGrid", nn: int, w_live: np.ndarray
) -> types.SimpleNamespace:
    """Grids under the live weight with a frozen and a live node constraint, asserted to differ.

    Args:
        g0: The file-state grid.
        nn: The node count.
        w_live: The live capacity weight.

    Returns:
        ``gn_frozen``, ``gn_live``, ``n_nc``, ``nc_live``, by name.
    """
    import dataclasses

    nc_frozen = np.zeros(nn)
    nc_live = np.zeros(nn)
    nc_live[::3] = 1.0
    n_nc = int((nc_frozen != nc_live).sum())
    assert n_nc > nn // 10, f"the two constraints disagree on only {n_nc} of {nn} nodes"
    gn_frozen = dataclasses.replace(g0, elem_weight=w_live, node_constraint=nc_frozen)
    gn_live = dataclasses.replace(g0, elem_weight=w_live, node_constraint=nc_live)
    return types.SimpleNamespace(gn_frozen=gn_frozen, gn_live=gn_live, n_nc=n_nc, nc_live=nc_live)


def check_every_ELEMENT_BLOCK_is_BITWISE_block_32s_where_32_does_not_divide_the_elements(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """The shipping block's remainder is every block's.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo import fo_grid_from_bank, fo_residual
    from jaxmali.solver.fo.assembly import REMAINDER_BLOCK, fo_qp_geometry
    from jaxmali.solver.fo.jacobian import fo_jacobian_blocks

    grid, fields = fo_grid_from_bank(suite_bundle(bundle))
    grid = _pin_mali_grid(grid)
    dv = fields.get("dirichlet_values")
    ne = int(np.asarray(grid.conn).shape[0])
    n_nodes = int(np.asarray(grid.coords).shape[0])
    u = np.random.default_rng(20260825).normal(size=(n_nodes, 2)) * 50.0
    blocks = (8, 16, 64, 128)
    if ne % REMAINDER_BLOCK == 0 or ne < 128:
        pytest.skip(
            f"{bundle}: the fixture has no remainder against block 32 ({ne} elements), so "
            "this row could see nothing"
        )
    # The row's coverage: the blocks whose remainder differs from block 32's are the ones the
    # unpinned map would move; at least one must be among those tested.
    covered = [b for b in blocks if ne % b != ne % REMAINDER_BLOCK]
    assert covered, f"{bundle}: {ne} elements, no tested block's remainder differs from 32's"

    def outs(b: int) -> list:
        g = fo_qp_geometry(grid, elem_block=b)
        r = fo_residual(
            cast("jax.Array", u), grid, fields, dirichlet_values=dv, geometry=g, elem_block=b
        )
        jv, jb = fo_jacobian_blocks(
            cast("jax.Array", u), grid, fields, dirichlet_values=dv, geometry=g, elem_block=b
        )
        return [np.asarray(x) for x in (g[0], g[1], r, jv, jb)]

    ref = outs(REMAINDER_BLOCK)
    for b in blocks:
        moved = [int(np.count_nonzero(x != y)) for x, y in zip(outs(b), ref, strict=True)]
        assert moved == [0] * 5, (
            f"{bundle} block {b} against 32: (geometry, geometry, residual, J volume, J basal) "
            f"moved {moved}"
        )
