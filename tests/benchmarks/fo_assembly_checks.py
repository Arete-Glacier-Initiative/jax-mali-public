"""The assembly-truth rows' checks against Albany's banked entries, Jacobian and residual.

The bundles the rows read, the entry identity at every Newton iterate, the negative control's
localisation, the Jacobian's sparsity and its values, the residual's capability on both
banks, the temperature's marshaling, the shared parameters' liveness on the cross fixtures and
the marine extension at the template state, each one row's body in `test_fo_assembly`.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.reference import pin_mali_grid as _pin_mali_grid
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.assembly import FOGrid
    from jaxmali.solver.fo.head import FOBackend

ASSEMBLY_BUNDLE = "assemblytruth_dome2km"


_ITERS = ("000", "001", "002", "003", "004", "005", "006", "007")


ASSEMBLY_BUNDLES = (
    "assemblytruth_dome2km",
    "assemblytruth_mismip8km",
    "assemblytruth_humboldt3km",
    "assemblytruth_stiffness8km",
)


_EXPECTATIONS = dict(
    # measured: worst 1.4e-14 across all iterates
    entry_rel=1.0e-10,  # the entry-identity gate, ~4 decades of headroom
    action_rel=1.0e-10,  # J·v actions off the SDBC rows
    fd_rel=1.0e-6,  # grad-of-norm FD row (f64 central differences)
    converged_class=1.0e-8,  # |F(sol_last)|max / problem scale (measured ~1e-9)
)


def check_entry_identity_all_iterates(bundle: str, suite_bundle: Callable[[str], str]) -> None:
    """Our residual against Albany's banked rhs, entry by entry, on every banked iterate.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    import glob

    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.mali import dofmap as dm

    bmaps = _the_bundle_grid_with_its_coverage_asserted(bundle, suite_bundle)

    sols = sorted(glob.glob(os.path.join(bmaps.root, "sol-*.mm")))
    assert len(sols) >= 2, "the bank must hold >= 2 iterates"
    scale = None
    worst = {}
    for spath in sols:
        it = spath.rsplit("-", 1)[1][:-3]
        sol = np.asarray(dm.read_mm_array(spath))
        rhs = np.asarray(dm.read_mm_array(os.path.join(bmaps.root, f"rhs-{it}.mm")))
        u = np.stack([sol[bmaps.idx0], sol[bmaps.idx1]], 1)
        ours = np.zeros_like(rhs)
        res = np.asarray(
            fo_residual(cast("jax.Array", u), bmaps.grid, bmaps.fields, dirichlet_values=bmaps.dv)
        )
        ours[bmaps.idx0] = res[:, 0]
        ours[bmaps.idx1] = res[:, 1]
        if scale is None:
            scale = np.abs(rhs).max()  # the problem scale (iterate 0)
        if bundle in ("assemblytruth_mismip8km", "assemblytruth_stiffness8km") and it == "001":
            wall_c0 = np.array(
                [bmaps.gpos[2 * g0] for g0 in bmaps.grid.node_gid0[bmaps.grid.dirichlet_nodes]]
            )
            wall_c1 = np.array(
                [bmaps.gpos[2 * g0 + 1] for g0 in bmaps.grid.node_gid0[bmaps.grid.dirichlet_nodes]]
            )
            assert np.abs(rhs[wall_c0]).max() > 0.0, "wall U0 rows dead — split unexercised"
            assert np.abs(rhs[wall_c1]).max() == 0.0, "wall U1 rows not constrained"
        if bundle == "assemblytruth_humboldt3km" and it == "001":
            dr0 = np.array(
                [bmaps.gpos[2 * g0] for g0 in bmaps.grid.node_gid0[bmaps.grid.dirichlet_nodes]]
            )
            dr1 = np.array(
                [bmaps.gpos[2 * g0 + 1] for g0 in bmaps.grid.node_gid0[bmaps.grid.dirichlet_nodes]]
            )
            assert np.abs(rhs[dr0]).max() == 0.0 and np.abs(rhs[dr1]).max() == 0.0, (
                "both-component SDBC rows not constrained in the banked rhs"
            )
        worst[it] = float(np.abs(ours - rhs).max() / scale)
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"fo_assembly_gate_{bundle}.npz"),
        scale=cast("Any", scale),
        **cast("dict[str, Any]", worst),
    )
    print(f"\nFO entry gate [{bundle}] (worst/scale per iterate): {worst}")
    for it, w in worst.items():
        assert w <= _EXPECTATIONS["entry_rel"], f"iter {it}: {w:.3e}"


def _the_bundle_grid_with_its_coverage_asserted(
    bundle: str, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The bundle's pinned grid, fields and dof maps, each term it gates asserted exercised.

    Args:
        bundle: The assembly-truth bundle's name.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``dv``, ``fields``, ``gpos``, ``grid``, ``idx0``, ``idx1``, ``root``, by name.
    """
    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.mali import dofmap as dm

    root = suite_bundle(bundle)
    grid, fields = fo_grid_from_bank(root)
    grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gpos = {g: i for i, g in enumerate(gids)}
    idx0 = np.array([gpos[2 * g0] for g0 in grid.node_gid0])
    idx1 = np.array([gpos[2 * g0 + 1] for g0 in grid.node_gid0])
    dv = fields.get("dirichlet_values")

    # Per-term coverage, per fixture (the vacuity guard): each bank must
    # exercise the terms it is credited with gating.
    if bundle in ("assemblytruth_mismip8km", "assemblytruth_stiffness8km"):
        assert grid.basal_power != 1.0, "Weertman power not read from the deck"
        assert grid.dirichlet_comps == (1,), "per-component SDBC not read"
        # The prescribed wall values are zero (free-slip: v = 0); the per-component
        # coverage is that the walls' U0 rows stay live in the banked rhs while U1
        # rows are constrained, asserted against iterate 001 below.
        assert dv is not None
        # GL-crossing basal sides: mixed grounded/floating QPs must exist.
        from jaxmali.solver.fo import assembly as A

        bn = grid.conn[grid.basal_elems][:, list(A.WEDGE_BOTTOM)]
        h_q = np.einsum("qn,bn->bq", A.TRI8_BF, fields["thickness"][bn])
        b_q = np.einsum("qn,bn->bq", A.TRI8_BF, fields["bed"][bn])
        gq = grid.rho_ice * h_q > -grid.rho_ocean * b_q
        mixed = (gq.any(axis=1) & ~gq.all(axis=1)).sum()
        assert mixed > 0, "no GL-crossing basal side — the GLP staircase is unexercised"
    elif bundle == "assemblytruth_humboldt3km":
        from jaxmali.solver.fo import assembly as A

        # Temperature-based viscosity, both Arrhenius branches live.
        assert grid.flow_rate_type == "temperature", "PB1982 path not selected from the deck"
        t_el = fields["temperature_el"]
        assert (t_el < 263.15).any() and (t_el > 263.15).any(), (
            "one Arrhenius branch unexercised — the PB1982 switch is not covered"
        )
        # Hydrostatic N in-graph, its max() clamp exercised both ways at
        # basal QPs (grounded land N>0; floating/near-flotation N clamps 0).
        assert grid.n_eff_type == "hydrostatic"
        bn = grid.conn[grid.basal_elems][:, list(A.WEDGE_BOTTOM)]
        h_q = np.einsum("qn,bn->bq", A.TRI8_BF, fields["thickness"][bn])
        b_q = np.einsum("qn,bn->bq", A.TRI8_BF, fields["bed"][bn])
        n_q = grid.rho_ice * h_q - np.maximum(-grid.rho_ocean * b_q, 0.0)
        assert (n_q > 0).any() and (n_q < 0).any(), "hydrostatic-N clamp unexercised"
        # Both-component SDBC with nonzero prescribed values (858 nodes),
        # rows asserted exactly zero against iterate 001 below.
        assert grid.dirichlet_comps == (0, 1) and dv is not None and np.abs(dv).max() > 1.0
        # Marine-extension columns (the interface's eps = 1e-3 km).
        assert (np.abs(fields["thickness"] - 1e-3) < 1e-12).any(), "no extension columns"
        # The deck-declared scalar Cubature Degree path (18-QP volume rule).
        assert grid.cub_vert_deg == 4, "deck-declared cubature not selected"
    else:
        assert grid.lateral_elems.size > 0, "no lateral sides — the floating front is unexercised"
    return types.SimpleNamespace(
        dv=dv, fields=fields, gpos=gpos, grid=grid, idx0=idx0, idx1=idx1, root=root
    )


def assert_the_failures_lie_in_the_nodes_elements(
    gids: np.ndarray, grid: "FOGrid", node: int, rel: np.ndarray
) -> None:
    """Assert the perturbed gate fails, and only on rows of the perturbed node's elements.

    Args:
        gids: The banked dof gids, in the rhs map's order.
        grid: The shelf bank's pinned grid.
        node: The perturbed node.
        rel: Each entry's misfit, relative to the problem scale.
    """
    assert rel.max() > _EXPECTATIONS["entry_rel"], "the gate cannot fail — vacuous"
    touched = np.unique(grid.conn[np.isin(grid.conn, node).any(axis=1)])
    allowed = set()
    for n in touched:
        g0 = grid.node_gid0[n]
        allowed.add(2 * g0)
        allowed.add(2 * g0 + 1)
    failing = set(gids[rel > _EXPECTATIONS["entry_rel"]].tolist())
    assert failing and failing <= allowed, (
        f"{len(failing - allowed)} failing entries outside the perturbed node's "
        "element rows — the gate does not localize"
    )


def check_jacobian_sparsity_and_values(bank: tuple) -> None:
    """The banked Jacobian's sparsity set against our pattern, then its values by J·v actions.

    Args:
        bank: The shelf bank: its pinned grid and fields, dof maps, readers and problem scale.
    """
    from jaxmali.solver.fo import fo_residual

    bfill = _the_banked_fill_and_the_shelf_bank(bank)

    # Sparsity: our pattern = all (node_i, node_j) dof pairs of shared
    # elements; SDBC rows keep only the diagonal (PHAL_SDirichlet Jacobian).
    spars = _the_sparsity_sets_ours_against_the_banks(bfill.cols, bfill.grid, bfill.rows)
    for r, c, v in zip(bfill.rows.tolist(), bfill.cols.tolist(), bfill.vals.tolist()):
        spars.val_by_pair[(r, c)] = v
    for r, c in spars.only_banked:
        assert r in spars.diri_rows and spars.val_by_pair[(r, c)] == 0.0, (
            f"banked entry ({r},{c})={spars.val_by_pair[(r, c)]} outside our pattern"
        )
    diri_cols = spars.diri_rows
    assert all(c in diri_cols for (_, c) in spars.only_ours), (
        "our pattern has extra entries outside the SDBC columns"
    )

    # Values: J·v actions via jvp vs the banked matrix, off the SDBC rows.
    linpt = _the_linearisation_point_and_its_dof_maps(
        bfill.gids, bfill.grid, bfill.read, bfill.u_of, bfill.vals
    )

    def action(v_nodes: np.ndarray) -> np.ndarray:
        _, jv = jax.jvp(
            lambda uu: fo_residual(uu, bfill.grid, bfill.fields),
            (jnp.asarray(linpt.u0),),
            (jnp.asarray(v_nodes),),
        )
        return bfill.vec_of(np.asarray(jv))

    off_diri = np.array([g not in spars.diri_rows for g in bfill.gids])
    for _ in range(5):
        v = linpt.rng.standard_normal(linpt.u0.shape)
        actv = _the_action_on_a_direction_by_gid(action, bfill.gids, linpt.idx0, linpt.idx1, v)
        contrib = bfill.vals * np.array([actv.v_by_gid.get(c, 0.0) for c in bfill.cols])
        np.add.at(actv.banked_av, np.array([linpt.gpos[r] for r in bfill.rows]), contrib)
        rel = np.abs(actv.ours_av - actv.banked_av)[off_diri] / (
            linpt.jac_scale * np.abs(actv.vvec).max()
        )
        assert rel.max() <= _EXPECTATIONS["action_rel"], f"J action mismatch {rel.max():.3e}"


def _the_banked_fill_and_the_shelf_bank(bank: tuple) -> types.SimpleNamespace:
    """The first banked Jacobian fill's 0-based triplets, with the shelf bank's grid and readers.

    Args:
        bank: The shelf bank: its root, grid, fields, dof gids, readers and problem scale.

    Returns:
        ``cols``, ``fields``, ``gids``, ``grid``, ``read``, ``rows``, ``u_of``, ``vals``,
        ``vec_of``, by name.
    """
    root, grid, fields, gids, read, u_of, vec_of, scale = bank
    # Banked Jacobian (coordinate MatrixMarket, 1-based dense-box gids).
    rows, cols, vals = [], [], []
    with open(os.path.join(root, "jac-000.mm")) as f:
        f.readline()
        f.readline()
        for line in f:
            r, c, v = line.split()
            rows.append(int(r) - 1)
            cols.append(int(c) - 1)
            vals.append(float(v))
    cols, rows, vals = _the_triplets_as_arrays(cols, rows, vals)
    return types.SimpleNamespace(
        cols=cols,
        fields=fields,
        gids=gids,
        grid=grid,
        read=read,
        rows=rows,
        u_of=u_of,
        vals=vals,
        vec_of=vec_of,
    )


def _the_triplets_as_arrays(
    cols: "list[Any] | np.ndarray", rows: "list[Any] | np.ndarray", vals: "list[Any] | np.ndarray"
) -> tuple:
    """The banked fill's triplets, each list as an array.

    Args:
        cols: The entries' columns, 0-based dense-box gids.
        rows: The entries' rows, 0-based dense-box gids.
        vals: The entries' values.

    Returns:
        ``(cols, rows, vals)``.
    """
    rows = np.array(rows)
    cols = np.array(cols)
    vals = np.array(vals)
    return cols, rows, vals


def _the_sparsity_sets_ours_against_the_banks(
    cols: np.ndarray, grid: "FOGrid", rows: np.ndarray
) -> types.SimpleNamespace:
    """Our sparsity pattern against the banked fill's: SDBC rows and the pairs one side holds.

    Args:
        cols: The banked entries' columns, 0-based dense-box gids.
        grid: The shelf bank's pinned grid.
        rows: The banked entries' rows, 0-based dense-box gids.

    Returns:
        ``diri_rows``, ``only_banked``, ``only_ours``, ``val_by_pair``, by name.
    """
    ours_pairs = set()
    for el in grid.conn:
        gs = grid.node_gid0[el]
        for gi in gs:
            for gj in gs:
                for ci in range(2):
                    for cj in range(2):
                        ours_pairs.add((2 * gi + ci, 2 * gj + cj))
    diri_rows = {2 * grid.node_gid0[n] + c for n in grid.dirichlet_nodes for c in range(2)}
    ours_pairs = {(r, c) for (r, c) in ours_pairs if r not in diri_rows} | {
        (r, r) for r in diri_rows
    }
    banked_pairs = set(zip(rows.tolist(), cols.tolist()))
    only_banked = banked_pairs - ours_pairs
    only_ours = ours_pairs - banked_pairs
    print(
        f"\nsparsity: banked {len(banked_pairs)} ours {len(ours_pairs)} "
        f"banked-only {len(only_banked)} ours-only {len(only_ours)}"
    )
    # Measured SDBC structure: Albany keeps the constrained rows' graph entries as stored zeros (54
    # here, max|val| exactly 0.0), zeroes the columns the same way, and puts a scaled value on the
    # diagonal (1112.77, Albany's SDBC scale). Banked-only entries must therefore be value-zero on
    # SDBC rows; anything else is a real pattern error.
    val_by_pair: dict[Any, Any] = {}
    return types.SimpleNamespace(
        diri_rows=diri_rows, only_banked=only_banked, only_ours=only_ours, val_by_pair=val_by_pair
    )


def _the_linearisation_point_and_its_dof_maps(
    gids: np.ndarray,
    grid: "FOGrid",
    read: Callable[[str, str], np.ndarray],
    u_of: Callable[[np.ndarray], np.ndarray],
    vals: np.ndarray,
) -> types.SimpleNamespace:
    """The first iterate's velocity, the dof maps, the fill's scale and the directions' source.

    Args:
        gids: The banked dof gids, in the rhs map's order.
        grid: The shelf bank's pinned grid.
        read: Reads a banked array by kind and iterate.
        u_of: Maps a banked solution to nodal velocity.
        vals: The banked fill's values.

    Returns:
        ``gpos``, ``idx0``, ``idx1``, ``jac_scale``, ``rng``, ``u0``, by name.
    """
    sol = read("sol", "000")
    u0 = u_of(sol)
    gpos = {g: i for i, g in enumerate(gids)}
    idx0 = np.array([gpos[2 * g0] for g0 in grid.node_gid0])
    idx1 = np.array([gpos[2 * g0 + 1] for g0 in grid.node_gid0])
    jac_scale = np.abs(vals).max()
    rng = np.random.default_rng(41)
    return types.SimpleNamespace(
        gpos=gpos, idx0=idx0, idx1=idx1, jac_scale=jac_scale, rng=rng, u0=u0
    )


def _the_action_on_a_direction_by_gid(
    action: Callable[[np.ndarray], np.ndarray],
    gids: np.ndarray,
    idx0: np.ndarray,
    idx1: np.ndarray,
    v: np.ndarray,
) -> types.SimpleNamespace:
    """Our J·v on a direction, the direction in gid order and by gid, and a zeroed banked J·v.

    Args:
        action: Our J·v at the first iterate, in gid order, on a nodal direction.
        gids: The banked dof gids, in the rhs map's order.
        idx0: Each node's first velocity component's position in gid order.
        idx1: Each node's second velocity component's position in gid order.
        v: The nodal direction.

    Returns:
        ``banked_av``, ``ours_av``, ``v_by_gid``, ``vvec``, by name.
    """
    ours_av = action(v)
    vvec = np.zeros(gids.size)
    vvec[idx0] = v[:, 0]
    vvec[idx1] = v[:, 1]
    v_by_gid = {g: vvec[i] for i, g in enumerate(gids)}
    banked_av = np.zeros(gids.size)
    return types.SimpleNamespace(banked_av=banked_av, ours_av=ours_av, v_by_gid=v_by_gid, vvec=vvec)


def check_residual_capability(bank: tuple) -> None:
    """The residual's capability: F without a solve, its gradients and its batching.

    Args:
        bank: The shelf bank: its pinned grid and fields, dof maps, readers and problem scale.
    """
    from jaxmali.solver.fo import fo_residual

    root, grid, fields, gids, read, u_of, vec_of, scale = bank
    u_last = u_of(read("sol", _ITERS[-1]))
    f_last = np.abs(vec_of(np.asarray(fo_residual(u_last, grid, fields)))).max()
    assert f_last / scale <= _EXPECTATIONS["converged_class"], (
        f"|F(sol_last)| = {f_last:.3e} — not the residual the solver converged"
    )

    def loss(uu: jax.Array, mu: jax.Array, surf: jax.Array) -> jax.Array:
        fl = dict(fields)
        fl["mu"] = mu
        fl["surface"] = surf
        return jnp.sum(fo_residual(uu, grid, fl) ** 2)

    u3 = u_of(read("sol", "003"))
    _assert_the_velocity_and_surface_gradients_against_fd(fields, loss, u3)

    # vmap over candidate u, the emulation-scoring shape. The bitwise claim is at the unblocked
    # lowering. Batching over candidate u composes an outer `vmap` with the element map; under
    # `ELEM_BLOCK` that inner map is a `scan`, and the composition schedules its chunks differently
    # from the un-batched call. So the invariant "a batched score is the un-batched one" is asserted
    # bitwise where it is a statement about the kernel, and to a measured bound at the shipping
    # lowering.
    batch = jnp.stack([jnp.asarray(u3), jnp.asarray(u_last)])
    fv = jax.vmap(lambda uu: fo_residual(uu, grid, fields, elem_block=None))(batch)
    np.testing.assert_array_equal(
        np.asarray(fv[1]), np.asarray(fo_residual(u_last, grid, fields, elem_block=None))
    )
    fv_b = jax.vmap(lambda uu: fo_residual(uu, grid, fields))(batch)
    direct_b = np.asarray(fo_residual(u_last, grid, fields))
    # Normalised by the problem scale, not by the array's own max, and the
    # difference matters here: `u_last` is the converged iterate, so its residual
    # peaks at ~1e-7 and dividing by that turns a 2.8e-14 absolute wobble into a
    # 2.4e-07 "relative" number that means nothing. `scale` is iterate-0's |F|max:
    # this file's own convention everywhere else (`entry_rel`,
    # `converged_class`), and the only denominator under which the two rows are
    # comparable.
    _assert_the_batched_residual_at_the_shipping_block(direct_b, fv_b, scale)


def _assert_the_velocity_and_surface_gradients_against_fd(
    fields: dict, loss: Callable[..., jax.Array], u3: np.ndarray
) -> None:
    """Assert ∂‖F‖²/∂u and ∂‖F‖²/∂s against central FD, and the shelf's mu gradient zero.

    Args:
        fields: The shelf bank's nodal fields.
        loss: ‖F‖² as a function of velocity, mu and surface.
        u3: The banked iterate 003's nodal velocity.
    """
    mu0 = jnp.asarray(fields["mu"])
    s0 = jnp.asarray(fields["surface"])
    g_u, g_mu, g_s = jax.grad(loss, argnums=(0, 1, 2))(jnp.asarray(u3), mu0, s0)
    assert np.isfinite(np.asarray(g_u)).all() and np.isfinite(np.asarray(g_mu)).all()
    # Fixture relevance: on the shelf the bed is -2 km, every basal QP is floating, and GLP zeroes
    # the whole friction term, so dF/dmu is identically zero here. The structural zero is asserted;
    # the live mu-gradient FD rows are on the grounded banks (`test_residual_capability_humboldt`).
    assert float(jnp.abs(g_mu).max()) == 0.0, "shelf mu gradient must be structurally zero"
    assert float(jnp.abs(g_s).max()) > 0.0, "surface gradient identically zero"
    rng = np.random.default_rng(43)
    d = rng.standard_normal(u3.shape)
    eps = 1e-6 * max(1.0, np.abs(u3).max())  # central-diff truncation at 1e-4 read 5.5e-4
    fd = (
        float(loss(jnp.asarray(u3 + eps * d), mu0, s0))
        - float(loss(jnp.asarray(u3 - eps * d), mu0, s0))
    ) / (2 * eps)
    an = float(jnp.sum(jnp.asarray(g_u) * d))
    assert abs(an / fd - 1.0) <= _EXPECTATIONS["fd_rel"], (an, fd)
    # And the surface-gradient FD row (the body-force path, live everywhere).
    ds = rng.standard_normal(s0.shape)
    eps_s = 1e-6
    fd_s = (
        float(loss(jnp.asarray(u3), mu0, s0 + eps_s * ds))
        - float(loss(jnp.asarray(u3), mu0, s0 - eps_s * ds))
    ) / (2 * eps_s)
    an_s = float(jnp.sum(jnp.asarray(g_s) * ds))
    assert abs(an_s / fd_s - 1.0) <= _EXPECTATIONS["fd_rel"], (an_s, fd_s)


def _assert_the_batched_residual_at_the_shipping_block(
    direct_b: np.ndarray, fv_b: jax.Array, scale: float
) -> None:
    """Assert the batched residual is the direct one within 1e-12 of the problem scale.

    Args:
        direct_b: The last iterate's residual at the shipping block, unbatched.
        fv_b: The batched residuals at the shipping block, the last iterate's second.
        scale: The problem scale, iterate 0's max |F|.
    """
    abs_b = float(np.abs(np.asarray(fv_b[1]) - direct_b).max())
    rel_b = abs_b / scale
    print(
        f"\n  batched-vs-direct at the shipping ELEM_BLOCK: {abs_b:.2e} absolute, "
        f"{rel_b:.2e} of the problem scale {scale:.3e}"
    )
    assert rel_b <= 1.0e-12, f"batched scoring moved by {rel_b:.3e} of the problem scale"


def _humboldt_bank(suite_bundle: Callable[[str], str]) -> tuple:
    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.mali import dofmap as dm

    root = suite_bundle("assemblytruth_humboldt3km")
    grid, fields = fo_grid_from_bank(root)
    grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gpos = {g: i for i, g in enumerate(gids)}
    idx0 = np.array([gpos[2 * g0] for g0 in grid.node_gid0])
    idx1 = np.array([gpos[2 * g0 + 1] for g0 in grid.node_gid0])
    # An unconverged iterate: at sol-018 the loss ‖F‖² is fp-degenerate
    # (F ≈ 0, secant differences fall below the double floor; measured
    # 7e-3 apparent FD error there that is pure cancellation).
    sol = np.asarray(dm.read_mm_array(os.path.join(root, "sol-001.mm")))
    u = np.stack([sol[idx0], sol[idx1]], 1)
    return root, grid, fields, u


def check_humboldt_temperature_marshaling(suite_bundle: Callable[[str], str]) -> None:
    """The reader's per-element temperature against the banked ``temperature.ascii``.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    root, grid, fields, _ = _humboldt_bank(suite_bundle)
    key_to_tri, vals = _the_banked_ascii_temperature(root)
    # Element -> (cell triple, layer) via the gid space; the stride is nCells of the MPAS grid
    # (gid = il·nCells + cell).
    import netCDF4

    with netCDF4.Dataset(os.path.join(root, "landice_grid.nc")) as g:
        stride = g.dimensions["nCells"].size
    cells_el = grid.node_gid0[grid.conn[:, :3]] % stride
    il_el = grid.node_gid0[grid.conn[:, 0]] // stride
    banked = np.array(
        [vals[il_el[i], key_to_tri[tuple(sorted(c))]] for i, c in enumerate(cells_el)]
    )
    worst = float(np.abs(banked - fields["temperature_el"]).max())
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "fo_humboldt_temperature_marshaling.npz"),
        worst=worst,
        derived=fields["temperature_el"],
        banked=banked,
    )
    print(f"\ntemperature marshaling: worst |derived - ascii| = {worst:.3e} K")
    assert worst <= 2e-12


def _the_banked_ascii_temperature(root: str) -> tuple:
    """The banked per-triangle temperature by layer, and each sorted cell triple's triangle.

    Args:
        root: The humboldt bundle's run directory.

    Returns:
        ``(key_to_tri, vals)``.
    """
    adir = os.path.join(root, "ascii")
    with open(os.path.join(adir, "albany.msh.0")) as f:
        f.readline(), f.readline()
        n_v, n_t, _ = map(int, f.readline().split())
        for _ in range(n_v):
            f.readline()
        # triangle lines: "<gid> v1 v2 v3 <material>", vertex refs 1-based
        # local indices in the vertex-line order (= the field files' order).
        tris = np.array([list(map(int, f.readline().split()))[1:4] for _ in range(n_t)]) - 1
    cid = np.loadtxt(os.path.join(adir, "mpas_cellID.ascii"), skiprows=1).astype(np.int64) - 1
    with open(os.path.join(adir, "temperature.ascii")) as f:
        n_t2, n_l = map(int, f.readline().split())
        for _ in range(n_l):
            f.readline()  # sigma midpoints
        vals = np.array([float(f.readline()) for _ in range(n_t2 * n_l)]).reshape(n_l, n_t2)
    key_to_tri = {tuple(sorted(t)): i for i, t in enumerate(cid[tris])}
    return key_to_tri, vals


def check_residual_capability_humboldt(suite_bundle: Callable[[str], str]) -> None:
    """The live gradient rows the shelf cannot host, on grounded humboldt.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    root, grid, fields, u = _humboldt_bank(suite_bundle)
    from jaxmali.solver.fo import fo_residual

    dv = fields.get("dirichlet_values")
    mu0 = jnp.asarray(fields["mu"])
    t0 = jnp.asarray(fields["temperature_el"])
    h0 = jnp.asarray(fields["thickness"])

    def loss(mu: jax.Array, t_el: jax.Array, h: jax.Array) -> jax.Array:
        fl = dict(fields)
        fl["mu"] = mu
        fl["temperature_el"] = t_el
        fl["thickness"] = h
        return jnp.sum(fo_residual(jnp.asarray(u), grid, fl, dirichlet_values=dv) ** 2)

    _assert_the_mu_and_temperature_gradients_against_fd(h0, loss, mu0, t0)


def _assert_the_mu_and_temperature_gradients_against_fd(
    h0: jax.Array, loss: Callable[..., jax.Array], mu0: jax.Array, t0: jax.Array
) -> None:
    """Assert the mu, T and H gradients finite and nonzero, and mu's and T's against central FD.

    Args:
        h0: The bank's thickness.
        loss: ‖F‖² as a function of mu, element temperature and thickness.
        mu0: The bank's mu.
        t0: The bank's per-element temperature.
    """
    g_mu, g_t, g_h = jax.grad(loss, argnums=(0, 1, 2))(mu0, t0, h0)
    for name, g in (("mu", g_mu), ("T", g_t), ("H", g_h)):
        assert np.isfinite(np.asarray(g)).all(), f"{name} gradient not finite"
        assert float(jnp.abs(g).max()) > 0.0, f"{name} gradient identically zero"
    rng = np.random.default_rng(47)
    fd_rel = 1.0e-5  # measured: mu 1.8e-14 (F affine in mu), T 1.9e-8
    for name, x0, g, eps in (("mu", mu0, g_mu, 1e-6), ("T", t0, g_t, 1e-4)):
        d = rng.standard_normal(np.asarray(x0).shape)
        args = {"mu": (mu0, t0, h0), "T": (mu0, t0, h0)}[name]

        def at(v: jax.Array) -> float:
            lst = list(args)
            lst[{"mu": 0, "T": 1}[name]] = v
            return float(loss(*lst))

        fd = (at(x0 + eps * d) - at(x0 - eps * d)) / (2 * eps)
        an = float(jnp.sum(g * d))
        assert abs(an / fd - 1.0) <= fd_rel, (name, an, fd)


_JAC_PAIRS = {
    "assemblytruth_dome2km": (("jac-000", "000"), ("jac-006", "006")),
    "assemblytruth_mismip8km": (("jac-000", "000"), ("jac-007", "011")),
    "assemblytruth_humboldt3km": (("jac-000", "000"), ("jac-012", "017")),
    # sol-010, not mismip8km's sol-011: painting the stiffness changes the
    # Newton path, so the fill<->iterate pairing is re-identified by the
    # documented scan (sol-010 8.4e-14 vs sol-011 1.8e-05 of |J|max).
    "assemblytruth_stiffness8km": (("jac-000", "000"), ("jac-007", "010")),
}


_JAC_REL = {
    "assemblytruth_dome2km": 1.0e-10,
    "assemblytruth_mismip8km": 1.0e-10,
    "assemblytruth_humboldt3km": 1.0e-9,
    "assemblytruth_stiffness8km": 1.0e-10,
}


def check_jacobian_values_vs_banked(bundle: str, suite_bundle: Callable[[str], str]) -> None:
    """Every banked entry of the first and last Newton fills against our Jacobian.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.jacobian import fo_jacobian_values
    from jaxmali.solver.mali import dofmap as dm

    root = suite_bundle(bundle)
    jpat = _the_bank_grid_and_its_jacobian_pattern(root)
    for jac_name, sol_it in _JAC_PAIRS[bundle]:
        sol = np.asarray(dm.read_mm_array(os.path.join(root, f"sol-{sol_it}.mm")))
        u = np.stack([sol[jpat.idx0], sol[jpat.idx1]], 1)
        data = fo_jacobian_values(
            cast("jax.Array", u),
            jpat.grid,
            jpat.fields,
            jpat.jac,
            dirichlet_values=jpat.dv,
            solve_diagonal=None,
        )
        ours = {}
        for r in range(jpat.jac.n_dofs):
            for k in range(jpat.jac.indptr[r], jpat.jac.indptr[r + 1]):
                ours[(r, jpat.jac.indices[k])] = data[k]
        worst = 0.0
        jmax = 0.0
        n_entries = 0
        with open(os.path.join(root, f"{jac_name}.mm")) as f:
            f.readline(), f.readline()
            for line in f:
                r, c, v = cast("Any", line.split())
                v = float(v)
                jmax = max(jmax, abs(v))
                lr = jpat.g_to_local[int(r) - 1]
                lc = jpat.g_to_local[int(c) - 1]
                if lr in jpat.diri_local:
                    continue
                worst = max(worst, abs(ours.get((lr, lc), 0.0) - v))
                n_entries += 1
        jpat.report[jac_name] = worst / jmax
        assert n_entries > 100, "vacuous comparison"
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(os.path.join(art_dir, f"fo_jacobian_gate_{bundle}.npz"), **jpat.report)
    print(f"\njacobian value gate [{bundle}]: {jpat.report}")
    for jac_name, w in jpat.report.items():
        assert w <= _JAC_REL[bundle], f"{jac_name}: {w:.3e} of |J|max"


def _the_bank_grid_and_its_jacobian_pattern(root: str) -> types.SimpleNamespace:
    """The bundle's pinned grid and Jacobian pattern, its gid maps and its constrained dofs.

    Args:
        root: The bundle's run directory.

    Returns:
        ``diri_local``, ``dv``, ``fields``, ``g_to_local``, ``grid``, ``idx0``, ``idx1``, ``jac``,
        ``report``, by name.
    """
    from jaxmali.solver.fo import fo_grid_from_bank
    from jaxmali.solver.fo.jacobian import build_fo_jacobian
    from jaxmali.solver.mali import dofmap as dm

    grid, fields = fo_grid_from_bank(root)
    grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
    jac = build_fo_jacobian(grid)
    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gpos = {g: i for i, g in enumerate(gids)}
    idx0 = np.array([gpos[2 * g0] for g0 in grid.node_gid0])
    idx1 = np.array([gpos[2 * g0 + 1] for g0 in grid.node_gid0])
    g_to_local = {}
    for n_, g0 in enumerate(grid.node_gid0):
        g_to_local[2 * g0] = 2 * n_
        g_to_local[2 * g0 + 1] = 2 * n_ + 1
    diri_local = {2 * int(nd) + c for nd in grid.dirichlet_nodes for c in grid.dirichlet_comps}
    dv = fields.get("dirichlet_values")
    report: dict[Any, Any] = {}
    return types.SimpleNamespace(
        diri_local=diri_local,
        dv=dv,
        fields=fields,
        g_to_local=g_to_local,
        grid=grid,
        idx0=idx0,
        idx1=idx1,
        jac=jac,
        report=report,
    )


def grad_of_residual_norm(grid: "FOGrid", fields: dict, key: str, seed: int = 20260819) -> float:
    """d||F(u, theta)||^2 / d(fields[key]) at a candidate u away from the root.

    Zero solves: the grid and fields come off the bank, and u is a perturbed candidate exactly as
    the residual-capability row uses (at u* the gradient is ~0 for reasons unrelated to any term,
    which would make every predicate read inert).

    Args:
        grid: The bundle's pinned grid.
        fields: The bundle's nodal fields.
        key: The field the gradient is taken in.
        seed: The candidate velocity's seed.

    Returns:
        The gradient's largest magnitude.
    """
    from jaxmali.solver.fo import fo_residual

    rng = np.random.default_rng(seed)
    n_nodes = grid.coords.shape[0]
    u_cand = jnp.asarray(rng.normal(scale=50.0, size=(n_nodes, 2)))
    dv = fields.get("dirichlet_values")

    def loss(q: jax.Array) -> jax.Array:
        f2 = dict(fields)
        f2[key] = q
        return jnp.sum(
            fo_residual(
                u_cand,
                grid,
                f2,
                dirichlet_values=(q if key == "dirichlet_values" else dv),
            )
            ** 2
        )

    g = jax.grad(loss)(jnp.asarray(fields[key]))
    return float(jnp.abs(g).max())


def basal_path_is_live(grid: "FOGrid", fields: dict) -> bool:
    """Whether the basal friction term is reachable at all on this bundle.

    Under GLP, ``beta = where(grounded, mu*N*|u|^(p-1), 0)``, so a fixture whose basal quadrature
    points are essentially all floating has an identically zero basal path: mu, N and the friction
    law are all gradient-dead there for a reason that has nothing to do with any of them.

    Measured: ``assemblytruth_dome2km`` grounds **6 of 6882** nodes, and both ``d||F||^2/dmu`` and
    ``d||F||^2/dn_eff`` read exactly zero there. This corroborates the fact the comment on
    ``_ADJOINT_REF`` records ("dome's muFriction gradient is identically zero (friction acts only on
    grounded ice under GLP)") from the gradient side rather than the value side, which is what the
    gradient-liveness sibling exists to add.

    Args:
        grid: The bundle's pinned grid.
        fields: The bundle's nodal fields.

    Returns:
        True when GLP is off or more than 1 % of the nodes are grounded.
    """
    from jaxmali.parameterizations import extent as _extent

    if not grid.use_glp:
        return True
    grounded = np.asarray(
        _extent.albany_grounded(
            jnp.asarray(fields["thickness"]),
            jnp.asarray(fields["bed"]),
            rho_ice=grid.rho_ice,
            rho_ocean=grid.rho_ocean,
        )
    )
    # a handful of grounded nodes cannot carry the term; 1% is generous
    return bool(grounded.sum() > 0.01 * grounded.size)


_ADJOINT_REF = "adjoint_reference/adjoint_reference.npz"


def check_every_shared_parameter_is_live_on_some_cross_fixture(
    suite_bundle: Callable[[str], str],
) -> None:
    """Coverage of the cross set, derived rather than named.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.head import FO_CAPABILITIES
    from jaxmali.solver.mali.capabilities import MALI_CAPABILITIES

    shared = sorted(set(FO_CAPABILITIES.differentiable) & set(MALI_CAPABILITIES.differentiable))
    assert shared, "the capability tables share no differentiable parameter"
    live: dict[str, list] = {p: [] for p in shared}
    dead: list = []
    for bundle in ASSEMBLY_BUNDLES:
        path = os.path.join(suite_bundle(bundle), _ADJOINT_REF)
        if not os.path.exists(path):
            continue
        z = np.load(path)
        for p in shared:
            key = f"dgdp_{p}"
            if key not in z.files:
                continue
            if float(np.abs(z[key]).max()) > 0.0:
                live[p].append(bundle)
            else:
                dead.append((bundle, p))
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, "fo_cross_parameter_coverage.npz"),
        shared=np.array(shared),
        dead=np.array([f"{b}:{p}" for b, p in dead]),
        **cast("dict[str, Any]", {p: np.array(v) for p, v in live.items()}),
    )
    print(f"\ncross-parameter coverage: {live}; vacuous (bundle, param): {dead}")
    assert any(live.values()), "no adjoint reference bank is staged — cross coverage unknown"
    missing = {p: v for p, v in live.items() if not v}
    assert not missing, (
        f"these shared parameters are VACUOUS on every banked fixture: {sorted(missing)}. "
        "A cross row on them would compare zeros and pass. Harvest a fixture that "
        "exercises each — harvesting is part of the item, not a prerequisite for it."
    )


EXTENSION_FOOTPRINT = {
    # bundle -> (extension targets, distinct sources, MovingTop-inconsistent), measured. humboldt is
    # the only fixture carrying the inconsistency, which is why every gate on the others passes; the
    # extension itself is live on all four, dome most of all, so an extension inert elsewhere is not
    # the explanation.
    "assemblytruth_dome2km": (120, 81, 0),
    "assemblytruth_mismip8km": (13, 9, 0),
    "assemblytruth_humboldt3km": (36, 20, 15),
    "assemblytruth_stiffness8km": (13, 9, 0),
}


def the_marine_extension_at_the_template_state(be: "FOBackend") -> types.SimpleNamespace:
    """The marine extension at the template state, and the thickness, bed and constants it reads.

    Args:
        be: The bundle's FO backend, MALI's modes pinned.

    Returns:
        ``bed``, ``ext``, ``h``, ``p``, ``rho``, ``sea``, ``src``, ``tgt``, by name.
    """
    import numpy as np

    theta = be.theta(None)
    _keep, _cell_m, sel = be.edge_semantics(theta)
    ext = sel.extension
    p, sea = be.static.params, be.static.sea_level
    rho = dict(rho_ice=p["rho_ice"], rho_ocean=p["rho_ocean"])
    h, bed = theta["thickness"], theta["bedTopography"]
    tgt, src = np.asarray(ext.target), np.asarray(ext.source)
    return types.SimpleNamespace(bed=bed, ext=ext, h=h, p=p, rho=rho, sea=sea, src=src, tgt=tgt)


def assert_the_area_modes_shift_and_keep_the_forward(
    g_area_ste: np.ndarray,
    g_hard: np.ndarray,
    r_area: np.ndarray,
    r_area_ste: np.ndarray,
    r_hard: np.ndarray,
) -> None:
    """Assert area moves the residual and area_ste's forward is bitwise hard's, its gradient not.

    Args:
        g_area_ste: ∂‖F‖²/∂H under area_ste.
        g_hard: ∂‖F‖²/∂H under hard.
        r_area: The residual under area.
        r_area_ste: The residual under area_ste.
        r_hard: The residual under hard.
    """
    area_shift = float(np.abs(r_area - r_hard).max() / max(np.abs(r_hard).max(), 1e-300))
    area_ste_fwd_bitwise = np.array_equal(r_area_ste.view(np.int64), r_hard.view(np.int64))
    area_ste_grad_shift = float(
        np.abs(g_area_ste - g_hard).max() / max(np.abs(g_hard).max(), 1e-300)
    )
    print(
        f"  area (no width): residual shift {area_shift:.4e}; area_ste forward bitwise="
        f"{area_ste_fwd_bitwise}, gradient shift {area_ste_grad_shift:.4e}"
    )
    assert area_shift > 1.0e-8, (
        f"the AREA fraction shifts the residual by only {area_shift:.3e} — the "
        "closed-form cut is not in force, so the mode does nothing"
    )
    assert area_ste_fwd_bitwise, (
        "area_ste's forward is not bitwise the hard kernel, so u* would move and the "
        "one-adjoint row that reuses the banked fd would be invalid"
    )
    assert area_ste_grad_shift > 1.0e-8, (
        f"area_ste's gradient differs from hard's by only {area_ste_grad_shift:.3e} — "
        "the stop_gradient is severing the wrong term"
    )
