"""The FO dissipation's arms at the installed root, for the heating rows.

The root's operator and the eager-against-jitted floor that bands a reassociation; the dissipation
at a block that covers the mesh and at a quarter of it; the replicated dissipation, four ranks'
owned elements and their pieces reassembled; and the weighted cell average's arithmetic twin.
`test_fo_heating.py`'s rows drive them.
"""

import types

import jax
import jax.numpy as jnp
import numpy as np


def jit_reassociation_floor(blk: types.SimpleNamespace, op: types.SimpleNamespace) -> tuple:
    """The eager-against-jitted dissipation's relative difference, asserted nonzero.

    Args:
        blk: The dissipation at the two blocks.
        op: The root and its operator.

    Returns:
        ``(jit_rel, nrm)``.
    """
    from jaxmali.solver.fo import assembly as _asm

    ctrl = np.asarray(
        jax.jit(lambda uu: _asm.fo_dissipation_elements(uu, op.grid, op.ff, **op.kw))(op.u)
    )
    nrm = float(np.linalg.norm(blk.a))
    jit_rel = float(np.linalg.norm(ctrl - blk.a)) / nrm
    assert jit_rel > 0.0, (
        "the eager-vs-jit control is EXACTLY zero — it demonstrates nothing, so the "
        "band below would be a picked number wearing a derivation"
    )
    return jit_rel, nrm


def dissipation_at_a_wide_and_a_narrow_block(
    op: types.SimpleNamespace,
) -> types.SimpleNamespace:
    """The dissipation at a block that covers the mesh and at a quarter of it.

    Args:
        op: The root and its operator.

    Returns:
        ``a``, ``b``, ``n_elems``, ``nb_narrow``, ``nb_wide``, ``orig``, by name.
    """
    from jaxmali.solver.fo import assembly as _asm

    n_elems = int(np.asarray(op.grid.conn).shape[0])
    assert n_elems > 8, f"only {n_elems} elements — nothing to block"
    orig = _asm.DISSIPATION_BLOCK

    def at_block(b: int) -> np.ndarray:
        try:
            _asm.DISSIPATION_BLOCK = b
            return np.asarray(_asm.fo_dissipation_elements(op.u, op.grid, op.ff, **op.kw))
        finally:
            _asm.DISSIPATION_BLOCK = orig

    wide, narrow = max(n_elems, orig), max(n_elems // 4, 1)
    nb_wide = -(-n_elems // min(wide, n_elems))
    nb_narrow = -(-n_elems // narrow)
    assert nb_narrow > 1 and nb_narrow != nb_wide, (
        f"blocks {narrow} and {wide} give {nb_narrow} and {nb_wide} block(s) — the row is "
        "comparing a configuration with itself"
    )
    a = at_block(wide)
    b = at_block(narrow)
    assert _asm.DISSIPATION_BLOCK == orig, "block size not restored"
    assert a.shape == b.shape, f"{a.shape} vs {b.shape}"
    assert np.any(a != 0.0), "the dissipation is all zeros — the row cannot fail"
    return types.SimpleNamespace(
        a=a, b=b, n_elems=n_elems, nb_narrow=nb_narrow, nb_wide=nb_wide, orig=orig
    )


def root_and_its_operator(heat_case: tuple) -> types.SimpleNamespace:
    """The installed root's grid, fields and velocity, and the kernel's keywords.

    Args:
        heat_case: The FO solve and MALI's banked heating.

    Returns:
        ``ff``, ``grid``, ``kw``, ``u``, by name.
    """
    be, _heat, _ref, _ref_fric = heat_case
    lin = be.lin
    grid, ff = lin["grid"], lin["ffields"]
    u = jnp.asarray(lin["u"])
    kw = dict(dirichlet_values=ff.get("dirichlet_values"), coords=jnp.asarray(grid.coords))
    return types.SimpleNamespace(ff=ff, grid=grid, kw=kw, u=u)


def partitions_jit_reassociation_floor(op: types.SimpleNamespace, plain: np.ndarray) -> tuple:
    """The eager-against-jitted dissipation's relative difference, asserted nonzero.

    Args:
        op: The root and its operator.
        plain: The replicated dissipation.

    Returns:
        ``(ctrl, jit_rel, nrm)``.
    """
    from jaxmali.solver.fo import assembly as _asm

    ctrl = np.asarray(
        jax.jit(lambda uu: _asm.fo_dissipation_elements(uu, op.grid, op.ff, **op.kw))(op.u)
    )
    nrm = float(np.linalg.norm(plain))
    jit_rel = float(np.linalg.norm(ctrl - plain)) / nrm
    assert jit_rel > 0.0, (
        "the eager-vs-jit control is EXACTLY zero — it demonstrates nothing, so the "
        "band below would be a picked number wearing a derivation"
    )
    return ctrl, jit_rel, nrm


def ranks_reassembled_dissipation(
    n_elems: int, op: types.SimpleNamespace, owned: list[np.ndarray], size: int
) -> np.ndarray:
    """Each rank's dissipation on its owned elements, joined in element order.

    Args:
        n_elems: The element count.
        op: The root and its operator.
        owned: Each rank's owned elements.
        size: The rank count.

    Returns:
        ``joined``.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    parts = []
    for r in range(size):
        stub = FOSolveContext.__new__(FOSolveContext)
        stub.owned_elems = owned[r]
        parts.append(
            np.asarray(stub.dissipation_elements(op.u, op.grid, op.ff, coords=op.kw["coords"]))
        )
    joined = np.zeros(n_elems)
    for r, part in enumerate(parts):
        assert not np.any(part[np.setdiff1d(np.arange(n_elems), owned[r])] != 0.0), (
            f"rank {r} wrote outside the slots it owns"
        )
        joined[owned[r]] = part[owned[r]]
    return joined


def four_ranks_owned_elements(n_elems: int, op: types.SimpleNamespace) -> tuple:
    """Each of four ranks' owned elements, asserted to partition the mesh.

    Args:
        n_elems: The element count.
        op: The root and its operator.

    Returns:
        ``(counts, owned, size)``.
    """
    from jaxmali.solver.fo.solve import column_structure, element_ownership_for_rank

    n_if, n_cols, col_idx, _lev = column_structure(op.grid)
    size = 4
    cols_per = np.array(
        [n_cols // size + (1 if r < n_cols % size else 0) for r in range(size)], dtype=np.int64
    )
    owned = [element_ownership_for_rank(op.grid.conn, col_idx, cols_per, r)[0] for r in range(size)]
    counts = np.array([o.size for o in owned])
    assert counts.sum() == n_elems, (
        f"the owner map is not a partition of unity: {counts.sum()} of {n_elems} elements"
    )
    assert (counts > 0).all(), f"a rank owns nothing — partition not exercised: {counts.tolist()}"
    assert (counts < n_elems).all(), "one rank owns the whole mesh — nothing is partitioned"
    seen = np.zeros(n_elems, dtype=np.int64)
    for o in owned:
        seen[o] += 1
    assert int(seen.max()) == 1 and int(seen.min()) == 1, "elements owned twice or not at all"
    return counts, owned, size


def replicated_dissipation(op: types.SimpleNamespace) -> tuple:
    """The replicated dissipation over every element, asserted nonzero.

    Args:
        op: The root and its operator.

    Returns:
        ``(n_elems, plain)``.
    """
    from jaxmali.solver.fo import assembly as _asm

    n_elems = int(np.asarray(op.grid.conn).shape[0])
    plain = np.asarray(_asm.fo_dissipation_elements(op.u, op.grid, op.ff, **op.kw))
    assert np.any(plain != 0.0), "the dissipation is all zeros — the row cannot fail"
    return n_elems, plain


def arithmetic_twin(w: types.SimpleNamespace) -> np.ndarray:
    """The per-element dissipation with the arithmetic cell average in place of the weighted one.

    Args:
        w: The root and the weighted dissipation.

    Returns:
        ``arithmetic``.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import assembly as A

    n, ff = w.grid.n_glen, 10.0 ** (-10.0 * w.grid.homotopy)
    conn = jnp.asarray(w.grid.conn)
    coords = jnp.asarray(w.grid.coords)
    s_n = jnp.asarray(w.ffields["surface"])
    qw, nb, dnb = A.VOLUME_RULES[w.grid.cub_vert_deg]
    xc = coords[conn]
    flow = A.flow_factor_el(w.grid, w.ffields, xc, s_n, conn)
    stiff = jnp.asarray(w.ffields["stiffness_log"])
    u = A.apply_dirichlet(
        jnp.asarray(w.u_star, dtype=jnp.float64), w.grid, w.ffields.get("dirichlet_values")
    )
    import jax

    def one(ue: jnp.ndarray, xe: jnp.ndarray, fe: jnp.ndarray, ke: jnp.ndarray) -> jnp.ndarray:
        grad, _qm = A.qp_geometry(xe, jnp.asarray(qw), jnp.asarray(dnb))
        _ug, eps_sq, mu = A.qp_strain_and_viscosity(ue, grad, fe, ke, jnp.asarray(nb), n, ff)
        from jaxmali.core.constants import SECONDS_PER_YEAR
        from jaxmali.parameterizations import rheology

        return jnp.mean(rheology.viscous_dissipation(mu, eps_sq, seconds_per_year=SECONDS_PER_YEAR))

    arithmetic = np.asarray(jax.vmap(one)(u[conn], xc, flow, stiff[conn]))
    return arithmetic


def root_and_the_weighted_average(heat_case: tuple) -> types.SimpleNamespace:
    """The installed root and its per-element dissipation under the weighted average.

    Args:
        heat_case: The FO solve and MALI's banked heating.

    Returns:
        ``ffields``, ``grid``, ``u_star``, ``weighted``, by name.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import assembly as A

    be, _hh, _ref, _ref_fric = heat_case
    lin = be.lin
    grid, ffields, u_star = lin["grid"], lin["ffields"], lin["u"]
    weighted = np.asarray(
        A.fo_dissipation_elements(
            jnp.asarray(u_star),
            grid,
            ffields,
            dirichlet_values=ffields.get("dirichlet_values"),
            coords=jnp.asarray(grid.coords),
        )
    )
    return types.SimpleNamespace(ffields=ffields, grid=grid, u_star=u_star, weighted=weighted)
