"""The assembly row's check that the dissipation's capacity weight follows its argument.

The row's body in `test_fo_assembly`, over the frozen and live grids `fo_assembly_grids`
builds.
"""

from collections.abc import Callable

import jax
import numpy as np
from fo_assembly_grids import (
    the_frozen_and_live_constraint_grids,
    the_frozen_and_live_weight_grids,
)


def check_the_dissipations_capacity_weight_FOLLOWS_the_argument_not_the_grid(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """``elem_weight=`` overrides ``grid.elem_weight``, bitwise.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.assembly import fo_dissipation_elements

    root = suite_bundle(bundle)
    wgrids = the_frozen_and_live_weight_grids(root)
    kw = dict(dirichlet_values=wgrids.dv, coords=wgrids.coords)
    off_grid = np.asarray(fo_dissipation_elements(wgrids.u, wgrids.g_frozen, wgrids.fields, **kw))
    overridden = np.asarray(
        fo_dissipation_elements(
            wgrids.u, wgrids.g_frozen, wgrids.fields, elem_weight=wgrids.w_live, **kw
        )
    )
    oracle = np.asarray(fo_dissipation_elements(wgrids.u, wgrids.g_live, wgrids.fields, **kw))

    print(
        f"\n  {bundle}: {wgrids.ne} elements; weights disagree on {wgrids.n_disagree}; "
        f"zeros {int((off_grid == 0).sum())} (grid) vs {int((overridden == 0).sum())} (argument)"
    )

    # Coverage: the frozen answer must differ, or the override is untested.
    assert not np.array_equal(off_grid, overridden), (
        "the grid's weight and the argument's give the same answer — this fixture "
        "cannot see the defect (the pre-fix tree passes such a row silently)"
    )
    # The claim: the argument wins, bitwise, against a grid built with that weight.
    assert np.array_equal(overridden, oracle), (
        "`elem_weight=` did not reproduce a grid BUILT with that weight bitwise — "
        f"max |diff| {np.max(np.abs(overridden - oracle)):.3e}"
    )
    # ---- The second per-state quantity, of the same class --------------------
    # `apply_dirichlet` blends `u_eff = (1 - w)*u` with the per-node capacity weight and falls back
    # to `grid.node_constraint`. `fo_residual` passes it; a kernel that does not falls back to
    # the frozen closure grid's, which leaves nodes that become capacity-constrained after
    # construction at full velocity. With `elem_weight` alone fixed, the production case's r2
    # reads 1.679e-01 m against a 1.867e-04 band (from 2.811e-01: better, still 899x), which is
    # the reading that locates this site. The row covers the class, not the field, so a third
    # instance cannot hide.
    cgrids = the_frozen_and_live_constraint_grids(wgrids.g0, wgrids.nn, wgrids.w_live)
    nc_off = np.asarray(fo_dissipation_elements(wgrids.u, cgrids.gn_frozen, wgrids.fields, **kw))
    nc_over = np.asarray(
        fo_dissipation_elements(
            wgrids.u, cgrids.gn_frozen, wgrids.fields, node_constraint=cgrids.nc_live, **kw
        )
    )
    nc_oracle = np.asarray(fo_dissipation_elements(wgrids.u, cgrids.gn_live, wgrids.fields, **kw))
    print(f"  node_constraint: disagree on {cgrids.n_nc} of {wgrids.nn} nodes")
    assert not np.array_equal(nc_off, nc_over), (
        "the grid's node_constraint and the argument's give the same answer — this "
        "fixture cannot see the defect"
    )
    assert np.array_equal(nc_over, nc_oracle), (
        "`node_constraint=` did not reproduce a grid BUILT with that constraint bitwise"
    )

    # And the hoisted geometry does not change the answer beyond the declared class.
    from jaxmali.solver.fo.assembly import fo_qp_geometry

    geom = jax.block_until_ready(fo_qp_geometry(wgrids.g_live, wgrids.coords))
    with_geom = np.asarray(
        fo_dissipation_elements(
            wgrids.u, wgrids.g_frozen, wgrids.fields, elem_weight=wgrids.w_live, geometry=geom, **kw
        )
    )
    rel = float(np.max(np.abs(with_geom - oracle)) / max(np.max(np.abs(oracle)), 1e-300))
    print(f"  hoisted geometry vs in-kernel: {rel:.3e} relative (the fusion class)")
    assert rel < 1e-14, f"the hoisted geometry moved the dissipation by {rel:.3e}"

    # ---- The contract is the row, and the caller is named --------------------
    # The two defects above are both "a per-state override the kernel reads off a grid that is
    # frozen at construction". Callers in `src/` pass these arguments (the context's
    # `_dissipation_installed`, with the cached geometry, and the assembly's
    # `dissipation_of_theta`), and the contract is gated rather than a call site: the next caller to
    # hand this kernel a frozen grid (which is what any cheaper hoist does) starts from a contract
    # that already holds and from a row that already fires. `elem_w`'s own docstring records the
    # same failure twice over ("a weight applied in three of four places is a silent physics change
    # on the fourth"); these are its third and fourth instances.
    import inspect

    sig = set(inspect.signature(fo_dissipation_elements).parameters)
    overrides = sorted(p for p in ("elem_weight", "node_constraint", "geometry") if p in sig)
    print(f"  per-state overrides on the kernel's signature: {overrides}")
    assert overrides == ["elem_weight", "geometry", "node_constraint"], (
        "the kernel stopped declaring a per-state override this row gates. Removing "
        "one is a decision about the CONTRACT, not a cleanup: it puts the quantity "
        f"back on the grid, where it freezes at construction. Declared: {overrides}"
    )
