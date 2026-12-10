"""The fixed capacity's checks: what `test_fem_construction`'s capacity rows assert.

The extension argmin's census, the capacity grids, the culled assembly and the capacity as
the caller's argument (`one_ring`, `mesh`, `state`, `restore`), each the body of one row,
with their setups.
"""

import os
import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from fem_construction_census import (
    ARGMIN_CENSUS,
    ARGMIN_HUMBOLDT_MIN_GAP_M,
    CULLED_ASSEMBLY_REL,
    the_albany_dofs_of_the_sorted_culled_nodes,
)

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.mesh.fem import DualTopology
    from jaxmali.parameterizations.extent import MarineExtension, MaskAdjacency
    from jaxmali.solver.fo.assembly import FOGrid, FOStatic


def check_the_extension_argmin_is_degenerate_everywhere_but_humboldt(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """The argmin's fixture choice.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.parameterizations import extent as E
    from jaxmali.solver.fo.assembly import fo_static

    st = fo_static(suite_bundle(bundle))
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    h, bed = np.asarray(st.h_file), np.asarray(st.bed_file)
    rho = dict(rho_ice=st.params["rho_ice"], rho_ocean=st.params["rho_ocean"])
    cm, _v, _e = E.mali_masks(
        cast("MaskAdjacency", st.adj),
        h,
        bed,
        sea_level=st.sea_level,
        dynamic_thickness=st.dynamic_thickness,
        **rho,
    )
    cm = np.asarray(cm).astype(np.int64)
    ext = E.marine_extension_map(
        cast("MaskAdjacency", st.adj), h, bed, cm, sea_level=st.sea_level, **rho
    )

    lower = np.asarray(E.lower_surface(h, bed, sea_level=st.sea_level, **rho))
    elev_p = np.append(lower + h, np.inf)
    dyn_p = np.append((cm & E.MASK_DYNAMIC_ICE) != 0, False)
    neigh = cast("MaskAdjacency", st.adj).cells_on_cell
    in_range = (
        np.arange(neigh.shape[1])[None, :] < cast("MaskAdjacency", st.adj).n_edges_on_cell[:, None]
    )
    elig = in_range & (neigh < cast("MaskAdjacency", st.adj).n_cells) & dyn_p[neigh]
    scored = np.where(elig, elev_p[neigh], np.inf)

    _bank_and_assert_the_argmin_gap_census(bundle, ext, scored)


def _bank_and_assert_the_argmin_gap_census(
    bundle: str, ext: "MarineExtension", scored: np.ndarray
) -> None:
    """Bank the targets' score gaps and assert the degeneracy census and humboldt's minimum gap.

    Args:
        bundle: The assembly bank, a key of `ARGMIN_CENSUS`.
        ext: The marine-extension map.
        scored: Each cell's neighbours' scores, ``inf`` where not eligible.
    """
    gaps, n_elig = cast("tuple[Any, Any]", ([], []))
    for t in ext.target:
        srt = np.sort(scored[t][np.isfinite(scored[t])])
        n_elig.append(int(srt.size))
        if srt.size >= 2:
            gaps.append(float(srt[1] - srt[0]))
    gaps = np.asarray(gaps, dtype=np.float64)
    n_elig = np.asarray(n_elig, dtype=np.int64)
    n_multi = int((n_elig > 1).sum())
    n_degen = int((gaps == 0.0).sum()) if gaps.size else 0

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"argmin_degeneracy_{bundle}.npz"),
        target=ext.target,
        source=ext.source,
        n_eligible=n_elig,
        gaps=gaps,
        n_targets=np.array([ext.target.size]),
        n_multi=np.array([n_multi]),
        n_degenerate=np.array([n_degen]),
    )
    med = float(np.median(gaps)) if gaps.size else float("nan")
    mn = float(gaps.min()) if gaps.size else float("nan")
    print(
        f"\nargmin degeneracy [{bundle}]: {ext.target.size} targets, {n_multi} "
        f"multi-eligible, {n_degen} DEGENERATE (gap == 0); gap median {med:.4f} m, "
        f"min {mn:.4f} m"
        + ("   <- THE ONLY VIABLE CHARACTERIZATION FIXTURE" if n_degen == 0 and n_multi else "")
    )

    exp_targets, exp_multi, exp_degen = ARGMIN_CENSUS[bundle]
    assert (ext.target.size, n_multi, n_degen) == (exp_targets, exp_multi, exp_degen), (
        f"the census moved: {(ext.target.size, n_multi, n_degen)} vs the recorded "
        f"{(exp_targets, exp_multi, exp_degen)}. ITEM 4's fixture choice rests on this "
        "table — if a bundle stopped being degenerate, or humboldt started being so, "
        "the characterization's viability changes and must be re-derived, not re-cited"
    )
    if bundle == "assemblytruth_humboldt3km":
        assert n_degen == 0 and n_multi >= 10, (
            f"humboldt is the ONLY non-degenerate staged bundle and it now shows "
            f"{n_degen} ties over {n_multi} multi-eligible targets — ITEM 4 has no "
            "viable fixture and the characterization cannot be built anywhere"
        )
        assert abs(mn - ARGMIN_HUMBOLDT_MIN_GAP_M) < 1e-3, (
            f"the minimum gap moved to {mn:.4f} m from the recorded "
            f"{ARGMIN_HUMBOLDT_MIN_GAP_M} m. That minimum IS the flip scale the "
            "coherent probe must exceed, so the instrument's epsilon depends on it"
        )
    else:
        assert n_degen == n_multi, (
            f"{bundle} has {n_multi} multi-eligible targets of which only {n_degen} "
            "are exact ties. It was FULLY degenerate, which is what disqualified it "
            "as a characterization fixture; a partially-crossable bundle is a "
            "different — and possibly usable — situation and must be re-triaged"
        )


def capacity_grid(root: str) -> tuple:
    """(culled grid+fields, padded grid+fields) at the file's own state.

    Args:
        root: The bundle's directory.

    Returns:
        ``(g0, f0, g1, f1)``: the culled grid and fields, and the one-ring padded grid and fields.
    """
    from jaxmali.mesh.fem import capacity_one_ring
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    st = fo_static(root)
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    # The culled reference arm — explicit, because the production default is the
    # padded fixed-capacity build (`fo_static` establishes the one-ring).
    g0, f0, _fg0 = cast(
        "tuple", fo_grid_at_state(st, capacity_vertices=None, capacity_lateral=None)
    )
    _c, vertex_m, _e = mali_masks(
        cast("MaskAdjacency", st.adj),
        st.h_file,
        st.bed_file,
        sea_level=st.sea_level,
        dynamic_thickness=st.dynamic_thickness,
        rho_ice=st.params["rho_ice"],
        rho_ocean=st.params["rho_ocean"],
    )
    cap = capacity_one_ring(
        cast("DualTopology", st.topo).cells_on_vertex,
        vertex_m,
        dynamic_bit=MASK_DYNAMIC_ICE,
        n_cells=int(np.asarray(cast("DualTopology", st.topo).x_cell).size),
    )
    g1, f1, _fg = cast("tuple", fo_grid_at_state(st, capacity_vertices=cap))
    return g0, f0, g1, {k: np.asarray(v) for k, v in f1.items()}


def strip_padding(grid: "FOGrid", fields: dict) -> tuple:
    """The same padded numbering with the padded elements removed — arm 1's grid.

    Isolates the construction from the compiler.

    Args:
        grid: The padded grid.
        fields: Its fields.

    Returns:
        ``(g, f, keep)``: the stripped grid and fields, and the kept elements.
    """
    import dataclasses

    w = np.asarray(grid.elem_weight)
    keep = np.flatnonzero(w > 0)
    pos = {int(e): i for i, e in enumerate(keep)}
    be = np.asarray(grid.basal_elems)
    le = np.asarray(grid.lateral_elems)
    g = dataclasses.replace(
        grid,
        conn=np.asarray(grid.conn)[keep],
        basal_elems=np.array([pos[int(e)] for e in be if w[int(e)] > 0], dtype=np.int64),
        lateral_elems=np.array([pos[int(e)] for e in le], dtype=np.int64),
        elem_weight=None,
        lateral_weight=None,
    )
    f = dict(fields)
    if "temperature_el" in f:
        f["temperature_el"] = np.asarray(f["temperature_el"])[keep]
    return g, f, keep


def check_the_fixed_capacity_reproduces_the_culled_assembly(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """The fixed capacity's gate.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    import glob as _glob

    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.mali import dofmap as dm

    root = suite_bundle(bundle)
    capg = _the_capacity_grids_with_coverage_asserted(bundle, root)

    i0, i1 = the_albany_dofs_of_the_sorted_culled_nodes(capg.gid0, capg.k0, root)

    arm1, arm2, scale = 0.0, 0.0, 0.0
    for spath in sorted(_glob.glob(os.path.join(root, "sol-*.mm"))):
        sol = np.asarray(dm.read_mm_array(spath))
        u0 = np.zeros((capg.gid0.size, 2))
        u0[capg.k0, 0], u0[capg.k0, 1] = sol[i0], sol[i1]
        u1 = np.zeros((np.asarray(capg.g1.node_gid0).size, 2))
        u1[capg.k1, 0], u1[capg.k1, 1] = sol[i0], sol[i1]
        r0 = np.asarray(
            fo_residual(
                cast("Any", u0), capg.g0, capg.f0, dirichlet_values=capg.f0.get("dirichlet_values")
            )
        )
        rb = np.asarray(
            fo_residual(
                cast("Any", u1), capg.gb, capg.fb, dirichlet_values=capg.fb.get("dirichlet_values")
            )
        )
        ra = np.asarray(
            fo_residual(
                cast("Any", u1), capg.g1, capg.f1, dirichlet_values=capg.f1.get("dirichlet_values")
            )
        )
        assert np.isfinite(ra).all(), f"[{bundle}] the padded assembly produced a non-finite value"
        scale = max(scale, float(np.abs(r0).max()))
        arm1 = max(arm1, float(np.abs(rb[capg.k1] - r0[capg.k0]).max()))
        arm2 = max(arm2, float(np.abs(ra[capg.k1] - rb[capg.k1]).max()))

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"p29_g1_{bundle}.npz"),
        arm1=arm1,
        arm2=arm2,
        scale=scale,
        n_pad_el=capg.n_pad_el,
        n_pad_nd=capg.n_pad_nd,
        n_elems=capg.w.size,
    )
    print(
        f"\nG1 [{bundle}]: pad {100 * capg.n_pad_el / capg.w.size:.1f}% of elements | "
        f"ARM1 (architecture, EXACT) {arm1:.3e} | ARM2 (XLA batch tiling) {arm2:.3e} "
        f"= {arm2 / scale:.2e} of scale"
    )

    # ---- arm 1: EXACT. Not a tolerance ------------------------------------
    assert arm1 == 0.0, (
        f"[{bundle}] the fixed-capacity CONSTRUCTION changed the answer by {arm1:.3e}. "
        "With the padded elements removed this is a pure renumbering, so anything "
        "but 0.0 is a construction bug — the gid stride, the Dirichlet set, the "
        "lateral remap or the column ordering"
    )
    # ---- arm 2: bounded, cause named --------------------------------------
    assert arm2 <= CULLED_ASSEMBLY_REL * scale, (
        f"[{bundle}] padding moved the answer by {arm2 / scale:.3e} of scale, above "
        f"the {CULLED_ASSEMBLY_REL:.0e} machine-precision band. The known cause is XLA's "
        "batch-size-dependent vectorisation of the element kernel (~1 ulp); "
        "anything larger is padded elements contributing REAL physics"
    )


def _the_capacity_grids_with_coverage_asserted(bundle: str, root: str) -> types.SimpleNamespace:
    """The culled, padded and stripped grids, the padding's coverage asserted, and node maps.

    Args:
        bundle: The assembly bank.
        root: The bundle's directory.

    Returns:
        ``f0``, ``f1``, ``fb``, ``g0``, ``g1``, ``gb``, ``gid0``, ``k0``, ``k1``, ``n_pad_el``,
        ``n_pad_nd``, ``w``, by name.
    """
    g0, f0, g1, f1 = capacity_grid(root)
    gb, fb, keep = strip_padding(g1, f1)

    # ---- coverage 0: an unpadded grid carries **None**, not ones -----------
    # "Padded with every weight 1" and "not padded" are the same arithmetic and
    # a different graph. A weight multiply and a guarded denominator are
    # value-exact, so the residual and the Jacobian blocks are bitwise either way,
    # but the extra nodes change the reverse-mode graph: the banked `temperature`
    # adjoint moves by 1.096e-11. The unpadded path must be graph-identical, and
    # `None` is how the assembly knows to emit nothing.
    assert g0.elem_weight is None and g0.node_real is None and g0.lateral_weight is None, (
        f"[{bundle}] the CULLED grid carries capacity weights — the default path "
        "is no longer graph-identical, and the cost of that is an adjoint that "
        "drifts against its bank while every forward gate stays bitwise"
    )
    w = np.asarray(g1.elem_weight)
    real = np.asarray(g1.node_real)
    # ---- coverage 1: the capacity set really pads --------------------------
    n_pad_el = int((w == 0).sum())
    n_pad_nd = int((~real).sum())
    assert n_pad_el > 0 and n_pad_nd > 0, (
        f"[{bundle}] the one-ring capacity added {n_pad_el} elements and "
        f"{n_pad_nd} nodes — with no padding this row measures nothing"
    )
    # ---- coverage 2: padded nodes are homogeneously CONSTRAINED ------------
    # Padded nodes carry `node_constraint == 1` rather than joining `dirichlet_nodes`, whose set
    # would then move with the active set and regenerate `ctx_key`. The row is `w*u + (1-w)*F(u)`
    # with `u_eff = (1-w)*u`: the hard overwrite exactly at w = 1. Asserting the weight is strictly
    # stronger than asserting membership: it pins the value, not just the fact of being listed.
    ncw = np.asarray(g1.node_constraint)
    assert (ncw[~real] == 1.0).all(), (
        f"[{bundle}] a padded node's constraint weight is not 1.0 (min "
        f"{ncw[~real].min()}) — non-dynamic ice must carry zero velocity, exactly, "
        "at the hard limit"
    )
    assert (ncw[real] == 0.0).all(), (
        f"[{bundle}] a REAL node carries constraint weight {ncw[real].max()} — the "
        "capacity constraint is leaking into the dynamic domain"
    )
    # A padded node may also be a file Dirichlet node — the file's mask covers
    # capacity columns, and some of those are padded. What matters is that nothing
    # is added to the set because it is padded, i.e. that the set does not move
    # with the active set. That is a multi-state claim and it is gated where it can
    # be measured: `test_p29_stage2_...` asserts `dirichlet_nodes` is one distinct
    # value across a trajectory that moves the active set. Asserting disjointness
    # here would be a stronger claim than the construction makes, and a false one.
    # ---- coverage 3: padded nodes carry gid -1, so a consumer fails loudly --
    assert (np.asarray(g1.node_gid0)[~real] == -1).all()
    assert (np.asarray(g1.node_gid0)[real] >= 0).all()

    gid0 = np.asarray(g0.node_gid0)
    k0 = np.argsort(gid0, kind="stable")
    k1 = np.flatnonzero(real)[np.argsort(np.asarray(g1.node_gid0)[real], kind="stable")]
    assert np.array_equal(gid0[k0], np.asarray(g1.node_gid0)[k1]), (
        f"[{bundle}] the capacity build's REAL node set is not the culled one"
    )
    return types.SimpleNamespace(
        f0=f0,
        f1=f1,
        fb=fb,
        g0=g0,
        g1=g1,
        gb=gb,
        gid0=gid0,
        k0=k0,
        k1=k1,
        n_pad_el=n_pad_el,
        n_pad_nd=n_pad_nd,
        w=w,
    )


def check_the_CAPACITY_is_the_CALLERs_ARGUMENT_one_ring_is_BITWISE_and_mesh_holds_every_vertex(
    bundle: str, monkeypatch: pytest.MonkeyPatch, suite_bundle: Callable[[str], str], tmp_path: Path
) -> None:
    """`fo_capacity`'s `gated_by` row.

    Args:
        bundle: The ``bundle`` parameter.
        monkeypatch: The ``monkeypatch`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
        tmp_path: The ``tmp_path`` parameter.
    """
    import glob as _glob

    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.mali import dofmap as dm

    stat = _the_one_ring_default_and_the_mesh_capacity(bundle, suite_bundle)
    mesh_arms = _the_mesh_arms_asserted_and_the_state_grid_culled(bundle, stat)
    # ---- 2c. `restore`: refused without the restore; with it, the reachable rule ---- the bundles
    # run without the calving-front restore, so `restore` must refuse on each; a copy with the
    # restore on must carry the valid vertices with a cell in the initial extent or on bed at or
    # above sea level (spelled here independently, a loop over vertices), contain the one-ring, and
    # keep the culled-assembly row's arms (stripped padding = the culled residual, bitwise)
    rcap = _the_restore_capacity_on_a_restore_on_copy(bundle, stat.root, stat.st_mesh, tmp_path)
    # the superset that matters is the FE vertex set (a vertex is dynamic iff any of its cells is,
    # `extent.mali_masks`), not the one-ring: the ring adds the vertices around the dynamic
    # triangles' ice-free cells, which on open ocean the restore keeps ice-free for good
    fe_dyn, fr, gr = _the_fe_dynamic_vertices_and_the_restore_grid(
        stat.cap_mesh, rcap.cap_rest, stat.st_default, rcap.st_rest, stat.vertex_m
    )
    if gr.elem_weight is None:
        # the restore set is the dynamic set here (no reachable ice-free cell beside the ice: a
        # bed wholly below sea level, or land all iced), so the build is unpadded and must be the
        # culled build array for array, its residual the culled one bitwise
        arm1_r, arm2_r, n_pad_r = _the_unpadded_restore_arms_started(bundle, fe_dyn, gr, rcap, stat)
        for spath in sorted(_glob.glob(os.path.join(stat.root, "sol-*.mm"))):
            sol = np.asarray(dm.read_mm_array(spath))
            u0 = np.zeros((mesh_arms.mcap.gid0.size, 2))
            u0[mesh_arms.mcap.k0, 0], u0[mesh_arms.mcap.k0, 1] = (
                sol[mesh_arms.mcap.i0],
                sol[mesh_arms.i1],
            )
            r0 = np.asarray(
                fo_residual(
                    cast("Any", u0),
                    stat.g0,
                    stat.f0,
                    dirichlet_values=stat.f0.get("dirichlet_values"),
                )
            )
            rr = np.asarray(
                fo_residual(cast("Any", u0), gr, fr, dirichlet_values=fr.get("dirichlet_values"))
            )
            arm1_r = max(arm1_r, float(np.abs(rr - r0).max()))
    else:
        arm1_r, arm2_r, n_pad_r = _the_padded_restore_arms(bundle, fr, gr, stat, mesh_arms)
    print(
        f"capacity [{bundle}]: restore {rcap.cap_rest.size} of {stat.n_vertices} vertices "
        f"(dynamic {fe_dyn.size}, one-ring {stat.ring.size}), pads {n_pad_r} elements | "
        f"ARM1 {arm1_r:.3e} | ARM2 {arm2_r:.3e}"
    )
    assert arm1_r == 0.0, f"[{bundle}] the `restore` CONSTRUCTION changed the answer"
    assert arm2_r <= CULLED_ASSEMBLY_REL * mesh_arms.scale, (
        f"[{bundle}] `restore` padding moved the answer"
    )
    # ---- 3. the resolver's order, exercised ----------------------------------
    _assert_the_capacity_resolvers_order(monkeypatch, stat.root, tmp_path)


def _the_mesh_arms_asserted_and_the_state_grid_culled(
    bundle: str, stat: types.SimpleNamespace
) -> types.SimpleNamespace:
    """The culled-assembly arms under the `mesh` capacity, and the `state` grid the culled one.

    Args:
        bundle: The assembly bank.
        stat: The default and `mesh` capacities and the culled grid
            (`_the_one_ring_default_and_the_mesh_capacity`).

    Returns:
        ``i1``, ``mcap``, ``scale``, by name.
    """
    import glob as _glob

    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.mali import dofmap as dm

    mcap = _the_mesh_capacity_grid_and_its_node_maps(bundle, stat.g0, stat.root, stat.st_mesh)
    i1 = np.array([mcap.gpos[2 * int(g) + 1] for g in mcap.gid0[mcap.k0]])
    arm1, arm2, scale = 0.0, 0.0, 0.0
    for spath in sorted(_glob.glob(os.path.join(stat.root, "sol-*.mm"))):
        sol, u0 = _the_arms_solution_on_the_culled_nodes(mcap.gid0, mcap.i0, i1, mcap.k0, spath)
        u1 = np.zeros((np.asarray(mcap.g1.node_gid0).size, 2))
        u1[mcap.k1, 0], u1[mcap.k1, 1] = sol[mcap.i0], sol[i1]
        r0 = np.asarray(
            fo_residual(u0, stat.g0, stat.f0, dirichlet_values=stat.f0.get("dirichlet_values"))
        )
        rb = np.asarray(
            fo_residual(
                cast("Any", u1), mcap.gb, mcap.fb, dirichlet_values=mcap.fb.get("dirichlet_values")
            )
        )
        ra = np.asarray(
            fo_residual(
                cast("Any", u1), mcap.g1, mcap.f1, dirichlet_values=mcap.f1.get("dirichlet_values")
            )
        )
        assert np.isfinite(ra).all(), f"[{bundle}] the `mesh` assembly produced a non-finite value"
        scale = max(scale, float(np.abs(r0).max()))
        arm1 = max(arm1, float(np.abs(rb[mcap.k1] - r0[mcap.k0]).max()))
        arm2 = max(arm2, float(np.abs(ra[mcap.k1] - rb[mcap.k1]).max()))
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"p29_capacity_mesh_{bundle}.npz"),
        arm1=arm1,
        arm2=arm2,
        scale=scale,
        n_pad_el=mcap.n_pad_el,
        n_elems=mcap.w.size,
        n_ring=stat.ring.size,
        n_mesh=stat.cap_mesh.size,
    )
    print(
        f"\ncapacity [{bundle}]: one-ring {stat.ring.size} of {stat.n_vertices} vertices, mesh "
        f"pads "
        f"{100 * mcap.n_pad_el / mcap.w.size:.1f}% of elements | ARM1 {arm1:.3e} | ARM2 {arm2:.3e} "
        f"= {arm2 / scale:.2e} of scale"
    )
    assert arm1 == 0.0, f"[{bundle}] the `mesh` CONSTRUCTION changed the answer by {arm1:.3e}"
    assert arm2 <= CULLED_ASSEMBLY_REL * scale, (
        f"[{bundle}] `mesh` padding moved the answer by {arm2 / scale:.3e}"
    )
    # ---- 2b. `state` carries no capacity: its grid at a state is the culled build ---------
    # the static's None reaches `fo_grid_at_state` as the explicit culled request, so the grid an
    # unspecified call builds is g0 above, array for array, and its residual at the banked solutions
    # is r0 bitwise
    fs, gs = _the_state_capacity_grid_asserted_culled(bundle, stat.g0, mcap.g1, stat.root)
    for spath in sorted(_glob.glob(os.path.join(stat.root, "sol-*.mm"))):
        sol = np.asarray(dm.read_mm_array(spath))
        u0 = np.zeros((mcap.gid0.size, 2))
        u0[mcap.k0, 0], u0[mcap.k0, 1] = sol[mcap.i0], sol[i1]
        r0 = np.asarray(
            fo_residual(
                cast("Any", u0), stat.g0, stat.f0, dirichlet_values=stat.f0.get("dirichlet_values")
            )
        )
        rs = np.asarray(
            fo_residual(cast("Any", u0), gs, fs, dirichlet_values=fs.get("dirichlet_values"))
        )
        assert np.array_equal(rs, r0), f"[{bundle}] `state`'s residual is not the culled one"
    return types.SimpleNamespace(i1=i1, mcap=mcap, scale=scale)


def _the_unpadded_restore_arms_started(
    bundle: str,
    fe_dyn: np.ndarray,
    gr: "FOGrid",
    rcap: types.SimpleNamespace,
    stat: types.SimpleNamespace,
) -> tuple:
    """The unpadded `restore` build's valid vertices asserted the dynamic set, and its arms started.

    Args:
        bundle: The assembly bank.
        fe_dyn: The FE dynamic vertices.
        gr: The `restore` grid.
        rcap: The `restore` capacity on a restore-on copy
            (`_the_restore_capacity_on_a_restore_on_copy`).
        stat: The default and `mesh` capacities and the culled grid
            (`_the_one_ring_default_and_the_mesh_capacity`).

    Returns:
        ``(arm1_r, arm2_r, n_pad_r)``.
    """
    valid_v = ((rcap.cov_v >= 0) & (rcap.cov_v < rcap.reach.size)).all(axis=1)
    assert np.array_equal(rcap.cap_rest[valid_v[rcap.cap_rest]], fe_dyn), (
        f"[{bundle}] unpadded but its valid vertices are not the dynamic set"
    )
    arm1_r, arm2_r, n_pad_r = _assert_the_unpadded_restore_build_is_culled(bundle, stat.g0, gr)
    return arm1_r, arm2_r, n_pad_r


def _the_padded_restore_arms(
    bundle: str,
    fr: dict,
    gr: "FOGrid",
    stat: types.SimpleNamespace,
    mesh_arms: types.SimpleNamespace,
) -> tuple:
    """The culled-assembly arms on the padded `restore` build, stripped, against the culled one.

    Arm 1 is the stripped padded residual against the culled one on the real nodes, which must be 0
    bitwise; arm 2 is the padded residual against the stripped one, within `CULLED_ASSEMBLY_REL` of
    scale.

    Args:
        bundle: The assembly bank.
        fr: The `restore` grid's fields.
        gr: The `restore` grid.
        stat: The default and `mesh` capacities and the culled grid
            (`_the_one_ring_default_and_the_mesh_capacity`).
        mesh_arms: The `mesh` capacity's grid and node maps, the second component's rows and the
            culled-assembly row's scale (`_the_mesh_arms_asserted_and_the_state_grid_culled`).

    Returns:
        ``(arm1_r, arm2_r, n_pad_r)``: the two arms' largest differences over the banked solutions,
        and the padded elements.
    """
    import glob as _glob

    from jaxmali.solver.fo import fo_residual

    frb, grb, kr, n_pad_r = _the_stripped_restore_grid_and_its_real_nodes(
        bundle, fr, mesh_arms.mcap.gid0, gr, mesh_arms.mcap.k0
    )
    assert 0 < n_pad_r <= mesh_arms.mcap.n_pad_el
    arm1_r = arm2_r = 0.0
    for spath in sorted(_glob.glob(os.path.join(stat.root, "sol-*.mm"))):
        sol, u0 = _the_arms_solution_on_the_culled_nodes(
            mesh_arms.mcap.gid0, mesh_arms.mcap.i0, mesh_arms.i1, mesh_arms.mcap.k0, spath
        )
        ur = np.zeros((np.asarray(gr.node_gid0).size, 2))
        ur[kr, 0], ur[kr, 1] = sol[mesh_arms.mcap.i0], sol[mesh_arms.i1]
        r0 = np.asarray(
            fo_residual(u0, stat.g0, stat.f0, dirichlet_values=stat.f0.get("dirichlet_values"))
        )
        rb = np.asarray(
            fo_residual(cast("Any", ur), grb, frb, dirichlet_values=frb.get("dirichlet_values"))
        )
        ra = np.asarray(
            fo_residual(cast("Any", ur), gr, fr, dirichlet_values=fr.get("dirichlet_values"))
        )
        arm1_r = max(arm1_r, float(np.abs(rb[kr] - r0[mesh_arms.mcap.k0]).max()))
        arm2_r = max(arm2_r, float(np.abs(ra[kr] - rb[kr]).max()))
    return arm1_r, arm2_r, n_pad_r


def _the_one_ring_default_and_the_mesh_capacity(
    bundle: str, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The default capacity asserted the one-ring and `mesh` every vertex, and the culled grid.

    Args:
        bundle: The assembly bank.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``cap_mesh``, ``f0``, ``g0``, ``n_vertices``, ``ring``, ``root``, ``st_default``,
        ``st_mesh``, ``vertex_m``, by name.
    """
    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.mesh.fem import capacity_one_ring
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static
    from jaxmali.solver.fo.solve import ARGUMENT_SPELLINGS

    root = suite_bundle(bundle)
    spec = FO_SPELLINGS["fo_capacity"]
    assert spec["values"] == ("one_ring", "mesh", "state", "restore")
    assert spec["default"] == "one_ring"
    assert "fo_capacity" in ARGUMENT_SPELLINGS
    # ---- 1. the default is the one-ring, bitwise ----------------------------
    st_default = _pin_mali_modes(fo_static(root))
    st_ring = _pin_mali_modes(fo_static(root, capacity="one_ring"))
    _c, vertex_m, _e = mali_masks(
        cast("MaskAdjacency", st_default.adj),
        st_default.h_file,
        st_default.bed_file,
        sea_level=st_default.sea_level,
        dynamic_thickness=st_default.dynamic_thickness,
        rho_ice=st_default.params["rho_ice"],
        rho_ocean=st_default.params["rho_ocean"],
    )
    ring = capacity_one_ring(
        cast("DualTopology", st_default.topo).cells_on_vertex,
        vertex_m,
        dynamic_bit=MASK_DYNAMIC_ICE,
        n_cells=int(np.asarray(cast("DualTopology", st_default.topo).x_cell).size),
    )
    cap_default = np.asarray(st_default.capacity_vertices)
    assert np.array_equal(cap_default, np.asarray(st_ring.capacity_vertices))
    assert np.array_equal(cap_default, ring), f"[{bundle}] the default capacity is not the one-ring"
    # ---- 2. `mesh` holds every vertex and the culled-assembly arms hold under it
    st_mesh = _pin_mali_modes(fo_static(root, capacity="mesh"))
    n_vertices = int(np.asarray(cast("DualTopology", st_mesh.topo).cells_on_vertex).shape[0])
    cap_mesh = np.asarray(st_mesh.capacity_vertices)
    assert np.array_equal(cap_mesh, np.arange(n_vertices)), f"[{bundle}] `mesh` is not every vertex"
    assert np.isin(ring, cap_mesh).all() and cap_mesh.size > ring.size, (
        f"[{bundle}] `mesh` ({cap_mesh.size}) is not a strict superset of the one-ring "
        f"({ring.size})"
    )
    g0, f0, _fg0 = cast(
        "tuple", fo_grid_at_state(st_mesh, capacity_vertices=None, capacity_lateral=None)
    )
    return types.SimpleNamespace(
        cap_mesh=cap_mesh,
        f0=f0,
        g0=g0,
        n_vertices=n_vertices,
        ring=ring,
        root=root,
        st_default=st_default,
        st_mesh=st_mesh,
        vertex_m=vertex_m,
    )


def _the_mesh_capacity_grid_and_its_node_maps(
    bundle: str, g0: "FOGrid", root: str, st_mesh: "FOStatic"
) -> types.SimpleNamespace:
    """The `mesh` capacity's padded and stripped grids, its real nodes in culled order, a dof map.

    Args:
        bundle: The assembly bank.
        g0: The culled grid.
        root: The bundle's directory.
        st_mesh: The static with the `mesh` capacity.

    Returns:
        ``f1``, ``fb``, ``g1``, ``gb``, ``gid0``, ``gpos``, ``i0``, ``k0``, ``k1``, ``n_pad_el``,
        ``w``, by name.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state
    from jaxmali.solver.mali import dofmap as dm

    g1, f1, _fg1 = cast(
        "tuple", fo_grid_at_state(st_mesh)
    )  # unspecified = the static's capacity: `mesh`
    f1 = {k: np.asarray(v) for k, v in f1.items()}
    gb, fb, _keep = strip_padding(g1, f1)
    w = np.asarray(g1.elem_weight)
    real = np.asarray(g1.node_real)
    n_pad_el = int((w == 0).sum())
    assert n_pad_el > 0, f"[{bundle}] `mesh` padded nothing — the row measures nothing here"
    assert (np.asarray(g1.node_gid0)[~real] == -1).all() and (
        np.asarray(g1.node_gid0)[real] >= 0
    ).all()
    gid0 = np.asarray(g0.node_gid0)
    k0 = np.argsort(gid0, kind="stable")
    k1 = np.flatnonzero(real)[np.argsort(np.asarray(g1.node_gid0)[real], kind="stable")]
    assert np.array_equal(gid0[k0], np.asarray(g1.node_gid0)[k1]), (
        f"[{bundle}] the `mesh` build's REAL node set is not the culled one"
    )
    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gpos = {int(g): i for i, g in enumerate(gids)}
    i0 = np.array([gpos[2 * int(g)] for g in gid0[k0]])
    return types.SimpleNamespace(
        f1=f1,
        fb=fb,
        g1=g1,
        gb=gb,
        gid0=gid0,
        gpos=gpos,
        i0=i0,
        k0=k0,
        k1=k1,
        n_pad_el=n_pad_el,
        w=w,
    )


def _the_arms_solution_on_the_culled_nodes(
    gid0: np.ndarray, i0: np.ndarray, i1: np.ndarray, k0: np.ndarray, spath: str
) -> tuple:
    """A banked solution and its velocity on the culled grid's nodes, for an arm.

    Args:
        gid0: The culled grid's node gids.
        i0: The x dofs' positions in Albany's solution, in sorted-gid order.
        i1: The y dofs' positions in Albany's solution, in sorted-gid order.
        k0: The culled nodes in sorted-gid order.
        spath: A banked solution's file.

    Returns:
        ``(sol, u0)``.
    """
    from jaxmali.solver.mali import dofmap as dm

    sol = np.asarray(dm.read_mm_array(spath))
    u0 = np.zeros((gid0.size, 2))
    u0[k0, 0], u0[k0, 1] = sol[i0], sol[i1]
    return sol, u0


def _the_state_capacity_grid_asserted_culled(
    bundle: str, g0: "FOGrid", g1: "FOGrid", root: str
) -> tuple:
    """The `state` capacity's grid and fields, asserted the culled build array for array.

    Args:
        bundle: The assembly bank.
        g0: The culled grid.
        g1: The `mesh` capacity's padded grid.
        root: The bundle's directory.

    Returns:
        ``(fs, gs)``.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    st_state = _pin_mali_modes(fo_static(root, capacity="state"))
    assert st_state.capacity_vertices is None and st_state.capacity_lateral is None
    gs, fs, _fgs = cast("tuple", fo_grid_at_state(st_state))  # unspecified = the static's: none
    for name in (
        "coords",
        "conn",
        "basal_elems",
        "lateral_elems",
        "lateral_sides",
        "dirichlet_nodes",
        "node_gid0",
        "elem_weight",
        "node_real",
    ):
        a, b = getattr(gs, name, None), getattr(g0, name, None)
        assert (a is None) == (b is None), name
        if a is not None:
            assert np.array_equal(np.asarray(a), np.asarray(b)), f"[{bundle}] `state` {name}"
    assert int(np.asarray(gs.node_gid0).size) < int(np.asarray(g1.node_gid0).size)
    fs = {k: np.asarray(v) for k, v in fs.items()}
    return fs, gs


def _the_restore_capacity_on_a_restore_on_copy(
    bundle: str, root: str, st_mesh: "FOStatic", tmp_path: Path
) -> types.SimpleNamespace:
    """The `restore` capacity: refused on the bundle, the reachable rule on a copy with it on.

    Args:
        bundle: The assembly bank.
        root: The bundle's directory.
        st_mesh: The static with the `mesh` capacity.
        tmp_path: A temporary directory.

    Returns:
        ``cap_rest``, ``cov_v``, ``reach``, ``st_rest``, by name.
    """
    import re as _re

    from jaxmali.parameterizations.extent import initial_ice_extent_from_grid
    from jaxmali.solver.fo.assembly import fo_static

    nml = open(os.path.join(root, "namelist.landice")).read()
    assert _re.search(r"config_restore_calving_front\s*=\s*\.false\.", nml), bundle
    with pytest.raises(ValueError, match="config_restore_calving_front"):
        fo_static(root, capacity="restore")
    rroot = tmp_path / "restore_on"
    rroot.mkdir()
    for name in os.listdir(root):
        if name != "namelist.landice":
            os.symlink(os.path.join(root, name), rroot / name)
    nml_on = _re.sub(r"(config_restore_calving_front\s*=\s*)\.false\.", r"\1.true.", nml, count=1)
    assert nml_on != nml  # the injection landed
    (rroot / "namelist.landice").write_text(nml_on)
    st_rest = _pin_mali_modes(fo_static(str(rroot), capacity="restore"))
    cap_rest = np.asarray(st_rest.capacity_vertices)
    ext = initial_ice_extent_from_grid(os.path.join(root, "landice_grid.nc"))
    init_ice = np.asarray(st_mesh.h_file) > 0.0 if ext is None else np.asarray(ext, dtype=bool)
    reach = init_ice | (np.asarray(st_mesh.bed_file) >= st_mesh.sea_level)
    cov_v = np.asarray(cast("DualTopology", st_mesh.topo).cells_on_vertex)
    want = np.array(
        [
            v
            for v in range(cov_v.shape[0])
            if any(0 <= int(c) < reach.size and reach[int(c)] for c in cov_v[v])
        ],
        dtype=np.int64,
    )
    assert np.array_equal(cap_rest, want), f"[{bundle}] `restore` is not the reachable rule"
    return types.SimpleNamespace(cap_rest=cap_rest, cov_v=cov_v, reach=reach, st_rest=st_rest)


def _the_fe_dynamic_vertices_and_the_restore_grid(
    cap_mesh: np.ndarray,
    cap_rest: np.ndarray,
    st_default: "FOStatic",
    st_rest: "FOStatic",
    vertex_m: np.ndarray,
) -> tuple:
    """The FE dynamic vertices, asserted inside the `restore` set, and the `restore` grid.

    Args:
        cap_mesh: The `mesh` capacity's vertices.
        cap_rest: The `restore` capacity's vertices.
        st_default: The default static.
        st_rest: The `restore` static.
        vertex_m: The default static's vertex mask.

    Returns:
        ``(fe_dyn, fr, gr)``.
    """
    from jaxmali.mesh.fem import fem_triangle_vertices
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE
    from jaxmali.solver.fo.assembly import fo_grid_at_state

    fe_dyn = fem_triangle_vertices(
        cast("DualTopology", st_default.topo).cells_on_vertex,
        vertex_m,
        dynamic_bit=MASK_DYNAMIC_ICE,
        n_cells=int(np.asarray(cast("DualTopology", st_default.topo).x_cell).size),
    )
    assert np.isin(fe_dyn, cap_rest).all() and cap_rest.size <= cap_mesh.size
    gr, fr, _fgr = cast("tuple", fo_grid_at_state(st_rest))
    fr = {k: np.asarray(v) for k, v in fr.items()}
    return fe_dyn, fr, gr


def _assert_the_unpadded_restore_build_is_culled(bundle: str, g0: "FOGrid", gr: "FOGrid") -> tuple:
    """Assert the unpadded `restore` grid is the culled one, and start its arms and padding at 0.

    Args:
        bundle: The assembly bank.
        g0: The culled grid.
        gr: The `restore` grid.

    Returns:
        ``(arm1_r, arm2_r, n_pad_r)``.
    """
    for name in ("coords", "conn", "basal_elems", "lateral_elems", "node_gid0"):
        assert np.array_equal(np.asarray(getattr(gr, name)), np.asarray(getattr(g0, name))), (
            f"[{bundle}] `restore` {name}"
        )
    n_pad_r, arm1_r, arm2_r = 0, 0.0, 0.0
    return arm1_r, arm2_r, n_pad_r


def _the_stripped_restore_grid_and_its_real_nodes(
    bundle: str, fr: dict, gid0: np.ndarray, gr: "FOGrid", k0: np.ndarray
) -> tuple:
    """The stripped `restore` grid and fields, its real nodes in culled order and its padding.

    Args:
        bundle: The assembly bank.
        fr: The `restore` grid's fields.
        gid0: The culled grid's node gids.
        gr: The `restore` grid.
        k0: The culled nodes in sorted-gid order.

    Returns:
        ``(frb, grb, kr, n_pad_r)``.
    """
    grb, frb, _keep_r = strip_padding(gr, fr)
    real_r = np.asarray(gr.node_real)
    kr = np.flatnonzero(real_r)[np.argsort(np.asarray(gr.node_gid0)[real_r], kind="stable")]
    assert np.array_equal(gid0[k0], np.asarray(gr.node_gid0)[kr]), (
        f"[{bundle}] the `restore` build's REAL node set is not the culled one"
    )
    n_pad_r = int((np.asarray(gr.elem_weight) == 0).sum())
    return frb, grb, kr, n_pad_r


def _assert_the_capacity_resolvers_order(
    monkeypatch: pytest.MonkeyPatch, root: str, tmp_path: Path
) -> None:
    """Exercise the capacity resolver's order: table default, case file, override, caller.

    Args:
        monkeypatch: Sets and clears ``JAXMALI_FO_CAPACITY``.
        root: The bundle's directory.
        tmp_path: A temporary directory.
    """
    from jaxmali.solver.factory import capacity_for_case
    from jaxmali.solver.fo.assembly import fo_static
    from jaxmali.solver.fo.solve import set_active_spellings

    case = tmp_path / "case"
    case.mkdir()
    (case / "namelist.jaxmali").write_text("fo_capacity = mesh\n")
    monkeypatch.delenv("JAXMALI_FO_CAPACITY", raising=False)
    assert capacity_for_case(str(tmp_path)) == "one_ring"  # no file: the table default
    assert capacity_for_case(str(case)) == "mesh"  # the case's file
    assert capacity_for_case(str(case), "one_ring") == "one_ring"  # the caller over the file
    monkeypatch.setenv("JAXMALI_FO_CAPACITY", "one_ring")
    assert capacity_for_case(str(case)) == "one_ring"  # the declared override over the file
    with pytest.raises(ValueError, match="disagrees"):
        capacity_for_case(str(case), "mesh")
    monkeypatch.setenv("JAXMALI_FO_CAPACITY", "nonsense")
    with pytest.raises(ValueError, match="not one of"):
        capacity_for_case(str(case))
    monkeypatch.delenv("JAXMALI_FO_CAPACITY", raising=False)
    with pytest.raises(ValueError, match="not one of"):
        fo_static(root, capacity="nonsense")
    with pytest.raises(ValueError, match="ARGUMENT"):
        set_active_spellings({"fo_capacity": "mesh"})


S2_BUNDLE = "mismipplus_8000m_transient10y_gl"


FRONT_PLACEMENT = {
    "assemblytruth_humboldt3km": dict(min_faces=100, med=0.0815, worst=0.7186),
    "mismipplus_8000m_transient10y_gl": dict(min_faces=8, med=0.0866, worst=0.0866),
}


SIDE_PAIR_XY = {1: (0, 1), 2: (1, 2), 3: (0, 2)}
