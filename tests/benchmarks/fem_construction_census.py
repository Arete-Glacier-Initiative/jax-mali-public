"""The FEM construction's identity and its allocation censuses, which its rows check and count.

The constructed mesh against the ice-sheet exodus file and Albany's DOF map, the mask flip between
two shelf states, and the element censuses of the active-set rules at one state and over a
trajectory's union, each the body of one of `test_fem_construction`'s rows.
"""

import glob
import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import netCDF4
import numpy as np
import pytest

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.mesh.fem import DualTopology
    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.solver.fo.assembly import FOGrid

FEM_BUNDLES = (
    "assemblytruth_dome2km",
    "assemblytruth_shelf_carved",
    "assemblytruth_mismip8km",
    "assemblytruth_humboldt3km",
)


_Z_TOL_KM = 1.0e-11  # derived: m-vs-km division ulps through the extension


_ENTRY_REL = 1.0e-10  # the standing entry gate


def _exo_arrays(root: str) -> dict:
    with netCDF4.Dataset(os.path.join(root, "IceSheet.exo")) as exo:
        out = dict(
            coords=np.stack(
                [
                    np.asarray(exo["coordx"][:]),
                    np.asarray(exo["coordy"][:]),
                    np.asarray(exo["coordz"][:]),
                ],
                1,
            ),
            conn=np.asarray(exo["connect1"][:]).astype(np.int64) - 1,
            gid=np.asarray(exo["node_num_map"][:]).astype(np.int64) - 1,
        )
        ss = [b"".join(v.data).decode(errors="ignore").strip("\x00") for v in exo["ss_names"][:]]
        ns = [b"".join(v.data).decode(errors="ignore").strip("\x00") for v in exo["ns_names"][:]]
        i_lat = ss.index("ice_margin_side") + 1
        i_bas = ss.index("basalside") + 1
        out["lat_elems"] = np.asarray(exo[f"elem_ss{i_lat}"][:]).astype(np.int64) - 1
        out["lat_sides"] = np.asarray(exo[f"side_ss{i_lat}"][:]).astype(np.int64)
        out["bas_elems"] = np.asarray(exo[f"elem_ss{i_bas}"][:]).astype(np.int64) - 1
        i_d = ns.index("dirichlet") + 1
        out["diri"] = (
            np.asarray(exo[f"node_ns{i_d}"][:]).astype(np.int64) - 1
            if f"node_ns{i_d}" in exo.variables
            else np.zeros(0, np.int64)
        )
    return out


def _quad_sets(conn_gid: np.ndarray, elems: np.ndarray, sides: np.ndarray) -> set:
    from jaxmali.solver.fo import assembly as A

    out = set()
    for e, s in zip(elems, sides):
        out.add(frozenset(conn_gid[e][list(A.WEDGE_QUAD_FACES[int(s)])]))
    return out


def check_construction_matches_icesheet_exo(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """The shipping construction's real subset is ``IceSheet.exo``'s mesh, entity for entity.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    cmp = _the_construction_and_its_exo_node_comparison(bundle, suite_bundle)
    ours_conn = set(map(tuple, cmp.grid.node_gid0[cmp.grid.conn[cmp.real_e]]))
    ex_conn = set(map(tuple, cmp.ex["gid"][cmp.ex["conn"]]))
    cmp.report["conn_equal"] = ours_conn == ex_conn
    cmp.report["margin_equal"] = _quad_sets(
        cmp.grid.node_gid0[cmp.grid.conn], cmp.grid.lateral_elems, cmp.grid.lateral_sides
    ) == _quad_sets(cmp.ex["gid"][cmp.ex["conn"]], cmp.ex["lat_elems"], cmp.ex["lat_sides"])
    # A padded column can carry file dirichlet-mask bits; those nodes are gid -1
    # and are constrained regardless (zeroed value + node_constraint), so
    # Albany's set is the real subset.
    diri = np.asarray(cmp.grid.dirichlet_nodes)
    cmp.report["diri_equal"] = set(cmp.grid.node_gid0[diri[cmp.real_n[diri]]].tolist()) == set(
        cmp.ex["gid"][cmp.ex["diri"]].tolist()
    )
    bas = np.asarray(cmp.grid.basal_elems)
    bas = bas[cmp.real_e[bas]]
    ours_bas = set(map(tuple, np.sort(cmp.grid.node_gid0[cmp.grid.conn[bas][:, :3]], axis=1)))
    ex_bas = set(
        map(tuple, np.sort(cmp.ex["gid"][cmp.ex["conn"][cmp.ex["bas_elems"]][:, :3]], axis=1))
    )
    cmp.report["basal_equal"] = ours_bas == ex_bas

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(os.path.join(art_dir, f"fem_construction_{bundle}.npz"), **cmp.report)
    print(f"\nfem construction [{bundle}]: {cmp.report}")
    assert cmp.report["nodes_equal"], "node gid sets differ"
    assert cmp.dxy == 0.0, f"x/y not bitwise: {cmp.dxy}"
    assert cmp.dz <= _Z_TOL_KM, f"z beyond the derived ulp class: {cmp.dz}"
    assert cmp.report["conn_equal"], "wedge connectivity (ordered gid tuples) differs"
    assert cmp.report["margin_equal"], "ice-margin quad sets differ"
    assert cmp.report["diri_equal"], "dirichlet nodesets differ"
    assert cmp.report["basal_equal"], "basal bottom-triples differ"


def _the_construction_and_its_exo_node_comparison(
    bundle: str, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The shipping construction, its real masks, ``IceSheet.exo`` and the node-set comparison.

    Args:
        bundle: The assembly bank.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``dxy``, ``dz``, ``ex``, ``grid``, ``real_e``, ``real_n``, ``report``, by name.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    root = suite_bundle(bundle)
    # The shipping construction is padded: the fixed capacity is the production
    # default. Albany's exo mesh is the culled one, so the claim this row gates is:
    # the real subset of the padded mesh is Albany's mesh, entity for entity, and
    # the padded complement is out of Albany's gid space.
    grid, _, _fg_unused = cast(
        "tuple", fo_grid_at_state(_pin_mali_modes(fo_static(root)))
    )  # clause 2: MALI's config, explicit (the wrapper builds its own static)
    ex = _exo_arrays(root)

    if grid.node_real is None:
        real_n = np.ones(np.asarray(grid.node_gid0).size, dtype=bool)
        real_e = np.ones(np.asarray(grid.conn).shape[0], dtype=bool)
    else:
        real_n = np.asarray(grid.node_real)
        real_e = np.asarray(grid.elem_weight) == 1.0
        assert (grid.node_gid0[~real_n] == -1).all(), "a padded node carries a real gid"
        assert (grid.node_gid0[real_n] >= 0).all(), "a real node carries the -1 marker"
        # coverage: on the padded default this row must actually see padding
        assert (~real_n).any() and (~real_e).any(), (
            f"[{bundle}] the shipping construction carries no padding — the "
            "padding-aware arms below would pass vacuously"
        )

    report: dict[str, Any] = {}
    gid_r = grid.node_gid0[real_n]
    report["nodes_equal"] = set(gid_r.tolist()) == set(ex["gid"].tolist())
    ex_pos = {g: i for i, g in enumerate(ex["gid"])}
    order = np.array([ex_pos[g] for g in gid_r])
    coords_r = np.asarray(grid.coords)[real_n]
    dxy = float(np.abs(coords_r[:, :2] - ex["coords"][order][:, :2]).max())
    dz = float(np.abs(coords_r[:, 2] - ex["coords"][order][:, 2]).max())
    report.update(dxy=dxy, dz_km=dz)
    return types.SimpleNamespace(
        dxy=dxy, dz=dz, ex=ex, grid=grid, real_e=real_e, real_n=real_n, report=report
    )


def check_mask_flip_between_the_shelf_states(suite_bundle: Callable[[str], str]) -> None:
    """The carved bank exists so culling is exercised.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    g_base, _, _fg_unused = cast(
        "tuple", fo_grid_at_state(_pin_mali_modes(fo_static(suite_bundle("assemblytruth_dome2km"))))
    )  # clause 2: MALI's config, explicit
    g_carved, _, _fg_unused = cast(
        "tuple",
        fo_grid_at_state(_pin_mali_modes(fo_static(suite_bundle("assemblytruth_shelf_carved")))),
    )  # clause 2: MALI's config, explicit
    with netCDF4.Dataset(
        os.path.join(suite_bundle("assemblytruth_dome2km"), "landice_grid.nc")
    ) as g0:
        h0 = g0["thickness"][:].filled(0.0).squeeze()
        n_if = g0.dimensions["nVertLevels"].size + 1
    with netCDF4.Dataset(
        os.path.join(suite_bundle("assemblytruth_shelf_carved"), "landice_grid.nc")
    ) as g1:
        h1 = g1["thickness"][:].filled(0.0).squeeze()
    carved_cells = set(np.flatnonzero((h0 > 0) & (h1 == 0)).tolist())
    assert len(carved_cells) >= 1, "the carved bank does not actually carve — vacuous pair"
    # Cheap discriminators first: counts must move.
    assert g_carved.conn.shape[0] < g_base.conn.shape[0], "element count did not drop"
    assert g_carved.coords.shape[0] < g_base.coords.shape[0], "node count did not drop"

    # Recover each grid's MPAS cells (gid = level·stride + cell with
    # stride = max FEM cell + 1, so stride = (gid_max + 1) / n_if exactly).
    def cells_of(grid: "FOGrid") -> set:
        stride = (int(np.asarray(grid.node_gid0).max()) + 1) // n_if
        return set(np.unique(np.asarray(grid.node_gid0) % stride).tolist())

    base_cells = cells_of(g_base)
    carved_grid_cells = cells_of(g_carved)
    assert carved_cells <= base_cells, "carve targeted cells outside the base FEM"
    lost = base_cells - carved_grid_cells
    assert lost, "no column left the FEM across the carve — culling unexercised"


def the_carved_pair_and_a_culled_builder(
    suite_bundle: Callable[[str], str],
) -> types.SimpleNamespace:
    """The dome2km static, the carved pair's thicknesses and cells, a culled builder, a cell map.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``build``, ``carved_cells``, ``cells_of``, ``h0``, ``h1``, ``root``, ``st``, by name.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    root = suite_bundle("assemblytruth_dome2km")
    st = _pin_mali_modes(fo_static(root))
    with netCDF4.Dataset(os.path.join(root, "landice_grid.nc")) as g0:
        h0 = np.asarray(g0["thickness"][:].filled(0.0).squeeze(), dtype=np.float64)
        n_if = g0.dimensions["nVertLevels"].size + 1
    carved_root = suite_bundle("assemblytruth_shelf_carved")
    with netCDF4.Dataset(os.path.join(carved_root, "landice_grid.nc")) as g1:
        h1 = np.asarray(g1["thickness"][:].filled(0.0).squeeze(), dtype=np.float64)
    carved_cells = np.flatnonzero((h0 > 0) & (h1 == 0))
    assert carved_cells.size >= 1, "the carved bank does not carve — vacuous pair"

    def build(**kw: object) -> tuple:
        return cast(
            "tuple",
            fo_grid_at_state(
                st, capacity_vertices=None, capacity_lateral=None, **cast("dict[str, Any]", kw)
            ),
        )

    def cells_of(grid: "FOGrid") -> np.ndarray:
        stride = (int(np.asarray(grid.node_gid0).max()) + 1) // n_if
        return np.asarray(grid.node_gid0) % stride

    return types.SimpleNamespace(
        build=build, carved_cells=carved_cells, cells_of=cells_of, h0=h0, h1=h1, root=root, st=st
    )


def check_entry_identity_on_our_constructed_mesh(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """The entry gate re-run with no IceSheet.exo in the path.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.mali import dofmap as dm

    root = suite_bundle(bundle)
    # The shipping construction — padded (fixed capacity is the production
    # default). Albany's banked (sol, rhs) pairs live on the culled gid space,
    # so the map covers the real nodes and the padded ones ride along at their
    # Dirichlet value (0), which the culled-assembly row proves contributes nothing to real rows.
    ent = _the_construction_and_its_albany_dof_map(root)
    scale = None
    worst = {}
    for spath in ent.sols:
        it = spath.rsplit("-", 1)[1][:-3]
        sol = np.asarray(dm.read_mm_array(spath))
        rhs = np.asarray(dm.read_mm_array(os.path.join(root, f"rhs-{it}.mm")))
        u = np.zeros((np.asarray(ent.grid.node_gid0).size, 2))
        u[ent.ridx, 0], u[ent.ridx, 1] = sol[ent.idx0], sol[ent.idx1]
        res = np.asarray(fo_residual(cast("Any", u), ent.grid, ent.fields, dirichlet_values=ent.dv))
        ours = np.zeros_like(rhs)
        ours[ent.idx0] = res[ent.ridx, 0]
        ours[ent.idx1] = res[ent.ridx, 1]
        if scale is None:
            scale = np.abs(rhs).max()
        worst[it] = float(np.abs(ours - rhs).max() / scale)
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"fem_construction_entry_{bundle}.npz"),
        scale=cast("Any", scale),
        **cast("dict[str, Any]", worst),
    )
    print(f"\nentry gate on constructed mesh [{bundle}]: {worst}")
    for it, w in worst.items():
        assert w <= _ENTRY_REL, f"iter {it}: {w:.3e}"


def _the_construction_and_its_albany_dof_map(root: str) -> types.SimpleNamespace:
    """The shipping construction, its real nodes' Albany dof positions and the banked solutions.

    Args:
        root: The bundle's directory.

    Returns:
        ``dv``, ``fields``, ``grid``, ``idx0``, ``idx1``, ``ridx``, ``sols``, by name.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static
    from jaxmali.solver.mali import dofmap as dm

    grid, fields, _fg_unused = cast(
        "tuple", fo_grid_at_state(_pin_mali_modes(fo_static(root)))
    )  # clause 2: MALI's config, explicit (the wrapper builds its own static)
    real_n = (
        np.ones(np.asarray(grid.node_gid0).size, dtype=bool)
        if grid.node_real is None
        else np.asarray(grid.node_real)
    )
    ridx = np.flatnonzero(real_n)
    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gpos = {g: i for i, g in enumerate(gids)}
    idx0 = np.array([gpos[2 * g0] for g0 in grid.node_gid0[ridx]])
    idx1 = np.array([gpos[2 * g0 + 1] for g0 in grid.node_gid0[ridx]])
    dv = fields.get("dirichlet_values")
    sols = sorted(glob.glob(os.path.join(root, "sol-*.mm")))
    assert len(sols) >= 2
    return types.SimpleNamespace(
        dv=dv, fields=fields, grid=grid, idx0=idx0, idx1=idx1, ridx=ridx, sols=sols
    )


_PAD_DATA_DIR = os.environ.get("JAXMALI_DATA", "")


_PAD_AIS_GRID = (
    os.path.join(_PAD_DATA_DIR, "inputs", "AIS_8to30km_r01_20220906_muCap.nc")
    if _PAD_DATA_DIR
    else ""
)


_PAD_MAX_SHARE_OF_FULL = 1.0 / 3.0


_PAD_FULL_IS_EXPENSIVE = 40.0  # % — the regime where the comparison is live at all


def _padding_census(
    h: np.ndarray,
    bed: np.ndarray,
    cov: np.ndarray,
    adj: "MaskAdjacency",
    *,
    mask_constants: tuple,
) -> dict:
    """Element counts for four active-set rules at one state.

    Counts only — no solve, no assembly, no Jacobian. Triangles are reported because elements are
    ``triangles x n_layers``, so every ratio below is layer-independent.

    Args:
        h: The thickness, per cell.
        bed: The bed topography, per cell.
        cov: Each triangle's cells (``cellsOnVertex``, 0-based); one out of range is invalid.
        adj: The mesh's mask adjacency.
        mask_constants: ``(dynamic_thickness, rho_ice, rho_ocean, sea_level)``, the constants
            MALI's masks read: ``config_dynamic_thickness``, the ice and ocean densities and the
            sea level.

    Returns:
        The cell, set and triangle counts, and each rule's triangle tax over the dynamic set in
        percent, by name.
    """
    dynamic_thickness, rho_ice, rho_ocean, sea_level = mask_constants
    import numpy as _np

    from jaxmali.parameterizations.extent import mali_masks

    cell_m, _vertex_m, _ = mali_masks(
        adj,
        h,
        bed,
        sea_level=sea_level,
        dynamic_thickness=dynamic_thickness,
        rho_ice=rho_ice,
        rho_ocean=rho_ocean,
    )
    n_cells = int(_np.asarray(h).size)
    valid = ((cov >= 0) & (cov < n_cells)).all(axis=1)
    dyn, ring = _the_dynamic_set_and_its_one_ring(adj, cell_m)
    # ...and the two tighter sets. A cell at H = 0 carries ramp weight exactly 0, so it cannot
    # promote under an infinitesimal perturbation; `ring & ice` is therefore the
    # differentiability-relevant set and `ring` is the bound that holds for any finite step. The
    # band width is `config_dynamic_thickness`, inherited from `floating_fraction` (never tuned).
    ring_ice = ring & (_np.asarray(h) > 0.0)
    ring_band = ring_ice & (_np.asarray(h) < 2.0 * float(dynamic_thickness))

    def tri(cells: np.ndarray) -> int:
        return int((_np.append(cells, False)[cov].any(axis=1) & valid).sum())

    cur = tri(dyn)
    out: dict[str, float] = dict(
        n_cells=n_cells,
        n_dynamic=int(dyn.sum()),
        tri_current=cur,
        tri_full=int(valid.sum()),
        n_ring=int(ring.sum()),
        n_ring_ice=int(ring_ice.sum()),
        n_ring_band=int(ring_band.sum()),
    )
    for name, cells in (("ring", ring), ("ring_ice", ring_ice), ("ring_band", ring_band)):
        out[f"tax_{name}_pct"] = (tri(dyn | cells) / cur - 1.0) * 100.0
    out["tax_full_pct"] = (out["tri_full"] / cur - 1.0) * 100.0
    return out


def _the_dynamic_set_and_its_one_ring(adj: "MaskAdjacency", cell_m: np.ndarray) -> tuple:
    """The dynamic cells of a cell mask, and the one-ring of non-dynamic cells around them.

    Args:
        adj: The mesh's mask adjacency.
        cell_m: MALI's cell mask at the state.

    Returns:
        ``(dyn, ring)``.
    """
    import numpy as _np

    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE

    dyn = (_np.asarray(cell_m).astype(_np.int64) & MASK_DYNAMIC_ICE) != 0
    # The one-ring of the dynamic set: every non-dynamic cell that could promote
    # under some perturbation. `cells_on_cell` uses the pad-slot convention
    # (invalid -> n_cells), so the append is the guard, not `-1` wrapping.
    neigh = _np.asarray(adj.cells_on_cell)
    ring = (~dyn) & _np.append(dyn, False)[neigh].any(axis=1)
    return dyn, ring


def check_margin_band_padding_is_cheaper_than_full_capacity(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """Price the padding that buys shape stability, in elements.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.assembly import fo_static

    root = suite_bundle(bundle)
    st = fo_static(root)
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    rep = _padding_census(
        st.h_file,
        st.bed_file,
        np.asarray(cast("DualTopology", st.topo).cells_on_vertex).astype(np.int64),
        cast("MaskAdjacency", st.adj),
        mask_constants=(
            st.dynamic_thickness,
            st.params["rho_ice"],
            st.params["rho_ocean"],
            st.sea_level,
        ),
    )
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(os.path.join(art_dir, f"padding_census_{bundle}.npz"), **rep)
    print(f"\npadding census [{bundle}]: {rep}")

    # The claim, asserted only where full capacity costs anything at all: on
    # mismip the two coincide (0.60 % both) because the non-dynamic complement is
    # the one-ring, and asserting a ratio there would be asserting 1.0 <= 1/3.
    if rep["tax_full_pct"] >= _PAD_FULL_IS_EXPENSIVE:
        share = rep["tax_ring_pct"] / rep["tax_full_pct"]
        assert share <= _PAD_MAX_SHARE_OF_FULL, (
            f"[{bundle}] the CONSERVATIVE padding costs {rep['tax_ring_pct']:.2f}% against "
            f"full capacity's {rep['tax_full_pct']:.2f}% — a share of {share:.3f}, above the "
            f"{_PAD_MAX_SHARE_OF_FULL:.3f} this row claims. Margin-band padding stops being "
            "the cheap construction on this mesh, so 1.2(a)'s premise needs re-deciding"
        )
    # Coverage: the padding must be a subset, or the census is measuring nothing.
    assert rep["n_ring_band"] <= rep["n_ring_ice"] <= rep["n_ring"] <= rep["n_cells"], (
        f"[{bundle}] the three padding sets are not nested: {rep} — the census's own "
        "construction is wrong, so neither number above means anything"
    )
    assert rep["tax_ring_pct"] <= rep["tax_full_pct"] + 1e-9, (
        f"[{bundle}] one-ring padding costs MORE than full capacity ({rep}), which is "
        "impossible for a subset — the counting is wrong"
    )


def check_the_padding_question_is_live_on_at_least_one_mesh_and_bites_at_AIS(
    suite_bundle: Callable[[str], str],
) -> None:
    """The padding row's coverage, asserted rather than reported.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.assembly import fo_static

    live = {}
    for bundle in FEM_BUNDLES + ("assemblytruth_stiffness8km",):
        st = fo_static(suite_bundle(bundle))
        st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
        rep = _padding_census(
            st.h_file,
            st.bed_file,
            np.asarray(cast("DualTopology", st.topo).cells_on_vertex).astype(np.int64),
            cast("MaskAdjacency", st.adj),
            mask_constants=(
                st.dynamic_thickness,
                st.params["rho_ice"],
                st.params["rho_ocean"],
                st.sea_level,
            ),
        )
        live[bundle] = rep["n_ring_ice"]
    print(f"\npromotable cells per staged bundle: {live}")
    assert any(v > 0 for v in live.values()), (
        f"NO staged bundle has a promotable cell ({live}) — every padding tax is then "
        "0.00 % and the comparison above is vacuous. A shape-stability row built on this "
        "bank would pass without measuring anything"
    )

    if not os.path.exists(_PAD_AIS_GRID):
        pytest.skip(
            f"AIS grid absent ({_PAD_AIS_GRID or '$JAXMALI_DATA unset'}) — claim 2 is "
            "UNBACKED, not satisfied; export JAXMALI_DATA=<data root>"
        )
    from jaxmali.parameterizations.extent import load_mask_adjacency

    with netCDF4.Dataset(_PAD_AIS_GRID) as g:
        h = g["thickness"][:].filled(0.0).squeeze().astype(np.float64)
        bed = g["bedTopography"][:].filled(0.0).squeeze().astype(np.float64)
        cov = np.asarray(g["cellsOnVertex"][:]).astype(np.int64) - 1
    # MALI's production values; the grid file carries no namelist.
    rep = _padding_census(
        h,
        bed,
        cov,
        load_mask_adjacency(_PAD_AIS_GRID),
        mask_constants=(10.0, 910.0, 1028.0, 0.0),
    )
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(os.path.join(art_dir, "padding_census_ais8to30km.npz"), **rep)
    print(f"\npadding census [AIS 8-30 km]: {rep}")

    # The external check: an independent measurement of AIS's dynamic count.
    assert rep["n_dynamic"] == 66073, (
        f"AIS dynamic count reads {rep['n_dynamic']}, not the 66,073 — this census is "
        "not computing the same active set the performance work measured, so the "
        "cross-document comparison below is not like-for-like"
    )
    assert rep["tax_full_pct"] >= _PAD_FULL_IS_EXPENSIVE, (
        f"full capacity costs only {rep['tax_full_pct']:.2f}% at AIS — the regime this row "
        "exists to compare against is not present, so the 69x claim is unfounded"
    )
    assert rep["tax_ring_pct"] <= 10.0, (
        f"the CONSERVATIVE padding costs {rep['tax_ring_pct']:.2f}% at AIS, above the "
        "single-digit percent 1.2(a) claims. The conclusion is supposed to hold "
        "independently of the ramp's H -> 0 behaviour; at this cost it does not"
    )


TRAJECTORIES = {
    "dome2km_50y": ("dome_2000m_fo_smoke_test_longrun/landice/dome/2000m/fo_smoke_test/run_step"),
    "mismip8km_10y": (
        "mismipplus_8000m_transient10y_gl/landice/mismipplus/spin_up/8000m/run_model"
    ),
    "mismip2km_10y": (
        "mismipplus_2000m_transient10y_gl/landice/mismipplus/smoke_test/2000m/run_model"
    ),
}


_AIS_PRODUCTION = "production/hist_08/output"


def _union_census(
    states: list,
    cov: np.ndarray,
    adj: "MaskAdjacency",
    *,
    mask_constants: tuple,
) -> dict:
    """Element counts for a fixed allocation holding every state in a trajectory.

    ``states`` is a sequence of ``(label, h, bed)``. Counts only — no solve, no
    assembly. Triangles, so every ratio is layer-independent, exactly as
    :func:`_padding_census`.

    Args:
        states: The trajectory's states, each ``(label, h, bed)``.
        cov: Each triangle's cells (``cellsOnVertex``, 0-based); one out of range is invalid.
        adj: The mesh's mask adjacency.
        mask_constants: ``(dynamic_thickness, rho_ice, rho_ocean, sea_level)``, the constants
            MALI's masks read: ``config_dynamic_thickness``, the ice and ocean densities and the
            sea level.

    Returns:
        The states' dynamic-set counts, the event census and the union's triangle taxes, by name.
    """
    dynamic_thickness, rho_ice, rho_ocean, sea_level = mask_constants
    import numpy as _np

    from jaxmali.parameterizations.extent import mali_masks

    n_cells = int(_np.asarray(states[0][1]).size)
    valid = ((cov >= 0) & (cov < n_cells)).all(axis=1)

    def tri(cells: np.ndarray) -> int:
        return int((_np.append(cells, False)[cov].any(axis=1) & valid).sum())

    dyns, tris = cast("tuple[list[np.ndarray], list[int]]", ([], []))
    for _lbl, h, bed in states:
        cell_m, _v, _ = mali_masks(
            adj,
            h,
            bed,
            sea_level=sea_level,
            dynamic_thickness=dynamic_thickness,
            rho_ice=rho_ice,
            rho_ocean=rho_ocean,
        )
        _append_the_dynamic_set_and_its_triangles(cell_m, dyns, tri, tris)

    union_sets = _the_union_its_intersection_and_its_rings(adj, dyns, states)
    cur = tris[0]
    events = sum(1 for k in range(len(dyns) - 1) if (dyns[k] != dyns[k + 1]).any())
    return dict(
        n_states=len(states),
        n_cells=n_cells,
        n_dynamic_first=int(dyns[0].sum()),
        n_dynamic_min=min(int(d.sum()) for d in dyns),
        n_dynamic_max=max(int(d.sum()) for d in dyns),
        n_union=int(union_sets.union.sum()),
        n_intersection=int(union_sets.inter.sum()),
        migration_cells=int(union_sets.union.sum()) - int(union_sets.inter.sum()),
        events=events,
        event_rate_pct=100.0 * events / max(len(dyns) - 1, 1),
        cell_changes=sum(int((dyns[k] != dyns[k + 1]).sum()) for k in range(len(dyns) - 1)),
        tri_first=cur,
        tri_max=max(tris),
        tri_union=tri(union_sets.union),
        tri_full=int(valid.sum()),
        tax_union_pct=(tri(union_sets.union) / cur - 1.0) * 100.0,
        tax_union_ring_pct=(tri(union_sets.union | union_sets.ring) / cur - 1.0) * 100.0,
        tax_union_ring_ice_pct=(tri(union_sets.union | union_sets.ring_ice) / cur - 1.0) * 100.0,
        tax_full_pct=(int(valid.sum()) / cur - 1.0) * 100.0,
        # The migration fraction is the discriminator between the two regimes
        # below — how much of the active set moves over the window.
        migration_frac_pct=100.0
        * (int(union_sets.union.sum()) - int(union_sets.inter.sum()))
        / max(int(union_sets.inter.sum()), 1),
    )


def _the_union_its_intersection_and_its_rings(
    adj: "MaskAdjacency", dyns: list, states: list
) -> types.SimpleNamespace:
    """The trajectory's union and intersection of dynamic sets, and the union's two rings.

    Args:
        adj: The mesh's mask adjacency.
        dyns: Each state's dynamic set.
        states: The trajectory's states, each ``(label, h, bed)``.

    Returns:
        ``inter``, ``ring``, ``ring_ice``, ``union``, by name.
    """
    import numpy as _np

    union = _np.logical_or.reduce(dyns)
    inter = _np.logical_and.reduce(dyns)
    h_max = _np.max([s[1] for s in states], axis=0)
    # The perturbation ring of the union — the two allocations composed, which is
    # the whole question: does one construction serve the gradient and the
    # trajectory, or must the ring be recomputed per step?
    neigh = _np.asarray(adj.cells_on_cell)
    ring = (~union) & _np.append(union, False)[neigh].any(axis=1)
    ring_ice = ring & (h_max > 0.0)
    return types.SimpleNamespace(inter=inter, ring=ring, ring_ice=ring_ice, union=union)


def _append_the_dynamic_set_and_its_triangles(
    cell_m: np.ndarray, dyns: list, tri: Callable[[np.ndarray], int], tris: list
) -> None:
    """Append one state's dynamic-ice cells to ``dyns`` and their triangle count to ``tris``.

    Args:
        cell_m: The state's cell mask.
        dyns: The states' dynamic sets, appended to.
        tri: Counts the valid triangles touching a cell set.
        tris: The states' triangle counts, appended to.
    """
    import numpy as _np

    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE

    d = (_np.asarray(cell_m).astype(_np.int64) & MASK_DYNAMIC_ICE) != 0
    dyns.append(d)
    tris.append(tri(d))


def _records(run_dir: str, grid_path: str, n_cells: int) -> list:
    """(label, h, bed) per Time index across a run's output and any restarts, duplicates dropped.

    Dropping duplicates is not tidiness: measured, the AIS production restarts `rst.2001/2002/2003`
    are bitwise copies of `output_state_2000.nc` records 1, 2 and 3 (identical triangle counts
    136558 / 136578 / 136581). A union is unaffected by duplicates, but the event rate is not: with
    the copies appended the census reads "6 of 6 consecutive pairs (100 %)" and 705 cell-changes,
    when the trajectory has 4 distinct states. Deduplicating makes the reported rate the
    trajectory's own rather than an artifact of how many files happen to hold it.

    Args:
        run_dir: The run's output directory.
        grid_path: The grid file the static bed is read from.
        n_cells: The mesh's cell count.

    Returns:
        ``(label, h, bed)`` per distinct state, in file and record order.
    """
    out, seen = cast(
        "tuple[list[tuple[str, np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray]]]",
        ([], []),
    )
    paths = sorted(glob.glob(os.path.join(run_dir, "output*.nc"))) + sorted(
        glob.glob(os.path.join(run_dir, "rst.*.nc"))
    )
    with netCDF4.Dataset(grid_path) as g:
        bed_static = np.asarray(g["bedTopography"][:]).astype(np.float64).reshape(-1, n_cells)[0]
    for p in paths:
        with netCDF4.Dataset(p) as g:
            if "thickness" not in g.variables:
                continue
            h = np.asarray(g["thickness"][:]).astype(np.float64).reshape(-1, n_cells)
            bed = (
                np.asarray(g["bedTopography"][:]).astype(np.float64).reshape(-1, n_cells)
                if "bedTopography" in g.variables
                else None
            )
        for k in range(h.shape[0]):
            b = bed[k] if bed is not None and bed.shape[0] == h.shape[0] else bed_static
            if any(np.array_equal(h[k], hs) and np.array_equal(b, bs) for hs, bs in seen):
                continue
            seen.append((h[k], b))
            out.append((f"{os.path.basename(p)}#{k}", h[k], b))
    return out


def check_the_trajectory_union_is_nearly_free_at_AIS_and_decides_the_allocation() -> None:
    """The trajectory union, measured on the mesh the 42.06 % is from."""
    from jaxmali.parameterizations.extent import load_mask_adjacency

    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not ref:
        pytest.skip("JAXMALI_REFERENCE_DIR unset")
    run_dir = os.path.join(ref, _AIS_PRODUCTION)
    if not (os.path.isdir(run_dir) and os.path.exists(_PAD_AIS_GRID)):
        pytest.skip(
            f"AIS production trajectory or grid absent ({run_dir}, "
            f"{_PAD_AIS_GRID or '$JAXMALI_DATA unset'}) — the ALLOCATION DECISION is "
            "UNBACKED, not satisfied"
        )

    with netCDF4.Dataset(_PAD_AIS_GRID) as g:
        cov = np.asarray(g["cellsOnVertex"][:]).astype(np.int64) - 1
        n_cells = g.dimensions["nCells"].size
        x_grid = np.asarray(g["xCell"][:], dtype=np.float64)
    adj = load_mask_adjacency(_PAD_AIS_GRID)

    states = _records(run_dir, _PAD_AIS_GRID, n_cells)
    # The MESH must be the same MESH, cell for cell — otherwise the union is a
    # union of two different index spaces and every number below is meaningless.
    for p in sorted(glob.glob(os.path.join(run_dir, "*.nc"))):
        with netCDF4.Dataset(p) as g:
            if "xCell" not in g.variables or "nCells" not in g.dimensions:
                continue
            dx = float(np.abs(np.asarray(g["xCell"][:], dtype=np.float64) - x_grid).max())
        assert dx == 0.0, (
            f"{os.path.basename(p)}'s xCell differs from the priced grid by {dx:.3e} — "
            "the production output is NOT on _PAD_AIS_GRID's mesh, so this union and "
            "the 42.06 % are not comparable"
        )

    rep = _union_census(
        states,
        cov,
        adj,
        mask_constants=(10.0, 910.0, 1028.0, 0.0),
    )
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(os.path.join(art_dir, "trajectory_union_ais8to30km.npz"), **rep)
    print(f"\ntrajectory union [AIS 8-30 km production, {rep['n_states']} states]: {rep}")

    # ---- coverage first: a static trajectory would read 0 % while measuring 0 --
    assert rep["events"] > 0 and rep["migration_cells"] > 0, (
        f"the AIS active set never changes across these {rep['n_states']} states "
        f"(events {rep['events']}, migration {rep['migration_cells']} cells), so the "
        "union equals one state's set BY CONSTRUCTION and this row's tax is 0 % while "
        "measuring nothing — the blind-fixture failure the record flagged for the "
        "padding row. A different or longer trajectory is needed"
    )
    # ---- the external CHECKS against the padding row's measurement ---------
    assert abs(rep["tax_full_pct"] - 42.06) <= 0.5, (
        f"full capacity reads {rep['tax_full_pct']:.2f} % against the "
        "independently-measured 42.06 % on this same grid. This census is not "
        "computing the same active set, so nothing else here is comparable"
    )
    assert abs(rep["tax_union_ring_pct"] - 5.30) <= 0.5, (
        f"union + one-ring reads {rep['tax_union_ring_pct']:.2f} % against the "
        "per-step one-ring's 5.30 %"
    )
    # ---- the decision ---------------------------------------------------------
    assert rep["tax_union_ring_ice_pct"] <= 5.0, (
        f"a FIXED allocation holding every state plus the perturbation ring costs "
        f"{rep['tax_union_ring_ice_pct']:.2f} % — above the few-percent threshold that "
        "makes ONE construction serve both the gradient and candidate C. Above this, "
        "ITEM 3 step 2 must allocate a PER-STEP margin band and C's performance "
        "benefit does NOT come free with it"
    )
    assert rep["tax_union_ring_ice_pct"] < rep["tax_full_pct"] / 5.0, (
        f"the union+ring allocation ({rep['tax_union_ring_ice_pct']:.2f} %) is not "
        f"materially cheaper than FULL capacity ({rep['tax_full_pct']:.2f} %) — if it "
        "were, the middle option this row exists to price would not be a distinct "
        "choice at all and the refutation would carry over unchanged"
    )


def check_the_trajectory_union_cost_scales_with_extent_migration(
    suite_bundle: Callable[[str], str], traj: str
) -> None:
    """The trajectory union's limit, measured rather than asserted.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
        traj: The ``traj`` parameter.
    """
    from jaxmali.solver.fo.assembly import fo_static

    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not ref:
        pytest.skip("JAXMALI_REFERENCE_DIR unset")
    # The trajectories live under the reference bundle tree, at a run subdirectory.
    bundle = TRAJECTORIES[traj].split("/", 1)[0]
    run_dir = os.path.join(suite_bundle(bundle), TRAJECTORIES[traj].split("/", 1)[1])
    if not os.path.isdir(run_dir):
        pytest.skip(f"{traj}: run dir absent ({run_dir})")

    st = fo_static(run_dir)
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    cov = np.asarray(cast("DualTopology", st.topo).cells_on_vertex).astype(np.int64)
    n_cells = int(np.asarray(st.h_file).size)
    states = _records(run_dir, os.path.join(run_dir, "landice_grid.nc"), n_cells)
    assert len(states) >= 11, f"{traj}: only {len(states)} records — not a trajectory"

    rep = _union_census(
        states,
        cov,
        cast("MaskAdjacency", st.adj),
        mask_constants=(
            st.dynamic_thickness,
            st.params["rho_ice"],
            st.params["rho_ocean"],
            st.sea_level,
        ),
    )
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(os.path.join(art_dir, f"trajectory_union_{traj}.npz"), **rep)
    print(f"\ntrajectory union [{traj}]: {rep}")

    if traj.startswith("mismip"):
        assert rep["events"] == 0 and rep["migration_cells"] == 0, (
            f"{traj} now shows {rep['events']} events / {rep['migration_cells']} cells "
            "of migration. The trajectory event census recorded ZERO, and that zero is what makes "
            "this "
            "trajectory USELESS for a trajectory-stability claim — a row written here "
            "would pass while measuring nothing. If the fixture really moved now, the "
            "record needs updating; if not, this census has drifted"
        )
        assert rep["tax_union_pct"] == 0.0, (
            f"{traj} has zero events yet a nonzero union tax "
            f"({rep['tax_union_pct']:.4f} %) — with a constant active set the union IS "
            "the per-record set, so this is a defect in the census"
        )
    else:  # dome — the live counterexample
        assert rep["events"] == 7 and rep["cell_changes"] == 78, (
            f"dome reads {rep['events']} events / {rep['cell_changes']} cell-changes "
            "against the banked 7 / 78. This is the control that says the census "
            "computes the same active set the performance work did"
        )
        assert rep["tax_union_ring_ice_pct"] > 10.0, (
            f"dome's union+ring allocation costs only "
            f"{rep['tax_union_ring_ice_pct']:.2f} %, so the AIS row's 'nearly free' "
            "would hold on a 50-year growth trajectory too and this row's whole "
            "content — that the conclusion is SCOPED to short windows at near-steady "
            "extent — would be false. Re-derive the scope before citing the AIS number"
        )
        assert rep["tri_union"] == rep["tri_max"], (
            "dome's union is no longer exactly the LARGEST state's triangle set. That "
            "identity is the structural reason its tax is large — a monotonically "
            "growing sheet's union is its final extent — and it is what makes 'extent "
            "migration' rather than 'event rate' the discriminator"
        )


ARGMIN_CENSUS = {
    "assemblytruth_mismip8km": (13, 7, 7),
    "assemblytruth_stiffness8km": (13, 7, 7),
    "assemblytruth_dome2km": (120, 84, 84),
    "assemblytruth_shelf_carved": (119, 85, 85),
    "assemblytruth_humboldt3km": (36, 26, 0),
}


ARGMIN_HUMBOLDT_MIN_GAP_M = 0.1316


CULLED_ASSEMBLY_REL = 1.0e-12  # derived, not fitted — see the row's docstring and the block above


def the_albany_dofs_of_the_sorted_culled_nodes(
    gid0: np.ndarray, k0: np.ndarray, root: str
) -> tuple:
    """The Albany x and y dof positions of the culled nodes, in sorted-gid order.

    Args:
        gid0: The culled grid's node gids.
        k0: The culled nodes in sorted-gid order.
        root: The bundle's directory.

    Returns:
        ``(i0, i1)``.
    """
    from jaxmali.solver.mali import dofmap as dm

    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gpos = {int(g): i for i, g in enumerate(gids)}
    i0 = np.array([gpos[2 * int(g)] for g in gid0[k0]])
    i1 = np.array([gpos[2 * int(g) + 1] for g in gid0[k0]])
    return i0, i1


JACOBIAN_WEIGHT_JV_REL = 1.0e-12  # derived: both sides are the same kernels; fp reassociation only


PADDED_SOLVE_CASES = (
    ("assemblytruth_dome2km", 1.0e-6, True),
    ("assemblytruth_humboldt3km", 1.0e-10, False),
)
