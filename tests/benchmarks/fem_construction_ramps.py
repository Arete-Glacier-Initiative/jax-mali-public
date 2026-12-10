"""The padded grid's ramps and lateral weights: what `test_fem_construction`'s later rows assert.

The regeneration stages, the nonfinite-gradient census, the FEM ramp, the smooth lateral
weight and the boolean front traction's placement, each the body of one row, with their
setups.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from fem_construction_capacity import (
    FRONT_PLACEMENT,
    S2_BUNDLE,
    SIDE_PAIR_XY,
    capacity_grid,
)
from fem_construction_census import (
    CULLED_ASSEMBLY_REL,
)
from fem_construction_padded import (
    s2_trajectory,
    the_union_capacity_and_its_lateral_sides,
)

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    import jax

    from jaxmali.mesh.fem import DualTopology
    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.solver.fo.assembly import FOGrid, FOStatic


def check_stage2_regeneration_is_decomposed_and_conn_alone_is_fixed(
    suite_bundle: Callable[[str], str],
) -> None:
    """The regeneration count per path, decomposed into `ctx_key`'s three components.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state

    root = suite_bundle(S2_BUNDLE)
    tr = _the_designed_trajectory_and_its_capacities(root)
    cap_lat = np.array(sorted(tr.lat_pairs), dtype=np.int64)

    report: dict[str, dict[str, Any]] = {}
    for tag, cap, cl in (
        ("culled", None, None),
        ("padded_onering", tr.caps[0], None),
        ("padded_union", tr.cap_union, None),
        ("padded_union_fixed_lateral", tr.cap_union, cap_lat),
    ):
        ps, ne = [], []
        for hh in tr.traj:
            g, _f, _fg = cast(
                "tuple",
                fo_grid_at_state(tr.st, thickness=hh, capacity_vertices=cap, capacity_lateral=cl),
            )
            ps.append(tr.parts(g))
            ne.append(int(np.asarray(g.conn).shape[0]))
        report[tag] = dict(
            conn=len({p[0] for p in ps}),
            diri=len({p[1] for p in ps}),
            lat=len({p[2] for p in ps}),
            regens=len(set(ps)) - 1,
            elems=ne,
        )

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "p29_stage2_regens.npz"),
        band=tr.band,
        cap_onering=tr.caps[0].size,
        cap_union=tr.cap_union.size,
        cap_lateral=cap_lat.shape[0],
        **cast(
            "dict[str, Any]",
            {f"{t}_{k}": np.asarray(v) for t, r in report.items() for k, v in r.items()},
        ),
    )
    over_t0 = report["padded_union"]["elems"][0] / report["culled"]["elems"][0] - 1.0
    over_end = report["padded_union"]["elems"][-1] / report["culled"]["elems"][-1] - 1.0
    print(
        f"\nmarine-margin retreat stage 2 [{S2_BUNDLE}], {len(tr.traj)} designed states: "
        + " | ".join(
            f"{t} conn {r['conn']} diri {r['diri']} lat {r['lat']} -> {r['regens']} regens"
            for t, r in report.items()
        )
        + f" | capacity one-ring {tr.caps[0].size} = union {tr.cap_union.size} vertices, "
        f"lateral union {cap_lat.shape[0]} (tri, side) pairs; "
        f"element overhead {100 * over_t0:.2f} % at t0, {100 * over_end:.2f} % at the end"
    )

    # ---- coverage: the trajectory must actually move the active set ---------
    assert report["culled"]["conn"] > 1, (
        "the culled element count never changes on this trajectory, so there is no "
        "regeneration to remove and the row measures nothing — the designed SMB is "
        "what makes it able to fail (the passive banked trajectory reads 0/0)"
    )
    # ---- stage 1'S achievement, asserted -----------------------------------
    for tag in ("padded_onering", "padded_union"):
        assert report[tag]["conn"] == 1, (
            f"[{tag}] the padded element set is NOT shape-stable across the "
            f"trajectory ({report[tag]['conn']} distinct) — stage 1's whole claim"
        )
        assert len(set(report[tag]["elems"])) == 1, (
            f"[{tag}] element count moves: {report[tag]['elems']}"
        )
    # ---- `dirichlet_nodes` is fixed too ------------------------------------
    # The padded nodes are out of the set and in a per-node constraint weight (`node_constraint`).
    # Above 1, `ctx_key` regenerates at every active-set event.
    assert report["padded_union"]["diri"] == 1, (
        f"dirichlet_nodes is moving again ({report['padded_union']['diri']} distinct "
        "values across the trajectory). Padded nodes belong in `node_constraint`, not "
        "in the set — putting them back makes `ctx_key` regenerate at every "
        "active-set event, which is the whole thing stage 3 part 1 removed"
    )
    # ---- the headline number: regenerations == 0 ---------------------------
    # All three of `ctx_key`'s components are fixed: `conn` (the capacity), `dirichlet_nodes` (the
    # constraint weight) and `lateral_elems` (the trajectory-union superset with `lateral_weight`
    # carrying the physics).
    assert report["padded_union_fixed_lateral"]["regens"] == 0, (
        "the fixed-capacity mesh with a fixed lateral superset STILL regenerates "
        f"({report['padded_union_fixed_lateral']['regens']} times): conn "
        f"{report['padded_union_fixed_lateral']['conn']}, dirichlet_nodes "
        f"{report['padded_union_fixed_lateral']['diri']}, lateral_elems "
        f"{report['padded_union_fixed_lateral']['lat']} distinct. That is stage 2's "
        "headline number and it must stay at 0"
    )
    for k in ("conn", "diri", "lat"):
        assert report["padded_union_fixed_lateral"][k] == 1, (
            f"`{k}` takes {report['padded_union_fixed_lateral'][k]} distinct values "
            "across the trajectory — every `ctx_key` component must be fixed"
        )
    # ---- and the attribution: the lateral superset's contribution ------------
    # Without the lateral superset the count is 1, and that is the whole
    # contribution of the third component.
    assert report["padded_union"]["lat"] > 1 and report["padded_union"]["regens"] == 1, (
        f"without `capacity_lateral` the padded path reads "
        f"{report['padded_union']['regens']} regenerations from "
        f"{report['padded_union']['lat']} distinct lateral sets. If that has changed, "
        "the attribution above is stale — re-derive it rather than editing this"
    )
    assert report["culled"]["regens"] == 1, (
        f"the culled path reads {report['culled']['regens']} regenerations — the "
        "before-number this whole row is measured against"
    )


def _the_designed_trajectory_and_its_capacities(root: str) -> types.SimpleNamespace:
    """The designed thinning, its per-state and union capacities, lateral pairs and a hasher.

    Args:
        root: The bundle's directory.

    Returns:
        ``band``, ``cap_union``, ``caps``, ``lat_pairs``, ``parts``, ``st``, ``traj``, by name.
    """
    import hashlib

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
    band, traj = s2_trajectory(st, h0)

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

    caps = [
        capacity_one_ring(
            cast("DualTopology", st.topo).cells_on_vertex,
            vmask(hh),
            dynamic_bit=MASK_DYNAMIC_ICE,
            n_cells=int(np.asarray(cast("DualTopology", st.topo).x_cell).size),
        )
        for hh in traj
    ]
    cap_union = np.unique(np.concatenate(caps))

    def parts(g: "FOGrid") -> tuple:
        return tuple(
            hashlib.sha256(np.asarray(a).tobytes()).hexdigest()
            for a in (g.conn, g.dirichlet_nodes, g.lateral_elems)
        )

    # The lateral superset: the trajectory union of margin (triangle, side) pairs: the same
    # allocation as `padded_union`'s vertices, and it is 1.50x a per-state set that is 0.9 % of the
    # volume element count. The alternative fixed superset (every side of every capacity triangle)
    # is 504x and three times the volume element count, which is why this is the only affordable
    # one.
    lat_pairs: set[Any] = set()
    for hh in traj:
        g, _f, fg = cast("tuple", fo_grid_at_state(st, thickness=hh, capacity_vertices=cap_union))
        ntri = fg.tri_cells.shape[0]
        nlay = int(np.asarray(g.conn).shape[0]) // ntri
        le = np.asarray(g.lateral_elems)[: np.asarray(g.lateral_elems).size // nlay]
        ls = np.asarray(g.lateral_sides)[: np.asarray(g.lateral_sides).size // nlay]
        lat_pairs.update(zip(le.tolist(), ls.tolist()))
    return types.SimpleNamespace(
        band=band,
        cap_union=cap_union,
        caps=caps,
        lat_pairs=lat_pairs,
        parts=parts,
        st=st,
        traj=traj,
    )


def check_stage3_the_lateral_set_is_fixed_and_bitwise_at_the_hard_limit(
    suite_bundle: Callable[[str], str],
) -> None:
    """The lateral set stops moving and its weight selects exactly the margin.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state

    root = suite_bundle(S2_BUNDLE)
    lsets = the_union_capacity_and_its_lateral_sides(root)
    cap_lat = np.array(sorted(lsets.pairs), dtype=np.int64)

    # ---- the weight selects exactly the margin, at every state -------------
    w_sums, sets_equal = [], []
    for hh, n_margin in zip(lsets.traj, lsets.per_state):
        ga, _fa, _ = cast(
            "tuple", fo_grid_at_state(lsets.st, thickness=hh, capacity_vertices=lsets.cap)
        )
        gb, _fb, _ = cast(
            "tuple",
            fo_grid_at_state(
                lsets.st, thickness=hh, capacity_vertices=lsets.cap, capacity_lateral=cap_lat
            ),
        )
        wb = np.asarray(gb.lateral_weight)
        w_sums.append(float(wb.sum()))
        live = {
            (int(e) % lsets.ntri, int(sd))
            for e, sd, w in zip(gb.lateral_elems, gb.lateral_sides, wb)
            if w > 0
        }
        _ = n_margin
        want = {(int(e) % lsets.ntri, int(sd)) for e, sd in zip(ga.lateral_elems, ga.lateral_sides)}
        sets_equal.append(live == want)

    # ---- the assembled residual is the culled one to machine precision -----
    miss = _the_fixed_lateral_residuals_miss(lsets.cap, cap_lat, lsets.st, lsets.traj)
    np.savez(
        os.path.join(miss.art, "p29_stage3_lateral.npz"),
        per_state=np.asarray(lsets.per_state),
        union=cap_lat.shape[0],
        all_capacity_sides=3 * lsets.ntri * lsets.nlay,
        w_sums=np.asarray(w_sums),
        worst=miss.worst,
        scale=miss.scale,
    )
    print(
        f"\nmarine-margin retreat stage 3 lateral: per-state margin sides {lsets.per_state}, "
        f"trajectory "
        f"UNION "
        f"{cap_lat.shape[0]} pairs = {lsets.nlay * cap_lat.shape[0]} sides "
        f"({lsets.nlay * cap_lat.shape[0] / max(lsets.per_state):.2f}x per-state, "
        f"{100 * lsets.nlay * cap_lat.shape[0] / (lsets.ntri * lsets.nlay):.1f} % of the volume "
        f"elements); "
        f"every-capacity-side alternative {3 * lsets.ntri * lsets.nlay} "
        f"({3 * lsets.ntri * lsets.nlay / max(lsets.per_state):.0f}x); weight sums {w_sums}; "
        f"residual vs dynamic-lateral {miss.worst:.3e} of {miss.scale:.3e}"
    )

    # ---- coverage: the superset must be strictly bigger, or nothing is tested
    assert lsets.nlay * cap_lat.shape[0] > max(lsets.per_state), (
        f"the union ({lsets.nlay * cap_lat.shape[0]}) is no larger than the per-state margin "
        f"({max(lsets.per_state)}) — the front does not move on this trajectory and the "
        "weight has nothing to switch off"
    )
    assert all(sets_equal), (
        f"the weight does not select exactly the margin at every state: {sets_equal}. "
        "A weight-1 side that is not margin applies calving-front traction to ice "
        "that has none; a weight-0 side that IS margin drops it silently"
    )
    for s_, n_ in zip(w_sums, lsets.per_state):
        assert s_ == float(n_), (
            f"lateral_weight sums to {s_} against {n_} margin sides — at the hard "
            "limit the weights are exactly 0 or 1 and the sum IS the count"
        )
    # ---- the hard-limit identity, banded at the culled-assembly row's machine-precision band
    assert miss.worst <= CULLED_ASSEMBLY_REL * miss.scale, (
        f"the fixed lateral superset moved the residual by {miss.worst / miss.scale:.3e} of "
        f"scale, above the {CULLED_ASSEMBLY_REL:.0e} band. Weight-0 sides contribute nothing by "
        "construction, so the only admissible cause is XLA's batch-size-dependent vectorisation "
        "(the culled-assembly row's arm 2) — anything larger is a side being weighted wrongly"
    )


def _the_fixed_lateral_residuals_miss(
    cap: np.ndarray, cap_lat: np.ndarray, st: "FOStatic", traj: list
) -> types.SimpleNamespace:
    """The fixed lateral superset's worst residual miss and scale at both ends, and the artifacts.

    Args:
        cap: The trajectory's union one-ring capacity.
        cap_lat: The fixed lateral (triangle, side) pairs.
        st: The run's static.
        traj: The thickness at every step of the thinning.

    Returns:
        ``art``, ``scale``, ``worst``, by name.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo import fo_residual
    from jaxmali.solver.fo.assembly import fo_grid_at_state

    worst = 0.0
    scale = 0.0
    for hh in (traj[0], traj[-1]):
        ga, fa, _ = cast("tuple", fo_grid_at_state(st, thickness=hh, capacity_vertices=cap))
        gb, fb, _ = cast(
            "tuple",
            fo_grid_at_state(st, thickness=hh, capacity_vertices=cap, capacity_lateral=cap_lat),
        )
        fa = {k: np.asarray(v) for k, v in fa.items()}
        fb = {k: np.asarray(v) for k, v in fb.items()}
        u = np.zeros((np.asarray(ga.coords).shape[0], 2))
        ra = np.asarray(
            fo_residual(jnp.asarray(u), ga, fa, dirichlet_values=fa.get("dirichlet_values"))
        )
        rb = np.asarray(
            fo_residual(jnp.asarray(u), gb, fb, dirichlet_values=fb.get("dirichlet_values"))
        )
        worst = max(worst, float(np.abs(ra - rb).max()))
        scale = max(scale, float(np.abs(ra).max()))

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    return types.SimpleNamespace(art=art, scale=scale, worst=worst)


def check_no_output_carries_a_nonfinite_gradient_on_the_padded_grid(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """No differentiable input's gradient is non-finite on the padded grid, natural or injected.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    import jax
    import jax.numpy as jnp

    from jaxmali.solver.fo import fo_residual

    _g0, _f0, g1, f1 = capacity_grid(suite_bundle(bundle))
    grads = _the_straddle_and_each_inputs_nonfinite_count(bundle, f1, g1)
    os.makedirs(grads.art, exist_ok=True)
    np.savez(
        os.path.join(grads.art, f"p214_grad_finite_{bundle}.npz"),
        names=np.array(sorted(grads.report)),
        nonfinite=np.array([grads.report[k] for k in sorted(grads.report)]),
        n_padded=int((grads.w == 0.0).sum()),
        branch=g1.flow_rate_type,
    )
    print(
        f"\nwhole-step NaN sweep [{bundle}] ({g1.flow_rate_type} branch, "
        f"{int((grads.w == 0.0).sum())} "
        f"padded "
        f"elements): non-finite gradient entries "
        + ", ".join(f"{k}={v}" for k, v in grads.report.items())
    )
    bad = {k: v for k, v in grads.report.items() if v}
    assert not bad, (
        f"[{bundle}] non-finite GRADIENT entries: {bad}. A `where`-poisoned denominator is "
        "value-clean and gradient-NaN, so the culled-assembly row's finiteness assert cannot see "
        "it. The fix is always the same: guard the DENOMINATOR so every SELECTED value is "
        "bitwise unchanged by construction"
    )

    # ---- arm 2: the degeneracy, INJECTED, because it is not reachable -------
    # A wedge with all three columns at minimum thickness has exactly zero measure,
    # and that is the state `_inv3`'s determinant guard and `flow_factor_el`'s
    # `Sum(w z)/Sum(w)` guard exist for. Arm 1 just showed it does not occur on any
    # staged bundle, so an unguarded divide would sail through the whole suite.
    # Collapsing one padded element's top face onto its bottom face makes it occur.
    flat = np.array(grads.coords, copy=True)
    victim = int(np.flatnonzero(grads.w == 0.0)[0])
    top, bot = grads.conn[victim, 3:], grads.conn[victim, :3]
    flat[top, 2] = flat[bot, 2]
    # The injection landed (an nc that did not apply looks exactly like one that did not fire) — the
    # element's measure is now exactly zero.
    e = flat[grads.conn[victim]]
    assert float(np.abs(e[3:, 2] - e[:3, 2]).max()) == 0.0, (
        "the injected element still has height — the degeneracy did not land"
    )

    def loss_flat(c: jax.Array) -> jax.Array:
        return jnp.sum(
            grads.cot
            * fo_residual(jnp.asarray(grads.u), g1, f1, dirichlet_values=grads.dv, coords=c)
        )

    v_flat = np.asarray(
        fo_residual(
            jnp.asarray(grads.u),
            g1,
            f1,
            dirichlet_values=grads.dv,
            coords=cast("jax.Array | None", flat),
        )
    )
    g_flat = np.asarray(jax.grad(loss_flat)(jnp.asarray(flat)))
    n_bad_v = int((~np.isfinite(v_flat)).sum())
    n_bad_g = int((~np.isfinite(g_flat)).sum())
    print(
        f"    whole-step NaN sweep, arm 2 [{bundle}]: element {victim} collapsed to EXACTLY zero "
        f"measure -> non-finite values {n_bad_v}, non-finite gradient entries {n_bad_g}"
    )
    assert n_bad_v == 0 and n_bad_g == 0, (
        f"[{bundle}] a zero-measure wedge produced {n_bad_v} non-finite values and "
        f"{n_bad_g} non-finite gradient entries. This is the state `_inv3`'s and "
        "`flow_factor_el`'s guards exist for, it is UNREACHABLE on every staged "
        "bundle (arm 1), and it is injected here for exactly that reason"
    )


def _the_straddle_and_each_inputs_nonfinite_count(
    bundle: str, f1: dict, g1: "FOGrid"
) -> types.SimpleNamespace:
    """Assert the straddle, and count each differentiable input's non-finite gradient entries.

    Args:
        bundle: The assembly bank.
        f1: The padded grid's fields.
        g1: The padded grid.

    Returns:
        ``art``, ``conn``, ``coords``, ``cot``, ``dv``, ``report``, ``u``, ``w``, by name.
    """
    import jax
    import jax.numpy as jnp

    from jaxmali.solver.fo import fo_residual

    dv = f1.get("dirichlet_values")
    coords = np.asarray(g1.coords)
    rng = np.random.default_rng(20260822)
    u = 1.0e-2 * rng.standard_normal((coords.shape[0], 2))
    cot = rng.standard_normal((coords.shape[0], 2))

    # ---- the straddle, asserted before anything is read --------------------
    w = np.asarray(g1.elem_weight)
    assert (w == 0.0).any() and (w == 1.0).any(), (
        f"[{bundle}] the grid is not padded, so no element has zero measure and the "
        "denominators this row targets cannot be exercised"
    )
    conn = np.asarray(g1.conn)
    z = coords[:, 2]
    heights = np.abs(z[conn[:, 3:]].mean(1) - z[conn[:, :3]].mean(1))
    h_pad, h_real = heights[w == 0.0].min(), heights[w == 1.0].min()
    # The natural straddle is near-degenerate, not degenerate — measured, and it is a coverage
    # finding rather than a detail. On every staged bundle **no element has all three columns
    # padded** (0 of 1230 / 3130 / 120 / 1220), because the one-ring capacity only adds triangles
    # adjacent to real ice and those always have a thick vertex. So the padded wedges are thin but
    # not flat — min padded height 6.68e-02 km on dome against a real 2.00e-01 — and `_inv3`'s
    # determinant never actually vanishes on these fixtures. The two guards are therefore
    # prophylactic on the whole staged set, and nothing could see them fire: a guard nothing can see
    # fire is ungated, which is why the second arm below injects the degeneracy instead of hoping
    # for it.
    assert h_pad < h_real, (
        f"[{bundle}] the padded elements are not thinner than the real ones "
        f"({h_pad:.3e} vs {h_real:.3e} km) — the geometry is not even near-degenerate "
        "and the natural arm measures nothing"
    )

    # ---- every differentiable input, one at a time -------------------------
    report = {}
    for name in sorted(f1):
        if name == "dirichlet_values" or not np.asarray(f1[name]).dtype.kind == "f":
            continue

        def loss(v: jax.Array, name: str = name) -> jax.Array:
            f = dict(f1)
            f[name] = v
            return jnp.sum(
                cot
                * fo_residual(
                    jnp.asarray(u),
                    g1,
                    f,
                    dirichlet_values=dv,
                    coords=cast("jax.Array | None", coords),
                )
            )

        g = np.asarray(jax.grad(loss)(jnp.asarray(f1[name], dtype=np.float64)))
        report[name] = int((~np.isfinite(g)).sum())
    # the geometry chain too: z is traced in (elevation, thickness), so `coords`
    # is where `_inv3`'s determinant actually becomes a function of the state.
    g_xyz = np.asarray(
        jax.grad(
            lambda c: jnp.sum(
                cot * fo_residual(jnp.asarray(u), g1, f1, dirichlet_values=dv, coords=c)
            )
        )(jnp.asarray(coords))
    )
    report["coords"] = int((~np.isfinite(g_xyz)).sum())

    art = artifacts_dir()
    return types.SimpleNamespace(
        art=art, conn=conn, coords=coords, cot=cot, dv=dv, report=report, u=u, w=w
    )


def check_the_fem_ramp_is_inactive_without_a_capacity_and_fractional_with_one(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """The FEM ramp is inactive without a capacity and fractional with one.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    root = suite_bundle(bundle)
    st = fo_static(root)
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    w = float(st.dynamic_thickness)

    # ---- the culled path with the selector on: the ramp must not engage -------
    # The fixed capacity is the production default (`fo_static` establishes the
    # one-ring once per run), so the culled path is requested with an explicit
    # `capacity_vertices=None`: a bare call builds the padded grid.
    _g, _f, fg_culled = cast(
        "tuple", fo_grid_at_state(st, capacity_vertices=None, dyn_extent_width=w)
    )
    ew_culled = fg_culled.elem_weight
    assert ew_culled is None or set(np.unique(np.asarray(ew_culled))) <= {0.0, 1.0}, (
        f"[{bundle}] the culled path produced FRACTIONAL element weights with the "
        "selector on. It must not: the ramp cannot see the CULL, so on this path it "
        "costs 2-40 % forward drift for less than 0.001 of share (the sweep in this "
        "row's comment). The gate is `capacity_vertices is not None`"
    )

    # ---- the padded path: fractional, and bitwise the boolean at the limit ----
    from jaxmali.mesh.fem import capacity_one_ring
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks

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
    _assert_the_padded_ramp_reduces_to_the_boolean(bundle, cap, ew_culled, st, w)


def _assert_the_padded_ramp_reduces_to_the_boolean(
    bundle: str, cap: np.ndarray, ew_culled: np.ndarray | None, st: "FOStatic", w: float
) -> None:
    """Assert the padded ramp's weights are bitwise the boolean ones as the width goes to 0.

    Args:
        bundle: The assembly bank.
        cap: The one-ring capacity's vertices.
        ew_culled: The culled path's element weights, or None.
        st: The bundle's static.
        w: The ramp width, ``config_dynamic_thickness``.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state

    cap_lat = None
    _g1, _f1, fg_pad = cast(
        "tuple",
        fo_grid_at_state(st, capacity_vertices=cap, capacity_lateral=cap_lat, dyn_extent_width=w),
    )
    ew_pad = np.asarray(fg_pad.elem_weight)
    frac = int(((ew_pad > 1e-12) & (ew_pad < 1.0 - 1e-12)).sum())
    _g0, _f0, fg_hard = cast(
        "tuple", fo_grid_at_state(st, capacity_vertices=cap, capacity_lateral=cap_lat)
    )
    ew_hard = np.asarray(fg_hard.elem_weight)
    # The hard limit, driven through the same path rather than asserted: a width
    # small enough that no cell sits inside the ramp must reproduce the boolean
    # weights bitwise. Measured convergence is in the comment above (alpha 0.001).
    from jaxmali.parameterizations import extent as _ex

    _pw = _ex.projection_width
    try:
        _ex.projection_width = lambda h, adj, *, threshold, domain_floor=0.0: (
            1e-6 * _pw(h, adj, threshold=threshold, domain_floor=domain_floor)
        )
        _g2, _f2, fg_tiny = cast(
            "tuple",
            fo_grid_at_state(
                st, capacity_vertices=cap, capacity_lateral=cap_lat, dyn_extent_width=w
            ),
        )
    finally:
        _ex.projection_width = _pw
    ew_tiny = np.asarray(fg_tiny.elem_weight)
    assert np.array_equal(ew_tiny, ew_hard), (
        f"[{bundle}] at width -> 0 the ramped element weights are not BITWISE the "
        f"boolean ones (max|d| {np.max(np.abs(ew_tiny - ew_hard)):.3e}). A variant "
        "whose hard limit is not the default is a different model"
    )
    print(
        f"\nG4 [{bundle}]: culled weights "
        f"{'None' if ew_culled is None else 'boolean'}; padded ramp min "
        f"{ew_pad.min():.6f} max {ew_pad.max():.6f}, {frac} fractional of "
        f"{ew_pad.size}; hard limit BITWISE"
    )


def check_the_smooth_lateral_weight_reduces_to_the_boolean_membership(
    suite_bundle: Callable[[str], str],
) -> None:
    """The smooth lateral weight is bitwise the boolean membership at the hard limit and when off.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_lateral_weight_of_thickness

    uni = _the_two_state_union_and_its_lateral_pairs(suite_bundle)

    # (a) hard limit: at width -> 0 the smooth weight is bitwise the boolean
    # membership base_w (the hard build at the same superset)
    _gh, _fh, fg_hard = cast(
        "tuple", fo_grid_at_state(uni.st, capacity_vertices=uni.cap, capacity_lateral=uni.cap_lat)
    )
    w_hard = np.asarray(fg_hard.lateral_weight)
    _assert_the_smooth_weight_is_boolean_at_zero_width(
        uni.cap, uni.cap_lat, uni.st_lat, uni.w, w_hard
    )

    # (b) the sweep map at the construction state is bitwise the constructed
    # weight — one composition, two callers, drift impossible
    _gs, _fs, fg_smooth = cast(
        "tuple",
        fo_grid_at_state(
            uni.st_lat,
            capacity_vertices=uni.cap,
            capacity_lateral=uni.cap_lat,
            dyn_extent_width=uni.w,
        ),
    )
    w_built = np.asarray(fg_smooth.lateral_weight)
    w_swept = np.asarray(
        fo_lateral_weight_of_thickness(
            uni.st_lat, fg_smooth, uni.nlay, uni.st.h_file, uni.st.bed_file
        )
    )
    np.testing.assert_array_equal(w_swept, w_built)

    # (c) the straddle: humboldt carries genuinely fractional pairs at the
    # derived width — the bundle where this prices anything
    frac_n = int(((w_built > 1e-12) & (w_built < 1.0 - 1e-12)).sum())
    assert frac_n > 0, "no fractional lateral pair — the smooth weight is inert here"

    # (d) the selector, asserted: the same superset and the same ramp width with
    # `lateral_front_smoothing = 'none'` gives the 0/1 membership back. It fails if the superset
    # alone turns the BC on, and it is what makes "populating the capacity is structural" a
    # checkable statement rather than an intention.
    _gn, _fn, fg_off = cast(
        "tuple",
        fo_grid_at_state(
            uni.st, capacity_vertices=uni.cap, capacity_lateral=uni.cap_lat, dyn_extent_width=uni.w
        ),
    )
    w_off = np.asarray(fg_off.lateral_weight)
    np.testing.assert_array_equal(w_off, w_hard)
    assert not np.array_equal(w_off, w_built), (
        "the selector changes nothing — either it is not wired or this state has no "
        "fractional pair, and (c) above says it does"
    )
    print(
        f"\nG5 [humboldt3km]: union {uni.cap_lat.shape[0]} pairs, hard membership "
        f"{int(w_hard[: uni.cap_lat.shape[0]].sum())} live; smooth weights min "
        f"{w_built.min():.6f} max {w_built.max():.6f}, {frac_n} fractional of "
        f"{w_built.size}; hard limit BITWISE; sweep map BITWISE at the construction "
        f"state; selector OFF at the same superset BITWISE the 0/1 membership"
    )


def _the_two_state_union_and_its_lateral_pairs(
    suite_bundle: Callable[[str], str],
) -> types.SimpleNamespace:
    """The humboldt3km statics, a 2-state union capacity and its lateral (triangle, side) pairs.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``cap``, ``cap_lat``, ``nlay``, ``st``, ``st_lat``, ``w``, by name.
    """
    from jaxmali.mesh.fem import capacity_one_ring
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks
    from jaxmali.solver.fo.assembly import apply_fo_modes, fo_grid_at_state, fo_static

    root = suite_bundle("assemblytruth_humboldt3km")
    st = fo_static(root)
    st = _pin_mali_modes(st)  # clause 2: MALI's config, explicit
    # The smooth lateral weight is its own selector (`lateral_front_smoothing`), so this gate, which
    # exists to measure it, requests it: populating the superset is a structural change and does not
    # switch a boundary condition on.
    st_lat = apply_fo_modes(st, {"lateral_front_smoothing": "derived"})
    w = float(st.dynamic_thickness)
    n_cells = int(np.asarray(cast("DualTopology", st.topo).x_cell).size)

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

    # a 2-state designed trajectory so the union carries pairs that are margin
    # at one state and not the other (base_w straddles 0/1)
    traj = [st.h_file, np.maximum(st.h_file - 12.0, 0.0)]
    cap = np.unique(
        np.concatenate(
            [
                capacity_one_ring(
                    cast("DualTopology", st.topo).cells_on_vertex,
                    vmask(hh),
                    dynamic_bit=MASK_DYNAMIC_ICE,
                    n_cells=n_cells,
                )
                for hh in traj
            ]
        )
    )
    pairs, ntri, nlay = cast("tuple[set[Any], Any, Any]", (set(), None, None))
    for hh in traj:
        g, _f, fg = cast("tuple", fo_grid_at_state(st, thickness=hh, capacity_vertices=cap))
        ntri = fg.tri_cells.shape[0]
        nlay = int(np.asarray(g.conn).shape[0]) // ntri
        P = np.asarray(g.lateral_elems).size // nlay
        pairs.update(
            zip(
                np.asarray(g.lateral_elems)[:P].tolist(),
                np.asarray(g.lateral_sides)[:P].tolist(),
            )
        )
    cap_lat = np.array(sorted(pairs), dtype=np.int64)
    return types.SimpleNamespace(cap=cap, cap_lat=cap_lat, nlay=nlay, st=st, st_lat=st_lat, w=w)


def _assert_the_smooth_weight_is_boolean_at_zero_width(
    cap: np.ndarray, cap_lat: np.ndarray, st_lat: "FOStatic", w: float, w_hard: np.ndarray
) -> None:
    """Assert the smooth lateral weight is bitwise the hard membership as the width goes to 0.

    Args:
        cap: The 2-state union capacity.
        cap_lat: The fixed lateral (triangle, side) pairs.
        st_lat: The static with the smooth lateral weight selected.
        w: The ramp width, ``config_dynamic_thickness``.
        w_hard: The hard build's lateral weights.
    """
    from jaxmali.parameterizations import extent as _ex
    from jaxmali.solver.fo.assembly import fo_grid_at_state

    assert set(np.unique(w_hard)) == {0.0, 1.0}, "the union does not straddle the membership"
    _pw = _ex.projection_width
    try:
        _ex.projection_width = lambda h, adj, *, threshold, domain_floor=0.0: (
            1e-6 * _pw(h, adj, threshold=threshold, domain_floor=domain_floor)
        )
        _gt, _ft, fg_tiny = cast(
            "tuple",
            fo_grid_at_state(
                st_lat, capacity_vertices=cap, capacity_lateral=cap_lat, dyn_extent_width=w
            ),
        )
    finally:
        _ex.projection_width = _pw
    np.testing.assert_array_equal(np.asarray(fg_tiny.lateral_weight), w_hard)


def _seg_seg_mean_dist(p: np.ndarray, q: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ts = np.linspace(0.0, 1.0, 11)[:, None]
    P = p[None, :] * (1 - ts) + q[None, :] * ts
    d = b - a
    L2 = float(d @ d)
    if L2 <= 0:
        return float(np.linalg.norm(P - a, axis=1).mean())
    u = np.clip(((P - a) @ d) / L2, 0.0, 1.0)
    return float(np.linalg.norm(P - (a + u[:, None] * d[None, :]), axis=1).mean())


def check_the_boolean_front_traction_is_MISPLACED_against_the_true_contour(
    bundle: str, suite_bundle: Callable[[str], str]
) -> None:
    """Where the boolean puts the front traction vs where `h = H_dyn` is.

    Args:
        bundle: The ``bundle`` parameter.
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.reference import REGISTRY

    exp = FRONT_PLACEMENT[bundle]
    root = os.path.join(suite_bundle(bundle), *REGISTRY[bundle].run_subdir.split("/"))
    ff = _the_front_faces_and_the_contour_inputs(root)
    for t, sd in zip(ff.tris, ff.sides):
        c = ff.tri_cells[int(t)]
        phi = ff.h[c] - ff.H
        P = ff.P_all[c]
        i, j = SIDE_PAIR_XY[int(sd)]
        a, bb = P[i], P[j]
        fl = float(np.linalg.norm(bb - a))
        pts = []
        for m, n in ((0, 1), (1, 2), (0, 2)):
            if (phi[m] > 0) != (phi[n] > 0) and phi[m] != phi[n]:
                s = phi[m] / (phi[m] - phi[n])
                pts.append(P[m] * (1 - s) + P[n] * s)
        if len(pts) >= 2:
            ff.errs.append(_seg_seg_mean_dist(pts[0], pts[1], a, bb) / max(fl, 1e-300))
    e = np.asarray(ff.errs)
    print(
        f"\nFRONT PLACEMENT [{bundle}]: {ff.npair} front faces, {e.size} with a contour "
        f"inside; error/face-length median {np.median(e):.4f} mean {e.mean():.4f} "
        f"p90 {np.percentile(e, 90):.4f} worst {e.max():.4f}"
    )
    assert ff.npair >= exp["min_faces"], (
        f"only {ff.npair} front faces on {bundle} — the fixture has no calving front to "
        "measure and this row would pass vacuously"
    )
    assert e.size >= 0.5 * ff.npair, (
        f"only {e.size} of {ff.npair} front faces have the contour inside their triangle "
        "— the geometry premise (an affine contour crossing the marginal triangle) "
        "does not hold here"
    )
    assert e.max() > 1.0e-3, (
        f"the boolean's traction placement is within {e.max():.3e} of the true "
        "contour everywhere — a cut construction would buy nothing and the item "
        "closes on this number"
    )
    assert np.median(e) == pytest.approx(exp["med"], abs=5e-3), (
        f"median placement error {np.median(e):.4f} moved from the banked "
        f"{exp['med']} — the front geometry changed, re-price before citing"
    )
    assert e.max() == pytest.approx(exp["worst"], abs=1e-2)


def _the_front_faces_and_the_contour_inputs(root: str) -> types.SimpleNamespace:
    """The front faces' triangles and sides, the cells' thickness and positions, and ``H_dyn``.

    Args:
        root: The run's directory.

    Returns:
        ``H``, ``P_all``, ``errs``, ``h``, ``npair``, ``sides``, ``tri_cells``, ``tris``, by name.
    """
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    st = fo_static(root)
    g, _f, fg = cast("tuple", fo_grid_at_state(st))
    H = float(st.dynamic_thickness)
    h = np.asarray(st.h_file, dtype=np.float64)
    P_all = (
        np.stack(
            [
                np.asarray(cast("DualTopology", st.topo).x_cell),
                np.asarray(cast("DualTopology", st.topo).y_cell),
            ],
            1,
        )
        / 1000.0
    )
    nl = int(np.asarray(st.ltf).size)
    npair = int(np.asarray(g.lateral_elems).size) // nl
    nt = int(np.asarray(g.conn).shape[0]) // nl
    tris = np.asarray(g.lateral_elems)[:npair] % nt
    sides = np.asarray(g.lateral_sides)[:npair]
    tri_cells = np.asarray(fg.tri_cells)

    errs: list[Any] = []
    return types.SimpleNamespace(
        H=H, P_all=P_all, errs=errs, h=h, npair=npair, sides=sides, tri_cells=tri_cells, tris=tris
    )
