"""The cell-mask staircase rows' fixtures, probes and checks on the owned FO solver.

The Humboldt template's bundle and dynamic-thickness band, the coherent band's probe, the
shared probe against MALI's bank, the hard and full variants' arms, and each row's check, which
`test_fo_mask_staircase` runs.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.mesh.fem import FemGrid
    from jaxmali.solver.fo.assembly import FOStatic
    from jaxmali.solver.fo.head import FOBackend

STAIRCASE_BUNDLE = "assemblytruth_humboldt3km"


STAIRCASE_BAND = (10.0, 30.0)


_EXPECT: "dict[str, Any]" = dict(
    min_band_cells=8,  # the coherent set must exist (MALI's measurement: 17 on the template)
    cross_eps=10.0,  # crosses the 10 m threshold with margin
    min_flips=3,  # the probe must actually move the mask
)


def bank_staircase_artifact(name: str, **arrays: np.ndarray) -> None:
    """Bank arrays as an ``.npz`` under the artifacts directory.

    Args:
        name: The file's name.
        **arrays: The arrays, by name.
    """
    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


def check_the_cell_mask_staircase_decomposes_into_zeroing_cull_and_cross(
    suite_bundle: Callable[[str], str],
) -> None:
    """Step 1 — the staircase measured on the owned solver, then attributed.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle(STAIRCASE_BUNDLE)
    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    # pinned to the culled build: this row decomposes the cull — its own coverage assert requires
    # the element count to change across the crossing, which is precisely what the padded production
    # default removes. The characterization is of MALI's culled semantics and stays on them.
    be.static = be.static._replace(capacity_vertices=None, capacity_lateral=None)
    try:
        theta0 = be.theta(None)
        prb = _the_coherent_band_asserted_flotation_inert(be, theta0)

        # The two states: A above the threshold (the bank), B thinned coherently
        # through it. Thinning is the direction ablation pushes.
        d = np.zeros_like(prb.h0)
        d[prb.band] = -1.0
        h_a, h_b = prb.h0.copy(), prb.h0 + prb.eps * d

        ab = _the_two_solves_and_the_corner_objective(be, h_a, h_b, theta0)

        j_aa, j_ab = ab.J(ab.u_a, ab.fg_a, ab.keep_a), ab.J(ab.u_a, ab.fg_a, ab.keep_b)
        j_ba, j_bb = ab.J(ab.u_b, ab.fg_b, ab.keep_a), ab.J(ab.u_b, ab.fg_b, ab.keep_b)
        dec = _the_2x2_decomposition_of_the_corners(j_aa, j_ab, j_ba, j_bb)
        bank_staircase_artifact(
            "fo_mask_staircase_decomposition.npz",
            band=prb.band,
            eps=np.array([prb.eps]),
            flips=np.array([ab.flips]),
            n_elem=np.array(ab.n_el),
            n_nodes=np.array(ab.n_nd),
            edges_zeroed=np.array([ab.edges_zeroed]),
            corners=np.array([j_aa, j_ab, j_ba, j_bb]),
            zeroing=np.array([dec.zeroing]),
            cull=np.array([dec.cull]),
            cross=np.array([dec.cross]),
            total=np.array([dec.total]),
            # The underlying arrays, banked beside the decision numbers so post-hoc analysis never
            # costs a rerun: checking Hadamard's discrete form against the cull share needs
            # `-lam^T F_removed(u*)`, so u*, cot and the two grids are kept, and the check is
            # arithmetic on a bank.
            u_a=np.asarray(ab.u_a),
            u_b=np.asarray(ab.u_b),
            cot=ab.cot,
            keep_a=np.asarray(ab.keep_a),
            keep_b=np.asarray(ab.keep_b),
            h_a=np.asarray(h_a),
            h_b=np.asarray(h_b),
            dyn_a=np.asarray(ab.dyn_a),
            dyn_b=np.asarray(ab.dyn_b),
            conn_a=np.asarray(ab.fg_a.conn),
            conn_b=np.asarray(ab.fg_b.conn),
            node_cell_a=np.asarray(ab.fg_a.node_cell),
            node_cell_b=np.asarray(ab.fg_b.node_cell),
            node_level_a=np.asarray(ab.fg_a.node_level),
            node_level_b=np.asarray(ab.fg_b.node_level),
            lateral_elems_a=np.asarray(ab.fg_a.lateral_elems),
            lateral_elems_b=np.asarray(ab.fg_b.lateral_elems),
            dirichlet_nodes_a=np.asarray(ab.fg_a.dirichlet_nodes),
            dirichlet_nodes_b=np.asarray(ab.fg_b.dirichlet_nodes),
        )
        print(
            f"\nFO cell-mask staircase [{STAIRCASE_BUNDLE}]: band {prb.band.size} cells, probe "
            f"{-prb.eps:+.1f} m, {ab.flips} mask flips, {ab.edges_zeroed} edges newly zeroed, "
            f"elements {ab.n_el[0]} -> {ab.n_el[1]}, nodes {ab.n_nd[0]} -> {ab.n_nd[1]}\n"
            f"  J corners AA {j_aa:.6e}  AB {j_ab:.6e}  BA {j_ba:.6e}  BB {j_bb:.6e}\n"
            f"  total jump {dec.total:.6e} = zeroing {dec.zeroing:.6e} "
            f"({100 * dec.zeroing / dec.total if dec.total else 0:.1f}%) + cull {dec.cull:.6e} "
            f"({100 * dec.cull / dec.total if dec.total else 0:.1f}%) + cross {dec.cross:.6e} "
            f"({100 * dec.cross / dec.total if dec.total else 0:.1f}%)"
        )
        assert abs(dec.total) > 0.0, (
            "the objective does not jump across the crossing at all, so there is no "
            "staircase here to decompose — the fixture or the probe is wrong"
        )
        # The decomposition is EXACT by construction, and that is asserted so a
        # future output-convention change (a `keep` that stops being a terminal
        # edge-space mask) fails here instead of quietly voiding the attribution.
        assert abs((dec.zeroing + dec.cull + dec.cross) - dec.total) <= 1e-9 * abs(dec.total), (
            "the four corners do not reconstruct the total, so `keep` is no longer a "
            "terminal edge-space mask and this 2x2 is not a decomposition"
        )
        # The cull must be the thing that actually happened, or `cull` is mislabelled.
        assert ab.n_el[0] != ab.n_el[1], (
            "the FEM element count did not change across the crossing, so the 'cull' "
            "column is not measuring a cull — the probe flipped edge masks only"
        )
        assert ab.edges_zeroed > 0, (
            "no edge changed keep-state across the crossing, so the 'zeroing' column "
            "is measuring nothing"
        )
        dominant = max(dec.parts, key=lambda k: abs(dec.parts[k]))
        print(
            f"  DOMINANT CONSEQUENCE: {dominant} "
            f"({100 * abs(dec.parts[dominant]) / abs(dec.total):.1f}% of |total|) — this is what "
            "step 2's fraction must address first"
        )
    finally:
        be.close()


def _the_coherent_band_asserted_flotation_inert(
    be: "FOBackend", theta0: dict
) -> types.SimpleNamespace:
    """The coherent dynamic band and its crossing eps, asserted large enough and flotation-inert.

    Args:
        be: The FO backend on the bundle.
        theta0: The base state's fields by name.

    Returns:
        ``band``, ``eps``, ``h0``, by name.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE

    h0 = np.asarray(theta0["thickness"], dtype=np.float64)
    bed = np.asarray(theta0["bedTopography"], dtype=np.float64)
    st = be.static
    _keep0, cell_m0, _sel0 = be.edge_semantics(theta0)
    dyn0 = (np.asarray(cell_m0).astype(np.int64) & MASK_DYNAMIC_ICE) != 0

    lo, hi = STAIRCASE_BAND
    band = np.flatnonzero((h0 > lo) & (h0 < hi) & dyn0)
    assert band.size >= _EXPECT["min_band_cells"], (
        f"{STAIRCASE_BUNDLE}: only {band.size} dynamic cells in the {STAIRCASE_BAND} m band "
        f"(need >= {_EXPECT['min_band_cells']}). Without a coherent set this row "
        "measures a single-cell flip, which the record already records as invisible — the "
        "whole point of rank 2 is that coherent crossings are 1.65x, not that one "
        "cell is"
    )
    # Coverage: the band must be flotation-inert under the probe, or the GLP
    # sub-element staircase contaminates the measurement. Same check the MALI
    # row makes, on this fixture's own densities.
    eps = _EXPECT["cross_eps"]
    rho_i, rho_o = st.params["rho_ice"], st.params["rho_ocean"]
    for s in (eps, -eps):
        f0 = rho_i * h0[band] + rho_o * np.minimum(bed[band] - st.sea_level, 0.0) > 0
        fs = rho_i * (h0[band] + s) + rho_o * np.minimum(bed[band] - st.sea_level, 0.0) > 0
        assert (f0 == fs).all(), (
            "a band cell crosses FLOTATION under the probe, so GLP's sub-element "
            "staircase contaminates this measurement — pick a land-terminating band"
        )
    return types.SimpleNamespace(band=band, eps=eps, h0=h0)


def _the_two_solves_and_the_corner_objective(
    be: "FOBackend", h_a: np.ndarray, h_b: np.ndarray, theta0: dict
) -> types.SimpleNamespace:
    """Solve both states, assert the probe flips the mask, and form the corners' objective ``J``.

    Args:
        be: The FO backend on the bundle.
        h_a: State A's thickness: the bank, above the threshold.
        h_b: State B's thickness: thinned coherently through the threshold.
        theta0: The base state's fields by name.

    Returns:
        ``J``, ``cot``, ``dyn_a``, ``dyn_b``, ``edges_zeroed``, ``fg_a``, ``fg_b``, ``flips``,
        ``keep_a``, ``keep_b``, ``n_el``, ``n_nd``, ``u_a``, ``u_b``, by name.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE

    def solve_at(h: np.ndarray) -> "tuple[np.ndarray, Any, np.ndarray, np.ndarray]":
        u_edge = be.solve({"thickness": h})
        lin = be.lin
        return (
            np.asarray(be.last_u_nodes),
            cast("dict[Any, Any]", lin)["fg"],
            np.asarray(cast("dict[Any, Any]", lin)["keep"]),
            np.asarray(u_edge),
        )

    u_a, fg_a, keep_a, _ = solve_at(h_a)
    u_b, fg_b, keep_b, _ = solve_at(h_b)

    dyn_a = (
        np.asarray(be.edge_semantics({**theta0, "thickness": jnp.asarray(h_a)})[1]).astype(np.int64)
        & MASK_DYNAMIC_ICE
    ) != 0
    dyn_b = (
        np.asarray(be.edge_semantics({**theta0, "thickness": jnp.asarray(h_b)})[1]).astype(np.int64)
        & MASK_DYNAMIC_ICE
    ) != 0
    flips = int((dyn_a != dyn_b).sum())
    assert flips >= _EXPECT["min_flips"], (
        f"the probe flips only {flips} cells out of the dynamic set (need "
        f">= {_EXPECT['min_flips']}). A probe that does not move the mask cannot "
        "see this staircase at all — that is the first fixture's recorded failure "
        "(mismipplus removalberg: probes flip nothing, fd = 0)"
    )
    # The FEM cull really did change shape — the other half of "coherent".
    n_el = (int(fg_a.conn.shape[0]), int(fg_b.conn.shape[0]))
    n_nd = (int(fg_a.coords.shape[0]), int(fg_b.coords.shape[0]))
    edges_zeroed = int((keep_a & ~keep_b).sum())

    rng = np.random.default_rng(2026)
    cot = rng.standard_normal(keep_a.shape)

    def J(un: np.ndarray, fg: object, keep: np.ndarray) -> float:
        return float(
            np.sum(
                cot * np.asarray(be.u_edge_from_nodes(jnp.asarray(un), cast("FemGrid", fg), keep))
            )
        )

    return types.SimpleNamespace(
        J=J,
        cot=cot,
        dyn_a=dyn_a,
        dyn_b=dyn_b,
        edges_zeroed=edges_zeroed,
        fg_a=fg_a,
        fg_b=fg_b,
        flips=flips,
        keep_a=keep_a,
        keep_b=keep_b,
        n_el=n_el,
        n_nd=n_nd,
        u_a=u_a,
        u_b=u_b,
    )


def _the_2x2_decomposition_of_the_corners(
    j_aa: float, j_ab: float, j_ba: float, j_bb: float
) -> types.SimpleNamespace:
    """The 2x2 decomposition of the four corners: zeroing, cull, cross and their total.

    Args:
        j_aa: ``J_AA``: state A's solve through state A's mask.
        j_ab: ``J_AB``: state A's solve through state B's mask.
        j_ba: ``J_BA``: state B's solve through state A's mask.
        j_bb: ``J_BB``: state B's solve through state B's mask.

    Returns:
        ``cross``, ``cull``, ``parts``, ``total``, ``zeroing``, by name.
    """
    zeroing, cull = j_ab - j_aa, j_ba - j_aa
    total = j_bb - j_aa
    cross = total - zeroing - cull
    parts = dict(zeroing=zeroing, cull=cull, cross=cross)
    return types.SimpleNamespace(cross=cross, cull=cull, parts=parts, total=total, zeroing=zeroing)


MALI_BANK: "dict[str, Any]" = dict(
    # MALI's measurement on Albany's adjoint, on the humboldt-3km template, artifact
    # mask_staircase_gate.npz. Transcribed from the artifact and cross-checked
    # against it (see `_crosscheck_bank` below). A hard-coded bank exists so the gate does not
    # depend on `/tmp` surviving a reboot — which means it is a second copy of a measured array, and
    # a second copy needs the comparison that makes it one.
    band_cells=(
        199,
        287,
        341,
        512,
        613,
        866,
        935,
        1138,
        1226,
        1414,
        1444,
        1508,
        1605,
        1677,
        1718,
        1860,
        2031,
    ),
    control_cell=830,
    blind_eps=1.0,
    blind_flips=0,
    blind_ratio=1.00097853,
    cross_eps=10.0,
    cross_flips=11,
    cross_analytic=2.15955159,
    cross_fd=3.56045816,
    cross_ratio=0.60653756,
    control_ratio=0.99756304,
)


_REPRO = dict(
    # Measured at first run and banded with headroom — the convention MALI's banked bands follow.
    # A band cannot be inherited from MALI's measurement here because M is a different statistic in
    # a different (depth-averaged) space; what is inherited is the probe. Measured (artifact
    # fo_mask_staircase_reproduction.npz):
    #   blind (0 flips, eps 1 m)     M = 5.275657e-04
    #   control (0 flips, eps 10 m)  M = 3.417853e-03
    #   cross (11 flips, eps 10 m)   M = 2.641857e+00   -> 5.008e+03x the blind floor
    #   32 newly-zeroed edges carry 77.17% of ||v_fd - v_an||^2
    #   keep frozen: M 2.641857 -> 1.288491, and the residual on the zeroed edges
    #   falls to 0.96% of the total energy
    # Banded with headroom, and tuned to false-alarm rather than false-pass: 1e-2 leaves the worse
    # no-flip probe ~2.9x of room, which is still 264x below the crossing, so the gate's power is
    # untouched.
    noflip_M=1.0e-2,
    cross_M_min=5.0e-1,  # 5.3x below the measurement; MALI's own effect is 1.65x
    min_separation=1.0e2,  # measured 5008x
    min_share_zeroed=0.5,  # measured 0.7717
    nc_min_drop=1.3,  # measured 2.05 — derived below, not fitted
    nc_max_resid_share=0.05,  # measured 0.0096
    n_draws=512,
)


def _crosscheck_bank() -> str:
    """The hard-coded MALI bank vs the artifact it was transcribed from.

    Reported, never skipped-on: the artifact lives under `$JAXMALI_ARTIFACTS_DIR` (default
    `/tmp/...`), which does not survive a reboot, so its absence must not weaken the row. Its
    presence and disagreement, on the other hand, is a transcription error, so when it is there it
    is compared and a mismatch raises.

    Returns:
        The bank's provenance: verified against the artifact where it is present, or the artifact's
        absence and that the hard-coded bank is used unverified.
    """
    d = artifacts_dir()
    path = os.path.join(d, "mask_staircase_gate.npz")
    if not os.path.exists(path):
        return f"absent ({path}) — hard-coded bank used, unverified this run"
    z = np.load(path)
    bad = []
    if not np.array_equal(np.asarray(MALI_BANK["band_cells"]), z["band_cells"]):
        bad.append(f"band_cells {list(MALI_BANK['band_cells'])} vs {z['band_cells'].tolist()}")
    for k_here, k_npz in (
        ("control_cell", "control_cell"),
        ("blind_ratio", "blind_ratio"),
        ("cross_ratio", "cross_ratio"),
        ("cross_analytic", "cross_analytic"),
        ("cross_fd", "cross_fd"),
        ("control_ratio", "control_ratio"),
        ("cross_flips", "cross_flips"),
        ("blind_flips", "blind_flips"),
    ):
        a, b = MALI_BANK[k_here], float(z[k_npz])
        if abs(float(a) - b) > 1e-8 * max(1.0, abs(b)):
            bad.append(f"{k_here} {a} vs {b}")
    assert not bad, (
        "the hard-coded _MALI_BANK DISAGREES with the artifact it was transcribed "
        f"from ({path}): {'; '.join(bad)}. A second copy of a measured array is only "
        "safe while something compares it — this row's first run failed on exactly "
        "such a transcription error"
    )
    return f"VERIFIED against {os.path.basename(path)}"


def check_our_kernel_reproduces_albany_cell_mask_staircase(
    suite_bundle: Callable[[str], str],
) -> None:
    """Our kernel reproduces Albany's cell-mask staircase, asserted.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.solver.fo.head import FOBackend

    bank, exp = MALI_BANK, _REPRO
    bank_provenance = _crosscheck_bank()
    root = suite_bundle(STAIRCASE_BUNDLE)
    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    try:
        state0 = _the_base_state_and_its_edge_semantics(be)
        dirs = _the_shared_probe_against_malis_bank(
            bank, state0.bed, state0.cell_m0, state0.h0, state0.st
        )

        # ---- the solves: 1 base + 2 per probe -------------------------------
        lin0 = _the_base_solve_and_the_tangent_linear_predictions(
            be, dirs.d, dirs.d_ctrl, state0.h0, state0.theta0
        )
        for name, direction, eps, v in (
            ("blind", dirs.d, bank["blind_eps"], lin0.v_an),
            ("cross", dirs.d, bank["cross_eps"], lin0.v_an),
            ("control", dirs.d_ctrl, bank["cross_eps"], lin0.v_an_ctrl),
        ):
            pm = _the_central_pair_of_probe_solves(direction, eps, state0.h0, lin0.solve_at)
            flips = int(
                (lin0.dyn_at(pm.hp) != dirs.dyn0).sum() + (lin0.dyn_at(pm.hm) != dirs.dyn0).sum()
            )
            # The frozen-`keep` arm (the negative control), free: the same node
            # solutions re-mapped through the base mask.
            fz_p = np.asarray(be.u_edge_from_nodes(jnp.asarray(pm.un_p), pm.fg_p, lin0.keep_base))
            fz_m = np.asarray(be.u_edge_from_nodes(jnp.asarray(pm.un_m), pm.fg_m, lin0.keep_base))
            lin0.probes[name] = dict(
                eps=float(eps),
                flips=flips,
                v_an=v,
                v_fd=(pm.up - pm.um) / (2.0 * eps),
                v_fd_frozen=(fz_p - fz_m) / (2.0 * eps),
                keep_plus=pm.keep_p,
                keep_minus=pm.keep_m,
                keep_moved=bool((pm.keep_p != pm.keep_m).any()),
            )

        # ---- the statistic is A vector norm, not A ratio of draws ------------
        # `analytic/fd` over random cotangents is unbounded (measured: |ratio - 1| reaches 4.807e-01
        # on the blind probe, which flips nothing): both arms are linear functionals of `cot`, so
        # their quotient is Cauchy-like and explodes whenever the denominator draw lands near zero —
        # for reasons that have nothing to do with the kernel. A single MALI draw reading 1.00097853
        # is not evidence that the max over 512 draws is small.
        #
        # So the assertion moves to the vectors, which is where the blindness actually lives and is
        # strictly stronger than any scalar draw:
        #
        #     M = || v_fd - v_an || / || v_an ||        (relative, L2 over edges)
        #
        # M is objective-free. M ~ 0 means the realised change and the predicted change agree as
        # FIELDS, which implies agreement for every cotangent; M of order 1 is the staircase. The
        # scalar draws are still computed and banked, but as context, reported and never asserted —
        # exactly the disposition GLP's seed distribution has.
        #
        # And one assertion is vacuous, so it is not made: that MALI's 0.60653756 lies inside our
        # realised ratio range across draws. For two non-parallel vectors `v_an`, `v_fd` the
        # quotient <cot,v_an>/<cot,v_fd> ranges over all of R — choose `cot` near-orthogonal to
        # either — so that bracket is satisfied by construction and cannot FAIL, and an instrument
        # that cannot fail on the defect it targets is not evidence. The exact cross-kernel
        # magnitude needs a shared objective, and that needs MALI forwards at the probe states
        # through the adapter (GLP's shared-direction pattern), not faked here.
        stat = _the_probe_mispredictions_and_the_zeroed_edge_shares(exp, state0.keep0, lin0.probes)

        mali_frac = 1.0 / float(bank["cross_ratio"])

        # ---- artifacts before the asserts -----------------------------------
        bank_staircase_artifact(
            "fo_mask_staircase_reproduction.npz",
            band=dirs.band,
            mali_band=dirs.mali_band,
            band_matches=np.array([dirs.band_matches]),
            control_cell=np.array([dirs.ctrl]),
            control_predicate_ok=np.array([dirs.ctrl_ok]),
            flotation_inert=np.array([dirs.flot_inert]),
            h0=state0.h0,
            bed=state0.bed,
            dyn0=dirs.dyn0,
            keep_base=lin0.keep_base,
            u0_edge=lin0.u0_edge,
            cotangents=stat.cots,
            zeroed_edges=stat.zeroed,
            share_zeroed=np.array([stat.share_zeroed]),
            resid_share_frozen=np.array([stat.resid_share]),
            dv_cross=stat.dv,
            dv_cross_frozen=stat.dv_frozen,
            mali_cross_ratio=np.array([float(bank["cross_ratio"])]),
            mali_realised_fraction=np.array([mali_frac]),
            mali_blind_ratio=np.array([float(bank["blind_ratio"])]),
            mali_control_ratio=np.array([float(bank["control_ratio"])]),
            **{
                f"{n}_{f}": np.asarray(v)
                for n, r in stat.rows.items()
                for f, v in r.items()
                if f != "keep_moved"
            },
            **{f"{n}_v_an": lin0.probes[n]["v_an"] for n in lin0.probes},
            **{f"{n}_v_fd": lin0.probes[n]["v_fd"] for n in lin0.probes},
            **{f"{n}_v_fd_frozen": lin0.probes[n]["v_fd_frozen"] for n in lin0.probes},
        )

        def q(a: np.ndarray) -> str:
            a = np.asarray(a)
            a = a[np.isfinite(a)]
            return (
                f"med {float(np.median(a)):.4f} "
                f"[p05 {float(np.quantile(a, 0.05)):.4f}, p95 {float(np.quantile(a, 0.95)):.4f}]"
            )

        print(
            f"\nFO cell-mask REPRODUCTION [{STAIRCASE_BUNDLE}]: MALI bank {bank_provenance}\n"
            f"  band {dirs.band.size} cells (MALI's banked set: "
            f"{'IDENTICAL' if dirs.band_matches else 'DIFFERS'}), control cell {dirs.ctrl} "
            f"(interior predicate {'ok' if dirs.ctrl_ok else 'FAILS'}), "
            f"flotation-inert {dirs.flot_inert}\n"
            f"  THE STATISTIC: M = ||v_fd - v_an|| / ||v_an||, objective-free\n"
            f"    blind   eps {stat.rows['blind']['eps']:+5.1f} m  flips "
            f"{stat.rows['blind']['flips']:2d}   M {stat.rows['blind']['M']:.6e}\n"
            f"    control eps {stat.rows['control']['eps']:+5.1f} m  flips "
            f"{stat.rows['control']['flips']:2d}   M {stat.rows['control']['M']:.6e}\n"
            f"    cross   eps {stat.rows['cross']['eps']:+5.1f} m  flips "
            f"{stat.rows['cross']['flips']:2d}   M {stat.rows['cross']['M']:.6e}"
            f"   ({stat.rows['cross']['M'] / max(stat.rows['blind']['M'], 1e-300):.3e}x the blind "
            f"floor)\n"
            f"  misprediction localisation: {int(stat.zeroed.sum())} newly-zeroed edges carry "
            f"{100 * stat.share_zeroed:.2f}% of ||v_fd - v_an||^2\n"
            f"  CONTEXT ONLY, never asserted — realised fraction fd/analytic over "
            f"{exp['n_draws']} draws:\n"
            f"    blind   {q(stat.rows['blind']['realised_fraction'])}\n"
            f"    control {q(stat.rows['control']['realised_fraction'])}\n"
            f"    cross   {q(stat.rows['cross']['realised_fraction'])}   "
            f"(MALI's single native draw: {mali_frac:.4f} = 1/{float(bank['cross_ratio']):.6f})\n"
            f"  NC (keep frozen at the base mask, FORWARD-acting): M "
            f"{stat.rows['cross']['M']:.6e} -> {stat.rows['cross']['M_frozen']:.6e} "
            f"(x{stat.rows['cross']['M'] / max(stat.rows['cross']['M_frozen'], 1e-300):.2f}); "
            f"residual energy ON the zeroed edges {100 * stat.resid_share:.2f}% "
            f"(sqrt(1 - share) predicts a ratio of "
            f"{(1.0 - stat.share_zeroed) ** 0.5:.4f}, measured "
            f"{stat.rows['cross']['M_frozen'] / max(stat.rows['cross']['M'], 1e-300):.4f})"
        )

        # ---- (1) the probe is the same probe --------------------------------
        assert dirs.band_matches, (
            f"our {STAIRCASE_BAND} m dynamic band is {dirs.band.tolist()} against MALI's banked "
            f"{dirs.mali_band.tolist()}. The direction `d[band] = -1` IS the probe, so a "
            "different band is a DIFFERENT coherent step and no comparison means "
            "anything. This is the state-elimination step GLP's row does first"
        )
        assert dirs.ctrl_ok, (
            f"MALI's banked control cell {dirs.ctrl} does not satisfy the interior "
            "predicate on our state (dynamic, h >= max(3*hi, 0.5*max h)) — the "
            "shared control probe is invalid and the fixture has drifted"
        )
        assert dirs.flot_inert, (
            "a band cell crosses FLOTATION under the probe, so GLP's sub-element "
            "staircase contaminates this measurement — the same coverage row both "
            "sibling gates assert"
        )

        # ---- (2) coverage: the flip counts, against MALI's own ---------------
        assert stat.rows["blind"]["flips"] == 0, (
            f"the blind probe flips {stat.rows['blind']['flips']} cells; MALI's flips "
            f"{bank['blind_flips']}. A blind probe that crosses the threshold measures "
            "the staircase instead of the baseline, and the row loses its zero point"
        )
        assert stat.rows["cross"]["flips"] >= 5, (
            f"the crossing probe flips only {stat.rows['cross']['flips']} cells against "
            f"MALI's {bank['cross_flips']} — a single-cell flip is what the record records as "
            "INVISIBLE; rank 2's whole content is that COHERENT crossings are 1.65x"
        )
        assert stat.rows["control"]["flips"] == 0, stat.rows["control"]["flips"]

        # ---- (3) the no-flip probes: adjoint == realised, as FIELDS ----------
        # The positive controls. They prove the instrument reads zero where there is
        # no staircase, so the crossing number is the staircase and not an artifact
        # of the FD arm or the tangent-linear.
        for name in ("blind", "control"):
            assert stat.rows[name]["M"] <= exp["noflip_M"], (
                f"the {name} probe flips NOTHING yet its predicted and realised "
                f"changes differ by M = {stat.rows[name]['M']:.3e}, above the floor "
                f"{exp['noflip_M']:.1e}. With no mask flip the tangent-linear IS the "
                "derivative of the forward, so this is an instrument defect — a wrong "
                "linearization point, a non-converged probe solve, or an FD step "
                "outside the central-difference regime — not a finding about masks"
            )

        # ---- (4) the claim: our kernel is blind, and it is not marginal -------
        assert stat.rows["cross"]["M"] >= exp["cross_M_min"], (
            f"our coherent 11-cell crossing mispredicts by only M = "
            f"{stat.rows['cross']['M']:.3e}, below {exp['cross_M_min']:.1e}. The "
            "commitment is that an Albany-faithful kernel REPRODUCES Albany's "
            "blindness — MALI mispredicts this crossing by 1.65x, and a kernel that "
            "does NOT is not faithful to Albany's discretization"
        )
        sep = stat.rows["cross"]["M"] / max(stat.rows["blind"]["M"], 1e-300)
        assert sep >= exp["min_separation"], (
            f"the crossing's misprediction is only {sep:.1f}x the no-flip floor "
            f"(need >= {exp['min_separation']}). Without orders of separation this row "
            "cannot distinguish a staircase from its own numerical floor, which is "
            "the coverage metric this gate is REQUIRED to assert rather than report"
        )

        # ---- (5) the mechanism: the misprediction sits on the zeroed edges ----
        assert stat.zeroed.any(), (
            "no edge was newly zeroed across the crossing, so the 53.7% zeroing half "
            "of the staircase is absent from this probe and the localisation below "
            "would be vacuous"
        )
        assert stat.share_zeroed >= exp["min_share_zeroed"], (
            f"only {100 * stat.share_zeroed:.2f}% of the misprediction's energy sits on the "
            f"{int(stat.zeroed.sum())} newly-zeroed edges (need >= "
            f"{100 * exp['min_share_zeroed']:.0f}%). The record attributes 53.7% of the "
            "jump to edge zeroing, so the field-level misprediction must be "
            "CONCENTRATED there — if it is not, this row measures a different "
            "mechanism than the one it names, and no MALI-side scalar could tell us"
        )

        # ---- (6) the negative control, forward-acting, injection asserted ----
        assert lin0.probes["cross"]["keep_moved"], (
            "NC did not APPLY: `keep` is IDENTICAL at the two crossing states, so "
            "freezing it changes nothing and its verdict carries no information. An "
            "NC that did not apply looks exactly like an NC that did not fire"
        )
        assert stat.rows["cross"]["M_frozen"] < stat.rows["cross"]["M"] / exp["nc_min_drop"], (
            f"freezing `keep` at the base mask — which severs the ZEROING half of the "
            f"staircase IN THE FORWARD, leaving both node solutions exactly as solved "
            f"— moved M only {stat.rows['cross']['M']:.3e} -> "
            f"{stat.rows['cross']['M_frozen']:.3e} (need a factor >= {exp['nc_min_drop']}). "
            "Removing a half that the record prices at 53.7% of the jump MUST collapse the "
            "misprediction. A control acting only on the ADJOINT arm would leave the "
            "realised change untouched and could pass a gate whose whole content is "
            "the FORWARD's blindness — which is why this one acts on the forward"
        )
        # And the factor is derived, not fitted — which is what makes this an
        # instrument rather than a recorded number. Off the zeroed set
        # `v_fd_frozen == v_fd` identically (the mask does not move there), so
        #     ||dv_frozen||^2 = (1 - share_zeroed)*||dv||^2 + ||dv_frozen[zeroed]||^2
        # and the only free term is the last one. Measured, it is 0.96% of the total:
        # once the mask stops moving, the adjoint's prediction on the very edges that
        # were flipping becomes accurate. That is the mechanism stated as a number,
        # and it is why the nc's factor is ~2.05 rather than the ~5 a first guess
        # expects — the remaining 1.288 is the cull half, which freezing `keep`
        # cannot touch and no edge-space control could.
        assert stat.resid_share <= exp["nc_max_resid_share"], (
            f"with `keep` frozen the newly-zeroed edges still carry "
            f"{100 * stat.resid_share:.2f}% of the total misprediction energy (need <= "
            f"{100 * exp['nc_max_resid_share']:.0f}%). The NC is supposed to isolate "
            "the zeroing mechanism: if misprediction REMAINS on those edges after the "
            "mask is held fixed, then their misprediction was not the mask's doing and "
            "the localisation above is attributing it to the wrong cause"
        )
        print(
            f"  NC FIRED, and its factor is DERIVED: sqrt(1 - {stat.share_zeroed:.4f}) = "
            f"{(1.0 - stat.share_zeroed) ** 0.5:.4f} vs measured "
            f"{stat.rows['cross']['M_frozen'] / stat.rows['cross']['M']:.4f}; the residual on the "
            f"zeroed edges is {100 * stat.resid_share:.2f}% of total energy. The 1.288 that "
            "REMAINS is the cull half, which no edge-space control can reach"
        )
    finally:
        be.close()


def _the_base_state_and_its_edge_semantics(be: "FOBackend") -> types.SimpleNamespace:
    """The base state's fields, thickness, bed and statics, and its keep and cell masks.

    Args:
        be: The FO backend on the bundle.

    Returns:
        ``bed``, ``cell_m0``, ``h0``, ``keep0``, ``st``, ``theta0``, by name.
    """
    theta0 = be.theta(None)
    h0 = np.asarray(theta0["thickness"], dtype=np.float64)
    bed = np.asarray(theta0["bedTopography"], dtype=np.float64)
    st = be.static
    keep0, cell_m0, _sel0 = be.edge_semantics(theta0)
    keep0 = np.asarray(keep0)
    return types.SimpleNamespace(bed=bed, cell_m0=cell_m0, h0=h0, keep0=keep0, st=st, theta0=theta0)


def _the_shared_probe_against_malis_bank(
    bank: dict, bed: np.ndarray, cell_m0: np.ndarray | jax.Array, h0: np.ndarray, st: "FOStatic"
) -> types.SimpleNamespace:
    """Our band and control cell against MALI's bank, the directions, and flotation inertness.

    Args:
        bank: MALI's bank (`MALI_BANK`): its band cells, control cell and crossing eps.
        bed: The base bed topography.
        cell_m0: The base state's cell mask.
        h0: The base thickness.
        st: The backend's statics: the densities, the sea level and the mask adjacency.

    Returns:
        ``band``, ``band_matches``, ``ctrl``, ``ctrl_ok``, ``d``, ``d_ctrl``, ``dyn0``,
        ``flot_inert``, ``mali_band``, by name.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE

    dyn0 = (np.asarray(cell_m0).astype(np.int64) & MASK_DYNAMIC_ICE) != 0

    lo, hi = STAIRCASE_BAND
    band = np.flatnonzero((h0 > lo) & (h0 < hi) & dyn0)

    # ---- the shared probe, asserted rather than assumed -----------------
    mali_band = np.asarray(bank["band_cells"], dtype=np.int64)
    band_matches = band.size == mali_band.size and bool((band == mali_band).all())
    ctrl = int(bank["control_cell"])
    # The interior predicate MALI's control cell was chosen by, on our state.
    ctrl_ok = bool(dyn0[ctrl] and h0[ctrl] >= max(3.0 * hi, 0.5 * float(h0.max())))

    d = np.zeros_like(h0)
    d[band] = -1.0  # coherent thinning — MALI's own direction, verbatim
    d_ctrl = np.zeros_like(h0)
    d_ctrl[ctrl] = 1.0

    # ---- the flotation-inertness coverage row, same as both siblings -----
    rho_i, rho_o = st.params["rho_ice"], st.params["rho_ocean"]
    flot_inert = True
    for s in (bank["cross_eps"], -bank["cross_eps"]):
        f0 = rho_i * h0[band] + rho_o * np.minimum(bed[band] - st.sea_level, 0.0) > 0
        fs = rho_i * (h0[band] + s) + rho_o * np.minimum(bed[band] - st.sea_level, 0.0) > 0
        flot_inert = flot_inert and bool((f0 == fs).all())
    return types.SimpleNamespace(
        band=band,
        band_matches=band_matches,
        ctrl=ctrl,
        ctrl_ok=ctrl_ok,
        d=d,
        d_ctrl=d_ctrl,
        dyn0=dyn0,
        flot_inert=flot_inert,
        mali_band=mali_band,
    )


def _the_base_solve_and_the_tangent_linear_predictions(
    be: "FOBackend", d: np.ndarray, d_ctrl: np.ndarray, h0: np.ndarray, theta0: dict
) -> types.SimpleNamespace:
    """The base solve's velocity and keep, the solve and mask readers, and the two tangents.

    Args:
        be: The FO backend on the bundle.
        d: The band probe's direction: -1 on the band.
        d_ctrl: The control probe's direction: 1 at the control cell.
        h0: The base thickness.
        theta0: The base state's fields by name.

    Returns:
        ``dyn_at``, ``keep_base``, ``probes``, ``solve_at``, ``u0_edge``, ``v_an``, ``v_an_ctrl``,
        by name.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE

    def solve_at(h: np.ndarray) -> tuple[np.ndarray, np.ndarray, object, np.ndarray]:
        u_edge = np.asarray(be.solve({"thickness": h}))
        lin = be.lin
        return (
            u_edge,
            np.asarray(be.last_u_nodes),
            cast("dict[Any, Any]", lin)["fg"],
            np.asarray(cast("dict[Any, Any]", lin)["keep"]),
        )

    u0_edge, _u0_nodes, _fg0, keep_base = solve_at(h0)

    def dyn_at(h: np.ndarray) -> np.ndarray:
        cm = be.edge_semantics({**theta0, "thickness": jnp.asarray(h)})[1]
        return (np.asarray(cm).astype(np.int64) & MASK_DYNAMIC_ICE) != 0

    # analytic is EPS-independent for a fixed direction — MALI's own bank shows
    # it (blind_analytic == cross_analytic == 2.15955159), so one tangent-linear
    # solve serves both band probes.
    v_an = np.asarray(be.tangent({"thickness": d}, fields={"thickness": h0}))
    v_an_ctrl = np.asarray(be.tangent({"thickness": d_ctrl}, fields={"thickness": h0}))

    probes: dict[Any, Any] = {}
    return types.SimpleNamespace(
        dyn_at=dyn_at,
        keep_base=keep_base,
        probes=probes,
        solve_at=solve_at,
        u0_edge=u0_edge,
        v_an=v_an,
        v_an_ctrl=v_an_ctrl,
    )


def _the_central_pair_of_probe_solves(
    direction: np.ndarray,
    eps: float,
    h0: np.ndarray,
    solve_at: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, object, np.ndarray]],
) -> types.SimpleNamespace:
    """Solve at ``h0 +/- eps * direction``: each side's edge velocity, nodes, grid and keep.

    Args:
        direction: The probe's direction over the cells.
        eps: The probe's step, in m of ice.
        h0: The base thickness.
        solve_at: The solve at a thickness: its edge velocity, node solution, grid and keep.

    Returns:
        ``fg_m``, ``fg_p``, ``hm``, ``hp``, ``keep_m``, ``keep_p``, ``um``, ``un_m``, ``un_p``,
        ``up``, by name.
    """
    hp, hm = h0 + eps * direction, h0 - eps * direction
    up, un_p, fg_p, keep_p = solve_at(hp)
    um, un_m, fg_m, keep_m = solve_at(hm)
    return types.SimpleNamespace(
        fg_m=fg_m,
        fg_p=fg_p,
        hm=hm,
        hp=hp,
        keep_m=keep_m,
        keep_p=keep_p,
        um=um,
        un_m=un_m,
        un_p=un_p,
        up=up,
    )


def _the_probe_mispredictions_and_the_zeroed_edge_shares(
    exp: dict, keep0: np.ndarray, probes: dict
) -> types.SimpleNamespace:
    """Each probe's M and realised fractions over the draws, and the zeroed edges' energy shares.

    Args:
        exp: The reproduction row's bands and draw count (`_REPRO`).
        keep0: The base state's keep mask, which sizes each cotangent draw.
        probes: Each probe's eps, flips, predicted and realised changes and keeps, by name.

    Returns:
        ``cots``, ``dv``, ``dv_frozen``, ``resid_share``, ``rows``, ``share_zeroed``, ``zeroed``, by
        name.
    """

    def mis(p: dict) -> float:
        an, fd = p["v_an"], p["v_fd"]
        return float(np.linalg.norm(fd - an) / np.linalg.norm(an))

    def mis_frozen(p: dict) -> float:
        an, fdz = p["v_an"], p["v_fd_frozen"]
        return float(np.linalg.norm(fdz - an) / np.linalg.norm(an))

    rng = np.random.default_rng(37)  # MALI's measurement's own seed
    cots = rng.standard_normal((exp["n_draws"], keep0.size))
    rows = {}
    for name, p in probes.items():
        an, fd = cots @ p["v_an"], cots @ p["v_fd"]
        fdz = cots @ p["v_fd_frozen"]
        with np.errstate(divide="ignore", invalid="ignore"):
            # `fd/analytic` — the realised fraction, the bounded orientation the sibling gate
            # settled on. MALI's banked 0.60653756 is the reciprocal form, so
            # 1/0.60653756 = 1.6487 is the "1.65x" the messages print.
            frac = fd / an
            frac_frozen = fdz / an
        rows[name] = dict(
            M=mis(p),
            M_frozen=mis_frozen(p),
            realised_fraction=frac,
            realised_fraction_frozen=frac_frozen,
            analytic=an,
            fd=fd,
            flips=p["flips"],
            eps=p["eps"],
            keep_moved=p["keep_moved"],
        )

    # Where the misprediction lives: the edges whose terminal `keep` flipped.
    # This is the mechanism claim, and no MALI-side instrument can make it —
    # `mask_staircase_gate.npz` holds scalars only.
    cross_p = probes["cross"]
    dv = cross_p["v_fd"] - cross_p["v_an"]
    # d = -1 over the band, so `+eps*d` is the thinned state: an edge that
    # leaves the dynamic set is live at -eps and zeroed at +eps.
    #
    # Why this counts 32 edges while the decomposition row ABOVE counts 28, and
    # it is not a disagreement: that row is one-sided (base -> base + eps*d, a
    # 10 m thinning) while this is the central-difference pair (base - eps*d ->
    # base + eps*d, a 20 m span). A wider span crosses the 10 m threshold in more
    # cells, so 32 >= 28 is required, not surprising. Stated here so the two
    # numbers are never read as a contradiction and re-investigated.
    zeroed = np.asarray(cross_p["keep_minus"]) & ~np.asarray(cross_p["keep_plus"])
    dv_frozen = cross_p["v_fd_frozen"] - cross_p["v_an"]
    e_tot = float(np.linalg.norm(dv) ** 2)
    share_zeroed = float(np.linalg.norm(dv[zeroed]) ** 2 / e_tot) if e_tot > 0 else 0.0
    # With the mask frozen, how much misprediction is left on those same edges?
    # Off the zeroed set `v_fd_frozen == v_fd` by construction (the mask is
    # unchanged there), so this term is the whole non-structural content of the
    # nc: it says the adjoint's prediction on the flipping edges becomes
    # accurate once the mask stops moving, which is the mechanism claim.
    resid_share = float(np.linalg.norm(dv_frozen[zeroed]) ** 2 / e_tot) if e_tot > 0 else 0.0
    return types.SimpleNamespace(
        cots=cots,
        dv=dv,
        dv_frozen=dv_frozen,
        resid_share=resid_share,
        rows=rows,
        share_zeroed=share_zeroed,
        zeroed=zeroed,
    )


_HARD_M = 2.641857e00


_HARD_SHARE_ZEROED = 0.7717


EDGE_PROBE = dict(
    # the 2x2 decomposition's arithmetic: recovering only the zeroing term moves the prediction by
    # ~53.7 % of the missing jump.
    zeroing_share=0.537,
    # The acceptance band the variant must eventually meet, MALI's |ratio - 1| <= 0.05. Stated
    # here so this row's pass is not misread: the edge half alone cannot reach it.
    acceptance_band=0.05,
    # The BAND is derived, not picked. If the ramp removes exactly the share `s` of the
    # misprediction energy that the 2x2 decomposition attributes to edge zeroing, then
    #     M_soft^2 / M_hard^2 = 1 - s      =>   reduction = 1 / sqrt(1 - s)
    # so s = 0.537 predicts x1.470. The x1.441 measured on this statistic is WITHDRAWN: it is
    # inadmissible for blindness form (the edge-half row's docstring). A picked floor
    # (`reduction >= 1.5`) sits ABOVE the derived value and fails on a correct result: the failure
    # mode a picked threshold has and a derived one does not.
    energy_tol=0.10,
    # Not the comparator, and stated so it is not cited as one: the reproduction row's 77.17 % is
    # the share of misprediction energy located on the newly-zeroed edges, which is larger than the
    # share the ramp can predict — it makes those edges' response differentiable without removing
    # the cull's contribution to the same edges. Two different quantities; 53.7 % is the one
    # `zeroing_share` holds.
)


FULL_VARIANT = dict(
    # the banked 0-solve prediction (a floor under its named-conservative assumptions) and the
    # current measurement (a ratchet: M may not regress). The sequence is the finding: before the
    # rank-6 smoothing the variant read share 0.803883 / M 0.803521 with 4 edges (13.9 % of realised
    # energy) carrying a derivative of exactly zero; the smooth uphill fraction emptied the severed
    # set — every one of the 4 now carries the correct sign — and M fell to 0.769915. Share fell to
    # 0.756257 in the same move (the smoothing perturbs other margin edges' keep), which is why M —
    # the standing vector-norm statistic — and not share is the ratcheted quantity.
    predicted_share_floor=0.557091,
    measured_share=0.756257,
    measured_M=0.769915,
    hard_share=0.049459,
    uphill4_energy=0.1221,  # was 0.1393 severed; now live, tangent-vs-secant class
)
