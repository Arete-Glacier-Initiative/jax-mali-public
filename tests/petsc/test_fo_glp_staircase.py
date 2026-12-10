"""Does our own kernel reproduce Albany's GLP staircase?

An Albany-faithful kernel is supposed to reproduce Albany's blindness, and failing to would mean our
kernel is not faithful: **this module asserts that it does**.

Why no other instrument supplies this: entry identity compares F and J at one state, and the FD
gates refuse flip-crossing steps by design. A staircase is a property across a coherent step, so it
is invisible to both by construction.

Probe design: direction ``d = sign(g)`` over the grounding-line set, three probes (blind / disagree
/ interior control), and its non-negotiable coverage rows — cell+vertex mask stability per probe,
and an interior control at the same epsilon.

The comparison is exact once the objective is shared, taken in the order state, objective, kernel.

1. State: ``assemblytruth_mismip8km``'s thickness is bitwise equal to
   ``mismipplus_8000m_spin_up_gl``'s (max|d| 0.0, 1105 cells, 80 GL cells both), so the FO row runs
   at the spun-up state MALI's banked gradient was taken at.
2. Objective: a native ``(n_edges, n_if)`` cotangent and a protocol ``(n_edges,)`` draw give
   different ``g``, hence different ``d = sign(g)`` and coherent directions, and a staircase
   magnitude is direction-dependent. So both run at the adjoint bank's shared protocol cotangent,
   the direction taken from MALI's own banked gradient:

       coherent 1 m GL step      analytic            fd                 fd/analytic
       MALI                      +1.613072913e+02    -3.442507380e+01   -0.213413005
       ours                      +1.613072917e+02    -3.442508450e+01   -0.213413071
       relative difference        2.76e-09            3.11e-07

3. Kernel: no defect. **The two kernels are blind in exactly the same way to seven digits, sign
   reversal included.** So this gate asserts the shared-objective comparison, which is exact, rather
   than comparing distributions drawn from different objectives.

And the headline is a sign reversal, on both kernels. ``analytic = g.d`` with ``d = sign(g)`` over
the GL set is ``sum |g_i| > 0`` by construction — asserted — so ``fd < 0`` means stepping 1 m along
the gradient moved the objective the wrong way. Both kernels do it here. That is a line-search
failure, and it is a stronger statement than a magnitude ratio.

Negative control, and it must move `fd` — not merely `analytic`. Removing the boolean GLP switch in
``assembly.py`` makes the kernel smooth: the coherent step then produces the change the gradient
predicts, so `fd` moves to match `analytic`, the realised fraction goes to ~1.0, and the
cross-kernel row fails. A control that perturbed only the adjoint arm would leave `fd` untouched and
could pass a gate whose whole content is the `fd` agreement — so the control is chosen to act on the
forward, which is what this row asserts about.

Context, reported not asserted (``fo_glp_staircase_seed_distribution.npz``): over 12 protocol
cotangent draws at this state, mask-stable throughout, ``fd/analytic`` runs min -0.502525 / median
0.107598 / max +0.578684 with sign reversals on 3 of 12. The spread is why a single draw cannot be
compared across kernels, and why the shared-objective row above is the one that carries the claim.

Why ``fd/analytic`` and not ``analytic/fd``. ``analytic`` is epsilon-independent and nonzero, so all
instability is in ``fd``: once the staircase eats the coherent change ``fd`` approaches zero and
``analytic/fd`` explodes (one draw reads 56780; 3 of 12 fall outside a (1.5, 5.0) band for reasons
that have nothing to do with the kernel). ``fd/analytic`` is bounded and keeps its meaning: the
fraction of the predicted change that actually happened.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.solver.fo.head import FOBackend

pytestmark = [pytest.mark.petsc, pytest.mark.gradient]
pytest.importorskip("petsc4py")

# Registry-parameterized: a variant whose acceptance is measured on one state is not accepted.
#
# The predicate, physically: a GLP staircase needs grounding-line cells. dome2km is all-grounded and
# shelf_carved is all-floating, so the probe would be vacuous on both — `min_gl_cells` is the
# assertion that says so rather than a comment. The candidate set is derived from the registry; a
# new assemblytruth bundle joins the sweep by being registered, and the gate reports which bundles
# it ran and which it skipped, with the reason (filtered probes are findings).
#
# What is owed per bundle, and it splits in two:
# * `mali_realised` is a MALI-side container measurement (MALI's own realised step at the shared
#   direction). Banked for mismip8km alone; a bundle without one cannot run the cross-kernel row and
#   says so.
# * the structural rows (GL count, mask stability, `analytic > 0` by construction, the sign of `fd`,
#   the interior control) need no MALI number and run on every candidate that has a banked
#   cotangent. The acceptance row is FO-vs-FO (our smooth kernel against our hard kernel on the same
#   probe), so it needs no MALI target either, and the parameterized set carries multi-fixture
#   acceptance without new MALI runs.
_GL_CANDIDATE_PREDICATE = "assemblytruth bundle with grounding-line cells and a banked cotangent"


def _candidate_bundles() -> list[str]:
    from jaxmali.reference import REGISTRY

    return sorted(n for n in REGISTRY if n.startswith("assemblytruth_"))


# MALI's realised step at the shared direction, per bundle. A bundle absent from
# this map runs the structural rows only, and the gate names the missing
# measurement rather than quietly reducing its own coverage.
_MALI_REALISED = {
    # measured, mali_glp_shared_direction.npz
    "assemblytruth_mismip8km": -0.213413005,
    # measured in-container (2 MALI forwards + the banked adjoint; banked at
    # $JAXMALI_RUNS_DIR/mali_glp_shared_direction_assemblytruth_stiffness8km.json). This is what
    # makes the fidelity claim two-fixture. MALI's own fd there is -70.846523240 against FO's
    # -70.847 from the structural run, agreement to ~7e-6 on a second, independent state. The
    # authoring
    # reproduced the banked u_edge from the banked u_native through the adapter (rel 2.14e-16)
    # before trusting the convention: the cotangent dotted against a flattened native layered field
    # gives a plausible-looking 1.3e-05.
    "assemblytruth_stiffness8km": -0.355574249,
}

_EXPECT = dict(
    # The shared objective: the adjoint bank's own protocol cotangent, where our
    # gradient and MALI's agree to 3.0e-08 on this mesh (the cross gate).
    blind_eps=0.25,
    blind_band=5.0e-3,
    disagree_eps=1.0,
    cross_kernel_band=1.0e-5,
    control_band=2.0e-2,
    min_gl_cells=10,
)


@pytest.mark.parametrize("bundle", _candidate_bundles())
def test_our_kernel_reproduces_albany_glp_staircase(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """Check our kernel reproduces Albany's grounding-line staircase in the gradient.

    On the bundle the adjoint gradient agrees with MALI's, the coherent grounding-line direction's
    finite difference disagrees with it as Albany's does, and the interior control and the blind
    step agree; the masks stay put across each probe.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle.
    """
    from jaxmali.solver.fo.head import FOBackend

    exp = _EXPECT
    mali_realised = _MALI_REALISED.get(bundle)
    root = suite_bundle(bundle)
    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    try:
        geo = _fixture_state(be)
        cells = _grounding_line_cells(geo)

        # Bfs hop distance to the GL set — control-cell selection and the report.
        dist = _distance_to_grounding_line(cells, geo)

        masks = _mask_census(bundle, cells, exp, geo)

        grad = _gradient_against_mali(be, bundle, root)

        # The direction comes from MALI'S gradient, not ours, so the step is
        # identical by construction and cannot be the source of a difference.
        probe = _probe_directions(be, cells, dist, geo, grad)

        rows = _staircase_rows(exp, geo, grad, masks, probe)
    finally:
        be.close()

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        # Keyed by bundle: a fixed name would keep only the sweep's last bundle
        os.path.join(art, f"fo_glp_staircase_gate_{bundle}.npz"),
        **{f"{k}_{f}": v for k, r in rows.items() for f, v in r.items()},
        mali_realised=(np.nan if mali_realised is None else mali_realised),
        gradient_rel=grad.grad_rel,
        control_cell=probe.ctrl,
        n_gl=cells.gl.size,
    )
    print(
        f"\nFO GLP staircase (SHARED objective, direction from MALI's g): "
        f"blind {rows['blind']['realised']:.6f}; disagree {rows['disagree']['realised']:.9f} "
        f"vs MALI {'UNBANKED' if mali_realised is None else format(mali_realised, '.9f')}; "
        f"control {rows['control']['realised']:.6f}; "
        f"grad agreement {grad.grad_rel:.3e}; {cells.gl.size} GL cells [{bundle}]"
    )

    # Coverage first — filtered probes are findings, so instability is named.
    # (the GL-count predicate already ran, pre-solve, as the cheap discriminator)
    unstable = [k for k, r in rows.items() if not r["mask_stable"]]
    assert not unstable, (
        f"probes {unstable} flipped a cell/vertex mask — those measure the guarded flip, not "
        "the sub-element staircase, so the row is the wrong instrument for them"
    )
    assert abs(rows["control"]["realised"] - 1.0) <= exp["control_band"], (
        f"interior control realised {rows['control']['realised']:.4f} — generic FD trouble, "
        "not the staircase"
    )
    # The shared objective is only shared if the gradients agree.
    assert grad.grad_rel < 1.0e-6, (
        f"our gradient differs from MALI's banked one by {grad.grad_rel:.3e} at the SHARED "
        "cotangent, so the direction and `analytic` are not actually common and the "
        "cross-kernel comparison below is not controlled"
    )
    # Structural: analytic = g.d with d = sign(g) is sum|g| > 0, which is what
    # makes a negative fd mean "the objective moved against the gradient".
    assert rows["disagree"]["analytic"] > 0, (
        "analytic = g.d is not positive, so d != sign(g) and a negative fd no longer means a "
        "sign reversal — the headline claim would be unsupported"
    )

    # (1) below the onset the adjoint is exact.
    assert abs(rows["blind"]["realised"] - 1.0) <= exp["blind_band"], rows["blind"]
    # (2) the sign reversal, reproduced: stepping 1 m along the gradient moves the
    # objective the wrong way. This is the optimizer consequence, and MALI does it
    # too at this direction.
    assert rows["disagree"]["fd"] < 0.0, (
        f"fd = {rows['disagree']['fd']:.6e} is positive at the coherent 1 m step while MALI's "
        "is negative at the SAME objective and direction — we are not reproducing the sign "
        "reversal, which is the line-search failure the staircase causes"
    )
    # (3) the exact cross-kernel row — the probe that matters, not the blind step
    # where both kernels are trivially exact. A kernel smoother than Albany's
    # fails here; so does one blind in a different way.
    if mali_realised is None:
        # Named, not silently reduced coverage: the structural rows above all ran
        # and passed on this bundle; the cross-kernel row cannot, because MALI's
        # own realised step at the shared direction is a container measurement that
        # has not been banked here. What is owed is one MALI-side run per bundle,
        # not a code change.
        pytest.skip(
            f"{bundle}: structural rows PASSED (GL {cells.gl.size} cells, masks stable, "
            f"analytic>0, blind {rows['blind']['realised']:.6f}, control "
            f"{rows['control']['realised']:.6f}, fd {rows['disagree']['fd']:.4e}); "
            "cross-kernel row needs a banked mali_realised for this bundle "
            "(_MALI_REALISED) — one MALI-side container run, then it is asserted"
        )
    gap = abs(rows["disagree"]["realised"] - mali_realised)
    assert gap <= exp["cross_kernel_band"], (
        f"our realised fraction {rows['disagree']['realised']:.9f} vs MALI's "
        f"{mali_realised:.9f} at the SAME objective, state and direction — gap "
        f"{gap:.3e} exceeds {exp['cross_kernel_band']:.0e}. The two kernels are supposed to be "
        "blind in the SAME way; measured 3.11e-07 on fd when this landed."
    )


def _staircase_rows(
    exp: dict,
    geo: types.SimpleNamespace,
    grad: types.SimpleNamespace,
    masks: types.SimpleNamespace,
    probe: types.SimpleNamespace,
) -> "dict[str, dict[str, Any]]":
    """Measure the realised-to-analytic ratio of each probe direction and step.

    Args:
        exp: The expected bands (`_EXPECT`).
        geo: What :func:`_fixture_state` hands on.
        grad: What :func:`_gradient_against_mali` hands on.
        masks: What :func:`_mask_census` hands on.
        probe: What :func:`_probe_directions` hands on.

    Returns:
        ``rows``.
    """
    rows = {}
    for name, direction, eps in (
        ("blind", probe.d_gl, exp["blind_eps"]),
        ("disagree", probe.d_gl, exp["disagree_eps"]),
        ("control", probe.d_ctrl, exp["disagree_eps"]),
    ):
        hp, hm = geo.h0 + eps * direction, geo.h0 - eps * direction
        stable = masks.mask_key(hp) == masks.key0 and masks.mask_key(hm) == masks.key0
        fd = (probe.objective(hp) - probe.objective(hm)) / (2 * eps)
        analytic = float(np.dot(grad.g, direction))
        rows[name] = dict(
            eps=eps,
            fd=fd,
            analytic=analytic,
            realised=fd / analytic,
            ratio=analytic / fd,
            mask_stable=bool(stable),
        )
    return rows


def _probe_directions(
    be: "FOBackend",
    cells: types.SimpleNamespace,
    dist: np.ndarray,
    geo: types.SimpleNamespace,
    grad: types.SimpleNamespace,
) -> types.SimpleNamespace:
    """Build the coherent grounding-line direction, the interior control and the objective.

    Args:
        be: The FO backend on the bundle.
        cells: What :func:`_grounding_line_cells` hands on.
        dist: Each cell's hops to the grounding line.
        geo: What :func:`_fixture_state` hands on.
        grad: What :func:`_gradient_against_mali` hands on.

    Returns:
        ``ctrl``, ``d_ctrl``, ``d_gl``, ``objective``, by name.
    """
    d_gl = np.zeros_like(geo.h0)
    d_gl[cells.gl] = np.sign(grad.g_mali[cells.gl])
    interior = np.flatnonzero(cells.dyn & (dist >= 4))
    ctrl = int(interior[np.argmax(np.abs(grad.g[interior]))])
    d_ctrl = np.zeros_like(geo.h0)
    # A coherent interior step, not one cell: the control must differ from the
    # GL probe in one variable (location), not two. The single-cell form read
    # 0.974 purely from FD signal-to-noise, which a widened band would have
    # hidden.
    d_ctrl[interior] = np.sign(grad.g[interior])

    def objective(h: np.ndarray) -> float:
        return float(np.sum(grad.cot * np.asarray(be.solve({"thickness": h}, seed=grad.seed))))

    return types.SimpleNamespace(ctrl=ctrl, d_ctrl=d_ctrl, d_gl=d_gl, objective=objective)


def _gradient_against_mali(be: "FOBackend", bundle: str, root: str) -> types.SimpleNamespace:
    """Converge the forward and compare its adjoint gradient with MALI's.

    Args:
        be: The FO backend on the bundle.
        bundle: The bundle.
        root: The bundle's directory.

    Returns:
        ``cot``, ``g``, ``g_mali``, ``grad_rel``, ``seed``, by name.
    """
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip(f"{bundle}: no adjoint reference banked — no shared objective")
    ref = np.load(ref_path)
    cot = ref["cotangent"]  # The shared objective
    g_mali = np.asarray(ref["dgdp_thickness"])  # MALI's own gradient at it

    be.solve({})  # converge and bank the linearization
    seed = be.last_seed
    g = np.asarray(
        cast("dict[str, np.ndarray]", be.adjoint(cot, wrt=("thickness",), fields=None, guess=seed))[
            "thickness"
        ]
    )
    grad_rel = float(np.abs(g - g_mali).max() / max(np.abs(g_mali).max(), 1e-300))
    return types.SimpleNamespace(cot=cot, g=g, g_mali=g_mali, grad_rel=grad_rel, seed=seed)


def _mask_census(
    bundle: str, cells: types.SimpleNamespace, exp: dict, geo: types.SimpleNamespace
) -> types.SimpleNamespace:
    """Build the mask fingerprint and refuse a fixture with too few grounding-line cells.

    Args:
        bundle: The bundle.
        cells: What :func:`_grounding_line_cells` hands on.
        exp: The expected bands (`_EXPECT`).
        geo: What :func:`_fixture_state` hands on.

    Returns:
        ``key0``, ``mask_key``, by name.
    """
    from jaxmali.parameterizations.extent import mali_masks

    def mask_key(h: np.ndarray) -> bytes:
        cm, vm, _ = mali_masks(geo.adj, h, geo.bed, **geo.rho)
        return np.asarray(cm).tobytes() + np.asarray(vm).tobytes()

    key0 = mask_key(geo.h0)

    # Fixture relevance, and it is the cheap discriminator (masks only, no solve): a GLP
    # staircase needs a grounding-line set. Measured across the candidates: dome2km has 1 GL
    # cell (all-grounded by construction) and humboldt3km has 6 with an interior control reading
    # 1.777, so on both the probe measures nothing about the sub-element staircase. That is a
    # fixture fact, not a failing gate (where a gate cannot be met, the fixture or the criterion
    # is wrong), so it skips with the count reported, and the sweep's own non-vacuity is
    # asserted separately below, which is what stops this skip from hollowing out the gate.
    if cells.gl.size < exp["min_gl_cells"]:
        pytest.skip(
            f"{bundle}: {cells.gl.size} grounding-line cells < {exp['min_gl_cells']} — "
            f"no GL SET to step coherently, so this probe is vacuous here "
            f"({_GL_CANDIDATE_PREDICATE}). Reported, not silently dropped."
        )
    return types.SimpleNamespace(key0=key0, mask_key=mask_key)


def _distance_to_grounding_line(
    cells: types.SimpleNamespace, geo: types.SimpleNamespace
) -> np.ndarray:
    """Count each cell's hops to the grounding line, up to 30.

    Args:
        cells: What :func:`_grounding_line_cells` hands on.
        geo: What :func:`_fixture_state` hands on.

    Returns:
        ``dist``.
    """
    n = geo.adj.n_cells
    dist = np.full(n, 99, int)
    dist[cells.gl] = 0
    coc = np.asarray(geo.adj.cells_on_cell)
    frontier, d = cells.gl, 0
    while frontier.size and d < 30:
        d += 1
        nb = np.unique(coc[frontier])
        nb = nb[nb < n]
        newly = nb[dist[nb] > d]
        dist[newly] = d
        frontier = newly
    return dist


def _grounding_line_cells(geo: types.SimpleNamespace) -> types.SimpleNamespace:
    """Read the grounding-line and dynamic-ice cells of MALI's masks.

    Args:
        geo: What :func:`_fixture_state` hands on.

    Returns:
        ``dyn``, ``gl``, by name.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, MASK_GROUNDING_LINE, mali_masks

    cm0, vm0, _ = mali_masks(geo.adj, geo.h0, geo.bed, **geo.rho)
    cmi = np.asarray(cm0).astype(np.int64)
    gl = np.flatnonzero((cmi & MASK_GROUNDING_LINE) != 0)
    dyn = (cmi & MASK_DYNAMIC_ICE) != 0
    return types.SimpleNamespace(dyn=dyn, gl=gl)


def _fixture_state(be: "FOBackend") -> types.SimpleNamespace:
    """Read the fixture's thickness, bed, adjacency and densities.

    Args:
        be: The FO backend on the bundle.

    Returns:
        ``adj``, ``bed``, ``h0``, ``rho``, by name.
    """
    st = be.static
    p = st.params
    rho = dict(
        rho_ice=p["rho_ice"],
        rho_ocean=p["rho_ocean"],
        sea_level=st.sea_level,
        dynamic_thickness=st.dynamic_thickness,
    )
    h0 = np.asarray(st.h_file, dtype=np.float64)
    bed = np.asarray(st.bed_file, dtype=np.float64)
    adj = st.adj
    return types.SimpleNamespace(adj=adj, bed=bed, h0=h0, rho=rho)


def test_the_glp_sweep_is_not_vacuous(suite_bundle: Callable[[str], str]) -> None:
    """The sweep's coverage metric, asserted — and it costs no solves.

    The gate above skips a bundle with too small a grounding-line set, which is
    correct (the probe measures nothing there) and is exactly how a
    registry-parameterized sweep can quietly become a sweep of zero bundles: drop
    the GL fixtures, or let a mask convention change shrink every GL set, and every
    row skips with a plausible reason while the suite stays green. An instrument that
    cannot fail on its target is not evidence, so the number that proves the sweep can
    fail is asserted here rather than reported.

    The external element: the qualifying count comes from the registry and the
    staged bundles' own masks, neither of which the GLP kernel under test supplies.

    Measured across the five ``assemblytruth_*`` candidates:

    | bundle | GL cells | disposition |
    |---|---|---|
    | ``assemblytruth_mismip8km`` | 80 | full row set, cross-kernel row asserted |
    | ``assemblytruth_stiffness8km`` | 80 | structural rows pass; ``mali_realised`` unbanked |
    | ``assemblytruth_humboldt3km`` | 6 | vacuous — interior control reads 1.777 |
    | ``assemblytruth_dome2km`` | 1 | vacuous — all-grounded by construction |
    | ``assemblytruth_shelf_carved`` | — | no banked cotangent (all-floating) |

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    from jaxmali.parameterizations.extent import MASK_GROUNDING_LINE, mali_masks
    from jaxmali.solver.fo.head import FOBackend

    counts, staged = {}, []
    for bundle in _candidate_bundles():
        try:
            root = suite_bundle(bundle)
        except Exception:  # pytest.skip inside the fixture
            continue
        staged.append(bundle)
        be = FOBackend(root)
        be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
        try:
            st = be.static
            p = st.params
            cm, _, _ = mali_masks(
                cast("MaskAdjacency", st.adj),
                np.asarray(st.h_file, dtype=np.float64),
                np.asarray(st.bed_file, dtype=np.float64),
                rho_ice=p["rho_ice"],
                rho_ocean=p["rho_ocean"],
                sea_level=st.sea_level,
                dynamic_thickness=st.dynamic_thickness,
            )
        finally:
            be.close()
        counts[bundle] = int(((np.asarray(cm).astype(np.int64) & MASK_GROUNDING_LINE) != 0).sum())

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_glp_sweep_coverage.npz"),
        bundles=np.array(sorted(counts), dtype=object),
        gl_counts=np.array([counts[b] for b in sorted(counts)]),
        min_gl_cells=_EXPECT["min_gl_cells"],
        mali_realised_banked=np.array(sorted(_MALI_REALISED), dtype=object),
    )
    if not staged:
        pytest.skip("no assemblytruth bundle staged")

    qualifying = sorted(b for b, c in counts.items() if c >= _EXPECT["min_gl_cells"])
    filtered = {b: c for b, c in sorted(counts.items()) if c < _EXPECT["min_gl_cells"]}
    print(
        f"\nGLP sweep coverage: {len(qualifying)}/{len(counts)} bundles qualify "
        f"(>= {_EXPECT['min_gl_cells']} GL cells): {qualifying}; "
        f"filtered {filtered}; mali_realised banked for {sorted(_MALI_REALISED)}"
    )

    assert len(qualifying) >= 2, (
        f"only {len(qualifying)} staged bundle(s) carry a grounding-line set "
        f"({counts}) — the parameterized GLP sweep has collapsed to a single-fixture "
        "gate, the condition the parameterization removes. Either a GL fixture went "
        "unstaged or the mask convention changed."
    )
    assert set(_MALI_REALISED) <= set(qualifying), (
        f"_MALI_REALISED names {sorted(set(_MALI_REALISED) - set(qualifying))}, which "
        "no longer qualifies — a banked cross-kernel target against a fixture whose "
        "GL set has gone is a target nothing can check"
    )


@pytest.mark.parametrize("bundle", _candidate_bundles())
def test_the_area_fraction_collapses_the_glp_staircase(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """Acceptance, and it passes: the area fraction turns the staircase into a kink.

    The contract, written before the thing it judges and not renegotiated: the same
    coherent-step probe, the same seeds, the same direction, the same coverage rows,
    and ``|realised - 1| <= 0.05`` on the smooth kernel, the area fraction.

    Measured, mismip 8 km, 80 grounding-line cells:

    | kernel | eps = 0.25 m | eps = 1.0 m |
    |---|---|---|
    | hard (Albany) | 1.000005 | **-0.213413** (sign-reversed, |r-1| = 1.213) |
    | area (the spec) | 1.000001 | **1.000022** (|r-1| = **2.2e-5**) |

    Four orders of magnitude inside the band, at the very step where the hard kernel's
    prediction has the wrong sign. That is the class change from a staircase to a kink,
    "FD-visible at ordinary steps with bounded error".

    Why this is self-consistency and why that is still the right criterion here. The
    row compares the area kernel's AD against the area kernel's own FD, so it cannot
    speak to fidelity — the area fraction is a different discretization (declared in
    ``_glp_grounded_factor``: Albany weights the integrand pointwise, an area fraction
    weights the element integral uniformly). But the defect being fixed is precisely a
    self-consistency failure: the hard kernel's own AD mispredicts its own FD by 1.21
    with the wrong sign. So self-consistency is the property at issue, and the hard
    arm in the same row is what makes the comparison meaningful rather than vacuous.

    The external element: the step direction is ``sign(g_mali)`` from MALI's
    banked gradient — neither kernel produces it — and the hard arm's 1.213 is measured
    in the same run, so a version of this row that could not see the defect would fail
    its own coverage assert.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle.
    """
    from jaxmali.parameterizations.extent import MASK_GROUNDING_LINE, mali_masks
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle(bundle)
    cot, g_mali = _adjoint_reference(bundle, root)

    def probe(mode: str) -> tuple | None:
        be = FOBackend(root)
        be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
        try:
            be.static.params["glp_mode"] = mode
            st, p = be.static, be.static.params
            h0 = np.asarray(st.h_file, dtype=np.float64)
            bed = np.asarray(st.bed_file, dtype=np.float64)
            cm, _, _ = mali_masks(
                cast("MaskAdjacency", st.adj),
                h0,
                bed,
                rho_ice=p["rho_ice"],
                rho_ocean=p["rho_ocean"],
                sea_level=st.sea_level,
                dynamic_thickness=st.dynamic_thickness,
            )
            gl = np.flatnonzero((np.asarray(cm).astype(np.int64) & MASK_GROUNDING_LINE) != 0)
            if gl.size < _EXPECT["min_gl_cells"]:
                return None
            be.solve({})
            seed = be.last_seed
            g = np.asarray(
                cast(
                    "dict[str, np.ndarray]",
                    be.adjoint(cot, wrt=("thickness",), fields=None, guess=seed),
                )["thickness"]
            )
            d = np.zeros_like(h0)
            d[gl] = np.sign(g_mali[gl])
            analytic = float(np.dot(g, d))

            def objective(h: np.ndarray) -> float:
                # Warm-seeded, as its sibling `test_our_kernel_reproduces_albany_glp_staircase` is
                # on the identical objective (3.14 Newton/solve warm against 8.00 cold). Both FD
                # arms take the same seed, so the secant stays symmetric and the comparison is
                # unchanged in kind.
                return float(np.dot(cot, np.asarray(be.solve({"thickness": h}, seed=seed))))

            out = {}
            for eps in (_EXPECT["blind_eps"], _EXPECT["disagree_eps"]):
                out[eps] = (
                    (objective(h0 + eps * d) - objective(h0 - eps * d)) / (2 * eps)
                ) / analytic
            return analytic, out, int(gl.size)
        finally:
            be.close()

    hard = probe("hard")
    if hard is None:
        pytest.skip(
            f"{bundle}: fewer than {_EXPECT['min_gl_cells']} grounding-line cells — the "
            "coherent-step probe is vacuous here (reported, not dropped)"
        )
    area = probe("area")
    a_hard, r_hard, n_gl = hard
    a_area, r_area, _ = cast("tuple", area)
    coarse = _EXPECT["disagree_eps"]
    blind = _EXPECT["blind_eps"]

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"fo_glp_area_acceptance_{bundle}.npz"),
        analytic_hard=a_hard,
        analytic_area=a_area,
        n_gl=n_gl,
        eps=np.array([blind, coarse]),
        realised_hard=np.array([r_hard[blind], r_hard[coarse]]),
        realised_area=np.array([r_area[blind], r_area[coarse]]),
    )
    print(
        f"\nAREA-FRACTION ACCEPTANCE [{bundle}], {n_gl} GL cells:"
        f"\n  hard  analytic {a_hard:11.6f}  realised({blind} m) {r_hard[blind]:.6f}  "
        f"realised({coarse} m) {r_hard[coarse]:.6f}  |r-1| {abs(r_hard[coarse] - 1):.6e}"
        f"\n  area  analytic {a_area:11.6f}  realised({blind} m) {r_area[blind]:.6f}  "
        f"realised({coarse} m) {r_area[coarse]:.6f}  |r-1| {abs(r_area[coarse] - 1):.6e}"
    )

    # Coverage: the defect must be present in this run, or the row proves nothing
    assert abs(r_hard[coarse] - 1.0) > 0.5, (
        f"the hard kernel's realised fraction at {coarse} m is {r_hard[coarse]:.6f}, "
        "i.e. nearly correct — the staircase defect is absent on this fixture, so a "
        "passing area arm would be meaningless"
    )
    assert abs(r_hard[blind] - 1.0) <= _EXPECT["blind_band"], (
        f"the hard kernel is already wrong at the BLIND step ({r_hard[blind]:.6f}) — "
        "something other than the staircase is in play and the comparison is not clean"
    )
    # The acceptance criterion, unchanged from its written form
    assert abs(r_area[coarse] - 1.0) <= 0.05, (
        f"the AREA kernel's realised fraction at the coherent {coarse} m step is "
        f"{r_area[coarse]:.6f}, outside the written |r-1| <= 0.05. Measured 2.2e-5 when "
        "this landed; the band was NOT widened to admit it."
    )
    assert abs(r_area[blind] - 1.0) <= _EXPECT["blind_band"], (
        f"the area kernel is wrong at the blind step too ({r_area[blind]:.6f}) — that is "
        "an AD error, not a staircase question"
    )
    # and the improvement is decisive, not marginal
    assert abs(r_area[coarse] - 1.0) < 0.01 * abs(r_hard[coarse] - 1.0), (
        f"the area kernel improves the coarse-step prediction only from "
        f"{abs(r_hard[coarse] - 1):.4e} to {abs(r_area[coarse] - 1):.4e} — less than the "
        "100x that made this a class change rather than a tolerance shift"
    )


def _adjoint_reference(bundle: str, root: str) -> tuple:
    """Read the bundle's banked adjoint reference, or skip without one.

    Args:
        bundle: The bundle.
        root: The bundle's directory.

    Returns:
        ``(cot, g_mali)``.
    """
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip(f"{bundle}: no adjoint reference banked — no shared objective")
    ref = np.load(ref_path)
    cot = ref["cotangent"]
    g_mali = np.asarray(ref["dgdp_thickness"])
    return cot, g_mali


@pytest.mark.parametrize("bundle", _candidate_bundles())
def test_cut_element_quadrature_collapses_the_glp_staircase(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """The `cut` mode's acceptance at solve level, on the real solver.

    The kernel-level closure lives in `tests/unit/test_fo_cut_quadrature.py` (exact vs an
    independent refined oracle at 1.2e-13, hard limit bitwise, FD-verified derivative, continuity at
    the topology switch). This row proves the capability: the model solves and differentiates with
    `config_glp_smoothing = 'cut'`, and the same coherent-step probe the area acceptance uses reads
    |realised - 1| <= 0.05.

    The hard arm is cited, not re-run: its coverage numbers (the staircase's presence on this
    fixture) are banked by the area acceptance row in `fo_glp_area_acceptance_<bundle>.npz`, and
    this row asserts against the banked values.

    What `cut` adds over `area` on this fixture, stated so a near-identical result is read
    correctly: beta is close to element-constant here, so rung 1 and rung 2 nearly coincide (their
    gap is the first moment, banked at the kernel: 0.518519 vs 0.283951 when beta varies 1 -> 9
    across the element). The capability `cut` adds is the within-element variation, which the
    kernel-level oracle gates exactly; this row's job is the solve, the adjoint and the staircase
    collapse on the shipped path.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle.
    """
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle(bundle)
    refs = _references_and_hard_bank(bundle, root)
    # Coverage, from the citation: the staircase defect is present on this fixture.
    assert abs(refs.r_hard_coarse - 1.0) > 0.5, (
        f"the banked hard arm reads {refs.r_hard_coarse:.6f} at {refs.coarse} m — the staircase is "
        "absent on this fixture and a passing cut arm would be meaningless"
    )

    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    try:
        gl, h0 = _cut_mode_grounding_line(be, bundle)
        be.solve({})
        seed = be.last_seed
        g = np.asarray(
            cast(
                "dict[str, np.ndarray]",
                be.adjoint(refs.cot, wrt=("thickness",), fields=None, guess=seed),
            )["thickness"]
        )
        assert np.isfinite(g).all(), "non-finite adjoint through the cut quadrature"
        d = np.zeros_like(h0)
        d[gl] = np.sign(refs.g_mali[gl])
        analytic = float(np.dot(g, d))

        def objective(h: np.ndarray) -> float:
            return float(np.dot(refs.cot, np.asarray(be.solve({"thickness": h}, seed=seed))))

        realised = {}
        for eps in (refs.blind, refs.coarse):
            realised[eps] = (
                (objective(h0 + eps * d) - objective(h0 - eps * d)) / (2 * eps)
            ) / analytic
    finally:
        be.close()

    os.makedirs(refs.art_dir, exist_ok=True)
    np.savez(
        os.path.join(refs.art_dir, f"fo_glp_cut_acceptance_{bundle}.npz"),
        analytic_cut=analytic,
        n_gl=int(gl.size),
        eps=np.array([refs.blind, refs.coarse]),
        realised_cut=np.array([realised[refs.blind], realised[refs.coarse]]),
        realised_hard_cited=np.array([refs.r_hard_blind, refs.r_hard_coarse]),
    )
    print(
        f"\nCUT-ELEMENT ACCEPTANCE [{bundle}], {gl.size} GL cells:"
        f"\n  hard (cited) realised({refs.coarse} m) {refs.r_hard_coarse:.6f}  "
        f"|r-1| {abs(refs.r_hard_coarse - 1):.6e}"
        f"\n  cut          analytic {analytic:11.6f}  realised({refs.blind} m) "
        f"{realised[refs.blind]:.6f}  realised({refs.coarse} m) {realised[refs.coarse]:.6f}  "
        f"|r-1| {abs(realised[refs.coarse] - 1):.6e}"
    )

    # The acceptance criterion — the same written band the area arm carries.
    assert abs(realised[refs.coarse] - 1.0) <= 0.05, (
        f"the CUT kernel's realised fraction at the coherent {refs.coarse} m step is "
        f"{realised[refs.coarse]:.6f}, outside |r-1| <= 0.05"
    )
    assert abs(realised[refs.blind] - 1.0) <= _EXPECT["blind_band"], (
        f"the cut kernel is wrong at the blind step ({realised[refs.blind]:.6f}) — an AD "
        "error, not a staircase question"
    )
    # decisive, against the cited hard arm
    assert abs(realised[refs.coarse] - 1.0) < 0.01 * abs(refs.r_hard_coarse - 1.0)


def _cut_mode_grounding_line(be: "FOBackend", bundle: str) -> tuple:
    """Set the cut mode and read the fixture's grounding-line cells.

    Args:
        be: The FO backend on the bundle.
        bundle: The bundle.

    Returns:
        ``(gl, h0)``.
    """
    from jaxmali.parameterizations.extent import MASK_GROUNDING_LINE, mali_masks

    be.static.params["glp_mode"] = "cut"
    st, p = be.static, be.static.params
    h0 = np.asarray(st.h_file, dtype=np.float64)
    bed = np.asarray(st.bed_file, dtype=np.float64)
    cm, _, _ = mali_masks(
        cast("MaskAdjacency", st.adj),
        h0,
        bed,
        rho_ice=p["rho_ice"],
        rho_ocean=p["rho_ocean"],
        sea_level=st.sea_level,
        dynamic_thickness=st.dynamic_thickness,
    )
    gl = np.flatnonzero((np.asarray(cm).astype(np.int64) & MASK_GROUNDING_LINE) != 0)
    if gl.size < _EXPECT["min_gl_cells"]:
        pytest.skip(
            f"{bundle}: fewer than {_EXPECT['min_gl_cells']} grounding-line cells — "
            "the coherent-step probe is vacuous here (reported, not dropped)"
        )
    return gl, h0


def _references_and_hard_bank(bundle: str, root: str) -> types.SimpleNamespace:
    """Read the adjoint reference and the hard arm's banked ratios.

    Args:
        bundle: The bundle.
        root: The bundle's directory.

    Returns:
        ``art_dir``, ``blind``, ``coarse``, ``cot``, ``g_mali``, ``r_hard_blind``,
        ``r_hard_coarse``, by name.
    """
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip(f"{bundle}: no adjoint reference banked — no shared objective")
    ref = np.load(ref_path)
    cot = ref["cotangent"]
    g_mali = np.asarray(ref["dgdp_thickness"])

    # ---- the banked hard arm (the logged result stands) ---------------------
    art_dir = artifacts_dir()
    hard_bank = os.path.join(art_dir, f"fo_glp_area_acceptance_{bundle}.npz")
    if not os.path.exists(hard_bank):
        pytest.skip(
            f"{bundle}: the hard arm's banked artifact is unavailable; run: "
            "uv run pytest 'tests/petsc/test_fo_glp_staircase.py::"
            "test_the_area_fraction_collapses_the_glp_staircase' first"
        )
    bank = np.load(hard_bank)
    blind, coarse = float(bank["eps"][0]), float(bank["eps"][1])
    r_hard_blind, r_hard_coarse = float(bank["realised_hard"][0]), float(bank["realised_hard"][1])
    return types.SimpleNamespace(
        art_dir=art_dir,
        blind=blind,
        coarse=coarse,
        cot=cot,
        g_mali=g_mali,
        r_hard_blind=r_hard_blind,
        r_hard_coarse=r_hard_coarse,
    )
