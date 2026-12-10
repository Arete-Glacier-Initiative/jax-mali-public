"""The cell-mask staircase on the owned solver, and which threshold consequence carries it.

The staircase measured on the owned solver, then attributed by the 2x2 decomposition that says
which of the threshold's consequences carries it.

Why an FO-side row, as for GLP. MALI's measurement of this staircase on Albany's adjoint is banked
below as `MALI_BANK`, and MALI's solver cannot express a smooth dynamic extent: the threshold
selects Albany's active cell set, which crosses the seam as an INT32 membership array the
interface uses to construct the FEM mesh. A fraction has nothing to be there — the quantity
carried is a mesh, not a coefficient. That is a declared refusal (`solver/mali/capabilities.py`'s
`smooth_dynamic_extent`), and it is refused for the opposite reason to `smooth_grounded_fraction`:
that field never crosses the seam at all, this one crosses as the wrong kind of object. So the
real acceptance gate is FO-side, and this module is where it lives.

What step 1 is for, and why it runs before any variant is written. The register's rank 2 is one
threshold with four consequences (the FEM cull, the edge-velocity zeroing, the extension
re-selection, and front maintenance in ``front.py``'s removals), and "a fraction has to be given a
meaning in each, and the cull changes array shapes, which a fraction cannot do". That is four
different implementations, of very different cost.

What this row can and cannot separate, stated so its 100 % is not read as completeness. The
objective is a velocity objective, so only what reaches ``u_edge`` appears in it. Extension
re-selection is upstream of the output map and is therefore not separated from the cull — whatever
it contributes is inside that arm, which is why it is named upstream-of-output rather than "cull"
(the narrower label would claim the instrument isolates the FEM cull, and it does not).

Front maintenance cannot appear at all: ``front.py``'s removals act on ``state.H`` in the prognostic
loop, never on the velocity solve, so this decomposition is structurally blind to it
(``test_front.py`` measures that half at d/dH exactly 0.0 either side of the crossing).

Which one to build is a measurement, not a preference: localise before hypothesising.

The decomposition is exact and costs two solves. The objective is ``J = <cot, u_edge>`` with
``u_edge = P(u_nodes) * keep`` — and `keep` is applied at the very end of the output map
(`FOBackend._apply_keep`), on the file edge dimension, independent of the FEM grid. So across a
crossing exactly two things move, and they can be varied independently from the same two solves:

    J_AA = <cot, P(u_A) * keep_A>     the state above the threshold
    J_AB = <cot, P(u_A) * keep_B>     same solve, other mask   -> zeroing alone
    J_BA = <cot, P(u_B) * keep_A>     other solve, same mask   -> cull alone
    J_BB = <cot, P(u_B) * keep_B>     the state below

    zeroing = J_AB - J_AA     cull = J_BA - J_AA
    cross   = J_BB - J_AB - J_BA + J_AA        total = J_BB - J_AA

The fixture, physically — the one MALI's bank was measured on, for the same reason.
`assemblytruth_humboldt3km`: real geometry whose land-terminating margin carries a coherent dynamic
band in (10, 30) m, which ablation thins through the threshold together. The band must also be
flotation-inert under the probe or the finer (GLP sub-element) staircase contaminates the
measurement — asserted, not assumed, as it was for MALI's bank.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fo_mask_staircase_rigs import (
    EDGE_PROBE,
    FULL_VARIANT,
    MALI_BANK,
    STAIRCASE_BAND,
    STAIRCASE_BUNDLE,
    bank_staircase_artifact,
    check_our_kernel_reproduces_albany_cell_mask_staircase,
    check_the_cell_mask_staircase_decomposes_into_zeroing_cull_and_cross,
)

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.solver.fo.assembly import FOStatic

pytestmark = [pytest.mark.petsc, pytest.mark.gradient]
pytest.importorskip("petsc4py")


def test_the_cell_mask_staircase_decomposes_into_zeroing_cull_and_cross(
    suite_bundle: Callable[[str], str],
) -> None:
    """Step 1 — the staircase measured on the owned solver, then attributed.

    Two assertions carry the row, and they are different in kind:

      * the staircase is present and coherent — the band exists, the probe flips a
        counted number of cells, and the objective jumps. Without this the
        decomposition below is a decomposition of noise.
      * The decomposition is EXACT — the four corners reconstruct the total to
        machine precision by construction, which is asserted so that a future
        change to the output convention (a `keep` that stops being a terminal
        edge-space mask) fails here rather than silently making the attribution
        meaningless.

    The attribution is the deliverable and it is reported, not gated: which
    consequence dominates decides which fraction gets built, and hard-coding an
    expected winner would be encoding the answer in the instrument.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_the_cell_mask_staircase_decomposes_into_zeroing_cull_and_cross(suite_bundle)


# ---------------------------------------------------------------------------
# does our own kernel reproduce Albany's cell-mask staircase?
# ---------------------------------------------------------------------------
# MALI's side, banked — every number below is read off `mask_staircase_gate.npz` (written by
# the MALI-side staircase row) and is hard-coded here with its
# provenance because `/tmp` does not survive a reboot and a gate that skips when an artifact is
# missing asserts nothing. The npz is cross-checked against these when present.
#
# The probe is kernel-independent, and that is what makes this cheap. Unlike GLP — whose direction
# is `sign(g)` and therefore moves with the kernel, which is why its row needed a container
# authoring run to share the objective — this probe's direction is `d[band] = -1.0`: a fixed
# coherent thinning over a band selected from (h0, bed) and the mask rule alone. So MALI's direction
# and ours are the same array by construction, and `band_cells` is banked so it can be asserted
# cell-for-cell rather than assumed.
# The bands are MALI's, not fitted to ours — reused verbatim from MALI's banked measurement, so the
# oracle is external to this kernel (the one element the implementation does not supply).


def test_our_kernel_reproduces_albany_cell_mask_staircase(
    suite_bundle: Callable[[str], str],
) -> None:
    """Our kernel reproduces Albany's cell-mask staircase, asserted.

    An Albany-faithful kernel is *supposed* to reproduce Albany's blindness, and failing to would
    mean our kernel is not faithful (`test_fo_glp_staircase.py` holds the same for GLP). The 2x2
    decomposition above measures where our staircase's jump lives and never compares it to MALI's;
    this row does.

    Why no existing instrument supplies it. Entry identity compares F and J at one state and the FD
    gates refuse flip-crossing steps by design, so a staircase — a property across a coherent step —
    is invisible to both. The decomposition row crosses the step but has no MALI arm.

    The probe is shared by construction, and it is the one structural difference from GLP that makes
    this row cost 7 solves instead of a container run. GLP's direction is `d = sign(g)`, which moves
    with the kernel — hence its `_MALI_REALISED` bank. Here MALI's measurement's direction is

        d = np.zeros_like(h0);  d[band] = -1.0

    a fixed coherent thinning over a band selected from `(h0, bed)` and the mask rule. Nothing in it
    is kernel-derived, so MALI's `d` and ours are the same array — asserted cell-for-cell against
    the banked `band_cells`, not assumed. The control cell is MALI's banked 830 for the same reason:
    MALI picked it by `argmax|g_h|`, which is kernel-derived, so we take theirs and assert only that
    it satisfies the interior predicate on our state.

    What is shared and what is not, stated, because the honest scope is the whole difficulty. The
    state is shared and the direction is shared. The objective is not: MALI's measurement draws a
    native `(n_edges, n_if)` cotangent while our protocol output is depth-averaged `(n_edges,)`,
    and the bank holds only scalars — so re-projecting MALI's functional onto our space would need a
    MALI container run, as GLP's shared direction does. Faking it is a trap: a cotangent dotted
    against a flattened native layered field produces a plausible-looking 1.3e-05.

    So the claim is made objective-independent instead of pretending to share one, and that is
    available for free because both arms are linear in the cotangent:

        analytic(cot) = <cot, du/dtheta . d>          one tangent-linear solve
        fd(cot)       = <cot, (u(+eps d) - u(-eps d)) / 2eps>    two forwards

    Every draw's ratio is a quotient of two fixed vectors contracted with `cot`, so the FULL
    distribution over 512 draws costs zero extra solves, and it is reported. The assertion is made
    on the two vectors (`M`, below), which holds for every cotangent at once: the crossing's M at
    staircase size, the two no-flip probes' M at ~0.

    The ratio is scale-invariant, which disposes of the one unit trap here: MALI's measurement
    multiplies its objective by SECONDS_PER_YEAR (its `solve` returns m/s) and ours does not
    (`FOBackend.solve` returns m/yr). A uniform factor cancels in `analytic/fd`, so the ratio is
    comparable while the two `analytic` values are not — which is why this row reports ratios and
    prints, without asserting, the magnitudes.

    Negative control: it must move `fd`, and it is free. An AD-vs-FD row cannot catch a wrong
    forward, so a control that perturbed only the adjoint arm would leave `fd` untouched and could
    pass a gate whose whole content is the forward's blindness. The zeroing half of this staircase
    is the terminal `keep` mask (`FOBackend._apply_keep`), applied on the file edge dimension after
    the solve — so freezing `keep` at the base state's value, while leaving both node solutions
    exactly as solved, severs the mask's response to the probe and nothing else. It needs no new
    solve: the same `u_nodes` are re-mapped through `keep_base`. The injection is asserted to have
    landed (the mask really does differ between the two probe states) before its verdict is read.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    check_our_kernel_reproduces_albany_cell_mask_staircase(suite_bundle)


# Item 3 step 2, the edge half: the hard-mask baseline, from
# `test_our_kernel_reproduces_albany_cell_mask_staircase` above, and the energy statistic's
# constants. No row reads them: the edge-half row below measures on the admissible statistic, and
# its docstring withdraws this one's figures.


def test_the_edge_ramp_recovers_the_zeroing_half_and_not_the_cull_half(
    suite_bundle: Callable[[str], str],
) -> None:
    """The edge half of the variant, scored on the admissible statistic against the hard change.

    Item 3 step 2's **edge half**, on the admissible statistic: the inadmissible one changes the
    answer by two orders.

    **The inadmissible statistic.** ``M = ||v_fd - v_an|| / ||v_an||`` with both arms evaluated on
    the variant's own forward is an AD-vs-FD shape, and the closing-gate row declares it
    inadmissible for blindness form: both arms move together, so a variant that makes the forward's
    response smaller scores well without predicting any more of the real change.

    **The admissible instrument** is the variant's gradient scored against the change the **hard**
    model realises, since the hard model is what a projection actually runs.

        share = <v_an, v_fd_hard> / <v_fd_hard, v_fd_hard>
        M     = ||v_fd_hard - v_an|| / ||v_fd_hard||

    Both are cotangent-free and normalised by the realised change, not by the variant's own
    prediction — which is the whole correction.

    **Measured**:

    | arm | share | M | fractional edges |
    |---|---|---|---|
    | hard (default, blind) | **0.049459** | 1.025563 | 0 |
    | compact C2 quintic (shipped) | **0.052484** | 1.020941 | **174** |
    | sigmoid (the negative control) | 0.055817 | 1.029772 | **3671** |

    **Withdrawn: "51.9 % of the misprediction energy removed", x1.441 reduction, and the 0.5185
    that agrees with the 2x2 decomposition's 53.7 % to 0.018.** That agreement is real arithmetic
    on an inadmissible statistic: the ramp makes the variant's own forward smoother over the probe
    window, which is what the inadmissible M measures. Under the admissible instrument the edge
    half alone recovers **0.3 percentage points** of the realised change (0.0495 -> 0.0525), not
    half of it. The 53.7 % attribution is not thereby wrong: it is the share of misprediction
    energy located on the newly-zeroed edges, which is larger than the share a ramp can predict,
    and the two are different quantities.

    **And the kernel comparison is the point of the third row.** The sigmoid buys 0.003 more share
    and touches **21x** as many edges (3671 vs 174), because its support is unbounded — the same
    tail that reads **0.2689** on every bare cell (813/818/20/801 across the staged bundles) and
    covers the entire padding of the padded FEM mesh. So the compact kernel is not a trade: it is
    faithful in the forward where the sigmoid is not, at no cost in recovery.

    What the variant keeps: the cell rule is MALI's ``h > config_dynamic_thickness`` and not the
    demotion test (both stages), the edge rule is the or over the edge's two cells becoming
    ``max``, the width is derived (``extent.projection_width``: the change of variables clipped by
    the domain boundary) rather than the config value, and rank 6's uphill-margin factor stays hard
    because it is a separately ranked threshold with its own trigger.

    **The edge half is necessary and not sufficient, and that is asserted.** The acceptance
    contract needs |ratio - 1| <= 0.05 from 0.6065 and the FEM half (the element weight and the
    cull) carries the rest. A future change that made this row look complete would be hiding the
    cull half rather than closing it.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    _check_the_edge_ramp_recovers_the_zeroing_half_and_not_the_cull_half(suite_bundle)


def _check_the_edge_ramp_recovers_the_zeroing_half_and_not_the_cull_half(
    suite_bundle: Callable[[str], str],
) -> None:
    """The edge half of the variant, scored on the admissible statistic against the hard change.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    from jaxmali.parameterizations import extent as _ex
    from jaxmali.solver.fo.assembly import fo_static

    bank, exp = MALI_BANK, EDGE_PROBE
    root = suite_bundle(STAIRCASE_BUNDLE)
    eps = bank["cross_eps"]
    _compact = _ex.compact_ramp

    def _sigmoid_kernel(excess: jax.Array, width: jax.Array | float) -> jax.Array:
        """The sigmoid kernel, injected as the negative control.

        It is the construction the projection method rules out, so a row that cannot tell it from
        the quintic asserts nothing about the kernel choice.

        Args:
            excess: The signed distance past the threshold, in the gated quantity's units.
            width: The transition's width, in the same units; zero or less is the hard step.

        Returns:
            The sigmoid of ``excess / width``, or the hard step where the width is not positive.
        """
        e = jnp.asarray(excess)
        w = jnp.asarray(width, dtype=e.dtype)
        live = w > 0.0
        return jnp.where(
            live, jax.nn.sigmoid(e / jnp.where(live, w, 1.0)), (e > 0.0).astype(e.dtype)
        )

    rig = _the_hard_arm_and_its_realised_change(_compact, eps, root)
    v_fd = (rig.up - rig.um) / (2.0 * eps)
    fd_norm2 = float(np.dot(v_fd.ravel(), v_fd.ravel()))

    def score(v_an: np.ndarray) -> tuple[float, float]:
        return (
            float(np.dot(np.asarray(v_an).ravel(), v_fd.ravel())) / fd_norm2,
            float(np.linalg.norm(v_fd - np.asarray(v_an)) / np.linalg.norm(v_fd)),
        )

    st_width = float(fo_static(root).dynamic_thickness)
    soft = rig.tangent_at(st_width)
    sig = rig.tangent_at(st_width, kernel=_sigmoid_kernel)
    arms = {"hard": rig.hard, "compact": soft, "sigmoid": sig}
    sh = {k: score(v["v_an"])[0] for k, v in arms.items()}
    mm = {k: score(v["v_an"])[1] for k, v in arms.items()}

    bank_staircase_artifact(
        "fo_mask_edge_ramp.npz",
        v_fd_hard=v_fd,
        band=rig.band,
        **{f"v_an_{k}": np.asarray(v["v_an"]) for k, v in arms.items()},
        **{f"share_{k}": np.array([sh[k]]) for k in arms},
        **{f"M_{k}": np.array([mm[k]]) for k in arms},
        **{f"frac_edges_{k}": np.array([arms[k]["keep_fractional"]]) for k in arms},
        width=np.array([st_width]),
        n_elem=np.array([rig.hard["n_elem"], soft["n_elem"], rig.n_elem_p]),
    )
    print(
        f"\nITEM 3 step 2, EDGE HALF [{STAIRCASE_BUNDLE}] — the ADMISSIBLE statistic "
        f"(v_an vs the HARD forward's realised change):\n"
        f"  {'arm':<22}{'share':>11}{'M':>11}{'frac edges':>12}\n"
        f"  {'hard (blind)':<22}{sh['hard']:>11.6f}{mm['hard']:>11.6f}"
        f"{arms['hard']['keep_fractional']:>12}\n"
        f"  {'compact quintic':<22}{sh['compact']:>11.6f}{mm['compact']:>11.6f}"
        f"{arms['compact']['keep_fractional']:>12}\n"
        f"  {'sigmoid (NC)':<22}{sh['sigmoid']:>11.6f}{mm['sigmoid']:>11.6f}"
        f"{arms['sigmoid']['keep_fractional']:>12}\n"
        f"  keep: hard {rig.hard['keep_dtype']} -> variant {soft['keep_dtype']} "
        f"(range [{soft['keep_min']:.6f}, {soft['keep_max']:.6f}]); "
        f"elements {rig.hard['n_elem']} / {soft['n_elem']}\n"
        f"  WITHDRAWN by this row: the 51.9 % / x1.441 energy figures, measured on "
        f"the variant's OWN forward (inadmissible for blindness form, the closing-gate row)"
    )

    # (1) the variant is actually on, and the default is not.
    assert soft["keep_dtype"] != "bool" and soft["keep_fractional"] > 0, (
        f"the variant produced a {soft['keep_dtype']} keep with "
        f"{soft['keep_fractional']} fractional edges — it did not engage"
    )
    assert rig.hard["keep_dtype"] == "bool" and rig.hard["keep_fractional"] == 0, (
        f"the DEFAULT keep is {rig.hard['keep_dtype']} with {rig.hard['keep_fractional']} "
        "fractional edges — fidelity is no longer the default path"
    )
    # (2) no shape change — the whole reason this half needs no allocation.
    assert soft["n_elem"] == rig.hard["n_elem"], (
        f"element counts differ ({soft['n_elem']} vs {rig.hard['n_elem']}) — the ramp "
        "must leave the CULL exactly as it was"
    )
    # (3) the instrument can see the blindness at all: the default predicts almost
    #     none of the realised change. Without this the shares below mean nothing.
    assert sh["hard"] < 0.10, (
        f"the DEFAULT already predicts {sh['hard']:.4f} of the realised change, so "
        "there is no blindness here to recover and this fixture is the wrong one"
    )
    assert mm["hard"] > 0.9, f"the default's residual is only {mm['hard']:.4f}"
    # (4) the ramp moves it, and in the right direction.
    assert sh["compact"] > sh["hard"], (
        f"the ramp's share {sh['compact']:.6f} does not exceed the blind "
        f"{sh['hard']:.6f} — it carries no derivative through the threshold at all"
    )
    # (5) and it is not sufficient, asserted, so the row cannot read as closure. The claim stands on
    # the norm: M = 0.727 measured, far from any acceptance band. It cannot stand on the share: with
    # the rank-6 uphill factor in the terminal keep chain the edge half
    # (`dyn_edge_frac x (1 - uphill_frac)`) reads share 0.7595, because the 2x2 instrument's "cull"
    # arm contains the uphill edges' energy (which is why that arm is named "upstream-of-output").
    assert mm["compact"] > 0.5, (
        f"the edge half alone reached M = {mm['compact']:.4f} — a genuine full "
        "recovery through the terminal chain alone, which contradicts the FEM "
        "half carrying any of the jump. Re-derive the decomposition before "
        "declaring anything"
    )
    # (6) the kernel choice, decided on the axis that separates them. The nc is
    #     asserted to have landed (its keep census must differ) before its verdict.
    assert sig["keep_fractional"] > 5 * soft["keep_fractional"], (
        f"the sigmoid NC touched {sig['keep_fractional']} edges against the "
        f"quintic's {soft['keep_fractional']} — not the >5x expected from an "
        "unbounded support, so the injection did not land and its verdict is void"
    )
    #     Pre-uphill the two kernels were within 0.003 of each other and the
    #     decision rested on forward fidelity alone; with the gap ramp in the
    #     chain the compact quintic recovers 5.2x the sigmoid's share
    #     (0.7595 vs 0.1454) — compact support concentrates the derivative
    #     inside the gap window where the sigmoid's unbounded tail dilutes it.
    #     The kernel decision is now made on recovery as well as fidelity.
    assert sh["compact"] > 3.0 * sh["sigmoid"], (
        f"the compact kernel's share {sh['compact']:.4f} is not decisively above "
        f"the sigmoid's {sh['sigmoid']:.4f} — the recovery separation this row "
        "banks (5.2x) has collapsed; re-argue the kernel decision on the new number"
    )
    del exp


def _the_hard_arm_and_its_realised_change(
    _compact: Callable[[jax.Array, jax.Array | float], jax.Array], eps: float, root: str
) -> types.SimpleNamespace:
    """The tangent reader, the hard arm, and the hard forward's central pair at the crossing eps.

    Args:
        _compact: The shipped compact kernel, restored after each arm.
        eps: The crossing probe's step, in m of ice.
        root: The bundle's directory.

    Returns:
        ``band``, ``hard``, ``n_elem_p``, ``tangent_at``, ``um``, ``up``, by name.
    """
    from jaxmali.parameterizations import extent as _ex
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE
    from jaxmali.solver.fo.head import FOBackend

    def tangent_at(
        width_mode: float | None,
        kernel: Callable[[jax.Array, jax.Array | float], jax.Array] | None = None,
    ) -> dict:
        """v_an under the named forward, plus the keep-mask census.

        Args:
            width_mode: The variant's dynamic-extent width; None runs the hard default.
            kernel: The kernel injected in place of `extent.compact_ramp` for this arm; None keeps
                the shipped one.

        Returns:
            ``h0``, ``band``, ``d`` and ``v_an``, the keep's dtype, range and fractional-edge count,
            and the element count, by name.
        """
        if kernel is not None:
            _ex.compact_ramp = cast("Any", kernel)
        try:
            be = FOBackend(root)
            be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
            try:
                # Culled build, deliberately: this row isolates the edge half.
                # On the padded production default the selector would also engage
                # the FEM element ramp, and the row would measure edge+FEM — the
                # full-variant statistic belongs to the acceptance row, not here.
                be.static = be.static._replace(capacity_vertices=None, capacity_lateral=None)
                if width_mode is not None:
                    be.static = be.static._replace(dyn_extent_width=width_mode)
                theta0 = be.theta(None)
                h0 = np.asarray(theta0["thickness"], dtype=np.float64)
                keep0, cell_m0, _ = be.edge_semantics(theta0)
                dyn0 = (np.asarray(cell_m0).astype(np.int64) & MASK_DYNAMIC_ICE) != 0
                lo, hi = STAIRCASE_BAND
                band = np.flatnonzero((h0 > lo) & (h0 < hi) & dyn0)
                d = np.zeros_like(h0)
                d[band] = -1.0
                v_an = np.asarray(be.tangent({"thickness": d}, fields={"thickness": h0}))
                kf = np.asarray(keep0)
                return dict(
                    h0=h0,
                    band=band,
                    d=d,
                    v_an=v_an,
                    keep_dtype=str(kf.dtype),
                    keep_min=float(kf.min()),
                    keep_max=float(kf.max()),
                    keep_fractional=int(((kf > 0.0) & (kf < 1.0)).sum()),
                    n_elem=int(
                        cast("dict[Any, Any]", cast("dict[Any, Any]", be.lin)["fg"].conn.shape)[0]
                    ),
                )
            finally:
                be.close()
        finally:
            _ex.compact_ramp = cast("Any", _compact)

    hard = tangent_at(None)
    h0, d, band = hard["h0"], hard["d"], hard["band"]
    # The realised change, from the hard forward — the one a projection runs.
    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    be.static = be.static._replace(capacity_vertices=None, capacity_lateral=None)
    try:
        up = np.asarray(be.solve({"thickness": h0 + eps * d}))
        um = np.asarray(be.solve({"thickness": h0 - eps * d}))
        n_elem_p = int(cast("dict[Any, Any]", cast("dict[Any, Any]", be.lin)["fg"].conn.shape)[0])
    finally:
        be.close()
    return types.SimpleNamespace(
        band=band, hard=hard, n_elem_p=n_elem_p, tangent_at=tangent_at, um=um, up=up
    )


# ---------------------------------------------------------------------------
# the FULL variant, measured against its 0-solve positional prediction. The
# prediction was derived from the banked reproduction arrays and banked before this row first ran
# (`p29_velocity_acceptance_prediction.npz`: share 0.557091 under three named conservative
# assumptions — single-channel attribution, tangent-at-base vs the saturated secant, max passing one
# factor). Measured: share 0.803883 — above the floor, because the element-ramp channel adds
# derivative the single-channel attribution could not count.
#
# Why this is A characterization and not the acceptance passing, with the decomposition that names
# the remainder (M = 0.8035, M^2 = 0.646):
#
# * 13.9 % of the realised energy sits on 4 edges whose variant derivative is exactly zero — all
#   four are rank-6 uphill-margin edges (severed set == uphill ∩ zeroed, asserted below). The rank-6
#   declaration kept the factor hard on a measured trigger ("support 29 of 6513 — too small to carry
#   a coherent gate"); on the acceptance probe that premise is refuted: the probe's thickening side
#   activates these edges (de-classifies uphill), so they carry a first-class share of the realised
#   change.
# * ~12 % is overshoot on the zeroed edges — the quintic's tangent over the saturated secant (`rho'`
#   peak vs chord). A property of the probe amplitude (eps = 10 = the full support), not of the
#   variant: no tangent can predict a saturated secant, which is why the acceptance criterion owes
#   either a linear-regime eps or the derived positional expectation (the BMB row's precedent).
# * the rest is diffuse, with the lateral weight (still boolean, the last unbuilt kernel consumer)
#   unseparated from it by this instrument.
# ---------------------------------------------------------------------------


def test_the_full_variant_matches_its_positional_prediction_and_names_the_remainder(
    suite_bundle: Callable[[str], str],
) -> None:
    """The full variant against its banked 0-solve positional prediction, naming the remainder.

    The block comment above states the prediction and the decomposition of the remainder. One
    solve and one tangent; the hard arms are cited from the reproduction row's bank, never re-run
    here, and the row skips where that bank is absent. The share holds the banked prediction's
    floor where its artifact is present, M and the share hold their ratchet, and no edge with a
    realised change carries a derivative of exactly zero.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    _check_the_full_variant_matches_its_positional_prediction_and_names_the_remainder(suite_bundle)


def _check_the_full_variant_matches_its_positional_prediction_and_names_the_remainder(
    suite_bundle: Callable[[str], str],
) -> None:
    """The full variant against its banked 0-solve positional prediction, naming the remainder.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    import os as _os

    root = suite_bundle(STAIRCASE_BUNDLE)
    art_dir = artifacts_dir()
    repro = _os.path.join(art_dir, "fo_mask_staircase_reproduction.npz")
    pred = _os.path.join(art_dir, "p29_velocity_acceptance_prediction.npz")
    if not _os.path.exists(repro):
        pytest.skip(
            "the reproduction row's banked artifact is unavailable; run: uv run pytest "
            "'tests/petsc/test_fo_mask_staircase.py::"
            "test_our_kernel_reproduces_albany_cell_mask_staircase' first"
        )
    a = np.load(repro)
    v_fd = a["cross_v_fd"]
    denom, m_norm, share, uphill, v_an, zeroed = _the_full_variant_tangent_and_its_uphill_edges(
        a, root, v_fd
    )
    severed = (v_an == 0.0) & (np.abs(v_fd) > 1e-6)
    sev_energy = float(v_fd[severed] @ v_fd[severed]) / denom

    bank_staircase_artifact(
        "p29_velocity_full_variant_characterization.npz",
        v_an=v_an,
        v_fd=v_fd,
        share=np.array([share]),
        M=np.array([m_norm]),
        severed=severed,
        uphill=uphill,
        severed_energy=np.array([sev_energy]),
    )
    print(
        f"\nFULL VARIANT velocity characterization: share {share:.6f} "
        f"(prediction floor {FULL_VARIANT['predicted_share_floor']}, hard "
        f"{FULL_VARIANT['hard_share']}), M {m_norm:.6f}"
        f"\n  severed edges {int(severed.sum())}, all uphill: "
        f"{bool((severed <= uphill).all())}, realised-energy share {sev_energy:.4f}"
    )

    if os.path.exists(pred):
        p = np.load(pred)
        # the banked prediction is a floor (its three assumptions are each
        # conservative), and the floor itself is validated by reproducing the
        # hard share from the same arrays.
        assert abs(float(p["share_hard"][0]) - FULL_VARIANT["hard_share"]) < 1e-4
        assert share >= float(p["share_pred"][0]) - 0.02, (
            f"measured share {share:.4f} fell below the banked positional floor "
            f"{float(p['share_pred'][0]):.4f} — a channel the prediction counted "
            "has been lost"
        )
    # The ratchet on the standing statistic: M may not regress.
    assert m_norm <= FULL_VARIANT["measured_M"] + 0.02
    assert share >= FULL_VARIANT["measured_share"] - 0.02
    # The lateral channel is pinned at ~zero on this probe (measured with the smooth lateral weight
    # LIVE under the probe-trajectory union superset): share 0.756742 / M 0.770678 against this
    # row's per-state-lateral 0.756953 / 0.770172, i.e. the lateral chain moves the share by
    # -0.0002. The remainder is the magnitude class alone (tangent-vs-saturated-secant on the
    # eps = 10 probe), so the acceptance criterion owes the derived positional expectation (the BMB
    # row's precedent), not more channel-chasing. The STRUCTURAL liveness claim (the rank-6
    # smoothing's whole content): no edge with a realised change carries a derivative of exactly
    # zero. Before the smooth uphill fraction there were 4, holding 13.9 % of the realised energy; a
    # regression here is a severed chain, the where-NaN register's class.
    assert int(severed.sum()) == 0, (
        f"{int(severed.sum())} edges carry a realised change with the variant "
        f"derivative EXACTLY zero (energy share {sev_energy:.4f}) — a severed "
        "derivative chain has returned"
    )
    del zeroed, uphill


def _the_full_variant_tangent_and_its_uphill_edges(
    a: np.lib.npyio.NpzFile, root: str, v_fd: np.ndarray
) -> tuple:
    """The full variant's tangent, its share and M on the realised change, and the uphill edges.

    Args:
        a: The reproduction row's banked arrays.
        root: The bundle's directory.
        v_fd: The hard forward's realised change across the crossing, from the reproduction bank.

    Returns:
        ``(denom, m_norm, share, uphill, v_an, zeroed)``.
    """
    from jaxmali.parameterizations.extent import mali_masks, uphill_margin_edges
    from jaxmali.solver.fo.head import FOBackend

    h0 = a["h0"]
    band = a["band"]
    zeroed = a["zeroed_edges"]
    d = np.zeros_like(h0)
    d[band] = -1.0

    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    try:
        be.static = be.static._replace(dyn_extent_width=float(be.static.dynamic_thickness))
        v_an = np.asarray(be.tangent({"thickness": d}, fields={"thickness": h0}))
        st = be.static
    finally:
        be.close()

    denom = float(v_fd @ v_fd)
    share = float(v_an @ v_fd) / denom
    m_norm = float(np.linalg.norm(v_fd - v_an) / np.sqrt(denom))

    # ---- the rank-6 attribution, asserted not narrated ----------------------
    rho = dict(rho_ice=st.params["rho_ice"], rho_ocean=st.params["rho_ocean"])
    cm, _vm, em = mali_masks(
        cast("MaskAdjacency", st.adj),
        h0,
        a["bed"],
        sea_level=st.sea_level,
        dynamic_thickness=st.dynamic_thickness,
        **rho,
    )
    uphill = np.asarray(
        uphill_margin_edges(
            cast("MaskAdjacency", st.adj),
            h0,
            a["bed"],
            cast("jax.Array", cm),
            cast("jax.Array", em),
            sea_level=st.sea_level,
            **rho,
        )
    ).astype(bool)
    return denom, m_norm, share, uphill, v_an, zeroed


def test_the_velocity_variant_meets_its_derived_capacity(
    suite_bundle: Callable[[str], str],
) -> None:
    """The velocity acceptance, on the contract corrected by derivation as BMB's row's is.

    A |ratio − 1| ≤ 0.05 target is a ratio statistic, which the vector-norm convention refuses
    for staircases, and it is unachievable at the ε = 10 probe by derivation — a tangent cannot
    equal a saturated secant, and the E-weighted positional capacity of this probe is ~0.855,
    not 1. Two arms, each with its number derived:

    1. The admissible saturated arm (the variant's gradient against the hard model's realised
       change, the only instrument the closing-gate row admits for blindness): share ≥ 0.85 × the
       derived positional capacity, computed in-row from (h0, bed, H_dyn, the derived widths) —
       capacity_i = ρ′(t0)/w over the saturated secant per flipping cell, E-weighted by the realised
       edge energy attributable to each cell (80.5 % of the energy attributes locally; the nonlocal
       remainder inherits the weight-level ratio under the linear-response argument, the model's
       stated approximation). Measured 0.756953 = 0.886 × capacity 0.8547, inside the BMB row's
       precedent band (its expectation accepted 'inside 15 %').
    2. The linear-regime consistency arm (AD-vs-FD on the variant's own forward — inadmissible as
       acceptance alone, the closing-gate row's rule, and stated so: it supports arm 1 by showing
       the variant is first-order correct where no ramp saturates): M(ε=0.5) ≤ 0.05 with convergence
       M(0.5) < M(1.0). Measured 0.0352 / 0.0675: the 0.05 contract, met in the regime where a
       derivative can honestly be judged. The pair's Richardson combination, O(ε²), holds the same
       0.05 and improves on M(0.5).

    The hard model's characterization (share 0.049459, M 1.0256) and the blind floor (5.28e-04) are
    the standing context rows above.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    _check_the_velocity_variant_meets_its_derived_capacity(suite_bundle)


def _check_the_velocity_variant_meets_its_derived_capacity(
    suite_bundle: Callable[[str], str],
) -> None:
    """The velocity acceptance, on the contract corrected by derivation as BMB's row's is.

    Args:
        suite_bundle: ``name -> bundle dir`` for the MALI reference bundles; skips when one is not
            staged.
    """
    import os as _os

    root = suite_bundle(STAIRCASE_BUNDLE)
    art_dir = artifacts_dir()
    repro = _os.path.join(art_dir, "fo_mask_staircase_reproduction.npz")
    if not _os.path.exists(repro):
        pytest.skip(
            "the reproduction row's banked artifact is unavailable; run: uv run pytest "
            "'tests/petsc/test_fo_mask_staircase.py::"
            "test_our_kernel_reproduces_albany_cell_mask_staircase' first"
        )
    a = np.load(repro)
    v_fd, h0, band = a["cross_v_fd"], a["h0"], a["band"]
    vt = _the_variant_tangent_and_its_linear_regime_pair(band, h0, root)

    t0 = (h0[vt.flip] - vt.H_dyn) / vt.w[vt.flip] + 0.5
    t1 = (h0[vt.flip] - vt.eps - vt.H_dyn) / vt.w[vt.flip] + 0.5
    tan = np.where((t0 > 0) & (t0 < 1), 30 * t0**2 * (1 - t0) ** 2, 0.0) / vt.w[vt.flip]
    sec = (vt.rho(t0) - vt.rho(t1)) / vt.eps
    ratio = tan / sec
    cap = _the_derived_capacity_and_the_variant_share(vt.flip, ratio, vt.st, vt.v_an, v_fd)

    bank_staircase_artifact(
        "p29_velocity_acceptance.npz",
        share=np.array([cap.share]),
        M=np.array([cap.m_norm]),
        capacity=np.array([cap.capacity]),
        attributed=np.array([cap.attributed]),
        ratio=ratio,
        E=cap.E,
        flip=vt.flip,
        m_linear=np.array([vt.m_lin[1.0], vt.m_lin[0.5], vt.m_rich]),
        v_an=vt.v_an,
        v_fd=v_fd,
    )
    print(
        f"\nVELOCITY ACCEPTANCE: share {cap.share:.6f} vs derived capacity "
        f"{cap.capacity:.6f} ({cap.share / cap.capacity:.4f}x, local attribution "
        f"{cap.attributed:.3f}) | "
        f"M {cap.m_norm:.4f} | linear-regime M(1.0)={vt.m_lin[1.0]:.4f} M(0.5)={vt.m_lin[0.5]:.4f} "
        f"M(Richardson, O(eps^2))={vt.m_rich:.4f}"
    )
    # Coverage: the capacity must be genuinely < 1 (the probe saturates — a
    # capacity near 1 means the derivation degenerated and the band below is
    # vacuous) and the local attribution must stay dominant.
    assert 0.5 < cap.capacity < 0.98, (
        f"derived capacity {cap.capacity:.4f} out of the saturated class"
    )
    assert cap.attributed > 0.6, (
        f"only {cap.attributed:.3f} of the energy attributes to flipping cells"
    )
    # Arm 1: the variant delivers its derived capacity (the BMB row's 15 % band, one-sided — tuned
    # to false-alarm).
    assert cap.share >= 0.85 * cap.capacity, (
        f"share {cap.share:.6f} < 0.85 x derived capacity {cap.capacity:.6f} — the "
        "variant falls short of what its own composition can deliver, which is "
        "real work (a severed or mis-weighted channel), not probe saturation"
    )
    # Arm 2: first-order correctness where nothing saturates, at the original
    # contract's own 0.05, with convergence.
    assert vt.m_lin[0.5] <= 0.05, (
        f"linear-regime M(0.5) = {vt.m_lin[0.5]:.4f} > 0.05 — the variant is not "
        "first-order correct even where no ramp saturates"
    )
    assert vt.m_lin[0.5] < vt.m_lin[1.0], "M does not shrink with eps — not converging"
    # The same contract on the O(eps^2) stencil: the one-sided pair spends most of
    # 0.05 on its own truncation (the 2:1 ratio above), and Richardson removes that
    # term at zero extra solves, so above 0.05 the variant's first-order content is
    # wrong.
    assert vt.m_rich <= 0.05, (
        f"Richardson-extrapolated M = {vt.m_rich:.4f} > 0.05 — with the one-sided "
        "stencil's O(eps) term removed, the variant is not first-order correct"
    )
    # Coverage: Richardson must actually be doing something. If it did not beat
    # the raw one-sided pair, either the pair is not in the asymptotic regime
    # (the extrapolation is then meaningless) or the residual disagreement is
    # not a truncation error at all — both are findings, not passes.
    assert vt.m_rich < vt.m_lin[0.5], (
        f"Richardson M {vt.m_rich:.4f} did not improve on the one-sided M(0.5) "
        f"{vt.m_lin[0.5]:.4f} — the pair is not in the first-order asymptotic "
        "regime, so the convergence clause above is not measuring truncation"
    )


def _the_variant_tangent_and_its_linear_regime_pair(
    band: np.ndarray, h0: np.ndarray, root: str
) -> types.SimpleNamespace:
    """The variant's tangent, its linear-regime and Richardson M, and the flipping cells' widths.

    Args:
        band: The banked dynamic band the probe thins.
        h0: The base thickness.
        root: The bundle's directory.

    Returns:
        ``H_dyn``, ``eps``, ``flip``, ``m_lin``, ``m_rich``, ``rho``, ``st``, ``v_an``, ``w``, by
        name.
    """
    from jaxmali.parameterizations.extent import projection_width
    from jaxmali.solver.fo.head import FOBackend

    eps = 10.0
    d = np.zeros_like(h0)
    d[band] = -1.0

    be = FOBackend(root)
    try:
        st = be.static
        H_dyn = float(st.dynamic_thickness)
        be.static = st._replace(dyn_extent_width=H_dyn)
        v_an = np.asarray(be.tangent({"thickness": d}, fields={"thickness": h0}))

        # ---- arm 2: the linear-regime consistency pair (variant's own fd) ----
        # the stencil is one-sided and that costs A factor of ~10 of the budget.
        # `(u(h0+eps d) - u(h0))/eps` has O(eps) truncation, so at eps = 0.5 m of ice most of the
        # measured M is the stencil, not the variant: the measured pair 0.0675 / 0.0352 sits almost
        # exactly on the 2:1 ratio a pure first-order error gives, which is the signature. The
        # richardson combination of the two steps already taken — `2 v(eps/2) - v(eps)` — cancels
        # that term and is O(eps^2), at zero extra solves, because both arms share the same `u0` and
        # the two perturbed solves are the ones the convergence clause already pays for. (`u0` is
        # loop-invariant, so the row costs 3 solves.)
        #
        # The 0.05 contract holds on both stencils; on the Richardson one the budget is not spent
        # on the stencil, so the same number bounds the variant itself, and the row reports both.
        u0 = np.asarray(be.solve({"thickness": h0}))
        m_lin, v_lin = {}, {}
        for eps_l in (1.0, 0.5):
            u1 = np.asarray(be.solve({"thickness": h0 - eps_l * np.abs(d)}))
            v_fd_l = (u1 - u0) / eps_l
            v_lin[eps_l] = v_fd_l
            m_lin[eps_l] = float(
                np.linalg.norm(v_fd_l - v_an) / max(np.linalg.norm(v_fd_l), 1e-300)
            )
        v_rich = 2.0 * v_lin[0.5] - v_lin[1.0]
        m_rich = float(np.linalg.norm(v_rich - v_an) / max(np.linalg.norm(v_rich), 1e-300))
    finally:
        be.close()

    # ---- arm 1: the derived positional capacity, 0 solves ---------------------
    flip = np.flatnonzero(((h0 > H_dyn) != ((h0 - eps * np.abs(d)) > H_dyn)) & (np.abs(d) > 0))
    assert flip.size >= 5, f"only {flip.size} flipping cells — the probe lost its crossing"
    w = np.asarray(
        projection_width(
            cast("jax.Array", h0), cast("MaskAdjacency", st.adj), threshold=H_dyn, domain_floor=0.0
        )
    )

    def rho(t: np.ndarray) -> np.ndarray:
        t = np.clip(t, 0.0, 1.0)
        return 10 * t**3 - 15 * t**4 + 6 * t**5

    return types.SimpleNamespace(
        H_dyn=H_dyn, eps=eps, flip=flip, m_lin=m_lin, m_rich=m_rich, rho=rho, st=st, v_an=v_an, w=w
    )


def _the_derived_capacity_and_the_variant_share(
    flip: np.ndarray, ratio: np.ndarray, st: "FOStatic", v_an: np.ndarray, v_fd: np.ndarray
) -> types.SimpleNamespace:
    """Each flipping cell's realised edge energy, the derived capacity, and the share and M.

    Args:
        flip: The cells the probe flips.
        ratio: Each flipping cell's capacity: the tangent over the saturated secant.
        st: The backend's statics: the densities, the sea level and the mask adjacency.
        v_an: The variant's tangent along the probe.
        v_fd: The hard forward's realised change across the crossing, from the reproduction bank.

    Returns:
        ``E``, ``attributed``, ``capacity``, ``m_norm``, ``share``, by name.
    """
    coe = np.asarray(cast("MaskAdjacency", st.adj).cells_on_edge)
    e2 = v_fd**2
    E = np.zeros(flip.size)
    fset = {int(c): i for i, c in enumerate(flip)}
    for e in range(coe.shape[0]):
        hits = [fset[int(c)] for c in coe[e] if int(c) in fset]
        for i in hits:
            E[i] += e2[e] / len(hits)
    attributed = float(E.sum() / e2.sum())
    capacity = float((E * ratio).sum() / E.sum())

    denom = float(v_fd @ v_fd)
    share = float(v_an @ v_fd) / denom
    m_norm = float(np.linalg.norm(v_fd - v_an) / np.sqrt(denom))
    return types.SimpleNamespace(
        E=E, attributed=attributed, capacity=capacity, m_norm=m_norm, share=share
    )
