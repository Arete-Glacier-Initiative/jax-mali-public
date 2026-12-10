"""The primary adjoint cross gate.

Our adjoint at Albany's u*, vs Albany's own banked dgdp, entry by entry.

Instrument: this extends ``tests/benchmarks/test_fo_assembly.py``'s entry-identity pattern one level
up. That gate removes the solve by feeding Albany's own Newton iterate into our residual; this one
removes it from the gradient by feeding Albany's own u* into our adjoint, at the banked theta, with
the banked cotangent. No FD machinery: FD answers a different claim.

Placement: ``tests/petsc/`` with the ``petsc`` marker. No MALI process runs here; this is a bank
comparison, exactly like the entry gates, and the bank is ``<bundle>/adjoint_reference/``.

Every piece is at the same point on both sides and only one is solved:

    u*         Albany's banked sol-<last>          no solve
    J(u*)      both compute; entry-compared         no solve (1.9e-15, banked)
    g          fixed rng(2026), banked as an array  chosen
    lambda     both solve J^T lambda = g            the only solve
    dF/dtheta  both compute; entry-compared         no solve

Two numbers this gate prints rather than assumes, because they bound what it can resolve:
* ``||J^T lam - g||`` on our side — computed, not GMRES's preconditioned report (refinement reaches
  ~1e-10; Albany's Belos is 1e-10). With both at machine precision the dgdp comparison is a
  dF/dtheta comparison with no floor.
* ``||our F at Albany's u*||`` — our F and Albany's agree only to the entry-identity floor, so this
  bounds the resolution. Common-mode for the comparison (both linearize at the same imperfect
  point), but not unbounded. The band is derived from these two per fixture, not inherited.

This answers the lambda-floor question. If MALI's adjoint carried its own ~1e-4 lambda floor it
would appear here as a systematic offset at that magnitude; a disagreement of that size is to be
diagnosed, not absorbed.

What the reference is: Albany's dgdp as post-processed by JAX-MALI'S adapter (routing transpose, the
``/= s`` chain rule, the bed 1e-3 factor, margin masking). Albany's half is genuinely independent of
the FO solver; the adapter half is jax-mali code, FD-verified separately. The comparison runs in
both directions: a disagreement is a bug report against whichever side FD contradicts.
"""

import glob
import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from extension_sets import (
    EXT_ANCHOR_FLOOR,
    SET1_CONTRAST,
    check_bed_decomposition,
    decompose,
    ext_sets,
    hop_from_extension,
)

from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    import jax

    from jaxmali.solver.fo.assembly import FOGrid
    from jaxmali.solver.fo.head import FOBackend

pytestmark = [pytest.mark.petsc, pytest.mark.gradient]
pytest.importorskip("petsc4py")

_SPY = 31536000.0
# Measured. mismip agrees to 1.2e-08..5.4e-08 on all four parameters with identical support;
# humboldt does not, and its disagreement is localised (see the humboldt row below), so it is
# asserted as a described structure rather than banded away.
_AGREE = {"assemblytruth_mismip8km": 1.0e-6, "assemblytruth_stiffness8km": 1.0e-6}
_LOCALISED = ("assemblytruth_humboldt3km",)
# Per-parameter exclusion. Excluding humboldt wholesale would be three parameters too many: with the
# reference authored so that bedTopography does not share an adjoint call (the collision),
# thickness/muFriction/stiffnessFactor agree at 5.6e-11 / 9.96e-11 / 1.03e-10, tighter than the two
# wholesale-agreeing fixtures reach. Only bedTopography diverges, at 0.6756: the live value, from
# the call registering all four (shim on). 0.3103 is shim-off and 0.3295 is the retired bed-alone
# partition; neither is what this gate reads. Excusing the other three would be the error in
# reverse: carrying a fixture as "diverges" when it agrees at machine precision hides a regression
# in it just as surely as a widened band hides a defect.
_PER_PARAM_AGREE = 1.0e-9
# A declared refusal, not a permitted inaccuracy. bedTopography is not compared on a fixture with
# MovingTop-inconsistent extension targets, because no deck configuration produces a correct value
# there — the deck space was enumerated, not abandoned:
#
#   (bed,) alone                 bed 0.3295, nnz 464   — no geometry path at all
#   (bed,thickness) shim on      bed 0.6756, thickness exact
#   (bed,thickness) shim off     bed 0.3103, thickness 0.193
#   (bed,thickness) no bed files bed 0.3103 (bitwise same as shim off), 0.193
#
# No cell gives a correct thickness and a correct bed, and the best bed is still 0.3103 — localised
# 0.963 on marine-extension cells, agreeing to 3.2e-04 away from the margin. Refusing is the honest
# response: a relaxed band would say "our answer may be wrong and that is fine".
_REFUSED = {"assemblytruth_humboldt3km": ("bedTopography",)}
# The mitigation's own regression guard (acceptance control (b)). The bank's
# manifest records which wrt groups produced it; a bank authored in one call is
# corrupted in every parameter, so the gate must refuse it rather than compare
# against it. This is a different assertion from "bed stays divergent" — that one
# watches the physics, this one watches how the reference was made.
_BED_MUST_NOT_SHARE_WITH = ("muFriction", "stiffnessFactor")
# dome2km is excluded from the comparison and gated for why (below): its
# J^T system is singular, so lambda is not defined there at all.
_SINGULAR = ("assemblytruth_dome2km",)
# ============================================================================
#
# The four-set decomposition, asserted.
#
# Two different claims, one per class. A floor on the agreeing three's extension share would assert
# nothing: their extension shares are 0.2335 / 0.0189 / 0.0556 because their divergence is round-off
# (rel 5.6e-11 / 1.0e-10 / 8.8e-11), and a floor on the spatial distribution of round-off asserts
# nothing (floors of 0.70 / 0.15 / 0.25, taken on a bank where thickness/mu/stiffness shared bed's
# adjoint call, fail three of four rows). So:
# * bedTopography — a real divergence, anchored on the extension set. Assert the anchoring, the
#   set-1-vs-set-2 contrast the predicate is supposed to discriminate, and the counterfactual below.
# * the agreeing three — round-off, therefore spatially unstructured. Assert that their mass tracks
#   the uniform-area expectation instead. This is the external element the implementation does not
#   supply: "what a floor looks like spatially", measured on the identical code path.
#
# And the counterfactual is the load-bearing one, because `rel` is a max over cells and a refusal is
# only honest if the un-refused cells are correct. Measured: zeroing the 15 inconsistent targets
# leaves rel 0.4765; zeroing all 36 targets leaves 0.4765; zeroing all 56 extension cells still
# leaves 0.0978 — eight orders above the 1e-9 floor. The defect is local in dF/dtheta and non-local
# in dJ/dtheta because the adjoint is a global solve, so no cell-set-scoped refusal can reach the
# floor, and a per-cell capability table is not owed: it cannot work. The refusal is fixture-scoped,
# by `_has_inconsistent_targets`.
_TAIL_WITHIN_4_HOPS = 0.85  # of set 4's mass; measured 0.944
_FLOOR_ANCHOR_CEILING = 4.0  # agreeing params' hop-0 share / uniform expectation
_NC2_DRAWS = 2000  # permutation draws for the predicate control (free: 36 cells)
_NC2_ALPHA = 0.05  # the predicate must beat chance at this level; measured p ~0.03


def _albany_u_star(root: str, grid: "FOGrid") -> np.ndarray:
    """Albany's banked u* on ``grid``'s node numbering, by gid.

    Padding-aware: the shipping construction is the padded fixed-capacity one, whose padded nodes
    carry gid -1 and whose value there is the homogeneous Dirichlet 0 — so they read 0 rather than
    looking the gid up.

    Args:
        root: The bundle's directory.
        grid: Our FO grid.

    Returns:
        Albany's velocity on the grid's nodes.
    """
    from jaxmali.solver.mali import dofmap as dm

    gids = np.asarray(dm.read_mm_array(os.path.join(root, "rhs_map-000.mm")))[0::2].astype(np.int64)
    gp = {g: i for i, g in enumerate(gids)}
    gid0 = np.asarray(grid.node_gid0)
    real = gid0 >= 0
    i0 = np.array([gp[2 * g] for g in gid0[real]])
    i1 = np.array([gp[2 * g + 1] for g in gid0[real]])
    last = sorted(glob.glob(os.path.join(root, "sol-*.mm")))[-1].rsplit("-", 1)[1][:-3]
    s = np.asarray(dm.read_mm_array(os.path.join(root, f"sol-{last}.mm")))
    u = np.zeros((gid0.size, 2))
    u[real, 0], u[real, 1] = s[i0], s[i1]
    return u


def _root_of(manifest_path: str) -> str:
    """The bundle directory a manifest sits two levels under.

    Args:
        manifest_path: The manifest.

    Returns:
        The bundle's directory.
    """
    return os.path.dirname(os.path.dirname(manifest_path))


def _has_inconsistent_targets(root: str) -> bool:
    """Whether this fixture carries the defect at all: the predicate, not a list.

    Delegates to `ext_sets`, the one implementation.

    Args:
        root: The bundle's directory.

    Returns:
        Whether any extension target's MovingTop surface misses.
    """
    return bool(ext_sets(root)[0].size > 0)


def _assert_partitioned(manifest_path: str) -> None:
    """Acceptance control (b): refuse a bank authored in one adjoint call.

    Registering ``bedTopography`` alongside another parameter corrupts that parameter, not only its
    own (measured: thickness 3.24x, mu and stiffness both wrong, all four exact once bed is
    separated). The manifest records the partition; without this check the mitigation silently
    regresses the next time anyone authors a bank, and the gate would compare against a corrupted
    reference while passing.

    Args:
        manifest_path: The bank's manifest.
    """
    import json

    if not os.path.exists(manifest_path):
        pytest.skip(f"no manifest beside the bank ({manifest_path}) — provenance unknown")
    man = json.load(open(manifest_path))
    taken = man.get("wrt_taken_from")
    if taken is None:
        # A manifest without `wrt_taken_from` was authored in one call. That is only harmful where
        # the mechanism exists — the substituted bed is written at
        # MovingTop-inconsistent extension targets, and every staged fixture
        # except humboldt has zero of them (asserted per fixture by
        # test_marine_extension_defect_footprint_is_computed_not_narrated).
        # Measured: re-authoring mismip8km with the partition is bitwise
        # identical on all four parameters. So the demand is conditional, not
        # blanket — a blanket one would fail three fixtures for a defect they
        # cannot carry.
        if _has_inconsistent_targets(_root_of(manifest_path)):
            pytest.fail(
                f"{manifest_path} records no 'wrt_taken_from', so it was authored in ONE "
                "call — and this fixture HAS MovingTop-inconsistent extension targets, "
                "where that corrupts every parameter in the call: the bank is not this "
                "fixture's reference."
            )
        return
    # bedTopography's own call may register anything: its value is measured
    # bitwise identical with and without companions (it corrupts them, not
    # itself), and a partial call can be refused outright by the inert-field
    # guard on a non-unit-stiffness fixture. What must never happen is the
    # reverse — another parameter taken from a call that registered bed.
    for name in _BED_MUST_NOT_SHARE_WITH + ("thickness",):
        if "bedTopography" in set(taken.get(name, [])):
            pytest.fail(
                f"the bank's {name} was taken from a call that also registered "
                f"bedTopography ({manifest_path}) — the corrupting configuration."
            )


def _artifact(name: str, **arrays: np.ndarray) -> None:
    """Save arrays to an npz in the run's artifacts directory.

    Args:
        name: The file's name.
        **arrays: The arrays, by name.
    """
    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


def _run(suite_bundle: Callable[[str], str], bundle: str, *, divergence_ok: bool = False) -> tuple:
    """Run the bundle's cross adjoint against Albany's banked gradients.

    ``divergence_ok`` lets the singular row keep the backend and the achieved residual when the
    transpose solve raises (FGMRES reports an inconsistent system as a divergence, where a
    plain-GMRES loop reports converged on its preconditioned estimate with the true residual at
    ~3e+07). Every other row keeps the raise.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle's name.
        divergence_ok: Whether a diverged transpose solve is kept rather than raised.

    Returns:
        ``(backend, our gradients, reference, relative errors, residual norm at Albany's u, the
        transpose solve's true residual)``.

    Raises:
        RuntimeError: The transpose solve diverged and ``divergence_ok`` is false.
    """
    loaded = _load_the_bundle(bundle, suite_bundle)
    # The shipping grid, padded fixed-capacity. Albany's banked u* embeds by gid, padded nodes at
    # their Dirichlet 0, so the comparison runs on the path that ships rather than on a culled build
    # production does not use.
    f_norm, u_alb = _residual_at_albanys_u(loaded)

    names = tuple(
        sorted(
            n[5:]
            for n in loaded.ref.files
            if n.startswith("dgdp_") and n[5:] in loaded.be.capabilities.differentiable
        )
    )
    diverged = None
    try:
        grads = loaded.be.adjoint(loaded.cot, wrt=names, fields=None, guess=(u_alb,))
    except RuntimeError as e:
        if not divergence_ok or "transpose solve diverged" not in str(e):
            loaded.be.close()
            raise
        grads, diverged = None, str(e)
    # `last_adjoint_residual` is set before the divergence raise, so the achieved
    # true residual is readable either way
    lam_resid = loaded.be.last_adjoint_residual
    rel = _relative_errors(grads, loaded, names)
    _artifact(
        f"fo_cross_adjoint_{bundle}.npz",
        f_at_albany_ustar=np.array([f_norm]),
        lambda_true_residual=np.array([lam_resid]),
        transpose_diverged=np.array([diverged is not None]),
        **{f"rel_{n}": np.array([rel[n]]) for n in rel},
        **{f"ours_{n}": np.asarray(grads[n]) for n in (names if grads is not None else ())},
        **{f"mali_{n}": np.asarray(loaded.ref[f"dgdp_{n}"]) for n in names},
    )
    print(
        f"\ncross adjoint [{bundle}]: ||F at Albany u*||/sqrt(n)={f_norm:.3e} "
        f"lambda_resid={lam_resid:.3e} rel={ {k: f'{v:.3e}' for k, v in rel.items()} }"
        + (f" DIVERGED: {diverged}" if diverged else "")
    )
    loaded.be.last_cross_divergence = diverged
    return loaded.be, grads, loaded.ref, rel, f_norm, lam_resid


def _relative_errors(
    grads: dict, loaded: types.SimpleNamespace, names: tuple
) -> "dict[Any, float]":
    """Each parameter's relative error against the reference gradient.

    Args:
        grads: Our gradient, by parameter.
        loaded: The bundle's directory, reference, cotangent, backend and state.
        names: The parameters compared.

    Returns:
        ``rel``.
    """
    rel = {}
    if grads is not None:
        for n in names:
            a, b = np.asarray(grads[n]), np.asarray(loaded.ref[f"dgdp_{n}"])
            rel[n] = float(np.abs(a - b).max() / max(float(np.abs(b).max()), 1e-300))
    return rel


def _residual_at_albanys_u(loaded: types.SimpleNamespace) -> tuple:
    """Our residual's norm at Albany's banked velocity, on the shipping grid.

    Args:
        loaded: The bundle's directory, reference, cotangent, backend and state.

    Returns:
        ``(f_norm, u_alb)``.
    """
    import jax.numpy as jnp

    from jaxmali.solver.fo.assembly import fo_residual

    g0, ff, _fg = loaded.be.construct(loaded.theta)
    u_alb = _albany_u_star(loaded.root, g0)
    f_alb = np.asarray(
        fo_residual(
            jnp.asarray(u_alb),
            g0,
            {k: v for k, v in ff.items() if k != "dirichlet_values"},
            dirichlet_values=ff.get("dirichlet_values"),
            coords=cast("jax.Array | None", np.asarray(g0.coords)),
        )
    )
    f_norm = float(np.linalg.norm(f_alb) / np.sqrt(f_alb.size))
    return f_norm, u_alb


def _load_the_bundle(bundle: str, suite_bundle: Callable[[str], str]) -> types.SimpleNamespace:
    """Load a bundle's adjoint reference and its backend at MALI's configuration.

    Args:
        bundle: The bundle's name.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``be``, ``cot``, ``ref``, ``root``, ``theta``, by name.
    """
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle(bundle)
    path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(path):
        pytest.skip(f"no adjoint reference banked for {bundle}")
    ref = np.load(path)
    _assert_partitioned(os.path.join(root, "adjoint_reference", "manifest.json"))
    cot = ref["cotangent"]
    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    theta = be.theta(None)
    return types.SimpleNamespace(be=be, cot=cot, ref=ref, root=root, theta=theta)


@pytest.mark.parametrize("bundle", sorted(_AGREE))
def test_cross_adjoint_agrees(suite_bundle: Callable[[str], str], bundle: str) -> None:
    """Check where the two implementations agree, they agree to the derived floor.

    The floor is derived, not an inherited constant.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle's name.
    """
    be, _grads, _ref, rel, f_norm, lam_resid = _run(suite_bundle, bundle)
    try:
        assert lam_resid is not None and lam_resid < 1.0e-8, (
            f"lambda's TRUE residual {lam_resid:.3e} is too loose for this to be a "
            "dF/dtheta comparison rather than a lambda comparison"
        )
        worst = max(rel.values())
        assert worst <= _AGREE[bundle], (
            f"{bundle}: worst dgdp disagreement {worst:.3e} exceeds {_AGREE[bundle]:.0e}; "
            f"the floors are ||F at Albany u*|| {f_norm:.3e} and lambda {lam_resid:.3e}, "
            "which cannot explain it — diagnose, do not widen"
        )
    finally:
        be.close()


@pytest.mark.parametrize("bundle", _SINGULAR)
def test_cross_adjoint_is_undefined_on_a_singular_operator(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """Check the cross adjoint is undefined on dome2km's singular operator.

    dome2km is excluded from the comparison, and this gates the reason rather than leaving it a
    comment.

    The carved one-pin shelf has an exactly null rigid rotation about its single pinned node
    (lambda/lambda_max = 9e-18, zero strain so zero viscous resistance, no friction afloat). J is
    therefore singular and ``J^T lambda = g`` is inconsistent for a general cotangent — lambda does
    not exist, and the measured true residual is ~3e+07, not a tolerance question. A cross row here
    would compare two arbitrary points of a null space.

    Asserted positively: if the transpose solve ever converges on this fixture, the operator's null
    space is gone and the exclusion must be re-examined.

    And the solver says so itself. A plain-GMRES refinement loop reads a true residual of ~3e+07
    beside a KSP that reports converged: the six-decade gap between GMRES's preconditioned estimate
    and the truth under this nonlinear preconditioner, at its extreme. FGMRES converges the true
    residual, so on an inconsistent system it reaches its iteration cap and reports diverged (reason
    -3), and `adjoint()` raises rather than returning an arbitrary point of the null space. The row
    asserts both halves of the honest reading: the residual is large and the solve reported the
    divergence.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle's name.
    """
    be, grads, _ref, _rel, _f, lam_resid = _run(suite_bundle, bundle, divergence_ok=True)
    try:
        assert lam_resid is not None and lam_resid > 1.0e-3, (
            f"{bundle}'s transpose solve CONVERGED (residual {lam_resid:.3e}) — the one-pin "
            "shelf's exact null mode is gone, so this fixture's exclusion from the cross "
            "comparison needs re-deriving, not assuming"
        )
        assert grads is None and be.last_cross_divergence, (
            f"{bundle}'s transpose solve returned a gradient at a true residual of "
            f"{lam_resid:.3e} without reporting a divergence — FGMRES on the true "
            "residual must not report CONVERGED on an inconsistent system"
        )
    finally:
        be.close()


@pytest.mark.parametrize("bundle", _LOCALISED)
def test_cross_adjoint_humboldt_characterisation(
    suite_bundle: Callable[[str], str], bundle: str
) -> None:
    """Characterisation only — this row measures and banks the gap; it does not accept it.

    The acceptance twin below is skipped and is the row the fix must un-skip.

    **The divergence is MALI's gradient, not ours.** "Ours reads ~0 at marine-extension targets
    where MALI reads 6.608" reads as a missing term on our side; measured, that is backwards:

    * both forwards move identically under a thickness perturbation at an extension source —
      ``||du/dH||`` compared as vectors over all 6513 edges, 8.60e-06 relative at cell 39 and
      8.38e-06 at 1773, cosine 1.0000000000. Our forward is not missing the routing.
    * MALI's own FD of MALI's own forward, at this bank's cotangent, is **0.3086 / 0.3467 / 0.4914 /
      0.5274** of MALI's own banked dgdp at cells 1488 / 1773 / 952 / 39 — and reproduces our
      adjoint to **5e-08** (``mali_side_fd_thickness_humboldt3km.npz``). MALI-side alone; the cross
      gate does not enter that measurement, because using it would be circular.
    * Our adjoint is FD-verified against our own forward at 9 of the 10 cells carrying 80% of the
      thickness gap (1.000000-1.000259); cell 954, 1.4% of the gap, is unprobed.

    So the divergence is a defect in ``solver/mali/``'s gradient path, and the banked reference is
    invalid at these cells. It is a blind spot of the other two checks: bitwise-vs-MALI compares
    outputs at a given state and FD-vs-adjoint shares the adapter, so a perturbed-thickness gradient
    error is invisible to both.

    Localised to the routed-in term — Albany's raw dgdp at the extension targets, 3.5x larger on the
    15 MovingTop-inconsistent targets than on the other 21. The transpose arithmetic is excluded
    (both sides weight by the same autodiff'd ``d(thick_ext)/dH[src]``). What remains is the
    thickness-registered deck plus ``marshal.movingtop_consistent_bed`` (adapter — ours) versus
    Albany's C++ MovingTop/DistParamDeriv (**fork change — stop and return first**).

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle's name.
    """
    be, grads, ref, rel, f_norm, lam_resid = _run(suite_bundle, bundle)
    try:
        cell_mask, ext = _the_extension_cells(be)
        share, worst_cells = _extension_share_and_worst_cells(ext, grads, ref, rel)
        _artifact(
            f"fo_cross_divergence_{bundle}.npz",
            f_at_albany_ustar=np.array([f_norm]),
            lambda_true_residual=np.array([lam_resid]),
            **{f"rel_{n}": np.array([v]) for n, v in rel.items()},
            **{f"extshare_{n}": np.array([v]) for n, v in share.items()},
            **{f"worst_{n}": worst_cells[n] for n in worst_cells},
            extension_cells=np.flatnonzero(ext),
        )
        print(
            f"cross divergence [{bundle}] rel={ {k: f'{v:.3e}' for k, v in rel.items()} } "
            f"extension-cell share={ {k: f'{v:.3f}' for k, v in share.items()} }"
        )

        # ---- the four-set decomposition, asserted ---------------------------
        # Zero extra solves: this reuses `grads` and `ref` the row already holds.
        dc = _the_decomposition_on_the_extension_sets(bundle, grads, ref, rel, suite_bundle)
        cfs = _assert_the_sets_partition_and_the_counterfactual(bundle, cell_mask, dc)
        # (D) the counterfactual. This is the assertion that refutes a per-cell
        # capability table as the disposition: the mechanism's own footprint is
        # 56 cells, and zeroing all of them leaves the gate eight orders above
        # its floor, because the adjoint is a global solve. A refusal is only
        # honest if the un-refused cells are correct, so no cell-set-scoped
        # refusal is available and the refusal must be fixture-scoped.
        assert cfs.cf["fix_all_56"] > 1.0e3 * _PER_PARAM_AGREE, (
            f"zeroing all 56 marine-extension cells brings rel to {cfs.cf['fix_all_56']:.4e}, "
            f"within 1000x of the {_PER_PARAM_AGREE:.0e} floor. That would make a "
            "PER-CELL refusal viable and the record argues from the opposite "
            "measurement (0.0978) — re-open the capability-table shape question"
        )
        assert cfs.cf["fix_set1"] < cfs.cf["live"], (
            f"zeroing the {cfs.s1.size} MovingTop-inconsistent targets leaves rel unchanged at "
            f"{cfs.cf['fix_set1']:.4e} — the worst cell is not one of them, so the mechanism "
            "the record names is not what sets this gate's value"
        )
        # (E) set 4 is the same defect's tail, not a fourth mechanism: its mass is
        # concentrated next to the extension set and the hop profile decays.
        bd = _assert_the_bed_misfit_decays_from_the_extension(dc, rel)
        # NC2: drop the inconsistent-target condition and keep only the sizes — a permutation
        # control. Relabel which 15 of the 36 targets are "set 1" at random, 200 times, and ask
        # whether the predicate's own labelling is distinguishable from an arbitrary one. Merging
        # the two sets instead would not work as a control: it leaves set 2 empty, the per-cell
        # ratio goes to infinity, and the contrast assert passes vacuously — an nc that cannot fail.
        _assert_set1_contrast_beats_permutations(bd, cfs, dc)
        # The only assertion: the characterisation is non-vacuous. It must
        # keep measuring a real, resolvable gap — the floors cannot explain
        # it, so it is a defect, not noise.
        _assert_the_agreeing_parameters_agree(bundle, ext, lam_resid, rel, suite_bundle)
    finally:
        be.close()


def _assert_the_agreeing_parameters_agree(
    bundle: str,
    ext: np.ndarray,
    lam_resid: float | None,
    rel: dict,
    suite_bundle: Callable[[str], str],
) -> None:
    """Assert the adjoint converged and every parameter not refused agrees.

    Args:
        bundle: The bundle's name.
        ext: Whether each cell is on the extension.
        lam_resid: The transpose solve's true residual.
        rel: Each parameter's relative error.
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    assert ext.any(), f"{bundle} has no marine extension — this row measures nothing"
    assert lam_resid is not None and lam_resid < 1.0e-8, (
        f"lambda residual {lam_resid:.3e}: too loose to attribute the gap to dF/dtheta"
    )
    # The three that now agree are asserted, not characterised. This is the
    # row that would catch a regression in the re-authored bank or in the
    # wrt partitioning that produced it.
    open_params = _REFUSED.get(bundle, ())
    agreeing = {n: v for n, v in rel.items() if n not in open_params}
    worst = max(agreeing.values()) if agreeing else 0.0
    assert agreeing, f"{bundle}: every parameter is excused — the row asserts nothing"
    assert worst <= _PER_PARAM_AGREE, (
        f"{bundle}: parameters {sorted(agreeing)} must agree to "
        f"{_PER_PARAM_AGREE:.0e}; worst is {worst:.3e}. These reached ~1e-10 once "
        "bedTopography stopped sharing an adjoint call (the wrt partition recorded "
        "in the bank's manifest) — a regression here means the partition was lost, "
        "the bank was re-authored in one call, or the kernel moved."
    )
    # The refusal is asserted in both directions. It must be declared in the
    # bank's manifest (so a consumer cannot read the array as validated), and
    # the fixture must actually carry the mechanism (so the refusal cannot
    # quietly outlive the defect that justifies it).
    import json as _json

    root = suite_bundle(bundle)
    man_path = os.path.join(root, "adjoint_reference", "manifest.json")
    man = _json.load(open(man_path)) if os.path.exists(man_path) else {}
    for n in open_params:
        assert n in set(man.get("unvalidated", ())) or n in set(man.get("refused", {})), (
            f"{bundle}: {n} is refused by this gate but the bank's manifest does not "
            f"declare it unvalidated ({man_path}). A consumer would read the array as "
            "validated. Re-author, or drop the refusal."
        )
        assert rel[n] > 1.0e-3, (
            f"{bundle}: {n} now agrees to {rel[n]:.3e} — the refusal has outlived its "
            "cause. Remove it from _REFUSED and assert it, rather than leaving a "
            "correct parameter permanently excused."
        )
    assert _has_inconsistent_targets(root) or not open_params, (
        f"{bundle} has NO MovingTop-inconsistent extension targets, so the refusal of "
        f"{open_params} has no mechanism to justify it — drop it."
    )
    assert max(rel.values()) > 1.0e-3, (
        f"{bundle} now agrees to {max(rel.values()):.3e} — the recorded divergence is "
        "GONE, which is a finding: un-skip the acceptance twin and move this fixture "
        "into the agreeing set"
    )


def _assert_set1_contrast_beats_permutations(
    bd: dict, cfs: types.SimpleNamespace, dc: types.SimpleNamespace
) -> None:
    """Assert the inconsistent targets' contrast beats random relabellings.

    Args:
        bd: The bed's decomposition.
        cfs: The counterfactual and the two target sets.
        dc: The decomposition, the sets and the bed misfit.
    """
    tgts = np.concatenate([cfs.s1, cfs.s2])
    # The statistic is the empirical p-value, stated rather than a quantile: 36 targets is a
    # small set, the margin is modest, and a reader is entitled to the number rather than a
    # pass/fail. Note the control can fail — the max draw exceeds the true contrast — which is
    # what makes it evidence rather than an instrument that cannot fire.
    rng = np.random.default_rng(2026)
    pick = np.argsort(rng.random((_NC2_DRAWS, tgts.size)), axis=1)
    m1 = dc.d_bed[tgts[pick[:, : cfs.s1.size]]].mean(axis=1)
    m2 = dc.d_bed[tgts[pick[:, cfs.s1.size :]]].mean(axis=1)
    perm = m1 / m2
    assert perm.size == _NC2_DRAWS and np.isfinite(perm).all(), (
        "NC2 did not APPLY: the permutation control produced no usable draws"
    )
    true_contrast = bd["mean1"] / bd["mean2"]
    pval = float((perm >= true_contrast).mean())
    print(
        f"NC2 permutation control: true contrast {true_contrast:.3f}, "
        f"{_NC2_DRAWS} random relabellings median {float(np.median(perm)):.3f}, "
        f"max {float(perm.max()):.3f}, empirical p = {pval:.4f}"
    )
    assert pval < _NC2_ALPHA, (
        f"the predicate's own labelling of {cfs.s1.size}-of-{tgts.size} targets gives "
        f"contrast {true_contrast:.3f}, which {_NC2_DRAWS} RANDOM relabellings of the "
        f"same sizes reach with probability {pval:.4f} (>= {_NC2_ALPHA}). The MovingTop "
        "test is then not selecting the cells that carry the divergence, and a refusal "
        "scoped by it is scoping on nothing — this is the control that makes "
        "_check_bed_decomposition's contrast assert mean something rather than merely "
        "be satisfiable"
    )
    assert float(np.median(perm)) < SET1_CONTRAST, (
        f"a RANDOM relabelling already clears the {SET1_CONTRAST} contrast threshold "
        f"at the median ({float(np.median(perm)):.3f}), so that threshold cannot "
        "distinguish the predicate from chance — raise it"
    )


def _assert_the_bed_misfit_decays_from_the_extension(
    dc: types.SimpleNamespace, rel: dict
) -> "dict[str, Any]":
    """Assert the bed misfit sits on the extension and decays with hop distance.

    Args:
        dc: The decomposition, the sets and the bed misfit.
        rel: Each parameter's relative error.

    Returns:
        ``bd``.
    """
    bd = dc.dec["bedTopography"]
    assert bd["tail_within_4"] >= _TAIL_WITHIN_4_HOPS, (
        f"only {bd['tail_within_4']:.3f} of the off-extension divergence lies within 4 "
        f"hops of the extension set (recorded 0.944, floor {_TAIL_WITHIN_4_HOPS}). A "
        "diffuse remainder would be a FOURTH MECHANISM with its own footprint, which is "
        "the reading the record excludes"
    )
    assert all(a >= b for a, b in zip(bd["bands"], bd["bands"][1:])), (
        f"bed's hop-band profile {[f'{b:.4f}' for b in bd['bands']]} is not monotone "
        "decreasing away from the extension set — a J^-T tail decays, so a bump means "
        "a second source somewhere out in the interior"
    )
    # (F) the external element: what a floor looks like spatially, measured on the identical
    # code path. The agreeing parameters' |d| is round-off, so it must track the uniform-area
    # expectation rather than anchoring on the extension set — and bed must not.
    for n in ("muFriction", "stiffnessFactor"):
        dd = dc.dec[n]
        if dd is None:
            continue
        ratio = dd["anchor"] / dd["uniform_hop0"]
        assert ratio <= _FLOOR_ANCHOR_CEILING, (
            f"{n} agrees to {rel[n]:.3e} (round-off) yet puts {dd['anchor']:.4f} of its "
            f"|d| on the extension set, {ratio:.2f}x the {dd['uniform_hop0']:.4f} "
            f"uniform-area expectation. Either its divergence is no longer round-off, or "
            "this control no longer establishes what an unstructured floor looks like — "
            "and without it bed's anchoring claim has no reference"
        )
    bed_ratio = bd["anchor"] / bd["uniform_hop0"]
    assert bed_ratio >= 5.0 * _FLOOR_ANCHOR_CEILING, (
        f"bed's anchoring is only {bed_ratio:.2f}x the uniform-area expectation, not "
        "separated from the agreeing parameters' floor behaviour"
    )

    # ---- the two negative controls, injections asserted to land ---------
    # NC1: perturb the recorded share. An nc that did not apply looks exactly like an nc that
    # did not fire, so the injection is checked before its verdict is read.
    nc1_floor = bd["anchor"] + 0.05
    assert nc1_floor > EXT_ANCHOR_FLOOR, (
        "NC1 did not APPLY: the raised floor is not above the real one"
    )
    with pytest.raises(AssertionError, match="marine-extension cells"):
        check_bed_decomposition(bd, floor=nc1_floor)
    return bd


def _assert_the_sets_partition_and_the_counterfactual(
    bundle: str, cell_mask: np.ndarray, dc: types.SimpleNamespace
) -> types.SimpleNamespace:
    """Assert the four sets partition the mesh, and book the counterfactual.

    Args:
        bundle: The bundle's name.
        cell_mask: The cell mask.
        dc: The decomposition, the sets and the bed misfit.

    Returns:
        ``cf``, ``s1``, ``s2``, by name.
    """
    s1, s2, s3, _s4 = dc.esets

    def _rel_without(*cell_sets: np.ndarray) -> float:
        z = dc.d_bed.copy()
        for s in cell_sets:
            z[s] = 0.0
        return float(z.max() / dc.mali_max)

    cf = {
        "live": float(dc.d_bed.max() / dc.mali_max),
        "fix_set1": _rel_without(s1),
        "fix_all_targets": _rel_without(s1, s2),
        "fix_all_56": _rel_without(s1, s2, s3),
    }
    _artifact(
        f"fo_cross_four_set_{bundle}.npz",
        set1=s1,
        set2=s2,
        set3=s3,
        hop=dc.hop,
        **{
            f"share_{n}_{k}": np.array([v])
            for n, dd in dc.dec.items()
            if dd
            for k, v in dd["share"].items()
        },
        **{f"anchor_{n}": np.array([dd["anchor"]]) for n, dd in dc.dec.items() if dd},
        **{f"bands_{n}": np.array(dd["bands"]) for n, dd in dc.dec.items() if dd},
        **{f"counterfactual_{k}": np.array([v]) for k, v in cf.items()},
    )
    print(
        f"four-set [{bundle}] "
        + "; ".join(
            f"{n}: {dd['share']['set1']:.4f}/{dd['share']['set2']:.4f}/"
            f"{dd['share']['set3']:.4f}/{dd['share']['set4']:.4f}"
            for n, dd in sorted(dc.dec.items())
            if dd
        )
        + f" | counterfactual rel {cf}"
    )

    # (A) the sets partition the mesh — every cell in exactly one.
    assert s1.size + s2.size + s3.size + _s4.size == cell_mask.size, (
        "the four sets do not partition the mesh, so the shares below are not "
        "a decomposition of anything"
    )
    assert np.intersect1d(np.concatenate([s1, s2]), s3).size == 0, (
        "a cell is both an extension target and a non-target source"
    )
    # (B)+(C) bed is a real divergence, anchored, with the predicate's contrast.
    check_bed_decomposition(dc.dec["bedTopography"])
    return types.SimpleNamespace(cf=cf, s1=s1, s2=s2)


def _the_decomposition_on_the_extension_sets(
    bundle: str, grads: dict, ref: dict, rel: dict, suite_bundle: Callable[[str], str]
) -> types.SimpleNamespace:
    """The four-set decomposition of each parameter's misfit, and the bed misfit.

    Args:
        bundle: The bundle's name.
        grads: Our gradient, by parameter.
        ref: The adjoint reference.
        rel: Each parameter's relative error.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        ``d_bed``, ``dec``, ``esets``, ``hop``, ``mali_max``, by name.
    """
    root = suite_bundle(bundle)
    esets = ext_sets(root)
    hop = hop_from_extension(root, esets)
    sets = (esets, hop)
    dec = {
        n: decompose(np.abs(np.asarray(grads[n]) - np.asarray(ref[f"dgdp_{n}"])), sets)
        for n in sorted(rel)
    }
    # The counterfactual, which is what decides the refusal's shape. `rel` is
    # a max, so "which cells carry the mass" does not answer "would refusing
    # them close the gate". Zero each candidate cell set and re-read.
    d_bed = np.abs(np.asarray(grads["bedTopography"]) - np.asarray(ref["dgdp_bedTopography"]))
    mali_max = max(float(np.abs(np.asarray(ref["dgdp_bedTopography"])).max()), 1e-300)
    return types.SimpleNamespace(d_bed=d_bed, dec=dec, esets=esets, hop=hop, mali_max=mali_max)


def _extension_share_and_worst_cells(ext: np.ndarray, grads: dict, ref: dict, rel: dict) -> tuple:
    """Each parameter's misfit share on the extension and its five worst cells.

    Args:
        ext: Whether each cell is on the extension.
        grads: Our gradient, by parameter.
        ref: The adjoint reference.
        rel: Each parameter's relative error.

    Returns:
        ``(share, worst_cells)``.
    """
    share, worst_cells = {}, {}
    for n in sorted(rel):
        d = np.abs(np.asarray(grads[n]) - np.asarray(ref[f"dgdp_{n}"]))
        share[n] = float(d[ext].sum() / d.sum()) if d.sum() > 0 else 0.0
        worst_cells[n] = np.argsort(-d)[:5]
    return share, worst_cells


def _the_extension_cells(be: "FOBackend") -> tuple:
    """The cell mask and the marine extension's cells at the bundle's state.

    Args:
        be: The FO backend.

    Returns:
        ``(cell_mask, ext)``.
    """
    theta = be.theta(None)
    _keep, cell_mask, sel = be.edge_semantics(theta)
    ext = np.zeros(cell_mask.size, dtype=bool)
    ext[np.asarray(sel.extension.target)] = True
    ext[np.unique(np.asarray(sel.extension.source))] = True
    return cell_mask, ext


@pytest.mark.parametrize("bundle", _LOCALISED)
def test_cross_adjoint_humboldt_acceptance(suite_bundle: Callable[[str], str], bundle: str) -> None:
    """The acceptance row the fix must un-skip.

    Contract: humboldt's dgdp must agree with Albany's to the derived floor — the same bound the
    agreeing fixtures meet (they read 1.2e-08..5.4e-08 against floors of ||F at Albany u*|| ~2e-06
    and lambda ~1e-09) — on all four shared parameters, with no set of cells excused.

    Measured (live bank, bed in its own adjoint call): bedTopography **6.756e-01**; thickness
    5.6e-11, muFriction 1.0e-10, stiffnessFactor 8.8e-11. Only one parameter is refused here, not
    four.

    Un-skip by one of two routes:

      (a) the mechanism disappears. The skip below is conditional on the
          computed predicate, so if ``ext_sets`` ever reports zero
          MovingTop-inconsistent targets on this fixture the row runs and
          asserts the contract. It cannot outlive its cause silently.
      (b) MALI's gradient path at marine extension is fixed, which means
          anchoring Albany's geometry to the input mesh (a fork change: stop
          and return with the diff first), because the shim is
          required for forward fidelity and Albany has no correct
          sensitivity to return where it differentiates a fabrication. Then
          re-validate with FD on the MALI side alone (this cross row cannot
          serve — it is the thing being re-earned), re-author
          ``adjoint_reference.npz`` from the fixed path, and only then
          re-run this row.

    Do not un-skip by widening the bound or excluding cells, and do not re-bank to make the diff go
    away (FD earns a reference, it does not check one). **And do not scope the refusal by cell
    set**: zeroing all 56 extension cells still leaves rel 0.0978, because the adjoint is a global
    solve, so a per-cell capability table cannot deliver an honest refusal and is not owed.

    Why the owned solver is not waiting on this: its bed gradient is gated on FO's own FD evidence,
    which reads full **1.000000** on both ``bedTopography`` and ``thickness`` against a 5.0e-3 band,
    severed 1.357247 / 1.428956. This row gates MALI's number, not ours.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The bundle's name.
    """
    root = suite_bundle(bundle)
    n_incon = int(ext_sets(root)[0].size)
    if n_incon:
        pytest.skip(
            f"MECHANISM PRESENT AND MEASURED — this fixture has no clean twin case: "
            f"{n_incon} MovingTop-inconsistent "
            f"marine-extension targets on {bundle}, where Albany differentiates a "
            "FABRICATED bathymetry (the solver-limits record). The refused parameter "
            "is bedTopography ALONE, at 6.756e-01; the other three agree at 1e-10. "
            "MALI's own FD reads 0.31-0.53 of MALI's own banked dgdp and matches OUR "
            "adjoint to 5e-08, so the defect is in solver/mali/, not in the "
            "solver under test. This skip is CONDITIONAL on the count above: it dies "
            "when the mechanism does"
        )
    # The mechanism is gone — the contract applies, with nothing excused.
    _be, _grads, _ref, rel, _f, _lam = _run(suite_bundle, bundle)
    worst = max(rel.values())
    assert worst <= _PER_PARAM_AGREE, (
        f"{bundle} reports ZERO MovingTop-inconsistent extension targets, so nothing "
        f"justifies a refusal here any more — but the gate reads {worst:.3e} against the "
        f"{_PER_PARAM_AGREE:.0e} floor, per parameter "
        + str({k: f"{v:.3e}" for k, v in rel.items()})
        + ". Either a DIFFERENT defect is now present (diagnose it, rule 1) or the "
        "predicate stopped detecting the one that was"
    )
