"""The owned FO solver's IFT adjoint vs central differences.

``lam = J^{-T} (P A')^T seed`` by ``KSPSolveTranspose`` on the retained (J, PC) the forward built,
then ``theta_bar = -(dF/dtheta)^T lam`` by ONE ``jax.vjp`` over the traced residual — every declared
``wrt`` from that single sweep.

Placement: tests/petsc/, the `petsc` marker. The cross-solver rows (``test_fo_cross_adjoint.py``)
are not here: this module is the FD-primary correctness gate for one backend.

Why FD at all: the compass bundles carry output.nc, globalStats.nc and logs, and no gradients, so FD
is the adjoint's primary reference. The banked FD numbers elsewhere are finite differences of the
MALI forward; ours is a different forward map, so those logged results do not stand for this gate.

The chain this closes, and what it does not close: (1) our forward == Albany's forward,
entry-by-entry on banked fills — done and banked, not re-run here; (2) our adjoint == d(our forward)
— this gate; (3) therefore our adjoint == d(Albany's forward), by composition. FD is
self-referential: it validates the adjoint against its own forward and says nothing about whether
that forward is right. Step 1 carries that.

Instrument reuse: the FD machinery is ``fd_harness.py``'s ``fd_refined`` (step-refined central FD;
contamination shows up as step dependence), and ``selection_stable`` keeps the steps whose
cell mask and extension sources do not move.

Why Humboldt, physically: the routing rows need a marine margin whose extension source is
well-determined. MISMIP+ is a y-symmetric channel, so its extension argmin is degenerate — measured
here, all 9 of its sources fail every candidate step on selection stability. humboldt carries 36
targets over 20 distinct sources with a real elevation gradient between them.

The marine-extension mechanism, because a reader will look for a call that is not here.
``extent.route_marine_extension_gradient`` is a seam post-process: Albany differentiates the
thickness it was handed, so it returns ``dJ/d(extended thickness)`` at the target and someone must
push it to the source cell it was copied from. Our path routes inside the traced graph —
``fem_geometry_columns`` scatters ``thick.at[ext.target].set(t_m / 1000)`` with ``t_m`` traced in
``h`` — so by the time the vjp returns there is nothing left at the target to route, and calling
that post-process would add zero. The convention both follow is the same one (extent.py's, above
``MarineExtension``): the integer selection is frozen at the linearization point, the FIELDS on top
of it are differentiable, and the transpose comes from autodiff rather than hand-written chain
factors. A routing frozen with its selection undercounts a source's sensitivity, and a fixture
where routing is structurally inert cannot see it: hence the coverage assert and the negative
control below.

Rows, cheapest discriminator first:

1. Routing pullback (no solve, no FD): a cotangent on the targets' extended thickness must pull back
   onto every source, zero at the targets, zero anywhere else. Localizes a routing failure in one
   vjp.
2. Coverage: the extension-source count is asserted > 0 — a fixture where routing is structurally
   inert fails here rather than skipping.
3. Negative control: sever the routing (stop_gradient at the scatter) and assert the sources'
   sensitivity collapses to exactly zero. Without it this gate passes because the routing happens to
   be traced, having verified nothing. Asserted at the vjp rather than through FD ratios: severing
   removes the term entirely, so exact zero is the strongest reading, and free.
4. FD per cell on extension sources, interior grounded and grounding line, with the filtered probes
   reported.
5. The adjoint solve cannot pollute row 4: lam's TRUE residual is computed (``multTranspose``, not
   GMRES's preconditioned report) and asserted, with the measured insensitivity recorded.
6. The elevation PATH, owed and free: ``route_marine_extension_gradient`` records "only the
   thickness path routes — Albany registers ice_thickness and not surface_height". That is a
   Sacado/ParamLib registration ceiling, not physics, and we have no such ceiling: jax.vjp returns
   every input's cotangent. Measured here as a number.

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
"""

import json
import os
import pathlib
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fd_harness import fd_refined

from jaxmali.parameterizations import extent
from jaxmali.reference import pin_mali_grid as _pin_mali_grid
from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from jax.typing import ArrayLike

    from jaxmali.core.controls import Controls
    from jaxmali.mesh.fem import FemGrid
    from jaxmali.parameterizations.extent import FemGeometrySelection
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext

# The PETSc backend gets its own marker, not `solver` (which means "requires the MALI/Albany
# container" and would silently change skip semantics in every module that carries it), and these
# rows sit in tests/petsc/.
pytestmark = [pytest.mark.petsc, pytest.mark.gradient]
pytest.importorskip("petsc4py")

_BUNDLE = "assemblytruth_humboldt3km"
# the FD agreement tolerance and the steps `fd_refined` refines over
_RTOL = 1e-4
_STEPS = (0.5, 0.05, 0.005)
_SEED = 20260818
#: three routing-weighted sources of the humboldt fixture, forced into the extension-source probe
#: set so every run measures them
_ROUTING_CELLS = (39, 883, 950)


def _artifact(name: str, **arrays: "ArrayLike") -> None:
    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


@pytest.fixture(scope="module")
def fo(suite_bundle: "Callable[[str], str]") -> "Iterator[dict]":
    """One warm FO backend at the bundle's state, with one adjoint evaluation.

    One warm FO backend at the bundle's own state, plus the linearization
    point's structure and one adjoint evaluation shared by every row.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.

    Yields:
        The backend, the state's structure and the adjoint.
    """
    from jaxmali.solver.fo.head import FOBackend

    # 1e-7, not the deck's 1e-5. The FD rows here earn the reference bank, and at deck tolerance
    # they cannot: measured on cell 18, |fd - adjoint| is 7.7e-04 at 1e-5 and 1.1e-07 at 1e-7, then
    # floors (1e-9 gives the same 1.1e-07), so the gap is entirely the forward's stopping rule and
    # an excess below ~1x tol carries no information about the adjoint. The shipped default stays at
    # 1e-5 — that is the solver's contract with Albany and was never the right setting for an
    # instrument measuring differences.
    template = suite_bundle(_BUNDLE)
    be = FOBackend(template, norm_f_scaled_tol=1.0e-7)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    theta = be.theta(None)
    u0 = be.solve({})
    cot = np.random.default_rng(_SEED).standard_normal(u0.shape)
    keep, cell_mask, sel = be.edge_semantics(theta)
    grid, ffields, fg = be.construct(theta)
    names = tuple(sorted(be.capabilities.differentiable))
    grads = be.adjoint(cot, wrt=names, fields=None, guess=be.last_seed)
    yield dict(
        backend=be,
        template=template,
        # u0 is shared: the base solve is already paid here, so a row needing it cites this rather
        # than re-solving at the same theta.
        u0=u0,
        seed=be.last_seed,
        theta=theta,
        cot=cot,
        keep=keep,
        cell_mask=cell_mask,
        sel=sel,
        fg=fg,
        grads=grads,
        names=names,
        cost0=float((cot * u0).sum()),
    )
    be.close()


def _fields_map(fo_: dict, sever: bool) -> "Callable[[ArrayLike], dict]":
    """``thickness -> the node-space fields`` at the frozen structure.

    With ``sever``, the marine-extension scatter is stop_gradient'd: the negative control, the
    routing severed.

    Args:
        fo_: The module's warm FO backend at the bundle's state, with one adjoint.
        sever: Whether the marine-extension scatter is cut from the gradient.

    Returns:
        The map.
    """
    from jaxmali.solver.fo.assembly import fo_state_fields

    be, th, sel = fo_["backend"], fo_["theta"], fo_["sel"]
    real = extent.extended_margin_fields

    def severed(*a: object, **kw: object) -> "tuple[jax.Array, jax.Array]":
        t, e = real(*cast("tuple[Any, ...]", a), **cast("dict[str, Any]", kw))
        return jax.lax.stop_gradient(t), jax.lax.stop_gradient(e)

    def f(h: "ArrayLike") -> dict:
        extent.extended_margin_fields = severed if sever else real
        try:
            ff, _ = fo_state_fields(
                be.static,
                fo_["fg"],
                fo_["cell_mask"],
                thickness=h,
                bed_topography=th["bedTopography"],
                mu_friction=th["muFriction"],
                temperature=th["temperature"],
                selection=sel,
            )
        finally:
            extent.extended_margin_fields = real
        return ff

    return f


def test_marine_extension_routing_pullback(fo: dict) -> None:
    """Row 1 + 2, the cheap discriminator: no solve, no FD.

    A cotangent on the targets' extended thickness must arrive at every source, and nowhere else.
    Zero at the targets is correct and not a defect — the target's own H never enters, which is what
    the extension means (``route_marine_extension_gradient``'s docstring states it for the seam
    form).

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    sel, fg = fo["sel"], fo["fg"]
    tgt = np.asarray(sel.extension.target)
    src = np.unique(np.asarray(sel.extension.source))

    ct = np.zeros(fg.node_cell.shape)
    ct[np.isin(fg.node_cell, tgt)] = 1.0
    _, vjp = jax.vjp(
        lambda h: _fields_map(fo, sever=False)(h)["thickness"],
        jnp.asarray(fo["theta"]["thickness"]),
    )
    (pull,) = vjp(jnp.asarray(ct))
    pull = np.asarray(pull)
    other = np.delete(pull, np.unique(np.concatenate([tgt, src])) if tgt.size else [])

    _artifact(
        f"fo_adjoint_routing_{_BUNDLE}.npz",
        pullback=pull,
        targets=tgt,
        sources=src,
        at_targets=np.abs(pull[tgt]).max() if tgt.size else 0.0,
        at_sources=np.abs(pull[src]).max() if src.size else 0.0,
        elsewhere=np.abs(other).max() if other.size else 0.0,
        sources_nonzero=int((np.abs(pull[src]) > 0).sum()) if src.size else 0,
    )
    # Coverage, asserted not reported: a fixture where routing is structurally inert fails here.
    assert tgt.size > 0, f"{_BUNDLE} has no marine-extension targets — the routing rows are vacuous"
    assert src.size > 0, f"{_BUNDLE} has no extension sources — the routing rows are vacuous"
    assert np.abs(pull[tgt]).max() == 0.0, (
        "extension TARGETS carry sensitivity: the target's own H must not enter, "
        f"got {np.abs(pull[tgt]).max():.3e}"
    )
    assert (np.abs(pull[src]) > 0).all(), (
        f"{int((np.abs(pull[src]) == 0).sum())} of {src.size} extension SOURCES receive no "
        "routed sensitivity"
    )
    assert other.size == 0 or np.abs(other).max() == 0.0, (
        f"routing leaked outside the target/source sets: {np.abs(other).max():.3e}"
    )


def test_routing_negative_control_collapses(fo: dict) -> None:
    """Row 3: sever the routing and the source cells' thickness gradient must collapse.

    Without this the gate above passes because the routing happens to be traced — an instrument that
    cannot fail on the defect it targets is not evidence.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    src = np.unique(np.asarray(fo["sel"].extension.source))
    h = jnp.asarray(fo["theta"]["thickness"])
    ct = np.zeros(fo["fg"].node_cell.shape)
    ct[np.isin(fo["fg"].node_cell, np.asarray(fo["sel"].extension.target))] = 1.0

    out = {}
    for tag, sever in (("live", False), ("severed", True)):
        _, vjp = jax.vjp(lambda x, s=sever: _fields_map(fo, sever=s)(x)["thickness"], h)
        (pull,) = vjp(jnp.asarray(ct))
        out[tag] = np.asarray(pull)[src]

    _artifact(
        f"fo_adjoint_negcontrol_{_BUNDLE}.npz",
        live=out["live"],
        severed=out["severed"],
        sources=src,
    )
    assert np.abs(out["live"]).max() > 0.0, (
        "the live routing carries nothing — row 1 should have caught this"
    )
    assert np.abs(out["severed"]).max() == 0.0, (
        "severing the extension scatter left sensitivity at the sources — this control "
        f"does not break what it claims to ({np.abs(out['severed']).max():.3e})"
    )


def test_jacobian_symmetry_backs_the_transpose(
    fo: dict, suite_bundle: "Callable[[str], str]"
) -> None:
    """The transpose solve reuses the forward's preconditioner.

    That is only sane because J is symmetric — FO is the first variation of a convex
    viscous-dissipation functional, so its Newton Jacobian is that functional's Hessian, and the
    SDBC is applied as symmetric elimination (row and column), not row replacement.

    Placed here rather than with the forward solve gate because it is the
    transpose's premise, and because a future physics term that breaks
    symmetry must fail where the transpose is, not somewhere else.

    Measured this block on our fills and Albany's banked jac-*.mm, all three
    staged fixtures: 1.2e-16 to 2.4e-16 relative, and asym_all == asym_free
    exactly — the split does not fall on the Dirichlet rows, because Albany
    zeroes those columns too (0 off-diagonal nnz in both the Dirichlet rows
    and the Dirichlet columns). Banked: fo_jacobian_symmetry.json.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    import scipy.sparse as sp

    from jaxmali.solver.fo.assembly import fo_grid_from_bank
    from jaxmali.solver.fo.jacobian import build_fo_jacobian, fo_jacobian_values

    root = suite_bundle(_BUNDLE)
    grid, fields = fo_grid_from_bank(root)
    grid = _pin_mali_grid(grid)  # clause 2: MALI's config, explicit
    jac = build_fo_jacobian(grid)
    # Node space, not the protocol-space seed:  is (n_cells, n_if, 2)
    # so it survives a FEM regeneration, while the Jacobian assembly needs u* on the
    # current grid's nodes. Conflating them is what this row caught.
    u = fo["backend"].last_u_nodes
    data = fo_jacobian_values(
        u, grid, fields, jac, dirichlet_values=fields.get("dirichlet_values"), solve_diagonal=1.0
    )
    n = jac.n_dofs
    a = sp.csr_matrix((data, jac.indices, jac.indptr), shape=(n, n))
    asym = float(abs(a - a.T).max())
    scale = float(abs(a).max())
    _artifact(
        f"fo_jacobian_symmetry_{_BUNDLE}.npz",
        asym=np.array([asym]),
        scale=np.array([scale]),
        rel=np.array([asym / scale]),
    )
    assert asym / scale < 1.0e-14, (
        f"J is not symmetric ({asym / scale:.3e} relative): KSPSolveTranspose on the "
        "forward's own preconditioner is no longer justified — reopen the transpose cell"
    )


def test_adjoint_transpose_solve_is_converged(fo: dict) -> None:
    """Row 5, the positive assert.

    GMRES converges on the preconditioned residual, so lam's true residual is computed
    (``multTranspose``) rather than reported, and "small enough not to matter" is not an assert: on
    humboldt a TRUE residual of 2.5e-03 contaminated the temperature gradient by 2.4e-04 relative
    (step-independent, side-independent, and unaffected by the forward's own convergence tolerance
    across four decades, which ruled out truncation, a kink and the forward solve in turn), and an
    exact coarse LU gave 1.00000003.

    ``adjoint_solve`` drives the TRUE residual down by iterative refinement on the same KSP and
    preconditioner, so the assert is on the achieved number rather than on an argument about it.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    resid = fo["backend"].last_adjoint_residual
    _artifact(f"fo_adjoint_ksp_{_BUNDLE}.npz", true_residual=np.array([resid]))
    assert resid is not None, "the adjoint recorded no linear residual"
    assert resid <= 1.0e-9, (
        f"lam's TRUE residual is {resid:.3e}: the transpose solve did not converge, and at "
        "2.5e-03 this measurably contaminated the temperature gradient"
    )


def test_the_seeded_nodes_SECOND_OUTPUT_is_differentiable_and_severing_it_is_VISIBLE(
    fo: dict,
) -> None:
    """The seeded node's surface-velocity output is differentiable, and severing it shows.

    **The surface-velocity channel**: the output an eq.-6 velocity inversion is written on, through
    the production node.

    `solver/diagnostic.py`'s seeded node returns ``(u_edge, *seed_out)``, where ``seed_out[0]`` is
    ``u*`` on the cell x interface channel — surface ``(u, v)`` per cell at ``SURFACE_INTERFACE``.
    Its cotangent is carried: calling it *"structurally zero — its only consumer is the next step's
    zero-VJP seed input"* holds for a forward trajectory and fails for an inversion, because Barnes
    et al. (2021) eq. 6's misfit is per component on exactly this channel (an edge-normal misfit
    fuses the two components and their two observational errors into one scalar per edge — a
    different functional with a different minimiser).

    Three clauses, and the third is the one that shows the channel matters:

    1. **Inert on the default PATH, bitwise.** The same ``theta_bar`` for an edge-space objective
       with the channel carried and with it severed. The routed cotangent is an exact zero there, so
       the ``seed_to_nodes`` gather contributes nothing — and "contributes nothing" is asserted as
       `array_equal`, not as a tolerance (a pure-plumbing change reproduces identical values or it
       is not pure plumbing). The backend is warmed first, because the cold-vs-warm adopt floor on
       this fixture is ~1.3e-11 relative and would otherwise be read as the channel's.
    2. **LIVE, and FD-correct.** A linear functional of the surface velocity, central-differenced
       along a random direction scaled to the median mu.
    3. **Severing it is visible — and what it reads is exactly zero.** This is the negative control:
       severed, the production node returns an identically-zero gradient for a surface-velocity
       objective on every cell, so an optimizer would report convergence at iteration 1 without
       moving. The injection (a capability table with ``seed_output_cotangent=False``) is asserted
       to have landed on the engine before its verdict is read — an NC that did not apply looks
       exactly like an NC that did not fire.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.solver.base import params_from_controls
    from jaxmali.solver.fo.head import FO_CAPABILITIES, SURFACE_INTERFACE, FOSolver

    be = fo["backend"]
    mesh = load_mpas_mesh(os.path.join(fo["template"], "landice_grid.nc"))
    h0 = jnp.asarray(fo["theta"]["thickness"])
    mu0 = jnp.asarray(fo["theta"]["muFriction"])
    n_cells = int(h0.size)

    class _Ctl:
        """The model's control vector, minus the model.

        `params_from_controls` is the one binding and this row goes through it rather than writing
        `muFriction` into params itself.

        It takes the traced mu. A class attribute bound to the outer `mu0`
        closes over a constant, the control never enters the graph, and every
        gradient below reads exactly zero — which passed clause 1 vacuously
        (zero == zero, bitwise) on this row's first run. Clause 1 now asserts
        its own coverage for the same reason.
        """

        stiffness_factor = None

        def __init__(self, mu: "jax.Array") -> None:
            """Bind the traced friction coefficient.

            Args:
                mu: The traced friction coefficient.
            """
            self.mu_friction = mu

    def solver_with(carry: bool) -> "FOSolver":
        caps = FO_CAPABILITIES._replace(seed_output_cotangent=carry)
        s = FOSolver(be, template_dir=fo["template"])
        s.capabilities = caps
        s.engine.capabilities = caps
        return s

    on, off = solver_with(True), solver_with(False)
    assert on.engine.capabilities.seed_output_cotangent is True
    assert off.engine.capabilities.seed_output_cotangent is False, (
        "the severing injection did NOT land on the engine — its verdict below would be "
        "indistinguishable from a correctly-passing row"
    )

    def _outputs(solver: "FOSolver", mu: "jax.Array") -> tuple:
        st = ModelState(H=h0, u_edge=jnp.zeros(mesh.n_edges), solver_seed=solver.initial_seed())
        u_edge, *seed_out = solver.solve(
            mesh, st, params_from_controls({}, cast("Controls", _Ctl(mu)))
        )
        return u_edge, tuple(seed_out)

    rng = np.random.default_rng(_SEED)
    cot_edge = jnp.asarray(rng.standard_normal(int(mesh.n_edges)))
    w_surf = jnp.asarray(rng.standard_normal((n_cells, 2)))

    def j_edge(solver: "FOSolver") -> "Callable[[jax.Array], jax.Array]":
        return lambda mu: jnp.sum(cot_edge * _outputs(solver, mu)[0])

    def j_surface(solver: "FOSolver") -> "Callable[[jax.Array], jax.Array]":
        return lambda mu: jnp.sum(w_surf * _outputs(solver, mu)[1][0][:, SURFACE_INTERFACE, :])

    # Warm first. The first gradient at a theta re-solves; later ones adopt, and
    # the two differ at ~1.3e-11 relative on this fixture (measured). Comparing a
    # cold arm with a warm one would put that floor in clause 1's answer.
    jax.grad(j_edge(off))(mu0)
    g_off = np.asarray(jax.grad(j_edge(off))(mu0))
    g_on = np.asarray(jax.grad(j_edge(on))(mu0))

    gs_on = np.asarray(jax.grad(j_surface(on))(mu0))
    gs_off = np.asarray(jax.grad(j_surface(off))(mu0))

    d = np.asarray(rng.standard_normal(n_cells))
    d /= np.linalg.norm(d)
    d *= float(np.median(np.abs(np.asarray(mu0))))
    analytic = float(gs_on @ d)
    f = j_surface(on)
    eps = 1.0e-4
    fd = (float(f(mu0 + eps * jnp.asarray(d))) - float(f(mu0 - eps * jnp.asarray(d)))) / (2 * eps)
    fd_rel = abs(fd - analytic) / max(abs(analytic), 1e-300)

    _artifact(
        f"fo_seed_output_channel_{_BUNDLE}.npz",
        theta_bar_edge_carried=g_on,
        theta_bar_edge_severed=g_off,
        theta_bar_surface_carried=gs_on,
        theta_bar_surface_severed=gs_off,
        fd_direction=d,
        fd=np.array([fd]),
        analytic=np.array([analytic]),
        fd_rel=np.array([fd_rel]),
        eps=np.array([eps]),
    )

    # 1 — inert on the default PATH, bitwise. Coverage first: two all-zero
    # gradients are bitwise equal, and that is how this row passed vacuously on
    # its first run (a `_Ctl` closing over a constant mu).
    assert np.abs(g_off).max() > 0.0, (
        "the edge-space gradient is identically zero, so clause 1's bitwise "
        "comparison below would pass without comparing anything"
    )
    assert np.array_equal(g_on, g_off), (
        "carrying the second output's cotangent MOVED the edge-space gradient "
        f"(max |diff| {np.abs(g_on - g_off).max():.3e} on |g| "
        f"{np.abs(g_off).max():.3e}); it must be an exact zero there"
    )
    # 2 — LIVE, and FD-correct. Coverage asserted: a channel live on three cells
    # would satisfy an FD check on a direction that misses them.
    nonzero = int((gs_on != 0.0).sum())
    assert nonzero > n_cells // 4, (
        f"the surface channel carries sensitivity on only {nonzero}/{n_cells} cells — "
        "too few for the FD direction below to be a test of the channel"
    )
    assert fd_rel < 1.0e-7, (
        f"surface-velocity gradient vs central FD: {fd_rel:.3e} (FD {fd:.9e}, analytic "
        f"{analytic:.9e}) — the channel's transpose does not match its forward"
    )
    # 3 — severing it reads exactly zero (the defect, and the control)
    assert np.all(gs_off == 0.0), (
        "the severed channel does not read exactly zero, so this control does not "
        "demonstrate what the engine used to do"
    )
    assert np.abs(gs_on).max() > 0.0


def test_the_surface_velocity_channel_IS_THE_SURFACE_and_not_the_BED(fo: dict) -> None:
    """**The surface convention, pinned.**.

    `FOSolver.surface_velocity` reads interface slot ``SURFACE_INTERFACE = 0`` of the seed. Slot
    ``n_if - 1`` is the BED, and the other spelling of the surface is
    ``node_level == node_level.max()``. A reader that takes the wrong end inverts an eq.-6
    surface-velocity misfit against the bed's velocity, and nothing says so.

    **The oracle is PHYSICS, and it is not supplied by the code under test**. For grounded ice with
    vertical shear the surface is faster than the bed, always, because the shear integrates a
    non-negative strain rate up the column. So slot 0 must be the faster end and the ordering must
    be monotone down the slots — which a mislabelled axis reverses.

    Three clauses:

    1. the two ends differ — coverage, because on a plug-flow column every slot is equal and the row
       would pass whichever slot it read;
    2. slot 0 is the faster end, and the column is monotone;
    3. `FOSolver.surface_velocity` returns exactly the slot-0 field and exactly the
       `node_level == max` field: the two spellings bound to each other, so correcting one and not
       the other fails here.

    Receipt for the convention itself, from MALI rather than from us:
    ``|uReconstruct[slot 0]| - surfaceSpeed`` has a median of **exactly 0.0** on the production
    case's year-2010 output and the difference grows monotonically down the column (8.5e-10, 3.1e-9,
    7.7e-9, 1.7e-8, 3.7e-8). That file is not staged for this tier, which is why the gate here is
    the physics one.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    from netCDF4 import Dataset

    from jaxmali.core.state import ModelState
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.solver.fo.head import SURFACE_INTERFACE, FOSolver

    be = fo["backend"]
    seed = np.asarray(fo["seed"][0])  # (n_cells, n_if, 2), the shared warm solve
    n_if = int(be.static.n_if)
    assert seed.shape[1] == n_if

    with Dataset(os.path.join(fo["template"], "landice_grid.nc")) as g:
        thick = np.asarray(g["thickness"][0, :], float)
    dyn = thick > 10.0
    speed = np.hypot(seed[:, :, 0], seed[:, :, 1])
    per_slot = np.array([float(np.median(speed[dyn, k])) for k in range(n_if)])
    _artifact(
        f"fo_surface_slot_{_BUNDLE}.npz", median_speed_per_slot=per_slot, n_if=np.array([n_if])
    )

    # 1 — coverage: the column is not plug flow on this fixture
    spread = (per_slot.max() - per_slot.min()) / max(per_slot.max(), 1e-300)
    assert spread > 0.05, (
        f"the column's median speed varies by only {spread:.3e} across {n_if} interfaces — "
        "this fixture is plug flow and cannot tell the surface from the bed"
    )
    # 2 — slot 0 is the faster end, and the column is monotone downward
    assert per_slot[0] == per_slot.max(), (
        f"slot 0 is not the fastest ({per_slot.tolist()}): the seed's interface axis is "
        "MALI's uReconstruct layout and is SURFACE-FIRST, so slot 0 is the SURFACE"
    )
    assert np.all(np.diff(per_slot) <= 0.0), (
        f"the median speed is not monotone down the column: {per_slot.tolist()}"
    )
    # 3 — the accessor and the node-level spelling agree
    solver = FOSolver(be, template_dir=fo["template"])
    mesh = load_mpas_mesh(os.path.join(fo["template"], "landice_grid.nc"))
    st = ModelState(
        H=jnp.asarray(fo["theta"]["thickness"]),
        u_edge=jnp.zeros(mesh.n_edges),
        solver_seed=tuple(jnp.asarray(s) for s in fo["seed"]),
    )
    got = np.asarray(solver.surface_velocity(st))
    np.testing.assert_array_equal(got, seed[:, SURFACE_INTERFACE, :])
    # The two spellings, bound by the index map and not by a solve. `seed_index` is the one
    # function both directions of the scatter/gather go through, so asserting that it sends
    # `node_level == max` to `SURFACE_INTERFACE` binds the `node_level == max` spelling to the
    # slot-0 one with no solver state in the way.
    #
    # Not `backend.last_u_nodes`: that is whatever the previously-run row last solved, while this
    # fixture's `seed` is the shared warm solve, so a row reading it passes alone and FAILS in the
    # group. The index map is what no row can move.
    fg = fo["fg"]
    node_level = np.asarray(fg.node_level)
    _, slot = be.seed_index(fg)
    slot = np.asarray(slot)
    top_nodes = node_level == node_level.max()
    assert top_nodes.any()
    assert np.all(slot[top_nodes] == SURFACE_INTERFACE), (
        "`node_level == max` (the node-level surface) does not map to SURFACE_INTERFACE "
        "(the accessor's slot) — the two spellings disagree"
    )
    bed_nodes = node_level == node_level.min()
    assert np.all(slot[bed_nodes] == n_if - 1), (
        "`node_level == min` (the BED) does not map to slot n_if - 1, the bed's slot, which a "
        "surface read taken from the wrong end of the column would return"
    )


def test_elevation_path_is_live(fo: dict) -> None:
    """The elevation path is live.

    Row 6: the MALI seam routes only thickness because Albany registers
    ``ice_thickness`` and not ``surface_height`` — a registration ceiling,
    not physics (route_marine_extension_gradient's docstring). We have no
    ceiling: both geometry columns are traced in the same vjp. Measured
    here so the second-solver justification carries a number rather
    than an argument.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    h = jnp.asarray(fo["theta"]["thickness"])
    fields_of = _fields_map(fo, sever=False)
    ct = np.ones(fo["fg"].node_cell.shape)
    out = {}
    for key in ("thickness", "surface"):
        _, vjp = jax.vjp(lambda x, k=key: fields_of(x)[k], h)
        (pull,) = vjp(jnp.asarray(ct))
        out[key] = float(np.abs(np.asarray(pull)).max())
    _artifact(
        f"fo_adjoint_elevation_path_{_BUNDLE}.npz",
        d_thickness=np.array([out["thickness"]]),
        d_surface=np.array([out["surface"]]),
    )
    assert out["thickness"] > 0.0
    assert out["surface"] > 0.0, (
        "the ELEVATION path carries no thickness sensitivity — on our stack that is a "
        "defect, not the MALI seam's registration ceiling"
    )


@pytest.mark.parametrize("set_name", ["extension source", "interior grounded", "grounding line"])
def test_fo_adjoint_matches_fd_per_cell(fo: dict, set_name: str) -> None:
    """The FO adjoint matches finite differences per cell.

    Row 4: per-cell FD, steps filtered for cell-mask and extension-source stability,
    central differences accepted only on step refinement
    (fd_refined). Filtered probes are banked and reported, never silently dropped.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
        set_name: The cell set.
    """
    be, th, cot = fo["backend"], fo["theta"], fo["cot"]
    h0, bed = th["thickness"], th["bedTopography"]
    st = be.static
    p = st.params
    rho = dict(rho_ice=p["rho_ice"], rho_ocean=p["rho_ocean"], sea_level=st.sea_level)
    mask_kw = dict(dynamic_thickness=st.dynamic_thickness, **rho)
    adj, cell0, base_ext = st.adj, fo["cell_mask"], fo["sel"].extension
    g = fo["grads"]["thickness"]

    # Warm-started from the base solution (SolverBackend.solve's own seed). Measured on this
    # fixture: 6.28 s/probe cold vs 1.16 s warm, a 5.4x saving that is the entire cost of an FD
    # sweep — the persistent context (`FOSolveContext`) already amortizes JIT, so what remained was
    # Newton restarting from zero on every arm. Both arms take the same seed, so the difference
    # stays symmetric, and each still converges to the deck criterion, so the root is the root.
    seed0 = fo["seed"]

    def cost(h: "ArrayLike") -> float:
        base = {k: v for k, v in th.items() if v is not None}
        u = be.solve({**base, "thickness": np.asarray(h)}, seed=seed0)
        return float((cot * u).sum())

    def selection_stable(h: "np.ndarray | jax.Array") -> bool:
        c, _, _ = extent.mali_masks(adj, h, bed, **mask_kw)
        if not np.array_equal(c, cell0):
            return False
        e = extent.marine_extension_map(adj, h, bed, c, **rho)
        return bool(
            np.array_equal(e.target, base_ext.target) and np.array_equal(e.source, base_ext.source)
        )

    dyn = (cell0 & extent.MASK_DYNAMIC_ICE) != 0
    fl = (cell0 & extent.MASK_FLOATING) != 0
    gl = (cell0 & extent.MASK_GROUNDING_LINE) != 0
    cells = {
        "extension source": np.unique(np.asarray(base_ext.source)),
        "interior grounded": np.flatnonzero(dyn & ~fl & ~gl),
        "grounding line": np.flatnonzero(dyn & gl),
    }[set_name]
    assert cells.size > 0, f"{set_name} is empty on {_BUNDLE} — this row measures nothing"

    rng = np.random.default_rng(_SEED)
    probes = (
        cells
        if cells.size <= 16
        else np.unique(
            np.concatenate(
                [cells[np.argsort(-np.abs(g[cells]))][:4], rng.choice(cells, 4, replace=False)]
            )
        )
    )
    if set_name == "extension source":
        # The routing cells, forced in (`_ROUTING_CELLS`). They are all extension
        # sources on this fixture, asserted so a fixture change that drops
        # one is caught here rather than silently weakening the comparison.
        missing = [c for c in _ROUTING_CELLS if c not in set(cells.tolist())]
        assert not missing, f"the routing cells {missing} are not extension sources on {_BUNDLE}"
        probes = np.unique(np.concatenate([probes, np.array(_ROUTING_CELLS)]))
    # The probed cell is the only FEM vertex an FD arm moves, so a step under
    # half its flotation headroom cannot flip that vertex's own state.
    headroom = h0 + (p["rho_ocean"] / p["rho_ice"]) * np.minimum(bed - st.sea_level, 0.0)
    scale = float(np.abs(g[cells]).max())

    rows: list[dict] = []
    filtered: list = []
    for cell in probes:
        analytic = float(g[cell])
        d = np.zeros_like(h0)
        d[cell] = 1.0
        steps = tuple(
            s
            for s in _STEPS
            if s < 0.5 * abs(headroom[cell])
            and selection_stable(h0 + s * d)
            and selection_stable(h0 - s * d)
        )
        if analytic == 0.0:
            filtered.append((int(cell), "zero adjoint sensitivity"))
            continue
        if len(steps) < 2:
            filtered.append((int(cell), f"selection-unstable: usable steps {steps}"))
            continue
        try:
            fd, tol = fd_refined(cost, (h0, d), steps, (analytic, scale), rtol=_RTOL)
        except AssertionError as exc:
            filtered.append((int(cell), f"no FD plateau: {exc}"))
            continue
        rows.append(
            dict(
                cell=int(cell),
                analytic=analytic,
                fd=fd,
                ratio=fd / analytic,
                excess=abs(fd - analytic) / tol,
            )
        )

    # Where the unprobeable cells are is itself a measurement. A "no FD plateau" is not the same
    # failure as selection-instability: the refinement found no step range where the difference
    # quotient settles, which at a flotation boundary is a nonsmoothness signature — the flotation
    # staircase class. The Albany-faithful kernel is predicted to reproduce Albany's staircases, so
    # these cells landing on the flotation boundary is a positive result against that prediction,
    # and landing anywhere else would be a defect.
    fl = (cell0 & extent.MASK_FLOATING) != 0
    no_plateau = [c for c, why in filtered if why.startswith("no FD plateau")]
    misplaced = [c for c in no_plateau if not (gl[c] or fl[c])]

    _artifact(
        f"fo_adjoint_fd_{set_name.replace(' ', '_')}_{_BUNDLE}.npz",
        rows=np.array(json.dumps(rows)),
        filtered=np.array(json.dumps(filtered)),
        n_probes=len(rows),
        n_filtered=len(filtered),
        no_plateau=np.array(no_plateau),
        no_plateau_misplaced=np.array(misplaced),
        worst=max((r["excess"] for r in rows), default=np.nan),
    )
    assert not misplaced, (
        f"{set_name}: cells {misplaced} have no FD plateau but are neither grounding-line "
        "nor floating. Non-smoothness away from the flotation boundary is not the "
        "predicted staircase — it is an unexplained discontinuity in the adjoint's own "
        "forward, and filing it as a filtered probe would hide it."
    )
    if set_name == "extension source":
        measured = {r["cell"]: r["ratio"] for r in rows if r["cell"] in _ROUTING_CELLS}
        _artifact(
            f"fo_adjoint_routing_cells_{_BUNDLE}.npz",
            cells=np.array(sorted(measured)),
            ours=np.array([measured[c] for c in sorted(measured)]),
            unmeasured=np.array([c for c in _ROUTING_CELLS if c not in measured]),
        )
        print(
            f"\nrouting cells measured {measured}; "
            f"unmeasured {[c for c in _ROUTING_CELLS if c not in measured]}"
        )
        assert measured, "none of the three routing cells survived filtering"
        for c, ratio in measured.items():
            assert abs(ratio - 1.0) < 1.0e-3, (
                f"routing cell {c}: the adjoint reads {ratio:.6f} of FD"
            )
    print(
        f"\nfo adjoint FD [{set_name}]: {len(rows)} probes, worst "
        f"{max((r['excess'] for r in rows), default=float('nan')):.3f}x tol, "
        f"ratios {[round(r['ratio'], 6) for r in rows]}; "
        f"{len(filtered)} filtered: {filtered}"
    )
    assert rows, (
        f"{set_name}: every probe was filtered — {filtered}. A row that measures nothing "
        "is not evidence; pick a fixture where this set is probeable."
    )
    worst = max(rows, key=lambda r: r["excess"])
    assert worst["excess"] <= 1.0, (
        f"{set_name}: cell {worst['cell']} adjoint {worst['analytic']:.8e} vs FD "
        f"{worst['fd']:.8e} ({worst['excess']:.2f}x tol) over {len(rows)} probes; "
        f"{len(filtered)} filtered: {filtered}"
    )


def test_stiffness_is_refused_at_non_positive_and_finite_at_small_s(fo: dict) -> None:
    """The stiffening control's gradient path, which its value path does not cover.

    ``d/ds log s = 1/s`` is unbounded as ``s -> 0`` while the value only goes to ``-inf``, so a gate
    on the residual alone cannot see it — and this repo has already paid once for a NaN visible only
    under ``jax.grad``.

    Two rows. (1) Non-positive s raises at field construction rather than
    producing a silent NaN: Albany's live path takes a bare log
    (``Interface.cpp:217``) and would give -inf, so refusing is our
    addition, declared in the capability table's constraints. (2) At small
    but positive s the gradient stays finite and matches FD — the probe has
    to be near small s or the 1/s growth is invisible, since every staged
    bank except one runs s = 1 exactly.

    Log space is the recommended control transform for an actual inversion
    (``rheology.stiffened_viscosity`` records why, citing Albany's own
    registration of ``stiffening_factor_log``); the seam keeps linear s so
    both backends declare the same units.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    # This row uses the shipped deck tolerance, not the module fixture's
    # 1e-7, and the reason is a measurement: at s = 0.01 the ice is ~100x
    # softer, and the forward does not reach 1e-7 within the deck's own
    # MaxIters of 50 (SNES diverged, reason -5). That is a property of an
    # extreme-stiffness state, not a defect — and this row does not need the
    # tighter stop, because what it checks is that the gradient is finite and
    # FD-consistent where 1/s blows up, not a bank-earning precision.
    from jaxmali.solver.fo.head import FOBackend

    th, cot = fo["theta"], fo["cot"]
    be = FOBackend(fo["template"])
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    base = {k: v for k, v in th.items() if v is not None}
    s0 = np.asarray(th["stiffnessFactor"], dtype=np.float64)

    for bad in (0.0, -1.0):
        s_bad = s0.copy()
        s_bad[0] = bad
        with pytest.raises(ValueError, match="stiffnessFactor <= 0"):
            be.solve({**base, "stiffnessFactor": s_bad})

    small = 1.0e-2
    s_small = np.full_like(s0, small)
    u = be.solve({**base, "stiffnessFactor": s_small})
    g = be.adjoint(
        cot,
        wrt=("stiffnessFactor",),
        fields={**base, "stiffnessFactor": s_small},
        guess=be.last_seed,
    )["stiffnessFactor"]
    cell = int(np.argmax(np.abs(g)))
    eps = small * 1.0e-4
    arms = []
    for sgn in (+1.0, -1.0):
        sp = s_small.copy()
        sp[cell] += sgn * eps
        arms.append(
            float((cot * be.solve({**base, "stiffnessFactor": sp}, seed=be.last_seed)).sum())
        )
    fd = (arms[0] - arms[1]) / (2 * eps)
    _artifact(
        f"fo_adjoint_stiffness_small_s_{_BUNDLE}.npz",
        s=np.array([small]),
        cell=np.array([cell]),
        adjoint=np.array([g[cell]]),
        fd=np.array([fd]),
        grad_absmax=np.array([float(np.abs(g).max())]),
    )
    print(
        f"\nstiffness at s={small}: cell {cell} adjoint {g[cell]:.6e} fd {fd:.6e} "
        f"ratio {fd / g[cell]:.6f}; |g|max {np.abs(g).max():.3e}"
    )
    assert np.isfinite(g).all(), "the stiffness gradient is not finite at small s"
    assert np.abs(u).max() > 0.0
    tol = 1.0e-4 * (abs(g[cell]) + float(np.abs(g).max()))
    assert abs(fd - g[cell]) <= tol, (
        f"stiffness adjoint {g[cell]:.8e} vs FD {fd:.8e} at s={small} (tol {tol:.3e})"
    )
    be.close()


# The adjoint's standing reference. FD is how a gradient path is earned, once, expensively — not how
# it is checked forever after. The forward works this way: Albany's fills are banked and entry
# identity compares against them, and Albany does not run again; so does the adjoint. This artifact
# is the reference for the FO adjoint's (thickness, bedTopography, muFriction, temperature,
# stiffnessFactor) paths on assemblytruth_humboldt3km, earned by the FD rows above; every later
# change compares against it in seconds instead of re-running FD.
#
# Re-earning is deliberate and explicit: delete the artifact and this row
# re-banks, but a physics change that should move the gradient must re-run
# the FD rows and re-bank from them — never re-bank to make a diff go away.
_REFERENCE = f"fo_adjoint_reference_{_BUNDLE}.npz"


def test_adjoint_matches_the_banked_reference(fo: dict) -> None:
    """Compare-to-bank: the cheap discriminating instrument.

    Deterministic (cold serial solves are declared bitwise), so this is a tight numeric compare, not
    a tolerance negotiation — if it moves, ask why before touching the band.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    d = artifacts_dir()
    path = os.path.join(d, _REFERENCE)
    grads = {k: np.asarray(v) for k, v in fo["grads"].items()}
    if not os.path.exists(path):
        _artifact(_REFERENCE, **grads)
        pytest.skip(f"reference banked at {path} (first run); rerun to compare against it")
    ref = np.load(path)
    missing = set(grads) - set(ref.files)
    assert not missing, (
        f"declared parameters with no banked reference: {sorted(missing)} — the bank "
        "must grow with the capability table, or the new path is unreferenced"
    )
    worst = {}
    for name in sorted(grads):
        a, b = grads[name], np.asarray(ref[name])
        assert a.shape == b.shape, f"{name}: shape {a.shape} vs banked {b.shape}"
        scale = max(float(np.abs(b).max()), 1e-300)
        worst[name] = float(np.abs(a - b).max() / scale)
    _artifact(
        f"fo_adjoint_vs_reference_{_BUNDLE}.npz", **{k: np.array([v]) for k, v in worst.items()}
    )
    print(f"\nadjoint vs banked reference (rel): {worst}")
    bad = {k: v for k, v in worst.items() if v > 1e-11}
    assert not bad, (
        f"the adjoint moved against its banked reference: {bad}. If the physics changed "
        "on purpose, re-run the FD rows and RE-BANK from them; do not widen this."
    )


# =============================================================================
# The parameter sweep is partitioned, and the reduction is add
# =============================================================================


def _sweep_arm(fo_: dict, groups: list) -> tuple:
    """Drive the shipping method.

    Drive the shipping method (`FOSolveContext.parameter_sweep`, reached through
    `FOBackend.adjoint`) once per element group and sum the results.

    The method branches on the owned set, not on the rank count, so a single-process row exercises
    the partitioned path exactly as
    `test_fo_heating.py::test_the_owned_element_partition_reassembles_the_replicated_dissipation`
    does for the dissipation — same reason, same shape, and no MPI.

    Returns `(summed gradients, elements OWNED per group)` — the cotangent kernel walks the rank's
    whole local cover under an ownership mask (in this single-process rig the cover is the full
    grid), so the partition of unity is read from `sweep_elems_owned`, the elements a group
    contributed.

    Args:
        fo_: The module's warm FO backend at the bundle's state, with one adjoint.
        groups: The element groups, each one rank's owned set.

    Returns:
        ``(total, elements walked)``.
    """
    be = fo_["backend"]
    ctx = be.ctx
    saved = (np.asarray(ctx.owned_local).copy(), np.asarray(ctx.owned_elems).copy())
    total, walked = None, []
    try:
        for grp in groups:
            g = np.asarray(grp, dtype=np.int64)
            ctx.owned_local, ctx.owned_elems = g, g
            ctx.sweep_fn = ctx.sweep_key = None
            out = be.adjoint(fo_["cot"], wrt=fo_["names"], fields=None, guess=fo_["seed"])
            walked.append(int(ctx.sweep_elems_owned))
            if total is None:
                total = {k: np.asarray(v).copy() for k, v in out.items()}
            else:
                total = {k: total[k] + np.asarray(out[k]) for k in total}
    finally:
        ctx.owned_local, ctx.owned_elems = saved
        ctx.sweep_fn = ctx.sweep_key = None
    return total, walked


def _l2rel(a: dict, b: dict) -> float:
    """``||a - b|| / ||b||`` over every parameter at once — a norm, never a ratio.

    The five gradients span many decades, and the staircase convention is exactly this: a per-entry
    ratio is unbounded where the reference is small, so the comparison is cotangent-free and one
    number carries the whole verdict.

    Args:
        a: One gradient.
        b: The reference.

    Returns:
        The norm.
    """
    num = np.sqrt(sum(float(((np.asarray(a[k]) - np.asarray(b[k])) ** 2).sum()) for k in a))
    den = np.sqrt(sum(float((np.asarray(b[k]) ** 2).sum()) for k in b))
    return num / max(den, 1e-300)


def test_the_parameter_sweep_partitions_and_the_reduction_is_ADD(fo: dict) -> None:
    """The parameter sweep partitions over element groups, and the reduction is a sum.

    ``(dF/dtheta)^T lam`` evaluated on disjoint element groups and summed reproduces the
    whole-domain sweep, inside a band set by an in-row control, with two negative controls that
    fire.

    The claim. F is a sum over elements, and the two operations after that sum — the capacity blend
    ``(1-w)F + wu`` and the SDBC zeroing — are linear in it, so a partition of the elements is a
    partition of dF/dtheta and the ranks' partial sums add. What is not claimed is bitwise: each
    group's vjp runs at that group's element count, so XLA fuses it differently, and the cross-group
    sum reassociates. This row states the weaker true thing and measures it.

    Why this fixture, physically: humboldt3km is the bundle whose FD rows above earned the adjoint's
    banked reference, and it carries the two element-indexed quantities a partition can get wrong —
    1600 lateral quad sides (the ocean-back-pressure traction, restricted through a second index
    map) and a Temperature-Based deck, so ``temperature_el`` is a per-element field the restriction
    must carry. A uniform-A shelf-free bundle would exercise neither.

    The BAND is the in-row control x 100, computed here rather than transcribed. The control is
    eager-vs-jit on one group: the same kernel, the same element count, two fusions, which is what a
    fusion control is. It is not run on the whole domain because eager execution of the full sweep
    costs ~250 s against ~5 s for a group and measures the same floor; the whole-domain reading was
    taken once while this row was written and came to 9.771e-17, against a group control of the same
    order. A smaller element count gives a tighter floor, so this choice errs toward false alarms
    rather than false passes.

    The premise is asserted first: everything upstream of the sweep — the memo hit, the retained (J,
    PC), the transpose KSP from a zero start — must be deterministic, or a difference measured here
    is not the sweep's. Two identical whole-domain calls must agree bitwise.

    Two negative controls, because there are two ways to be silently wrong and neither shows up in a
    norm, a shape or a convergence history:

    * **Insert instead of add** — `dissipation_elements`' correct reduction, applied where it is
      wrong. The element sets are disjoint; the parameters they reach are not (a cell's thickness
      enters every element of its column, and a column's elements can fall in two groups), so
      keeping one writer's share discards the rest.
    * **A cover instead of a partition of unity** — overlapping groups, i.e. `incident` where
      `owner` is required. That is the mistake the assembly's own partition invites, since the
      assembly does need the cover.

    And the partition of unity is asserted, not assumed: the groups' union is every element exactly
    once, and the walked count is read back from `_sweep_elems_walked`, which the method sets from
    the grid the kernel was handed — so a regression to the whole-domain closure cannot report a
    partitioned count.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    be = fo["backend"]
    ctx = be.ctx
    n_elems = int(ctx.n_elems_full)
    n_lat = int(np.asarray(ctx.local_grid.lateral_elems).size)
    assert n_lat > 0, (
        f"{_BUNDLE} carries no lateral sides, so the lateral restriction this row "
        "exists to check is never exercised"
    )
    assert be.static.params["flow_rate_type"] == "temperature", (
        f"{_BUNDLE} is not a Temperature-Based deck, so `temperature_el` — the "
        "per-element field the partition must restrict — does not exist"
    )

    def _whole() -> dict:
        ctx.sweep_fn = ctx.sweep_key = None
        return {
            k: np.asarray(v).copy()
            for k, v in be.adjoint(
                fo["cot"], wrt=fo["names"], fields=None, guess=fo["seed"]
            ).items()
        }

    whole = _whole()
    repeat = _whole()
    assert all(np.array_equal(whole[k], repeat[k]) for k in whole), (
        "two identical whole-domain adjoints disagree, so something upstream of the "
        "sweep (the memo, the retained operator, the transpose KSP) is not "
        "deterministic and every number below would be measuring that instead"
    )

    # ---- the in-row control: one group, eager against jitted ------------------
    ctl = [np.arange(max(1, n_elems // 16))]
    jit_arm, _ = _sweep_arm(fo, ctl)
    with jax.disable_jit():
        eager_arm, _ = _sweep_arm(fo, ctl)
    control = _l2rel(eager_arm, jit_arm)
    band = 100.0 * control
    assert control > 0.0, (
        "the eager-vs-jit control read EXACTLY zero, so the band is zero and this "
        "row cannot fail on anything — the control is not exercising the fusion it "
        "exists to measure"
    )

    groups = [np.asarray(b) for b in np.array_split(np.arange(n_elems), 4) if b.size]
    part, walked = _sweep_arm(fo, groups)
    assert np.array_equal(np.sort(np.concatenate(groups)), np.arange(n_elems)), (
        "the groups are not a partition of unity — the arm would be measuring a "
        "cover or a gap rather than the partition"
    )
    assert sum(walked) == n_elems and max(walked) < n_elems, (
        f"the sweep walked {walked} of {n_elems}: a group that walked the WHOLE mesh "
        "means the partitioned closure was never built and the comparison is vacuous"
    )
    measured = _l2rel(part, whole)

    # ---- NC1: insert where add is required ------------------------------------
    parts = [_sweep_arm(fo, [g])[0] for g in groups]
    insert = {}
    for k in parts[0]:
        out = np.zeros_like(parts[0][k])
        written = np.zeros(out.shape, dtype=bool)
        for p in parts:
            take = (~written) & (p[k] != 0.0)
            out[take] = p[k][take]
            written |= take
        insert[k] = out
    nc_insert = _l2rel(insert, whole)

    # ---- NC2: a cover instead of a partition of unity --------------------------
    half = np.array_split(np.arange(n_elems), 2)
    lap = max(1, half[0].size // 8)
    cov, walked_cov = _sweep_arm(fo, [np.union1d(half[0], half[1][:lap]), np.asarray(half[1])])
    nc_cover = _l2rel(cov, whole)

    _artifact(
        f"fo_sweep_partition_{_BUNDLE}.npz",
        control=np.array([control]),
        band=np.array([band]),
        measured=np.array([measured]),
        nc_insert=np.array([nc_insert]),
        nc_cover=np.array([nc_cover]),
        walked=np.array(walked),
        walked_cover=np.array(walked_cov),
        n_elems=np.array([n_elems]),
        n_lateral=np.array([n_lat]),
    )
    print(
        f"\n  sweep partition on {_BUNDLE} ({n_elems} elements, {n_lat} lateral sides;"
        f" 4 groups {walked}):"
        f"\n    partitioned vs whole-domain  L2-rel {measured:.6e}"
        f"\n    in-row control (eager/jit)   L2-rel {control:.6e}   band {band:.6e}"
        f"\n    NC INSERT-instead-of-ADD     L2-rel {nc_insert:.6e}"
        f"\n    NC cover (walked {sum(walked_cov)} > {n_elems})  L2-rel {nc_cover:.6e}"
    )
    assert measured <= band, (
        f"the partitioned sweep is {measured:.3e} against a band of {band:.3e} "
        f"(100x the in-row eager-vs-jit control {control:.3e}). A gradient that moves "
        "beyond the band is a DEFECT, not a tolerance: the reduction, the owned set "
        "or the element-indexed restriction is wrong, and the two negative controls "
        "say which failure it is not"
    )
    assert nc_insert > band and nc_cover > band, (
        f"a negative control did NOT fire: INSERT {nc_insert:.3e}, cover "
        f"{nc_cover:.3e}, band {band:.3e}. An instrument that cannot fail on the "
        "defect it targets is not evidence"
    )


def _stage_arm(ctx: "FOSolveContext", groups: list, call: "Callable[[], object]") -> tuple:
    """Drive one partitioned derivative kernel.

    Drive one partitioned derivative kernel (`FOSolveContext.parameter_tangent` or `hvp_stage`) once
    per element group with the owned set injected, and sum the results — `_sweep_arm`'s shape for
    the other partitioned kernels. Returns ``(summed output, elements walked per group)``; the
    output is an array or a tuple of arrays, summed leaf by leaf.

    Args:
        ctx: The solve context.
        groups: The element groups, each one rank's owned set.
        call: The kernel's call.

    Returns:
        ``(total, elements walked)``.
    """
    saved = (np.asarray(ctx.owned_local).copy(), np.asarray(ctx.owned_elems).copy())
    total, walked = None, []
    try:
        for grp in groups:
            g = np.asarray(grp, dtype=np.int64)
            ctx.owned_local, ctx.owned_elems = g, g
            ctx.sweep_fn = ctx.sweep_key = None
            out = call()
            # The contributed count, not the walked one: the kernels walk the rank's cover under an
            # ownership mask (the whole mesh on this one-process rig, for every injected group) and
            # contribute the owned elements — the sums this row asserts are partition-of-unity
            # claims and live on the contribution, exactly as `_sweep_arm`'s do
            walked.append(int(ctx.sweep_elems_owned))
            leaves = [np.asarray(o).copy() for o in (out if isinstance(out, tuple) else (out,))]
            total = leaves if total is None else [t + o for t, o in zip(total, leaves)]
    finally:
        ctx.owned_local, ctx.owned_elems = saved
        ctx.sweep_fn = ctx.sweep_key = None
    assert total is not None, "no element group was walked"
    return (total[0] if len(total) == 1 else tuple(total)), walked


def _l2rel_leaves(a: tuple, b: "ArrayLike | tuple") -> float:
    a = a if isinstance(a, tuple) else (a,)
    b = b if isinstance(b, tuple) else (b,)
    num = np.sqrt(sum(float(((np.asarray(x) - np.asarray(y)) ** 2).sum()) for x, y in zip(a, b)))
    den = np.sqrt(sum(float((np.asarray(y) ** 2).sum()) for y in b))
    return num / max(den, 1e-300)


# =============================================================================
# The adjoint's sweep is the transposed element kernel
# =============================================================================


def _establish_retained_point(fo_: dict) -> tuple:
    """The fixture's linearization point, established rather than assumed.

    Returns ``(backend, lin)`` with ``lin``, ``elem_state`` and ``lam_stash`` all from one adjoint
    at the fixture's own theta.

    Why it exists. Four rows below read those three pieces of retained context state off a
    `scope="module"` backend shared by every row, and the FD rows solve at perturbed theta, where
    `FOSolveContext.install_state` clears the retained S on a new state. So the order decides what
    the four read: in file order the module passes; under `--ff`, with
    `test_the_parameter_sweep_partitions_and_the_reduction_is_ADD` failed last, that row is hoisted
    to the front of the collection, the FD rows run after it instead of before, and the four rows
    arrive at ``elem_state is None`` (reproduced in one process: 1 failed / 11 passed, the same
    assertion).

    One adjoint on the warm context costs seconds and makes the rows order-independent.

    Args:
        fo_: The module's warm FO backend at the bundle's state, with one adjoint.

    Returns:
        ``(backend, lin)``.
    """
    be = fo_["backend"]
    be.adjoint(fo_["cot"], wrt=fo_["names"], fields=None, guess=fo_["seed"])
    # The premise is checked, not assumed: the memo these pieces come from must be
    # keyed on the fixture's theta, or the re-drive linearised somewhere else and every
    # number downstream would be measuring that instead.
    assert be.lin_key == be.theta_key(fo_["theta"]), (
        "the re-established linearization is not at the fixture's theta — "
        f"{be.lin_key!r} != {be.theta_key(fo_['theta'])!r}"
    )
    assert be.ctx.elem_state is not None, (
        "the adjoint re-driven here left no retained linearization state — the fill runs "
        "on every adjoint (`ensure_derivative_fill`), so this is a defect in the fill, "
        "not the order dependence the record fixed"
    )
    assert be.ctx.lam_stash is not None, "the re-driven adjoint left no lambda stash"
    return be, be.lin


def _sweep_closures(fo_: dict) -> tuple:
    """The two spellings of the parameter sweep on the full grid.

    The two spellings of ``(dF/dtheta)^T lam`` on the FULL grid at the fixture's memoized
    linearization point: the closure-level ``jax.vjp`` (the reference) and the sweep kernel that
    consumes the retained QP geometry table (what the adjoint runs). Returns
    ``(closure_vjp, element_kernel_factory, args, live, names)``; the factory rebuilds the kernel so
    a monkeypatch made after the closure's answer is in hand reaches the kernel only.

    Args:
        fo_: The module's warm FO backend at the bundle's state, with one adjoint.

    Returns:
        ``(closure vjp, element kernel, its arguments, live, names)``.
    """
    from jaxmali.solver.fo.assembly import (
        fo_qp_geometry,
        fo_residual_cotangent_of_theta,
        fo_residual_of_theta,
    )

    be, lin = _establish_retained_point(fo_)
    grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
    names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
    theta = fo_["theta"]
    args = tuple(theta[n] for n in names)
    live = tuple(i for i, n in enumerate(names) if args[i] is not None)
    lat_traced, lat_arg, _gkey = be.sweep_lateral(grid, ffields, live)
    static = be.static._replace(wach_vertices=None, wach_weights=None)
    kw = dict(lateral_traced=lat_traced)
    rot = fo_residual_of_theta(static, grid, fg, live, names, remat=True, **kw)
    geom = jax.block_until_ready(fo_qp_geometry(grid, jnp.asarray(grid.coords)))

    def closure_vjp(
        u_s: "jax.Array",
        lam_: "jax.Array",
        cm: "ArrayLike",
        sl: "FemGeometrySelection | None",
        lt: tuple | None,
        *la: "jax.Array",
    ) -> tuple:
        _, vjp = jax.vjp(lambda *la_: rot(u_s, cm, sl, lt, *la_), *la)
        return vjp(lam_)

    state = be.ctx.elem_state  # the derivative fill's retained S at u* (np=1: the full grid)
    assert state is not None, (
        "the adjoint re-driven above left no retained linearization state — the fill is "
        "supposed to run on every adjoint (`ensure_derivative_fill`), so this is a defect "
        "in the fill, not the order dependence the record fixed"
    )
    assert be.ctx.lam_stash is not None, "the re-driven adjoint left no lambda stash"

    def element_kernel(state_: tuple = state) -> "Callable":
        cot = fo_residual_cotangent_of_theta(static, grid, fg, live, names, **kw)
        return jax.jit(
            lambda u_s, lam_, cm, sl, lt, *la: cot(u_s, lam_, cm, sl, lt, geom, state_, *la)
        )

    u_star, lam = be.ctx.lam_stash
    call_args = (
        jnp.asarray(u_star),
        jnp.asarray(lam),
        lin["cell_m"],
        lin["sel"],
        lat_arg,
        *[jnp.asarray(args[i]) for i in live],
    )
    return jax.jit(closure_vjp), element_kernel, call_args, live, names


def test_the_retained_state_sweep_IS_the_closure_vjp_and_a_severed_pullback_is_visible(
    fo: dict,
) -> None:
    """The adjoint's sweep does not differentiate the theta-residual closure with ``jax.vjp``.

    It runs ``assembly.fo_residual_cotangent`` over the retained QP geometry table — the physics
    half of the element kernel linearised and transposed block by block at fixed u*, the geometry
    pulled back in closed form from the table, the linear tail (SDBC rows, the capacity blend)
    transposed by hand, the lateral BC as a whole. The cross-implementation row: the two spellings
    are the same arithmetic transposed by different routes, so they agree to round-off on every
    declared parameter — a band of 1e-12 max-relative against a measured 7e-16 here (humboldt3km,
    both the hard and the smooth modes) and 9.6e-14 on rank 0's owned set of the production case at
    np=16 at the production cubature degree (the flow factor's measure-weighted mean accumulates in
    a different order per block); the band is 10x the worst measurement and still one decade under
    the bank's 1e-11.

    The negative control is value-preserving: the closed-form geometry pullback is replaced by zeros
    inside the kernel only, after the closure's answer is in hand — no forward value moves, the
    table -> coordinates chain is severed, and the thickness/bed cotangents move by O(1). The
    injection is asserted to have landed (the patched callable is what the module resolves, and it
    was traced) before the verdict is read.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    from jaxmali.solver.fo import assembly as _asm

    closure_vjp, element_kernel, call_args, live, names = _sweep_closures(fo)
    ref = [np.asarray(x) for x in jax.block_until_ready(closure_vjp(*call_args))]
    got = [np.asarray(x) for x in jax.block_until_ready(element_kernel()(*call_args))]
    assert len(live) == 5, live  # every declared parameter, or the row is narrower than the bank
    worst = {}
    for k, i in enumerate(live):
        scale = float(np.abs(ref[k]).max())
        assert scale > 0.0, f"{names[i]}: the closure's cotangent is identically zero"
        worst[names[i]] = float(np.abs(got[k] - ref[k]).max() / scale)
    # ---- NC: sever table -> coordinates inside the kernel, every value untouched
    real = _asm.geometry_pullback
    traced = [0]

    def severed(
        grad: "jax.Array", qmeas: "jax.Array", grad_bar: "jax.Array", qmeas_bar: "jax.Array"
    ) -> "jax.Array":
        traced[0] += 1
        return jnp.zeros_like(real(grad, qmeas, grad_bar, qmeas_bar))

    _asm.geometry_pullback = severed
    try:
        assert _asm.geometry_pullback is severed, "the injection did not land"
        nc = [np.asarray(x) for x in jax.block_until_ready(element_kernel()(*call_args))]
    finally:
        _asm.geometry_pullback = real
    assert traced[0] > 0, "the severed pullback was never traced — the NC measured nothing"
    assert _asm.geometry_pullback is real
    nc_move = {
        names[i]: float(np.abs(nc[k] - ref[k]).max() / np.abs(ref[k]).max())
        for k, i in enumerate(live)
    }
    # ---- NC2: the retained derivative dmu/deps zeroed — the viscosity's strain
    # dependence severed in the state the sweep consumes, every value untouched
    mu_t, la_t, le_t, lk_t = fo["backend"].ctx.elem_state
    nc2 = [
        np.asarray(x)
        for x in jax.block_until_ready(
            element_kernel((mu_t, la_t, jnp.zeros_like(le_t), lk_t))(*call_args)
        )
    ]
    nc2_move = {
        names[i]: float(np.abs(nc2[k] - ref[k]).max() / np.abs(ref[k]).max())
        for k, i in enumerate(live)
    }
    _artifact(
        f"fo_sweep_retained_state_vs_closure_{_BUNDLE}.npz",
        **{f"agree_{k}": np.array([v]) for k, v in worst.items()},
        **{f"nc_{k}": np.array([v]) for k, v in nc_move.items()},
        **{f"nc2_{k}": np.array([v]) for k, v in nc2_move.items()},
    )
    print(
        "\n  retained-state sweep vs closure vjp (max rel): "
        + "  ".join(f"{k} {v:.2e}" for k, v in worst.items())
        + "\n  NC (geometry pullback severed):                "
        + "  ".join(f"{k} {v:.2e}" for k, v in nc_move.items())
        + "\n  NC2 (retained dmu/deps zeroed):                "
        + "  ".join(f"{k} {v:.2e}" for k, v in nc2_move.items())
    )
    bad = {k: v for k, v in worst.items() if v > 1e-12}
    assert not bad, (
        f"the retained-state sweep disagrees with the closure-level vjp: {bad}. The two "
        "are one arithmetic transposed by different routes and agree to round-off "
        "(measured 7e-16 here, 9.6e-14 at hist_08); a move beyond 1e-12 is a DEFECT in the "
        "geometry pullback, the "
        "hand-transposed tail (the SDBC rows, the capacity blend, the lateral term) or a "
        "scatter, not a band"
    )
    # thickness and bed reach F through the geometry (coords) and the basal kernel;
    # severing the table -> coordinates pullback moves both by O(1)
    assert nc_move["thickness"] > 1e-3 and nc_move["bedTopography"] > 1e-3, (
        f"the negative control did not fire: {nc_move} — an instrument that cannot fail "
        "on the chain it exists to check is not evidence"
    )
    # the strain-rate dependence of the viscosity reaches every parameter through
    # mu's cotangent; zeroing the retained partial moves thickness by O(1)
    assert nc2_move["thickness"] > 1e-3, (
        f"NC2 did not fire: {nc2_move} — the sweep is not consuming the retained dmu/deps"
    )


def test_the_retained_state_tangent_IS_the_closure_jvp_and_a_severed_pushforward_is_visible(
    fo: dict,
) -> None:
    """The retained-state tangent is the closure's jvp, and a severed pushforward shows.

    The tangent's ``(dF/dtheta) dtheta`` does not differentiate the theta-residual closure with
    ``jax.jvp``; it runs ``assembly.fo_residual_tangent`` over the retained QP geometry table and
    the fill's ``S`` — the geometry's tangent in closed form from the table (`geometry_tangent`,
    the forward dual of `geometry_pullback`), ``dμ`` from the three retained partials, the stress
    map's jvp with its inputs as arguments, the basal kernel per side, the lateral BC as a whole,
    the linear tail. The cross-implementation row: one arithmetic pushed forward by two routes, so
    the two agree to round-off on every declared parameter — the same 1e-12 max-relative band the
    sweep's row holds, for the same reason.

    Two value-preserving negative controls, each asserted to have landed: (1) the closed-form
    geometry tangent replaced by zeros inside the kernel only — the coordinates' forward chain is
    severed, and thickness/bed (which reach F through the coordinates) move by O(1); (2) the
    retained ``dμ/dε²`` zeroed in the state the kernel consumes — the viscosity's strain dependence
    severed, thickness moves by O(1).

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    from jaxmali.solver.fo import assembly as _asm
    from jaxmali.solver.fo.assembly import (
        fo_qp_geometry,
        fo_residual_of_theta,
        fo_residual_tangent_of_theta,
    )

    be, lin = _establish_retained_point(fo)
    grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
    names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
    theta = fo["theta"]
    args = tuple(theta[n] for n in names)
    live = tuple(i for i, n in enumerate(names) if args[i] is not None)
    assert len(live) == 5, live
    lat_traced, lat_arg, _gkey = be.sweep_lateral(grid, ffields, live)
    static = be.static._replace(wach_vertices=None, wach_weights=None)
    kw = dict(lateral_traced=lat_traced)
    rot = fo_residual_of_theta(static, grid, fg, live, names, **kw)
    geom = jax.block_until_ready(fo_qp_geometry(grid, jnp.asarray(grid.coords)))
    state = be.ctx.elem_state  # established above
    u_star, _lam = be.ctx.lam_stash
    prim = tuple(jnp.asarray(args[i]) for i in live)
    rng = np.random.default_rng(20260912)
    # a direction on every live parameter (so the row cannot pass on a zero tangent)
    tang = tuple(
        jnp.asarray(rng.standard_normal(np.shape(p)) * 1e-3 * (1.0 + jnp.abs(p))) for p in prim
    )
    common = (jnp.asarray(u_star), lin["cell_m"], lin["sel"], lat_arg)

    def closure_jvp(
        u_s: "jax.Array",
        cm: "ArrayLike",
        sl: "FemGeometrySelection | None",
        lt: tuple | None,
        prim_: tuple,
        tang_: tuple,
    ) -> tuple:
        return jax.jvp(lambda *la: rot(u_s, cm, sl, lt, *la), prim_, tang_)[1]

    def tangent_kernel(state_: tuple = state) -> "Callable":
        tan = fo_residual_tangent_of_theta(static, grid, fg, live, names, **kw)
        return jax.jit(lambda u_s, cm, sl, lt, p_, t_: tan(u_s, cm, sl, lt, geom, state_, p_, t_))

    ref = np.asarray(jax.block_until_ready(jax.jit(closure_jvp)(*common, prim, tang)))
    got = np.asarray(jax.block_until_ready(tangent_kernel()(*common, prim, tang)))
    scale = float(np.abs(ref).max())
    assert scale > 0.0, "the closure's tangent is identically zero — the row cannot fail"
    agree = float(np.abs(got - ref).max() / scale)
    # per-parameter agreement too, one direction at a time (the sweep's row is per parameter)
    per = {}
    for k, i in enumerate(live):
        one = tuple(t if j == k else jnp.zeros_like(t) for j, t in enumerate(tang))
        r1 = np.asarray(jax.block_until_ready(jax.jit(closure_jvp)(*common, prim, one)))
        g1 = np.asarray(jax.block_until_ready(tangent_kernel()(*common, prim, one)))
        s1 = float(np.abs(r1).max())
        assert s1 > 0.0, f"{names[i]}: the closure's tangent along this parameter is zero"
        per[names[i]] = float(np.abs(g1 - r1).max() / s1)
    # ---- NC1: sever the table -> coordinates forward chain inside the kernel ----------
    real = _asm.geometry_tangent
    traced = [0]

    def severed(
        grad: "jax.Array", qmeas: "jax.Array", xc_dot: "jax.Array"
    ) -> "tuple[jax.Array, jax.Array]":
        traced[0] += 1
        g_d, qm_d = real(grad, qmeas, xc_dot)
        return jnp.zeros_like(g_d), jnp.zeros_like(qm_d)

    _asm.geometry_tangent = severed
    try:
        assert _asm.geometry_tangent is severed, "the injection did not land"
        nc = np.asarray(jax.block_until_ready(tangent_kernel()(*common, prim, tang)))
    finally:
        _asm.geometry_tangent = real
    assert traced[0] > 0, "the severed tangent was never traced — the NC measured nothing"
    nc_move = float(np.abs(nc - ref).max() / scale)
    # ---- NC2: the retained dmu/deps zeroed in the state the kernel consumes ---------
    mu_t, la_t, le_t, lk_t = state
    nc2 = np.asarray(
        jax.block_until_ready(
            tangent_kernel((mu_t, la_t, jnp.zeros_like(le_t), lk_t))(*common, prim, tang)
        )
    )
    nc2_move = float(np.abs(nc2 - ref).max() / scale)
    _artifact(
        f"fo_tangent_retained_state_vs_closure_{_BUNDLE}.npz",
        agree=np.array([agree]),
        **{f"agree_{k}": np.array([v]) for k, v in per.items()},
        nc_geometry=np.array([nc_move]),
        nc_dmu_deps=np.array([nc2_move]),
    )
    print(
        f"\n  retained-state tangent vs closure jvp (max rel): all {agree:.2e}; "
        + "  ".join(f"{k} {v:.2e}" for k, v in per.items())
        + f"\n  NC (geometry tangent severed): {nc_move:.2e}   NC2 (retained dmu/deps zeroed): "
        f"{nc2_move:.2e}"
    )
    bad = {k: v for k, v in per.items() if v > 1e-12}
    assert agree <= 1e-12 and not bad, (
        f"the retained-state tangent disagrees with the closure-level jvp: all {agree:.3e}, "
        f"{bad} — one arithmetic pushed forward by two routes agrees to round-off; a move "
        "beyond 1e-12 is a DEFECT in the geometry tangent, the S contraction, the basal or "
        "lateral jvp or the linear tail, not a band"
    )
    # The NC THRESHOLDS are set against the BAND, not picked: measured on humboldt3km, the
    # geometry-tangent severance moves the tangent by 6.5e-04 of its scale and the dmu/deps
    # severance by 1.2e-03 (a random direction on all five parameters; the geometry chain is a small
    # share of it), against an agreement of 1.7e-16 — so 1e-8 sits four decades above the 1e-12 band
    # and five below either move, and the sweep row's 1e-3 (where severing the pullback moves
    # thickness by 8e-2) would fire false on 6.5e-4
    assert nc_move > 1e-8, (
        f"the geometry-tangent negative control did not fire ({nc_move:.3e}) — an instrument "
        "that cannot fail on the chain it exists to check is not evidence"
    )
    assert nc2_move > 1e-8, f"the dmu/deps negative control did not fire ({nc2_move:.3e})"


def test_the_hvp_stages_over_the_recomputed_state_ARE_the_closures_jvp_of_vjp(fo: dict) -> None:
    """The HVP's second-order stages are `jax.jvp` over the cotangent kernel in recompute mode.

    The HVP's second-order stages are `jax.jvp` over the cotangent kernel in recompute mode (the
    geometry and the linearization state formed in-graph, the u-cotangent ``Jᵀλ`` returned beside
    the θ-cotangents), not the jvp of a `jax.vjp` over the element scan under `remat` (the taped
    spelling). The cross-implementation row: stage 2 (``d/dε[Jᵀλ]`` along ``(du, dθ)``) and stage 3
    (``d/dε[(dF/dθ)ᵀλ]`` along ``(du, dλ, dθ)``) by both routes, one second derivative pushed
    forward through two spellings — round-off agreement, at 1e-10 max-relative (second derivatives
    of the stiffened Glen law across two orderings; the first-order rows hold 1e-12). Also the
    first-order identities the recompute mode must reproduce: its θ-cotangent equals the
    retained-table kernel's at the same (u*, λ), and its ``Jᵀλ`` equals `jax.vjp` of the residual
    with respect to u — both at 1e-12.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    from jaxmali.solver.fo.assembly import (
        fo_qp_geometry,
        fo_residual_cotangent_of_theta,
        fo_residual_of_theta,
    )

    be, lin = _establish_retained_point(fo)
    grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
    names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
    theta = fo["theta"]
    args = tuple(theta[n] for n in names)
    live = tuple(i for i, n in enumerate(names) if args[i] is not None)
    assert len(live) == 5, live
    lat_traced, lat_arg, _gkey = be.sweep_lateral(grid, ffields, live)
    static = be.static._replace(wach_vertices=None, wach_weights=None)
    kw = dict(lateral_traced=lat_traced)
    rot = fo_residual_of_theta(static, grid, fg, live, names, remat=True, **kw)
    cot_rc = fo_residual_cotangent_of_theta(static, grid, fg, live, names, u_cotangent=True, **kw)
    cot_tab = fo_residual_cotangent_of_theta(static, grid, fg, live, names, **kw)
    geom = jax.block_until_ready(fo_qp_geometry(grid, jnp.asarray(grid.coords)))
    state = be.ctx.elem_state  # established above
    u_star, lam = be.ctx.lam_stash
    u_j, lam_j = jnp.asarray(u_star), jnp.asarray(lam)
    cm, sl = lin["cell_m"], lin["sel"]
    prim = tuple(jnp.asarray(args[i]) for i in live)
    rng = np.random.default_rng(20260913)
    tg = tuple(
        jnp.asarray(rng.standard_normal(np.shape(p)) * 1e-3 * (1.0 + jnp.abs(p))) for p in prim
    )
    du = jnp.asarray(rng.standard_normal(u_j.shape) * 1e-3 * (1.0 + jnp.abs(u_j)))
    dlam = jnp.asarray(rng.standard_normal(lam_j.shape) * float(jnp.abs(lam_j).max()) * 1e-3)

    def rel(a: "ArrayLike | tuple", b: "ArrayLike | tuple") -> float:
        a = a if isinstance(a, tuple) else (a,)
        b = b if isinstance(b, tuple) else (b,)
        return max(
            float(
                np.abs(np.asarray(x) - np.asarray(y)).max()
                / max(np.abs(np.asarray(y)).max(), 1e-300)
            )
            for x, y in zip(a, b)
        )

    # ---- first order: the recompute mode reproduces the retained kernel and Jᵀλ -------
    tb_rc, ub_rc = jax.jit(lambda: cot_rc(u_j, lam_j, cm, sl, lat_arg, None, None, *prim))()
    tb_tab = jax.jit(lambda: cot_tab(u_j, lam_j, cm, sl, lat_arg, geom, state, *prim))()
    _, vjp_u = jax.vjp(lambda uu: rot(uu, cm, sl, lat_arg, *prim), u_j)
    (ub_ref,) = jax.jit(lambda: vjp_u(lam_j))()
    first_theta = rel(tuple(tb_rc), tuple(tb_tab))
    first_u = rel(ub_rc, ub_ref)
    # Jᵀλ by a third, independent route: PETSc's `multTranspose` on the assembled J at
    # this u* (the fill's blocks, bitwise the forward's). ``Jᵀλ`` is a cancellation-
    # limited node sum — the per-element stress terms are orders larger than the sum
    # they leave — so two exact transposes summed in different orders differ at far more
    # than 1e-16 of the result; the first run read the recompute kernel 2.94e-11 from
    # `jax.vjp`, and the question is whether that is the quantity's own floor. The band
    # for the u-part is therefore derived in-row: 10x the distance between the two
    # independent spellings (jax.vjp against the assembled operator), never picked.
    ctx = be.ctx
    ctx.ensure_derivative_fill(u_star, be.lin_key)
    lv = ctx.x.duplicate()
    lv.setArray(np.asarray(lam, dtype=np.float64).reshape(-1)[ctx.n2o][ctx.rstart : ctx.rend])
    ov = ctx.x.duplicate()
    ctx.mat.multTranspose(lv, ov)
    ub_petsc = np.asarray(ov.getArray(readonly=True))[ctx.o2n].reshape(-1, 2).copy()
    lv.destroy()
    ov.destroy()
    # The assembled J carries identity rows on the Dirichlet DOFS (a solvable operator
    # for SNES), so PETSc's Jᵀλ returns λ there where the residual's own rows are
    # identically zero and both JAX spellings return 0 — the first comparison read 70 %
    # on exactly those dofs. They are prescribed values, not unknowns: excluded here.
    for c in tuple(grid.dirichlet_comps):
        ub_petsc[np.asarray(grid.dirichlet_nodes), c] = 0.0
    floor_u = rel(np.asarray(ub_ref), ub_petsc)
    first_u_petsc = rel(np.asarray(ub_rc), ub_petsc)

    # ---- second order, stage 2: d/dε[Jᵀλ] along (du, dθ) -----------------------------
    def old2(uu: "jax.Array", *la: "jax.Array") -> "jax.Array":
        return jax.grad(lambda w: jnp.vdot(lam_j, rot(w, cm, sl, lat_arg, *la)))(uu)

    def new2(uu: "jax.Array", *la: "jax.Array") -> "jax.Array":
        return cot_rc(uu, lam_j, cm, sl, lat_arg, None, None, *la)[1]

    ref2 = jax.jit(lambda: jax.jvp(old2, (u_j, *prim), (du, *tg))[1])()
    got2 = jax.jit(lambda: jax.jvp(new2, (u_j, *prim), (du, *tg))[1])()
    stage2 = rel(got2, ref2)

    # ---- second order, stage 3: d/dε[(dF/dθ)ᵀλ] along (du, dλ, dθ) --------------------
    def old3(uu: "jax.Array", lv: "jax.Array", *la: "jax.Array") -> tuple:
        _, vjp = jax.vjp(lambda *aa: rot(uu, cm, sl, lat_arg, *aa), *la)
        return vjp(lv)

    def new3(uu: "jax.Array", lv: "jax.Array", *la: "jax.Array") -> tuple:
        return cot_rc(uu, lv, cm, sl, lat_arg, None, None, *la)[0]

    ref3 = jax.jit(lambda: jax.jvp(old3, (u_j, lam_j, *prim), (du, dlam, *tg))[1])()
    got3 = jax.jit(lambda: jax.jvp(new3, (u_j, lam_j, *prim), (du, dlam, *tg))[1])()
    stage3 = rel(tuple(got3), tuple(ref3))
    for x in (ref2, got2):
        assert float(np.abs(np.asarray(x)).max()) > 0.0, "stage 2 is identically zero"
    _artifact(
        f"fo_hvp_recomputed_state_vs_closure_{_BUNDLE}.npz",
        first_order_theta=np.array([first_theta]),
        first_order_u=np.array([first_u]),
        first_order_u_vs_petsc=np.array([first_u_petsc]),
        floor_u_vjp_vs_petsc=np.array([floor_u]),
        stage2=np.array([stage2]),
        stage3=np.array([stage3]),
    )
    print(
        f"\n  recompute-mode cotangent vs retained kernel (theta) {first_theta:.2e}; Jᵀλ vs "
        f"jax.vjp {first_u:.2e}, vs PETSc's assembled Jᵀλ {first_u_petsc:.2e} (jax.vjp vs PETSc "
        f"{floor_u:.2e} = the quantity's own floor); HVP stage 2 new vs jvp-of-vjp {stage2:.2e}; "
        f"stage 3 {stage3:.2e}"
    )
    assert first_theta <= 1e-12, (
        f"the recompute mode's θ-cotangent is off the retained kernel: {first_theta:.3e}"
    )
    band_u = max(10.0 * floor_u, 1e-13)
    assert first_u <= band_u and first_u_petsc <= band_u, (
        f"the recompute mode's Jᵀλ is off jax.vjp by {first_u:.3e} and off PETSc's assembled "
        f"Jᵀλ by {first_u_petsc:.3e}, against 10x the two independent spellings' own distance "
        f"{floor_u:.3e} — a defect in the u-part (the strain transpose, the basal u-part or the "
        "tail), not the floor"
    )
    assert stage2 <= 1e-10, f"HVP stage 2 by the two routes disagrees: {stage2:.3e}"
    assert stage3 <= 1e-10, f"HVP stage 3 by the two routes disagrees: {stage3:.3e}"


def test_a_REPEATED_linear_solve_at_an_unchanged_state_and_rhs_costs_ZERO_krylov_and_is_bitwise(
    fo: dict,
) -> None:
    """The linear-SOLVE memo.

    Newton-CG's full operator solves ``Jᵀλ`` for a right-hand side that depends on z alone, once per
    Hv, k_CG times per linearization — identical solves on the retained (J, PC), 1.36 s each on the
    production case at np=16. `FOSolveContext.linear_solve` returns the retained solution when
    the fill token (state key + PETSc's `Mat.stateGet()`), the direction, the rhs bytes and the u*
    bytes all match. Four clauses:

    1. a repeat at an unchanged (J, rhs) is bitwise the first solve and costs zero Krylov —
       `last_transpose_ksp` reads 0 and `linear_ksp_total` does not move — and the hit is counted
       (`linear_memo_hits`);
    2. a different rhs at the same state re-solves (Krylov > 0, no hit);
    3. an interleaved forward solve at another state, then the fixture's state re-established
       through the backend (which installs it again — a direct context call after the interleaving
       would fill J(u*) with the other state's fields: a 7.3e-05 move, measured), moves the token,
       so the first rhs re-solves — and reproduces the first solution bitwise,
       `test_adjoint_is_order_independent`'s claim at the memo's own level (the refill rebuilds the
       same J and the same PC, and FGMRES from a zero start is deterministic);
    4. the tangent direction has its own key: the same rhs through `tangent_solve` is not served the
       transpose's solution.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    be, lin = _establish_retained_point(fo)
    ctx = be.ctx
    key = be.lin_key
    u_star = np.asarray(lin["u"])
    rng = np.random.default_rng(20260914)
    rhs = rng.standard_normal(u_star.shape) * 1e-3
    rhs2 = rng.standard_normal(u_star.shape) * 1e-3
    hits0 = ctx.linear_memo_hits

    lam1, rel1, r1 = ctx.adjoint_solve(rhs, u_star, state_key=key)
    ksp1, total1 = ctx.last_transpose_ksp, ctx.linear_ksp_total
    lam2, rel2, r2 = ctx.adjoint_solve(rhs, u_star, state_key=key)
    ksp2, total2 = ctx.last_transpose_ksp, ctx.linear_ksp_total
    lam3, _rel3, _r3 = ctx.adjoint_solve(rhs2, u_star, state_key=key)
    ksp3 = ctx.last_transpose_ksp
    du, _rt, _rr = ctx.tangent_solve(rhs, u_star, state_key=key)
    ksp_t = ctx.last_transpose_ksp
    # The memo holds more than the last SOLVE: Newton-CG's Hv alternates a tangent solve, one
    # transpose for the Gauss-Newton half and the z-only transpose, and a one-slot memo read 0 hits
    # over three consecutive HVPs — after two other solves the first rhs must still be served
    lam2b, _rel2b, _r2b = ctx.adjoint_solve(rhs, u_star, state_key=key)
    ksp2b = ctx.last_transpose_ksp
    assert ksp2b == 0 and np.array_equal(lam2b, lam1), (
        "the first rhs was evicted by two intervening solves at the same state"
    )
    # the interleaving: a forward solve at another state, the fixture's state back
    # through the backend (its own adjoint installs it and fills J at u*), then
    # the first rhs again — a memo miss on a fresh token
    h = np.asarray(fo["theta"]["thickness"], dtype=np.float64)
    be.solve({"thickness": h * (1.0 + 1e-3)})
    be.adjoint(fo["cot"], wrt=fo["names"], fields=None, guess=fo["seed"])
    assert be.lin_key == key
    lam4, _rel4, _r4 = ctx.adjoint_solve(rhs, u_star, state_key=key)
    ksp4 = ctx.last_transpose_ksp
    _artifact(
        f"fo_linear_solve_memo_{_BUNDLE}.npz",
        ksp=np.array([ksp1, ksp2, ksp3, ksp_t, ksp4]),
        max_abs_repeat=np.array([float(np.abs(lam2 - lam1).max())]),
        max_abs_interleaved=np.array([float(np.abs(lam4 - lam1).max())]),
        hits=np.array([ctx.linear_memo_hits - hits0]),
    )
    print(
        f"\n  transpose Krylov: first {ksp1}, repeat {ksp2}, other rhs {ksp3}, tangent {ksp_t}, "
        f"after an interleaved solve {ksp4}; |repeat − first| {np.abs(lam2 - lam1).max():.1e}, "
        f"|interleaved − first| {np.abs(lam4 - lam1).max():.1e}; "
        f"hits {ctx.linear_memo_hits - hits0}"
    )
    assert ksp1 > 0 and r1 > 0, (ksp1, r1)
    assert ksp2 == 0 and total2 == total1 and np.array_equal(lam2, lam1) and rel2 == rel1, (
        "a repeated solve at an unchanged (J, rhs) was not served from the memo bitwise: "
        f"Krylov {ksp2}, total {total1} -> {total2}, max |d| {np.abs(lam2 - lam1).max():.2e}"
    )
    assert ctx.linear_memo_hits - hits0 == 2, ctx.linear_memo_hits - hits0
    assert ksp3 > 0 and not np.array_equal(lam3, lam1), "a DIFFERENT rhs was served the memo"
    assert ksp_t > 0 and not np.array_equal(du, lam1), (
        "the tangent direction was served the transpose's solution"
    )
    assert ksp4 > 0, (
        "the interleaved forward solve did not move the token — the memo is history-dependent"
    )
    assert np.array_equal(lam4, lam1), (
        f"after an interleaved solve the re-solve at the first (J, rhs) differs from the first "
        f"solution by {np.abs(lam4 - lam1).max():.2e} — the refill or the PC rebuild is not "
        "deterministic, and `test_adjoint_is_order_independent`'s claim is at risk"
    )


# Timing: clause (5) asserts the S-only kernel's cost against the fill's.
@pytest.mark.timing
def test_a_RETAINED_jacobian_restores_BITWISE_and_the_S_only_kernel_IS_the_fills(fo: dict) -> None:
    """`fo_jacobian_retention`'s `gated_by` row.

    Five clauses, all exact: (1) the S-only kernel's four arrays are bitwise the fill's own S at the
    same (u*, theta) — if XLA's fusion without the Jacobian beside it had moved a bit, the retention
    would be refused here rather than banded; (2) a restore puts back the fill's CSR values bitwise
    (read back through PETSc) and leaves the operator keyed; (3) lambda solved after a restore is
    bitwise lambda solved after a fresh fill — the PC is rebuilt from the same J, so the history the
    order-independence row refuses a kept PC for does not exist; (4) the key's negative control: a
    moved state finds nothing to restore and fills (the fill log says `adopt`/`ensure`/`solve`,
    never `restore`); (5) the S-only cost against the fill's, measured warm on this fixture, and the
    row refuses the retention if the S-only kernel is not at least twice cheaper than the fill it
    replaces.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    from jaxmali.solver.fo.solve import JACOBIAN_RETENTION_ENV

    be, lin = _establish_retained_point(fo)
    ctx = be.ctx
    theta, cot, names = fo["theta"], fo["cot"], fo["names"]
    key = be.lin_key
    u_star = np.asarray(lin["u"])
    # the spelling under test is selected here (the default is `refill`)
    prev_spelling = os.environ.get(JACOBIAN_RETENTION_ENV)
    os.environ[JACOBIAN_RETENTION_ENV] = "hold_across_sweeps"
    try:
        _retained_row(be, ctx, lin, theta, cot, names, key, u_star)
    finally:
        if prev_spelling is None:
            os.environ.pop(JACOBIAN_RETENTION_ENV, None)
        else:
            os.environ[JACOBIAN_RETENTION_ENV] = prev_spelling


def _retained_row(
    be: "FOBackend",
    ctx: "FOSolveContext",
    lin: dict,
    theta: dict,
    cot: "np.ndarray",
    names: tuple[str, ...],
    key: bytes,
    u_star: "np.ndarray",
) -> None:
    import time

    # The retention is directed (the addendum): the establishing fill is an adjoint's and
    # retains nothing — asserted after a backward fill under the retained spelling — so
    # this row retains through the forward argument, as the tangent operator does
    ctx.jac_store.clear()
    ctx.jac_state_key = None
    assert ctx.ensure_derivative_fill(u_star, key, retain=False)
    assert key not in ctx.jac_store, "a backward fill retained"
    ctx.jac_state_key = None
    assert ctx.ensure_derivative_fill(u_star, key, retain=True)
    assert key in ctx.jac_store, "the forward fill at the established state was not retained"

    def fill_args() -> tuple:
        return (
            jnp.asarray(ctx.full_x_of(u_star)),
            ctx.fields,
            ctx.dv,
            ctx.coords,
            ctx.ew,
            ctx.nc,
            ctx.lw if ctx.lw is not None else ctx.lw_default,
            ctx.lat_nodes,
            ctx.lat_valid,
            ctx.geom,
        )

    # (1) the S-only kernel against the fill's S at this state
    assert ctx.elem_state is not None
    s_fill = tuple(np.asarray(a) for a in ctx.elem_state)
    s_only = ctx.state_jit(
        jnp.asarray(ctx.full_x_of(u_star)), ctx.fields, ctx.dv, ctx.coords, ctx.nc, ctx.geom
    )
    s_only = tuple(np.asarray(jax.block_until_ready(a)) for a in s_only)
    jax.block_until_ready(ctx.fill_jit(*fill_args()))  # both warm before timing
    walls_s, walls_f = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        out = ctx.state_jit(
            jnp.asarray(ctx.full_x_of(u_star)),
            ctx.fields,
            ctx.dv,
            ctx.coords,
            ctx.nc,
            ctx.geom,
        )
        jax.block_until_ready(out)
        walls_s.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        jax.block_until_ready(ctx.fill_jit(*fill_args()))
        walls_f.append(time.perf_counter() - t0)
    s_bitwise = all(np.array_equal(a, b) for a, b in zip(s_only, s_fill))
    s_rel = max(
        float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))
        for a, b in zip(s_only, s_fill)
    )
    # (2)(3) a restore against a fresh fill, same rhs, same state: the operator's bytes
    # read back, the fill log's callers, and lambda
    rhs = np.random.default_rng(20260916).standard_normal(u_star.shape) * 1e-3
    vals_fill = ctx.mat.getValuesCSR()[2].copy()
    n_log = len(ctx.fill_log)
    ctx.jac_state_key = None  # the guard misses without the matrix moving
    lam_restored, _rel, _r = ctx.adjoint_solve(rhs, u_star, state_key=key)
    restored = [r for r in ctx.fill_log[n_log:] if r["caller"] == "restore"]
    vals_restored = ctx.mat.getValuesCSR()[2].copy()
    ksp_restored = ctx.last_transpose_ksp
    stored = ctx.jac_store.pop(key)  # evict: the same solve after a fresh fill
    ctx.jac_state_key = None
    n_log = len(ctx.fill_log)
    lam_refill, _rel, _r = ctx.adjoint_solve(rhs, u_star, state_key=key)
    filled = [r for r in ctx.fill_log[n_log:] if r["caller"] == "solve"]
    ksp_refill = ctx.last_transpose_ksp
    # (4) the negative control: a moved state finds nothing to restore and fills
    # (`fields=None` means the template's theta — the fixture's own key — so the moved
    # state goes in through `fields` on both calls)
    moved_fields = {"thickness": theta["thickness"] * (1.0 + 1e-3)}
    be.solve(moved_fields)
    n_log = len(ctx.fill_log)
    be.adjoint(cot, wrt=names, fields=moved_fields, guess=be.last_seed)
    assert be.lin_key != key, "the moved state hashed to the fixture's key"
    moved = [r["caller"] for r in ctx.fill_log[n_log:]]
    moved_key = be.lin_key
    values_bitwise = bool(np.array_equal(vals_fill, vals_restored))
    lambda_bitwise = bool(np.array_equal(np.asarray(lam_restored), np.asarray(lam_refill)))
    _artifact(
        f"fo_jacobian_retention_{_BUNDLE}.npz",
        s_only_bitwise=s_bitwise,
        s_rel=s_rel,
        s_only_walls=np.array(walls_s),
        fill_walls=np.array(walls_f),
        values_bitwise=values_bitwise,
        lambda_bitwise=lambda_bitwise,
        ksp=np.array([ksp_restored, ksp_refill]),
        store_mb=ctx.jac_store_bytes() / 1e6,
        moved_callers=np.array(moved),
    )
    print(
        f"\n  S-only vs the fill's S: bitwise {s_bitwise} (rel {s_rel:.2e}); S-only "
        f"{min(walls_s):.3f} s vs the fill {min(walls_f):.3f} s warm "
        f"({min(walls_s) / min(walls_f):.2f}x); J restored bitwise {values_bitwise} "
        f"({len(restored)} restore, {len(filled)} refill in the log); lambda after a restore "
        f"vs after a refill bitwise {lambda_bitwise} at {ksp_restored}/{ksp_refill} its; "
        f"moved state filled by {moved}; store {ctx.jac_store_bytes() / 1e6:.1f} MB"
    )
    assert s_bitwise, f"the S-only kernel is not the fill's S: rel {s_rel:.3e} — REFUSED"
    assert len(restored) == 1 and len(filled) == 1, (restored, filled)
    assert values_bitwise, "the restored J is not the fill's bytes"
    assert lambda_bitwise, "lambda after a restore differs from lambda after a fill"
    assert ksp_restored == ksp_refill, (ksp_restored, ksp_refill)
    assert "restore" not in moved and moved, moved
    assert moved_key not in ctx.jac_store, "the moved state's BACKWARD fill retained"
    assert min(walls_s) < 0.5 * min(walls_f), (min(walls_s), min(walls_f))
    ctx.jac_store[key] = stored  # leave the fixture's store as the rows below expect


#: The set-up bytes, measured in a fresh process. The instrument is a resident-set delta across the
#: held entry's first derivative solve (`_note_held_setup_bytes`), and a delta is a fresh-process
#: measurement: in a shared xdist worker the pages the set-up takes can be ones an earlier row
#: freed, and it reads 0 (three times in one `-n 8` pass). The row runs only in the parallel pass,
#: so a `> 0` clause judged only outside a worker could not fail where it runs. The child below runs
#: the same A → B → A on a backend of its own (`sys.executable -c`, the tree under test on
#: `PYTHONPATH`) and prints what the store read, and the row judges that line in every
#: configuration. The in-process reading stays reported beside it.
_SETUP_BYTES_CHILD = """
import json, sys
import numpy as np
from jaxmali.reference import pin_mali_modes
from jaxmali.solver.fo.head import FOBackend
template, seed = sys.argv[1], int(sys.argv[2])
be = FOBackend(template, norm_f_scaled_tol=1.0e-7, linearization_retention="per_state")
be.static = pin_mali_modes(be.static)
theta = be.theta(None)
u0 = be.solve({})
cot = np.random.default_rng(seed).standard_normal(u0.shape)
names = tuple(sorted(be.capabilities.differentiable))
seed_a = be.last_seed
be.adjoint(cot, wrt=names, fields=None, guess=seed_a)
moved = {"thickness": theta["thickness"] * (1.0 + 1e-3)}
be.solve(moved)
be.adjoint(cot, wrt=names, fields=moved, guess=be.last_seed)
ctx = be.ctx
n0 = len(ctx.fill_log)
be.adjoint(cot, wrt=names, fields=None, guess=seed_a)
held = ctx.lin_held[ctx.lin_served]
reading = ctx.lin_store_reading()
out = dict(
    callers=[r["caller"] for r in ctx.fill_log[n0:]],
    setup=bool(held.setup),
    setup_bytes=int(held.setup_bytes),
    setups=sorted(int(e.setup_bytes) for e in ctx.lin_held.values() if e.setup),
    insert_bytes=int(max(e.nbytes for e in ctx.lin_held.values())),
    lin_setup_bytes=int(reading["lin_setup_bytes"]),
    lin_entry_bytes=int(reading["lin_entry_bytes"]),
    lin_store_max_states=int(reading["lin_store_max_states"]),
)
be.close()
print("SETUP_BYTES " + json.dumps(out))
"""


def _setup_bytes_in_a_fresh_process(template: str) -> dict:
    """Run `_SETUP_BYTES_CHILD` on ``template`` and return its reading (one ``SETUP_BYTES`` line).

    Args:
        template: The template directory.

    Returns:
        The reading.
    """
    import subprocess
    import sys

    import jaxmali

    src = str(pathlib.Path(jaxmali.__file__).resolve().parents[1])
    inherited = os.environ.get("PYTHONPATH")
    env = {**os.environ, "PYTHONPATH": src + (":" + inherited if inherited else "")}
    env.pop("JAXMALI_FO_LIN_STORE_MB", None)  # the child measures at the table's bound
    proc = subprocess.run(
        [sys.executable, "-c", _SETUP_BYTES_CHILD, template, str(_SEED)],
        capture_output=True,
        text=True,
        timeout=1800,
        env=env,
    )
    assert proc.returncode == 0, f"the fresh-process measurement failed:\n{proc.stderr[-3000:]}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("SETUP_BYTES ")]
    assert len(lines) == 1, (
        f"expected one SETUP_BYTES line, got {len(lines)}:\n{proc.stdout[-2000:]}"
    )
    return json.loads(lines[0][len("SETUP_BYTES ") :])


def _judge_setup_bytes(fresh: dict) -> None:
    """Judge a fresh process's setup bytes.

    The clause (it must be able to fail where the row runs): the fresh process served the return,
    its entry was set up by its own derivative solve, and the set-up's bytes are positive and
    consistently folded — a 0 is the measurement failing, not a free entry.

    Args:
        fresh: The fresh process's reading.
    """
    assert fresh["callers"] == ["held"], fresh
    assert fresh["setup"], fresh
    assert fresh["setup_bytes"] > 0, fresh
    # the fold is the minimum over the entries' positive readings (`_note_held_setup_bytes`): the
    # served entry's own reading bounds it from above, and it is never 0 while any entry read > 0
    positive = [b for b in fresh["setups"] if b > 0]
    assert positive and fresh["lin_setup_bytes"] == min(positive), fresh
    assert 0 < fresh["lin_setup_bytes"] <= fresh["setup_bytes"], fresh
    assert fresh["lin_entry_bytes"] == fresh["insert_bytes"] + fresh["lin_setup_bytes"], fresh


def _per_state_sequence(
    template: str,
    theta: dict,
    cot: "np.ndarray",
    names: tuple[str, ...],
    *,
    retention: str,
    held: "str | None" = None,
    scope: "str | None" = None,
    prepare: "Callable[[FOBackend], None] | None" = None,
) -> dict:
    """A → B → A on a fresh backend under ``retention``.

    The adjoint at the fixture's theta (a fill), a solve and an adjoint at a moved state (a fill),
    then the adjoint at the fixture's theta again — what the return costs is the row's whole
    question. Returns the two gradients at A, λ and its KSP count on each visit, the fill-log
    callers of the return, the return's op-log row and the backend (open, for the caller's reads).
    ``held`` / ``scope`` are the store's held set and scope (None = the table defaults).
    ``prepare(be)`` runs after the first solve has built the context and before the first insert
    (the cover-rows lanes' hook).

    Args:
        template: The template directory.
        theta: The fixture's theta.
        cot: The output's cotangent.
        names: The parameters differentiated.
        retention: The linearization retention.
        held: The store's held set, or None for the default.
        scope: The store's scope, or None for the default.
        prepare: A hook run on the fresh backend first, or None.

    Returns:
        The sequence's record.
    """
    from jaxmali.solver.fo.head import FOBackend

    be = FOBackend(
        template,
        norm_f_scaled_tol=1.0e-7,
        linearization_retention=retention,
        linearization_held=held,
        linearization_scope=scope,
    )
    be.static = _pin_mali_modes(be.static)
    be.solve({})
    seed_a = be.last_seed
    if prepare is not None:
        prepare(be)
    g_a1 = be.adjoint(cot, wrt=names, fields=None, guess=seed_a)
    ctx = be.ctx
    assert ctx is not None
    key_a = be.lin_key
    assert ctx.lam_stash is not None
    lam_a1 = np.asarray(ctx.lam_stash[1]).copy()
    ksp_a1 = int(ctx.last_transpose_ksp)
    moved = {"thickness": theta["thickness"] * (1.0 + 1e-3)}
    be.solve(moved)
    be.adjoint(cot, wrt=names, fields=moved, guess=be.last_seed)
    assert be.lin_key != key_a, "the moved state hashed to the fixture's key"
    n0 = len(ctx.fill_log)
    g_a2 = be.adjoint(cot, wrt=names, fields=None, guess=seed_a)
    assert be.lin_key == key_a
    return dict(
        be=be,
        key_a=key_a,
        g_a1=g_a1,
        g_a2=g_a2,
        lam=(lam_a1, np.asarray(ctx.lam_stash[1]).copy()),
        ksp=(ksp_a1, int(ctx.last_transpose_ksp)),
        callers=[r["caller"] for r in ctx.fill_log[n0:]],
        row=dict(be.adjoint_log[-1]),
    )


def _served_across_a_capacity_growth(
    template: str, theta: dict, cot: "np.ndarray", names: tuple[str, ...]
) -> dict:
    """Serve across a growth of the sideset capacity.

    A → (the sideset capacity grows) → B → A under `per_state` on an owned subset (the partition
    rows' injection, `_sweep_arm`: every other element, so `_sweep_lat_arg` builds the lateral owned
    mask). The growth is what a rebind to a larger sideset does to the context — `set_lateral` at a
    raised capacity, injected, because a fixture whose front outgrows a power of two inside one walk
    is a large case at np=16.

    Args:
        template: The template directory.
        theta: The fixture's theta.
        cot: The output's cotangent.
        names: The parameters differentiated.

    Returns:
        The sequence's record.
    """
    from jaxmali.solver.fo.head import FOBackend

    be = FOBackend(template, norm_f_scaled_tol=1.0e-7, linearization_retention="per_state")
    be.static = _pin_mali_modes(be.static)
    be.solve({})
    seed_a = be.last_seed
    ctx = be.ctx
    assert ctx is not None
    g = np.arange(0, int(np.asarray(ctx.local_grid.conn).shape[0]), 2, dtype=np.int64)
    ctx.owned_local, ctx.owned_elems = g, g
    ctx.sweep_fn = ctx.sweep_key = None
    g_a1 = be.adjoint(cot, wrt=names, fields=None, guess=seed_a)
    assert ctx.lam_stash is not None
    lam_a1, ksp_a1 = np.asarray(ctx.lam_stash[1]).copy(), int(ctx.last_transpose_ksp)
    cap0 = int(ctx.lat_capacity)
    ctx.lat_capacity = 4 * cap0
    ctx.set_lateral(ctx.local_grid)
    moved = {"thickness": theta["thickness"] * (1.0 + 1e-3)}
    be.solve(moved)
    be.adjoint(cot, wrt=names, fields=moved, guess=be.last_seed)
    n0 = len(ctx.fill_log)
    g_a2 = be.adjoint(cot, wrt=names, fields=None, guess=seed_a)
    return dict(
        be=be,
        cap=(cap0, int(ctx.lat_capacity)),
        g=(g_a1, g_a2),
        lam=(lam_a1, np.asarray(ctx.lam_stash[1]).copy()),
        ksp=(ksp_a1, int(ctx.last_transpose_ksp)),
        callers=[r["caller"] for r in ctx.fill_log[n0:]],
    )


def test_a_state_HELD_BEFORE_the_sideset_CAPACITY_GREW_is_SERVED_re_padded_and_BITWISE(
    fo: dict, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """**A held state served shorter than its mask**.

    On a worker, `assembly._owned_weights`' ``lw * lom`` at ``(256,)`` against ``(1024,)``. A held
    binding carries its sideset padded to the capacity at its build; the capacity only grows;
    `_sweep_lat_arg` pads the lateral owned mask to the capacity now — so a state inserted before a
    later state's sideset outgrew the capacity is served shorter than its mask. `repad_lateral`
    re-pads the held arrays at the serve. The row: A → the capacity grows ×4 → B → A, on an owned
    subset; the return is served (`held`) and λ, its Krylov count and every gradient are bitwise A's
    first visit — padding is exact on every real row. Negative control: the same sequence with
    `repad_lateral` a no-op raises the worker's error (`incompatible shapes`), its injection
    asserted landed.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
        monkeypatch: pytest's attribute and environment patcher.
    """
    from jaxmali.solver.fo.solve import FOSolveContext

    template, theta, cot, names = fo["template"], fo["theta"], fo["cot"], fo["names"]
    run = _served_across_a_capacity_growth(template, theta, cot, names)
    try:
        print(f"\n  capacity {run['cap'][0]} -> {run['cap'][1]}; return callers {run['callers']}")
        assert run["cap"][1] == 4 * run["cap"][0] > 0, run["cap"]
        assert run["callers"] and run["callers"][0] == "held", run["callers"]
        assert np.array_equal(run["lam"][0], run["lam"][1]), "lambda after the serve moved"
        assert run["ksp"][0] == run["ksp"][1], run["ksp"]
        for n in names:
            assert np.array_equal(run["g"][0][n], run["g"][1][n]), n
    finally:
        run["be"].close()
    monkeypatch.setattr(FOSolveContext, "repad_lateral", lambda self: None)
    assert FOSolveContext.repad_lateral.__name__ == "<lambda>", "the NC did not land"
    with pytest.raises(TypeError, match="incompatible shapes"):
        nc = _served_across_a_capacity_growth(template, theta, cot, names)
        nc["be"].close()


def test_a_PER_STATE_linearization_is_SERVED_bitwise_and_rebuilds_only_the_geometry_and_S(
    fo: dict, monkeypatch: "pytest.MonkeyPatch", request: "pytest.FixtureRequest"
) -> None:
    """`fo_linearization_retention`'s `gated_by` row.

    A → B → A on a fresh backend under `per_state`: the return to A is served from the per-state
    store — the fill log's one row says `held` (0 fills, 0 restores), the op-log row says served
    with a construct, install, J and PC setup of 0 and a geometry and S-only recompute > 0 — and λ,
    its Krylov count and every gradient are bitwise the first visit's; the derivative operator is
    the held state's own Mat (not the context's). Negative controls, each the same sequence:
    `single` fills on the return (the fill log says `solve` or `adopt`, never `held`); a 1 MB bound
    evicts A when B is inserted, so the return fills and the store reports the eviction; and under
    `per_state` the same state at another ROOT misses (a perturbed start re-converges to a root an
    ulp away: the digest differs, the entry is not served).

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
        monkeypatch: pytest's attribute and environment patcher.
        request: The requesting test's context.
    """
    template, theta, cot, names = fo["template"], fo["theta"], fo["cot"], fo["names"]
    ps = _per_state_sequence(template, theta, cot, names, retention="per_state")
    be, ctx, key_a = ps["be"], ps["be"].ctx, ps["key_a"]
    try:
        row = ps["row"]
        print(
            f"\n  per_state: return callers {ps['callers']}, ksp {ps['ksp']}, served "
            f"{row.get('lin_served')} construct {row['lin_construct']:.4f} jacobian "
            f"{row['lin_jacobian']:.4f} pc_setup {row['pc_setup']:.4f} geometry "
            f"{row['lin_geometry']:.4f} s_only {row['lin_s_only']:.4f} serve "
            f"{row['lin_serve']:.4f}; store {ctx.lin_store_reading()}"
        )
        assert ps["callers"] == ["held"], ps["callers"]
        assert row["lin_served"] and not row["memo_hit"], row
        assert row["lin_construct"] == 0.0 and row["lin_jacobian"] == 0.0, row
        assert row["lin_install"] == 0.0, row
        assert row["pc_setup"] < 0.01, row["pc_setup"]  # the held KSP was set up on visit 1
        assert row["lin_geometry"] > 0.0 and row["lin_s_only"] > 0.0, row
        assert np.array_equal(ps["lam"][0], ps["lam"][1]), "lambda after a serve moved"
        assert ps["ksp"][0] == ps["ksp"][1], ps["ksp"]
        for n in names:
            assert np.array_equal(ps["g_a1"][n], ps["g_a2"][n]), n
        dmat, dksp = ctx.derivative_operator()
        held = ctx.lin_held[ctx.lin_served]
        assert dmat is held.mat and dksp is held.ksp and dmat is not ctx.mat
        assert ctx.lin_served[0] == key_a
        reading = ctx.lin_store_reading()
        assert reading["lin_store_entries"] == 2 and reading["lin_store_hits"] == 1, reading
        assert reading["lin_store_evictions"] == 0 and reading["lin_store_inserts"] == 2, reading
        assert reading["lin_store_bytes"] > 0
        # The entry's set-up bytes — the PC's level matrices, the smoother's blocks, the coarse
        # solver's and the Krylov vectors, none of which exist at insert — are measured on the held
        # entry's first derivative solve (this rank's resident set across it) and the eviction count
        # is sized on insert bytes plus them; a production-sized inversion read 22.4 MB per entry
        # per rank that the insert-time accounting could not see. The served entry has been set up
        # here (its own KSP solved λ), so the instrument has fired: a zero would be the measurement
        # failing, not a free entry
        from jaxmali.solver.fo.solve import linearization_store_mb

        assert held.setup, held.setup
        # The set-up bytes are a resident-set delta (`_note_held_setup_bytes`: this rank's RSS
        # across the entry's first derivative solve, floored at 0), and a delta is a fresh-process
        # measurement: in a shared xdist worker the pages the set-up takes can be ones an earlier
        # row freed, and the delta reads 0 — a parallel pass read exactly that, three times. This
        # row runs only in `petsc`'s `-n 8` pass, so a `> 0` clause judged only when
        # `request.config.workerinput` is None could not fail where it runs. The clause is judged in
        # every configuration on a measurement taken where it is defined: a fresh process the row
        # spawns (`_SETUP_BYTES_CHILD`, the same A → B → A), whose reading is asserted by
        # `_judge_setup_bytes`; the in-process reading is reported beside it.
        where = "an xdist worker" if getattr(request.config, "workerinput", None) else "own process"
        print(
            f"  in-process setup_bytes {held.setup_bytes} ({where}: reported, not judged — an RSS "
            "delta in a shared worker can read 0)"
        )
        fresh = _setup_bytes_in_a_fresh_process(template)
        print(f"  fresh process: {fresh}")
        _judge_setup_bytes(fresh)
        # The positive control that the clause can fail: the same judge on the fresh reading
        # with its set-up bytes zeroed is red (the instrument's failure mode is a 0)
        with pytest.raises(AssertionError):
            _judge_setup_bytes({**fresh, "setup_bytes": 0, "lin_setup_bytes": 0})
        # the in-process accounting is consistent whatever the readings: the fold is the minimum
        # over the entries' positive readings (`_note_held_setup_bytes`; equal to the served entry's
        # own only when that entry read the minimum: a second entry
        # read 6.1 MB under the served entry's 10.3 MB here)
        positive = [int(e.setup_bytes) for e in ctx.lin_held.values() if e.setup_bytes > 0]
        assert reading["lin_setup_bytes"] == (min(positive) if positive else 0), (reading, positive)
        assert reading["lin_setup_bytes"] <= held.setup_bytes or held.setup_bytes == 0, reading
        insert_bytes = max(e.nbytes for e in ctx.lin_held.values())
        assert reading["lin_entry_bytes"] == insert_bytes + reading["lin_setup_bytes"], reading
        assert reading["lin_store_max_states"] == max(
            1, int(linearization_store_mb() * 1e6 // reading["lin_entry_bytes"])
        ), reading
        # NC 3 — the same state from another START: the head's store is keyed on (state,
        # guess), so a perturbed start at A (the slot moved to B first — a memo hit ignores
        # the guess, today's semantics) is a miss: the miss path adopts or solves from it, the
        # root it reaches is its own entry, and nothing is served
        be.solve({"thickness": theta["thickness"] * (1.0 + 1e-3)})
        n0 = len(ctx.fill_log)
        g_other = be.adjoint(
            cot, wrt=names, fields=None, guess=(np.asarray(fo["seed"][0]) * (1.0 + 1e-6),)
        )
        callers = [r["caller"] for r in ctx.fill_log[n0:]]
        assert callers and "held" not in callers, callers
        assert be.lin_key == key_a
        assert ctx.lin_served is not None and ctx.lin_served[0] == key_a
        assert len({k[1] for k in be.lin_store if k[0] == key_a}) == 2, list(be.lin_store)
        del g_other
    finally:
        be.close()
    # NC 1 — `single`: the return fills
    sg = _per_state_sequence(template, theta, cot, names, retention="single")
    try:
        print(f"  single: return callers {sg['callers']}")
        assert sg["callers"] and "held" not in sg["callers"], sg["callers"]
        assert not sg["row"].get("lin_served"), sg["row"]
        assert sg["be"].ctx.lin_held == {} and sg["be"].lin_store == {}
        for n in names:  # the fill and the serve agree, as the next row also asserts
            assert np.array_equal(sg["g_a1"][n], ps["g_a1"][n]), n
    finally:
        sg["be"].close()
    # NC 2 — a bound of 1 MB holds one state: B's insert evicts A, and the return fills (the
    # bound is read at the first insert, so it is set for the whole sequence)
    monkeypatch.setenv("JAXMALI_FO_LIN_STORE_MB", "1")
    ev = _per_state_sequence(template, theta, cot, names, retention="per_state")
    try:
        reading = ev["be"].ctx.lin_store_reading()
        print(f"  1 MB bound: return callers {ev['callers']}, store {reading}")
        assert reading["lin_store_max_states"] == 1, reading
        assert reading["lin_store_evictions"] >= 1 and reading["lin_store_entries"] == 1, reading
        assert ev["callers"] and "held" not in ev["callers"], ev["callers"]
        assert len(ev["be"].lin_store) == 1
    finally:
        ev["be"].close()
    monkeypatch.delenv("JAXMALI_FO_LIN_STORE_MB")

    # ---- The held-set lanes: one per non-default value of `fo_linearization_held`, the same A → B
    # → A. Under every set the return is served (the fill log's first row of the return is `held`),
    # and λ, its KSP count and every gradient are bitwise the `all` lane's: a component not held is
    # rebuilt on the serve exactly as a miss builds it, and a miss is bitwise a serve (NC 1). The
    # serve's op-log row shows exactly the rebuilt components — the head's install where `fields` is
    # not held, the head's construct where `construct` is not, the PC's set-up at the first solve
    # where `pc` is not, and a fill of the context's own `mat` right after the `held` row where
    # `jacobian` is not — and the entry's bytes by component read 0 for every component the set does
    # not hold. A value the table does not name is REFUSED at construction (the backend's and the
    # context's own check).
    from jaxmali.core.config import FO_SPELLINGS
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import parse_linearization_held

    with pytest.raises(ValueError, match="linearization_held=.*not one of"):
        FOBackend(template, linearization_retention="per_state", linearization_held="fields")
    with pytest.raises(ValueError, match="linearization_scope=.*not one of"):
        FOBackend(template, linearization_retention="per_state", linearization_scope="trial")
    for held_v in FO_SPELLINGS["fo_linearization_held"]["values"][1:]:
        hs = parse_linearization_held(held_v)
        lane = _per_state_sequence(template, theta, cot, names, retention="per_state", held=held_v)
        try:
            lctx, lrow = lane["be"].ctx, lane["row"]
            lread = lctx.lin_store_reading()
            comp = {k[16:]: v for k, v in lread.items() if k.startswith("lin_store_bytes_")}
            print(
                f"  held={held_v}: return callers {lane['callers']}, construct "
                f"{lrow['lin_construct']:.4f} install {lrow['lin_install']:.4f} jacobian "
                f"{lrow['lin_jacobian']:.4f} pc_setup {lrow['pc_setup']:.4f} geometry "
                f"{lrow['lin_geometry']:.4f} s_only {lrow['lin_s_only']:.4f} serve "
                f"{lrow['lin_serve']:.4f}; bytes by component {comp}; entries "
                f"{lread['lin_store_entries']} inserts {lread['lin_store_inserts']}"
            )
            assert lread["lin_store_held"] == held_v and lread["lin_store_scope"] == "all"
            assert lane["callers"] and lane["callers"][0] == "held", (held_v, lane["callers"])
            assert lrow["lin_served"] and not lrow["memo_hit"], (held_v, lrow)
            # bitwise the `all` lane, both visits
            assert np.array_equal(lane["lam"][0], lane["lam"][1]), held_v
            assert np.array_equal(lane["lam"][1], ps["lam"][1]), held_v
            assert lane["ksp"] == ps["ksp"], (held_v, lane["ksp"], ps["ksp"])
            for n in names:
                assert np.array_equal(lane["g_a1"][n], ps["g_a1"][n]), (held_v, n)
                assert np.array_equal(lane["g_a2"][n], ps["g_a2"][n]), (held_v, n)
            # exactly the rebuilt components
            assert (lrow["lin_install"] > 0.0) == ("fields" not in hs), (held_v, lrow)
            if "construct" not in hs:
                assert lrow["lin_construct"] > 0.0, (held_v, lrow)
            elif "binding" in hs:
                assert lrow["lin_construct"] == 0.0, (held_v, lrow)
            assert lrow["lin_geometry"] > 0.0 and lrow["lin_s_only"] > 0.0, (held_v, lrow)
            if "jacobian" in hs:
                assert lane["callers"] == ["held"], (held_v, lane["callers"])
                assert lrow["lin_jacobian"] == 0.0, (held_v, lrow)
                dmat, _ = lctx.derivative_operator()
                assert dmat is lctx.lin_held[lctx.lin_served].mat and dmat is not lctx.mat
            else:
                assert len(lane["callers"]) == 2 and lane["callers"][1] != "held", (
                    held_v,
                    lane["callers"],
                )
                dmat, dksp = lctx.derivative_operator()
                assert dmat is lctx.mat and dksp is lctx.ksp_adj
            if "pc" in hs:
                assert lrow["pc_setup"] < 0.01, (held_v, lrow["pc_setup"])
            else:
                assert lrow["pc_setup"] > 0.0, (held_v, lrow["pc_setup"])
            # the entry's bytes by component: what the set does not hold reads 0 — on the
            # LIVE (served) entry for the fields, the binding and J, which are never rebuilt
            # into the entry; for the coarse copy and the PC, which a serve rebuilds on
            # demand for the held J's derivative solves, once the entry is left (what is not
            # held is released then — `leave_lin_entry`), so while served they read > 0
            # exactly when J is held and the PC was set up
            for c in ("fields", "binding", "jacobian"):
                assert (comp[c] > 0) == (c in hs), (held_v, c, comp)
            assert (comp["coarse"] > 0) == ("jacobian" in hs), (held_v, comp)
            assert (comp["pc"] > 0) == ("jacobian" in hs), (held_v, comp)
            lctx.leave_lin_entry()
            left = {
                k[16:]: v
                for k, v in lctx.lin_store_reading().items()
                if k.startswith("lin_store_bytes_")
            }
            for c in ("fields", "binding", "jacobian", "coarse", "pc"):
                assert (left[c] > 0) == (c in hs), (held_v, c, left)
            if "pc" in hs:
                # The Krylov workspace: an entry that holds `krylov` keeps its KSP between serves;
                # one that does not keeps the PC with its set-up and no KSP once left — the serve
                # above made one on the held PC (`pc_setup` < 0.01: PETSc's matstate test, no second
                # set-up) and λ, its Krylov count and every gradient were bitwise the `all` lane's
                for e in lctx.lin_held.values():
                    assert e.pc is not None and e.setup, held_v
                    assert (e.ksp is not None) == ("krylov" in hs), (held_v, e.ksp)
            assert len(lane["be"].lin_store) == 2
            if "construct" not in hs:
                assert all(r[0].get("_reduced") for r in lane["be"].lin_store.values())
        finally:
            lane["be"].close()

    # ---- The cover-rows lanes (`fo_linearization_held = lean`). On a served worker an entry keeps,
    # of each node-length installed array its kernels gather (the nodal fields, the coordinates),
    # the rows at the rank's cover, and a serve rebuilds the whole array — NaN outside the cover.
    # The constraint weight is not gathered — it blends every node's row (`apply_dirichlet`) — and
    # stays whole: a NaN weight outside the cover would reach another rank's rows (measured on the
    # np=2 lane). At np=1 no rank is a served worker (the held-set lane above ran `lean` as its set,
    # `no_krylov`'s), so the mechanism is exercised here by telling the context it holds cover rows:
    #   (1) The cover is every node at np=1 — the entry holds `CoverRows`, the return is
    #       served, the rebuilt arrays carry no NaN, and λ, its Krylov count and every
    #       gradient are bitwise the `all` lane's: holding rows and rebuilding is exact;
    #   (2) Negative control — the same entry with a quarter of its cover's rows removed and
    #       served again: the rebuilt arrays carry NaN at the removed nodes (the injection,
    #       asserted) and the gradient is NaN or the call raises — a cover that omits a row
    #       the kernels read is loud, which is what makes the np=2 served row's `lean` lane
    #       (the worker's real cover, every output bitwise the replicated arm's) a proof
    #       that the cover is sufficient rather than a comparison that could not fail.
    from jaxmali.solver.fo.solve import CoverRows

    def _cover_everywhere(be_: "FOBackend") -> None:
        setattr(be_.ctx, "holds_cover_rows", lambda: True)

    cv = _per_state_sequence(
        template, theta, cot, names, retention="per_state", held="lean", prepare=_cover_everywhere
    )
    try:
        cctx = cv["be"].ctx
        cread = cctx.lin_store_reading()
        n_nodes = cctx.n_dofs // 2
        print(
            f"  cover rows (np=1, forced): return callers {cv['callers']}, cover "
            f"{cctx.cover_node_rows().size} of {n_nodes} nodes, cover inserts "
            f"{cread['lin_store_cover_inserts']} of {cread['lin_store_inserts']}, fields bytes "
            f"{cread['lin_store_bytes_fields']}"
        )
        assert cread["lin_store_held"] == "lean", cread
        assert cv["callers"] == ["held"], cv["callers"]
        assert cctx.cover_node_rows().size == n_nodes, "at np=1 the cover is every node"
        assert cread["lin_store_cover_inserts"] == cread["lin_store_inserts"] == 2, cread
        held_a = cctx.lin_held[cctx.lin_served]
        covered = [n for n, v in held_a.fields.items() if isinstance(v, CoverRows)]
        assert held_a.cover and covered, (held_a.cover, list(held_a.fields))
        assert isinstance(held_a.coords, CoverRows)
        assert not isinstance(held_a.nc, CoverRows), "the constraint weight is held WHOLE"
        assert not any(np.isnan(np.asarray(cctx.fields[n])).any() for n in covered)
        assert np.array_equal(cv["lam"][1], ps["lam"][1]) and cv["ksp"] == ps["ksp"]
        for n in names:
            assert np.array_equal(cv["g_a1"][n], ps["g_a1"][n]), n
            assert np.array_equal(cv["g_a2"][n], ps["g_a2"][n]), n
        # (2) the negative control: A's entry and the cover lose their last quarter of rows
        full_cover = cctx.cover_node_rows()
        short = full_cover[: 3 * full_cover.size // 4]

        def _cut(v: "CoverRows") -> "CoverRows":
            return CoverRows(v.rows[: short.size], v.shape, v.dtype)

        held_a.fields = {
            n: (_cut(v) if isinstance(v, CoverRows) else v) for n, v in held_a.fields.items()
        }
        held_a.coords = _cut(held_a.coords)
        cctx.cover_nodes = short
        cctx.lin_served = None  # the next call at A serves the (cut) entry again
        loud, g_nc = None, None
        try:
            g_nc = cv["be"].adjoint(cot, wrt=names, fields=None, guess=fo["seed"])
        except Exception as exc:  # the claim is that it is loud, however
            loud = type(exc).__name__
        landed = [n for n in covered if np.isnan(np.asarray(cctx.fields[n])).any()]
        assert landed, "the negative control did not land: no rebuilt array carries a NaN"
        nan_out = g_nc is not None and any(np.isnan(np.asarray(g_nc[n])).any() for n in names)
        print(
            f"  cover NC: NaN landed in {landed}; the call {loud or 'returned'}, NaN out {nan_out}"
        )
        assert loud is not None or nan_out, "a cover missing rows the kernels read went unnoticed"
    finally:
        cv["be"].close()

    # ---- The scope lanes (`fo_linearization_scope`): A → B → C → A, twice — and the identity is
    # the control's.
    #
    # (1) One walk: A, B and C are three states of one control (the thickness moved, as a forward
    # walk moves it). Under every scope the return to A is served and nothing is dropped — a walk's
    # states are one control's entries. This lane fires on A θ-keyed scope: the θ key digests the
    # thickness, so `control` would keep the two most recent states (C's arrival drops A, the return
    # misses: 2 evictions, a fill), and on a T-state transient that is a re-fill of T − 2 states at
    # every sweep.
    #
    # (2) Three controls: A, B and C differ in the friction. `all` keeps every control's entries and
    # serves the return; `control` keeps the two most recently used controls — C's arrival drops A's
    # on every rank at one `lin_drop` (counted as evictions), the return to A promotes A and drops
    # B's, and the return misses (a fill, its own insert), the store holding C's and A's; `current`
    # keeps one — each arrival drops the control before it (3 evictions), the return misses and the
    # store holds A's alone.
    for scope_v in FO_SPELLINGS["fo_linearization_scope"]["values"]:
        walk = _scope_sequence(template, theta, cot, names, scope=scope_v, move="thickness")
        try:
            r = walk["reading"]
            print(
                f"  scope={scope_v}, one walk: return callers {walk['callers']}, head keys "
                f"{walk['head_keys']}, scope keys {len(walk['scope_keys'])}, store {r}"
            )
            assert r["lin_store_scope"] == scope_v
            assert walk["callers"] == ["held"], (scope_v, walk["callers"])
            assert r["lin_store_entries"] == 3 and r["lin_store_evictions"] == 0, (scope_v, r)
            assert walk["head_keys"] == 3 and len(walk["scope_keys"]) <= 1, (scope_v, walk)
            for n in names:
                assert np.array_equal(walk["g_a2"][n], ps["g_a2"][n]), (scope_v, n)
        finally:
            walk["be"].close()
        sc = _scope_sequence(template, theta, cot, names, scope=scope_v, move="muFriction")
        try:
            r = sc["reading"]
            print(
                f"  scope={scope_v}, three controls: return callers {sc['callers']}, head keys "
                f"{sc['head_keys']}, scope keys {len(sc['scope_keys'])}, store {r}"
            )
            assert r["lin_store_scope"] == scope_v
            assert ("held" in sc["callers"]) is (scope_v == "all"), (scope_v, sc["callers"])
            for n in names:
                assert np.array_equal(sc["g_a2"][n], ps["g_a2"][n]), (scope_v, n)
            kept = {"all": 3, "control": 2, "current": 1}[scope_v]
            dropped = {"all": 0, "control": 2, "current": 3}[scope_v]
            assert r["lin_store_entries"] == kept and r["lin_store_evictions"] == dropped, (
                scope_v,
                r,
            )
            assert sc["head_keys"] == kept, (scope_v, sc["head_keys"])
            if scope_v != "all":
                assert len(sc["scope_keys"]) == kept, (scope_v, sc["scope_keys"])
                assert sc["scope_keys"][-1] == sc["ctrl_a"], "the return did not promote A"
                assert sc["ctrl_b"] not in sc["scope_keys"], "B's control stayed in scope"
        finally:
            sc["be"].close()


def _scope_sequence(
    template: str, theta: dict, cot: "np.ndarray", names: tuple[str, ...], *, scope: str, move: str
) -> dict:
    """A → B → C → A on a fresh backend under `per_state` and ``scope``.

    The adjoint at the fixture's theta, then at two points with ``move`` scaled — `thickness` (two
    more states of the same control, a walk) or `muFriction` (two more controls) — then at the
    fixture's theta again. Returns the return's fill-log callers, its gradient, the store's reading,
    the head's key count, the scope list and A's / B's control keys.

    Args:
        template: The template directory.
        theta: The fixture's theta.
        cot: The output's cotangent.
        names: The parameters differentiated.
        scope: The store's scope.
        move: The field the two moved points scale.

    Returns:
        The sequence's record.
    """
    from jaxmali.solver.fo.head import FOBackend

    be = FOBackend(
        template,
        norm_f_scaled_tol=1.0e-7,
        linearization_retention="per_state",
        linearization_scope=scope,
    )
    be.static = _pin_mali_modes(be.static)
    be.solve({})
    seed_a = be.last_seed
    be.adjoint(cot, wrt=names, fields=None, guess=seed_a)
    ctx = be.ctx
    assert ctx is not None
    key_a = be.lin_key
    ctrl_a = be.control_key(be.theta(None))
    keys, ctrls = [], []
    for f in (1.0e-3, 2.0e-3):
        moved = {move: theta[move] * (1.0 + f)}
        be.solve(moved)
        be.adjoint(cot, wrt=names, fields=moved, guess=be.last_seed)
        keys.append(be.lin_key)
        ctrls.append(be.control_key(be.theta(moved)))
    assert len({key_a, *keys}) == 3, "the moved points did not hash to three state keys"
    # Coverage, asserted: a walk's states share A's control; three controls do not
    assert len({ctrl_a, *ctrls}) == (1 if move == "thickness" else 3), (move, ctrl_a, ctrls)
    n0 = len(ctx.fill_log)
    g_a2 = be.adjoint(cot, wrt=names, fields=None, guess=seed_a)
    assert be.lin_key == key_a
    return dict(
        be=be,
        key_a=key_a,
        ctrl_a=ctrl_a,
        ctrl_b=ctrls[0],
        g_a2=g_a2,
        callers=[r["caller"] for r in ctx.fill_log[n0:]],
        reading=ctx.lin_store_reading(),
        head_keys=len({k[0] for k in be.lin_store}),
        scope_keys=list(be.lin_scope_keys),
    )


def test_the_backend_SERIALISES_concurrent_host_callbacks_and_the_lock_is_what_does_it(
    fo: dict, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """The backend serialises concurrent host callbacks, and its lock is what does it.

    XLA:CPU dispatches independent `pure_callback`s on its intra-op thread pool, and this backend
    holds a one-slot linearization memo and one PETSc context: on the production thermal composition
    the primal adjoint and the HVP's root adjoint were measured entering concurrently — both read
    `n_adjoints == 2`, both missed the memo, both rebuilt the linearization. Every public operator
    takes a re-entrant lock (`_serialised`).

    The row: two threads into `FOBackend.tangent` at the established state with an artificially slow
    inner (`linearization_at` sleeps 0.3 s), an in-flight counter asserted to reach at most 1 — and
    the negative control replaces the lock with a no-op context on the same backend and observes the
    counter reach 2. An instrument that cannot fail on its target is not evidence, and this one
    fires without the lock by construction.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
        monkeypatch: pytest's attribute and environment patcher.
    """
    import contextlib
    import threading
    import time as _time

    from jaxmali.solver.fo.head import FOBackend

    be, _lin = _establish_retained_point(fo)
    names, theta, seed = fo["names"], fo["theta"], fo["seed"]
    rng = np.random.default_rng(20260916)
    v = {
        n: rng.standard_normal(np.shape(theta[n])) * 1e-3 * (1.0 + np.abs(theta[n])) for n in names
    }
    orig = FOBackend.linearization_at
    inflight = {"now": 0, "max": 0}
    gate = threading.Lock()

    def slow(self: "FOBackend", *a: object, **k: object) -> object:
        with gate:
            inflight["now"] += 1
            inflight["max"] = max(inflight["max"], inflight["now"])
        _time.sleep(0.3)
        try:
            return orig(self, *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))
        finally:
            with gate:
                inflight["now"] -= 1

    monkeypatch.setattr(FOBackend, "linearization_at", slow)

    def run_two() -> int:
        errs = []

        def one() -> None:
            try:
                be.tangent(v, fields=None, guess=seed)
            except Exception as e:  # surfaced below
                errs.append(e)

        ts = [threading.Thread(target=one) for _ in range(2)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        assert not errs, errs
        return inflight["max"]

    inflight.update(now=0, max=0)
    with_lock = run_two()
    # The negative control: the same backend with the lock replaced by a no-op
    real_lock = be.host_lock
    monkeypatch.setattr(be, "host_lock", contextlib.nullcontext())
    assert not isinstance(be.host_lock, type(real_lock))  # the injection landed
    inflight.update(now=0, max=0)
    without_lock = run_two()
    monkeypatch.setattr(be, "host_lock", real_lock)
    _artifact(
        f"fo_host_lock_{_BUNDLE}.npz",
        inflight_with_lock=with_lock,
        inflight_without_lock=without_lock,
    )
    print(
        f"\n  in-flight host callbacks: {with_lock} with the lock, {without_lock} without it "
        "(two threads into FOBackend.tangent, the inner slowed to 0.3 s)"
    )
    assert with_lock == 1, f"the lock let {with_lock} callbacks into the backend at once"
    assert without_lock == 2, (
        "NC did not FIRE: without the lock the two threads did not overlap, so this row "
        "cannot tell a serialised backend from an unserialised one"
    )


def test_the_hvp_REUSES_the_tangent_it_was_just_handed_and_recomputes_on_a_new_direction(
    fo: dict,
) -> None:
    """The HVP reuses the tangent it was handed, and recomputes on a new direction.

    Newton-CG's operator is `tangent(v)` + `adjoint(D A v)` + `hvp(v)`, and `hvp`'s stage 1 is
    the same `du` `tangent` just solved. `hvp(reuse_tangent=True)` takes it from the head's stash —
    keyed on the linearization and the direction's bytes — and recomputes on any other direction.
    Three clauses: the reused HVP is bitwise the recomputed one (the stash is the recompute's bytes,
    so nothing is approximated); the reuse spent no tangent kernel and no tangent solve (the
    context's tangent count and the segment split say so); a different direction with the flag set
    recomputes.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    be, lin = _establish_retained_point(fo)
    ctx = be.ctx
    names, theta, cot, seed = fo["names"], fo["theta"], fo["cot"], fo["seed"]
    rng = np.random.default_rng(20260915)
    v = {
        n: rng.standard_normal(np.shape(theta[n])) * 1e-3 * (1.0 + np.abs(theta[n])) for n in names
    }
    v2 = {n: -0.5 * x for n, x in v.items()}

    def flat(out: dict) -> "np.ndarray":
        return np.concatenate([np.asarray(out[n]).ravel() for n in names])

    be.tangent(v, fields=None, guess=seed)
    n_t0, n_r0 = ctx.n_tangents, be.n_tangent_reuses
    h_reused = flat(be.hvp(cot, v, wrt=names, fields=None, guess=seed, reuse_tangent=True))
    seg_reused = dict(be.last_hvp_segments)
    n_t1, n_r1 = ctx.n_tangents, be.n_tangent_reuses
    h_fresh = flat(be.hvp(cot, v, wrt=names, fields=None, guess=seed))
    n_t2 = ctx.n_tangents
    h_other = flat(be.hvp(cot, v2, wrt=names, fields=None, guess=seed, reuse_tangent=True))
    seg_other = dict(be.last_hvp_segments)
    n_t3, n_r3 = ctx.n_tangents, be.n_tangent_reuses
    _artifact(
        f"fo_hvp_tangent_reuse_{_BUNDLE}.npz",
        hvp_reused=h_reused,
        hvp_fresh=h_fresh,
        tangent_counts=np.array([n_t0, n_t1, n_t2, n_t3]),
        reuses=np.array([n_r0, n_r1, n_r3]),
    )
    print(
        f"\n  tangent kernels: after tangent {n_t0}, after reused hvp {n_t1}, after fresh hvp "
        f"{n_t2}, after another direction {n_t3}; reuses {n_r0} -> {n_r1} -> {n_r3}; "
        f"stage1 {seg_reused['stage1']:.3f} s reused / {seg_other['stage1']:.3f} s other"
    )
    assert n_t1 == n_t0 and n_r1 == n_r0 + 1 and seg_reused["stage1"] == 0.0, (
        "hvp(reuse_tangent=True) after tangent(v) ran the tangent kernel again"
    )
    assert n_t2 == n_t1 + 1, "the fresh hvp did not recompute stage 1"
    assert np.array_equal(h_reused, h_fresh), (
        f"the reused HVP differs from the recomputed one by {np.abs(h_reused - h_fresh).max():.2e}"
    )
    assert n_t3 == n_t2 + 1 and n_r3 == n_r1 and seg_other["stage1"] > 0.0, (
        "a DIFFERENT direction was served the stashed tangent"
    )
    assert not np.array_equal(h_other, h_fresh)


def test_the_derivative_fill_reproduces_the_operator_and_the_residual(fo: dict) -> None:
    """The derivative fill reproduces the operator and the residual.

    The derivative fill — one element pass returning J, F and the retained linearization state S
    — reproduces the forward's own operator (`blocks_jit`) and its residual (`residual_jit`) at u*
    bitwise: J and F are the forward's construction (`jacfwd` of the full kernel with the geometry
    given, the primal kept) and S is computed beside them. (J built from the stress map with the
    viscosity linearised at S was measured 40 % dearer and a 7.6e-12 move from the bank; it is not
    what ships.) The row holds J to round-off and F to zero; coverage: the state is live (nonzero
    partials).

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    be = fo["backend"]
    ctx = be.ctx
    u_star = be.last_u_nodes
    args = (jnp.asarray(u_star), ctx.fields, ctx.dv, ctx.coords, ctx.ew, ctx.nc)
    lw = ctx.lw if ctx.lw is not None else ctx.lw_default
    jv, jb = (np.asarray(x) for x in ctx.blocks_jit(*args, ctx.geom))
    jv2, jb2, f2, state = ctx.fill_jit(*args, lw, ctx.lat_nodes, ctx.lat_valid, ctx.geom)
    jv2, jb2, f2 = (np.asarray(x) for x in (jv2, jb2, f2))
    f1 = ctx.residual(u_star)
    j_rel = float(np.abs(jv - jv2).max() / np.abs(jv).max())
    jb_rel = float(np.abs(jb - jb2).max() / np.abs(jb).max())
    f_bitwise = bool(np.array_equal(f1, f2))
    mu, l_a, l_e, l_k = (np.asarray(x) for x in state)
    _artifact(
        f"fo_derivative_fill_vs_forward_{_BUNDLE}.npz",
        j_vol_rel=np.array([j_rel]),
        j_bas_rel=np.array([jb_rel]),
        f_max_abs=np.array([float(np.abs(f1 - f2).max())]),
    )
    print(
        f"\n  derivative fill vs forward: j_vol max rel {j_rel:.2e} (bitwise "
        f"{bool(np.array_equal(jv, jv2))}), j_bas max rel {jb_rel:.2e}, F bitwise {f_bitwise}; "
        f"state {mu.shape}: |dmu/deps| max {np.abs(l_e).max():.2e}, "
        f"|dmu/dA| max {np.abs(l_a).max():.2e}"
    )
    assert mu.shape[0] == ctx.local_grid.conn.shape[0] and np.abs(l_e).max() > 0.0
    assert np.abs(l_k).max() > 0.0 and np.abs(l_a).max() > 0.0, "the retained partials are dead"
    assert f_bitwise, "the fill's residual is not the forward's residual"
    assert j_rel == 0.0 and jb_rel == 0.0, (
        f"the fill's operator is not the forward's: j_vol {j_rel:.2e}, j_bas {jb_rel:.2e} — "
        "it is `jacfwd` of the same kernel with the same geometry and must be bitwise"
    )


def test_the_retained_second_order_kernel_IS_the_recompute_modes_jvp_and_its_two_tables_are_live(
    fo: dict, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """The retained HVP spelling's kernel.

    `fo_residual_second_order_of_theta` returns both second-order residual terms along ``(du, dθ)``
    at fixed λ — ``d/dε[(dF/dθ)ᵀλ]``'s (du, dθ)-part and ``d/dε[Jᵀλ]`` — from one traversal of the
    retained tables: the geometry's tangent in closed form, ``dS`` from S and the retained law
    Hessian, `jax.jvp` of the sweep's own block body. The
    cross-implementation row: one second derivative by two routes — this kernel against `jax.jvp` of
    the recompute-mode cotangent kernel (the shipped spelling, itself gated against the taped
    jvp-of-vjp) — at 1e-10 max-relative, the recompute row's own band, on every declared parameter.
    And the decomposition stage 3 = (du, dθ)-part + the first-order sweep at ``λ := dλ`` (stage 31)
    against the recompute kernel's stage 3 along ``(du, dλ, dθ)``, at the same band.

    Two value-preserving negative controls, each asserted to have landed: (1) the retained Hessian
    zeroed in the table the kernel consumes — the law's second partials severed, so ``dS`` keeps
    only its first-order part — moves both outputs; (2) `geometry_tangent` replaced by zeros inside
    the kernel — the coordinates' forward chain severed (thickness and bed reach F through the
    coordinates) — moves the θ-output.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
        monkeypatch: pytest's attribute and environment patcher.
    """
    from jaxmali.solver.fo import assembly as _asm
    from jaxmali.solver.fo.assembly import (
        fo_qp_geometry,
        fo_residual_cotangent_of_theta,
        fo_residual_second_order_of_theta,
    )

    be, lin = _establish_retained_point(fo)
    ctx = be.ctx
    grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
    names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
    theta = fo["theta"]
    args = tuple(theta[n] for n in names)
    live = tuple(i for i, n in enumerate(names) if args[i] is not None)
    assert len(live) == 5, live
    lat_traced, lat_arg, _gkey = be.sweep_lateral(grid, ffields, live)
    static = be.static._replace(wach_vertices=None, wach_weights=None)
    kw = dict(lateral_traced=lat_traced)
    cot_rc = fo_residual_cotangent_of_theta(static, grid, fg, live, names, u_cotangent=True, **kw)
    cot_tab = fo_residual_cotangent_of_theta(static, grid, fg, live, names, **kw)
    geom = jax.block_until_ready(fo_qp_geometry(grid, jnp.asarray(grid.coords)))
    state = ctx.elem_state
    u_star, lam = ctx.lam_stash
    u_j, lam_j = jnp.asarray(u_star), jnp.asarray(lam)
    cm, sl = lin["cell_m"], lin["sel"]
    prim = tuple(jnp.asarray(args[i]) for i in live)
    rng = np.random.default_rng(20260916)
    tg = tuple(
        jnp.asarray(rng.standard_normal(np.shape(p)) * 1e-3 * (1.0 + jnp.abs(p))) for p in prim
    )
    du = jnp.asarray(rng.standard_normal(u_j.shape) * 1e-3 * (1.0 + jnp.abs(u_j)))
    dlam = jnp.asarray(rng.standard_normal(lam_j.shape) * float(jnp.abs(lam_j).max()) * 1e-3)

    def rel(a: "ArrayLike | tuple", b: "ArrayLike | tuple") -> float:
        a = a if isinstance(a, tuple) else (a,)
        b = b if isinstance(b, tuple) else (b,)
        return max(
            float(
                np.abs(np.asarray(x) - np.asarray(y)).max()
                / max(np.abs(np.asarray(y)).max(), 1e-300)
            )
            for x, y in zip(a, b)
        )

    def retained() -> tuple:
        so2 = fo_residual_second_order_of_theta(static, grid, fg, live, names, **kw)
        return jax.jit(lambda: so2(u_j, lam_j, du, cm, sl, lat_arg, geom, state, prim, tg))()

    th_dot, u_dot = retained()
    # ---- the reference: jvp of the recompute kernel along (du, dθ), dλ = 0 --------
    ref_th, ref_u = jax.jit(
        lambda: jax.jvp(
            lambda uu, *la: cot_rc(uu, lam_j, cm, sl, lat_arg, None, None, *la),
            (u_j, *prim),
            (du, *tg),
        )[1]
    )()
    d_theta = rel(tuple(th_dot), tuple(ref_th))
    d_u = rel(u_dot, ref_u)
    # ---- the decomposition: stage 3 = (du, dθ)-part + the sweep at λ := dλ ----------
    sweep_dlam = jax.jit(lambda: cot_tab(u_j, dlam, cm, sl, lat_arg, geom, state, *prim))()
    st3 = tuple(np.asarray(a) + np.asarray(b) for a, b in zip(th_dot, sweep_dlam))
    ref3 = jax.jit(
        lambda: jax.jvp(
            lambda uu, lv, *la: cot_rc(uu, lv, cm, sl, lat_arg, None, None, *la)[0],
            (u_j, lam_j, *prim),
            (du, dlam, *tg),
        )[1]
    )()
    d_stage3 = rel(st3, tuple(ref3))
    # ---- the direction's support: the inversion's own wrt (muFriction, stiffness) —
    # the kernel built with `moving=(2, 4)` closes over the geometry and temperature
    # chains, and must agree with the full kernel on a direction that is zero there
    tg_mk = tuple(t if i in (2, 4) else jnp.zeros_like(t) for i, t in zip(live, tg))
    so2_mk = fo_residual_second_order_of_theta(static, grid, fg, live, names, moving=(2, 4), **kw)
    th_mk, u_mk = jax.jit(
        lambda: so2_mk(u_j, lam_j, du, cm, sl, lat_arg, geom, state, prim, tg_mk)
    )()
    ref_mk = jax.jit(
        lambda: jax.jvp(
            lambda uu, *la: cot_rc(uu, lam_j, cm, sl, lat_arg, None, None, *la),
            (u_j, *prim),
            (du, *tg_mk),
        )[1]
    )()
    d_moving = max(rel(tuple(th_mk), tuple(ref_mk[0])), rel(u_mk, ref_mk[1]))
    # ---- NC1: the law's second partials severed inside the kernel — `state_tangent`
    # replaced by its first-order part (mu_d only; dS's other three rows zero), so
    # the direction reaches the stress map through dμ but never through dS
    real_st = _asm.state_tangent

    def first_order_only(
        mu: "jax.Array",
        l_a: "jax.Array",
        l_e: "jax.Array",
        l_k: "jax.Array",
        p: "jax.Array",
        a_d: "jax.Array | None",
        eps_d: "jax.Array",
        kq_d: "jax.Array",
    ) -> tuple:
        mu_d, la_d, le_d, lk_d = real_st(mu, l_a, l_e, l_k, p, a_d, eps_d, kq_d)
        return mu_d, jnp.zeros_like(la_d), jnp.zeros_like(le_d), jnp.zeros_like(lk_d)

    monkeypatch.setattr(_asm, "state_tangent", first_order_only)
    assert _asm.state_tangent is not real_st, "the NC1 injection did not land"
    nc1_th, nc1_u = retained()
    monkeypatch.setattr(_asm, "state_tangent", real_st)
    scale_th = max(float(np.abs(np.asarray(x)).max()) for x in ref_th)
    nc1 = max(rel(tuple(nc1_th), tuple(ref_th)), rel(nc1_u, ref_u))
    # ---- NC2: the geometry tangent severed inside the kernel -------------------------
    real = _asm.geometry_tangent
    monkeypatch.setattr(
        _asm, "geometry_tangent", lambda g, qm, xd: (jnp.zeros_like(g), jnp.zeros_like(qm))
    )
    assert _asm.geometry_tangent is not real, "the NC injection did not land"
    nc2_th, _nc2_u = retained()
    monkeypatch.setattr(_asm, "geometry_tangent", real)
    nc2 = rel(tuple(nc2_th), tuple(ref_th))
    _artifact(
        f"fo_hvp_retained_second_order_vs_recompute_{_BUNDLE}.npz",
        theta_dot=np.array([d_theta]),
        u_dot=np.array([d_u]),
        stage3=np.array([d_stage3]),
        moving_wrt=np.array([d_moving]),
        nc_second_partials_severed=np.array([nc1]),
        nc_geometry_tangent_severed=np.array([nc2]),
        theta_dot_scale=np.array([scale_th]),
    )
    print(
        f"\n  retained second-order kernel vs jvp of the recompute kernel: θ̄_dot {d_theta:.2e}, "
        f"ū_dot {d_u:.2e}; stage 3 decomposed vs the recompute kernel's {d_stage3:.2e}; "
        f"the wrt-support "
        f"kernel {d_moving:.2e}; NC second partials severed {nc1:.2e}, NC geometry tangent "
        f"severed {nc2:.2e}"
    )
    assert d_moving <= 1e-10, (
        f"the kernel built on the inversion's own support (moving = muFriction, stiffness) "
        f"disagrees with the full kernel on a direction that is zero elsewhere: {d_moving:.3e}"
    )
    assert d_theta <= 1e-10 and d_u <= 1e-10, (
        f"the retained second-order kernel disagrees with the recompute mode's jvp: θ̄_dot "
        f"{d_theta:.3e}, ū_dot {d_u:.3e} — one second derivative by two routes agrees to "
        "round-off; a move beyond 1e-10 is a DEFECT in the tables' tangents (the closed-form "
        "geometry tangent, dS from S and the Hessian), the block jvp or the pullback's own jvp"
    )
    assert d_stage3 <= 1e-10, (
        f"stage 3 decomposed disagrees with the recompute kernel's stage 3: {d_stage3:.3e}"
    )
    # The NC THRESHOLDS are set against the BAND (the tangent rows' convention): four
    # decades above 1e-10 and well below either move, which is O(1e-3) or more of the
    # output's scale
    assert nc1 > 1e-6, f"NC1 (the law's second partials severed) did not fire: {nc1:.3e}"
    assert nc2 > 1e-6, f"NC2 (the geometry tangent severed) did not fire: {nc2:.3e}"


def test_a_REPLACED_derivative_spelling_is_selectable_and_agrees_at_the_backends_ENTRY(
    fo: dict, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """The seam.

    The retained spellings replace the tangent's closure `jax.jvp` and the HVP's taped jvp-of-vjp.
    The replaced spellings are the reference arms of the two rows above (correctness arms, never
    timed) and are selectable at run time (`JAXMALI_FO_TANGENT_SPELLING`, `JAXMALI_FO_HVP_SPELLING`;
    `solve.derivative_spellings`), so the spellings can be compared on one tree in one boot.

    A direct call proves a function at its own jit boundary, not inside the model. The two rows
    above hold the kernels to each other; this row proves the selector reaches the backend's entry
    (`FOBackend.tangent` / `.hvp`, with the linear solves between the kernels) and that every
    spelling agrees there. Three clauses per order:

    1. the selector is honoured — the context reports the pair it built with, and each change of
       spelling was a rebuild (the memo key moved);
    2. the spellings are not bitwise at the entry (coverage: a selector the context silently ignored
       would make clause 3 vacuous);
    3. the entry-level outputs agree inside a band set by what separates them by construction: the
       kernels agree at 1e-12 / 1e-10 (the rows above), so the residue is the Krylov solves'
       stopping rule (`adjoint_rtol` 1e-9 on the true residual) applied to right-hand sides
       differing at round-off. Pre-registered at 1e-8 (the duality row's class, 4.1e-10, with
       headroom); measured on the first run at **2.46e-12** (tangent, closure) and **3.44e-13**
       (HVP, taped) — the solves are deterministic from a zero start, so what remains is the
       kernels' own round-off. The band is 1e-10: two decades under the pre-registration and forty
       times the measurement.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
        monkeypatch: pytest's attribute and environment patcher.
    """
    from jaxmali.solver.fo import solve as _solve

    be = fo["backend"]
    names, theta, seed, cot = fo["names"], fo["theta"], fo["seed"], fo["cot"]
    rng = np.random.default_rng(20260914)
    v = {
        n: rng.standard_normal(np.shape(theta[n])) * 1e-3 * (1.0 + np.abs(theta[n])) for n in names
    }

    def rel(a: "np.ndarray", b: "np.ndarray") -> float:
        return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))

    keys: list = []

    def tangent(spelling: str) -> "np.ndarray":
        monkeypatch.setenv(_solve.TANGENT_SPELLING_ENV, spelling)
        out = np.asarray(be.tangent(v, fields=None, guess=seed))
        assert be.ctx.sweep_spellings[0] == spelling, be.ctx.sweep_spellings
        keys.append(be.ctx.sweep_key)
        return out

    def hvp(spelling: str) -> "np.ndarray":
        monkeypatch.setenv(_solve.HVP_SPELLING_ENV, spelling)
        out = be.hvp(cot, v, wrt=names, fields=None, guess=seed)
        assert be.ctx.sweep_spellings[1] == spelling, be.ctx.sweep_spellings
        keys.append(be.ctx.sweep_key)
        return np.concatenate([np.asarray(out[n]).ravel() for n in names])

    t = {s: tangent(s) for s in _solve.TANGENT_SPELLINGS}
    h = {s: hvp(s) for s in _solve.HVP_SPELLINGS}
    # back to the defaults, so the module-scoped backend leaves this row as it found it
    monkeypatch.delenv(_solve.TANGENT_SPELLING_ENV)
    monkeypatch.delenv(_solve.HVP_SPELLING_ENV)
    t_default = tangent(_solve.TANGENT_SPELLINGS[0])
    # the memo-key sequence the calls must produce: tangent retained (A), tangent
    # closure (B — a rebuild), hvp at the default HVP spelling (B — the tangent
    # selector is still set and nothing moved: a hit), every further HVP spelling a
    # rebuild, and the default tangent at the end A again
    assert keys[0] != keys[1], (
        "a spelling change was not a rebuild — a selector the context ignored"
    )
    assert keys[1] == keys[2], "an unchanged spelling pair rebuilt the kernels — the memo misses"
    assert all(keys[i] != keys[i + 1] for i in range(2, len(keys) - 1)), keys
    assert keys[-1] == keys[0] and keys[-1] != keys[-2], keys
    assert np.array_equal(t_default, t[_solve.TANGENT_SPELLINGS[0]]), (
        "the default spelling does not reproduce itself bitwise after the others ran"
    )
    t0, h0 = _solve.TANGENT_SPELLINGS[0], _solve.HVP_SPELLINGS[0]
    t_rel = {s: rel(t[s], t[t0]) for s in _solve.TANGENT_SPELLINGS if s != t0}
    h_rel = {s: rel(h[s], h[h0]) for s in _solve.HVP_SPELLINGS if s != h0}
    _artifact(
        f"fo_derivative_spellings_at_entry_{_BUNDLE}.npz",
        **{f"tangent_{s}": t[s] for s in t},
        **{f"hvp_{s}": h[s] for s in h},
        **{f"tangent_rel_{s}": np.array([r]) for s, r in t_rel.items()},
        **{f"hvp_rel_{s}": np.array([r]) for s, r in h_rel.items()},
    )
    print(
        "\n  entry-level agreement against the default spelling — tangent: "
        + "  ".join(f"{s} {r:.2e}" for s, r in t_rel.items())
        + "; HVP: "
        + "  ".join(f"{s} {r:.2e}" for s, r in h_rel.items())
    )
    for s in t_rel:
        assert not np.array_equal(t[s], t[t0]), f"tangent spelling {s!r} is BITWISE the default"
    for s in h_rel:
        assert not np.array_equal(h[s], h[h0]), f"HVP spelling {s!r} is BITWISE the default"
    bad = {k: r for k, r in {**t_rel, **h_rel}.items() if r > 1e-10}
    assert not bad, (
        f"a replaced spelling disagrees with the shipped one at the backend's entry: {bad} "
        "— the kernels agree at round-off (the two rows above), so this is the selector "
        "reaching a different kernel than the one those rows gate, or a solve that moved"
    )


@pytest.mark.parametrize("kind", ["tangent", "hvp2", "hvp3", "hvp23", "hvp31"])
def test_the_tangent_and_hvp_kernels_partition_and_the_reduction_is_ADD(
    fo: dict, kind: str, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """The other three derivative kernels over the owned-element closure.

    The tangent's jvp ``(dF/dtheta) dtheta``, the HVP's ``d/deps[J^T lam]`` and
    ``d/deps[(dF/dtheta)^T lam]`` — evaluated on disjoint element groups and summed reproduce the
    whole-domain kernel inside a band set by an in-row control, with the two negative controls the
    sweep row fires.

    The claim is the sweep row's, one mode over. Every one of these is a directional derivative of a
    quantity that is a sum over elements (F itself; ``J^T lam``; ``(dF/dtheta)^T lam``), and
    differentiation is linear, so a partition of the elements is a partition of the kernel and the
    ranks' partial sums add. The tangent and stage 2 return node vectors — a node shared by two
    groups' elements receives a partial sum from each, which is why insert is wrong there exactly as
    it is wrong on a column's cells for the sweep. What is not claimed is bitwise, for the same
    reason as the sweep row.

    Why these are the rows and not an end-to-end HVP over groups: the HVP's three linear solves sit
    between its stages, so the whole HVP is not linear in the element set and cannot be summed over
    groups. The stages are what is partitioned, and each is gated where the partition acts. The
    end-to-end HVP and tangent keep their own rows (FD of the gradient; FD and duality).

    The vectors are random at realistic scale — the partition identity holds for any (u, lam, du,
    dlam) — and the in-row control is eager-vs-jit on one group, the sweep row's convention,
    computed here.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
        kind: The kernel.
        monkeypatch: pytest's attribute and environment patcher.
    """
    be, lin = _establish_retained_point(fo)
    ctx = be.ctx
    grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
    cell_m, sel, u_star = lin["cell_m"], lin["sel"], lin["u"]
    n_elems = int(ctx.n_elems_full)
    theta = fo["theta"]
    names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
    live = tuple(i for i, n in enumerate(names) if theta[n] is not None)
    lat_traced, lat_arg, gkey = be.sweep_lateral(grid, ffields, live)
    be.sweep_setup(fg)
    rng = np.random.default_rng(20260911)
    prim = tuple(theta[names[i]] for i in live)
    tg = tuple(rng.standard_normal(np.asarray(theta[names[i]]).shape) for i in live)
    lam = rng.standard_normal(np.asarray(u_star).shape)
    du = rng.standard_normal(np.asarray(u_star).shape)
    dlam = rng.standard_normal(np.asarray(u_star).shape)
    kw = dict(live=live, names=names, lateral_traced=lat_traced, code_key=gkey)

    # Every stage row declares its spelling; none inherits the default. Stages 2/3 are the
    # recompute kernel's and 23/31 are the retained one's, and `hvp_stage` refuses the pair it was
    # not built for (*"stages 23/31 belong to `retained`, 2/3 to the others"*), so a row that took
    # the default would be keyed to whichever spelling ships. A gate's configuration is part of its
    # coverage, and "whatever ships" is not a configuration.
    from jaxmali.solver.fo import solve as _solve

    monkeypatch.setenv(
        _solve.HVP_SPELLING_ENV, "retained" if kind in ("hvp23", "hvp31") else "recompute"
    )

    def call() -> "np.ndarray | tuple":
        if kind == "tangent":
            return ctx.parameter_tangent(u_star, cell_m, sel, lat_arg, prim, tg, **kw)
        if kind == "hvp2":
            return ctx.hvp_stage(2, u_star, cell_m, sel, lat_arg, prim, tg, lam=lam, du=du, **kw)
        if kind == "hvp23":
            th, ub = ctx.hvp_stage(23, u_star, cell_m, sel, lat_arg, prim, tg, lam=lam, du=du, **kw)
            return tuple(th) + (ub,)
        if kind == "hvp31":
            return ctx.hvp_stage(31, u_star, cell_m, sel, lat_arg, prim, tg, lam=dlam, du=du, **kw)
        return ctx.hvp_stage(
            3, u_star, cell_m, sel, lat_arg, prim, tg, lam=lam, du=du, dlam=dlam, **kw
        )

    whole, walked_whole = _stage_arm(ctx, [np.arange(n_elems)], call)
    repeat, _ = _stage_arm(ctx, [np.arange(n_elems)], call)
    assert walked_whole == [n_elems], walked_whole
    assert _l2rel_leaves(whole, repeat) == 0.0, (
        "two identical whole-domain evaluations disagree — the kernel is not "
        "deterministic and nothing below would be measuring the partition"
    )

    # ---- the in-row control: one group, eager against jitted ------------------
    ctl = [np.arange(max(1, n_elems // 16))]
    jit_arm, _ = _stage_arm(ctx, ctl, call)
    with jax.disable_jit():
        eager_arm, _ = _stage_arm(ctx, ctl, call)
    control = _l2rel_leaves(eager_arm, jit_arm)
    band = 100.0 * control
    assert control > 0.0, "the eager-vs-jit control read EXACTLY zero — the band is empty"

    groups = [np.asarray(b) for b in np.array_split(np.arange(n_elems), 4) if b.size]
    part, walked = _stage_arm(ctx, groups, call)
    assert sum(walked) == n_elems and max(walked) < n_elems, walked
    measured = _l2rel_leaves(part, whole)

    # ---- NC1: insert where add is required ------------------------------------
    parts = [_stage_arm(ctx, [g], call)[0] for g in groups]
    parts = [p if isinstance(p, tuple) else (p,) for p in parts]
    insert = []
    for j in range(len(parts[0])):
        out = np.zeros_like(parts[0][j])
        written = np.zeros(out.shape, dtype=bool)
        for p in parts:
            take = (~written) & (p[j] != 0.0)
            out[take] = p[j][take]
            written |= take
        insert.append(out)
    nc_insert = _l2rel_leaves(tuple(insert), whole if isinstance(whole, tuple) else (whole,))

    # ---- NC2: a cover instead of a partition of unity --------------------------
    half = np.array_split(np.arange(n_elems), 2)
    lap = max(1, half[0].size // 8)
    cov, walked_cov = _stage_arm(
        ctx, [np.union1d(half[0], half[1][:lap]), np.asarray(half[1])], call
    )
    nc_cover = _l2rel_leaves(cov, whole)

    _artifact(
        f"fo_{kind}_partition_{_BUNDLE}.npz",
        control=np.array([control]),
        band=np.array([band]),
        measured=np.array([measured]),
        nc_insert=np.array([nc_insert]),
        nc_cover=np.array([nc_cover]),
        walked=np.array(walked),
        walked_cover=np.array(walked_cov),
        n_elems=np.array([n_elems]),
    )
    print(
        f"\n  {kind} partition on {_BUNDLE} ({n_elems} elements; 4 groups {walked}):"
        f"\n    partitioned vs whole-domain  L2-rel {measured:.6e}"
        f"\n    in-row control (eager/jit)   L2-rel {control:.6e}   band {band:.6e}"
        f"\n    NC INSERT-instead-of-ADD     L2-rel {nc_insert:.6e}"
        f"\n    NC cover (walked {sum(walked_cov)} > {n_elems})  L2-rel {nc_cover:.6e}"
    )
    assert measured <= band, (
        f"{kind}: the partitioned kernel is {measured:.3e} against a band of {band:.3e} "
        f"(100x the in-row eager-vs-jit control {control:.3e}) — the reduction, the owned "
        "set or the element-indexed restriction is wrong"
    )
    assert nc_insert > band and nc_cover > band, (
        f"{kind}: a negative control did NOT fire: INSERT {nc_insert:.3e}, cover "
        f"{nc_cover:.3e}, band {band:.3e}"
    )


# The adjoint performance rows: the adjoint under MALI's 5.39 s seeded adjoint, and
# adjoint < forward on our stack.
#
# Fixture identity is part of the row, not a detail. Both MALI baselines come from
# p10_adjoint_attribution.json on mismipplus_8000m, and the forward row
# (tests/benchmarks/test_fo_solve.py's `test_forward_wall_clock_vs_mali`) runs
# assemblytruth_mismip8km — the same 1105-cell mesh. A humboldt-3km (2097-cell) numerator against
# both reports a cross-fixture speedup (1.52x, measured).
_PERF_BUNDLE = "assemblytruth_mismip8km"
_MALI_ADJOINT_S = 5.387  # p10_adjoint_attribution.json, adj_s0_seeded, same mesh
_OUR_FORWARD_S = 0.882  # fo_perf_forward_row.npz, warm-to-warm, 2 Newton, same mesh


# Timing: it failed under -m petsc -n 4.
@pytest.mark.timing
def test_adjoint_beats_forward_on_the_retained_context(
    suite_bundle: "Callable[[str], str]", same_host_kind: "Callable[..., None]"
) -> None:
    """The row that tests whether the retained (J, PC) pays.

    The adjoint is one transpose solve on the retained (J, PC) and one vjp sweep, with no forward
    stage: a cheap forward with an expensive adjoint means the persistence isn't real.

    The STRUCTURAL assert is the one that cannot drift: the adjoint must call the forward solve zero
    times at an unchanged theta. That is deterministic and it is what actually regressed before —
    the backend re-converged an iterate it already held, and the timing row merely reported the
    symptom at 4.02x. The wall-clock asserts carry headroom because they are timings; the call count
    does not, because it is not.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        same_host_kind: Skips unless the host is the kind the row's bank was read on.
    """
    same_host_kind()
    import json
    import time

    import petsc4py

    petsc4py.init([])
    from petsc4py import PETSc

    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext

    PETSc.Log.begin()

    def _pcsetup_count() -> int | None:
        try:
            return int(PETSc.Log.Event("PCSetUp").getPerfInfo().get("count", 0))
        except Exception:  # logging unavailable is not a failure
            return None

    root = suite_bundle(_PERF_BUNDLE)
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip(f"no adjoint reference banked for {_PERF_BUNDLE}")
    cot = np.load(ref_path)["cotangent"]

    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    n_forward_calls = 0
    n_jac = 0
    orig_solve = FOSolveContext.solve
    orig_form = FOSolveContext.form_jacobian

    def counting_form(self: "FOSolveContext", *a: object, **k: object) -> object:
        nonlocal n_jac
        n_jac += 1
        return orig_form(self, *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))

    def counting_solve(self: "FOSolveContext", *a: object, **k: object) -> object:
        nonlocal n_forward_calls
        n_forward_calls += 1
        return orig_solve(self, *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))

    try:
        be.solve({})
        seed = be.last_seed
        wrt4 = ("thickness", "muFriction", "bedTopography", "stiffnessFactor")
        be.adjoint(cot, wrt=wrt4, fields=None, guess=seed)  # warm the executables
        setattr(FOSolveContext, "solve", counting_solve)
        setattr(FOSolveContext, "form_jacobian", counting_form)
        n_forward_calls = 0
        n_jac = 0
        pc0 = _pcsetup_count()
        # The HVP's three solves ride the same assert: one PC setup per Newton solve and
        # none for the transpose and the tangent, nor for the HVP's tangent, transpose and
        # second transpose, all of which reuse the retained (J, PC).
        be.tangent(
            {"thickness": np.ones_like(np.asarray(be.static.h_file))}, fields=None, guess=seed
        )
        be.hvp(
            cot,
            {"thickness": np.ones_like(np.asarray(be.static.h_file))},
            wrt=("thickness",),
            fields=None,
            guess=seed,
        )
        walls = {}
        for n, wrt in ((2, ("thickness", "muFriction")), (4, wrt4)):
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                be.adjoint(cot, wrt=wrt, fields=None, guess=seed)
                ts.append(time.perf_counter() - t0)
            walls[n] = min(ts)
        pc1 = _pcsetup_count()
    finally:
        setattr(FOSolveContext, "solve", orig_solve)
        setattr(FOSolveContext, "form_jacobian", orig_form)
        be.close()
    pc_setups = 0 if (pc0 is None or pc1 is None) else pc1 - pc0
    jac_assemblies = n_jac

    slope = (walls[4] - walls[2]) / 2.0
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    with open(os.path.join(art_dir, "fo_perf_adjoint_rows.json"), "w") as f:
        json.dump(
            dict(
                fixture=_PERF_BUNDLE,
                adjoint_2_s=walls[2],
                adjoint_4_s=walls[4],
                forward_s=_OUR_FORWARD_S,
                mali_adjoint_s=_MALI_ADJOINT_S,
                ratio_adjoint_over_forward=walls[4] / _OUR_FORWARD_S,
                slope_s_per_param=slope,
                forward_solve_calls=n_forward_calls,
                jacobian_assemblies=jac_assemblies,
                pcsetup_events=pc_setups,
            ),
            f,
            indent=1,
        )
    print(
        f"\nadjoint rows [{_PERF_BUNDLE}]: adjoint(4) {walls[4]:.3f}s vs forward "
        f"{_OUR_FORWARD_S:.3f}s (ratio {walls[4] / _OUR_FORWARD_S:.3f}) vs MALI "
        f"{_MALI_ADJOINT_S:.3f}s; slope {slope:+.4f} s/param; forward calls "
        f"{n_forward_calls}; J assemblies {jac_assemblies}; PCSetUp {pc_setups}"
    )

    assert n_forward_calls == 0, (
        f"the adjoint called the forward solve {n_forward_calls} times at an UNCHANGED "
        "theta. The design specifies no forward stage, and "
        "the second-solver justification lists a forward stage as the MALI "
        "limit Phase 2 removes. The theta-keyed context in head.py should have hit."
    )
    assert walls[4] < _OUR_FORWARD_S, (
        f"ADJOINT ({walls[4]:.3f} s) is not cheaper than the FORWARD ({_OUR_FORWARD_S:.3f} s) "
        "— the retained (J, PC) is the phase's central design choice and this is the row "
        "that tests whether it paid. Do not relax this bound; find what regressed."
    )
    assert walls[4] < _MALI_ADJOINT_S, (
        f"adjoint {walls[4]:.3f} s exceeds MALI's seeded adjoint {_MALI_ADJOINT_S:.3f} s "
        "on the SAME mesh"
    )
    assert pc_setups == 0, (
        f"PETSc ran {pc_setups} PCSetUp events across repeat adjoints, a tangent and an "
        f"HVP at an UNCHANGED "
        "state. C3 (gap 3) is 1 per Newton solve and ZERO ADDITIONAL for the "
        "transpose, and the record prices a redundant setup at 0.87-1.18 s. solve.py:499 "
        "guards the assembly on the state key; a non-zero count here means that guard "
        "stopped firing, or setOperators is being called on an unchanged matrix."
    )
    assert jac_assemblies == 0, (
        f"J was assembled {jac_assemblies} times across repeat adjoints at an unchanged "
        "state. solve.py:448-450 claims repeated adjoints reuse J and its "
        "preconditioner; before the guard landed that was a preference, not a "
        "convention (rule 6), and it cost 26.6% of every adjoint."
    )
    assert abs(slope) < 0.05, (
        f"the per-parameter slope is {slope:+.4f} s/name, not flat. Ours contracts the "
        "cotangent against lambda BEFORE reaching the parameters, so one sweep serves "
        "every wrt — that is the O(1)-in-controls claim against MALI's ~1.18 s/parameter."
    )


def test_geometry_derivative_z_of_h_matches_fd(suite_bundle: "Callable[[str], str]") -> None:
    """The z(H) geometry row.

    The mesh moves with thickness — ``fem_geometry_columns`` -> ``extrude_node coords`` — and that
    path carries a real derivative, not a discretisation artifact. It is asserted here directly
    rather than only through the full adjoint, because a defect in it would be absorbed into every
    parameter's gradient at once and read as a diffuse tolerance problem.

    Row-level, not solve-level: no Newton, no transpose. dz/dH by AD against central differences on
    the same map, at the fixture's own state.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    import numpy as _np

    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_state_fields
    from jaxmali.solver.fo.head import FOBackend

    be = FOBackend(suite_bundle("assemblytruth_mismip8km"))
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    try:
        theta = be.theta(None)
        h0 = _np.asarray(theta["thickness"], dtype=_np.float64)

        rng = _np.random.default_rng(20260819)
        # A coherent direction over dynamic cells: a single-cell bump moves too
        # few nodes to distinguish a wrong chain factor from noise.
        d = _np.zeros_like(h0)
        live = _np.flatnonzero(h0 > 50.0)
        d[live] = rng.choice([-1.0, 1.0], size=live.size)

        # The FD must hold the same fixed structure the AD does. Differencing fo_grid_at_state
        # recomputes masks and the extension selection at each perturbed state, so it crosses
        # staircase steps (measured: 4.6e-2 against a fixed-structure AD). That is the instrument
        # being wrong, not the code: `fo_state_fields` states the convention the adjoint implements
        # ("the adjoint holds the structure the forward found and differentiates only this; the mask
        # staircase carries no derivative"), and it is the same reason the FD gates filter on
        # selection stability. Differencing zc itself compares like with like.
        eps = 0.5
        # AD through the same map, contracted against a fixed cotangent so one
        # vjp gives the directional derivative's inner product.
        theta_j = jnp.asarray(h0)

        def zc(h: "ArrayLike") -> "jax.Array":
            # Reuse the real map — fo_state_fields returns traced coords and is
            # exactly what the adjoint's sweep differentiates (head.py's
            # residual_of_theta). Re-deriving the extrusion here would test a
            # copy of the code rather than the code.
            _keep, cell_m, sel = be.edge_semantics(theta)
            _g, _ff2, fg = fo_grid_at_state(
                be.static,
                thickness=h0,
                bed_topography=theta["bedTopography"],
                mu_friction=theta["muFriction"],
                temperature=theta["temperature"],
                stiffness_factor=theta["stiffnessFactor"],
            )
            _fields, coords = fo_state_fields(
                be.static,
                fg,
                cell_m,
                thickness=h,
                bed_topography=theta["bedTopography"],
                mu_friction=theta["muFriction"],
                temperature=theta["temperature"],
                stiffness_factor=theta["stiffnessFactor"],
                selection=sel,
            )
            return coords[:, 2]

        z0 = _np.asarray(zc(jnp.asarray(h0)))
        w = rng.standard_normal(z0.shape)
        fd = (
            _np.asarray(zc(jnp.asarray(h0 + eps * d))) - _np.asarray(zc(jnp.asarray(h0 - eps * d)))
        ) / (2 * eps)
        val, pull = jax.vjp(zc, theta_j)
        (g,) = pull(jnp.asarray(w))
        ad = float(jnp.dot(g, jnp.asarray(d)))
        fd_w = float(_np.dot(w, fd))
    finally:
        be.close()

    rel = abs(ad - fd_w) / max(abs(fd_w), 1e-300)
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(os.path.join(art, "fo_geometry_dzdh_row.npz"), ad=ad, fd=fd_w, rel=rel, eps=eps)
    print(f"\nz(H) geometry row: AD {ad:.9e} vs FD {fd_w:.9e}, rel {rel:.3e}")
    assert abs(fd_w) > 0.0, "the probe direction moves no node — the row is vacuous"
    # The deliberate wrong-sign control: the tolerance must be tight enough that a sign ERROR in the
    # geometry chain fails it. Asserted positively, on the numbers already in hand, so it costs
    # nothing and cannot rot — a band loose enough to admit -ad would make the row unable to catch
    # the most likely class of chain-rule mistake.
    rel_flipped = abs(-ad - fd_w) / max(abs(fd_w), 1e-300)
    assert rel_flipped > 1.0e-9, (
        f"a SIGN-FLIPPED dz/dH would still pass at rel {rel_flipped:.3e} — the tolerance is "
        "too loose to catch a wrong-sign chain factor, which is the mistake this row exists for"
    )
    assert rel < 1.0e-9, (
        f"dz/dH disagrees with FD by {rel:.3e}. The mesh-moves-with-thickness path is a REAL "
        "derivative (the adjoint row), and an error here is absorbed into EVERY parameter's "
        "gradient at once, where it reads as a diffuse tolerance problem rather than a defect."
    )


def test_tangent_linear_matches_fd_and_the_adjoint(suite_bundle: "Callable[[str], str]") -> None:
    """The tangent-linear row, the forward-mode half of the IFT.

    Three claims, and the third is the one neither of the first two can supply:

    1. ``du/dtheta . dtheta`` against central differences of the forward. This is the primary
       correctness row and it is self-consistency on one solver.
    2. The duality identity ``<cot, J_tangent dtheta> == <adjoint_grad, dtheta>``: forward and
       reverse mode agreeing on the same bilinear form.

       **What it cannot catch, shown by the negative control**: a transpose error
       that is self-consistent within one mode. Solving the tangent with
       ``KSPSolveTranspose`` instead of ``KSPSolve`` (a deliberate transpose error)
       leaves both this row and the FD row passing unchanged (FD 4.95e-08, duality
       5.67e-11), because **J is symmetric to 1.2-2.4e-16** on our fills and on
       Albany's banked ``jac-*.mm`` (Albany's SDBC is symmetric elimination, so even
       the Dirichlet rows stay symmetric), which is exactly what licenses reusing
       the forward's (J, PC) for the transpose at all. With J symmetric there is no
       transpose direction to get wrong.

       So what this row actually tests is the AD half — that ``jax.jvp`` and
       ``jax.vjp`` over the SAME ``residual_of_theta`` and the same output map
       agree — plus a standing guard that would fire if J ever stopped being
       symmetric, which is the condition
       ``test_jacobian_symmetry_backs_the_transpose`` exists to protect. Kept for
       that, with its coverage stated rather than assumed.
    3. C3, extended to the tangent: PC setups stay at zero additional across repeat tangent solves
       at an unchanged state, exactly as for the transpose. The criterion is "0 additional for the
       transpose and the tangent-linear".

    The tangent direction is a coherent thickness perturbation over dynamic cells — a single cell
    moves too little of the objective to separate a wrong chain factor from FD noise, which is the
    same reason the staircase probe uses a set.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    import numpy as _np
    import petsc4py

    petsc4py.init([])
    from petsc4py import PETSc

    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext

    PETSc.Log.begin()

    def _pcsetups() -> int | None:
        try:
            return int(PETSc.Log.Event("PCSetUp").getPerfInfo().get("count", 0))
        except Exception:  # logging unavailable is not a failure
            return None

    root = suite_bundle("assemblytruth_mismip8km")
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip("no adjoint reference banked — no shared cotangent")
    cot = np.load(ref_path)["cotangent"]

    be = FOBackend(root, norm_f_scaled_tol=1.0e-7)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    n_jac = 0
    orig_form = FOSolveContext.form_jacobian

    def counting_form(self: "FOSolveContext", *a: object, **k: object) -> object:
        nonlocal n_jac
        n_jac += 1
        return orig_form(self, *cast("tuple[Any, ...]", a), **cast("dict[str, Any]", k))

    try:
        be.solve({})  # converge and bank the linearization
        seed = be.last_seed
        h0 = _np.asarray(be.static.h_file, dtype=_np.float64)
        bed = _np.asarray(be.static.bed_file, dtype=_np.float64)
        # The FD arm must not cross a mask flip. The tangent holds the structure the forward found
        # (`fo_state_fields`); be.solve() recomputes it at each perturbed state. Stepping +/-1 m
        # over every cell with h > 50 m reads rel 1.130 (measured): the FD crosses staircase steps
        # while the AD holds the structure fixed, as in the z(H) row. Restricting the direction to
        # cells far from the grounding line and the margin makes both arms see one structure, and
        # the stability is asserted below rather than assumed.
        from jaxmali.parameterizations.extent import (
            MASK_DYNAMIC_ICE,
            MASK_GROUNDING_LINE,
            MASK_MARGIN,
            mali_masks,
        )

        p_ = be.static.params
        rho = dict(
            rho_ice=p_["rho_ice"],
            rho_ocean=p_["rho_ocean"],
            sea_level=be.static.sea_level,
            dynamic_thickness=be.static.dynamic_thickness,
        )
        cm0, vm0, _em = mali_masks(be.static.adj, h0, bed, **rho)
        cmi = _np.asarray(cm0).astype(_np.int64)
        gl = _np.flatnonzero((cmi & MASK_GROUNDING_LINE) != 0)
        dyn = (cmi & MASK_DYNAMIC_ICE) != 0
        margin = (cmi & MASK_MARGIN) != 0
        coc = _np.asarray(be.static.adj.cells_on_cell)
        n_c = be.static.adj.n_cells
        dist = _np.full(n_c, 99, int)
        dist[gl] = 0
        frontier, dd = gl, 0
        while frontier.size and dd < 30:
            dd += 1
            nb = _np.unique(coc[frontier])
            nb = nb[nb < n_c]
            newly = nb[dist[nb] > dd]
            dist[newly] = dd
            frontier = newly
        interior = _np.flatnonzero(dyn & ~margin & (dist >= 4) & (h0 > 50.0))
        rng = _np.random.default_rng(20260819)
        dth = _np.zeros_like(h0)
        dth[interior] = rng.choice([-1.0, 1.0], size=interior.size)

        def _mask_key(h: "np.ndarray | jax.Array") -> bytes:
            c, v, _ = mali_masks(be.static.adj, h, bed, **rho)
            return _np.asarray(c).tobytes() + _np.asarray(v).tobytes()

        key0 = _mask_key(h0)

        g = np.asarray(be.adjoint(cot, wrt=("thickness",), fields=None, guess=seed)["thickness"])

        setattr(FOSolveContext, "form_jacobian", counting_form)
        n_jac = 0
        pc0 = _pcsetups()
        du = be.tangent({"thickness": dth}, fields=None, guess=seed)
        be.tangent({"thickness": dth}, fields=None, guess=seed)  # repeat: C3
        pc1 = _pcsetups()
        tangent_resid = be.last_tangent_residual

        eps = 0.05
        mask_stable = _mask_key(h0 + eps * dth) == key0 and _mask_key(h0 - eps * dth) == key0
        up = np.asarray(be.solve({"thickness": h0 + eps * dth}, seed=seed))
        um = np.asarray(be.solve({"thickness": h0 - eps * dth}, seed=seed))
        fd = (up - um) / (2 * eps)
        n_dir = int(interior.size)
    finally:
        setattr(FOSolveContext, "form_jacobian", orig_form)
        be.close()

    scale = max(float(_np.abs(fd).max()), 1e-300)
    rel_fd = float(_np.abs(du - fd).max()) / scale
    lhs = float(_np.sum(cot * du))  # <cot, J^-1 (-dF/dtheta) dtheta>
    rhs = float(_np.dot(g, dth))  # <adjoint gradient, dtheta>
    rel_dual = abs(lhs - rhs) / max(abs(rhs), 1e-300)
    pc_setups = 0 if (pc0 is None or pc1 is None) else pc1 - pc0

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_tangent_linear_row.npz"),
        rel_fd=rel_fd,
        duality_lhs=lhs,
        duality_rhs=rhs,
        rel_duality=rel_dual,
        tangent_true_residual=np.asarray(tangent_resid),
        pcsetup_events=pc_setups,
        jacobian_assemblies=n_jac,
        eps=eps,
        n_direction_cells=n_dir,
        mask_stable=mask_stable,
    )
    print(
        f"\ntangent-linear: FD rel {rel_fd:.3e}; duality <cot,du>={lhs:.9e} vs "
        f"<g,dtheta>={rhs:.9e} rel {rel_dual:.3e}; tangent true residual "
        f"{tangent_resid:.3e}; PCSetUp {pc_setups}; J assemblies {n_jac}"
    )

    assert n_dir > 50, f"only {n_dir} cells in the tangent direction — too few to separate a "
    assert mask_stable, (
        "the FD arms flipped a cell/vertex mask, so they cross a staircase step while the "
        "tangent holds the structure fixed — the comparison would measure the flip, not dF/dtheta"
    )
    assert abs(rhs) > 0.0, "the tangent direction is orthogonal to the gradient — row vacuous"
    assert tangent_resid is not None and tangent_resid < 1.0e-8, (
        f"the tangent solve's TRUE residual {tangent_resid:.3e} is too loose for this row to "
        "measure dF/dtheta rather than the linear solve"
    )
    assert rel_fd < 1.0e-5, (
        f"tangent-linear disagrees with central differences by {rel_fd:.3e} — J du = "
        "-(dF/dtheta) dtheta is the forward-mode IFT and this is its primary row"
    )
    # The transpose identity: reverse mode and forward mode on the same form.
    assert rel_dual < 1.0e-8, (
        f"duality violated by {rel_dual:.3e}: <cot, tangent> != <adjoint, dtheta>. Forward and "
        "reverse mode disagree on the same bilinear form, i.e. jax.jvp and jax.vjp over the "
        "same traced map have diverged — OR J has stopped being symmetric, in which case "
        "reusing the forward's (J, PC) for the transpose is no longer licensed and "
        "test_jacobian_symmetry_backs_the_transpose should be failing too."
    )
    # C3, the tangent half — the same criterion as the transpose, same guard.
    assert pc_setups == 0, (
        f"PETSc ran {pc_setups} PCSetUp events across repeat TANGENT solves at an unchanged "
        "state. C3 is 1 per Newton solve and ZERO ADDITIONAL for the transpose AND the "
        "tangent-linear; solve.py's state-keyed guard is supposed to cover both."
    )
    assert n_jac == 0, (
        f"J was assembled {n_jac} times across repeat tangent solves at an unchanged state — "
        "the tangent is not reusing the operator the forward built."
    )


def test_hvp_matches_fd_of_gradient_and_is_indefinite_at_the_grounding_line(
    suite_bundle: "Callable[[str], str]",
) -> None:
    """The HVP row, against FD of the gradient — and the prediction.

    The expected result: HVPs on the default kernel inherit Albany's non-smoothness (the
    regularization kink, the GLP staircase), so the Hessian is indefinite where the staircase is
    active, not merely ill-conditioned; well-conditioned Hessians require the smooth variant, where
    entry identity does not hold.

    So the row has two halves and they are deliberately different in kind:

    * Away from the grounding line the HVP is a real derivative and must match FD of the gradient.
      Mask-stable, coherent interior direction — the same construction the tangent row uses, for the
      same reason.
    * At the grounding line the curvature is asserted to be badly behaved, positively: ``v^T H v``
      must take both signs across directions on the default kernel. That is the prediction; a
      smooth, definite Hessian here would mean the kernel is not Albany-faithful, which is the same
      fidelity claim test_fo_glp_staircase.py makes about the gradient.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    import numpy as _np

    from jaxmali.parameterizations.extent import (
        MASK_DYNAMIC_ICE,
        MASK_GROUNDING_LINE,
        MASK_MARGIN,
        mali_masks,
    )
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle("assemblytruth_mismip8km")
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip("no adjoint reference banked — no shared cotangent")
    cot = np.load(ref_path)["cotangent"]

    be = FOBackend(root, norm_f_scaled_tol=1.0e-7)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    try:
        be.solve({})
        seed0 = be.last_seed
        h0 = _np.asarray(be.static.h_file, dtype=_np.float64)
        bed = _np.asarray(be.static.bed_file, dtype=_np.float64)
        p_ = be.static.params
        rho = dict(
            rho_ice=p_["rho_ice"],
            rho_ocean=p_["rho_ocean"],
            sea_level=be.static.sea_level,
            dynamic_thickness=be.static.dynamic_thickness,
        )
        cm0, vm0, _e = mali_masks(be.static.adj, h0, bed, **rho)
        cmi = _np.asarray(cm0).astype(_np.int64)
        gl = _np.flatnonzero((cmi & MASK_GROUNDING_LINE) != 0)
        dyn = (cmi & MASK_DYNAMIC_ICE) != 0
        margin = (cmi & MASK_MARGIN) != 0
        coc = _np.asarray(be.static.adj.cells_on_cell)
        n_c = be.static.adj.n_cells
        dist = _np.full(n_c, 99, int)
        dist[gl] = 0
        frontier, dd = gl, 0
        while frontier.size and dd < 30:
            dd += 1
            nb = _np.unique(coc[frontier])
            nb = nb[nb < n_c]
            newly = nb[dist[nb] > dd]
            dist[newly] = dd
            frontier = newly
        interior = _np.flatnonzero(dyn & ~margin & (dist >= 4) & (h0 > 50.0))

        def mask_key(h: "np.ndarray | jax.Array") -> bytes:
            c, vv, _ = mali_masks(be.static.adj, h, bed, **rho)
            return _np.asarray(c).tobytes() + _np.asarray(vv).tobytes()

        key0 = mask_key(h0)

        def grad_at(h: "np.ndarray") -> "np.ndarray":
            return _np.asarray(
                be.adjoint(cot, wrt=("thickness",), fields={"thickness": h}, guess=seed0)[
                    "thickness"
                ]
            )

        # --- Half 1: interior, mask-stable, HVP vs FD of the gradient ---
        rng = _np.random.default_rng(20260819)
        v = _np.zeros_like(h0)
        v[interior] = rng.choice([-1.0, 1.0], size=interior.size)
        eps = 0.05
        stable = mask_key(h0 + eps * v) == key0 and mask_key(h0 - eps * v) == key0
        hv = be.hvp(cot, {"thickness": v}, wrt=("thickness",), fields=None, guess=seed0)[
            "thickness"
        ]
        fd_hv = (grad_at(h0 + eps * v) - grad_at(h0 - eps * v)) / (2 * eps)
        scale = max(float(_np.abs(fd_hv).max()), 1e-300)
        rel_hv = float(_np.abs(_np.asarray(hv) - fd_hv).max()) / scale

        # --- Half 2: the prediction — curvature at the GL takes both signs ---
        quads = []
        for k in range(6):
            r = _np.random.default_rng(3000 + k)
            vg = _np.zeros_like(h0)
            vg[gl] = r.choice([-1.0, 1.0], size=gl.size)
            hvg = be.hvp(cot, {"thickness": vg}, wrt=("thickness",), fields=None, guess=seed0)[
                "thickness"
            ]
            quads.append(float(_np.dot(vg, _np.asarray(hvg))))
    finally:
        be.close()

    q = _np.array(quads)
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_hvp_row.npz"),
        rel_hvp_vs_fd=rel_hv,
        eps=eps,
        mask_stable=stable,
        n_interior=int(interior.size),
        gl_quadratic_forms=q,
        n_gl=int(gl.size),
    )
    print(
        f"\nHVP: interior FD rel {rel_hv:.3e} (mask stable {stable}, {interior.size} cells); "
        f"GL curvature v^T H v over {q.size} directions: min {q.min():+.4e} max {q.max():+.4e}, "
        f"{int((q < 0).sum())} negative"
    )

    assert stable, (
        "the FD-of-gradient arms flipped a mask, so they cross a staircase step while the HVP "
        "holds the structure fixed — the comparison would measure the flip"
    )
    assert interior.size > 50, f"only {interior.size} interior cells — direction too thin"
    assert rel_hv < 1.0e-4, (
        f"HVP disagrees with FD of the gradient by {rel_hv:.3e} on a mask-stable INTERIOR "
        "direction, where the Hessian is a real derivative. This is the row that says the "
        "forward-over-reverse assembly is right; the GL half below is a prediction, not a check."
    )
    # The prediction, asserted positively: indefinite at the GL.
    assert (q < 0).any() and (q > 0).any(), (
        f"v^T H v has one sign across {q.size} grounding-line directions "
        f"(min {q.min():+.4e}, max {q.max():+.4e}). The record predicts HVPs on the DEFAULT kernel "
        "inherit Albany's non-smoothness, and the sign reversal sharpens that to "
        "INDEFINITE at the grounding line. A definite Hessian here would mean our kernel is "
        "SMOOTHER than Albany's — the same fidelity defect test_fo_glp_staircase.py guards "
        "against, seen in the curvature instead of the gradient."
    )


def test_the_linear_solve_RECORDS_its_residual_curve_so_ONE_solve_prices_EVERY_tolerance(
    fo: dict,
) -> None:
    """**The TRUE residual's curve.** The one tolerance on the true transpose residual.

    **The TRUE residual's curve.** The one tolerance on the true transpose residual (`adjoint_rtol`,
    1e-9) serves the tangent, the adjoint and the HVP's three solves — two linear solves of every
    Hessian-vector product, 65 % of a product in a production-sized inversion — so the KSP keeps the
    norm it already forms per iteration and every `linear_solve_log` row banks the per-pass curve,
    ‖r_k‖/‖b‖: one solve prices every tolerance.

    Four clauses on a fresh transpose and a fresh tangent solve (humboldt3km):

    1. Shape — one curve per refinement pass, ``passes[i] + 1`` entries each (the pass's starting
       residual, then one per iteration), on the context's `last_linear_history` and on the log row
       alike;
    2. It is the TRUE residual — FGMRES is right-preconditioned, so its estimate is the
       unpreconditioned residual: the last entry agrees with the refinement loop's own `b - Jᵀλ`
       check (`last_refine_trace[-1]`) to 1e-2 relative, and the curve is non-increasing within a
       pass (GMRES minimises it);
    3. It prices every tolerance — the iteration at which the curve first falls under 1e-6 / 1e-7 /
       1e-8 / 1e-9 is read off one solve, printed and banked (`fo_linear_residual_curve.npz`); a
       production-sized probe takes the same reading;
    4. Negative control — a memo hit (the same transpose repeated) records an empty curve and
       `memo_hit` True: a curve is never a stale copy.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    be, seed, theta, names = fo["backend"], fo["seed"], fo["theta"], fo["names"]
    ctx = be.ctx
    rng = np.random.default_rng(_SEED + 7)
    cot = rng.standard_normal(fo["u0"].shape)
    n0 = len(ctx.linear_solve_log)
    be.adjoint(cot, wrt=names, fields=None, guess=seed)
    adj_rows = [r for r in ctx.linear_solve_log[n0:] if r["transpose"] and not r["memo_hit"]]
    assert adj_rows, "the adjoint issued no fresh transpose solve"
    v = {
        n: rng.standard_normal(np.shape(theta[n])) * 1e-3 * (1.0 + np.abs(theta[n])) for n in names
    }
    n1 = len(ctx.linear_solve_log)
    be.tangent(v, fields=None, guess=seed)
    tan_rows = [r for r in ctx.linear_solve_log[n1:] if not r["transpose"] and not r["memo_hit"]]
    assert tan_rows, "the tangent issued no fresh linear solve"
    last = ctx.last_linear_history
    assert last and last == tuple(tuple(h) for h in tan_rows[-1]["history"])

    priced = {}
    for label, row in (("transpose", adj_rows[0]), ("tangent", tan_rows[-1])):
        hist, passes = row["history"], row["passes"]
        # 1 — shape
        assert len(hist) == len(passes) >= 1, (label, len(hist), passes)
        for h, p in zip(hist, passes):
            assert len(h) == p + 1, (label, len(h), p)
            # 2 — monotone within a pass (a minimal-residual method), positive
            h = np.asarray(h)
            assert np.all(h > 0.0) and np.all(np.diff(h) <= 1e-12 * h[0]), (label, h)
        curve = np.concatenate([np.asarray(h) for h in hist])
        # 3 — the pricing, off one solve
        priced[label] = {
            tol: int(np.argmax(curve <= tol)) if np.any(curve <= tol) else -1
            for tol in (1e-6, 1e-7, 1e-8, 1e-9)
        }
        print(
            f"\n  {label}: {len(passes)} pass(es) {passes}, "
            f"curve {curve[0]:.2e} -> {curve[-1]:.2e}; "
            f"iterations to rtol " + ", ".join(f"{t:g}: {k}" for t, k in priced[label].items())
        )
    # 2 — the curve's end is the refinement loop's own true residual
    trace = ctx.last_refine_trace  # the tangent's, the last solve issued
    end = tan_rows[-1]["history"][-1][-1]
    assert abs(end - trace[-1]) <= 1e-2 * max(trace[-1], 1e-300), (end, trace)
    # 4 — a memo hit records nothing
    n2 = len(ctx.linear_solve_log)
    be.adjoint(cot, wrt=names, fields=None, guess=seed)
    hits = [r for r in ctx.linear_solve_log[n2:] if r["transpose"]]
    assert hits and all(r["memo_hit"] and r["history"] == [] for r in hits), hits
    assert ctx.last_linear_history == (), "a memo hit left the previous solve's curve in place"
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_linear_residual_curve.npz"),
        transpose=np.concatenate([np.asarray(h) for h in adj_rows[0]["history"]]),
        tangent=np.concatenate([np.asarray(h) for h in tan_rows[-1]["history"]]),
        transpose_passes=np.asarray(adj_rows[0]["passes"]),
        tangent_passes=np.asarray(tan_rows[-1]["passes"]),
        tolerances=np.array([1e-6, 1e-7, 1e-8, 1e-9]),
        transpose_iterations=np.array([priced["transpose"][t] for t in (1e-6, 1e-7, 1e-8, 1e-9)]),
        tangent_iterations=np.array([priced["tangent"][t] for t in (1e-6, 1e-7, 1e-8, 1e-9)]),
    )


def test_the_output_map_is_LINEAR_on_the_default_path_so_its_jvp_IS_itself_and_the_VARIANT_is_not(
    fo: dict,
) -> None:
    """The output map is linear on the default path, and the variant's is not.

    **The OUTPUT map applied to `du`.** Pushing `du` through the output map by
    `jax.jvp(y_of, (u*,), (du,))` computes the primal `y_of(u*)` and discards it: 0.3142 s of a
    3.663 s product in a production-sized inversion, 8.6 %. On the default path `keep` is MALI's
    boolean mask, a constant, and the map is linear in `u` (a scatter, `P`, the depth average, a
    `where`): its jvp is the map applied to `du`, and the direct application measured 0.457x and
    bitwise on humboldt. This row is the gate the direct application ships under: `y_of(du)` against
    `jax.jvp(y_of)(u*, du)`, bitwise, on a random `du` at the backend's own entry, with the
    closure's own `keep_traced` reading False.

    Negative control, the branch the code keeps the jvp on: under the traced-`keep` variant
    (`dyn_extent_width` set) the map is jointly nonlinear in `(u, h, b)` — applying it to `du` is
    not its jvp along a geometry tangent — and the closure says so (`keep_traced` True). The
    assertion can fail, and the code's two branches are the two verdicts.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    import dataclasses

    be = fo["backend"]
    lin = be.lin
    assert lin is not None, "the fixture left no linearization on the head"
    fg, keep, uphill, u_star = lin["fg"], lin["keep"], lin["uphill"], lin["u"]
    y_of, traced = be.output_closure(fg, keep, uphill)
    assert traced is False, "the default path's keep is a constant"
    rng = np.random.default_rng(_SEED + 11)
    u_j = jnp.asarray(u_star)
    for scale in (1.0, 1e-3, 37.0):
        du = jnp.asarray(rng.standard_normal(np.shape(u_star)) * scale)
        direct = np.asarray(y_of(du))
        _, via_jvp = jax.jvp(lambda un: y_of(un), (u_j,), (du,))
        assert np.array_equal(direct, np.asarray(via_jvp)), (
            f"the output map applied to du is NOT its jvp at scale {scale}: max diff "
            f"{np.abs(direct - np.asarray(via_jvp)).max():.3e} — the map is not linear on "
            "the default path, and the tangent must keep jax.jvp"
        )
        assert np.any(direct != 0.0), "coverage: the direction reached no kept edge"
    # ---- the negative control: the traced-keep variant ----------------------------
    st = be.static
    theta = fo["theta"]
    h_t = jnp.asarray(theta["thickness"], dtype=jnp.float64)
    b_t = jnp.asarray(theta["bedTopography"], dtype=jnp.float64)
    try:
        be.static = (
            st._replace(dyn_extent_width=200.0)
            if hasattr(st, "_replace")
            else dataclasses.replace(st, dyn_extent_width=200.0)
        )
        y_v, traced_v = be.output_closure(fg, keep, uphill)
    finally:
        be.static = st
    assert traced_v is True, "the variant did not trace keep — the control did not land"
    du = jnp.asarray(rng.standard_normal(np.shape(u_star)))
    dh = jnp.asarray(rng.standard_normal(h_t.shape) * 5.0)
    direct_v = np.asarray(y_v(du, h_t, b_t))
    _, via_v = jax.jvp(y_v, (u_j, h_t, b_t), (du, dh, jnp.zeros_like(b_t)))
    assert not np.array_equal(direct_v, np.asarray(via_v)), (
        "under the variant the direct application equalled the jvp along a geometry "
        "tangent — the control cannot fire, so the linearity clause proves nothing"
    )
    # ---- The replaced spelling stays selectable, and the two agree at the operator: `jax.jvp` is
    # replaced on the default path, and `fo_output_pushforward = jvp`
    # (`JAXMALI_FO_OUTPUT_PUSHFORWARD`) selects it, and the backend's own `tangent` — not the
    # closure — is bitwise under the two, with the branch it took recorded per call
    # (`tangent_branches`), which is what the transient rows assert across a scan rather than
    # assuming it from this state.
    from jaxmali.solver.fo.solve import OUTPUT_PUSHFORWARD_ENV

    names = tuple(sorted(be.capabilities.differentiable))
    r3 = np.random.default_rng(_SEED + 23)
    v = {n: r3.standard_normal(np.shape(theta[n])) * 1e-3 * (1.0 + np.abs(theta[n])) for n in names}
    prev = os.environ.get(OUTPUT_PUSHFORWARD_ENV)
    n_branch0 = len(be.tangent_branches)
    try:
        os.environ.pop(OUTPUT_PUSHFORWARD_ENV, None)
        du_apply = np.asarray(be.tangent(v, fields=None, guess=be.last_seed))
        os.environ[OUTPUT_PUSHFORWARD_ENV] = "jvp"
        du_jvp = np.asarray(be.tangent(v, fields=None, guess=be.last_seed))
    finally:
        if prev is None:
            os.environ.pop(OUTPUT_PUSHFORWARD_ENV, None)
        else:
            os.environ[OUTPUT_PUSHFORWARD_ENV] = prev
    assert be.tangent_branches[n_branch0:] == ["apply", "jvp"], (
        f"the selector did not LAND: branches {be.tangent_branches[n_branch0:]}"
    )
    assert np.array_equal(du_apply, du_jvp), (
        "the tangent under the replaced `jvp` spelling is not BITWISE the shipping "
        f"`apply` one: max diff {np.abs(du_apply - du_jvp).max():.3e}"
    )
    assert np.any(du_apply != 0.0), "coverage: the tangent direction reached no kept edge"


def test_a_LOOSER_adjoint_tolerance_is_a_DIFFERENT_operator_PRICED_and_BOUNDED_by_the_tight_one(
    suite_bundle: "Callable[[str], str]",
) -> None:
    """**`adjoint_rtol` as a selectable value.

    The operator it selects is priced and bounded here, its default unchanged.** `adjoint_rtol`
    (1e-9 on the true transpose residual) is two linear solves of every Hessian-vector product;
    production-sized curves fall a decade per iteration, so 1e-6 is a third of every solve's Krylov
    work. The value is selectable (`FOBackend(adjoint_rtol=…)`, `JAXMALI_FO_ADJOINT_RTOL` at the
    factory), and this row keeps the selection honest:

    1. Control — two fresh backends at the tight tolerance are bitwise on the tangent and the
       adjoint (the same operation sequence on one core), so the difference measured next is the
       tolerance's and nothing else's;
    2. The looser operator at 1e-6 spends fewer Krylov iterations per solve (the price, printed and
       banked) and its tangent, adjoint gradient and true residuals sit within the band the
       tolerance itself states — relative 1e-5 of the tight operator's, an order above the
       tolerance, never a number chosen after seeing the difference;
    3. and the duality identity `<cot, J⁻¹(−F_θ dθ)> = <adjoint gradient, dθ>` holds at the loose
       operator to the same 1e-5, forward and reverse mode agreeing to the accuracy they were solved
       at.

    The tangent-vs-FD row above asserts a true residual under 1e-8 and duality under 1e-8: those are
    the tight operator's own bands and this row does not widen them — a 1e-6 operator is a different
    operator with its own bands, stated before its numbers were read.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle(_BUNDLE)

    def run(tol: float) -> dict:
        be = FOBackend(root, norm_f_scaled_tol=1.0e-7, adjoint_rtol=tol)
        be.static = _pin_mali_modes(be.static)
        try:
            theta = be.theta(None)
            u0 = np.asarray(be.solve({}))
            names = tuple(sorted(be.capabilities.differentiable))
            r2 = np.random.default_rng(_SEED + 17)  # the same directions in every backend
            v = {
                n: r2.standard_normal(np.shape(theta[n])) * 1e-3 * (1.0 + np.abs(theta[n]))
                for n in names
            }
            cot = r2.standard_normal(u0.shape)
            du = np.asarray(be.tangent(v, fields=None, guess=be.last_seed))
            assert be.ctx is not None
            t_res, t_ksp = float(be.ctx.last_refine_trace[-1]), int(be.ctx.last_transpose_ksp)
            g = {
                k: np.asarray(x)
                for k, x in be.adjoint(cot, wrt=names, fields=None, guess=be.last_seed).items()
            }
            assert be.ctx is not None
            a_res, a_ksp = float(be.ctx.last_refine_trace[-1]), int(be.ctx.last_transpose_ksp)
            dual_lhs = float(np.sum(cot * du))
            dual_rhs = float(sum(np.sum(g[n] * v[n]) for n in names))
        finally:
            be.close()
        return dict(
            u0=u0,
            du=du,
            g=g,
            t_res=t_res,
            t_ksp=t_ksp,
            a_res=a_res,
            a_ksp=a_ksp,
            dual=(dual_lhs, dual_rhs),
            names=names,
        )

    tight, tight2, loose = run(1.0e-9), run(1.0e-9), run(1.0e-6)
    # 1 — the control: fresh against fresh at the tight tolerance is bitwise
    assert np.array_equal(tight["du"], tight2["du"]) and np.array_equal(tight["u0"], tight2["u0"])
    assert all(np.array_equal(tight["g"][n], tight2["g"][n]) for n in tight["names"])
    # 2 — the loose operator: cheaper, and within its own stated band of the tight one
    rel_du = float(np.abs(loose["du"] - tight["du"]).max() / max(np.abs(tight["du"]).max(), 1e-300))
    rel_g = max(
        float(
            np.abs(loose["g"][n] - tight["g"][n]).max() / max(np.abs(tight["g"][n]).max(), 1e-300)
        )
        for n in tight["names"]
    )
    rel_dual = abs(loose["dual"][0] - loose["dual"][1]) / max(abs(loose["dual"][1]), 1e-300)
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_adjoint_rtol_operators.npz"),
        rel_du=rel_du,
        rel_g=rel_g,
        rel_dual_loose=rel_dual,
        ksp_tight=np.array([tight["t_ksp"], tight["a_ksp"]]),
        ksp_loose=np.array([loose["t_ksp"], loose["a_ksp"]]),
        residual_tight=np.array([tight["t_res"], tight["a_res"]]),
        residual_loose=np.array([loose["t_res"], loose["a_res"]]),
    )
    print(
        f"\n  adjoint_rtol 1e-9 -> 1e-6: KSP tangent {tight['t_ksp']} -> {loose['t_ksp']}, "
        f"adjoint {tight['a_ksp']} -> {loose['a_ksp']}; true residuals "
        f"{tight['t_res']:.2e}/{tight['a_res']:.2e} -> {loose['t_res']:.2e}/{loose['a_res']:.2e}; "
        f"du rel {rel_du:.2e}, gradient rel {rel_g:.2e}, duality at 1e-6 {rel_dual:.2e}"
    )
    assert loose["t_ksp"] < tight["t_ksp"] and loose["a_ksp"] < tight["a_ksp"], (
        "the looser tolerance saved no Krylov work — it is not a lever on this fixture"
    )
    assert loose["t_res"] <= 1.0e-6 and loose["a_res"] <= 1.0e-6, (loose["t_res"], loose["a_res"])
    assert rel_du < 1.0e-5 and rel_g < 1.0e-5, (rel_du, rel_g)
    # 3 — duality at the accuracy the operator was solved at
    assert rel_dual < 1.0e-5, rel_dual
    assert rel_du > 0.0 or rel_g > 0.0, (
        "coverage: the two operators are identical — the row measures nothing"
    )


def test_adjoint_is_order_independent(suite_bundle: "Callable[[str], str]") -> None:
    """The adjoint's OUTPUT depends on its inputs, not on history.

    A bitwise gate at one state in one order cannot see a history dependence.

    What it holds. SNES re-fills ``self.mat`` at its own iterates, so with ``adjoint_solve``'s state
    key vouching for "who last called adjoint_solve" rather than "what ``self.mat`` contains"
        adjoint(theta) -> solve(theta') -> adjoint(theta)
    skips the assembly and solves the transpose with theta-prime's Jacobian. Measured: an 11%
    gradient error (max|dg| 1.717, rel 1.10e-01) while u* was bitwise identical and the theta-memo
    key was correctly back at theta — so every other indicator looked right. ``solve()`` invalidates
    the Jacobian key; this row holds it.

    The interleaving is the instrument: a forward solve at a different state between two adjoints at
    the same state. Without the interleaving the row is just a repeat call and cannot fail.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    import numpy as _np

    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle("assemblytruth_mismip8km")
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip("no adjoint reference banked")
    cot = np.load(ref_path)["cotangent"]
    WRT = ("thickness", "muFriction", "bedTopography", "stiffnessFactor")

    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    try:
        be.solve({})
        seed = be.last_seed
        h0 = _np.asarray(be.static.h_file, dtype=_np.float64)
        g1 = {
            k: _np.asarray(v) for k, v in be.adjoint(cot, wrt=WRT, fields=None, guess=seed).items()
        }

        # The interleaving: forward solves at a different state, which re-fill
        # self.mat at their own iterates.
        rng = _np.random.default_rng(20260819)
        other = h0.copy()
        live = _np.flatnonzero(h0 > 50.0)
        other[live] += rng.choice([-1.0, 1.0], size=live.size)
        be.solve({"thickness": other}, seed=seed)
        be.solve({"thickness": h0 - (other - h0)}, seed=seed)

        g2 = {
            k: _np.asarray(v) for k, v in be.adjoint(cot, wrt=WRT, fields=None, guess=seed).items()
        }
        # And a third, after an adjoint at another state, since that path sets the
        # key legitimately and must still not leak.
        be.adjoint(cot, wrt=("thickness",), fields={"thickness": other}, guess=seed)
        g3 = {
            k: _np.asarray(v) for k, v in be.adjoint(cot, wrt=WRT, fields=None, guess=seed).items()
        }
    finally:
        be.close()

    worst = {}
    for k in sorted(g1):
        d2 = float(_np.abs(g1[k] - g2[k]).max())
        d3 = float(_np.abs(g1[k] - g3[k]).max())
        worst[k] = (d2, d3)
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_adjoint_order_independence.npz"),
        **cast("dict[str, Any]", {f"{k}_after_forward": v[0] for k, v in worst.items()}),
        **cast("dict[str, Any]", {f"{k}_after_adjoint": v[1] for k, v in worst.items()}),
    )
    print(
        "\norder independence: "
        + "; ".join(f"{k} fwd {v[0]:.2e} adj {v[1]:.2e}" for k, v in worst.items())
    )

    bad = {k: v for k, v in worst.items() if v[0] != 0.0 or v[1] != 0.0}
    assert not bad, (
        f"the adjoint is HISTORY-DEPENDENT: {bad}. A gradient at an unchanged theta must be "
        "BITWISE reproducible regardless of what ran in between — anything else is an "
        "impurity, and the theta-keyed memo plus the J-assembly guard exist precisely to make "
        "reuse depend on INPUTS. Check that solve() still invalidates jac_state_key: SNES "
        "re-fills self.mat at its own iterates, so a forward solve between two adjoints "
        "silently hands the transpose the wrong Jacobian (measured 11% before the fix)."
    )


def test_the_jitted_sweep_carries_no_state_in_its_constants(
    suite_bundle: "Callable[[str], str]",
) -> None:
    """A warm cache whose key vouches for its reader's inputs rather than its writers.

    The gradient sweep (``FOSolveContext.sweep_fn``) is ``jax.jit``-cached, and jax bakes
    closed-over values in as compile-time constants: a sweep that captures ``grid``, ``fg``,
    ``cell_m`` and ``sel`` by closure carries the geometry and masks of whichever state compiled it.
    The key is ``(ctx_key, live)``, and ``ctx_key`` is conn + dirichlet + lateral bytes, i.e.
    Structure, so it cannot separate two states that cull identically, which is the common case.

    Measured, with the state captured: after a call at state 1, an adjoint at state 0 reused state
    1's compiled sweep and returned a gradient **6.71e-04 relative** away from the same call made
    first. Everything else was identical — context (1 distinct), assembled J (bitwise, sha
    48d2257334d3d686 both), lambda for a common RHS (bitwise 0.0), PCSetUp accounting ([1,0] both
    arms), and the forward u* order-independent to 2.03e-15 at identical Newton/KSP counts. Dropping
    only the jit cache gave bitwise 0.0, which localised it.

    This row asserts the property, not the mechanism. "The key differs between states" is a
    statement about one implementation (the state in the key), and it fails on another that
    satisfies the property (state data passed as arguments, the key structure-only).

    So both halves are asserted, and they catch different regressions:

    (1) ``_cache_size() == 1`` across distinct states — the compiled sweep is one
        executable serving every state, which is only possible if the state-dependent
        data is passed rather than captured. Re-capturing ``cell_m``/``sel`` with a
        structure-only key leaves this at 1 while breaking (2); putting the state back
        in the key makes this grow while (2) still passes. Neither fix-shaped mistake
        survives both.
    (2) the gradient at an unchanged state is bitwise regardless of history — the
        property itself, at the declared ``determinism_atol`` of exactly 0.0.

    Why (1) is also a cost gate: keying on the state is correct but forces a recompile per state,
    measured at **+1.7494 s** against 0.672 s for identical work on a hit. A transient backward
    changes state every step, so a 130-step pass would spend ~230 s in pure XLA compilation and
    the transient integration would measure a compiler rather than a solver. Measured with the state
    passed: 1 cache
    entry across 11 distinct states.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle(_PERF_BUNDLE)
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip(f"no adjoint reference banked for {_PERF_BUNDLE}")
    cot = np.load(ref_path)["cotangent"]

    grads, cache_sizes, per_arm = [], [], []
    for pre in ([], [1]):
        seen = []
        be = FOBackend(root)
        be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
        try:
            h0 = np.asarray(be.static.h_file, dtype=np.float64)
            other = h0.copy()
            live = np.flatnonzero(h0 > 50.0)
            other[live] += np.random.default_rng(20260819).choice([-1.0, 1.0], size=live.size)
            states = (None, {"thickness": other})
            be.solve({})
            seed0 = be.last_seed
            for i in pre:
                be.adjoint(cot, wrt=("thickness",), fields=states[i])
            be.lin, be.lin_key = None, None
            g = be.adjoint(cot, wrt=("thickness", "muFriction"), fields=states[0], guess=seed0)
            grads.append(np.asarray(g["thickness"], dtype=np.float64).copy())
            # a few more distinct states, so the cache-size claim is not about two
            for k in range(3):
                be.adjoint(
                    cot,
                    wrt=("thickness", "muFriction"),
                    fields={"thickness": h0 * (1.0 + 3.0e-4 * (k + 1))},
                )
                assert be.ctx is not None
                seen.append(be.ctx.sweep_fn)
            # Hold the jit objects, so ids cannot be recycled by GC and "distinct executables" is a
            # sound count. Cache size alone is not the instrument: the slot is replaced when the key
            # changes, so the current object's cache is always 1 even when a new one is built per
            # state — measured: it let the state-in-key control pass.
            #
            # **The slot is `FOSolveContext.sweep_fn`**: the sweep is partitioned and the context
            # owns the element cut. The claim: one executable per backend across its states.
            assert be.ctx is not None
            seen.append(be.ctx.sweep_fn)
            cache_sizes.append(int(cast("Any", be.ctx.sweep_fn)._cache_size()))
            per_arm.append(len({id(o) for o in seen}))
        finally:
            be.close()

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    gap = float(np.abs(grads[0] - grads[1]).max())
    np.savez(
        os.path.join(art_dir, "fo_jit_sweep_carries_no_state.npz"),
        g_cold_first=grads[0],
        g_after_state1=grads[1],
        gap=gap,
        cache_sizes=np.array(cache_sizes),
    )
    print(
        f"\njitted sweep: {per_arm} distinct executable(s) PER BACKEND across its own "
        f"states, cache sizes {cache_sizes}; gradient gap {gap:.6e}"
    )

    # (1) One executable for every state => the state data is passed, not captured
    assert per_arm == [1, 1] and cache_sizes == [1, 1], (
        f"the gradient sweep produced {per_arm} distinct compiled objects per backend "
        f"(cache sizes {cache_sizes}) across four states each. Either "
        "state-dependent data is being CAPTURED and the key now separates states to "
        "compensate (correct, but ~+1.75 s per state, which a transient backward pays "
        "EVERY STEP), or the signature gained a static argument. State data belongs in "
        "the SIGNATURE, as solve.py:124 does for the forward residual."
    )
    # (2) the property the above exists to make cheap, at atol exactly 0.0
    assert np.array_equal(grads[0].view(np.int64), grads[1].view(np.int64)), (
        f"the adjoint at an unchanged state differs by {gap:.6e} depending on "
        "whether a call at another state preceded it. If cache_sizes is [1, 1] then "
        "one executable is serving both states with the WRONG state's constants "
        "baked in — the defect exactly, worth 6.71e-04 relative."
    )


# ---------------------------------------------------------------------------
# The bedTopography FD gate, two arms
# ---------------------------------------------------------------------------
_ELEV_EXPECT: dict = dict(
    # Derived from the BANK before this ran, not fitted after
    # (fo_elevation_path_contribution_assemblytruth_humboldt3km.npz):
    #   ‖full − severed‖₂ = 3.40235 (thickness) / 3.39889 (bed), absolute not a
    #   factor; ‖full‖₂ = 32.3787 / 37.3712, so the norm ratios are 0.986/0.994
    #   while the vector difference is 10.5 % / 9.1 %.
    #
    # The norm barely moves while the direction shifts ~10 %, and the directional part is what
    # matters for descent — which is why the arms are compared along a direction rather than by
    # norm.
    full_band=5.0e-3,  # our complete chain against FD
    severed_min_gap=0.02,  # the coverage assert: the arms must differ
    fd_eps=1.0e-2,
)


@pytest.mark.petsc
@pytest.mark.parametrize("param", ["bedTopography", "thickness"])
def test_the_extension_elevation_path_is_fd_correct_and_severing_it_is_visible(
    fo: dict, param: str
) -> None:
    """FD on the FO side alone — because the cross gate cannot do this job.

    MALI's cross-adjoint reads **0.6756** on ``bedTopography`` (``rel`` =
    ``max|ours-mali| / max|mali|``, LOWER IS BETTER, target 1e-9; ``test_fo_cross_adjoint.py``).
    That is the live registration ``(bedTopography, thickness)``, and its bed's elevation path is
    exported: ``Adjust Surface Height`` is read only under ``is_dist_param[ice_thickness]``
    (``LandIce_StokesFO.cpp:224``), and MovingTop is built whenever ``ice_thickness`` is registered
    and rebuilds ``s = bed + h`` (``LandIce_UpdateZCoordinate_Def.hpp:112-125``). What
    ``surface_height`` being unregistered blocks is registering elevation as its own control, a
    different quantity.

    The cause is the MovingTop shim: at MovingTop-inconsistent marine-extension targets the shim
    substitutes the source cell's bed, so Albany differentiates against a fabricated bathymetry (15
    of 36 targets on humboldt 3 km, 0 on every other staged fixture). It carries the whole gap,
    decomposed over four disjoint sets (38.28/15.73/29.78/16.21 % of ``Sum|d|``, the last being the
    same defect's J⁻ᵀ tail — 94.4 % within 4 hops, at the gate floor by hop ~20), and the parameter
    name-merge is refuted as a routing defect (``Albany_GenericSTKMeshStruct.cpp:683-691``). Where
    Albany differentiates a fabrication there is no correct sensitivity for it to return, so there
    is no comparison to make — exactly as the GLP row was validated FO-side alone. So validation is
    FD against our own forward, and this row says nothing about MALI's 0.6756.

    Two arms, and the second is the instrument:

    * **full** — our complete traced chain. Expected ≈ 1.000 of FD.
    * **severed** — ``elevation_path="severed"``, MALI's omission reproduced on our side as a
      declared variant. Expected to differ, by ~10 % along a direction that loads the affected
      cells.

    The prediction: the banked 3.399 is an absolute ‖Δ‖₂, not a factor (the norm ratio is 0.994), so
    the severed arm differs by order 10 %, not 3.4×.

    Why Humboldt, physically: 36 extension targets here. MISMIP+ has zero (its front is
    all-floating), so the shim cannot act there. On an inert-extension fixture both arms read 1.000
    and the row proves nothing, which is why "the arms must differ" is asserted before anything
    else.

    Thickness rides the same row deliberately: its extension path reads 3.402, the same magnitude as
    bed's 3.399.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
        param: The parameter.
    """
    th, sel = fo["theta"], fo["sel"]
    be_static = fo["backend"].static
    p_ = be_static.params
    exp = _ELEV_EXPECT
    targets = np.unique(np.asarray(sel.extension.target))
    assert targets.size >= 10, (
        f"only {targets.size} extension targets on {_BUNDLE} — the elevation path is "
        "inert here and both arms would read 1.000 (MISMIP+ reads ZERO; that blindness "
        "is what hid the defect for 19 days)"
    )
    base = {k: v for k, v in th.items() if v is not None}
    x0 = np.asarray(base[param], dtype=np.float64)
    real = extent.extended_margin_fields
    # A fresh context per arm, and this is not tidiness. The gradient sweep is jit-cached: flipping
    # the variant between two adjoints on the same backend returns the first arm's compiled
    # executable, and every mode then reads a difference of exactly 0 — measured, and the same shape
    # as `test_the_jitted_sweep_carries_no_state_in_its_constants`.
    cot = fo["cot"]

    def arm(mode: str) -> tuple:
        from jaxmali.solver.fo.head import FOBackend

        extent.extended_margin_fields = (
            real
            if mode == "traced"
            else (lambda *a, **kw: real(*a, **{**kw, "elevation_path": mode}))
        )
        b = FOBackend(fo["template"], norm_f_scaled_tol=1.0e-7)
        b.static = _pin_mali_modes(b.static)  # clause 2: MALI's config, explicit
        try:
            b.solve({})
            seed = b.last_seed
            g = np.asarray(b.adjoint(cot, wrt=(param,), fields=None, guess=seed)[param])
        except Exception:
            b.close()
            extent.extended_margin_fields = real
            raise

        def cost(x: "np.ndarray") -> float:
            return float((cot * np.asarray(b.solve({**base, param: x}, seed=seed))).sum())

        return g, cost, b

    g_full, cost_full, be_full = arm("traced")
    try:
        g_sev, _, be_sev = arm("severed")
        be_sev.close()
    finally:
        extent.extended_margin_fields = real

    # The direction loads the affected cells: sign of where the two arms disagree,
    # so the FD secant measures the path this row is about rather than the bulk.
    delta = g_full - g_sev
    d = np.zeros_like(x0)
    live = np.flatnonzero(np.abs(delta) > 0)
    assert live.size > 0, (
        f"severing the elevation path changed the {param} gradient NOWHERE — the declared "
        "variant is inert, so this row cannot fail (measured: 19-20 cells)"
    )
    d[live] = np.sign(delta[live])
    # The step is selection-filtered and refined, using this module's own
    # instrument. The first version used eps = 1e-2 x max|x0|, which for
    # bedTopography is ~5 m — enough to move flotation and cross the cell-mask
    # staircase, and it read a negative ratio (-0.895) because the secant was
    # measuring the flip, not the chain. `fd_refined` accepts a step only when
    # its central difference agrees with the next smaller one, and
    # `selection_stable` refuses any step that moves the masks or the extension
    # map — the same guard `test_fo_adjoint_matches_fd_per_cell` uses.
    adj_, cell0, base_ext = be_static.adj, fo["cell_mask"], sel.extension
    rho = dict(rho_ice=p_["rho_ice"], rho_ocean=p_["rho_ocean"], sea_level=be_static.sea_level)
    mask_kw = dict(dynamic_thickness=be_static.dynamic_thickness, **rho)

    def selection_stable(x: "ArrayLike") -> bool:
        kw = dict(base)
        kw[param] = x
        c, _, _ = extent.mali_masks(adj_, kw["thickness"], kw["bedTopography"], **mask_kw)
        if not np.array_equal(c, cell0):
            return False
        e = extent.marine_extension_map(adj_, kw["thickness"], kw["bedTopography"], c, **rho)
        return bool(
            np.array_equal(e.target, base_ext.target) and np.array_equal(e.source, base_ext.source)
        )

    steps = tuple(
        st for st in _STEPS if selection_stable(x0 + st * d) and selection_stable(x0 - st * d)
    )
    assert len(steps) >= 2, (
        f"only {len(steps)} of {_STEPS} steps keep the selection stable on {param} — every "
        "usable step moves the masks or the extension map, so the secant would measure the "
        "staircase rather than the chain (that is exactly what the first version of this "
        "row did, reading -0.895)"
    )
    a_full = float(np.dot(g_full, d))
    # The scale is the directional magnitude, not max|g|. `d` loads ~19 cells, so
    # the directional derivative is order sum|g| over them; keying the plateau
    # tolerance to max|g| made it ~4x tighter than the FD's own step-to-step
    # spread and no step could ever plateau.
    dir_scale = float(np.abs(g_full[live]).sum())
    # The plateau rtol is row-local, and the reason is cancellation rather than convenience. The
    # objective is `sum(cot * u)` over 2097 cells; a central difference at 0.005 m on a bed of order
    # 500 m differences two nearly equal large numbers, and the same mechanism costs ~2.5e-6
    # relative (measured) before the solver's own tolerance is counted. Measured here: the 0.05 and
    # 0.005 centrals agree to 1.6e-3 relative on bedTopography (-23.707 vs -23.745) and better on
    # thickness. The module's _RTOL keys the bar to (|analytic| + scale), which on a 19-cell
    # direction gives ~6e-4 — tighter than the arithmetic allows, so no step could ever plateau.
    # 5e-3 is ~3x the measured spread; the spread itself is reported below so a future tightening
    # has its number.
    fd, fd_tol = fd_refined(cost_full, (x0, d), steps, (a_full, dir_scale), rtol=5.0e-3)
    a_sev = float(np.dot(g_sev, d))
    r_full = a_full / fd
    r_sev = a_sev / fd
    gap = abs(r_full - r_sev)

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"fo_elevation_fd_{param}_{_BUNDLE}.npz"),
        g_full=g_full,
        g_severed=g_sev,
        direction=d,
        fd=fd,
        analytic_full=a_full,
        analytic_severed=a_sev,
        realised_full=r_full,
        realised_severed=r_sev,
        gap=gap,
        n_live=live.size,
        n_targets=targets.size,
        norm_full=float(np.linalg.norm(g_full)),
        norm_delta=float(np.linalg.norm(delta)),
    )
    print(
        f"\nelevation-path FD [{param}]: full {r_full:.6f}  severed {r_sev:.6f}  "
        f"gap {gap:.4f}; ‖Δg‖ {np.linalg.norm(delta):.4f} of ‖g‖ {np.linalg.norm(g_full):.4f} "
        f"({np.linalg.norm(delta) / np.linalg.norm(g_full):.1%}); {live.size} live cells, "
        f"{targets.size} extension targets"
    )
    # Coverage first — the arms must differ, or the row is vacuous.
    assert gap >= exp["severed_min_gap"], (
        f"the two arms agree to {gap:.4f} — severing MALI's omission changed nothing "
        "measurable, so this row cannot distinguish the chain it exists to validate"
    )
    # The validation: our complete chain is FD-correct.
    assert abs(r_full - 1.0) <= exp["full_band"], (
        f"our FULL {param} gradient reads {r_full:.6f} of FD along a direction loading "
        f"the extension path. MALI's 0.6756 cross value cannot validate this — it is "
        "MALI's MovingTop shim differentiating a fabricated bathymetry (plan 11.13/11.14; "
        "the surface_height attribution is withdrawn) — so FD on our side is "
        "the only route, and it says the chain is wrong"
    )


def test_the_area_fractions_second_order_kink_is_or_is_not_material_to_the_hvp(
    suite_bundle: "Callable[[str], str]",
) -> None:
    """The area fraction's second-order kink, measured against the HVP.

    `extent.grounded_area_fraction`'s own docstring states the limitation rather than leaving it to
    be discovered: "the formula switches branch when the cut changes topology (a nodal phi crossing
    zero, sub-triangle <-> quadrilateral). d(frac) is continuous across that switch but d2(frac) is
    not. If HVPs need C1 that transition — a measure-zero set — is where a spline legitimately
    enters, at second order, rather than as the whole construction."

    That is a premise, and this row tests it: with the HVP built, the trigger it names is reachable
    and the question is answerable: **is the kink material to the HVP at a grounding-line step?**

    The measurement is a one-sided-limit comparison, not an AD-vs-FD row, and that choice is the
    point. An AD-vs-FD row cannot answer this: FD of the gradient across a d2 discontinuity averages
    the two one-sided curvatures, so it disagrees with both and the disagreement says nothing about
    which side is right. What isolates a jump in d2 is evaluating the HVP on either side of the
    switch and differencing:

        jump = ||hvp(h0 + delta*v) - hvp(h0 - delta*v)|| / ||hvp||

    at a state where `delta` carries a nodal `phi` across zero.

    The control is the same measurement away from a switch (same direction, same delta, phi far from
    zero). Without it the jump is uninterpretable: the HVP also varies smoothly with the state, so
    some difference is expected at any delta, and only the ratio of switch-to-no-switch separates a
    kink from ordinary variation.

    The dynamic-mask guard. The three smallest-|phi| GL cells at delta = 14.13 m flip the dynamic
    mask, so that probe reads partly rank 2's cell-mask staircase under this row's label (**ratio
    9.117**, not this row's number). The guard keys on the dynamic bits only — flotation bits moving
    is the whole point of the probe (see `_mask_key`), and a whole-mask key rejected all 12
    candidates for exactly that reason.

    A control on the mode, too: under `glp_mode='hard'` the same probe crosses a per-QP boolean,
    which contributes exactly zero derivative, so its HVP does not see the crossing and the jump
    must be smaller, by a clear margin. A hard arm that matched area would mean the boolean leaks
    curvature.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
    """
    import numpy as _np

    from jaxmali.parameterizations.extent import (
        MASK_DYNAMIC_ICE,
        MASK_GROUNDING_LINE,
        mali_masks,
    )
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle("assemblytruth_mismip8km")
    ref_path = os.path.join(root, "adjoint_reference", "adjoint_reference.npz")
    if not os.path.exists(ref_path):
        pytest.skip("no adjoint reference banked — no shared cotangent")
    cot = np.load(ref_path)["cotangent"]

    def probe(mode: str, cells: "np.ndarray", signs: "np.ndarray", delta: float) -> tuple:
        """||hvp(+delta) - hvp(-delta)|| / ||hvp(0)|| along a signed direction.

        The signs matter, and getting them wrong is what the injection-landed assertion below
        catches: ``phi = rho_i*h + rho_o*bed`` so ``d(phi)/dh = +rho_i``, and a uniformly positive
        direction drives a grounded cell's phi further from zero. The direction has to point down
        the flotation function, ``-sign(phi)``, or the '+' arm never reaches the other side of the
        switch and the row measures ordinary state variation while looking like a kink measurement.

        Args:
            mode: The GLP mode.
            cells: The probed cells.
            signs: The direction's sign per cell.
            delta: The step.

        Returns:
            ``(the relative change, the reference's scale)``.
        """
        be = FOBackend(root, norm_f_scaled_tol=1.0e-7)
        be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
        try:
            be.static.params["glp_mode"] = mode
            be.solve({})
            seed0 = be.last_seed
            h0 = _np.asarray(be.static.h_file, dtype=_np.float64)
            v = _np.zeros_like(h0)
            v[cells] = signs
            out = {}
            for tag, h in (("0", h0), ("+", h0 + delta * v), ("-", h0 - delta * v)):
                out[tag] = _np.asarray(
                    be.hvp(
                        cot,
                        {"thickness": v},
                        wrt=("thickness",),
                        fields={"thickness": h},
                        guess=seed0,
                    )["thickness"]
                )
            scale = max(float(_np.abs(out["0"]).max()), 1e-300)
            return float(_np.abs(out["+"] - out["-"]).max()) / scale, scale
        finally:
            be.close()

    # ---- locate a topology switch and a control, from geometry alone ----------
    be = FOBackend(root)
    be.static = _pin_mali_modes(be.static)  # clause 2: MALI's config, explicit
    try:
        st, p = be.static, be.static.params
        h0 = _np.asarray(st.h_file, dtype=_np.float64)
        bed = _np.asarray(st.bed_file, dtype=_np.float64)
        rho = dict(rho_ice=p["rho_ice"], rho_ocean=p["rho_ocean"])
        cm, _v, _e = mali_masks(
            st.adj, h0, bed, sea_level=st.sea_level, dynamic_thickness=st.dynamic_thickness, **rho
        )
        gl = _np.flatnonzero((_np.asarray(cm).astype(_np.int64) & MASK_GROUNDING_LINE) != 0)
        # phi is the nodal flotation value the area formula cuts on. A topology
        # switch is phi crossing zero at a node, so the switch cells are the ones
        # with the smallest |phi| — and `delta` is sized to carry them across.
        phi = p["rho_ice"] * h0 + p["rho_ocean"] * bed
        assert gl.size > 0, "no grounding-line cells — this fixture cannot switch topology"
        order = gl[_np.argsort(_np.abs(phi[gl]))]

        def _mask_key(hh: "np.ndarray | jax.Array") -> bytes:
            """The dynamic-extent part of the masks only.

            And the narrowing is the point, not a convenience.

            A whole-mask key rejects all 12 candidates, because it forbids exactly what the probe
            exists to do: crossing ``phi = 0`` IS flipping ``MASK_FLOATING`` (and with it
            ``MASK_GROUNDING_LINE``), because phi is the flotation function. Those bits should move
            — rank 1 is the mechanism under study.

            The confound to exclude is rank 2, the ``config_dynamic_thickness`` cell mask, because
            that is the one carrying a separate known 1.65x misprediction and it also drives the FEM
            cull (`fem.py` keys the triangle set on dynamic vertices). So the key covers the dynamic
            bit on cells and on vertices, and nothing else.

            Args:
                hh: The thickness.

            Returns:
                The key.
            """
            cc, vv, _ee = mali_masks(
                st.adj,
                hh,
                bed,
                sea_level=st.sea_level,
                dynamic_thickness=st.dynamic_thickness,
                **rho,
            )
            dyn_c = (_np.asarray(cc).astype(_np.int64) & MASK_DYNAMIC_ICE) != 0
            dyn_v = (_np.asarray(vv).astype(_np.int64) & MASK_DYNAMIC_ICE) != 0
            return dyn_c.tobytes() + dyn_v.tobytes()

        key0 = _mask_key(h0)

        # The probe is searched for, not assumed. `delta` is metres of ICE sized to carry phi across
        # zero, and the dynamic threshold is 10 m — so the natural probe (the three smallest-|phi|
        # GL cells, delta = 14.13 m) flips a mask, which makes it a re-measurement of rank 2's
        # cell-mask staircase (a known 1.65x) under the label of the area fraction's second-order
        # kink (it reads ratio 9.117).
        #
        # So the selection walks candidates in order of |phi| and takes the first (cell, delta) pair
        # that both crosses zero and leaves every cell and vertex mask bitwise unchanged at +-delta.
        # The filtered set is reported, never silently dropped: the rejected cells are exactly the
        # ones nearest the dynamic threshold, which is physics this row cannot see.
        rejected = []
        switch = control = sw_signs = ct_signs = None
        delta = 0.0
        for cand in order[:12]:
            d_try = float(1.5 * abs(phi[cand]) / p["rho_ice"])
            s_try = -_np.sign(phi[cand])
            v_try = _np.zeros_like(h0)
            v_try[cand] = s_try
            if not all(_mask_key(h0 + s * d_try * v_try) == key0 for s in (1.0, -1.0)):
                rejected.append((int(cand), d_try, "flips a mask"))
                continue
            far = gl[_np.abs(phi[gl]) > 4.0 * p["rho_ice"] * d_try]
            far = far[far != cand]
            if far.size < 1:
                rejected.append((int(cand), d_try, "no no-switch control at this delta"))
                continue
            ct = far[:1]
            v_ct = _np.zeros_like(h0)
            v_ct[ct] = -_np.sign(phi[ct])
            if not all(_mask_key(h0 + s * d_try * v_ct) == key0 for s in (1.0, -1.0)):
                rejected.append((int(cand), d_try, "control arm flips a mask"))
                continue
            switch, sw_signs = _np.array([cand]), _np.array([s_try])
            control, ct_signs = ct, -_np.sign(phi[ct])
            delta = d_try
            break
        assert (
            switch is not None
            and control is not None
            and sw_signs is not None
            and ct_signs is not None
        ), (
            f"no mask-stable topology-switch probe exists on this fixture: all "
            f"{len(rejected)} candidates were rejected {rejected}. Every crossing here "
            "is entangled with the cell-mask threshold, which is itself a finding — the "
            "two staircases are not separable on this geometry and the kink question "
            "needs a fixture where they are"
        )
        dphi = p["rho_ice"] * delta
        crossed = int((_np.sign(phi[switch]) != _np.sign(phi[switch] + sw_signs * dphi)).sum())
        not_crossed = int(
            (_np.sign(phi[control]) != _np.sign(phi[control] + ct_signs * dphi)).sum()
        )
        vsw = _np.zeros_like(h0)
        vsw[switch] = sw_signs
        vct = _np.zeros_like(h0)
        vct[control] = ct_signs
        masks_stable = all(
            _mask_key(h0 + s * delta * v) == key0 for v in (vsw, vct) for s in (1.0, -1.0)
        )
        print(
            f"\nkink probe selection: switch cell {switch.tolist()} at delta "
            f"{delta:.4f} m, control {control.tolist()}; {len(rejected)} candidate(s) "
            f"REJECTED (filtered probes are findings): {rejected}"
        )
    finally:
        be.close()
    # The injection landed: the probe really crosses and the control really does not. Read before
    # any verdict below.
    assert crossed == switch.size, (
        f"only {crossed} of {switch.size} probe cells cross phi = 0 at delta = "
        f"{delta:.4f} m — the 'switch' arm is not switching, so its number is not a "
        "measurement of the kink"
    )
    assert not_crossed == 0, (
        f"{not_crossed} of the CONTROL cells cross phi = 0 too, so the control is not a "
        "no-switch arm and the ratio below compares two switches"
    )
    assert masks_stable, (
        f"the probe (delta = {delta:.4f} m of ice) moves the DYNAMIC-extent mask, so "
        "this row would measure rank 2's cell-mask staircase — a known 1.65x — "
        "rather than the area fraction's second-order kink. (Flotation bits moving is "
        "EXPECTED and is not what this key covers — see _mask_key.)"
    )

    j_sw_area, s_sw = probe("area", switch, sw_signs, delta)
    j_ct_area, s_ct = probe("area", control, ct_signs, delta)
    j_sw_hard, _ = probe("hard", switch, sw_signs, delta)

    ratio = j_sw_area / max(j_ct_area, 1e-300)
    # A sharper, derived statistic — reported, never gated, because it was formed
    # after the measurement and gating on it would be renegotiating the criterion.
    # The hard kernel is blind to the flotation geometry, so whatever it reads at this
    # probe is state variation both kernels see. The excess is what the smoothing adds,
    # i.e. the kink's own contribution.
    excess = j_sw_area - j_sw_hard

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_area_fraction_second_order_kink.npz"),
        switch_cells=switch,
        control_cells=control,
        delta=np.array([delta]),
        jump_area_switch=np.array([j_sw_area]),
        jump_area_control=np.array([j_ct_area]),
        jump_hard_switch=np.array([j_sw_hard]),
        hvp_scale=np.array([s_sw, s_ct]),
        ratio=np.array([ratio]),
        excess_over_hard=np.array([excess]),
    )
    print(
        f"\narea-fraction d2 kink at a GL topology switch (delta {delta:.4f} m of ice, "
        f"{switch.size} switch cells / {control.size} control cells):\n"
        f"  area  mode: switch jump {j_sw_area:.4e}  control jump {j_ct_area:.4e}  "
        f"ratio {ratio:.3f}\n"
        f"  hard  mode: switch jump {j_sw_hard:.4e} — the BLIND kernel, "
        f"{j_sw_hard / max(j_sw_area, 1e-300):.2f}x the area mode's\n"
        f"  DERIVED (reported, not gated): area-minus-hard excess {excess:.4e}, "
        f"which is {excess / max(j_ct_area, 1e-300):.3f}x the no-switch control — so the "
        f"kink's OWN contribution sits {'BELOW' if excess < j_ct_area else 'ABOVE'} "
        "ordinary state variation at this probe"
    )
    # The mode control: hard jumps less than area (measured 1.2895 against 5.5862).
    #
    # The structure is the gradient's blindness, restated at second order. The hard kernel's per-QP
    # boolean contributes exactly zero derivative (that is what makes it a staircase), so its HVP
    # does not see the flotation crossing at all and registers only ordinary state variation. The
    # area kernel does see the geometry, so it is the one that carries a real second-derivative
    # kink. Hard must therefore jump less, and by a clear margin — a hard arm that matched area
    # would mean the boolean is somehow leaking curvature, which would contradict the gradient-side
    # blindness `test_fo_glp_staircase.py` measures.
    assert j_sw_hard < j_sw_area, (
        f"the HARD kernel's HVP jump ({j_sw_hard:.4e}) is NOT smaller than the AREA "
        f"kernel's ({j_sw_area:.4e}) at the same probe. Hard is BLIND to the flotation "
        "geometry by construction, so it cannot carry the crossing's curvature — this "
        "ordering failing means either the boolean is leaking a derivative or the area "
        "kernel is not actually smoothing the cut"
    )
    # The premise, pinned. The claim under test is `grounded_area_fraction`'s own:
    # the d2 kink is a measure-zero transition, so an HVP crossing it should not be
    # dominated by the crossing. "Material" is defined before the number: the switch
    # jump must not exceed the no-switch control's by more than an order of magnitude.
    # If it does, the kink is material and the docstring's "a spline legitimately
    # enters at second order" becomes work, not a note.
    assert ratio <= 10.0, (
        f"the HVP's jump across a topology switch is {ratio:.2f}x the no-switch "
        f"control's ({j_sw_area:.4e} vs {j_ct_area:.4e}). The area fraction's "
        "second-order kink IS MATERIAL to the HVP at a grounding-line step, so "
        "extent.grounded_area_fraction's 'measure-zero transition' note is not a "
        "sufficient disposition: the C1 construction it names (a spline across the "
        "branch switch, at SECOND order only) is now WORK. Note the constraint — no "
        "custom differentiation rule inside the assembly, so a construction needing "
        "one is a DECLARED VARIANT with that consequence stated"
    )


# ---------------------------------------------------------------------------
# The twin's fixture precondition, bought before the 2,250 solves
# ---------------------------------------------------------------------------
# The twin's identifiability floors: the perturbation's least velocity response, the speed below
# which a cell is not identifiable, and the fewest identifiable cells that pose a twin.
_SENSITIVITY_FLOOR = 1e-3  # rel L2 |du| for the theta_true perturbation
_SPEED_FLOOR = 10.0  # m/yr — the identifiable-set floor
_MIN_IDENTIFIABLE = 30  # fewer is too small to pose a meaningful twin
# The scale sweep, and it is the row's whole content rather than a refinement. Measured: a single
# 20 % joint perturbation "passes" the precondition by 7657x (rel|du| 7.657, max|du| 7.09e+03 m/yr
# against a 456 m/yr max speed) while flipping 8 dynamic-mask cells — so it passes by contaminating
# itself with the cell-mask staircase, which is the one thing a sensitivity measurement must not do.
# A precondition satisfied only where masks flip does not answer the question the twin asks. So the
# scales are swept and the verdict is read at the largest flip-free one.
_PERT_FRACS = (0.001, 0.002, 0.005, 0.01, 0.05, 0.10, 0.20)
# The tightest flotation margin over the identifiable set, measured (below). It is
# what makes the flip census a property of the fixture rather than of the sweep.
_FLOTATION_MARGIN_MAX_FRAC = 0.02  # the witness reads 0.0003 (cell 1773)


def test_the_bed_H_twin_preconditions_hold_on_humboldt(fo: dict) -> None:
    """Item 6's precondition, asserted before any of its ~2,250 solve-equivalents.

    The FO (bed, H) twin's contract states the preconditions rather than spending against them: "the
    (bed, H) perturbation must move u by rel L2 > 1e-3, and the perturbed set must be the measured
    identifiable set (speed > 10 m/yr)". The rule is priced: 805 solves went into a dome twin where
    mu was not identifiable (a 20 % grounded-mu perturbation moves u by rel L2 **3.5e-6** on the
    frozen-bed dome).

    So this row costs 2 solves and gates ~2,250. It is the cheapest possible discriminator for the
    most expensive item.

    The constants are the twin's own, not new ones: the 1e-3 sensitivity floor, the 10 m/yr speed
    floor and the >= 30-cell minimum all come from `test_twin_recovery.py` (`_SENSITIVITY_FLOOR`,
    `_SPEED_FLOOR`, its 30-cell assert). Inventing a threshold here would let the precondition pass
    a fixture the twin itself would refuse — the instrument has to share the criterion it is
    screening for.

    The amplitude is swept, and the contract is read at the smallest scale — the conservative
    reading, so passing means the fixture conditions the inversion even at tiny amplitude. A single
    20 % joint perturbation (the twin's mu scale, carried over unexamined) "passes" by **7657x**:
    rel|du| **7.657** with max|du| **7.09e+03 m/yr** against a maximum speed of **456 m/yr** — a
    perturbation that has moved the solution by an order of magnitude is not evidence about a twin's
    starting point. One seed fixes the direction and only the amplitude varies, so the sweep is a
    scaling curve (monotonicity asserted) rather than seven unrelated draws.

    The flip census is reported, not required to be zero. The precondition is exactly two clauses,
    and neither mentions the dynamic mask; a zero-flip requirement refuses the fixture at every
    swept amplitude (measured), and encoding where a divergence lives is the same act as widening a
    band and more dangerous, because a positive falsifiable claim reads as rigour. A twin is not an
    FD gate — it runs a real optimization over finite steps through regeneration, which the
    transient integration already gates at 6 flips.

    What the flips actually are, localised rather than filtered, and it is not the 10 m dynamic
    threshold: humboldt carries marginally grounded cells inside the identifiable set. The tightest
    is cell **1773** — H **408.89 m** against a flotation thickness of **408.75 m** at bed
    **-361.84 m**, a margin of **0.14 m** or **0.03 %**. Thinning past such a cell flips
    `MASK_FLOATING`; where the cell is also margin with an ice-free marine neighbour the **0.95x
    demotion channel** (`mali_masks`) then clears `MASK_DYNAMIC_ICE`.

    The first cell to flip is not the tightest one, and the distinction is worth keeping because it
    is easy to state backwards: cell **883** (margin 1.38 m, **0.56 %**) flips at frac 0.005 while
    1773 waits until 0.01, because whether a cell crosses depends on `margin / (frac * |shape| * H)`
    — the local perturbation amplitude, not the margin alone. The assertion below pins the tightest
    margin, which is the fixture property; the flip order is a property of the draw.

    Two counterfactuals pin the channel: a bed-only perturbation of the same shape flips nothing at
    any swept amplitude, and an H-only perturbation reproduces the full flip set exactly (measured
    at frac 0.005 and 0.01). So this is a thickness crossing of flotation, not a bed crossing and
    not a dynamic-thickness crossing. That is real scope for item 6: with margins of 0.03-0.56 %,
    the twin exercises FEM regeneration from its first iterations.

    Why a fraction of local thickness for BED, stated because it is the one scale with no precedent
    to inherit: bed passes through zero, so a multiplicative bed perturbation is scale-free
    precisely where flotation is decided (rho_i h + rho_w b ~ 0) and would be meaninglessly small
    there. A fraction of the local ice thickness is the same physical scale flotation itself
    compares against.

    Why (bed, H) and why Humboldt, physically: no multi-parameter twin recovery has run on a fixture
    with grounded marine margins. The MISMIP+ twin is joint (mu, thickness), and MISMIP+'s front
    floats uniformly — **0 of 13** MovingTop-inconsistent extension targets — so the coupling
    mechanism cannot exist there at all. humboldt carries **15 of 36**, and it is where the
    extension routes thickness to the source while bed's derivative stays at the target, which is
    the live question: do the two controls' updates fight?

    The perturbation is joint, and that is the point rather than a detail: a precondition measured
    on bed alone or H alone would not screen the twin that is actually priced, and ("muFriction",
    "thickness") and ("stiffnessFactor", "thickness") are both EXACT on humboldt while
    ("bedTopography", "thickness") reads 3.24x. The pair that matters is the pair the deliverable
    runs.

    What a failure here would mean, stated in advance so the verdict is not renegotiated: rel |du|
    below 1e-3 means humboldt cannot condition a joint (bed, H) inversion at this perturbation
    scale, and item 6 is REFUSED on this fixture rather than run and reported as a null result. That
    is a finding, and a cheap one.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    from jaxmali.parameterizations.extent import MASK_FLOATING

    be = fo["backend"]
    theta0 = be.theta(None)
    h0 = np.asarray(theta0["thickness"], dtype=np.float64)
    bed0 = np.asarray(theta0["bedTopography"], dtype=np.float64)
    st = be.static
    _keep, cell_m, _sel = be.edge_semantics(theta0)
    grounded = (np.asarray(cell_m).astype(np.int64) & MASK_FLOATING) == 0

    # The base solve is the module fixture's — already paid, so this row's own marginal cost is the
    # one perturbed solve (the fixture banked u0 at this theta and it is not re-derived here).
    u0 = np.asarray(fo["u0"])

    # The measured identifiable set: grounded cells that actually move. Speed at a cell is the max
    # |u_edge| over its incident edges — the twin's own definition (test_twin_recovery.py's
    # identifiable set), on the file edge dimension the backend returns.
    coe = np.asarray(st.topo.cells_on_edge).astype(np.int64)
    n_cells = h0.size
    speed_pad = np.zeros(n_cells + 1)
    np.maximum.at(speed_pad, np.clip(coe[:, 0], 0, n_cells), np.abs(u0))
    np.maximum.at(speed_pad, np.clip(coe[:, 1], 0, n_cells), np.abs(u0))
    speed = speed_pad[:n_cells]
    identifiable = grounded & (speed > _SPEED_FLOOR)
    n_live = int(identifiable.sum())

    # The joint perturbation, supported on that set and nowhere else. The shape is
    # fixed once (one seed) and only its amplitude is swept, so every scale probes
    # the same direction and the sweep is a scaling curve rather than five
    # unrelated draws. Multiplicative in H (positive by construction); for bed,
    # a fraction of the local ICE thickness rather than of bed itself, because bed
    # passes through zero and a fractional bed perturbation is scale-free exactly
    # where flotation is decided.
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE

    rng = np.random.default_rng(20260821)
    shape_h = np.where(identifiable, rng.standard_normal(h0.shape), 0.0)
    shape_b = np.where(identifiable, rng.standard_normal(h0.shape), 0.0)
    dyn0 = (np.asarray(cell_m).astype(np.int64) & MASK_DYNAMIC_ICE) != 0

    # The flotation margin over the perturbed support — the census that explains
    # the flip counts below, and it costs nothing. Flotation is
    # `rho_i H + rho_w min(bed - sl, 0) > 0`, so the thickness at which a grounded
    # cell floats is `H_float = -rho_w min(bed - sl, 0) / rho_i`, and the margin
    # `(H - H_float)/H` is the fractional thinning that would cross it.
    rho_i, rho_o = st.params["rho_ice"], st.params["rho_ocean"]
    h_float = -rho_o * np.minimum(bed0 - st.sea_level, 0.0) / rho_i
    with np.errstate(divide="ignore", invalid="ignore"):
        margin_frac = np.where(h0 > 0.0, (h0 - h_float) / h0, np.inf)
    cand = identifiable & (margin_frac > 0.0) & np.isfinite(margin_frac)
    tightest = int(np.flatnonzero(cand)[np.argmin(margin_frac[cand])]) if cand.any() else -1
    tightest_frac = float(margin_frac[tightest]) if tightest >= 0 else float("nan")

    sweep = []
    for frac in _PERT_FRACS:
        h_p = h0 * np.exp(frac * shape_h)
        bed_p = bed0 + frac * shape_b * h0
        cm1 = be.edge_semantics(
            {**theta0, "thickness": jnp.asarray(h_p), "bedTopography": jnp.asarray(bed_p)}
        )[1]
        f = int((((np.asarray(cm1).astype(np.int64) & MASK_DYNAMIC_ICE) != 0) != dyn0).sum())
        u_p = np.asarray(be.solve({"thickness": h_p, "bedTopography": bed_p}))
        sweep.append(
            dict(
                frac=float(frac),
                flips=f,
                rel_du=float(np.linalg.norm(u_p - u0) / max(np.linalg.norm(u0), 1e-300)),
                max_du=float(np.abs(u_p - u0).max()),
            )
        )

    # The contract is read at the smallest scale — the most conservative reading, so passing means
    # the fixture conditions the inversion even at tiny amplitude. The flip census is reported, not
    # required to be zero, and the reason: the precondition is exactly two clauses — "the (bed, H)
    # perturbation must move u by rel L2 > 1e-3, and the perturbed set must be the measured
    # identifiable set (speed > 10 m/yr)" — and neither mentions the mask. A zero-flip requirement
    # is an expectation the contract does not carry, and adding one here would refuse a viable
    # fixture: a twin is not an FD gate, it runs a real optimization over finite steps through
    # regeneration, which the transient integration already gates at 6 flips. Encoding where a
    # divergence lives is the same act as widening a band, and more dangerous because it reads as
    # rigour.
    flip_free = [r for r in sweep if r["flips"] == 0]
    filtered = [r for r in sweep if r["flips"] > 0]
    smallest = min(sweep, key=lambda r: r["frac"])
    sens = smallest["rel_du"]
    flips = smallest["flips"]

    _artifact(
        "fo_bed_H_twin_precondition.npz",
        h0=h0,
        bed0=bed0,
        u0=u0,
        shape_h=shape_h,
        shape_b=shape_b,
        sweep_frac=np.array([r["frac"] for r in sweep]),
        sweep_flips=np.array([r["flips"] for r in sweep]),
        sweep_rel_du=np.array([r["rel_du"] for r in sweep]),
        sweep_max_du=np.array([r["max_du"] for r in sweep]),
        contract_frac=np.array([smallest["frac"]]),
        n_flip_free=np.array([len(flip_free)]),
        n_flipping=np.array([len(filtered)]),
        h_float=h_float,
        margin_frac=margin_frac,
        tightest_cell=np.array([tightest]),
        tightest_margin_frac=np.array([tightest_frac]),
        speed=speed,
        grounded=grounded,
        identifiable=identifiable,
        sens=np.array([sens]),
        n_identifiable=np.array([n_live]),
        n_grounded=np.array([int(grounded.sum())]),
        mask_flips=np.array([flips]),
        speed_floor=np.array([_SPEED_FLOOR]),
        sensitivity_floor=np.array([_SENSITIVITY_FLOOR]),
    )
    print(
        f"\nITEM 6 (bed, H) twin PRECONDITION [{_BUNDLE}]:\n"
        f"  identifiable set {n_live} of {int(grounded.sum())} non-floating cells "
        f"(speed > {_SPEED_FLOOR:.0f} m/yr); max speed {float(speed.max()):.1f} m/yr\n"
        f"  joint (bed, H) amplitude sweep, ONE fixed direction, {len(sweep)} solves:\n"
        + "\n".join(
            f"    frac {r['frac']:5.3f}   flips {r['flips']:3d}   rel|du| {r['rel_du']:.3e}"
            f"   max|du| {r['max_du']:.3e} m/yr"
            + ("   <- FILTERED (mask flips)" if r["flips"] else "")
            for r in sweep
        )
        + f"\n  flip census: {len(flip_free)} of {len(sweep)} scales are flip-free; "
        f"{len(filtered)} flip the dynamic mask (REPORTED, not required to be 0 —\n"
        f"    The contract does not mention the mask, and a twin runs THROUGH "
        f"regeneration by design)\n"
        f"  FLIP CHANNEL LOCALISED, and it is NOT the 10 m dynamic threshold: the "
        f"tightest flotation margin on the\n"
        f"    perturbed support is cell {tightest} at {100 * tightest_frac:.2f} % "
        f"(H {h0[tightest]:.2f} m vs H_float {h_float[tightest]:.2f} m, bed "
        f"{bed0[tightest]:.2f} m).\n"
        f"    Thinning past it flips MASK_FLOATING, and the 0.95x DEMOTION channel "
        f"(extent.py:423-427) then clears\n"
        f"    MASK_DYNAMIC_ICE. A bed-only perturbation of the same shape flips "
        f"NOTHING at any swept scale.\n"
        f"  CONTRACT read at the smallest scale (frac {smallest['frac']:.3f}): "
        f"rel|du| {sens:.3e} vs floor {_SENSITIVITY_FLOOR:.0e}"
    )

    assert n_live >= _MIN_IDENTIFIABLE, (
        f"only {n_live} grounded cells exceed {_SPEED_FLOOR:.0f} m/yr — too small to "
        f"pose a meaningful twin (the twin's own floor is {_MIN_IDENTIFIABLE}). A "
        "perturbation the data cannot see makes the recovery criterion unpassable BY "
        "CONSTRUCTION, which is the dome record"
    )
    # The localisation is asserted, so the fact is pinned rather than left in prose (a divergence is
    # investigated to a localised cause, and the cause here is a fixture property item 6's
    # implementer needs).
    assert tightest >= 0 and tightest_frac < _FLOTATION_MARGIN_MAX_FRAC, (
        f"the tightest flotation margin over the identifiable set is cell {tightest} "
        f"at {100 * tightest_frac:.2f} %, above the recorded "
        f"{100 * _FLOTATION_MARGIN_MAX_FRAC:.0f} %. The measured explanation for this "
        "row's flip counts is that humboldt carries a marginally-grounded cell INSIDE "
        "the perturbed support; if that is no longer true, the flip census below has a "
        "different cause and must be re-localised rather than re-cited"
    )
    assert sens > _SENSITIVITY_FLOOR, (
        f"the SMALLEST swept joint (bed, H) perturbation (frac "
        f"{smallest['frac']:.3f}) on the identifiable set moves u by rel L2 "
        f"{sens:.3e}, below the twin's own {_SENSITIVITY_FLOOR:.0e} floor. humboldt "
        "cannot condition a joint (bed, H) inversion at this scale, so ITEM 6 is "
        "REFUSED ON THIS FIXTURE rather than run for ~2,250 solve-equivalents and "
        "reported as a null result. The dome twin spent 805 solves before this check "
        "existed"
    )
    # The sweep must be monotone in amplitude or it is not a scaling curve, and a
    # non-monotone response would mean the smallest scale is not the conservative
    # reading the contract is taken at.
    rels = [r["rel_du"] for r in sweep]
    assert rels == sorted(rels), (
        f"rel|du| is not monotone in amplitude ({[f'{r:.2e}' for r in rels]}), so the "
        "sweep is not a scaling curve along one direction and reading the contract at "
        "the smallest scale is not the conservative choice it is claimed to be"
    )
    print(
        f"  VERDICT: preconditions HOLD — ITEM 6 is fixture-viable on {_BUNDLE} "
        f"({n_live} identifiable cells; rel|du| {sens / _SENSITIVITY_FLOOR:.0f}x the "
        f"floor at the SMALLEST amplitude swept). SCOPE FOR ITEM 6: the twin crosses "
        f"flotation at cell {tightest} within {100 * tightest_frac:.2f} % of thickness, "
        f"so it exercises FEM regeneration from its first iterations — the "
        f"6-flip coverage is the relevant receipt, not an FD gate's flip-free window"
    )


# Item 4 / rank 4: the characterization probe, scoped by a free sweep. Amplitudes are one-sided
# positive on the currently-selected source cells: thickening them raises `lowerSurface + H` so a
# runner-up overtakes.
_ARGMIN: dict = dict(
    blind_eps=1.0,  # 0 argmin flips — the zero point
    cross_eps=(10.0, 20.0),  # 5 flips each, and clean: 0 mask flips, 0 flotation
    min_cross_flips=5,
    n_draws=512,
    # The asserted statistic is a vector norm, for the reason `test_fo_mask_staircase.py` measured
    # and recorded: `realised / predicted` is a quotient of two linear functionals of the cotangent,
    # so it is Cauchy-like and its max over draws is unbounded regardless of the kernel. Measured
    # here on the blind probe, which flips nothing: median 0.999827 but p05/p95 [0.813, 1.124]. So
    # the draws are reported as context and the assertion is on
    #     M = ||v_realised - eps*v_an|| / ||eps*v_an||
    # which is objective-free and bounded. (The max ratio against 5e-3 fails on a correct
    # measurement.)
    blind_M=5.0e-2,
    min_cross_M=1.0e-1,
    min_separation=3.0,
    # The cell dropped from the direction's support, and why — see the docstring.
    excluded_source=950,
)


def test_the_extension_argmin_mispredicts_a_coherent_source_switch(fo: dict) -> None:
    """Item 4's characterization: rank 4, on the only fixture that can carry it.

    The classification is settled and is not re-argued here (``thresholds.py``'s
    ``marine_extension_source_argmin``): BLINDNESS, by source read. Our ``marine_extension_map``
    reproduces ``Interface_velocity_solver.cpp:1189-1234`` term for term, so there is no
    discretization difference; FO-side FD is 1.000000, so there is no consistency defect; and
    ``extended_margin_fields`` is in the traced graph, so it is not unreachable. The adjoint is
    exact for a forward that makes a hard integer choice of which neighbour supplies the scaffold
    column.

    The instrument is the standing blindness pattern, and every one of its clauses is bought by a
    measurement rather than assumed:

    * **This fixture, because it is the only one.** On four of five staged bundles every
      multi-eligible target is an exact tie
      (``test_fem_construction.py::test_the_extension_argmin_is_degenerate_everywhere_but_humboldt``),
      so the argmin cannot be crossed at all there. humboldt's gaps are median 18.94 m, minimum
      0.1316 m.
    * **ε above the flip scale.** The minimum gap is 0.1316 m, so ε = 1 m is already above it in
      principle and yet flips nothing — because a flip needs the perturbation to close a specific
      target's own gap. The swept amplitudes are what actually move it.
    * **A coherent direction**, one-sided and positive: +1 on the currently-selected source cells,
      which raises their ``lowerSurface + H`` so runners-up overtake. Amplitude is swept; the
      direction is fixed.
    * **The realised objective as oracle**, not a second derivative estimate. The statistic is
      ``realised / predicted`` = the fraction of the predicted change that actually happened, which
      is the bounded orientation ``test_fo_glp_staircase.py`` settled on.
    * **The distribution, not one draw** — and it is free, because both arms are linear in the
      cotangent: ``realised = <cot, u(θ+εd) - u(θ)>`` and ``predicted = ε <cot, du/dθ·d>``, so 512
      draws cost zero extra solves.

    Two sets of filtered probes, reported rather than dropped (the discarded probes are exactly the
    ones most likely to carry physics the gate cannot see), and both were found by the free sweep:

    1. **The negative direction is contaminated at every amplitude.** Thinning the sources flips the
       dynamic mask and flotation immediately (at −5 m: 6 argmin flips but also 3 mask and 3
       flotation flips; at −50 m: 13 and 14). So the probe is necessarily one-sided, and that is a
       property of the physics — thinning marginal ice crosses ranks 1 and 2 before it crosses rank
       4 — not a convenience.
    2. **ε ≥ 50 m buys more flips and loses cleanliness**: 15 flips at +50 but 1 dynamic-mask flip
       and a 2-cell change in the target set itself. The clean window is +10 to +20 m, where 5
       targets switch source with **0** mask flips, **0** flotation flips and **0** target-set
       change — asserted below, so a fixture drift cannot silently let rank 1 or rank 2 into this
       measurement.

    And one cell is excluded from the direction's support, named: source cell 950 (H 290.44 m, bed
    −260.35 m, floating) grounds when thickened, flipping flotation on its own. Dropping it leaves
    19 of 20 source cells and removes the contamination entirely — which is why the clean window
    exists at all.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    from jaxmali.parameterizations import extent as E

    be, exp = fo["backend"], _ARGMIN
    st = be.static
    theta0 = be.theta(None)
    h0 = np.asarray(theta0["thickness"], dtype=np.float64)
    bed = np.asarray(theta0["bedTopography"], dtype=np.float64)
    rho = dict(rho_ice=st.params["rho_ice"], rho_ocean=st.params["rho_ocean"])

    def masks(h: "np.ndarray | jax.Array") -> "np.ndarray":
        return np.asarray(
            E.mali_masks(
                st.adj,
                h,
                bed,
                sea_level=st.sea_level,
                dynamic_thickness=st.dynamic_thickness,
                **rho,
            )[0]
        ).astype(np.int64)

    cm0 = masks(h0)
    dyn0 = (cm0 & E.MASK_DYNAMIC_ICE) != 0
    flo0 = (cm0 & E.MASK_FLOATING) != 0
    ext0 = E.marine_extension_map(st.adj, h0, bed, cm0, sea_level=st.sea_level, **rho)
    src0 = dict(zip(ext0.target.tolist(), ext0.source.tolist()))
    srcs = np.unique(ext0.source)
    keep_src = np.array([c for c in srcs if int(c) != exp["excluded_source"]])
    d = np.zeros_like(h0)
    d[keep_src] = 1.0

    def census(eps: float) -> dict:
        hp = h0 + eps * d
        cmp_ = masks(hp)
        ep = E.marine_extension_map(st.adj, hp, bed, cmp_, sea_level=st.sea_level, **rho)
        sp = dict(zip(ep.target.tolist(), ep.source.tolist()))
        common = set(src0) & set(sp)
        return dict(
            argmin_flips=sum(1 for t in common if src0[t] != sp[t]),
            dyn_flips=int((((cmp_ & E.MASK_DYNAMIC_ICE) != 0) != dyn0).sum()),
            flot_flips=int((((cmp_ & E.MASK_FLOATING) != 0) != flo0).sum()),
            target_set_change=len(set(src0) ^ set(sp)),
        )

    u0 = np.asarray(fo["u0"])
    v_an = np.asarray(be.tangent({"thickness": d}, fields={"thickness": h0}))

    rows = {}
    for name, eps in [("blind", exp["blind_eps"])] + [
        (f"cross_{e:g}", e) for e in exp["cross_eps"]
    ]:
        c = census(eps)
        u_p = np.asarray(be.solve({"thickness": h0 + eps * d}))
        rows[name] = dict(eps=float(eps), v_realised=(u_p - u0), **c)

    rng = np.random.default_rng(20260821)
    cots = rng.standard_normal((exp["n_draws"], u0.size))
    for name, r in rows.items():
        realised = cots @ r["v_realised"]
        predicted = r["eps"] * (cots @ v_an)
        with np.errstate(divide="ignore", invalid="ignore"):
            r["fraction"] = realised / predicted
        pred_vec = r["eps"] * v_an
        r["realised_norm"] = float(np.linalg.norm(r["v_realised"]))
        r["predicted_norm"] = float(np.linalg.norm(pred_vec))
        r["M"] = float(np.linalg.norm(r["v_realised"] - pred_vec) / np.linalg.norm(pred_vec))

    neg = {f"neg_{e:g}": census(-e) for e in exp["cross_eps"]}
    big = {f"pos_{e:g}": census(e) for e in (50.0, 100.0)}

    _artifact(
        "fo_argmin_characterization.npz",
        direction=d,
        excluded_source=np.array([exp["excluded_source"]]),
        n_source_cells=np.array([srcs.size]),
        n_direction_cells=np.array([keep_src.size]),
        v_an=v_an,
        u0=u0,
        cotangents=cots,
        **{f"{n}_{k}": np.asarray(v) for n, r in rows.items() for k, v in r.items()},
        **{
            f"filtered_{n}_{k}": np.array([v])
            for n, c in {**neg, **big}.items()
            for k, v in c.items()
        },
    )

    def q(a: "ArrayLike") -> str:
        a = np.asarray(a)
        a = a[np.isfinite(a)]
        return (
            f"med {np.median(a):.6f} [p05 {np.quantile(a, 0.05):.6f}, "
            f"p95 {np.quantile(a, 0.95):.6f}]"
        )

    print(
        f"\nITEM 4 argmin CHARACTERIZATION [{_BUNDLE}] — one-sided +d on {keep_src.size} of "
        f"{srcs.size} source cells (cell {exp['excluded_source']} excluded: it grounds when "
        f"thickened)"
    )
    for name, r in rows.items():
        print(
            f"  {name:10s} eps {r['eps']:+6.1f} m  argmin flips {r['argmin_flips']:2d}  "
            f"dyn {r['dyn_flips']:2d}  flot {r['flot_flips']:2d}  tgtchg "
            f"{r['target_set_change']:2d}   M {r['M']:.6e}   realised/predicted "
            f"{q(r['fraction'])}"
        )
    print("  FILTERED PROBES, reported not dropped:")
    for n, c in {**neg, **big}.items():
        why = "dyn/flot contamination" if c["dyn_flips"] or c["flot_flips"] else "clean"
        print(
            f"    {n:10s} argmin {c['argmin_flips']:2d}  dyn {c['dyn_flips']:2d}  "
            f"flot {c['flot_flips']:2d}  tgtchg {c['target_set_change']:2d}   <- {why}"
        )

    # ---- Coverage, asserted: the probe crosses rank 4 and only rank 4 -------
    for name in [f"cross_{e:g}" for e in exp["cross_eps"]]:
        r = rows[name]
        assert r["argmin_flips"] >= exp["min_cross_flips"], (
            f"{name} flips only {r['argmin_flips']} source selections (need >= "
            f"{exp['min_cross_flips']}) — a single-target switch is a footnote, not the "
            "coherent crossing the threshold survey ranks this by"
        )
        assert r["dyn_flips"] == 0 and r["flot_flips"] == 0, (
            f"{name} also flips {r['dyn_flips']} dynamic-mask and {r['flot_flips']} "
            "flotation cells, so it is measuring rank 2 and/or rank 1 on top of "
            "rank 4 and the attribution is void. The free sweep found +10..+20 m clean; "
            "if it no longer is, re-scope the window before reading any number"
        )
        assert r["target_set_change"] == 0, (
            f"{name} changes the extension TARGET SET by {r['target_set_change']} cells "
            "— that is the membership threshold (MASK_ALBANY_MARGIN_NEIGHBOR) moving, a "
            "different mechanism from the source argmin this row characterizes"
        )
    assert rows["blind"]["argmin_flips"] == 0, (
        f"the blind probe flips {rows['blind']['argmin_flips']} selections, so it has no "
        "zero point and the crossing numbers have nothing to be compared against"
    )

    # ---- The zero point: no flip => realised == predicted, as FIELDS --------
    assert rows["blind"]["M"] <= exp["blind_M"], (
        f"the blind probe (0 argmin flips) reads M = {rows['blind']['M']:.3e}, outside "
        f"{exp['blind_M']:.0e}. With nothing flipping, the tangent-linear IS the "
        "realised change up to the one-sided step's O(eps) truncation, so this is an "
        "instrument defect and not a finding about the argmin"
    )

    # ---- The finding: the coherent switch is mispredicted -------------------
    for name in [f"cross_{e:g}" for e in exp["cross_eps"]]:
        r = rows[name]
        sep = r["M"] / max(rows["blind"]["M"], 1e-300)
        med = float(np.median(r["fraction"]))
        print(
            f"  {name}: M {r['M']:.6e} = {sep:.2f}x the blind floor; median realised "
            f"fraction {med:.6f}, i.e. {100 * (1.0 - med):.1f} % of the predicted change "
            "did NOT happen"
        )
        assert r["M"] >= exp["min_cross_M"], (
            f"{name}: M = {r['M']:.3e}, below {exp['min_cross_M']:.0e}. Then either the "
            "argmin switch does not move the objective materially on this fixture — in "
            "which case rank 4 is a FOOTNOTE and should be RE-TRIAGED as one, with this "
            "measurement as the receipt — or the probe is not reaching the extension. Do "
            "not record a misprediction that is not there"
        )
        assert sep >= exp["min_separation"], (
            f"{name}: M is only {sep:.2f}x the blind probe's floor "
            f"({rows['blind']['M']:.3e}), so this row cannot distinguish the argmin "
            "switch from its own one-sided truncation error. That separation is the "
            "coverage metric this gate is required to ASSERT rather than report"
        )


def test_a_COMPACT_covers_theta_state_pullback_is_the_meshs_BITWISE_where_the_mesh_never_merges(
    fo: dict,
) -> None:
    """The scatter-add merge, held as a row.

    The θ-state map gathers each cell's thickness and elevation to the nodes twice
    (`fo_state_fields`'s fields and `extrude_node_coords`'s z), so its pullback scatters two
    node-length cotangents back onto the cells, and XLA:CPU merges those two scatter-adds into one
    (XLA's HandleAdd, its update_concat_is_cheap test) iff their update rows total fewer than the
    cells — never at the mesh's length here, and on a compact worker's cover once 2 × cover <
    cells. The merge reassociates each cell's sum: θ̄ and the HVP moved on the production case at
    np = 16 while the forward and the tangent (gathers only) held.

    One jitted pullback, three spellings on the bundle's own state: the MESH-length map with the
    cotangent nonzero on a cover only; the cover's compact map with `fold_nodes` = the mesh's node
    count (the node index rows padded to ⌈cells / 2⌉, the outputs sliced back); and the negative
    control, the compact map without `fold_nodes` (`61466bcc`'s spelling), which must differ — so
    the row can fail on the defect it holds, and its premise (the mesh does not merge, the cover
    would) is asserted before either verdict.

    Args:
        fo: The module's warm FO backend at the bundle's state, with one adjoint.
    """
    from jaxmali.solver.fo.assembly import FOSweepFem, theta_state

    be = fo["backend"]
    theta = fo["theta"]
    grid, _ffields, fg = be.construct(theta)
    static = be.static
    names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
    # thickness reaches both merged pairs (the elevation is a function of it); every
    # entry the bundle's θ carries is live, as in production (`fo_state_fields` reads
    # each one, so a θ cut to thickness and bed hands it a None friction)
    live = tuple(i for i in range(len(names)) if theta.get(names[i]) is not None)
    assert live[:1] == (0,), live
    n_mesh = int(np.asarray(fg.node_cell).size)
    n_cells = int(np.asarray(static.h_file).size)
    assert 2 * n_mesh >= n_cells, (n_mesh, n_cells, "the mesh merges here: no premise to hold")
    conn = np.asarray(fg.conn)
    k = 1
    while np.unique(conn[: 2 * k].ravel()).size * 2 < n_cells and 2 * k <= conn.shape[0]:
        k *= 2
    cover = np.unique(conn[:k].ravel())
    assert 2 * cover.size < n_cells and cover.size > 64, (cover.size, n_cells)
    mesh_fg = FOSweepFem(
        node_cell=np.asarray(fg.node_cell),
        node_level=np.asarray(fg.node_level),
        node_real=None if fg.node_real is None else np.asarray(fg.node_real),
        conn=conn,
        dirichlet_nodes=np.asarray(fg.dirichlet_nodes),
        tri_cells=np.asarray(fg.tri_cells),
        tri_vertex=np.asarray(fg.tri_vertex),
        lateral_elems=np.asarray(fg.lateral_elems),
        lateral_sides=np.asarray(fg.lateral_sides),
    )
    dn = np.asarray(fg.dirichlet_nodes)
    compact_fg = mesh_fg._replace(
        node_cell=mesh_fg.node_cell[cover],
        node_level=mesh_fg.node_level[cover],
        node_real=None if mesh_fg.node_real is None else mesh_fg.node_real[cover],
        conn=np.searchsorted(cover, conn[:k]).astype(conn.dtype),
        dirichlet_nodes=np.searchsorted(cover, dn[np.isin(dn, cover)]).astype(dn.dtype),
    )
    rng = np.random.default_rng(20261030)
    ct = (
        rng.standard_normal(cover.size),
        rng.standard_normal(cover.size),
        rng.standard_normal((cover.size, 3)),
    )
    args = tuple(jnp.asarray(theta[names[i]]) for i in live)
    cm, sl = fo["cell_mask"], fo["sel"]

    def pullback(fgx: "FemGrid | FOSweepFem", fold: int | None, rows: int | None) -> list:
        sot = theta_state(static, grid, fgx, live, names, fold_nodes=fold)

        def out(*la: "jax.Array") -> tuple:
            (ff, coords, _ew, _lw), _aux = sot(cm, sl, None, *la)
            return ff["thickness"], ff["surface"], coords

        def run(*la: "jax.Array") -> tuple:
            _, vjp = jax.vjp(out, *la)
            if rows is None:
                lam = tuple(jnp.asarray(c) for c in ct)
            else:
                lam = (
                    jnp.zeros(rows).at[cover].set(ct[0]),
                    jnp.zeros(rows).at[cover].set(ct[1]),
                    jnp.zeros((rows, 3)).at[cover].set(ct[2]),
                )
            return vjp(lam)

        return [np.asarray(a) for a in jax.jit(run)(*args)]

    mesh = pullback(mesh_fg, None, n_mesh)
    d2p = pullback(compact_fg, n_mesh, None)
    nc = pullback(compact_fg, None, None)
    for name, a, b in zip([names[i] for i in live], mesh, d2p):
        assert np.array_equal(a, b), (
            f"{name}: the compact cover's pullback with fold_nodes is not the mesh's bitwise "
            f"({int((a != b).sum())} cells, max {np.abs(a - b).max():.3e})"
        )
    assert any(not np.array_equal(a, b) for a, b in zip(mesh, nc)), (
        "THE NEGATIVE CONTROL DID NOT FIRE: the compact map without fold_nodes reproduces the "
        "mesh's pullback, so this fixture does not reach the merge and the row holds nothing"
    )
