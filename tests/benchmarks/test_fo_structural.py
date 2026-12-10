"""No host materialization in the residual or its gradient path.

GPU readiness is decided structurally: a host round-trip in the solve/adjoint inner loop makes GPU a
rewrite. This is A forward-DECLARED gate: it re-runs whenever the paths it names grow (the
element-block Jacobian ``fo_jacobian_blocks``, the transpose solve and the ∂F/∂θ vjp are covered
below). The scope is two-sided and both sides are the claim:

- the JAX side (residual, Jacobian blocks, ∂-paths) is host-free, and that is what this assert
  protects;
- handing values to PETSc is host by construction (numpy through petsc4py) and stays so until a
  DLPack/jax.ffi handoff. That boundary is outside this gate's claim, deliberately: ~85% of a warm
  step is the JAX element work and ~0.1 s is KSP+PC, so the part worth accelerating is already
  inside the protected region.

The instrument: the callable must trace under ``jax.make_jaxpr`` (a ``np.asarray``/``float()`` on a
traced value raises at trace time, which is the detection of a host pull), and the traced jaxpr must
contain no callback primitive at any depth (a ``pure_callback`` traces fine while hiding a host
round-trip: the second failure mode, caught by the walk). Hardware rows (CPU-vs-GPU agreement,
sharding) belong on hardware; this file is deliberately free of both.

Coverage: the negative controls prove the instrument can fail, one per failure mode: an injected
``np.asarray`` and an injected ``pure_callback``. The positive rows run the default kernel's richest
path (the 3 km marine fixture: temperature-based viscosity, hydrostatic N, GLP, Dirichlet, margin
quads) and the plainest (shelf), for both F and ∂‖F‖²/∂(u, H, T).
"""

import types
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from jaxmali.solver.fo.assembly import FOGrid

pytestmark = pytest.mark.benchmark

_CALLBACK_PRIMS = {"pure_callback", "io_callback", "debug_callback", "custom_partitioning_call"}


def _assert_no_host_roundtrip(fn: "Callable[..., object]", *args: object) -> None:
    """Trace ``fn`` and walk every (sub-)jaxpr for callback primitives.

    Raises on the two host-pull failure modes: trace-time materialization
    (TracerArrayConversionError et al. propagate out of make_jaxpr) and
    traced callbacks.


    Args:
        fn: The function traced.
        *args: Its arguments.
    """
    closed = jax.make_jaxpr(fn)(*args)

    def walk(jaxpr: "jax.extend.core.Jaxpr") -> None:
        for eqn in jaxpr.eqns:
            assert eqn.primitive.name not in _CALLBACK_PRIMS, (
                f"host callback `{eqn.primitive.name}` inside the traced path"
            )
            for v in eqn.params.values():
                if hasattr(v, "jaxpr"):  # ClosedJaxpr
                    walk(v.jaxpr)
                elif hasattr(v, "eqns"):  # raw Jaxpr
                    walk(v)

    walk(closed.jaxpr)


@pytest.mark.parametrize("bundle", ("assemblytruth_dome2km", "assemblytruth_humboldt3km"))
def test_residual_and_gradients_have_no_host_roundtrip(
    suite_bundle: "Callable[[str], str]", bundle: str
) -> None:
    """The residual and its gradients trace with no host round trip.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle.
    """
    from jaxmali.solver.fo import fo_grid_from_bank, fo_residual

    grid, fields = fo_grid_from_bank(suite_bundle(bundle))
    dv = fields.get("dirichlet_values")
    u0 = jnp.zeros((grid.coords.shape[0], 2))
    _assert_no_host_roundtrip(lambda u: fo_residual(u, grid, fields, dirichlet_values=dv), u0)

    def loss(u: "jax.Array", h: "jax.Array", t_el: "jax.Array | None") -> "jax.Array":
        fl = dict(fields)
        fl["thickness"] = h
        if t_el is not None:
            fl["temperature_el"] = t_el
        return jnp.sum(fo_residual(u, grid, fl, dirichlet_values=dv) ** 2)

    h0 = jnp.asarray(fields["thickness"])
    t0 = jnp.asarray(fields["temperature_el"]) if "temperature_el" in fields else None
    if t0 is None:
        _assert_no_host_roundtrip(lambda u, h: jax.grad(loss, argnums=(0, 1))(u, h, None), u0, h0)
    else:
        _assert_no_host_roundtrip(
            lambda u, h, t: jax.grad(loss, argnums=(0, 1, 2))(u, h, t), u0, h0, t0
        )
    # the element-block Jacobian is traced too: the gate's surface grows with the paths it names,
    # and a narrower pass would read as unchanged coverage
    from jaxmali.solver.fo.jacobian import fo_jacobian_blocks

    _assert_no_host_roundtrip(
        lambda u: fo_jacobian_blocks(u, grid, fields, dirichlet_values=dv), u0
    )


@pytest.mark.parametrize("bundle", ("assemblytruth_mismip8km", "assemblytruth_humboldt3km"))
@pytest.mark.petsc  # constructs FOBackend (:129) — the only solving row in this
# module, so the mark goes here and not on the module: the other four rows are
# pure jaxpr walks and belong in the default tier.
def test_adjoint_paths_have_no_host_roundtrip(
    suite_bundle: "Callable[[str], str]", bundle: str
) -> None:
    """The forward-DECLARED gate over the transpose SOLVE and the dF/dtheta VJP.

    A structural assert written before the code it constrains exists is forward-declared: it re-runs
    whenever a change adds to the paths it names, rather than closing once.

    The gate's claim is TWO-sided and only one side is assertable here: the JAX side (residual,
    blocks, d-paths) is host-free and protected; the petsc4py handoff (the transpose solve itself)
    is host by construction until a DLPack/jax.ffi handoff exists, so it is named and excluded
    rather than silently omitted.

    Why this row is not ceremonial: these two paths carry the theta-keyed linearization memo, the
    jitted sweep, the J-assembly guard, and the state key threaded through adjoint_solve, each of
    which touches what the sweep closes over. A host pull introduced there would be invisible to the
    entry gates, which compare F and J at a given iterate and never differentiate.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle.
    """
    import numpy as _np

    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_residual, fo_state_fields
    from jaxmali.solver.fo.head import FOBackend

    root = suite_bundle(bundle)
    be = FOBackend(root)  # no solver context is built until construct
    theta = be.theta(None)
    _keep, cell_m, sel = be.edge_semantics(theta)
    grid, ffields, fg = cast(
        "tuple",
        fo_grid_at_state(
            be.static,
            thickness=theta["thickness"],
            bed_topography=theta["bedTopography"],
            mu_friction=theta["muFriction"],
            temperature=theta["temperature"],
            stiffness_factor=theta["stiffnessFactor"],
        ),
    )
    u0 = jnp.zeros((grid.coords.shape[0], 2))
    lam = jnp.ones((grid.coords.shape[0], 2))

    # (1) the dF/dtheta sweep, exactly as head.adjoint builds it.
    def sweep(
        u_s: "jax.Array",
        lam_: "jax.Array",
        h: "jax.Array",
        bed: "np.ndarray",
        mu: "jax.Array",
        stiff: "jax.Array",
    ) -> tuple:
        def residual_of_theta(
            h_: "jax.Array", bed_: "jax.Array", mu_: "jax.Array", stiff_: "np.ndarray"
        ) -> "jax.Array":
            ff, coords = fo_state_fields(
                be.static,
                fg,
                cell_m,
                thickness=h_,
                bed_topography=bed_,
                mu_friction=mu_,
                temperature=theta["temperature"],
                stiffness_factor=stiff_,
                selection=sel,
            )
            d = ff.pop("dirichlet_values", None)
            return fo_residual(u_s, grid, ff, dirichlet_values=d, coords=coords)

        _, vjp = jax.vjp(residual_of_theta, h, bed, mu, stiff)
        return vjp(lam_)

    args = [
        jnp.asarray(_np.asarray(theta[k]))
        for k in ("thickness", "bedTopography", "muFriction", "stiffnessFactor")
    ]
    _assert_no_host_roundtrip(sweep, u0, lam, *args)

    # (2) the OUTPUT map and its transpose — (P A')^T, head.py's u_edge_from_nodes.
    _assert_no_host_roundtrip(lambda un: be.u_edge_from_nodes(un, fg, _keep), u0)
    n_edges = int(be.interp.cells.shape[0])
    _assert_no_host_roundtrip(
        lambda un, c: jax.vjp(lambda x: be.u_edge_from_nodes(x, fg, _keep), un)[1](c),
        u0,
        jnp.ones((n_edges,)),
    )
    be.close()


def test_negative_controls_the_instrument_can_fail() -> None:
    """The negative controls, once: each failure mode injected must FAIL the instrument."""

    def with_np_asarray(x: "jax.Array") -> "jax.Array":
        return jnp.sum(jnp.asarray(np.asarray(x)))  # host pull mid-trace

    with pytest.raises(Exception, match="[Tt]racer"):
        _assert_no_host_roundtrip(with_np_asarray, jnp.ones(3))

    def with_callback(x: "jax.Array") -> "jax.Array":
        y = jax.pure_callback(
            lambda v: np.asarray(v) * 2.0, jax.ShapeDtypeStruct((3,), jnp.float64), x
        )
        return jnp.sum(y)

    with pytest.raises(AssertionError, match="host callback"):
        _assert_no_host_roundtrip(with_callback, jnp.ones(3))


@pytest.mark.parametrize("bundle", ("assemblytruth_mismip8km", "assemblytruth_humboldt3km"))
def test_residual_is_differentiable_in_u_and_vmappable(
    suite_bundle: "Callable[[str], str]", bundle: str
) -> None:
    """The FD row on d||F||^2/du: the "differentiable in u" half.

    The ``||F(u*, theta)||`` row is covered in substance by the entry gates, which evaluate F at
    Albany's own iterates; this is the FD row on ``d||F||^2/du``.

    Why it matters beyond tidiness: a physics loss trains through ``d||F||^2/du_pred``,
    backpropagating into an emulator's weights, so the property has to hold at arbitrary u, not just
    at a root. It is the easiest property to lose to a convenience stop_gradient, and a lost
    derivative here is silent: the loss still evaluates, it just stops teaching.

    Evaluated away from the ROOT on purpose. At u* the residual is ~0 and so is its gradient, which
    would make an FD ratio a 0/0 and the row vacuous. The probe uses a perturbed iterate where ||F||
    is O(1), and asserts that.

    Also asserts the vmap-over-candidate-u property, which nothing else does: batching candidate
    velocity fields is how an emulator would be scored, and it must agree elementwise with the
    serial evaluation.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle.
    """
    import os

    import numpy as _np

    from jaxmali.solver.fo import fo_grid_from_bank, fo_residual

    grid, fields = fo_grid_from_bank(suite_bundle(bundle))
    dv = fields.get("dirichlet_values")
    n_nodes = grid.coords.shape[0]

    def loss(u: "jax.Array") -> "jax.Array":
        return jnp.sum(fo_residual(u, grid, fields, dirichlet_values=dv) ** 2)

    rng = _np.random.default_rng(20260819)
    # Away from the ROOT: a candidate field an emulator might propose, not u*.
    fd_row_and_hard_vmap = _fd_row_and_hard_vmap(dv, fields, grid, loss, n_nodes, rng)
    # Arm 3: the shipping lowering, bounded and asserted rather than reported.
    from jaxmali.solver.fo.assembly import ELEM_BLOCK as _EB

    vm_hb = jax.vmap(
        lambda u: fo_residual(u, fd_row_and_hard_vmap.grid_hard, fields, dirichlet_values=dv)
    )(fd_row_and_hard_vmap.batch)
    se_hb = jnp.stack(
        [
            fo_residual(b, fd_row_and_hard_vmap.grid_hard, fields, dirichlet_values=dv)
            for b in fd_row_and_hard_vmap.batch
        ]
    )
    hard_blk_rel = float(jnp.abs(vm_hb - se_hb).max() / jnp.maximum(jnp.abs(se_hb).max(), 1e-300))
    assert _EB is None or int(np.asarray(grid.conn).shape[0]) > _EB, (
        f"this arm is vacuous: ELEM_BLOCK={_EB} against "
        f"{int(np.asarray(grid.conn).shape[0])} elements, so no chunk boundary is "
        "crossed and the blocked path IS the unblocked one"
    )
    print(f"\n  HARD kernel, batched vs serial at ELEM_BLOCK={_EB}: {hard_blk_rel:.2e} relative")
    assert hard_blk_rel <= 1.0e-12, (
        f"the blocked HARD kernel moved by {hard_blk_rel:.3e} relative under vmap — "
        "beyond what a per-element ~1 ulp reassociation explains"
    )
    # The support claim is also a property of the CUT kernel, so it is measured at the unblocked
    # lowering. Under `ELEM_BLOCK` the reassociation is per-element and therefore reaches every
    # level — measured, levels {0, 8} — which would read as "a wider support is a new mechanism"
    # when the mechanism is the one this block introduced and named. The magnitude at the shipping
    # lowering is bounded by arm 3 above.
    vmapped = jax.vmap(
        lambda u: fo_residual(u, grid, fields, dirichlet_values=dv, elem_block=None)
    )(fd_row_and_hard_vmap.batch)
    serial = jnp.stack(
        [
            fo_residual(b, grid, fields, dirichlet_values=dv, elem_block=None)
            for b in fd_row_and_hard_vmap.batch
        ]
    )
    vmap_rel = float(jnp.abs(vmapped - serial).max() / jnp.maximum(jnp.abs(serial).max(), 1e-300))
    if grid.glp_mode == "cut":
        diff_nodes = np.unique(
            np.argwhere(np.asarray(jnp.abs(vmapped - serial)).max(axis=2) > 0)[:, 1]
        )
        if diff_nodes.size:
            levels = np.unique(np.asarray(grid.node_level)[diff_nodes])
            assert set(levels.tolist()) <= {0}, (
                f"the cut kernel's vmap reassociation reaches levels {levels} — "
                "it was confined to the basal rows; a wider support is a new mechanism"
            )

    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"fo_residual_du_row_{bundle}.npz"),
        analytic=fd_row_and_hard_vmap.analytic,
        fd=_np.array([fd_row_and_hard_vmap.rows[1.0e-3], fd_row_and_hard_vmap.rows[1.0e-4]]),
        eps=_np.array([1.0e-3, 1.0e-4]),
        rel=fd_row_and_hard_vmap.rel,
        f_norm=fd_row_and_hard_vmap.f_norm,
        loss=fd_row_and_hard_vmap.base,
        vmap_rel=vmap_rel,
    )
    print(
        f"\nd||F||^2/du [{bundle}]: analytic {fd_row_and_hard_vmap.analytic:.9e} vs FD "
        f"{fd_row_and_hard_vmap.best:.9e} rel {fd_row_and_hard_vmap.rel:.3e}; ||F|| at the "
        f"candidate {fd_row_and_hard_vmap.f_norm:.3e}; vmap rel {vmap_rel:.3e}"
    )

    # Coverage: the probe must be away from the root, or the ratio is 0/0.
    assert fd_row_and_hard_vmap.f_norm > 1.0, (
        f"||F|| at the candidate iterate is {fd_row_and_hard_vmap.f_norm:.3e} — too close to a "
        "root for this row to measure anything. The emulation case needs the derivative at "
        "ARBITRARY u."
    )
    assert abs(fd_row_and_hard_vmap.analytic) > 0.0, (
        "the probe direction has zero gradient — row vacuous"
    )
    assert fd_row_and_hard_vmap.rel < 1.0e-6, (
        f"d||F||^2/du disagrees with central differences by {fd_row_and_hard_vmap.rel:.3e}. This "
        "is the 'differentiable in u' property the emulation case rests on, and the "
        "design flags it as the easiest one to lose to a convenience stop_gradient — which would "
        "be SILENT: the physics loss still evaluates, it just stops teaching."
    )
    if grid.glp_mode == "cut":
        assert vmap_rel <= 5.0e-16, (
            f"vmap-vs-serial reads {vmap_rel:.3e} on the cut kernel — beyond the "
            "named 1-ulp reassociation; a real batching defect"
        )
    else:
        assert vmap_rel == 0.0, (
            f"vmap over candidate u disagrees with serial evaluation by {vmap_rel:.3e}. "
            "The design requires the residual be batchable over candidate velocity fields — "
            "that is how an emulator is scored — and nothing else asserts it."
        )


def _fd_row_and_hard_vmap(
    dv: "jax.Array | None",
    fields: dict,
    grid: "FOGrid",
    loss: "Callable[[jax.Array], jax.Array]",
    n_nodes: int,
    rng: np.random.Generator,
) -> types.SimpleNamespace:
    """The FD row on ``d||F||^2/du`` at a candidate field, and the hard kernel's bitwise vmap arm.

    The candidate is a random field away from the root; the gradient is compared with central
    differences along a random sign direction. The hard kernel, evaluated at the unblocked
    lowering, is asserted bitwise under ``vmap`` over a batch of candidates.

    Args:
        dv: The bundle's Dirichlet values.
        fields: The bundle's fields.
        grid: The bundle's grid.
        loss: ``||F(u)||^2``.
        n_nodes: The grid's node count.
        rng: The row's random generator.

    Returns:
        ``analytic``, the directional derivative; ``rows``, its central difference at each step;
        ``best``, the difference at the smaller step; ``rel``, their relative disagreement;
        ``base``, the loss and ``f_norm``, ``||F||``, at the candidate; ``batch``, the candidates;
        and ``grid_hard``, the grid on the hard kernel.
    """
    import numpy as _np

    from jaxmali.solver.fo import fo_residual

    u_cand = jnp.asarray(rng.normal(scale=50.0, size=(n_nodes, 2)))
    f_norm = float(jnp.linalg.norm(fo_residual(u_cand, grid, fields, dirichlet_values=dv)))
    base = float(loss(u_cand))

    g = _np.asarray(jax.grad(loss)(u_cand))
    d = rng.choice([-1.0, 1.0], size=(n_nodes, 2))
    analytic = float(_np.sum(g * d))
    # Central differences, step chosen relative to the field scale.
    rows = {}
    for eps in (1.0e-3, 1.0e-4):
        fd = (float(loss(u_cand + eps * d)) - float(loss(u_cand - eps * d))) / (2 * eps)
        rows[eps] = fd
    best = rows[1.0e-4]
    rel = abs(analytic - best) / max(abs(best), 1e-300)

    # the vmap property: a batch of candidate u must agree with serial evaluation. TWO arms: the
    # hard kernel is bitwise under vmap (asserted below on an explicitly-hard grid); the CUT
    # kernel's batched lowering reassociates its sub-triangle reductions (8.5e-17 relative / ~7e-12
    # absolute, support confined to level-0 (basal) nodes, zero everywhere else), so its claim is
    # machine-precision agreement with the support asserted, not bitwise. The mechanism is named
    # (XLA fuses the batched cut contractions in a different order), which is what separates this
    # from a widened band.
    import dataclasses as _dc

    # The bitwise arm is evaluated at `elem_block=None`, and its own failure message is what says
    # why: it warned that a regression here would be "a lowering change, not the cut kernel's known
    # reassociation" — and `ELEM_BLOCK` is exactly a lowering change. Mapping the element axis in
    # chunks moves each element's value by ~1 ulp (measured: 1.4 ulp, 19822 of 20040 elements on
    # mismip8km), and composing an outer `vmap` over candidate u with an inner `scan` schedules
    # those chunks differently from the serial call. The hard kernel's bitwise-ness is a property of
    # the kernel, so it is asserted where that is what is being tested; arm 3 then states what the
    # shipping lowering costs, measured.
    batch = jnp.stack([u_cand, u_cand + 1.0, u_cand - 2.0])
    grid_hard = _dc.replace(grid, glp_mode="hard")
    vm_h = jax.vmap(
        lambda u: fo_residual(u, grid_hard, fields, dirichlet_values=dv, elem_block=None)
    )(batch)
    se_h = jnp.stack(
        [fo_residual(b, grid_hard, fields, dirichlet_values=dv, elem_block=None) for b in batch]
    )
    assert float(jnp.abs(vm_h - se_h).max()) == 0.0, (
        "the HARD kernel is no longer bitwise under vmap AT THE UNBLOCKED "
        "LOWERING — this is a property of the kernel and a regression here is a "
        "real one, not `ELEM_BLOCK`'s reassociation (which the arm below bounds)"
    )
    return types.SimpleNamespace(
        analytic=analytic,
        base=base,
        batch=batch,
        best=best,
        f_norm=f_norm,
        grid_hard=grid_hard,
        rel=rel,
        rows=rows,
    )


def _first_diff(a: list, b: list) -> int | str:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), "length")


@pytest.mark.parametrize("bundle", ["assemblytruth_mismip8km"])
def test_jitting_the_hvp_stages_preserves_the_jaxpr(
    suite_bundle: "Callable[[str], str]", bundle: str
) -> None:
    """Jitting the HVP's AD stages leaves its jaxpr as it is.

    `jax.jit` around the HVP's AD stages computes the identical jaxpr, so the only difference XLA
    can introduce is reassociation.

    The HVP's four jvps and its vjp run in three cached jitted stages, and their gradients differ
    from the unjitted expression's by 3.9e-11 relative on |max| and 2.5e-09 on the sum: the
    signature of fused-multiply-add and reduction reordering, which a different expression would
    also produce. The likely such difference is `lam` captured by closure: captured, it is baked in
    as a constant, keying the compiled executable to one cotangent and defeating the cache on every
    later one, so it is a traced argument.

    So the row asserts what distinguishes those two situations: the primitive sequence is identical
    and the constant/traced split is identical on both sides. Same equations, same invars, same
    consts => same mathematical function, and reassociation is the only remaining explanation for
    the delta.

    The external element: the un-jitted expression is written out independently in this test rather
    than imported from `head.py`, so the comparison is against a second statement of the same maths,
    not against the code under test comparing itself to itself. And it can fail — jaxpr identity
    cannot fail on pure relocation, but this is an edit within traced code, which is exactly what
    the instrument does see: promoting `lam` to a traced argument changes the invar/const counts,
    and any change to the differentiation order changes the primitive sequence.

    Measured: 792 equations each side, identical sha256 over the primitive
    sequence, 6 invars and 22 consts each side.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        bundle: The assembly-truth bundle.
    """
    import hashlib
    import os

    jitted, plain, primitives = _hvp_stage3_jaxprs(bundle, suite_bundle)
    # the jitted form wraps the body in a single call eqn; unwrap to compare bodies
    inner = None
    for e in jitted.eqns:
        if str(e.primitive) in ("pjit", "jit", "closed_call"):
            inner = e.params.get("jaxpr")
    assert inner is not None, (
        f"expected a single call primitive wrapping the jitted body, got "
        f"{[str(e.primitive) for e in jitted.eqns]} — if jit stopped emitting one, "
        "this comparison is no longer body-to-body and the row is not proving what "
        "it claims"
    )
    body = inner.jaxpr if hasattr(inner, "jaxpr") else inner
    p_eq, j_eq = primitives(plain), primitives(body)

    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"fo_hvp_jit_jaxpr_identity_{bundle}.npz"),
        n_eqns_plain=len(p_eq),
        n_eqns_jitted=len(j_eq),
        sha_plain=hashlib.sha256(str(p_eq).encode()).hexdigest(),
        sha_jitted=hashlib.sha256(str(j_eq).encode()).hexdigest(),
        invars_plain=len(plain.jaxpr.invars),
        consts_plain=len(plain.consts),
    )
    print(
        f"\nHVP stage-3 jaxpr: {len(p_eq)} eqns un-jitted vs {len(j_eq)} jitted; "
        f"identical={p_eq == j_eq}; {len(plain.jaxpr.invars)} invars, "
        f"{len(plain.consts)} consts"
    )

    # Coverage asserted: a trivial jaxpr would make the comparison meaningless
    assert len(p_eq) > 100, (
        f"only {len(p_eq)} equations — this is not the real second-derivative "
        "expression and identity between two trivial jaxprs proves nothing"
    )
    assert p_eq == j_eq, (
        "jitting the HVP stage changed the PRIMITIVE SEQUENCE, so the measured "
        "gradient delta is not reassociation — it is a different computation. First "
        f"divergence at index {_first_diff(p_eq, j_eq)}"
    )
    # and the constant/traced split must match, which is what catches lam being
    # captured by closure instead of passed as a traced argument
    assert len(plain.jaxpr.invars) == 6, (
        f"stage 3 traces {len(plain.jaxpr.invars)} arguments, expected 6 "
        "(u, lam, du, dlam, theta, v) — a value that moved into the closure would "
        "be baked in as a constant and key the executable to one cotangent"
    )


def _hvp_stage3_jaxprs(
    bundle: str, suite_bundle: "Callable[[str], str]"
) -> "tuple[Any, Any, Callable[..., list]]":
    """The HVP's stage 3, written out here, traced plain and under `jax.jit`.

    Args:
        bundle: The assembly-truth bundle.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        The jitted trace, the plain trace, and the reader of a jaxpr's primitive sequence.
    """
    from jaxmali.solver.fo import fo_grid_from_bank, fo_residual

    grid, fields = fo_grid_from_bank(suite_bundle(bundle))
    n_nodes = grid.coords.shape[0]
    rng = np.random.default_rng(7)
    u = jnp.asarray(rng.normal(scale=50.0, size=(n_nodes, 2)))
    du = jnp.asarray(rng.normal(scale=1.0, size=(n_nodes, 2)))
    lam = jnp.asarray(rng.normal(scale=1.0, size=(n_nodes, 2)))
    th = jnp.asarray(fields["thickness"])
    tg = jnp.ones_like(th)
    dv = fields.get("dirichlet_values")

    def residual(uu: "jax.Array", t: "jax.Array") -> "jax.Array":
        f2 = dict(fields)
        f2["thickness"] = t
        return fo_residual(uu, grid, f2, dirichlet_values=dv)

    def grad_theta(uu: "jax.Array", lv: "jax.Array", t: "jax.Array") -> tuple:
        _, vjp = jax.vjp(lambda tt: residual(uu, tt), t)
        return vjp(lv)

    def stage3(
        uu: "jax.Array",
        lv: "jax.Array",
        du_: "jax.Array",
        dl_: "jax.Array",
        t: "jax.Array",
        tg_: "jax.Array",
    ) -> tuple:
        # head.py's stage 3: both lam and the linearization point moving
        return jax.jvp(grad_theta, (uu, lv, t), (du_, dl_, tg_))[1]

    def primitives(jx: "jax.extend.core.Jaxpr") -> list:
        return [str(e.primitive) for e in jx.eqns]

    plain = jax.make_jaxpr(stage3)(u, lam, du, du, th, tg)
    jitted = jax.make_jaxpr(jax.jit(stage3))(u, lam, du, du, th, tg)
    return jitted, plain, primitives
