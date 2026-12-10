"""Gate the held linearization and the one walk on the analytic rig.

The held products against their external oracles and the per-product spelling, the one walk's
value and gradient on one trajectory, and the record's place against the transpose.
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from inversion_rigs import LN10, analytic_problem, exact_hv, velocity_observable

from jaxmali.inversion.problem import SurfaceVelocityProblem

if TYPE_CHECKING:
    from typing import Any


def _held_apply(
    problem: SurfaceVelocityProblem,
    observation_of: Callable[[jax.Array], jax.Array],
    z: np.ndarray,
    v: np.ndarray,
    *,
    newton: bool,
) -> jax.Array:
    """The held spelling in the shape the driver runs it.

    One executable linearizes, a second forms the product from the push-forward handed across the
    `jax.jit` boundary.

    Args:
        problem: The analytic problem.
        observation_of: The observable of ``z``.
        z: The control, ``log10 theta``.
        v: The direction.
        newton: Whether the product is the full Newton one, else the Gauss–Newton one.

    Returns:
        The held product at ``z`` along ``v``.
    """
    push = jax.jit(lambda zz: problem.hessian_linearize(observation_of, zz, newton=newton))(
        jnp.asarray(z)
    )
    return jax.jit(lambda p, zz, vv: problem.hessian_product(p, zz, vv, newton=newton))(
        push, jnp.asarray(z), jnp.asarray(v)
    )


def test_the_HELD_linearization_is_held_to_the_SAME_external_oracles_at_their_OWN_tolerances() -> (
    None
):
    """The verdict on the held spelling is the oracle's, not a cross-spelling number.

    The held product and the per-product one can sit an ulp apart under `newton`, and a band chosen
    after seeing that difference could not fail on anything. What decides a spelling is the gate
    that already exists: `jax.hessian` of the assembled cost (the full Newton operator) and of the
    affine-model cost (Gauss–Newton), at this file's `1e-8`, with the coverage metric those rows
    assert. Both are run here on the held spelling in the driver's two-executable shape.

    **And the same clause misses on a linearization that is never refreshed** — the defect a held
    operator invites: the push-forward from another control, applied here, must fail the oracle's
    `1e-8`. Without it a row that holds a linearization cannot fail on the one thing holding it can
    get wrong.
    """
    orc = _the_held_rows_oracles_and_a_stale_control()
    for newton, oracle in ((True, orc.cost), (False, orc.gn_cost)):
        exact = exact_hv(oracle, orc.z, orc.v)
        hv = np.asarray(_held_apply(orc.problem, orc.observation_of, orc.z, orc.v, newton=newton))
        rel = float(np.linalg.norm(hv - exact) / np.linalg.norm(exact))
        stale_push = jax.jit(
            lambda zz, _n=newton: orc.problem.hessian_linearize(orc.observation_of, zz, newton=_n)
        )(jnp.asarray(orc.z_other))
        stale = np.asarray(
            orc.problem.hessian_product(stale_push, orc.z_j, jnp.asarray(orc.v), newton=newton)
        )
        rel_stale = float(np.linalg.norm(stale - exact) / np.linalg.norm(exact))
        print(f"\n  held, newton={newton}: vs jax.hessian {rel:.3e}; a STALE one {rel_stale:.3e}")
        assert rel < 1e-8, f"newton={newton}: the held operator is not the oracle's: {rel:.3e}"
        assert not rel_stale < 1e-8, (
            f"newton={newton}: a linearization held from another control read {rel_stale:.3e} "
            "— the oracle clause cannot fail on a push-forward that is never refreshed"
        )
    share = float(
        np.linalg.norm(LN10 * orc.g_mis * np.asarray(orc.v))
        / np.linalg.norm(exact_hv(orc.cost, orc.z, orc.v))
    )
    assert share > 0.05, "the chain term is negligible here — the Newton clause cannot fail on it"


def _the_held_rows_oracles_and_a_stale_control() -> types.SimpleNamespace:
    """Both oracle costs, the misfit gradient, and another control to hold a stale push from.

    Returns:
        ``cost``, ``g_mis``, ``gn_cost``, ``observation_of``, ``problem``, ``v``, ``z``, ``z_j``,
        ``z_other``, by name.
    """
    problem, forward, observation_of, cost, z, v = analytic_problem()
    z_j = jnp.asarray(z)
    theta0 = 10.0**z_j
    uv0 = forward(theta0)

    def gn_cost(zz: jax.Array) -> jax.Array:
        dtheta = theta0 * LN10 * (zz - z_j)
        uv = uv0 + jax.jvp(forward, (theta0,), (dtheta,))[1]
        return problem.misfit(velocity_observable(uv)) + problem.regularization(zz)

    g_mis = np.asarray(jax.grad(lambda zz: problem.misfit(observation_of(zz)))(z_j))
    z_other = z + 0.15 * np.random.default_rng(3).standard_normal(z.shape)
    return types.SimpleNamespace(
        cost=cost,
        g_mis=g_mis,
        gn_cost=gn_cost,
        observation_of=observation_of,
        problem=problem,
        v=v,
        z=z,
        z_j=z_j,
        z_other=z_other,
    )


def test_the_HELD_linearization_is_the_SAME_AD_STRUCTURE_but_for_the_PROGRAM_BOUNDARY() -> None:
    """What is true bitwise between the held and per-product spellings, and nothing else.

    `held` is not motion — through the composed scan its gradient is not bitwise the fused one
    (`test_fo_thermal_forward_mode.py`'s held row) — and this row says exactly which part of it is
    the same arithmetic, so the part that is not has a name:

    1. **Op by op (`jax.disable_jit`) the two spellings are bitwise**, both operators:
       `jax.linearize` then apply is the same arithmetic as `jvp` + `vjp` / `jvp(grad(.))`. The AD
       structure is not what moves the bits.
    2. **In one program they are bitwise too**: `hessian_product(hessian_linearize(z), …)` under a
       single `jax.jit` equals `hessian_operator` under a single `jax.jit`. So what differs in the
       driver's shape is only that the program is split at the linearization — XLA compiles two
       programs where the per-product spelling is one. Localised on this forward to the op:
       `objective.py`'s `/ safe_e`, a divide by a captured constant that the one-program executable
       folds into multiplies by `1/e`, `2/e`, `0.2/e` and the apply executable, which receives the
       error as a residual, performs as a true division.
    3. the product executable compiles once across controls (a static structure that moved with the
       control would recompile it per outer step, and a warm cache hides that).

    No cross-spelling clause under two programs is asserted, at any tolerance: there the spellings
    are different compiled programs and the verdict is the oracle's (the row above).
    """
    problem, forward, observation_of, cost, z, v = analytic_problem()
    vs, zs = _three_controls_and_two_directions(z)
    for newton in (False, True):
        one_pp = jax.jit(
            lambda zz, vv, _n=newton: problem.hessian_operator(observation_of, newton=_n)(zz, vv)
        )
        one_held = jax.jit(
            lambda zz, vv, _n=newton: problem.hessian_product(
                problem.hessian_linearize(observation_of, zz, newton=_n), zz, vv, newton=_n
            )
        )
        product = jax.jit(
            lambda push, zz, vv, _n=newton: problem.hessian_product(push, zz, vv, newton=_n)
        )
        linearize = jax.jit(
            lambda zz, _n=newton: problem.hessian_linearize(observation_of, zz, newton=_n)
        )
        for zz in zs:
            push = linearize(zz)
            for vv in vs:
                assert np.array_equal(np.asarray(one_pp(zz, vv)), np.asarray(one_held(zz, vv))), (
                    f"newton={newton}: in ONE program the two spellings differ"
                )
                product(push, zz, vv)
                with jax.disable_jit():
                    a = problem.hessian_operator(observation_of, newton=newton)(zz, vv)
                    b = problem.hessian_product(
                        problem.hessian_linearize(observation_of, zz, newton=newton),
                        zz,
                        vv,
                        newton=newton,
                    )
                assert np.array_equal(np.asarray(a), np.asarray(b)), (
                    f"newton={newton}: op by op the two spellings differ — the AD structure moved"
                )
        assert (
            cast("Any", product)._cache_size() == 1 and cast("Any", linearize)._cache_size() == 1
        ), (
            f"newton={newton}: {cast('Any', product)._cache_size()} product and "
            f"{cast('Any', linearize)._cache_size()} "
            f"linearize executables for {len(zs)} controls"
        )


def _three_controls_and_two_directions(z: np.ndarray) -> tuple:
    """Three controls about ``z`` and two random directions, from one generator.

    Args:
        z: The test point.

    Returns:
        ``(vs, zs)``.
    """
    rng = np.random.default_rng(3)
    zs = [jnp.asarray(z + 0.15 * rng.standard_normal(z.shape)) for _ in range(3)]
    vs = [jnp.asarray(rng.standard_normal(z.shape)) for _ in range(2)]
    return vs, zs


def test_under_the_CURVATURE_form_HELD_is_BITWISE_the_per_product_NEWTON_in_TWO_programs() -> None:
    """Under the curvature form, held is bitwise the per-product Newton product in two programs.

    Held is motion on Newton-CG with eq. 6 spelled fold-invariantly. The row above names the one op
    that makes `held` a third arithmetic on Newton-CG under the composed spelling:
    `objective.py`'s ``(model − obs) / safe_e``, a divide by a captured constant that the
    one-program executable folds and the split program performs. The Newton product differentiates
    `misfit_curvature_form` — eq. 6 as ``½ Σ D (u − u_obs)²`` with ``D`` its own concrete
    curvature, the spelling Gauss–Newton's product multiplies by — so the cotangent's tangent is
    ``u̇ · D`` and no program boundary can refold it.

    1. The curvature form is eq. 6: its value and its gradient against `misfit`'s to round-off.
    2. **In the driver's two-executable shape** (linearize | product, the push-forward handed across
       the `jax.jit` boundary) the held Newton product is bitwise the per-product one, at three
       controls and two directions — `array_equal`, no band.
    3. Negative control, the same comparison under the ``composed`` spelling: it differs — so
       clause 2 is the form's property and not an accident of the fixture.
    """
    observation_of, problem, vs, zs = _the_curvature_form_held_to_eq6_and_the_controls()
    differs = 0
    for form in ("curvature", "composed"):
        per_product = jax.jit(
            lambda zz, vv, _f=form: problem.hessian_operator(
                observation_of, newton=True, misfit_form=_f
            )(zz, vv)
        )
        linearize = jax.jit(
            lambda zz, _f=form: problem.hessian_linearize(
                observation_of, zz, newton=True, misfit_form=_f
            )
        )
        product = jax.jit(lambda p, zz, vv: problem.hessian_product(p, zz, vv, newton=True))
        for zz in zs:
            push = linearize(zz)
            for vv in vs:
                pp = np.asarray(per_product(zz, vv))
                held = np.asarray(product(push, zz, vv))
                if form == "curvature":
                    assert np.array_equal(pp, held), (
                        "curvature form: held is not bitwise the per-product Newton product",
                        int(np.sum(pp != held)),
                    )
                else:
                    differs += int(np.sum(pp != held))
    assert differs > 0, (
        "NC did not FIRE — the composed spelling is bitwise too, so clause 2 proves nothing"
    )
    with pytest.raises(ValueError, match="misfit_form"):
        problem.hessian_operator(observation_of, newton=True, misfit_form="folded")


def _the_curvature_form_held_to_eq6_and_the_controls() -> tuple:
    """The curvature form asserted eq. 6 in value and gradient; three controls, two directions.

    Returns:
        ``(observation_of, problem, vs, zs)``.
    """
    problem, forward, observation_of, cost, z, v = analytic_problem()
    rng = np.random.default_rng(3)
    zs = [jnp.asarray(z + 0.15 * rng.standard_normal(z.shape)) for _ in range(3)]
    vs = [jnp.asarray(rng.standard_normal(z.shape)) for _ in range(2)]
    uv = observation_of(zs[0])
    a, b = float(problem.misfit(uv)), float(problem.misfit_curvature_form(uv))
    assert abs(a - b) <= 4e-16 * abs(a), (a, b)
    g_a = np.asarray(jax.grad(lambda zz: problem.misfit(observation_of(zz)))(zs[0]))
    g_b = np.asarray(jax.grad(lambda zz: problem.misfit_curvature_form(observation_of(zz)))(zs[0]))
    assert np.allclose(g_a, g_b, rtol=1e-13, atol=1e-13 * np.abs(g_a).max()), "not eq. 6's gradient"
    return observation_of, problem, vs, zs


def _seeded(
    observation_of: Callable[[jax.Array], jax.Array],
) -> Callable[[jax.Array, jax.Array], tuple]:
    """The rig's forward with a seed: ``(z, seed) -> (uv, seed_out)``, the driver's shape.

    The shape of the driver's `surface_and_seed`: the seed moves the walk inside a tolerance (as a
    solver's start does) and the walk's end rides out, so two walks at one control from different
    seeds are two trajectories.

    Args:
        observation_of: The rig's observable of ``z``.

    Returns:
        The seeded forward.
    """

    def forward(z: jax.Array, seed: jax.Array) -> tuple:
        uv = observation_of(z) * (1.0 + 1e-9 * seed)
        return uv, seed + jnp.tanh(jnp.sum(uv[:, 0]))

    return forward


def test_ONE_WALK_serves_J_g_and_H_and_its_gradient_IS_value_and_grads_on_the_SAME_trajectory() -> (
    None
):
    """One walk serves J, g and H; its gradient is `value_and_grad_seeded`'s on one trajectory.

    The one-walk composition, `fast`, analytic rig: one walk serves the step.
    `value_and_grad_linearized_seeded` linearizes ``z -> (J, uv)`` and transposes it at ``(1, 0)``
    in the same program, and the products apply its ``uv`` half (`uv_push`).

    1. **On one trajectory it is `value_and_grad_seeded`** — ``J``, the seed out and ``g`` bitwise,
       at three controls, and the walk's record fires once with that ``J``;
    2. **And its ``uv`` half is the products' push**: the Gauss–Newton product from it is bitwise
       the one from `hessian_linearize` on the same walk;
    3. **The oracle**: ``g`` against `jax.grad` of the assembled cost at this file's ``1e-8``.

    Negative controls: **clause 1 can fail**, on the two spellings the composition rejects: the
    joint transpose in a second program differs from `value_and_grad_seeded` on some entry over the
    three controls (gated); ``pushᵀ(∂I/∂uv) + ∇R`` — each piece bitwise, the combination not — is
    printed beside it (it coincides at this rig on the domain-masked misfit, and differs on a real
    twin); and a walk at the same control from another seed reads a different ``J`` (the seed is
    part of the walk's identity, why `separate`'s three walks are three trajectories).
    """
    ow = _the_one_walk_spellings_on_the_seeded_rig()
    tal = _the_probe_generator_seed_and_tallies()
    for zz in [jnp.asarray(ow.z + 0.1 * tal.rng.standard_normal(ow.z.shape)) for _ in range(3)]:
        ow.recorded.clear()
        j, uv, g, pu = _the_walk_at(ow, tal, zz)
        # 3
        oracle = np.asarray(jax.grad(lambda q: ow.problem.cost(ow.fwd(q, tal.seed)[0], q))(zz))
        rel = float(np.linalg.norm(g - oracle) / np.linalg.norm(oracle))
        assert rel < 1e-8, rel
        # Negative controls
        (_, uv_b), push_b, _ = ow.lin_only(zz, tal.seed)
        tal.differs["second_program"] += int(
            np.sum(np.asarray(ow.second_program(push_b, zz, uv_b)) != g)
        )
        ct = jax.jit(jax.grad(ow.problem.misfit))(uv)
        tal.differs["summed"] += int(np.sum(np.asarray(ow.summed(pu, zz, ct)) != g))
        assert float(ow.lin(zz, tal.seed + 1.0)[0]) != float(j), (
            "another seed walked the same trajectory"
        )
    # the second-program transpose must differ: it is the control that keeps clause 1 able to fail.
    # The summed spelling coincides with the joint program on the domain-masked misfit at this rig
    # (it differs on a real twin), so its count is printed, not gated
    assert tal.differs["second_program"] > 0, (
        f"the second-program transpose is bitwise here — clause 1 cannot fail on it: {tal.differs}"
    )
    print(f"\n  one walk: g bitwise vg; oracle {rel:.2e}; rejected spellings differ {tal.differs}")


def _the_walk_at(ow: types.SimpleNamespace, tal: types.SimpleNamespace, zz: jax.Array) -> tuple:
    """Clauses 1 and 2 at one control: the walk is `value_and_grad_seeded`, its push the products'.

    Args:
        ow: The rig's spellings (`_the_one_walk_spellings_on_the_seeded_rig`).
        tal: The probe's generator, seed and tallies.
        zz: The control.

    Returns:
        ``(j, uv, g, pu)``: the walk's cost, observable and gradient, and its push as the products
        take it.
    """
    j, s_out, uv, push, g = ow.lin(zz, tal.seed)
    g = np.asarray(g)
    (j2, s2), g2 = ow.vg(zz, tal.seed)
    # 1
    assert float(j) == float(j2) and float(s_out) == float(s2), (float(j), float(j2))
    vv = _the_direction_once_clause_one_holds(g, g2, j, ow.recorded, ow.v)
    pu = ow.problem.uv_push(push)
    assert np.array_equal(
        np.asarray(ow.prod(pu, zz, vv)), np.asarray(ow.prod(ow.hl(zz, tal.seed), zz, vv))
    ), "the walk's push is not the products' push"
    return j, uv, g, pu


def _the_one_walk_spellings_on_the_seeded_rig() -> types.SimpleNamespace:
    """The seeded rig's one-walk, value-and-grad, held-product and rejected spellings.

    Returns:
        ``fwd``, ``hl``, ``lin``, ``lin_only``, ``problem``, ``prod``, ``recorded``,
        ``second_program``, ``summed``, ``v``, ``vg``, ``z``, by name.
    """
    problem, forward, observation_of, cost, z, v = analytic_problem()
    fwd = _seeded(observation_of)
    recorded: list = []
    lin = problem.value_and_grad_linearized_seeded(fwd, record=lambda zz, j, uv: recorded.append(j))
    vg = problem.value_and_grad_seeded(fwd)
    hl = jax.jit(lambda zz, s: problem.hessian_linearize(lambda q: fwd(q, s)[0], zz, newton=False))
    prod = jax.jit(lambda p, zz, vv: problem.hessian_product(p, zz, vv, newton=False))

    def _full(q: jax.Array, s: jax.Array) -> tuple:
        uv, so = fwd(q, s)
        return (problem.cost(uv, q), uv), so

    lin_only = jax.jit(lambda zz, s: jax.linearize(lambda q: _full(q, s), zz, has_aux=True))
    second_program = jax.jit(
        lambda p, zz, uv: jax.linear_transpose(p, zz)((jnp.ones(()), jnp.zeros_like(uv)))[0]
    )
    summed = jax.jit(
        lambda p, zz, c: jax.linear_transpose(p, zz)(c)[0] + jax.grad(problem.regularization)(zz)
    )
    return types.SimpleNamespace(
        fwd=fwd,
        hl=hl,
        lin=lin,
        lin_only=lin_only,
        problem=problem,
        prod=prod,
        recorded=recorded,
        second_program=second_program,
        summed=summed,
        v=v,
        vg=vg,
        z=z,
    )


def _the_probe_generator_seed_and_tallies() -> types.SimpleNamespace:
    """The controls' generator, the walk's seed and the rejected spellings' tallies.

    Returns:
        ``differs``, ``rng``, ``seed``, by name.
    """
    rng = np.random.default_rng(5)
    seed = jnp.asarray(0.3)
    differs = {"second_program": 0, "summed": 0}
    return types.SimpleNamespace(differs=differs, rng=rng, seed=seed)


def _the_direction_once_clause_one_holds(
    g: np.ndarray, g2: jax.Array, j: jax.Array, recorded: list, v: np.ndarray
) -> object:
    """Assert the walk's ``g`` bitwise and its record fired once with ``J``; the direction.

    Args:
        g: The one walk's gradient.
        g2: `value_and_grad_seeded`'s gradient.
        j: The one walk's cost.
        recorded: The costs the walk's record received.
        v: The rig's direction.

    Returns:
        ``vv``.
    """
    assert np.array_equal(g, np.asarray(g2)), int(np.sum(g != np.asarray(g2)))
    assert recorded == [float(j)], recorded
    # 2
    vv = jnp.asarray(v)
    return vv


def _counted_identity() -> tuple:
    """``x -> x`` whose transpose is a host call counting itself, and whose tangent is plain.

    A derivative call in the transpose, the FO node's adjoint in miniature; its forward and tangent
    are plain.

    Returns:
        ``(bind, count)``: the primitive's bind, and a one-element list counting the transpose's
        host calls.
    """
    from jax.extend import core as jex_core
    from jax.interpreters import ad, mlir

    count = [0]
    p = jex_core.Primitive("rig_counted_identity")
    t = jex_core.Primitive("rig_counted_transpose")

    def host_t(c: np.ndarray) -> np.ndarray:
        count[0] += 1
        return np.asarray(c)

    def t_impl(c: jax.Array) -> jax.Array:
        return jax.pure_callback(host_t, jax.ShapeDtypeStruct(c.shape, c.dtype), c)

    for prim, impl in ((p, lambda x: x), (t, t_impl)):
        prim.def_impl(impl)
        prim.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
        mlir.register_lowering(prim, mlir.lower_fun(impl, multiple_results=False))
    ad.deflinear2(p, lambda ct, x: [t.bind(ct)])
    ad.deflinear2(t, lambda ct, x: [p.bind(ct)])
    return p.bind, count


class _HeavyRecord(SurfaceVelocityProblem):
    """The rig's problem with a record payload holding a while loop.

    The loop is the schedule that puts an ungated record after the transpose on every spelling.
    """

    @staticmethod
    def _record_payload(uv: jax.Array, z: jax.Array) -> tuple:
        def body(c: tuple) -> tuple:
            i, q = c
            return i + 1, jnp.sort(q * 1.0000001)

        return uv, jnp.sum(jax.lax.while_loop(lambda c: c[0] < 4, body, (0, jnp.ravel(uv)))[1])


def test_the_RECORD_fires_after_the_forward_and_BEFORE_the_transpose_whatever_the_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The record fires after the forward and before the transpose, whatever the schedule.

    The record's place, `fast`, analytic rig. The history's record reads the cost counters when it
    runs, so its place against the transpose is part of what it records (a start evaluation
    recorded after its adjoint counts the adjoint's solves). Over the three record sites
    (`value_and_grad_seeded`, `value_and_grad_linearized_seeded`, and `cost_of` under
    `jax.value_and_grad` as `optimize.fit` takes it), with the transpose carrying a counting host
    call (`_counted_identity`), at one control with a record payload holding a while loop (the
    schedule that puts an ungated record after the transpose on every spelling):

    1. **The record runs before the transpose** at every call, and the transpose runs once;
    2. **Nothing moves**: J, g and the seed out are bitwise the ungated spelling's.

    Negative control: the ungated spelling (a `jax.debug.callback` on J, no gate) injected, with the
    injection asserted to have landed, records after the transpose on every spelling (measured on
    the rig's own payload too: `value_and_grad_seeded` and `cost_of` after, the walk before) — so
    clause 1 can fail on each.

    Args:
        monkeypatch: Installs the ungated `record_token` and an identity `after_record`.
    """
    import dataclasses

    import jaxmali.inversion.problem as pm

    counted, count = _counted_identity()
    base, _, observation_of, _, z0, _ = analytic_problem()
    heavy = _HeavyRecord(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base) if f.init}
    )
    zz = jnp.asarray(z0 + 0.1 * np.random.default_rng(5).standard_normal(z0.shape))
    fwd0 = _seeded(observation_of)

    def fwd(q: jax.Array, s: jax.Array | float) -> tuple:
        uv, so = fwd0(q, cast("jax.Array", s))
        return counted(uv), so

    def run(problem: SurfaceVelocityProblem) -> tuple:
        seen = []

        def rec(zz: np.ndarray, j: float, uu: object) -> None:
            seen.append(count[0])

        vg = problem.value_and_grad_seeded(fwd, record=rec)
        lin = problem.value_and_grad_linearized_seeded(fwd, record=rec)
        co = jax.jit(jax.value_and_grad(problem.cost_of(lambda q: fwd(q, 0.3)[0], record=rec)))
        out, after = [], {}
        for name, call in (
            ("vg", lambda: vg(zz, jnp.asarray(0.3))),
            ("lin", lambda: lin(zz, jnp.asarray(0.3))),
            ("cost_of", lambda: co(zz)),
        ):
            before = count[0]
            res = jax.block_until_ready(call())
            assert count[0] == before + 1, (name, count[0] - before)
            after[name] = seen[-1] - before
            out.append([np.asarray(x) for x in jax.tree.leaves(res) if hasattr(x, "shape")])
        return out, after

    fixed, after = run(heavy)
    assert after == {"vg": 0, "lin": 0, "cost_of": 0}, after

    landed = []

    def pre_fix_token(
        record: Callable[..., None], j: jax.Array, z: jax.Array, payload: object
    ) -> jax.Array:
        landed.append(1)
        jax.debug.callback(
            lambda v, zz, uu: record(np.asarray(zz), float(v), pm.host(uu)), j, z, payload
        )
        return jnp.zeros((), j.dtype)

    monkeypatch.setattr(pm, "record_token", pre_fix_token)
    monkeypatch.setattr(pm, "after_record", lambda tok, x: x)
    pre, pre_after = run(heavy)
    assert landed, "the pre-fix spelling's injection did not land"
    assert pre_after == {"vg": 1, "lin": 1, "cost_of": 1}, pre_after
    for fa, fb in zip(fixed, pre):
        assert len(fa) == len(fb) and all(np.array_equal(a, b) for a, b in zip(fa, fb))
    print(f"\n  the record before the transpose on every spelling; pre-fix after: {pre_after}")
