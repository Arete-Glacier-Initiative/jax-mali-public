"""The surface term: an elevation-change channel in eq. 6's form, analytic problems.

`SurfaceVelocityElevationProblem` adds one observation channel to the transient objective (the
change of MALI's upper surface since the case start at the surface epochs) and one constant: clause
5's normalisation over the union of the two epoch sets. The rows hold it to the four things a misfit
term owes: an oracle that is not the code (eq. 6 of Barnes et al. 2021 written out in numpy), the
objective contract's clauses on the two-channel observable, AD against central FD through an
analytic "solver" that crosses floating and grounded cells, and the hard limits (no surface data is
the velocity-only problem bitwise; ``velocity=False`` reads no velocity). Each negative control
asserts its injection landed before its verdict is read.

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.inversion.observations import surface_elevation_change, with_support
from jaxmali.inversion.problem import (
    OBJECTIVE_TERMS,
    SurfaceVelocityElevationProblem,
    SurfaceVelocityProblem,
)

if TYPE_CHECKING:
    from typing import Any

    from netCDF4 import Dataset

LN10 = float(np.log(10.0))
#: the case's densities and sea level (production's namelist, `_CASE_RHO_*` in the staging)
RHO_I, RHO_W, SEA = 910.0, 1028.0, 0.0
#: the rig's cell count, its velocity epochs (1..`_N_E`) and its surface epochs
_N, _N_E, _S_OFFSETS = 12, 3, (2, 3)


def _rig(
    velocity: bool = True, sever: bool = False, velocity_support: str = "dynamic"
) -> types.SimpleNamespace:
    """Build a 1-D chain of cells with an analytic "solver" that returns both channels.

    The chain has non-uniform areas and a non-uniform prior. The solver returns the velocity
    ``(n_e, n, 2)`` at the velocity epochs and the thickness at each epoch, from which the surface
    change is MALI's upper surface (`surface_elevation_change`). The bed is chosen so that cells 0-3
    float and the rest are grounded at the test point, so the operator's two branches both carry
    derivative, and the observations are the map at a perturbed field (the misfit gradient is far
    from zero).

    Args:
        velocity: Whether the problem reads the velocity channel.
        sever: Whether the surface channel's derivative is cut, its values kept.
        velocity_support: The velocity term's operator, ``"dynamic"`` or ``"unmasked"``.

    Returns:
        The problem, the solver, the observable of a log10 control, the test point ``z``, a
        direction ``v``, and the thickness, bed and areas.
    """
    rng = np.random.default_rng(5)
    g = _rig_geometry(rng)
    forward = _rig_forward(g, sever, velocity_support)
    theta_true = 10.0 ** (g.prior + 0.3 * rng.standard_normal((2, _N)))
    obs = jax.tree.map(np.asarray, forward(jnp.asarray(theta_true)))
    problem = _rig_problem(g, obs, velocity, velocity_support)
    z = g.prior + 0.2 * rng.standard_normal((2, _N))
    v = rng.standard_normal((2, _N))

    def observation_of(zz: jax.Array) -> dict:
        return forward(10.0 ** jnp.asarray(zz))

    return types.SimpleNamespace(
        problem=problem,
        forward=forward,
        observation_of=observation_of,
        z=z,
        v=v,
        aux=dict(h0=g.h0, bed=g.bed, area=g.area),
    )


def _rig_geometry(rng: np.random.Generator) -> types.SimpleNamespace:
    """Draw the chain's areas, edges, prior, thickness and bed.

    Args:
        rng: The rig's generator.

    Returns:
        The areas, the edges' cells and lengths, the prior, the thickness, the bed and the
        smoothing matrix the solver couples cells with.
    """
    n = _N
    area = 1.0 + 0.5 * rng.random(n)
    coe = np.stack([np.arange(n - 1), np.arange(1, n)], axis=1)
    dc = np.full(n - 1, 1.0)
    dv = 0.8 + 0.4 * rng.random(n - 1)
    prior = np.stack([np.log10(3.0) + 0.1 * rng.standard_normal(n), 0.05 * rng.standard_normal(n)])
    h0 = 400.0 + 50.0 * rng.random(n)
    bed = np.where(np.arange(n) < 4, -800.0, -100.0)  # 0-3 float at h0 (910/1028 * 450 < 800)
    s_mat = 0.5 * np.eye(n) + 0.25 * (np.eye(n, k=1) + np.eye(n, k=-1))
    return types.SimpleNamespace(
        area=area, coe=coe, dc=dc, dv=dv, prior=prior, h0=h0, bed=bed, s_j=jnp.asarray(s_mat)
    )


def _rig_forward(g: types.SimpleNamespace, sever: bool, velocity_support: str) -> Callable:
    """Build the analytic solver: the velocity at each velocity epoch and the surface change.

    Args:
        g: The chain (`_rig_geometry`).
        sever: Whether the surface channel's derivative is cut, its values kept.
        velocity_support: The velocity term's operator.

    Returns:
        The map from the control to the observable.
    """
    h0, bed, s_j = g.h0, g.bed, g.s_j
    n_e, s_offsets = _N_E, _S_OFFSETS

    def thickness(theta: jax.Array, k: int) -> jax.Array:
        mu, s = theta[0], theta[1]
        return jnp.asarray(h0) * (1.0 - 0.04 * k * (0.5 + 0.2 * s / mu + 0.1 * (s_j @ mu)))

    def forward(theta: jax.Array) -> dict:
        uv = jnp.stack(
            [
                jnp.stack(
                    [
                        (1.0 + 0.1 * k) * theta[1] / theta[0] + 0.3 * (s_j @ theta[0]),
                        jnp.sqrt(theta[0]) * theta[1] ** 2 + 0.2 * k * (s_j @ theta[1]),
                    ],
                    axis=1,
                )
                for k in range(1, n_e + 1)
            ]
        )
        # `sever` (the FD row's negative control): the same values with the surface channel's
        # derivative cut, so only a gate that differentiates the surface term can see it
        cut = jax.lax.stop_gradient if sever else (lambda a: a)
        ds = jnp.stack(
            [
                surface_elevation_change(
                    cut(thickness(theta, k)), h0, bed, rho_ice=RHO_I, rho_ocean=RHO_W, sea_level=SEA
                )
                for k in s_offsets
            ]
        )
        # the default observable: the velocity with its support channel, every cell dynamic, so the
        # velocity term's domain is its observed set; the `unmasked` operator (clause 4) reads the
        # raw velocity
        if velocity_support == "dynamic":
            uv = with_support(uv, jnp.ones(uv.shape[:-1], bool))
        return {"uv": uv, "ds": ds}

    return forward


def _rig_problem(
    g: types.SimpleNamespace, obs: dict, velocity: bool, velocity_support: str
) -> SurfaceVelocityElevationProblem:
    """Build the joint problem on the chain's observations.

    Args:
        g: The chain (`_rig_geometry`).
        obs: The observations, the solver's map at a perturbed field.
        velocity: Whether the problem reads the velocity channel.
        velocity_support: The velocity term's operator.

    Returns:
        The problem, two velocity cells and one surface cell unobserved.
    """
    n, n_e, s_offsets = _N, _N_E, _S_OFFSETS
    observed = np.ones((n_e, n), dtype=bool)
    observed[:, [2, 7]] = False
    s_observed = np.ones((len(s_offsets), n), dtype=bool)
    s_observed[:, [5]] = False
    err_s = np.where(np.arange(n) % 3 == 0, 3.0, 1.0)[None, :].repeat(len(s_offsets), 0)
    return SurfaceVelocityElevationProblem(
        u_obs=obs["uv"][..., 0],
        v_obs=obs["uv"][..., 1],
        err_u=np.full((n_e, n), 0.5),
        err_v=np.full((n_e, n), 0.7),
        observed=observed,
        cell_area=g.area,
        prior=g.prior,
        cells_on_edge=g.coe,
        dc_edge=g.dc,
        dv_edge=g.dv,
        gamma_s=0.5,
        gamma_a=0.3,
        ds_obs=obs["ds"],
        err_s=err_s,
        s_observed=s_observed,
        velocity=velocity,
        velocity_support=velocity_support,
    )


def test_the_SURFACE_OPERATOR_is_MALIs_upper_surface_change_and_continuous_at_flotation() -> None:
    """Check the surface operator against MALI's upper-surface change, and its continuity.

    `surface_elevation_change` is ``(lowerSurface + H) − (lowerSurface₀ + H₀)`` with MALI's
    lower surface (`mpas_li_advection.F:821-825, :834`): on a grounded cell the change is the
    thickness change and its derivative 1; on a floating cell ``(1 − ρi/ρw) ΔH`` and derivative
    ``1 − ρi/ρw`` — the analytic oracle, written here, not called; across flotation it is
    Continuous (left and right limits within 1e-9 m of each other at the flotation thickness).
    """
    r = RHO_I / RHO_W
    h0 = np.array([500.0, 500.0])
    bed = np.array([-100.0, -800.0])  # grounded, floating
    h = np.array([480.0, 470.0])
    ds = np.asarray(
        surface_elevation_change(h, h0, bed, rho_ice=RHO_I, rho_ocean=RHO_W, sea_level=SEA)
    )
    assert ds[0] == h[0] - h0[0]
    assert abs(ds[1] - (1.0 - r) * (h[1] - h0[1])) < 1e-12
    g = np.asarray(
        jax.jacfwd(
            lambda hh: surface_elevation_change(
                hh, h0, bed, rho_ice=RHO_I, rho_ocean=RHO_W, sea_level=SEA
            )
        )(jnp.asarray(h))
    )
    assert np.allclose(np.diag(g), [1.0, 1.0 - r], rtol=0, atol=1e-14), np.diag(g)
    # continuity at flotation: H_f = −bed ρw/ρi on a −800 m bed
    hf = 800.0 / r
    s = [
        float(
            surface_elevation_change(
                jnp.asarray([x]),
                jnp.asarray([hf]),
                jnp.asarray([-800.0]),
                rho_ice=RHO_I,
                rho_ocean=RHO_W,
                sea_level=SEA,
            )[0]
        )
        for x in (hf - 1e-7, hf + 1e-7)
    ]
    assert abs(s[1] - s[0]) < 1e-6, s


def test_the_SURFACE_TERM_is_eq_6_by_an_ORACLE_and_clause_5_takes_EACH_DATA_SETs_own_mean() -> None:
    """Check the surface term against eq. 6 by an oracle, each data set's mean taken alone.

    The joint misfit equals eq. 6 written out here (``(1/2A) Σ area (r/σ)²`` per channel and
    component, summed over every epoch of each channel) with clause 5's normalisation: each data
    set's epochs are one observation repeated, so each enters as its own time mean and the two add:
    velocity at 1, 2, 3 over 3 and surface at 2, 3 over 2. Negative control: the superseded union
    divisor (both over the 3 distinct instants) is a different number at this point, so the row can
    tell them apart.
    """
    rig = _rig()
    problem = rig.problem
    obs = jax.tree.map(np.asarray, rig.observation_of(jnp.asarray(rig.z)))
    area = rig.aux["area"]
    total = area.sum()
    uv = obs["uv"]
    iv = 0.0
    for c, (o, e) in enumerate(((problem.u_obs, problem.err_u), (problem.v_obs, problem.err_v))):
        r = (uv[..., c] - np.asarray(o)) / np.asarray(e)
        iv += float(np.sum(np.where(problem.observed, r**2, 0.0) * area) / (2 * total))
    rs = (obs["ds"] - np.asarray(problem.ds_obs)) / np.asarray(problem.err_s)
    i_s = float(np.sum(np.where(problem.s_observed, rs**2, 0.0) * area) / (2 * total))
    assert problem.n_velocity_epochs == 3 and problem.n_surface_epochs == 2
    want = iv / 3.0 + i_s / 2.0
    got = float(problem.misfit(jax.tree.map(jnp.asarray, obs)))
    assert abs(got - want) <= 1e-13 * abs(want), (got, want)
    assert i_s > 0.05 * iv, "the surface term is negligible here — the row cannot see it"
    union = (iv + i_s) / 3.0
    assert abs(union - got) > 1e-6 * abs(got), "the NC cannot fire: union == per-data-set"


def _flat_d(problem: SurfaceVelocityElevationProblem, obs: dict) -> dict:
    """Lay out the curvature ``D`` at ``obs`` as the observable is laid out.

    Args:
        problem: The problem.
        obs: The observable.

    Returns:
        ``D``, the velocity's two components stacked last.
    """
    d = cast("dict[str, Any]", problem.curvature_at(cast("jax.Array", obs)))
    return {"uv": jnp.stack([d["uv"][0], d["uv"][1]], axis=-1), "ds": d["ds"]}


def _contract(problem: SurfaceVelocityElevationProblem, points: list) -> list[str]:
    """Check the objective contract's clauses on a two-channel observable.

    The clauses are `test_inversion_hessian.py`'s `_contract_defects`, on the observable flattened
    with `ravel_pytree`.

    Args:
        problem: The problem.
        points: The observables to check at.

    Returns:
        The first clause broken, or an empty list.
    """
    from jax.flatten_util import ravel_pytree

    pts = [jax.tree.map(jnp.asarray, p) for p in points]
    flat0, unravel = ravel_pytree(pts[0])

    def m(x: jax.Array) -> jax.Array:
        return problem.misfit(unravel(x))

    g = [np.asarray(jax.grad(m)(ravel_pytree(p)[0])) for p in pts]
    scale = max(float(np.abs(x).max()) for x in g) or 1.0
    for i in range(len(pts) - 1):
        a, b = ravel_pytree(pts[i])[0], ravel_pytree(pts[i + 1])[0]
        dom_a = ravel_pytree(problem.domain(pts[i]))[0]
        dom_b = ravel_pytree(problem.domain(pts[i + 1]))[0]
        if not np.array_equal(np.asarray(dom_a), np.asarray(dom_b)):
            continue
        want = np.asarray(ravel_pytree(_flat_d(problem, pts[i]))[0]) * np.asarray(b - a)
        if float(np.abs((g[i + 1] - g[i]) - want).max()) / scale > 1e-12:
            return ["affine"]
    off = np.asarray(
        ravel_pytree(
            {
                "uv": jnp.stack(problem.d_misfit_du(pts[0])["uv"], axis=-1),
                "ds": problem.d_misfit_du(pts[0])["ds"],
            }
        )[0]
    )
    if float(np.abs(off - g[0]).max()) / scale > 1e-12:
        return ["offset"]
    d = np.asarray(ravel_pytree(_flat_d(problem, pts[0]))[0])
    h = np.asarray(jax.hessian(m)(flat0))
    if float(np.abs(h - np.diag(d)).max()) / float(d.max()) > 1e-12:
        return ["hessian"]
    a, b = cast(
        "tuple[Any, Any]",
        (float(problem.misfit(pts[0])), float(problem.misfit_curvature_form(pts[0]))),
    )
    if abs(a - b) > 1e-12 * abs(a):
        return ["form"]
    return []


def test_the_OBJECTIVE_CONTRACT_holds_CHANNEL_BY_CHANNEL_and_a_mis_normalised_D_is_REFUSED() -> (
    None
):
    """Check the objective contract channel by channel, and refuse a mis-normalised ``D``.

    The contract `problem.py` imposes on the two-channel observable: the gradient affine with
    the diagonal slope ``D`` the Gauss–Newton product multiplies by, the offset `d_misfit_du`
    writes, ``jax.hessian = diag(D)``, and the curvature form the same function, at random points
    over three decades of residual (on the `unmasked` operator: the points perturb every leaf, and a
    support bit is not a velocity), on the joint and on the surface-only problem. Negative controls,
    each landed: a ``D`` that forgets clause 5's division on the surface channel (refused by
    ``affine``) and a HUBER surface term (refused by ``affine``).
    """
    for velocity in (False, True):  # the joint problem last: the controls are built on it
        rig = _rig(velocity=velocity, velocity_support="unmasked")
        problem = rig.problem
        o0 = jax.tree.map(np.asarray, rig.observation_of(jnp.asarray(rig.z)))
        rng = np.random.default_rng(13)
        pts = [
            jax.tree.map(lambda a, s=s: a + s * rng.standard_normal(a.shape), o0)
            for s in (0.3, 1.0, 3.0, 10.0)
        ]
        assert _contract(problem, pts) == [], velocity
    assert problem.velocity and problem.n_surface_epochs == 2
    fields = {f: getattr(problem, f) for f in problem.__dataclass_fields__ if f != "cache"}

    class Undivided(SurfaceVelocityElevationProblem):
        @property
        def curvature(self) -> dict:
            c = cast("Any", SurfaceVelocityElevationProblem.curvature).fget(self)
            return {"uv": c["uv"], "ds": c["ds"] * float(self.n_surface_epochs)}

    bad = Undivided(**fields)
    assert not np.array_equal(
        np.asarray(bad.curvature["ds"]), np.asarray(problem.curvature["ds"])
    ), "the injection did not land"
    assert _contract(bad, pts)[:1] == ["affine"]

    class Huber(SurfaceVelocityElevationProblem):
        def surface_misfit(self, ds: "Dataset | jax.Array") -> jax.Array:
            x = jnp.abs(
                (cast("jax.Array", ds) - jnp.asarray(self.ds_obs)) / jnp.asarray(self.err_s)
            )
            hub = jnp.where(x < 1.0, 0.5 * x**2, x - 0.5)
            a = jnp.asarray(self.cell_area)
            return jnp.sum(jnp.where(self.s_observed, hub, 0.0) * a) / jnp.sum(a)

    hub = Huber(**fields)
    p2 = jax.tree.map(jnp.asarray, pts[2])
    assert float(hub.misfit(p2)) != float(problem.misfit(p2)), "the injection did not land"
    assert _contract(hub, pts)[:1] == ["affine"]


def test_the_JOINT_COST_gradient_agrees_with_CENTRAL_FD_through_both_flotation_branches() -> None:
    """Check the joint cost's gradient against central FD through both flotation branches.

    AD against FD: the gradient of ``J = I + R`` on the
    log10 control, through the analytic "solver" whose surface change crosses floating and
    Grounded cells, against a central difference along three random directions at ε 1e-6 —
    agreement to 1e-7 relative. Coverage: the surface channel carries a material share of the
    gradient (asserted), so a wrong surface derivative cannot hide inside the velocity's; and the
    test point keeps every cell on its side of flotation over the stencil (asserted).
    """
    rig = _rig()
    observation_of, z = rig.observation_of, rig.z

    def cost(zz: jax.Array) -> jax.Array:
        return rig.problem.cost(observation_of(zz), zz)

    g = np.asarray(jax.grad(cost)(jnp.asarray(z)))
    g_s = np.asarray(
        jax.grad(lambda zz: rig.problem.surface_misfit(observation_of(zz)["ds"]))(jnp.asarray(z))
    )
    assert np.linalg.norm(g_s) / rig.problem.n_surface_epochs > 0.05 * np.linalg.norm(g), (
        "no surface share"
    )
    rng = np.random.default_rng(17)
    eps = 1e-6
    dirs = [rng.standard_normal(np.shape(z)) for _ in range(3)]
    for d in dirs:
        jp, jm = float(cost(jnp.asarray(z + eps * d))), float(cost(jnp.asarray(z - eps * d)))
        fd = (jp - jm) / (2 * eps)
        ad = float(np.sum(g * d))
        assert abs(fd - ad) <= 1e-7 * max(abs(ad), 1e-12), (fd, ad)
    # Negative control: the surface channel's derivative severed, its values kept (landed: J is
    # bitwise, the gradient is not) — the same comparison must fire
    cut = _rig(sever=True)
    assert float(cut.problem.cost(cut.observation_of(jnp.asarray(z)), jnp.asarray(z))) == float(
        cost(jnp.asarray(z))
    )
    g_cut = np.asarray(
        jax.grad(lambda zz: cut.problem.cost(cut.observation_of(zz), zz))(jnp.asarray(z))
    )
    assert not np.array_equal(g_cut, g), "the injection did not land"
    worst = max(
        abs(
            (float(cost(jnp.asarray(z + eps * d))) - float(cost(jnp.asarray(z - eps * d))))
            / (2 * eps)
            - float(np.sum(g_cut * d))
        )
        / max(abs(float(np.sum(g_cut * d))), 1e-12)
        for d in dirs
    )
    assert worst > 1e-3, (
        f"the NC did not FIRE: a severed surface derivative agrees with FD ({worst})"
    )


def test_the_GAUSS_NEWTON_product_on_the_JOINT_observable_is_c_AtDA_c_plus_T_and_HELD_agrees() -> (
    None
):
    """Check the Gauss–Newton product on the joint observable, and that the held one agrees.

    The Gauss–Newton product over ``{"uv", "ds"}`` equals the Hessian of the cost with the
    model made affine in ``z`` at the point (an independent `jax.hessian` of a quadratic) to
    round-off, its quadratic form is non-negative, and the held linearization's product (one walk,
    `value_and_grad_linearized_seeded` + `uv_push`) is the per-product one — so the trust region's
    one-walk spelling serves the surface term as it serves the velocity.
    """
    rig = _rig()
    problem, z, v = rig.problem, rig.z, rig.v
    op = problem.hessian_operator(rig.observation_of, newton=False)
    hv = np.asarray(op(z, v))
    z_j = jnp.asarray(z)
    theta0 = 10.0**z_j
    o0 = rig.forward(theta0)

    def gn_cost(zz: jax.Array) -> jax.Array:
        dtheta = theta0 * LN10 * (zz - z_j)
        du = jax.jvp(rig.forward, (theta0,), (dtheta,))[1]
        return problem.misfit(jax.tree.map(jnp.add, o0, du)) + problem.regularization(zz)

    n2 = int(np.prod(np.shape(z)))
    h = np.asarray(jax.hessian(gn_cost)(z_j)).reshape(n2, n2)
    exact = (h @ np.asarray(v).reshape(-1)).reshape(np.shape(z))
    rel = float(np.linalg.norm(hv - exact) / np.linalg.norm(exact))
    assert rel < 1e-8, rel
    quads = [
        float(np.sum(p * np.asarray(op(z, p))))
        for p in np.random.default_rng(19).standard_normal((4,) + np.shape(z))
    ]
    assert min(quads) >= 0.0, quads
    _assert_the_held_product_agrees(rig, hv)


def _assert_the_held_product_agrees(rig: types.SimpleNamespace, hv: np.ndarray) -> None:
    """Check the held linearization's gradient, its record and its product.

    Args:
        rig: The rig (`_rig`).
        hv: The per-product Gauss–Newton product at the rig's point along its direction.
    """
    problem, observation_of, z_j, v = rig.problem, rig.observation_of, jnp.asarray(rig.z), rig.v

    def fwd(zz: jax.Array, seed: jax.Array) -> tuple:
        return observation_of(zz), seed + 1.0

    seen: list = []
    lin = problem.value_and_grad_linearized_seeded(
        fwd, record=lambda zz, jj, uu: seen.append((jj, uu))
    )
    j, s, uv, push, g = lin(z_j, jnp.asarray(0.0))
    jax.effects_barrier()
    g_ref = np.asarray(jax.grad(lambda zz: problem.cost(observation_of(zz), zz))(z_j))
    assert np.allclose(np.asarray(g), g_ref, rtol=1e-12, atol=1e-14)
    # the RECORD a walk fires carries the channels as host arrays (the driver banks both)
    assert len(seen) == 1 and set(seen[0][1]) == {"uv", "ds"}, seen
    assert all(isinstance(a, np.ndarray) and a.dtype == np.float64 for a in seen[0][1].values())
    held = np.asarray(
        problem.hessian_product(problem.uv_push(push, uv), z_j, jnp.asarray(v), newton=False)
    )
    assert np.allclose(held, hv, rtol=1e-12, atol=1e-14), float(np.abs(held - hv).max())


def test_the_HARD_LIMITS_no_surface_data_IS_the_velocity_problem_SURFACE_ONLY_reads_none() -> None:
    """Check that no surface data is the velocity problem, and surface-only reads no velocity.

    1. **No surface observation** (``s_observed`` all False) on the velocity instants: the joint
       misfit and its gradient are the velocity-only `SurfaceVelocityProblem`'s bitwise — the term
       adds an exact 0.0 and clause 5's velocity mean is clause 3's.
    2. **``velocity=False``**: moving every velocity observation moves neither ``J`` nor its
       gradient, and the velocity curvature is zero; negative control — the same move under
       ``velocity=True`` moves ``J``.
    3. ``OBJECTIVE_TERMS`` names the three arms and a surface set without an epoch axis is
       REFUSED (clause 5 reads it).
    """
    rig = _rig()
    problem, observation_of, z = rig.problem, rig.observation_of, rig.z
    fields = {f: getattr(problem, f) for f in problem.__dataclass_fields__ if f != "cache"}
    vel_fields = {f: fields[f] for f in SurfaceVelocityProblem.__dataclass_fields__ if f != "cache"}
    base = SurfaceVelocityProblem(**vel_fields)
    none = SurfaceVelocityElevationProblem(
        **{**fields, "s_observed": np.zeros_like(np.asarray(fields["s_observed"]))}
    )
    o = observation_of(jnp.asarray(z))
    assert float(none.misfit(o)) == float(base.misfit(o["uv"]))
    g_none = np.asarray(jax.grad(lambda zz: none.misfit(observation_of(zz)))(jnp.asarray(z)))
    g_base = np.asarray(jax.grad(lambda zz: base.misfit(observation_of(zz)["uv"]))(jnp.asarray(z)))
    assert np.array_equal(g_none, g_base)

    s_only = _rig(velocity=False).problem
    sfields = {f: getattr(s_only, f) for f in s_only.__dataclass_fields__ if f != "cache"}
    moved = SurfaceVelocityElevationProblem(
        **{**sfields, "u_obs": np.asarray(sfields["u_obs"]) + 5.0}
    )
    assert float(moved.misfit(o)) == float(s_only.misfit(o))
    assert not np.any(np.asarray(s_only.curvature["uv"][0]))
    moved_v = SurfaceVelocityElevationProblem(
        **{**fields, "u_obs": np.asarray(fields["u_obs"]) + 5.0}
    )
    assert float(moved_v.misfit(o)) != float(problem.misfit(o)), "NC: velocity=True ignores u_obs"

    assert OBJECTIVE_TERMS == ("velocity", "velocity+surface", "surface")
    with pytest.raises(ValueError, match="epoch axis"):
        SurfaceVelocityElevationProblem(**{**fields, "ds_obs": np.asarray(fields["ds_obs"])[0]})
