"""MALI's post-solve velocity cap, ``limit_fast_ice``, held to MALI's capped records.

The cap (``mpas_li_velocity.F:646``, ``:1027-1144``) is
``parameterizations.velocity_cap.limit_fast_ice``.
The rows here hold the law and its wiring:
- the law against MALI's own capped records, on two banks, with negative controls;
- bitwise identity where the cap does not bind, in value and in cotangent;
- its derivative against central FD;
- the Config field, the census entry, and the FO arm's wrapper.

The banks and literal inputs, 0 solves.
"""

import ast
import os
import pathlib
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.mesh.fem import EdgeInterp, apply_edge_projection, depth_average
from jaxmali.parameterizations.velocity_cap import limit_fast_ice

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.core.state import ModelState
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Process
    from jaxmali.solver.fo.head import FOBackend

_CAP = 5.0e4  # m/a: 0.00159 m/s is 50,142 m/a


def _field(seed: int = 3) -> tuple:
    """Build a cell x interface field with two cells over the cap.

    A still (Dirichlet-zero) cell sits beside them, and edges join them in both orientations.

    Args:
        seed: The generator's seed.

    Returns:
        The velocity, the edges' cells, the projection, the layer fractions, the kept edges, the
        edges' interface velocities, the edge velocity, the layer velocities and the friction
        flux.
    """
    rng = np.random.default_rng(seed)
    nc, nif, ne = 12, 4, 20
    u = rng.normal(0.0, 300.0, (nc, nif, 2))
    u[2] *= 400.0
    u[7] *= 150.0
    u[5] = 0.0
    coe = np.stack([rng.integers(0, nc, ne), rng.integers(0, nc, ne)], 1)
    coe[0], coe[1], coe[2] = [2, 5], [7, 2], [5, 7]
    tri = rng.integers(0, nc, (ne, 3))
    tri[:, 0], tri[:, 1] = coe[:, 0], coe[:, 1]
    ang = rng.uniform(0.0, 2.0 * np.pi, ne)
    interp = EdgeInterp(
        tri,
        rng.dirichlet(np.ones(3), ne),
        np.stack([np.cos(ang), np.sin(ang)], 1),
        np.ones(ne, bool),
    )
    frac = np.array([0.2, 0.5, 0.3])
    keep = rng.random(ne) > 0.2
    nv = np.asarray(apply_edge_projection(interp, u[..., 0], u[..., 1]))
    u_edge = np.where(keep, np.asarray(depth_average(cast("jax.Array", nv), frac)), 0.0)
    u_layer = np.where(keep[None, :], (0.5 * (nv[:, :-1] + nv[:, 1:])).T, 0.0)
    fric = rng.random(nc) * 0.1
    return u, coe, interp, frac, keep, nv, u_edge, u_layer, fric


def _capped(u: np.ndarray) -> np.ndarray:
    """The cells over the cap: their largest interface speed above it.

    Args:
        u: The cell x interface velocity.

    Returns:
        Whether each cell is capped.
    """
    return np.sqrt(u[..., 0] ** 2 + u[..., 1] ** 2).max(axis=1) > _CAP


def _unbound_field() -> types.SimpleNamespace:
    """Build `_field`'s parts the law takes, and check the cap returns them where it does not bind.

    Returns:
        The velocity, the edges' cells, the projection, the layer fractions, the edge
        velocity, the layer velocities and the friction flux.
    """
    u, coe, interp, frac, _keep, _nv, u_edge, u_layer, fric = _field()
    out = _law(u, (coe, interp, frac), (u_edge, u_layer, fric), cap=1.0e12)
    for got, want in zip(out, (u, u_edge, u_layer, fric)):
        assert np.array_equal(np.asarray(got), want)
    return types.SimpleNamespace(
        u=u, coe=coe, interp=interp, frac=frac, u_edge=u_edge, u_layer=u_layer, fric=fric
    )


def _weighted_field() -> types.SimpleNamespace:
    """Build `_field`'s parts the law takes, and the weights of a functional of its outputs.

    Returns:
        The velocity, the edges' cells, the projection, the layer fractions, the edge velocity, the
        layer velocities and the friction flux, the generator, and the weights of the edge velocity,
        the layer velocities and the velocity.
    """
    u, coe, interp, frac, _keep, _nv, u_edge, u_layer, fric = _field()
    rng = np.random.default_rng(11)
    w1, w2, w3 = (
        rng.normal(size=u_edge.shape),
        rng.normal(size=u_layer.shape),
        rng.normal(size=u.shape),
    )
    return types.SimpleNamespace(
        u=u,
        coe=coe,
        interp=interp,
        frac=frac,
        u_edge=u_edge,
        u_layer=u_layer,
        fric=fric,
        rng=rng,
        w1=w1,
        w2=w2,
        w3=w3,
    )


def _touched_field() -> types.SimpleNamespace:
    """Build `_field`'s parts the law takes, its touched edges, and the full capacity's law on it.

    Returns:
        The velocity, the edges' cells, the projection, the layer fractions, the edge velocity, the
        layer velocities and the friction flux, the touched edges, and the law's outputs.
    """
    u, coe, interp, frac, _keep, _nv, u_edge, u_layer, fric = _field()
    touched = _capped(u)[coe].any(1)
    exact = _law(u, (coe, interp, frac), (u_edge, u_layer, fric))
    assert int(touched.sum()) <= coe.shape[0] and np.isfinite(np.asarray(exact[1])).all()
    return types.SimpleNamespace(
        u=u,
        coe=coe,
        interp=interp,
        frac=frac,
        u_edge=u_edge,
        u_layer=u_layer,
        fric=fric,
        touched=touched,
        exact=exact,
    )


def _law(
    u: np.ndarray | jax.Array,
    geometry: tuple,
    flow: tuple,
    cap: float | jax.Array = _CAP,
    n_max: int | None = None,
) -> tuple:
    """Apply the cap to a field.

    Args:
        u: The cell x interface velocity.
        geometry: The edges' cells, the projection and the layer fractions.
        flow: The edge velocity, the layer velocities and the friction flux.
        cap: The cap.
        n_max: The law's capacity in touched edges, or None for its default.

    Returns:
        The capped velocity, edge velocity, layer velocities and friction flux.
    """
    coe, interp, frac = geometry
    u_edge, u_layer, fric = flow
    return limit_fast_ice(
        jnp.asarray(u),
        jnp.asarray(u_edge),
        edge_cells=coe,
        edge_interp=interp,
        layer_fractions=frac,
        cap=cast("float", cap),
        u_layer=jnp.asarray(u_layer),
        basal_friction_flux=jnp.asarray(fric),
        max_touched_edges=n_max,
    )


def _rel(a: np.ndarray | jax.Array, b: np.ndarray | jax.Array) -> float:
    """Measure the largest difference relative to the largest value of the second.

    Args:
        a: The value.
        b: The reference.

    Returns:
        The relative difference.
    """
    b = np.asarray(b)
    return float(np.max(np.abs(np.asarray(a) - b)) / max(np.max(np.abs(b)), 1e-300))


#: The cap's banks: MALI's cap binding on fast cells, and on cells with basal friction
_CAP_BANKS = ("mali_velocity_cap", "mali_velocity_cap_friction")
#: The bank rows' negative controls: each changes one passage of the law
_CAP_DEFECTS = {
    "edge_factor_of_the_first_cell": (
        "(ctx.s[e1][:, None] * v1 + ctx.s[e2][:, None] * v2) / jnp.where(scaled, den, 1.0)",
        "ctx.s[e1][:, None] + 0.0 * v1",
    ),
    "second_speed_by_the_first_factor": (
        "ctx.s[e1][:, None] * v1 + ctx.s[e2][:, None] * v2",
        "ctx.s[e1][:, None] * v1 + ctx.s[e1][:, None] * v2",
    ),
    "friction_by_the_factor_once": ("q * ctx.s * ctx.s", "q * ctx.s"),
}


@pytest.fixture(scope="module")
def cap_banks(mali_bank: Callable[..., tuple[dict, dict]]) -> dict[str, tuple[dict, dict]]:
    """The cap's banks, by name.

    Args:
        mali_bank: The reader of MALI's banks.

    Returns:
        Each bank's leaves and arrays.
    """
    return {name: mali_bank(name) for name in _CAP_BANKS}


def _cap_on_bank(
    bank: tuple[dict, dict], law: Callable[..., tuple] = limit_fast_ice
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The law's outputs on a bank's uncapped record, beside MALI's capped record.

    The uncapped twin solves the capped run's startup state, which the cap does not read before the
    solve, so the twin's record is what MALI's cap read. The law takes MALI's velocity, its edge
    velocity through the model's depth average and layer means, and its friction flux, on the
    edges whose two cells are in the bank's patch. The projection is the head's on the bank's
    regular mesh, each edge's two-cell mean.

    Args:
        bank: The leaves and arrays.
        law: The cap, or a changed copy of it.

    Returns:
        The law's output and MALI's, for the velocity, the edge velocity, the layers' and the
        friction flux.
    """
    leaves, a = bank
    pair, interp = _bank_projection(a)
    frac = a["mesh.layerThicknessFractions"]
    inside = (a["mesh.cellsOnEdge"] > 0).all(axis=1)
    seed = {
        r: np.stack([a[f"{r}.uReconstructX"], a[f"{r}.uReconstructY"]], -1)
        for r in ("free", "capped")
    }
    nv = {r: a[f"{r}.normalVelocity"][inside] for r in ("free", "capped")}
    projected = np.asarray(
        apply_edge_projection(interp, seed["free"][..., 0], seed["free"][..., 1])
    )
    live = (nv["free"] != 0.0).any(axis=1)
    assert np.abs(projected - nv["free"])[live].max() <= 8 * np.spacing(np.abs(nv["free"]).max())

    def layers(v: np.ndarray) -> np.ndarray:
        return (0.5 * (v[:, :-1] + v[:, 1:])).T

    out = law(
        jnp.asarray(seed["free"]),
        jnp.asarray(depth_average(nv["free"], frac)),
        edge_cells=pair,
        edge_interp=interp,
        layer_fractions=frac,
        cap=float(leaves["run"]["options"]["config_unrealistic_velocity"]),
        u_layer=jnp.asarray(layers(nv["free"])),
        basal_friction_flux=jnp.asarray(a["free.basalFrictionFlux"]),
    )
    want = (
        seed["capped"],
        np.asarray(depth_average(nv["capped"], frac)),
        layers(nv["capped"]),
        a["capped.basalFrictionFlux"],
    )
    names = ("velocity", "edge", "layers", "friction")
    return {n: (np.asarray(got), w) for n, got, w in zip(names, out, want, strict=True)}


def _bank_projection(a: dict) -> tuple[np.ndarray, EdgeInterp]:
    """Build the head's projection on a bank's regular mesh, each inner edge's two-cell mean.

    Args:
        a: The bank's arrays.

    Returns:
        The inner edges' cells and the projection.
    """
    pair = a["mesh.cellsOnEdge"][(a["mesh.cellsOnEdge"] > 0).all(axis=1)] - 1
    x, y = a["mesh.xCell"], a["mesh.yCell"]
    normal = np.stack([x[pair[:, 1]] - x[pair[:, 0]], y[pair[:, 1]] - y[pair[:, 0]]], 1)
    interp = EdgeInterp(
        np.stack([pair[:, 0], pair[:, 1], pair[:, 0]], 1),
        np.tile([0.5, 0.5, 0.0], (len(pair), 1)),
        normal / np.hypot(normal[:, 0], normal[:, 1])[:, None],
        np.ones(len(pair), bool),
    )
    return pair, interp


def _cap_misses(results: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, int]:
    """The values where the law's output is not MALI's, per output.

    MALI's build computes each speed as written, and reproduces its capped velocity bitwise from
    the uncapped record in plain double arithmetic; the compiled law contracts ``u**2 + v**2``
    into a fused multiply-add, which moves a speed by one unit in the last place and the scaled
    velocity by up to two (measured: 2, the fused spelling matching the law's bitwise count). The
    bands follow from that: the velocity at two units of each value; the friction flux, scaled by
    the factor squared, at four of each value (measured: 3); and the edge and layer velocities,
    whose depth averages and layer means cancel, at four units of each output's largest value
    (measured: 3). Where MALI's output is zero, the law's is.

    Args:
        results: The law's output and MALI's, per output.

    Returns:
        The count beyond the band, per output.
    """
    misses = {}
    for name, (got, want) in results.items():
        ulp = (
            np.spacing(np.abs(want))
            if name in ("velocity", "friction")
            else np.spacing(np.abs(want).max())
        )
        band = (2.0 if name == "velocity" else 4.0) * ulp
        misses[name] = int(((np.abs(got - want) > band) | ((got == 0.0) != (want == 0.0))).sum())
    return misses


@pytest.mark.parametrize("name", _CAP_BANKS)
def test_the_cap_is_MALIs_limit_fast_ice_on_its_bank(
    cap_banks: dict[str, tuple[dict, dict]], name: str
) -> None:
    """Check the law is MALI's ``limit_fast_ice`` on each of its banks.

    The law is MALI's ``limit_fast_ice`` on MALI's capped startup record of the 2 km MISMIP+
    case, the cap at 2.3e-5 m/s (binding on 265 fast cells) and at 9.0e-8 m/s (on 3,313, eleven
    of them with basal friction).

    The fixture exercises the cap: every class of the bank is in its patch, the capped cells'
    velocity and the edges beside them change in MALI's output, an edge joins a capped cell and a
    still one, and on the second bank MALI's friction flux changes on capped cells with friction.

    Args:
        cap_banks: Each bank's leaves and arrays.
        name: The bank.
    """
    leaves, a = cap_banks[name]
    assert leaves["provenance"]["mpas_li_git_commit"].startswith("fab1754df3")
    results = _cap_on_bank(cap_banks[name])
    for cls in ("capped", "moving_beside_capped", "still_beside_capped", "free"):
        assert a[f"class.{cls}"].size, cls
    capped = a["class.capped"]
    assert (a["capped.uReconstructX"][capped] != a["free.uReconstructX"][capped]).all()
    changed = {k: int((w != g).sum()) for k, (g, w) in results.items()}
    assert (a["capped.normalVelocity"] != a["free.normalVelocity"]).any(), "no edge moves"
    if name.endswith("friction"):
        cf = a["class.capped_friction"]
        assert (a["capped.basalFrictionFlux"][cf] != a["free.basalFrictionFlux"][cf]).all()
        assert (a["capped.basalFrictionFlux"][cf] > 0.0).all()
    misses = _cap_misses(results)
    sizes = {k: v[1].size for k, v in results.items()}
    print(f"\n{name}: values {sizes}, beyond the band {misses}, law vs MALI differing {changed}")
    assert not any(misses.values()), misses


@pytest.mark.parametrize("defect", sorted(_CAP_DEFECTS))
def test_the_cap_row_is_red_on_a_defect(
    cap_banks: dict[str, tuple[dict, dict]], defect: str
) -> None:
    """Check each defect, injected into the law's module, is red on the banks.

    Args:
        cap_banks: Each bank's leaves and arrays.
        defect: The defect.
    """
    from test_fct import module_with

    import jaxmali.parameterizations.velocity_cap as velocity_cap

    changed: types.ModuleType = module_with(velocity_cap, *_CAP_DEFECTS[defect])
    misses = {n: _cap_misses(_cap_on_bank(b, changed.limit_fast_ice)) for n, b in cap_banks.items()}
    print(f"\n{defect}: {misses}")
    assert sum(sum(m.values()) for m in misses.values()) > 0


def test_the_cap_is_BITWISE_where_it_does_not_bind_in_value_and_in_cotangent() -> None:
    """Check the cap is its inputs bitwise where it does not bind, in value and in cotangent."""
    f = _unbound_field()
    # An eager call where nothing binds returns its inputs themselves (an eager call builds one
    # executable per primitive, ~1.4 MB each on rank 0)...
    ul_in, q_in = jnp.asarray(f.u_layer), jnp.asarray(f.fric)
    eager = limit_fast_ice(
        jnp.asarray(f.u),
        jnp.asarray(f.u_edge),
        edge_cells=f.coe,
        edge_interp=f.interp,
        layer_fractions=f.frac,
        cap=1.0e12,
        u_layer=ul_in,
        basal_friction_flux=q_in,
    )
    assert eager[2] is ul_in and eager[3] is q_in
    # ...and a traced call takes the whole law (negative control: new arrays, the same values)
    traced = jax.jit(
        lambda a, b: limit_fast_ice(
            a,
            b,
            edge_cells=f.coe,
            edge_interp=f.interp,
            layer_fractions=f.frac,
            cap=1.0e12,
            u_layer=ul_in,
            basal_friction_flux=q_in,
        )
    )(jnp.asarray(f.u), jnp.asarray(f.u_edge))
    assert traced[2] is not ul_in and np.array_equal(np.asarray(traced[2]), f.u_layer)
    # untouched edges and uncapped cells are their inputs exactly at a binding state too
    out_b = _law(f.u, (f.coe, f.interp, f.frac), (f.u_edge, f.u_layer, f.fric))
    capped = _capped(f.u)
    touched = capped[f.coe].any(1)
    assert np.array_equal(np.asarray(out_b[1])[~touched], f.u_edge[~touched])
    assert np.array_equal(np.asarray(out_b[0])[~capped], f.u[~capped])
    # the cotangent passes through unchanged where nothing binds
    ct = np.random.default_rng(9).normal(size=f.u_edge.shape)
    _, pull = jax.vjp(
        lambda ue: _law(f.u, (f.coe, f.interp, f.frac), (ue, f.u_layer, f.fric), cap=1.0e12)[1],
        jnp.asarray(f.u_edge),
    )
    assert np.array_equal(np.asarray(pull(jnp.asarray(ct))[0]), ct)
    # Inside A trace, as the model's scan calls it: the host constants must stay host-side
    # (`jnp.asarray(layer_fractions)` is staged as a tracer under jit, and `depth_average` reads it
    # with `np.asarray`). Compiled, the untouched outputs are still their inputs exactly; the capped
    # edges agree with the eager evaluation at round-off (a compiled program's arithmetic)
    jitted = jax.jit(
        lambda uu, c: _law(uu, (f.coe, f.interp, f.frac), (f.u_edge, f.u_layer, f.fric), cap=c)[1]
    )
    assert np.array_equal(np.asarray(jitted(jnp.asarray(f.u), 1.0e12)), f.u_edge)
    got = np.asarray(jitted(jnp.asarray(f.u), _CAP))
    assert np.array_equal(got[~touched], f.u_edge[~touched])
    assert _rel(got, out_b[1]) <= 1e-13


def test_the_caps_derivative_matches_central_FD_where_it_binds() -> None:
    """Check the cap's derivative against central FD where it binds, and past its capacity."""
    f = _weighted_field()

    def J(useed: jax.Array) -> jax.Array:
        s_, ue_, ul_, fr_ = _law(useed, (f.coe, f.interp, f.frac), (f.u_edge, f.u_layer, f.fric))
        return jnp.sum(ue_ * f.w1) + jnp.sum(ul_ * f.w2) + jnp.sum(s_ * f.w3) + jnp.sum(fr_)

    g = np.asarray(jax.grad(J)(jnp.asarray(f.u)))
    assert np.isfinite(g).all(), "a zero speed's norm leaked a non-finite cotangent"
    d = f.rng.normal(size=f.u.shape)
    h = 1.0e-3
    fd = (float(J(jnp.asarray(f.u + h * d))) - float(J(jnp.asarray(f.u - h * d)))) / (2.0 * h)
    ad = float(np.sum(g * d))
    assert abs(ad - fd) <= 1.0e-6 * abs(fd), f"AD {ad!r} vs FD {fd!r}"

    # Past its capacity (two edges a chunk, three chunks) the derivative is the full capacity's:
    # reverse, forward and the HVP's jvp-of-grad through the overflow's scan
    def J2(useed: jax.Array) -> jax.Array:
        s_, ue_, ul_, fr_ = _law(
            useed, (f.coe, f.interp, f.frac), (f.u_edge, f.u_layer, f.fric), n_max=2
        )
        return jnp.sum(ue_ * f.w1) + jnp.sum(ul_ * f.w2) + jnp.sum(s_ * f.w3) + jnp.sum(fr_)

    g2 = np.asarray(jax.grad(J2)(jnp.asarray(f.u)))
    assert np.max(np.abs(g2 - g)) <= 1e-15 * np.max(np.abs(g)), np.max(np.abs(g2 - g))
    jv2 = float(jax.jvp(J2, (jnp.asarray(f.u),), (jnp.asarray(d),))[1])
    assert abs(jv2 - fd) <= 1.0e-6 * abs(fd), f"JVP {jv2!r} vs FD {fd!r}"
    hv = np.asarray(jax.jvp(jax.grad(J), (jnp.asarray(f.u),), (jnp.asarray(d),))[1])
    hv2 = np.asarray(jax.jvp(jax.grad(J2), (jnp.asarray(f.u),), (jnp.asarray(d),))[1])
    assert np.max(np.abs(hv2 - hv)) <= 1e-15 * max(np.max(np.abs(hv)), 1e-300)


def test_the_cap_computes_on_its_TOUCHED_EDGES_only_and_runs_MALIs_law_PAST_its_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the cap computes on its touched edges only, and runs MALI's law past its capacity.

    Where the cap never binds it must cost no memory: the law carries the touched edges' ratios
    out of its cond and scales the velocity arrays in place, so the compiled law's temporaries are
    sized by its capacity, not by the mesh. A state touching more edges than that takes the rest in
    further chunks of the same size, as MALI caps every cell (`mpas_li_velocity.F:1112-1140`); a
    refusal there would hand the next solve NaN velocities, read as a diverged state.

    Args:
        monkeypatch: The fixture that removes the backward's rematerialisation.
    """
    f = _touched_field()
    # Past the capacity: chunks of two and of one fewer than the touched count are the full
    # capacity's law bitwise, eager and compiled (the bank rows hold the full capacity's to MALI's).
    # (A chunk of one edge reads 1 ulp off on u_edge: its depth average is a one-row dot, lowered
    # apart.)
    assert f.touched.sum() >= 5, f.touched.sum()
    full = _law(f.u, (f.coe, f.interp, f.frac), (f.u_edge, f.u_layer, f.fric), n_max=f.coe.shape[0])
    for n in (2, int(f.touched.sum()) - 1):
        small = _law(f.u, (f.coe, f.interp, f.frac), (f.u_edge, f.u_layer, f.fric), n_max=n)
        jit = jax.jit(
            lambda uu, n=n: _law(
                uu, (f.coe, f.interp, f.frac), (f.u_edge, f.u_layer, f.fric), n_max=n
            )
        )
        jfull = jax.jit(
            lambda uu: _law(
                uu, (f.coe, f.interp, f.frac), (f.u_edge, f.u_layer, f.fric), n_max=f.coe.shape[0]
            )
        )
        for a, b, ja, jb in zip(small, full, jit(jnp.asarray(f.u)), jfull(jnp.asarray(f.u))):
            assert np.array_equal(np.asarray(a), np.asarray(b)), n
            assert np.array_equal(np.asarray(ja), np.asarray(jb)), n
    one = _law(f.u, (f.coe, f.interp, f.frac), (f.u_edge, f.u_layer, f.fric), n_max=1)
    assert _rel(one[1], full[1]) <= 1e-15 and np.isfinite(np.asarray(one[1])).all()
    # a case without layers (no thermal process) takes the same law on what it has — the
    # twins found the empty layer stack
    bare = limit_fast_ice(
        jnp.asarray(f.u),
        jnp.asarray(f.u_edge),
        edge_cells=f.coe,
        edge_interp=f.interp,
        layer_fractions=f.frac,
        cap=_CAP,
    )
    assert bare[2] is None and bare[3] is None
    assert np.array_equal(np.asarray(bare[0]), np.asarray(f.exact[0]))
    assert np.array_equal(np.asarray(bare[1]), np.asarray(f.exact[1]))

    _assert_the_temporaries_are_the_capacitys(monkeypatch)


def _assert_the_temporaries_are_the_capacitys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check the compiled law's temporaries, forward and backward, are sized by its capacity.

    Args:
        monkeypatch: The fixture that removes the backward's rematerialisation.
    """
    # The temporaries are the capacity'S: a mesh of 40,000 edges (past the 1,024-edge floor,
    # so the default capacity is n_edges / 32), compiled only. One per-edge × interface f64
    # array is the bound; the full capacity is the negative control
    rng = np.random.default_rng(5)
    nc, ne, nif = 13000, 40000, 6
    big = EdgeInterp(
        rng.integers(0, nc, (ne, 3)),
        rng.dirichlet(np.ones(3), ne),
        rng.normal(size=(ne, 2)),
        np.ones(ne, bool),
    )
    ec = rng.integers(0, nc, (ne, 2))
    args = (
        jnp.asarray(rng.normal(size=(nc, nif, 2))),
        jnp.asarray(rng.normal(size=ne)),
        jnp.asarray(rng.normal(size=(nif - 1, ne))),
    )

    def temp(n_max: int | None) -> int:
        f = jax.jit(
            lambda s_, e_, l_: limit_fast_ice(
                s_,
                e_,
                edge_cells=ec,
                edge_interp=big,
                layer_fractions=np.full(nif - 1, 0.2),
                cap=_CAP,
                u_layer=l_,
                max_touched_edges=n_max,
            )
        )
        return cast("Any", f.lower(*args).compile().memory_analysis()).temp_size_in_bytes

    bound = ne * nif * 8
    t_default, t_full = temp(None), temp(ne)
    assert t_default < bound, f"temp {t_default} B >= one per-edge x interface array {bound} B"
    assert t_full > 2 * bound, f"NEGATIVE CONTROL: the full capacity's temp read {t_full} B"

    # The overflow's chunks are computed again under A derivative, never held: the backward of the
    # default capacity stays within six per-edge x interface arrays (9.96 MB here, the scan's
    # carried cotangent). Negative control: without the rematerialisation the scan holds every
    # chunk's work (48.6 MB)
    def grad_temp() -> int:
        def loss(s_: jax.Array, e_: jax.Array, l_: jax.Array) -> jax.Array:
            a, b, c, _ = limit_fast_ice(
                s_,
                e_,
                edge_cells=ec,
                edge_interp=big,
                layer_fractions=np.full(nif - 1, 0.2),
                cap=_CAP,
                u_layer=l_,
            )
            return jnp.sum(a) + jnp.sum(b) + jnp.sum(c)

        g = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))
        return cast("Any", g.lower(*args).compile().memory_analysis()).temp_size_in_bytes

    t_grad = grad_temp()
    assert t_grad < 6 * bound, f"the default capacity's backward temp {t_grad} B >= {6 * bound} B"
    monkeypatch.setattr(jax, "checkpoint", lambda f, *a, **k: f)
    t_held = grad_temp()
    assert t_held > 6 * bound, f"NEGATIVE CONTROL: the unrematerialised backward read {t_held} B"


def test_the_binding_SHARES_the_heads_projection_and_maps_mesh_edges_to_its_rows(
    tmp_path: pathlib.Path,
) -> None:
    """Check the binding shares the head's projection and maps the mesh's edges to its rows.

    A copy of the projection would hold tens of MB on rank 0 at production size. The binding
    takes the FO head's own arrays (identity, not equality) and the file's edge map; the law reads
    row ``edge_rows[e]`` for mesh edge ``e``.

    Args:
        tmp_path: The case directory.
    """
    from jaxmali.solver.factory import fast_ice_limit

    u, coe, mesh_interp, frac, _keep, _nv, u_edge, u_layer, fric = _field()
    ne, rows = _grid_with_two_dropped_edges(tmp_path, coe, frac)

    def _file_rows(a: np.ndarray) -> np.ndarray:
        out = np.zeros((ne + 2,) + a.shape[1:], a.dtype)
        out[rows] = a
        return np.ascontiguousarray(out)

    class _Head:
        interp = EdgeInterp(*(_file_rows(np.asarray(a)) for a in mesh_interp))

    lim = fast_ice_limit(str(tmp_path), None, cast("FOBackend | None", _Head()))
    assert all(a is b for a, b in zip(cast("Any", lim).keywords["edge_interp"], _Head.interp))
    assert cast("Any", lim).keywords["edge_rows"].tolist() == rows.tolist()
    # through the map, the law on the file rows is the law on the mesh rows, bitwise
    got = lim(
        jnp.asarray(u),
        jnp.asarray(u_edge),
        edge_cells=coe,
        u_layer=jnp.asarray(u_layer),
        basal_friction_flux=jnp.asarray(fric),
        cap=_CAP,
    )
    want = _law(u, (coe, mesh_interp, frac), (u_edge, u_layer, fric))
    for g_, w_ in zip(got, want):
        assert np.array_equal(np.asarray(g_), np.asarray(w_))
    # Negative control: the identity map on the file rows reads the wrong rows
    off = limit_fast_ice(
        jnp.asarray(u),
        jnp.asarray(u_edge),
        edge_cells=coe,
        edge_interp=_Head.interp,
        layer_fractions=frac,
        cap=_CAP,
        u_layer=jnp.asarray(u_layer),
    )
    assert not np.array_equal(np.asarray(off[1]), np.asarray(want[1]))


def _grid_with_two_dropped_edges(
    tmp_path: pathlib.Path, coe: np.ndarray, frac: np.ndarray
) -> tuple[int, np.ndarray]:
    """Write a grid file whose edges are the mesh's and two boundary edges the mesh drops.

    Args:
        tmp_path: The case directory.
        coe: The mesh's edges' cells.
        frac: The layer fractions.

    Returns:
        The mesh's edge count and its edges' rows in the file.
    """
    import netCDF4

    # a file with two boundary edges the mesh drops (cellsOnEdge 0 = none), at rows 0 and 7
    ne = coe.shape[0]
    rows = np.array([r for r in range(ne + 2) if r not in (0, 7)])
    file_coe = np.zeros((ne + 2, 2), np.int32)
    file_coe[rows] = coe + 1
    with netCDF4.Dataset(tmp_path / "landice_grid.nc", "w") as g:
        g.createDimension("nEdges", ne + 2)
        g.createDimension("TWO", 2)
        g.createDimension("nVertLevels", frac.size)
        g.createVariable("cellsOnEdge", "i4", ("nEdges", "TWO"))[:] = file_coe
        g.createVariable("layerThicknessFractions", "f8", ("nVertLevels",))[:] = frac
    return ne, rows


def test_the_cap_is_the_DEFAULT_the_FO_arm_wraps_under_it_and_the_SIA_arm_REFUSES_it(
    tmp_path: pathlib.Path,
) -> None:
    """Check the cap is the default, the FO arm wraps under it, and the SIA arm refuses it.

    MALI's cap honours `config_unrealistic_velocity` as the default,
    ``velocity_cap_rule = limit_fast_ice`` (`core.config.FO_MODES`), with ``none`` a declared
    departure; the census moves the option to SUPPORTED. The FO arm wraps its velocity process under
    the mode alone, and the wrapper keeps the adaptive loop's declaration and refuses a seedless
    state. The SIA arm cannot honour it and refuses it by name. Nc: a namelist.jaxmali declaring
    ``none`` turns it off (and the SIA arm then passes the refusal), and an unknown value is
    refused.

    Args:
        tmp_path: The case directories.
    """
    from jaxmali.core import config as cfg_mod
    from jaxmali.core import coverage, variants
    from jaxmali.solver.base import limited_velocity_process
    from jaxmali.solver.capabilities import SolverRefusal
    from jaxmali.solver.factory import solver_from_case

    # the Config reads the case's value (MALI writes it with a leading zero and a comment)
    text = "&velocity_solver\n    config_unrealistic_velocity = 00.00159 ! 50 km/yr\n/\n"
    assert cfg_mod.namelist_value(text, "config_unrealistic_velocity") == pytest.approx(0.00159)
    assert cfg_mod.Config.__dataclass_fields__["unrealistic_velocity"].default == 0.01592356685
    assert "config_unrealistic_velocity" in coverage.SUPPORTED
    assert "config_unrealistic_velocity" not in coverage.IGNORED
    mode = variants.FO_MODES["velocity_cap_rule"]
    assert mode["default"] == "limit_fast_ice" and mode["values"] == {"none", "limit_fast_ice"}
    assert cfg_mod.Config.__dataclass_fields__["velocity_cap_rule"].default == "limit_fast_ice"
    assert cfg_mod.fo_modes_from_text(None)["velocity_cap_rule"] == "limit_fast_ice"
    assert cfg_mod.fo_modes_from_text("velocity_cap_rule = none\n")["velocity_cap_rule"] == "none"
    with pytest.raises(NotImplementedError):
        cfg_mod.fo_modes_from_text("velocity_cap_rule = sometimes\n")
    # The SIA arm refuses the default by name, before anything is built
    capped, uncapped = tmp_path / "capped", tmp_path / "uncapped"
    capped.mkdir()
    uncapped.mkdir()
    (uncapped / cfg_mod.FO_MODES_FILENAME).write_text("velocity_cap_rule = none\n")
    with pytest.raises(SolverRefusal, match="velocity_cap_rule"):
        solver_from_case("sia", template_dir=str(capped))
    # Nc: declaring `none` passes the refusal, and the SIA arm stops at its own config check
    with pytest.raises(NotImplementedError, match="the SIA backend needs") as e2:
        solver_from_case("sia", template_dir=str(uncapped))
    assert not isinstance(e2.value, SolverRefusal)
    # the FO arm wraps whichever velocity process it built, under the mode, and nothing else does
    src = open(os.path.join(os.path.dirname(cfg_mod.__file__), "..", "solver", "factory.py")).read()
    tree = ast.parse(src)
    calls = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "limited_velocity_process"
    ]
    assert len(calls) == 1 and ast.unparse(calls[0]) == (
        "limited_velocity_process(vel, fast_ice_limit(template_dir, config, backend))"
    ), [ast.unparse(c) for c in calls]
    guards = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.If)
        and "velocity_cap_rule" in ast.unparse(n.test)
        and any(c is calls[0] for b in n.body for c in ast.walk(b))
    ]
    assert len(guards) == 1 and ast.unparse(guards[0].test) == (
        "modes['velocity_cap_rule'] == 'limit_fast_ice'"
    ), [ast.unparse(g.test) for g in guards]

    # the wrapper keeps the adaptive loop's declaration and refuses a seedless state
    def _vel(
        _mesh: object, _config: object, state: object, _controls: object, _dt: float, _t: float
    ) -> object:
        return state

    cast("Any", _vel).refreshes_velocity = True
    lim = limited_velocity_process(
        cast("Process", _vel),
        lambda *a, **k: None,
    )
    assert cast("Any", lim).refreshes_velocity is True

    class _S:
        solver_seed = None

    with pytest.raises(NotImplementedError, match="threaded seed"):
        lim(cast("Mesh", None), None, cast("ModelState", _S()), None, 0.0, cast("jax.Array", 0.0))


def test_li_basal_friction_keeps_the_flux_on_GROUNDED_ICE_by_the_solves_mask_after_the_cap() -> (
    None
):
    """Check the friction flux is kept on grounded ice by the solve's mask, after the cap.

    MALI's ``li_basal_friction`` (``mpas_li_thermal.F:1754-1759``), called at the end of
    ``li_velocity_solve`` after the cap (``mpas_li_velocity.F:648``, ``:677``), keeps
    ``basalFrictionFlux`` where ``li_mask_is_grounded_ice(cellMask)`` and zeroes it elsewhere,
    whatever the traction there. The closure on literal columns (bare land, floating, grounded); the
    wrapper on the mask thickness an SSP-RK stage holds; the FO thermal arm composes it once, after
    the cap. Nc: the stage's own thickness instead of the held one keeps a cell MALI's held mask
    floats.
    """
    import functools

    from jaxmali.parameterizations.friction import grounded_ice_friction_flux
    from jaxmali.solver.base import grounded_friction_process

    rho: dict[str, Any] = dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)
    # bare land (Albany's margin neighbour), floating, grounded, grounded
    h = jnp.asarray([0.0, 100.0, 1000.0, 1200.0])
    bed = jnp.asarray([200.0, -500.0, -500.0, 200.0])
    q = jnp.asarray([3.0, 5.0, 7.0, 11.0])
    out = grounded_ice_friction_flux(q, h, bed, **rho)
    assert np.array_equal(np.asarray(out), [0.0, 0.0, 7.0, 11.0]), out

    class _St:
        def __init__(self, **kw: object) -> None:
            self.__dict__.update(kw)

        def with_(self, **kw: object) -> "_St":
            return _St(**{**self.__dict__, **kw})

    def _vel(
        _mesh: object, _config: object, state: _St, _controls: object, _dt: float, _t: float
    ) -> _St:
        return state.with_(basal_friction_flux=q)

    cast("Any", _vel).refreshes_velocity = True
    cast("Any", _vel).stage_masks = "held"
    g = grounded_friction_process(
        cast("Process", _vel),
        functools.partial(grounded_ice_friction_flux, bed_topography=bed, **rho),
    )
    assert cast("Any", g).refreshes_velocity is True and cast("Any", g).stage_masks == "held"
    st = _St(H=h, mask_thickness=None, basal_friction_flux=None)
    assert np.array_equal(
        np.asarray(
            g(
                cast("Mesh", None), None, cast("ModelState", st), None, 0.0, cast("jax.Array", 0.0)
            ).basal_friction_flux
        ),
        out,
    )
    # an SSP-RK stage: the step start's thickness floats column 2, the stage's grounds it
    held = st.with_(mask_thickness=jnp.asarray([0.0, 100.0, 100.0, 1200.0]))
    staged = g(
        cast("Mesh", None), None, cast("ModelState", held), None, 0.0, cast("jax.Array", 0.0)
    ).basal_friction_flux
    assert np.array_equal(np.asarray(staged), [0.0, 0.0, 0.0, 11.0]), staged
    # Nc: on the stage's own thickness the cell keeps its flux
    assert (
        float(grounded_ice_friction_flux(q, cast("jax.Array", cast("Any", held).H), bed, **rho)[2])
        == 7.0
    )
    # a process that sets no flux passes through
    none = grounded_friction_process(
        cast("Process", lambda *a: st),
        lambda *a: 1 / 0,
    )
    assert (
        none(cast("Mesh", None), None, cast("ModelState", st), None, 0.0, cast("jax.Array", 0.0))
        is st
    )

    # the factory composes it once, on the FO thermal arm, after the cap
    src = open(
        os.path.join(os.path.dirname(__file__), "../../src/jaxmali/solver/factory.py")
    ).read()
    tree = ast.parse(src)

    def calls(name: str) -> list[ast.Call]:
        return [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == name
        ]

    (gf,), (lim,) = calls("grounded_friction_process"), calls("limited_velocity_process")
    assert ast.unparse(gf) == (
        "grounded_friction_process(vel, _grounded_friction(template_dir, config, backend))"
    )
    assert gf.lineno > lim.lineno
    guard = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.If) and any(c is gf for b in n.body for c in ast.walk(b))
    ]
    assert [ast.unparse(n.test) for n in guard] == ["kind == 'fo'", "thermal"], [
        ast.unparse(n.test) for n in guard
    ]
