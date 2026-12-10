"""The heating's velocity pullback against FD where the velocity's Dirichlet values are not zero.

The internal heating's gradient reaches the velocity through
`FOSolveContext.dissipation_u_pullback`, which evaluates the dissipation's linearization with the
velocity's Dirichlet values applied at the Dirichlet nodes (`fo_heating_u_dirichlet = installed`,
the values the forward solved with). Where every Dirichlet value is zero, a pullback handed none
(the served worker's `dropped` branch) is the same, so only a case with non-zero Dirichlet
velocities can tell the two apart.

The fixture is `assemblytruth_humboldt3km`, MALI's humboldt-3km case staged with Albany's own state:
its grid carries non-zero Dirichlet velocities at its Dirichlet nodes (asserted) and its deck a
temperature-based flow rate. The cost is the heating weighted at random, its direction moves the
temperature and the friction only, so no mask changes along it, and the gradient is held to central
differences of the cost. The cost is curved along it: the departure falls as the step squared
(0.24, 0.039 and 0.0046 at steps of 1, 0.3 and 0.1), so the steps run from 0.1 to 0.003, where
truncation is below the band and the forward's stopping rule further below. Served and replicated
are bitwise one shape under `installed` (`test_fo_served`), so this row holds both. The control
hands the pullback zero Dirichlet values, the `dropped` branch's arithmetic, and reads red.
"""

import os
from collections.abc import Callable, Iterator

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fo_thermal_forward_rigs import NORM_F_TOL
from netCDF4 import Dataset

from jaxmali.core.state import ModelState
from jaxmali.mesh.io import load_mpas_mesh
from jaxmali.reference import pin_mali_modes
from jaxmali.solver.fo.assembly import FOGrid
from jaxmali.solver.fo.head import FOBackend, FOSolver
from jaxmali.solver.fo.solve import FOSolveContext

pytestmark = pytest.mark.petsc
pytest.importorskip("petsc4py")

_BUNDLE = "assemblytruth_humboldt3km"
_HEAT = 2  # `solve_thermal`'s heat dissipation output
_SEED = 20261209


@pytest.fixture(scope="module")
def rig(suite_bundle: Callable[[str], str]) -> Iterator[dict]:
    """The humboldt-3km backend, its primitive head, the mesh and the initial fields.

    Args:
        suite_bundle: Finds a staged reference bundle by name.

    Yields:
        The backend, the head, the mesh, the initial thickness, temperature and friction, the
        head's initial seed and the number of Dirichlet nodes with a non-zero velocity.
    """
    run = suite_bundle(_BUNDLE)
    grid = os.path.join(run, "landice_grid.nc")
    with Dataset(grid) as g:
        g.set_auto_mask(False)
        on = np.asarray(g["dirichletVelocityMask"][0]) > 0
        ux, uy = (np.asarray(g[v][0]) for v in ("uReconstructX", "uReconstructY"))
        h0 = jnp.asarray(np.asarray(g["thickness"][0], dtype=np.float64))
        # (levels, cells), as the state carries it
        t0 = jnp.asarray(np.asarray(g["temperature"][0], dtype=np.float64).T)
    be = FOBackend(run, norm_f_scaled_tol=NORM_F_TOL)
    be.static = pin_mali_modes(be.static)
    head = FOSolver(be, run, node_kind="primitive")
    yield {
        "be": be,
        "head": head,
        "mesh": load_mpas_mesh(grid),
        "h0": h0,
        "t0": t0,
        "mu0": jnp.asarray(np.asarray(be.static.mu_file, dtype=np.float64)),
        "seed0": head.initial_seed(),
        "nonzero_dirichlet": int(((ux != 0.0) | (uy != 0.0))[on].sum()),
    }
    be.close()


def _gradient_against_fd(rig: dict) -> dict:
    """The weighted heating's gradient along a temperature and friction direction, and its FD.

    Args:
        rig: The backend, the head, the mesh and the initial fields.

    Returns:
        The analytic directional derivative, the central differences at four steps and their
        relative departures, by name.
    """
    mesh, head, seed0, h0 = rig["mesh"], rig["head"], rig["seed0"], rig["h0"]

    def heat(t: jax.Array, mu: jax.Array) -> jax.Array:
        st = ModelState(H=h0, u_edge=jnp.zeros(mesh.n_edges), T=t, solver_seed=seed0)
        return head.solve_thermal(mesh, st, {"muFriction": mu})[_HEAT]

    th = (rig["t0"], rig["mu0"])
    rng = np.random.default_rng(_SEED)
    h_out = jax.jit(heat)(*th)
    w = jnp.asarray(rng.standard_normal(np.shape(h_out)) / float(jnp.max(jnp.abs(h_out))))

    def cost(t: jax.Array, mu: jax.Array) -> jax.Array:
        return jnp.vdot(w, heat(t, mu))

    v = (
        jnp.asarray(rng.standard_normal(np.shape(th[0])) * 1e-2),
        jnp.asarray(
            rng.standard_normal(np.shape(th[1])) * 1e-3 * (1.0 + np.abs(np.asarray(th[1])))
        ),
    )
    g = jax.jit(jax.grad(cost, argnums=(0, 1)))(*th)
    gv = float(sum(jnp.vdot(g[i], v[i]) for i in range(2)))
    fd = _central(jax.jit(cost), th, v)
    return {"gv": gv, "fd": fd, "rel": {eps: abs(d - gv) / abs(gv) for eps, d in fd.items()}}


def _central(cost: Callable[..., jax.Array], th: tuple, v: tuple) -> dict:
    """The cost's central differences along a direction, at four steps.

    Args:
        cost: The cost of the point's parts.
        th: The point.
        v: The direction.

    Returns:
        Each step's central difference, by step.
    """
    out = {}
    for eps in (0.1, 0.03, 0.01, 0.003):
        plus = float(cost(*(a + eps * b for a, b in zip(th, v, strict=True))))
        minus = float(cost(*(a - eps * b for a, b in zip(th, v, strict=True))))
        out[eps] = (plus - minus) / (2.0 * eps)
    return out


def test_the_heating_gradient_is_central_fd_on_non_zero_dirichlet_velocities(
    rig: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check the heating's gradient is central FD under `installed`, and red with zero values.

    Args:
        rig: The backend, the head, the mesh and the initial fields.
        monkeypatch: Hands the pullback zero Dirichlet values for the control.
    """
    assert rig["nonzero_dirichlet"] > 0, "the fixture's Dirichlet velocities are all zero"
    installed = _gradient_against_fd(rig)
    best = min(installed["rel"].values())
    print(f"\ninstalled: g.v {installed['gv']:.6e}, FD {installed['fd']}, rel {installed['rel']}")

    calls: list = []
    pullback = FOSolveContext.dissipation_u_pullback

    def dropped(
        self: FOSolveContext,
        u_nodes: np.ndarray,
        diss_bar: "np.ndarray | None",
        grid: FOGrid,
        fields: dict,
        coords: "np.ndarray | None" = None,
    ) -> np.ndarray:
        dv = fields.get("dirichlet_values")
        calls.append(dv is not None and bool(np.any(np.asarray(dv) != 0.0)))
        zeroed = {**fields, "dirichlet_values": None if dv is None else np.zeros_like(dv)}
        return pullback(self, u_nodes, diss_bar, grid, zeroed, coords)

    monkeypatch.setattr(FOSolveContext, "dissipation_u_pullback", dropped)
    control = _gradient_against_fd(rig)
    red = min(control["rel"].values())
    print(f"zero Dirichlet values: g.v {control['gv']:.6e}, rel {control['rel']}")
    assert any(calls), "the pullback was not handed non-zero Dirichlet values"
    assert best < 1e-4, installed["rel"]
    assert red > 100.0 * best, (red, best)
