"""The JAX SIA solver vs MALI's own SIA.

Fixture ``eismint2_25km_siadiag``: zero-duration MALI SIA diagnostic solves at eismint2 record
states with ``normalVelocity`` added to the output stream — the eismint2 bundle carries no edge
velocity. Records: 0 (all-zero initial state — the structural-zero control), 15 and 30 (growing
thermomechanically-coupled dome; PB1982 A(T), prognostic temperature doctored in).

Why this fixture, physically: eismint2 is the one case family with a MALI SIA reference, and its
A(T) is temperature-coupled — the gate exercises the PB1982 closure (pressure-melt correction,
branch split) and the SIA kinematics (barycentric tangent slope, dynamic-weighted A on edges,
no-slip profile accumulation) together, not just isothermal algebra.

Coverage, asserted per record: the reference flow floor (a zero-velocity comparison cannot pass),
barycentric containment on every dynamic-adjacent vertex (the exactness domain of the own-triangle
weights — an irregular consumer fails here loudly instead of drifting), and the traced simple
dynamic mask == ``extent.mali_masks``' dynamic bits (the demotion stage must be inert for the simple
rule to be MALI's). Host-runnable: no container — the first solver in the tree with no seam at all.
"""

import os
import pathlib
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

if TYPE_CHECKING:
    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.solver.factory import SolverBinding

pytestmark = pytest.mark.benchmark

_RECORDS = {0: 0.0, 15: 1.0e-9, 30: 5.0e-8}  # record -> reference |u| floor [m/s]
_EXPECTATIONS = dict(
    # Same f64 algebra as mpas_li_sia.F; the residual class is accumulation-order (machine epsilon
    # on the profile sums). Measured (banked sia_gate.npz): rel_u 1.05e-15 (rec15) / 1.12e-15
    # (rec30); flowParamA 1.4e-16 / 1.6e-16. Bounds at ~100x the measured class.
    rel_tol=1e-13,
    flow_a_rel_tol=1e-13,
    # FD is ground truth only to its truncation: measured worst ratio gap
    # 1.44e-6 at eps=0.5 m on H ~ 3000 m (central differences through the
    # n=3 flux law) — the repo's single-node FD gate class (1e-5), not a
    # gradient defect; the gradient is plain autodiff with no custom rule.
    fd_rel_tol=1e-5,
)


def _bundle(suite_bundle: Callable[[str], str]) -> str:
    return suite_bundle("eismint2_25km_siadiag")


#: The one option still between this case and `Config`. All six staged
#: `config_velocity_solver = 'sia'` namelists — this bundle's three records,
#: `eismint2_decomposition_test`'s two and `eismint2f_25km_thermaladv200y` — also set
#: `config_adaptive_timestep_include_DCFL = .true.`, and the diffusive-CFL term is unimplemented
#: (`CONSTRAINED` refuses `.true.`; MALI applies it without a fraction, `fe_rk.F:1380-1387`). The
#: refusal is correct — a schedule term we do not compute is a wrong answer, not a loud one — and it
#: is inert here, because these are zero-duration diagnostic solves that take no timestep.
#: `_case_config` strips exactly this line and asserts it was the only thing left, so the day the
#: diffusive CFL lands the strip becomes unnecessary and this row says so by failing.
_RESIDUAL_REFUSAL = "config_adaptive_timestep_include_DCFL"


def _case_config(rec_dir: str) -> "Config":
    """The bundle's own `namelist.landice`, as a `Config`.

    The point of reading it rather than hard-coding six values: it is what makes
    `config_flowParamA_calculation = 'PB1982'` reach the rheology dispatch from the case, which is
    the whole content of "a case selects the SIA solver".

    Args:
        rec_dir: The record's directory.

    Returns:
        The case's configuration, its one residual refusal stripped.
    """
    from jaxmali.core.config import config_from_namelist

    text = pathlib.Path(os.path.join(rec_dir, "namelist.landice")).read_text()
    try:
        return config_from_namelist(text)
    except NotImplementedError as exc:
        assert _RESIDUAL_REFUSAL in str(exc), (
            f"this case is refused by something other than {_RESIDUAL_REFUSAL}: {exc}"
        )
        stripped = "\n".join(ln for ln in text.split("\n") if _RESIDUAL_REFUSAL not in ln)
        cfg = config_from_namelist(stripped)  # raises again if a second option remains
        print(f"\n  [{os.path.basename(rec_dir)}] one residual refusal: {_RESIDUAL_REFUSAL}")
        return cfg


def _load(rec_dir: str) -> tuple["Mesh", "SolverBinding", np.ndarray, np.ndarray, np.ndarray, dict]:
    """The record's mesh and state, and the SIA params **from the case's own namelist**.

    `params` is not a hard-coded dict (`flow_param_a_calculation ="PB1982"`,
    `dynamic_thickness=10.0`, `rho_ice=910.0`, …): such a dict says the right values and proves
    nothing about where they came from, and the law the reference exercises
    (`config_flowParamA_calculation`) would reach the solve from a test literal. It comes through
    `solver.factory.solver_from_case("sia", …)`, the same binding a case gets. **The banked numbers
    must not move** (`sia_gate.npz`: rel_u 1.05e-15 / 1.12e-15): if they do, that is the finding.

    Args:
        rec_dir: The record's directory.

    Returns:
        The mesh, the binding, the file's edge map, the thickness and temperature, and the params.
    """
    from jaxmali.mesh.io import file_edge_map, load_mpas_mesh
    from jaxmali.solver.factory import solver_from_case

    grid = os.path.join(rec_dir, "initial_condition.nc")
    mesh = load_mpas_mesh(grid)
    fmap = file_edge_map(grid)
    with xr.open_dataset(grid) as g:
        h = g["thickness"].values.squeeze().astype(np.float64)
        t = g["temperature"].values.squeeze().astype(np.float64)  # (C, L)
    binding = solver_from_case("sia", grid_path=grid, config=_case_config(rec_dir))
    return mesh, binding, fmap, h, t, binding.params


def _record(suite_bundle: Callable[[str], str], rec: int) -> types.SimpleNamespace:
    """One record: its state, MALI's velocity and flow factor there, and our velocity.

    Args:
        suite_bundle: The fixture that stages a bundle and gives its path.
        rec: The record.

    Returns:
        The record's directory, mesh, binding, thickness, temperature and params, MALI's edge
        velocity and flow factor, the solver, and its velocity.
    """
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.io import edge_field_on_mesh

    rec_dir = os.path.join(_bundle(suite_bundle), f"rec{rec:02d}")
    mesh, binding, fmap, h, t, params = _load(rec_dir)
    with xr.open_dataset(os.path.join(rec_dir, "output.nc")) as out:
        u_ref = np.asarray(edge_field_on_mesh(out["normalVelocity"].values[0], fmap))
        a_ref = out["flowParamA"].values[0]  # (C, L)

    solver = binding.solver
    state = ModelState(
        H=jnp.asarray(h),
        u_edge=jnp.zeros(mesh.n_edges, dtype=jnp.float64),
        T=jnp.asarray(t.T),
    )
    u_ours = np.asarray(solver.interface_velocity(mesh, state, params))
    return types.SimpleNamespace(
        rec_dir=rec_dir,
        mesh=mesh,
        binding=binding,
        h=h,
        t=t,
        params=params,
        u_ref=u_ref,
        a_ref=a_ref,
        solver=solver,
        u_ours=u_ours,
    )


def _assert_the_coverage(record: types.SimpleNamespace, rec: int, floor: float) -> None:
    """The reference flow floor, containment on the consumed vertices, and MALI's dynamic bits.

    Args:
        record: One record's state, MALI's fields there and our velocity.
        rec: The record.
        floor: The reference's flow floor.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, load_mask_adjacency, mali_masks

    # Coverage: reference flow floor; containment on the consumed
    # vertices; traced-simple-mask == MALI's dynamic bits.
    assert np.abs(record.u_ref).max() >= floor, f"rec{rec}: reference below its flow floor"
    adj = load_mask_adjacency(os.path.join(record.rec_dir, "initial_condition.nc"))
    cell_m, _, edge_m = mali_masks(
        adj,
        record.h,
        np.zeros_like(record.h),
        rho_ice=910.0,
        rho_ocean=1028.0,
        sea_level=0.0,
        dynamic_thickness=10.0,
    )
    cell_dyn_simple = record.h > 10.0
    np.testing.assert_array_equal(
        cell_dyn_simple,
        (cell_m & MASK_DYNAMIC_ICE) != 0,
        err_msg=f"rec{rec}: the demotion stage fired — the simple mask is not MALI's here",
    )
    edge_dyn = cell_dyn_simple[np.asarray(record.mesh.cells_on_edge)].any(axis=1)
    used_vertices = np.unique(record.binding.solver.geometry.vertices_on_edge[edge_dyn])
    assert record.binding.solver.geometry.bary_contained[used_vertices].all(), (
        f"rec{rec}: a dynamic-adjacent vertex is outside its own barycentric "
        "triangle — the own-triangle weights are not exact here (implement "
        "MALI's neighbor search before gating this mesh)"
    )


def test_sia_matches_mali_per_record(suite_bundle: Callable[[str], str]) -> None:
    """The SIA solver matches MALI's own SIA at each record: the flow factor and the velocity.

    Args:
        suite_bundle: The fixture that stages a bundle and gives its path.
    """
    from jaxmali.runtime.records import artifacts_dir

    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)

    results = {}
    for rec, floor in _RECORDS.items():
        record = _record(suite_bundle, rec)
        _assert_the_coverage(record, rec, floor)

        # The closure and the kinematics, separately attributable.
        from jaxmali.parameterizations.rheology import paterson_budd_flow_param
        from jaxmali.solver.sia import layer_sigma

        _, center = layer_sigma(record.params["layer_thickness_fractions"])
        a_ours = np.asarray(
            paterson_budd_flow_param(
                jnp.asarray(record.t), jnp.asarray(record.h), jnp.asarray(center), rho_ice=910.0
            )
        )
        scale_a = max(np.abs(record.a_ref).max(), 1e-300)
        rel_a = np.abs(a_ours - record.a_ref).max() / scale_a
        scale_u = max(np.abs(record.u_ref).max(), 1e-300)
        rel_u = np.abs(record.u_ours - record.u_ref).max() / scale_u
        results[rec] = dict(rel_u=rel_u, rel_a=rel_a, max_ref=float(np.abs(record.u_ref).max()))

    np.savez(
        os.path.join(art_dir, "sia_gate.npz"),
        **{f"rec{r}_{k}": v for r, d in results.items() for k, v in d.items()},
    )
    print(f"\nSIA gate: {results}")
    for rec, d in results.items():
        if rec == 0:
            assert d["max_ref"] == 0.0 and d["rel_u"] == 0.0  # the structural-zero control
            continue
        assert d["rel_a"] <= _EXPECTATIONS["flow_a_rel_tol"], f"rec{rec} flowParamA {d['rel_a']}"
        assert d["rel_u"] <= _EXPECTATIONS["rel_tol"], f"rec{rec} velocity {d['rel_u']}"


def test_sia_gradient_matches_fd(suite_bundle: Callable[[str], str]) -> None:
    """The traced gradient against central FD, per cell, at the developed record.

    No custom_vjp: plain autodiff through the flux law.

    Args:
        suite_bundle: The fixture that stages a bundle and gives its path.
    """
    from jaxmali.core.state import ModelState

    rec_dir = os.path.join(_bundle(suite_bundle), "rec30")
    mesh, binding, fmap, h, t, params = _load(rec_dir)
    solver = binding.solver
    w = np.random.default_rng(23).standard_normal(mesh.n_edges)

    def objective(h_in: jax.Array) -> jax.Array:
        state = ModelState(
            H=h_in, u_edge=jnp.zeros(mesh.n_edges, dtype=jnp.float64), T=jnp.asarray(t.T)
        )
        return jnp.sum(jnp.asarray(w) * solver.solve(mesh, state, params))

    g = np.asarray(jax.grad(objective)(jnp.asarray(h)))
    assert (g != 0).any()
    for c in np.argsort(-np.abs(g))[:3]:
        eps = 0.5
        hp, hm = h.copy(), h.copy()
        hp[c] += eps
        hm[c] -= eps
        fd = (float(objective(jnp.asarray(hp))) - float(objective(jnp.asarray(hm)))) / (2 * eps)
        assert abs(g[c] / fd - 1.0) < _EXPECTATIONS["fd_rel_tol"], (c, g[c], fd)


def test_the_SEAMLESS_backend_binds_from_a_case_namelist_and_the_flag_may_not_override_it(
    suite_bundle: Callable[[str], str],
) -> None:
    """The seamless backend binds from a case namelist, and the flag may not override it.

    **The abstraction is unproven until a backend with no adapter reaches the model the same way FO
    does.**

    **What this row does and does not say.** It binds the SIA solver from a case namelist and shows
    the binding is the one the model consumes. It does **not** show a case running on SIA: clause 3
    below asserts the opposite, that `Model.from_case` refuses the pairing, and no staged case can
    run SIA at all: every `config_velocity_solver = 'sia'` namelist (6 of 6, and no other) sets
    `config_adaptive_timestep_include_DCFL = .true.`, which the model refuses because the diffusive
    CFL is unimplemented.

    `solver/sia.py` is *"the first solver in the tree with no seam"*: no backend object, no
    `pure_callback`, no `custom_vjp`, every derivative by autodiff. Every other arm of
    `solver.factory.solver_from_case` goes through an adapter, so without this one *"the dispatch is
    keyed on the Protocol, not on the adapter"* has no instance that could falsify it.

    Three clauses:

    1. **The binding satisfies `solver/base.py`'s `VelocitySolver` Protocol**: a `capabilities`
       table and a `solve(mesh, state, params)`, and its `process` satisfies `velocity_process`'s
       contract, so `model.compose` takes it as `solver=`. `seed` is `None` and there is no backend
       to close: a seamless solver has no host lifetime, and the binding says so structurally rather
       than by convention.
    2. **The params come from the case**, not from this file. Every entry is a `Config` field or a
       grid read, so the law the MALI reference exercises (`flow_param_a_calculation`) reaches the
       solve from the case, not from a test literal.
    3. **The flag may not override the namelist.** `backend=` is an invocation choice only where the
       backend cannot change the trajectory. SIA-vs-FO is a different momentum balance, and
       `config_velocity_solver` is the option that names it, so `Model.from_case` refuses a backend
       implementing a different one, by option name.

    Coverage asserted: the composed velocity must be non-zero on the reference record, or clauses
    1-2 are satisfied by a solver that returns zeros, which is exactly what rec00 (the all-zero
    structural control) does return, and why this row uses rec30.

    Args:
        suite_bundle: The fixture that stages a bundle and gives its path.
    """
    import jax.numpy as jnp

    from jaxmali.core.state import ModelState
    from jaxmali.model import Model, compose
    from jaxmali.solver.factory import solver_from_case

    rec_dir = os.path.join(_bundle(suite_bundle), "rec30")
    cfg = _case_config(rec_dir)

    # ---- the case names the balance and the law ---------------------------
    assert cfg.velocity_solver == "sia", (
        f"the fixture namelist says config_velocity_solver = {cfg.velocity_solver!r}; "
        "this row is about the case that selects the seamless backend"
    )
    assert cfg.flow_param_a_calculation == "PB1982", (
        f"config_flowParamA_calculation reads {cfg.flow_param_a_calculation!r} — the "
        "temperature-coupled closure is what makes eismint2 the SIA reference"
    )

    binding = solver_from_case(
        "sia", grid_path=os.path.join(rec_dir, "initial_condition.nc"), config=cfg
    )

    # ---- 1. the Protocol, and the seamlessness ----------------------------
    assert hasattr(binding.solver, "capabilities") and hasattr(binding.solver, "solve"), (
        "the sia binding's solver does not satisfy solver/base.py's VelocitySolver "
        "Protocol — capabilities + solve(mesh, state, params)"
    )
    assert getattr(binding.process, "refreshes_velocity", False), (
        "the sia process does not declare refreshes_velocity, so `compose` refuses it"
    )
    assert binding.seed is None and not hasattr(binding.solver, "backend"), (
        "the sia binding carries a seed or a backend — a seamless solver has neither, "
        "and a caller that closed one would be closing something that does not exist"
    )
    procs = compose(solver=binding.process, conservation=(), parameterizations=())
    assert procs[0] is binding.process

    # ---- 2. the params are the case's -------------------------------------
    assert binding.params["flow_param_a_calculation"] == cfg.flow_param_a_calculation
    for key, want in (
        ("rho_ice", cfg.rho_ice),
        ("rho_ocean", cfg.rho_ocean),
        ("dynamic_thickness", cfg.dynamic_thickness),
        ("flow_law_exponent", cfg.flow_law_exponent),
        ("default_flow_param_a", cfg.default_flow_param_a),
    ):
        assert binding.params[key] == want, (
            f"params[{key!r}] is {binding.params[key]!r}, not the case's {want!r} — a "
            "value that does not come from the namelist is a second configuration"
        )

    # ---- coverage: the composed velocity is not zeros ---------------------
    mesh, _b, _f, h, temp, params = _load(rec_dir)
    state = ModelState(H=jnp.asarray(h), u_edge=jnp.zeros(mesh.n_edges), T=jnp.asarray(temp.T))
    out = binding.process(mesh, cfg, state, None, 0.0, cast("jax.Array", 0.0))
    peak = float(jnp.max(jnp.abs(out.u_edge)))
    print(f"\n  sia via solver_from_case: |u_edge|max {peak:.4f} m/yr over {mesh.n_edges} edges")
    assert peak > 0.0, (
        "the composed sia process left u_edge at zero — clauses 1-2 above are then "
        "satisfied by a solver that computes nothing (rec00 is exactly that control)"
    )

    # ---- 3. the flag may not override the namelist ------------------------
    # from the other side, and it has to be: this bundle is a staged diagnostic (no
    # `streams.landice`), so `Model.from_case` refuses it on the data half before it ever reads a
    # velocity option. The production case says `config_velocity_solver = 'FO'`, and `backend="sia"`
    # must be refused by that option's name rather than silently running a different momentum
    # balance from the one the namelist declares.
    prod = os.path.join(os.environ.get("JAXMALI_REFERENCE_DIR", ""), "production", "hist_08")
    if not os.path.isdir(prod):
        pytest.skip("production template hist_08 not staged — clause 3 needs a real case")
    with pytest.raises(NotImplementedError, match="config_velocity_solver"):
        Model.from_case(prod, backend="sia")
