"""The TWO FRONT rules on MALI-run FIXTURES that REACH their states (`petsc`).

The rules' own claims (the fixed point, order independence, the hard limit, the census) are
`tests/unit/test_front_variants.py`'s, at 0 solves; test_declared_variants' default-identity row
drives both hard limits and test_composable_step holds the default path bitwise. This module is the
half those cannot be: each variant red without and green with on a fixture MALI itself ran, through
our FO solve and our composed transient.

Why these FIXTURES, physically. A census over every staged bundle's every record (0 solves; our
`mali_masks` reproduces MALI's dynamic bit on every record that carries `cellMask`) found the fed
sentinel on one bundle (`assemblytruth_shelf_carved`, one record, no transient) and the free FE
component on one (`mismipplus_8000m_freebody4y_gl`, an authored bundle, record 1). So the fed tip
has its own authored bundle, `mismipplus_8000m_fedtip4y_gl`: a two-cell tongue R -> T1 -> T2 cut
into the restore10y shelf, both tongue cells 1e36 sentinels (`mpas_li_mask.F:401`), T1 fed by R, T2
reached only through T1 — so the fed-tip rule promotes T2 only through its fixed point. MALI's own
run shows the defect: T1 and T2 non-dynamic at all five records, T1 gaining its SMB plus R's inflow
and never losing, T2 exactly its SMB.

What red means, per rule.
* Fed tip: the rule's invariant — no non-dynamic floating sentinel beside open ocean at or above
  0.95 x its thinnest dynamic neighbour — read off the solver (a cell is in the solve when every one
  of its edges carries velocity), at every solve of the transient. Under MALI's rule T1 breaks it at
  every solve and our trajectory reproduces MALI's records; under the rule it holds and the tongue
  loses mass (outflow exists).
* Free component: at MALI's record-1 state the FE graph carries a component with no grounded and no
  Dirichlet node. Under MALI's rule its velocity is a null-space component (it inherits the previous
  solve's motion, in Albany and in ours), the forward converges, and the adjoint's transpose solve
  diverges: the hard state the rule exists for. Under the rule the component leaves the grid (never
  `cellMask`): forward, tangent and adjoint converge, its edges carry exactly zero, its collar takes
  no inflow, its mass stays in it, and MALI's fill removes it at year 2 as MALI's.

Every negative control disables the rule where the solver reads it and asserts the injection landed.
Arrays are banked before the asserts.
"""

import json
import os
import tempfile
import types
from typing import TYPE_CHECKING, cast

import jax
import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Trajectory

jax.config.update("jax_enable_x64", True)

pytestmark = [pytest.mark.petsc]
pytest.importorskip("petsc4py")

_FEDTIP = "mismipplus_8000m_fedtip4y_gl"
_FREEBODY = "mismipplus_8000m_freebody4y_gl"
_HINGE = "mismipplus_8000m_hinge4y_gl"
_N_STEPS = 4
_EXPECT = dict(
    # Measured: the default arm against MALI's records 1.16-1.34e-8 m on both bundles off the free
    # piece's collar; on the collar 2.086e-3 m at steps 2-4 — the null-space motion the rule removes
    # (the module docstring) — and the two free-body arms off the collar 2.1e-12 m (the grids differ
    # by the piece, so the Krylov iterates do)
    vs_mali=1.0e-6,
    freebody_vs_mali_collar=5.0e-3,
    arms_off_collar=1.0e-9,
    # the derivative solves' true residual (`FOSolveContext.adjoint_rtol` class; measured
    # 7.8e-10 adjoint, 8.1e-10 tangent at the free state)
    deriv_true_rel=1.0e-8,
    # the transient gradient against central FD with both variants on: measured 3.198e-8 (fed
    # tongue, 3 steps) and 3.461e-8 (free piece, 1 step)
    variants_fd_rel=1.0e-6,
)


def _artifact(name: str, **arrays: "ArrayLike") -> None:
    from jaxmali.runtime.records import artifacts_dir

    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


def _run_dir(suite_bundle: "Callable[[str], str]", name: str) -> str:
    from jaxmali.reference import REGISTRY

    root = suite_bundle(name)
    run = os.path.join(root, *REGISTRY[name].run_subdir.split("/"))
    for f in ("landice_grid.nc", "output.nc", "doctoring.json", "albany_input.yaml"):
        if not os.path.exists(os.path.join(run, f)):
            pytest.skip(f"{name} not staged: no {f} at {run}")
    return run


def _case(run: str, modes: dict, record: "int | None" = None) -> str:
    """A case directory linking the bundle's files, with its modes.

    A case dir: the bundle's files linked, `namelist.jaxmali` = MALI's configuration plus
    ``modes``; ``record`` replaces the grid's thickness by MALI's own record (a copy).

    Args:
        run: The bundle's run directory.
        modes: The modes added to MALI's configuration.
        record: MALI's record whose thickness the grid takes, or None for the grid's.

    Returns:
        The case directory.
    """
    import netCDF4

    from jaxmali.reference import named_config_modes

    work = tempfile.mkdtemp(prefix="s304_front_")
    for f in os.listdir(run):
        if f == "landice_grid.nc" and record is not None:
            continue
        os.symlink(os.path.join(run, f), os.path.join(work, f))
    if record is not None:
        import shutil

        shutil.copy(os.path.join(run, "landice_grid.nc"), os.path.join(work, "landice_grid.nc"))
        with netCDF4.Dataset(os.path.join(run, "output.nc")) as o:
            h = np.asarray(o["thickness"][record, :], float)
        with netCDF4.Dataset(os.path.join(work, "landice_grid.nc"), "a") as g:
            g["thickness"][0, :] = h
    m = dict(named_config_modes("mali"), **modes)
    with open(os.path.join(work, "namelist.jaxmali"), "w") as fh:
        fh.write("".join(f"{k} = {v}\n" for k, v in m.items()))
    return work


def _transient(case: str, n_steps: int) -> "tuple[np.ndarray, np.ndarray, Mesh, Config]":
    """Our composed transient on a fixed-dt case, as `Model.from_case` composes it.

    Our composed transient on a fixed-dt case, as `Model.from_case` composes it (the constructor
    refuses fixed dt): returns (H, U) per step — U[k] is the velocity step k advected with, solved
    at the state h_k (h_0 the grid's).

    Args:
        case: The case directory.
        n_steps: The steps walked.

    Returns:
        ``(H, U, mesh, config)``.
    """
    import jax.numpy as jnp

    from jaxmali.core.config import config_from_template
    from jaxmali.core.state import ModelState
    from jaxmali.forcing.smb import smb_provider_from_file
    from jaxmali.mesh.io import initial_thickness_from_grid, load_mpas_mesh
    from jaxmali.model import compose_from_config, forward
    from jaxmali.parameterizations.extent import bed_topography_from_grid, load_mask_adjacency
    from jaxmali.solver.factory import solver_from_case

    grid = os.path.join(case, "landice_grid.nc")
    cfg = config_from_template(case)
    mesh = load_mpas_mesh(grid)
    h0 = np.asarray(initial_thickness_from_grid(grid), float)
    bed = np.asarray(bed_topography_from_grid(grid), float)
    vel, solver, seed, _params = solver_from_case(
        "fo", template_dir=case, grid_path=grid, rho_ice=cfg.rho_ice, config=cfg
    )
    try:
        procs = compose_from_config(
            mesh,
            cfg,
            solver=vel,
            bed_topography=jnp.asarray(bed),
            mask_adjacency=load_mask_adjacency(grid),
            smb_fn=smb_provider_from_file(grid, rho_ice=cfg.rho_ice),
            initial_thickness=jnp.asarray(h0),
        )
        st0 = ModelState(H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges), solver_seed=seed)
        traj = forward(
            mesh,
            cfg,
            st0,
            None,
            procs,
            dt=1.0,
            n_steps=n_steps,
            observe=lambda m, s: (s.H, s.u_edge),
        )
        return np.asarray(traj.observed[0]), np.asarray(traj.observed[1]), mesh, cfg
    finally:
        solver.close()


def _edges_of(mesh: "Mesh", cells: list) -> list:
    """Each cell's MESH edges (the state's `u_edge` lives on the mesh's interior edges).

    Args:
        mesh: The mesh.
        cells: The cells.

    Returns:
        Each cell's edges.
    """
    coe = np.asarray(mesh.cells_on_edge)
    return [np.flatnonzero((coe[:, 0] == c) | (coe[:, 1] == c)) for c in cells]


def _record_solver_masks(monkeypatch: "pytest.MonkeyPatch") -> list:
    """The solver's dynamic bit, recorded where the head computes it.

    `FOBackend.edge_semantics` returns the cell mask the solve's edge rules use (`lin` banks it),
    and this pass-through keeps ``(thickness, dynamic bit)`` per call — behaviour untouched. An
    edge's velocity is not the bit: the head zeroes uphill-margin edges of dynamic cells too
    (`mpas_li_velocity.F: 545-558`), which is how a first version of this row read a dynamic feeder
    as out of the solve.

    Args:
        monkeypatch: pytest's attribute and environment patcher.

    Returns:
        The record, one ``(thickness, dynamic bit)`` per call.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE
    from jaxmali.solver.fo.head import FOBackend

    seen: list = []
    real = FOBackend.edge_semantics

    def rec(self: "FOBackend", theta: dict) -> tuple:
        out = real(self, theta)
        dyn = (np.asarray(out[1]).astype(np.int64) & MASK_DYNAMIC_ICE) != 0
        seen.append((np.asarray(theta["thickness"], float).copy(), dyn))
        return out

    monkeypatch.setattr(FOBackend, "edge_semantics", rec)
    return seen


def _dyn_at(seen: list, h: np.ndarray, cells: list) -> list:
    """The recorded solve's dynamic bit at the state ``h`` (the last solve at that thickness).

    Args:
        seen: The recorded solves.
        h: The thickness per cell [m].
        cells: The cells.

    Returns:
        Each cell's dynamic bit.
    """
    hits = [d for hh, d in seen if np.array_equal(hh, h)]
    assert hits, "no recorded solve at this state"
    return hits[-1][cells].tolist()


def _smb_m_a(run: str) -> np.ndarray:
    """The grid's SMB in the model's source units, by the model's own conversion.

    Args:
        run: The bundle's run directory.

    Returns:
        The SMB per cell [m/a].
    """
    import netCDF4

    from jaxmali.forcing.smb import smb_ice_equivalent

    with netCDF4.Dataset(os.path.join(run, "landice_grid.nc")) as g:
        return np.asarray(
            smb_ice_equivalent(np.asarray(g["sfcMassBal"][0, :], float), rho_ice=918.0)
        )


def test_the_FED_TIP_rule_holds_its_invariant_at_every_solve_where_MALIs_rule_breaks_it(
    suite_bundle: "Callable[[str], str]", monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """The fed-tip rule keeps the tongue in the solve, where MALI's rule leaves it out.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        monkeypatch: pytest's attribute and environment patcher.
    """
    import netCDF4

    run = _run_dir(suite_bundle, _FEDTIP)
    doc = json.load(open(os.path.join(run, "doctoring.json")))
    t1, t2 = doc["tongue"]
    r = doc["feeder"]
    with netCDF4.Dataset(os.path.join(run, "output.nc")) as o:
        mali_h = np.asarray(o["thickness"][:], float)
        mali_dyn = (np.asarray(o["cellMask"][:]) & 2) != 0
    smb_m_a = float(_smb_m_a(run)[t1])
    # Coverage, MALI's own run: the tongue is non-dynamic at every record and T1 >= 0.95 x R —
    # the state is reached by MALI, not only by us
    rule_transients = _rule_transients(mali_dyn, mali_h, monkeypatch, r, run, t1, t2)

    # the default arm is MALI's run
    d = np.abs(rule_transients.h_a - mali_h[1 : _N_STEPS + 1]).max(axis=1)
    assert (d <= _EXPECT["vs_mali"]).all(), d
    starts_a = np.vstack([mali_h[:1], rule_transients.h_a[:-1]])
    starts_b = np.vstack([mali_h[:1], rule_transients.h_b[:-1]])
    for k in range(_N_STEPS):
        # Red without: T1 out of the solve at a thickness at or above 0.95 x its dynamic feeder,
        # T2 with no velocity on any edge
        assert _dyn_at(rule_transients.seen_a, starts_a[k], [r, t1, t2]) == [True, False, False], k
        assert starts_a[k][t1] >= 0.95 * starts_a[k][r], (k, starts_a[k][[r, t1]])
        assert np.all(rule_transients.u_a[k][rule_transients.e2] == 0.0), k
        # Green with: both tongue cells in the solve, T2 moving
        assert _dyn_at(rule_transients.seen_b, starts_b[k], [r, t1, t2]) == [True, True, True], k
        assert np.abs(rule_transients.u_b[k][rule_transients.e2]).max() > 0.0, k
    # inflow only under MALI's rule (T1 never loses more than its SMB) ...
    assert (np.diff(np.r_[mali_h[0, t1], rule_transients.h_a[:, t1]]) >= smb_m_a - 1.0e-9).all(), (
        rule_transients.h_a[:, t1]
    )
    # ... and outflow under the rule
    assert (np.diff(np.r_[mali_h[0, t1], rule_transients.h_b[:, t1]]) < smb_m_a).any(), (
        rule_transients.h_b[:, t1]
    )
    # the rule's invariant over the whole domain at every solve-time state: broken by T1 alone
    # under MALI's rule, held under the variant
    for k in range(_N_STEPS):
        assert _sentinel_violations(run, starts_a[k], fed=False) == [t1], k
        assert not _sentinel_violations(run, starts_b[k], fed=True), k

    # Negative control: the promotion disabled where the solver reads it -> the tongue drops out
    _assert_ceiling_control(
        rule_transients.e2, mali_h, monkeypatch, run, rule_transients.seen, t1, t2
    )


def _rule_transients(
    mali_dyn: "np.ndarray",
    mali_h: "np.ndarray",
    monkeypatch: "pytest.MonkeyPatch",
    r: "int",
    run: "str",
    t1: "int",
    t2: "int",
) -> "types.SimpleNamespace":
    """MALI's rule and the ceiling rule's transients, and the solver masks each saw.

    Args:
        mali_dyn: MALI's dynamic mask per record.
        mali_h: MALI's thickness per record [m].
        monkeypatch: pytest's attribute and environment patcher.
        r: The feeder cell.
        run: The case's run directory.
        t1: The tongue's first cell.
        t2: The tongue's second cell.

    Returns:
        A namespace: ``e2``, the tongue's second cell's edge; ``h_a``, MALI's rule's thickness per
        step [m]; ``h_b``, the ceiling rule's thickness per step [m]; ``seen``, the solver masks
        recorded; ``seen_a``, the solver masks MALI's rule saw; ``seen_b``, the solver masks the
        ceiling rule saw; ``u_a``, MALI's rule's velocity per step; ``u_b``, the ceiling rule's
        velocity per step.
    """
    assert not mali_dyn[:, [t1, t2]].any() and mali_dyn[:, r].all(), mali_dyn[:, [r, t1, t2]]
    assert (mali_h[:, t1] >= 0.95 * mali_h[:, r]).all(), (mali_h[:, t1], mali_h[:, r])

    seen = _record_solver_masks(monkeypatch)
    h_a, u_a, mesh, _cfg = _transient(_case(run, {}), _N_STEPS)
    seen_a = list(seen)
    seen.clear()
    h_b, u_b, _m, _c = _transient(_case(run, {"fed_tip_rule": "ceiling"}), _N_STEPS)
    seen_b = list(seen)
    seen.clear()
    _artifact(
        "s304_front_fedtip.npz", h_mali_rule=h_a, h_fed_tip=h_b, u_mali_rule=u_a, u_fed_tip=u_b
    )
    (e2,) = _edges_of(mesh, [t2])
    return types.SimpleNamespace(
        e2=e2, h_a=h_a, h_b=h_b, seen=seen, seen_a=seen_a, seen_b=seen_b, u_a=u_a, u_b=u_b
    )


def _assert_ceiling_control(
    e2: "int",
    mali_h: "np.ndarray",
    monkeypatch: "pytest.MonkeyPatch",
    run: "str",
    seen: "list[Any]",
    t1: "int",
    t2: "int",
) -> "None":
    """Assert the ceiling rule's control fires with the promotion severed.

    Args:
        e2: The tongue's second cell's edge.
        mali_h: MALI's thickness per record [m].
        monkeypatch: pytest's attribute and environment patcher.
        run: The case's run directory.
        seen: The solver masks recorded.
        t1: The tongue's first cell.
        t2: The tongue's second cell.
    """
    from jaxmali.parameterizations import extent as ex

    calls = {"n": 0}
    real = ex.fed_tip_promoted

    def _none(*a: object, **k: object) -> "np.ndarray":
        calls["n"] += 1
        return np.zeros_like(real(*cast("Any", a), **cast("Any", k)))

    monkeypatch.setattr(ex, "fed_tip_promoted", _none)
    _h_nc, u_nc, _m, _c = _transient(_case(run, {"fed_tip_rule": "ceiling"}), 1)
    assert calls["n"] > 0, "the injection did not land"
    assert _dyn_at(seen, mali_h[0], [t1, t2]) == [False, False], "the NC did not fire"
    assert np.all(u_nc[0][e2] == 0.0), "the NC did not fire"


def _sentinel_violations(run: str, h: np.ndarray, *, fed: bool) -> list:
    """The fed-tip rule's invariant over every cell.

    non-dynamic floating sentinels (no iced non-margin neighbour, an open-ocean neighbour — MALI's
    loop over `nEdgesOnCell` valid neighbours, `mpas_li_mask.F:382-410`) at or above 0.95 x their
    thinnest dynamic neighbour, under the named rule's dynamic set.

    Args:
        run: The bundle's run directory.
        h: The thickness per cell [m].
        fed: Whether the dynamic set is the fed-tip rule's.

    Returns:
        The violating cells.
    """
    import netCDF4

    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, load_mask_adjacency, mali_masks

    grid = os.path.join(run, "landice_grid.nc")
    adj = load_mask_adjacency(grid)
    with netCDF4.Dataset(grid) as g:
        bed = np.asarray(g["bedTopography"][0, :], float)
    c, _v, _e = mali_masks(
        adj,
        h,
        bed,
        rho_ice=918.0,
        rho_ocean=1028.0,
        sea_level=0.0,
        dynamic_thickness=10.0,
        fed_tip=fed,
    )
    dyn = (c & MASK_DYNAMIC_ICE) != 0
    n = h.size
    ice = h > 0.0
    nbs = [adj.cells_on_cell[i][adj.cells_on_cell[i] < n] for i in range(n)]
    margin = np.array([ice[i] and (~ice[nbs[i]]).any() for i in range(n)])
    floating = ice & (bed + h * 918.0 / 1028.0 < 0.0)
    out = []
    for i in np.flatnonzero(floating & margin & ~dyn):
        nbi = nbs[i]
        if (ice[nbi] & ~margin[nbi]).any() or not (~ice[nbi] & (bed[nbi] < 0.0)).any():
            continue
        dn = nbi[dyn[nbi]]
        if dn.size and h[i] >= 0.95 * h[dn].min():
            out.append(int(i))
    return out


def test_a_FREE_COMPONENT_leaves_the_solve_and_its_derivatives_converge_where_MALIs_rule_diverges(
    suite_bundle: "Callable[[str], str]", monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """A free FE component leaves the grid, and every derivative of the solve converges.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        monkeypatch: pytest's attribute and environment patcher.
    """
    import netCDF4

    from jaxmali.parameterizations.extent import load_mask_adjacency, mali_masks
    from jaxmali.parameterizations.free_components import free_fe_components

    run = _run_dir(suite_bundle, _FREEBODY)
    doc = json.load(open(os.path.join(run, "doctoring.json")))
    grid = os.path.join(run, "landice_grid.nc")
    with netCDF4.Dataset(os.path.join(run, "output.nc")) as o:
        h1 = np.asarray(o["thickness"][1, :], float)
        bed = np.asarray(o["bedTopography"][1, :], float)
    with netCDF4.Dataset(grid) as g:
        eoc = np.asarray(g["edgesOnCell"][:], int) - 1
        cov = np.asarray(g["cellsOnVertex"][:], int) - 1
        diri = np.asarray(g["dirichletVelocityMask"][0, :, :])
    adj = load_mask_adjacency(grid)
    c, v, _ = mali_masks(
        adj,
        h1,
        bed,
        rho_ice=918.0,
        rho_ocean=1028.0,
        sea_level=0.0,
        dynamic_thickness=10.0,
        dirichlet_mask=diri,
    )
    free = np.flatnonzero(
        free_fe_components(c, v, np.where(cov < 0, adj.n_cells, cov), dirichlet_mask=diri)
    )
    # Coverage: MALI's record-1 state carries exactly the planted piece, FE-free
    _assert_free_piece_derivatives(bed, doc, eoc, free, h1, monkeypatch, run)


def _assert_free_piece_derivatives(
    bed: "np.ndarray",
    doc: "dict",
    eoc: "np.ndarray",
    free: "np.ndarray",
    h1: "np.ndarray",
    monkeypatch: "pytest.MonkeyPatch",
    run: "str",
) -> "None":
    """Assert the free piece's derivatives converge out of the solve.

    Args:
        bed: The bed topography at record 1 [m].
        doc: The case's doctoring record.
        eoc: The edges on each cell.
        free: The free component's cells.
        h1: The thickness at record 1 [m].
        monkeypatch: pytest's attribute and environment patcher.
        run: The case's run directory.
    """
    from jaxmali.parameterizations import free_components
    from jaxmali.reference import pin_mali_modes
    from jaxmali.solver.fo.assembly import apply_fo_modes
    from jaxmali.solver.fo.head import FOBackend

    assert sorted(free.tolist()) == sorted(doc["piece"]), (free, doc["piece"])
    piece_edges = np.unique(eoc[free][eoc[free] >= 0])
    fields = {"thickness": h1, "bedTopography": bed}
    rng = np.random.default_rng(304)

    def arm(rule: str) -> "FOBackend":
        be = FOBackend(run)
        be.static = apply_fo_modes(pin_mali_modes(be.static), {"free_component_rule": rule})
        return be

    # Red without: the forward converges on the singular operator, the transpose does not
    be = arm("none")
    try:
        u = np.asarray(be.solve(fields))
        seed = rng.standard_normal((u.shape[0],))
        with pytest.raises(RuntimeError, match="transpose solve diverged"):
            be.adjoint(seed, wrt=("muFriction",), fields=fields)
    finally:
        be.close()

    # Green with: out of the grid, every derivative converges
    be = arm("out_of_solve")
    try:
        u = np.asarray(be.solve(fields))
        assert np.all(u[piece_edges] == 0.0), np.abs(u[piece_edges]).max()
        g = cast("dict[str, np.ndarray]", be.adjoint(seed, wrt=("muFriction",), fields=fields))
        rel_adj = float(cast("Any", be.ctx).last_refine_trace[-1])
        du = np.asarray(
            be.tangent({"muFriction": rng.standard_normal((h1.shape[0],)) * 1e-2}, fields)
        )
        rel_tan = float(cast("Any", be.ctx).last_refine_trace[-1])
    finally:
        be.close()
    _artifact("s304_front_freebody_state.npz", u=u, du=du, g_mu=np.asarray(g["muFriction"]))
    assert np.isfinite(np.asarray(g["muFriction"])).all()
    assert rel_adj <= _EXPECT["deriv_true_rel"] and rel_tan <= _EXPECT["deriv_true_rel"], (
        rel_adj,
        rel_tan,
    )
    assert np.all(du[piece_edges] == 0.0)

    # Negative control: the census disabled where the grid reads it -> the transpose diverges again
    calls = {"n": 0}
    real = free_components.free_fe_components

    def _none(*a: object, **k: object) -> "np.ndarray":
        calls["n"] += 1
        return np.zeros_like(real(*cast("Any", a), **cast("Any", k)))

    monkeypatch.setattr(free_components, "free_fe_components", _none)
    be = arm("out_of_solve")
    try:
        be.solve(fields)
        with pytest.raises(RuntimeError, match="transpose solve diverged"):
            be.adjoint(seed, wrt=("muFriction",), fields=fields)
    finally:
        be.close()
    assert calls["n"] > 0, "the injection did not land"


def test_a_piece_HANGING_on_one_node_leaves_the_solve_and_its_derivatives_converge(
    suite_bundle: "Callable[[str], str]", monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """A hinged piece, on a MALI-run fixture.

    A hinged piece, on a MALI-run fixture (`mismipplus_8000m_hinge4y_gl`): a floating piece whose
    element graph meets the rest at one node (the collar corner beside the one shelf cell that
    reaches it). Coverage: at the grid's state the component census finds nothing and the corrected
    one exactly the planted piece. Red without (MALI's rule): the piece is in the grid and an
    adjoint with a generic seed stagnates or raises — the null mode of the rotation about the neck.
    Green with (the rule): out of the grid, forward, adjoint and tangent converge and the piece's
    edges carry exactly zero. Negative control: the hinge search disabled (`hanging_pieces` returns
    nothing) — the piece stays and the adjoint fails again, the injection asserted to have landed.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        monkeypatch: pytest's attribute and environment patcher.
    """
    from jaxmali.parameterizations import free_components

    run = _run_dir(suite_bundle, _HINGE)
    doc = json.load(open(os.path.join(run, "doctoring.json")))
    grid = os.path.join(run, "landice_grid.nc")
    hanging_piece_arms = _hanging_piece_arms(doc, grid, monkeypatch, run)

    be = hanging_piece_arms.arm("none")
    try:
        red = hanging_piece_arms.adjoint_fails(be)
    finally:
        be.close()
    be = hanging_piece_arms.arm("out_of_solve")
    try:
        u = np.asarray(be.solve(hanging_piece_arms.fields))
        assert np.all(u[hanging_piece_arms.pe] == 0.0), np.abs(u[hanging_piece_arms.pe]).max()
        g = cast(
            "dict[str, np.ndarray]",
            be.adjoint(
                hanging_piece_arms.rng.standard_normal((u.shape[0],)),
                wrt=("muFriction",),
                fields=hanging_piece_arms.fields,
            ),
        )
        rel_adj = float(cast("Any", be.ctx).last_refine_trace[-1])
        du = np.asarray(
            be.tangent(
                {
                    "muFriction": hanging_piece_arms.rng.standard_normal(hanging_piece_arms.h0.size)
                    * 1e-2
                },
                hanging_piece_arms.fields,
            )
        )
        rel_tan = float(cast("Any", be.ctx).last_refine_trace[-1])
    finally:
        be.close()
    _artifact("s304_front_hinge_state.npz", u=u, du=du, g_mu=np.asarray(g["muFriction"]))
    print(
        f"\nhinge: MALI's rule {red}; the rule: adjoint {rel_adj:.3e}, tangent {rel_tan:.3e}; "
        f"the neck edge {float(np.abs(u[hanging_piece_arms.neck_edges]).max()):.3f} m/a"
    )
    assert np.isfinite(np.asarray(g["muFriction"])).all()
    assert rel_adj <= _EXPECT["deriv_true_rel"] and rel_tan <= _EXPECT["deriv_true_rel"]
    assert np.all(du[hanging_piece_arms.pe] == 0.0)

    calls = {"n": 0}

    def _none(n: int, *a: object, **k: object) -> "np.ndarray":
        calls["n"] += 1
        return np.zeros(n, bool)

    monkeypatch.setattr(free_components, "hanging_pieces", _none)
    be = hanging_piece_arms.arm("out_of_solve")
    try:
        nc = hanging_piece_arms.adjoint_fails(be)
    finally:
        be.close()
    assert calls["n"] > 0, "the injection did not land"
    print(f"   NC (the hinge search disabled): {nc}")


def _hanging_piece_arms(
    doc: "dict",
    grid: "str",
    monkeypatch: "pytest.MonkeyPatch",
    run: "str",
) -> "types.SimpleNamespace":
    """The hanging piece's case: its fields and edges, and its arms' adjoint reads.

    Args:
        doc: The case's doctoring record.
        grid: The case's grid file.
        monkeypatch: pytest's attribute and environment patcher.
        run: The case's run directory.

    Returns:
        A namespace: ``adjoint_fails``, whether each rule's adjoint fails; ``arm``, the backend
        under a rule; ``fields``, the solve's fields; ``h0``, the initial thickness [m];
        ``neck_edges``, the piece's edges but the one it shares with its cut node; ``pe``, the
        piece's edges; ``rng``, the random generator.
    """
    import netCDF4

    from jaxmali.parameterizations import free_components
    from jaxmali.parameterizations.extent import load_mask_adjacency, mali_masks
    from jaxmali.parameterizations.free_components import free_fe_components
    from jaxmali.reference import pin_mali_modes
    from jaxmali.solver.fo.assembly import apply_fo_modes
    from jaxmali.solver.fo.head import FOBackend

    with netCDF4.Dataset(grid) as g:
        h0 = np.asarray(g["thickness"][0, :], float)
        bed = np.asarray(g["bedTopography"][0, :], float)
        eoc = np.asarray(g["edgesOnCell"][:], int) - 1
        diri = np.asarray(g["dirichletVelocityMask"][0, :, :])
    adj = load_mask_adjacency(grid)
    cov = np.where(adj.cells_on_vertex >= adj.n_cells, adj.n_cells, adj.cells_on_vertex)
    c, v, _ = mali_masks(
        adj,
        h0,
        bed,
        rho_ice=918.0,
        rho_ocean=1028.0,
        sea_level=0.0,
        dynamic_thickness=10.0,
        dirichlet_mask=diri,
    )
    piece = sorted(doc["piece"])
    assert np.flatnonzero(free_fe_components(c, v, cov, dirichlet_mask=diri)).tolist() == piece
    real_hang = free_components.hanging_pieces
    monkeypatch.setattr(free_components, "hanging_pieces", lambda n, *a, **k: np.zeros(n, bool))
    assert not free_fe_components(c, v, cov, dirichlet_mask=diri).any(), "the component census"
    monkeypatch.setattr(free_components, "hanging_pieces", real_hang)
    # the piece's edges but the one it shares with its cut node: that edge's value is MALI's
    # midpoint interpolation (`mesh/fem.edge_projection`, ~ the two-cell mean) of the neck's node —
    # live on the shelf's side — and the piece's zero, so it carries half the neck's velocity
    neck_edges = np.intersect1d(eoc[doc["neck"]], eoc[piece])
    pe = np.setdiff1d(np.unique(eoc[piece][eoc[piece] >= 0]), neck_edges)
    assert neck_edges.size == 1, neck_edges
    fields = {"thickness": h0, "bedTopography": bed}
    rng = np.random.default_rng(304)

    def arm(rule: str) -> "FOBackend":
        be = FOBackend(run)
        be.static = apply_fo_modes(pin_mali_modes(be.static), {"free_component_rule": rule})
        return be

    def adjoint_fails(be: "FOBackend") -> str:
        u = np.asarray(be.solve(fields))
        try:
            be.adjoint(rng.standard_normal((u.shape[0],)), wrt=("muFriction",), fields=fields)
        except RuntimeError as e:
            assert "transpose solve diverged" in str(e), str(e)
            return "raised"
        rel = float(cast("Any", be.ctx).last_refine_trace[-1])
        assert rel > 1.0e-6, f"the adjoint converged ({rel:.3e}) with the piece in the grid"
        return f"true residual {rel:.3e}"

    return types.SimpleNamespace(
        adjoint_fails=adjoint_fails,
        arm=arm,
        fields=fields,
        h0=h0,
        neck_edges=neck_edges,
        pe=pe,
        rng=rng,
    )


def test_a_FREE_COMPONENT_keeps_its_mass_until_MALIs_fill_removes_it(
    suite_bundle: "Callable[[str], str]", monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """A free FE component holds still and keeps its mass until MALI's fill removes it.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        monkeypatch: pytest's attribute and environment patcher.
    """
    import netCDF4

    from jaxmali.parameterizations import free_components

    run = _run_dir(suite_bundle, _FREEBODY)
    doc = json.load(open(os.path.join(run, "doctoring.json")))
    piece, collar = doc["piece"], doc["collar"]
    with netCDF4.Dataset(os.path.join(run, "output.nc")) as o:
        mali_h = np.asarray(o["thickness"][:], float)
    with netCDF4.Dataset(os.path.join(run, "landice_grid.nc")) as g:
        area = np.asarray(g["areaCell"][:], float)
    smb = _smb_m_a(run)
    # Coverage, MALI's own run: the piece is there at record 1 and the fill has removed it at 2
    _assert_free_mass(area, collar, mali_h, piece, run, smb)

    # Negative control: the census disabled -> the piece moves and feeds its collar again
    calls = {"n": 0}
    real = free_components.free_fe_components

    def _none(*a: object, **k: object) -> "np.ndarray":
        calls["n"] += 1
        return np.zeros_like(real(*cast("Any", a), **cast("Any", k)))

    monkeypatch.setattr(free_components, "free_fe_components", _none)
    h_nc, _u, _m, _c = _transient(_case(run, {"free_component_rule": "out_of_solve"}), 2)
    assert calls["n"] > 0, "the injection did not land"
    assert np.abs(h_nc[1, collar] - h_nc[0, collar] - smb[collar]).max() > 1.0e-6, (
        "the NC did not fire"
    )


def _assert_free_mass(
    area: "np.ndarray",
    collar: "list[int]",
    mali_h: "np.ndarray",
    piece: "list[int]",
    run: "str",
    smb: "np.ndarray",
) -> "None":
    """Assert the free piece keeps its mass until MALI's fill removes it.

    Args:
        area: The cells' areas [m^2].
        collar: The piece's collar cells.
        mali_h: MALI's thickness per record [m].
        piece: The free piece's cells.
        run: The case's run directory.
        smb: The SMB [m yr^-1].
    """
    assert (mali_h[1, piece] > 0.0).all() and (mali_h[2, piece] == 0.0).all()

    h_a, u_a, mesh, _cfg = _transient(_case(run, {}), _N_STEPS)
    h_b, u_b, _m, _c = _transient(_case(run, {"free_component_rule": "out_of_solve"}), _N_STEPS)
    _artifact(
        "s304_front_freebody_transient.npz",
        h_mali_rule=h_a,
        h_rule=h_b,
        u_mali_rule=u_a,
        u_rule=u_b,
    )
    pe = np.unique(np.concatenate(_edges_of(mesh, piece)))
    off = np.ones(mali_h.shape[1], bool)
    off[collar] = False
    # the default arm is MALI's run, the collar's null-space motion bounded and stated
    d = np.abs(h_a - mali_h[1 : _N_STEPS + 1])
    assert d[:, off].max() <= _EXPECT["vs_mali"], d[:, off].max()
    assert d[:, collar].max() <= _EXPECT["freebody_vs_mali_collar"], d[:, collar].max()
    # the year-1 solve (step 2's velocity): the piece moves under MALI's rule, is still under ours
    assert np.abs(u_a[1][pe]).max() > 0.0
    assert np.all(u_b[1][pe] == 0.0)
    # the collar takes no inflow from the piece: its step-2 change is its SMB
    dc = h_b[1, collar] - h_b[0, collar]
    assert np.abs(dc - smb[collar]).max() <= 1.0e-10, dc - smb[collar]
    inflow = float(((h_a[1, collar] - h_a[0, collar] - smb[collar]) * area[collar]).sum())
    assert inflow > 0.0
    # and the fill removes the piece at year 2 in both, as MALI's: the mass it kept leaves with it
    assert (h_a[1, piece] == 0.0).all() and (h_b[1, piece] == 0.0).all()
    assert np.abs(h_a[:, off] - h_b[:, off]).max() <= _EXPECT["arms_off_collar"]
    # the whole domain's volume after the fill differs by exactly what the collar did not receive:
    # that mass stayed in the piece and the fill took it (the collar's SMB is zero by the doctoring)
    dv = float(((h_b[1] - h_a[1]) * area).sum())
    assert abs(dv + inflow) <= 1.0e-6 * abs(inflow), (dv, inflow)


_BOTH = {"fed_tip_rule": "ceiling", "free_component_rule": "out_of_solve"}


def _mesh_area_of(run: str) -> "jax.Array | np.ndarray":
    """The bundle's cell areas, for a lane's J read off a Trajectory (the objective's own form).

    Args:
        run: The bundle's run directory.

    Returns:
        The cell areas [m^2].
    """
    from jaxmali.mesh.io import load_mpas_mesh

    return load_mpas_mesh(os.path.join(run, "landice_grid.nc")).area_cell


def _objective(case: str, n_steps: int, lane: "str | None" = None) -> tuple:
    """A trajectory functional of the pair of controls through the composed scan.

    A trajectory functional of the pair of controls through the composed scan, as
    `Model.run(controls=…)` differentiates it: ``J = Σ_k Σ area H_k² / (A · 1e4)``. Returns
    ``(J, (mu0, s0), solver, lane_info)`` — the caller closes the solver; ``J.walk(mu, s)`` returns
    the Trajectory J reads.

    ``lane`` (the fixed-dt lane and the through lane, both on a schedule the CFL SETS): ``None`` is
    the plain fixed-step walk; ``"held"``, ``"fixed"`` and ``"through"`` run the adaptive scan with
    the fixture's 1-yr step as the force interval at a CFL fraction scaled so the START proposal is
    0.4 of the interval — three CFL-set steps per year, moving with the state (at the fixture's own
    fraction the proposal is 14.8-15.9 yr, n = 1, and a lane walks the plain schedule: it cannot
    fail on the step). ``fixed`` takes n from the rule's own formula at that start,
    n = ceil(interval / proposal) = 3, dt = ceil(interval / n) whole seconds (`inversion/walks.py`'s
    `FixedStep._n_for` / `dt_s`, pinned by `test_dt_control`); ``through`` sets
    ``dt_derivative="through"``; ``held`` is the adaptive scan with the default derivative. One
    startup solve reads the proposal. ``lane_info`` is ``(n, dt_s, proposal_s, fraction)``, or
    ``None`` on the plain walk.

    Args:
        case: The case directory.
        n_steps: The steps walked.
        lane: The adaptive lane, or None for the plain fixed-step walk.

    Returns:
        ``(J, (mu0, s0), solver, lane_info)``.
    """
    import dataclasses
    import math

    import jax.numpy as jnp

    from jaxmali.core.config import config_from_template
    from jaxmali.core.constants import SECONDS_PER_YEAR
    from jaxmali.core.controls import Controls
    from jaxmali.model import adaptive_dt_unaligned, forward

    grid = os.path.join(case, "landice_grid.nc")
    cfg = config_from_template(case)
    objective_rig = _objective_rig(case, cfg, grid)

    lane_info = None
    if lane is not None:
        assert lane in ("held", "fixed", "through"), lane
        cfg = dataclasses.replace(cfg, adaptive_timestep=True, adaptive_force_interval=1.0)
        c0 = Controls(
            mu_friction=jnp.asarray(objective_rig.mu0),
            stiffness_factor=jnp.asarray(objective_rig.s0),
        )
        solved = objective_rig.procs[0](
            objective_rig.mesh, cfg, objective_rig.st0(), c0, 0.0, cast("jax.Array", 0.0)
        )
        prop_rig = float(adaptive_dt_unaligned(objective_rig.mesh, solved, cfg))
        frac = float(cfg.adaptive_cfl_fraction) * (0.4 * SECONDS_PER_YEAR / prop_rig)
        cfg = dataclasses.replace(cfg, adaptive_cfl_fraction=frac)
        prop = float(adaptive_dt_unaligned(objective_rig.mesh, solved, cfg))
        assert 0.3 * SECONDS_PER_YEAR < prop < 0.5 * SECONDS_PER_YEAR, (prop_rig, prop, frac)
        n = max(1, math.ceil(SECONDS_PER_YEAR / prop - 1e-9))
        lane_info = (n, float(math.ceil(SECONDS_PER_YEAR / n)), prop, frac)

    def walk(mu: "jax.Array", s: "jax.Array") -> "Trajectory":
        if lane is None:
            return forward(
                objective_rig.mesh,
                cfg,
                objective_rig.st0(),
                Controls(mu_friction=mu, stiffness_factor=s),
                objective_rig.procs,
                dt=1.0,
                n_steps=n_steps,
                observe=lambda m, s_: s_.H,
            )
        if lane == "fixed":
            return forward(
                objective_rig.mesh,
                cfg,
                objective_rig.st0(),
                Controls(mu_friction=mu, stiffness_factor=s),
                objective_rig.procs,
                n_intervals=n_steps,
                steps_per_interval=cast("tuple[int, float, float, float]", lane_info)[0],
                dt_fixed=jnp.asarray(cast("tuple[int, float, float, float]", lane_info)[1]),
                observe=lambda m, s_: s_.H,
            )
        return forward(
            objective_rig.mesh,
            cfg,
            objective_rig.st0(),
            Controls(mu_friction=mu, stiffness_factor=s),
            objective_rig.procs,
            n_intervals=n_steps,
            steps_per_interval=8,
            dt_derivative="through" if lane == "through" else "held",
            observe=lambda m, s_: s_.H,
        )

    def J(mu: "jax.Array", s: "jax.Array") -> "jax.Array":
        traj = walk(mu, s)
        if lane is None:
            return jnp.sum(objective_rig.area * traj.observed**2) / (
                jnp.sum(objective_rig.area) * 1.0e4
            )
        live = traj.live.astype(traj.observed.dtype)[:, None]
        return jnp.sum(live * objective_rig.area * traj.observed**2) / (
            jnp.sum(objective_rig.area) * 1.0e4
        )

    cast("Any", J).walk = walk
    return (
        J,
        (jnp.asarray(objective_rig.mu0), jnp.asarray(objective_rig.s0)),
        objective_rig.solver,
        lane_info,
    )


def _objective_rig(
    case: "str",
    cfg: "Config",
    grid: "str",
) -> "types.SimpleNamespace":
    """The objective's rig: the mesh, the solver, the processes and the controls.

    Args:
        case: The case directory.
        cfg: The case's configuration.
        grid: The case's grid file.

    Returns:
        A namespace: ``area``, the cells' areas [m^2]; ``mesh``, the case's mesh; ``mu0``, the basal
        friction from the file; ``procs``, the processes; ``s0``, the stiffness factor from the
        file; ``solver``, the FO solver; ``st0``, the initial state.
    """
    import jax.numpy as jnp
    import netCDF4

    from jaxmali.core.state import ModelState
    from jaxmali.forcing.smb import smb_provider_from_file
    from jaxmali.mesh.io import initial_thickness_from_grid, load_mpas_mesh
    from jaxmali.model import compose_from_config
    from jaxmali.parameterizations.extent import bed_topography_from_grid, load_mask_adjacency
    from jaxmali.solver.factory import solver_from_case

    mesh = load_mpas_mesh(grid)
    h0 = np.asarray(initial_thickness_from_grid(grid), float)
    bed = np.asarray(bed_topography_from_grid(grid), float)
    with netCDF4.Dataset(grid) as g:
        mu0 = np.asarray(g["muFriction"][0, :], float)
        s0 = np.asarray(g["stiffnessFactor"][0, :], float)
    vel, solver, seed, _p = solver_from_case(
        "fo", template_dir=case, grid_path=grid, rho_ice=cfg.rho_ice, config=cfg
    )
    procs = compose_from_config(
        mesh,
        cfg,
        solver=vel,
        bed_topography=jnp.asarray(bed),
        mask_adjacency=load_mask_adjacency(grid),
        smb_fn=smb_provider_from_file(grid, rho_ice=cfg.rho_ice),
        initial_thickness=jnp.asarray(h0),
    )
    area = jnp.asarray(mesh.area_cell)

    def st0() -> "ModelState":
        return ModelState(H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges), solver_seed=seed)

    return types.SimpleNamespace(
        area=area, mesh=mesh, mu0=mu0, procs=procs, s0=s0, solver=solver, st0=st0
    )


@pytest.mark.parametrize(
    "bundle, record, n_steps",
    [(_FEDTIP, None, 3), (_FREEBODY, 1, 1), (_HINGE, None, 1)],
    ids=["fedtip_tongue", "freebody_piece", "hinged_piece"],
)
def test_the_VARIANTS_transient_GRADIENT_matches_central_FD_at_the_states_they_change(
    suite_bundle: "Callable[[str], str]",
    monkeypatch: "pytest.MonkeyPatch",
    bundle: str,
    record: int,
    n_steps: int,
) -> None:
    """The configuration the inversions run, its derivative.

    Both variants on, the gradient of a trajectory functional of the pair (muFriction,
    stiffnessFactor) through the composed scan against central differences along one joint
    direction, on each fixture from a state its variant changes — the fed tongue promoted at every
    solve (3 steps from record 0), the free piece out of the grid (one step from MALI's record 1,
    whose solve is the FE-free one). The shape half (the same operators, served against replicated,
    bitwise at these states) is `test_fo_served.py`'s front-variants lane; this is the transient
    half, at np=1.

    Switch census, asserted: the solver's recorded dynamic sets are identical across the base and
    both FD arms at every solve, so the difference quotient crosses no mask. Red without: on the
    hinged state under MALI's rule the same gradient raises (the transpose meets the piece's rigid
    motion), the state the rule exists for. The free-body state has no such control in the
    transient: MALI's fill removes the piece's mass in its step and the state's velocity on the
    piece's edges is zero under either rule, so no trajectory functional seeds the piece and MALI's
    rule's gradient is the variant's there. Its derivative under MALI's rule is the backend's, red
    without in
    `test_a_FREE_COMPONENT_leaves_the_solve_and_its_derivatives_converge_where_MALIs_rule_diverges`.

    And the variant lanes: the fixed-dt lane and the through lane, both on a schedule the CFL sets
    (`_objective`'s ``lane``): the same gradient, direction, census and band through the adaptive
    scan with ``dt_fixed`` at the rule's n, and with ``dt_derivative="through"`` against central FD
    of the unfloored forward with its schedule free (a test-side patch of the module's two named
    roundings). What lets each fail, asserted: the fixed schedule differs from the CFL's at the same
    fraction (the through lane's base walk), and the through lane's probe moves the unfloored
    schedule at equal step counts; the held gradient at the same fraction is read against the same
    free FD as the through lane's control.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        monkeypatch: pytest's attribute and environment patcher.
        bundle: The bundle.
        record: MALI's record the case starts from, or None for the grid's.
        n_steps: The steps walked.
    """
    variant_walk_tools = _variant_walk_tools(bundle, monkeypatch, suite_bundle)
    _cost, d_mu, d_s, g_held, sched_held = _lane_cost(variant_walk_tools.run)
    for lane_name in ("plain", "through", "fixed"):
        d_mu, d_s, g_held, sched_held = _variant_lane(
            bundle,
            lane_name,
            n_steps,
            record,
            variant_walk_tools,
            _cost,
            d_mu,
            d_s,
            g_held,
            sched_held,
        )
    if bundle == _HINGE:
        _red_under_malis_rule(
            bundle, cast("jax.Array", d_mu), d_s, n_steps, variant_walk_tools, record
        )


def _variant_lane(
    bundle: str,
    lane_name: str,
    n_steps: int,
    record: int,
    variant_walk_tools: "types.SimpleNamespace",
    _cost: "Callable[..., float]",
    d_mu: "jax.Array | None",
    d_s: "jax.Array | None",
    g_held: "float | None",
    sched_held: "np.ndarray | None",
) -> tuple:
    """One lane of the variants' gradient against central FD, its verdict asserted.

    Args:
        bundle: The bundle.
        lane_name: The lane: ``plain``, ``through`` or ``fixed``.
        n_steps: The steps walked.
        record: MALI's record the case starts from, or None for the grid's.
        variant_walk_tools: The walk's tools (`_variant_walk_tools`).
        _cost: The lane's cost of a walk.
        d_mu: The FD direction in the basal friction, or None before the first lane draws it.
        d_s: The FD direction in the stiffness factor, or None before the first lane draws it.
        g_held: The held gradient along the direction, once the through lane has measured it.
        sched_held: The held schedule [yr], once the through lane has measured it.

    Returns:
        ``(d_mu, d_s, g_held, sched_held)`` for the lanes after this one.
    """
    J, lane, mu0, s0, shift, side, solver, switched = _variant_objective(
        lane_name, n_steps, record, variant_walk_tools.run, variant_walk_tools.seen
    )
    try:
        if d_mu is None:
            d_mu, d_s = _fd_direction(mu0, s0)
        arm = _lane_arms(
            J,
            _cost,
            bundle,
            d_mu,
            d_s,
            lane,
            lane_name,
            mu0,
            s0,
            variant_walk_tools,
            shift,
            switched,
        )
        if lane_name == "through":
            # the held control at the same fraction and the same control: its gradient and
            # its schedule
            g_held, sched_held = _held_gradient(
                d_mu,
                d_s,
                arm.mu_c,
                n_steps,
                record,
                variant_walk_tools.run,
                arm.s_c,
                variant_walk_tools.sched_of,
            )
    finally:
        solver.close()
    _lane_verdict(
        arm,
        bundle,
        d_mu,
        d_s,
        g_held,
        lane,
        lane_name,
        n_steps,
        variant_walk_tools,
        sched_held,
        side,
    )
    return d_mu, d_s, g_held, sched_held


def _lane_arms(
    J: "Callable[..., jax.Array]",
    _cost: "Callable[..., float]",
    bundle: str,
    d_mu: "jax.Array",
    d_s: "jax.Array | None",
    lane: "tuple | None",
    lane_name: str,
    mu0: "jax.Array",
    s0: "jax.Array",
    variant_walk_tools: "types.SimpleNamespace",
    shift: int,
    switched: list,
) -> "types.SimpleNamespace":
    """The lane's control, its central FD arms and the gradient there.

    The control the lane differentiates at: MISMIP+ is mirror-symmetric, two front edges share one
    CFL speed to round-off, and at the fixture's own control the base walk hops between them — a tie
    of MALI's `min` over edges where J's derivative is one-sided. The through lane therefore
    differentiates at a generic control k eps (d_mu, d_s) off the fixture's (`_through_control`),
    with a central difference of 0.3 eps there; the plain and fixed lanes stay at the fixture's
    control with +-eps (nothing in a fixed step depends on the state). The FD arms run under the
    unfloored step on the through lane; the gradient is taken outside it.

    Args:
        J: The variants' objective on the lane.
        _cost: The lane's cost of a walk.
        bundle: The bundle.
        d_mu: The FD direction in the basal friction.
        d_s: The FD direction in the stiffness factor.
        lane: The objective's lane, or None for the plain one.
        lane_name: The lane: ``plain``, ``through`` or ``fixed``.
        mu0: The basal friction from the file.
        s0: The stiffness factor from the file.
        variant_walk_tools: The walk's tools (`_variant_walk_tools`).
        shift: The control's shift, in eps, before the through lane picks one.
        switched: The CFL edges the arms switch, before the lane reads them.

    Returns:
        A namespace: ``base_walk``, the walk at the control (None on the plain lane); ``mu_c`` and
        ``s_c``, the control; ``central_fd``, the central FD (`_central_fd`); ``shift``, the
        control's shift; ``switched``, the CFL edges the arms switch; ``val``, ``g_mu`` and ``g_s``,
        the objective and its gradient at the control.
    """
    import contextlib

    mu_c, s_c, e = mu0, s0, variant_walk_tools.eps
    with variant_walk_tools.unfloored if lane_name == "through" else contextlib.nullcontext():
        if lane_name == "through":
            e = 0.3 * variant_walk_tools.eps
            mu_c, s_c, shift, base_walk = _through_control(
                J, bundle, d_mu, d_s, e, mu0, s0, variant_walk_tools
            )
        else:
            base_walk = None if lane is None else cast("Any", J).walk(mu_c, s_c)
        central_fd = _central_fd(J, _cost, d_mu, d_s, e, lane, mu_c, s_c, variant_walk_tools.seen)
        if lane is not None:
            eb, ep, em = (
                variant_walk_tools.edges_of(base_walk),
                variant_walk_tools.edges_of(central_fd.tp),
                variant_walk_tools.edges_of(central_fd.tm),
            )
            switched = sorted(
                {int(x) for x in np.concatenate([ep, em]) if x not in set(eb.tolist())}
            )
    val, (g_mu, g_s) = jax.value_and_grad(J, argnums=(0, 1))(mu_c, s_c)
    return types.SimpleNamespace(
        base_walk=base_walk,
        mu_c=mu_c,
        s_c=s_c,
        central_fd=central_fd,
        shift=shift,
        switched=switched,
        val=val,
        g_mu=g_mu,
        g_s=g_s,
    )


def _through_control(
    J: "Callable[..., jax.Array]",
    bundle: str,
    d_mu: "jax.Array",
    d_s: "jax.Array | None",
    e: float,
    mu0: "jax.Array",
    s0: "jax.Array",
    variant_walk_tools: "types.SimpleNamespace",
) -> tuple:
    """The through lane's control: the first shift at which the base and its arms keep one edge.

    The first k in 1..3 at which the base walk at k eps along the direction and its +-e arms keep
    one limiting edge (asserted).

    Args:
        J: The variants' objective on the lane.
        bundle: The bundle.
        d_mu: The FD direction in the basal friction.
        d_s: The FD direction in the stiffness factor.
        e: The FD's step.
        mu0: The basal friction from the file.
        s0: The stiffness factor from the file.
        variant_walk_tools: The walk's tools (`_variant_walk_tools`).

    Returns:
        ``(mu_c, s_c, shift, base_walk)``: the control, its shift in eps and the walk there.
    """
    found = False
    for shift in (1, 2, 3):
        mu_c, s_c = (
            mu0 + shift * variant_walk_tools.eps * d_mu,
            s0 + shift * variant_walk_tools.eps * cast("jax.Array", d_s),
        )
        base_walk = cast("Any", J).walk(mu_c, s_c)
        eb, em, ep, ok = _edges_held(
            J, base_walk, d_mu, d_s, e, variant_walk_tools.edges_of, mu_c, s_c
        )
        print(
            f"  {bundle} through census at k = {shift}: base {eb.tolist()}, + "
            f"{ep.tolist()}, - {em.tolist()} -> {'one edge' if ok else 'a tie'}"
        )
        if ok:
            found = True
            break
    assert found, f"{bundle}: no control within 3 eps keeps one limiting edge"
    return mu_c, s_c, shift, base_walk


def _red_under_malis_rule(
    bundle: str,
    d_mu: "jax.Array",
    d_s: "jax.Array | None",
    n_steps: int,
    variant_walk_tools: "types.SimpleNamespace",
    record: int,
) -> None:
    """Red without: under MALI's rule the transpose meets the piece's rigid motion.

    It raises, or (a stagnation that ends inside the refinement loop) the gradient misses central
    FD by far more than the variants' band.

    Args:
        bundle: The bundle.
        d_mu: The FD direction in the basal friction.
        d_s: The FD direction in the stiffness factor.
        n_steps: The steps walked.
        variant_walk_tools: The walk's tools (`_variant_walk_tools`).
        record: MALI's record the case starts from, or None for the grid's.
    """
    import jax.numpy as jnp

    J0, (mu0, s0), solver, _lane = _objective(
        _case(variant_walk_tools.run, {}, record=record), n_steps
    )
    try:
        try:
            g0m, g0s = jax.grad(J0, argnums=(0, 1))(mu0, s0)
        except (RuntimeError, ValueError) as e:
            assert "transpose solve diverged" in str(e), str(e)[-400:]
            red = "the transpose raised"
        else:
            fd0 = (
                float(
                    J0(
                        mu0 + variant_walk_tools.eps * cast("jax.Array", d_mu),
                        s0 + variant_walk_tools.eps * cast("jax.Array", d_s),
                    )
                )
                - float(
                    J0(
                        mu0 - variant_walk_tools.eps * cast("jax.Array", d_mu),
                        s0 - variant_walk_tools.eps * cast("jax.Array", d_s),
                    )
                )
            ) / (2.0 * variant_walk_tools.eps)
            ad0 = float(
                jnp.vdot(g0m, cast("jax.Array", d_mu)) + jnp.vdot(g0s, cast("jax.Array", d_s))
            )
            rel0 = abs(fd0 - ad0) / max(abs(ad0), 1e-300)
            assert rel0 > 100.0 * _EXPECT["variants_fd_rel"], (ad0, fd0, rel0)
            red = f"AD vs FD {rel0:.3e}"
    finally:
        solver.close()
    print(f"   {bundle} under MALI's rule: {red}")


def _lane_verdict(
    arm: "types.SimpleNamespace",
    bundle: str,
    d_mu: "jax.Array",
    d_s: "jax.Array | None",
    g_held: "float | None",
    lane: "tuple | None",
    lane_name: str,
    n_steps: int,
    variant_walk_tools: "types.SimpleNamespace",
    sched_held: "np.ndarray | None",
    side: object,
) -> None:
    """The lane's verdict: its gradient against central FD, recorded and asserted.

    The directional derivative against the central difference within the variants' band, the
    arms' solver masks identical solve for solve (the difference quotient crosses no mask), and
    what lets each lane fail: the through lane's probe moves the schedule and the held gradient
    misses the free FD by more than it does; the fixed lane's schedule is the rule's n and differs
    from the held one. The lane's record is written first.

    Args:
        arm: The lane's arms (`_lane_arms`).
        bundle: The bundle.
        d_mu: The FD direction in the basal friction.
        d_s: The FD direction in the stiffness factor.
        g_held: The held gradient along the direction, once the through lane has measured it.
        lane: The objective's lane, or None for the plain one.
        lane_name: The lane: ``plain``, ``through`` or ``fixed``.
        n_steps: The steps walked.
        variant_walk_tools: The walk's tools (`_variant_walk_tools`).
        sched_held: The held schedule [yr], once the through lane has measured it.
        side: The FD's side.
    """
    import jax.numpy as jnp

    ad = float(jnp.vdot(arm.g_mu, d_mu) + jnp.vdot(arm.g_s, cast("jax.Array", d_s)))
    rel = abs(arm.central_fd.fd - ad) / max(abs(ad), 1e-300)
    sp, sm = (
        variant_walk_tools.sched_of(arm.central_fd.tp),
        variant_walk_tools.sched_of(arm.central_fd.tm),
    )
    moved_s = float(np.abs(sp - sm).sum() * 31536000.0) if sp.shape == sm.shape else float("nan")
    held_rel = (
        None
        if g_held is None or lane_name != "through"
        else abs(arm.central_fd.fd - g_held) / max(abs(arm.central_fd.fd), 1e-300)
    )
    _suffix = "" if lane is None else f"_{lane_name}_lane"
    _artifact(
        f"s304_front_variants_fd_{bundle}{_suffix}.npz",
        g_mu=np.asarray(arm.g_mu),
        g_s=np.asarray(arm.g_s),
        fd=np.array([arm.central_fd.fd]),
        ad=np.array([ad]),
        J=np.array([float(arm.val)]),
        lane=np.array([] if lane is None else list(lane), dtype=float),
        schedule_plus_s=sp * 31536000.0,
        schedule_minus_s=sm * 31536000.0,
        schedule_base_s=np.zeros(0)
        if arm.base_walk is None
        else variant_walk_tools.sched_of(arm.base_walk) * 31536000.0,
        schedule_held_s=np.zeros(0) if sched_held is None else sched_held * 31536000.0,
        held_directional=np.array([np.nan if g_held is None else g_held]),
        fd_side=np.array([side]),
        edges_switched=np.asarray(arm.switched, dtype=np.int64),
        control_shift=np.array([arm.shift]),
    )
    how = "" if lane is None else f": n {lane[0]}, dt {lane[1]:.0f} s, proposal {lane[2]:.0f} s"
    print(
        f"\n{bundle} [{lane_name}{how}]: J {float(arm.val):.9e}  AD {ad:.9e}  FD "
        f"{arm.central_fd.fd:.9e}  rel {rel:.3e}; FD arms moved the schedule {moved_s:.0f} s"
        + (
            ""
            if held_rel is None
            else f"; the HELD gradient against the free FD rel {held_rel:.3e}"
        )
    )
    n_solves = n_steps * (1 if lane is None else lane[0])
    assert len(arm.central_fd.sets_p) == len(arm.central_fd.sets_m) >= n_solves, (
        lane_name,
        len(arm.central_fd.sets_p),
        len(arm.central_fd.sets_m),
    )
    assert all(
        np.array_equal(a, b) for a, b in zip(arm.central_fd.sets_p, arm.central_fd.sets_m)
    ), f"the FD arms cross a mask ({lane_name})"
    assert sp.shape == sm.shape, (lane_name, sp.shape, sm.shape)
    if lane_name == "through":
        assert moved_s > 1.0, "the probe did not move the schedule — the through lane cannot fail"
        assert cast("float", held_rel) > rel, (held_rel, rel)
    if lane_name == "fixed":
        sb = variant_walk_tools.sched_of(arm.base_walk)
        assert np.array_equal(sp, sm) and len(sb) == n_steps * cast("tuple", lane)[0], (sp, sm, sb)
        assert sb.shape != cast("Any", sched_held).shape or not np.allclose(
            sb, cast("Any", sched_held), rtol=1e-6
        ), (
            sb,
            sched_held,
        )
    assert abs(ad) > 0.0 and rel <= _EXPECT["variants_fd_rel"], (
        lane_name,
        ad,
        arm.central_fd.fd,
        rel,
    )


def _variant_walk_tools(
    bundle: "str",
    monkeypatch: "pytest.MonkeyPatch",
    suite_bundle: "Callable[..., str]",
) -> "types.SimpleNamespace":
    """The walk's tools: the unfloored step patch, the schedule and edge reads.

    Args:
        bundle: The bundle.
        monkeypatch: pytest's attribute and environment patcher.
        suite_bundle: Resolves a MALI reference bundle by name.

    Returns:
        A namespace: ``edges_of``, the live CFL edges of a walk; ``eps``, the FD's scale; ``run``,
        the case's run directory; ``sched_of``, the live steps of a walk; ``seen``, the solver masks
        recorded; ``unfloored``, the patch that lifts the step's floor and rounding.
    """
    from unittest import mock as _mock

    import jaxmali.model as _M

    unfloored = _mock.patch.multiple(
        _M, _floor_s=lambda x, derivative="held": x, _round_s=lambda x, derivative="held": x
    )

    def sched_of(tr: "Trajectory") -> np.ndarray:
        return np.asarray(tr.dts)[np.asarray(tr.live).astype(bool)]

    def edges_of(tr: "Trajectory") -> np.ndarray:
        return np.asarray(tr.cfl_edge)[np.asarray(tr.live).astype(bool)]

    run = _run_dir(suite_bundle, bundle)
    seen = _record_solver_masks(monkeypatch)
    eps = 1.0e-2
    return types.SimpleNamespace(
        edges_of=edges_of, eps=eps, run=run, sched_of=sched_of, seen=seen, unfloored=unfloored
    )


def _lane_cost(
    run: "str",
) -> "tuple[Callable[..., float], None, None, None, None]":
    """The lane's cost and its derivative's starting values.

    Args:
        run: The case's run directory.

    Returns:
        ``_cost``, the lane's cost of a walk; ``d_mu``, the direction in the basal friction;
        ``d_s``, the direction in the SMB; ``g_held``, the held lane's directional derivative;
        ``sched_held``, the held lane's step schedule.
    """
    d_mu = d_s = None
    sched_held = None
    g_held = None
    area_c = np.asarray(_mesh_area_of(run))

    def _cost(tr: "Trajectory") -> float:
        # J from a lane's walk: the live-weighted sum `J` reads
        live = np.asarray(tr.live).astype(float)[:, None]
        return float(
            np.sum(live * area_c * np.asarray(tr.observed) ** 2) / (np.sum(area_c) * 1.0e4)
        )

    return _cost, d_mu, d_s, g_held, sched_held


def _variant_objective(
    lane_name: "str",
    n_steps: "int",
    record: "int",
    run: "str",
    seen: "list[Any]",
) -> "tuple":
    """The variants' objective on the lane, and the FD's starting side.

    Args:
        lane_name: The lane's name.
        n_steps: The steps walked.
        record: MALI's record the case starts from, or None for the grid's.
        run: The case's run directory.
        seen: The solver masks recorded.

    Returns:
        ``J``, the objective; ``lane``, the objective's lane; ``mu0``, the basal friction from the
        file; ``s0``, the stiffness factor from the file; ``shift``, the FD's shift; ``side``, the
        FD's side; ``solver``, the FO solver; ``switched``, the switches the arms cross.
    """
    seen.clear()
    J, (mu0, s0), solver, lane = _objective(
        _case(run, _BOTH, record=record),
        n_steps,
        lane=None if lane_name == "plain" else lane_name,
    )
    switched: "list[Any]"
    side, switched, shift = "central", [], 0
    return J, lane, mu0, s0, shift, side, solver, switched


def _fd_direction(
    mu0: "jax.Array",
    s0: "jax.Array",
) -> "tuple[jax.Array, jax.Array]":
    """A random direction in the controls, scaled to each.

    Args:
        mu0: The basal friction from the file.
        s0: The SMB from the file.

    Returns:
        ``d_mu``, the direction in the basal friction; ``d_s``, the direction in the SMB.
    """
    import jax.numpy as jnp

    rng = np.random.default_rng(304)
    d_mu = jnp.asarray(np.asarray(mu0) * rng.standard_normal(mu0.shape[0]) * 1.0e-2)
    d_s = jnp.asarray(np.asarray(s0) * rng.standard_normal(s0.shape[0]) * 1.0e-2)
    return d_mu, d_s


def _edges_held(
    J: "Callable[..., jax.Array]",
    base_walk: "Trajectory",
    d_mu: "jax.Array",
    d_s: "jax.Array | None",
    e: "float",
    edges_of: "Callable[..., Any]",
    mu_c: "jax.Array",
    s_c: "jax.Array",
) -> "tuple":
    """The CFL edges of the base walk and its two arms, and whether all agree.

    Args:
        J: The objective.
        base_walk: The walk at the base controls.
        d_mu: The direction in the basal friction.
        d_s: The direction in the SMB.
        e: The FD step.
        edges_of: The live CFL edges of a walk.
        mu_c: The basal friction at the base.
        s_c: The SMB at the base.

    Returns:
        ``eb``, the base walk's CFL edges; ``em``, the minus arm's CFL edges; ``ep``, the plus arm's
        CFL edges; ``ok``, whether the walks' CFL edges agree.
    """
    tp0 = cast("Any", J).walk(mu_c + e * d_mu, s_c + e * cast("jax.Array", d_s))
    tm0 = cast("Any", J).walk(mu_c - e * d_mu, s_c - e * cast("jax.Array", d_s))
    eb, ep, em = edges_of(base_walk), edges_of(tp0), edges_of(tm0)
    ok = (
        ep.shape == eb.shape
        and em.shape == eb.shape
        and np.array_equal(ep, eb)
        and np.array_equal(em, eb)
        and len(set(eb.tolist())) == 1
    )
    return eb, em, ep, ok


def _central_fd(
    J: "Callable[..., jax.Array]",
    _cost: "Callable[..., float]",
    d_mu: "jax.Array",
    d_s: "jax.Array | None",
    e: "float",
    lane: "tuple | None",
    mu_c: "jax.Array",
    s_c: "jax.Array",
    seen: "list[Any]",
) -> "types.SimpleNamespace":
    """The central FD along the direction, and the solver masks each arm saw.

    Args:
        J: The objective.
        _cost: The lane's cost of a walk.
        d_mu: The direction in the basal friction.
        d_s: The direction in the SMB.
        e: The FD step.
        lane: The objective's lane.
        mu_c: The basal friction at the base.
        s_c: The SMB at the base.
        seen: The solver masks recorded.

    Returns:
        A namespace: ``fd``, the central FD; ``sets_m``, the solver masks the minus arm saw;
        ``sets_p``, the solver masks the plus arm saw; ``tm``, the minus arm's walk; ``tp``, the
        plus arm's walk.
    """
    seen.clear()
    tp = cast("Any", J).walk(mu_c + e * d_mu, s_c + e * cast("jax.Array", d_s))
    jp = float(J(mu_c + e * d_mu, s_c + e * cast("jax.Array", d_s))) if lane is None else _cost(tp)
    sets_p = [d for _h, d in seen]
    seen.clear()
    tm = cast("Any", J).walk(mu_c - e * d_mu, s_c - e * cast("jax.Array", d_s))
    jm = float(J(mu_c - e * d_mu, s_c - e * cast("jax.Array", d_s))) if lane is None else _cost(tm)
    sets_m = [d for _h, d in seen]
    fd = (jp - jm) / (2.0 * e)
    return types.SimpleNamespace(fd=fd, sets_m=sets_m, sets_p=sets_p, tm=tm, tp=tp)


def _held_gradient(
    d_mu: "jax.Array",
    d_s: "jax.Array | None",
    mu_c: "jax.Array",
    n_steps: "int",
    record: "int",
    run: "str",
    s_c: "jax.Array",
    sched_of: "Callable[..., Any]",
) -> "tuple":
    """The held lane's directional derivative and its step schedule.

    Args:
        d_mu: The direction in the basal friction.
        d_s: The direction in the SMB.
        mu_c: The basal friction at the base.
        n_steps: The steps walked.
        record: MALI's record the case starts from, or None for the grid's.
        run: The case's run directory.
        s_c: The SMB at the base.
        sched_of: The live steps of a walk.

    Returns:
        ``g_held``, the held lane's directional derivative; ``sched_held``, the held lane's step
        schedule.
    """
    import jax.numpy as jnp

    J_h, _c, solver_h, _l = _objective(_case(run, _BOTH, record=record), n_steps, lane="held")
    try:
        g_hm, g_hs = jax.grad(J_h, argnums=(0, 1))(mu_c, s_c)
        g_held = float(jnp.vdot(g_hm, d_mu) + jnp.vdot(g_hs, cast("jax.Array", d_s)))
        sched_held = sched_of(J_h.walk(mu_c, s_c))
    finally:
        solver_h.close()
    return g_held, sched_held
