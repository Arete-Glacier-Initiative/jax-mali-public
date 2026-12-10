"""The whole physics stack composed on the owned solver, at 8 km for 10 yr.

The rows' messages print the gate's label, the composed stack.

What it gates. Front maintenance depends on masks and removal on connectivity, and both derive from
the solve's dynamic set, so a solver with a different mask convention can interact with them. The
other FO gates drive FO at a state or through a bare continuity trajectory; none of them puts the
front-maintenance family, a state-derived melt law and file-ingested forcing in the same step as
the owned solver.

The interaction under test, from the audit of the dynamic-ice mask's consumers: every consumer of
`MASK_DYNAMIC_ICE` is the velocity solve or its edge-output convention, and nothing in
`conservation/`, `parameterizations/`, `forcing/` or `model.py` reads it. So the only channel by
which FO's dynamic set reaches the rest of the model is the zeroed velocity: the head builds
``keep = dyn_edge & ~uphill`` (`FOBackend.edge_semantics`) and zeroes the edge output off it, and
`continuity_step` consumes ``u_edge`` alone.

That framing is a coverage claim, so it is asserted here, not narrated, by
`test_the_dynamic_set_reaches_the_model_only_through_the_zeroed_velocity`, whose docstring states
the claim's checkable form. The companion structural half, that no physics module reads the mask,
is `tests/unit/test_declared_variants.py::test_the_dynamic_ice_mask_has_no_physics_consumer`.

Why this fixture, physically, per category, from the bundle's own namelist and globalStats (no
solves):

| category | on this bundle | magnitude (MALI's own globalStats) |
|---|---|---|
| transport | `'fo'` advection, `forward_euler`, dt = 1 yr | at most 1.6345 m a step |
| forcing | `sfcMassBal` non-zero on 1105/1105 cells | `totalSfcMassBal` 14.15 Gt/yr |
| front maint. | `apply_calving_mask`, 20 masked | `totalCalvingFlux` 0.85-0.93 Gt/yr a step |
| BMB law | `basal_mass_bal_float = 'mismip'` | `totalFloatingBasalMassBal` 0.0085 Gt/yr |
| removal | `remove_icebergs`/`remove_small_islands` `.false.` | — |
| adaptive step | `config_adaptive_timestep = .false.` | — |

Two categories are not exercised here, and the reason is MALI's reference, not an omission.
Enabling removal or adaptive stepping on our side while MALI's reference ran without them defines a
different model with no reference to compare against: where one solver cannot express a
configuration, there is no comparison to make. So:

* Removal is composed but must not fire. Both ops are in the process tuple, which proves `compose`
  orders the whole li_calve_ice family with the owned solver, and the gate asserts they removed
  zero volume. That is at once the composition's acceptance and the comparison's validity guard: if
  either fires, the trajectory is no longer comparable to MALI's and the gate says so rather than
  absorbing it.
* The firing coverage for removal needs a doctored bundle, with one hard constraint, measured: the
  two removal ops cannot both fire in one bundle (islands runs first in li_calve_ice and its phase-3
  cleanup consumes a coexisting berg), so a gate demanding both would be unmeetable by
  construction.
* BMB's magnitude lives on the 2 km sibling, not here: `mismipplus_2000m_bmbmismip10y_gl` runs
  −311 Gt/yr, and `tests/benchmarks/test_vs_mali.py::test_mismip_bmb_flux_reproduces_global_stats`
  holds the law's field there, at MALI's own states, against MALI's `totalFloatingBasalMassBal`.
  This module exercises the law's plumbing inside the composed step on the owned solver; that row
  exercises its magnitude. Both are needed and neither substitutes.

A fixture fact decided an instrument. MALI calves about 0.9 Gt/yr every step here, at masked
cells it records bare at every record: advection delivers the ice and mask_calving removes it
before the output write. The event is invisible in the state sequence by construction (the
front-maintenance row's comment gives the numbers), so the calving row is a one-step A/B against
the same step with the process removed rather than a signal read off the trajectory.

The bounds are derived, not fitted: the derivation is `_EXPECT`'s, below. Its inputs are the 2 km
coupled gate's measurements: the same physics stack against MALI with an identical velocity solver,
MALI's own. That gate's file is not in this tree; its numbers are quoted in `_EXPECT`. The only two
things this gate changes are the solver (which seeds 1.54e-06 m/step, 8× smaller than that gate's
own year-1 discrepancy) and the resolution (which weakens every divergence source the 2 km gate
named). Amplification is taken from that gate's measured growth of its own seed.

What is not claimed. No flux-accumulator series is compared here: computing our `totalSfcMassBal`
or `totalCalvingFlux` would mean re-implementing the step's masking and capping inside the test,
and a gate whose comparand is computed by a copy of the code under test cannot fail on a shared
misunderstanding. The applied-source flux instrument lives where it has an external oracle:
`tests/benchmarks/test_vs_mali.py::test_applied_smb_flux_reproduces_global_stats`, 5.4e-13 against
MALI's own accumulator. Everything compared here is a pure function of the observed state, against
MALI's published series for the same quantity.
"""

import os
import time
import types
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from jaxmali.reference import pin_mali_config as _pin_mali_config
from jaxmali.reference import pin_mali_modes as _pin_mali_modes
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any, TypedDict

    import jax

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.solver.fo.head import FOSolver

    _MismipBmbProviderOptions = TypedDict(
        "_MismipBmbProviderOptions", {"rho_ice": float, "rho_ocean": float, "sea_level": float}
    )

pytestmark = [pytest.mark.petsc, pytest.mark.benchmark]
pytest.importorskip("petsc4py")

_BUNDLE = "mismipplus_8000m_bmbmismip10y_gl"
# The run subdir comes from `REGISTRY`, not from a literal here: `resolve` has no silent root
# fallback, and test_premises.py gates every entry against disk. A literal path would drift.

_EXPECT: "dict[str, Any]" = dict(
    n_steps=10,
    dt=1.0,
    # ---- derived before the run ----------------------------------------------
    # seed  = 1.253e-05 m (the 2 km gate's own measured year-1 discrepancy,
    #         carried over unscaled — advection + masking + melt with an
    #         identical velocity solver)
    #       + 1.54e-06 m (ours: eps_u 9.412e-07 from
    #         fo_backend_parity_assemblytruth_humboldt3km.npz x max|dH/step|
    #         1.6345 m read from this bundle's own output.nc)
    #       = 1.41e-05 m
    # ampl. = 1701x over 9 yr, the 2 km gate's measured growth of that seed
    #         (1.253e-05 -> 4.084e-03 -> 2.132e-02); a property of the coupled
    #         feedback, not of the solver, and smaller at 8 km than at 2 km.
    # =>      2.40e-02 m expected.  The gate is that x4, and the 4x is for
    #         exactly one named thing: the amplification is a 2 km measurement
    #         transferred to an 8 km grid.
    worst_cell_m=1.0e-1,
    # The measured value is a regression bound, 10x the banked measurement. Measured cold: year 1
    # 1.337e-08, mid 7.561e-08, final 7.140e-08 m, six orders inside the derived gate. The
    # derivation's form is right and its input is the wrong fixture's velocity parity: humboldt
    # 3 km's eps_u = 9.412e-07 is pessimistic by ~130x here, because on this fixture our u* agrees
    # with Albany's at 7.3e-9 rel (test_fo_solve's _CASES comment). With that, seed = 7.3e-9 x
    # 1.6345 m = 1.19e-08 m against a measured year-1 of 1.337e-08, 12% apart. And the
    # amplification is 5.3x over ten years, not 1701x, because the 2 km gate's dominant divergence
    # source is velocity feedback on a strongly-melting shelf and BMB here is 0.0085 Gt/yr against
    # its 311 Gt/yr. Warm-seeded, the final worst cell is 3.941e-08 m, with `totalIceVolume`
    # 2.575e-13 -> 4.526e-14: a warm start converges to a different point inside the same
    # ‖F‖/√n ≤ 1e-5 ball, and on this fixture that point is closer to MALI's.
    last_measured_worst_cell_m=3.941e-08,
    regression_bound_m=3.94e-07,  # 10x the banked measurement
    # The 2 km gate's own prediction band, inherited so a class change stays
    # separable from a factor.
    class_gate_m=2.0,
    # globalStats-class: the melt law is linear in the draft hence in H, so a
    # relative H error delta gives a relative series error of order delta.
    # 2.40e-02 m against H ~ 100 m is delta <= 2.4e-04, and a domain integral
    # can only cancel errors. Gate at 1e-2 for the same transferred-amplification
    # reason.
    series_rel=1.0e-2,
    # ---- coverage floors, each read from MALI's own globalStats -------------
    coverage_smb_gt_yr=1.0,  # measured 14.15
    coverage_calving_gt_yr=0.1,  # measured 0.934
    coverage_bmb_gt_yr=1.0e-4,  # measured 0.0085 -- live but weak, stated
    # H_min over MALI's own run is exactly 0.0000, so H >= 0 is a live
    # constraint on this fixture rather than a vacuous one. Ours must also
    # come near zero or the row proves nothing.
    h_min_touches=1.0e-3,
)


@pytest.fixture(scope="module")
def rig(suite_bundle: Callable[[str], str]) -> Iterator[dict]:
    """One warm FO context over the composed-stack bundle, shared by the rows.

    Module-scoped because the 10-yr trajectory is the expensive object and every row reads the same
    one: re-running it per row is a recomputation (that shape measured 31.8 s on the bare continuity
    trajectory's row).

    Args:
        suite_bundle: Finds a staged reference bundle by name.

    Yields:
        The case's mesh, configuration, backend and solver, its initial fields and forcing, and
        MALI's output.
    """
    from jaxmali.core.config import config_from_template
    from jaxmali.forcing.smb import smb_from_file
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.reference import REGISTRY
    from jaxmali.solver.fo.head import FOBackend, FOSolver

    root = suite_bundle(_BUNDLE)
    run = os.path.join(root, *REGISTRY[_BUNDLE].run_subdir.split("/"))
    for name in ("landice_grid.nc", "output.nc", "globalStats.nc", "albany_input.yaml"):
        if not os.path.exists(os.path.join(run, name)):
            pytest.skip(f"{_BUNDLE} not staged: no {name} at {run}")

    mesh = load_mpas_mesh(os.path.join(run, "landice_grid.nc"))
    cfg = _pin_mali_config(config_from_template(run))  # MALI's config, explicit
    with xr.open_dataset(os.path.join(run, "landice_grid.nc")) as ds:
        h0 = np.asarray(ds["thickness"].values.squeeze(), dtype=np.float64)
        bed = np.asarray(ds["bedTopography"].values.squeeze(), dtype=np.float64)
        fractions = np.asarray(ds["layerThicknessFractions"].values.squeeze(), dtype=np.float64)
        smb_raw = np.asarray(ds["sfcMassBal"].values.squeeze(), dtype=np.float64)
        calving_mask = np.asarray(ds["calvingMask"].values.squeeze(), dtype=np.float64)
    # The forcing reader is what the composed run consumes; the xarray read above
    # stays only as its cross-check. `smb_from_file` also carries the
    # single-record refusal, so a time-varying stream would raise here rather
    # than being silently truncated to record 0.
    smb_file = np.asarray(smb_from_file(os.path.join(run, "landice_grid.nc")))
    assert smb_file.shape == smb_raw.shape and np.array_equal(smb_file, smb_raw), (
        "forcing/smb.py's reader and a direct xarray read disagree on sfcMassBal — "
        "the ingestion path is not reading the field the fixture carries"
    )
    with xr.open_dataset(os.path.join(run, "output.nc")) as ds:
        mali_h = np.asarray(ds["thickness"].values, dtype=np.float64)
    with xr.open_dataset(os.path.join(run, "globalStats.nc")) as gs:
        mali_series = {
            k: np.asarray(gs[k].values, dtype=np.float64)
            for k in (
                "totalIceVolume",
                "totalIceArea",
                "groundedIceVolume",
                "floatingIceVolume",
                "totalSfcMassBal",
                "totalCalvingFlux",
                "totalFloatingBasalMassBal",
            )
            if k in gs
        }

    be = FOBackend(run)
    be.static = _pin_mali_modes(be.static)  # MALI's config, explicit
    slv = FOSolver(be)
    yield dict(
        run=run,
        mesh=mesh,
        cfg=cfg,
        be=be,
        slv=slv,
        h0=h0,
        bed=bed,
        fractions=fractions,
        smb_raw=smb_file,
        calving_mask=calving_mask,
        mali_h=mali_h,
        mali=mali_series,
    )
    be.close()


def _state_series(
    mesh: "Mesh", cfg: "Config", bed: np.ndarray, h_series: np.ndarray
) -> dict[str, np.ndarray]:
    """The globalStats-class quantities that are pure functions of the state.

    No part of the composed step is re-implemented to compute them (the module docstring says why).

    Args:
        mesh: The case's mesh.
        cfg: Its configuration.
        bed: The bed topography.
        h_series: The thickness at each step.

    Returns:
        Each series by MALI's name: the volume, the area, and the grounded and floating volume.
    """
    from jaxmali.parameterizations.extent import floating_cells

    area = np.asarray(mesh.area_cell)
    keys = ("totalIceVolume", "totalIceArea", "groundedIceVolume", "floatingIceVolume")
    out: dict[str, list[Any]] = {k: [] for k in keys}
    for h in h_series:
        fl = np.asarray(
            floating_cells(
                jnp.asarray(h),
                jnp.asarray(bed),
                rho_ice=cfg.rho_ice,
                rho_ocean=cfg.rho_ocean,
                sea_level=cfg.sea_level,
            )
        )
        iced = h > 0.0
        out["totalIceVolume"].append(float((h * area).sum()))
        out["totalIceArea"].append(float(area[iced].sum()))
        out["groundedIceVolume"].append(float((h * area)[iced & ~fl].sum()))
        out["floatingIceVolume"].append(float((h * area)[iced & fl].sum()))
    return {k: np.asarray(v) for k, v in out.items()}


def _one_step_ab(rig: dict, h_start: np.ndarray, seed: tuple) -> tuple[float, int]:
    """One step from ``h_start``, with the calving mask and without it.

    The A/B is the negative control for a process whose effect the state sequence cannot show (see
    the caller): ice arrives at the masked cells and is removed inside the same step, so only a run
    with the process disabled reveals what it removed. Returns (calved_volume_m3,
    calved_cell_count).

    Costs one extra velocity solve, not a second trajectory — the two arms share the same starting
    state and the same velocity, since the solver runs first in the step and the mask acts after
    continuity.

    Args:
        rig: The case, its solver and MALI's output.
        h_start: The thickness the step starts from.
        seed: The solver's warm start, the trajectory's own.

    Returns:
        The calved volume, in m3, and the number of cells it was calved from.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.forcing.smb import smb_ice_equivalent
    from jaxmali.model import compose, forward
    from jaxmali.parameterizations.front import calving_mask_process
    from jaxmali.parameterizations.melt import mismip_bmb_provider
    from jaxmali.solver.base import velocity_process

    mesh, cfg, slv, bed = rig["mesh"], rig["cfg"], rig["slv"], rig["bed"]
    params = {"layer_thickness_fractions": rig["fractions"]}
    rho = dict(rho_ice=cfg.rho_ice, rho_ocean=cfg.rho_ocean, sea_level=cfg.sea_level)
    cont = continuity_process(bed_topography=bed, bmb_fn=mismip_bmb_provider(mesh, bed, **rho))
    vel = velocity_process(lambda m, s, c: slv.solve(m, s, params))
    controls = Controls(smb=jnp.asarray(smb_ice_equivalent(rig["smb_raw"], rho_ice=cfg.rho_ice)))
    # Both arms take the same seed, the trajectory's own final one, so the two arms
    # differ only by the process tuple, and their difference is the calved volume
    # rather than the calved volume plus two Newton paths.
    st = ModelState(H=jnp.asarray(h_start), u_edge=jnp.zeros(mesh.n_edges), solver_seed=seed)
    out = {}
    for label, params_tuple in (
        ("with", (calving_mask_process(rig["calving_mask"], bed),)),
        ("without", ()),
    ):
        procs = compose(solver=vel, conservation=(cont,), parameterizations=params_tuple)
        # t0 != 0 so `applies_at_init` does not fire: the A/B must isolate the
        # process's in-step effect, not its cold-start projection.
        traj = forward(
            mesh,
            cfg,
            st,
            controls,
            procs,
            dt=_EXPECT["dt"],
            n_steps=1,
            t0=1.0,
            observe=lambda m, s: s.H,
        )
        out[label] = np.asarray(traj.observed[0], dtype=np.float64)
    area = np.asarray(mesh.area_cell)
    d = out["without"] - out["with"]
    return float((d * area).sum()), int((d > 0.0).sum())


def _counted_stack(
    rig: dict, mesh: "Mesh", cfg: "Config", slv: "FOSolver", bed: np.ndarray
) -> types.SimpleNamespace:
    """The whole stack's processes, its forcing, and a counter on the FO grid's construction.

    Args:
        rig: The case, its solver and MALI's output.
        mesh: The case's mesh.
        cfg: Its configuration.
        slv: The owned FO solver.
        bed: The bed topography.

    Returns:
        ``smb``, the surface mass balance in m of ice a year; ``processes``, the composed stack;
        ``counting``, which stands in for `FOBackend.construct` and counts the solves and the grid's
        regenerations into ``counts``; and ``orig``, the method it wraps.
    """
    from jaxmali.conservation.mass import continuity_process
    from jaxmali.forcing.smb import smb_ice_equivalent
    from jaxmali.model import compose
    from jaxmali.parameterizations.front import (
        calving_mask_process,
        remove_icebergs_process,
        remove_small_islands_process,
    )
    from jaxmali.parameterizations.melt import mismip_bmb_provider
    from jaxmali.solver.base import velocity_process

    params = {"layer_thickness_fractions": rig["fractions"]}
    rho: _MismipBmbProviderOptions = dict(
        rho_ice=cfg.rho_ice, rho_ocean=cfg.rho_ocean, sea_level=cfg.sea_level
    )

    # Forcing ingestion, through the forcing layer rather than an inline
    # conversion: `smb_from_file` read the field (in the rig, with its
    # single-record refusal intact) and `smb_ice_equivalent` applies MALI's own
    # kg m^-2 s^-1 -> m ice/yr conversion. Routing it through `forcing/smb.py`
    # is what makes "forcing ingestion" a category this row exercises rather
    # than a units expression copied into a test.
    smb = jnp.asarray(smb_ice_equivalent(rig["smb_raw"], rho_ice=cfg.rho_ice))

    # Count the FEM-grid regenerations and solver calls: a regeneration per solve would mean the
    # structure is thrashing.
    from jaxmali.solver.fo.head import FOBackend

    counts = {"solves": 0, "regens": 0}
    orig = FOBackend.construct
    last: dict[str, Any] = {"key": None}

    def counting(self: "FOBackend", theta: dict) -> tuple:
        out = orig(self, theta)
        counts["solves"] += 1
        if self.ctx_key != last["key"]:
            counts["regens"] += 1
            last["key"] = self.ctx_key
        return out

    processes = compose(
        solver=velocity_process(lambda m, s, c: slv.solve(m, s, params)),
        conservation=(
            continuity_process(
                bed_topography=bed,
                bmb_fn=mismip_bmb_provider(mesh, bed, **rho),
            ),
        ),
        parameterizations=(
            # Deliberately handed to compose out of MALI's order, so that the order the
            # front-maintenance row asserts is the composer's and not this tuple's.
            remove_icebergs_process(bed),
            calving_mask_process(rig["calving_mask"], bed),
            remove_small_islands_process(bed),
        ),
    )
    return types.SimpleNamespace(
        smb=smb, counts=counts, orig=orig, counting=counting, processes=processes
    )


@pytest.fixture(scope="module")
def composed(rig: dict) -> dict:
    """The one trajectory every row reads: the whole stack, 10 yr, on FO.

    The order comes from `compose`, never from the order `_counted_stack` passes the processes in:
    the li_calve_ice family is sequenced by ``li_calve_ice_position`` (mask -> islands -> icebergs),
    which is the load-bearing order.

    Args:
        rig: The case, its solver and MALI's output.

    Returns:
        The thickness at each step (``h``), our globalStats-class series (``ours``), the
        construction counts, the wall time, the composed processes and the solver's final seed.
    """
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.model import forward
    from jaxmali.solver.fo.head import FOBackend

    mesh, cfg, slv = rig["mesh"], rig["cfg"], rig["slv"]
    h0, bed = rig["h0"], rig["bed"]
    stack = _counted_stack(rig, mesh, cfg, slv, bed)

    cast("Any", FOBackend).construct = stack.counting
    try:
        t0 = time.perf_counter()
        # Warm-seeded: the seed is shape-stable across an extent change, and it is carried. Each
        # step re-enters from the previous step's converged u*, so the Newton sequence goes
        # [8, 3, 3, ...] instead of [8, 8, 8, ...], measured on this row at 80 -> 35 Newton over ten
        # steps.
        #
        # Step 0 is unchanged by construction: `initial_seed()` is zeros and projects to the same
        # starting iterate the unseeded path builds, measured bitwise at the solver (|d| = 0.0,
        # `test_fo_transient.py::test_the_seed_is_shape_stable_and_survives_a_flip`). Only steps 1+
        # move, and they move by converging to a different point inside the same ‖F‖/√n ≤ 1e-5 ball,
        # which is why this row's assertions are on u* at tolerance and why the artifact delta is
        # recorded with its attribution rather than gated bitwise.
        traj = forward(
            mesh,
            cfg,
            ModelState(
                H=jnp.asarray(h0),
                u_edge=jnp.zeros(mesh.n_edges),
                solver_seed=slv.initial_seed(),
            ),
            Controls(smb=stack.smb),
            stack.processes,
            dt=_EXPECT["dt"],
            n_steps=_EXPECT["n_steps"],
            observe=lambda m, s: s.H,
        )
        wall = time.perf_counter() - t0
    finally:
        cast("Any", FOBackend).construct = stack.orig

    h_series = np.asarray(traj.observed, dtype=np.float64)
    ours = _state_series(mesh, cfg, bed, h_series)
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"fo_composition_p24c_{_BUNDLE}.npz"),
        h0=rig["h0"],
        h_series=h_series,
        mali_h=rig["mali_h"],
        calving_mask=rig["calving_mask"],
        smb_raw=rig["smb_raw"],
        bed=rig["bed"],
        solves=stack.counts["solves"],
        regens=stack.counts["regens"],
        wall=wall,
        n_steps=_EXPECT["n_steps"],
        dt=_EXPECT["dt"],
        n_processes=len(stack.processes),
        **cast("dict[str, Any]", {f"ours_{k}": v for k, v in ours.items()}),
        **cast("dict[str, Any]", {f"mali_{k}": v for k, v in rig["mali"].items()}),
    )
    return dict(
        h=h_series,
        ours=ours,
        counts=stack.counts,
        wall=wall,
        processes=stack.processes,
        seed=traj.state.solver_seed,
    )


def test_the_composed_stack_completes_and_stays_positive(rig: dict, composed: dict) -> None:
    """The 10-yr run finishes, H is finite, and H >= 0 at every step.

    "Completes without error" is the easiest gate in the world to write so it cannot fail, so it
    does not stand alone. The coverage: H >= 0 is a live constraint on this fixture, not a formality
    — MALI's own output reaches H_min = 0.0000 here, and the row asserts our trajectory also comes
    within 1e-3 m of zero. A run that stayed at 100 m everywhere would satisfy H >= 0 while proving
    nothing, and this assert is what stops that.

    Args:
        rig: The case, its solver and MALI's output.
        composed: The composed stack's trajectory.
    """
    h = composed["h"]
    mali_h = rig["mali_h"]
    exp = _EXPECT
    print(
        f"\ncomposed stack [{_BUNDLE}]: {exp['n_steps']} x {exp['dt']} yr in "
        f"{composed['wall']:.1f}s; H [{h.min():.6f}, {h.max():.2f}]; "
        f"{composed['counts']['regens']} regens over {composed['counts']['solves']} constructs"
    )
    assert h.shape == (exp["n_steps"], rig["mesh"].n_cells), h.shape
    assert np.isfinite(h).all(), "non-finite thickness in the composed trajectory"
    assert h.min() >= 0.0, f"negative thickness {h.min():.6e} — mass went negative"
    assert h.max() < 10.0 * float(rig["h0"].max()), (
        f"H grew to {h.max():.3f} from {rig['h0'].max():.3f} — the trajectory is unstable"
    )
    # Coverage: the constraint is live on both sides.
    assert float(mali_h.min()) <= exp["h_min_touches"], (
        f"MALI's own H_min on this bundle is {mali_h.min():.6f} m — H >= 0 is not a live "
        "constraint here, so this row is vacuous and the fixture is wrong for it"
    )
    assert float(h.min()) <= exp["h_min_touches"], (
        f"our H_min is {h.min():.6f} m, so the trajectory never approaches zero and the "
        "H >= 0 assert above cannot fail — pick a fixture whose margin thins"
    )
    # The FEM grid must follow the extent change without thrashing.
    assert 0 <= composed["counts"]["regens"] < composed["counts"]["solves"], (
        f"{composed['counts']['regens']} regens over {composed['counts']['solves']} "
        "constructs: one-per-construct means the structure is thrashing"
    )


def test_the_composed_trajectory_stays_in_class_of_mali(
    rig: dict, composed: dict, measurement_memo: "Callable[..., Any]"
) -> None:
    """The worst cell's thickness difference from MALI is inside a bound derived before the run.

    Not bitwise and not expected to be: different velocity discretization. The bound and every input
    to it are in `_EXPECT`; the class gate is the 2 km coupled gate's own prediction band, so a
    change of class stays separable from a change of factor.

    Args:
        rig: The case, its solver and MALI's output.
        composed: The composed stack's trajectory.
        measurement_memo: Makes the row's evidence store.
    """
    # Look before computing. Keyed on (source closure, bundle signature, environment
    # manifest) — if none of those moved, the banked value stands and this row cites it instead of
    # re-deriving it.
    memo = measurement_memo("p24c_worst_cell", bundles=(_BUNDLE,))
    if memo.hit:
        pytest.skip(memo.citation() + f" -> worst cell {memo.payload['worst_cell_m']:.3e} m")
    exp = _EXPECT
    h, mali_h = composed["h"], rig["mali_h"]
    n = min(exp["n_steps"], mali_h.shape[0] - 1)
    errors = np.array([np.abs(h[k - 1] - mali_h[k]).max() for k in range(1, n + 1)])
    art = artifacts_dir()
    np.savez(
        os.path.join(art, f"fo_composition_p24c_errors_{_BUNDLE}.npz"),
        errors=errors,
        per_cell_final=np.abs(h[n - 1] - mali_h[n]),
        derived_expectation_m=2.40e-02,
        gate_m=exp["worst_cell_m"],
        class_gate_m=exp["class_gate_m"],
    )
    print(
        f"composed stack vs MALI, {n} yr: worst cell year 1 {errors[0]:.3e}, mid "
        f"{errors[len(errors) // 2]:.3e}, final {errors[-1]:.3e} m "
        f"(derived expectation 2.40e-02, gate {exp['worst_cell_m']:.0e})"
    )
    assert errors[-1] <= exp["class_gate_m"], (
        f"worst cell {errors[-1]:.3e} m exceeds the CLASS gate {exp['class_gate_m']} m — "
        "this is a different class of disagreement, not a factor; attribute before "
        "touching any number here"
    )
    assert errors[-1] <= exp["worst_cell_m"], (
        f"worst cell {errors[-1]:.3e} m exceeds the DERIVED gate {exp['worst_cell_m']:.0e} m "
        "(expectation 2.40e-02 m). The derivation's inputs are the 2 km gate's "
        "measured seed and amplification and our own banked velocity parity — if this "
        "fails, one of those is wrong, and widening the gate is not the fix"
    )
    # The regression bound, 10x the first measurement — the pre-registered gate
    # above is what the derivation earned; this is what the measurement earns, and
    # it is four orders tighter, so it is the one that will actually catch a drift.
    memo.bank(
        worst_cell_m=float(errors[-1]),
        year1_m=float(errors[0]),
        derived_gate_m=exp["worst_cell_m"],
    )
    assert errors[-1] <= exp["regression_bound_m"], (
        f"worst cell {errors[-1]:.3e} m exceeds 10x the banked "
        f"{exp['last_measured_worst_cell_m']:.3e} m. The derived gate above still passes, "
        "so this is a REGRESSION against our own measurement, not a class change — find "
        "what moved before touching either number"
    )


def test_globalstats_class_quantities_are_in_range(rig: dict, composed: dict) -> None:
    """The globalStats-class series, ours against MALI's published ones.

    Only quantities that are pure functions of the observed state are compared — volume, area,
    grounded and floating volume — so nothing in the composed step is re-implemented here to produce
    the comparand (the flux-accumulator instrument lives in test_vs_mali.py where it has an external
    oracle).

    Coverage, asserted from MALI's own accumulators rather than assumed: SMB, calving and BMB all
    fire on this bundle, at 14.15 / 0.934 / 0.0085 Gt/yr. The BMB floor is deliberately three orders
    below the others, because that is what this fixture actually carries — stated rather than hidden
    behind a generous floor (the magnitude row is the 2 km sibling's).

    Args:
        rig: The case, its solver and MALI's output.
        composed: The composed stack's trajectory.
    """
    exp = _EXPECT
    mali = rig["mali"]
    for key, floor in (
        ("totalSfcMassBal", exp["coverage_smb_gt_yr"]),
        ("totalCalvingFlux", exp["coverage_calving_gt_yr"]),
        ("totalFloatingBasalMassBal", exp["coverage_bmb_gt_yr"]),
    ):
        assert key in mali, f"{key} absent from globalStats — coverage cannot be established"
        got = float(np.abs(mali[key]).max()) / 1e12
        assert got > floor, (
            f"{key} peaks at {got:.4e} Gt/yr, under the {floor:.0e} floor — the category it "
            "stands for never fires on this fixture, so composing it proves nothing"
        )

    n = min(exp["n_steps"], rig["mali_h"].shape[0] - 1)
    worst = {}
    for key, ours in composed["ours"].items():
        if key not in mali:
            continue
        theirs = mali[key][1 : n + 1]
        scale = max(float(np.abs(theirs).max()), 1e-300)
        worst[key] = float(np.abs(ours[:n] - theirs).max() / scale)
    print(
        "composed stack globalStats-class worst rel: "
        + ", ".join(f"{k} {v:.3e}" for k, v in worst.items())
    )
    assert worst, "no globalStats-class series compared — the row is vacuous"
    bad = {k: v for k, v in worst.items() if v > exp["series_rel"]}
    assert not bad, (
        f"globalStats-class series outside the derived {exp['series_rel']:.0e} band: {bad}. "
        "The bound follows from the worst-cell bound and a domain integral can only "
        "cancel errors — so a failure here means the H bound is wrong, not this one"
    )


def _assert_the_calving_premises(rig: dict, composed: dict, mask: np.ndarray) -> None:
    """Both models ice the same cells at the end, and the masked cells are the initial bare ones.

    That both models ice exactly the same cells is what makes the calving comparison one of physics
    and not of extents: if the extents ever diverge, the calving-flux comparison is between two
    different ice sheets and its agreement means nothing.

    Args:
        rig: The case, its solver and MALI's output.
        composed: The composed stack's trajectory.
        mask: The calving mask's cells.
    """
    ours_iced = set(np.flatnonzero(composed["h"][-1] > 0.0).tolist())
    mali_iced = set(np.flatnonzero(rig["mali_h"][10] > 0.0).tolist())
    symdiff = ours_iced ^ mali_iced
    assert not symdiff, (
        f"the final iced sets differ in {len(symdiff)} cells (ours {len(ours_iced)}, MALI "
        f"{len(mali_iced)}) — the calving-flux comparison below is then between two "
        "different extents and its agreement is not evidence. Measured: 1085 "
        "vs 1085, symmetric difference 0"
    )
    assert set(np.flatnonzero(mask).tolist()) == set(np.flatnonzero(rig["h0"] <= 0.0).tolist()), (
        "the masked set is no longer exactly the initial bare set on this fixture — the "
        "A/B control below assumes ice must ARRIVE at the masked cells to be calved, "
        "which is what makes the within-step mechanism the only one available here"
    )


def _removed_volumes(
    rig: dict, composed: dict, cfg: "Config", bed: np.ndarray, area: np.ndarray
) -> dict[str, float]:
    """The largest volume each removal op takes from any state of the trajectory.

    Whether anything qualified as an iceberg or a small island at any step.

    Args:
        rig: The case, its solver and MALI's output.
        composed: The composed stack's trajectory.
        cfg: The case's configuration.
        bed: The bed topography.
        area: Each cell's area.

    Returns:
        Each op's volume, in m3, by its name.
    """
    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations.front import (
        remove_icebergs_process,
        remove_small_islands_process,
    )

    berg = remove_icebergs_process(bed)
    islet = remove_small_islands_process(bed)
    removed = {"icebergs": 0.0, "islands": 0.0}
    for h in composed["h"]:
        s = ModelState(H=jnp.asarray(h), u_edge=jnp.zeros(rig["mesh"].n_edges))
        for name, proc in (("icebergs", berg), ("islands", islet)):
            out = proc(rig["mesh"], cfg, s, None, _EXPECT["dt"], cast("jax.Array", 0.0))
            removed[name] = max(
                removed[name], float((np.asarray(h - np.asarray(out.H)) * area).sum())
            )
    return removed


def _dynamic_cell_counts(
    rig: dict, cfg: "Config", bed: np.ndarray, h_all: np.ndarray
) -> np.ndarray:
    """The number of dynamic cells at each state, by the model-side masks.

    Args:
        rig: The case, its solver and MALI's output.
        cfg: The case's configuration.
        bed: The bed topography.
        h_all: The initial thickness and the trajectory's.

    Returns:
        The count at each state.
    """
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks

    dyn_counts = []
    for h in h_all:
        cm, _, _ = mali_masks(
            rig["be"].static.adj,
            h,
            bed,
            rho_ice=cfg.rho_ice,
            rho_ocean=cfg.rho_ocean,
            sea_level=cfg.sea_level,
            dynamic_thickness=cfg.dynamic_thickness,
        )
        dyn_counts.append(int((((np.asarray(cm).astype(np.int64)) & MASK_DYNAMIC_ICE) != 0).sum()))
    dyn = np.asarray(dyn_counts)
    return dyn


def test_front_maintenance_fires_and_removal_does_not(rig: dict, composed: dict) -> None:
    """The front-maintenance family, with its fired counts asserted.

    The calving mask must fire — otherwise composing it proves nothing — and removal must not,
    because MALI's reference ran with both ops off and a firing removal would make every comparison
    above invalid. That second assert is the compose-acceptance proof and the validity guard in one:
    the ops are in the tuple, `compose` ordered them, and the trajectory is still comparable.

    Counts come from the observed trajectory and from `mali_masks` — a model-side closure the solver
    has no part in choosing — never from anything the solver reports (the external element). The
    calving attribution's own oracle is MALI's `totalCalvingFlux`; see the comment at the count.

    Args:
        rig: The case, its solver and MALI's output.
        composed: The composed stack's trajectory.
    """
    cfg, bed = rig["cfg"], rig["bed"]
    mask = np.asarray(rig["calving_mask"]) >= 1
    area = np.asarray(rig["mesh"].area_cell)
    h_all = np.concatenate([rig["h0"][None, :], composed["h"]], 0)

    # A signal read off the state sequence cannot fire here, and the fixture is why. No masked cell
    # enters a step iced and leaves it at exactly zero: the 20 masked cells are the 20 bare cells of
    # the initial state (asserted below), all over bed at -640 to -720 m, and MALI's own `output.nc`
    # records H = 0.0000 at every one of them at every one of its 11 records, while
    # `totalCalvingFlux` runs 0 at record 0 then 8.54e11 -> 9.34e11 kg/yr for records 1-10. So ~0.9
    # Gt/yr is being calved every step: advection delivers ice into the masked cells and
    # ``mask_calving`` removes it before the output write. The event is invisible in the state
    # sequence by construction.
    #
    # The instrument that can fire is a single-step A/B near the end of the trajectory: advance an
    # observed state one step with the calving process and without it. If the mask is doing
    # anything, the two differ, and the difference is exactly the ice the mask removed. One extra
    # velocity solve, no second trajectory, and it is a negative control: what distinguishes pass
    # from fail is a deliberately broken configuration rather than a number the code produced.
    _assert_the_calving_premises(rig, composed, mask)
    calving_flux = np.asarray(rig["mali"]["totalCalvingFlux"])
    # Interval-matched. MALI's last record is the year 9 -> 10 step, so the A/B starts one state
    # before the final one and reproduces that step exactly, with no extrapolation. From the final
    # state (the year 10 -> 11 step) the series' ~1 %/step growth is the discrepancy: that
    # comparison reads 8.779e-03, and against MALI's year-10->11 value extrapolated at its own
    # last-three growth ratios (1.00953 / 1.01031 / 1.01111) it reads 7.4e-04 / 1.5e-03 / 2.3e-03,
    # inside the extrapolation's own spread.
    calved_ab, calved_cells = _one_step_ab(rig, composed["h"][-2], composed["seed"])

    removed = _removed_volumes(rig, composed, cfg, bed, area)

    dyn = _dynamic_cell_counts(rig, cfg, bed, h_all)
    art = artifacts_dir()
    np.savez(
        os.path.join(art, f"fo_composition_p24c_events_{_BUNDLE}.npz"),
        calved_cells_one_step_ab=calved_cells,
        calved_volume_one_step_ab=calved_ab,
        mali_total_calving_flux=calving_flux,
        calved_kg_per_yr_ours=calved_ab * cfg.rho_ice,
        removed_icebergs=removed["icebergs"],
        removed_islands=removed["islands"],
        dynamic_cells=dyn,
        n_masked=int(mask.sum()),
    )
    print(
        f"composed stack front maintenance: {int(mask.sum())} masked cells (== the initial bare "
        f"set); ONE-STEP A/B calved {calved_ab:.4e} m3 over {calved_cells} cells; MALI's "
        f"own totalCalvingFlux {calving_flux.min():.3e}..{calving_flux.max():.3e} kg/yr; "
        f"removal icebergs {removed['icebergs']:.3e} islands {removed['islands']:.3e} m3; "
        f"dynamic cells {dyn.min()}..{dyn.max()}"
    )
    # compose ordered the family, not the caller's tuple
    assert len(composed["processes"]) == 5, (
        f"compose returned {len(composed['processes'])} processes, expected 5 "
        "(solver + continuity + mask + islands + icebergs)"
    )
    positions = [getattr(p, "li_calve_ice_position", None) for p in composed["processes"]]
    family = [p for p in positions if p is not None]
    assert family == sorted(family), (
        f"li_calve_ice positions came out {family} — compose did not re-order the family, "
        "so the mask -> islands -> icebergs order is the caller's tuple order by accident"
    )
    # Coverage from the reference first (the external element): MALI calves on this bundle at every
    # step but the first, and with config_calving='none' and both removal ops off,
    # `totalCalvingFlux` is pure mask_calving. So ice is delivered into the masked cells every step,
    # and a run in which nothing is removed is a defect rather than a quiet fixture.
    assert abs(float(calving_flux[0])) == 0.0, (
        f"MALI's totalCalvingFlux starts at {calving_flux[0]:.3e}, not 0 — record 0 is "
        "supposed to be the pre-step write, so the series indexing below is wrong"
    )
    assert float(np.abs(calving_flux[1:]).min()) > 0.0, (
        "MALI's totalCalvingFlux is zero at some step, so the mask does NOT fire every "
        "step on this fixture and the A/B below has nothing to detect"
    )
    # The calving mask fires, by A/B against the same step with the process
    # removed, which is the only instrument that can see a within-step projection
    # (see the comment above: MALI's own H at the masked cells is 0.0000 at every
    # record while it calves ~0.9 Gt/yr, so the state sequence cannot show it).
    assert calved_cells > 0 and calved_ab > 0.0, (
        f"disabling the calving mask changed NOTHING in one step ({calved_cells} cells, "
        f"{calved_ab:.4e} m3) while MALI calves {calving_flux[-1]:.3e} kg/yr on the same "
        "fixture — either our advection delivers no ice to the masked cells or the mask "
        "process is inert; composing it proves nothing until this fires"
    )
    # And the A/B is a flux measurement, not just a coverage count — so it gets compared to MALI's
    # own accumulator. The A/B makes the row able to fail at all, and its volume matches
    # `totalCalvingFlux` to 0.88 %: worth asserting because it is an external oracle obtained
    # without re-implementing the step: the volume comes from disabling the process, not from a copy
    # of its arithmetic (which is the objection the module docstring raises against a
    # flux-accumulator row).
    #
    # The band. With the interval matched there is no offset left to cover, so the band is what a
    # difference-of-states comparison actually costs: the calved volume is ~1.03e9 m3 against a
    # ~5.3e12 m3 ice volume, a ratio of 1.9e-4, so a flux carries far larger relative error than the
    # states it differences, which is why this number sits beside a 7.140e-08 m thickness agreement
    # without contradiction. 1e-2 is the stated band; the measured value is the regression bound
    # beside it.
    ours_kg = calved_ab * cfg.rho_ice
    flux_rel = abs(ours_kg - float(calving_flux[-1])) / abs(float(calving_flux[-1]))
    print(
        f"composed stack calving flux: ours {ours_kg:.5e} kg/yr (A/B) vs MALI "
        f"{float(calving_flux[-1]):.5e} -> rel {flux_rel:.3e}"
    )
    # The regression bound, and the measurement needed a check before it was
    # banked because it is four orders better than the domain-wide state
    # agreement. It is not degenerate: the 13 donor cells feeding the masked set
    # agree with MALI to 3.6e-12 m, 3.5e-14 relative — they sit in the uniform
    # far field at H = 102.4328, while the domain-wide 3.3e-08 m lives at the
    # grounding line — so a flux agreeing to 8.7e-13 is exactly what those inputs
    # predict. Bound at 1e-8, the class of the domain-wide state agreement: loose
    # enough not to fire on reduction-order noise, tight enough that any physics
    # change at the front fires it.
    assert flux_rel <= 2.5e-11, (
        f"calving flux rel {flux_rel:.3e} exceeds the 2.5e-11 regression bound — 10x the "
        "measured 2.492e-12, the repo's standard pattern. The stated PHYSICAL "
        "band is 1e-2 below; this bound is what the MEASUREMENT earned and it is nine "
        "orders tighter, so it is the one that will catch a drift. For scale, the ORIGINAL "
        "record before the interval was matched was 8.779e-03"
    )
    assert flux_rel <= 1.0e-2, (
        f"our calved volume x rho_ice is {ours_kg:.5e} kg/yr against MALI's "
        f"totalCalvingFlux {float(calving_flux[-1]):.5e} — rel {flux_rel:.3e} exceeds "
        "1e-2. The A/B is interval-matched (both are the year 9 -> 10 step), so there "
        "is no offset left to absorb it: the two models are removing different amounts "
        "of ice at the front. MALI books this RAW, from `calvingThickness` "
        "(mpas_li_global_stats.F:411 — note BMB two lines above uses `...Applied` and "
        "calving has no Applied variant), so it is not a cap difference either"
    )
    # Removal must not fire: MALI's reference ran with both ops off
    assert removed["icebergs"] == 0.0 and removed["islands"] == 0.0, (
        f"removal fired (icebergs {removed['icebergs']:.3e}, islands "
        f"{removed['islands']:.3e} m3) while MALI's reference ran with "
        "config_remove_icebergs/.._small_islands = .false. — every comparison in this "
        "module is then against a different model. A firing-removal gate needs the "
        "doctored bundle priced in the record"
    )


def test_the_dynamic_set_reaches_the_model_only_through_the_zeroed_velocity(rig: dict) -> None:
    """The dynamic set reaches the model only through the zeroed velocity.

    The audit of the dynamic-ice mask's consumers concluded that FO's dynamic set reaches the rest
    of the model only through the zeroed velocity. That conclusion is what makes this whole module's
    comparison meaningful, so it is an assertion here rather than a sentence in a docstring.

    The claim, in the form checkable from outside the solver: an edge with non-zero velocity must
    touch the dynamic set. That is exactly the "no flux off the dynamic set" property MALI's step-3
    mask enforces and which our advection gets for free (`continuity_step` consumes `u_edge` alone,
    so zero velocity is zero flux). It is asserted against the model-side closure `mali_masks`, not
    against anything the solver reports: the row's external element. The exact equality
    `zero == ~dyn_edge` is deliberately not asserted: `FOBackend.edge_semantics` intersects the
    dynamic set with `~uphill`, which is a solver-internal rule, so the containment is the claim and
    equality would be a stricter one the audit never made.

    Non-vacuity, first and asserted: the off-dynamic edge set must not be empty, or the containment
    holds trivially on this fixture and the row cannot fail.

    The structural half (that no module in `conservation/`, `parameterizations/`, `forcing/` or
    `model.py` reads `MASK_DYNAMIC_ICE`) is
    `tests/unit/test_declared_variants.py::test_the_dynamic_ice_mask_has_no_physics_consumer`, where
    it costs no solves.

    Args:
        rig: The case, its solver and MALI's output.
    """
    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, mali_masks

    be, slv, mesh, cfg = rig["be"], rig["slv"], rig["mesh"], rig["cfg"]
    h0, bed = rig["h0"], rig["bed"]
    u = np.asarray(
        slv.solve(
            mesh,
            ModelState(H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges)),
            {"layer_thickness_fractions": rig["fractions"]},
        )
    )
    cm, _, _ = mali_masks(
        be.static.adj,
        h0,
        bed,
        rho_ice=cfg.rho_ice,
        rho_ocean=cfg.rho_ocean,
        sea_level=cfg.sea_level,
        dynamic_thickness=cfg.dynamic_thickness,
    )
    dyn_cell = (np.asarray(cm).astype(np.int64) & MASK_DYNAMIC_ICE) != 0
    coe = np.asarray(mesh.cells_on_edge)
    edge_touches_dyn = dyn_cell[coe[:, 0]] | dyn_cell[coe[:, 1]]
    nonzero = u != 0.0
    leaks = np.flatnonzero(nonzero & ~edge_touches_dyn)

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"fo_composition_p24c_channel_{_BUNDLE}.npz"),
        u=u,
        dyn_cell=dyn_cell,
        edge_touches_dyn=edge_touches_dyn,
        n_zero=int((~nonzero).sum()),
        n_off_dynamic_edges=int((~edge_touches_dyn).sum()),
        n_leaks=int(leaks.size),
    )
    print(
        f"composed stack velocity channel: {int(dyn_cell.sum())}/{dyn_cell.size} dynamic cells; "
        f"{int((~edge_touches_dyn).sum())}/{u.size} edges touch NO dynamic cell; "
        f"{int((~nonzero).sum())} edges carry exactly zero; leaks {int(leaks.size)}; "
        f"|u|max {np.abs(u).max():.3f} m/yr"
    )
    assert np.abs(u).max() > 1.0, "vacuous solve — no flow"
    # Non-vacuity first (the cheap discriminator, no extra solve): there must be
    # edges outside the dynamic set, or the containment below is trivially true.
    assert int((~edge_touches_dyn).sum()) > 0, (
        f"every one of {u.size} edges touches a dynamic cell on this fixture, so "
        "'no flux off the dynamic set' cannot fail here — the row needs a fixture "
        "with a real non-dynamic region"
    )
    assert leaks.size == 0, (
        f"{leaks.size} edges carry non-zero velocity while touching NO dynamic cell "
        f"(e.g. {leaks[:5].tolist()}, |u| up to {np.abs(u[leaks]).max():.3e} m/yr) — the "
        "solver's active set reaches the model through some channel other than the "
        "zeroed velocity, which invalidates the audit this module rests on"
    )
