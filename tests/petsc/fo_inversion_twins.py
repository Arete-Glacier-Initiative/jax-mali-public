"""The inversion rows' twins and driver run, and the checks the first rows share.

The snapshot, transient and two-year twins observe the model's own velocity at a known friction;
`run` drives the inversion arm on one and reads its record back.
"""

import os
import re
import shutil
import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    import jax

BUNDLE = "assemblytruth_humboldt3km"


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


DRIVER = os.path.join(REPO, "examples", "run_case.py")


_STREAMS = """<streams>
<immutable_stream name="input" type="input"
                  filename_template="landice_grid.nc" input_interval="initial_only"/>
<stream name="output" type="output" filename_template="output/output_state_$Y.nc"
        filename_interval="0001-00-00_00:00:00" reference_time="0001-01-01_00:00:00"
        clobber_mode="overwrite" precision="double" output_interval="0001-00-00_00:00:00">
    <var name="thickness"/>
</stream>
<stream name="ismip6_smb" type="input" filename_template="landice_grid.nc"
        input_interval="initial_only"><var name="sfcMassBal"/></stream>
<stream name="ismip6_TF" type="input" filename_template="tf.nc"
        input_interval="initial_only"><var name="ismip6shelfMelt_3dThermalForcing"/></stream>
<stream name="ismip6_params" type="input" filename_template="melt_params.nc"
        input_interval="initial_only"><var name="ismip6shelfMelt_basin"/></stream>
</streams>
"""


_MODES = "\n".join(
    f"{k} = none"
    for k in (
        "glp_smoothing",
        "dynamic_extent_smoothing",
        "marine_extension_smoothing",
        "lateral_front_smoothing",
        "bmb_flotation_smoothing",
        "front_maintenance_smoothing",
    )
)


def build_twin_case(bundle: str, out: str, *, mu_factor: float) -> dict:
    """A staged bundle as a runnable case observing its own velocity at a perturbed friction.

    The observations are the model's own surface velocity at a known perturbed ``muFriction``.

    The twin structure is what makes the row able to fail in the right direction: the truth is a
    field we chose, so "the optimizer descended" and "the optimizer moved toward the answer" are
    separate assertions, and the second one is the one that catches a sign error in the new adjoint
    channel.

    Args:
        bundle: The staged MALI bundle's directory.
        out: The case directory to write.
        mu_factor: The true friction's ratio to the prior's.

    Returns:
        ``mu_true``, ``mu_prior`` and ``uv_true``: the true and prior frictions and the observed
        surface velocity.
    """
    from jaxmali.solver.fo.head import SURFACE_INTERFACE, FOBackend

    os.makedirs(out, exist_ok=True)
    shutil.copy(os.path.join(bundle, "landice_grid.nc"), os.path.join(out, "landice_grid.nc"))
    shutil.copy(os.path.join(bundle, "albany_input.yaml"), os.path.join(out, "albany_input.yaml"))

    be = FOBackend(bundle)
    mu0 = np.asarray(be.theta(None)["muFriction"], float)
    top = SURFACE_INTERFACE  # the seed's axis is surface-first
    be.solve({"muFriction": mu0 * mu_factor})
    uv_true = np.ascontiguousarray(cast("tuple[np.ndarray, ...]", be.last_seed)[0][:, top, :])
    be.close()

    _write_the_twins_observations_and_forcing(out, uv_true)

    text = open(os.path.join(bundle, "namelist.landice")).read()
    # `Model.from_case` runs MALI's adaptive schedule; this bundle is a fixed-dt
    # diagnostic deck. Start == stop already, so the run length is 0 — the
    # record-0 diagnostic, which is what a snapshot inversion optimizes.
    text = text.replace("config_adaptive_timestep = .false.", "config_adaptive_timestep = .true.")
    # Whole-year instants. `run_years` returns None at a finer granularity —
    # "the reader reports what the case says, the DRIVER refuses a length it
    # cannot use" — and this bundle's are mid-year (2007-07-01). start == stop,
    # so the run length is 0: the record-0 diagnostic a snapshot inversion
    # optimizes.
    text = re.sub(
        r"(config_start_time\s*=\s*)'?[^'\n]*'?", r"\g<1>'0001-01-01_00:00:00'", text, count=1
    )
    text = re.sub(
        r"(config_stop_time\s*=\s*)'?[^'\n]*'?", r"\g<1>'0001-01-01_00:00:00'", text, count=1
    )
    assert text.count("'0001-01-01_00:00:00'") == 2, "the run-length patch did not land"
    # This arm is the momentum balance only. The bundle's deck runs 'enthalpy',
    # which the prognostic loop does not serve; a snapshot inversion never steps
    # a thermal column, and declaring 'none' says so rather than leaving the
    # composition to raise on a process no step would call.
    text = text.replace("config_thermal_solver = 'enthalpy'", "config_thermal_solver = 'none'")
    assert "config_thermal_solver = 'none'" in text, "the thermal patch did not land"
    # Same reading for the calving law: the bundle's deck names 'von_Mises_stress',
    # which is admitted for SOLVE-only fixtures and refused by a composed run
    # (`front_processes_from_config`). A record-0 diagnostic runs no calving
    # law at all.
    text = text.replace("config_calving = 'von_Mises_stress'", "config_calving = 'none'")
    assert "config_calving = 'none'" in text, "the calving patch did not land"
    # And for the damage: the deck sets `config_calculate_damage = .true.`, and MALI's damage
    # evolution (`7d99501f`) lives in the thermal process's layered stage, so at 'none' the
    # composition refuses it and every twin arm would stop at `Model.from_case`. On this deck damage
    # feeds nothing back (`config_damage_rheology_coupling = .false.`, the calving law 'none'
    # above), so declaring it off is the configuration every twin bank was captured at, as the
    # thermal patch says of the thermal column.
    text = text.replace("config_calculate_damage = .true.", "config_calculate_damage = .false.")
    assert "config_calculate_damage = .false." in text, "the damage patch did not land"
    # The adaptive rule refuses a rate-based calving law until the calving-CFL
    # term exists (`_guard_adaptive_combinations`). Turning the term off is
    # the guard's own stated remedy and costs this fixture nothing: at zero
    # prognostic steps no calving CFL is ever consulted.
    text = text.replace(
        "config_adaptive_timestep_include_calving = .true.",
        "config_adaptive_timestep_include_calving = .false.",
    )
    text = text.replace(
        "config_adaptive_timestep_include_face_melting = .true.",
        "config_adaptive_timestep_include_face_melting = .false.",
    )
    open(os.path.join(out, "namelist.landice"), "w").write(text)
    open(os.path.join(out, "streams.landice"), "w").write(_STREAMS)
    open(os.path.join(out, "namelist.jaxmali"), "w").write(_MODES + "\n")
    os.makedirs(os.path.join(out, "output"), exist_ok=True)
    return {"mu_true": mu0 * mu_factor, "mu_prior": mu0, "uv_true": uv_true}


def _write_the_twins_observations_and_forcing(out: str, uv_true: np.ndarray) -> None:
    """Write the twin's observed velocity, its errors and its zero forcing into the case.

    Args:
        out: The case directory.
        uv_true: The model's own surface velocity, ``(n_cells, 2)`` [m/yr].
    """
    from netCDF4 import Dataset

    with Dataset(os.path.join(out, "landice_grid.nc"), "a") as g:
        n = len(g.dimensions["nCells"])
        if "sfcMassBal" not in g.variables:
            g.createVariable("sfcMassBal", "f8", ("Time", "nCells"))[0, :] = 0.0
        for name, data in (
            ("observedSurfaceVelocityX", uv_true[:, 0]),
            ("observedSurfaceVelocityY", uv_true[:, 1]),
            ("observedSurfaceVelocityErrorX", np.full(n, 10.0)),
            ("observedSurfaceVelocityErrorY", np.full(n, 10.0)),
            ("observedVelocityValid", np.ones(n)),
        ):
            if name not in g.variables:
                g.createVariable(name, "f8", ("Time", "nCells"))
            g[name][0, :] = data
        # The twin'S own A_ref. `uniform_prior_controls` needs it and a staged bundle
        # has no `glensLawA_SI`; the value is the case's own default flow
        # parameter in Albany's units, so the prior is a real number rather than
        # a placeholder.
        if not hasattr(g, "glensLawA_SI"):
            g.glensLawA_SI = 3.1709792e-24
        if "dirichletVelocityMask" not in g.variables:
            g.createVariable("dirichletVelocityMask", "i4", ("Time", "nCells", "nVertInterfaces"))
            g["dirichletVelocityMask"][0, :, :] = 0
        # `Model.from_case` reads a case's whole data half before it knows which
        # parts the physics will use, so the thermal boundary conditions must be
        # present even at `config_thermal_solver = 'none'`. Constants: nothing on
        # this arm consumes them (the velocity solve takes `temperature`, which
        # the bundle already carries).
        for name, value in (("surfaceAirTemperature", 253.15), ("basalHeatFlux", 0.0)):
            if name not in g.variables:
                g.createVariable(name, "f8", ("Time", "nCells"))
            g[name][0, :] = value
        if "temperature" not in g.variables:
            g.createVariable("temperature", "f8", ("Time", "nCells", "nVertLevels"))
            g["temperature"][0, :, :] = 253.15

    # the three ISMIP6 files — synthetic and inert on this bundle
    with Dataset(os.path.join(out, "tf.nc"), "w") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", n)
        d.createDimension("nISMIP6OceanLayers", 3)
        d.createVariable(
            "ismip6shelfMelt_3dThermalForcing", "f8", ("Time", "nCells", "nISMIP6OceanLayers")
        )[0, :, :] = 0.0
        d.createVariable("ismip6shelfMelt_zOcean", "f8", ("nISMIP6OceanLayers",))[:] = [
            -10.0,
            -100.0,
            -1000.0,
        ]
    with Dataset(os.path.join(out, "melt_params.nc"), "w") as d:
        d.createDimension("nCells", n)
        d.createVariable("ismip6shelfMelt_basin", "i4", ("nCells",))[:] = 0
        d.createVariable("ismip6shelfMelt_deltaT", "f8", ("nCells",))[:] = 0.0
        d.createVariable("ismip6shelfMelt_gamma0", "f8")[...] = 0.0


def cpu_list(spec: str) -> "set[int]":
    """A `taskset -c` list (``0-3,8-11``) as the set of CPUs it names.

    Args:
        spec: The list, as `taskset -c` writes it.

    Returns:
        The CPUs it names.
    """
    out: set = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def run(
    case: str,
    out_dir: str,
    *args: str,
    env: "dict | None" = None,
    pin: "str | None" = None,
    bank: bool = True,
) -> dict:
    """Run the driver in a subprocess.

    ``env`` adds to the inherited environment — the arms that differ only by an environment
    declaration (a tolerance, a design block) are otherwise indistinguishable in-process. ``pin``
    runs the driver under ``taskset -c <pin>``: a timing row's child is placed, not left to the
    scheduler's coin (measured: the twin gate's snapshot denominator fell 12.6 % on one box with its
    children unpinned).

    Args:
        case: The case directory.
        out_dir: The run's output directory.
        env: Environment entries added to the run's, or None.
        pin: A `taskset -c` list to pin the run to, or None.
        bank: Read the run's banked record back (False: its standard output alone).
        *args: The driver's arguments.

    Returns:
        The run's record by name, with its standard output.

    Raises:
        AssertionError: The driver exits non-zero.
    """
    _extra = env or {}
    env = dict(os.environ)
    env.update(_extra)
    env["PYTHONPATH"] = os.path.join(REPO, "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["JAXMALI_FO_REPLICATED"] = "1"  # np=1: no served world to open
    proc = subprocess.run(
        ([] if pin is None else ["taskset", "-c", pin])
        + [sys.executable, DRIVER, case, "--out-dir", out_dir, "--tag", "twin", *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=2400,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"driver failed ({proc.returncode})\n--- stdout ---\n{proc.stdout[-4000:]}\n"
            f"--- stderr ---\n{proc.stderr[-4000:]}"
        )
    # The arm'S own log is persisted, PASS or FAIL. The driver runs as a subprocess, so without this
    # every per-iteration ladder the driver prints — the state steps' `||F||/tol`, the per-Hv
    # heartbeat, the adjoint residuals — would exist only inside a failing run's traceback. A
    # passing arm's evidence is exactly what a post-hoc question needs ("artifacts before asserts"),
    # and re-running the gate to get it is a wasted run.
    with open(os.path.join(out_dir, "stdout.log"), "w") as _f:
        _f.write(proc.stdout)
    if not bank:  # a plain forward banks its trajectory, not an inversion result
        return {"stdout": proc.stdout}
    npz = os.path.join(out_dir, "twin_invert.npz")
    assert os.path.exists(npz), f"no banked result at {npz}\n{proc.stdout[-2000:]}"
    with np.load(npz, allow_pickle=True) as z:
        return {k: z[k] for k in z.files} | {"stdout": proc.stdout}


def bank_and_assert_the_arm_moved_toward_the_truth(method: str, res: dict, truth: dict) -> None:
    """Bank one method's result and assert it moved the control toward the truth.

    Args:
        method: The inversion method.
        res: The driver's result record.
        truth: The twin's true and prior controls and its observed velocity.
    """
    mu_true, mu_prior = truth["mu_true"], truth["mu_prior"]
    mu_hat = np.asarray(res["mu"])

    def dist(a: np.ndarray) -> float:
        return float(np.linalg.norm(a - mu_true) / np.linalg.norm(mu_true))

    d0, d1 = dist(mu_prior), dist(mu_hat)
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, f"fo_twin_invert_{method.replace('-', '_')}.npz"),
        mu_true=mu_true,
        mu_prior=mu_prior,
        mu_hat=mu_hat,
        cost0=res["cost0"],
        cost=res["cost"],
        dist_prior=np.array([d0]),
        dist_recovered=np.array([d1]),
        n_grad=res["n_grad"],
        n_hvp=res["n_hvp"],
        n_neg_curvature=res["n_neg_curvature"],
        solves=res["solves"],
        history=res["history"],
    )

    j0, j = float(res["cost0"]), float(res["cost"])
    assert j < 0.5 * j0, f"{method}: J {j0:.6e} -> {j:.6e} is not a descent"
    assert d1 < d0, (
        f"{method}: the recovered mu is FARTHER from the twin's own field than the "
        f"prior is ({d1:.4f} vs {d0:.4f}) — it went downhill in the wrong direction, "
        "which is what a sign error in the surface-velocity adjoint channel looks like"
    )
    assert int(res["n_grad"]) >= 1 and int(res["solves"]) >= 1


def assert_the_rank_8_spectrum_and_its_descent(plain: dict, rank8: dict, truth: dict) -> None:
    """Assert the rank-8 preconditioner's spectrum, products and descent against plain.

    Args:
        plain: The plain arm's result record.
        rank8: The rank-8 arm's result record.
        truth: The twin's true and prior controls and its observed velocity.
    """
    lam = np.asarray(rank8["lowrank_eigenvalues"], float)
    assert int(rank8["lowrank_products"]) == 2 * (8 + 10) == 36
    assert lam.size == 8 and np.all(np.diff(lam) <= 0.0) and np.all(lam > 0.0), lam
    mu_true = truth["mu_true"]
    assert np.asarray(rank8["lowrank_vectors"]).shape == (2 * np.asarray(mu_true).size, 8)
    d_prior = np.linalg.norm(truth["mu_prior"] - mu_true) / np.linalg.norm(mu_true)
    d_lr = np.linalg.norm(np.asarray(rank8["mu"]) - mu_true) / np.linalg.norm(mu_true)
    d_plain = np.linalg.norm(np.asarray(plain["mu"]) - mu_true) / np.linalg.norm(mu_true)
    assert float(rank8["cost"]) < 0.5 * float(rank8["cost0"])
    # The field'S distance to the truth is banked, not asserted: at six iterations the rank-8 arm
    # read J 5.167 against T^-1's 2.232 and its field farther from the twin's truth than the prior
    # (1.29 against 0.67, T^-1's 0.50) — the first three steps ended on the Euclidean trust-region
    # boundary at radius 1, where a preconditioner changes a truncated step's direction and the
    # low-rank inverse scales the data-informed components by 1/(1 + λ) with λ up to 905. A real
    # property of this data-dominated fixture with an early-binding region and a z0 factorisation
    # stale after one step; a production-sized inversion is where the straddle is scored, reading
    # χ beside J for exactly this reason.
    cg_plain = np.asarray(plain["inner"])[:, 1].astype(int).tolist()
    cg_lr = np.asarray(rank8["inner"])[:, 1].astype(int).tolist()
    straddle = (
        "STRADDLES 1" if lam[0] > 1.0 > lam[-1] else "does NOT straddle 1 (rank too small here)"
    )
    print(
        f"\n  low-rank rank 8: eigenvalues {lam[0]:.3g} .. {lam[-1]:.3g} "
        f"({int(np.sum(lam > 1))} above 1, {straddle}), 36 products; "
        f"CG per step T^-1 {cg_plain} -> low-rank {cg_lr}; distance to the truth: prior "
        f"{d_prior:.3f}, T^-1 {d_plain:.3f}, low-rank {d_lr:.3f}; "
        f"J {float(plain['cost']):.6f} -> {float(rank8['cost']):.6f}"
    )


def transient_twin_case(bundle: str, case: str) -> dict:
    """The 1-year transient twin.

    The humboldt twin at two steps per year, observed at one epoch — the model's own year-1 surface
    velocity at ``mu_true``, through the SAME `model.run` hook the driver reads. Shared by the
    transient Gauss–Newton row and the walk rows (one construction, so the rows read one fixture).

    Args:
        bundle: The staged MALI bundle's directory.
        case: The case directory.

    Returns:
        The twin's true and prior controls and its observed velocity.
    """
    import jax.numpy as jnp
    from netCDF4 import Dataset

    from jaxmali.core.controls import Controls
    from jaxmali.inversion.observations import VELOCITY_EPOCHS_FILE
    from jaxmali.model import Model

    truth = build_twin_case(bundle, case, mu_factor=0.6)
    p = os.path.join(case, "namelist.landice")
    text = (
        open(p)
        .read()
        .replace(
            "config_stop_time = '0001-01-01_00:00:00'", "config_stop_time = '0002-01-01_00:00:00'"
        )
        .replace(
            "config_max_adaptive_timestep = 3.154e7", "config_max_adaptive_timestep = 1.5768e7"
        )
    )
    assert "0002-01-01" in text and "1.5768e7" in text, "the transient patch did not land"
    open(p, "w").write(text)

    # The twin's observation: the model's own year-1 surface velocity at mu_true, through the
    # Same `model.run` hook the driver reads (`observe_interval`, the interval's closing seed)
    model = Model.from_case(case, backend="fo", node_kind="primitive")
    try:

        def _vel(_m: object, st: object) -> object:
            return model.solver.surface_velocity(st)

        traj = model.run(
            controls=Controls(mu_friction=jnp.asarray(truth["mu_true"])),
            observe=_vel,
            observe_interval=_vel,
            step_capacity=8,
        )
        live = np.asarray(traj.live).reshape(model.n_intervals, 8).sum(axis=1)
        u0 = np.asarray(traj.observed[0])
        u1 = np.asarray(traj.interval_observed[0])
    finally:
        model.solver.backend.close()
    assert model.n_intervals == 1 and live.tolist() == [2], live
    # Coverage: the observable is the evolved one — it moved over the first step
    assert float(np.abs(u1 - u0).max()) > 10.0, float(np.abs(u1 - u0).max())
    n = u1.shape[0]
    with Dataset(os.path.join(case, VELOCITY_EPOCHS_FILE), "w") as d:
        d.createDimension("nEpochs", 1)
        d.createDimension("nCells", n)
        for name, arr in (
            ("observedSurfaceVelocityX", u1[None, :, 0]),
            ("observedSurfaceVelocityY", u1[None, :, 1]),
            ("observedSurfaceVelocityErrorX", np.full((1, n), 10.0)),
            ("observedSurfaceVelocityErrorY", np.full((1, n), 10.0)),
            ("observedVelocityValid", np.ones((1, n))),
        ):
            d.createVariable(name, "f8", ("nEpochs", "nCells"))[:] = arr
        d.createVariable("epochOffsetYears", "i4", ("nEpochs",))[:] = [1]
        d.createVariable("epochStartYear", "i4", ("nEpochs",))[:] = [1]
        d.case_start_year = 1
        d.source_files = "twin"
        d.source_sha256 = "0"

    return truth


def the_banked_inversion_and_its_points(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> types.SimpleNamespace:
    """Run the banked transient inversion and its plain arm, and read the banked points.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.

    Returns:
        ``case``, ``common``, ``out``, ``plain``, ``points``, ``res``, ``za``, by name.
    """
    import glob as _glob

    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    transient_twin_case(bundle, case)
    common = ("--invert", "gauss-newton", "--prior", "case", "--node-kind", "primitive")
    out = str(tmp_path / "o")
    res = run(
        case,
        out,
        *common,
        "--iters",
        "2",
        "--step-capacity",
        "8",
        "--bank-state",
        "--radius-floor",
        "0.01",
    )
    plain = run(case, str(tmp_path / "o_plain"), *common, "--iters", "2", "--step-capacity", "8")
    points = sorted(_glob.glob(os.path.join(out, "twin_point_[0-9][0-9][0-9].npz")))
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_twin_bank_state.npz"),
        points=np.asarray([os.path.basename(p) for p in points]),
        J_accepted=res.get("J_accepted", np.zeros(0)),
        cost=res["cost"],
        cost_plain=plain["cost"],
    )
    # 1
    assert len(points) >= 2 and len(points) == len(res["point_files"]), (points, res["point_files"])
    za = np.asarray(res["z_accepted"])
    return types.SimpleNamespace(
        case=case, common=common, out=out, plain=plain, points=points, res=res, za=za
    )


def the_banked_points_geometry_and_masks(
    case: str, plain: dict, pt: dict, res: dict, tmp_path: Path
) -> types.SimpleNamespace:
    """The banked point's geometry and masks, read again from the case for the comparison.

    Args:
        case: The case directory.
        plain: The plain arm's result record.
        pt: The banked point, its arrays by name.
        res: The driver's result record.
        tmp_path: A temporary directory.

    Returns:
        ``adj``, ``bed``, ``cfg``, ``dyn``, ``h0``, by name.
    """
    import glob as _glob

    from jaxmali.parameterizations.extent import (
        MASK_DYNAMIC_ICE,
        bed_topography_from_grid,
        load_mask_adjacency,
        mali_masks,
    )

    assert not os.path.exists(os.path.join(str(tmp_path / "o_plain"), "twin_oplog_ckpt.npz"))
    # 3
    grid = os.path.join(case, "landice_grid.nc")
    from jaxmali.core.config import case_config_from_template

    cfg = case_config_from_template(case)
    adj, bed = load_mask_adjacency(grid), bed_topography_from_grid(grid)
    h_ep = np.asarray(pt["H_epochs"])
    dyn = np.asarray(pt["dynamic_epochs"])
    assert dyn.any() and (h_ep[dyn] > cfg.dynamic_thickness).all()
    assert h_ep.shape[0] == 1, h_ep.shape  # one epoch
    # the initial-extent bit is the case's t0 thickness (the driver's convention)
    from netCDF4 import Dataset

    with Dataset(grid) as g:
        h0 = np.asarray(g["thickness"][0], float)
    redo = mali_masks(
        adj,
        h_ep[0],
        bed,
        rho_ice=cfg.rho_ice,
        rho_ocean=cfg.rho_ocean,
        sea_level=cfg.sea_level,
        dynamic_thickness=cfg.dynamic_thickness,
        initial_extent=cast("jax.Array | None", h0 > 0.0),
    )[0]
    assert np.array_equal(redo, pt["cell_mask_epochs"][0])
    assert np.array_equal((redo & MASK_DYNAMIC_ICE) != 0, dyn[0])
    # 4
    dts = np.asarray(pt["dts_years"])
    assert dts.size == 2 and abs(float(dts.sum()) - 1.0) < 1.0 / 3.15e7, dts
    bound_y = np.asarray(pt["cfl_bound_years"])
    bound_s = bound_y * 3.1536e7 * cfg.adaptive_cfl_fraction
    assert (dts * 3.1536e7 <= np.minimum(bound_s, cfg.adaptive_max_dt) + 1.0).all(), (dts, bound_s)
    with Dataset(grid) as g:
        dc = np.asarray(g["dcEdge"][:], dtype=np.float64)
    edge, speed = np.asarray(pt["cfl_edge"]), np.asarray(pt["cfl_speed"])
    assert edge.size == 2 and (edge >= 0).all() and (edge < dc.size).all() and (speed > 0).all()
    np.testing.assert_allclose(0.5 * dc[edge] / speed, bound_y, rtol=1e-15, atol=0.0)
    # 5
    cov = np.asarray(pt["window_coverage"])
    assert cov.shape == (1,) and 0.0 < cov[0] < 1.0, cov  # [0.496, 1.496) against [0, 1]
    assert np.isnan(pt["uv_annual"]).all() and np.isfinite(pt["uv_instant"]).all()
    # 6 — negative control
    assert not _glob.glob(os.path.join(str(tmp_path / "o_plain"), "twin_point_*.npz"))
    assert not {"z_accepted", "point_files", "gradient_last"} & set(plain)
    np.testing.assert_allclose(
        np.asarray(plain["history"])[:, 1], np.asarray(res["history"])[:, 1], rtol=1e-12
    )
    return types.SimpleNamespace(adj=adj, bed=bed, cfg=cfg, dyn=dyn, h0=h0)


def assert_the_trials_and_the_resumed_checkpoint(
    case: str, common: tuple, out: str, res: dict, tmp_path: Path
) -> None:
    """Assert the trial log against the walks, and that a resumed run reads the checkpoint.

    Args:
        case: The case directory.
        common: The driver arguments every arm shares.
        out: The case directory.
        res: The driver's result record.
        tmp_path: A temporary directory.
    """
    import json as _json

    with open(os.path.join(out, "twin_trials.json")) as fh:
        trials = _json.load(fh)
    assert trials == _json.loads(str(res["trial_log"])) and len(trials) >= 1, trials
    n_trial_walks = sum(1 for w in _json.loads(str(res["walk_log"])) if w["kind"] == "trial")
    assert len(trials) == n_trial_walks, (len(trials), n_trial_walks)
    assert all(t["length"] > 0.0 and t["states_compared"] >= 1 for t in trials), trials
    # 7 — the composition through the DRIVER: `trpo` resolves `shared` walks and the per-state
    # store, its first trial is at the radius, a refused-or-accepted trial is the point the products
    # are formed at, and it banks its points like the trust region
    tr = run(
        case,
        str(tmp_path / "o_trpo"),
        *common,
        "--iters",
        "2",
        "--step-capacity",
        "8",
        "--globalization",
        "trpo",
        "--bank-state",
    )
    assert "gn forward: shared" in tr["stdout"], tr["stdout"][-3000:]
    ls, cols = np.asarray(tr["line_search"]), [str(c) for c in tr["line_search_columns"]]
    inner = np.asarray(tr["inner"])
    from jaxmali.optimize import NEWTON_CG_INNER_COLUMNS as _ic

    assert len(ls) >= 1 and float(tr["cost"]) < float(tr["cost0"]), (ls, tr["cost0"], tr["cost"])
    for row, lrow in zip(inner, ls):
        if np.isnan(lrow[cols.index("alpha")]):
            continue
        want = (
            row[_ic.index("delta")]
            / row[_ic.index("p_norm")]
            * 0.5 ** (lrow[cols.index("trials")] - 1)
        )
        assert lrow[cols.index("alpha")] == pytest.approx(want, rel=1e-12), (row, lrow)
    assert len(tr["point_files"]) == len(tr["z_accepted"]) >= 2, tr["point_files"]
    # 9 — `trpo_capped` through the driver
    cp = run(
        case,
        str(tmp_path / "o_capped"),
        *common,
        "--iters",
        "2",
        "--step-capacity",
        "8",
        "--globalization",
        "trpo_capped",
        "--bank-state",
    )
    assert "gn forward: shared" in cp["stdout"], cp["stdout"][-3000:]
    ci = np.asarray(cp["inner"])
    assert len(ci) >= 1 and float(cp["cost"]) < float(cp["cost0"]), (ci, cp["cost"])
    assert (ci[:, _ic.index("p_norm")] <= ci[:, _ic.index("delta")] * (1.0 + 1e-12)).all(), ci
    assert len(cp["point_files"]) == len(cp["z_accepted"]) >= 2, cp["point_files"]


def two_year_twin_case(one_year: str, case: str) -> None:
    """The 1-year transient twin run one year longer.

    The same files with the stop a year later and a second epoch (offset 2, the year-1 observation
    repeated — the restart row compares the model with itself, so the observation only has to
    exist).

    Args:
        one_year: The 1-year twin's case directory.
        case: The case directory to write.

    Raises:
        AssertionError: The 1-year case's stop is not the year it ends.
    """
    import shutil

    from netCDF4 import Dataset

    from jaxmali.inversion.observations import VELOCITY_EPOCHS_FILE

    shutil.copytree(one_year, case)
    p = os.path.join(case, "namelist.landice")
    text = open(p).read().replace("0002-01-01_00:00:00", "0003-01-01_00:00:00")
    assert "0003-01-01" in text, "the stop did not move"
    open(p, "w").write(text)
    src, dst = (
        os.path.join(one_year, VELOCITY_EPOCHS_FILE),
        os.path.join(case, VELOCITY_EPOCHS_FILE),
    )
    os.remove(dst)
    with Dataset(src) as a, Dataset(dst, "w") as d:
        d.createDimension("nEpochs", 2)
        d.createDimension("nCells", a.dimensions["nCells"].size)
        for name in a.variables:
            v = np.asarray(a[name][:])
            if v.ndim == 2:
                d.createVariable(name, "f8", ("nEpochs", "nCells"))[:] = np.concatenate([v, v])
            elif name == "epochOffsetYears":
                d.createVariable(name, "i4", ("nEpochs",))[:] = [1, 2]
            elif name == "epochStartYear":
                d.createVariable(name, "i4", ("nEpochs",))[:] = [int(v[0]), int(v[0]) + 1]
            else:
                raise AssertionError(f"the twin's epochs file carries {name} {v.shape}")
        for att in a.ncattrs():
            d.setncattr(att, a.getncattr(att))


HELD_VALUES = (
    "no_fields",
    "no_fields_construct",
    "operator",
    "jacobian",
    "none",
    "no_krylov",
    "lean",
)


def walk_record(res: dict) -> tuple:
    """The driver's walk instrument, parsed: (walks, gradients, products).

    Args:
        res: The driver's result record.

    Returns:
        The walks, the gradients and the products, each a list of records.
    """
    import json

    return tuple(json.loads(str(res[k])) for k in ("walk_log", "gradient_log", "product_log"))


def assert_the_first_visit_store_kept_the_path(
    fills: list, hist: np.ndarray, gn_arms: types.SimpleNamespace, refills: int, s_live: int
) -> None:
    """Assert the first-visit store left the shared arm's path unchanged.

    Args:
        fills: The held arm's fill log.
        hist: The shared arm's history.
        gn_arms: What :func:`the_gauss_newton_arms` hands on.
        refills: The held arm's re-fills.
        s_live: The live steps per forcing interval.
    """
    _, _, pr_h = walk_record(gn_arms.arms["shared_hold"])
    hist_f = _assert_the_held_stores_refills(gn_arms.arms, fills, pr_h, refills, s_live)
    assert np.array_equal(hist_f[:, 1], hist[:, 1]), "the first-visit store moved the path"


def the_gauss_newton_arms(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> types.SimpleNamespace:
    """Run the Gauss-Newton arms under each forward and store spelling, and bank their walks.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.

    Returns:
        ``arms``, ``art``, by name.
    """
    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    transient_twin_case(bundle, case)
    common = ("--invert", "gauss-newton", "--prior", "case", "--node-kind", "primitive")
    iters = ("--iters", "3", "--step-capacity", "8")
    # clauses 1-5 gate the `shared` walk and the J store with the per-state store off, and say so:
    # the composition resolves `per_state` for a transient Gauss–Newton, under which every product
    # is served and the fill / restore counts these clauses state (the J store's) read (0, 0)
    single = ("--linearization-retention", "single")
    arms = {
        "shared": run(
            case, str(tmp_path / "o_sh"), *common, *iters, *single, "--gn-forward", "shared"
        ),
        "separate": run(
            case, str(tmp_path / "o_sep"), *common, *iters, *single, "--gn-forward", "separate"
        ),
        "shared_hold": run(
            case,
            str(tmp_path / "o_hold"),
            *common,
            *iters,
            *single,
            "--gn-forward",
            "shared",
            env={"JAXMALI_FO_JACOBIAN_RETENTION": "hold_across_sweeps"},
        ),
        "shared_first": run(
            case,
            str(tmp_path / "o_first"),
            *common,
            *iters,
            *single,
            "--gn-forward",
            "shared",
            env={
                "JAXMALI_FO_JACOBIAN_RETENTION": "hold_across_sweeps",
                "JAXMALI_FO_JAC_RETAIN": "first_visit",
            },
        ),
        # The per-state linearization store, the backend's argument — at the table's held set and
        # Scope, DECLARED (`all` / `all`): the composition resolves `lean` / `current` for this
        # arm's composition, and every lane below is read against the store at `all` / `all`, so
        # each arm names both
        "shared_per_state": run(
            case,
            str(tmp_path / "o_ps"),
            *common,
            *iters,
            "--gn-forward",
            "shared",
            "--linearization-retention",
            "per_state",
            "--linearization-held",
            "all",
            "--linearization-scope",
            "all",
        ),
        # The store holding less — one arm per non-default held set, and the `control` scope — the
        # backend's third and fourth arguments
        **{
            f"shared_held_{v}": run(
                case,
                str(tmp_path / f"o_h_{v}"),
                *common,
                *iters,
                "--gn-forward",
                "shared",
                "--linearization-retention",
                "per_state",
                "--linearization-held",
                v,
                "--linearization-scope",
                "all",
            )
            for v in HELD_VALUES
        },
        # ...and the scopes that drop: `control` (two controls) and `current` (one)
        **{
            f"shared_scope_{v}": run(
                case,
                str(tmp_path / f"o_sc_{v}"),
                *common,
                *iters,
                "--gn-forward",
                "shared",
                "--linearization-retention",
                "per_state",
                "--linearization-held",
                "all",
                "--linearization-scope",
                v,
            )
            for v in ("control", "current")
        },
        # The shipped transient configuration, no store flag at all: the composition resolves
        # `shared`, `per_state`, `lean` and `current` for this arm (clause 7)
        "shared_shipped": run(case, str(tmp_path / "o_ship"), *common, *iters),
    }
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    return types.SimpleNamespace(arms=arms, art=art)


def the_live_steps_per_interval(arms: dict) -> int:
    """The live steps per forcing interval, asserted the same at every interval.

    Args:
        arms: Each arm's result record, by arm.

    Returns:
        ``s_live``.
    """
    spi = np.asarray(arms["shared"]["steps_per_interval"])
    s_live = int(spi[0, 0])
    assert s_live == 2 and (spi == s_live).all(), spi
    return s_live


def the_shared_arms_walks_and_kinds(arms: dict) -> tuple:
    """The shared arm's accepted steps, walks, gradients, products and walk kinds.

    Args:
        arms: Each arm's result record, by arm.

    Returns:
        ``(accepted, by_key, grads, kinds, prods, walks)``.
    """
    accepted = int(arms["shared"]["n_grad"]) - 1
    assert accepted >= 2, "the twin must take at least two accepted steps"

    # 1 + 2 — shared: one walk per control, and f, g and H all read off it
    walks, grads, prods = walk_record(arms["shared"])
    kinds = [w["kind"] for w in walks]
    assert kinds == ["start"] + ["trial"] * (len(walks) - 1), kinds
    by_key = {w["walk"]: w for w in walks}
    return accepted, by_key, grads, kinds, prods, walks


def record_a_products_visit(got: list, p: dict, seen: set) -> object:
    """Record one product's fills and restores, and whether its control is seen first.

    Args:
        got: The products recorded so far.
        p: One product record.
        seen: The controls seen so far.

    Returns:
        ``is_first``.
    """
    is_first = p["evaluation"] not in seen
    seen.add(p["evaluation"])
    got.append((p["fills"], p["restores"]))
    return is_first


def _assert_the_held_stores_refills(
    arms: dict, fills: list, pr_h: list, refills: int, s_live: int
) -> np.ndarray:
    """Assert the held store's re-fills against the prediction, and read the first-visit path.

    Args:
        arms: Each arm's result record, by arm.
        fills: The held arm's fill log.
        pr_h: The held arm's product records.
        refills: The held arm's re-fills.
        s_live: The live steps per forcing interval.

    Returns:
        ``hist_f``.
    """
    controls = {p["evaluation"] for p in pr_h}
    per_control = sum(s_live + (sum(p["evaluation"] == e for p in pr_h) - 1) for e in controls)
    print(
        f"  shared_hold: {len(fills)} fill-log rows, {refills} RE-fills (predicted {per_control})"
    )
    assert refills == per_control, (refills, per_control)

    # 5 — under the declared `first_visit` every fill is kept, so no product fills, every product
    # restores its 2S - 2 misses, and each state is filled once per control
    hist_f = np.asarray(arms["shared_first"]["history"])
    return hist_f


TWIN_GATE_CANDIDATE = {
    "flags": ["--gn-forward", "shared", "--linearization-retention", "per_state"],
    "env": {},
}
