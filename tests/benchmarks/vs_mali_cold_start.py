"""The vs-MALI check of a cold start: the drained melt mask."""

import json
import os
import pathlib
import types
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.core.state import ModelState
from jaxmali.mesh.io import file_edge_map, load_mpas_mesh
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    import netCDF4


# ---------------------------------------------------------------------------
# the drained internal melt's mask, on its MALI fixture
# ---------------------------------------------------------------------------
#: core MALI on the production case's probe window with config_thermal_thickness 1014.55 declared
_DRAINED_FIXTURE = dict(
    run=("perf-2y", "s313_dm_mali"),
    case=("production", "hist_08_dm"),
)


#: the fix's parent (`63b48dfe`'s): the pre-fix arm runs its continuity stage, read by `git show`
_DRAINED_PRE_FIX = "417a5e54"


#: our layered upwind transport against MALI's on a MALI-recorded start: 1 ulp at some cells
#: (6.1e-16 relative on the fixture's carried columns)
_TRANSPORT_ULP_CLASS = 1.0e-15


def check_drained() -> None:
    """Holds the drained melt's mask and our continuity stage to MALI's each step."""
    paths = _drained_paths()
    inp = _drained_inputs(paths)
    # the pre-fix arm: the parent's continuity stage, its code read from git
    stages = _drained_stages(inp)
    rows = _drained_rows(paths, inp, stages)
    _drained_write(paths, rows)
    _drained_verdict(rows, inp)


def _drained_verdict(rows: "list[dict[str, Any]]", inp: types.SimpleNamespace) -> None:
    acted = [r for r in rows if r["excluded"]]
    # Coverage: the state occurs in MALI's own output, at step 1 among others
    assert rows[0]["excluded"] and len(acted) >= 3, rows
    for r in rows:
        # MALI excluded exactly the columns its own post-advection thickness leaves at or
        # below the threshold, from a start above it
        assert all(h <= inp.cfg.thermal_thickness for h in r["h_adv_mali_excluded"]), r
        assert all(h > inp.cfg.thermal_thickness for h in r["h_start_excluded"]), r
        assert r["neither"] == 0, r
        # Ours drops it exactly there, at MALI's value
        assert r["dropped"] == r["excluded"], r
        assert r["excluded_bitwise"] and r["carried_rel_max"] <= 1e-12, r
        # the stage leaves MALI's thickness there to the transport's own ulp class: bitwise at step
        # 1, and from step 2 on (MALI's record as the start) within the 1-ulp class the carried
        # columns show too
        assert r["stage_miss_fix_excluded_max"] <= _TRANSPORT_ULP_CLASS, r
        assert r["stage_miss_fix_carried_max"] <= _TRANSPORT_ULP_CLASS, r
    assert rows[0]["stage_miss_fix_excluded_max"] == 0.0, rows[0]
    # The parent's stage misses MALI's thickness at every excluded column of every step, by
    # the drained melt it books (2.4e-9 relative and more), above the transport's class
    pre_min = min(r["stage_miss_pre_excluded_min"] for r in acted)
    assert pre_min > 0.0, rows
    assert pre_min > 1.0e3 * _TRANSPORT_ULP_CLASS, rows


def _drained_rows(
    paths: types.SimpleNamespace, inp: types.SimpleNamespace, stages: types.SimpleNamespace
) -> list[dict[str, object]]:
    import netCDF4

    rows: list[Any] = []
    with netCDF4.Dataset(paths.start) as s0, netCDF4.Dataset(paths.full) as d:
        s0.set_auto_mask(False)
        d.set_auto_mask(False)
        h0 = np.asarray(s0["thickness"][0], float)
        cm0 = np.asarray(s0["cellMask"][0]).astype(np.int64)
        for k in range(d.dimensions["Time"].size):
            mb = _drained_mali(d, k, cm0)
            test = _drained_test(mb, inp, h0, stages)
            # the stage both ways, in m / s, against MALI's thickness after the mass balance
            stage = _drained_stage(h0, inp, test, mb, stages)
            _drained_record((mb, test, stage), h0, k, rows)
            h0, cm0 = mb.h1, np.asarray(d["cellMask"][k]).astype(np.int64)
    return rows


def _drained_write(paths: types.SimpleNamespace, rows: list[dict[str, object]]) -> None:
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "drained_mask_fixture.json"), "w") as fh:
        json.dump({"run": paths.run, "case": paths.case, "rows": rows}, fh, indent=1)
    print("\n" + "\n".join(json.dumps(r) for r in rows))


def _drained_record(
    parts: tuple[types.SimpleNamespace, types.SimpleNamespace, types.SimpleNamespace],
    h0: np.ndarray,
    k: int,
    rows: list[dict[str, object]],
) -> None:
    mb, test, stage = parts
    ex = np.flatnonzero(test.excluded)
    rows.append(
        dict(
            step=k + 1,
            dt_days=mb.dt / 86400.0,
            drained_columns=int(test.has.sum()),
            excluded=[int(c) for c in ex],
            carried=int(test.carried.sum()),
            neither=int((test.has & ~test.excluded & ~test.carried).sum()),
            dropped=[int(c) for c in np.flatnonzero(test.dropped)],
            h_start_excluded=[float(h0[c]) for c in ex],
            h_adv_mali_excluded=[float(stage.h_adv_mali[c]) for c in ex],
            h_test_excluded=[float(test.h_test[c]) for c in ex],
            excluded_bitwise=bool(np.array_equal(test.ours[ex], test.mali_ours[ex])),
            carried_rel_max=float(test.rel[test.carried].max()) if test.carried.any() else 0.0,
            stage_miss_fix_excluded_max=float(stage.miss_fix[ex].max()) if ex.size else 0.0,
            stage_miss_pre_excluded_min=float(stage.miss_pre[ex].min()) if ex.size else 1.0,
            stage_miss_fix_carried_max=(
                float(stage.miss_fix[test.carried].max()) if test.carried.any() else 0.0
            ),
        )
    )


def _drained_stage(
    h0: np.ndarray,
    inp: types.SimpleNamespace,
    test: types.SimpleNamespace,
    mb: types.SimpleNamespace,
    stages: types.SimpleNamespace,
) -> types.SimpleNamespace:
    from jaxmali.conservation.mass import DrainedBasalMassBalance

    st = ModelState(H=jnp.asarray(h0), u_edge=jnp.zeros(inp.mesh.n_edges), u_layer=test.u_lay)
    smb_ms = jnp.asarray(mb.sfc_applied / stages.rho)
    pair_ms = DrainedBasalMassBalance(
        drained=jnp.asarray((mb.base - mb.drained.sum(axis=1)) / stages.rho),
        undrained=jnp.asarray(mb.base / stages.rho),
    )
    h_fix = np.asarray(
        stages.fixed_stage(inp.mesh, inp.cfg, st, None, mb.dt, 0.0, (smb_ms, pair_ms)).H
    )
    h_pre = np.asarray(
        stages.pre_stage(inp.mesh, inp.cfg, st, None, mb.dt, 0.0, (smb_ms, pair_ms.drained)).H
    )
    h_mb = mb.h1 + mb.calv
    miss_fix = np.abs(h_fix - h_mb) / h_mb
    miss_pre = np.abs(h_pre - h_mb) / h_mb
    h_adv_mali = mb.h1 + mb.calv - mb.applied * mb.dt / stages.rho  # MALI's own, from its budget
    return types.SimpleNamespace(miss_fix=miss_fix, miss_pre=miss_pre, h_adv_mali=h_adv_mali)


def _drained_test(
    mb: types.SimpleNamespace,
    inp: types.SimpleNamespace,
    h0: np.ndarray,
    stages: types.SimpleNamespace,
) -> types.SimpleNamespace:
    from jaxmali.conservation.mass import (
        DrainedBasalMassBalance,
        basal_mass_balance_after_advection,
    )
    from jaxmali.conservation.transport import advect_layers, column_sum

    has = np.any(mb.drained != 0.0, axis=1)
    excluded = has & (mb.b_mali == mb.base) & (mb.b_mali != mb.sub)
    carried = has & (mb.b_mali == mb.sub)
    # our advection of MALI's step-start layers by MALI's step velocity, and our test on it
    u_lay = jnp.asarray(mb.lnv[inp.emap].T)
    h_adv = advect_layers(
        inp.mesh, jnp.asarray(inp.frac[:, None] * h0[None, :]), u_lay, None, mb.dt
    )
    h_test = np.asarray(column_sum(h_adv[0]))
    # our arithmetic of the two forms (energy.finish's), on MALI's terms, in m ice / yr
    pair = DrainedBasalMassBalance(
        drained=jnp.asarray((mb.base - mb.drained.sum(axis=1)) / stages.rho * stages.scyr),
        undrained=jnp.asarray(mb.base / stages.rho * stages.scyr),
    )
    ours = np.asarray(basal_mass_balance_after_advection(pair, jnp.asarray(h_test), inp.cfg))
    dropped = has & (ours == np.asarray(pair.undrained)) & (ours != np.asarray(pair.drained))
    mali_ours = mb.b_mali / stages.rho * stages.scyr
    rel = np.abs(ours - mali_ours) / np.maximum(np.abs(mali_ours), 1e-300)
    return types.SimpleNamespace(
        has=has,
        excluded=excluded,
        carried=carried,
        u_lay=u_lay,
        h_test=h_test,
        ours=ours,
        dropped=dropped,
        mali_ours=mali_ours,
        rel=rel,
    )


def _drained_mali(d: "netCDF4.Dataset", k: int, cm0: np.ndarray) -> types.SimpleNamespace:
    def rec(v: str) -> np.ndarray:
        return np.asarray(d[v][k], float)

    lnv, dt = rec("layerNormalVelocity"), float(d["deltat"][k])
    drained = rec("drainedInternalMeltRate")  # (nCells, nLevels), m / s as MALI books it
    b_mali, h1, calv = rec("basalMassBal"), rec("thickness"), rec("calvingThickness")
    sfc_applied = rec("sfcMassBalApplied")
    applied = sfc_applied + rec("basalMassBalApplied")
    # MALI's base on the mask before the advection (:571-585), its subtraction by level
    ice, flo = (cm0 & 32) != 0, (cm0 & 4) != 0
    base = np.where(ice & ~flo, rec("groundedBasalMassBal"), 0.0)
    base = np.where(flo, rec("floatingBasalMassBal"), base)
    sub = base.copy()
    for lev in range(drained.shape[1]):
        sub = sub - drained[:, lev]
    return types.SimpleNamespace(
        lnv=lnv,
        dt=dt,
        drained=drained,
        b_mali=b_mali,
        h1=h1,
        calv=calv,
        sfc_applied=sfc_applied,
        applied=applied,
        base=base,
        sub=sub,
    )


def _drained_stages(inp: types.SimpleNamespace) -> types.SimpleNamespace:

    from jaxmali.conservation.mass import continuity_process

    src = (
        pathlib.Path(__file__).resolve().parents[1]
        / "baselines"
        / "banked"
        / "pre_fix"
        / _DRAINED_PRE_FIX
        / "src/jaxmali/conservation/mass.py.txt"
    ).read_text()
    parent: dict = {"__name__": "_pre_drained_mass"}
    exec(compile(src, "<pre-fix mass.py>", "exec"), parent)
    bed = np.full(inp.mesh.n_cells, -1.0e4)  # the bed path; the source is MALI's applied SMB
    kw = dict(
        bed_topography=bed, layer_fractions=inp.frac, layer_velocity_fn=lambda m, s, c, t: s.u_layer
    )
    fixed_stage, pre_stage = (
        cast("Any", continuity_process(**kw)).stage,
        parent["continuity_process"](**kw).stage,
    )
    rho, scyr = inp.cfg.rho_ice, 31536000.0
    return types.SimpleNamespace(fixed_stage=fixed_stage, pre_stage=pre_stage, rho=rho, scyr=scyr)


def _drained_inputs(paths: types.SimpleNamespace) -> types.SimpleNamespace:
    import re

    import netCDF4

    from jaxmali.core.config import config_from_namelist

    grid = os.path.join(paths.case, "landice_grid.nc")
    nml = open(os.path.join(paths.case, "namelist.landice")).read()
    lines = [
        m.group(0)
        for o in ("config_ice_density", "config_thermal_thickness")
        for m in [re.search(rf"^\s*{o}\s*=.*$", nml, re.M)]
        if m
    ]
    cfg = config_from_namelist("\n".join(lines) + "\n")
    assert cfg.thermal_thickness == 1014.55, cfg.thermal_thickness
    mesh = load_mpas_mesh(grid)
    emap = np.asarray(file_edge_map(grid))
    with netCDF4.Dataset(grid) as g:
        frac = np.asarray(g["layerThicknessFractions"][:]).ravel()
    return types.SimpleNamespace(cfg=cfg, mesh=mesh, emap=emap, frac=frac)


def _drained_paths() -> types.SimpleNamespace:
    runs, ref = os.environ.get("JAXMALI_RUNS_DIR"), os.environ.get("JAXMALI_REFERENCE_DIR")
    if not (runs and ref):
        pytest.skip("JAXMALI_RUNS_DIR / JAXMALI_REFERENCE_DIR not set")
    run = os.path.join(runs, *_DRAINED_FIXTURE["run"])
    case = os.path.join(ref, *_DRAINED_FIXTURE["case"])
    start, full = (
        os.path.join(run, f) for f in ("output_state_2000.nc", "output_fullstep_2000.nc")
    )
    if not (os.path.exists(start) and os.path.exists(full) and os.path.isdir(case)):
        pytest.skip(f"the drained-melt fixture ({run}) or its case ({case}) is not staged")
    return types.SimpleNamespace(run=run, case=case, start=start, full=full)


#: MALI's `iceMeltingPointPressureDependence` (`mpas_li_constants.F:71`) and its hold-at-melt test
#: (`mpas_li_thermal.F:2318`)
_PMP_DEPENDENCE, _AT_MELT_K = 7.9e-8, 1.0e-3
