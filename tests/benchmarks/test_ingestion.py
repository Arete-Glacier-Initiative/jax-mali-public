"""Ingestion gates: the forcing files through our readers against the fields MALI ingested.

Ingestion gates: the forcing files through our readers vs the fields MALI itself ingested (its
restart carries them verbatim: every production forcing stream is initial_only), then the melt law
on the ingested forcing vs MALI's own raw per-cell melt field. Law-to-law throughout; globalStats
(which books the applied post-cap value) is never a comparator. Artifacts bank before asserts.
"""

import glob
import os
import pathlib
from collections.abc import Callable
from typing import cast

import jax
import numpy as np
import pytest
import xarray as xr

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.forcing.smb import smb_from_file
from jaxmali.forcing.thermal import ismip6_forcing_from_files
from jaxmali.runtime.records import artifacts_dir

pytestmark = pytest.mark.benchmark

REFERENCE_DIR = os.environ.get("JAXMALI_REFERENCE_DIR")
_HIST = REFERENCE_DIR and os.path.join(REFERENCE_DIR, "production", "hist_08")
#: The AIS 8 km input grid: MALI's input bundle, staged under the data root's `inputs/`, not
#: under the reference tree.
_DATA_DIR = os.environ.get("JAXMALI_DATA", "")
_AIS_GRID = (
    os.path.join(_DATA_DIR, "inputs", "AIS_8to30km_r01_20220906_muCap.nc") if _DATA_DIR else ""
)
_SMB_FILE = "processed_SMB_RACMO2.3p2_ANT27_smb_climatology_1995-2017_smbNeg_over_bareland.nc"
_TF_FILE = "processed_TF_obs_1995-2017_8km_x_60m.nc"
_PARAMS_FILE = "basin_and_coeff_gamma0_DeltaT_quadratic_non_local.nc"


def _hist_or_skip() -> str:
    rst = _HIST and os.path.join(_HIST, "output", "rst.2001-01-01.nc")
    if not (
        rst and os.path.exists(rst) and os.path.exists(os.path.join(cast("str", _HIST), _SMB_FILE))
    ):
        pytest.skip("hist_08 forcing files / restart not staged")
    return rst


def _ais_grid_or_skip() -> str:
    """The production case's mesh, or a skip where it is not staged.

    The production case's mesh, which is staged separately from its outputs, so the one row that
    reads it owes its own guard rather than riding `_hist_or_skip`.

    Returns:
        The grid file.
    """
    if not os.path.exists(_AIS_GRID):
        pytest.skip(
            "AIS grid absent — export JAXMALI_DATA=<data root> (the grid is "
            "$JAXMALI_DATA/inputs/AIS_8to30km_r01_20220906_muCap.nc)"
        )
    return _AIS_GRID


def _bank(name: str, arrays: dict) -> None:
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(os.path.join(art, f"ingestion_{name}.npz"), **arrays)


def test_smb_from_file_bitwise_vs_mali_ingested() -> None:
    """The SMB reader's field is the ``sfcMassBal`` MALI ingested, bitwise.

    The climatology through `smb_from_file` is the sfcMassBal MALI carried — bitwise (the 'file'
    source is a passthrough by MALI's own definition, Registry.xml:134).
    """
    rst = _hist_or_skip()
    ours = smb_from_file(os.path.join(cast("str", _HIST), _SMB_FILE))
    with xr.open_dataset(rst) as ds:
        mali = ds["sfcMassBal"].values.squeeze().astype(np.float64)
    _bank("smb", dict(ours=ours, mali=mali))
    assert ours.shape == mali.shape
    np.testing.assert_array_equal(ours, mali)


def test_the_smb_provider_delivers_m_per_yr_and_the_raw_reader_does_not() -> None:
    """The composition gate: the reader and the unit conversion, together.

    `test_smb_from_file_bitwise_vs_mali_ingested` above asserts the reader is bitwise MALI's
    `sfcMassBal`: correct, and structurally blind to what the caller then does with it. Feeding the
    mass flux (kg m^-2 s^-1) into a source term expecting m ice/yr makes the surface mass balance
    **34,654.9x too small**: at most 2.06 mm over a 260-day step against the correct 71.44 m. The
    wall is unaffected because it is one add, so no timing row could see it either.

    Three asserts, and the second is the one that fires on the defect:

    1. the provider is `smb_ice_equivalent(smb_from_file(...))`, bitwise, so the seam cannot quietly
       do something else;
    2. the provider's field is in a physical m/yr band, and
    3. **the raw reader's field is not**: the negative control, which is what makes (2) evidence
       rather than a restatement. Feeding the raw field in is exactly the defect, and it fails (3)'s
       band by four orders.
    """
    from jaxmali.forcing.smb import smb_ice_equivalent, smb_provider_from_file

    _hist_or_skip()
    path = os.path.join(cast("str", _HIST), _SMB_FILE)
    rho = 910.0
    raw = smb_from_file(path)
    conv = np.asarray(smb_ice_equivalent(raw, rho_ice=rho))
    got = np.asarray(smb_provider_from_file(path, rho_ice=rho)(0.0))
    _bank("smb_units", dict(raw=raw, converted=conv, provider=got))

    np.testing.assert_array_equal(got, conv)

    # A continental SMB field in m/yr: accumulation of order metres, and this
    # file's bare-land ablation sentinel at -100.1140 m/yr. The band is two
    # orders wide on each side of that, so it is a units check and not a fit.
    peak = float(np.abs(got).max())
    assert 1.0 <= peak <= 1.0e4, (
        f"provider peak |SMB| = {peak:.6e} m/yr is not a plausible ice-equivalent "
        "rate — the ingest-and-convert seam is not converting"
    )
    # The negative control: the raw field must fail the same band, or the band
    # cannot distinguish converted from unconverted and this row proves nothing.
    raw_peak = float(np.abs(raw).max())
    assert raw_peak < 1.0, (
        f"raw reader peak = {raw_peak:.6e}; if the raw field already satisfied "
        "the m/yr band this gate could not fail on the units defect it exists for"
    )
    assert peak / raw_peak > 1.0e3, (
        f"conversion factor {peak / raw_peak:.1f} — expected SECONDS_PER_YEAR/rho_ice = 34654.9"
    )


def test_smb_reader_refuses_time_varying(tmp_path: pathlib.Path) -> None:
    """The SMB reader refuses a file of several time records.

    The unimplemented-interpolation guard fires on a multi-record file — synthetic, because no
    staged fixture pairs a time-varying stream with an sfcMassBal field (humboldt's yearly stream is
    151-record but carries face-melt forcings; its SMB rides the initial_only input stream — the
    grid itself, a degenerate passthrough).

    Args:
        tmp_path: A scratch directory.
    """
    import netCDF4

    path = str(tmp_path / "tv_smb.nc")
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("Time", 3)
        ds.createDimension("nCells", 4)
        v = ds.createVariable("sfcMassBal", "f8", ("Time", "nCells"))
        v[:] = 1.0
    with pytest.raises(NotImplementedError, match="time records"):
        smb_from_file(path)


def test_ismip6_forcing_bitwise_vs_mali_ingested() -> None:
    """The ocean forcing reader's five fields are the ones MALI ingested, bitwise.

    The TF + params files through the reader are the five ismip6shelfMelt_* fields MALI carried —
    bitwise; offset is confirmed the untouched Registry default (identically zero), reported as pool
    state, not ingested.
    """
    rst = _hist_or_skip()
    f = ismip6_forcing_from_files(
        os.path.join(cast("str", _HIST), _TF_FILE), os.path.join(cast("str", _HIST), _PARAMS_FILE)
    )
    with xr.open_dataset(rst) as ds:
        mali = {
            "tf_3d": ds["ismip6shelfMelt_3dThermalForcing"].values.squeeze().astype(np.float64),
            "z_ocean": ds["ismip6shelfMelt_zOcean"].values.squeeze().astype(np.float64),
            "basin": ds["ismip6shelfMelt_basin"].values.squeeze().astype(np.float64),
            "gamma0": ds["ismip6shelfMelt_gamma0"].values.squeeze().astype(np.float64),
            "delta_t": ds["ismip6shelfMelt_deltaT"].values.squeeze().astype(np.float64),
        }
        offset = ds["ismip6shelfMelt_offset"].values.squeeze()
    _bank("tf", {f"ours_{k}": v for k, v in f.items()} | {f"mali_{k}": v for k, v in mali.items()})
    for k in mali:
        np.testing.assert_array_equal(f[k], mali[k], err_msg=k)
    assert float(np.abs(offset).max()) == 0.0, "offset is expected pool-default zero in hist"


def _melt_ours_and_malis(rst: str) -> tuple[np.ndarray, np.ndarray]:
    """The melt law on the ingested forcing, and MALI's own per-cell melt, both in kg m-2 s-1.

    Args:
        rst: MALI's restart, which carries the state and MALI's melt.

    Returns:
        Our melt and MALI's, per cell.
    """
    from jaxmali.core.config import config_from_namelist
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.parameterizations.melt import ismip6_basal_melt

    cfg = config_from_namelist(open(os.path.join(cast("str", _HIST), "namelist.landice")).read())
    mesh = load_mpas_mesh(_AIS_GRID)
    f = ismip6_forcing_from_files(
        os.path.join(cast("str", _HIST), _TF_FILE), os.path.join(cast("str", _HIST), _PARAMS_FILE)
    )
    with xr.open_dataset(rst) as ds:
        h = ds["thickness"].values.squeeze().astype(np.float64)
        bed = ds["bedTopography"].values.squeeze().astype(np.float64)
        mali = ds["floatingBasalMassBal"].values.squeeze().astype(np.float64)  # kg m-2 s-1
    melt_myr = ismip6_basal_melt(
        jnp.asarray(h),
        jnp.asarray(bed),
        mesh=mesh,
        tf_3d=jnp.asarray(np.ascontiguousarray(f["tf_3d"].T)),  # law layout (L, C)
        z_ocean=jnp.asarray(f["z_ocean"]),
        basin=jnp.asarray(f["basin"].astype(np.int32)),
        delta_t=jnp.asarray(f["delta_t"]),
        gamma0=cast("float", jnp.asarray(f["gamma0"])),
        offset=jnp.asarray(np.zeros(mesh.n_cells)),
        n_basins=int(f["basin"].max()) + 1,
        rho_ice=cfg.rho_ice,
        rho_ocean=cfg.rho_ocean,
        sea_level=cfg.sea_level,
    )
    ours = np.asarray(melt_myr) * cfg.rho_ice / SECONDS_PER_YEAR  # -> kg m-2 s-1
    return ours, mali


def test_melt_wiring_provisional_vs_mali_raw_field() -> None:
    """The melt law's wiring to the ingested forcing, held provisionally against MALI's own field.

    Two claims, separated: (1) ingestion of the five ismip6shelfMelt_* fields is bitwise (the row
    above). (2) The ingestion-into-law wiring is gated here provisionally: the fixture's restart
    pairs the previous step's melt with step-end thickness, so at this envelope (median rel 5.9e-4)
    the row cannot separate the state offset from a small wiring error; it discriminates only the
    O(1) failure classes (transposed TF, wrong basin indexing, unit slips). The 31 margin-mask flips
    are its coverage number. The clean gate (same-step state and raw field) is staged, not
    substituted. The law is held by its own same-step fixture in ``test_vs_mali.py`` (2.796e-16),
    which does not carry what feeds it: that is exactly this row's provisional scope.
    """
    rst = _hist_or_skip()
    _ais_grid_or_skip()
    ours, mali = _melt_ours_and_malis(rst)
    _bank("melt_law", dict(ours=ours, mali=mali))
    # What this row gates: the ingestion-into-law wiring at production scale: a transposed TF, wrong
    # basin indexing, or a unit slip each produce O(1) garbage and fail the envelopes below. What it
    # does not gate: the law's bitwise agreement, which stands on its same-step 2 km fixture in
    # `test_vs_mali.py` (2.796e-16). The restart's floatingBasalMassBal is the previous step's melt
    # (computed at step-start state) against the file's step-end thickness, so a per-mille
    # state-offset residual and ~31 active-mask margin flips are inherent to this fixture (median
    # rel 5.9e-4 on shared support, 31/27k mask disagreements). The same-step row needs a stepped
    # run or a raw-field output stream, and is not substituted.
    zo, zm = ours == 0.0, mali == 0.0
    both = ~zo & ~zm
    n_support = int(both.sum())
    n_mask_flip = int((zo != zm).sum())
    rel = np.abs(ours[both] - mali[both]) / np.maximum(np.abs(mali[both]), 1e-30)
    med = float(np.median(rel))
    print(
        f"\nmelt wiring: {n_support} shared melting cells, {n_mask_flip} mask flips, "
        f"median rel {med:.3e}"
    )
    assert n_support > 20000, "no substantive shelf melt in the fixture — the row is vacuous"
    assert n_mask_flip <= 50, (
        f"{n_mask_flip} active-mask disagreements — beyond the state-offset class"
    )
    assert med <= 1e-2, f"median rel {med:.3e} — wiring-error class, not state-offset class"


def test_forcing_time_axis_is_static() -> None:
    """The production forcing has no time axis: both streams are read once, from one record.

    The time-axis assertion the one-instant rows cannot make: a bitwise compare against rst.2001
    passes identically whether the source is a static field or record 0 of a series, and
    config_smb_source='file' says where SMB comes from, not whether it varies: the axis lives in the
    streams file and the forcing file's structure. ismip6_smb / ismip6_TF are dedicated input
    streams (not the main input), explicitly initial_only; both files carry Time=1 with no xtime
    variable (MPAS record lookup is impossible without it). The physics: the ISMIP6-AIS protocol's
    hist/ctrl force with the 1995-2017 climatology, and time-varying anomalies enter in the
    projection experiments (expAE05, staged beside hist); yearly forcing (a 151-record stream) is
    the live contrast. If a re-staged fixture ever carries a series, this row fails loudly and the
    time-interpolation gap reopens with the fixture specifying it.
    """
    _hist_or_skip()
    import re

    import netCDF4

    streams = open(os.path.join(cast("str", _HIST), "streams.landice")).read()
    for stream, fname, var in (
        ("ismip6_smb", _SMB_FILE, "sfcMassBal"),
        ("ismip6_TF", _TF_FILE, "ismip6shelfMelt_3dThermalForcing"),
    ):
        m = re.search(rf'<stream name="{stream}"(.*?)>', streams, re.S)
        assert m, f"stream {stream} missing from the run's streams file"
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
        assert attrs.get("input_interval") == "initial_only", (
            f"{stream}: input_interval={attrs.get('input_interval')!r} — the forcing "
            "is TIME-VARYING; the static-ingestion premise broke (reopen the gap)"
        )
        assert os.path.basename(attrs.get("filename_template", "")) == fname, (
            f"{stream} reads {attrs.get('filename_template')!r}, gate expects {fname}"
        )
        with netCDF4.Dataset(os.path.join(cast("str", _HIST), fname)) as ds:
            n_time = ds.dimensions["Time"].size if "Time" in ds.dimensions else 1
            assert n_time == 1, f"{fname}: {n_time} records — a series, not a climatology"
            assert "xtime" not in ds.variables, (
                f"{fname} carries xtime — a time axis exists; the static premise broke"
            )
        assert var in netCDF4.Dataset(os.path.join(cast("str", _HIST), fname)).variables


def test_time_varying_series_matches_mali_rule() -> None:
    """A time-varying forcing series is read by MALI's rule, end to end.

    End-to-end time-varying forcing on humboldt's 151-record forcing stream (1950-2100 annual,
    noleap): field_series_from_file + piecewise_constant_smb vs MALI's rule computed independently
    from the raw records (latest record <= t, hold after the last — mpas_li_core.F:492-500 +
    mpas_io_streams.F:284-291). Validated on ismip6Runoff — no staged bundle carries a time-varying
    sfcMassBal stream (humboldt's SMB rides the initial_only input), so the mechanism is validated
    variable-agnostically and the SMB wiring is the identical reader + provider; stated, not
    inferred. Coverage proved first: the probed records must genuinely differ, so a reader that
    ignores the time axis (record 0 always) fails the late probes — the failure the one-instant SMB
    gate structurally cannot produce.
    """
    if not REFERENCE_DIR:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    hits = glob.glob(
        os.path.join(
            REFERENCE_DIR, "jaxmali-reference", "*", "templates", "humboldt-3km", "Humboldt_*.nc"
        )
    )
    if not hits:
        pytest.skip("humboldt template forcing file not staged")
    import jax.numpy as jnp

    from jaxmali.forcing.smb import field_series_from_file, piecewise_constant_smb

    times, values = field_series_from_file(hits[0], "ismip6Runoff")
    assert times.shape[0] == 151 and values.shape[0] == 151
    provider = piecewise_constant_smb(jnp.asarray(times), jnp.asarray(values))

    # The probes: both endpoints, an exact record, and between-record points.
    probes = [
        (times[0], 0, "first record, exact"),
        (times[73], 73, "mid record, exact"),
        (times[73] + 0.5, 73, "between records: LATEST_BEFORE holds"),
        (times[149] + 0.999, 149, "just before the last record"),
        (times[150], 150, "last record, exact"),
        (times[150] + 25.0, 150, "after the last record: hold"),
    ]
    # Coverage: the discriminating records differ from record 0, so an
    # axis-ignoring reader cannot pass — proved before the clean rows.
    for _, idx, _ in probes:
        if idx > 0:
            assert not np.array_equal(values[idx], values[0]), (
                f"record {idx} equals record 0 — the probe cannot discriminate"
            )
    rows = []
    for t_probe, idx, why in probes:
        ours = np.asarray(provider(jnp.asarray(t_probe)))
        rows.append(
            dict(
                t=float(t_probe),
                idx=idx,
                why=why,
                max_abs_diff=float(np.abs(ours - values[idx]).max()),
            )
        )
        np.testing.assert_array_equal(ours, values[idx], err_msg=why)
    _bank("time_varying_series", dict(times=times, probes=np.asarray([r["t"] for r in rows])))
    # Before-first is our stated convention (hold first; MALI holds the
    # init-read field — equivalent for runs starting at/after record 1).
    early = np.asarray(provider(jnp.asarray(times[0] - 10.0)))
    np.testing.assert_array_equal(early, values[0])


def test_series_reader_and_static_reader_are_consistent() -> None:
    """The series reader refuses the production files, and the static reader still reads them.

    hist must not regress: its forcing files are Time=1 with no xtime — the series reader refuses
    them (no seekable axis, MALI's own record-0 warning path refused loudly) and the static reader
    remains the hist path, bitwise against rst.2001 (the standing row above).
    """
    _hist_or_skip()
    from jaxmali.forcing.smb import field_series_from_file

    with pytest.raises(NotImplementedError, match="xtime"):
        field_series_from_file(os.path.join(cast("str", _HIST), _SMB_FILE), "sfcMassBal")


# ---------------------------------------------------------------------------
# The input-field reader: the composer's data arguments have producers, and the buildable claim runs
# From files alone.
# ---------------------------------------------------------------------------


def test_the_composed_model_builds_and_steps_from_the_bundles_files_alone(
    suite_bundle: Callable[[str], str],
) -> None:
    """The composed model builds and steps from a bundle's files alone.

    mismip8km, files only — namelist -> Config, grid -> mesh + fields
    (`solver/mali/input.model_inputs`), sfcMassBal -> the forcing provider — composed by
    `compose_from_config` and stepped twice under `model.forward` with a prescribed velocity
    (composition and data plumbing are the claim; the FO-in-the-loop trajectory is
    `test_fo_transient.py`'s). The deck sets apply_calving_mask, so the mask process rides and its
    mask comes from the file — the field that had no producer in src/ until this commit.

    Args:
        suite_bundle: The bundle resolver.
    """
    from jaxmali.core.config import config_from_namelist
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.forcing.smb import smb_ice_equivalent
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.model import compose_from_config, forward
    from jaxmali.solver.base import velocity_process
    from jaxmali.solver.mali.input import model_inputs

    root = suite_bundle("assemblytruth_mismip8km")
    grid = os.path.join(root, "landice_grid.nc")
    with open(os.path.join(root, "namelist.landice")) as f:
        cfg = config_from_namelist(f.read())
    mesh = load_mpas_mesh(grid)
    inp = model_inputs(grid, cfg)

    assert cfg.apply_calving_mask and inp.calving_mask is not None
    assert inp.calving_mask.shape == (mesh.n_cells,) and inp.calving_mask.dtype == bool
    assert inp.bed_topography.shape == (mesh.n_cells,)

    smb = jnp.asarray(smb_ice_equivalent(smb_from_file(grid), rho_ice=cfg.rho_ice))
    procs = compose_from_config(
        mesh,
        cfg,
        solver=velocity_process(lambda m, s, c: jnp.zeros(m.n_edges)),
        bed_topography=inp.bed_topography,
        smb_fn=lambda t: smb,
        calving_mask=inp.calving_mask,
    )
    names = [p.__qualname__.split(".")[0] for p in procs]
    assert names == ["velocity_process", "continuity_process", "calving_mask_process"], names

    # Engagement needs an injected state (the fixture cannot fail on its own): the deck's 20 masked
    # cells are ice-free at t0 (the mask guards against advance past the front), so nothing calves
    # from the file state and a pass would prove only that the plumbing didn't crash. One masked
    # deep-bed cell is given floating ice; the injection is asserted to land.
    h0 = np.asarray(inp.thickness).copy()
    probe = int(np.flatnonzero(np.asarray(inp.calving_mask) & (inp.bed_topography < -500.0))[0])
    assert h0[probe] == 0.0
    h0[probe] = 300.0  # floats at bed -720 (flotation thickness ~813 m)
    state0 = ModelState(H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges))
    # the deck sets config_adaptive_timestep = .true., so forward() demands the
    # adaptive mode — honoured rather than overridden (a zero prescribed
    # velocity proposes the capped dt, one step per force interval).
    traj = forward(mesh, cfg, state0, Controls(), procs, n_intervals=2, steps_per_interval=1)
    h1 = np.asarray(traj.state.H)
    assert np.isfinite(h1).all() and (h1 >= 0.0).all()
    # the mask process engaged from the file's own field: a cell under the
    # mask that is floating calves entirely (mpas_li_calving.F:mask_calving —
    # the first draft of this row had the semantics inverted, and the
    # process's own docstring settled it). li_calve_ice runs at cold init, so
    # the injected floating masked probe must be gone in the final state.
    assert h1[probe] == 0.0, "mask calving did not engage from the file's mask"


def test_model_inputs_refuses_a_missing_demanded_field(tmp_path: pathlib.Path) -> None:
    """The input reader refuses a grid that lacks a field the configuration demands.

    The reader's contract is the composer's one level down: a field the config demands that the file
    lacks raises naming both — asserted on a doctored grid that genuinely lacks calvingMask (the
    injection is the file's own contents, so it cannot silently not-apply).

    Args:
        tmp_path: A scratch directory.
    """
    import netCDF4

    from jaxmali.core.config import config_from_namelist
    from jaxmali.solver.mali.input import model_inputs

    p = os.path.join(str(tmp_path), "grid.nc")
    with netCDF4.Dataset(p, "w") as g:
        g.createDimension("nCells", 4)
        g.createDimension("nVertLevels", 2)
        for name, dims in [("bedTopography", ("nCells",)), ("thickness", ("nCells",))]:
            g.createVariable(name, "f8", dims)[:] = 0.0
        g.createVariable("layerThicknessFractions", "f8", ("nVertLevels",))[:] = 0.5
    with netCDF4.Dataset(p) as g:
        assert "calvingMask" not in g.variables  # the injection landed
    cfg = config_from_namelist(
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
        "config_flowLawExponent = 3.0\nconfig_apply_calving_mask = .true.\n"
    )
    with pytest.raises(NotImplementedError) as exc:
        model_inputs(p, cfg)
    assert "calvingMask" in str(exc.value) and "config_apply_calving_mask" in str(exc.value)


def test_the_init_time_removal_matches_MALIs_OWN_record_0() -> None:
    """MALI's init-time removal, against MALI's own record 0.

    MALI's cold init runs `li_calve_ice` with dt forced to 0 (`mpas_li_core.F:820-843`), so its
    record-0 thickness differs from `landice_grid.nc` by exactly the cells that pass removed at
    init. On the production case, 0 solves, MALI zeroes {24518, 45023, 51390, 79358}, and cell 51390
    (152.742 m) is the single largest carrier of a run's max |ΔH| against MALI if it is kept.

    The mechanism: phase 2 of the island removal keeps an island whose dynamic neighbours are all in
    its connected list (`mpas_li_calving.F:1172-1210`: *"check that all the dynamic neighbors of the
    cells in the list are also in the list"*). MALI's dynamic-ice bit is the full `mpas_li_mask.F`
    rule, including the 0.95x margin demotion, which `extent.mali_masks` reproduces and gates. A
    bare thickness test (``h > config.dynamic_thickness``) is a strict superset: at production's
    state0 it yields **66,548** dynamic cells against `mali_masks`' **66,073**, **475 extra, 0
    missing**. Those 475 sit outside the island's connected list and fail phase 2's closure test, so
    the island is judged dynamically connected and kept, and the bare test removes {45023} alone.

    The structure the row holds: both of `front`'s kernels route through one accessor,
    `front_geometry.dynamic_bit`. `front_masks` is a declared threshold kernel whose smooth twin
    `front_fractions` reduces to it exactly (`extent.dynamic_fraction` carries both stages at any
    width), so the hard half cannot change alone without breaking
    `test_every_declared_variants_default_is_BITWISE_the_pre_variant_model`.

    The demotion needs grid adjacency and the `Mesh` pytree does not carry it, so
    `front_processes_from_config` refuses without `mask_adjacency` rather than running the superset
    silently: refusal by option name, the same contract the missing calving mask and the missing
    restore target have.
    """
    import netCDF4

    from jaxmali.core.config import config_from_namelist
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.io import load_mpas_mesh
    from jaxmali.parameterizations.extent import load_mask_adjacency
    from jaxmali.parameterizations.front import (
        front_processes_from_config,
        li_calve_ice_sequence,
    )
    from jaxmali.reference import named_config_modes
    from jaxmali.solver.mali.input import model_inputs

    if not (_HIST and os.path.exists(os.path.join(_HIST, "landice_grid.nc"))):
        pytest.skip("environment: hist_08 not staged — needs JAXMALI_REFERENCE_DIR")
    rec0 = os.path.join(_HIST, "output", "output_state_2000.nc")
    if not os.path.exists(rec0):
        pytest.skip("environment: MALI's own hist_08 output_state_2000.nc not staged")

    grid = os.path.join(_HIST, "landice_grid.nc")
    with open(os.path.join(_HIST, "namelist.landice")) as f:
        # The modes are MALI's, named — not the resolver's defaults. The first version of this row
        # omitted `fo_modes` and got `front_maintenance_smoothing='derived'`, i.e. the smooth
        # variant: the three target cells came out at 0.35 / 0.38 / 2.70 m instead of 0.0 and 8,518
        # cells moved fractionally. A fidelity row against MALI's own record 0 must run MALI's own
        # configuration, and `--config mali` is exactly what the production driver passes.
        cfg = config_from_namelist(f.read(), fo_modes=named_config_modes("mali"))
    assert cfg.front_maintenance_smoothing == "none", (
        f"front_maintenance_smoothing resolved to {cfg.front_maintenance_smoothing!r} "
        "— this row would be measuring the DECLARED VARIANT against MALI"
    )
    mesh = load_mpas_mesh(grid)
    inp = model_inputs(grid, cfg)
    h_file = np.asarray(inp.thickness)
    with netCDF4.Dataset(rec0) as ds:
        h_mali = np.asarray(ds["thickness"][0])

    # ---- the target, derived from MALI'S own files, never transcribed -------
    # A constant copied out of an inspection is a second copy of a measured array: the four cell ids
    # in this row's docstring are documentation, and the assert compares against the set computed
    # here from `landice_grid.nc` and MALI's record 0.
    mali_removed = set(np.flatnonzero((h_file > 0.0) & (h_mali == 0.0)).tolist())
    assert mali_removed == {24518, 45023, 51390, 79358}, (
        f"MALI's own init removal is {sorted(mali_removed)}, not the set this row "
        "was written against — the reference moved and the target is stale"
    )
    # Coverage: the largest retained cell is what the whole trajectory's max |dH|
    # rides on, so assert it is genuinely large. A 1 cm cell would make this row
    # pass while proving nothing.
    assert h_file[51390] > 100.0, (
        f"cell 51390 carries only {h_file[51390]:.3f} m in the grid file — this "
        "fixture no longer contains the divergence the row exists for"
    )

    # ---- our own init-time removal, through the production composer ---------
    # `li_calve_ice` runs at cold init with dt forced to 0 (`mpas_li_core.F:820-843`),
    # which is what `applies_at_init` reproduces — so this applies exactly the
    # True-flagged front processes to state0, in MALI's own order.
    procs = front_processes_from_config(
        cfg,
        bed_topography=inp.bed_topography,
        calving_mask=inp.calving_mask,
        initial_thickness=h_file,
        mask_adjacency=load_mask_adjacency(grid),
    )
    # `li_calve_ice_sequence` takes the mask/islands/icebergs family only — restore
    # is integrator-side, has no position, and declares applies_at_init False.
    ordered = li_calve_ice_sequence(
        *[p for p in procs if getattr(p, "li_calve_ice_position", None) is not None]
    )
    state = ModelState(H=jnp.asarray(h_file), u_edge=jnp.zeros(mesh.n_edges))
    applied = 0
    for proc in ordered:
        if getattr(proc, "applies_at_init", False):
            state = proc(mesh, cfg, state, None, 0.0, 0.0)
            applied += 1
    assert applied >= 2, (
        f"only {applied} front processes declare applies_at_init on hist_08's "
        "namelist — the init-time path this row measures is not being exercised"
    )
    ours = set(np.flatnonzero((h_file > 0.0) & (np.asarray(state.H) == 0.0)).tolist())

    _bank(
        "init_removal_vs_mali_record0",
        {
            "h_file": h_file,
            "h_mali": h_mali,
            "h_ours": np.asarray(state.H),
            "mali_removed": np.array(sorted(mali_removed)),
            "ours_removed": np.array(sorted(ours)),
        },
    )
    assert ours == mali_removed, (
        f"init-time removal disagrees with MALI's record 0: we removed {sorted(ours)}, "
        f"MALI removed {sorted(mali_removed)}; missed {sorted(mali_removed - ours)}, "
        f"extra {sorted(ours - mali_removed)}"
    )
