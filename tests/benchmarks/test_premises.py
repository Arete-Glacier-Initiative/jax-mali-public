"""Premise pins.

Every absent-by-decision physics item rests on a config premise: production runs no calving law,
face melt is off, references were harvested at fixed dt equal to ours. These tests read the real
configs (the production case's as-run namelist and deck; every stepped bundle's namelist), so a
drifting reference or a future production config fails the deferral loudly instead of silently
reactivating a demoted item.

Staging: the three config files are the production reference's as-run configuration, staged under
``$JAXMALI_REFERENCE_DIR/production/hist_08/``.
"""

import glob
import os
import re
from typing import TYPE_CHECKING

import pytest

from jaxmali.core.coverage import check_coverage
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    import numpy as np

pytestmark = pytest.mark.benchmark

REFERENCE_DIR = os.environ.get("JAXMALI_REFERENCE_DIR")

# One year at fixed dt, the value every stepped gate uses (dt=1.0). The
# calendar must be noleap for '0001-00-00' to equal our SECONDS_PER_YEAR.
_ONE_YEAR = "0001-00-00_00:00:00"

# Every bundle a stepped or record-aligned gate consumes -> the dt (years)
# that gate steps with. A new coupled gate adds its bundle here; the
# completeness cross-check below fails if a *transient* bundle appears in the
# reference tree without a row.
_STEPPED_BUNDLES = {
    "dome_2000m_fo_smoke_test_longrun": 1.0,  # dome 50 yr
    "mismipplus_8000m_transient10y_gl": 1.0,  # transport
    "mismipplus_2000m_transient10y_gl": 1.0,  # forward/GL transport
    "mismipplus_8000m_restore10y_gl": 1.0,  # restore flux + coupled
    "mismipplus_8000m_removalberg10y_gl": 1.0,  # berg removal
    "mismipplus_8000m_removalislet10y_gl": 1.0,  # islet removal
    "mismipplus_2000m_bmbmismip10y_gl": 1.0,  # BMB coupled
    "mismipplus_2000m_bmbismip6_10y_gl": 1.0,  # BMB law (record-aligned)
}


def _raw(text: str, key: str) -> str | None:
    m = re.search(rf"{key}\s*=\s*(\S+)", text)
    return None if m is None else m.group(1).strip("'\"")


@pytest.fixture(scope="module")
def hist08() -> str:
    """The production case's as-run configuration directory; the row skips where it is not staged.

    Returns:
        The directory.
    """
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    d = os.path.join(REFERENCE_DIR, "production", "hist_08")
    if not os.path.exists(os.path.join(d, "namelist.landice")):
        pytest.skip(f"hist_08 as-run config not staged under {d} (see module docstring)")
    return d


def test_hist08_deferral_premises_pinned(hist08: str) -> None:
    """The premise behind every deferral to production being off, read from its own namelist.

    The premise behind every 'production is off' deferral, read from the file it is a claim about. A
    value change here is not a test failure to patch — it is the deferred item reactivating.

    Args:
        hist08: The production case's as-run configuration directory.
    """
    text = open(os.path.join(hist08, "namelist.landice")).read()
    pins = {
        # calving rate laws: deferred because production runs none.
        "config_calving": "none",
        # Production maintains the front by restore (modelled), not the mask.
        "config_apply_calving_mask": ".false.",
        "config_restore_calving_front": ".true.",
        "config_restore_calving_front_prevent_retreat": ".false.",
        # face melt: closed because production is off.
        "config_front_mass_bal_grounded": "none",
        "config_uniform_face_melt_rate": "0.0",
        # the law we gate is the production law.
        "config_basal_mass_bal_float": "ismip6",
        # Hydrology: the N closure is ungated because nothing enables it.
        "config_ocean_connection_N": ".false.",
        # Transport/time contract (value-constrained in Config).
        "config_thickness_advection": "fo",
        "config_tracer_advection": "fo",
        "config_time_integration": "forward_euler",
        "config_restore_thickness_after_advection": ".false.",
        "config_calendar_type": "noleap",
        # the thermal solver runs in production (temperature is not a frozen field there), and
        # flowParamA_calculation is 'constant', which the deck read below shows is not what decides
        # the rheology.
        "config_thermal_solver": "temperature",
        "config_flowParamA_calculation": "constant",
    }
    wrong = {k: (_raw(text, k), want) for k, want in pins.items() if _raw(text, k) != want}
    assert not wrong, f"hist_08 premise drift (got, pinned): {wrong}"
    # production itself steps adaptively (~260 d CFL): the fixed-dt decision rests on fixed-dt
    # Harvests, never on production being fixed-dt.
    assert _raw(text, "config_adaptive_timestep") == ".true."


def test_hist08_deck_has_no_viscosity_sublist(hist08: str) -> None:
    """The temperature-coupling premise: the production deck has no viscosity sublist.

    The temperature-coupling premise: with no LandIce Viscosity sublist in the deck, Albany's
    interface defaults to Temperature Based (PB1982 on the passed temperature) regardless of
    config_flowParamA_calculation, so production velocity responds to temperature. If this deck ever
    grows a Viscosity sublist, the temperature coupling story must be re-derived, not assumed.

    Args:
        hist08: The production case's as-run configuration directory.
    """
    deck = open(os.path.join(hist08, "albany_input.yaml")).read()
    assert "Viscosity" not in deck, (
        "hist_08's deck now has a Viscosity sublist — the Temperature-Based "
        "default premise no longer holds; re-derive the coupling"
    )


def test_hist08_namelist_passes_the_coverage_contract(hist08: str) -> None:
    """The configuration contract holds on the production namelist.

    The config contract executed against the production namelist: every option the production case
    sets is supported, value-constrained to a gated value, or explicitly ignored with a reason. A
    new production option lands here first.

    Args:
        hist08: The production case's as-run configuration directory.
    """
    check_coverage(open(os.path.join(hist08, "namelist.landice")).read())


def _bundle_namelists() -> dict[str, str]:
    if REFERENCE_DIR is None:
        return {}
    out = {}
    for name in _STEPPED_BUNDLES:
        hits = sorted(
            glob.glob(os.path.join(REFERENCE_DIR, "jaxmali-reference", "*", "bundles", name))
        )
        if not hits:
            continue
        nls = glob.glob(os.path.join(hits[-1], "**", "namelist.landice"), recursive=True)
        assert nls, f"{name} staged without a namelist"
        out[name] = open(sorted(nls)[0]).read()
    return out


def test_stepped_fixtures_ran_fixed_dt_equal_to_ours() -> None:
    """The fixed-dt premise: every stepped fixture ran at our fixed dt, on the noleap calendar.

    The fixed-DT premise: dt-parity with MALI is achieved by fixed-dt harvests, so every reference a
    stepped gate compares against must have run adaptive off at exactly the dt our gate steps with,
    on the noleap calendar (else '0001-00-00' is not our SECONDS_PER_YEAR). An adaptive or
    different-dt bundle makes that gate apples-to-oranges.
    """
    staged = _bundle_namelists()
    if not staged:
        pytest.skip("no stepped bundles staged")
    bad = {}
    for name, text in staged.items():
        dt_years = _STEPPED_BUNDLES[name]
        assert dt_years == 1.0, "extend the dt string mapping for non-1yr gates"
        problems = []
        if _raw(text, "config_adaptive_timestep") != ".false.":
            problems.append("adaptive dt")
        if _raw(text, "config_dt") != _ONE_YEAR:
            problems.append(f"dt={_raw(text, 'config_dt')}")
        if _raw(text, "config_calendar_type") != "noleap":
            problems.append(f"calendar={_raw(text, 'config_calendar_type')}")
        if problems:
            bad[name] = problems
    assert not bad, f"stepped bundles violating dt parity: {bad}"


def test_stepped_fixtures_transport_premises() -> None:
    """The transport premises every stepped comparison rests on hold on each bundle.

    The transport premises every stepped comparison rests on, per bundle: first-order upwind
    thickness advection (ours), forward Euler (ours), no post-advection thickness restore, and an
    inert thermal/tracer path (tracer_advection 'none' + thermal 'none'), so temperature cannot feed
    back on the reference's (H, u) while our loop holds it fixed.
    """
    staged = _bundle_namelists()
    if not staged:
        pytest.skip("no stepped bundles staged")
    pins = {
        "config_thickness_advection": "fo",
        "config_tracer_advection": "none",
        "config_time_integration": "forward_euler",
        "config_restore_thickness_after_advection": ".false.",
        "config_thermal_solver": "none",
    }
    bad = {
        f"{name}:{k}": got
        for name, text in staged.items()
        for k, want in pins.items()
        if (got := _raw(text, k)) != want
    }
    assert not bad, f"stepped-bundle transport premise drift: {bad}"


# ---- transport at shear: absent by decision, the premise pinned -------------

# Transport-relevant mixed-sign fraction (edges whose layer-midpoint velocities change sign and
# whose max layer speed exceeds 1 m/yr) is 0.000000 on every staged bundle, and the sigma-weighted
# reversed-moment share (the size of the term our depth-averaged step neglects, relative to total
# velocity moment) tops out at 1.374e-5 (dome longrun) / <=6e-8 (every MISMIP+ bundle). Bounds are
# 10x. Compass sweep: the landice suite's real-geometry groups (antarctica, greenland, thwaites,
# crane, humboldt, kangerlussuaq, koge_bugt_s, isunnguata_sermia) are the only depth-reversal
# candidates; humboldt (real sheared outlet) probed 0.0008 strict-count / zero transport-relevant,
# FO + power-law sliding yields depth-monotone profiles, and no compass case is documented to
# produce extrusion flow. The production outputs carry no layered velocity (xvelmean only): the
# AIS-scale fraction is unmeasurable from production output; that limitation is part of this record,
# not evidence of smallness there.
_MOMENT_SHARE_BOUNDS = {"dome_2000m_fo_smoke_test_longrun": 1.4e-4}
_MOMENT_SHARE_DEFAULT = 1.0e-6
_TRANSPORT_FLOOR_M_S = 1.0 / 31536000.0  # 1 m/yr


def _reversal_metrics(v: "np.ndarray", sigma: "np.ndarray") -> tuple[float, float]:
    """Where an edge's layer velocities change sign, and the reversed share of its moment.

    Args:
        v: Each record's edge velocities at the layer interfaces.
        sigma: The layers' thickness fractions.

    Returns:
        The largest fraction of fast edges with mixed signs, over records, and the largest share of
        the velocity moment that runs against its edge's majority.
    """
    import numpy as np

    mid = 0.5 * (v[..., :-1] + v[..., 1:])  # layer midpoints, MALI's own averaging
    fast = np.abs(mid).max(axis=2) > _TRANSPORT_FLOOR_M_S
    mixed = (mid.max(axis=2) > 0) & (mid.min(axis=2) < 0) & fast
    frac = float((mixed.sum(axis=1) / np.maximum(fast.sum(axis=1), 1)).max())
    mom = sigma[None, None, :] * mid
    minority = np.minimum(np.clip(mom, 0, None).sum(axis=2), np.clip(-mom, 0, None).sum(axis=2))
    denom = np.maximum(np.abs(mom).sum(axis=2).sum(axis=1), 1e-300)
    share = float((minority.sum(axis=1) / denom).max())
    return frac, share


def test_no_staged_bundle_has_transport_relevant_depth_reversal() -> None:
    """No staged bundle has transport-relevant flow that reverses with depth.

    The transport-at-shear premise: our depth-averaged upwind equals MALI's per-layer upwind
    wherever columns are same-sign (the identity, unit-tested in test_continuity.py) — so the
    deferral holds exactly as long as no gated fixture develops transport-relevant depth-reversing
    flow. A future sheared fixture fails here, loudly, and per-layer transport becomes an
    implementation item.
    """
    import xarray as xr

    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    bundles = sorted(
        glob.glob(os.path.join(REFERENCE_DIR, "jaxmali-reference", "*", "bundles", "*"))
    )
    metrics, bad = {}, {}
    for bdir in bundles:
        name = os.path.basename(bdir)
        outs = glob.glob(os.path.join(bdir, "**", "output.nc"), recursive=True)
        grids = glob.glob(os.path.join(bdir, "**", "landice_grid.nc"), recursive=True)
        if not outs or not grids:
            continue
        with xr.open_dataset(grids[0]) as g:
            sigma = g["layerThicknessFractions"].values.squeeze()
        with xr.open_dataset(outs[0]) as ds:
            if "normalVelocity" not in ds:
                continue
            v = ds["normalVelocity"].values
        frac, share = _reversal_metrics(v, sigma)
        metrics[name] = (frac, share)
        bound = _MOMENT_SHARE_BOUNDS.get(name, _MOMENT_SHARE_DEFAULT)
        if frac > 0.0 or share > bound:
            bad[name] = f"fast-mixed {frac:.6f}, moment share {share:.3e} (bound {bound:.1e})"

    if not metrics:
        pytest.skip("no bundles with normalVelocity staged")
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    import json

    dump = {k: {"fast_mixed_frac": a, "moment_share": b} for k, (a, b) in metrics.items()}
    with open(os.path.join(art_dir, "m7e_mixed_sign_metrics.json"), "w") as f:
        json.dump(dump, f, indent=1)
    assert not bad, (
        f"transport-relevant depth reversal appeared: {bad} — the per-layer transport "
        "deferral's premise no longer holds; per-layer transport becomes an implementation item"
    )


def test_dt_is_admissible_under_malis_cfl_on_every_stepped_bundle() -> None:
    """Our fixed dt is admissible under MALI's CFL criterion on every stepped bundle.

    CFL admissibility as a number per fixture (replaces the one-off c2 probe): MALI's own criterion
    — min over edges and layers of 0.5*dcEdge/|layerNormalVelocity|, midpoint-averaged exactly as
    mpas_li_advection.F:1928-1938 — evaluated on each stepped bundle's own velocity records must
    admit the dt=1yr our gates step with. Computed over all edges (a superset of MALI's dynamic-edge
    restriction, so the bound here is at least as tight). At fixed dt MALI hard-errors on violation
    (fe_rk.F:988-994); the reference runs completed, so this should hold — asserting it keeps a
    faster future fixture from silently stepping outside its own reference's stability region.
    """
    import json

    import numpy as np
    import xarray as xr

    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    scyr = 31536000.0
    limits = {}
    for name in _STEPPED_BUNDLES:
        hits = sorted(
            glob.glob(os.path.join(REFERENCE_DIR, "jaxmali-reference", "*", "bundles", name))
        )
        if not hits:
            continue
        outs = glob.glob(os.path.join(hits[-1], "**", "output.nc"), recursive=True)
        grids = glob.glob(os.path.join(hits[-1], "**", "landice_grid.nc"), recursive=True)
        if not outs or not grids:
            continue
        with xr.open_dataset(grids[0]) as g:
            dc = g["dcEdge"].values
        with xr.open_dataset(outs[0]) as ds:
            if "normalVelocity" not in ds:
                continue
            v = ds["normalVelocity"].values  # (T, E, interfaces), m/s
        mid = np.abs(0.5 * (v[..., :-1] + v[..., 1:]))
        speed = mid.max(axis=(0, 2))  # worst layer speed per edge over records
        with np.errstate(divide="ignore"):
            per_edge = np.where(speed > 0, 0.5 * dc / np.maximum(speed, 1e-300), np.inf)
        limits[name] = float(per_edge.min()) / scyr  # years

    if not limits:
        pytest.skip("no stepped bundles with velocity records staged")
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    with open(os.path.join(art_dir, "m7_cfl_limits_years.json"), "w") as f:
        json.dump(limits, f, indent=1)
    print("\nadvective CFL limit (years) per stepped bundle, dt=1.0:")
    for name, lim in sorted(limits.items()):
        print(f"  {name}: {lim:.3f}")
    bad = {k: v for k, v in limits.items() if v <= _STEPPED_BUNDLES[k]}
    assert not bad, f"dt exceeds MALI's advective CFL limit on: {bad}"


def test_no_staged_bundle_enables_ocean_connection_n() -> None:
    """No staged bundle enables the effective pressure's ocean-connection closure.

    Hydrology, recorded ungated with the reason pinned: the effective-pressure ocean-connection
    closure (`parameterizations/hydrology.effective_pressure_ocean_connection`) is implemented and
    unit-tested but has never had a fidelity gate run, because nothing enables it: the production
    case runs config_ocean_connection_N=.false. (pinned above), the harvested hydro_radial bundles
    run .false. And config_velocity_solver='none' (they exercise MALI's SGH solver, no FO velocity
    to gate against), and the compass sweep found exactly one reference to the option in the whole
    landice suite, the ismip6_run template, .false. A staged bundle flipping it on fails here, and
    the fidelity gate becomes mandatory (the Config guard refuses .true. until it exists; its firing
    test lives in tests/unit/test_config.py).
    """
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    namelists = sorted(
        glob.glob(
            os.path.join(
                REFERENCE_DIR, "jaxmali-reference", "*", "bundles", "*", "**", "namelist.landice"
            ),
            recursive=True,
        )
    )
    if not namelists:
        pytest.skip("no bundles staged")
    enabled = [
        nl for nl in namelists if _raw(open(nl).read(), "config_ocean_connection_N") == ".true."
    ]
    assert not enabled, (
        f"a staged bundle enables config_ocean_connection_N: {enabled} — the N-closure "
        "fidelity gate is now REQUIRED, not deferred"
    )


def test_stepped_fixture_decks_declare_uniform_flow_rate() -> None:
    """Every stepped bundle's deck declares a uniform flow rate.

    The deck guard (assert flowParamA in the deck, not the namelist: the interface defaults to
    Temperature Based when the Viscosity sublist is absent, so the namelist option proves nothing):
    every stepped bundle's comparisons hold temperature fixed on our side, which is sound only while
    the reference's deck declares Flow Rate Type Uniform, as every staged bundle's does, while the
    production case has no sublist (Temperature Based, pinned above). A future Temperature-Based
    stepped bundle fails here and its gate must trace the T -> u coupling instead of assuming it
    away.
    """
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    bad = {}
    checked = 0
    for name in _STEPPED_BUNDLES:
        hits = sorted(
            glob.glob(os.path.join(REFERENCE_DIR, "jaxmali-reference", "*", "bundles", name))
        )
        if not hits:
            continue
        decks = glob.glob(os.path.join(hits[-1], "**", "albany_input.yaml"), recursive=True)
        if not decks:
            continue
        deck = open(sorted(decks)[0]).read()
        checked += 1
        if "LandIce Viscosity" not in deck:
            bad[name] = "no Viscosity sublist -> Temperature Based by default"
            continue
        m = re.search(r"Flow Rate Type:\s*(\S+)", deck)
        if m is None or m.group(1).strip("'\"") != "Uniform":
            bad[name] = f"Flow Rate Type {m.group(1) if m else 'unset -> Temperature Based'}"
    if checked == 0:
        pytest.skip("no stepped bundles with decks staged")
    assert not bad, (
        f"stepped bundles whose decks respond to temperature: {bad} — their gates "
        "hold T fixed and must now trace the coupling"
    )


def test_every_registry_entry_declares_a_run_subdir_that_exists() -> None:
    """The registry's own field is a premise.

    ``Case.run_subdir`` is documented as "path from the bundle root to the case template". A
    ``resolve`` that silently fell back to the bundle root when the path was absent would let a
    wrong value survive (a 2 km ``mismipplus`` entry pointing at ``spin_up`` while the harvest lands
    under ``smoke_test``) while consumers hardcode their own paths.

    The external element: the oracle is the staged bundle's own directory tree, which no code in
    ``src/`` produces: the registry is a hand-written declaration and the filesystem is the
    independent check. A row that only compared the registry to itself could not find such a value.

    ``resolve`` raises rather than falling back, so this row and that raise are the same property
    asserted twice: once as a sweep over every entry, once at the point of use.
    """
    from jaxmali.reference import REGISTRY, reference_dir, resolve

    if reference_dir() is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")

    staged, checked, broken = [], [], []
    for name, case in sorted(REGISTRY.items()):
        try:
            run = resolve(name)
        except FileNotFoundError as e:
            broken.append(f"{name}: {e}")
            continue
        if run is None:
            continue  # not staged here — a gate skips on this, not a registry bug
        staged.append(name)
        if case.run_subdir not in ("", "."):
            checked.append(name)
            assert os.path.isdir(run), f"{name}: resolve returned a non-directory {run!r}"

    print(
        f"\nregistry run_subdir: {len(staged)} staged, {len(checked)} declare a "
        f"non-empty run_subdir and every one resolves; {len(broken)} broken"
    )
    assert not broken, "registry entries whose declared run_subdir is absent:\n" + "\n".join(broken)
    # Coverage asserted: an all-empty registry, or one where every entry declares
    # "" , would make the sweep above vacuous while still passing.
    assert len(checked) >= 10, (
        f"only {len(checked)} staged entries declare a non-empty run_subdir — this "
        "row can no longer see the defect it exists for (six wrong paths)"
    )
