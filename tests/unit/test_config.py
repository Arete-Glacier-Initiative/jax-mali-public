"""Config: physical configuration as data, parsed once from the MALI namelist."""

import dataclasses
from typing import TYPE_CHECKING, cast

import pytest
from config_coverage import (
    check_derivation_split,
    check_derived_surface_exercised,
    check_gated_fixtures,
    check_production_flags_and_modes,
    check_supported_values_exercised,
    check_unexercised_count_reaches_zero,
    production_data,
    readiness_uncovered,
)

from jaxmali.core.config import config_from_namelist, config_from_template, namelist_value

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable
    from typing import Any

    import jax

    from jaxmali.core.config import Config
    from jaxmali.solver.fo.assembly import FOGrid

_NAMELIST = """
&velocity_solver
    config_ice_density = 910.0
    config_ocean_density = 1028.0
    config_sea_level = 0.0
    config_dynamic_thickness = 10.0
    config_effective_pressure_max = 1.0e9
    config_default_flowParamA = 3.1709792e-24
    config_flowLawExponent = 3.0
    config_thermal_thickness = 0.0
    config_use_glp = .false.
"""


def test_namelist_value_semantics() -> None:
    """`namelist_value` reads reals, logicals and absent options."""
    assert namelist_value(_NAMELIST, "config_ice_density") == 910.0
    assert namelist_value(_NAMELIST, "config_use_glp") is False
    assert namelist_value("config_x = .true.", "config_x") is True
    assert namelist_value(_NAMELIST, "config_absent") is None
    assert namelist_value(_NAMELIST, "config_absent", 7.0) == 7.0


def test_from_namelist_reads_the_consumed_options() -> None:
    """`config_from_namelist` reads each consumed option into its `Config` field."""
    cfg = config_from_namelist(_NAMELIST)
    assert cfg.rho_ice == 910.0
    assert cfg.rho_ocean == 1028.0
    assert cfg.dynamic_thickness == 10.0
    assert cfg.effective_pressure_max == 1.0e9
    assert cfg.default_flow_param_a == 3.1709792e-24
    assert cfg.flow_law_exponent == 3.0
    assert cfg.use_glp is False


def test_defaults_match_the_seam_defaults() -> None:
    """A namelist that omits an option gets the reader's default for it.

    The defaults are pinned here: sea level 0, an effective-pressure cap of 1e12, no thermal
    thickness, and GLP on.
    """
    cfg = config_from_namelist(
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
        "config_flowLawExponent = 3.0\n"
    )
    assert cfg.sea_level == 0.0
    assert cfg.effective_pressure_max == 1.0e12
    assert cfg.thermal_thickness == 0.0
    assert cfg.use_glp is True


def test_the_FEM_extension_method_is_constrained_to_ismip6_era() -> None:
    """`config_fem_extension_method` is constrained to 'ismip6-era'.

    MALI's interface reads it at `mpas_li_velocity_external.F:370`. 'ismip6-era' is the extension
    the FO solver forms; 'ismip7-era' and 'auto' are refused by name.
    """
    from jaxmali.core import coverage

    coverage.check_coverage("config_fem_extension_method = 'ismip6-era'\n")
    for value in ("'ismip7-era'", "'auto'"):
        with pytest.raises(NotImplementedError, match="config_fem_extension_method"):
            coverage.check_coverage(f"config_fem_extension_method = {value}\n")


def test_config_is_frozen_data() -> None:
    """A `Config` is frozen: assigning a field raises."""
    cfg = config_from_namelist(_NAMELIST)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cast("Any", cfg).rho_ice = 900.0


def test_from_template(tmp_path: "pathlib.Path") -> None:
    """`config_from_template` reads a case directory's `namelist.landice`.

    Args:
        tmp_path: The case directory.
    """
    (tmp_path / "namelist.landice").write_text(_NAMELIST)
    assert config_from_template(str(tmp_path)).rho_ocean == 1028.0


# ---- coverage contract --------------------------------------------------------


def test_untriaged_option_raises() -> None:
    """An option the reader has not triaged raises, naming the option."""
    with pytest.raises(NotImplementedError, match="config_totally_new_thing"):
        config_from_namelist(_NAMELIST + "\n    config_totally_new_thing = 42\n")


def test_refused_value_raises_with_the_option_named() -> None:
    """A refused value raises with its option named.

    The refused values are the velocity solver 'none', the thawed-only beta, and a nonzero sea
    level.
    """
    # 'none', not 'sia': 'sia' has a binding (`solver/sia.py`). 'none' is refused and is a staged
    # value: the four `enthalpy_benchmark_A` bundles pair it with
    # `config_thickness_advection = 'none'` and are a thermal-only benchmark, not a momentum
    # configuration this model composes.
    with pytest.raises(NotImplementedError, match="config_velocity_solver"):
        config_from_namelist(
            _NAMELIST.replace("&velocity_solver", "") + "\n    config_velocity_solver = 'none'\n"
        )
    with pytest.raises(NotImplementedError, match="config_beta_thawed_only"):
        config_from_namelist(_NAMELIST + "\n    config_beta_thawed_only = .true.\n")
    # Nonzero sea level: Albany's grounded test is blind to it while MALI's
    # masks see it (test_rheology_laws.py) — different grounding lines.
    with pytest.raises(NotImplementedError, match="config_sea_level"):
        config_from_namelist(_NAMELIST.replace("config_sea_level = 0.0", "config_sea_level = 50.0"))


def test_fo_reader_refuses_nonzero_sea_level(tmp_path: "pathlib.Path") -> None:
    """The FO reader refuses a nonzero sea level, as the namelist reader does.

    The FO solver's readers do not pass through `config_from_namelist`, so the refusal has its own
    firing row: a configuration failure raises when the model is built.

    Args:
        tmp_path: The case directory.
    """
    from jaxmali.solver.fo.assembly import grid_params

    (tmp_path / "namelist.landice").write_text(
        "&physical_parameters\n    config_sea_level = 50.0\n/\n"
    )
    (tmp_path / "albany_input.yaml").write_text("%YAML 1.1\n---\nANONYMOUS:\n  Problem:\n")
    with pytest.raises(NotImplementedError, match="config_sea_level"):
        grid_params(str(tmp_path))


#: an Antarctic deck's Problem keys, less the depth-integrated model and its Arrhenius sublist
#: (refused, below), with the basal BC's cubature beside the viscosity
_ANTARCTIC_DECK = """%YAML 1.1
---
ANONYMOUS:
  Problem:
    LandIce BCs:
      BC 0:
        Cubature Degree: 4
        Basal Friction Coefficient:
          Type: Power Law
          Power Exponent: 0.33333333333
          Mu Type: Field
          Effective Pressure Type: Constant
          Effective Pressure: 1.0
          Zero Effective Pressure On Floating Ice At Nodes: true
          Zero Beta On Floating Ice: false
    LandIce Viscosity:
      Type: Glen's Law
      Glen's Law n: 4.0
      Flow Rate Type: Temperature Based
"""

#: the n = 4 deck's Arrhenius sublist, which the reader refuses (nothing reads its constants)
_ANTARCTIC_ARRHENIUS = """      Arrhenius Relationship:
        Q-: 6.0e4
        Q+: 1.81e5
        T*: 262.0
        A-: 3.9954338e-19
        A+: 5.9931507e+4
"""


def test_fo_reader_takes_the_decks_keys_where_DECLARED(
    tmp_path: "pathlib.Path",
) -> None:
    """The FO reader takes the Antarctic deck's keys from its structure, where they are declared.

    Glen's n, the grounded-node effective pressure and BC 0's basal cubature are read from the
    deck's structure, and the volume's degree is not BC 0's. The depth-integrated model is read, and
    refused only off its banked rule ([4, 7]) or with a P0 temperature; a hydrostatic N at nodes is
    refused, and so is a declared Arrhenius sublist (nothing reads its constants). The row fails on
    a key read from the namelist or the wrong sublist, or on the one-layer wedge solved as a layered
    one.

    Args:
        tmp_path: The case directory.
    """
    from jaxmali.solver.fo.assembly import grid_params

    # The Antarctic case runs GLP off, which is what makes its BC 0 degree 4 Albany's basal side's
    (tmp_path / "namelist.landice").write_text(
        "&velocity_solver\n    config_flowLawExponent = 4.0\n    config_use_glp = .false.\n/\n"
    )
    (tmp_path / "albany_input.yaml").write_text(_ANTARCTIC_DECK)
    p, _ = grid_params(str(tmp_path))
    assert "arrhenius" not in p
    assert p["zero_n_floating_nodes"] is True and p["basal_cub_deg"] == 4
    assert p["cub_vert_deg"] == 3 and p["n_glen"] == 4.0 and p["n_eff_type"] == "constant"
    assert abs(p["basal_power"] - 1.0 / 3.0) < 1e-11 and p["depth_integrated"] is False
    di = _ANTARCTIC_DECK.replace("  Problem:\n", "  Problem:\n    Depth Integrated Model: true\n")
    (tmp_path / "albany_input.yaml").write_text(di)
    assert grid_params(str(tmp_path))[0]["depth_integrated"] is True
    for extra, msg in (
        ("    Cubature Degrees (Horiz Vert): [4, 5]\n", r"\[4, 5\]"),
        ("      Use P0 Temperature: true\n", "Use P0 Temperature"),
    ):
        anchor = "  Problem:\n" if "Cubature" in extra else "    LandIce Viscosity:\n"
        (tmp_path / "albany_input.yaml").write_text(di.replace(anchor, anchor + extra))
        with pytest.raises(NotImplementedError, match=msg):
            grid_params(str(tmp_path))
    (tmp_path / "albany_input.yaml").write_text(
        _ANTARCTIC_DECK.replace("Type: Constant", "Type: Hydrostatic")
    )
    with pytest.raises(NotImplementedError, match="hydrostatic"):
        grid_params(str(tmp_path))
    (tmp_path / "albany_input.yaml").write_text(_ANTARCTIC_DECK + _ANTARCTIC_ARRHENIUS)
    with pytest.raises(NotImplementedError, match="Arrhenius Relationship"):
        grid_params(str(tmp_path))


def test_the_FO_reader_resolves_the_FLOATING_RULE_as_ALBANYs_INTERFACE_does(
    tmp_path: "pathlib.Path",
) -> None:
    """The FO reader resolves the floating rule as Albany's interface does.

    GLP's whole role in Albany's FO is three defaults (`Interface.cpp:663-669`), each overridden by
    a declared key: `Zero Beta On Floating Ice` takes `Use GLP`,
    `Zero Effective Pressure On Floating Ice At Nodes` takes `!Use GLP`, and the basal side's degree
    is `Use GLP ? 8 : 4`. Albany refuses BC 0's degree off the side's
    (`LandIce_StokesFOBase.cpp:204-209`), and so does the reader. The kernel reads the floating zero
    through `floating_beta_zeroed`, and a flag on GLP's diagonal leaves the grid's params as they
    were. The row fails on the zero keyed on GLP (the localisation probe's ``vz``, our shelves
    frozen, and ``vgc``, ours a third faster afloat) or on the degree's default 8 under GLP off
    (`vc`).

    Args:
        tmp_path: The case directory.
    """
    from types import SimpleNamespace

    from jaxmali.solver.fo.assembly import floating_beta_zeroed, grid_params

    head = (
        "%YAML 1.1\n---\nANONYMOUS:\n  Problem:\n    LandIce BCs:\n      BC 0:\n{deg}"
        "        Basal Friction Coefficient:\n          Type: Power Law\n{flags}"
    )
    zb_on = "          Zero Beta On Floating Ice: true\n"
    zb_off = "          Zero Beta On Floating Ice: false\n"
    zn_on = "          Zero Effective Pressure On Floating Ice At Nodes: true\n"
    cases = (
        ("hist_08's: GLP on, the defaults", ".true.", "", "", (True, False, 8)),
        ("GLP off, nothing declared: the interface's", ".false.", "", "", (False, True, 4)),
        (
            "the Antarctic case's: GLP off",
            ".false.",
            "        Cubature Degree: 4\n",
            zn_on + zb_off,
            (False, True, 4),
        ),
        ("vz: GLP off, the flag on", ".false.", "", zb_on, (True, True, 4)),
        ("vgc: GLP on, the flag off, N zeroed", ".true.", "", zb_off + zn_on, (False, True, 8)),
    )
    for name, glp, deg, flags, want in cases:
        (tmp_path / "namelist.landice").write_text(
            f"&velocity_solver\n    config_use_glp = {glp}\n/\n"
        )
        (tmp_path / "albany_input.yaml").write_text(head.format(deg=deg, flags=flags))
        p, _ = grid_params(str(tmp_path))
        grid = SimpleNamespace(use_glp=p["use_glp"], zero_beta_floating=p.get("zero_beta_floating"))
        got = (
            floating_beta_zeroed(cast("FOGrid", grid)),
            p["zero_n_floating_nodes"],
            p["basal_cub_deg"],
        )
        assert got == want, (name, got, want)
        # held only off the diagonal: a deck whose flag is GLP's own builds the grid it did
        assert ("zero_beta_floating" in p) == (got[0] != p["use_glp"]), name
    # `vg`'s deck: GLP on with BC 0's degree 4, which Albany refuses at setup (rc 134)
    (tmp_path / "namelist.landice").write_text("&velocity_solver\n    config_use_glp = .true.\n/\n")
    (tmp_path / "albany_input.yaml").write_text(
        head.format(deg="        Cubature Degree: 4\n", flags=zn_on + zb_off)
    )
    with pytest.raises(NotImplementedError, match="StokesFOBase"):
        grid_params(str(tmp_path))


def test_the_velocity_cap_is_SUPPORTED_and_HONOURED_by_the_default() -> None:
    """MALI's velocity cap is supported, and the default honours it.

    MALI's `limit_fast_ice` is the default, `velocity_cap_rule = limit_fast_ice` (`FO_MODES`), and
    `none` a declared departure. The option is `SUPPORTED`, not `IGNORED`, since its consumer is the
    default. The mode refines the option, and the `Config` reads its value for it.
    """
    from jaxmali.core import config as cfg
    from jaxmali.core import coverage, variants

    assert "config_unrealistic_velocity" in coverage.SUPPORTED
    assert "config_unrealistic_velocity" not in coverage.IGNORED
    mode = variants.FO_MODES["velocity_cap_rule"]
    assert mode["default"] == "limit_fast_ice", mode
    assert "config_unrealistic_velocity" in mode["refines"], mode
    assert cfg.Config.__dataclass_fields__["velocity_cap_rule"].default == "limit_fast_ice"


def test_ignored_families_pass() -> None:
    """Options of the ignored families pass the reader."""
    config_from_namelist(
        _NAMELIST
        + "\n    config_AM_globalStats_enable = .true.\n"
        + "    config_SGH = .false.\n"
        + "    config_calving = 'none'\n"
        + "    config_pio_num_iotasks = 128\n"
    )


@pytest.mark.benchmark
@pytest.mark.fidelity
def test_every_fixture_and_production_namelist_loads() -> None:
    """Every harvested fixture namelist and the production namelist load through the contract.

    Every option is triaged and none silently defaulted. A new bundle exposing a new option fails
    here with the option named, which is the survey operating continuously.

    The row is marked `fidelity` as well as `benchmark`. It globs `$JAXMALI_REFERENCE_DIR` and loads
    every namelist under it, so by the marker's own definition it is a reference-data row:
    `benchmark` marks data availability, not tier membership, and a direct `os.environ` read is a
    channel into reference data beside a fixture request and a solver constructor.
    """
    import glob
    import os

    reference_dir = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not reference_dir:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    patterns = [
        os.path.join(
            reference_dir,
            "jaxmali-reference",
            "*",
            "bundles",
            "*",
            "landice",
            "*",
            "*",
            "*",
            "run_*",
            "namelist.landice",
        ),
        os.path.join(reference_dir, "jaxmali-reference", "*", "templates", "*", "namelist.landice"),
        os.path.join(reference_dir, "production", "namelist.landice"),
        os.path.join(reference_dir, "mali-smoke-test", "namelist.landice"),
    ]
    paths = sorted({p for pat in patterns for p in glob.glob(pat)})
    assert len(paths) >= 6, f"expected the fixture+production namelists, found {paths}"
    for path in paths:
        with open(path) as f:
            config_from_namelist(f.read())


@pytest.mark.benchmark
@pytest.mark.fidelity
def test_the_production_namelist_composes_the_model() -> None:
    """Production's namelist composes the model's processes, and refuses a missing datum by name.

    Production's real namelist builds the composed process tuple through
    `model.compose_from_config`. Parsing (the row above) says every option is triaged; this row says
    the flags production sets compose their processes, and that withholding any required datum
    refuses, naming its option, rather than silently doing nothing.

    The claim is composition, not physics: the data arguments are stubs on a synthetic mesh (nothing
    is evaluated at build), and the physics-fidelity half of readiness is the per-option fixture
    matrix (each option exercised on a staged bundle that sets it). Production's own flags, read
    from the file: smb 'file', bmb 'ismip6', thermal 'temperature' and calculate_bmb, restore on
    (prevent_retreat off), icebergs and islands on, calving 'none', apply_calving_mask off.
    """
    import glob
    import os

    from jaxmali.mesh.synthetic import synthetic_planar_mesh
    from jaxmali.model import compose_from_config

    reference_dir = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not reference_dir:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    paths = glob.glob(os.path.join(reference_dir, "production", "namelist.landice"))
    if not paths:
        pytest.skip("production namelist not staged")
    with open(paths[0]) as f:
        cfg = config_from_namelist(f.read())

    check_production_flags_and_modes(cfg, paths)

    mesh = synthetic_planar_mesh(6, 5)
    data, thermal = production_data(mesh)

    procs = compose_from_config(mesh, cfg, **data)
    names = [p.__qualname__.split(".")[0] for p in procs]
    assert names == [
        "velocity_process",
        "temperature_process",  # energy before mass: the g2 order
        "continuity_process",
        # the production namelist runs config_calculate_damage, and MALI finalizes damage right
        # after the stage's advection (`fe_rk.F:491-494`, `li_finalize_damage_after_advection`),
        # before `li_calve_ice` (`:610-612`) and the restore (`:619`). It is the composer's declared
        # conservation_position 2, after continuity (1) (`damage.DamageRule.finalize_process`); its
        # closure's qualname is the class
        "DamageRule",
        "remove_small_islands_process",
        "remove_icebergs_process",
        "restore_calving_front_process",
    ], names

    # The refusal walk: withhold each required datum; the composer must raise
    # naming the option it serves — the "never silently no-op" guarantee.
    for missing, option in [
        ("smb_fn", "config_smb_source"),
        ("bmb_data", "config_basal_mass_bal_float"),
        ("thermal", "config_thermal_solver"),
        ("initial_thickness", "config_restore_calving_front"),
    ]:
        broken = {k: (None if k == missing else v) for k, v in data.items()}
        with pytest.raises(NotImplementedError) as exc:
            compose_from_config(mesh, cfg, **cast("dict[str, Any]", broken))
        assert option in str(exc.value), f"refusal for {missing} does not name {option}"

    # (the adjacency datum's own refusal walk lives in
    # `test_composable_step.py::test_compose_from_config_refuses_with_the_option_named`,
    # which is where the refusal contract is gated and — unlike this row — is not
    # currently blocked behind a stale FO-modes assertion.)

    # ... and one level down: production says both boundary fields come from
    # a file, so withholding just the field refuses naming its source option.
    thin = dict(thermal)
    del thin["basal_heat_flux"]
    with pytest.raises(NotImplementedError, match="config_basal_heat_flux_source"):
        compose_from_config(mesh, cfg, **{**data, "thermal": thin})


@pytest.mark.benchmark
@pytest.mark.fidelity
def test_real_bundle_decks_compose_or_refuse_as_their_flags_say() -> None:
    """Real fixture decks compose, or refuse, as their flags say.

    The readiness matrix's structural half on real fixture decks: mismip8km's deck (calving 'none',
    apply_calving_mask on) composes with exactly the membership its flags say. humboldt3km's deck
    sets `config_calving = 'von_Mises_stress'`, so it cannot compose, which is correct and reported
    here as a capability statement rather than only in a raise: humboldt exercises
    remove_small_islands and refuses its calving half until the von Mises law is built. Production
    sets 'none' and is unaffected.
    """
    import glob
    import os

    import jax.numpy as jnp
    import numpy as np

    from jaxmali.mesh.synthetic import (
        synthetic_planar_mesh,
        uniform_flow_on_edges,
    )
    from jaxmali.model import compose_from_config
    from jaxmali.solver.base import velocity_process

    reference_dir = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not reference_dir:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")

    def bundle_cfg(name: str) -> "Config":
        hits = sorted(
            glob.glob(
                os.path.join(
                    reference_dir, "jaxmali-reference", "*", "bundles", name, "namelist.landice"
                )
            )
        )
        if not hits:
            pytest.skip(f"bundle {name} not staged")
        with open(hits[-1]) as f:
            return config_from_namelist(f.read())

    mesh = synthetic_planar_mesh(6, 5)
    bed = np.full(mesh.n_cells, -50.0)
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 10.0, 0.0))

    def smb_fn(t: float) -> "jax.Array":
        return jnp.zeros(mesh.n_cells)

    # mismip8km: composes, membership = the deck's flags
    cfg = bundle_cfg("assemblytruth_mismip8km")
    assert cfg.apply_calving_mask and cfg.calving == "none"
    procs = compose_from_config(
        mesh,
        cfg,
        solver=vel,
        bed_topography=bed,
        smb_fn=cast("Callable[[jax.Array], jax.Array] | None", smb_fn),
        calving_mask=np.zeros(mesh.n_cells, dtype=bool),
    )
    names = [p.__qualname__.split(".")[0] for p in procs]
    assert names == ["velocity_process", "continuity_process", "calving_mask_process"], names

    # humboldt3km: un-composable on TWO counts, both asserted. The deck sets
    # config_thermal_solver = 'enthalpy' (refused first, in dispatch order) and
    # config_calving = 'von_Mises_stress' (the vM law), so the capability statement is: humboldt
    # exercises remove_small_islands and refuses its thermal and calving halves until those laws are
    # built.
    cfg_h = bundle_cfg("assemblytruth_humboldt3km")
    assert cfg_h.calving == "von_Mises_stress" and cfg_h.remove_small_islands
    assert cfg_h.thermal_solver == "enthalpy"
    with pytest.raises(NotImplementedError, match="config_thermal_solver"):
        compose_from_config(
            mesh,
            cfg_h,
            solver=vel,
            bed_topography=bed,
            smb_fn=cast("Callable[[jax.Array], jax.Array] | None", smb_fn),
        )
    # ... and the calving refusal in isolation, at its own resolver
    from jaxmali.parameterizations.front import front_processes_from_config

    with pytest.raises(NotImplementedError, match="config_calving"):
        front_processes_from_config(cfg_h, bed_topography=bed)


def test_transport_contract_guards_fire() -> None:
    """Each transport and time-integration guard fires on a scheme the model does not step.

    The options are value-constrained, and a reference case running a scheme the model does not step
    must refuse loudly. FCT and SSP-RK are built: what refuses is FCT thickness without FCT tracers
    and the reverse, an RK order or stage count outside MALI's, the velocity solved after the last
    stage, and post-advection thickness restore.
    """
    for option, bad in [
        ("config_thickness_advection", "'fct'"),
        ("config_tracer_advection", "'fct'"),
        ("config_time_integration", "'leapfrog'"),
        ("config_rk_order", "4"),
        ("config_rk3_stages", "5"),
        ("config_update_velocity_before_calving", ".true."),
        ("config_restore_thickness_after_advection", ".true."),
    ]:
        with pytest.raises(NotImplementedError, match=option):
            config_from_namelist(_NAMELIST + f"\n    {option} = {bad}\n")


def test_transport_contract_gated_values_pass() -> None:
    """The transport options' gated values pass the reader."""
    config_from_namelist(
        _NAMELIST
        + "\n    config_thickness_advection = 'fo'\n"
        + "    config_tracer_advection = 'none'\n"
        + "    config_time_integration = 'forward_euler'\n"
        + "    config_restore_thickness_after_advection = .false.\n"
        + "    config_advection_coef_3rd_order = 0.25\n"  # inert under 'fo'
    )


def test_ocean_connection_n_guard_fires() -> None:
    """The ocean-connection N guard fires.

    The N closure is implemented but has no fidelity gate (nothing enables it anywhere, the premise
    `tests/benchmarks/test_premises.py` pins); the guard refuses .true. until a gate exists, and
    this row fires it.
    """
    with pytest.raises(NotImplementedError, match="config_ocean_connection_N"):
        config_from_namelist(_NAMELIST + "\n    config_ocean_connection_N = .true.\n")


def test_the_effective_pressure_limit_is_refused_only_where_it_acts() -> None:
    """The effective-pressure limit is refused below 1 Pa, where it would act, and passes above.

    The FO path installs MALI's uniform 1 Pa effective pressure unlimited, so MALI's limit
    (``mpas_li_velocity_external.F:537-538``) changes the solve only below 1 Pa. Can fail: a guard
    that refuses nothing passes 0.5 Pa, and one that refuses every value fails 1 Pa and 1e36.
    """
    line = "config_effective_pressure_max = 1.0e9"
    assert _NAMELIST.count(line) == 1, "the base namelist no longer sets the limit once"
    with pytest.raises(NotImplementedError, match="config_effective_pressure_max"):
        config_from_namelist(_NAMELIST.replace(line, "config_effective_pressure_max = 0.5"))
    for ok in ("1.0", "1.0e36"):
        cfg = config_from_namelist(_NAMELIST.replace(line, f"config_effective_pressure_max = {ok}"))
        assert cfg.effective_pressure_max == float(ok), cfg.effective_pressure_max


def test_hist_survey_retriage_fires() -> None:
    """The production survey's triage can fail, in each of its three firing classes.

    A family master at a value outside the fixture-gated set raises with the option named; a
    solve-coupling flag raises; and a new option in a triaged family surfaces as untriaged, where an
    ignore by prefix would swallow it (the survey's continuous-operation property).

    Constraining config_adaptive_timestep to False is falsified by the staged data (spin_up_gl and
    2000m_fo_gl carry .true.), and the master is supported, so the family's firing property is the
    row's prefix check, not a value constraint on the master.
    """
    for option, bad in [
        ("config_calving", "'eigencalving'"),
        ("config_damage_calving_method", "'threshold_coupled'"),
        ("config_damage_rheology_coupling", ".true."),
        ("config_crevasse_water_depth", "50.0"),
        ("config_ocean_data_extrapolation", ".true."),
        ("config_TF_iceberg_melt", "'on'"),
    ]:
        with pytest.raises(NotImplementedError, match=option):
            config_from_namelist(_NAMELIST + f"\n    {option} = {bad}\n")
    # The prefix-kill firing row: a new family option is untriaged, not
    # silently swallowed.
    with pytest.raises(NotImplementedError, match="config_adaptive_timestep_new_knob"):
        config_from_namelist(_NAMELIST + "\n    config_adaptive_timestep_new_knob = 1\n")
    # The combination guard (rate-based calving activates the calving-CFL term set_timestep would
    # take, which is not built): fires on the pairing no fixture carries, while each half passes
    # alone below.
    with pytest.raises(NotImplementedError, match="calving-CFL"):
        config_from_namelist(
            _NAMELIST
            + "\n    config_adaptive_timestep = .true.\n"
            + "    config_calving = 'von_Mises_stress'\n"
        )
    # the face-melt-CFL term is built (`model.adaptive_dt_unaligned`), so its pairing parses, and
    # carries the term's options
    fm = config_from_namelist(
        _NAMELIST
        + "\n    config_adaptive_timestep = .true.\n"
        + "    config_front_mass_bal_grounded = 'ismip6'\n"
        + "    config_adaptive_timestep_faceMeltingCFL_fraction = 0.5\n"
    )
    assert fm.front_mass_bal_grounded == "ismip6" and fm.adaptive_include_face_melting
    assert fm.adaptive_face_melting_cfl_fraction == 0.5
    # The fixture-carried values pass: adaptive with calving 'none'
    # (spin_up-class), and vM alone at fixed dt (humboldt-class).
    config_from_namelist(
        _NAMELIST + "\n    config_adaptive_timestep = .true.\n" + "    config_calving = 'none'\n"
    )
    config_from_namelist(
        _NAMELIST
        + "\n    config_calving = 'von_Mises_stress'\n"
        + "    config_calving_speed_limit = 0.00063492063\n"
    )


def test_ingestion_retriage_fires() -> None:
    """Each ingestion constraint can fail, and the fixture-carried values pass.

    The ingestion options are live (the SMB file reader and the ISMIP6 TF reader) and off the ignore
    list.
    """
    for option, bad in [
        ("config_smb_source", "'coupler'"),
        ("config_basal_mass_bal_float", "'seroussi'"),
        ("config_invalid_value_TF", "9.9e37"),
        ("config_extrap_sill_blocking", ".false."),
        ("config_nISMIP6OceanLayers", "60"),
    ]:
        with pytest.raises(NotImplementedError, match=option):
            config_from_namelist(_NAMELIST + f"\n    {option} = {bad}\n")
    config_from_namelist(
        _NAMELIST
        + "\n    config_smb_source = 'file'\n"
        + "    config_basal_mass_bal_float = 'ismip6'\n"
        + "    config_nISMIP6OceanLayers = 0\n"
    )


def test_calendar_constraint_fires() -> None:
    """The calendar constraint refuses a calendar MPAS does not have, and admits MPAS's two.

    The time-varying reader makes config_calendar_type live: with a noleap year and xtime conversion
    fixed in code, a gregorian bundle would shift record times by accumulated leap days and select
    the wrong record silently. The stream rule and the force grid read the case's calendar
    (`core.calendar`); MPAS's two calendars are admitted, and anything else refuses.
    """
    with pytest.raises(NotImplementedError, match="config_calendar_type"):
        config_from_namelist(_NAMELIST + "\n    config_calendar_type = 'julian'\n")
    for cal in ("noleap", "gregorian"):
        assert (
            config_from_namelist(_NAMELIST + f"\n    config_calendar_type = '{cal}'\n").calendar
            == cal
        )


@pytest.mark.fidelity
def test_every_SUPPORTED_config_value_is_exercised_by_a_namelist_or_a_gate() -> None:
    """Each supported value is set by a staged namelist or driven by a gate: the census's claim.

    The census and its register are `config_coverage`'s, and `check_supported_values_exercised`
    holds the claim.
    """
    import os

    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not ref or not os.path.isdir(ref):
        pytest.skip("JAXMALI_REFERENCE_DIR not staged — this row reads staged namelists")

    check_supported_values_exercised(ref)


@pytest.mark.fidelity
def test_the_unexercised_count_reaches_zero() -> None:
    """The census's acceptance: the unexercised count reaches zero.

    Skipped while the count is non-zero, so the census is characterized, never closed, for as long
    as any supported value has never run. It runs on a computed count, which stops it becoming a
    permanent xfail: either the unexercised values' fixtures are staged (compass carries 108 landice
    cases in-container) or the values move to ignored or refused with a reason. The contract is the
    count, not the route.
    """
    import os

    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not ref or not os.path.isdir(ref):
        pytest.skip("JAXMALI_REFERENCE_DIR not staged — this row reads staged namelists")
    check_unexercised_count_reaches_zero(ref)


@pytest.mark.benchmark
@pytest.mark.fidelity
def test_the_readiness_matrix_hist08s_consumed_surface_is_fixture_covered() -> None:
    """Every value hist_08 sets on the consumed surface is set by some staged fixture (0 solves).

    The readiness matrix's structural half: readiness is a question about which options the model
    serves, not about mesh size. Production's mesh needs 16 ranks, but a fixture whose deck sets the
    same value answers the same question. For every option production sets on the consumed surface
    (supported and value-constrained), some staged fixture namelist sets the same value, and the
    uncovered set is empty. A new production option or a retired fixture fails it with the option
    named, which is the readiness claim operating continuously rather than measured once.
    """
    import os
    import re

    from jaxmali.core import coverage

    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not ref or not os.path.isdir(ref):
        pytest.skip("JAXMALI_REFERENCE_DIR not staged")
    hist_path = os.path.join(ref, "production", "namelist.landice")
    if not os.path.exists(hist_path):
        pytest.skip("production namelist not staged")
    hist = open(hist_path).read()
    opts = {
        m.group(1): m.group(2).strip().strip("'\"")
        for m in re.finditer(r"^\s*(config_\w+)\s*=\s*(\S+)", hist, re.M)
    }
    surface = {
        k: v for k, v in opts.items() if k in coverage.SUPPORTED or k in coverage.CONSTRAINED
    }
    # Coverage asserted: a thin surface means the parser broke, and 0 uncovered
    # would then be vacuous
    assert len(opts) >= 150 and len(surface) >= 50, (
        f"hist_08 parses to {len(opts)} options / {len(surface)} consumed — "
        "the surface shrank; the matrix below is not trustworthy"
    )

    def norm(v: str) -> str:
        v = v.lower()
        try:
            return f"{float(v.replace('.true.', '1').replace('.false.', '0')):g}"
        except ValueError:
            return v

    staged: dict = {}
    check_gated_fixtures(ref)
    uncovered = readiness_uncovered(ref, opts, surface, norm, staged)
    check_derivation_split()
    check_derived_surface_exercised(ref)

    assert not uncovered, (
        f"hist_08 values with NO staged fixture setting them: {uncovered} — stage a "
        "compass case that sets each (the staging is shared with the supported-configuration "
        "capability/the jump invariant), or "
        "re-triage the option with a verified guard. Readiness is per-option, and an "
        "option nobody can run on a fixture is an untested production choice"
    )


def test_the_config_delta_refuses_and_a_declared_variant_is_RECORDED(
    tmp_path: "pathlib.Path",
) -> None:
    """The config delta refuses, and a declared variant is recorded: the `case -> config` link.

    The defect it guards is a driver that computes a config delta against production's namelist,
    prints it, banks it, and lets nothing read it. A flag defaulting to "off" that rewrites the
    case's own `config_thermal_solver = 'temperature'` then runs every launch without the flag on a
    non-empty delta.

    The obligation table cannot see it, by design. It guards `config -> model` (every operation a
    chosen option obligates is reachable), and it is handed the config the composer receives, so a
    rewritten config passes it correctly, having correctly composed nothing: a contract that
    validates its input cannot defend against something that rewrites its input. This row guards the
    other link.

    Four clauses, because they fail differently, and the last two are the ones a "just log it"
    implementation gets wrong.

    Args:
        tmp_path: The census's directory.
    """
    import json
    import os

    from jaxmali.core.config import refuse_config_delta

    census = str(tmp_path / "art")
    path = os.path.join(census, "config_delta_census.json")

    # (1) The positive control first: an empty delta is a no-op and writes nothing.
    # Without this the refusal below could be an unconditional raise.
    refuse_config_delta({}, None, census_dir=census)
    assert not os.path.exists(path), "an empty delta must not write a census entry"

    # (2) A non-empty delta raises, and the message names the field.
    delta = {"thermal_solver": ("temperature", "none")}
    with pytest.raises(ValueError, match="CONFIG DELTA REFUSED"):
        refuse_config_delta(delta, None, census_dir=census)
    with pytest.raises(ValueError, match="thermal_solver"):
        refuse_config_delta(delta, None, census_dir=census)
    assert not os.path.exists(path), "a REFUSED run must not leave a census entry"

    # (3) `--because` proceeds **and records**. A reason that runs but is not
    # written down is the failure mode: nobody can read it afterwards.
    refuse_config_delta(delta, "the thermally-frozen reproduction arm", census_dir=census)
    with open(path) as fh:
        runs = json.load(fh)["runs"]
    assert len(runs) == 1, runs
    assert runs[0]["because"] == "the thermally-frozen reproduction arm"
    assert runs[0]["delta"]["thermal_solver"] == ["temperature", "none"]
    refuse_config_delta(delta, "a second declared arm", census_dir=census)
    with open(path) as fh:
        assert len(json.load(fh)["runs"]) == 2, "the census must APPEND, not overwrite"

    # (4) An unwritable census is itself A refusal. `--because` buys a run only
    # because the reason survives; if it cannot be written the escape is void.
    blocked = tmp_path / "blocked"
    blocked.write_text("not a directory")
    with pytest.raises(ValueError, match="could not be recorded"):
        refuse_config_delta(delta, "a reason nobody will be able to read", census_dir=str(blocked))


def test_the_census_write_SURVIVES_concurrent_declarations_from_several_processes(
    tmp_path: "pathlib.Path",
) -> None:
    """The census write survives concurrent declarations from several processes.

    Two starts in the same second can read `config_delta_census.json` truncated mid-write (a
    JSONDecodeError at startup), so the write is serialised under an exclusive lock and lands by
    rename. Fired: 12 processes declare a delta at once; every reason is in the file and the file is
    valid JSON at the end. The structural half: the lock and the rename are in the source (a race is
    not reproducible on demand, so the mechanism is asserted beside the concurrent run).

    Args:
        tmp_path: The census's directory.
    """
    import inspect
    import json
    import os
    import pathlib
    import subprocess
    import sys

    from jaxmali.core import config as _cfg_mod
    from jaxmali.core.config import refuse_config_delta

    src = inspect.getsource(refuse_config_delta)
    assert "fcntl.flock(lock, fcntl.LOCK_EX)" in src and "os.replace(tmp, path)" in src
    census = str(tmp_path / "art")
    code = (
        "import sys; sys.path.insert(0, sys.argv[3]); "
        "from jaxmali.core.config import refuse_config_delta; "
        "refuse_config_delta({'thermal_solver': ('temperature', 'none')}, "
        "'declared by process ' + sys.argv[1], census_dir=sys.argv[2])"
    )
    src_root = str(pathlib.Path(_cfg_mod.__file__).resolve().parents[2])
    procs = [
        subprocess.Popen([sys.executable, "-c", code, str(i), census, src_root]) for i in range(12)
    ]
    rcs = [p.wait(timeout=120) for p in procs]
    assert rcs == [0] * 12, rcs
    with open(os.path.join(census, "config_delta_census.json")) as fh:
        runs = json.load(fh)["runs"]
    assert sorted(r["because"] for r in runs) == sorted(
        f"declared by process {i}" for i in range(12)
    )


#: the options MALI 175ca1c47 adds that its restarts record and production's namelist does not
#: carry, with their values
_ADDED_OPTIONS = {
    "config_FASTISOSTASY_to_MALI_weights_file": "'fastisostasy_to_mpas.nc'",
    "config_MALI_to_FASTISOSTASY_weights_file": "'mpas_to_fastisostasy.nc'",
    "config_apply_smb_sat_lapse_rate": ".true.",
    "config_calving_fracture_toughness": "200000.0",
    "config_damage_calving_threshold_source": "'scalar'",
    "config_enable_timeAvgRestarts": ".false.",
    "config_fastisostasy_bsl_restart_file": "'fastisostasy_bsl_restart.nc'",
    "config_fastisostasy_coupling_interval": "1",
    "config_fastisostasy_grid_resolution": "0.0",
    "config_fastisostasy_parameter_file": "'fastisostasy.nml'",
    "config_fastisostasy_restart_file": "'fastisostasy_restart.nc'",
    "config_fem_extension_method": "'ismip6-era'",
    "config_ismip7_melt_coriolis": "0.00014",
    "config_ismip7_melt_salinity": "34.5",
    "config_ismip7_melt_salinity_source": "'constant'",
    "config_ismip7_melt_sin_slope": "0.0051117",
    "config_require_extensional_stresses_for_mask_calving": ".true.",
    "config_timeaveraging_interval": "'0001-00-00_00:00:00'",
}


def test_MALIs_added_options_are_TRIAGED_and_refused_only_where_a_pathway_is_owed() -> None:
    """The options MALI 175ca1c47 adds are all triaged, and refused only where a pathway is owed.

    The lapse rate is supported (`parameterizations.surface`), and the margin extension at
    'ismip6-era' (`extent.fem_geometry_columns`); 'ismip7-era' and 'auto' are refused. FastIsostasy,
    the time-averaged output, the 'ismip7' melt's parameters and mask calving's two new options are
    inert under the masters a case at MALI's defaults sets, with their reasons.
    """
    from jaxmali.core import coverage

    text = "".join(f"{k} = {v}\n" for k, v in _ADDED_OPTIONS.items())
    census = coverage.option_census(text)
    assert census["unaccounted"] == [], census["unaccounted"]
    coverage.check_coverage(text)  # at these values nothing is refused
    for value in ("'ismip7-era'", "'auto'"):
        with pytest.raises(NotImplementedError, match="config_fem_extension_method"):
            coverage.check_coverage(text.replace("'ismip6-era'", value))
    assert "config_apply_smb_sat_lapse_rate" in coverage.SUPPORTED
    for k in ("config_ismip7_melt_salinity", "config_fastisostasy_parameter_file"):
        assert k in coverage.IGNORED and coverage.IGNORED[k], k


def test_bed_uplift_is_REFUSED_rather_than_ignored() -> None:
    """Bed uplift is refused rather than ignored.

    `config_uplift_method` is not ignored as sea-level coupling: a case running bed uplift
    ('fastisostasy') would compose without it. It is constrained to 'none', the value every staged
    namelist carries.
    """
    from jaxmali.core.coverage import check_coverage

    check_coverage("config_uplift_method = 'none'\n")
    with pytest.raises(NotImplementedError, match="config_uplift_method = 'fastisostasy'"):
        check_coverage("config_uplift_method = 'fastisostasy'\n")


def test_mask_calvings_new_condition_is_refused_only_where_it_acts() -> None:
    """Mask calving's extensional-stress condition is refused only where it acts.

    MALI 175ca1c47's mask calving calves only where the resistive stress exceeds the hydrofracture
    threshold when the extensional-stress option is set (mpas_li_calving.F:4520-4600); it is not
    implemented, so it is refused with the mask on, and inert with it off (the Antarctic
    configuration).
    """
    base = (
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
        "config_flowLawExponent = 3.0\n"
    )
    for mask, req in ((".false.", ".true."), (".true.", ".false.")):
        config_from_namelist(
            base + f"config_apply_calving_mask = {mask}\n"
            f"config_require_extensional_stresses_for_mask_calving = {req}\n"
        )
    with pytest.raises(NotImplementedError, match="hydrofracture"):
        config_from_namelist(
            base + "config_apply_calving_mask = .true.\n"
            "config_require_extensional_stresses_for_mask_calving = .true.\n"
        )


def test_the_force_interval_is_the_calendars_where_the_calendar_sets_its_length() -> None:
    """The force interval is the calendar's where the calendar sets its length.

    The Antarctic case's one-month force interval on 'gregorian' becomes the alarm's instants as
    MALI's clock rings them (31, 29, 31, 30, 31, 30 days from 2008-01-01), with no year interval to
    misread; 'noleap' with a year interval is a year interval with no grid; and 'noleap' months are
    a noleap grid. An interval in days stays refused.
    """
    base = (
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
        "config_flowLawExponent = 3.0\n"
    )
    day = 86400
    run = "config_start_time = '2008-01-01_00:00:00'\nconfig_stop_time = '2008-07-01_00:00:00'\n"
    g = config_from_namelist(
        base + run + "config_calendar_type = 'gregorian'\n"
        "config_adaptive_timestep_force_interval = '0000-01-00_00:00:00'\n"
    )
    assert g.calendar == "gregorian" and g.adaptive_force_interval is None
    spans = [
        b - a
        for a, b in zip(
            (0,) + cast("tuple[int, ...]", g.adaptive_force_boundaries_s),
            cast("tuple[int, ...]", g.adaptive_force_boundaries_s),
        )
    ]
    assert spans == [d * day for d in (31, 29, 31, 30, 31, 30)]
    assert g.run_end_s == 182 * day and g.run_years is None
    y = config_from_namelist(
        base + "config_start_time = '2000-01-01_00:00:00'\n"
        "config_stop_time = '2015-01-01_00:00:00'\n"
        "config_adaptive_timestep_force_interval = '0001-00-00_00:00:00'\n"
    )
    assert y.calendar == "noleap" and y.adaptive_force_interval == 1.0
    assert y.adaptive_force_boundaries_s is None and y.run_years == 15
    m = config_from_namelist(
        base + run + "config_adaptive_timestep_force_interval = '0000-01-00_00:00:00'\n"
    )
    assert (
        m.adaptive_force_interval is None
        and cast("tuple[int, ...]", m.adaptive_force_boundaries_s)[1] == 59 * day
    )
    with pytest.raises(NotImplementedError):
        config_from_namelist(
            base + run + "config_adaptive_timestep_force_interval = '0000-00-10_00:00:00'\n"
        )
