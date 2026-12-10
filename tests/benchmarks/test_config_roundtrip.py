"""The variant selectors' mode values, parsed end to end: 0 solves.

A gate that injects the resolved value into `static` never parses the config string as a
configuration. The FO modes are not MALI options: they live in the FO-owned `namelist.jaxmali`
beside the deck (`core.config.FO_MODES`, each keyed to the MALI option it refines), and
`namelist.landice` stays MALI's, untouched and valid to both parsers. Each row here writes the value
into a real bundle's FO mode file and asserts the resolved selection lands on the
static/grid/config: the front-door path a user's case directory takes.

The smooth default's inversion rides the same rows: where a mode's default is the smooth variant, an
absent file or key selects it, and MALI's kernel is the explicit 'none' ("selecting 'none'
reproduces MALI bitwise" is the standing default-identity property, deliberately exercised; its
1-ulp vmap-vs-serial finding is dispositioned in `test_fo_structural`'s two-arm clause with the
mechanism and support named).
"""

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    import pathlib
    from typing import Any, TypedDict

    import jax

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh

    _MismipBmbProviderOptions = TypedDict(
        "_MismipBmbProviderOptions", {"rho_ice": float, "rho_ocean": float, "sea_level": float}
    )

pytestmark = pytest.mark.benchmark

_BUNDLE = "assemblytruth_mismip8km"


def _bundle_with_fo(
    suite_bundle: Callable[[str], str], tmp_path: "pathlib.Path", **modes: str
) -> str:
    """A bundle copy whose FO modes are set in `namelist.jaxmali`.

    MALI's namelist is byte-identical (symlinked), which is the point of the FO modes' own file.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
        **modes: Each FO mode's value, by name.

    Returns:
        The copy's directory.
    """
    src = suite_bundle(_BUNDLE)
    vroot = os.path.join(str(tmp_path), "bundle")
    os.makedirs(vroot)
    for f in cast("Any", os.listdir(src)):
        os.symlink(os.path.join(src, f), os.path.join(vroot, f))
    assert not os.path.exists(os.path.join(src, "namelist.jaxmali")), (
        "fixture already carries an FO mode file"
    )
    with open(os.path.join(vroot, "namelist.jaxmali"), "w") as f:
        for k, v in modes.items():
            f.write(f"    {k} = '{v}'\n")
    return vroot


def _config_of(root: str) -> "Config":
    from jaxmali.core.config import config_from_template

    return config_from_template(root)


def test_the_fo_modes_are_not_mali_namespace_and_the_deck_refuses_them(
    suite_bundle: Callable[[str], str], tmp_path: "pathlib.Path"
) -> None:
    """The FO modes are not MALI's namespace, and the deck refuses them.

    The namespace is closed: a `config_*` smoothing key in MALI's namelist is untriaged and the
    coverage contract refuses the file — the deck can never again carry FO's configuration.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
    """
    from jaxmali.core.config import config_from_namelist
    from jaxmali.core.variants import FO_MODES

    src = suite_bundle(_BUNDLE)
    nml = open(os.path.join(src, "namelist.landice")).read()
    with pytest.raises(NotImplementedError, match="config_glp_smoothing"):
        config_from_namelist(nml + "\n    config_glp_smoothing = 'cut'\n")
    # and every mode names the MALI option it refines, resolvably — the
    # sub-option relationship expressed rather than five flat keys
    from jaxmali.core import coverage

    surface = set(coverage.SUPPORTED) | set(coverage.CONSTRAINED)
    # MALI's velocity cap is the default and its option `config_unrealistic_velocity` is SUPPORTED,
    # so every mode's parent is on the supported/constrained surface, with no exception
    for key, spec in FO_MODES.items():
        assert spec["refines"], f"{key} names no parent option"
        for parent in spec["refines"]:
            assert parent in surface, (
                f"{key} claims to refine {parent!r}, which is not in the "
                "reader's supported/constrained surface — the relationship "
                "must stay assertable"
            )


@pytest.mark.parametrize(
    "value,resolved",
    [
        ("none", "hard"),
        ("area", "area"),
        ("area_ste", "area_ste"),
        ("cut", "cut"),
        ("smooth", "smooth"),
        ("ste", "ste"),
    ],
)
def test_glp_smoothing_round_trips_from_the_fo_mode_file(
    suite_bundle: Callable[[str], str], tmp_path: "pathlib.Path", value: str, resolved: str
) -> None:
    """`glp_smoothing` round-trips from the FO mode file.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
        value: The mode's value.
        resolved: What the static's `glp_mode` reads.
    """
    from jaxmali.solver.fo.assembly import fo_static

    root = _bundle_with_fo(suite_bundle, tmp_path, glp_smoothing=value)
    st = fo_static(root)
    assert st.params["glp_mode"] == resolved, (
        f"glp_smoothing = '{value}' resolved to {st.params['glp_mode']!r}, "
        f"expected {resolved!r} — the front-door parse does not reach the model"
    )


@pytest.mark.parametrize(
    "setting",
    [
        ("fed_tip_rule", "none", "fed_tip", False),
        ("fed_tip_rule", "ceiling", "fed_tip", True),
        ("free_component_rule", "none", "free_component_out", False),
        ("free_component_rule", "out_of_solve", "free_component_out", True),
        ("velocity_cap_rule", "none", "velocity_cap_rule", "none"),
        ("velocity_cap_rule", "limit_fast_ice", "velocity_cap_rule", "limit_fast_ice"),
        ("negative_layer_rule", "none", "negative_layer_rule", "none"),
        ("negative_layer_rule", "mali_loop", "negative_layer_rule", "mali_loop"),
        ("dirichlet_thickness_rule", "none", "dirichlet_thickness_rule", "none"),
        ("dirichlet_thickness_rule", "held", "dirichlet_thickness_rule", "held"),
        # what an SSP-RK step combines its stages with, read by model.ssp_rk_process
        ("rk_prev_rule", "before_face_melt", "rk_prev_rule", "before_face_melt"),
        ("rk_prev_rule", "after_face_melt", "rk_prev_rule", "after_face_melt"),
        ("budget_closure_rule", "mali", "budget_closure_rule", "mali"),
        ("budget_closure_rule", "per_step", "budget_closure_rule", "per_step"),
        # the three step rules (config), read by Model.from_case and the continuity, thermal and
        # face-melt processes
        ("smb_step_rule", "read", "smb_step_rule", "read"),
        ("smb_step_rule", "window_mean", "smb_step_rule", "window_mean"),
        ("sat_step_rule", "read", "sat_step_rule", "read"),
        ("sat_step_rule", "window_mean", "sat_step_rule", "window_mean"),
        ("runoff_step_rule", "read", "runoff_step_rule", "read"),
        ("runoff_step_rule", "window_mean", "runoff_step_rule", "window_mean"),
    ],
    ids=lambda setting: "-".join(map(str, setting)),
)
def test_the_front_variants_and_the_cap_round_trip_from_the_fo_mode_file(
    suite_bundle: Callable[[str], str],
    tmp_path: "pathlib.Path",
    setting: tuple[str, str, str, bool | str],
) -> None:
    """The front variants and the cap round-trip from the FO mode file.

    Three modes, driven from the FO mode file to the field each sets: the front rules to the solver
    static (`fo_static`, which reads `namelist.jaxmali` beside the deck), MALI's velocity cap to the
    config (`config_from_template`), where the factory's wrapper reads it. The census row below
    holds every value driven.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
        setting: The FO mode, its value, the static's or the configuration's field it sets, and
            what that field reads.
    """
    key, value, field, resolved = setting

    from jaxmali.core.config import config_from_template
    from jaxmali.solver.fo.assembly import fo_static

    root = _bundle_with_fo(suite_bundle, tmp_path, **{key: value})
    if field in (
        "velocity_cap_rule",
        "negative_layer_rule",
        "dirichlet_thickness_rule",
        "rk_prev_rule",
        "budget_closure_rule",
        "smb_step_rule",
        "sat_step_rule",
        "runoff_step_rule",
    ):
        got = getattr(config_from_template(root), field)
    else:
        got = getattr(fo_static(root), field)
    assert got == resolved, (
        f"{key} = '{value}' resolved {field} to {got!r}, expected {resolved!r} — the "
        "front-door parse does not reach the model"
    )


def test_glp_smoothing_defaults_to_the_smooth_one(
    suite_bundle: Callable[[str], str], tmp_path: "pathlib.Path"
) -> None:
    """The `glp_smoothing` default is the smooth one, and its 'none' is Albany's boolean.

    The smooth default's inversion for the coverage-class selector: an absent FO mode file resolves
    'cut' (the exact integral), and the explicit 'none' is Albany's boolean, the pinned reference
    arm, whose residual genuinely differs on a GL-straddling bundle.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
    """
    import dataclasses

    import jax.numpy as jnp

    from jaxmali.solver.fo import fo_grid_from_bank, fo_residual
    from jaxmali.solver.fo.assembly import fo_static

    src = suite_bundle(_BUNDLE)
    root = _bundle_with_fo(suite_bundle, tmp_path, glp_smoothing="none")
    st = fo_static(root)
    assert st.params["glp_mode"] == "hard"
    grid, fields = fo_grid_from_bank(src)  # the absent-file default: 'cut'
    assert grid.glp_mode == "cut", (
        f"an absent FO mode file resolved glp to {grid.glp_mode!r} — the smooth "
        "default (clause 2, flip 5) regressed"
    )
    dv = fields.get("dirichlet_values")
    f0 = {k: v for k, v in fields.items() if k != "dirichlet_values"}
    rng = np.random.default_rng(3)
    u = 1.0e-2 * rng.standard_normal((np.asarray(grid.coords).shape[0], 2))
    r_absent = np.asarray(fo_residual(jnp.asarray(u), grid, f0, dirichlet_values=dv))
    # 'none' is Albany's boolean: bitwise an explicitly-hard grid...
    grid_none = dataclasses.replace(grid, glp_mode=st.params["glp_mode"])
    r_none = np.asarray(fo_residual(jnp.asarray(u), grid_none, f0, dirichlet_values=dv))
    grid_hard = dataclasses.replace(grid, glp_mode="hard")
    r_hard = np.asarray(fo_residual(jnp.asarray(u), grid_hard, f0, dirichlet_values=dv))
    np.testing.assert_array_equal(r_none, r_hard)
    # ... and the absent-file 'cut' model genuinely differs on the GL band
    assert not np.array_equal(r_absent, r_hard), (
        "the absent-file grid's residual is bitwise the boolean's — either the "
        "mode is severed or mismip8km's GL band no longer straddles"
    )


def test_dynamic_extent_smoothing_defaults_to_none(
    suite_bundle: Callable[[str], str], tmp_path: "pathlib.Path"
) -> None:
    """The smooth default's inversion is reverted for the dynamic-extent selector.

    An absent FO mode file resolves 'none' (MALI's hard boolean), and the ramp is the explicit
    'inherit'. The variant fails the jump invariant: across the six-cell flip set it inverts the
    sign on 4 of 6 and enlarges the magnitude on 4 of 6 (ratio median -0.41 over [-4.16, +1.14]),
    and `scale_separated` flags its uphill half. Both halves of the parse are asserted; only which
    one is the default moved.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
    """
    from jaxmali.solver.fo.assembly import fo_static

    st_abs = fo_static(suite_bundle(_BUNDLE))
    assert st_abs.dyn_extent_width is None, (
        f"an absent FO mode file resolved dynamic_extent_smoothing to "
        f"{st_abs.dyn_extent_width!r} — the jump invariant reverted this default to 'none' because "
        "the variant ENLARGES and INVERTS the jump it exists to remove"
    )
    st = fo_static(_bundle_with_fo(suite_bundle, tmp_path, dynamic_extent_smoothing="inherit"))
    assert st.dyn_extent_width is not None and st.dyn_extent_width == float(st.dynamic_thickness), (
        f"the EXPLICIT 'inherit' resolved to {st.dyn_extent_width!r} — the variant must "
        "stay selectable; it is refused as a DEFAULT, not removed"
    )


def test_marine_extension_smoothing_defaults_to_none(
    suite_bundle: Callable[[str], str], tmp_path: "pathlib.Path"
) -> None:
    """Reverted: 'none', MALI's hard argmin, is the default, and the softmin the explicit choice.

    It reverts on the criterion rather than on a measurement: `scale_separated` flags it (a score
    difference gated by a width built from the max of the same differences), and a flagged site may
    not be a default. Its jump invariant is unmeasured, because 4 of 5 staged bundles are degenerate
    on this axis, so it reverts unmeasured, which is the conservative direction. The behavioural
    halves are standing gates (softmin bitwise the argmin at degenerate targets, the
    default-identity row's driver, and the selection-flip prediction).

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
    """
    from jaxmali.solver.fo.assembly import fo_static

    assert fo_static(suite_bundle(_BUNDLE)).marine_ext_softmin is False, (
        "an absent FO mode file selected the softmin — the jump invariant reverted this default"
    )
    st = fo_static(_bundle_with_fo(suite_bundle, tmp_path, marine_extension_smoothing="none"))
    assert st.marine_ext_softmin is False
    # and the explicit 'softmin' drives end-to-end too (not only the default)
    root2 = os.path.join(str(tmp_path), "bundle2")
    os.makedirs(root2)
    for f in cast("Any", os.listdir(suite_bundle(_BUNDLE))):
        os.symlink(os.path.join(suite_bundle(_BUNDLE), f), os.path.join(root2, f))
    with open(os.path.join(root2, "namelist.jaxmali"), "w") as f:
        f.write("    marine_extension_smoothing = 'softmin'\n")
    assert fo_static(root2).marine_ext_softmin is True


def test_lateral_front_smoothing_round_trips_and_REFUSES_without_a_superset(
    suite_bundle: Callable[[str], str], tmp_path: "pathlib.Path"
) -> None:
    """The lateral split round-trips, and refuses without a superset.

    `lateral_front_smoothing` is the selector for the smooth calving-front sideset membership, and
    it is a separate key for a reason that is a defect rather than a taxonomy preference.

    The defect it closes. A smooth lateral weight that engages on `capacity_lateral is not None`
    alone engages on the lateral superset being supplied. The superset is a structural allocation
    and is bitwise inert at 0/1 weights, so wiring it, a change with no numerical consequence by
    construction, would silently switch on fractional hydrostatic pressure at the calving front. A
    structural allocation and a boundary condition are not one decision.

    'none' is the default, and it is not an inverted smooth default: the mode has never run on any
    default path (`fo_static` supplies no superset; the trajectory union is refused as a production
    default), so shipping it on would ship an unmeasured BC.

    And it raises rather than degrading. On a per-state pair set the sideset is rebuilt host-side at
    every state, so the membership carries no crossing derivative however smooth the weight (share
    moved +0.0007 while the base-state forward drift grew 0.3615 -> 0.4216 max). A mode that quietly
    did nothing there would read as a working capability.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
    """
    import numpy as np
    import pytest as _pytest

    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static

    assert fo_static(suite_bundle(_BUNDLE)).lateral_smoothing is False, (
        "an absent FO mode file selected the lateral front BC — it has never run "
        "on a default path and must not start by omission"
    )
    st_none = fo_static(_bundle_with_fo(suite_bundle, tmp_path, lateral_front_smoothing="none"))
    assert st_none.lateral_smoothing is False
    root2 = os.path.join(str(tmp_path), "bundle_lat")
    os.makedirs(root2)
    for f in cast("Any", os.listdir(suite_bundle(_BUNDLE))):
        os.symlink(os.path.join(suite_bundle(_BUNDLE), f), os.path.join(root2, f))
    with open(os.path.join(root2, "namelist.jaxmali"), "w") as f:
        f.write("    lateral_front_smoothing = 'derived'\n")
        f.write("    dynamic_extent_smoothing = 'inherit'\n")
    st = fo_static(root2)
    assert st.lateral_smoothing is True, "the EXPLICIT 'derived' did not reach the model"

    # the refusal, driven end-to-end: `fo_static` supplies no lateral superset, so
    # building a grid at this configuration must raise — not silently fall back.
    with _pytest.raises(ValueError, match="LATERAL SUPERSET"):
        fo_grid_at_state(st)

    # ...and with a superset it builds and the weight is real (0/1 here, because
    # the superset is this one state's own margin — the fractional case is the
    # transient arm's, which needs a trajectory).
    from jaxmali.solver.fo.assembly import capacity_lateral_union

    cap = capacity_lateral_union(st_none, [np.asarray(st_none.h_file)])
    assert cap.shape[0] > 0, "the fixture has no margin sideset at all"
    g, _f, _fg = cast("tuple", fo_grid_at_state(st._replace(capacity_lateral=cap)))
    w = np.asarray(g.lateral_weight)
    assert w.size and float(w.sum()) > 0.0, "the lateral weight is empty or identically zero"


def test_margin_membership_smoothing_round_trips_and_is_OFF_on_a_measured_trade(
    suite_bundle: Callable[[str], str],
    tmp_path: "pathlib.Path",
) -> None:
    """The margin split round-trips, and is off on a measured trade.

    Unlike every other 'none' default in this file, this one is not a capability that is missing: it
    is a capability that is built, measured, and refused, and the refusal is a number.

    What it does: `MASK_DYNAMIC_MARGIN` reaches the uphill factor as a precomputed boolean, so under
    the marine-margin variant `keep` still jumps by a full 1.0 on 3 file edges at a crossing: a
    boolean multiplying a smooth factor is still a boolean. Its "stays hard" reason is refuted by
    the source (`extent`'s `MASK_MARGIN` is ice-presence; `MASK_DYNAMIC_MARGIN` keys on the dynamic
    bit). With it on, the forward jump's median ratio falls 0.0965 -> 0.0386 and enlarged goes 3/6
    -> 0/6.

    Why it is off: it costs 8.500 % of the share numerator with the denominator bitwise unchanged
    (`||v_fd||^2 = 8.0763675936e+00` in both arms: it is not a basis shift), concentrated on 32 of
    6513 edges, and the width remedy is refuted (both arms collapse together at 0.25x). Two closed
    gates go red.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
    """
    from jaxmali.solver.fo.assembly import fo_static

    assert fo_static(suite_bundle(_BUNDLE)).margin_smoothing is False, (
        "an absent FO mode file selected the margin membership — it is refused on a "
        "measured gradient-share cost and must not arrive by omission"
    )
    st_none = fo_static(_bundle_with_fo(suite_bundle, tmp_path, margin_membership_smoothing="none"))
    assert st_none.margin_smoothing is False
    root2 = os.path.join(str(tmp_path), "bundle_margin")
    os.makedirs(root2)
    for f in cast("Any", os.listdir(suite_bundle(_BUNDLE))):
        os.symlink(os.path.join(suite_bundle(_BUNDLE), f), os.path.join(root2, f))
    with open(os.path.join(root2, "namelist.jaxmali"), "w") as f:
        f.write("    margin_membership_smoothing = 'derived'\n")
    assert fo_static(root2).margin_smoothing is True, (
        "the EXPLICIT 'derived' did not reach the model — a refusal nobody can lift "
        "is indistinguishable from a capability nobody built"
    )


def _bmb_fixture() -> tuple["Mesh", np.ndarray, np.ndarray]:
    """A five-cell chain whose fence cell straddles flotation.

    5-cell chain: a straddling fence cell (0.52 m above flotation — inside the inherited width's
    half-support) walls an isolated melting shelf (1) off from the open ocean (4); cell 3 is a
    connected melting shelf. The hard fill reads conn[1] = 0 exactly; the smooth fill leaks through
    the fence's flotation fraction — melt[1] != 0 is engagement, not a tolerance.

    Returns:
        The mesh, the bed and the thickness.
    """
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    mesh = synthetic_planar_mesh(5, 1)
    bed = np.array([-50.0, -500.0, -50.0, -500.0, -500.0])
    h = np.array([57.0, 150.0, 57.0, 150.0, 0.0])
    return mesh, bed, h


def test_bmb_flotation_smoothing_defaults_to_the_smooth_one(
    suite_bundle: Callable[[str], str], tmp_path: "pathlib.Path"
) -> None:
    """The BMB flotation selector's default is the smooth one, and its 'none' is MALI's kernel.

    (a) an absent FO mode file resolves 'inherit' and the provider behaves as the variant; (b)
    'none' reproduces MALI's kernel bitwise against a config-less provider; (c) the width resolves
    to config_dynamic_thickness — the MALI option this mode refines, never a number anyone typed.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
    """
    import jax.numpy as jnp

    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations.melt import (
        bmb_flotation_width_from_config,
        mismip_bmb_provider,
    )

    mesh, bed, h = _bmb_fixture()
    st = ModelState(H=jnp.asarray(h), u_edge=jnp.zeros(mesh.n_edges))

    cfg_abs = _config_of(suite_bundle(_BUNDLE))
    assert cfg_abs.bmb_flotation_smoothing == "inherit"
    assert bmb_flotation_width_from_config(cfg_abs) == cfg_abs.dynamic_thickness
    rho: _MismipBmbProviderOptions = dict(
        rho_ice=cfg_abs.rho_ice, rho_ocean=cfg_abs.rho_ocean, sea_level=cfg_abs.sea_level
    )
    hard = np.asarray(mismip_bmb_provider(mesh, bed, **rho)(0.0, st))
    absent = np.asarray(mismip_bmb_provider(mesh, bed, config=cfg_abs, **rho)(0.0, st))
    assert hard[1] == 0.0 and absent[1] < 0.0, (
        "the absent-file provider did not engage the variant on the "
        "straddling fence — the smooth default is not reaching the model"
    )

    cfg_none = _config_of(_bundle_with_fo(suite_bundle, tmp_path, bmb_flotation_smoothing="none"))
    assert cfg_none.bmb_flotation_smoothing == "none"
    none = np.asarray(mismip_bmb_provider(mesh, bed, config=cfg_none, **rho)(0.0, st))
    np.testing.assert_array_equal(none, hard)


def _front_fixture() -> tuple["Mesh", np.ndarray, np.ndarray]:
    """The collar chain, whose smooth path reads fractional berg weight at the base state.

    The collar chain `test_front_mass_contract.py` built (grounded seeds | floating dynamic collar
    strictly inside the ramp | thick floating shelf): the smooth path reads fractional berg weight
    at the base state, so the two modes differ without any probe.

    Returns:
        The mesh, the bed and the thickness.
    """
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    mesh = synthetic_planar_mesh(8, 1)
    bed = np.array([-10.0, -10.0, -800.0, -800.0, -800.0, -800.0, -800.0, -800.0])
    h = np.array([100.0, 100.0, 12.5, 15.0, 17.5, 100.0, 100.0, 100.0])
    return mesh, bed, h


def test_front_maintenance_smoothing_defaults_to_the_smooth_one(
    suite_bundle: Callable[[str], str], tmp_path: "pathlib.Path"
) -> None:
    """The front-maintenance selector's default is the smooth one, and its 'none' the boolean path.

    (a) an absent FO mode file resolves 'derived' and the process moves H at the collar base state;
    (b) 'none' is bitwise the boolean path (nothing removed at base).

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the bundle's copies are written.
    """
    import jax.numpy as jnp

    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations.front import remove_icebergs_process

    mesh, bed, h = _front_fixture()
    st = ModelState(H=jnp.asarray(h, dtype=jnp.float64), u_edge=jnp.zeros(mesh.n_edges))
    proc = remove_icebergs_process(bed)

    cfg_abs = _config_of(suite_bundle(_BUNDLE))
    assert cfg_abs.front_maintenance_smoothing == "derived"
    absent = np.asarray(proc(mesh, cfg_abs, st, Controls(), 1.0, cast("jax.Array", 0.0)).H)

    cfg_none = _config_of(
        _bundle_with_fo(suite_bundle, tmp_path, front_maintenance_smoothing="none")
    )
    assert cfg_none.front_maintenance_smoothing == "none"
    hard = np.asarray(proc(mesh, cfg_none, st, Controls(), 1.0, cast("jax.Array", 0.0)).H)
    np.testing.assert_array_equal(hard, np.asarray(st.H))
    assert not np.array_equal(absent, hard), (
        "the absent-file process did not engage the variant — the smooth "
        "default is not reaching the process"
    )


# ---------------------------------------------------------------------------
# The named configs: resolution identity, 0 solves.
#
# The point is not that the pin and the file agree: the pin delegates to the file, so that
# comparison is an identity and cannot fail. What can fail, and what this row asserts:
#
#   (a) the mali file resolves to MALI's kernel on every named field. The pin is
#       the reference here, not the mechanism: this catches the file drifting,
#       and it catches a new mode whose 'none' value does not actually reach a
#       field — the shape that would make a hard arm silently soft;
#   (b) every declared mode reaches a field. A mode nobody consumes is a
#       supported option that does nothing;
#   (c) which arms are distinct, reported rather than assumed.
# ---------------------------------------------------------------------------


def _resolved(root: str, modes: dict[str, str]) -> dict[str, object]:
    """The fields a named configuration's FO modes set, as a comparable dict.

    The (static, config) a named configuration resolves to, as a comparable dict of the fields the
    FO modes actually set.

    Args:
        root: The bundle.
        modes: The configuration's FO modes.

    Returns:
        Each field's value, by name.
    """
    from jaxmali.core.config import config_from_template, config_with_fo_modes
    from jaxmali.solver.fo.assembly import apply_fo_modes, fo_static

    st = apply_fo_modes(fo_static(root), modes)
    cfg = config_with_fo_modes(config_from_template(root), modes)
    return {
        "glp_mode": st.params["glp_mode"],
        "dyn_extent_width": st.dyn_extent_width,
        "marine_ext_softmin": st.marine_ext_softmin,
        "lateral_smoothing": st.lateral_smoothing,
        "margin_smoothing": st.margin_smoothing,
        "bmb_flotation_smoothing": cfg.bmb_flotation_smoothing,
        "front_maintenance_smoothing": cfg.front_maintenance_smoothing,
        # the two front variants (static) and MALI's velocity cap (config)
        "fed_tip": st.fed_tip,
        "free_component_out": st.free_component_out,
        "velocity_cap_rule": cfg.velocity_cap_rule,
        # the negative-layer rule (config), MALI-run fixtures' arithmetic in every file
        "negative_layer_rule": cfg.negative_layer_rule,
        # the Dirichlet thickness rule (config), MALI's advected rim in every file
        "dirichlet_thickness_rule": cfg.dirichlet_thickness_rule,
        # the SSP-RK step's combination (config), MALI's in every file
        "rk_prev_rule": cfg.rk_prev_rule,
        # the budget's closure members (config), MALI's members alone in every file
        "budget_closure_rule": cfg.budget_closure_rule,
        # the three step rules (config), the record in force everywhere
        "smb_step_rule": cfg.smb_step_rule,
        "sat_step_rule": cfg.sat_step_rule,
        "runoff_step_rule": cfg.runoff_step_rule,
    }


def test_rung1_the_named_configs_resolve_and_every_mode_reaches_a_field(
    suite_bundle: Callable[[str], str],
) -> None:
    """The named configs, 0 solves: what the production arms are, checked rather than assumed.

    `configs/smooth.jaxmali` and the resolver defaults are the same model, key for key. They are not
    required to stay that way, and the file is what makes the difference visible when they diverge,
    which is why every production gate selects a file: a gate inheriting defaults would silently
    change model when a default changes.

    And `select_variant_modes` is not any file. It sets `dynamic_extent_smoothing` and
    `marine_extension_smoothing` on, which both files hold at 'none' (they fail the jump invariant).
    So the banked `smooth` arm belongs to that mutation and not to `configs/smooth.jaxmali`.
    Asserted below, because reading the banked number as the smooth file's is a one-line mistake
    that would make a real measurement look already-taken.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    from jaxmali.core.config import config_from_template, fo_modes_from_text
    from jaxmali.core.variants import FO_MODES
    from jaxmali.reference import (
        named_config_modes,
        pin_mali_config,
        pin_mali_modes,
        select_variant_modes,
    )
    from jaxmali.solver.fo.assembly import fo_static

    root = suite_bundle(_BUNDLE)
    mali = _resolved(root, named_config_modes("mali"))
    smooth = _resolved(root, named_config_modes("smooth"))
    defaults = _resolved(root, fo_modes_from_text(None))

    # ---- (a) the MALI file is MALI's kernel, field by field -----------------
    assert mali == {
        "glp_mode": "hard",
        "dyn_extent_width": None,
        "marine_ext_softmin": False,
        "lateral_smoothing": False,
        "margin_smoothing": False,
        "bmb_flotation_smoothing": "none",
        "front_maintenance_smoothing": "none",
        # MALI's front rules, and MALI's own cap (the default)
        "fed_tip": False,
        "free_component_out": False,
        "velocity_cap_rule": "limit_fast_ice",
        "negative_layer_rule": "none",
        "dirichlet_thickness_rule": "none",
        "rk_prev_rule": "before_face_melt",
        "budget_closure_rule": "mali",
        "smb_step_rule": "read",
        "sat_step_rule": "read",
        "runoff_step_rule": "read",
    }, f"configs/mali.jaxmali does not resolve to MALI's kernel: {mali}"
    # the pin as reference. It delegates to the same file, so this cannot fail on
    # the resolution — it fails if the pin stops delegating, which is the drift
    # that made three copies of "'inherit' means config_dynamic_thickness".
    st_pin = pin_mali_modes(fo_static(root))
    cfg_pin = pin_mali_config(config_from_template(root))
    assert (
        st_pin.params["glp_mode"],
        st_pin.dyn_extent_width,
        st_pin.marine_ext_softmin,
        st_pin.lateral_smoothing,
        st_pin.margin_smoothing,
        cfg_pin.bmb_flotation_smoothing,
        cfg_pin.front_maintenance_smoothing,
    ) == tuple(
        mali[k]
        for k in (
            "glp_mode",
            "dyn_extent_width",
            "marine_ext_softmin",
            "lateral_smoothing",
            "margin_smoothing",
            "bmb_flotation_smoothing",
            "front_maintenance_smoothing",
        )
    ), "pin_mali_modes/pin_mali_config no longer agree with configs/mali.jaxmali"

    # ---- (b) every mode reaches a field -------------------------------------
    # A mode whose supported values all resolve to the same state is inert: the
    # namelist accepts it, the census counts it, and nothing downstream moves.
    inert = []
    for key, spec in FO_MODES.items():
        seen = set()
        for value in sorted(spec["values"]):
            r = _resolved(root, {key: value})
            seen.add(tuple(sorted(r.items(), key=lambda kv: kv[0])))
        if len(seen) < 2:
            inert.append(key)
    assert not inert, (
        f"FO modes that reach NO field: {inert}. Every supported value resolves to "
        "the same (static, config), so the option is accepted and does nothing — a "
        "closed capability unreachable from any deck, which is the shape"
    )

    # ---- (c) which arms are distinct, reported ------------------------------
    assert mali != smooth, "the two shipped files resolve to the SAME model"
    same_as_defaults = smooth == defaults
    st_var = select_variant_modes(fo_static(root))
    assert st_var.dyn_extent_width is not None and st_var.marine_ext_softmin, (
        "select_variant_modes no longer turns the marine-margin ramp and the softmin "
        "on — the banked `smooth` arm is defined by what it drives"
    )
    assert (st_var.dyn_extent_width, st_var.marine_ext_softmin) != (
        smooth["dyn_extent_width"],
        smooth["marine_ext_softmin"],
    ), (
        "select_variant_modes now resolves to configs/smooth.jaxmali — if that is "
        "intended, the banked `smooth` numbers become the FILE's and this row's "
        "warning is stale; if it is not, a mutation has drifted onto a shipped file"
    )
    print(
        f"\nRUNG 1 RESOLUTION IDENTITY [{_BUNDLE}], {len(FO_MODES)} modes, 0 solves:\n"
        f"  configs/mali.jaxmali   -> MALI's kernel on all {len(mali)} fields; the pin AGREES "
        f"(it delegates)\n"
        f"  configs/smooth.jaxmali -> glp={smooth['glp_mode']}, "
        f"bmb={smooth['bmb_flotation_smoothing']}, "
        f"front={smooth['front_maintenance_smoothing']}, the other four at MALI's kernel\n"
        f"  resolver DEFAULTS      -> "
        + (
            "IDENTICAL to the smooth file, key for key"
            if same_as_defaults
            else "DISTINCT from both files"
        )
        + f"\n  select_variant_modes   -> NOT a file: dyn_extent and marine_extension ON, "
        f"which both files hold at 'none'\n"
        f"  every one of the {len(FO_MODES)} modes reaches a resolved field"
    )


def test_the_fo_mode_surface_census() -> None:
    """Every declared FO mode value is driven end to end by a row in this file.

    The FO mode surface's own coverage row: the readiness matrix is keyed on MALI's surface, so the
    FO file is its own denominator. A value added to `FO_MODES` without a round-trip row fails here,
    which makes the lock-step structural.
    """
    import pathlib

    from jaxmali.core.variants import FO_MODES

    txt = pathlib.Path(__file__).read_text()
    missing = []
    for key, spec in FO_MODES.items():
        for v in spec["values"]:
            # driven = the value appears quoted within 600 chars of its key (the census's own
            # co-location rule)
            hit = False
            start = 0
            while True:
                j = txt.find(key, start)
                if j < 0:
                    break
                window = txt[max(0, j - 600) : j + 600]
                if f"'{v}'" in window or f'"{v}"' in window:
                    hit = True
                    break
                start = j + 1
            if not hit:
                missing.append(f"{key} = {v}")
    assert not missing, (
        f"FO mode values with no round-trip row in this file: {missing} — "
        "a declared mode nobody can drive from the FO file has never run as "
        "a configuration"
    )
