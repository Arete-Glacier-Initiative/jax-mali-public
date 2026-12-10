"""Mass-continuity step: conservation is exact, sources integrate exactly."""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from continuity_checks import (
    CAP_CFG,
    assert_the_armed_process_limit_discrimination_and_refusal,
    assert_the_f1_and_f2_controls_are_red,
    assert_the_held_derivative_and_the_declaration,
    check_a_capped_ablation_leaves_exactly_zero_and_the_rate_form_does_not,
    check_advect_layers_conserves_volume_and_tracer_content,
    check_advect_layers_single_layer_matches_depth_averaged_step,
    check_apply_mass_balance_layers_basal_accretion_blends_bottom,
    check_apply_mass_balance_layers_blends_and_eats_exactly,
    check_cfl_limit_matches_hand_computation,
    check_cfl_violating_step_is_detected_and_produces_the_pathology,
    check_gradient_through_advect_and_remap_matches_fd,
    check_mass_balance_layers_apply_the_SURFACE_term_before_the_BASAL_term_as_MALI_does,
    check_per_layer_upwind_differs_on_mixed_sign_columns,
    check_per_layer_upwind_equals_depth_averaged_on_same_sign_columns,
    check_source_integrates_exactly,
    check_the_cap_is_bitwise_the_rate_form_wherever_it_does_not_bind,
    check_the_composed_continuity_process_leaves_exactly_zero_on_an_emptied_cell,
    check_the_NEGATIVE_LAYER_DEFAULT_is_the_pre_fix_program_and_the_variant_REDUCES_to_it,
    check_the_vertical_remap_carries_no_nan_gradient_at_an_EMPTY_column,
    check_upwind_advects_downstream,
    check_vertical_remap_restores_sigma_and_conserves_content,
    neg_gradient,
    the_held_fixtures_processes_and_pre_held_source,
    total_volume,
)
from test_fct import (
    FIELDS,
    StepModel,
    assert_step_premises,
    layered_step,
    mali_step,
    read_bank,
)

from jaxmali.conservation.mass import continuity_step
from jaxmali.core.state import ModelState
from jaxmali.mesh.synthetic import synthetic_planar_mesh, uniform_flow_on_edges

if TYPE_CHECKING:
    from jaxmali.mesh.mesh import Mesh


def test_volume_conserved_without_source(mesh: "Mesh", state: ModelState) -> None:
    """Upwind transport with no source conserves the total volume to roundoff.

    Args:
        mesh: The 8 x 6 planar test mesh.
        state: A dome of ice on it.
    """
    u = uniform_flow_on_edges(mesh, vx=50.0, vy=20.0)
    h_new = continuity_step(mesh, state.H, u, smb=jnp.zeros(mesh.n_cells), dt=0.1)
    assert jnp.allclose(total_volume(mesh, h_new), total_volume(mesh, state.H), rtol=1e-12)


def test_source_integrates_exactly(mesh: "Mesh", state: ModelState) -> None:
    """With no flow, the volume gained is the source's integral over the step.

    Args:
        mesh: The 8 x 6 planar test mesh.
        state: A dome of ice on it.
    """
    check_source_integrates_exactly(mesh, state)


def test_upwind_advects_downstream(mesh: "Mesh") -> None:
    """A blob in one cell moves strictly in the flow direction under +x flow.

    Args:
        mesh: The 8 x 6 planar test mesh.
    """
    check_upwind_advects_downstream(mesh)


# ---- the premise: the sigma-remap identity ----------------------------------


def test_per_layer_upwind_equals_depth_averaged_on_same_sign_columns() -> None:
    """The algebraic identity the depth-averaged step rests on, as a test instead of prose.

    With MALI's per-step sigma remap, layerThickness_l = sigma_l * H, so per-layer first-order
    upwind flux is u_l * sigma_l * H_upwind(sign u_l) — and wherever a column's layer velocities
    share sign, the upwind cell is the same for every layer, making the summed per-layer step
    algebraically equal to our depth-averaged step with u_bar = sum_l sigma_l u_l. The companion
    test proves the identity breaks on mixed-sign columns — the gap our scheme neglects, measured
    nil on every fixture (tests/benchmarks/test_premises.py pins those measurements).
    """
    check_per_layer_upwind_equals_depth_averaged_on_same_sign_columns()


def test_per_layer_upwind_differs_on_mixed_sign_columns() -> None:
    """The identity's boundary.

    Reverse one layer's direction and the schemes must separate (different upwind cells per layer)
    — this is what makes the same-sign test able to fail, and it is the term that would become
    load-bearing on genuine depth-reversing flow (none found in the compass landice suite; premises
    pinned per bundle in test_premises.py).
    """
    check_per_layer_upwind_differs_on_mixed_sign_columns()


# ---- CFL guard --------------------------------------------------------------


def test_cfl_limit_matches_hand_computation() -> None:
    """``advective_cfl_max_dt`` is the minimum of 0.5 dc / |u| over the active edges."""
    check_cfl_limit_matches_hand_computation()


def test_cfl_violating_step_is_detected_and_produces_the_pathology() -> None:
    """The check must fire (directive).

    Build a step that violates the criterion and show (a) advective_cfl_max_dt flags it and (b)
    what happens when it fires — first-order upwind over-drains a cell to negative thickness,
    exactly the failure MALI hard-errors on at fixed dt (fe_rk.F:988-994) and our coupled gates'
    H >= 0 residual-safety assert catches from the consequence side.
    """
    check_cfl_violating_step_is_detected_and_produces_the_pathology()


# ---- per-layer advection + sigma remap --------------------------------------


def test_advect_layers_single_layer_matches_depth_averaged_step() -> None:
    """L=1 per-layer advection is the gated depth-averaged step, exactly.

    The general path must reproduce the depth-averaged step bit for bit.
    """
    check_advect_layers_single_layer_matches_depth_averaged_step()


def test_advect_layers_conserves_volume_and_tracer_content() -> None:
    """Per-layer advection conserves the volume and the H*T content, four layers apart."""
    check_advect_layers_conserves_volume_and_tracer_content()


def test_vertical_remap_restores_sigma_and_conserves_content() -> None:
    """The sigma remap restores the layer fractions and conserves each column's H*T content."""
    check_vertical_remap_restores_sigma_and_conserves_content()


def test_gradient_through_advect_and_remap_matches_fd() -> None:
    """The gradient through per-layer advection and the sigma remap matches central FD."""
    check_gradient_through_advect_and_remap_matches_fd()


def test_apply_mass_balance_layers_blends_and_eats_exactly() -> None:
    """MALI's layered application (apply_mass_balance).

    Accumulation blends the surface tracer into the top layer's H*T product; ablation eats layers
    top-down, zeroing fully melted layers' tracers; basal mirrors at the bottom. Hand-computed
    case.
    """
    check_apply_mass_balance_layers_blends_and_eats_exactly()


def test_apply_mass_balance_layers_basal_accretion_blends_bottom() -> None:
    """Basal accretion thickens the bottom layer and blends the basal tracer into it."""
    check_apply_mass_balance_layers_basal_accretion_blends_bottom()


# -----------------------------------------------------------------------------
# the ablation cap leaves exactly zero
# -----------------------------------------------------------------------------
#
# Why this is a `fast`-tier row and not a trajectory gate. The defect's consequence is a discrete
# mask flip, not a thickness error: `H > 0` is the ICE bit, so a cell left at 1e-20 by a capped
# ablation reads iced, and on a long continental run nearly every ICE-bit flip is on a cell with
# |H| < 1e-10. The fixture that would catch it end to end is an hour of compute; the arithmetic that
# causes it is two lines and reproduces on two cells.


def test_a_capped_ablation_leaves_exactly_zero_and_the_rate_form_does_not() -> None:
    """MALI assigns the zero when the term empties a layer (`mpas_li_advection.F:1008-1015`).

    ``layerThickness(iLayer,iCell) = 0.0_RKIND`` when the term empties a layer, and MALI
    reconstructs the applied rate afterwards (`:1017-1020`). Capping the rate instead cannot reach
    zero, because ``dt * (h/dt) != h`` in binary floating point.

    **The fixture is a population, not a witness, and that is the careful part.** The round trip is
    exact for most thicknesses at most dt (for every h when dt is a power of two), so three
    "obvious" values can pass the rate form, i.e. fail to fire on the defect the row targets. At a
    production run's first step (22,498,494 s) about a third of a uniform draw over [1e-6, 3000] m
    leaves a nonzero residue through the code path the row runs (numpy's divide gives another share,
    so the share is read through that path, not a model of it). The row draws 4096 cells and asserts
    the share is materially nonzero. That share is the coverage metric.

    Three asserts, and the middle one is the coverage the row exists for:

    1. the assigned form is exactly 0.0 on every emptied cell;
    2. the rate form is not, on a share of them that is asserted rather than hoped for, and the
       residue is asserted to be at the ulp of the column — so a change that makes the rate form
       exact for a different reason fails here instead of silently voiding the row;
    3. the residue flips the ICE bit (``H > 0``), which is the whole consequence — a zero that is
       merely "small" would be harmless.
    """
    check_a_capped_ablation_leaves_exactly_zero_and_the_rate_form_does_not()


def test_the_cap_is_bitwise_the_rate_form_wherever_it_does_not_bind() -> None:
    """Where the column survives the term, the cap is bitwise the rate form.

    The other direction, and it is what makes the assigned zero a defect fix rather than a behaviour
    change: where the column survives the term, the two expressions are the same expression —
    ``max(source, -h/dt) == source`` — so every un-emptied cell must be bitwise equal. This is the
    row that would fail if the clamp were ever moved somewhere it changes surviving ice.
    """
    check_the_cap_is_bitwise_the_rate_form_wherever_it_does_not_bind()


def test_the_composed_continuity_process_leaves_exactly_zero_on_an_emptied_cell() -> None:
    """The row at the call site: the composed process leaves exactly 0.0 on an emptied cell.

    The two rows above test the arithmetic and not the wiring — `continuity_process` is where the
    production driver enters, and a defect at a call site no row reaches is invisible to the
    arithmetic. Ablation removes the whole column of an iced cell; the process's output must be
    exactly 0.0 there, and the ICE bit therefore off.
    """
    check_the_composed_continuity_process_leaves_exactly_zero_on_an_emptied_cell()


def test_the_armed_continuity_process_is_malis_per_layer_transport_and_reduces_to_the_old_one() -> (
    None
):
    """Per-layer advection at the process level.

    `continuity_process` armed with `layer_fractions` + `layer_velocity_fn` advects MALI's way — per
    layer, each on its own layer-midpoint velocity, summed — and the two arms it has to satisfy are
    opposite in kind.

    1. **The hard limit.** Where a column's layer velocities share a sign the upwind donor is the
       same for every layer and the per-layer sum collapses algebraically onto the depth-averaged
       step. The armed process must then be the unarmed one to roundoff — that is what makes this a
       refinement of the shipping step rather than a different model, and it is asserted rather than
       argued (the two sibling rows above prove the identity for the raw operator; this one proves
       the process inherits it, with the SMB mask and the ablation caps in the path).
    2. **The discrimination.** Reverse one layer and they must separate, or the arming buys nothing
       and the production gate could not fail.
    3. **The pairing refusal.** One of the two arguments without the other cannot advect anything
       and raises, rather than silently running the depth-averaged form — the "chosen, not refused,
       only partly performed" state.
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1.0)
    rng = np.random.default_rng(11)
    assert_the_armed_process_limit_discrimination_and_refusal(mesh, rng)


def test_mass_balance_layers_apply_the_SURFACE_term_before_the_BASAL_term_as_MALI_does() -> None:
    """The order decides the tracer of a column that melts through to its top layer in one step.

    MALI's ``apply_mass_balance`` (``mpas_li_advection.F:984-1070``) runs the surface term first —
    accumulation blended into the top layer, or ablation from the top — and then the basal term.
    Against the other order (both ablations first, both accumulations after) thickness agrees; the
    tracer does not once basal ablation eats into the layer the snow lands in. Hand-computed: three
    1 m layers at 250/252/254 K, +0.4 m of snow at 240 K on top, 2.6 m of basal melt.

      MALI:  top = 1.4 m at (1*250 + 0.4*240)/1.4 = 247.142857 K, then the
             melt takes layers 2 and 1 and 0.6 m of the top -> 0.8 m at 247.14 K
      other: the melt leaves 0.4 m of the top at 250 K, then the snow blends
             into that -> 0.8 m at (0.4*250 + 0.4*240)/0.8 = 245.0 K

    2.14 K on a three-layer column. The other order is kept in the row as the negative control —
    the same guarded blend in the other sequence — so the row proves it can fail; and on a column
    whose melt stops below the top layer the two orders are asserted bitwise, so the order moves no
    other column.
    """
    check_mass_balance_layers_apply_the_SURFACE_term_before_the_BASAL_term_as_MALI_does()


def test_the_vertical_remap_carries_no_nan_gradient_at_an_EMPTY_column() -> None:
    """The where-NaN trap in `vertical_remap`.

    Dividing the rebinned content by ``jnp.maximum(h_new, 1e-300)`` and selecting the result with
    ``where(h > 0, ...)`` gives a clean, discarded 0 at an empty column; the derivative with respect
    to ``h_new`` is ``-ht_sum / max(h_new, 1e-300)**2``, and 1e-300 squared underflows to 0.0 in
    f64, so reverse mode forms 0/0 = NaN at every empty column and multiplies it by the where's zero
    cotangent. A gradient probe sorted by `argsort(-|g|)` misses it (NaN sorts last); the FO
    transpose solve meets it as PETSc's NaN-or-Inf divergence on the first backward pass through a
    trajectory that empties a column.

    `vertical_remap` guards the denominator with the consumer's own mask —
    ``where(keep, h_new, 1.0)`` where ``keep`` is exactly what the result is selected by — so every
    selected value is bitwise the floored spelling's by construction. Both halves asserted: no
    non-finite gradient entry, and the fixture really has empty and full columns. The negative
    control is the floored denominator, evaluated in-row, which must produce the NaN — the
    instrument can fail on the thing it names.
    """
    check_the_vertical_remap_carries_no_nan_gradient_at_an_EMPTY_column()


# ---- MALI's apply_mass_balance on A layer the upwind step left at or BELOW zero ----


@pytest.fixture(name="negative_bank", scope="module")
def _negative_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict, str]:
    """The negative-layer bank (`test_fct.read_bank`).

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.

    Returns:
        The arrays, each run's options, and the grid file.
    """
    return read_bank(mali_bank, tmp_path_factory.mktemp("negative_layer"), "mali_negative_layer")


def test_a_NEGATIVE_layer_takes_MALIs_apply_mass_balance_after_the_remap_with_a_FINITE_gradient(
    negative_bank: tuple,
) -> None:
    """The declared variant `negative_layer_rule = mali_loop` (F1 and F2) against MALI's own step.

    F1 carries a negative layer's deficit to the layers beyond it, and F2 is the accumulation on
    such a layer.

    MALI 175ca1c47b ran one FCT step on the FCT fixture's state with five divergent sources (the
    bank ``mali_negative_layer``, ``tools/mali_reference/author_fct_fixture.py``), at its fixed
    step and inside its advective bound (``0.5 dcEdge / |u|``, ``mpas_li_advection.F:2014-2015``,
    which ``fe_rk.F:1001-1006`` aborts on). The step leaves layers below zero at five cells, two of
    them whole columns, under accumulation, ablation, basal melt and none. MALI then applies its
    mass balance to them (``apply_mass_balance``, ``mpas_li_advection.F:964-1080``), remaps, and
    resets a negative column to zero (``fe_rk.F:1243-1261``). The variant's step is MALI's on every
    cell, bitwise, eager and jitted, and its gradient through the step is finite. The default misses
    MALI where F1 and F2 act.

    The two negative controls revert F1 and F2 in turn in the mass module's source, each change
    checked to land: without F1 the step misses MALI; without F2 the accumulation's floor gives a
    non-finite derivative.

    Args:
        negative_bank: The bank's arrays, its runs' options and its grid file.
    """
    a = negative_bank[0]
    variant = StepModel(rule="mali_loop")
    mali = mali_step(negative_bank, "fct_neg")
    for jit in (False, True):
        ours = layered_step(negative_bank, "fct_neg", jit, variant)
        for name in FIELDS:
            np.testing.assert_array_equal(ours[name], mali[name], err_msg=f"{name}, jit {jit}")
    assert neg_gradient(negative_bank, variant) == 0
    default = layered_step(negative_bank, "fct_neg")
    missed = np.flatnonzero(default["thickness"] != mali["thickness"])
    print(f"\nthe default misses MALI's thickness at {missed.tolist()}")
    assert missed.size >= 2 and np.abs(default["thickness"] - mali["thickness"]).max() > 1.0

    # premises, and what acts in MALI's step: its own bound holds at its step, layers below zero
    # (the transport is MALI's, bitwise, by the FCT row), whole columns among them, and
    # accumulation and ablation each on a column holding one
    assert_step_premises(negative_bank, "fct_neg")
    coe = a["mesh.cellsOnEdge"]
    lnv = np.abs(a["fct_neg.1.layerNormalVelocity"])
    bound = 0.5 * a["mesh.dcEdge"][:, None] / np.where(lnv > 0.0, lnv, np.nan)
    assert np.nanmin(bound[(coe > 0).all(axis=1)]) > a["fct_neg.1.deltat"].item()
    below = (ours["advected"] < 0.0).any(axis=0)
    sfc = a["input.sfcMassBal"]
    assert below.sum() >= 5 and (ours["advected"].sum(axis=0) < 0.0).sum() >= 2
    assert (below & (sfc > 0.0)).sum() >= 1 and (below & (sfc < 0.0)).sum() >= 1

    assert_the_f1_and_f2_controls_are_red(mali, negative_bank)


#: The tree whose layered mass balance every MALI-run fixture compares, and which the default
#: must be on a column holding a negative layer


def test_the_NEGATIVE_LAYER_DEFAULT_is_the_pre_fix_program_and_the_variant_REDUCES_to_it() -> None:
    """The negative-layer default is ``_PRE_FIX_MASS``'s program, and the variant reduces to it.

    MALI never computes the state F1 / F2 handle (a layer at or below zero exists only past MALI's
    fixed-dt CFL refusal, `fe_rk.F:988-994`, which our default `--dt-cfl abort` keeps). So the
    default keeps the arithmetic of ``_PRE_FIX_MASS``'s tree and F1 / F2 are the declared variant
    `negative_layer_rule = mali_loop`, off by default, like `fed_tip_rule` and
    `free_component_rule`. Four clauses:

    1. The default on that state: on every negative-layer case the default is ``_PRE_FIX_MASS``'s
    function,
       value for value, and the variant traces to another program (on all-positive columns, the
       state MALI computes, the default is MALI's ablation loop);
    2. The variant reduces to the default where it does not act: on 2,000 random columns whose
       layers are all positive, under accumulation and ablation, value and gradient bitwise;
    3. It can fail: on the negative-layer probe columns the two spellings differ;
    4. Declared: an `FO_MODES` entry defaulting to `none`, carried onto `Config` by
       `config_with_fo_modes`, an unknown value refused.
    """
    check_the_NEGATIVE_LAYER_DEFAULT_is_the_pre_fix_program_and_the_variant_REDUCES_to_it()


#: the tree without the Dirichlet thickness rule (its default's program is this one's)


def test_the_DIRICHLET_THICKNESS_rule_holds_the_edge_passes_its_flux_and_REDUCES_to_the_default(
    tmp_path: Path,
) -> None:
    """The observed inflow at the grounded domain edge.

    A flux needs the observed velocity and a thickness condition, and MALI has no thickness
    condition at a Dirichlet cell (it advects the rim like any cell, so with nothing beyond it the
    rim drains), so the hold is the declared variant `dirichlet_thickness_rule = held`, off by
    default. Six clauses:

    1. The default's program is `_PRE_HELD`'s: `jax.make_jaxpr` of the composed process's step
       equals that of `_PRE_HELD`'s `continuity_process`, text for text;
    2. It reduces to the default where it does not act: an all-False held set is the default's value
       and gradient bitwise;
    3. It holds and passes the flux: the held cells keep their starting thickness, every other cell
       takes the default's step bitwise (the edge exports u · H₀ from a cell that does not drain);
    4. It can fail: the default moves the same cells;
    5. Its derivative: three held steps against central FD in thickness and velocity;
    6. Declared: an `FO_MODES` entry defaulting to `none`, carried by `config_with_fo_modes`; the
       resolver refuses a held rule without cells and cells without the rule; the grid reader takes
       MALI's lateral set (an interface above the bed, `mpas_li_mask.F:426-429`).

    Args:
        tmp_path: A temporary directory, for the grid file holding a Dirichlet mask.
    """
    _check_the_DIRICHLET_THICKNESS_rule_holds_the_edge_passes_its_flux_and_REDUCES_to_the_default(
        tmp_path
    )


def _check_the_DIRICHLET_THICKNESS_rule_holds_the_edge_passes_its_flux_and_REDUCES_to_the_default(
    tmp_path: Path,
) -> None:
    """The observed inflow at the grounded domain edge.

    Args:
        tmp_path: The ``tmp_path`` parameter.
    """
    import pytest
    from netCDF4 import Dataset

    from jaxmali.core.config import config_with_fo_modes

    hf = the_held_fixtures_processes_and_pre_held_source()
    ns: dict = {"__name__": "_pre_held_mass"}
    exec(compile(hf.r.stdout, "<pre-held mass.py>", "exec"), ns)
    pre = ns["continuity_process"](smb_fn=lambda t: hf.smb, bed_topography=hf.bed)
    assert str(jax.make_jaxpr(hf.step_of(hf.default))(hf.h0, hf.u)) == str(
        jax.make_jaxpr(hf.step_of(pre))(hf.h0, hf.u)
    ), "the default's program is not the pre-variant one"

    # 2 — an all-False held set is the default, value and gradient
    np.testing.assert_array_equal(
        np.asarray(hf.step_of(hf.empty)(hf.h0, hf.u)),
        np.asarray(hf.step_of(hf.default)(hf.h0, hf.u)),
    )
    w = jnp.asarray(np.random.default_rng(3).standard_normal(hf.mesh.n_cells))

    def scalar(proc: Callable[..., ModelState]) -> Callable[[jax.Array, jax.Array], jax.Array]:
        return lambda hh, uu: jnp.sum(w * hf.step_of(proc)(hh, uu))

    for a, b in zip(
        jax.grad(scalar(hf.empty), argnums=(0, 1))(hf.h0, hf.u),
        jax.grad(scalar(hf.default), argnums=(0, 1))(hf.h0, hf.u),
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # 3 — the held cells keep their thickness, every other cell takes the default's step bitwise
    hv, hd = (
        np.asarray(hf.step_of(hf.variant)(hf.h0, hf.u)),
        np.asarray(hf.step_of(hf.default)(hf.h0, hf.u)),
    )
    hm = np.asarray(hf.held)
    np.testing.assert_array_equal(hv[hm], np.asarray(hf.h0)[hm])
    np.testing.assert_array_equal(hv[~hm], hd[~hm])
    # ... and over several steps the edge keeps its thickness, so it exports u · H₀ every step
    h = hf.h0
    for _ in range(4):
        h = hf.step_of(hf.variant)(h, hf.u)
    np.testing.assert_array_equal(np.asarray(h)[hm], np.asarray(hf.h0)[hm])

    # 4 — the default moves the held cells (the inflow column drains, the outflow column fills)
    assert not np.array_equal(hd[hm], np.asarray(hf.h0)[hm]), (
        "the default does not move the edge cells"
    )

    # 5 — the derivative of three held steps against central FD, in thickness and velocity
    def three(hh: jax.Array, uu: jax.Array) -> jax.Array:
        x = hh
        for _ in range(3):
            x = hf.step_of(hf.variant)(x, uu)
        return jnp.sum(w * x)

    assert_the_held_derivative_and_the_declaration(hf.h0, hf.held, three, hf.u)
    cfg_held = config_with_fo_modes(CAP_CFG, {"dirichlet_thickness_rule": "held"})
    assert cfg_held.dirichlet_thickness_rule == "held"
    with pytest.raises(NotImplementedError, match="held_cells"):
        hf.mass.continuity_process_from_config(
            cfg_held, bed_topography=hf.bed, smb_fn=lambda t: hf.smb, bmb_fn=None
        )
    with pytest.raises(ValueError, match="dirichlet_thickness_rule = none"):
        hf.mass.continuity_process_from_config(
            CAP_CFG,
            bed_topography=hf.bed,
            smb_fn=lambda t: hf.smb,
            bmb_fn=None,
            held_cells=hf.held,
        )
    p = tmp_path / "grid.nc"
    with Dataset(p, "w") as g:
        g.createDimension("Time", None)
        g.createDimension("nCells", 4)
        g.createDimension("nVertInterfaces", 4)
        v = g.createVariable("dirichletVelocityMask", "i4", ("Time", "nCells", "nVertInterfaces"))
        v[0] = np.array([[1, 1, 1, 1], [0, 0, 0, 1], [1, 0, 0, 0], [0, 0, 0, 0]])
    np.testing.assert_array_equal(
        hf.mass.dirichlet_cells_from_grid(str(p)), [True, False, True, False]
    )
