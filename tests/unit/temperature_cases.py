"""The temperature rows' column grid, fixtures and sweeps.

The sigma layers and the step the column rows solve on; the scan-carry fixture and its two-step run;
the sweep's laws at risk of a straddle, their drivers and the straddle each driver is checked to
make; and the film shapes with the defects their rows inject.
"""

import ast
import types
from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.conservation.energy import (
    vertical_temperature_solve,
)
from jaxmali.core.config import config_from_namelist
from jaxmali.parameterizations.extent import MASK_FLOATING

N_LEVELS = 8


SI = np.linspace(0.0, 1.0, N_LEVELS + 1)


SC = 0.5 * (SI[:-1] + SI[1:])


DT = 3.15e7  # ~1 yr in seconds


def the_scan_carry_fixture_and_its_two_step_run() -> types.SimpleNamespace:
    """The temperature process on a 6 x 5 lattice, its inputs, and a two-step forward run.

    Returns:
        ``air``, ``cfg``, ``frac``, ``geo``, ``h0``, ``mesh``, ``n_l``, ``proc``, ``state0``,
        ``t0``, ``traj``, ``u_layer``, by name.
    """
    from jaxmali.conservation.energy import temperature_process
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.synthetic import synthetic_planar_mesh, uniform_flow_on_edges
    from jaxmali.model import forward

    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)
    rng = np.random.default_rng(9)
    n_l = 4
    frac = jnp.asarray(np.full(n_l, 0.25))
    h0 = jnp.asarray(400.0 + 100.0 * rng.random(mesh.n_cells))
    t0 = jnp.asarray(250.0 + 5.0 * rng.random((n_l, mesh.n_cells)))
    air = jnp.full(mesh.n_cells, 248.15)
    geo = jnp.full(mesh.n_cells, 0.05)
    u_layer = jnp.stack(
        [uniform_flow_on_edges(mesh, vx=30.0 * (k + 1), vy=0.0) for k in range(n_l)]
    )
    cfg = config_from_namelist("""
        config_ice_density = 910.0
        config_ocean_density = 1028.0
        config_sea_level = 0.0
        config_dynamic_thickness = 10.0
        config_default_flowParamA = 3.1709792e-24
        config_flowLawExponent = 3.0
        config_use_glp = .true.
        config_thermal_thickness = 1.0
    """)
    proc = temperature_process(
        surface_air_temperature=air,
        basal_heat_flux=geo,
        layer_fractions=frac,
        layer_velocity_fn=lambda m, s, c, t: u_layer,
    )
    state0 = ModelState(H=h0, u_edge=jnp.zeros(mesh.n_edges), T=t0)
    traj = forward(mesh, cfg, state0, Controls(), (proc,), dt=1.0, n_steps=2)
    return types.SimpleNamespace(
        air=air,
        cfg=cfg,
        frac=frac,
        geo=geo,
        h0=h0,
        mesh=mesh,
        n_l=n_l,
        proc=proc,
        state0=state0,
        t0=t0,
        traj=traj,
        u_layer=u_layer,
    )


NONFINITE_EXEMPT = {
    # (law, why it owes no probe). Each is a positive claim, not a shrug.
    "transport.advective_cfl_limiting_edge": (
        "returns an int32 ARGMIN (the entry that set the bound) — an index has no gradient "
        "path at all; its quotient is `advective_cfl_max_dt`'s own guarded one, which IS "
        "driven (8 gradient entries / 0 values, the where-NaN trap's ninth site)"
    ),
    "extent.floating_cells": (
        "returns a BOOLEAN; its only division is the constant rho_ice/rho_ocean, so "
        "there is no state-dependent denominator and no gradient path at all"
    ),
    "extent.mali_masks": (
        "host-side numpy INTEGER masks, evaluated at the linearization point by the "
        "piecewise-constant convention — nothing traced, so nothing to differentiate"
    ),
    "extent.fem_geometry_columns": (
        "driven with a cotangent by the FEM gate itself "
        "(test_fem_construction.py's padded-grid finiteness row), on a real "
        "mesh — a synthetic driver here would be a weaker version of that"
    ),
    "extent.marine_extension_softmin_fields": (
        "driven WITH A GRADIENT by its own kernel/acceptance gate "
        "(test_velocity_inputs.py::test_marine_extension_softmin_predicts_the_selection_flip_the_argmin_cannot"
        " — a live two-candidate straddle whose jvp traverses the guarded raw/total "
        "normalisation, the where-NaN register's site #11), on the multi-eligible fixture a "
        "synthetic driver here could not improve on"
    ),
    "extent.extended_margin_fields": (
        "driven by the extension adjoint rows on real geometry (tests/petsc/test_fo_adjoint.py)"
    ),
    "energy.temperature_process": (
        "a Process FACTORY, not a law: it returns a closure the prognostic loop "
        "calls, and the traced-loop row drives it inside model.forward's lax.scan"
    ),
    "transport.fct_geometry": (
        "host-side numpy GEOMETRY (MALI's computeDerivTwo fit and the FCT coefficients), "
        "evaluated once from the grid's connectivity — nothing traced, so nothing to "
        "differentiate; the traced kernel it feeds is driven by tests/unit/test_fct.py's "
        "gradient row"
    ),
    "transport.migs": (
        "host-side numpy (MPAS's mpas_migs elimination on the FCT stencils' small matrices), "
        "called only by `fct_geometry`, exempted above: evaluated once from the grid's "
        "connectivity, nothing traced, so nothing to differentiate"
    ),
    "transport.quotient": (
        "the IEEE division itself, `num / den` with the divisor held from XLA's reciprocal "
        "rewrite: it has no guard of its own by design, so a zero divisor is its caller's to "
        "guard, and its only caller in the two trees is `energy.vertical_temperature_solve`, "
        "exempted below as driven with a cotangent by this file's thermally inactive column row"
    ),
    "mass.continuity_process": (
        "a Process FACTORY, same as above; the traced-loop row drives it, and its layer laws "
        "(apply_mass_balance_layers) are driven directly below"
    ),
    "energy.vertical_temperature_solve": (
        "driven with a cotangent by THIS FILE's "
        "test_no_output_carries_a_nan_gradient_at_a_thermally_INACTIVE_column, which "
        "is site #3's own standing gate — a second synthetic driver here would be a "
        "weaker copy of it"
    ),
    # `melt.ismip6_tf_at_draft`'s divides sit in the private stages `_ismip6_tf_draft_and_weight`
    # and `_ismip6_basin_mean_table`; both stages run inside `ismip6_basal_melt`, so its entry
    # carries site #1
    "melt.ismip6_tf_at_draft": (
        "the stages `ismip6_basal_melt` runs (stages 1-2, public so gates can assert the basin "
        "mean against the local value): its divides, site #1's z_sup - z_inf and the basin "
        "mean's, are driven through that law by tests/benchmarks/test_bmb_staircase.py's bundles "
        "and tests/benchmarks/test_vs_mali.py's law row on real Antarctic forcing"
    ),
    "melt.ismip6_basal_melt": (
        "driven by tests/benchmarks/test_bmb_staircase.py on bundles carrying real "
        "ismip6shelfMelt_* forcing, where site #1 (the z_sup - z_inf divide, in its "
        "stage `_ismip6_tf_draft_and_weight`) was found and is asserted; a synthetic "
        "tf_3d/z_ocean/basin here would not exercise the vertical interpolation that "
        "matters — and it is the law whose gradient the whole acceptance arm measures"
    ),
    # `ismip6_basal_melt` is this function's flux in m ice/a, so the stages and site #1 are the same
    # code, reached the same way
    "melt.ismip6_floating_basal_mass_bal": (
        "the stages `ismip6_basal_melt` calls (its m ice/a is this flux / rho_ice * scyr), so it "
        "is driven by tests/benchmarks/test_bmb_staircase.py's bundles as that law is; and by "
        "tests/benchmarks/test_vs_mali.py's law row on core MALI's own every-step law inputs, "
        "bitwise at every cell, where site #1's divide (stage `_ismip6_tf_draft_and_weight`) and "
        "the basin mean's (`_ismip6_basin_mean_table`) run on real Antarctic forcing"
    ),
    "front.face_melt_process": (
        "a Process FACTORY, not a law: its closure's one divide is the seed's m/a made m/s by a "
        "constant, and the law it calls is `face_melt`, exempted below"
    ),
    "front.face_melt": (
        "FORWARD AND TANGENT ONLY, as `front_ablation` is (it calls it): its own divide is the "
        "depth average's guarded `speed |lower| / H`, driven value-bitwise against MALI's routine "
        "by tests/unit/test_face_melt.py's process row and on MALI's own every-step inputs by "
        "tests/benchmarks/test_vs_mali.py's face-melt law row"
    ),
    "damage.crevasse_depth_calving_process": (
        "a Process FACTORY, not a law: its closure's divide is the seed's m/a made m/s by a "
        "constant, and the laws it calls are `principal_strain_rates` and `crevasse_depths`, "
        "exempted below"
    ),
    "damage.principal_stresses": (
        "FORWARD ONLY BY CONSTRUCTION, as `principal_strain_rates` (whose components it "
        "shares): its stresses reach the model through MALI's damage alone, whose inputs are "
        "cut from every derivative (`damage.DamageRule`) and which nothing on the value path reads "
        "(tests/unit/test_damage.py); its powers are guarded at eEff = 0 and meanA = 0 as MALI's "
        "(`mpas_li_velocity.F:988-997`), and the value is MALI's on MALI's own states "
        "(tests/benchmarks/test_damage_vs_mali.py)"
    ),
    "damage.calculate_damage": (
        "FORWARD ONLY BY CONSTRUCTION, as `principal_stresses`: damage feeds nothing back and its "
        "inputs are cut from every derivative; its divides are behind MALI's own floors (H = 0, "
        "tauMax = 0 select a safe divisor), its value MALI's on every cell under MALI's "
        "decomposition (tests/benchmarks/test_damage_vs_mali.py)"
    ),
    "damage.damage_rule_from_config": (
        "a Process FACTORY, not a law: its closure's divide is the seed's m/a made m/s by a "
        "constant, and the laws it calls are `principal_stresses` and `calculate_damage`, "
        "exempted above"
    ),
    "front.restore_calving_front_process": (
        "a Process FACTORY whose book (`calvingVelocity`, the seed's top-interface "
        "speed where the restore removes ice, a sqrt of a sum of squares) is a DIAGNOSTIC: booked "
        "into ModelState.diagnostics, which nothing on the value path reads and which a run "
        "without a stream reading it never opens; the restore's own value is unchanged"
    ),
    "damage.finalize_damage": (
        "FORWARD ONLY BY CONSTRUCTION, as `calculate_damage`: damage feeds nothing back and its "
        "inputs are cut from every derivative; its one divide is the grounding line's mean over "
        "its floating neighbours (`_gl_damage_rule`), behind the count's guard (a safe divisor "
        "and the select), its value MALI's at MALI's grounding line (tests/unit/test_damage.py's "
        "extrapolate row)"
    ),
    "damage.principal_strain_rates": (
        "FORWARD ONLY BY CONSTRUCTION: the strain rates reach the model through the crevasse "
        "threshold's boolean alone (`damage_threshold_calving`), which carries no derivative, so "
        "no cotangent enters them; their sqrt at zero strain is MALI's. The value is MALI's eMax / "
        "eMin bitwise on every cell of 19 records (tests/benchmarks/test_vs_mali.py's "
        "strain-rate row)"
    ),
    "damage.crevasse_depths": (
        "FORWARD ONLY BY CONSTRUCTION, as `principal_strain_rates` (damage reaches the model "
        "through the threshold's boolean alone); its divides and powers are guarded by MALI's own "
        "floors (H > 1e-6, eEff > 1e-12, Sum(layerThickness A) > 0) and are MALI's bitwise on "
        "MALI's A (tests/benchmarks/test_vs_mali.py's crevasse-calving row)"
    ),
    "front.front_ablation": (
        "FORWARD AND TANGENT ONLY, by construction: MALI's two sequential loops are fixed-point "
        "`lax.while_loop`s, which JAX refuses to reverse, and the depth-integrated element the "
        "Antarctic configuration runs refuses derivatives too; its tangent is "
        "driven against central differences by tests/unit/test_face_melt.py's jvp row, and its "
        "guarded divides (the cell's length, the edge's speed) at MALI's bitwise oracle"
    ),
}


NONFINITE_SWEEP_FINDINGS = {
    "transport.advective_cfl_max_dt": (
        "SITE #9, FIXED: `jnp.maximum(speed, 1e-300)` LOOKS like a denominator guard "
        "and is not one for the DERIVATIVE — the un-selected branch forms "
        "`-0.5*dc/max(...)**2`, which OVERFLOWS to inf before the `where` mask "
        "multiplies it by zero, and inf*0 is NaN. Measured 8 non-finite gradient "
        "entries with 0 non-finite VALUES — the signature in its purest form"
    ),
    "mass.apply_mass_balance_layers": (
        "SITE #11, FIXED and PRE-EXISTING — not a regression "
        "from the fix. `accrete`'s `prod / jnp.maximum(new, 1e-300)` is site #9's "
        "mechanism exactly: at a BARE column (`h = 0`, `acc = 0`) `1e-300**2` "
        "underflows to 0.0 in reverse mode, `-0/0` is NaN, and the `acc > 0` mask "
        "multiplies it by zero. THE DRIVER IS WHY IT SURVIVED: it passed "
        "`tracers=None` and read output [0], so the divide was never traced. "
        "Measured on the same probe across the block under test — PRE-2af3e36 **21** "
        "non-finite gradient entries, HEAD **14** — so the fix REDUCED it and "
        "introduced nothing; 0 non-finite values throughout"
    ),
    "rheology.glen_flow_factor": (
        "NOT A SITE, and the distinction is the point: at A = 0 the VALUE is inf too "
        "(`mu ~ (rate_scaling*A)**(-1/n)`), so this is a DOMAIN BOUNDARY rather than "
        "a masked branch — guarding it would change the value, which the where-NaN "
        "fix never does. Clean at every A > 0 down to 1e-30, and the rate factor is "
        "positive by construction for any finite temperature, so A = 0 is reachable "
        "only from a config error and belongs to config validation"
    ),
}


def _risky_body(node: ast.FunctionDef) -> bool:
    """Whether a function's own body carries a division, log, sqrt, norm, power or reciprocal.

    Args:
        node: The function.

    Returns:
        Whether it does.
    """
    for m in ast.walk(node):
        if isinstance(m, ast.BinOp) and isinstance(m.op, ast.Div):
            return True
        if isinstance(m, ast.Call):
            fn = m.func
            nm = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if nm in ("log", "sqrt", "norm", "power", "reciprocal", "divide"):
                return True
    return False


def _private_callees(node: ast.FunctionDef, private: set[str]) -> set[str]:
    """The module's private functions a function calls by name.

    Args:
        node: The function.
        private: The names of the module's private functions.

    Returns:
        Those it calls.
    """
    return {
        m.func.id
        for m in ast.walk(node)
        if isinstance(m, ast.Call) and isinstance(m.func, ast.Name) and m.func.id in private
    }


def nonfinite_risky_laws() -> dict[str, str]:
    """Every public law in the two trees carrying a division / log / sqrt / norm.

    Harvested, not listed: the coverage claim is only worth something if a new law
    joins the set automatically. A law carries what its own body carries and what the module's
    private functions it calls carry, so splitting a law into helpers keeps it harvested.
    `thresholds.py` is excluded — it is a declaration table, and its two `/` are in a docstring's
    arithmetic.

    Returns:
        Each such law, as ``module.name``, to its file under the package.
    """
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "src" / "jaxmali"
    risky = {}
    for tree_name in ("parameterizations", "conservation"):
        for f in sorted((root / tree_name).glob("*.py")):
            if f.name in ("__init__.py", "thresholds.py"):
                continue
            defs = {
                n.name: n for n in ast.parse(f.read_text()).body if isinstance(n, ast.FunctionDef)
            }
            private = {name for name in defs if name.startswith("_")}
            for name, node in defs.items():
                if name.startswith("_"):
                    continue
                seen, todo = {name}, [node]
                while todo:
                    fn = todo.pop()
                    if _risky_body(fn):
                        risky[f"{f.stem}.{name}"] = str(f.relative_to(root))
                        break
                    for callee in _private_callees(fn, private) - seen:
                        seen.add(callee)
                        todo.append(defs[callee])
    return risky


def nonfinite_drivers() -> dict[str, tuple]:
    """`{name: (callable of one traced array, x0)}` — each x0 straddles.

    Returns:
        Each probe, by law, to its function of one traced array and its straddling start.
    """
    import numpy as np

    from jaxmali.conservation import energy as en
    from jaxmali.conservation import mass as ma
    from jaxmali.conservation import transport as tr
    from jaxmali.parameterizations import extent as ex
    from jaxmali.parameterizations import friction as fr
    from jaxmali.parameterizations import hydrology as hy
    from jaxmali.parameterizations import melt as ml
    from jaxmali.parameterizations import rheology as rh
    from jaxmali.parameterizations import velocity_cap

    sw = _the_sweeps_straddling_planar_fixture()
    A = sw.tile([1e-30, 1e-27, 1e-24, 1.0], sw.n)  # A > 0: see NONFINITE_SWEEP_FINDINGS

    # the face-melt law at a zero runoff and a zero (and negative) thermal forcing, its two guarded
    # powers' branches, over marine and land beds
    Q = sw.tile([0.0, 1e-9, 2e-6, 0.0], sw.n)
    TFS = sw.tile([-0.5, 0.0, 1e-12, 3.0], sw.n)
    _FM = dict(sea_level=0.0, coefficient=3.0e-4, alpha=0.39, intercept=0.15, beta=1.18, add_tf=0.0)

    # ---- the layered tracer fixture ------------------------------------------
    # A driver passing `tracers=None` and differentiating output [0] only never traces the `H*T`
    # half of `apply_mass_balance_layers`; this one reaches it (`vertical_remap`'s and
    # `advect_layers`' drivers are their own). Four column classes, and each is asserted below:
    #   0  bare          every layer 0 with no accumulation — `new = 0` at the
    #                    blend and `h = 0` at the remap, which is where site
    #                    #11 and site #12 fire
    #   1  SLIVER        basal ablation eats through to the top layer in
    #                    one step
    #   2  accreting     basal accumulation > 0 — the bottom blend
    #   3  thick         ablation stops below the top layer — the bitwise arm
    LTM = jnp.asarray(
        np.tile(
            np.array(
                [
                    [0.0, 1.078, 60.0, 240.0],
                    [0.0, 1.078, 60.0, 240.0],
                    [0.0, 1.078, 60.0, 240.0],
                    [0.0, 1.078, 60.0, 240.0],
                    [0.0, 1.078, 60.0, 240.0],
                ]
            ),
            (1, (sw.n + 3) // 4),
        )[:, : sw.n]
    )
    TRC = jnp.asarray(np.tile(np.linspace(250.0, 268.0, sw.nl)[:, None], (1, sw.n))[None, :, :])
    TT = TRC[0]  # (nl, n), the SSP combination's temperature
    mb = _the_tracer_fixtures_mass_balances_and_tracers(sw.n, sw.tile)

    def _both(pair: tuple) -> jax.Array:
        """Both outputs of a (thickness, tracers) law, flattened into one vector.

        The tracer half is the one a `tracers=None` driver misses.

        Args:
            pair: The law's thickness and tracers.

        Returns:
            The thickness and the tracers, raveled and joined.
        """
        h_out, t_out = pair
        return jnp.concatenate([jnp.ravel(h_out), jnp.ravel(t_out)])

    # ---- MALI's FCT layer ------------------------------------------------------------------
    # `transport.fct_layer` divides by the provisional layer thickness, guarded where it is empty
    # (`h_inv`), on `test_fct.hex_patch`'s FCT stencils. With no flux the provisional thickness is
    # the thickness, so the bare cells take the guard's branch and the iced cells the quotient; with
    # a flux on every interior edge the limiter's bounds and factors are traced too.
    fc = _the_fct_patch_and_its_layer_fields(sw.tile)

    def _fct(h: jax.Array, flux: jax.Array) -> jax.Array:
        out = tr.fct_layer(
            fc.fct_mesh, fc.fct_geom, fc.TRF, h, flux, 2.0e8, fc.fct_high, fc.fct_second, 1.0
        )
        return jnp.concatenate([jnp.ravel(x) for x in out])

    # ---- the thermal forcing at A DRAFT ----------------------------------------------------
    # `melt.tf_at_draft` (site #1's divide, `z_sup - z_inf`, guarded where the draft clips to one
    # centre) over four layer centres: a draft above the shallowest and one below the deepest (the
    # two clipped rows, 0/0 unguarded), one between two centres (the interpolation), and one on a
    # centre over a bed above the next one down (the deep correction).
    ZC = jnp.asarray([-50.0, -150.0, -300.0, -500.0])
    TFZ = jnp.asarray(np.tile(np.array([[1.0], [0.6], [0.2], [-0.3]]), (1, sw.n)))
    DRAFT = sw.tile([-10.0, -100.0, -150.0, -800.0], sw.n)
    BEDZ = sw.tile([-900.0, -900.0, -200.0, -900.0], sw.n)
    vc = _the_cap_straddle_with_the_clipped_draft_asserted(DRAFT, ZC)

    def _cap(a: jax.Array) -> jax.Array:
        out = velocity_cap.limit_fast_ice(
            a,
            jnp.asarray(vc.ue_cap),
            edge_cells=vc.coe_cap,
            edge_interp=vc.interp_cap,
            layer_fractions=vc.frac_cap,
            cap=5.0e4,
            u_layer=jnp.asarray(vc.ul_cap),
            basal_friction_flux=jnp.asarray(vc.fric_cap),
        )
        return jnp.concatenate([jnp.ravel(x) for x in out if x is not None])

    return {
        "velocity_cap.limit_fast_ice": (_cap, jnp.asarray(vc.UCAP)),
        "extent.compact_ramp": (lambda a: ex.compact_ramp(a - 10.0, 10.0), sw.H),
        "extent.compact_ramp@w=0": (lambda a: ex.compact_ramp(a - 10.0, 0.0), sw.H),
        "extent.floating_fraction": (
            lambda a: ex.floating_fraction(a, sw.BED, width=10.0, **sw.rho, **sw.sl),
            sw.H,
        ),
        "extent.albany_grounded_fraction": (
            lambda a: ex.albany_grounded_fraction(a, sw.BED, width=10.0, **sw.rho),
            sw.H,
        ),
        "extent.grounded_area_fraction": (ex.grounded_area_fraction, sw.PHI),
        "extent.immersed_ratio": (lambda a: ex.immersed_ratio(a, a + sw.BED), sw.H),
        "extent.lower_surface": (
            lambda a: ex.lower_surface(a, sw.BED, **sw.rho, **sw.sl),
            sw.H,
        ),
        "friction.power_law_beta": (
            lambda a: fr.power_law_beta(
                jnp.ones_like(a), jnp.ones_like(a), a, power=1.0 / 3.0, u_norm_reg=1.0
            ),
            sw.SPEED,
        ),
        "friction.basal_friction_heat_flux": (
            lambda a: fr.basal_friction_heat_flux(jnp.ones_like(a), a, seconds_per_year=31536000.0),
            sw.SPEED,
        ),
        # li_basal_friction's grounded-ice mask, on bare land, floating and grounded columns (H and
        # BED's four cases)
        "friction.grounded_ice_friction_flux": (
            lambda a: fr.grounded_ice_friction_flux(a, sw.H, sw.BED, **sw.rho, **sw.sl),
            sw.SPEED,
        ),
        "hydrology.effective_pressure_ocean_connection": (
            lambda a: hy.effective_pressure_ocean_connection(a, sw.BED, **sw.rho),
            sw.H,
        ),
        "melt.mismip_basal_melt": (
            lambda a: ml.mismip_basal_melt(a, sw.BED, **sw.rho, **sw.sl),
            sw.H,
        ),
        "melt.connected_ocean_mask": (
            lambda a: jnp.asarray(
                ml.connected_ocean_mask(sw.mesh, a, sw.BED, **sw.rho, **sw.sl),
                dtype=jnp.float64,
            ),
            sw.H,
        ),
        "rheology.paterson_budd_flow_rate_albany": (rh.paterson_budd_flow_rate_albany, sw.T),
        "rheology.glen_flow_factor": (
            lambda a: rh.glen_flow_factor(a, n=3.0, rate_scaling=1.0),
            A,
        ),
        "rheology.glen_effective_viscosity": (
            lambda a: rh.glen_effective_viscosity(
                jnp.full_like(a, 1e-24), a, n=3.0, regularization=1e-10
            ),
            sw.SPEED,
        ),
        "rheology.paterson_budd_flow_param": (
            lambda a: rh.paterson_budd_flow_param(sw.T, a, sw.SIG_C, rho_ice=910.0),
            sw.H,
        ),
        "rheology.viscous_dissipation": (
            lambda a: rh.viscous_dissipation(jnp.full_like(a, 1e5), a, seconds_per_year=31536000.0),
            sw.SPEED,
        ),
        "energy.dsigma_terms": (
            lambda a: jnp.concatenate([jnp.ravel(x) for x in en.dsigma_terms(a, sw.SIG_I)]),
            sw.SIG_C,
        ),
        "transport.vertical_remap": (
            lambda a: tr.vertical_remap(a, None, layer_fractions=jnp.full(sw.nl, 1.0 / sw.nl))[0],
            sw.LT,
        ),
        "transport.advective_cfl_max_dt": (lambda a: tr.advective_cfl_max_dt(sw.mesh, a), sw.UE),
        "transport.advect_layers": (
            lambda a: tr.advect_layers(sw.mesh, a, jnp.zeros((sw.nl, sw.ne)), None, 1.0)[0],
            sw.LT,
        ),
        "transport.advect_layers@u!=0": (
            lambda a: tr.advect_layers(sw.mesh, a, jnp.full((sw.nl, sw.ne), 100.0), None, 1.0)[0],
            sw.LT,
        ),
        # MALI's SSP combination, in the stage's thickness (columns empty at the start and at the
        # stage: the `layerThickness > 0` guard's division) and in its temperature
        "transport.ssp_combine": (
            lambda a: _both(
                tr.ssp_combine(0.75, sw.H, a, jnp.full(sw.nl, 1.0 / sw.nl), TT, TT + 1.0)
            ),
            sw.H,
        ),
        "transport.ssp_combine@T": (
            lambda a: _both(
                tr.ssp_combine(1.0 / 3.0, sw.H, sw.H, jnp.full(sw.nl, 1.0 / sw.nl), TT, a)
            ),
            TT,
        ),
        # MALI's FCT layer (`fct_advect` maps it over the layers), in its thickness: with no flux,
        # and with a flux on every interior edge
        "transport.fct_layer": (lambda a: _fct(a, jnp.zeros(fc.nef)), fc.HF),
        "transport.fct_layer@flux": (lambda a: _fct(a, fc.FLF), fc.HF),
        # the thermal forcing at the draft, in the draft
        "melt.tf_at_draft": (lambda a: ml.tf_at_draft(TFZ, ZC, a, BEDZ), DRAFT),
        "mass.apply_mass_balance_layers": (
            lambda a: ma.apply_mass_balance_layers(
                a, None, jnp.zeros(sw.n), jnp.zeros(sw.n), None, None, 1.0
            )[0],
            sw.LT,
        ),
        "mass.apply_mass_balance_layers@tracers": (
            lambda a: _both(
                ma.apply_mass_balance_layers(a, TRC, mb.SFCB, mb.BASB, mb.STR, mb.BTR, 1.0)
            ),
            LTM,
        ),
        "mass.apply_mass_balance_layers@sfc": (
            lambda a: _both(
                ma.apply_mass_balance_layers(LTM, TRC, a, mb.BASB, mb.STR, mb.BTR, 1.0)
            ),
            mb.SFCB,
        ),
        "mass.apply_mass_balance_layers@bas": (
            lambda a: _both(
                ma.apply_mass_balance_layers(LTM, TRC, mb.SFCB, a, mb.STR, mb.BTR, 1.0)
            ),
            mb.BASB,
        ),
        "melt.ismip6_face_melt_speed": (
            lambda a: ml.ismip6_face_melt_speed(
                sw.BED, a, sw.tile([0.0, 1.0, 2.0, 3.0], sw.n), **_FM
            ),
            Q,
        ),
        "melt.ismip6_face_melt_speed@tf": (
            lambda a: ml.ismip6_face_melt_speed(sw.BED, sw.tile([0.0, 1e-6], sw.n), a, **_FM),
            TFS,
        ),
        # the runoff power factored out, its inverse, each straddling its zero
        "melt.runoff_factor": (lambda a: ml.runoff_factor(a, _FM["alpha"]), Q),
        "melt.runoff_of_factor": (
            lambda a: ml.runoff_of_factor(a, _FM["alpha"]),
            sw.tile([0.0, 1e-12, 0.3, 0.0], sw.n),
        ),
        # the new ice's tracer, its accumulation straddling none (the guard) and some
        "energy.accumulation_weighted_air_temperature": (
            lambda a: en.accumulation_weighted_air_temperature(
                cast(
                    "tuple[jax.Array, jax.Array, jax.Array, jax.Array]",
                    (
                        jnp.asarray(False),
                        None,
                        jnp.asarray([0.25, 0.75]),
                        jnp.stack([TT[0], TT[0] - 5.0]),
                    ),
                ),
                cast("tuple[jax.Array, jax.Array, jax.Array, jax.Array]", (None, None, None, a)),
                TT[0],
            ),
            jnp.stack(
                [
                    sw.tile([-1e-5, 0.0, 1e-12, 2e-5], sw.n),
                    sw.tile([-1e-5, 0.0, 0.0, 1e-5], sw.n),
                ]
            ),
        ),
    }


def _the_sweeps_straddling_planar_fixture() -> types.SimpleNamespace:
    """The 5 x 4 planar mesh and the straddling fields most of the sweep's drivers read.

    Returns:
        ``BED``, ``H``, ``LT``, ``PHI``, ``SIG_C``, ``SIG_I``, ``SPEED``, ``T``, ``UE``, ``mesh``,
        ``n``, ``ne``, ``nl``, ``rho``, ``sl``, ``tile``, by name.
    """
    import numpy as np

    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    rho = dict(rho_ice=910.0, rho_ocean=1028.0)
    sl = dict(sea_level=0.0)
    mesh = synthetic_planar_mesh(5, 4)
    n, ne, nl = int(mesh.n_cells), int(mesh.n_edges), 5

    def tile(vals: list, size: int) -> jax.Array:
        return jnp.asarray(np.tile(vals, (size + len(vals) - 1) // len(vals))[:size])

    # bare / thin / at-flotation / thick, over a deep and a shallow bed
    H = tile([0.0, 5.0, 500.0, 1200.0], n)
    BED = tile([-500.0, -500.0, -500.0, 200.0], n)
    # a zero layer top and bottom — the empty-column path both ways
    LT = jnp.asarray(np.tile(np.array([[0.0], [1.0], [50.0], [200.0], [0.0]]), (1, n)))
    SIG_C = jnp.asarray(np.linspace(0.1, 0.9, nl))
    SIG_I = jnp.asarray(np.linspace(0.0, 1.0, nl + 1))
    # straddling the Paterson-Budd branch at 263.15 K, and the melting point
    T = jnp.asarray(np.tile([200.0, 263.15, 263.16, 270.0, 273.0], (n, 1)))
    SPEED = tile([0.0, 1e-30, 1.0, 1e6], n)
    UE = tile([0.0, 1.0, -1.0, 1e4], ne)
    PHI = jnp.asarray(
        np.array([[1.0, -1.0, -2.0], [0.0, 0.0, 0.0], [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
    )
    return types.SimpleNamespace(
        BED=BED,
        H=H,
        LT=LT,
        PHI=PHI,
        SIG_C=SIG_C,
        SIG_I=SIG_I,
        SPEED=SPEED,
        T=T,
        UE=UE,
        mesh=mesh,
        n=n,
        ne=ne,
        nl=nl,
        rho=rho,
        sl=sl,
        tile=tile,
    )


def _the_tracer_fixtures_mass_balances_and_tracers(
    n: int, tile: Callable[[list, int], jax.Array]
) -> types.SimpleNamespace:
    """The tracer fixture's surface and basal mass balances, and its surface and bed tracers.

    Args:
        n: The cell count.
        tile: Tiles a list of values over a cell count.

    Returns:
        ``BASB``, ``BTR``, ``SFCB``, ``STR``, by name.
    """
    SFCB = tile([0.0, 0.41, 0.0, 0.3], n)  # + accumulation, and a zero (the `> 0` branch)
    BASB = tile([0.0, -4.5, 1.0, -0.1], n)  # basal melt through, accretion, small melt
    STR = jnp.full((1, n), 259.0)
    BTR = jnp.full((1, n), 271.2)
    return types.SimpleNamespace(BASB=BASB, BTR=BTR, SFCB=SFCB, STR=STR)


def _the_fct_patch_and_its_layer_fields(
    tile: Callable[[list, int], jax.Array],
) -> types.SimpleNamespace:
    """The FCT layer's stencils on `test_fct.hex_patch`, with its thickness, tracer and flux.

    Args:
        tile: Tiles a list of values over a cell count.

    Returns:
        ``FLF``, ``HF``, ``TRF``, ``fct_geom``, ``fct_high``, ``fct_mesh``, ``fct_second``, ``nef``,
        by name.
    """
    import numpy as np
    from test_fct import fct_inputs, hex_patch

    from jaxmali.conservation import transport as tr

    fct_g = hex_patch()
    fct_geom, fct_mesh, fct_interior = fct_inputs(fct_g)
    nf, nef = int(fct_g["noc"].size), int(fct_interior.sum())
    HF = tile([0.0, 5.0, 300.0, 1200.0], nf)
    TRF = tile([250.0, 245.0, 262.0, 255.0], nf)
    FLF = jnp.asarray(np.random.default_rng(11).normal(0.0, 1.0e-4, nef))
    fct_high, fct_second = tr.fct_masks(fct_mesh, fct_geom, HF > 10.0, 3)
    return types.SimpleNamespace(
        FLF=FLF,
        HF=HF,
        TRF=TRF,
        fct_geom=fct_geom,
        fct_high=fct_high,
        fct_mesh=fct_mesh,
        fct_second=fct_second,
        nef=nef,
    )


def _the_cap_straddle_with_the_clipped_draft_asserted(
    DRAFT: jax.Array, ZC: jax.Array
) -> types.SimpleNamespace:
    """Assert the drafts clip at both ends, and build the velocity cap's straddling fixture.

    Args:
        DRAFT: The drafts the thermal forcing driver tiles over the cells.
        ZC: The four layer centres' depths, shallowest first.

    Returns:
        ``UCAP``, ``coe_cap``, ``frac_cap``, ``fric_cap``, ``interp_cap``, ``ue_cap``, ``ul_cap``,
        by name.
    """
    import numpy as np

    assert (DRAFT > ZC[0]).any() and (DRAFT < ZC[-1]).any(), "no clipped row: the guard is idle"

    # ---- MALI's velocity cap --------------------------------------------------------------
    # `velocity_cap.limit_fast_ice` divides by the cell's largest interface SPEED (a sqrt) and by
    # each edge's `v1 + v2`. `test_limit_fast_ice._field`'s straddle, rebuilt here: two cells over
    # the cap, a still cell (every interface 0: the sqrt at zero and the 0/0 denominator) joined to
    # both in both orientations, every other cell under it.
    from jaxmali.mesh.fem import EdgeInterp, apply_edge_projection, depth_average

    rng = np.random.default_rng(3)
    ncap, nif, necap = 12, 4, 20
    UCAP = rng.normal(0.0, 300.0, (ncap, nif, 2))
    UCAP[2] *= 400.0
    UCAP[7] *= 150.0
    UCAP[5] = 0.0
    coe_cap = np.stack([rng.integers(0, ncap, necap), rng.integers(0, ncap, necap)], 1)
    coe_cap[0], coe_cap[1], coe_cap[2] = [2, 5], [7, 2], [5, 7]
    tri_cap = rng.integers(0, ncap, (necap, 3))
    tri_cap[:, 0], tri_cap[:, 1] = coe_cap[:, 0], coe_cap[:, 1]
    ang = rng.uniform(0.0, 2.0 * np.pi, necap)
    interp_cap = EdgeInterp(
        tri_cap,
        rng.dirichlet(np.ones(3), necap),
        np.stack([np.cos(ang), np.sin(ang)], 1),
        np.ones(necap, bool),
    )
    frac_cap = np.array([0.2, 0.5, 0.3])
    keep_cap = rng.random(necap) > 0.2
    nv_cap = np.asarray(apply_edge_projection(interp_cap, UCAP[..., 0], UCAP[..., 1]))
    ue_cap = np.where(keep_cap, np.asarray(depth_average(cast("jax.Array", nv_cap), frac_cap)), 0.0)
    ul_cap = np.where(keep_cap[None, :], (0.5 * (nv_cap[:, :-1] + nv_cap[:, 1:])).T, 0.0)
    fric_cap = rng.random(ncap) * 0.1
    return types.SimpleNamespace(
        UCAP=UCAP,
        coe_cap=coe_cap,
        frac_cap=frac_cap,
        fric_cap=fric_cap,
        interp_cap=interp_cap,
        ue_cap=ue_cap,
        ul_cap=ul_cap,
    )


def assert_the_drivers_straddle_and_site_9_is_pinned(drivers: dict) -> None:
    """Assert the drivers straddle their switches, and site #9's guard keeps its comment.

    Args:
        drivers: Each probe, by law, to its function of one traced array and its straddling start.
    """
    import numpy as np

    _, HF = drivers["transport.fct_layer"]
    assert (np.asarray(HF) == 0.0).any() and (np.asarray(HF) > 0.0).any(), (
        "no BARE and no iced cell under the FCT layer's no-flux driver, whose provisional "
        "thickness is the thickness: the empty-layer guard's two branches"
    )
    _, LT = drivers["transport.vertical_remap"]
    assert (np.asarray(LT)[0] == 0.0).all() and (np.asarray(LT)[-1] == 0.0).all(), (
        "no EMPTY layer at the top and bottom — the remap's zero-column path"
    )
    # The layered-tracer straddle, per axis. A driver of `tracers=None, sfc=0, bas=0, output[0]`
    # leaves every branch of `accrete` dead, the `prod / max(new, 1e-300)` divide untraced and the
    # tracer output undifferentiated; a driver that stops reaching the tracer half fails here rather
    # than passing while covering nothing.
    fn_m, LTM = drivers["mass.apply_mass_balance_layers@tracers"]
    _, SFCB = drivers["mass.apply_mass_balance_layers@sfc"]
    _, BASB = drivers["mass.apply_mass_balance_layers@bas"]
    ltm, sfcb, basb = np.asarray(LTM), np.asarray(SFCB), np.asarray(BASB)
    assert (ltm[:, 0] == 0.0).all(), (
        "no BARE column (every layer 0). That is where `new = h + acc` is 0 with "
        "`acc = 0`, i.e. exactly the state site #11 fires at"
    )
    assert (sfcb > 0.0).any() and (sfcb == 0.0).any(), (
        "the surface mass balance does not straddle MALI's own `> 0` branch, so the "
        "blend and the carry-through are not both exercised"
    )
    assert (basb > 0.0).any() and (basb < 0.0).any(), (
        "no basal ACCRETION and ablation together — the bottom blend is the edge "
        "a fix rerouted onto this step's bed temperature"
    )
    melt_through = (-basb * 1.0) >= (ltm.sum(axis=0) - ltm[0])
    assert melt_through.any(), (
        "no column whose basal ablation reaches the TOP layer in one step. That "
        "column IS the mechanism (cell 16947, 5.39 -> 0.93 m), and a fixture "
        "without one cannot tell MALI's order from the one it replaced"
    )
    assert np.isfinite(np.asarray(fn_m(LTM))).all(), "the tracer driver's own value is not finite"
    _, UCAP = drivers["velocity_cap.limit_fast_ice"]
    cap_speed = np.sqrt((np.asarray(UCAP) ** 2).sum(axis=-1)).max(axis=1)
    assert (cap_speed > 5.0e4).sum() >= 2 and (cap_speed < 5.0e4).any(), (
        "the cap's driver does not straddle MALI's cap — no capped cell beside an uncapped one"
    )
    assert (cap_speed == 0.0).any(), (
        "no STILL cell — the sqrt at zero speed and the edges' 0/0 are untested"
    )
    _, T = drivers["rheology.paterson_budd_flow_rate_albany"]
    assert (np.asarray(T) < 263.15).any() and (np.asarray(T) > 263.15).any(), (
        "the temperature does not straddle Paterson-Budd's 263.15 K branch, which is "
        "the divide three of four staged bundles cannot reach at all"
    )

    # ---- the TWO findings, pinned so they cannot be silently undone ---------
    import pathlib

    from jaxmali.conservation import transport as tr

    receipt = "`jnp.maximum(speed, 1e-300)` is not a guard for the derivative"
    assert receipt in pathlib.Path(tr.__file__).read_text(), (
        "site #9's guard lost its receipt — the comment naming it is what a future "
        "reader has instead of this measurement"
    )


FILM_DEFECTS = {
    "no_barrier_on_the_divisor": (
        "    supply = basal_water_thickness / jax.lax.optimization_barrier(\n"
        '        jnp.full_like(cast("jax.Array", basal_water_thickness), dt_seconds)\n'
        "    )",
        "    supply = basal_water_thickness / dt_seconds",
        "jit(lax.scan)",
    ),
    "product_unheld": (
        "    prod = jnp.where(prod == prod, prod, 0.0)  # # materialised:",
        "    prod = prod  # #",
        "its own jit",
    ),
    "exhausted_film_set_to_zero": (
        '    water_next = jnp.maximum(cast("jax.Array", basal_water_thickness) - prod, 0.0)\n',
        "    water_next = jnp.where(\n"
        "        free > supply, 0.0, "
        'jnp.maximum(cast("jax.Array", basal_water_thickness) - prod, 0.0)\n'
        "    )\n",
        "its own jit",
    ),
}


def film_shapes(
    bank: tuple[dict, dict], solve: Callable[..., dict] = vertical_temperature_solve
) -> dict[str, dict[str, np.ndarray]]:
    """The column solve on MALI's columns in four compilation shapes.

    At the function's own `jax.jit` boundary, under an outer `jax.jit`, inside a `lax.scan`, and
    inside a jitted `lax.scan`, production's shape (`model.forward` is one traced scan). The scan
    carries the film, as a step does.

    Args:
        bank: The bank's leaves and arrays.
        solve: The column solve.

    Returns:
        Each shape's film, bed temperature and grounded melt rate.
    """
    from jaxmali.conservation.transport import mali_sigma_grid

    leaves, a = bank
    options = leaves["run"]["options"]
    sc, si = mali_sigma_grid(a["grid.layerThicknessFractions"])
    kw = dict(
        temperature=jnp.asarray(a["start.temperature"].T),
        thickness=jnp.asarray(a["start.thickness"]),
        surface_air_temperature=jnp.asarray(a["grid.surfaceAirTemperature"]),
        heat_dissipation=jnp.asarray(a["start.heatDissipation"].T),
        basal_heat_flux=jnp.asarray(a["start.basalHeatFlux"]),
        basal_friction_flux=jnp.asarray(a["start.basalFrictionFlux"]),
        basal_temperature=jnp.asarray(a["start.basalTemperature"]),
        floating_mask=jnp.asarray((a["start.cellMask"] & MASK_FLOATING) != 0),
        layer_center_sigma=jnp.asarray(sc),
        layer_interface_sigma=jnp.asarray(si),
        dt_seconds=float(a["step.deltat"][0]),
        rho_ice=float(options["config_ice_density"]),
        rho_ocean=float(options["config_ocean_density"]),
        thermal_thickness=float(options["config_thermal_thickness"]),
    )
    w0 = jnp.asarray(a["start.basalWaterThickness"])

    def direct(w: jax.Array) -> dict:
        return solve(basal_water_thickness=w, **kw)

    def scanned(w: jax.Array) -> dict:
        def step(carry: jax.Array, _: None) -> tuple[jax.Array, dict]:
            out = direct(carry)
            return out["basal_water_thickness"], out

        return jax.tree.map(lambda x: x[0], jax.lax.scan(step, w, None, length=1)[1])

    keys = ("basal_water_thickness", "basal_temperature", "grounded_basal_mass_bal")
    return {
        name: {k: np.asarray(out[k]) for k in keys}
        for name, out in {
            "its own jit": direct(w0),
            "an outer jit": jax.jit(direct)(w0),
            "lax.scan": scanned(w0),
            "jit(lax.scan)": jax.jit(scanned)(w0),
        }.items()
    }
