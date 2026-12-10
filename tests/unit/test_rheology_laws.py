"""The MALI-vs-Albany law relationships: asserted, never assumed.

Two implementations of one law may coexist only with their relationship established by a firing
test. The coupled model genuinely runs both PB1982s at once (Albany recomputes A from marshaled
temperature on temperature-based decks and ignores the marshaled scalar A; MALI's own
``li_calculate_flowParamA`` keeps feeding the SIA solver and von-Mises calving), so the agreement
domain and every recorded difference below is a property of the physical model we reproduce, not an
implementation choice of ours.
"""

from collections.abc import Callable
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from jaxmali.parameterizations import extent, hydrology, rheology

_RHO = dict(rho_ice=910.0, rho_ocean=1028.0)


def test_pb1982_constants_shared_and_pressure_slopes_differ() -> None:
    """One source of truth for the Arrhenius constants, and the seam finding pinned.

    The pressure-melting slope MALI marshals to Albany (7.9e-8 K/Pa) is not the one its own PB1982
    branch uses (9.7456e-8), so the velocity solve and the calving law run 23%-different
    pressure-melting corrections. If either constant moves, this fails and the finding gets
    re-examined rather than silently inherited.
    """
    assert rheology.PB1982_A0_COLD == 3.613e-13
    assert rheology.PB1982_A0_WARM == 1.733e3
    assert rheology.PB1982_Q_COLD == 60.0e3
    assert rheology.PB1982_Q_WARM == 139.0e3
    assert rheology.PB1982_SWITCH_T == 263.15
    assert rheology.ICE_MELTING_POINT_PRESSURE_DEPENDENCE == 7.9e-8
    assert rheology.PMP_SLOPE_PB1982 == 9.7456e-8
    ratio = rheology.PMP_SLOPE_PB1982 / rheology.ICE_MELTING_POINT_PRESSURE_DEPENDENCE
    assert abs(ratio - 1.2336) < 1e-3


def test_pb1982_mali_vs_albany_agreement_and_differences() -> None:
    """The two PB1982 laws agree with no pressure correction, and each recorded difference fires.

    At zero pressure correction the two laws are the same Arrhenius pair (agreement to
    expression-tree fp, ~1 ulp), and each recorded difference actually fires:

    1. branch assignment at exactly the switch: MALI takes the cold branch (``warm = T > 263.15``),
       Albany the warm one (``T < 263.15 ? cold``) — a ~0.3% value jump at the boundary point;
    2. MALI clamps corrected T to [223.15, 273.15]; Albany floors the cold branch at 150 K only —
       below 223.15 MALI is constant, Albany falls;
    3. MALI zeroes A on ice-free cells; Albany has no such gate (the interface substitutes T0
       upstream instead).
    """
    sigma = jnp.zeros(1)  # zero pressure correction in the MALI form
    h = jnp.full(5, 100.0)

    def mali_a(t_scalar: float) -> float:
        t = jnp.full((5, 1), t_scalar)
        return float(rheology.paterson_budd_flow_param(t, h, sigma, rho_ice=_RHO["rho_ice"])[0, 0])

    def albany_a(t_scalar: float) -> float:
        return float(rheology.paterson_budd_flow_rate_albany(jnp.asarray(t_scalar)))

    # 1. Agreement on the open branches. Derived fp class: the exponent
    #    arguments Q/(R·T) sit at 26-63, so a ~1 ulp expression-tree
    #    difference (exp(-q/(R t)) vs exp(-Q/R/t)) amplifies to
    #    ~63·2·eps ≈ 3e-14 relative in A; measured 1.4e-14.
    for t in (230.0, 250.0, 263.0, 264.0, 270.0, 273.0):
        np.testing.assert_allclose(mali_a(t), albany_a(t), rtol=5e-14)
    # 2. The boundary point: different branches, ~0.3% apart.
    gap = albany_a(263.15) / mali_a(263.15) - 1.0
    assert 1e-3 < abs(gap) < 1e-2, f"switch-point branch gap {gap} not the recorded ~0.3%"
    # 3. The clamps: MALI constant below 223.15, Albany still falling.
    assert mali_a(200.0) == mali_a(223.15)
    assert albany_a(200.0) < albany_a(223.15)
    assert albany_a(100.0) == albany_a(150.0)  # Albany's 150 K floor
    # 4. Ice-free zeroing is MALI-only.
    a_bare = rheology.paterson_budd_flow_param(
        jnp.full((1, 1), 250.0), jnp.zeros(1), sigma, rho_ice=_RHO["rho_ice"]
    )
    assert float(a_bare[0, 0]) == 0.0
    assert albany_a(250.0) > 0.0


def test_the_flow_law_is_PB1982_or_constant_and_n_is_the_cases_setting() -> None:
    """The flow law is PB1982 or constant, and n is the case's setting.

    The n = 4 rate factors are not supported (no configuration selects them):
    ``config_flowParamA_calculation = 'Fan2025'`` is refused by the census, and
    ``config_flowLawExponent`` is a setting the case makes with no pairing check. Can fail: Fan2025
    admitted again, or a guard on n left.
    """
    import pytest

    from jaxmali.core.config import config_from_namelist

    base = (
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
    )
    for n, calc in (("3.0", "PB1982"), ("3.0", "constant"), ("4.0", "PB1982"), ("4.0", "constant")):
        cfg = config_from_namelist(
            base + f"config_flowLawExponent = {n}\nconfig_flowParamA_calculation = '{calc}'\n"
        )
        assert cfg.flow_param_a_calculation == calc
    with pytest.raises(NotImplementedError, match="config_flowParamA_calculation = 'Fan2025'"):
        config_from_namelist(
            base + "config_flowLawExponent = 4.0\nconfig_flowParamA_calculation = 'Fan2025'\n"
        )
    assert not hasattr(rheology, "fan2025_flow_param")
    assert not hasattr(rheology, "arrhenius_flow_rate_albany")


def _albany_flow_rate_unguarded(t: ArrayLike) -> jax.Array:
    """The default spelling, transcribed as the reference the default is held to.

    The warm branch is evaluated at ``t`` on every lane.

    Args:
        t: The temperature (K).

    Returns:
        Albany's PB1982 flow rate at ``t``.
    """
    t = jnp.asarray(t)
    return jnp.where(
        t < rheology.PB1982_SWITCH_T,
        rheology.PB1982_A0_COLD
        * jnp.exp(-rheology.PB1982_Q_COLD / rheology.IDEAL_GAS_CONSTANT / jnp.maximum(t, 150.0)),
        rheology.PB1982_A0_WARM
        * jnp.exp(-rheology.PB1982_Q_WARM / rheology.IDEAL_GAS_CONSTANT / t),
    )


def test_the_albany_flow_rate_is_differentiable_at_zero_kelvin_and_bitwise_above_it() -> None:
    """The variant is finite at 0 K and bitwise the default wherever the default is finite.

    Albany's ternary (``ViscosityFO_Def.hpp:178-181``) evaluates one branch; our ``where`` evaluates
    both, and its transpose multiplies the unselected branch's derivative by zero. The warm branch's
    ``(Q/R t²)·exp(−Q/(R t))`` is inf × 0 = NaN at 0 K, which micrometre ice reaches (a prism of 0 K
    cells under ``config_thermal_thickness = 0``) as a NaN in the adjoint's flow-factor pullback
    (`solver/fo/assembly.py`). The default spelling (`fo_flow_rate_branches = shared`) is the
    unguarded one, bitwise (value, first and second derivative); the declared variant (`own_domain`)
    evaluates the warm branch at the switch where it is unselected. Under ``jit`` (the model's
    compiled form), on a dense ladder through 150 K, the switch and their neighbours: the variant's
    value and first and second derivatives are bitwise the default's wherever the default's are
    finite (the variant reduces to the default where it does not act) and finite everywhere. The
    default is non-finite only far below any temperature (its first derivative below ~1e-154 K, its
    second below ~1e-103 K). At 0 K the variant's derivative is 0 under the 150 K floor, where the
    default's is NaN (the control, asserted).
    """
    import functools

    jax.config.update("jax_enable_x64", True)
    default = rheology.paterson_budd_flow_rate_albany
    variant = functools.partial(rheology.paterson_budd_flow_rate_albany, own_domain=True)
    sw = rheology.PB1982_SWITCH_T
    ladder = np.unique(
        np.concatenate(
            [
                np.geomspace(1e-300, 1.0, 200),
                np.linspace(1e-3, 400.0, 4001),
                [
                    149.999999,
                    150.0,
                    150.000001,
                    np.nextafter(sw, 0),
                    sw,
                    np.nextafter(sw, 1e3),
                    273.15,
                ],
            ]
        )
    )
    t = jnp.asarray(ladder)

    def lanes(f: Callable[[jax.Array], jax.Array]) -> np.ndarray:
        return np.asarray(jax.jit(jax.vmap(f))(t))

    for f_var, f_def, f_ref in (
        (variant, default, _albany_flow_rate_unguarded),
        (jax.grad(variant), jax.grad(default), jax.grad(_albany_flow_rate_unguarded)),
        (
            jax.grad(jax.grad(variant)),
            jax.grad(jax.grad(default)),
            jax.grad(jax.grad(_albany_flow_rate_unguarded)),
        ),
    ):
        var, dflt, ref = lanes(f_var), lanes(f_def), lanes(f_ref)
        # the default is the unguarded spelling, NaN lanes included
        assert np.array_equal(dflt, ref, equal_nan=True), (
            "the default is not the unguarded spelling"
        )
        fin = np.isfinite(dflt)
        # the variant is bitwise the default wherever the default is finite; where it is not, the
        # defect itself — (Q/R)/t² overflows against exp(−Q/(R t)) = 0 below ~1e-150 K
        assert np.array_equal(var[fin], dflt[fin]), (
            f"not bitwise at {ladder[fin][var[fin] != dflt[fin]][:5]}"
        )
        assert np.isfinite(var).all(), f"non-finite at {ladder[~np.isfinite(var)][:5]}"
        assert (~fin).sum() == 0 or ladder[~fin].max() < 1e-100, ladder[~fin].max()
    at_zero = jnp.zeros(1)
    d_var = np.asarray(jax.jit(jax.vmap(jax.grad(variant)))(at_zero))
    d_def = np.asarray(jax.jit(jax.vmap(jax.grad(default)))(at_zero))
    assert np.isnan(d_def).all(), "the control did not land: the default is finite at 0 K"
    assert np.array_equal(d_var, np.zeros(1)), d_var
    assert float(variant(cast("jax.Array", 0.0))) == float(default(cast("jax.Array", 0.0)))
    # the spelling's declaration names this row and the default it holds
    from jaxmali.core.variants import FO_SPELLINGS

    spec = FO_SPELLINGS["fo_flow_rate_branches"]
    assert spec["default"] == "shared" and spec["values"] == ("shared", "own_domain")
    assert spec["gated_by"][1] == (
        "test_the_albany_flow_rate_is_differentiable_at_zero_kelvin_and_bitwise_above_it"
    )


def test_hydrostatic_n_equals_ocean_connection_n() -> None:
    """Albany's ``HYDROSTATIC`` effective pressure is MALI's ``ocean_connection_N`` at sea level 0.

    The two are algebraically identical, in different fp forms (multiplicative vs ρᵢg-factored
    division). Asserted over grounded, floating-clamped and land regions; if a future Albany or MALI
    change breaks the identity, this is the row that says the two solvers now disagree about N.
    """
    rng = np.random.default_rng(11)
    h = jnp.asarray(rng.uniform(0.0, 3000.0, 200))
    bed = jnp.asarray(rng.uniform(-2500.0, 1500.0, 200))
    n_albany = hydrology.hydrostatic_effective_pressure(h, bed, gravity=hydrology.GRAVITY, **_RHO)
    n_mali = hydrology.effective_pressure_ocean_connection(h, bed, **_RHO)
    np.testing.assert_allclose(np.asarray(n_albany), np.asarray(n_mali), rtol=1e-13, atol=1e-9)
    assert (np.asarray(n_albany) == 0.0).any(), "flotation clamp unexercised"
    assert (np.asarray(n_albany) > 0.0).any()


def test_albany_grounded_vs_mali_flotation_criterion() -> None:
    """Albany's grounded test and MALI's flotation criterion are complementary on iced cells.

    Albany's per-QP grounded test and MALI's cell-level flotation criterion are complementary on
    iced cells at sea level 0 (grounded == not floating), with the two recorded divergences firing:
    bare cells (H = 0: MALI says 'not floating' because there is no ice; Albany's arithmetic says
    'not grounded' over marine bed), and a nonzero sea level, which MALI's criterion sees and
    Albany's never does (the raw bed crosses the seam).
    """
    rng = np.random.default_rng(13)
    h = jnp.asarray(rng.uniform(1.0, 3000.0, 200))
    bed = jnp.asarray(rng.uniform(-2500.0, 1500.0, 200))
    grounded = np.asarray(extent.albany_grounded(h, bed, **_RHO))
    floating = np.asarray(extent.floating_cells(h, bed, sea_level=0.0, **_RHO))
    np.testing.assert_array_equal(grounded, ~floating)
    # Bare marine cell: 'not floating' (no ice) yet 'not grounded'.
    g0 = bool(extent.albany_grounded(jnp.zeros(1), jnp.asarray([-500.0]), **_RHO)[0])
    f0 = bool(extent.floating_cells(jnp.zeros(1), jnp.asarray([-500.0]), sea_level=0.0, **_RHO)[0])
    assert not g0 and not f0
    # Nonzero sea level reaches only MALI's criterion.
    f_sl = np.asarray(extent.floating_cells(h, bed, sea_level=50.0, **_RHO))
    assert (f_sl != floating).any(), "sea level did not move the MALI criterion"
    # Albany's test has no sea-level argument at all — structural, by signature.
    import inspect

    assert "sea_level" not in inspect.signature(extent.albany_grounded).parameters
