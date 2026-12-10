"""Controls: the pytree structure, `Config`-keyed retracing, the transforms.

Unit rows, no container.
"""

from functools import partial
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.core.config import Config, config_from_namelist
from jaxmali.core.controls import Controls, ControlTransform, Numerics

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _LowerSurfaceOptions = TypedDict(
        "_LowerSurfaceOptions", {"rho_ice": float, "rho_ocean": float, "sea_level": float}
    )

_NAMELIST = (
    "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
    "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
    "config_flowLawExponent = 3.0\n"
)


def test_grad_returns_the_controls_structure() -> None:
    """The gradient of a cost of the controls is a `Controls` of the same structure.

    ``jax.grad(cost)(controls)``'s treedef equals the controls', and an absent (``None``) field
    stays absent.
    """
    controls = Controls(mu_friction=jnp.arange(1.0, 5.0), smb=None)

    def cost(c: Controls) -> jax.Array:
        return jnp.sum(cast("jax.Array", c.mu_friction) ** 2)

    g = jax.grad(cost)(controls)
    assert isinstance(g, Controls)
    assert cast("Any", jax.tree_util.tree_structure(g)) == jax.tree_util.tree_structure(controls)
    np.testing.assert_array_equal(np.asarray(g.mu_friction), 2.0 * np.arange(1.0, 5.0))
    assert g.smb is None


def test_jit_retraces_on_config_change_only() -> None:
    """The retrace gate: one trace per configuration, and none for new control values.

    The same `Config` gives one trace; a changed `Config` (a different frozen value) gives a second.
    `Config` is static and hashable by construction; `Controls` is the traced argument.
    """
    traces = []

    @partial(jax.jit, static_argnames=("config", "numerics"))
    def cost(controls: Controls, config: Config, numerics: Numerics) -> jax.Array:
        traces.append(1)
        return (
            jnp.sum(cast("jax.Array", controls.mu_friction)) * config.rho_ice * (1.0 + numerics.dt)
        )

    cfg = config_from_namelist(_NAMELIST)
    num = Numerics()
    c1 = Controls(mu_friction=jnp.ones(4))
    c2 = Controls(mu_friction=2.0 * jnp.ones(4))

    cost(c1, cfg, num)
    cost(c2, cfg, num)  # new values, same structure/config: no retrace
    assert len(traces) == 1
    cfg2 = config_from_namelist(_NAMELIST.replace("910.0", "900.0"))
    cost(c1, cfg2, num)  # changed Config: must retrace
    assert len(traces) == 2
    cost(c1, cfg2, Numerics(dt=0.5))  # changed Numerics: also a static, retraces
    assert len(traces) == 3


def test_transform_positivity_by_construction() -> None:
    """No optimizer value maps to a non-positive mu: the optimizer's space is log-mu."""
    t = ControlTransform(mu_scale=1.0e8)
    z = Controls(mu_friction=jnp.array([-50.0, 0.0, 3.0]))  # arbitrary optimizer state
    phys = t.to_physical(z)
    assert bool(jnp.all(cast("jax.Array", phys.mu_friction) > 0.0))


def test_transform_roundtrip_and_scaling() -> None:
    """Physical to optimizer to physical is the identity.

    Heterogeneous controls land within about an order of magnitude of each other in optimizer space.
    """
    mu = jnp.array([5.0e7, 2.0e8])  # ~1e8
    smb = jnp.array([-2.0, 0.5])  # ~1
    t = ControlTransform(mu_scale=1.0e8, smb_scale=1.0)
    z = t.to_optimizer(Controls(mu_friction=mu, smb=smb))
    back = t.to_physical(z)
    np.testing.assert_allclose(np.asarray(back.mu_friction), np.asarray(mu), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(back.smb), np.asarray(smb), rtol=1e-12)
    mags = np.concatenate([np.abs(np.asarray(z.mu_friction)), np.abs(np.asarray(z.smb))])
    mags = mags[mags > 0]
    assert mags.max() / mags.min() < 20.0, f"optimizer-space spread too wide: {mags}"


def test_grad_composes_with_the_transform() -> None:
    """The chain an inversion runs: the gradient in optimizer space through `to_physical`.

    The structure is preserved.
    """
    t = ControlTransform(mu_scale=1.0e8)
    z0 = t.to_optimizer(Controls(mu_friction=jnp.array([1.0e8, 2.0e8])))

    def cost(z: Controls) -> jax.Array:
        c = t.to_physical(z)
        return jnp.sum(cast("jax.Array", c.mu_friction)) / 1.0e8

    g = jax.grad(cost)(z0)
    assert isinstance(g, Controls)
    # d cost / d log-mu = mu / 1e8, evaluated at the point
    np.testing.assert_allclose(np.asarray(g.mu_friction), [1.0, 2.0], rtol=1e-12)


def test_controls_none_fields_never_gain_gradients() -> None:
    """A cost that reads an absent control is a structural error to differentiate, not a zero."""
    with pytest.raises(TypeError):
        # Differentiating a cost that touches an absent control is a structural
        # error, not a silent zero.
        jax.grad(lambda c: jnp.sum(c.smb))(Controls(mu_friction=jnp.ones(2)))


# ---- surface-anchored initial condition ----

_RHO: "_LowerSurfaceOptions" = dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)


def test_surface_anchored_thickness_roundtrip() -> None:
    """The transform is the exact inverse of the forward surface map on every branch.

    Reconstruct s = lower_surface(H, b) + H from MALI's own geometry closures, invert it, and
    recover H: grounded, floating, GL-adjacent, bare land and open ocean in one vector.
    """
    from jaxmali.core.controls import surface_anchored_thickness
    from jaxmali.parameterizations.extent import lower_surface

    h = jnp.array([1000.0, 300.0, 100.0, 0.0, 0.0, 500.0])
    bed = jnp.array([100.0, -800.0, -600.0, 50.0, -700.0, -442.6])
    s = np.asarray(lower_surface(h, bed, **_RHO)) + np.asarray(h)
    h_back = surface_anchored_thickness(s, bed, **_RHO)
    np.testing.assert_allclose(np.asarray(h_back), np.asarray(h), rtol=0, atol=1e-9)


def test_surface_anchored_bed_sensitivity_by_branch() -> None:
    """dH/db is -1 on grounded ice and exactly 0 on floating ice.

    This is the correctness burden: on floating ice the surface follows from flotation and never
    touches the bed. A naive H = s - b everywhere fails this on the floating rows.
    """
    from jaxmali.core.controls import surface_anchored_thickness
    from jaxmali.parameterizations.extent import floating_cells, lower_surface

    h = jnp.array([1000.0, 300.0, 100.0, 500.0])
    bed = jnp.array([100.0, -800.0, -600.0, -300.0])
    s = jnp.asarray(np.asarray(lower_surface(h, bed, **_RHO)) + np.asarray(h))
    floating = np.asarray(floating_cells(h, bed, **_RHO))
    assert floating.any() and (~floating).any(), "fixture must cover both branches"

    jac = jax.jacobian(lambda b: surface_anchored_thickness(s, b, **_RHO))(bed)
    dh_db = np.diag(np.asarray(jac))
    np.testing.assert_array_equal(dh_db[floating], 0.0)
    np.testing.assert_array_equal(dh_db[~floating], -1.0)
    # Off-diagonal: the transform is per-cell local.
    assert float(np.abs(np.asarray(jac) - np.diag(dh_db)).max()) == 0.0
    # And dH/ds: 1 grounded, rho_o/(rho_o - rho_i) floating.
    jac_fn = jax.jacobian(lambda ss: surface_anchored_thickness(ss, bed, **_RHO))
    jac_s = np.diag(np.asarray(jac_fn(s)))
    np.testing.assert_array_equal(jac_s[~floating], 1.0)
    np.testing.assert_allclose(jac_s[floating], 1028.0 / (1028.0 - 910.0), rtol=1e-12)


def test_surface_anchored_continuous_at_the_grounding_line() -> None:
    """The two branches meet at the flotation knife-edge, so H is continuous there.

    A bed sweep through exact flotation produces a continuous H (no jump where the predicate flips):
    the branch selection is the same criterion both ways.
    """
    from jaxmali.core.controls import surface_anchored_thickness

    h_true = 800.0
    b_flot = -h_true * 910.0 / 1028.0  # exact flotation for this thickness
    s = h_true * (1.0 - 910.0 / 1028.0)  # the floating surface at that state
    beds = jnp.asarray(b_flot + np.linspace(-0.5, 0.5, 101))
    hh = np.asarray(surface_anchored_thickness(jnp.full(101, s), beds, **_RHO))
    assert float(np.abs(np.diff(hh)).max()) < 0.02  # ~linear in db, no O(H) jump
