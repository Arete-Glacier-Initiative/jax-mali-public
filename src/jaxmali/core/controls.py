"""The controls an optimization differentiates, the numerical choices, and the controls' transforms.

`jaxmali.core.config.Config` is the static physical configuration. `Controls` is the traced pytree,
the control vector an optimization differentiates, and `Numerics` carries the differentiation and
stepping choices that are neither physics nor controls. ``jax.grad(cost)(controls)`` returns a
pytree with the structure of `Controls`, and a change of `Config` is the only thing that may retrace
a jitted cost.

The parameter transforms live here, with the controls, because they are properties of the
parameters, not of the inverse problem: mu is positive (optimizing in log space makes a non-positive
mu unrepresentable rather than penalised), and heterogeneous controls are scaled to sit within about
one order of magnitude of each other, so that one step size serves the whole vector.

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Controls:
    """The control vector.

    Each field is a per-cell array or `None`. An absent control stays absent through flattening and
    differentiation, so the gradient pytree keeps the structure.
    """

    mu_friction: jax.Array | None = None  # basal friction coefficient, MPAS cell order
    # The rheology control: Albany's `stiffnessFactor`, in MPAS cell order, dimensionless and > 0.
    # It is the multiplicative factor on the rate factor that joint ice-sheet inversions invert for
    # beside the sliding coefficient (Barnes et al. 2021 eq. 7 sums over `k = 1, 2`, `log10(A)` and
    # `log10(C)`, and the paper's inversions carry the pair). `solver/diagnostic.py`
    # carries it in `_TRACED_PARAMS`, and `FO_CAPABILITIES` declares it differentiable. As a control
    # of the model, `Model.run(controls=…)` differentiates it beside basal friction without reaching
    # past the model to the backend.
    #
    # It enters as one of a pair because a gate that registers one parameter cannot see a defect
    # that appears only when two are registered together: one pair of parameters can be exact where
    # another is not.
    stiffness_factor: jax.Array | None = None
    smb: jax.Array | None = None  # surface mass balance [m/yr ice], MPAS cell order
    # The basal source as a control of its own [m/yr ice], <= 0 melting: separate files force it,
    # and an inversion recovers it independently of the SMB. conservation/mass applies it after the
    # SMB's application mask, capped in sequence on the MALI path.
    bmb: jax.Array | None = None

    def with_(self, **updates: "jax.Array | None") -> "Controls":
        """These controls with the named fields replaced.

        Args:
            **updates: The fields to replace, by name.

        Returns:
            The new controls.
        """
        from dataclasses import replace

        return replace(self, **updates)


@dataclass(frozen=True)
class Numerics:
    """The differentiation and stepping choices: neither physics (`Config`) nor controls.

    Static and hashable, as `Config` is.
    """

    h_cotangent_zero_ok: bool = False  # fixed-geometry opt-out of the H adjoint run
    dt: float = 1.0  # years per step, which the composable step reads


def surface_anchored_thickness(
    surface: ArrayLike,
    bed_topography: ArrayLike,
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
) -> jax.Array:
    """The initial thickness as a traced function of the surface and the bed.

    A change of variables in control space, kept with the log and positivity transforms because it
    is a property of the parameters. The model has two prognostic variables, H and T; the velocity
    is diagnosed, so there is no u0 to optimize. Where the geometric data is altimetry, the
    elevation is observed and the bed unknown: H0 is then determined rather than free, leaves the
    control vector, and b carries it. Controlling H0 and b independently against one observed
    surface is rank deficient, since only H0 + b is constrained. In practice ``surface`` is a
    control initialized at the observed surface and allowed to deviate under a prior; the structure
    here is the same.

    ``H = s - b`` holds on grounded ice only. On floating ice the surface follows from flotation and
    does not involve the bed, ``H = (s - sl) * rho_o / (rho_o - rho_i)``, and ``dH/db = 0`` there.
    Written as ``s - b`` everywhere, the derivative would be the wrong physics without complaint;
    the FD gate asserts that the floating branch returns zero bed sensitivity, which is the physics
    and the check at once.

    The branch is MALI's flotation criterion (``mpas_li_mask.F``, through
    `jaxmali.parameterizations.extent.floating_cells`): floating iff
    ``(rho_i/rho_o) * H <= sl - b``. Evaluated at the grounded hypothesis ``h_g = s - b`` it is
    equivalent to evaluating it at the floating thickness (multiply through by
    ``1 - rho_i/rho_o > 0``), so the map is the exact inverse of the forward surface reconstruction,
    and the two branches meet continuously at the grounding line. Bare land (``s == b > sl``) is
    grounded with ``H = 0``; open ocean (``s == sl``, ``b < sl``) is floating with ``H = 0``.

    It transforms the initial condition only. After t0 the surface is diagnosed from the prognostic
    H, so there is nothing to anchor, and the transient stays thickness-anchored.

    Args:
        surface: The surface elevation of each cell, in metres.
        bed_topography: The bed elevation of each cell, in metres.
        rho_ice: The density of ice.
        rho_ocean: The density of ocean water.
        sea_level: The sea level, in metres.

    Returns:
        The thickness of each cell, at least 0.
    """
    s = jnp.asarray(surface)
    b = jnp.asarray(bed_topography)
    r = rho_ice / rho_ocean
    h_grounded = s - b
    floating = r * h_grounded <= (sea_level - b)
    h_floating = (s - sea_level) / (1.0 - r)
    return jnp.maximum(jnp.where(floating, h_floating, h_grounded), 0.0)


def _refuse_untransformed(c: Controls) -> None:
    """Refuse a control `ControlTransform` does not map, which it would otherwise drop.

    Both of its methods build a fresh `Controls` field by field, so a control the transform does not
    name would come back as `None`: the optimizer would then differentiate a vector one component
    short and report convergence.

    ``stiffness_factor`` has no scale here. eq. 7 of Barnes et al. (2021) is written in ``log10``,
    and its published ``gamma_s`` and ``gamma_a`` are calibrated in that base; this transform works
    in the natural log, so routing the rheology control through it would rescale the regularization
    by ``(ln 10)^2 = 5.30`` while every array still looked plausible
    (`inversion/regularization.py`'s point 3). An inversion reproducing eq. 7 optimizes ``log10``
    directly and does not use this class.

    Args:
        c: The controls.

    Raises:
        NotImplementedError: Where ``stiffness_factor`` is set.
    """
    unmapped = [n for n in ("stiffness_factor",) if getattr(c, n) is not None]
    if unmapped:
        raise NotImplementedError(
            f"ControlTransform does not map {unmapped}; it would be silently "
            "dropped. This transform is NATURAL log and eq. 7's gammas are "
            "calibrated on log10 — optimize log10 directly (see the docstring)"
        )


@dataclass(frozen=True)
class ControlTransform:
    """The map between physical and optimizer space, field by field.

    mu is positive: it is optimized in log space, so an optimizer step can never produce a
    non-positive mu, positivity by construction rather than by clipping. The scales are reference
    magnitudes chosen so that the transformed components sit within about one order of magnitude of
    each other across heterogeneous controls. Pick them from the initial guess (the field's median
    magnitude, say), not from the data being inverted for.
    """

    mu_scale: float = 1.0
    smb_scale: float = 1.0
    bmb_scale: float = 1.0

    def to_optimizer(self, c: Controls) -> Controls:
        """Physical controls in optimizer space.

        Args:
            c: The physical controls.

        Returns:
            mu as the log of its ratio to its scale, and the SMB and the BMB divided by theirs.
        """
        _refuse_untransformed(c)
        return Controls(
            mu_friction=None if c.mu_friction is None else jnp.log(c.mu_friction / self.mu_scale),
            smb=None if c.smb is None else c.smb / self.smb_scale,
            bmb=None if c.bmb is None else c.bmb / self.bmb_scale,
        )

    def to_physical(self, z: Controls) -> Controls:
        """Controls in optimizer space, in physical space: `to_optimizer`'s inverse.

        Args:
            z: The controls in optimizer space.

        Returns:
            The physical controls.
        """
        _refuse_untransformed(z)
        return Controls(
            mu_friction=None if z.mu_friction is None else self.mu_scale * jnp.exp(z.mu_friction),
            smb=None if z.smb is None else self.smb_scale * z.smb,
            bmb=None if z.bmb is None else self.bmb_scale * z.bmb,
        )
