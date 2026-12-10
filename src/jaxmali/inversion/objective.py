"""The inversion objective of Barnes et al. (2021): the misfit (eq. 6) and the assembled cost.

Reproduced from Barnes, Dias dos Santos, Goldberg, Gudmundsson, Morlighem, De Rydt, *The
transferability of adjoint inversion products between different ice flow models*, The Cryosphere 15,
1975-2000 (2021).

It is the reference's cost, not merely a reasonable one: a difference-of-differences comparison
makes the residual attributable to the operator only if our cost is the paper's, so every term is
cited rather than chosen.

Equation 6, the misfit::

    I = (1/2A) ∫ [(u - u_obs)/u_err]^2 dA
         + (1/2A) ∫ [(v - v_obs)/v_err]^2 dA        A = ∫ dA

Three properties that a default implementation gets wrong, each an argument:

1. **Normalised by area, not by cell count.** `1/(2A)` with `A = ∫ dA`. On a 500 m - 15 km mesh
   those differ by the whole cell-area distribution, and the paper's published `gamma_s`/`gamma_a`
   are only meaningful against this normalisation: the regularization (eq. 7) carries the same
   `1/(2A)`, which is what makes the two terms commensurable at all.
2. **Per component, not speed.** `u` and `v` enter separately, each divided by its own error.
   Fitting `|u|` is a different functional with a different minimiser.
3. **Weighted by the observational error**, which is why the observation operator owes the
   observations' errors and not merely their velocities, and why the paper's deposited measurements
   (the velocities, errors and standard deviations used in the inversions) are the load-bearing
   input rather than the raw product.

The misfit is a reduction over an observation set, deliberately: a snapshot is that sum at one
instant and a trajectory the same sum over instants.
"""

from typing import TYPE_CHECKING, Sequence

import jax.numpy as jnp
from jax.typing import ArrayLike

if TYPE_CHECKING:
    import jax


def velocity_misfit(
    components: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike]],
    *,
    cell_area: ArrayLike,
    observed: ArrayLike | None = None,
    domain: ArrayLike | None = None,
) -> jnp.ndarray:
    """Eq. 6 at one instant.

    Any number of components is accepted, so the same function covers a speed-only or a
    three-component fit without a second implementation; the caller decides the physics.

    **The error divides the residual, so a zero error is a division by zero, never clamped**: a
    clamped error silently reweights the misfit and produces a plausible number on the wrong
    functional.

    Cells outside ``observed`` contribute nothing, and the normalisation stays ``∫ dA`` over the
    whole computational area: eq. 6's `A` is the total area, not the observed area.

    **The mask is applied to the divisor, not only to the result, and that is a correctness
    requirement rather than a style.** Masking the result alone
    (``where(keep, ((x - x_obs)/e)**2, 0)``) gives the right value and a NaN gradient: the
    unselected branch is still evaluated, ``e = 0`` there forms an ``inf``, and reverse mode
    multiplies ``0 * inf``. The non-finite cotangent then reaches PETSc as a transpose solve that
    fails its preconditioner (``KSP reason -11``), a numerical-linear-algebra symptom two layers
    away from an observation mask. So the error is replaced by 1.0 outside the observed set before
    the division, and the result is masked as well: the double-`where`. **Renormalising by the
    observed area instead would be a different functional**: it would make the misfit's weight
    against the regularization depend on observational coverage, and the paper's published
    `gamma_s`/`gamma_a` are calibrated against the total. Stated because it is a real fork, as large
    as the unobserved share of the area.

    The terms outside ``domain`` are dropped from the sum, and the divisor stays ``∫ dA``. It masks
    the result; the division's guard stays ``observed``, a constant: every cell of ``domain`` is
    observed, so its error is nonzero and no ``inf`` forms, and the divide stays the one XLA folds
    into ``* (1/e)`` (a guard read from the traced domain moved the `composed` Newton spelling's
    arithmetic). A traced mask on the sum is still a different program: on an analytic fixture
    ``J`` and half or more of the gradient entries move by an ulp with the domain equal to
    ``observed`` (a subtraction of the excluded terms keeps ``J`` bitwise and not the gradient), so
    the domain is a behaviour change on every misfit, not a no-op where it equals the observed set.

    Args:
        components: ``(model, observed, error)`` triples; the paper's is
            ``[(u, u_obs, u_err), (v, v_obs, v_err)]``.
        cell_area: Each cell's area.
        observed: The boolean set on which an observation exists; None for every cell.
        domain: The subset of ``observed`` where the model has a velocity at that instant
            (`problem.MODEL_FILL`); None for all of ``observed``.

    Returns:
        The misfit: the area-weighted sum of squared normalised residuals over ``2A``.
    """
    area = jnp.asarray(cell_area)
    total = jnp.sum(area)
    keep = None if observed is None else jnp.asarray(observed)
    acc: float | jax.Array = 0.0
    for model, obs, err in components:
        e = jnp.asarray(err)
        if keep is None:
            acc = acc + jnp.sum(jnp.square((jnp.asarray(model) - jnp.asarray(obs)) / e) * area)
            continue
        safe_e = jnp.where(keep, e, 1.0)
        r = jnp.square((jnp.asarray(model) - jnp.asarray(obs)) / safe_e)
        acc = acc + jnp.sum(jnp.where(keep if domain is None else domain, r, 0.0) * area)
    return acc / (2.0 * total)


def velocity_misfit_curvature(
    components: Sequence[tuple[ArrayLike, ArrayLike, ArrayLike]],
    *,
    cell_area: ArrayLike,
    observed: ArrayLike | None = None,
) -> tuple[jnp.ndarray, ...]:
    """``d^2 I / du^2`` for eq. 6: **diagonal, and exactly so**.

    Eq. 6 is a sum of squares in the model field, so its curvature in observation space is the
    diagonal ``area_c / (A e_c^2)`` per component, with no cross terms and no approximation. That is
    what makes the Gauss-Newton Hessian of a velocity inversion cheap: the full ``J^T W J v`` needs
    one tangent solve, an elementwise multiply, and one adjoint solve, never an assembled ``W``.

    It is here rather than in the driver because it is the objective's second derivative, and this
    layer owns the objective; it takes no solver and no mesh, so the Gauss–Newton product through
    the velocity node needs no assembled ``W``.

    Args:
        components: ``(model, observed, error)`` triples, as :func:`velocity_misfit` takes them.
        cell_area: Each cell's area.
        observed: The boolean set on which an observation exists; None for every cell.

    Returns:
        One array per component, in the order given, masked to ``observed`` the same way
        :func:`velocity_misfit` masks its residual: the double-`where` on the divisor, because a
        zero error outside the observed set forms an ``inf`` that reverse mode turns into a NaN.
        The same trap, one derivative up.
    """
    area = jnp.asarray(cell_area)
    total = jnp.sum(area)
    keep = None if observed is None else jnp.asarray(observed)
    out = []
    for _model, _obs, err in components:
        e = jnp.asarray(err)
        safe_e = e if keep is None else jnp.where(keep, e, 1.0)
        d = area / (total * jnp.square(safe_e))
        out.append(d if keep is None else jnp.where(keep, d, 0.0))
    return tuple(out)


def thickness_misfit(
    thickness: ArrayLike,
    thickness_obs: ArrayLike,
    *,
    cell_area: ArrayLike,
    observed: ArrayLike | None = None,
) -> jnp.ndarray:
    """The transient gradient's objective: eq. 6's misfit on one field with unit error.

    ``(1/2A) ∫ (H - H_obs)^2 dA``: the thickness at a record instant against a reference record
    (MALI's own).

    Not a new functional: :func:`velocity_misfit` with one component and ``err = 1``. It has a name
    because the driver's ``--gradient`` states its cost through this layer rather than assembling
    one inline (the layer rule: `inversion/` owns the objective, and `optimize.py` never defines
    one), and because a trajectory objective on thickness is the shape a transient inversion takes.

    Args:
        thickness: The modelled thickness H.
        thickness_obs: The reference thickness H_obs.
        cell_area: Each cell's area.
        observed: The boolean set on which the reference exists; None for every cell.

    Returns:
        The misfit.
    """
    return velocity_misfit(
        [(thickness, thickness_obs, 1.0)], cell_area=cell_area, observed=observed
    )
