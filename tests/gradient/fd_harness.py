"""The finite-difference harness the gradient and solver tiers share.

A directional central difference, accepted by step refinement rather than a fixed bound.
"""

from collections.abc import Callable, Sequence
from typing import cast

from jax.typing import ArrayLike


def fd_refined(
    cost_fn: Callable[[ArrayLike], ArrayLike],
    line: tuple[ArrayLike, ArrayLike],
    steps: Sequence[float],
    reference: tuple[float, float],
    rtol: float = 1e-3,
) -> tuple[float, float]:
    """The directional central difference of ``cost_fn``, validated by step refinement.

    A step is accepted only when its central difference agrees with the next smaller candidate's:
    contamination shows up as step dependence. The tolerance mixes in an L2 scale: ``|g . d|`` for a
    Rademacher draw concentrates around ``||g||_2``, and the draw's own value alone would tighten
    without bound on a cancelling draw.

    Args:
        cost_fn: The cost, a function of the control.
        line: The control ``x0`` the difference is taken at, and the direction ``d``.
        steps: The candidate steps, largest first.
        reference: The analytic directional derivative, and the L2 scale the tolerance mixes in.
        rtol: The tolerance relative to the analytic value's magnitude plus the scale.

    Returns:
        The accepted central difference, and the tolerance.

    Raises:
        AssertionError: When no two consecutive candidates agree within twice the tolerance.
    """
    x0, d = line
    analytic, scale = reference
    tol = rtol * (abs(analytic) + scale)
    fds = []
    for s in steps:
        fds.append(
            (float(cast("float", cost_fn(x0 + s * d))) - float(cast("float", cost_fn(x0 - s * d))))
            / (2 * s)
        )
        if len(fds) > 1 and abs(fds[-2] - fds[-1]) <= 2 * tol:
            return fds[-1], tol
    raise AssertionError(
        f"no FD plateau: centrals {fds} at steps {steps} never agree within {2 * tol:.3e}"
    )
