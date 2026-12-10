"""MALI's marshaling adapter: mirrors of Albany's mesh-updater evaluator.

``movingtop_surface``/``movingtop_consistent_bed`` mirror Albany's ``LandIce_UpdateZCoordinate``
semantics (minH = 1e-5 km, the evaluator's zero-sea-level frame). Solver-specific by content:
nothing above the protocol imports this module.
"""

from typing import TYPE_CHECKING, cast

import numpy as np

from jaxmali.parameterizations.extent import (
    MIN_THICKNESS_M,
    MarineExtension,
    extended_margin_fields,
)

if TYPE_CHECKING:
    import numpy.typing as npt


def movingtop_surface(
    thickness: np.ndarray,
    bed_topography: np.ndarray,
    *,
    rho_ice: float,
    rho_ocean: float,
) -> np.ndarray:
    """The elevation Albany's mesh updater rebuilds node-wise from a ``(thickness, bed)`` pair.

    With ``Adjust Surface Height`` on, ``s = floating ? h(1 - rho_i/rho_o) : bed + h``
    (``LandIce_UpdateZCoordinate_Def.hpp:112-125``; the evaluator's frame has sea level at 0 and
    ``minH`` = 1e-5 km = 1 cm). This is the mirror the consistency shim tests against, and the
    MovingTop fidelity gate asserts it reproduces MALI's marshaled elevation on every fixture: the
    on-but-inconsistent failure mode (an adjoint linearising a geometry the forward never solved)
    has no config signature and only this comparison sees it.

    Args:
        thickness: The ice thickness (m).
        bed_topography: The bed elevation (m).
        rho_ice: The ice density (kg m^-3).
        rho_ocean: The ocean density (kg m^-3).

    Returns:
        The rebuilt surface elevation (m).
    """
    h = np.asarray(thickness, dtype=np.float64)
    bed = np.asarray(bed_topography, dtype=np.float64)
    hh = np.maximum(h, 0.01)
    floating = rho_ice * hh + rho_ocean * bed < 0.0
    return np.where(floating, hh * (1.0 - rho_ice / rho_ocean), bed + hh)


def movingtop_consistent_bed(
    deck: tuple[np.ndarray, np.ndarray, MarineExtension],
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
    eps: float = MIN_THICKNESS_M,
) -> np.ndarray:
    """The volume ``bed_topography`` a thickness-adjoint deck must feed Albany's mesh updater.

    The true bed, overridden with the source cell's bed at marine extension targets whose marshaled
    ``(thickness, elevation)`` pair the updater cannot reproduce from ``(h, bed)`` alone.

    Fidelity shim. With ``ice_thickness`` registered, ``Adjust Surface Height`` rebuilds the mesh
    node-wise as ``s = floating ? h(1-rho_i/rho_w) : bed + h``
    (``LandIce_UpdateZCoordinate_Def.hpp:112-125``, flotation tested against a zero sea level).
    MALI's marine extension instead copies the source's surface and clamps
    ``thick = min(H_src, elev-bed, rho_o/(rho_o-rho_i) elev)``
    (``Interface_velocity_solver.cpp:1249-1271``); when ``H_src`` binds over a locally deeper bed,
    the flotation test re-floats the node and the rebuilt surface drops below the input one, so the
    adjoint linearises a geometry the forward never solved (grounded H-gradients off at 1e-3..1e-2
    while mu stays exact). Substituting the source's bed makes the reconstruction exact:
    ``s = bed_src + H_src`` is bit-identical to MALI's ``lower_src + H_src`` (grounded source:
    ``lower == bed`` by assignment), the grounded branch is guaranteed
    (``rho_i H + rho_o bed_src > 0`` is the source's own grounded test), and the branch's
    ``dz/dh = sigma`` matches the true forward map, whose bottom surface at these nodes is the
    constant ``bed_src``. Remove if the upstream mesh updater learns to anchor to the input mesh, or
    the marshaling becomes reconstruction-consistent.

    Only strictly grounded sources are supported: a floating source moves the node's bottom at
    ``-rho_i/rho_o`` per metre of ``H_src`` and sits exactly on the evaluator's flotation
    knife-edge, so no constant bed reproduces both the value and the derivative; that case needs the
    floating-branch variant (``bed'`` below the draft) and is refused until a fixture requires it.

    Host-side numpy at the linearization point, like :func:`marine_extension_map`; the returned bed
    is a per-solve constant (it changes only when the extension map or the binding clamp changes,
    never with ``H`` at a fixed selection), which is what lets backends key cache invalidation on
    its bytes.

    Args:
        deck: ``(thickness, bed_topography, extension)``: the deck's thickness and true bed (m),
            and the marine extension map (:func:`marine_extension_map`).
        rho_ice: The ice density (kg m^-3).
        rho_ocean: The ocean density (kg m^-3).
        sea_level: The sea level (m).
        eps: The interface's ``minThickness`` (m), the extension's floor.

    Returns:
        The bed the deck feeds the mesh updater (m).

    Raises:
        NotImplementedError: An inconsistent extension target has a floating source.
    """
    thickness, bed_topography, extension = deck
    h = np.asarray(thickness, dtype=np.float64)
    bed = np.asarray(bed_topography, dtype=np.float64)
    out = bed.copy()
    if extension.target.size == 0:
        return out
    thick, elev = cast(
        "tuple[npt.ArrayLike, npt.ArrayLike]",
        extended_margin_fields(
            h, bed, extension, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level, eps=eps
        ),
    )
    thick = np.asarray(thick)
    elev = np.asarray(elev)
    tgt = np.asarray(extension.target)
    src = np.asarray(extension.source)
    s_mt = movingtop_surface(thick, bed[tgt], rho_ice=rho_ice, rho_ocean=rho_ocean)
    bad = np.abs(s_mt - elev) > 1.0e-6
    if not bad.any():
        return out
    grounded_src = rho_ice * h[src] + rho_ocean * np.minimum(bed[src] - sea_level, 0.0) > 0.0
    if (bad & ~grounded_src).any():
        raise NotImplementedError(
            "movingtop_consistent_bed: an inconsistent extension target has a "
            "FLOATING source. The constant-bed substitution is only the true "
            "linearization for grounded sources (see docstring); the floating "
            "case needs the below-draft variant, unimplemented until a fixture "
            f"exercises it (targets {tgt[bad & ~grounded_src].tolist()})."
        )
    out[tgt[bad]] = bed[src[bad]]
    return out
