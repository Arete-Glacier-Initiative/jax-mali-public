"""The FO (Blatter-Pattyn) residual, assembled in JAX as Albany formulates it.

The FO (Blatter–Pattyn) residual, assembled in JAX: Albany's exact formulation, entry-identical
to the banked assembly truth.

This module owns geometry, quadrature and integration: reference bases, the physical-gradient map,
quadrature rules including the deck-dependent rule selection, side measures, the assembly scatter,
bank readers. It does not define physical laws: every constitutive/threshold law is imported from
``parameterizations/`` and evaluated here on interpolated QP fields:

- PB1982 flow rate + pressure-corrected temperature + Glen viscosity:
  ``rheology.paterson_budd_flow_rate_albany`` / ``pressure_corrected_temperature_albany`` /
  ``glen_flow_factor`` / ``glen_effective_viscosity`` (the MALI-vs-Albany law differences are
  recorded and asserted there);
- hydrostatic effective pressure: ``hydrology.hydrostatic_effective_pressure``;
- the per-QP grounded test (GLP): ``extent.albany_grounded``; the lateral ocean back-pressure +
  immersed ratio: ``extent.ocean_back_pressure``;
- the power-law sliding coefficient: ``friction.power_law_beta``.

Enforced by ``tests/unit/test_architecture.py`` (the imports' direction, and the law constants
spelled nowhere in ``solver/fo``).

What remains here, audited as numerics rather than physics: the volumetric weak form's integration
(``LandIce_StokesFOResid_Def.hpp:148-165``), the ``FO INTERP SURF GRAD`` body force ``ρ g ∇s``
(``StokesFOBodyForce_Def.hpp:198-199,429``: the only physics is the constant ρᵢg; the surface
gradient is basis evaluation), SDBC application (residual = 0 at constrained dofs,
``PHAL_SDirichlet_Def.hpp:66-82``: x is overwritten with the prescribed value before the fill), the
GLP zeroing application of extent's boolean (``BasalFrictionCoefficient_Def.hpp:713-728``: the
measured staircase, Albany-faithful), and the interpolation semantics the corrected temperature
needs: ``s̄`` is the barycenter value of nodal surface (= the 6-node mean for wedge C1,
``StokesFOBase.hpp:777``) while ``z̄`` is the measure-weighted QP average of z
(``StokesFOBase.hpp:1036``, ``PHAL_P0Interpolation_Def.hpp``); the two differ on irregular meshes.
The interface defaults that make these paths live on undeclared decks:
``Flow Rate Type 'Temperature Based'`` (``Interface.cpp:817``), the marshaled Clausius–Clapeyron
slope (``rheology.ICE_MELTING_POINT_PRESSURE_DEPENDENCE``, ``mpas_li_constants.F:67`` →
``Interface.cpp:712``), ``Use P0 Temperature`` true (``StokesFOBase.cpp:64``).
``Use Stiffening Factor`` also defaults true: the evaluator's own default is false
(``LandIce_ViscosityFO_Def.hpp:45``) and the MPAS interface overrides it
(``interfaceWithMPAS/Interface.cpp:818``), so it is live on every undeclared deck.

The stiffening path, from source rather than inference: MALI fills one value per FEM vertex from the
per-cell field (``Interface_velocity_solver.cpp:1129,1151``, default 1.0); Albany writes the nodal
field as a bare ``std::log`` of it, constant down each column, in the same loop that extrudes z
(``interfaceWithMPAS/Interface.cpp:215-217``; the ``max(s, 1e-8)`` floor at
``Interface_velocity_solver.cpp:1743`` belongs to the ASCII exporter and is not in this path); it is
interpolated to QPs by a plain P1 ``QP_VAL`` request (``StokesFOBase.cpp:592-593``, not the P0 path
temperature takes); and the evaluator applies ``mu *= exp(log s)`` at each QP
(``ViscosityFO_Def.hpp:289``). The law is ``parameterizations/rheology.stiffened_viscosity``; this
module only interpolates to QPs and evaluates it there. An entry-identity gate proves F matches on
what the fixture exercises, so a term inert on every bank is untested, not verified: the stiffening
is gated by ``assemblytruth_stiffness8km`` (0.5-2.0 on all 1105 cells), entry identity and the
Jacobian, plus a bitwise no-op proof on the four unit-stiffness banks.

Cubature is Intrepid2's own rules (banked ``intrepid2_cubature_tables.txt``): tri(8) on the basal
side (GLP), line(4)² on lateral quads; entry identity requires the same points, not merely the same
degree. The volume rule is deck-dependent (``Interface.cpp:835-837``): a deck that declares no
``Cubature Degree`` gets the interface's anisotropic default
``Cubature Degrees (Horiz Vert) = [4, 3]`` → tensor tri(4)×line(3), 12 QPs (shelf, mismip); a deck
that declares the scalar (humboldt: 4) keeps it and Albany builds the isotropic wedge rule
tri(4)×line(4), 18 QPs. The wrong rule shows as a u-dependent entry floor (~1.3e-9 on the humboldt
bank, worst in thin near-surface wedges, where the two rules' quadrature error on the rational
viscous integrand differs most); the rule per deck returns the floor to fp class.

Kernel constraints: no ``custom_vjp`` / ``stop_gradient`` / hand-written VJPs in the residual, which
is plain traced JAX, differentiable in u and in every field, vmap-able. The ``jnp.where`` at GLP and
the immersed-ratio clip are Albany-faithful (staircase/kinks); both are NaN-safe (no divisions
inside branches).

Units are Albany's internal system: coordinates/thickness/surface in km, velocity in m/yr, stress in
kPa; A in Pa^-n s^-1 exactly as the deck holds it. Fields live at FEM nodes in Albany's gid space
(gid = 2·(il·stride + cell) + comp, layer-major).

A Jacobian-transpose bug in the physical-gradient map (dN/dx_j = Σ_i dN/dξ_i (J^{-1})[j,i], not
[i,j]) is invisible wherever fields are element-wise constant: half a fixture can read 1e-17 while
the gradient map is wrong; only the grounded pin's warped fan exposes it. The negative control in
the gate exists for exactly this class.
"""

import os as _os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, TypeVar, cast

import jax
import jax.numpy as jnp
import numpy as np

# _SPY == Albany's secsInYr (Interface.cpp:815); _G crosses the interface.
from jaxmali.core.constants import GRAVITY as _G
from jaxmali.core.constants import SECONDS_PER_YEAR as _SPY
from jaxmali.mesh.fem import FemGrid
from jaxmali.parameterizations import extent as _extent
from jaxmali.parameterizations import friction as _friction
from jaxmali.parameterizations import hydrology as _hydrology
from jaxmali.parameterizations import rheology as _rheology

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.typing import ArrayLike

    from jaxmali.mesh.fem import DualTopology
    from jaxmali.parameterizations.extent import FemGeometrySelection, MaskAdjacency

#: the element body's output, which the element maps return along the element axis
_Out = TypeVar("_Out")

# Intrepid2 CubatureDirectTriDefault(4) — 6 points (banked table).
_TRI4_P = np.array(
    [
        [4.45948490915964890e-01, 4.45948490915964890e-01],
        [4.45948490915964890e-01, 1.08103018168070247e-01],
        [1.08103018168070247e-01, 4.45948490915964890e-01],
        [9.15762135097707430e-02, 9.15762135097707430e-02],
        [9.15762135097707430e-02, 8.16847572980458514e-01],
        [8.16847572980458514e-01, 9.15762135097707430e-02],
    ]
)
TRI4_W = np.array([1.11690794839005736e-01] * 3 + [5.49758718276609354e-02] * 3)
# Intrepid2 CubatureDirectLineGauss(3) — 2 points on [-1, 1].
_LINE3_P = np.array([-5.77350269189625731e-01, 5.77350269189625731e-01])
_LINE3_W = np.array([1.0, 1.0])
# CubatureDirectTriDefault(8) — 16 points (basal side under GLP).
TRI8_P = np.array(
    [
        [3.33333333333332982e-01, 3.33333333333332982e-01],
        [4.59292588292723125e-01, 4.59292588292723125e-01],
        [4.59292588292723125e-01, 8.14148234145536664e-02],
        [8.14148234145536664e-02, 4.59292588292723125e-01],
        [1.70569307751760207e-01, 1.70569307751760207e-01],
        [1.70569307751760207e-01, 6.58861384496479586e-01],
        [6.58861384496479586e-01, 1.70569307751760207e-01],
        [5.05472283170309566e-02, 5.05472283170309566e-02],
        [5.05472283170309566e-02, 8.98905543365938087e-01],
        [8.98905543365938087e-01, 5.05472283170309566e-02],
        [2.63112829634638112e-01, 7.28492392955404355e-01],
        [7.28492392955404355e-01, 8.39477740995798466e-03],
        [8.39477740995798466e-03, 2.63112829634638112e-01],
        [7.28492392955404355e-01, 2.63112829634638112e-01],
        [2.63112829634638112e-01, 8.39477740995798466e-03],
        [8.39477740995798466e-03, 7.28492392955404355e-01],
    ]
)
TRI8_W = np.array(
    [7.21578038388935028e-02]
    + [4.75458171336423139e-02] * 3
    + [5.16086852673591251e-02] * 3
    + [1.6229248811599040e-02] * 3
    + [1.36151570872174971e-02] * 6
)
# CubatureDirectLineGauss(4) — 3 points (lateral quad sides, tensor).
_LINE4_P = np.array([-7.74596669241483404e-01, 0.0, 7.74596669241483404e-01])
_LINE4_W = np.array([5.55555555555555358e-01, 8.88888888888888840e-01, 5.55555555555555358e-01])
# CubatureDirectLineGauss(8): 5 points. Intrepid2 gives ceil((deg+1)/2) points, so degree 8 takes 5
# and is exact to 9: the rule of a deck that declares `Cubature Degree: 8` (the default case's
# `albany_input.yaml:20`).
_LINE8_P = np.array(
    [
        -9.06179845938663993e-01,
        -5.38469310105683091e-01,
        0.0,
        5.38469310105683091e-01,
        9.06179845938663993e-01,
    ]
)
_LINE8_W = np.array(
    [
        2.36926885056189088e-01,
        4.78628670499366468e-01,
        5.68888888888888888e-01,
        4.78628670499366468e-01,
        2.36926885056189088e-01,
    ]
)

# shards Wedge<6> faces: quads 0-2, triangles 3 (bottom, nodes 0,2,1) and 4
# (top); exo side ids are ordinal+1.
WEDGE_QUAD_FACES = {1: (0, 1, 4, 3), 2: (1, 2, 5, 4), 3: (0, 3, 5, 2)}


def fo_lateral_nodes(grid: "FOGrid") -> np.ndarray:
    """The sideset's node map (n_lat, 4), host-side, so it can travel traced.

    Args:
        grid: The FO grid.

    Returns:
        The map, ``(n_lat, 4)``.
    """
    le = np.asarray(grid.lateral_elems, dtype=np.int64)
    if le.size == 0:
        return np.zeros((0, 4), dtype=np.int64)
    fi = np.stack([WEDGE_QUAD_FACES[int(x)] for x in np.asarray(grid.lateral_sides)])
    return np.asarray(grid.conn, dtype=np.int64)[le][np.arange(le.size)[:, None], fi]


WEDGE_BOTTOM = (0, 2, 1)


def wedge_basis(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """HGRAD_WEDGE_C1 values and reference gradients at ``pts``.

    HGRAD_WEDGE_C1 values and reference gradients at ``pts`` (tri_x, tri_y, z∈[-1,1]); nodes 0-2
    bottom, 3-5 top.

    Args:
        pts: The reference points ``(tri_x, tri_y, z)``.

    Returns:
        The basis values and reference gradients at each point.
    """
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    lam = np.stack([1 - x - y, x, y], 1)
    n = np.concatenate([lam * ((1 - z) / 2)[:, None], lam * ((1 + z) / 2)[:, None]], 1)
    dldx = np.array([-1.0, 1.0, 0.0])
    dldy = np.array([-1.0, 0.0, 1.0])
    dn = np.zeros((pts.shape[0], 6, 3))
    for i in range(3):
        dn[:, i, 0] = dldx[i] * (1 - z) / 2
        dn[:, i, 1] = dldy[i] * (1 - z) / 2
        dn[:, i, 2] = -lam[:, i] / 2
        dn[:, 3 + i, 0] = dldx[i] * (1 + z) / 2
        dn[:, 3 + i, 1] = dldy[i] * (1 + z) / 2
        dn[:, 3 + i, 2] = lam[:, i] / 2
    return n, dn


# Volume rules keyed by the deck's `Cubature Degree` (see module docstring).
#
# The triangle half is part of the key. Intrepid2 builds a wedge rule as
# `CubatureDirectTriDefault(d)` ⊗ `CubatureDirectLineGauss(d)`, so a deck-declared scalar sets both.
# A construction that varied only the line and always used the degree-4 triangle would be correct
# for the interface's anisotropic [4, 3] default (triangle 4, line 3) and a declared scalar 4
# (triangle 4, line 4), and silently wrong for any other scalar, so the pairing is explicit per key:
#
#   3 → TRI4 ⊗ LINE3   the interface's [4, 3] default, keyed by its line degree
#   4 → TRI4 ⊗ LINE4   a declared scalar 4 (triangle degree 4 coincides)
#   8 → TRI8 ⊗ LINE8   a declared scalar 8: 16 × 5 = 80 points
#
# The `raise` below refuses any other key.
LINE_RULES = {
    3: ((_TRI4_P, TRI4_W), (_LINE3_P, _LINE3_W)),
    4: ((_TRI4_P, TRI4_W), (_LINE4_P, _LINE4_W)),
    8: ((TRI8_P, TRI8_W), (_LINE8_P, _LINE8_W)),
}

# ---- Albany's depth-integrated model ----------------------------------------
# CubatureDirectLineGauss(7): 4 points, Intrepid2's own literals
# (Intrepid2_CubatureDirectLineGaussDef.hpp, the degree-6/7 entry), ascending as the banked rules
# above are (Intrepid2 lists them descending; the order moves only a sum's rounding).
LINE7_P = np.array(
    [
        -8.611363115940525752239464888928095050957e-1,
        -3.399810435848562648026657591032446872006e-1,
        3.399810435848562648026657591032446872006e-1,
        8.611363115940525752239464888928095050957e-1,
    ]
)
LINE7_W = np.array(
    [
        3.478548451374538573730639492219994072353e-1,
        6.521451548625461426269360507780005927647e-1,
        6.521451548625461426269360507780005927647e-1,
        3.478548451374538573730639492219994072353e-1,
    ]
)


def i4_wedge_basis(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Albany's depth-integrated solution basis at ``pts``.

    Albany's depth-integrated solution basis at ``pts`` (tri_x, tri_y, ξ∈[-1,1]):
    ``Basis_Derived_HGRAD_WEDGE<HGRAD_TRI_Cn(1), HGRAD_LINE_I4>``
    (LandIce_StokesFOBase.cpp:170-173), nodes 0-2 the bed and 3-5 the surface as the C1 wedge's. The
    line half is ``Intrepid2_HGRAD_LINE_I4_FEMDef.hpp`` in its own expression with
    ``c0 = c1 = c2 = 1``: ``z = (1 - ξ)/2``, ``f = (1 - z)(1 + z(c0 + z(c1 + z c2))) = 1 - z⁴``,
    values ``(1 - f, f)`` and ξ-gradients ``(dfdz/2, -dfdz/2)``: the SIA profile z⁴ hard-coded at n
    = 3.

    Args:
        pts: The reference points ``(tri_x, tri_y, xi)``.

    Returns:
        The basis values and reference gradients at each point.
    """
    x, y, xi = pts[:, 0], pts[:, 1], pts[:, 2]
    c0 = c1 = c2 = 1.0
    z = (1.0 - xi) / 2.0
    f = (1 - z) * (1.0 + z * (c0 + z * (c1 + z * c2)))
    dfdz = c0 - 1.0 + z * (2.0 * (c1 - c0) + z * (3.0 * (c2 - c1) - z * 4.0 * c2))
    line = (1.0 - f, f)
    dline = (dfdz / 2.0, -dfdz / 2.0)
    lam = np.stack([1 - x - y, x, y], 1)
    dldx = np.array([-1.0, 1.0, 0.0])
    dldy = np.array([-1.0, 0.0, 1.0])
    n = np.zeros((pts.shape[0], 6))
    dn = np.zeros((pts.shape[0], 6, 3))
    for a in range(2):
        for i in range(3):
            k = 3 * a + i
            n[:, k] = lam[:, i] * line[a]
            dn[:, k, 0] = dldx[i] * line[a]
            dn[:, k, 1] = dldy[i] * line[a]
            dn[:, k, 2] = lam[:, i] * dline[a]
    return n, dn


#: The depth-integrated model's volume rule: TRI4 ⊗ LINE7, the interface's
#: `Cubature Degrees (Horiz Vert)` [4, 7] (Interface.cpp:756-759), with both bases at its points:
#: the I4 solution basis (``BF``, ``GradBF``) and the C1 wedge that maps the reference element
#: (`Intrepid2 Ref-To-Phys Map Basis` = the cell's own, ``PHAL_ComputeBasisFunctions``: the Jacobian
#: from the map basis, `GradBF = J⁻ᵀ ∇φ` from the FE one): (qw, nb, dnb, nb_map, dnb_map).
DI_QP = np.array([[px, py, pz] for (px, py) in _TRI4_P for pz in LINE7_P])
DI_RULE = (
    np.array([wt * wl for wt in TRI4_W for wl in LINE7_W]),
    *i4_wedge_basis(DI_QP),
    *wedge_basis(DI_QP),
)
#: per quadrature point, its height above the bed in the reference column, ``(ξ + 1)/2`` — the
#: interface's lookup of the MALI layer whose temperature the point takes (Interface.cpp:290-296)
DI_QP_HEIGHT = (DI_QP[:, 2] + 1.0) / 2.0
#: The element axis is mapped in chunks, not all at once.
#:
#: `jax.vmap` over every element materialises every intermediate across the whole axis, so most of
#: the compiled kernel's traffic is temporaries that exist only because the batch is the whole mesh:
#: the kernel is traffic-bound. Fusing the kernel is not the remedy, because a fused primal and a
#: `jacfwd` Jacobian are Jacobians of different functions.
#:
#: Blocking does not have that problem. `lax.map(f, xs, batch_size=B)` is a `scan` over `vmap`ed
#: chunks; `jacfwd` differentiates through a `scan` exactly as through a `vmap`, so J stays the
#: Jacobian of the same function, and both sides use the same B (a block applied on one side only
#: would make J the Jacobian of a different function). Only the live set changes: a chunk's temps
#: are B/ne of the full ones, and at a small B they stay in cache.
#:
#: The optimum block is neither a constant number of elements nor a constant number of bytes, and it
#: tracks the XLA:CPU intra-op pool, which jax sizes from the CPU affinity: a block is chosen at the
#: affinity a run binds, and an isolated kernel's fine ranking at another affinity is not evidence
#: about the solve. Blocking against not blocking is what transfers, at several times per Newton
#: step.
#:
#: This constant must not travel to a GPU: the optimum inverts there. Blocking wins on a CPU because
#: a chunk's temps stay in cache; a GPU wants large batches for occupancy, with tiling inside its
#: own fused kernel, and a `lax.map` over small chunks serialises it into launches that cannot fill
#: the device. `JAXMALI_FO_ELEM_BLOCK` overrides the value below, which is the CPU form and stays
#: the default (a positive integer, or `none` for the plain `vmap`), read once here because every
#: entry point binds it as a default argument at import (`DISSIPATION_PEAK_BYTES`'s precedent,
#: below).
#:
#: `None` restores the plain `vmap` and the graph is emitted unchanged, which is what the bitwise
#: gates and every banked array are compared against.
#:
#: A block change is not motion, on the host either: on XLA:CPU the full blocks are bitwise across
#: block sizes and the remainder is not. The trailing `n % block` elements run as one `vmap` of that
#: odd width (`map_elements`), which lowers differently, and a partition's remainder is arbitrary.
#: So any other block is a declared configuration.
_ELEM_BLOCK_ENV = "JAXMALI_FO_ELEM_BLOCK"

#: The forward's default block is 8. Under the remainder pin a block of 8 runs every element in a
#: full chunk or in block 32's own remainder, so it is bitwise block 32's, and it is faster per
#: Newton step and lighter once the pinned table is built in place (`_map_elements_pinned_into`).
#: The derivative θ-kernels keep 32. 32 is selectable with `JAXMALI_FO_ELEM_BLOCK=32`.
_DEFAULT_ELEM_BLOCK = 8


def _elem_block_from_env(default: "int | None" = _DEFAULT_ELEM_BLOCK) -> "int | None":
    """`JAXMALI_FO_ELEM_BLOCK` -> the element block, or ``default`` when unset.

    Raises on anything that is not a positive integer or ``none``: a silently-defaulted knob is how
    a run measures a block it did not run.

    Args:
        default: The block when the variable is unset.

    Returns:
        The block, or None for ``none``.

    Raises:
        ValueError: If the variable is neither a positive integer nor ``none``.
    """
    raw = _os.environ.get(_ELEM_BLOCK_ENV, "").strip()
    if not raw:
        return default
    if raw.lower() == "none":
        return None
    try:
        block = int(raw)
    except ValueError:
        block = 0
    if block < 1:
        raise ValueError(f"{_ELEM_BLOCK_ENV}={raw!r}: a positive integer, or 'none'")
    return block


ELEM_BLOCK: int | None = _elem_block_from_env()


#: Block 32's remainder is every block's. XLA:CPU lowers a `vmap` of an odd width differently: full
#: blocks are bitwise across sizes and the remainder is not, and that one difference moves a
#: trajectory at round-off from its first solve. Block 32 is the banked spelling and every bank is
#: its arithmetic, so its remainder is pinned: under any other block the trailing ``n % 32``
#: elements run as one `vmap` of that width, exactly as block 32 runs them (`map_elements_pinned`),
#: and block 32 itself runs the code below unchanged.
#:
#: The pin is the element block's, never a caller's own block. A caller whose block is not
#: `ELEM_BLOCK` / `derivative_elem_block` passes ``pin=False`` and runs unpinned. The one such
#: caller is the heating export, whose block is its memory budget's (`dissipation_block`), and
#: every thermal bank is its arithmetic at that block; pinned, a budget block that neither divides
#: 32 nor is a multiple of it would be refused at the first heating export.
REMAINDER_BLOCK = 32


def map_elements_pinned(body_v: "Callable[..., _Out]", xs: tuple, block: int) -> _Out:
    """Map a body over the element axis under a block, as block 32 computes it.

    ``body_v`` over the element axis under a block other than `REMAINDER_BLOCK`, its arithmetic
    bitwise block 32's: full chunks of ``block``, then any elements those leave short of a multiple
    of 32 in full chunks of 32, then the trailing ``n % 32`` as one batch of that width, which is
    block 32's own remainder. Each element therefore runs in a full block or in block 32's remainder
    batch, never in a batch of another odd width. The trailing batch is not folded into a clamped,
    overlapping last block (`map_elements`' note). A block that neither divides 32 nor is a
    multiple of it has no such split, and is refused.

    Args:
        body_v: The body, vmapped over a chunk's elements.
        xs: The inputs, each with the element axis leading.
        block: The element block.

    Returns:
        The outputs, along the element axis.

    Raises:
        ValueError: If ``block`` neither divides nor is a multiple of `REMAINDER_BLOCK`.
    """
    base = REMAINDER_BLOCK
    if base % block and block % base:
        raise ValueError(
            f"elem_block {block}: a block other than {base} must divide it or be a multiple of "
            f"it, so that every element runs in a full block or in block {base}'s remainder"
        )
    n = int(xs[0].shape[0])
    rem = n % base
    head = n - rem
    n_blk = head // block
    n_base = (head - n_blk * block) // base
    if head == 0:  # fewer elements than one block of 32: block 32's own `body_v(*xs)`
        return body_v(*xs)
    parts = []
    # the FULL chunks always in a scan, a scan of one included: a width-32 batch run on its own
    # lowers differently from one in a scan body (block 64 on humboldt3km, whose one leftover
    # chunk of 32 ran on its own, moved 3,706 geometry entries); only the trailing remainder
    # runs on its own, as block 32 runs it
    for start, width, count in ((0, block, n_blk), (n_blk * block, base, n_base)):
        if count == 0:
            continue

        def body(_: None, i: "jax.Array", start: int = start, width: int = width) -> tuple:
            s = start + i * width
            return None, body_v(*[jax.lax.dynamic_slice_in_dim(x, s, width, axis=0) for x in xs])

        ys: Any
        _, ys = jax.lax.scan(body, None, jnp.arange(count))
        parts.append(
            jax.tree_util.tree_map(
                lambda y, c=count, w=width: y.reshape((c * w,) + y.shape[2:]), ys
            )
        )
    if rem:
        parts.append(body_v(*[jax.lax.dynamic_slice_in_dim(x, head, rem, axis=0) for x in xs]))
    if len(parts) == 1:
        return parts[0]
    return jax.tree_util.tree_map(lambda *ps: jnp.concatenate(ps, axis=0), *parts)


def _map_elements_pinned_into(body_v: "Callable[..., _Out]", xs: tuple, block: int) -> _Out:
    """Map over the elements in pinned chunks into one preallocated output.

    `map_elements_pinned`'s order and widths, each chunk written into one preallocated output as
    `map_elements_into` writes at block 32: no stacked ``ys``, no ``concatenate``. The stacked
    spelling copies the whole output at its ``concatenate``, which for the QP-geometry table is the
    copy `map_elements_into` exists to avoid. The same refusal as `map_elements_pinned`.

    Args:
        body_v: The body, vmapped over a chunk's elements.
        xs: The inputs, each with the element axis leading.
        block: The element block.

    Returns:
        The output.

    Raises:
        ValueError: If ``block`` neither divides nor is a multiple of `REMAINDER_BLOCK`.
    """
    base = REMAINDER_BLOCK
    if base % block and block % base:
        raise ValueError(
            f"elem_block {block}: a block other than {base} must divide it or be a multiple of "
            f"it, so that every element runs in a full block or in block {base}'s remainder"
        )
    n = int(xs[0].shape[0])
    rem = n % base
    head = n - rem
    n_blk = head // block
    n_base = (head - n_blk * block) // base
    if head == 0:  # fewer elements than one block of 32: block 32's own `body_v(*xs)`
        return body_v(*xs)
    proto = jax.eval_shape(
        body_v, *[jax.ShapeDtypeStruct((block,) + x.shape[1:], x.dtype) for x in xs]
    )
    out = jax.tree_util.tree_map(lambda p: jnp.zeros((n,) + p.shape[1:], p.dtype), proto)
    # the full chunks in a scan, a scan of one included (`map_elements_pinned`'s note)
    for start, width, count in ((0, block, n_blk), (n_blk * block, base, n_base)):
        if count == 0:
            continue

        def body(acc: object, i: "jax.Array", start: int = start, width: int = width) -> tuple:
            s = start + i * width
            y = body_v(*[jax.lax.dynamic_slice_in_dim(x, s, width, axis=0) for x in xs])
            return jax.tree_util.tree_map(
                lambda a, v: jax.lax.dynamic_update_slice_in_dim(a, v, s, 0), acc, y
            ), None

        out, _ = jax.lax.scan(body, out, jnp.arange(count))
    if rem:
        y = body_v(*[jax.lax.dynamic_slice_in_dim(x, head, rem, axis=0) for x in xs])
        out = jax.tree_util.tree_map(
            lambda a, v: jax.lax.dynamic_update_slice_in_dim(a, v, head, 0), out, y
        )
    return out


def map_elements(
    fn: "Callable[..., _Out]",
    xs: tuple,
    block: int | None,
    *,
    remat: bool = False,
    batched: bool = False,
    pin: bool = True,
) -> _Out:
    """`vmap(fn)` over the element axis, in chunks of ``block``.

    ``pin``: ``block`` is the caller's element block, so any block but 32 runs under
    `map_elements_pinned`. ``pin=False`` declares a block of the caller's own (the heating export's
    memory budget), which runs the code below unchanged at any value.

    ``batched=True`` hands ``fn`` the whole block with its leading element axis instead of vmapping
    it over one element: the transposed element kernel's spelling, whose `jax.vjp` is taken over the
    batched kernel per block (the transpose of a batched contraction lowers better than a batched
    transpose). A Python branch: the default emits the graph it always emitted.

    ``block=None`` emits the plain `vmap`: a Python branch, not a `where`, so the unblocked graph is
    identical rather than merely value-identical (the same discipline `geometry is None` follows
    below: a node added to the reverse-mode graph moves a banked adjoint while the forward stays
    bitwise).

    ``remat=True`` checkpoints the block body, and it is the derivative closure's setting, never the
    forward's. Reverse mode through the block scan stores every block's forward intermediates for
    the backward pass, so the adjoint's sweep is memory-bound on its own residuals; `jax.checkpoint`
    on the vmapped body keeps only the block's inputs and recomputes its forward inside the
    transpose, which also makes it faster. Forward mode (a jvp, the tangent) stores nothing either
    way and is unaffected. The forward residual and the Jacobian keep ``remat=False`` so their
    graphs, and every bitwise digest of them, are untouched.

    Args:
        fn: The per-element body.
        xs: The inputs, each with the element axis leading.
        block: The element block, or None for the plain ``vmap``.
        remat: Whether the block body is checkpointed for reverse mode.
        batched: Whether ``fn`` takes a whole block rather than one element.
        pin: Whether ``block`` is the caller's element block, run as block 32 computes it.

    Returns:
        The outputs, along the element axis.
    """
    body_v = fn if batched else (jax.checkpoint(jax.vmap(fn)) if remat else jax.vmap(fn))
    if block is None or block <= 0:
        return body_v(*xs)
    if pin and block != REMAINDER_BLOCK:
        return map_elements_pinned(body_v, xs, block)
    n = int(xs[0].shape[0])
    if n % block == 0 and not remat and not batched:
        return jax.lax.map(lambda t: fn(*t), xs, batch_size=block)
    # The remainder without the slice. `lax.map(batch_size=b)` spells a leading axis that is not a
    # multiple of `b` as `xs[:n_full].reshape(nb, b, ...)` plus a separate `vmap` over
    # `xs[n_full:]`, and XLA:CPU materialises that prefix slice as a fresh buffer on every call
    # (``slice_bitcast_fusion`` in the compiled HLO). With the QP geometry hoisted per state the
    # table is (ne, nqp, 6, 3), and the copy of it would be the bulk of the per-call transient; a
    # partition's local element count is never a multiple of the block, so every residual and every
    # Jacobian would pay it.
    #
    # Spelled instead as a loop over the `n // b` full blocks that reads each block with
    # `dynamic_slice` straight off the operands (no prefix slice, no reshape, no copy), plus the
    # same `vmap` over the `rem` trailing elements `lax.map` runs (a `dynamic_slice` of `rem` rows,
    # which is a copy of `rem` rows and nothing more). The remainder is deliberately not folded into
    # a clamped, overlapping last block of `b`: a kernel vmapped over 26 elements and the same
    # kernel vmapped over 32 are not bitwise on every deck, and this spelling keeps every element
    # inside a batch of exactly the size it had.
    nb = n // block
    rem = n - nb * block
    if nb == 0:  # fewer elements than one block: `lax.map`'s remainder-only path
        return body_v(*xs)

    # A scan over block indices with stacked outputs (`lax.map`'s own structure minus the prefix
    # slice), and not a `fori_loop` carrying the whole output: that spelling is bitwise and
    # copy-free forward, but under reverse mode the carried (n, 6, 2) output is threaded through
    # every iteration's transpose, which slows the adjoint. Stacked `ys` are what the scan's VJP
    # already handles at `lax.map`'s cost.
    def body(_: None, i: "jax.Array") -> tuple:
        s = i * block
        return None, body_v(*[jax.lax.dynamic_slice_in_dim(x, s, block, axis=0) for x in xs])

    ys: Any
    _, ys = jax.lax.scan(body, None, jnp.arange(nb))
    main = jax.tree_util.tree_map(lambda y: y.reshape((nb * block,) + y.shape[2:]), ys)
    if rem == 0:
        return main
    tail = body_v(*[jax.lax.dynamic_slice_in_dim(x, nb * block, rem, axis=0) for x in xs])
    return jax.tree_util.tree_map(lambda m, t: jnp.concatenate([m, t], axis=0), main, tail)


def map_elements_into(fn: "Callable[..., _Out]", xs: tuple, block: int | None) -> _Out:
    """Map over the elements in chunks into one preallocated output.

    `vmap(fn)` over the element axis in chunks of ``block``, writing each chunk into one
    preallocated output: no stacked `ys`, no reshape, no concatenate.

    Why this is not `map_elements`: that spelling stacks `ys` and, when the element count is not a
    multiple of the block (a partition's never is), `concatenate`s the trailing chunk onto them,
    which copies the whole output. For the residual the output is (ne, 6, 2) and the copy is free.
    For the QP-geometry table it is (ne, nqp, 6, 3), and the copy is the entire saving: this
    spelling's cold build peaks near the table's own size, where a plain `vmap` or `map_elements`
    peaks near twice it, and it is faster.

    The reverse-mode objection to a carried output (`map_elements`' note) does not reach here. The
    QP geometry is a forward-loop cache and nothing else (`volume_kernel`'s own note: ``dF/dtheta``
    differentiates thickness -> coords, so the adjoint path passes ``geometry=None`` and evaluates
    the geometry inside the traced graph). The only caller is `FOSolveContext.install_geometry`,
    outside any transpose.

    ``block=None`` emits the plain `vmap`, unchanged graph, as `map_elements` does and for the same
    reason.

    Args:
        fn: The per-element body.
        xs: The inputs, each with the element axis leading.
        block: The element block.

    Returns:
        The output.
    """
    if block is None or block <= 0:
        return jax.vmap(fn)(*xs)
    if block != REMAINDER_BLOCK:
        return _map_elements_pinned_into(jax.vmap(fn), xs, block)
    n = int(xs[0].shape[0])
    body_v = jax.vmap(fn)
    if n <= block:
        return body_v(*xs)
    nb, rem = n // block, n - (n // block) * block
    proto = jax.eval_shape(
        body_v, *[jax.ShapeDtypeStruct((block,) + x.shape[1:], x.dtype) for x in xs]
    )
    out0 = jax.tree_util.tree_map(lambda p: jnp.zeros((n,) + p.shape[1:], p.dtype), proto)

    def body(acc: object, i: "jax.Array") -> tuple:
        s = i * block
        y = body_v(*[jax.lax.dynamic_slice_in_dim(x, s, block, axis=0) for x in xs])
        return jax.tree_util.tree_map(
            lambda a, v: jax.lax.dynamic_update_slice_in_dim(a, v, s, 0), acc, y
        ), None

    out, _ = jax.lax.scan(body, out0, jnp.arange(nb))
    if rem:
        y = body_v(*[jax.lax.dynamic_slice_in_dim(x, nb * block, rem, axis=0) for x in xs])
        out = jax.tree_util.tree_map(
            lambda a, v: jax.lax.dynamic_update_slice_in_dim(a, v, nb * block, 0), out, y
        )
    return out


VOLUME_RULES = {}
for _deg, ((_tp, _tw), (_lp, _lw)) in LINE_RULES.items():
    _qp = np.array([[px, py, pz] for (px, py) in _tp for pz in _lp])
    _qw = np.array([wt * wl for wt in _tw for wl in _lw])
    VOLUME_RULES[_deg] = (_qw, *wedge_basis(_qp))

_QP = np.array([[px, py, pz] for (px, py) in _TRI4_P for pz in _LINE3_P])
_QW = np.array([wt * wl for wt in TRI4_W for wl in _LINE3_W])
_NB, _DNB = wedge_basis(_QP)
TRI8_BF = np.stack([1 - TRI8_P[:, 0] - TRI8_P[:, 1], TRI8_P[:, 0], TRI8_P[:, 1]], 1)
_TRI4_BF = np.stack([1 - _TRI4_P[:, 0] - _TRI4_P[:, 1], _TRI4_P[:, 0], _TRI4_P[:, 1]], 1)

#: The basal side's rules keyed by BC 0's `Cubature Degree`: Intrepid2's
#: ``CubatureDirectTriDefault`` at that degree on the side triangle (LandIce_StokesFOBase.cpp:214).
#: 8 is the interface's default under GLP (Interface.cpp:668), 4 its default without GLP, the volume
#: rules' own TRI4
BASAL_RULES = {8: (TRI8_W, TRI8_BF), 4: (TRI4_W, _TRI4_BF)}


def basal_rule(grid: "FOGrid") -> tuple[np.ndarray, np.ndarray]:
    """``(weights, basis)`` of ``grid``'s basal rule (:data:`BASAL_RULES`).

    Args:
        grid: The FO grid.

    Returns:
        ``(weights, basis)``.
    """
    return BASAL_RULES[grid.basal_cub_deg]


# ---------------------------------------------------------------------------
# Cut-element quadrature: quadrature over the {phi > 0} sub-region of a triangle under a P1 phi.
# Pure geometry/quadrature (this module's charter); the flotation law that supplies phi stays in
# `parameterizations/extent.py`.
#
# The construction is determined, not chosen (`thresholds.py:glp_cut_element_quadrature`): Albany
# zeroes beta at quadrature points, so its assembled basal term is sum_q w_q f(x_q) 1[grounded(x_q)]
# and its refinement limit is `int_grounded f`: this rule, exactly. The grounded region of a
# triangle under P1 phi is a half-plane cut: empty, a sub-triangle, a quadrilateral (split into two
# triangles), or the whole triangle. All four are represented uniformly as two sub-triangles
# (possibly degenerate, weight exactly 0), so the shape is fixed under vmap/jit and the case switch
# is a gather, never a Python branch.
#
# Hard-limit / coverage agreement by construction: a wholly-grounded element selects the identity
# map (case 7 maps the reference rule onto itself, bitwise the uncut rule: the same states where
# Albany's 16 pointwise tests all read grounded), and a wholly-floating one carries weight exactly 0
# (where Albany's all read floating). Only straddled elements differ, and there the cut integral is
# the exact value Albany's pointwise form converges to under refinement.
#
# Derivatives: smooth in the nodal phi within a sign pattern (the crossing parameter
# t = phi_i/(phi_i - phi_j) and the area ratio are rational); the pattern switch (a nodal phi
# crossing zero) is the declared second-order kink `area_fraction_second_order_kink` already
# carries: d(value) is continuous across it because the vanishing sub-triangle carries vanishing
# weight. The crossing denominators are where-guarded (guard the denominator so every selected value
# is bitwise and the unselected branch cannot carry a NaN cotangent).
# ---------------------------------------------------------------------------

# Vertex pool for the case table: e0, e1, e2 are the parent's barycentric
# corners; x01, x02, x12 the edge crossings (rows 3-5, filled per element).
_CUT_CORNERS = np.eye(3)
# case index = g0 + 2*g1 + 4*g2 with g_i = phi_i > 0 -> two sub-triangles as
# index triples into the pool [e0, e1, e2, x01, x02, x12]. Degenerate rows
# repeat one vertex (area exactly 0).
_CUT_CASE_TRIS = np.array(
    [
        [[0, 0, 0], [0, 0, 0]],  # 0: floating — empty
        [[0, 3, 4], [0, 0, 0]],  # 1: g0 — sub-triangle at vertex 0
        [[1, 5, 3], [1, 1, 1]],  # 2: g1
        [[0, 1, 5], [0, 5, 4]],  # 3: g0,g1 — quad split on the x12 diagonal
        [[2, 4, 5], [2, 2, 2]],  # 4: g2
        [[0, 3, 5], [0, 5, 2]],  # 5: g0,g2
        [[1, 2, 4], [1, 4, 3]],  # 6: g1,g2
        [[0, 1, 2], [0, 0, 0]],  # 7: grounded, the identity map, bitwise
    ],
    dtype=np.int32,
)


def cut_triangle_quadrature(
    phi: "ArrayLike", tb_ref: "jax.Array", tw_ref: "jax.Array"
) -> "tuple[jax.Array, jax.Array]":
    """Map a reference triangle rule onto the ``{phi > 0}`` sub-region.

    Args:
        phi: ``(3,)`` nodal values, the region being ``phi > 0`` (P1 in between).
        tb_ref: ``(Q, 3)`` reference rule, barycentric points.
        tw_ref: ``(Q,)`` reference rule weights (summing to the reference area).

    Returns:
        ``(tb_cut, tw_cut)`` with shapes ``(2Q, 3)`` / ``(2Q,)``: barycentric
        points inside the sub-region and weights scaled by the sub-to-parent
        area ratio, so a downstream ``tw * |cross|`` measure needs no change.
    """
    phi = jnp.asarray(phi)
    g = phi > 0.0
    case = g[0].astype(jnp.int32) + 2 * g[1].astype(jnp.int32) + 4 * g[2].astype(jnp.int32)

    def _crossing(i: int, j: int) -> "jax.Array":
        den = phi[i] - phi[j]
        ok = den != 0.0
        t = jnp.where(ok, phi[i] / jnp.where(ok, den, 1.0), 0.5)
        return (1.0 - t) * _CUT_CORNERS[i] + t * _CUT_CORNERS[j]

    pool = jnp.stack(
        [
            jnp.asarray(_CUT_CORNERS[0]),
            jnp.asarray(_CUT_CORNERS[1]),
            jnp.asarray(_CUT_CORNERS[2]),
            _crossing(0, 1),
            _crossing(0, 2),
            _crossing(1, 2),
        ]
    )
    verts = pool[jnp.take(jnp.asarray(_CUT_CASE_TRIS), case, axis=0)]  # (2, 3, 3)
    # area ratio in the (lambda_1, lambda_2) plane, where the parent is the unit
    # triangle with cross product 1.
    e1 = verts[:, 1, 1:] - verts[:, 0, 1:]
    e2 = verts[:, 2, 1:] - verts[:, 0, 1:]
    ratio = jnp.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])  # (2,)
    tb_cut = jnp.einsum("qi,sij->sqj", jnp.asarray(tb_ref), verts)  # (2, Q, 3)
    tw_cut = jnp.asarray(tw_ref)[None, :] * ratio[:, None]  # (2, Q)
    return tb_cut.reshape(-1, 3), tw_cut.reshape(-1)


_LQP = np.array([[a, b] for a in _LINE4_P for b in _LINE4_P])
_LQW = np.array([wa * wb for wa in _LINE4_W for wb in _LINE4_W])
_QUAD_BF = (
    np.stack(
        [
            (1 - _LQP[:, 0]) * (1 - _LQP[:, 1]),
            (1 + _LQP[:, 0]) * (1 - _LQP[:, 1]),
            (1 + _LQP[:, 0]) * (1 + _LQP[:, 1]),
            (1 - _LQP[:, 0]) * (1 + _LQP[:, 1]),
        ],
        1,
    )
    / 4.0
)
_QUAD_DA = (
    np.stack([-(1 - _LQP[:, 1]), (1 - _LQP[:, 1]), (1 + _LQP[:, 1]), -(1 + _LQP[:, 1])], 1) / 4.0
)
_QUAD_DB = (
    np.stack([-(1 - _LQP[:, 0]), -(1 + _LQP[:, 0]), (1 + _LQP[:, 0]), (1 - _LQP[:, 0])], 1) / 4.0
)


@dataclass(frozen=True)
class FOGrid:
    """The static FEM grid + physics constants the residual assembles on.

    Albany's exported grid (:func:`fo_grid_from_bank`) or our own construction
    (:func:`fo_grid_at_state`). All arrays numpy, exo-local node indexing; ``node_gid0`` maps to
    Albany's gid space (0-based node gid = il·stride + cell).
    """

    coords: np.ndarray  # (n_nodes, 3) [km]
    conn: np.ndarray  # (n_elem, 6) wedge6, exo-local 0-based
    node_gid0: np.ndarray  # (n_nodes,) 0-based STK node gid
    basal_elems: np.ndarray  # elements whose side 4 is the basal side
    lateral_elems: np.ndarray  # (n_lat,) elements with a lateral quad side
    lateral_sides: np.ndarray  # (n_lat,) exo side id 1..3
    dirichlet_nodes: np.ndarray  # exo-local node ids (SDBC rows)
    dirichlet_comps: tuple  # which velocity components the SDBC constrains
    basal_power: float  # Power Law exponent p (beta = mu N u_norm^{p-1})
    u_norm_reg: float  # sliding-velocity norm regularization (added under the sqrt)
    # physics constants (the banked run's namelist/deck)
    rho_ice: float
    rho_ocean: float
    n_glen: float
    a_si: float  # Glen's Law A [Pa^-n s^-1] as the deck holds it
    homotopy: float  # γ; ff = 10^(-10 γ)
    use_glp: bool
    # formulation dispatch (deck keys, interface defaults when absent)
    flow_rate_type: str = "uniform"  # 'uniform' | 'temperature' (PB1982, P0)
    #: the PB1982 law's spelling (`core/config.FO_SPELLINGS["fo_flow_rate_branches"]`), resolved on
    #: rank 0 into the static's params (`FOBackend`); absent = the default `shared`
    flow_rate_branches: str = "shared"
    n_eff_type: str = "field"  # 'field' (marshaled) | 'constant' (deck) | 'hydrostatic'
    #: The uniform effective pressure the 'field'/'constant' branches install, in the kernel's kPa.
    #: Resolved from the deck by `n_eff_constant`: it is 1.0/1000 for a marshaled field and the
    #: deck's own `Effective Pressure` for `Constant`, and reading those as the same number costs a
    #: factor of 1000 in beta on a deck that declares the second.
    n_eff_const: float = 1.0 / 1000.0
    # GLP kernel selection. 'hard' is Albany's own per-QP boolean (the `none` selector, MALI's
    # value); 'smooth' replaces it with extent.albany_grounded_fraction at glp_width; 'ste' keeps
    # the forward bitwise hard and routes only the backward through the fraction (a straight-through
    # estimator). Selected by config, never inferred.
    glp_mode: str = "hard"  # 'hard' | 'area' | 'area_ste' | 'cut' | 'smooth' | 'ste'
    glp_width: float | None = None  # metres of ice; config_dynamic_thickness
    clausius: float = _rheology.ICE_MELTING_POINT_PRESSURE_DEPENDENCE  # β [K/Pa]
    melting_t: float = 273.15  # Atmospheric Pressure Melting Temperature
    cub_vert_deg: int = 3  # volume rule's vertical line degree (module docstring)
    # ---- keys a deck may declare to Albany --------------------------------------
    # Each is read where the deck declares its key, so a deck that declares none builds the default
    # grid. BC 0's `Zero Effective Pressure On Floating Ice At Nodes`: N at a basal quadrature point
    # from the side's grounded nodes alone (`LandIce_BasalFrictionCoefficient_Def.hpp:523-549`)
    zero_n_floating_nodes: bool = False
    #: BC 0's `Zero Beta On Floating Ice` where the deck's flag departs from the interface's
    #: default, `Use GLP` (`Interface.cpp:741`): beta zeroed at a basal quadrature point whose
    #: interpolated geometry floats (`LandIce_BasalFrictionCoefficient_Def.hpp:713-729`). None
    #: follows `use_glp`
    zero_beta_floating: bool | None = None
    #: the basal side's rule degree, the interface's `Use GLP ? 8 : 4` unless the Problem declares
    #: one (`Interface.cpp:745-746`), BC 0's held equal to it: 8 (TRI8) or 4
    basal_cub_deg: int = 8
    #: `Depth Integrated Model`: one wedge layer whose solution basis is the I4 profile
    #: on the C1 wedge's map (`DI_RULE`), its temperature per quadrature point
    depth_integrated: bool = False
    # ---- fixed capacity -----------------------------------------------------
    # `elem_weight` is 1.0 on the elements the culled build would have had and 0.0 on the padding;
    # `lateral_weight` the same for the quad sides. At 0/1 the assembled answer is bitwise the
    # culled one, which is what makes every gate after it interpretable. The constraint weight turns
    # the same weight fractional, which is where the marine-margin gradient comes from. `node_real`
    # is the culled build's node set, kept so a comparison across two different numberings is
    # meaningful at all. Defaults keep every construction path that pads nothing (the exo bank, the
    # toy fixtures) unchanged.
    elem_weight: "np.ndarray | jax.Array | None" = None
    lateral_weight: "np.ndarray | jax.Array | None" = None
    node_real: np.ndarray | None = None
    # ---- the column structure, declared ------------------------------------
    # `(level, column)` per node, in the grid's own numbering: `node_level` is the FEM level
    # (0 = bottom) and `node_column` a contiguous 0-based index over the grid's vertical columns.
    # The construction knows both; re-inferring them from `node_gid0` by divisor trial is unsound in
    # two separate ways. (1) Under fixed capacity the padded nodes carry gid -1, so there is no
    # factorization to find at all. (2) On a mesh whose `(gid_max + 1) / n_if` factorizes further it
    # returns a different, self-consistent, wrong structure that passes the bijection check.
    # Declared beats inferred: these two fields are the structure, and `solve.column_structure`
    # validates rather than searches.
    node_level: np.ndarray | None = None
    node_column: np.ndarray | None = None
    # ---- the constraint weight -----------------------------------------------
    # (n_nodes,) in [0, 1]. 1.0 on a node no real element touches, 0.0 on a node a real element
    # does. The row is `w*u + (1-w)*F(u)`: at w = 1 that is a homogeneous Dirichlet row, at w = 0 it
    # is the free row, so the answer is unchanged while `dirichlet_nodes`, one of the context key's
    # three components, stops moving with the active set. `None` on every unpadded path, so the
    # default emits no extra graph.
    node_constraint: np.ndarray | None = None


def n_eff_type(deck_value: str) -> str:
    """``Effective Pressure Type`` -> FO's branch. Three branches, not two.

    Albany's own list is "One, Field, Hydrostatic, Hydrostatic Computed At Nodes" plus ``Constant``
    (`LandIce_BasalFrictionCoefficient_Def.hpp:63`, `:208-237`). Mapping everything that is not
    hydrostatic onto ``"field"`` would make the option cosmetic, which the configuration rule
    forbids (an option is supported, constrained, ignored with a reason, or refused, never silently
    defaulted).

    Args:
        deck_value: The deck's ``Effective Pressure Type``.

    Returns:
        ``hydrostatic``, ``constant`` or ``field``.
    """
    v = (deck_value or "Field").upper()
    if v.startswith("HYDROSTATIC"):
        return "hydrostatic"
    if v.startswith("CONSTANT") or v.startswith("ONE"):
        return "constant"
    return "field"


def n_eff_constant(deck_value: str, effective_pressure: float) -> float:
    """The uniform effective pressure FO installs, in the kernel's kPa.

    Two branches, and they take different numbers for a reason that is visible only in Albany's
    source; reading them as one number is worth a factor of 1000 in beta, flat in speed:

    * ``constant`` / ``one``: Albany sets ``N_val`` from the deck's ``Effective Pressure``
      literally, in its own kPa (`:211`, units declared at `:64`). `Beta Type: Field` also lands
      here: Albany rewrites it into a power law with ``Effective Pressure: 1.0`` and ``N_val = 1``
      (`:126-142`).
    * ``field``: Albany reads the ``effective_pressure`` field, which MALI marshals as its own value
      divided by ``unit_length`` (`Interface_velocity_solver.cpp:1153`). ``1.0 / 1000.0`` is that
      value and it is not a guess: it is what makes entry identity hold on the mismip and stiffness
      banks (1.4e-14 .. 2.9e-11).

    The field branch keeps a hard-coded scalar rather than interpolating a real field, and that is a
    stated limitation rather than a silent default: no staged grid file carries
    ``effectivePressure``, and the configurations run here have hydrology off
    (`config_SGH = .false.`), so the marshaled field is uniform wherever it has been checked. A grid
    file that carries a varying one would need the field read; it would not be caught here.

    Args:
        deck_value: The deck's ``Effective Pressure Type``.
        effective_pressure: The deck's ``Effective Pressure``.

    Returns:
        The effective pressure [kPa].
    """
    if n_eff_type(deck_value) == "constant":
        return float(effective_pressure)
    return 1.0 / 1000.0


def fo_grid_from_bank(bank_dir: str) -> tuple[FOGrid, dict]:
    """Build the grid + nodal fields from an assembly-truth bundle.

    Geometry and connectivity from ``IceSheet.exo`` (surface/thickness read from the column geometry
    itself, verified equal to Albany's own fields on the shelf bank), mu/bed from the grid file,
    constants from the namelist. Returns ``(grid, fields)`` with fields as (n_nodes,) arrays in
    Albany's units (km fields in km).

    Args:
        bank_dir: The bank directory.

    Returns:
        ``(grid, fields)``, the fields per node.
    """
    import os

    import netCDF4

    params, thermal_lim = grid_params(bank_dir)

    with netCDF4.Dataset(os.path.join(bank_dir, "IceSheet.exo")) as exo:
        coords = np.stack(
            [
                np.asarray(exo["coordx"][:]),
                np.asarray(exo["coordy"][:]),
                np.asarray(exo["coordz"][:]),
            ],
            1,
        ).astype(np.float64)
        conn = np.asarray(exo["connect1"][:]).astype(np.int64) - 1
        node_gid0 = np.asarray(exo["node_num_map"][:]).astype(np.int64) - 1
        ss_names = [
            b"".join(x.data).decode(errors="ignore").strip("\x00") for x in exo["ss_names"][:]
        ]
        ns_names = [
            b"".join(x.data).decode(errors="ignore").strip("\x00") for x in exo["ns_names"][:]
        ]
        i_bas = ss_names.index("basalside") + 1
        i_lat = ss_names.index("ice_margin_side") + 1
        basal_elems = np.asarray(exo[f"elem_ss{i_bas}"][:]).astype(np.int64) - 1
        lateral_elems = np.asarray(exo[f"elem_ss{i_lat}"][:]).astype(np.int64) - 1
        lateral_sides = np.asarray(exo[f"side_ss{i_lat}"][:]).astype(np.int64)
        i_diri = ns_names.index("dirichlet") + 1
        dirichlet_nodes = (
            np.asarray(exo[f"node_ns{i_diri}"][:]).astype(np.int64) - 1
            if f"node_ns{i_diri}" in exo.variables
            else np.zeros(0, np.int64)
        )
    with netCDF4.Dataset(os.path.join(bank_dir, "landice_grid.nc")) as g:
        mu_cell = g["muFriction"][:].filled(0.0).squeeze().astype(np.float64)
        bed_cell = g["bedTopography"][:].filled(0.0).squeeze().astype(np.float64) / 1000.0
        temp_cell = (
            g["temperature"][:].filled(0.0).squeeze().astype(np.float64)
            if "temperature" in g.variables
            else None
        )  # (nCells, nLayers), file layer 0 = top
        thk_cell_m = g["thickness"][:].filled(0.0).squeeze().astype(np.float64)
        # 1.0 where the file omits it — Interface_velocity_solver.cpp:1129's
        # own default, so an absent field is inert (log 0) rather than a
        # silent zero.
        stiff_cell = (
            g["stiffnessFactor"][:].filled(1.0).squeeze().astype(np.float64)
            if "stiffnessFactor" in g.variables
            else np.ones_like(thk_cell_m)
        )
        # SDBC prescribed values: the file's uReconstructX/Y in the
        # interface's m/yr, vertical axis reversed to the FEM's bottom-first
        # levels (mpas_li_velocity_external.F:560-564; the interface reverses
        # it, Interface_velocity_solver.cpp:255-259).
        urx = ury = None
        if "uReconstructX" in g.variables:
            urx = g["uReconstructX"][:].filled(0.0).squeeze().astype(np.float64) * _SPY
            ury = g["uReconstructY"][:].filled(0.0).squeeze().astype(np.float64) * _SPY

    # Stride from the geometry itself: nodes of one (x, y) column carry gids il·stride + cell, so
    # consecutive gids within a column differ by exactly the stride (the (max+1)//n_if heuristic
    # misfires when the top cell id is absent from the FEM set).
    _, col_of = np.unique(np.round(coords[:, :2], 9), axis=0, return_inverse=True)
    strides = []
    for c in range(min(50, int(col_of.max()) + 1)):
        gs = np.sort(node_gid0[col_of == c])
        if gs.size > 1:
            strides.append(int(np.diff(gs).min()))
    stride = int(np.median(strides))
    node_cell = node_gid0 % stride
    # Column surface/thickness from the exo geometry itself (km).
    s_col = np.full(stride, -np.inf)
    zb_col = np.full(stride, np.inf)
    np.maximum.at(s_col, node_cell, coords[:, 2])
    np.minimum.at(zb_col, node_cell, coords[:, 2])
    fields = dict(
        surface=s_col[node_cell],
        thickness=(s_col - zb_col)[node_cell],
        mu=mu_cell[node_cell],
        stiffness_log=np.asarray(_stiffening_log(_check_stiffness_positive(stiff_cell)))[node_cell],
        bed=bed_cell[node_cell],
        # Resolved from the deck, never assumed: see `n_eff_constant`.
        n_eff=np.full(coords.shape[0], params["n_eff_const"]),
    )
    if dirichlet_nodes.size and urx is not None and ury is not None:
        n_if = int(node_gid0.max() // stride) + 1
        dcell = node_cell[dirichlet_nodes]
        dil = (node_gid0 // stride)[dirichlet_nodes]
        file_lvl = (n_if - 1) - dil  # bottom-first FEM level -> top-first file level
        fields["dirichlet_values"] = np.stack([urx[dcell, file_lvl], ury[dcell, file_lvl]], 1)

    if params["flow_rate_type"] == "temperature":
        assert temp_cell is not None, "temperature-based deck but no temperature in the grid file"
        el_cells = node_cell[conn[:, :3]]  # (ne, 3) bottom-face MPAS cells
        el_il = (node_gid0 // stride)[conn[:, 0]]  # bottom nodes share the layer
        fields["temperature_el"] = _prism_temperature(
            temp_cell, thk_cell_m, el_cells, el_il, thermal_lim
        )
    grid = FOGrid(
        coords=coords,
        conn=conn,
        node_gid0=node_gid0,
        basal_elems=basal_elems,
        lateral_elems=lateral_elems,
        lateral_sides=lateral_sides,
        dirichlet_nodes=dirichlet_nodes,
        # The column structure declared rather than left to be re-inferred: `col_of` is already the
        # exo geometry's own column labelling (the unique (x, y) inverse computed for the stride
        # above) and the level is the gid's own quotient. Both are exact here; a divisor trial is
        # not (FOGrid's field comment).
        node_level=(node_gid0 // stride).astype(np.int64),
        node_column=np.asarray(col_of, dtype=np.int64),
        **params,
    )
    return grid, fields


def grid_params(bank_dir: str) -> tuple[dict, float]:
    """The FOGrid constants from a bank's namelist and deck.

    The FOGrid constant kwargs from a bank's namelist + deck, shared by both readers, plus
    ``config_thermal_thickness`` [m] (the prism temperature averaging's iced test).

    Args:
        bank_dir: The bank directory.

    Returns:
        ``(kwargs, config_thermal_thickness)``, the latter in metres.

    Raises:
        NotImplementedError: If the deck declares an option the FO solver does not build: another
            Arrhenius relationship, a cubature or temperature setting Albany or the interface
            refuses, or a nonzero sea level.
    """
    import os

    from jaxmali.core.config import (
        deck_leaves,
        deck_text,
        deck_value,
        deck_value_str,
        fo_modes_from_template,
        fo_namelist_value,
        namelist_text,
    )

    nml = namelist_text(bank_dir)
    deck = deck_text(bank_dir)
    # the deck's structure, for the keys a line regex cannot place
    leaves = deck_leaves(os.path.join(bank_dir, "albany_input.yaml"))
    # The FO modes come from the FO-owned file (namelist.jaxmali beside the deck;
    # absent = `FO_MODES`' defaults), never from MALI's namelist.
    fo_modes = fo_modes_from_template(bank_dir)

    def get(name: str, default: str) -> str:
        return fo_namelist_value(nml, name, default)

    def deck_get(name: str, default: float) -> float:
        return deck_value(deck, name, default)

    def deck_get_str(name: str, default: str) -> str:
        return deck_value_str(deck, name, default)

    flow_rate_raw = deck_get_str("Flow Rate Type", "Temperature Based")  # Interface.cpp:817
    params = dict(
        rho_ice=float(get("config_ice_density", "910.0")),
        rho_ocean=float(get("config_ocean_density", "1028.0")),
        n_glen=float(get("config_flowLawExponent", "3.0")),
        a_si=deck_get("Glen's Law A", float(get("config_default_flowParamA", "3.1709792e-24"))),
        homotopy=deck_get("Glen's Law Homotopy Parameter", 0.3),  # Interface.cpp:808 steady default
        # The deck's Dirichlet BCs sublist decides which components the SDBC constrains (MISMIP: U1
        # only, free-slip walls; the interface default is both).
        dirichlet_comps=tuple(
            c for c in (0, 1) if (f"for DOF U{c}" in deck) or ("Dirichlet BCs" not in deck)
        ),
        basal_power=deck_get("Power Exponent", 1.0),
        u_norm_reg=deck_get("Regularization Value", 1.0e-6),  # Interface.cpp:818
        use_glp=get("config_use_glp", ".true.") != ".false.",
        # The variant is selected by config: config carries the choice, `SolverCapabilities.refused`
        # carries the inability. `none` selects 'hard', Albany's own kernel and MALI's value; a
        # variant is never inferred. The width is not a separate knob: it is
        # config_dynamic_thickness, the length MALI already declares as the scale below which ice is
        # not dynamic, so no tunable enters the model.
        glp_mode=_GLP_MODE_MAP[fo_modes["glp_smoothing"]],
        glp_width=float(get("config_dynamic_thickness", "10.0")),
        flow_rate_type="uniform" if flow_rate_raw.startswith("Uniform") else "temperature",
        n_eff_type=n_eff_type(deck_get_str("Effective Pressure Type", "Field")),
        # The effective pressure, in Albany's own units: kPa, declared by Albany itself
        # (`LandIce_BasalFrictionCoefficient_Def.hpp:64`: `validPL.set<double>("Effective Pressure",
        # 1.0, "Effective Pressure [kPa]")`) and read literally into `N_val` at `:211`. FO's kernel
        # is kPa-based too (`ALBANY_STRESS_UNIT_PA`), so the deck's number needs no conversion.
        n_eff_const=n_eff_constant(
            deck_get_str("Effective Pressure Type", "Field"), deck_get("Effective Pressure", 1.0)
        ),
        clausius=deck_get(
            "Clausius-Clapeyron Coefficient", _rheology.ICE_MELTING_POINT_PRESSURE_DEPENDENCE
        ),
        melting_t=deck_get("Atmospheric Pressure Melting Temperature", 273.15),
        # A deck-declared scalar Cubature Degree is kept by the interface and becomes the isotropic
        # wedge rule (vert line degree = the scalar); absent → the interface's [4, 3] anisotropic
        # default. 'Basal Cubature Degree' must not match. Read from the deck's structure: the
        # Problem's key, else the one the dome decks carry under `LandIce Viscosity`, so a BC
        # sublist's own `Cubature Degree` (a basal 4) is not taken for the volume's; identical to
        # the line regex this replaced on every staged deck
        cub_vert_deg=int(
            leaves.get(
                "Problem.Cubature Degree",
                leaves.get("Problem.LandIce Viscosity.Cubature Degree", 3),
            )
        ),
    )
    # the keys a deck may declare to Albany at the reference's pinned commit, read from the deck's
    # structure. PyYAML 1.1 reads `1.81e5` as a string, hence the float() on every value.
    visc, bc0 = "Problem.LandIce Viscosity.", "Problem.LandIce BCs.BC 0."
    # Albany reads `Glen's Law n` from the deck, the interface's default MALI's exponent
    # (Interface.cpp:735); no staged deck declares one that differs from its namelist
    params["n_glen"] = float(leaves.get(visc + "Glen's Law n", params["n_glen"]))
    # A declared `Arrhenius Relationship` is refused: the temperature-based flow rate is PB1982's,
    # Albany's defaults for every undeclared constant (ViscosityFO_Def.hpp:29-34), and no
    # configuration we run declares other constants, so nothing here would read them
    declared = sorted(k for k in leaves if k.startswith(visc + "Arrhenius Relationship"))
    if declared:
        raise NotImplementedError(
            f"the deck declares {declared}: an Arrhenius relationship other than PB1982's is not "
            "built (the temperature-based flow rate is rheology.paterson_budd_flow_rate_albany)"
        )
    friction = bc0 + "Basal Friction Coefficient."
    # The floating rule as Albany's interface resolves it (`Interface.cpp:663-669`). GLP's whole
    # role in Albany's FO is three defaults: `Zero Beta On Floating Ice` takes `Use GLP`,
    # `Zero Effective Pressure On Floating Ice At Nodes` takes `!Use GLP`, and the basal side's
    # degree `Use GLP ? 8 : 4`; a declared key overrides each. The floating zero is held only where
    # the deck's flag departs from that default (`zero_beta_floating`; absent, the kernel follows
    # `use_glp`), so a deck on the diagonal builds the default grid
    zero_beta = leaves.get(friction + "Zero Beta On Floating Ice")
    if zero_beta is not None and bool(zero_beta) != params["use_glp"]:
        params["zero_beta_floating"] = bool(zero_beta)
    params["zero_n_floating_nodes"] = bool(
        leaves.get(
            friction + "Zero Effective Pressure On Floating Ice At Nodes", not params["use_glp"]
        )
    )
    if params["zero_n_floating_nodes"] and params["n_eff_type"] == "hydrostatic":
        raise NotImplementedError(
            "Zero Effective Pressure On Floating Ice At Nodes with a hydrostatic effective "
            "pressure: Albany refuses it at quadrature points "
            "(LandIce_BasalFrictionCoefficient_Def.hpp:262-265)"
        )
    params["basal_cub_deg"] = int(
        leaves.get("Problem.Basal Cubature Degree", 8 if params["use_glp"] else 4)
    )
    declared_degree = leaves.get(bc0 + "Cubature Degree")
    if declared_degree is not None and int(declared_degree) != params["basal_cub_deg"]:
        raise NotImplementedError(
            f"BC 0's Cubature Degree {declared_degree} against the basal side's "
            f"{params['basal_cub_deg']}: Albany refuses it (LandIce_StokesFOBase.cpp:204-209)"
        )
    if params["basal_cub_deg"] not in BASAL_RULES:
        raise NotImplementedError(f"no basal rule banked for degree {params['basal_cub_deg']}")
    # Albany's depth-integrated model, the one-layer I4 wedge (`DI_RULE`)
    params["depth_integrated"] = bool(leaves.get("Problem.Depth Integrated Model", False))
    if params["depth_integrated"]:
        cub = leaves.get("Problem.Cubature Degrees (Horiz Vert)", [4, 7])
        if [int(c) for c in cub] != [4, 7]:
            raise NotImplementedError(
                f"Depth Integrated Model with Cubature Degrees (Horiz Vert) {cub}: only the "
                "interface's [4, 7] (Interface.cpp:756-759) is banked"
            )
        if bool(leaves.get("Problem.LandIce Viscosity.Use P0 Temperature", False)):
            raise NotImplementedError(
                "Depth Integrated Model with Use P0 Temperature: the column-average temperature "
                "(Interface.cpp:308-321) is not built; the interface's default for the model is "
                "the temperature per quadrature point"
            )
    if params["cub_vert_deg"] not in VOLUME_RULES:
        raise NotImplementedError(f"no volume rule banked for line degree {params['cub_vert_deg']}")
    if float(get("config_sea_level", "0.0")) != 0.0:
        # Raised from the declaration, not beside it. `SolverRefusal` subclasses
        # `NotImplementedError`, so every guard test still matches, and a driver gets the typed
        # declaration instead of a message string, so `check_refusals` can assert declared ==
        # behaved. The reader owns this, not the capability table. (a) It is a value constraint, and
        # `core.config.CONSTRAINED["config_sea_level"] = {0.0}` already owns it, one of the
        # reader's two accepting states, which is why `check_obligations_total` ranges over
        # `constrained`. (b) The divergence is not FO's: Albany's per-QP grounded test is
        # structurally blind to sea level (the raw bed crosses the seam; `extent.albany_grounded`
        # takes no `sea_level` argument, asserted by signature in
        # `test_rheology_laws.py::test_albany_grounded_vs_mali_flotation_criterion`) while MALI's
        # flotation criterion sees it. FO mirrors Albany, so FO is blind in exactly the way Albany
        # is, and a capability entry on FO alone would claim an FO-specific inability that does not
        # exist.
        raise NotImplementedError(
            "config_sea_level != 0: Albany's per-QP grounded test ignores sea level "
            "while MALI's flotation criterion sees it, so the kernel and the masks "
            "would disagree about the grounding line — a wrong answer, not a loud "
            "one (test_rheology_laws.py). Refused by "
            "reader.CONSTRAINED, which this mirrors for the FO bank readers"
        )
    return params, float(get("config_thermal_thickness", "0.0"))


def _prism_temperature(
    temp_cell: "np.ndarray | jax.Array",
    thk_cell_m: "np.ndarray | jax.Array",
    el_cells: np.ndarray,
    el_il: np.ndarray,
    thermal_lim: float,
) -> "jax.Array":
    """The interface's prism temperature.

    The interface's prism temperature (Interface_velocity_solver.cpp:1160-1181): per (triangle,
    layer), average the file temperature at the triangle's vertex cells where raw thickness exceeds
    the thermal limit (config_thermal_thickness, both in m), else T0 = 273.15; FEM layer il
    (bottom-first) reads file layer nLayers-1-il. Reproduces the banked temperature.ascii to its
    15-digit print floor, asserted as a gate coverage row, so a fixture where the solve-time
    temperature differs from the grid file's (enthalpy re-diagnosis) fails loudly instead of
    silently mis-banking.

    Args:
        temp_cell: The file temperature per cell and layer [K], top-first.
        thk_cell_m: The thickness per cell [m].
        el_cells: Each element's triangle's vertex cells.
        el_il: Each element's FEM layer, bottom-first.
        thermal_lim: ``config_thermal_thickness`` [m].

    Returns:
        The temperature per element [K].
    """
    n_layers = temp_cell.shape[1]
    # Traced (jnp): temperature and thickness are both differentiable inputs
    # of the owned solver's adjoint, and this is the only place either
    # reaches the viscosity. Same operand and reduction order as the numpy
    # form it replaces.
    temp = jnp.asarray(temp_cell)
    thk = jnp.asarray(thk_cell_m)
    iced = thk[el_cells] > thermal_lim
    n_pts = iced.sum(axis=1)
    t_sum = (temp[el_cells, (n_layers - 1 - np.asarray(el_il))[:, None]] * iced).sum(axis=1)
    return jnp.where(n_pts > 0, t_sum / jnp.maximum(n_pts, 1), 273.15)


def di_qp_layers(ltf: np.ndarray) -> np.ndarray:
    """The MALI layer holding each depth-integrated quadrature point.

    The MALI layer (bottom-first) holding each of the depth-integrated rule's quadrature points:
    Albany's own loop (Interface.cpp:290-296):
    ``il = 0; while (z > lnt[il+1] && il < nLayers) il++`` with ``z = (ξ + 1)/2`` and ``lnt`` MALI's
    normalized interfaces from the bed (`mesh.fem.normalized_interfaces`).

    Args:
        ltf: MALI's layer thickness fractions.

    Returns:
        The MALI layer of each quadrature point, bottom-first.
    """
    from jaxmali.mesh.fem import normalized_interfaces

    lnt = normalized_interfaces(ltf)
    n_layers = int(np.asarray(ltf).size)
    out = np.zeros(DI_QP_HEIGHT.size, dtype=np.int64)
    for q, z in enumerate(DI_QP_HEIGHT):
        il = 0
        while il < n_layers and z > lnt[il + 1]:
            il += 1
        out[q] = il
    return out


def di_qp_temperature(
    temp_cell: "np.ndarray | jax.Array",
    thk_cell_m: "np.ndarray | jax.Array",
    el_cells: np.ndarray,
    ltf: np.ndarray,
    thermal_lim: float,
) -> jax.Array:
    """The depth-integrated model's temperature at each quadrature point.

    ``(n_elements, n_qp)``: the depth-integrated model's temperature at each quadrature point
    (Interface.cpp:274-307). The interface's prism temperature (:func:`_prism_temperature`, MALI's
    own averaging) at every MALI layer of the one-layer element's column, read at each point from
    the layer that holds it (:func:`di_qp_layers`).

    Args:
        temp_cell: The file temperature per cell and layer [K], top-first.
        thk_cell_m: The thickness per cell [m].
        el_cells: Each element's triangle's vertex cells.
        ltf: MALI's layer thickness fractions.
        thermal_lim: ``config_thermal_thickness`` [m].

    Returns:
        The temperature per element and quadrature point [K].
    """
    n_layers = int(np.asarray(ltf).size)
    n_el = int(np.asarray(el_cells).shape[0])
    prism = _prism_temperature(
        temp_cell,
        thk_cell_m,
        np.tile(np.asarray(el_cells), (n_layers, 1)),
        np.repeat(np.arange(n_layers), n_el),
        thermal_lim,
    ).reshape(n_layers, n_el)
    return prism[jnp.asarray(di_qp_layers(ltf))].T


class _CapacityUnset:
    """The "capacity not specified" marker for `fo_grid_at_state`.

    It cannot be None: an explicit None is a real request (the culled build, which gates' culled
    arms pass by name), while an unspecified capacity means "the run's own fixed capacity from
    `fo_static`", the default. A shared None would silently turn every requested culled build into a
    padded one. A unique class rather than an array sentinel, so no caller-built array can ever
    compare `is`-equal to it and the annotation stays honest.
    """


_CAPACITY_UNSET: _CapacityUnset = _CapacityUnset()


class FOStatic(NamedTuple):
    """Everything the construction path reads once per template.

    Topology, parsed params, and the file's own state (the defaults a solve-time state overrides).
    The backend holds one of these and calls :func:`fo_grid_at_state` per solve.
    """

    params: dict
    thermal_lim: float
    sea_level: float
    dynamic_thickness: float
    topo: "DualTopology"
    adj: "MaskAdjacency"
    ltf: np.ndarray
    n_if: int
    diri_mask: np.ndarray
    h_file: np.ndarray
    bed_file: np.ndarray
    mu_file: np.ndarray
    stiff_file: np.ndarray  # stiffnessFactor per cell; 1.0 where the file omits it
    temp_file: np.ndarray | None
    urx: np.ndarray | None
    ury: np.ndarray | None
    # Vertex -> cell interpolation data for the heating export: MALI's thermal equation consumes
    # cell-centered dissipation while an Albany prism sits on an MPAS vertex column, so this map is
    # part of MALI's model (mpas_li_setup.F:536-543). Computed from the grid file here rather than
    # harvested from MALI's mesh pool, which is what keeps the owned solver a function of (mesh,
    # state) alone.
    # Both are None in the parameter sweep's trimmed static, which never exports heating.
    wach_vertices: np.ndarray | None  # (n_cells, maxEdges) 0-based vertex ids
    wach_weights: np.ndarray | None  # (n_cells, maxEdges) float64, 0 outside the ring
    n_vertices: int
    # The dynamic-extent smoothing variant's edge half, read from `config_dynamic_extent_smoothing`.
    # None = MALI's hard boolean, the fidelity path; a float is the ramp width in metres of ice.
    # Placed on FOStatic rather than FOGrid because the consumer is `edge_semantics`'s `keep`,
    # which is computed per state from the static topology and never enters the FEM grid: the reason
    # this half needs no shape change and no padding.
    dyn_extent_width: float | None = None
    #: The fixed capacity, established once per run. It lives here because this is the per-run
    #: static object (the same place `adj`, `topo` and `dyn_extent_width` live), and "once per run
    #: and held" is exactly what that means. Anywhere else (a per-state argument, a module cache)
    #: would either recompute it or hide its lifetime. `None` disables the fixed capacity, which is
    #: what a culled arm drives.
    capacity_vertices: np.ndarray | None = None
    capacity_lateral: np.ndarray | None = None
    #: The marine-extension variant's selector: the source selection as a compact softmin.
    #: `config_marine_extension_smoothing` carries a mode, never a number: the width is derived (the
    #: eligible neighbours' own elevation spread). False = the hard argmin, bitwise.
    marine_ext_softmin: bool = False
    #: The smooth lateral/calving-front sideset membership, read from `lateral_front_smoothing`. Its
    #: own switch rather than `capacity_lateral is not None`, so populating the lateral superset, a
    #: structurally bitwise-inert change, cannot switch on fractional hydrostatic pressure at the
    #: front. Requires a lateral superset and raises without one.
    lateral_smoothing: bool = False
    #: The edge dynamic-margin membership inside the uphill factor, read from
    #: `margin_membership_smoothing`. Default off, a measured refusal rather than an unbuilt
    #: capability: see the FO_MODES entry.
    margin_smoothing: bool = False
    #: The two front variants, read from `fed_tip_rule` / `free_component_rule`, both off (MALI's)
    #: by default and bitwise MALI's where they do not act. ``fed_tip``: the 1e36 sentinel cells
    #: take their thinnest dynamic neighbour as the demotion's reference (`extent.fed_tip_promoted`)
    #: at every mask this static's consumers evaluate: the capacity, the edge rules, the solve's
    #: grid. ``free_component_out``: a component of the solve's FE graph with no grounded dynamic
    #: and no Dirichlet node leaves the grid (`fo_grid_at_state`,
    #: `free_components.free_fe_components`), never the cell mask, so its mass stays until MALI's
    #: fill removes it and its edges carry the padded nodes' zero.
    fed_tip: bool = False
    free_component_out: bool = False
    #: Albany's depth-integrated model: the FEM grid is one wedge layer over MALI's `n_if`
    #: interfaces, its two node levels MALI's bed and surface (Interface.cpp:175-197); `ltf` /
    #: `n_if` / `diri_mask` stay MALI's, and the three methods below give the FEM's
    depth_integrated: bool = False
    #: `config_nonconvergence_error` (Registry.xml:106, default `.true.`). Under `.false.` MALI
    #: warns on a failed velocity solve and steps on (`mpas_li_velocity_external.F:631-637`) with
    #: what Albany returns, which is the solve's initial guess: the observer writes only a converged
    #: solution, so the solution field keeps the guess set at import (`Interface.cpp:449-456`).
    #: `FOBackend.solve` reads it.
    nonconvergence_error: bool = True
    #: `config_do_restart`, for the dissipation MALI starts with when a run's first solve steps on
    #: (`FOBackend._initial_dissipation`)
    do_restart: bool = False

    def fem_layering(self) -> np.ndarray:
        """The FEM grid's layer fractions: MALI's own, or one layer (Interface.cpp:141-142).

        Returns:
            The fractions.
        """
        return np.array([1.0]) if self.depth_integrated else self.ltf

    def fem_dirichlet_mask(self) -> np.ndarray:
        """The Dirichlet mask on the FEM's interfaces, in file (top-first) order.

        The Dirichlet mask on the FEM's interfaces, file (top-first) order: MALI's, or its surface
        and bed columns.

        Returns:
            The mask.
        """
        if self.depth_integrated:
            return np.asarray(self.diri_mask)[:, [0, self.n_if - 1]]
        return self.diri_mask

    def file_level(self, node_level: np.ndarray) -> np.ndarray:
        """MALI's file interface of each FEM level.

        MALI's file (top-first) interface of each FEM level (`node_level`, 0 = bed): the reversal
        (`mpas_li_velocity_external.F:560-564`), and under the depth-integrated model level 1 is
        MALI's surface.

        Args:
            node_level: Each FEM level, 0 at the bed.

        Returns:
            Each level's file interface.
        """
        if self.depth_integrated:
            return (self.n_if - 1) - np.asarray(node_level) * (self.n_if - 1)
        return (self.n_if - 1) - node_level


def apply_fo_modes(static: "FOStatic", modes: dict) -> "FOStatic":
    """The one resolver: a parsed ``namelist.jaxmali`` dict -> the solver-side selectors it sets.

    A function of (static, modes) rather than of a directory, because a caller that wants a
    different configuration, and a config file a gate loads, need the resolution without a template
    directory; one definition is what keeps the selector and the resolver from drifting.

    The solver-side modes all land here: ``glp_smoothing`` on ``params['glp_mode']`` (it rides the
    params dict into every FOGrid built from this static); ``dynamic_extent_smoothing``,
    ``marine_extension_smoothing``, ``lateral_front_smoothing``, ``margin_membership_smoothing``,
    ``fed_tip_rule`` and ``free_component_rule`` on their own fields. The width for 'inherit' is
    ``config_dynamic_thickness``: the selector carries a mode and never a number.

    ``modes`` may be partial: absent keys leave that selector untouched, so a caller may flip one
    mode without restating the others. It returns a new tuple, with a new ``params`` dict where
    ``glp_smoothing`` is set, and leaves ``static`` as it was.

    Args:
        static: The FO head's static: the structure the construction found.
        modes: The parsed ``namelist.jaxmali`` entries.

    Returns:
        The static with the selectors set.

    Raises:
        NotImplementedError: If a mode key is unknown, or a front variant is combined with
            ``dynamic_extent_smoothing = inherit``.
    """
    from jaxmali.core.config import FO_MODES as _FO_MODES

    unknown = set(modes) - set(_FO_MODES)
    if unknown:
        raise NotImplementedError(
            f"apply_fo_modes: unknown mode key(s) {sorted(unknown)} — the FO mode "
            f"file carries exactly {sorted(_FO_MODES)}"
        )
    # The process-side modes in the same file (`bmb_flotation_smoothing`,
    # `front_maintenance_smoothing`) are consumed by `Config`, not by the solver static:
    # `core.config.config_with_fo_modes` is their resolver. They are accepted and passed over here
    # so one parsed dict drives both halves.
    out: dict = {}
    if "glp_smoothing" in modes:
        out["params"] = {**static.params, "glp_mode": _GLP_MODE_MAP[modes["glp_smoothing"]]}
    if "dynamic_extent_smoothing" in modes:
        out["dyn_extent_width"] = (
            float(static.dynamic_thickness)
            if modes["dynamic_extent_smoothing"] == "inherit"
            else None
        )
    if "marine_extension_smoothing" in modes:
        out["marine_ext_softmin"] = modes["marine_extension_smoothing"] == "softmin"
    if "lateral_front_smoothing" in modes:
        out["lateral_smoothing"] = modes["lateral_front_smoothing"] == "derived"
    if "margin_membership_smoothing" in modes:
        out["margin_smoothing"] = modes["margin_membership_smoothing"] == "derived"
    if "fed_tip_rule" in modes:
        out["fed_tip"] = modes["fed_tip_rule"] == "ceiling"
    if "free_component_rule" in modes:
        out["free_component_out"] = modes["free_component_rule"] == "out_of_solve"
    res = static._replace(**out) if out else static
    if (res.fed_tip or res.free_component_out) and res.dyn_extent_width is not None:
        # The smooth dynamic extent's traced maps (`fo_cell_fraction_of_state`) carry MALI's
        # demotion only: under either front variant the forward's grid and the derivative's element
        # weight would be two models. Refused, never run half-applied.
        raise NotImplementedError(
            "fed_tip_rule / free_component_rule with dynamic_extent_smoothing = "
            "inherit: the smooth extent's element weight does not carry the front variants"
        )
    return res


def fo_static(bank_dir: str, capacity: str = "one_ring") -> FOStatic:
    """Read the template once: grid-file arrays + namelist/deck params.

    ``capacity`` (`fo_capacity`, the backend's argument resolved by
    `solver.factory.capacity_for_case`) is the fixed capacity's vertex set: ``one_ring`` (the
    default: the file state's dynamic vertices and their one-ring, `capacity_one_ring`), ``mesh``
    (every vertex with three valid cells, the superset no evolution of the extent can leave;
    `build_fem_grid` drops the invalid rows itself), ``state`` (no fixed capacity: the static
    carries ``capacity_vertices=None``, so every solve's grid is the culled build at its own state,
    MALI's construction, the dynamic set each step, and a moved structure rebuilds the context) or
    ``restore`` (a fixed capacity exact under the calving-front restore: the vertices with a cell in
    the restore's initial extent or on bed at or above sea level, refused where the namelist does
    not restore or the step is not forward Euler).

    Args:
        bank_dir: The bank directory.
        capacity: The fixed capacity: ``one_ring``, ``mesh``, ``state`` or ``restore``.

    Returns:
        The static.

    Raises:
        ValueError: If ``capacity`` is unknown, or ``restore`` is asked for without the
            calving-front restore under forward Euler.
    """
    import os

    import netCDF4

    from jaxmali.core.config import FO_SPELLINGS as _FO_SPELLINGS
    from jaxmali.core.config import fo_modes_from_template as _fmt
    from jaxmali.core.config import fo_namelist_value, namelist_text
    from jaxmali.mesh.fem import capacity_one_ring as _capacity_one_ring

    _cap_values = _FO_SPELLINGS["fo_capacity"]["values"]
    if capacity not in _cap_values:
        raise ValueError(f"capacity={capacity!r}: not one of {_cap_values}")
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE as _MASK_DYNAMIC_ICE
    from jaxmali.parameterizations.extent import load_mask_adjacency
    from jaxmali.parameterizations.extent import mali_masks as _mali_masks

    params, thermal_lim = grid_params(bank_dir)
    # the FO modes come from the FO-owned file
    _fo_modes = _fmt(bank_dir)
    grid_path = os.path.join(bank_dir, "landice_grid.nc")
    nml = namelist_text(bank_dir)

    def get(name: str, default: str) -> str:
        return fo_namelist_value(nml, name, default)

    with netCDF4.Dataset(grid_path) as g:
        h_m = g["thickness"][:].filled(0.0).squeeze().astype(np.float64)
        bed_m = g["bedTopography"][:].filled(0.0).squeeze().astype(np.float64)
        mu_cell = g["muFriction"][:].filled(0.0).squeeze().astype(np.float64)
        temp_cell = (
            g["temperature"][:].filled(0.0).squeeze().astype(np.float64)
            if "temperature" in g.variables
            else None
        )
        # Interface_velocity_solver.cpp:1129 assigns 1.0 to every FEM vertex
        # before overwriting from stiffnessFactor_F, so an absent field is
        # 1.0 (log 0, the term inert) — the interface's own default, not ours.
        stiff_cell = (
            g["stiffnessFactor"][:].filled(1.0).squeeze().astype(np.float64)
            if "stiffnessFactor" in g.variables
            else np.ones_like(h_m)
        )
        x_cell = g["xCell"][:].filled(0.0).astype(np.float64)
        y_cell = g["yCell"][:].filled(0.0).astype(np.float64)
        cov = g["cellsOnVertex"][:].filled(0).astype(np.int64) - 1
        coe = g["cellsOnEdge"][:].filled(0).astype(np.int64) - 1
        voe = g["verticesOnEdge"][:].filled(0).astype(np.int64) - 1
        ltf = g["layerThicknessFractions"][:].filled(0.0).astype(np.float64)
        n_if = g.dimensions["nVertLevels"].size + 1
        diri_mask = (
            g["dirichletVelocityMask"][:].filled(0).squeeze().astype(np.int64)
            if "dirichletVelocityMask" in g.variables
            else np.zeros((h_m.size, n_if), np.int64)
        )
        voc = g["verticesOnCell"][:].filled(0).astype(np.int64) - 1
        neoc = g["nEdgesOnCell"][:].filled(0).astype(np.int64)
        x_vertex = g["xVertex"][:].filled(0.0).astype(np.float64)
        y_vertex = g["yVertex"][:].filled(0.0).astype(np.float64)
        urx = ury = None
        if "uReconstructX" in g.variables:
            urx = g["uReconstructX"][:].filled(0.0).squeeze().astype(np.float64) * _SPY
            ury = g["uReconstructY"][:].filled(0.0).squeeze().astype(np.float64) * _SPY

    from jaxmali.mesh.fem import DualTopology
    from jaxmali.mesh.operators import wachspress_cell_weights

    wach_v, wach_w, _wv = wachspress_cell_weights(x_cell, y_cell, x_vertex, y_vertex, voc, neoc)

    # ---- the fixed capacity, once per run -----------------------------------
    # Why the one ring: the capacity must be a superset of the dynamic set at every state the run
    # visits, and `build_fem_grid` raises rather than silently dropping physics if it is not. The
    # one ring is the construction that cannot be too small for a finite step whatever the ramp does
    # at zero (`capacity_one_ring`'s own docstring), at a few percent more elements. The tighter
    # trajectory union needs the trajectory, which a run does not have at its start, so the
    # conservative set is the only one available once per run, and that is the requirement.
    _topo = DualTopology(
        x_cell=x_cell,
        y_cell=y_cell,
        cells_on_vertex=cov,
        cells_on_edge=coe,
        vertices_on_edge=voe,
    )
    _adj = load_mask_adjacency(grid_path)
    _cell_m, _vertex_m, _edge_m = _mali_masks(
        _adj,
        h_m,
        bed_m,
        sea_level=float(get("config_sea_level", "0.0")),
        dynamic_thickness=float(get("config_dynamic_thickness", "10.0")),
        rho_ice=params["rho_ice"],
        rho_ocean=params["rho_ocean"],
        # the capacity is built from the dynamic set the run's own masks will read
        fed_tip=_fo_modes["fed_tip_rule"] == "ceiling",
    )
    if capacity == "mesh":
        # every vertex: a superset of any dynamic set; the invalid rows (a vertex with fewer than
        # three cells) are dropped by `build_fem_grid` itself
        _cap = np.arange(int(np.asarray(_topo.cells_on_vertex).shape[0]), dtype=np.int64)
    elif capacity == "state":
        # no fixed capacity. `fo_grid_at_state` then reads the static's None, which is the explicit
        # culled request (`_CapacityUnset`'s docstring): every solve's grid is the dynamic set at
        # its own state, as MALI's is. `mesh` carries the whole mesh's columns and stencils in the
        # linear system.
        _cap = None
    elif capacity == "restore":
        # Exact under the calving-front restore. `restore_calving_front_process` zeroes (~initial
        # ice) & (bed < sea level) after every step (front.py:600-614), so a solve sees dynamic ice
        # only on cells in the restore's initial extent or on bed at or above sea level, and a
        # vertex with none of those cells can never be a FE vertex. The extent is the model's own
        # (`model.py`: the grid's initial-extent bit, else H > 0), read by the same reader.
        # `build_fem_grid`'s superset guard still raises on any state outside it.
        if get("config_restore_calving_front", ".false.").lower() not in (".true.", "true", "t"):
            raise ValueError(
                "fo_capacity = restore: the capacity is exact only under the calving-front "
                "restore, and this namelist does not set config_restore_calving_front = .true."
            )
        if get("config_time_integration", "forward_euler") != "forward_euler":
            raise ValueError(
                "fo_capacity = restore: established for forward Euler only (one solve a step, "
                "after the previous step's restore); a stage solve between restores is not"
            )
        from jaxmali.parameterizations.extent import initial_ice_extent_from_grid

        _ext = initial_ice_extent_from_grid(grid_path)
        _init_ice = (h_m > 0.0) if _ext is None else np.asarray(_ext, dtype=bool)
        _reach = np.append(_init_ice | (bed_m >= float(get("config_sea_level", "0.0"))), False)
        _covr = np.asarray(_topo.cells_on_vertex).astype(np.int64)
        _ncell = int(np.asarray(_topo.x_cell).size)
        _covr = np.where((_covr >= 0) & (_covr < _ncell), _covr, _ncell)
        _cap = np.flatnonzero(_reach[_covr].any(axis=1)).astype(np.int64)
    else:
        _cap = _capacity_one_ring(
            _topo.cells_on_vertex,
            _vertex_m,
            dynamic_bit=_MASK_DYNAMIC_ICE,
            n_cells=int(np.asarray(_topo.x_cell).size),
        )
    # `glp_smoothing` already reached `params` through `grid_params`; the other
    # two resolve here, through the one resolver (`apply_fo_modes`) rather than
    # inline, so a loaded config file and a template directory take the same path.
    return apply_fo_modes(
        FOStatic(
            params=params,
            thermal_lim=thermal_lim,
            sea_level=float(get("config_sea_level", "0.0")),
            dynamic_thickness=float(get("config_dynamic_thickness", "10.0")),
            topo=_topo,
            adj=_adj,
            ltf=ltf,
            n_if=n_if,
            diri_mask=diri_mask,
            h_file=h_m,
            bed_file=bed_m,
            mu_file=mu_cell,
            stiff_file=stiff_cell,
            temp_file=temp_cell,
            urx=urx,
            ury=ury,
            wach_vertices=wach_v,
            wach_weights=wach_w,
            n_vertices=int(x_vertex.size),
            capacity_vertices=_cap,
            depth_integrated=bool(params["depth_integrated"]),
            nonconvergence_error=get("config_nonconvergence_error", ".true.").strip(".").lower()
            not in ("false", "f"),
            do_restart=get("config_do_restart", ".false.").strip(".").lower() in ("true", "t"),
        ),
        {
            k: _fo_modes[k]
            for k in (
                "dynamic_extent_smoothing",
                "marine_extension_smoothing",
                "lateral_front_smoothing",
                "margin_membership_smoothing",
                "fed_tip_rule",
                "free_component_rule",
            )
        },
    )


def capacity_lateral_union(
    static: "FOStatic",
    states: list,
    *,
    capacity_vertices: np.ndarray | None | _CapacityUnset = _CAPACITY_UNSET,
) -> np.ndarray:
    """The trajectory-union lateral superset.

    Every (capacity triangle, side) pair that is a margin at any of ``states`` (each a thickness
    array).

    The only affordable fixed set (`mesh/fem.py`'s own note): the union is a small multiple of a
    per-state set; the alternative once-per-run set, every side of every capacity triangle, is
    several times the volume element count and would roughly double the forward assembly for a term
    that is u-independent.

    It is not a run default: a run does not have its own trajectory at its start, and adopting the
    union would change the reduction order and re-bank every adjoint number on these fixtures. It
    stays available to callers that have a trajectory (the acceptance probes, the jump-invariant
    census, and any gate driving `lateral_front_smoothing`, which requires a superset). One
    definition, which the smooth lateral weight's own gate depends on.

    Args:
        static: The FO head's static: the structure the construction found.
        states: The thickness arrays.
        capacity_vertices: The capacity's vertex set, or unset for the static's.

    Returns:
        The (triangle, side) pairs.
    """
    pairs: set[tuple[int, int]] = set()
    for hh in states:
        g, _f, fg = fo_grid_at_state(
            static, thickness=np.asarray(hh, dtype=np.float64), capacity_vertices=capacity_vertices
        )
        n_tri = int(np.asarray(fg.tri_cells).shape[0])
        n_layers = int(np.asarray(g.conn).shape[0]) // max(n_tri, 1)
        le = np.asarray(g.lateral_elems)
        ls = np.asarray(g.lateral_sides)
        if le.size == 0:
            continue
        n_pairs = le.size // n_layers
        pairs.update(zip(le[:n_pairs].tolist(), ls[:n_pairs].tolist()))
    return np.array(sorted(pairs), dtype=np.int64).reshape(-1, 2)


def fo_cell_fraction_of_state(
    static: "FOStatic", thickness: "ArrayLike", bed_topography: "np.ndarray | jax.Array"
) -> jax.Array:
    """The variant's cell fraction as a traced function of thickness.

    One definition, two consumers (the construction and the adjoint/tangent sweep).

    The sweep must contain this map. Weights that travel per call have current values, but the IFT
    sweep differentiates the traced state map, and a weight entering as a host-computed constant
    contributes no `dF/dw * dw/dh` term: the FEM ramp's entire derivative content would be severed
    (an edge no cotangent has been through). The width is part of the composition
    (`projection_width` is h-dependent: the change-of-variables Jacobian), so recomputing in-graph
    carries its chain too.

    Args:
        static: The FO head's static: the structure the construction found.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].

    Returns:
        The cell fraction per cell.
    """
    from jaxmali.parameterizations.extent import dynamic_fraction, projection_width

    h = jnp.asarray(thickness)
    return dynamic_fraction(
        h,
        dynamic_thickness=static.dynamic_thickness,
        width=projection_width(h, static.adj, threshold=static.dynamic_thickness, domain_floor=0.0),
        adj=static.adj,
        bed_topography=jnp.asarray(bed_topography),
        sea_level=static.sea_level,
        rho_ice=static.params["rho_ice"],
        rho_ocean=static.params["rho_ocean"],
    )


def _fo_elem_weight_of_thickness(
    static: "FOStatic",
    tri_vertex: np.ndarray,
    n_layers: int,
    thickness: "ArrayLike",
    bed_topography: "np.ndarray | jax.Array",
) -> jax.Array:
    """The FEM element weight as a traced function of thickness.

    The cell fraction above, or -> max onto the capacity triangles, layer-tiled; the same
    composition `build_fem_grid` applies at construction (its bitwise agreement at the construction
    state is gated). This is the map the adjoint/tangent sweep passes to
    `fo_residual(elem_weight=...)` so the ramp's derivative exists in dF/dtheta.

    Args:
        static: The FO head's static: the structure the construction found.
        tri_vertex: Each capacity triangle's vertices.
        n_layers: The FEM layer count.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].

    Returns:
        The weight per element.
    """
    from jaxmali.parameterizations.extent import dynamic_fraction_vertices

    frac = fo_cell_fraction_of_state(static, thickness, bed_topography)
    frac_v = dynamic_fraction_vertices(
        frac, np.asarray(static.topo.cells_on_vertex), int(np.asarray(static.topo.x_cell).size)
    )
    return jnp.tile(jnp.asarray(frac_v, dtype=jnp.float64)[jnp.asarray(tri_vertex)], n_layers)


def fo_lateral_weight_of_thickness(
    static: "FOStatic",
    fg: "FemGrid | FOSweepFem",
    n_layers: int,
    thickness: "ArrayLike",
    bed_topography: "np.ndarray | jax.Array",
) -> jax.Array:
    """The smooth lateral weight as a traced function of thickness.

    The same arrangement as :func:`_fo_elem_weight_of_thickness` and for the same reason: the
    theta-sweep differentiates the traced state map, and a weight entering as a host constant
    contributes no dF/dw * dw/dh. The composition is `extent.lateral_margin_fraction` over `fg`'s
    own pair set (layer-0 lateral entries), so the forward's construction weight and this sweep map
    are one definition applied at two states.

    Args:
        static: The FO head's static: the structure the construction found.
        fg: The FEM grid's structure.
        n_layers: The FEM layer count.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].

    Returns:
        The weight per lateral side.
    """
    from jaxmali.mesh.fem import lateral_pair_topology
    from jaxmali.parameterizations.extent import (
        dynamic_fraction_vertices,
        lateral_margin_fraction,
    )

    lat_elems = np.asarray(fg.lateral_elems)
    if lat_elems.size == 0:
        return jnp.zeros(0, dtype=jnp.float64)
    n_pairs = lat_elems.size // n_layers
    pairs = np.stack([lat_elems[:n_pairs], np.asarray(fg.lateral_sides)[:n_pairs]], axis=1)
    lat_topo = lateral_pair_topology(
        pairs,
        np.asarray(fg.tri_cells),
        np.asarray(fg.tri_vertex),
        static.topo,
        np.asarray(static.diri_mask)[:, 0] != 0,
    )
    frac = fo_cell_fraction_of_state(static, thickness, bed_topography)
    frac_v = dynamic_fraction_vertices(
        frac, np.asarray(static.topo.cells_on_vertex), int(np.asarray(static.topo.x_cell).size)
    )
    return jnp.tile(lateral_margin_fraction(frac, frac_v, *lat_topo), n_layers)


def fo_grid_at_state(
    static: FOStatic,
    *,
    thickness: np.ndarray | None = None,
    bed_topography: np.ndarray | None = None,
    mu_friction: np.ndarray | None = None,
    temperature: np.ndarray | None = None,
    stiffness_factor: np.ndarray | None = None,
    capacity_vertices: np.ndarray | None | _CapacityUnset = _CAPACITY_UNSET,
    capacity_lateral: np.ndarray | None | _CapacityUnset = _CAPACITY_UNSET,
    dyn_extent_width: float | None = None,
    timings: dict | None = None,
    mask_thickness: np.ndarray | None = None,
) -> tuple:
    """The FO grid, fields and FEM grid at a model state.

    Construct (FOGrid, fields, FemGrid) at a model state (MALI units; None keeps the file's value):
    masks, extension, culling and the wedge grid all re-derive from the state, which is what makes
    the owned solver a function of it. Albany's gid convention (``gid = level·stride + cell``,
    stride = max FEM cell + 1, the dgdp convention) is applied here, adapter-side; the construction
    itself is numbering-free.

    ``mask_thickness``: the thickness the masks are computed at, the geometry staying
    ``thickness``'s: an SSP-RK stage's solve, whose masks MALI holds at the step's start
    (``mpas_li_time_integration_fe_rk.F:557-560``). None: the state's own masks.

    Args:
        static: The FO head's static: the structure the construction found.
        thickness: The ice thickness per cell [m], or None for the file's.
        bed_topography: The bed elevation per cell [m], or None for the file's.
        mu_friction: The friction coefficient per cell, or None for the file's.
        temperature: The temperature per cell and layer [K], or None for the file's.
        stiffness_factor: The stiffness factor per cell, or None for the file's.
        capacity_vertices: The capacity's vertex set: None for the culled build, unset for the
            static's.
        capacity_lateral: The capacity's lateral pairs: None for the culled build, unset for the
            static's.
        dyn_extent_width: The smooth extent's selector, or None for the hard extent.
        timings: Per-phase seconds, accumulated in place, or None.
        mask_thickness: The thickness the masks are computed at, or None for ``thickness``.

    Returns:
        ``(grid, fields, fg)``.
    """
    from jaxmali.mesh.fem import build_fem_grid
    from jaxmali.parameterizations.extent import (
        MASK_DYNAMIC_ICE,
        fem_geometry_columns,
        fem_geometry_selection,
        floating_cells,
        mali_masks,
    )
    from jaxmali.parameterizations.free_components import free_fe_components

    # ---- per-phase ticks ----------------------------------------------------
    # An optional dict the caller supplies, accumulated in place, costing a `perf_counter` per phase
    # when it is present; `None` is the default.
    _t0 = time.perf_counter() if timings is not None else 0.0

    def _tick(name: str) -> None:
        nonlocal _t0
        if timings is None:
            return
        now = time.perf_counter()
        timings[name] = timings.get(name, 0.0) + (now - _t0)
        _t0 = now

    # ---- the sync is split out and ticked ------------------------------------
    # JAX dispatch is asynchronous, so a phase's tick stops when the graph is enqueued and whichever
    # later line first calls `np.asarray` on an output pays for all of it. Without the split the
    # attribution is not merely imprecise, it is crossed: the JAX-producing phases
    # (`fem_geometry_columns`, `build_fem_grid`'s extrusion) hand back unrealized arrays and the
    # numpy phase that reads them next wears the cost. With it, each `*_sync` line says how much of
    # that phase's wall was waiting rather than dispatching, and the sum of the sync lines is how
    # much of `grid_at_state` is not grid work at all.
    #
    # It cannot change a value (`block_until_ready` returns its argument), and the overlap it
    # forfeits is small: the numpy half of `build_fem_grid` could in principle run while the
    # geometry columns compute, worth at most the columns' own time. Unconditional, because a tick
    # that is honest only when someone asks for it is the same trap one level up.
    def _sync(name: str, *arrays: object) -> None:
        for a in arrays:
            if isinstance(a, jax.Array):
                a.block_until_ready()
        _tick(name)

    params = static.params
    h_m = static.h_file if thickness is None else np.asarray(thickness, dtype=np.float64)
    bed_m = (
        static.bed_file if bed_topography is None else np.asarray(bed_topography, dtype=np.float64)
    )
    mu_cell = static.mu_file if mu_friction is None else np.asarray(mu_friction, dtype=np.float64)
    stiff_cell = _check_stiffness_positive(
        static.stiff_file if stiffness_factor is None else stiffness_factor
    )
    temp_cell = (
        static.temp_file if temperature is None else np.asarray(temperature, dtype=np.float64)
    )

    _tick("read_fields")
    rho = dict(rho_ice=params["rho_ice"], rho_ocean=params["rho_ocean"])
    h_mask = h_m if mask_thickness is None else np.asarray(mask_thickness, dtype=np.float64)
    cell_m, vertex_m, _ = mali_masks(
        static.adj,
        h_mask,
        bed_m,
        sea_level=static.sea_level,
        dynamic_thickness=static.dynamic_thickness,
        fed_tip=static.fed_tip,
        **rho,
    )
    if static.free_component_out:
        # The free-component rule: a component of this grid's FE graph with no grounded dynamic node
        # and no Dirichlet node, or a piece hanging on one node with no support of its own, leaves
        # the solve: its cells' dynamic bit is cleared for the construction only, so the grid holds
        # no rigid null space; the caller's `cellMask` (the edge rules, the fill) is computed
        # without it. One pass: two dynamic cells sharing an edge share its vertices, so no
        # supported component touches a free one, and a hanging piece's elements are active through
        # its own dynamic cells alone (its cut node is non-dynamic), so taking them out moves no
        # element of the rest.
        free = free_fe_components(
            cell_m,
            vertex_m,
            np.asarray(static.topo.cells_on_vertex),
            dirichlet_mask=static.diri_mask,
        )
        if free.any():
            cell_m, vertex_m, _ = mali_masks(
                static.adj,
                h_mask,
                bed_m,
                sea_level=static.sea_level,
                dynamic_thickness=static.dynamic_thickness,
                fed_tip=static.fed_tip,
                solve_exclude=free,
                **rho,
            )
    _tick("mali_masks")
    # a stage's lower surface takes the held mask's floating bit (`li_update_geometry`,
    # `mpas_li_advection.F:822-838`) in the columns and in the node fields `fo_state_fields` builds
    # below: one selection carries it to both, so the coordinates and the fields the friction and
    # the front read are one geometry. None off a stage, where each builds its own selection
    held_sel = (
        None
        if mask_thickness is None
        else fem_geometry_selection(
            static.adj,
            h_m,
            bed_m,
            cell_m,
            sea_level=static.sea_level,
            floating=floating_cells(h_mask, bed_m, sea_level=static.sea_level, **rho),
            **rho,
        )
    )
    thick_km, elev_km = fem_geometry_columns(
        static.adj,
        h_m,
        bed_m,
        cell_m,
        sea_level=static.sea_level,
        selection=held_sel,
        extension_softmin=static.marine_ext_softmin,
        **rho,
    )
    # ---- the FEM ramp requires the fixed capacity ----------------------------
    # The element weight modulates elements that exist. It does not touch the cull: `tri_vertex`
    # still comes from the boolean vertex mask, so on the culled path elements still appear and
    # disappear discretely as cells cross the threshold, and the ramp cannot see the event that
    # carries the misprediction. Measured on humboldt over a sweep of the derived width: the hard
    # limit is bitwise, and at any width where the weight is fractional the forward moves by a
    # sizeable fraction of the velocity scale while the gradient's admissible share barely moves. So
    # on the culled path the FEM half is pure cost, and the reason is structural rather than a width
    # to tune.
    #
    # Under a fixed capacity no element appears or disappears, the weight going smoothly to zero is
    # the cull, and the event becomes differentiable. So the ramp is gated on the capacity being
    # present, and that is a derived condition, not a second knob. The default: an unspecified
    # capacity comes from the per-run static object (the one ring `fo_static` establishes once per
    # run), which makes the fixed capacity the path that runs. An explicit `capacity_vertices=None`
    # still means the culled build: the two are different requests and a shared `None` would
    # conflate them (gates' culled arms pass None by name).
    _tick("fem_geometry_columns")
    _sync("fem_geometry_columns_sync", thick_km, elev_km)
    if isinstance(capacity_vertices, _CapacityUnset):
        capacity_vertices = static.capacity_vertices
    if isinstance(capacity_lateral, _CapacityUnset):
        capacity_lateral = static.capacity_lateral
    cell_frac = None
    if dyn_extent_width is not None and capacity_vertices is not None:
        # One definition of the fraction-of-state map, shared with the
        # adjoint/tangent sweep (`fo_cell_fraction_of_state`) so the forward and
        # the derivative cannot drift.
        cell_frac = fo_cell_fraction_of_state(static, h_m, bed_m)
    fg = build_fem_grid(
        static.topo,
        vertex_m,
        cell_m,
        static.fem_dirichlet_mask(),
        thick_km,
        elev_km,
        static.fem_layering(),
        dynamic_bit=MASK_DYNAMIC_ICE,
        capacity_vertices=capacity_vertices,
        capacity_lateral=capacity_lateral,
        lateral_smoothing=static.lateral_smoothing,
        # ---- the FEM ramp, wired -------------------------------------------
        # `dyn_extent_width` is the selector, not the width: the width itself is derived
        # (`extent.projection_width`, the change of variables clipped by the domain boundary),
        # because a config thickness scale under-reaches the cells a perturbation flips. `None`
        # keeps every caller on the boolean path, which is what makes the default bitwise.
        cell_fraction=cell_frac,
        dynamic_fraction_vertices=_extent.dynamic_fraction_vertices,
        lateral_margin_fraction=_extent.lateral_margin_fraction,
    )
    _tick("build_fem_grid")
    _sync("build_fem_grid_sync", fg.coords, fg.elem_weight, fg.lateral_weight)
    # The gid stride is Albany's and it is defined by the culled mesh (`stride = max FEM cell + 1`).
    # Under fixed capacity the padded columns raise `columns.max()`, which would shift every gid and
    # silently invalidate the rhs_map lookup, the dgdp decode and every banked comparison: the
    # padding would change the meaning of the numbering rather than just its size. So the stride
    # comes from the real columns, and padded nodes get gid -1: an out-of-space marker, so a
    # consumer that reaches for one fails loudly instead of colliding with a real node at a higher
    # level.
    if fg.node_real is None:
        stride = int(fg.columns.max()) + 1
        node_gid0 = fg.node_level * stride + fg.node_cell
    else:
        n_cols = int(fg.columns.size)
        col_real = np.asarray(fg.node_real)[:n_cols]
        stride = int(fg.columns[col_real].max()) + 1
        node_gid0 = np.where(np.asarray(fg.node_real), fg.node_level * stride + fg.node_cell, -1)
    _tick("node_gid")
    fields, _ = fo_state_fields(
        static,
        fg,
        cell_m,
        thickness=h_m,
        bed_topography=bed_m,
        mu_friction=mu_cell,
        temperature=temp_cell,
        stiffness_factor=stiff_cell,
        selection=held_sel,
    )
    _tick("fo_state_fields")
    _sync("fo_state_fields_sync", *fields.values())
    fields = {k: np.asarray(v) for k, v in fields.items()}
    _tick("fo_state_fields_host")
    grid = FOGrid(
        coords=np.asarray(fg.coords),
        conn=fg.conn,
        node_gid0=node_gid0,
        basal_elems=fg.basal_elems,
        lateral_elems=fg.lateral_elems,
        lateral_sides=fg.lateral_sides,
        dirichlet_nodes=fg.dirichlet_nodes,
        elem_weight=fg.elem_weight,
        lateral_weight=fg.lateral_weight,
        node_real=fg.node_real,
        # The construction's own (level, column), carried across the seam instead of being
        # re-derived from `node_gid0`, which under fixed capacity carries -1 on every padded node
        # and has no structure to recover. `columns` is sorted unique, so the searchsorted is the
        # column index, contiguous and 0-based, padded columns included: every node owns a PETSc row
        # whether or not it carries dynamic ice.
        node_level=np.asarray(fg.node_level, dtype=np.int64),
        node_column=np.searchsorted(fg.columns, fg.node_cell).astype(np.int64),
        node_constraint=fg.node_constraint,
        **params,
    )
    _tick("fogrid_assemble")
    return grid, fields, fg


def _stiffening_log(stiffness: "np.ndarray | jax.Array") -> "jax.Array":
    """``log s`` as the live interface forms it.

    ``log s`` as the live interface forms it (``interfaceWithMPAS/Interface.cpp:217``): a bare
    ``std::log``, taken on the per-column value before the extrusion writes it to nodes.

    Here rather than in ``parameterizations/`` because it is Albany's marshaling convention, not a
    physical law. One definition because it has two callers (the state path and the bank path) that
    must not drift apart on the floor question.

    Not floored: ``Interface_velocity_solver.cpp:1743`` clamps with ``max(s, 1e-8)``, but that is
    the ASCII exporter, a different code path, and reproducing its floor here would make our
    residual disagree with the solve Albany actually runs.

    Positivity is validated by :func:`_check_stiffness_positive` at the concrete input boundary, not
    here: this runs inside ``jax.vjp`` with a tracer, where the value cannot be inspected at all.

    Args:
        stiffness: The stiffness factor per cell.

    Returns:
        ``log s``.
    """
    return jnp.log(jnp.asarray(stiffness))


def _check_stiffness_positive(stiffness: "ArrayLike") -> np.ndarray:
    """Validate ``s > 0`` where the field enters, concretely.

    Non-positive s raises rather than producing a silent NaN. Upstream it would give ``-inf`` from
    the bare log; the reason to be stricter than Albany here is the gradient, not the value:
    ``d/ds log s = 1/s`` is unbounded as ``s -> 0``, stiffness is a control we invert for, and a NaN
    visible only under ``jax.grad`` is the failure this guards. Log space is the recommended control
    transform (``rheology.stiffened_viscosity`` records why, citing Albany's own registration of
    ``stiffening_factor_log``); this guard is what makes the linear-``s`` seam safe, and it is
    declared in ``FO_CAPABILITIES``' constraints.

    Args:
        stiffness: The stiffness factor per cell.

    Returns:
        The stiffness factor, as an array.

    Raises:
        ValueError: If any value is not positive.
    """
    s = np.asarray(stiffness, dtype=np.float64)
    bad = int((s <= 0.0).sum())
    if bad:
        raise ValueError(
            f"stiffnessFactor <= 0 on {bad} cell(s) (min {s.min():.3e}): the residual "
            "consumes log(s), so this is undefined. Albany's live path takes a bare "
            "log too (Interface.cpp:217) and would produce -inf; invert in LOG SPACE "
            "if an optimizer needs to approach zero (rheology.stiffened_viscosity)."
        )
    return s


def fo_file_velocity(
    static: FOStatic,
    fg: "FemGrid | FOSweepFem",
    *,
    urx: np.ndarray | None = None,
    ury: np.ndarray | None = None,
) -> np.ndarray:
    """The template file's own velocity.

    The template file's own velocity (``uReconstructX/Y``) on every FEM node, in the interface's
    m/yr: MALI's initial guess, and the source of the SDBC prescribed values.

    One construction, two consumers, and the second one is why it is a function.
    :func:`fo_state_fields` builds this at the Dirichlet subset only, so without it a template run
    would have no warm start. Albany never starts cold: ``interfaceWithMPAS/Interface.cpp:236-238``
    writes ``sol[0] = velocityOnVertices[j]`` into the solution field before the solve, and
    ``:244``'s own comment says what that array is: "velocityOnVertices stores initial guess and
    dirichlet velocities". MALI fills it from ``uReconstructX/Y``, which is the previous solve's
    answer on a transient and the file's field on the first step. So the reference solver's cold
    start is warm, and reproducing its iteration counts needs the same guess.

    The vertical axis is reversed (``mpas_li_velocity_external.F:560-564``;
    ``Interface_velocity_solver.cpp:255-259``): file level 0 is the top, ``node_level`` 0 is the
    bottom.

    Padded nodes carry exactly zero, for the reason the Dirichlet values do: a padded node is
    non-dynamic ice at a real cell, so the file's velocity at that cell is real data that must not
    drive it, and through the shared elements it would leak into the real nodes.

    ``urx`` / ``ury`` override the static's own arrays, in the same units the static holds them in:
    the interface's m/yr, i.e. the file's m/s already multiplied by ``_SPY`` at read time. The
    override exists so a caller can put FO at a velocity MALI produced somewhere other than the
    template: a reference run's ``output_state_*.nc`` record, which is MALI's own converged answer
    at its own post-init state, and therefore the sharpest available test of whether FO's residual
    is MALI's residual.

    Returns ``(n_nodes, 2)``. Raises when neither an override nor a template field is available,
    because a silent zero here is exactly the cold start this exists to make selectable.

    Args:
        static: The FO head's static: the structure the construction found.
        fg: The FEM grid's structure.
        urx: The file's ``uReconstructX``, or None for the static's.
        ury: The file's ``uReconstructY``, or None for the static's.

    Returns:
        The velocity per FEM node and component [m/yr].

    Raises:
        ValueError: If the template carries no ``uReconstructX/Y``.
    """
    urx = static.urx if urx is None else urx
    ury = static.ury if ury is None else ury
    if urx is None or ury is None:
        raise ValueError(
            "the template carries no uReconstructX/Y, so it has no MALI initial "
            "guess — run the cold start explicitly rather than inheriting zeros"
        )
    file_lvl = static.file_level(fg.node_level)
    u = np.stack([urx[fg.node_cell, file_lvl], ury[fg.node_cell, file_lvl]], 1)
    if fg.node_real is not None:
        u = np.where(np.asarray(fg.node_real)[:, None], u, 0.0)
    return u


def fo_state_fields(
    static: "FOStatic",
    fg: "FemGrid | FOSweepFem",
    cell_mask: "ArrayLike",
    *,
    thickness: "ArrayLike",
    bed_topography: "ArrayLike",
    mu_friction: "ArrayLike",
    temperature: "ArrayLike | None",
    stiffness_factor: "np.ndarray | jax.Array | None" = None,
    selection: "FemGeometrySelection | None" = None,
) -> tuple[dict, "jax.Array"]:
    """The state-dependent half of the FO construction, at a fixed structure.

    ``(thickness, bed, mu, temperature) -> (fields, coords)``, pure traced JAX.

    Split out of :func:`fo_grid_at_state` because the adjoint needs exactly this map and nothing
    else. ``fo_grid_at_state`` discovers the structure (masks, extension, culling, connectivity) and
    then calls this; the adjoint holds the structure the forward found and differentiates only this.
    That is the same convention MALI's own adjoint uses (the mask staircase carries no derivative),
    and keeping one definition is what stops the two from drifting apart.

    ``dirichlet_values`` are prescribed inputs read from the template, so they are constants here
    and carry no gradient by construction.

    Args:
        static: The FO head's static: the structure the construction found.
        fg: The FEM grid's structure.
        cell_mask: MALI's cell mask words.
        thickness: The ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        mu_friction: The friction coefficient per cell.
        temperature: The temperature per cell and layer [K], or None for the file's.
        stiffness_factor: The stiffness factor per cell, or None for the file's.
        selection: The rank's elements and sides, or None for the whole grid.

    Returns:
        ``(fields, coords)``.
    """
    from jaxmali.mesh.fem import extrude_node_coords, normalized_interfaces
    from jaxmali.parameterizations.extent import fem_geometry_columns

    params = static.params
    rho = dict(rho_ice=params["rho_ice"], rho_ocean=params["rho_ocean"])
    h = jnp.asarray(thickness)
    bed = jnp.asarray(bed_topography)
    thick_km, elev_km = fem_geometry_columns(
        static.adj,
        h,
        bed,
        cell_mask,
        sea_level=static.sea_level,
        selection=selection,
        extension_softmin=static.marine_ext_softmin,
        **rho,
    )
    coords = extrude_node_coords(
        static.topo,
        fg.node_cell,
        fg.node_level,
        normalized_interfaces(static.fem_layering()),
        thick_km,
        elev_km,
    )
    fields = dict(
        surface=jnp.asarray(elev_km)[fg.node_cell],
        thickness=jnp.asarray(thick_km)[fg.node_cell],
        mu=jnp.asarray(mu_friction)[fg.node_cell],
        # The nodal stiffening log, constant down each column exactly as
        # interfaceWithMPAS/Interface.cpp:215-217 writes it (one 2-D value
        # per FEM vertex, log taken before the extrusion loop's node write).
        stiffness_log=(
            jnp.zeros(fg.node_cell.size)
            if stiffness_factor is None
            else _stiffening_log(stiffness_factor)[fg.node_cell]
        ),
        bed=bed[fg.node_cell] / 1000.0,
        n_eff=jnp.full(fg.node_cell.size, params["n_eff_const"]),
    )
    if fg.dirichlet_nodes.size and static.urx is not None:
        fields["dirichlet_values"] = fo_file_velocity(static, fg)[fg.dirichlet_nodes]
    if params["flow_rate_type"] == "temperature":
        assert temperature is not None, "temperature-based deck but no temperature available"
        el_cells = fg.node_cell[fg.conn[:, :3]]
        el_il = fg.node_level[fg.conn[:, 0]]
        if static.depth_integrated:
            # one element per column, its temperature per quadrature point
            fields["temperature_el"] = di_qp_temperature(
                jnp.asarray(temperature), h, el_cells, static.ltf, static.thermal_lim
            )
        else:
            fields["temperature_el"] = _prism_temperature(
                jnp.asarray(temperature), h, el_cells, el_il, static.thermal_lim
            )
    return fields, coords


class FOSweepFem(NamedTuple):
    """The nine FEM-grid fields :func:`fo_residual_of_theta` reads, and nothing else.

    The contract that lets a rank build the theta-residual closure on the elements it owns without
    holding a full-domain :class:`~jaxmali.mesh.fem.FemGrid`.

    A served worker releases the full grid at construction and holds only its local cover, so a
    closure that took `FemGrid` could not be built there at all. Enumerating what the closure
    actually reads makes the payload a handful of small arrays instead of a mesh: `node_cell`
    reconstructs from the local grid's own `node_column` against the broadcast `columns`,
    `node_level` and `dirichlet_nodes` the local grid already carries at full node length
    (`subset_elements` leaves the node space untouched), and `conn` is the owned slice of the
    cover's own connectivity: the same elements in the same ascending order the full-grid subset
    would give.

    `FemGrid` satisfies this contract by construction (it declares all nine), so rank 0 may pass
    either; the two sides build the same object from the same rule (`FOSolveContext._sweep_fem`) so
    the served and replicated shapes cannot construct different closures.

    `conn` is the only element-indexed field and it is the rank's own; every other field is node- or
    triangle-indexed and stays full-frame.
    """

    node_cell: np.ndarray  # (n_nodes,) MPAS cell of each node's column
    node_level: np.ndarray  # (n_nodes,) FEM level
    node_real: "np.ndarray | None"  # (n_nodes,) bool — the culled build's node set
    conn: np.ndarray  # (n_owned, 6): this rank's elements
    dirichlet_nodes: np.ndarray  # (n_sdbc,) node ids, full frame
    tri_cells: np.ndarray  # (n_triangles, 3)
    tri_vertex: np.ndarray  # (n_triangles,)
    lateral_elems: np.ndarray  # the FULL lateral set (the pair topology's frame)
    lateral_sides: np.ndarray


def fo_residual_of_theta(
    static: "FOStatic",
    grid: FOGrid,
    fg: "FemGrid | FOSweepFem",
    live: tuple,
    names: tuple,
    *,
    lateral_traced: bool = False,
    elem_select: "np.ndarray | None" = None,
    lateral_select: "np.ndarray | None" = None,
    n_elems_full: "int | None" = None,
    remat: bool = False,
    owned_mask: "np.ndarray | None" = None,
    lateral_owned_mask: "np.ndarray | None" = None,
    fold_nodes: "int | None" = None,
) -> "Callable[..., jax.Array]":
    """The one residual-of-theta closure every derivative path differentiates.

    ``owned_mask`` makes the closure the residual of the elements a rank owns while it walks the
    rank's cover, the same shape the adjoint's cotangent kernel has, so the derivative kernels one
    factory builds share one convention. The mask is per element of ``grid`` (1.0 owned, 0.0 ghost)
    and enters as a multiplier on the element weight (the residual's own per-element output
    scaling), and the lateral owned mask riding the padded tuple multiplies the lateral weight, so a
    ghost's contribution is exactly zero and the ranks' partial residuals add to the whole exactly
    as owned-subgrid closures would. ``None`` emits the graph every banked digest was made with.

    ``remat`` checkpoints the element scan for reverse mode: `FOSolveContext._sweep_kernels` sets
    it, because the sweep's vjp is memory-bound on stored per-element intermediates
    (`map_elements`' note). Default False: a caller that wants the graph the forward emits still
    gets it.

    Every consumer of the capacity weight must apply it (the residual, the Jacobian blocks, the
    dissipation export, the friction flux, the adjoint sweep, the tangent and the HVP); `elem_w`
    fixes the accessor level, and this fixes the level above it: the closure is built once, so a
    weight is applied by construction rather than remembered per path.

    It lives here rather than on `FOBackend` because of the partition: a served worker runs this
    sweep on the elements it owns and has no head (no `static`, no `fg`, no backend), so a closure
    that was a method could not be built where the work happens. Its inputs are
    `(static, grid, fg, live, names)` and it reads no other attribute. `FOBackend.residual_closure`
    delegates here, which keeps one definition rather than a second copy on the worker side, the
    same rule `elem_w` and `subset_elements` are held to.

    What it computes: theta -> fields/coords via `fo_state_fields`, plus, on the variant path, the
    element weight recomputed in-graph via `_fo_elem_weight_of_thickness` (one definition, shared
    with the construction), so dF/dtheta contains dF/dw * dw/dh. `node_constraint` stays the host
    0/1 boolean by design; `lateral_weight` is recomputed in-graph too.

    The partitioned call, and what it costs to get wrong. Handing this factory a grid of one rank's
    owned elements makes the closure the residual of a partition of F, and F is a sum over elements,
    while the two things that follow the element sum (`w*u + (1-w)*F`, then the SDBC zeroing) are
    linear in it, so `sum_r F_r == F` and `sum_r (dF_r/dtheta)^T lam == (dF/dtheta)^T lam`. Two
    arrays do not follow the grid, because they are recomputed here at full length from theta: the
    element weight and the lateral weight. `elem_select` / `lateral_select` restrict exactly those,
    and `n_elems_full` keeps `n_layers` the mesh's rather than the rank's share. Getting those wrong
    is the silent case: a rank would apply another rank's weights to its own elements and the
    gradient would be wrong only at the partition boundary, which is why they are arguments here
    rather than a caller's post-hoc gather. All three default to None and the emitted graph is then
    identical to the unpartitioned one (a Python branch, not a `where`).

    The other closure builders and their weight disposition: `solve.py`'s
    `residual_jit`/`blocks_jit` take the weights as per-call values (correct: theta is fixed
    inside a solve); `heating_from_nodes`/the export kernels read `elem_w(grid, None)`,
    value-correct, and their theta-derivative under the variant rides the coupled node's vjp, which
    reaches this closure only for the momentum residual; the heating chain's own weight derivative
    is deferred with its trigger (a coupled run with the variant on); `conservation/` builds no FO
    closures (JAX-side laws).

    Args:
        static: The FO head's static: the structure the construction found.
        grid: The FO grid.
        fg: The FEM grid's structure.
        live: The theta entries that are live (not None).
        names: The theta entries' field names.
        lateral_traced: Whether the lateral weight is recomputed in the graph.
        elem_select: The rank's elements in the full numbering, or None for every element.
        lateral_select: The rank's lateral sides in the full numbering, or None for every side.
        n_elems_full: The mesh's element count, or None for the grid's.
        remat: Whether the block body is checkpointed for reverse mode.
        owned_mask: The ownership indicator per element of ``grid``, or None.
        lateral_owned_mask: The ownership indicator per lateral side, or None.
        fold_nodes: The mesh's node count when ``fg`` is a compact worker's cover, or None.

    Returns:
        The residual's closure in theta.
    """
    state_of_theta = theta_state(
        static,
        grid,
        fg,
        live,
        names,
        lateral_traced=lateral_traced,
        elem_select=elem_select,
        lateral_select=lateral_select,
        n_elems_full=n_elems_full,
        fold_nodes=fold_nodes,
    )

    om = None if owned_mask is None else jnp.asarray(owned_mask, dtype=jnp.float64)

    def residual_of_theta(
        u_s: "jax.Array",
        cell_m_: "np.ndarray",
        sel_: "FemGeometrySelection | None",
        lat_: tuple | None,
        *live_args: "jax.Array",
    ) -> "jax.Array":
        (ff, coords, ew, lw), (dv, lat_nodes, nc_traced, lat_valid, lat_owned) = state_of_theta(
            cell_m_, sel_, lat_, *live_args
        )
        # the lateral owned mask rides the padded tuple on the traced path (per row of a
        # sideset that moves per state); the variant path closes over the factory's
        if lat_owned is None and lateral_owned_mask is not None:
            lat_owned = jnp.asarray(lateral_owned_mask, dtype=jnp.float64)
        ew, lw = _owned_weights(ew, lw, om, lat_owned)
        return fo_residual(
            u_s,
            grid,
            ff,
            dirichlet_values=dv,
            coords=coords,
            elem_weight=ew,
            node_constraint=nc_traced,
            lateral_weight=lw,
            lateral_nodes=lat_nodes,
            lateral_valid=lat_valid,
            remat=remat,
        )

    return residual_of_theta


def fo_dissipation_of_theta(
    static: "FOStatic",
    grid: FOGrid,
    fg: "FemGrid | FOSweepFem",
    live: tuple,
    names: tuple,
    *,
    lateral_traced: bool = False,
    elem_select: "np.ndarray | None" = None,
    lateral_select: "np.ndarray | None" = None,
    n_elems_full: "int | None" = None,
    remat: bool = False,
    fold_nodes: "int | None" = None,
) -> "Callable[..., jax.Array]":
    """The dissipation of theta, the closure the thermal node differentiates.

    The one dissipation-of-theta closure the thermal node's forward-mode and second-order paths
    differentiate: the exact analogue of :func:`fo_residual_of_theta`, one export over.

    ``theta -> fields/coords`` via the same :func:`theta_state` the residual closure uses (so the
    element weight, the capacity constraint and the Dirichlet values arrive by one rule and cannot
    drift between the momentum balance and the heating export), then
    :func:`fo_dissipation_elements`. It defines no physics: the forward it composes is the forward
    the heating export already runs.

    Why the θ-state map is inside rather than on the head. The first-order transpose splits the
    export in two (the u-part as a contraction over ``S``, :func:`fo_dissipation_u_cotangent`, and
    the θ-part riding the adjoint's sweep, ``parameter_sweep(diss_bar=)``, linear in the sweep's own
    slots), and the sweep is what carries the θ-state map there. Forward mode has no sweep to ride
    (``parameter_tangent`` contracts ``dF/dθ``, a different quantity), and second order needs the
    state map's own curvature; both are ordinary AD of this composition, and the ranks' partial sums
    add exactly as the sweep's do because the dissipation is a sum over elements and
    ``theta_state`` is replicated.

    The partition is the cover's, not the owned subgrid's: ``elem_select`` / ``lateral_select`` /
    ``n_elems_full`` carry :func:`fo_residual_of_theta`'s contract verbatim, so one factory builds
    every derivative kernel over one convention. A rank walking its cover selects its owned rows of
    the output (forward mode) or zeroes the ghosts' entry in the cotangent it is seeded with (second
    order); neither needs a mask inside this closure, and the graph is therefore the replicated one.

    ``remat`` checkpoints the element scan, for the reverse pass inside the second-order kernel:
    :func:`fo_dissipation_elements`' own argument, with its contract.

    Args:
        static: The FO head's static: the structure the construction found.
        grid: The FO grid.
        fg: The FEM grid's structure.
        live: The theta entries that are live (not None).
        names: The theta entries' field names.
        lateral_traced: Whether the lateral weight is recomputed in the graph.
        elem_select: The rank's elements in the full numbering, or None for every element.
        lateral_select: The rank's lateral sides in the full numbering, or None for every side.
        n_elems_full: The mesh's element count, or None for the grid's.
        remat: Whether the block body is checkpointed for reverse mode.
        fold_nodes: The mesh's node count when ``fg`` is a compact worker's cover, or None.

    Returns:
        The dissipation's closure in theta.
    """
    state_of_theta = theta_state(
        static,
        grid,
        fg,
        live,
        names,
        lateral_traced=lateral_traced,
        elem_select=elem_select,
        lateral_select=lateral_select,
        n_elems_full=n_elems_full,
        fold_nodes=fold_nodes,
    )

    def dissipation_of_theta(
        u_s: "jax.Array",
        cell_m_: "np.ndarray",
        sel_: "FemGeometrySelection | None",
        lat_: tuple | None,
        *live_args: "jax.Array",
    ) -> "jax.Array":
        (ff, coords, ew, _lw), (dv, _ln, nc_traced, _lv, _lo) = state_of_theta(
            cell_m_, sel_, lat_, *live_args
        )
        return fo_dissipation_elements(
            u_s,
            grid,
            ff,
            dirichlet_values=dv,
            coords=coords,
            elem_weight=ew,
            node_constraint=nc_traced,
            remat=remat,
        )

    return dissipation_of_theta


def _owned_weights(
    ew: "jax.Array | None",
    lw: "jax.Array | None",
    owned_mask: "jax.Array | None",
    lateral_owned_mask: "jax.Array | None",
) -> tuple:
    """The element and lateral weights with a rank's owned masks multiplied in.

    A cover walk whose ghosts contribute exactly zero. ``None`` masks leave the weights untouched; a
    weight that is ``None`` under a mask becomes the mask (0/1), because ``fo_residual`` applies
    whatever weight it is handed.

    Args:
        ew: The element weight, or None.
        lw: The lateral weight, or None.
        owned_mask: The ownership indicator per element of ``grid``, or None.
        lateral_owned_mask: The ownership indicator per lateral side, or None.

    Returns:
        ``(ew, lw)`` with the masks multiplied in.
    """
    if owned_mask is not None:
        ew = owned_mask if ew is None else ew * owned_mask
    if lateral_owned_mask is not None:
        lom = jnp.asarray(lateral_owned_mask, dtype=jnp.float64)
        lw = lom if lw is None else lw * lom
    return ew, lw


class ThetaState(Protocol):
    """`theta_state`'s closure: the residual's state from theta, and what its weights are.

    ``weights_of_theta`` is ``(the capacity weight is recomputed from theta, the lateral weight
    is)``: a cotangent is owed for each weight that is, and none for a host constant.
    """

    weights_of_theta: "tuple[bool, bool]"

    def __call__(
        self,
        cell_m_: "ArrayLike",
        sel_: "FemGeometrySelection | None",
        lat_: tuple | None,
        *live_args: "jax.Array",
    ) -> tuple[tuple, tuple]:
        """The residual's state at a cell mask, a selection, a lateral weight and the live state.

        Args:
            cell_m_: The cell mask.
            sel_: The FEM geometry's selection, or None.
            lat_: The lateral weight's host constant, or None.
            *live_args: The live state's arrays, in ``live``'s order.

        Returns:
            ``(fields, coords)`` and the weights.
        """


def theta_state(
    static: "FOStatic",
    grid: FOGrid,
    fg: "FemGrid | FOSweepFem",
    live: tuple,
    names: tuple,
    *,
    lateral_traced: bool = False,
    elem_select: "np.ndarray | None" = None,
    lateral_select: "np.ndarray | None" = None,
    n_elems_full: "int | None" = None,
    fold_nodes: "int | None" = None,
) -> "ThetaState":
    """``theta -> the residual's state`` at a fixed structure.

    The half of :func:`fo_residual_of_theta` before the residual, factored out so the adjoint's
    transposed kernel can differentiate it on its own: the sweep is
    ``pull_state(fo_residual_cotangent(...))``, and this is the map ``pull_state`` transposes.
    Returns ``(differentiable, aux)``, ``(fields, coords, elem_weight, lateral_weight)`` and
    ``(dirichlet_values, lateral_nodes, node_constraint)``, because the second triple carries no
    theta-dependence (prescribed values, an index map, the host 0/1 boolean) and must not be handed
    to a vjp as an output.

    ``fold_nodes``: the mesh's node count when ``fg`` is a compact worker's cover. The map's
    pullback scatters each node gather back onto the cells, and XLA merges two such scatters (the
    thickness into the fields and into z, the elevation likewise: XLA's ``HandleAdd``'s
    ``update_concat_is_cheap``) iff their update rows total fewer than the cells. A cover can fall
    below that where the mesh never does, so the node index rows are padded to ⌈cells / 2⌉ in
    exactly that case (the pad rows name cell 0 and level 0, no element addresses them, and their
    cotangent is the slice's exact +0.0) and the node outputs are sliced back to the cover. Where
    the mesh merges too, or with no ``fold_nodes``, the rows are not padded.

    Args:
        static: The FO head's static: the structure the construction found.
        grid: The FO grid.
        fg: The FEM grid's structure.
        live: The theta entries that are live (not None).
        names: The theta entries' field names.
        lateral_traced: Whether the lateral weight is recomputed in the graph.
        elem_select: The rank's elements in the full numbering, or None for every element.
        lateral_select: The rank's lateral sides in the full numbering, or None for every side.
        n_elems_full: The mesh's element count, or None for the grid's.
        fold_nodes: The mesh's node count when ``fg`` is a compact worker's cover, or None.

    Returns:
        The map ``theta -> (differentiable, aux)``.
    """
    n_nodes = int(np.asarray(fg.node_cell).size)
    n_cells = int(np.asarray(static.h_file).size)
    n_mesh = n_nodes if fold_nodes is None else int(fold_nodes)
    pad = 0
    if 2 * n_mesh >= n_cells and 2 * n_nodes < n_cells:
        pad = -(-n_cells // 2) - n_nodes
    if pad:
        fg = fg._replace(
            node_cell=np.concatenate(
                [np.asarray(fg.node_cell), np.zeros(pad, np.asarray(fg.node_cell).dtype)]
            ),
            node_level=np.concatenate(
                [np.asarray(fg.node_level), np.zeros(pad, np.asarray(fg.node_level).dtype)]
            ),
            node_real=None
            if fg.node_real is None
            else np.concatenate(
                [np.asarray(fg.node_real), np.zeros(pad, np.asarray(fg.node_real).dtype)]
            ),
        )
    ramp_on = static.dyn_extent_width is not None and grid.elem_weight is not None
    # the lateral chain exists only on a fixed pair set (fem.py's derived gate): on a per-state set
    # the sweep's recompute would disagree with the boolean forward weight. And only when the BC is
    # selected: with `lateral_front_smoothing = 'none'` the forward's lateral weight is the 0/1
    # superset membership, so recomputing a fractional one here would differentiate a boundary
    # condition the forward did not apply.
    lat_on = (
        ramp_on
        and grid.lateral_weight is not None
        and static.lateral_smoothing
        and (static.capacity_lateral is not None)
    )
    if ramp_on:
        # The mesh's layer count, not the rank's share. `_fo_elem_weight_of_thickness` tiles the
        # per-triangle fraction over the whole element frame and the restriction happens after it,
        # so this ratio must be taken against the full element count or the tile is the wrong length
        # on every partitioned rank.
        n_all = int(np.asarray(grid.conn).shape[0]) if n_elems_full is None else int(n_elems_full)
        n_layers = n_all // int(np.asarray(fg.tri_cells).shape[0])
        tri_vertex = np.asarray(fg.tri_vertex)
        esel = None if elem_select is None else jnp.asarray(np.asarray(elem_select))
        lsel = None if lateral_select is None else jnp.asarray(np.asarray(lateral_select))

    def state_of_theta(
        cell_m_: "ArrayLike",
        sel_: "FemGeometrySelection | None",
        lat_: tuple | None,
        *live_args: "jax.Array",
    ) -> tuple[tuple, tuple]:
        full: list = [live_args[live.index(i)] if i in live else None for i in range(len(names))]
        ff, coords = fo_state_fields(
            static,
            fg,
            cell_m_,
            thickness=full[0],
            bed_topography=full[1],
            mu_friction=full[2],
            temperature=full[3],
            stiffness_factor=full[4],
            selection=sel_,
        )
        if pad:
            ff = {
                k: v if k in ("temperature_el", "dirichlet_values") else v[:n_nodes]
                for k, v in ff.items()
            }
            coords = coords[:n_nodes]
        dv = ff.pop("dirichlet_values", None)
        ew = None
        lw = None
        if ramp_on:
            h_t = static.h_file if full[0] is None else full[0]
            bed_t = static.bed_file if full[1] is None else full[1]
            ew = _fo_elem_weight_of_thickness(static, tri_vertex, n_layers, h_t, bed_t)
            if esel is not None:
                ew = ew[esel]
            if lat_on:
                # the smooth lateral weight, recomputed from theta for the same reason as the elem
                # weight above: a host-constant weight contributes no dF/dw * dw/dh
                lw = fo_lateral_weight_of_thickness(static, fg, n_layers, h_t, bed_t)
                if lsel is not None:
                    lw = lw[lsel]
        lat_nodes = nc_traced = lat_valid = lat_owned = None
        if lateral_traced and lat_ is not None:
            # Five entries: the head's full-frame tuple (`FOBackend.sweep_lateral`, what a
            # single-process gate hands the kernels directly). Seven: the context's padded per-rank
            # tuple (`FOSolveContext._sweep_lat_arg`): the lateral map padded to the context's
            # capacity with its validity mask and the lateral owned mask riding as traced data, so
            # the compiled kernel's shapes never move with the sideset and one executable serves
            # every state at a pattern.
            lat_nodes, lat_w, ew_h, nc_h, dv_h = lat_[:5]
            if len(lat_) >= 7:
                lat_valid, lat_owned = lat_[5], lat_[6]
            if lw is None:
                lw = lat_w
            if ew is None:
                ew = ew_h
            nc_traced = nc_h
            if dv_h is not None:
                dv = dv_h
        return (ff, coords, ew, lw), (dv, lat_nodes, nc_traced, lat_valid, lat_owned)

    # what the two weights are here: recomputed from theta (a cotangent is owed) or
    # a host constant handed through `lat_` (none is) — read by the cotangent factory
    out = cast("ThetaState", state_of_theta)
    out.weights_of_theta = (bool(ramp_on), bool(lat_on))
    return out


def subset_elements(grid: FOGrid, fields: dict, keep: np.ndarray) -> tuple:
    """The same grid with only ``keep``'s elements assembled: element partitioning.

    Node numbering, the gid space, the Dirichlet set and the coordinates are untouched: only the
    element-indexed arrays are restricted. So the residual's ``segment_sum`` and the Jacobian's
    ``np.add.at`` still target the full node/dof space, and a row whose every incident element is in
    ``keep`` receives exactly the terms the full assembly gives it, in exactly the same order.

    That is the whole bitwise argument for element partitioning, and it is why partitioning needs no
    halo exchange (``FOSolveContext``'s partition comment): a rank evaluates every element incident
    to a column it owns, including elements another rank also evaluates, and then reduces them in
    global element order. Summing partial sums from other ranks could not be bitwise whatever the
    arrival order, because ``(a+b)+(c+d) != ((a+c)+b)+d``; recomputing a boundary wedge costs one
    extra 12-quadrature-point kernel and removes the question.

    ``keep`` must be ascending: the relative element order is the reduction order, and a permuted
    ``keep`` would silently reassociate every boundary row's sum. Asserted rather than documented.

    Returns ``(grid_local, fields_local, keep_basal, keep_lateral)``, the last two being positions
    into ``grid.basal_elems`` / ``grid.lateral_elems`` so the caller can restrict a prebuilt
    :class:`FOJacobian`'s scatter positions the same way (its CSR pattern stays the full one: the
    rank owns a slice of the rows of a global matrix, not a smaller matrix).

    Args:
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        keep: The kept elements, ascending.

    Returns:
        ``(grid, fields, keep_basal, keep_lateral)``.

    Raises:
        ValueError: If ``keep`` is not ascending.
    """
    import dataclasses

    keep = np.asarray(keep, dtype=np.int64)
    if keep.size and (np.diff(keep) <= 0).any():
        raise ValueError(
            "subset_elements needs an ASCENDING element list: the relative order is "
            "the reduction order, and permuting it reassociates every boundary sum"
        )
    n_elems = int(np.asarray(grid.conn).shape[0])
    pos = np.full(n_elems, -1, dtype=np.int64)
    pos[keep] = np.arange(keep.size)

    be = np.asarray(grid.basal_elems, dtype=np.int64)
    keep_basal = np.flatnonzero(pos[be] >= 0)
    le = np.asarray(grid.lateral_elems, dtype=np.int64)
    keep_lateral = np.flatnonzero(pos[le] >= 0)

    ew = None if grid.elem_weight is None else np.asarray(grid.elem_weight)[keep]
    lw = None if grid.lateral_weight is None else np.asarray(grid.lateral_weight)[keep_lateral]
    grid_local = dataclasses.replace(
        grid,
        conn=np.asarray(grid.conn)[keep],
        basal_elems=pos[be[keep_basal]],
        lateral_elems=pos[le[keep_lateral]],
        lateral_sides=np.asarray(grid.lateral_sides)[keep_lateral],
        elem_weight=ew,
        lateral_weight=lw,
    )
    fields_local = dict(fields)
    if "temperature_el" in fields_local:
        fields_local["temperature_el"] = np.asarray(fields_local["temperature_el"])[keep]
    return grid_local, fields_local, keep_basal, keep_lateral


def fo_grid_from_construction(bank_dir: str) -> tuple[FOGrid, dict]:
    """Build the FOGrid + fields from the MPAS grid file alone at the file's own state.

    Build the FOGrid + fields from the MPAS grid file alone at the file's own state (no
    ``IceSheet.exo`` anywhere).

    Args:
        bank_dir: The bank directory.

    Returns:
        ``(grid, fields)``.
    """
    grid, fields, _ = fo_grid_at_state(fo_static(bank_dir))
    return grid, fields


def det3(m: jax.Array) -> jax.Array:
    """The closed-form 3x3 determinant.

    Closed-form 3x3 determinant (leading batch axes): jnp.linalg.det lowers to batched LAPACK LU
    on CPU, which would dominate the residual eval; the closed form is pure vectorised arithmetic,
    equivalent at ~1 ulp (LU-vs-adjugate 3e-14 of problem scale on the banked iterates, within the
    entry-gate floors).

    Args:
        m: The matrices, with leading batch axes.

    Returns:
        The determinants.
    """
    a, b, c = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    d, e, f = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    g, h, i = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)


def _inv3(m: jax.Array, det: jax.Array) -> jax.Array:
    """Closed-form 3x3 inverse via the adjugate (see :func:`det3`).

    Args:
        m: The matrices, with leading batch axes.
        det: Their determinants.

    Returns:
        The inverses.
    """
    a, b, c = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    d, e, f = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    g, h, i = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    adj = jnp.stack(
        [
            jnp.stack([e * i - f * h, c * h - b * i, b * f - c * e], axis=-1),
            jnp.stack([f * g - d * i, a * i - c * g, c * d - a * f], axis=-1),
            jnp.stack([d * h - e * g, b * g - a * h, a * e - b * d], axis=-1),
        ],
        axis=-2,
    )
    return adj / det[..., None, None]


def volume_rule(grid: "FOGrid") -> tuple:
    """A grid's volume rule with its solution basis.

    ``(qw, nb, dnb, nb_map, dnb_map)``: ``grid``'s volume rule with its solution basis and,
    for the depth-integrated model, the C1 wedge that maps the element (``DI_RULE``); the two
    map entries are ``None`` where the solution basis maps the element itself (every layered
    deck), so a consumer handed them emits the graph it always did.

    Args:
        grid: The FO grid.

    Returns:
        ``(qw, nb, dnb, nb_map, dnb_map)``.
    """
    if grid.depth_integrated:
        return DI_RULE
    qw, nb, dnb = VOLUME_RULES[grid.cub_vert_deg]
    return qw, nb, dnb, None, None


def layered_rule(grid: "FOGrid") -> tuple:
    """``(qw, nb, dnb)`` for a consumer built for the layered wedge alone.

    The derivative path's tangent, cotangent and second-order kernels, whose closed forms take the
    solution basis as the map (`geometry_pullback`, `geometry_tangent`) and the flow factor as one
    value per element. The depth-integrated model is refused there (its derivative operators are not
    built, and `FOBackend` declares none differentiable).

    Args:
        grid: The FO grid.

    Returns:
        ``(qw, nb, dnb)``.

    Raises:
        NotImplementedError: Under the depth-integrated model.
    """
    if grid.depth_integrated:
        raise NotImplementedError(
            "Depth Integrated Model: the derivative path's closed forms assume the solution "
            "basis maps the element and one flow factor per element; not built for the I4 "
            "wedge"
        )
    return VOLUME_RULES[grid.cub_vert_deg]


def qp_geometry(
    xc: jax.Array,
    qw: jax.Array,
    dnb: jax.Array,
    *,
    guard_degenerate: bool = False,
    dnb_map: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """One wedge's QP geometry.

    Physical basis gradients and the integration measure ``qw · |det J|``.

    One definition, so the dissipation export evaluates the same geometry the residual does rather
    than a second copy of it (a duplicated strain-rate chain is the shape that drifts). The measure
    collects ``qw`` and ``jnp.abs(det)`` per quadrature point in the order separate multiplies would
    apply them, so it is value-preserving by construction. Gated by the entry rows and by residual
    hashes on three bundles.

    ``dnb_map`` is the reference gradient of the basis that maps the element, where it is not the
    solution basis: the Jacobian and the measure are the map's, the physical gradients the solution
    basis's (``PHAL_ComputeBasisFunctions``). ``None`` is the solution basis itself.

    Args:
        xc: The element's node coordinates ``(6, 3)``.
        qw: The volume rule's weights.
        dnb: The solution basis's reference gradients at the QPs.
        guard_degenerate: Whether a zero determinant is replaced by one before the inverse.
        dnb_map: The mapping basis's reference gradients, or None where the solution basis maps.

    Returns:
        ``(grad, qmeas)``.
    """
    jac = jnp.einsum("qni,nj->qij", dnb if dnb_map is None else dnb_map, xc)
    det = det3(jac)
    # Guard the denominator, not the result. A padded wedge can be geometrically degenerate: a
    # column with no ice extrudes to zero height, so det is exactly 0 and the adjugate divide
    # returns inf, and `0 * inf` is NaN. Guarding the denominator leaves every selected value
    # bitwise unchanged by construction: a real element has det != 0, so `where` returns it
    # untouched; the padded one gets a finite basis it then multiplies by a measure of exactly zero.
    #
    # Applied only when a capacity mesh is in play, and value-identity is not the reason. A `where`
    # whose selected branch is the original value is bitwise in the forward, but it adds a node to
    # the reverse-mode graph, and that moves a banked adjoint while the Jacobian blocks stay
    # bitwise. So the unpadded path must be graph-identical, not merely value-identical.
    inv = _inv3(jac, jnp.where(det == 0.0, 1.0, det) if guard_degenerate else det)
    # dN/dx_j = dN/dxi_i · (J^{-1})[j,i] — the transpose the fan bug taught.
    grad = jnp.einsum("qji,qni->qnj", inv, dnb)
    return grad, qw * jnp.abs(det)


def geometry_pullback(
    grad: jax.Array, qmeas: jax.Array, grad_bar: jax.Array, qmeas_bar: jax.Array
) -> jax.Array:
    """The transpose of :func:`qp_geometry` from its own output.

    ``xc_bar`` (6, 3) from ``(grad_bar, qmeas_bar)`` using only the retained ``(grad, qmeas)``, no
    ``jac``, ``det`` or ``inv`` rebuilt.

    The derivation, per quadrature point. Write ``D = dnb`` (6x3, the reference basis gradients),
    ``X = xc`` (6x3), ``J = Dᵀ X`` (3x3), ``W = (Jᵀ)⁻¹`` and ``G = D W``, the physical basis
    gradients ``grad``. Then ``dG = D dW = −D W dJᵀ W = −D W (Dᵀ dX)ᵀ W = −D W dXᵀ D W = −G dXᵀ G``,
    so ``⟨Ḡ, dG⟩ = −tr(Ḡᵀ G dXᵀ G) = −tr(G Ḡᵀ G dXᵀ) = ⟨−G (Ḡᵀ G), dX⟩``: the coordinate cotangent
    of the gradient map is ``−G (Ḡᵀ G)``, a 6x3 from two 3x3-sized contractions with ``G`` itself.
    And ``qmeas = w |det J|`` gives ``d|det J| = |det J| tr(J⁻¹ dJ) = |det J| ⟨D W, dX⟩ = |det J|
    ⟨G, dX⟩``, so its cotangent is ``q̄meas · w |det J| · G = (q̄meas · qmeas) G``, again only the
    table. The two together are the whole pullback; the sweep's element pass therefore never
    rebuilds the geometry, a large share of the residual primal at high cubature degree. Gated
    against ``jax.vjp`` of ``qp_geometry`` on random wedges
    (``tests/unit/test_fo_geometry_pullback.py``).

    Args:
        grad: The physical basis gradients at the QPs.
        qmeas: The integration measure at the QPs.
        grad_bar: The gradients' cotangent.
        qmeas_bar: The measure's cotangent.

    Returns:
        ``xc_bar``, ``(6, 3)``.
    """
    inner = jnp.einsum("qnj,qnk->qjk", grad_bar, grad)  # Ḡᵀ G per QP
    return -jnp.einsum("qnj,qjk->nk", grad, inner) + jnp.einsum(
        "q,qnk->nk", qmeas_bar * qmeas, grad
    )


def qp_strain_and_viscosity(
    u_el: jax.Array,
    grad: jax.Array,
    flow_factor: jax.Array,
    stiff_log_el: jax.Array,
    nb: jax.Array,
    n: float,
    ff: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """One wedge's per-QP ``(ugrad, eps_sq, mu)``.

    The first-order effective strain invariant and the stiffened Glen viscosity, evaluated where the
    momentum residual evaluates them.

    The single source for both consumers: the viscous residual and the dissipation export
    (``LandIce_Dissipation`` multiplies exactly this ``mu`` and this ``eps_sq``, so computing them
    twice would let the heating and the momentum balance disagree about the same state). Laws are
    imported, not defined: Glen and the stiffening modifier live in
    ``parameterizations/rheology.py`` and this only interpolates to QPs and evaluates them there
    (the ``solver/fo`` charter).

    Args:
        u_el: The element's nodal velocity ``(6, 2)``.
        grad: The physical basis gradients at the QPs.
        flow_factor: The element's flow factor.
        stiff_log_el: The element's nodal stiffening log.
        nb: The solution basis's values at the QPs.
        n: Glen's exponent.
        ff: The effective strain's regularization.

    Returns:
        ``(ugrad, eps_sq, mu)``.
    """
    ugrad = strain_rates(u_el, grad)
    eps_sq = effective_strain(ugrad)
    mu_visc = _rheology.glen_effective_viscosity(flow_factor, eps_sq, n=n, regularization=ff)
    # Albany's stiffening, applied after Glen (ViscosityFO_Def.hpp:287-289)
    # on the P1-interpolated log at each QP.
    mu_visc = _rheology.stiffened_viscosity(mu_visc, jnp.einsum("qn,n->q", nb, stiff_log_el))
    return ugrad, eps_sq, mu_visc


def strain_rates(u_el: jax.Array, grad: jax.Array) -> jax.Array:
    """The velocity gradient at each quadrature point.

    ``ugrad[q, c, d] = Σ_n u_el[n, c] grad[q, n, d]``: the velocity gradient at each QP, on its
    own so the adjoint's sweep can transpose it.

    Args:
        u_el: The element's nodal velocity ``(6, 2)``.
        grad: The physical basis gradients at the QPs.

    Returns:
        ``ugrad``.
    """
    return jnp.einsum("nc,qnd->qcd", u_el, grad)


def effective_strain(ugrad: jax.Array) -> jax.Array:
    """The first-order effective strain invariant at each QP.

    Args:
        ugrad: The velocity gradient at each QP.

    Returns:
        ``eps_sq``.
    """
    e00 = ugrad[..., 0, 0]
    e11 = ugrad[..., 1, 1]
    e01 = 0.5 * (ugrad[..., 0, 1] + ugrad[..., 1, 0])
    e02 = 0.5 * ugrad[..., 0, 2]
    e12 = 0.5 * ugrad[..., 1, 2]
    return e00**2 + e11**2 + e00 * e11 + e01**2 + e02**2 + e12**2


def viscosity_qp(
    flow_factor: jax.Array, eps_sq: jax.Array, kq: jax.Array, n: float, ff: float
) -> jax.Array:
    """The stiffened Glen viscosity at the QPs with the stiffening log already interpolated.

    The stiffened Glen viscosity at the QPs with the stiffening log already interpolated (``kq``):
    the law as a function of exactly the three quantities the retained linearization state carries
    partials with respect to: the flow factor, the effective strain and the stiffening log. Same two
    imported laws, same order, as :func:`qp_strain_and_viscosity`.

    Args:
        flow_factor: The element's flow factor.
        eps_sq: The effective strain invariant at each QP.
        kq: The stiffening log at each QP.
        n: Glen's exponent.
        ff: The effective strain's regularization.

    Returns:
        The viscosity at each QP.
    """
    mu_visc = _rheology.glen_effective_viscosity(flow_factor, eps_sq, n=n, regularization=ff)
    return _rheology.stiffened_viscosity(mu_visc, kq)


def fo_qp_geometry(
    grid: FOGrid,
    coords: jax.Array | None = None,
    *,
    elem_block: int | None = ELEM_BLOCK,
) -> tuple[jax.Array, jax.Array]:
    """The u-independent half of the volume kernel for every element.

    ``(grad, qmeas)`` shaped ``(ne, nqp, 6, 3)`` and ``(ne, nqp)``.

    One evaluation per state, consumed by ``fo_residual`` and ``fo_jacobian_blocks`` through their
    ``geometry=`` argument (see ``volume_kernel``'s note for why this is a forward-loop cache and
    never the adjoint path's).

    Memory: ``grad`` is ne·nqp·18·8 B, the largest per-state array a rank holds at high cubature
    degree. Caching ``(inv, det)`` instead would be about half the size and would leave the
    ``inv.dnb`` contraction in the per-call path, which makes the volume kernel markedly slower per
    call; a memory win that costs wall does not land.

    The build is blocked: a plain ``vmap`` materialises every element's Jacobian, inverse and
    determinant at once, about the table's size again on top of it. Built through
    ``map_elements_into`` the rebuild's transient is a small fraction of the table and the pass is
    faster. ``elem_block=None`` restores the plain ``vmap`` bitwise, which is what the hoist row's
    first arm asks for and what every banked comparison is against.

    Args:
        grid: The FO grid.
        coords: The node coordinates.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.

    Returns:
        ``(grad, qmeas)``.
    """
    qw, _nb, dnb, _nb_map, dnb_map = volume_rule(grid)
    coords = jnp.asarray(grid.coords if coords is None else coords)
    xc = coords[jnp.asarray(grid.conn)]
    return map_elements_into(
        lambda xe: qp_geometry(
            xe,
            jnp.asarray(qw),
            jnp.asarray(dnb),
            guard_degenerate=grid.elem_weight is not None,
            dnb_map=None if dnb_map is None else jnp.asarray(dnb_map),
        ),
        (xc,),
        elem_block,
    )


def volume_kernel(
    u_el: jax.Array,
    xc: jax.Array,
    s_el: jax.Array,
    flow_factor: jax.Array,
    stiff_log_el: jax.Array,
    qw: jax.Array,
    nb: jax.Array,
    dnb: jax.Array,
    n: float,
    ff: float,
    rho_g: float,
    guard_degenerate: bool = False,
    geom: tuple | None = None,
    dnb_map: jax.Array | None = None,
) -> jax.Array:
    """One wedge's residual contribution.

    One wedge's residual contribution (6, 2): the element kernel the residual vmaps and the Jacobian
    jacfwd's (single source, so the Jacobian is one vectorised block pass, as Albany's is).
    Arithmetic per element is the fused form's exactly (same contractions, minus the batch axis).

    ``geom`` is this element's ``(grad, qmeas)`` already computed: the once-per-state hoist.
    ``coords`` are fixed for a whole Newton solve while this kernel runs a few times per Newton
    step, so the geometry would be recomputed many times per solve for a quantity that changes once
    per state, and it is a large share of the primal at high cubature degree. Passing it in changes
    no arithmetic: the same two arrays reach the same expressions in the same order, which is why
    the gate is output hashes and the expectation is bitwise.

    The default must stay None on the adjoint path, and that is not a style choice. ``dF/dtheta``
    differentiates thickness -> coords, so the geometry has to remain inside the traced graph there;
    hoisting it is a forward-loop cache only. That is precisely Albany's own split: ``MeshScalarT``
    is a plain double for the ``Jacobian`` eval type while ``DistParamDeriv`` carries Fad.

    Args:
        u_el: The element's nodal velocity ``(6, 2)``.
        xc: The element's node coordinates ``(6, 3)``.
        s_el: The element's nodal surface.
        flow_factor: The element's flow factor.
        stiff_log_el: The element's nodal stiffening log.
        qw: The volume rule's weights.
        nb: The solution basis's values at the QPs.
        dnb: The solution basis's reference gradients at the QPs.
        n: Glen's exponent.
        ff: The effective strain's regularization.
        rho_g: The ice density times gravity.
        guard_degenerate: Whether a zero determinant is replaced by one before the inverse.
        geom: The element's ``(grad, qmeas)``, or None to compute it.
        dnb_map: The mapping basis's reference gradients, or None where the solution basis maps.

    Returns:
        The contribution, ``(6, 2)``.
    """
    if geom is None:
        grad, qmeas = qp_geometry(xc, qw, dnb, guard_degenerate=guard_degenerate, dnb_map=dnb_map)
    else:
        grad, qmeas = geom
    return _volume_physics(u_el, grad, qmeas, s_el, flow_factor, stiff_log_el, nb, n, ff, rho_g)


def _volume_physics(
    u_el: jax.Array,
    grad: jax.Array,
    qmeas: jax.Array,
    s_el: jax.Array,
    flow_factor: jax.Array,
    stiff_log_el: jax.Array,
    nb: jax.Array,
    n: float,
    ff: float,
    rho_g: float,
) -> jax.Array:
    """One wedge's residual contribution from its QP geometry.

    Everything in :func:`volume_kernel` after ``(grad, qmeas)``: the weighted bases, the strain and
    viscosity, the surface gradient body force and the two residual components. Its own function
    because the adjoint's sweep differentiates exactly this half: the geometry table
    ``(grad, qmeas)`` is retained on the solve context per state (``fo_qp_geometry``,
    ``FOSolveContext.geom``) and the sweep consumes it, pulling ``(grad_bar, qmeas_bar)`` back to
    the coordinates in closed form (:func:`geometry_pullback`) instead of rebuilding
    ``jac/det/inv/grad`` to differentiate through them.

    Args:
        u_el: The element's nodal velocity ``(6, 2)``.
        grad: The physical basis gradients at the QPs.
        qmeas: The integration measure at the QPs.
        s_el: The element's nodal surface.
        flow_factor: The element's flow factor.
        stiff_log_el: The element's nodal stiffening log.
        nb: The solution basis's values at the QPs.
        n: Glen's exponent.
        ff: The effective strain's regularization.
        rho_g: The ice density times gravity.

    Returns:
        The contribution, ``(6, 2)``.
    """
    wbf = nb * qmeas[:, None]
    wgrad = grad * qmeas[:, None, None]
    ugrad, eps_sq, mu_visc = qp_strain_and_viscosity(
        u_el, grad, flow_factor, stiff_log_el, nb, n, ff
    )
    return _volume_stress(ugrad, mu_visc, wgrad, wbf, grad, s_el, rho_g)


def _volume_stress(
    ugrad: jax.Array,
    mu_visc: jax.Array,
    wgrad: jax.Array,
    wbf: jax.Array,
    grad: jax.Array,
    s_el: jax.Array,
    rho_g: "ArrayLike",
) -> jax.Array:
    """One wedge's residual contribution from its linearization state.

    The viscous stress and the surface-gradient body force contracted with the weighted bases, given
    the velocity gradient and the viscosity at the QPs. This is the map the adjoint's sweep
    transposes as a contraction: with ``(ugrad, mu, grad, qmeas)`` its arguments it holds no
    transcendental and no geometry, so its vjp is linear algebra over the retained state, and the
    derivative fill's tangent pass differentiates it with ``mu`` linearised at the state.

    Args:
        ugrad: The velocity gradient at each QP.
        mu_visc: The viscosity at each QP.
        wgrad: The weighted basis gradients.
        wbf: The weighted basis values.
        grad: The physical basis gradients at the QPs.
        s_el: The element's nodal surface.
        rho_g: The ice density times gravity.

    Returns:
        The contribution, ``(6, 2)``.
    """
    sgrad = jnp.einsum("n,qnd->qd", s_el, grad)
    frc0 = rho_g * sgrad[..., 0]
    frc1 = rho_g * sgrad[..., 1]
    s00 = 2 * mu_visc * (2 * ugrad[..., 0, 0] + ugrad[..., 1, 1])
    s11 = 2 * mu_visc * (2 * ugrad[..., 1, 1] + ugrad[..., 0, 0])
    s01 = mu_visc * (ugrad[..., 1, 0] + ugrad[..., 0, 1])
    s02 = mu_visc * ugrad[..., 0, 2]
    s12 = mu_visc * ugrad[..., 1, 2]
    r0 = (
        jnp.einsum("q,qn->n", s00, wgrad[..., 0])
        + jnp.einsum("q,qn->n", s01, wgrad[..., 1])
        + jnp.einsum("q,qn->n", s02, wgrad[..., 2])
        + jnp.einsum("q,qn->n", frc0, wbf)
    )
    r1 = (
        jnp.einsum("q,qn->n", s01, wgrad[..., 0])
        + jnp.einsum("q,qn->n", s11, wgrad[..., 1])
        + jnp.einsum("q,qn->n", s12, wgrad[..., 2])
        + jnp.einsum("q,qn->n", frc1, wbf)
    )
    return jnp.stack([r0, r1], axis=-1)


def basal_kernel(
    u_b: jax.Array,
    bc: jax.Array,
    h_b: jax.Array,
    b_b: jax.Array,
    mu_b: jax.Array,
    ne_b: jax.Array,
    tw: jax.Array,
    tb: jax.Array,
    grid: FOGrid,
) -> jax.Array:
    """One basal side's friction contribution.

    One basal side's friction contribution (3, 2); laws imported, the interpolation and measure here
    (same split as the fused form).

    Args:
        u_b: The side's nodal velocity.
        bc: The side's node coordinates.
        h_b: The side's nodal thickness.
        b_b: The side's nodal bed.
        mu_b: The side's nodal friction coefficient.
        ne_b: The side's nodal effective pressure.
        tw: The basal rule's weights.
        tb: The basal rule's barycentric points.
        grid: The FO grid.

    Returns:
        The contribution, ``(3, 2)``.
    """
    if floating_beta_zeroed(grid) and grid.glp_mode == "cut":
        # Cut-element quadrature: the quadrature itself is restricted to the grounded sub-region, so
        # beta is integrated over exactly the domain Albany's pointwise zeroing converges to, and no
        # grounded factor multiplies below (the domain restriction is the gating). phi is Albany's
        # own flotation function (rho_i*H + rho_o*b, grounded > 0), P1 over the basal triangle: the
        # same field `extent.grounded_area_fraction` cuts, and the area induced by these weights
        # equals that closed form (asserted in tests/unit/test_fo_cut_quadrature.py, the
        # coverage/hard-limit falsification condition).
        phi_b = grid.rho_ice * h_b + grid.rho_ocean * b_b
        tb, tw = cut_triangle_quadrature(phi_b, tb, tw)
    cross = jnp.cross(bc[1] - bc[0], bc[2] - bc[0])
    wmeas = tw * jnp.linalg.norm(cross)
    h_q = jnp.einsum("qn,n->q", tb, h_b)
    b_q = jnp.einsum("qn,n->q", tb, b_b)
    if grid.n_eff_type == "hydrostatic":
        n_eff_q = _hydrology.hydrostatic_effective_pressure(
            h_q, b_q, rho_ice=grid.rho_ice, rho_ocean=grid.rho_ocean, gravity=_G
        )
    elif grid.zero_n_floating_nodes:
        # Albany's `Zero Effective Pressure On Floating Ice At Nodes`
        # (LandIce_BasalFrictionCoefficient_Def.hpp:523-549): N at a quadrature point is the
        # interpolant over the side's grounded nodes alone (rho_i H + rho_w b > 0). Under a constant
        # effective pressure Albany sums the basis functions themselves, N's own value not
        # multiplied in
        grounded = (grid.rho_ice * h_b + grid.rho_ocean * b_b > 0.0).astype(h_b.dtype)
        on = grounded if grid.n_eff_type == "constant" else grounded * ne_b
        n_eff_q = jnp.einsum("qn,n->q", tb, on)
    else:
        n_eff_q = jnp.einsum("qn,n->q", tb, ne_b)
    u0q = jnp.einsum("qn,n->q", tb, u_b[:, 0])
    u1q = jnp.einsum("qn,n->q", tb, u_b[:, 1])
    beta = _friction.power_law_beta(
        jnp.einsum("qn,n->q", tb, mu_b),
        n_eff_q,
        u0q**2 + u1q**2,
        power=grid.basal_power,
        u_norm_reg=grid.u_norm_reg,
    )
    if floating_beta_zeroed(grid) and grid.glp_mode != "cut":
        beta = beta * _glp_grounded_factor(grid, h_q, b_q, h_b, b_b)
    rb0 = jnp.einsum("q,qn->n", beta * u0q * wmeas, tb)
    rb1 = jnp.einsum("q,qn->n", beta * u1q * wmeas, tb)
    return jnp.stack([rb0, rb1], axis=-1)


def floating_beta_zeroed(grid: FOGrid) -> bool:
    """Whether beta is zeroed at the basal quadrature points that float.

    BC 0's `Zero Beta On Floating Ice` where the deck declares it, else the interface's default,
    `Use GLP` (`Interface.cpp:741`; `LandIce_BasalFrictionCoefficient_Def.hpp:713-729` applies it
    whatever GLP). Keyed on GLP alone, a deck setting the flag off the diagonal (GLP off with the
    flag, GLP on without) would solve another floating rule.

    Args:
        grid: The FO grid.

    Returns:
        Whether it is.
    """
    return grid.use_glp if grid.zero_beta_floating is None else grid.zero_beta_floating


_GLP_MODE_MAP = {
    "none": "hard",
    "area": "area",
    "area_ste": "area_ste",
    "cut": "cut",
    "smooth": "smooth",
    "ste": "ste",
}


def _glp_grounded_factor(
    grid: FOGrid,
    h_q: jax.Array,
    b_q: jax.Array,
    h_b: jax.Array,
    b_b: jax.Array,
) -> jax.Array:
    """The GLP grounded factor beta is multiplied by.

    The one place the kernel is selected, and a multiplication rather than a ``jnp.where`` in every
    mode.

    Why multiply: ``jnp.where(grounded, beta, 0.0)`` is a branch: it discards the gate's own
    derivative, so it is bitwise-correct while the gate is boolean and loses the derivative the
    instant the gate is a fraction. Multiplying before the fraction arrives means a smooth mode
    cannot silently do nothing. It is bitwise for the hard mode by construction, and there is no
    negative-zero caveat: ``beta = mu*N*|u|^(p-1) >= 0``, so ``beta * 0.0`` is ``+0.0``.

    The modes:

    * ``hard``: Albany's per-QP boolean as a float, the ``none`` selector (MALI's value), bitwise
      identical to the ``jnp.where`` it replaces, and the only mode for which entry identity against
      the assembly bank holds.
    * ``area``: the grounded area fraction of the element, closed form from the three nodal
      flotation values, with no parameter (``extent.grounded_area_fraction``), where ``smooth`` is a
      sigmoid in thickness with its width borrowed from ``config_dynamic_thickness``. It is a
      different discretization, not a smoother evaluation of the same integral, declared rather than
      discovered. Albany zeroes ``beta`` at points, so it weights the integrand pointwise; an area
      fraction weights the whole element integral uniformly. The two differ wherever ``beta`` varies
      within the element, and the difference vanishes as ``beta`` becomes element-constant.
      Integrating ``beta`` over the actual cut sub-region (cut-element quadrature, ``cut``) is exact
      in value and derivative; the uniform weighting is parameter-free and one multiplication on an
      already-assembled element contribution, a declared variant rather than a fidelity claim.
    * ``smooth``: ``extent.albany_grounded_fraction`` at ``glp_width``. A declared variant: this is
      no longer Albany's kernel, so the validation basis shifts to FD-of-gradient self-consistency
      and the collapse of the staircase probe.
    * ``ste``: ``smooth + stop_gradient(hard - smooth)``. The controlled comparison: the forward is
      bitwise the hard boolean (so every entry gate and every solve is unchanged, and u* is
      Albany's), while the backward carries ``d(smooth)/dH``. Same forward, two gradients, which is
      what makes it an instrument rather than a second model. Consequence, stated rather than
      discovered: the STE gradient is not the derivative of the function being solved. It is the
      derivative of a different, smooth function evaluated at the hard function's root: legitimate
      as a search direction, and not a quantity any FD-of-this-forward row can validate. Its
      criterion is the staircase probe collapsing, nothing else.

    Args:
        grid: The FO grid.
        h_q: The thickness at the QPs.
        b_q: The bed at the QPs.
        h_b: The side's nodal thickness.
        b_b: The side's nodal bed.

    Returns:
        The factor at each QP.

    Raises:
        ValueError: If a smooth mode has no ``glp_width``, or the mode is unknown.
    """
    mode = grid.glp_mode
    if mode in ("area", "area_ste"):
        # The grounded area fraction of the basal triangle, closed form from the three nodal
        # flotation values, no parameter (extent.grounded_area_fraction). Returns a per-element
        # scalar, broadcast across the element's quadrature points, which is the declared
        # discretization difference above.
        area = _extent.grounded_area_fraction(grid.rho_ice * h_b + grid.rho_ocean * b_b)
        if mode == "area":
            return area
        # area_ste: the controlled comparison for the area fraction. Forward stays bitwise Albany's
        # per-QP boolean (so u*, the entry gates and the realised objective change are all
        # unchanged, which is what makes the one-adjoint row exact); backward carries
        # d(area_fraction)/dH. The shapes differ on purpose (`hard_qp` is per-QP, `area` is one
        # scalar per element) and the broadcast is the uniform weighting declared above.
        hard_qp = _extent.albany_grounded(
            h_q, b_q, rho_ice=grid.rho_ice, rho_ocean=grid.rho_ocean
        ).astype(h_q.dtype)
        return area + jax.lax.stop_gradient(hard_qp - area)
    hard = _extent.albany_grounded(h_q, b_q, rho_ice=grid.rho_ice, rho_ocean=grid.rho_ocean).astype(
        h_q.dtype
    )
    if mode == "hard":
        return hard
    if grid.glp_width is None:
        raise ValueError(
            f"glp_mode={mode!r} requires glp_width (metres of ice, "
            "config_dynamic_thickness); refusing to invent a smoothing scale"
        )
    smooth = _extent.albany_grounded_fraction(
        h_q, b_q, rho_ice=grid.rho_ice, rho_ocean=grid.rho_ocean, width=grid.glp_width
    )
    if mode == "smooth":
        return smooth
    if mode == "ste":
        return smooth + jax.lax.stop_gradient(hard - smooth)
    raise ValueError(
        f"unsupported glp_mode {mode!r}: expected one of "
        "'hard', 'area', 'area_ste', 'smooth', 'ste' — 'cut' never reaches this "
        "factor (the quadrature restriction in basal_kernel IS its gating)"
    )


def apply_dirichlet(
    u: jax.Array,
    grid: FOGrid,
    dirichlet_values: "jax.Array | None",
    node_constraint: "jax.Array | None" = None,
) -> jax.Array:
    """Overwrite the constrained velocities with their prescribed values.

    SDBC overwrite: u at constrained (node, comp) set to the prescribed values before any fill
    (PHAL_SDirichlet semantics).

    And the capacity constraint, as a blend rather than a set: ``u_eff = (1 - w)*u`` with ``w`` the
    per-node constraint weight and the prescribed value zero (non-dynamic ice is at rest). At
    ``w = 1`` that is the hard overwrite, and at ``w = 0`` it is the identity, so the element
    kernels see exactly the inputs of the hard construction while the constrained set stops moving.
    It is also what makes the output convention exact: this function is applied to ``u*`` on the way
    out of `solve()`, so a constrained node returns 0 to the last bit rather than to the KSP's
    tolerance.

    The blend runs first so a node that is both capacity-constrained and a file SDBC node keeps the
    file's prescribed value, which is the physical order: the file's boundary condition is a
    statement about the real domain.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        node_constraint: The capacity constraint weight per node, or None.

    Returns:
        The velocity with the constraints applied.
    """
    # The constraint weight is per-state, and this is its second read site: `fo_residual` overrides
    # it at its own `node_w(grid, node_constraint)`, and this one must take the same override or it
    # reads the captured grid, invisible while every consumer recompiles per state and wrong the
    # moment one compiled sweep serves more than one state. An override that reaches one call site
    # is not threaded.
    ncw = node_w(grid, node_constraint)
    if ncw is not None:
        u = (1.0 - ncw)[:, None] * jnp.asarray(u)
    comps = tuple(grid.dirichlet_comps)
    if grid.dirichlet_nodes.size and comps:
        pres = (
            jnp.zeros((grid.dirichlet_nodes.size, 2))
            if dirichlet_values is None
            else jnp.asarray(dirichlet_values)
        )
        for c in comps:
            u = u.at[jnp.asarray(grid.dirichlet_nodes), c].set(pres[:, c])
    return u


def flow_factor_el(
    grid: FOGrid,
    fields: dict,
    xc: jax.Array,
    s_n: jax.Array,
    conn: "jax.Array | None",
    *,
    qmeas: jax.Array | None = None,
    s_el: jax.Array | None = None,
) -> jax.Array:
    """Per-element Glen flow factor.

    u-independent, so it is computed once outside the element kernel and the Jacobian never
    differentiates it.

    ``qmeas`` is the retained QP measure ``w |det J|`` per element (exactly the ``wdet`` this
    function otherwise rebuilds from ``xc``) and ``s_el`` the element surface already gathered; the
    adjoint's sweep passes both so the pressure-corrected temperature's ``z̄`` (the measure-weighted
    QP mean) is evaluated and pulled back from the table inside the element block. Python branches:
    the residual's own call emits the graph it always emitted.

    Args:
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        xc: The elements' node coordinates.
        s_n: The surface per node.
        conn: The element connectivity, or None where ``s_el`` is given.
        qmeas: The retained QP measure, or None to rebuild it.
        s_el: The elements' nodal surface, or None to gather it.

    Returns:
        The flow factor per element.
    """
    n = grid.n_glen
    flow_rate_scaling = _SPY * 1000.0 ** (n + 1)
    if grid.flow_rate_type != "temperature":
        ffac = _rheology.glen_flow_factor(grid.a_si, n=n, rate_scaling=flow_rate_scaling)
        return jnp.full((xc.shape[0],), ffac)

    # PB1982 P0 flow rate over the pressure-corrected temperature.
    # s̄: barycenter value of the nodal surface = 6-node mean (wedge C1
    # basis at the reference barycenter). z̄: 'Cell Average' of the QP z
    # coordinate = measure-weighted QP mean — not the node mean on
    # irregular columns (StokesFOBase.hpp:777 vs :1036).
    def rate(t_star: "jax.Array") -> "jax.Array":
        return _rheology.paterson_budd_flow_rate_albany(
            t_star, own_domain=grid.flow_rate_branches == "own_domain"
        )

    if grid.depth_integrated:
        # Per quadrature point (`Use P0 Temperature` false, the interface's default for the model,
        # Interface.cpp:743): `temperature_el` is (n_elements, n_qp), the MALI layer's at each
        # point, and Albany corrects it there, `min(T + coeff (s - z), T_melt)`
        # (PressureCorrectedTemperature_Def.hpp:68) with s the surface interpolated by the solution
        # basis and z the map's coordinate at the point
        _qw, nb_sol, _dnb, nb_map, _dnb_map = DI_RULE
        s_q = jnp.einsum("qn,en->eq", jnp.asarray(nb_sol), s_n[conn] if s_el is None else s_el)
        z_q = jnp.einsum("qn,en->eq", jnp.asarray(nb_map), xc[..., 2])
        t_star = _rheology.pressure_corrected_temperature_albany(
            fields["temperature_el"],
            s_q - z_q,
            clausius=grid.clausius,
            rho_ice=grid.rho_ice,
            gravity=_G,
            melting_t=grid.melting_t,
        )
        return _rheology.glen_flow_factor(rate(t_star), n=n, rate_scaling=flow_rate_scaling)
    qw, nb, dnb = VOLUME_RULES[grid.cub_vert_deg]
    if qmeas is None:
        jac = jnp.einsum("qni,enj->eqij", jnp.asarray(dnb), xc)
        det = det3(jac)
    s_bar = jnp.mean(s_n[conn] if s_el is None else s_el, axis=1)
    wdet = jnp.asarray(qw)[None, :] * jnp.abs(det) if qmeas is None else qmeas
    z_q = jnp.einsum("qn,en->eq", jnp.asarray(nb), xc[..., 2])
    # Guard the denominator. This fires only on the temperature-based branch, which is why the
    # uniform-A bundles cannot see it. A padded wedge extrudes to zero height, so the measure sums
    # to exactly 0 and this cell-average divide returns NaN; the NaN would then flow through the
    # flow factor into the element kernel, where the capacity weight cannot kill it because
    # `0 * NaN` is NaN. Real elements have a positive measure, so `where` returns them untouched and
    # the guard is bitwise by construction.
    wsum = wdet.sum(1)
    if grid.elem_weight is not None:
        wsum = jnp.where(wsum == 0.0, 1.0, wsum)
    z_bar = (wdet * z_q).sum(1) / wsum
    t_star = _rheology.pressure_corrected_temperature_albany(
        fields["temperature_el"],
        s_bar - z_bar,
        clausius=grid.clausius,
        rho_ice=grid.rho_ice,
        gravity=_G,
        melting_t=grid.melting_t,
    )
    return _rheology.glen_flow_factor(rate(t_star), n=n, rate_scaling=flow_rate_scaling)


#: Elements per block in :func:`fo_dissipation_elements`: the clamp on the block
#: `dissipation_block` derives from `DISSIPATION_PEAK_BYTES`. The kernel always runs blocked
#: (`map_elements`), so the peak is one block's worth at every mesh size and every rank count.
#:
#: A threshold that runs small inputs unblocked cannot separate the staged bundles from a
#: partitioned run: both sit in the same range of element counts, which moves with rank count and
#: mesh. Unblocked, the flow factor's (n_elems, n_qp, 3, 3) array alone can exhaust a rank's memory.
#:
#: A constant number of elements does not bound a peak, and this knob's job is bounding a peak:
#: `n_qp` is deck-dependent (12 at degree 3, 16 at 4, 80 at 8), so the same element count is an
#: order apart in bytes across decks. The block is therefore derived from a byte budget and clamped
#: here. This is not a bytes reformulation of `ELEM_BLOCK`, whose criterion is the wall, for which
#: neither elements nor bytes is the invariant; this knob's criterion is the peak, and a peak is
#: bytes.
#:
#: The clamp keeps the staged bundles bitwise: `lax.map`'s block changes how XLA fuses
#: `sum(w*f)/sum(w)`, a declared behaviour change at ~1 ulp, and at n_qp 12 and 16 the byte budget
#: yields more than the clamp, so those decks keep block 20,000; only degree 8 moves.
DISSIPATION_BLOCK = 20_000

#: The per-call transient the heating export may hold, and the quantity the block is derived from.
#: 128 MB keeps the dissipation's transient near the Jacobian blocks' at n_qp 80 rather than several
#: times it: past that point the peak is the SNES's and shrinking this buys nothing.
#:
#: The budget is not a trade: blocked against a plain `vmap` is less memory for more wall, but
#: across block sizes the wall falls as the block shrinks, so narrowing this budget returns memory
#: and wall until the fixed per-call overheads take over. The heating export runs once per solve,
#: outside the SNES. `JAXMALI_FO_DISS_PEAK_MB` overrides the budget.
DISSIPATION_PEAK_BYTES: int = (
    int(_os.environ["JAXMALI_FO_DISS_PEAK_MB"]) * 1_000_000
    if _os.environ.get("JAXMALI_FO_DISS_PEAK_MB")
    else 128_000_000
)

DISSIPATION_BYTES_PER_ELEM_QP = 275


def dissipation_block(n_qp: int) -> int:
    """The heating export's `lax.map` block.

    The smaller of `DISSIPATION_BLOCK` (the clamp, which keeps every staged deck bitwise) and the
    element count that fits `DISSIPATION_PEAK_BYTES` at this deck's quadrature order.

    Args:
        n_qp: The quadrature point count.

    Returns:
        The block.
    """
    return max(
        1,
        min(DISSIPATION_BLOCK, DISSIPATION_PEAK_BYTES // (n_qp * DISSIPATION_BYTES_PER_ELEM_QP)),
    )


def fo_dissipation_elements(
    u: jax.Array,
    grid: FOGrid,
    fields: dict,
    dirichlet_values: jax.Array | None = None,
    coords: jax.Array | np.ndarray | None = None,
    geometry: tuple | None = None,
    elem_weight: jax.Array | None = None,
    node_constraint: jax.Array | None = None,
    remat: bool = False,
) -> jax.Array:
    """Albany's ``dissipation_heat`` per element: ``(n_elems,)``, traced.

    ``remat`` checkpoints the block body for reverse mode: :func:`map_elements`' setting, and the
    thermal pullback's alone: the forward export keeps ``remat=False`` and its graph, so every
    banked heating digest is untouched. A Python branch, exactly as :func:`fo_residual`'s.

    The chain is Albany's, read not inferred:

    * ``LandIce_Dissipation_Def.hpp:44``: ``diss(cell,qp) = (1/scyr)·4·mu·eps_sq`` at every
      quadrature point. The law is :func:`parameterizations.rheology.viscous_dissipation`; ``mu``
      and ``eps_sq`` come from :func:`qp_strain_and_viscosity`, the same helper the momentum
      residual uses, so the heating cannot disagree with the momentum balance about the state it was
      evaluated at.
    * ``LandIce_StokesFOBase.hpp:1331``: ``constructCellAverageEvaluator`` on the QP field, i.e.
      ``PHAL_P0Interpolation``'s ``CellAverage``, whose kernel
      (``PHAL_P0Interpolation_Def.hpp:188-210``) is the weight-normalised average
      ``sum_q w_q·f_q / sum_q w_q`` with ``w`` the weighted measure ``qw·|det J|``: exactly
      ``qp_geometry``'s second return.

    Element = ``layer·n_triangles + triangle`` (``FemGrid``'s own order), so a reshape gives the
    per-(layer, MPAS-vertex) field the interface exports as ``dissipationHeatOnPrisms``
    (``Interface.cpp:538-541``). The vertex -> cell map and the ``/(rho_ice·cp_ice)`` conversion are
    the consumer's (``mpas_li_setup.F:536-543`` and ``mpas_li_velocity_external.F:626-628``) and
    live with it, not here.

    ``u`` is (n_nodes, 2) m/yr on the grid's node ordering; the SDBC overwrite is applied first
    exactly as :func:`fo_residual` does, because the dissipation at a constrained element is a
    function of the prescribed velocity there.

    ``geometry`` is ``(grad, qmeas)`` for this grid's elements already computed:
    :func:`fo_residual`'s argument, with :func:`fo_residual`'s contract: ``None`` computes it inside
    the mapped body and emits the graph this function always emitted, so an unsupplied call is
    graph-identical rather than merely value-identical. Supplied, the export reuses the table
    `FOSolveContext.geom` holds resident instead of recomputing `qp_geometry` in every block,
    about a third of this kernel's wall and transient; a declared behaviour change at ~1e-16
    relative (the fusion class), not motion.

    Smaller blocks are faster here: the cost of blocking is against a plain `vmap`, not across block
    sizes, which is why `DISSIPATION_BLOCK`'s clamp is not a trade.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        coords: The node coordinates, or None for the grid's.
        geometry: The per-state QP geometry table ``(grad, qmeas)``, or None to recompute it.
        elem_weight: The capacity weight per element, or None.
        node_constraint: The capacity constraint weight per node, or None.
        remat: Whether the block body is checkpointed for reverse mode.

    Returns:
        The heating per element.
    """
    n = grid.n_glen
    ff = 10.0 ** (-10.0 * grid.homotopy)
    # The capacity constraint is a traced argument too. `apply_dirichlet` blends
    # `u_eff = (1 - w)*u` with `w` the per-node capacity weight, and it falls back to
    # `grid.node_constraint` when none is passed, correct only while the caller hands a grid rebuilt
    # at the current state. `fo_residual` passes it; so must this, or a frozen `closure_grid`
    # leaves nodes that became capacity-constrained after construction at their full velocity in the
    # dissipation.
    #
    # The third consumer, `fo_basal_friction_flux_nodes`, does not take it, deliberately: it is only
    # ever handed the live grid (`heating_from_nodes` passes `grid`, not the closure), so a
    # parameter nobody passes would be speculative surface. It is named because a weight applied in
    # three of four places is a silent physics change on the fourth (`elem_w`'s docstring).
    u = apply_dirichlet(
        jnp.asarray(u, dtype=jnp.float64), grid, dirichlet_values, node_constraint=node_constraint
    )
    conn = jnp.asarray(grid.conn)
    coords = jnp.asarray(grid.coords if coords is None else coords)
    s_n = jnp.asarray(fields["surface"])
    qw, nb, dnb, _nb_map, dnb_map = volume_rule(grid)
    xc = coords[conn]
    stiff_log_n = jnp.asarray(fields["stiffness_log"])

    def one(
        ue: "jax.Array",
        xe: "jax.Array",
        fe: "jax.Array",
        ke: "jax.Array",
        geom: tuple | None = None,
    ) -> "jax.Array":
        grad, qmeas = (
            geom
            if geom is not None
            else qp_geometry(
                xe,
                jnp.asarray(qw),
                jnp.asarray(dnb),
                guard_degenerate=grid.elem_weight is not None,
                dnb_map=None if dnb_map is None else jnp.asarray(dnb_map),
            )
        )
        _ugrad, eps_sq, mu_visc = qp_strain_and_viscosity(ue, grad, fe, ke, jnp.asarray(nb), n, ff)
        diss_qp = _rheology.viscous_dissipation(mu_visc, eps_sq, seconds_per_year=_SPY)
        return jnp.sum(qmeas * diss_qp) / jnp.sum(qmeas)

    # Always blocked, and there is no second branch.
    #
    # Why blocking exists at all: `jax.vmap(one)` materialises `grad` and `eps_sq` for every element
    # x quadrature point at once, which exhausts a rank's memory on a continental mesh. `lax.map`'s
    # scanned blocks run the same vmap over a sequence of blocks, so the peak is one block's worth
    # and the graph stays one block wide instead of unrolling, which is what a Python chunk loop
    # would do inside the coupled process's trace.
    #
    # The flow factor is computed inside the block, and that, not the block size, is what bounds the
    # peak: the allocation that matters is `jac = einsum("qni,enj->eqij", dnb, xc)`, (n_elems, n_qp,
    # 3, 3), over every element at once, which at n_qp = 80 dominates the kernel.
    #
    # The same function is reused, not restated. `flow_factor_el` is elementwise arithmetic behind
    # an element-axis signature, so calling it on singleton axes inside the mapped body gives the
    # identical formula with no second copy to drift: `temperature_el` becomes `te[None]`, `xc`
    # becomes `xe[None]`, and `s_n[conn]` is reproduced by handing it this element's own six surface
    # values with the identity row `_row`. `lax.map` then vmaps the whole thing to the block, so the
    # einsum is (batch, n_qp, 3, 3).
    n_elems = int(jnp.shape(conn)[0])
    _row = jnp.arange(jnp.shape(conn)[1])
    t_el = (
        jnp.asarray(fields["temperature_el"])
        if grid.flow_rate_type == "temperature"
        else jnp.zeros((n_elems,))
    )
    s_e = jnp.asarray(s_n)[conn]

    def one_batched(
        ue: "jax.Array",
        xe: "jax.Array",
        ke: "jax.Array",
        te: "jax.Array",
        se: "jax.Array",
        *geom: "jax.Array",
    ) -> "jax.Array":
        fe = flow_factor_el(grid, {**fields, "temperature_el": te[None]}, xe[None], se, _row[None])[
            0
        ]
        return one(ue, xe, fe, ke, geom=(geom if geom else None))

    # `map_elements`, not `jax.lax.map(batch_size=)`: the slice-free spelling the residual and the
    # Jacobian take. Its prize is small here (this kernel's output is one double per element, so the
    # prefix-slice copy `lax.map` materialises is small and the wall unchanged) and it is bitwise
    # identical; taken because it is free and because one element-mapping spelling in this file is
    # one place to fix the next such find.
    xs = (u[conn], xc, stiff_log_n[conn], t_el, s_e)
    if geometry is not None:
        xs = (*xs, *geometry)
    # `pin=False`: the block is the memory budget's, not the element block, and every thermal bank
    # is this arithmetic at it; pinned, a budget block that neither divides 32 nor is a multiple of
    # it would be refused
    diss = map_elements(
        one_batched,
        xs,
        max(1, min(dissipation_block(int(np.asarray(qw).shape[0])), n_elems)),
        remat=remat,
        pin=False,
    )
    # The capacity weight: a prism absent from the culled mesh exports dissipationHeatOnPrisms = 0
    # in MALI (the field is initialised to zero and only existing prisms write it), so a padded
    # element must contribute exactly 0: the weight multiply, 1.0 on real elements (bitwise) and the
    # ramp's own fraction under the variant, exactly as the residual's volume term carries it. The
    # capacity weight is a traced argument, exactly as `fo_residual`'s is, and it is not a
    # convenience. `elem_w(grid, None)` reads the weight off the grid, which is correct only while
    # the caller hands this function a grid rebuilt at the current state. Handed
    # `FOSolveContext.closure_grid` (the grid the compiled kernels closed over, frozen at
    # construction), a weight read off it would freeze too: padded elements that had left the ice at
    # a later state would keep the construction state's weight and contribute their un-zeroed
    # dissipation to the thermal solve. A closed-over array freezes at the first state under a fixed
    # capacity, which is why `ew`/`nc`/`lw`/`ln` and the QP geometry are all traced arguments to the
    # residual and the Jacobian.
    ew = elem_w(grid, elem_weight)
    if ew is not None:
        diss = diss * ew
    return diss


def fo_dissipation_u_cotangent(
    u: jax.Array,
    grid: FOGrid,
    diss_bar: jax.Array,
    geometry: tuple,
    state: tuple,
    *,
    dirichlet_values: jax.Array | None = None,
    coords: jax.Array | None = None,
    elem_weight: jax.Array | None = None,
    node_constraint: jax.Array | None = None,
    elem_block: int | None = ELEM_BLOCK,
    owned_mask: jax.Array | None = None,
) -> jax.Array:
    """The velocity part of the dissipation's transpose.

    ``(∂diss/∂u)ᵀ diss_bar``: the velocity part of :func:`fo_dissipation_elements`' transpose, as
    a contraction over the retained linearization state. ``(n_nodes, 2)``, traced.

    The split, and why this function holds only half of the transpose. The element dissipation is
    ``(4/scyr)·μ·ε²`` averaged over the quadrature points at the same ``(u*, θ)`` the momentum
    residual was linearised at, so its cotangent lands on the slots the adjoint's sweep already
    seeds from ``λ`` (``μ̄``, ``ε̄²``, ``q̄meas``), and its θ-pullback (the flow factor, the
    stiffness, the geometry) is step 6 of :func:`fo_residual_cotangent`, linear in those slots: it
    rides the sweep's traversal through ``diss_bar=`` there. What the sweep never forms is the
    u-part (``u`` is not a θ), and the transpose solve needs it before ``λ`` exists (it is part of
    the solve's right-hand side). So this is that part alone:

        ε̄²_q = w_q·c·μ_q + (w_q·c·ε²_q)·∂μ/∂ε²|_q ,   w_q = (d̄·ew / Σ qm)·qm
        ∇ū  = (∂ε²/∂∇u)ᵀ ε̄²        (`jax.vjp` of `effective_strain`, per QP)
        ū_e = Σ_q ∇ū_q · grad_q      (the transpose of `strain_rates`' contraction)

    then the scatter to nodes, the SDBC rows zeroed and the capacity blend's ``(1 − w)``, exactly as
    :func:`fo_residual_cotangent` transposes its linear tail. No law is evaluated (``μ`` and
    ``∂μ/∂ε²`` are the fill's), no geometry is rebuilt (``grad`` and ``qmeas`` are the install's),
    no tape: an order of magnitude faster and smaller than a `jax.vjp(remat=True)` kernel.

    ``geometry`` and ``state`` are the tables of exactly ``grid``'s elements, traced arguments;
    ``diss_bar`` is per element of ``grid`` (unweighted: the capacity weight is applied here,
    because the export multiplies its output by it).

    ``owned_mask`` is the ownership indicator over ``grid``'s elements when ``grid`` is a rank's
    local cover rather than its owned subset: a non-owned element's seed is multiplied by 0.0 and it
    contributes an exact zero to every node it touches (``x + 0.0`` is ``x`` and ``+0.0 + (−0.0)``
    is ``+0.0``), so the scatter's result is bitwise the owned-subset kernel's on the same reduction
    order (the owned elements keep their relative order; the zeros are interleaved). What it removes
    is the per-call copy of the tables to owned rows. ``None`` is the unmasked graph, and the serial
    path passes ``None``.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        diss_bar: The dissipation's cotangent per element of ``grid``.
        geometry: The per-state QP geometry table ``(grad, qmeas)``.
        state: The retained linearization state ``(mu, dmu_dA, dmu_deps, dmu_dk)``.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        coords: The node coordinates, or None for the grid's.
        elem_weight: The capacity weight per element, or None.
        node_constraint: The capacity constraint weight per node, or None.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.
        owned_mask: The ownership indicator per element of ``grid``, or None.

    Returns:
        The velocity cotangent, ``(n_nodes, 2)``.
    """
    u_raw = jnp.asarray(u, dtype=jnp.float64)
    ncw = node_w(grid, node_constraint)
    u_eff = apply_dirichlet(u_raw, grid, dirichlet_values, node_constraint=node_constraint)
    comps = tuple(grid.dirichlet_comps)
    conn = jnp.asarray(grid.conn)
    n_nodes = int(jnp.asarray(grid.coords if coords is None else coords).shape[0])
    g_tab, qm_tab = geometry
    mu_tab, _la_tab, le_tab, _lk_tab = state
    ew = elem_w(grid, elem_weight)
    c = 4.0 / _SPY
    d_bar_w = jnp.asarray(diss_bar, dtype=jnp.float64)
    if ew is not None:
        d_bar_w = d_bar_w * ew
    if owned_mask is not None:
        d_bar_w = d_bar_w * jnp.asarray(owned_mask, dtype=jnp.float64)

    def one_block(
        ue: "jax.Array",
        g: "jax.Array",
        qm: "jax.Array",
        mu: "jax.Array",
        l_e: "jax.Array",
        dbe: "jax.Array",
    ) -> "jax.Array":
        ugrad0 = jax.vmap(strain_rates)(ue, g)
        eps0 = jax.vmap(effective_strain)(ugrad0)
        w_q = (dbe / jnp.sum(qm, axis=-1))[:, None] * qm
        eps_bar = w_q * c * mu + (w_q * c * eps0) * l_e
        ug_bar = jax.vmap(lambda ug0, eb: jax.vjp(effective_strain, ug0)[1](eb)[0])(ugrad0, eps_bar)
        return jnp.einsum("bqcd,bqnd->bnc", ug_bar, g)

    u_el_bar = map_elements(
        one_block,
        (u_eff[conn], g_tab, qm_tab, mu_tab, le_tab, d_bar_w),
        elem_block,
        batched=True,
    )
    u_bar = jax.ops.segment_sum(u_el_bar.reshape((-1, 2)), conn.ravel(), n_nodes)
    if grid.dirichlet_nodes.size and comps:
        for cc in comps:
            u_bar = u_bar.at[jnp.asarray(grid.dirichlet_nodes), cc].set(0.0)
    if ncw is not None:
        u_bar = (1.0 - ncw)[:, None] * u_bar
    return u_bar


def _fo_dissipation_tangent(
    u: jax.Array,
    grid: FOGrid,
    u_dot: jax.Array,
    fields: dict,
    fields_dot: dict,
    geometry: tuple,
    state: tuple,
    *,
    dirichlet_values: jax.Array | None = None,
    coords: jax.Array | None = None,
    coords_dot: jax.Array | None = None,
    elem_weight: jax.Array | None = None,
    elem_weight_dot: jax.Array | None = None,
    node_constraint: jax.Array | None = None,
    elem_block: int | None = ELEM_BLOCK,
) -> jax.Array:
    """The dissipation's tangent along a direction.

    ``d/deps[diss]`` along ``(du, d(fields, coords, elem_weight))``: the forward twin of
    :func:`fo_dissipation_u_cotangent`, as a contraction over the retained linearization state.
    ``(n_elems,)``, traced.

    The mirror, term by term, of the cotangent kernel above and of :func:`fo_residual_tangent` one
    export over, and it carries both halves at once, which the transpose does not:

    * the geometry's tangent in closed form from the retained table (:func:`geometry_tangent`),
      never a rebuild;
    * ``d(ugrad) = strain(du, G) + strain(u, dG)``: ``u`` moves here, unlike
      :func:`fo_residual_tangent`, whose ``u`` is fixed because its output is the tangent-linear's
      right-hand side;
    * ``dmu = mu_A dA + mu_eps deps^2 + mu_k dk`` from ``S``, the law not re-evaluated, with the
      flow factor's own jvp on a thermal deck;
    * the cell average ``sum_q qm f_q / sum_q qm`` differentiated in both the integrand and the
      measure: the quotient rule written out, because the measure's tangent is what carries the
      geometry's motion into the export;
    * the capacity weight last, as the forward multiplies it, with its own tangent under the
      variant.

    Why both halves. The transpose splits: the u-part is the transpose solve's right-hand side and
    the theta-part rides the adjoint's sweep, linear in the slots that sweep already seeds. Forward
    mode has no sweep to ride (the tangent-linear's own kernel contracts ``dF/dtheta``, a different
    quantity), so ``du`` and ``dtheta`` enter one directional derivative of one function here.

    ``fields_dot`` may omit a key (a zero tangent); ``coords_dot`` and ``elem_weight_dot`` ``None``
    mean zero and skip their terms, a Python branch, so a caller with no variant weights emits no
    dead work. Held to ``jax.jvp`` of :func:`fo_dissipation_of_theta` by a cross-implementation row,
    exactly as :func:`fo_residual_tangent` is held to the residual closure's.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        u_dot: The velocity's direction.
        fields: The FO fields in MALI's names.
        fields_dot: The fields' direction.
        geometry: The per-state QP geometry table ``(grad, qmeas)``.
        state: The retained linearization state ``(mu, dmu_dA, dmu_deps, dmu_dk)``.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        coords: The node coordinates, or None for the grid's.
        coords_dot: The coordinates' direction, or None.
        elem_weight: The capacity weight per element, or None.
        elem_weight_dot: The element weight's direction, or None.
        node_constraint: The capacity constraint weight per node, or None.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.

    Returns:
        The dissipation's tangent per element.
    """
    u_eff = apply_dirichlet(
        jnp.asarray(u, dtype=jnp.float64), grid, dirichlet_values, node_constraint=node_constraint
    )
    # the SDBC values are prescribed, so their tangent is zero and the blend's is
    # `(1 - w) du` with the constrained rows zeroed — this function, at zero
    # prescribed values, rather than a second spelling of the same two lines
    du_eff = apply_dirichlet(
        jnp.asarray(u_dot, dtype=jnp.float64), grid, None, node_constraint=node_constraint
    )
    conn = jnp.asarray(grid.conn)
    coords = jnp.asarray(grid.coords if coords is None else coords)
    coords_dot = (
        jnp.zeros_like(coords) if coords_dot is None else jnp.asarray(coords_dot, jnp.float64)
    )

    def fdot(key: str) -> jax.Array:
        v = fields_dot.get(key)
        return jnp.zeros_like(jnp.asarray(fields[key])) if v is None else jnp.asarray(v)

    s_n, s_d = jnp.asarray(fields["surface"]), fdot("surface")
    k_n, k_d = jnp.asarray(fields["stiffness_log"]), fdot("stiffness_log")
    _qw, nb, _dnb = layered_rule(grid)
    nbj = jnp.asarray(nb)
    thermal = grid.flow_rate_type == "temperature"
    n_elems = int(conn.shape[0])
    te = jnp.asarray(fields["temperature_el"]) if thermal else jnp.zeros((n_elems,))
    te_d = fdot("temperature_el") if thermal else jnp.zeros((n_elems,))
    g_tab, qm_tab = geometry
    mu_tab, la_tab, le_tab, lk_tab = state
    c = 4.0 / _SPY

    def one_block(
        ue: "jax.Array",
        ue_d: "jax.Array",
        xe: "jax.Array",
        xe_d: "jax.Array",
        g: "jax.Array",
        qm: "jax.Array",
        mu: "jax.Array",
        l_a: "jax.Array",
        l_e: "jax.Array",
        l_k: "jax.Array",
        se: "jax.Array",
        se_d: "jax.Array",
        tee: "jax.Array",
        tee_d: "jax.Array",
        ke: "jax.Array",
        ke_d: "jax.Array",
    ) -> "tuple[jax.Array, jax.Array]":
        g_d, qm_d = jax.vmap(geometry_tangent)(g, qm, xe_d)
        ugrad0 = jax.vmap(strain_rates)(ue, g)
        ugrad_d = jax.vmap(strain_rates)(ue_d, g) + jax.vmap(strain_rates)(ue, g_d)
        eps0 = jax.vmap(effective_strain)(ugrad0)
        eps_d = jax.vmap(lambda a, b: jax.jvp(effective_strain, (a,), (b,))[1])(ugrad0, ugrad_d)
        kq_d = jnp.einsum("bn,qn->bq", ke_d, nbj)
        mu_d = l_e * eps_d + l_k * kq_d
        if thermal:
            _, a_d = jax.jvp(
                lambda t_, x_, s_, q_: flow_factor_el(
                    grid, {"temperature_el": t_}, x_, s_, None, qmeas=q_, s_el=s_
                ),
                (tee, xe, se, qm),
                (tee_d, xe_d, se_d, qm_d),
            )
            mu_d = mu_d + l_a * a_d[:, None]
        f0 = c * mu * eps0
        f_d = c * (mu_d * eps0 + mu * eps_d)
        den = jnp.sum(qm, axis=-1)
        d0 = jnp.sum(qm * f0, axis=-1) / den
        d_d = (jnp.sum(qm_d * f0 + qm * f_d, axis=-1) - d0 * jnp.sum(qm_d, axis=-1)) / den
        return d0, d_d

    d0, d_dot = map_elements(
        one_block,
        (
            u_eff[conn],
            du_eff[conn],
            coords[conn],
            coords_dot[conn],
            g_tab,
            qm_tab,
            mu_tab,
            la_tab,
            le_tab,
            lk_tab,
            s_n[conn],
            s_d[conn],
            te,
            te_d,
            k_n[conn],
            k_d[conn],
        ),
        elem_block,
        batched=True,
    )
    ew = elem_w(grid, elem_weight)
    out = d_dot if ew is None else d_dot * ew
    if elem_weight_dot is not None:
        out = out + d0 * jnp.asarray(elem_weight_dot, jnp.float64)
    return out


def fo_dissipation_tangent_of_theta(
    static: "FOStatic",
    grid: FOGrid,
    fg: "FemGrid | FOSweepFem",
    live: tuple,
    names: tuple,
    *,
    lateral_traced: bool = False,
    elem_select: "np.ndarray | None" = None,
    lateral_select: "np.ndarray | None" = None,
    n_elems_full: "int | None" = None,
    elem_block: int | None = ELEM_BLOCK,
    fold_nodes: "int | None" = None,
) -> "Callable[..., jax.Array]":
    """The thermal tangent's kernel.

    ``(u*, du, masks, geometry, state, theta, dtheta) -> d/deps[diss]`` on ``grid``'s elements:
    :func:`_fo_dissipation_tangent` over the retained tables, pushed forward through the theta-state
    map's own ``jax.jvp``. The exact analogue of :func:`fo_residual_tangent_of_theta`, and the same
    ``live`` / ``names`` and partition conventions.

    No ownership mask: the output is per element and each element is computed by exactly one rank,
    so the caller selects its owned rows and the reassembly is an insert
    (:func:`fo_dissipation_elements`' own reduction), not the sweep's add.

    Args:
        static: The FO head's static: the structure the construction found.
        grid: The FO grid.
        fg: The FEM grid's structure.
        live: The theta entries that are live (not None).
        names: The theta entries' field names.
        lateral_traced: Whether the lateral weight is recomputed in the graph.
        elem_select: The rank's elements in the full numbering, or None for every element.
        lateral_select: The rank's lateral sides in the full numbering, or None for every side.
        n_elems_full: The mesh's element count, or None for the grid's.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.
        fold_nodes: The mesh's node count when ``fg`` is a compact worker's cover, or None.

    Returns:
        The kernel.
    """
    state_of_theta = theta_state(
        static,
        grid,
        fg,
        live,
        names,
        lateral_traced=lateral_traced,
        elem_select=elem_select,
        lateral_select=lateral_select,
        n_elems_full=n_elems_full,
        fold_nodes=fold_nodes,
    )
    ramp_on, _lat_on = state_of_theta.weights_of_theta

    def tangent_of_theta(
        u_s: "jax.Array",
        u_dot: "jax.Array",
        cell_m_: "np.ndarray",
        sel_: "FemGeometrySelection | None",
        lat_: tuple | None,
        geom: tuple,
        state: tuple,
        primals: "tuple[jax.Array, jax.Array, jax.Array]",
        tangents: "tuple[jax.Array, jax.Array, jax.Array]",
    ) -> "jax.Array":
        (ff, coords, ew, _lw), (ff_d, coords_d, ew_d, _lw_d), aux = jax.jvp(
            lambda *la: state_of_theta(cell_m_, sel_, lat_, *la),
            tuple(primals),
            tuple(tangents),
            has_aux=True,
        )
        dv, _lat_nodes, nc_traced, _lat_valid, _lat_owned = aux
        return _fo_dissipation_tangent(
            u_s,
            grid,
            u_dot,
            ff,
            ff_d,
            geom,
            state,
            dirichlet_values=dv,
            coords=coords,
            coords_dot=coords_d,
            elem_weight=ew,
            elem_weight_dot=(ew_d if (ramp_on and ew_d is not None) else None),
            node_constraint=nc_traced,
            elem_block=elem_block,
        )

    return tangent_of_theta


# Albany LandIce works in kPa, and this is the factor that says so. The interface converts MPAS's A
# "from [k^-1 kPa^-n yr^-1] to [Pa^-n s^-1]" (Interface.cpp:812-816) and ViscosityFO_Def.hpp:69
# scales back internally, so every stress-dimensioned quantity in this kernel, including the basal
# traction coefficient beta, carries kPa. FO reproduces Albany's residual entry-by-entry, so it
# inherits that unit system by construction; anything leaving for an SI consumer must convert.
# Without this factor the basal friction flux reads exactly 1/1000 of MALI's own basalFrictionFlux,
# same mantissa.
ALBANY_STRESS_UNIT_PA = 1000.0


def fo_basal_beta_nodes(
    u: jax.Array,
    grid: FOGrid,
    fields: dict,
    basal_nodes: np.ndarray,
    *,
    dirichlet_values: jax.Array | None = None,
) -> tuple:
    """Albany's nodal basal traction coefficient.

    Albany's nodal basal traction coefficient at ``basal_nodes``, MALI's ``betaSolve`` before its
    units (``Interface_velocity_solver.cpp:1352-1361``, kPa-based here), with the squared sliding
    speed and the nodes' thickness and bed it was evaluated at: ``(beta, u_sq, h_b, b_b)``. The
    front half of :func:`fo_basal_friction_flux_nodes`, so the friction flux and the ``betaSolve``
    MALI writes are one evaluation.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        basal_nodes: The basal nodes.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.

    Returns:
        ``(beta, u_sq, h_b, b_b)``.
    """
    u = apply_dirichlet(jnp.asarray(u, dtype=jnp.float64), grid, dirichlet_values)
    nb = jnp.asarray(basal_nodes)
    h_b = jnp.asarray(fields["thickness"])[nb]
    b_b = jnp.asarray(fields["bed"])[nb]
    if grid.n_eff_type == "hydrostatic":
        n_eff = _hydrology.hydrostatic_effective_pressure(
            h_b, b_b, rho_ice=grid.rho_ice, rho_ocean=grid.rho_ocean, gravity=_G
        )
    elif grid.zero_n_floating_nodes:
        # Albany's nodal branch of the same option (the `betaSolve` MALI exports,
        # LandIce_BasalFrictionCoefficient_Def.hpp:525-529, :539-543): N = 1 (constant) or the
        # field's own value on a grounded node, 0 elsewhere, the ice-free ocean included
        grounded = (grid.rho_ice * h_b + grid.rho_ocean * b_b > 0.0).astype(h_b.dtype)
        n_eff = (
            grounded
            if grid.n_eff_type == "constant"
            else grounded * jnp.asarray(fields["n_eff"])[nb]
        )
    else:
        n_eff = jnp.asarray(fields["n_eff"])[nb]
    u_sq = u[nb, 0] ** 2 + u[nb, 1] ** 2
    beta = _friction.power_law_beta(
        jnp.asarray(fields["mu"])[nb],
        n_eff,
        u_sq,
        power=grid.basal_power,
        u_norm_reg=grid.u_norm_reg,
    )
    return beta, u_sq, h_b, b_b


def fo_basal_friction_flux_nodes(
    u: jax.Array,
    grid: FOGrid,
    fields: dict,
    basal_nodes: np.ndarray,
    *,
    sea_level: float,
    dirichlet_values: jax.Array | None = None,
) -> jax.Array:
    """MALI's ``basalFrictionFlux`` at the basal nodes: ``W m^-2``, traced.

    ``q_b = beta · |u_b|^2`` (``li_basal_friction``; MALI writes the chain as
    ``betaSolve · basalSpeed_m_s^2 · scyr``, which is the same product with the two ``scyr`` factors
    collected). The law is :func:`parameterizations.friction.basal_friction_heat_flux`; this
    evaluates it.

    Two conventions, both settled by measurement, because each is worth exactly a factor the other
    cannot reveal:

    1. Beta is evaluated at the basal node, not at basal quadrature points. MALI's ``betaSolve`` is
       what the interface exports, and that export is a nodal field read off the side-set nodes
       (``Interface.cpp:516-521``, ``betaData[ib] = betaVal[0]``). A node is an MPAS cell centre, so
       the nodal evaluation lands on cells with no interpolation.
    2. The grounded gate is the nodal flotation boolean, not the GLP area fraction, and at a node
       that is forced rather than chosen, because flotation at a point is boolean; the area fraction
       is a property of an element. The gate does real work: ungated, the flux's support is several
       times MALI's; gated, it is identical.

    ``ALBANY_STRESS_UNIT_PA`` is the third factor and the one a physics reading would miss
    entirely: beta is kPa-based here, MALI's is Pa-based.

    ``sea_level`` is required rather than defaulted: it comes from ``config_sea_level`` on
    ``FOStatic`` and a silent 0.0 would be a config value invented at the point of use, which is the
    one thing the config rule forbids.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        basal_nodes: The basal nodes.
        sea_level: The sea level [m].
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.

    Returns:
        The flux per basal node [W m^-2].
    """
    beta, u_sq, h_b, b_b = fo_basal_beta_nodes(
        u, grid, fields, basal_nodes, dirichlet_values=dirichlet_values
    )
    # The where-NaN trap: d(sqrt)/du_sq = 1/(2*sqrt(u_sq)) is inf at u_sq = 0 and reverse mode
    # multiplies it by the chain's 2u = 0, inf x 0 = NaN: value-clean, gradient-NaN, on basal wall
    # nodes whose velocity is exactly zero. Guard the argument: every selected value is bitwise
    # (sqrt of the same u_sq wherever u_sq > 0), and the u = 0 branch's true derivative through this
    # factor is 0 (q_b = beta*|u|^2 is quadratic).
    live_u = u_sq > 0.0
    speed = jnp.where(live_u, jnp.sqrt(jnp.where(live_u, u_sq, 1.0)), 0.0)
    flux = _friction.basal_friction_heat_flux(
        beta * ALBANY_STRESS_UNIT_PA, speed, seconds_per_year=_SPY
    )
    floating = _extent.floating_cells(
        h_b,
        b_b,
        rho_ice=grid.rho_ice,
        rho_ocean=grid.rho_ocean,
        sea_level=sea_level,
    )
    return jnp.where(floating, 0.0, flux)


# ---------------------------------------------------------------------------
# The weight overrides. The context key is `conn + dirichlet_nodes + lateral_elems`, and the fixed
# capacity fixes all three. The context closes its jitted residual and Jacobian over one `FOGrid`,
# and the capacity weights live on that grid, so on the padded path the context is built once and
# the weights would freeze at the first state: the residual, the Jacobian blocks and
# `constraint_diagonals` would read the stale copy while `coords` and `fields` stayed current. So
# the weights are traced arguments, exactly as `coords` is. `None` still means "no weight" and the
# caller still skips the multiply, so an unpadded grid stays graph-identical.
# ---------------------------------------------------------------------------


def _lateral_w(grid: "FOGrid", override: "jax.Array | None" = None) -> "jax.Array | None":
    """The per-side lateral weight as a traced array, or ``None``.

    Third member of the family above, and it needs the same override for the same reason — a weight
    frozen in a reused context is a silent physics change on whichever term reads the stale copy,
    and the lateral traction is the term with the fewest gates.

    Args:
        grid: The FO grid.
        override: A weight that replaces the grid's, or None.

    Returns:
        The weight, or None.
    """
    if override is not None:
        return jnp.asarray(override, dtype=jnp.float64)
    if grid.lateral_weight is None:
        return None
    return jnp.asarray(grid.lateral_weight, dtype=jnp.float64)


def elem_w(grid: "FOGrid", override: "jax.Array | None" = None) -> "jax.Array | None":
    """The per-element capacity weight, or ``None`` on an unpadded grid.

    It returns None rather than ones, and that is not a micro-optimisation. Multiplying by a
    constant 1.0 is value-exact, so the residual stays bitwise, but it adds a node to the
    reverse-mode graph, and that moves the banked `temperature` adjoint (1.096e-11 relative) while
    the Jacobian blocks are bitwise-identical. So the unweighted path must be graph-identical, not
    merely value-identical, and the caller skips the multiply rather than multiplying by ones.

    One accessor rather than four inline `if`s: the residual, the Jacobian blocks
    (`jacobian.fo_jacobian_blocks`), the dissipation export and the friction-flux export all consume
    it, and a weight applied in three of four places is a silent physics change on the fourth.
    Without the Jacobian, a padded grid assembles a correct residual and cannot solve it
    (`fo_jacobian_blocks`' docstring).

    Args:
        grid: The FO grid.
        override: A weight that replaces the grid's, or None.

    Returns:
        The weight, or None.
    """
    if override is not None:
        return jnp.asarray(override, dtype=jnp.float64)
    if grid.elem_weight is None:
        return None
    return jnp.asarray(grid.elem_weight, dtype=jnp.float64)


def node_w(grid: "FOGrid", override: "jax.Array | None" = None) -> "jax.Array | None":
    """The constraint weight as a traced array, or ``None``.

    Same discipline as :func:`elem_w` and for the same reason: an unpadded grid must be
    graph-identical, not merely value-identical, so the caller skips the blend rather than blending
    with zeros. One accessor because the residual and the Jacobian must not disagree about whether a
    node is constrained.

    Args:
        grid: The FO grid.
        override: A weight that replaces the grid's, or None.

    Returns:
        The weight, or None.
    """
    if override is not None:
        return jnp.asarray(override, dtype=jnp.float64)
    if grid.node_constraint is None:
        return None
    return jnp.asarray(grid.node_constraint, dtype=jnp.float64)


def _lateral_node_index(
    grid: FOGrid, lateral_nodes: jax.Array | None, conn: jax.Array
) -> jax.Array:
    """The lateral map's ``(nl, 4)`` node rows.

    ``lateral_nodes`` as given, else each lateral element's quad face read through ``conn``.

    Args:
        grid: The FO grid.
        lateral_nodes: Each lateral side's quad-face nodes, or None to read them through ``conn``.
        conn: The element connectivity.

    Returns:
        The rows, ``(nl, 4)``.
    """
    if lateral_nodes is None:
        face_idx = np.stack([WEDGE_QUAD_FACES[int(s)] for s in grid.lateral_sides])
        return conn[jnp.asarray(grid.lateral_elems)][
            jnp.arange(grid.lateral_elems.size)[:, None], jnp.asarray(face_idx)
        ]
    return jnp.asarray(lateral_nodes)


def _merged_scatter_add(
    acc: jax.Array, rows: jax.Array, upd: jax.Array, *, merged: bool
) -> jax.Array:
    """Add values scattered onto rows, in XLA's order.

    ``acc`` plus ``upd`` scattered onto ``rows``, in the order XLA:CPU gives
    ``segment_sum(...) + transpose(gather)(...)``.

    XLA merges two zero-operand scatter-adds into one scatter, the first's updates then the
    second's, if and only if the operand's rows exceed their total update rows (bisected exact). So
    the order of a node's sum is a function of the operand's length, and a kernel compiled at a
    cover's length sums in another order than the same kernel at the mesh's. ``merged`` is that
    predicate, decided by the caller over a static node count: True writes the merged order out
    (``acc.at[rows].add``, bitwise XLA's merge wherever XLA merges), False the zero-scatter the
    gather's transpose emits, added after (which XLA does not merge at any length below the one it
    was decided at). The mode is the transpose's own.

    Args:
        acc: The sum so far.
        rows: The rows the updates land on.
        upd: The updates.
        merged: Whether XLA merges the two scatters at this node count.

    Returns:
        The sum.
    """
    if merged:
        return acc.at[rows].add(upd, mode="promise_in_bounds")
    return acc + jnp.zeros_like(acc).at[rows].add(upd, mode="promise_in_bounds")


def _lateral_traction(
    grid: FOGrid,
    coords: jax.Array,
    thickness_n: "jax.Array | None",
    surface_n: "jax.Array | None",
    lateral_weight: jax.Array | None,
    lateral_nodes: jax.Array | None,
    lateral_valid: jax.Array | None,
    conn: jax.Array,
    *,
    gathered: tuple | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """The lateral floating boundary condition's per-side integrand.

    The lateral floating BC's per-side integrand, ``(stress, nhat, qb, lseg)``, from which
    ``fo_residual`` scatters ``stress * nhat[..., d]`` through the quad basis onto the nodes.
    u-independent, so it is the one term the Jacobian never sees and the one term the adjoint's
    transposed kernel differentiates as a whole rather than element by element
    (``fo_residual_cotangent``).

    Its own function so the residual and the cotangent kernel share one copy of the where-NaN guards
    below.

    ``gathered`` = ``(coords[lnodes], thickness_n[lnodes], surface_n[lnodes])`` made by the caller:
    the cotangent kernel differentiates with respect to the per-side values, so the gathers'
    transposes are its own written-out scatters rather than JAX's. ``coords`` then gives the
    sentinel row of ``lseg`` only. None (every forward caller) is the graph as it was.

    Args:
        grid: The FO grid.
        coords: The node coordinates.
        thickness_n: The thickness per node.
        surface_n: The surface per node.
        lateral_weight: The lateral boundary condition's weight per side, or None.
        lateral_nodes: Each lateral side's quad-face nodes, or None to read them through ``conn``.
        lateral_valid: Whether each lateral side is valid, or None.
        conn: The element connectivity.
        gathered: ``(coords, thickness, surface)`` at the sides' nodes, or None.

    Returns:
        ``(stress, nhat, qb, lseg)``.
    """
    lnodes = _lateral_node_index(grid, lateral_nodes, conn)
    lx = coords[lnodes] if gathered is None else gathered[0]  # (nl,4,3)
    tu = jnp.einsum("qn,lnd->lqd", jnp.asarray(_QUAD_DA), lx)
    tv = jnp.einsum("qn,lnd->lqd", jnp.asarray(_QUAD_DB), lx)
    nrm = jnp.cross(tu, tv)
    # Guard the denominator. A wedge whose top face collapses onto its bottom one gives its lateral
    # quad zero area, and `nrm / meas` is then 0/0: non-finite residual values and gradient entries
    # (`test_no_output_carries_a_nonfinite_gradient_on_the_padded_grid`'s injected-degeneracy
    # arm).
    #
    # It is bitwise where meas != 0, which is the whole discipline: `where(ok, meas, 1.0)` is `meas`
    # on every selected entry, so the division is unchanged. And the contribution at a zero-measure
    # face is zero regardless of `nhat`, because `wl = _LQW * meas` carries the same factor, so the
    # guard changes no selected value, only the derivative's finiteness.
    #
    # The degenerate geometry is unreachable on the staged bundles (no element has all three columns
    # padded), which is why the gate injects it: a fixture that cannot fail on the defect is not
    # evidence either.
    #
    # Two denominators, not one, and the second is `norm` itself: d||x||/dx = x/||x|| is 0/0 at
    # x = 0, so the value is a clean 0.0 and the gradient is NaN. Guarding only the division above
    # would leave non-finite gradient entries with no non-finite values: the where-NaN signature in
    # its purest form.
    sq = jnp.sum(nrm * nrm, axis=2)
    ok_m = sq > 0.0
    meas = jnp.where(ok_m, jnp.sqrt(jnp.where(ok_m, sq, 1.0)), 0.0)
    nhat = nrm / jnp.where(ok_m, meas, 1.0)[..., None]
    wl = jnp.asarray(_LQW)[None] * meas
    qb = jnp.asarray(_QUAD_BF)
    # without the gathered rows the side's thickness and surface come in whole
    h_side = gathered[1] if gathered is not None else cast("jax.Array", thickness_n)[lnodes]
    s_side = gathered[2] if gathered is not None else cast("jax.Array", surface_n)[lnodes]
    hq = jnp.einsum("qn,ln->lq", qb, h_side)
    sq = jnp.einsum("qn,ln->lq", qb, s_side)
    stress = (
        _extent.ocean_back_pressure(
            hq, sq, rho_ice=grid.rho_ice, rho_ocean=grid.rho_ocean, gravity=_G
        )
        * wl
    )
    lw = _lateral_w(grid, lateral_weight)
    if lw is not None:
        stress = stress * lw[:, None]
    # A padded row scatters out of range and is dropped: the map may be padded to a fixed capacity
    # so its shape never moves; a row flagged invalid targets segment `n_nodes`, which `segment_sum`
    # discards, so no real row's reduction gains a term. None keeps the unpadded callers
    # graph-identical.
    lseg = (
        lnodes
        if lateral_valid is None
        else jnp.where(jnp.asarray(lateral_valid)[:, None], lnodes, coords.shape[0])
    )
    return stress, nhat, qb, lseg


def fo_residual(
    u: jax.Array,
    grid: FOGrid,
    fields: dict,
    dirichlet_values: jax.Array | None = None,
    coords: jax.Array | None = None,
    elem_weight: jax.Array | None = None,
    node_constraint: jax.Array | None = None,
    lateral_weight: jax.Array | None = None,
    lateral_nodes: jax.Array | None = None,
    lateral_valid: jax.Array | None = None,
    geometry: tuple | None = None,
    elem_block: int | None = ELEM_BLOCK,
    remat: bool = False,
    element_terms: tuple | None = None,
) -> jax.Array:
    """Albany's FO residual F(u; fields).

    (n_nodes, 2), plain traced JAX: the vmapped element kernels scattered by ``segment_sum`` (the
    kernels are the single physics source the Jacobian jacfwd's too).

    ``u`` is (n_nodes, 2) in m/yr on the grid's node ordering. SDBC semantics reproduced exactly: u
    at constrained nodes is overwritten with the prescribed values before the fill and those
    residual rows are zero.

    ``remat`` checkpoints the volume kernel's block body for reverse mode: the derivative closure's
    setting (`fo_residual_of_theta`); see `map_elements`. The default keeps this graph, and every
    digest of it, unchanged.

    ``element_terms`` is ``(r_el, rb)``, the volume and basal kernels' unweighted per-element
    outputs already evaluated at this ``u``, and it skips the two kernel maps: the assembly
    (weights, scatters, the lateral BC, the capacity blend, the SDBC rows) is then applied to them
    exactly as it is applied to the kernels' own outputs. Its one consumer is
    ``jacobian.fo_jacobian_blocks(with_residual=True)``, whose forward-mode Jacobian already carries
    the kernels' primal values; the adjoint's IFT premise check at u* is that primal. A Python
    branch: the default emits the graph it always emitted.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        coords: The node coordinates, or None for the grid's.
        elem_weight: The capacity weight per element, or None.
        node_constraint: The capacity constraint weight per node, or None.
        lateral_weight: The lateral boundary condition's weight per side, or None.
        lateral_nodes: Each lateral side's quad-face nodes, or None to read them through ``conn``.
        lateral_valid: Whether each lateral side is valid, or None.
        geometry: The per-state QP geometry table ``(grad, qmeas)``, or None to recompute it.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.
        remat: Whether the block body is checkpointed for reverse mode.
        element_terms: The volume and basal kernels' outputs at ``u``, or None.

    Returns:
        ``F``, ``(n_nodes, 2)``.
    """
    n = grid.n_glen
    ff = 10.0 ** (-10.0 * grid.homotopy)
    rho_g = grid.rho_ice * _G

    u_raw = jnp.asarray(u, dtype=jnp.float64)
    # The weights may arrive as traced arguments, exactly as `coords` does and for the same reason:
    # the persistent solve context closes over one grid, and under a fixed capacity the weights move
    # with the state while the pattern does not. See the note above `elem_w`.
    ncw = node_w(grid, node_constraint)
    u = apply_dirichlet(u_raw, grid, dirichlet_values, node_constraint=node_constraint)
    comps = tuple(grid.dirichlet_comps)
    s_n = jnp.asarray(fields["surface"])
    conn = jnp.asarray(grid.conn)
    # Geometry may arrive as a traced argument (the persistent solve context: z moves with the state
    # while the pattern stays); grid.coords is the static default.
    coords = jnp.asarray(grid.coords if coords is None else coords)

    # ---- volume: viscous stress + body force (vmapped element kernel) -------
    qw, nb, dnb, _nb_map, dnb_map = volume_rule(grid)
    xc = coords[conn]  # (ne,6,3)
    flow_factor = flow_factor_el(grid, fields, xc, s_n, conn)
    stiff_log_n = jnp.asarray(fields["stiffness_log"])
    # Two paths, and the `geometry is None` one is emitted unchanged: a `where`-free Python branch,
    # so the default graph is identical rather than merely value-identical (a node added to the
    # reverse-mode graph moves a banked adjoint while the forward stays bitwise).
    if element_terms is not None:
        r_el = element_terms[0]
    elif geometry is None:
        r_el = map_elements(
            lambda ue, xe, se, fe, ke: volume_kernel(
                ue,
                xe,
                se,
                fe,
                ke,
                jnp.asarray(qw),
                jnp.asarray(nb),
                jnp.asarray(dnb),
                n,
                ff,
                rho_g,
                guard_degenerate=grid.elem_weight is not None,
                dnb_map=None if dnb_map is None else jnp.asarray(dnb_map),
            ),
            (u[conn], xc, s_n[conn], flow_factor, stiff_log_n[conn]),
            elem_block,
            remat=remat,
        )
    else:
        r_el = map_elements(
            lambda ue, xe, se, fe, ke, gg, gm: volume_kernel(
                ue,
                xe,
                se,
                fe,
                ke,
                jnp.asarray(qw),
                jnp.asarray(nb),
                jnp.asarray(dnb),
                n,
                ff,
                rho_g,
                guard_degenerate=grid.elem_weight is not None,
                geom=(gg, gm),
            ),
            (
                u[conn],
                xc,
                s_n[conn],
                flow_factor,
                stiff_log_n[conn],
                geometry[0],
                geometry[1],
            ),
            elem_block,
            remat=remat,
        )
    # Fixed capacity: a padded element contributes exactly zero. Applied to the element kernel's
    # output rather than inside it, so the kernel stays the one physics source the Jacobian
    # jacfwd's, and so the weight is a single multiply on the vmap axis (elements) rather than a
    # branch per quadrature point.
    ew = elem_w(grid, elem_weight)
    if ew is not None:
        r_el = r_el * ew[:, None, None]
    res = jnp.zeros((coords.shape[0], 2))
    res = res.at[:, 0].add(jax.ops.segment_sum(r_el[..., 0].ravel(), conn.ravel(), coords.shape[0]))
    res = res.at[:, 1].add(jax.ops.segment_sum(r_el[..., 1].ravel(), conn.ravel(), coords.shape[0]))

    # ---- basal friction (side 4 = bottom triangle; vmapped kernel) ----------
    bnodes = conn[jnp.asarray(grid.basal_elems)][:, jnp.asarray(np.array(WEDGE_BOTTOM))]
    bc = coords[bnodes]
    tw, tb = (jnp.asarray(x) for x in basal_rule(grid))
    h_n = jnp.asarray(fields["thickness"])
    b_n = jnp.asarray(fields["bed"])
    mu_n = jnp.asarray(fields["mu"])
    ne_n = jnp.asarray(fields["n_eff"])
    if element_terms is not None:
        rb = element_terms[1]
    else:
        rb = jax.vmap(
            lambda ub, bce, hb, bb, mb, neb: basal_kernel(ub, bce, hb, bb, mb, neb, tw, tb, grid)
        )(u[bnodes], bc, h_n[bnodes], b_n[bnodes], mu_n[bnodes], ne_n[bnodes])
    if ew is not None:
        rb = rb * ew[jnp.asarray(grid.basal_elems)][:, None, None]
    res = res.at[:, 0].add(jax.ops.segment_sum(rb[..., 0].ravel(), bnodes.ravel(), coords.shape[0]))
    res = res.at[:, 1].add(jax.ops.segment_sum(rb[..., 1].ravel(), bnodes.ravel(), coords.shape[0]))

    # ---- lateral floating BC: quad sides, u-independent ----------------------
    # A batched map with no element kernel: the Jacobian never sees it. An empty lateral set is
    # legitimate: under element partitioning a rank whose columns are all interior owns no margin
    # side at all, and `np.stack([])` raises; a mesh with no marine margin has the same shape. The
    # guard is a Python branch, so the non-empty path emits the graph it would with no guard. The
    # branch reads the traced map's shape when one is passed: a context's residual closes over the
    # grid it was built on and is re-entered at every later state (`FOSolveContext.rebind`), so a
    # closure built on a rank whose local margin was empty would otherwise skip the traction for
    # good once that rank owned a side. The map's leading dimension is a static shape, so this stays
    # a Python branch and the emitted graph is unchanged.
    n_lateral = (
        int(grid.lateral_elems.size) if lateral_nodes is None else int(lateral_nodes.shape[0])
    )
    if n_lateral == 0:
        if ncw is not None:
            res = (1.0 - ncw)[:, None] * res + ncw[:, None] * u_raw
        if grid.dirichlet_nodes.size and comps:
            for c in comps:
                res = res.at[jnp.asarray(grid.dirichlet_nodes), c].set(0.0)
        return res
    stress, nhat, qb, lseg = _lateral_traction(
        grid,
        coords,
        jnp.asarray(fields["thickness"]),
        jnp.asarray(fields["surface"]),
        lateral_weight,
        lateral_nodes,
        lateral_valid,
        conn,
    )
    for d in range(2):
        rl = jnp.einsum("lq,qn->ln", stress * nhat[..., d], qb)
        res = res.at[:, d].add(jax.ops.segment_sum(rl.ravel(), lseg.ravel(), coords.shape[0]))
    # ---- the capacity constraint rows --------------------------------------
    # `w*u + (1-w)*F(u)`, applied before the SDBC zeroing so a node that is both (a file Dirichlet
    # node inside the padding) still ends at exactly zero. At w in {0, 1} this is arithmetically the
    # hard constraint; the point is that the set does not move.
    if ncw is not None:
        res = (1.0 - ncw)[:, None] * res + ncw[:, None] * u_raw
    # ---- SDBC rows: residual is exactly zero at constrained dofs ------------
    if grid.dirichlet_nodes.size and comps:
        for c in comps:
            res = res.at[jnp.asarray(grid.dirichlet_nodes), c].set(0.0)
    return res


def _stress_block(
    ug: "jax.Array",
    m: "jax.Array",
    g: "jax.Array",
    qm: "jax.Array",
    se: "jax.Array",
    nbj: "jax.Array",
    rho_g: "ArrayLike",
) -> "jax.Array":
    """F given S for a block of elements.

    The stress map with ``(ugrad, mu, grad, qmeas, s)`` as arguments; the two weighted bases are the
    only products before the contractions. The map the adjoint's sweep transposes and the HVP's
    retained kernel pushes a direction through.

    Args:
        ug: The velocity gradient at each QP.
        m: The viscosity at each QP.
        g: The physical basis gradients.
        qm: The QP measure.
        se: The nodal surface.
        nbj: The solution basis's values at the QPs.
        rho_g: The ice density times gravity.

    Returns:
        The block's residual contributions.
    """
    return jax.vmap(
        lambda ug1, m1, g1, qm1, s1: _volume_stress(
            ug1, m1, g1 * qm1[:, None, None], nbj * qm1[:, None], g1, s1, rho_g
        )
    )(ug, m, g, qm, se)


def _retained_cotangent_block(
    ue: "jax.Array",
    xe: "jax.Array",
    g: "jax.Array",
    qm: "jax.Array",
    mu: "jax.Array",
    l_a: "jax.Array",
    l_e: "jax.Array",
    l_k: "jax.Array",
    se: "jax.Array",
    te: "jax.Array",
    le: "jax.Array",
    *,
    grid: "FOGrid",
    nbj: "jax.Array",
    rho_g: "ArrayLike",
    thermal: bool,
    ew_traced: bool,
    u_cotangent: bool,
    diss: "jax.Array | None" = None,
    c_diss: float = 0.0,
) -> tuple:
    """Steps 5 and 6 of the residual's cotangent for one block.

    Steps 5 and 6 of :func:`fo_residual_cotangent` for one block, given the block's tables
    ``(g, qm)`` and state ``(mu, l_a, l_e, l_k)`` (whether retained or recomputed) and its weighted,
    masked cotangent ``le``. One definition shared by the sweep and the HVP's retained second-order
    kernel, which takes `jax.jvp` of exactly this map per block with the tables' tangents formed in
    closed form beside it. Returns ``(x_bar, s_bar, te_bar, k_bar[, r_b][, u_bar_el])``.

    Args:
        ue: The block's nodal velocity.
        xe: The block's node coordinates.
        g: The physical basis gradients.
        qm: The QP measure.
        mu: The viscosity at each QP.
        l_a: The viscosity's partial in the flow factor.
        l_e: The viscosity's partial in the effective strain.
        l_k: The viscosity's partial in the stiffening log.
        se: The block's nodal surface.
        te: The block's temperature.
        le: The block's weighted, masked cotangent.
        grid: The FO grid.
        nbj: The solution basis's values at the QPs.
        rho_g: The ice density times gravity.
        thermal: Whether the flow factor depends on temperature.
        ew_traced: Whether the element weight's cotangent is owed.
        u_cotangent: Whether the velocity's cotangent is owed.
        diss: The block's dissipation cotangent, or None.
        c_diss: The dissipation's coefficient.

    Returns:
        ``(x_bar, s_bar, te_bar, k_bar[, r_b][, u_bar_el])``.
    """
    has_diss = diss is not None
    ugrad0 = jax.vmap(strain_rates)(ue, g)
    # ---- 5. the contraction: S̄ = (∂F/∂S)ᵀ λ ----------------------------------
    r_b, pull = jax.vjp(
        lambda ug, m, g_, qm_, se_: _stress_block(ug, m, g_, qm_, se_, nbj, rho_g),
        ugrad0,
        mu,
        g,
        qm,
        se,
    )
    ug_bar, mu_bar, g_bar, qm_bar, s_bar = pull(le)
    # ---- 5b. the dissipation's seed on the same slots ----------------------------
    #   Φ_q = c·μ·ε²,  diss = Σ_q qm Φ / Σ_q qm,  c = 4/scyr :
    #   μ̄ += w·c·ε²,  ε̄²_direct = w·c·μ,  q̄m += (d̄/Σqm)·(Φ − diss),  w = (d̄/Σqm)·qm
    if diss is not None:
        eps0 = jax.vmap(effective_strain)(ugrad0)
        phi = c_diss * mu * eps0
        wsum = jnp.sum(qm, axis=-1)
        d_e = jnp.sum(qm * phi, axis=-1) / wsum
        scale = (diss / wsum)[:, None]
        w_q = scale * qm
        qm_bar = qm_bar + scale * (phi - d_e[:, None])
        mu_bar = mu_bar + w_q * c_diss * eps0
        eps_bar_direct = w_q * c_diss * mu
    # ---- 6. the retained-derivative chain --------------------------------------
    eps_bar = mu_bar * l_e
    if has_diss:
        eps_bar = eps_bar + eps_bar_direct
    k_bar = jnp.einsum("bq,qn->bn", mu_bar * l_k, nbj)
    ug_bar = ug_bar + jax.vmap(lambda ug0, eb: jax.vjp(effective_strain, ug0)[1](eb)[0])(
        ugrad0, eps_bar
    )
    g_bar = g_bar + jax.vmap(
        lambda u1, g1, ugb: jax.vjp(lambda gg: strain_rates(u1, gg), g1)[1](ugb)[0]
    )(ue, g, ug_bar)
    if thermal:
        a_bar = jnp.sum(mu_bar * l_a, axis=-1)
        _, pull_ff = jax.vjp(
            lambda te_, xe_, se_, qm_: flow_factor_el(
                grid, {"temperature_el": te_}, xe_, se_, None, qmeas=qm_, s_el=se_
            ),
            te,
            xe,
            se,
            qm,
        )
        te_bar, x_bar, s_bar2, qm_bar2 = pull_ff(a_bar)
        qm_bar = qm_bar + qm_bar2
        s_bar = s_bar + s_bar2
    else:
        te_bar = jnp.zeros_like(te)
        x_bar = jnp.zeros_like(xe)
    x_bar = x_bar + jax.vmap(geometry_pullback)(g, qm, g_bar, qm_bar)
    # the capacity weight multiplies the kernel's output, so its cotangent is the unweighted lam_e
    # against the unweighted kernel value: the primal this vjp already holds, consumed rather than
    # recomputed; dead on every other path
    outs_b: tuple = (x_bar, s_bar, te_bar, k_bar)
    if ew_traced:
        outs_b = outs_b + (r_b,)
    if u_cotangent:
        # ū_el = Σ_{q,d} ug_bar[q,c,d] G[q,n,d] — the transpose of `strain_rates`
        # at the complete ug_bar (step 5's direct term plus step 6's ε̄ chain)
        outs_b = outs_b + (jnp.einsum("bqcd,bqnd->bnc", ug_bar, g),)
    return outs_b


def fo_residual_cotangent(
    u: jax.Array,
    grid: FOGrid,
    fields: dict,
    lam: jax.Array,
    geometry: tuple | None,
    state: tuple | None,
    *,
    dirichlet_values: jax.Array | None = None,
    coords: jax.Array | None = None,
    elem_weight: jax.Array | None = None,
    node_constraint: jax.Array | None = None,
    lateral_weight: jax.Array | None = None,
    lateral_nodes: jax.Array | None = None,
    lateral_valid: jax.Array | None = None,
    elem_block: int | None = ELEM_BLOCK,
    weight_cotangents: tuple[bool, bool] | None = None,
    diss_bar: jax.Array | None = None,
    owned_mask: jax.Array | None = None,
    lateral_owned_mask: jax.Array | None = None,
    u_cotangent: bool = False,
    fold_nodes: int | None = None,
) -> tuple:
    """The residual's cotangent with respect to the fields and coordinates at fixed velocity.

    ``lam^T dF/d(fields, coords, elem_weight, lateral_weight)`` at fixed ``u``, consuming the
    retained linearization state: the adjoint's sweep kernel.

    ``fold_nodes``: the node count whose summation order the kernel takes at the sums XLA merges by
    length (`_basal_and_lateral_cotangents`); None is the kernel's own ``coords`` length.

    ``diss_bar`` superposes the element dissipation's cotangent onto the same traversal.
    :func:`fo_dissipation_elements` is ``(4/scyr)·μ·ε²`` averaged over the same quadrature points at
    the same ``(u*, θ)`` (both factors are in ``S``), so its transpose lands on exactly the slots
    step 5 seeds from ``λ``: ``μ̄ += w_q·c·ε²``, the direct ``ε̄² = w_q·c·μ``, and the weighted
    average's own ``q̄meas``; everything after those slots is step 6, which is linear in them. A
    per-element cotangent ``(n_elems,)`` here (the element-weighted cotangent is formed inside,
    exactly as ``lam_w`` is) adds the dissipation's θ-pullback to the returned ``fields_bar`` /
    ``coords_bar`` with no second traversal; its u-part, which the transpose solve needs before
    ``λ`` exists, is :func:`fo_dissipation_u_cotangent`. ``None`` (the default, every non-thermal
    adjoint) emits the graph this function always emitted.

    Why it exists: a `jax.vjp` over the whole θ-residual closure would re-derive the QP geometry the
    forward hoisted per state and the viscosity chain after it, then transpose the lot with `remat`
    keeping that re-derivation's tape off the heap: several residual primals per sweep for what is
    one contraction. The IFT premise check and the fill's `jacfwd` evaluate the kernel at the same
    (u*, θ) already.

    What is retained, and consumed. ``geometry`` is the per-state QP geometry table
    ``(grad, qmeas)`` (`fo_qp_geometry`, hoisted at install) and ``state`` is what the derivative
    fill computed at u* in the same pass that built J and F
    (`jacobian.fo_jacobian_blocks(with_state=True)`): ``(mu, dmu/dA, dmu/deps, dmu/dk)`` per element
    per QP, the viscosity and its three partials from one `jax.linearize` of the law. Both are
    restricted to exactly ``grid``'s elements and enter as traced arguments, never closed over. The
    velocity gradient and the effective strain are 46 flops per QP from ``u`` and ``grad`` and are
    recomputed.

    The two steps, per block of ``elem_block`` elements:

    5. ``S̄ = (∂F/∂S)ᵀ λ``: `jax.vjp` of the stress map `_volume_stress` with
       ``(ugrad, mu, grad, qmeas, s)`` as its arguments: linear algebra over the retained state, no
       transcendental, no geometry. Its forward given S is the products and the two contractions,
       and that is all the linearisation recomputes.
    6. ``θ̄ = (∂S/∂θ)ᵀ S̄ + direct``: the retained-derivative chain: ``ε̄ = μ̄ · dmu/deps``,
       ``Ā = Σ_q μ̄ dmu/dA``, ``k̄_q = μ̄ dmu/dk`` (derivative values JAX computed in the fill; no
       law is differentiated by hand here), the effective strain's and the velocity gradient's
       transposes (`jax.vjp` of two cheap maps), the flow factor's pullback (`jax.vjp` of
       `flow_factor_el(qmeas=)`: the temperature, the surface, ``z`` and the measure), and the
       closed-form geometry pullback ``X̄ = −G (Ḡᵀ G) + (q̄meas·qmeas) G``
       (:func:`geometry_pullback`) that carries every gradient cotangent to the coordinates without
       ``jac/det/inv``; then the θ-state map's transpose (`theta_state`) in the caller.

    The linear tail the residual applies after its element sum (the capacity blend ``(1-w) F + w u``
    and the SDBC zeroing) is transposed by hand first; the basal kernel per side at fixed ``u_b``
    and the u-independent lateral BC as a whole are `jax.vjp`s
    (:func:`_basal_and_lateral_cotangents`). The only hand-written transpose is the geometry map's,
    which is this module's own charter; the cross-implementation row in
    ``tests/petsc/test_fo_adjoint.py`` holds the whole kernel to the closure-level vjp it replaces.

    Returns ``(fields_bar, coords_bar, elem_weight_bar, lateral_weight_bar)``: ``fields_bar`` has
    exactly ``fields``' keys; a weight's cotangent is ``None`` when it is not owed.
    ``weight_cotangents`` says which are, ``(elem, lateral)``, and defaults to whenever the weight
    is a traced argument; the θ factory passes the exact answer, because by default the capacity
    weight is a 0/1 host constant that merely travels as a jit argument (through `lat_`), and its
    cotangent would be dead work on every adjoint.

    Two extensions for the HVP. ``geometry=None`` and ``state=None`` together select the recompute
    mode: the QP geometry and the linearization state are formed in-graph per block (`qp_geometry`
    from the coordinates, the flow factor, and the viscosity law with its three partials from one
    `jax.linearize`, exactly the fill's recipe), so the kernel is a pure function of
    ``(u, fields, coords, weights)`` that `jax.jvp` can push a direction through: the HVP's
    second-order stages become forward mode over this explicit transpose (no reverse pass, no tape).
    ``u_cotangent=True`` appends ``u_bar = Jᵀλ``, the velocity cotangent the same traversal already
    holds at step 5 (``ug_bar`` contracted with ``G``, the transpose of `strain_rates`), the basal
    kernel's u-part per side, then the tail's column scaling ``(1 − w)`` (`apply_dirichlet`'s blend)
    plus ``w·λ`` (the blend's own ``w·u`` term) with the Dirichlet dofs zeroed, as a fifth return.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        lam: The cotangent per node and component.
        geometry: The per-state QP geometry table ``(grad, qmeas)``, or None to recompute it with
            ``state``.
        state: The retained linearization state ``(mu, dmu_dA, dmu_deps, dmu_dk)``, or None to
            recompute it with ``geometry``.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        coords: The node coordinates, or None for the grid's.
        elem_weight: The capacity weight per element, or None.
        node_constraint: The capacity constraint weight per node, or None.
        lateral_weight: The lateral boundary condition's weight per side, or None.
        lateral_nodes: Each lateral side's quad-face nodes, or None to read them through ``conn``.
        lateral_valid: Whether each lateral side is valid, or None.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.
        weight_cotangents: Whether each weight's cotangent is owed, ``(elem, lateral)``, or None for
            whenever the weight is traced.
        diss_bar: The element dissipation's cotangent per element, or None.
        owned_mask: The ownership indicator per element of ``grid``, or None.
        lateral_owned_mask: The ownership indicator per lateral side, or None.
        u_cotangent: Whether the velocity's cotangent ``J^T lam`` is appended.
        fold_nodes: The mesh's node count when ``fg`` is a compact worker's cover, or None.

    Returns:
        ``(fields_bar, coords_bar, elem_weight_bar, lateral_weight_bar[, u_bar])``.

    Raises:
        ValueError: If only one of ``geometry`` and ``state`` is given.
    """
    n = grid.n_glen
    ff = 10.0 ** (-10.0 * grid.homotopy)
    rho_g = grid.rho_ice * _G
    recompute = geometry is None and state is None
    if (geometry is None) != (state is None):
        raise ValueError(
            "fo_residual_cotangent: the geometry table and the linearization state are "
            "consumed together; pass both (the retained mode) or neither (recompute)"
        )

    u_raw = jnp.asarray(u, dtype=jnp.float64)
    ncw = node_w(grid, node_constraint)
    u = apply_dirichlet(u_raw, grid, dirichlet_values, node_constraint=node_constraint)
    comps = tuple(grid.dirichlet_comps)
    s_n = jnp.asarray(fields["surface"])
    conn = jnp.asarray(grid.conn)
    coords = jnp.asarray(grid.coords if coords is None else coords)
    n_nodes = int(coords.shape[0])

    # The linear tail, transposed first. The residual ends with `(1 - w) * F + w * u_raw` and its
    # SDBC rows set to zero, so the cotangent the element sum sees is lam with its SDBC rows zeroed
    # and every row scaled by (1 - w). The `w * u_raw` term is theta-independent and `w` is the host
    # 0/1 boolean by design, so neither carries anything.
    lam = jnp.asarray(lam, dtype=jnp.float64)
    if grid.dirichlet_nodes.size and comps:
        for c in comps:
            lam = lam.at[jnp.asarray(grid.dirichlet_nodes), c].set(0.0)
    lam_z = lam  # the SDBC-zeroed, unscaled cotangent: the blend's `w·u` term takes it
    if ncw is not None:
        lam = (1.0 - ncw)[:, None] * lam

    def _to_nodes(vals_e: jax.Array, idx: jax.Array) -> jax.Array:
        """The transpose of ``x[idx]``: scatter-add the per-element cotangent.

        Args:
            vals_e: The per-element values.
            idx: The elements' node indices.

        Returns:
            The per-node sums.
        """
        return jax.ops.segment_sum(vals_e.reshape((-1,) + vals_e.shape[2:]), idx.ravel(), n_nodes)

    # ---- volume: the contraction over the retained state, then the cheap chain
    qw_, nb, dnb_ = layered_rule(grid)
    nbj = jnp.asarray(nb)
    qwj, dnbj = jnp.asarray(qw_), jnp.asarray(dnb_)
    guard = grid.elem_weight is not None
    xc = coords[conn]  # (ne,6,3)
    if not recompute:
        g_tab, qm_tab = cast("tuple", geometry)
        mu_tab, la_tab, le_tab, lk_tab = cast("tuple", state)
    ew = elem_w(grid, elem_weight)
    if weight_cotangents is None:
        weight_cotangents = (elem_weight is not None, lateral_weight is not None)
    ew_traced, lw_traced = (bool(weight_cotangents[0]), bool(weight_cotangents[1]))
    lam_e = lam[conn]  # (ne,6,2): the unweighted element cotangent
    lam_w = lam_e if ew is None else lam_e * ew[:, None, None]
    # The ownership mask: when ``grid`` is a rank's local cover, a non-owned element's cotangent is
    # zeroed here (one multiply on the element axis), so the kernel walks the cover it already holds
    # instead of a per-call copy of the six tables to owned rows. Its contributions are exact zeros,
    # which leave every node sum bitwise what the owned-subset kernel gives
    # (`fo_dissipation_u_cotangent`'s note). A Python branch: `None` is the graph the serial path
    # and every banked digest were emitted with.
    om = None if owned_mask is None else jnp.asarray(owned_mask, dtype=jnp.float64)
    if om is not None:
        lam_w = lam_w * om[:, None, None]
        lam_e = lam_e * om[:, None, None]
    thermal = grid.flow_rate_type == "temperature"
    stiff_log_n = jnp.asarray(fields["stiffness_log"])
    te_all = jnp.asarray(fields["temperature_el"]) if thermal else jnp.zeros(int(conn.shape[0]))
    if not recompute:
        del n, ff  # the law's own parameters: consumed by the fill, not re-evaluated here
    # The dissipation's seed: a Python branch, so the default emits the unchanged graph; the
    # cotangent is element-weighted exactly as `lam_w` is, because the export multiplies its output
    # by the capacity weight.
    has_diss = diss_bar is not None
    d_bar_w = None
    if has_diss:
        d_bar_w = jnp.asarray(diss_bar, dtype=jnp.float64)
        if ew is not None:
            d_bar_w = d_bar_w * ew
        if om is not None:
            d_bar_w = d_bar_w * om
    c_diss = 4.0 / _SPY

    def _recomputed_state(
        ue: "jax.Array", xe: "jax.Array", se: "jax.Array", te: "jax.Array", ke: "jax.Array"
    ) -> tuple:
        """The fill's recipe, per block and in-graph.

        The QP geometry from the coordinates, the flow factor, the viscosity and its three partials
        from one `jax.linearize` per element (`jacobian._derivative_fill`'s `one`).

        Args:
            ue: The block's nodal velocity.
            xe: The block's node coordinates.
            se: The block's nodal surface.
            te: The block's temperature.
            ke: The block's nodal stiffening log.

        Returns:
            ``(g, qm, mu, l_a, l_e, l_k)``.
        """
        g, qm = jax.vmap(lambda x: qp_geometry(x, qwj, dnbj, guard_degenerate=guard))(xe)
        fe = flow_factor_el(grid, {"temperature_el": te}, xe, se, None, qmeas=qm, s_el=se)
        ugrad0 = jax.vmap(strain_rates)(ue, g)
        eps0 = jax.vmap(effective_strain)(ugrad0)
        kq = jnp.einsum("bn,qn->bq", ke, nbj)

        def lin_one(a: "jax.Array", e: "jax.Array", k: "jax.Array") -> tuple:
            mu0, lin = jax.linearize(lambda a_, e_, k_: viscosity_qp(a_, e_, k_, n, ff), a, e, k)
            za, ze, zk = jnp.zeros_like(a), jnp.zeros_like(e), jnp.zeros_like(k)
            return (
                mu0,
                lin(jnp.ones_like(a), ze, zk),
                lin(za, jnp.ones_like(e), zk),
                lin(za, ze, jnp.ones_like(k)),
            )

        mu, l_a, l_e, l_k = jax.vmap(lin_one)(fe, eps0, kq)
        return g, qm, mu, l_a, l_e, l_k

    def one_block(ue: "jax.Array", xe: "jax.Array", *rest: "jax.Array") -> tuple:
        if recompute:
            se, te, ke, le, *dbe = rest
            g, qm, mu, l_a, l_e, l_k = _recomputed_state(ue, xe, se, te, ke)
        else:
            g, qm, mu, l_a, l_e, l_k, se, te, ke, le, *dbe = rest
        # steps 5 and 6: the block body, one definition shared with the HVP's retained second-order
        # kernel (`fo_residual_second_order`), which pushes a direction through exactly this map per
        # block
        return _retained_cotangent_block(
            ue,
            xe,
            g,
            qm,
            mu,
            l_a,
            l_e,
            l_k,
            se,
            te,
            le,
            grid=grid,
            nbj=nbj,
            rho_g=rho_g,
            thermal=thermal,
            ew_traced=ew_traced,
            u_cotangent=u_cotangent,
            diss=dbe[0] if has_diss else None,
            c_diss=c_diss,
        )

    # The tables are the grid's own rows, sliced per block with the rest. Gathering each block's
    # rows inside the scan instead (no owned copy of the cover's tables) is slower; the owned copy
    # is made once per sweep by the caller.
    tables = () if recompute else (g_tab, qm_tab, mu_tab, la_tab, le_tab, lk_tab)
    outs = map_elements(
        one_block,
        (u[conn], xc)
        + tables
        + (s_n[conn], te_all, stiff_log_n[conn], lam_w)
        + ((d_bar_w,) if has_diss else ()),
        elem_block,
        batched=True,
    )
    xc_bar, s_el_bar, te_bar, k_el_bar = outs[:4]
    surface_bar = _to_nodes(s_el_bar, conn)
    stiff_bar = _to_nodes(k_el_bar, conn)
    ew_bar = jnp.einsum("enc,enc->e", lam_e, outs[4]) if ew_traced else None

    # ---- basal friction and the lateral BC ------------------------------------
    fb, cb, ewb, lw_bar, ub_b = _basal_and_lateral_cotangents(
        u,
        grid,
        fields,
        lam,
        coords,
        conn,
        ew,
        ew_traced,
        lw_traced,
        lateral_weight,
        lateral_nodes,
        lateral_valid,
        owned_mask=om,
        lateral_owned_mask=lateral_owned_mask,
        u_cotangent=u_cotangent,
        fold_nodes=fold_nodes,
        surface_into=(surface_bar, int(conn.size)),
        coords_into=(conn.ravel(), xc_bar.reshape((-1,) + xc_bar.shape[2:])),
        u_into=(conn.ravel(), outs[-1].reshape((-1,) + outs[-1].shape[2:]))
        if u_cotangent
        else None,
    )
    coords_bar = cb
    if ew_traced:
        ew_bar = ew_bar + ewb
    fields_bar = {
        "surface": fb["surface"],
        "thickness": fb["thickness"],
        "bed": fb["bed"],
        "mu": fb["mu"],
        "n_eff": fb["n_eff"],
        "stiffness_log": stiff_bar,
    }
    if thermal:
        fields_bar["temperature_el"] = te_bar
    # exactly `fields`' keys, so the caller's pullback receives the structure it
    # emitted — a key this kernel does not reach gets an explicit zero
    fields_bar = {k: fields_bar.get(k, jnp.zeros_like(jnp.asarray(v))) for k, v in fields.items()}
    if not u_cotangent:
        return fields_bar, coords_bar, ew_bar, lw_bar
    # ---- Jᵀλ's tail: `apply_dirichlet`'s column scaling (1 − w), the blend's own
    # w·u term against the SDBC-zeroed cotangent, and the Dirichlet dofs — whose
    # values are prescribed, not u's — set to zero (the lateral BC is u-independent);
    # `ub_b` is the volume's and the basal sum together (`u_into`)
    u_bar = ub_b
    if ncw is not None:
        u_bar = (1.0 - ncw)[:, None] * u_bar + ncw[:, None] * lam_z
    if grid.dirichlet_nodes.size and comps:
        for c in comps:
            u_bar = u_bar.at[jnp.asarray(grid.dirichlet_nodes), c].set(0.0)
    return fields_bar, coords_bar, ew_bar, lw_bar, u_bar


def _basal_and_lateral_cotangents(
    u: "jax.Array",
    grid: "FOGrid",
    fields: dict,
    lam: "jax.Array",
    coords: "jax.Array",
    conn: "jax.Array",
    ew: "jax.Array | None",
    ew_traced: bool,
    lw_traced: bool,
    lateral_weight: "jax.Array | None",
    lateral_nodes: "jax.Array | None",
    lateral_valid: "jax.Array | None",
    owned_mask: "jax.Array | None" = None,
    lateral_owned_mask: "jax.Array | None" = None,
    u_cotangent: bool = False,
    fold_nodes: int | None = None,
    surface_into: tuple | None = None,
    coords_into: tuple | None = None,
    u_into: tuple | None = None,
) -> tuple:
    """The basal friction's per-side vjp at fixed ``u_b`` and the lateral BC's whole-map vjp.

    The non-volume half of ``fo_residual_cotangent``.

    The lateral pullback's three node sums are written out (`_merged_scatter_add`), each in the
    order the kernel compiled at ``fold_nodes`` rows (None: ``coords``' own) gives it, so a kernel
    over a cover's rows sums in the mesh-length kernel's order. ``surface_into`` =
    ``(the volume surface sum, its update rows)``: the volume term is then accumulated here, which
    is where XLA merged it, and the returned surface is the whole cotangent; None keeps the lateral
    term alone. ``coords_into`` = ``(the volume's coords rows, its per-element updates)``, likewise
    for the coords, whose order XLA also decides by whether a lateral term exists; ``u_into`` the
    same for the u-cotangent (the volume's, then the basal one's). Returns ``(fields_bar without the
    volume terms, coords_bar, elem_weight_bar for the basal sides or None, lateral_weight_bar or
    None, u_bar_basal)``, the last the basal kernel's u-part scattered to nodes when ``u_cotangent``
    (the lateral BC is u-independent), else None.

    ``owned_mask`` (per element of ``grid``) zeroes the basal cotangent of a non-owned element;
    ``lateral_owned_mask`` (per row of the lateral map, i.e. per side of ``lateral_nodes`` or of
    ``grid.lateral_elems``) enters the lateral traction as a weight, so the whole-map vjp scales its
    per-side term and, under the variant, ``lateral_weight``'s cotangent by the same factor.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        lam: The cotangent per node and component.
        coords: The node coordinates.
        conn: The element connectivity.
        ew: The element weight, or None.
        ew_traced: Whether the element weight's cotangent is owed.
        lw_traced: Whether the lateral weight's cotangent is owed.
        lateral_weight: The lateral boundary condition's weight per side, or None.
        lateral_nodes: Each lateral side's quad-face nodes, or None to read them through ``conn``.
        lateral_valid: Whether each lateral side is valid, or None.
        owned_mask: The ownership indicator per element of ``grid``, or None.
        lateral_owned_mask: The ownership indicator per lateral side, or None.
        u_cotangent: Whether the velocity's cotangent ``J^T lam`` is appended.
        fold_nodes: The mesh's node count when ``fg`` is a compact worker's cover, or None.
        surface_into: ``(the volume surface sum, its update rows)``, or None.
        coords_into: ``(the volume's coords rows, its per-element updates)``, or None.
        u_into: The volume's velocity cotangent and its rows, or None.

    Returns:
        ``(fields_bar, coords_bar, elem_weight_bar, lateral_weight_bar, u_bar_basal)``.
    """
    n_nodes = int(coords.shape[0])

    def _to_nodes(vals_e: "jax.Array", idx: "jax.Array") -> "jax.Array":
        return jax.ops.segment_sum(vals_e.reshape((-1,) + vals_e.shape[2:]), idx.ravel(), n_nodes)

    s_n = jnp.asarray(fields["surface"])
    coords_bar = jnp.zeros((n_nodes, 3))
    surface_bar = jnp.zeros((n_nodes,))
    ew_bar = jnp.zeros((int(conn.shape[0]),)) if ew_traced else None
    # ---- basal friction: the per-side vjp of the basal kernel at fixed u_b -----
    basal_elems = jnp.asarray(grid.basal_elems)
    bnodes = conn[basal_elems][:, jnp.asarray(np.array(WEDGE_BOTTOM))]
    bc = coords[bnodes]
    tw, tb = (jnp.asarray(x) for x in basal_rule(grid))
    h_n = jnp.asarray(fields["thickness"])
    b_n = jnp.asarray(fields["bed"])
    mu_n = jnp.asarray(fields["mu"])
    ne_n = jnp.asarray(fields["n_eff"])
    lam_b = lam[bnodes]  # (nb,3,2)
    lam_bw = lam_b if ew is None else lam_b * ew[basal_elems][:, None, None]
    if owned_mask is not None:
        mb = jnp.asarray(owned_mask, dtype=jnp.float64)[basal_elems][:, None, None]
        lam_bw = lam_bw * mb
        lam_b = lam_b * mb

    def one_b(
        ub: "jax.Array",
        bce: "jax.Array",
        hb: "jax.Array",
        bb: "jax.Array",
        mb: "jax.Array",
        neb: "jax.Array",
        lb: "jax.Array",
    ) -> tuple:
        if u_cotangent:
            rb, pull = jax.vjp(
                lambda ub_, bce_, hb_, bb_, mb_, neb_: basal_kernel(
                    ub_, bce_, hb_, bb_, mb_, neb_, tw, tb, grid
                ),
                ub,
                bce,
                hb,
                bb,
                mb,
                neb,
            )
            ub_bar, *rest = pull(lb)
            return tuple(rest) + ((rb,) if ew_traced else ()) + (ub_bar,)
        rb, pull = jax.vjp(
            lambda bce_, hb_, bb_, mb_, neb_: basal_kernel(
                ub, bce_, hb_, bb_, mb_, neb_, tw, tb, grid
            ),
            bce,
            hb,
            bb,
            mb,
            neb,
        )
        return pull(lb) + ((rb,) if ew_traced else ())

    bouts = jax.vmap(one_b)(
        u[bnodes], bc, h_n[bnodes], b_n[bnodes], mu_n[bnodes], ne_n[bnodes], lam_bw
    )
    bc_bar, h_b_bar, b_b_bar, mu_b_bar, ne_b_bar = bouts[:5]
    coords_bar = coords_bar + _to_nodes(bc_bar, bnodes)
    thickness_bar = _to_nodes(h_b_bar, bnodes)
    bed_bar = _to_nodes(b_b_bar, bnodes)
    mu_bar = _to_nodes(mu_b_bar, bnodes)
    n_eff_bar = _to_nodes(ne_b_bar, bnodes)
    if ew_traced and ew_bar is not None:
        ew_bar = ew_bar.at[basal_elems].add(jnp.einsum("enc,enc->e", lam_b, bouts[5]))
    ub_nodes = _to_nodes(bouts[-1], bnodes) if u_cotangent else None

    # ---- lateral floating BC: u-independent, transposed as a whole --------------
    n_lateral = (
        int(grid.lateral_elems.size) if lateral_nodes is None else int(lateral_nodes.shape[0])
    )
    lw_bar = None
    if n_lateral:
        # The pullback is taken to the per-side values and scattered here, in the order the kernel
        # compiled at `fold_nodes` rows gives it: JAX's own transpose of the gathers would leave the
        # order to XLA, which picks it by the operand's length.
        lnodes = _lateral_node_index(grid, lateral_nodes, conn)

        def lateral(
            lx_: "jax.Array", hl_: "jax.Array", sl_: "jax.Array", lw_: "jax.Array | None"
        ) -> "jax.Array":
            if lateral_owned_mask is not None:
                ml = jnp.asarray(lateral_owned_mask, dtype=jnp.float64)
                lw_ = ml if lw_ is None else lw_ * ml
            stress, nhat, qb, lseg = _lateral_traction(
                grid,
                coords,
                None,
                None,
                lw_,
                lateral_nodes,
                lateral_valid,
                conn,
                gathered=(lx_, hl_, sl_),
            )
            out = jnp.zeros((n_nodes, 2))
            for d in range(2):
                rl = jnp.einsum("lq,qn->ln", stress * nhat[..., d], qb)
                out = out.at[:, d].add(jax.ops.segment_sum(rl.ravel(), lseg.ravel(), n_nodes))
            return out

        per_side = (coords[lnodes], h_n[lnodes], s_n[lnodes])
        if lw_traced:
            _, pull_lat = jax.vjp(lateral, *per_side, lateral_weight)
            c_e, h_e, s_e, lw_bar = pull_lat(lam)
        else:
            _, pull_lat = jax.vjp(lambda c_, h_, s_: lateral(c_, h_, s_, lateral_weight), *per_side)
            c_e, h_e, s_e = pull_lat(lam)
        n_fold = n_nodes if fold_nodes is None else int(fold_nodes)
        basal_merged = n_fold > int(bnodes.size) + int(lnodes.size)
        coords_bar = _merged_scatter_add(coords_bar, lnodes, c_e, merged=basal_merged)
        thickness_bar = _merged_scatter_add(thickness_bar, lnodes, h_e, merged=basal_merged)
        if surface_into is None:
            surface_bar = _merged_scatter_add(surface_bar, lnodes, s_e, merged=False)
        else:
            surface_bar = _merged_scatter_add(
                surface_into[0],
                lnodes,
                s_e,
                merged=n_fold > int(surface_into[1]) + int(lnodes.size),
            )
    elif surface_into is not None:
        surface_bar = surface_into[0] + surface_bar

    if coords_into is not None:
        # The volume's coords sum, in the order XLA gives `segment_sum(...) + cb` at `fold_nodes`
        # rows: onto a basal sum that already took a lateral term, last; with no lateral side the
        # two zero-scatters merge, the volume's first, when the rows exceed their updates, and are
        # added otherwise
        vol_rows, vol_upd = coords_into
        n_fold = n_nodes if fold_nodes is None else int(fold_nodes)
        if n_lateral:
            coords_bar = coords_bar.at[vol_rows].add(vol_upd, mode="drop")
        elif n_fold > int(vol_rows.size) + int(bnodes.size):
            coords_bar = (
                jax.ops.segment_sum(vol_upd, vol_rows, n_nodes)
                .at[bnodes.ravel()]
                .add(bc_bar.reshape((-1,) + bc_bar.shape[2:]), mode="drop")
            )
        else:
            coords_bar = jax.ops.segment_sum(vol_upd, vol_rows, n_nodes) + coords_bar
    if u_into is not None and u_cotangent:
        # the volume's u-cotangent and the basal one's: two zero-scatters, merged
        # (the volume's first) when the rows exceed their updates, else added
        u_rows, u_upd = u_into
        n_fold = n_nodes if fold_nodes is None else int(fold_nodes)
        if n_fold > int(u_rows.size) + int(bnodes.size):
            ub_nodes = (
                jax.ops.segment_sum(u_upd, u_rows, n_nodes)
                .at[bnodes.ravel()]
                .add(bouts[-1].reshape((-1,) + bouts[-1].shape[2:]), mode="drop")
            )
        else:
            ub_nodes = jax.ops.segment_sum(u_upd, u_rows, n_nodes) + cast("jax.Array", ub_nodes)

    fields_bar = {
        "surface": surface_bar,
        "thickness": thickness_bar,
        "bed": bed_bar,
        "mu": mu_bar,
        "n_eff": n_eff_bar,
    }
    return fields_bar, coords_bar, ew_bar, lw_bar, ub_nodes


def fo_residual_cotangent_of_theta(
    static: "FOStatic",
    grid: FOGrid,
    fg: "FemGrid | FOSweepFem",
    live: tuple,
    names: tuple,
    *,
    lateral_traced: bool = False,
    elem_select: "np.ndarray | None" = None,
    lateral_select: "np.ndarray | None" = None,
    n_elems_full: "int | None" = None,
    elem_block: int | None = ELEM_BLOCK,
    owned_mask: "np.ndarray | None" = None,
    lateral_owned_mask: "np.ndarray | None" = None,
    u_cotangent: bool = False,
    fold_nodes: "int | None" = None,
) -> "Callable[..., tuple]":
    """The adjoint's sweep kernel.

    ``(u*, lam, masks, geometry, state, theta) -> (dF/dtheta)^T lam`` on ``grid``'s elements:
    :func:`fo_residual_cotangent` over the retained geometry table and linearization state, pulled
    back through the θ-state map, with the same partition arguments, the same ``live`` / ``names``
    convention and the same output layout as differentiating :func:`fo_residual_of_theta` with
    ``jax.vjp``, which it replaces on the adjoint path. The cross-implementation row holds the two
    to each other. ``geom`` and ``state`` are the tables of exactly ``grid``'s elements (the
    context's per-state hoist and the derivative fill's state, restricted to the owned set): traced
    arguments, never closed over, so one executable serves every state at a structure.

    ``geom`` and ``state`` both ``None`` select the kernel's recompute mode (the geometry and the
    linearization state formed in-graph): a pure function of ``(u*, theta)`` that `jax.jvp`
    differentiates for the HVP's second-order stages; ``u_cotangent=True`` returns
    ``(theta_bar_tuple, u_bar)`` with ``u_bar = Jᵀλ`` beside the θ-cotangents.

    Args:
        static: The FO head's static: the structure the construction found.
        grid: The FO grid.
        fg: The FEM grid's structure.
        live: The theta entries that are live (not None).
        names: The theta entries' field names.
        lateral_traced: Whether the lateral weight is recomputed in the graph.
        elem_select: The rank's elements in the full numbering, or None for every element.
        lateral_select: The rank's lateral sides in the full numbering, or None for every side.
        n_elems_full: The mesh's element count, or None for the grid's.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.
        owned_mask: The ownership indicator per element of ``grid``, or None.
        lateral_owned_mask: The ownership indicator per lateral side, or None.
        u_cotangent: Whether the velocity's cotangent ``J^T lam`` is appended.
        fold_nodes: The mesh's node count when ``fg`` is a compact worker's cover, or None.

    Returns:
        The kernel.
    """
    state_of_theta = theta_state(
        static,
        grid,
        fg,
        live,
        names,
        lateral_traced=lateral_traced,
        elem_select=elem_select,
        lateral_select=lateral_select,
        n_elems_full=n_elems_full,
        fold_nodes=fold_nodes,
    )

    def cotangent_of_theta(
        u_s: "jax.Array",
        lam: "jax.Array",
        cell_m_: "np.ndarray",
        sel_: "FemGeometrySelection | None",
        lat_: tuple | None,
        geom: tuple,
        state: tuple,
        *live_args: "jax.Array",
        diss_bar: "jax.Array | None" = None,
    ) -> tuple:
        (ff, coords, ew, lw), pull, (dv, lat_nodes, nc_traced, lat_valid, lat_owned) = jax.vjp(
            lambda *la: state_of_theta(cell_m_, sel_, lat_, *la), *live_args, has_aux=True
        )
        # The lateral owned mask is traced data when the padded tuple carries it: it is per row of
        # the lateral map, which moves with the sideset, so a closed-over copy would bake one
        # state's front into the executable; the factory's argument is the fallback for a caller
        # that hands the head's unpadded five-tuple
        if lat_owned is None and lateral_owned_mask is not None:
            lat_owned = jnp.asarray(lateral_owned_mask)
        outs = fo_residual_cotangent(
            u_s,
            grid,
            ff,
            lam,
            geom,
            state,
            dirichlet_values=dv,
            coords=coords,
            elem_weight=ew,
            node_constraint=nc_traced,
            lateral_weight=lw,
            lateral_nodes=lat_nodes,
            lateral_valid=lat_valid,
            elem_block=elem_block,
            weight_cotangents=state_of_theta.weights_of_theta,
            # the element dissipation's θ-pullback rides this traversal
            diss_bar=diss_bar,
            # the cover-with-mask spelling: the kernel walks the rank's local cover and a non-owned
            # element's cotangent is zeroed on the element axis
            owned_mask=None if owned_mask is None else jnp.asarray(owned_mask),
            lateral_owned_mask=lat_owned,
            u_cotangent=u_cotangent,
            fold_nodes=fold_nodes,
        )
        ff_bar, coords_bar, ew_bar, lw_bar = outs[:4]
        # a weight that is a leaf of the state map's output but not a function of
        # theta (the host constant handed through `lat_`) still needs a cotangent
        # of its shape for the pullback's structure; zeros, which it ignores
        if ew is not None and ew_bar is None:
            ew_bar = jnp.zeros_like(ew)
        if lw is not None and lw_bar is None:
            lw_bar = jnp.zeros_like(lw)
        theta_bar = pull((ff_bar, coords_bar, ew_bar, lw_bar))
        return (theta_bar, outs[4]) if u_cotangent else theta_bar

    return cotangent_of_theta


def geometry_tangent(
    grad: jax.Array, qmeas: jax.Array, xc_dot: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The forward dual of :func:`geometry_pullback`.

    ``(dgrad, dqmeas)`` from ``xc_dot`` (6, 3) using only the retained ``(grad, qmeas)``. From that
    derivation, per quadrature point: ``dG = −G dXᵀ G`` and ``d(w|det J|) = w|det J| ⟨G, dX⟩``.
    Gated against ``jax.jvp`` of :func:`qp_geometry` by the same row that holds the pullback.

    Args:
        grad: The physical basis gradients at the QPs.
        qmeas: The integration measure at the QPs.
        xc_dot: The coordinates' direction, ``(6, 3)``.

    Returns:
        ``(dgrad, dqmeas)``.
    """
    m3 = jnp.einsum("nk,qnj->qkj", xc_dot, grad)  # dXᵀ G per QP
    g_dot = -jnp.einsum("qnk,qkj->qnj", grad, m3)
    qm_dot = qmeas * jnp.einsum("qnk,nk->q", grad, xc_dot)
    return g_dot, qm_dot


def state_tangent(
    mu: "jax.Array",
    l_a: "jax.Array",
    l_e: "jax.Array",
    l_k: "jax.Array",
    p: "ArrayLike",
    a_d: "jax.Array | None",
    eps_d: "jax.Array",
    kq_d: "jax.Array | None",
) -> "tuple[jax.Array, jax.Array, jax.Array, jax.Array]":
    """``dS`` along a direction, in closed form from ``S``.

    ``S = (μ, ∂μ/∂A, ∂μ/∂ε², ∂μ/∂k)`` is the stiffened Glen law ``μ = A (ε² + ff)^p e^k``
    (`viscosity_qp`; ``p = (1/n − 1)/2``) and its three partials, evaluated once per state by
    `jax.linearize` and retained; its tangent needs the law's second partials, and every one of them
    is a product of values already in ``S`` (`tests/unit/test_fo_geometry_pullback.py` holds each
    identity to `jax.hessian` at round-off):

        ∂²μ/∂A²  ≡ 0            ∂²μ/∂A∂k  = ∂μ/∂A          ∂²μ/∂ε²∂k = ∂μ/∂ε²
        ∂²μ/∂k²  = μ            ∂²μ/∂A∂ε² = (∂μ/∂ε²)/A = ∂μ/∂ε²·∂μ/∂A/μ
        ∂²μ/∂(ε²)² = (∂μ/∂ε²)(p − 1)/(ε² + ff) = (∂μ/∂ε²)² (p − 1)/(μ p)

    About eight multiplies and divides per QP, no transcendental, no table, no per-state build: a
    retained `jax.hessian` table of the law would cost memory per element and a build at every moved
    state. This is the geometry pullback's treatment (compact, hand-written, gated against AD)
    applied to the law's second partials while its first partials keep one `linearize` per state,
    because the transcendental is what that buys. ``a_d`` may be None (the flow factor does not
    move) and so may ``kq_d`` (the stiffening does not); ``eps_d`` always moves with ``du``.

    Args:
        mu: The viscosity at each QP.
        l_a: The viscosity's partial in the flow factor.
        l_e: The viscosity's partial in the effective strain.
        l_k: The viscosity's partial in the stiffening log.
        p: The law's exponent ``(1/n - 1)/2``.
        a_d: The flow factor's direction, or None.
        eps_d: The effective strain's direction.
        kq_d: The stiffening log's direction, or None.

    Returns:
        ``dS``.
    """
    inv_mu = 1.0 / mu
    h_ae = l_e * l_a * inv_mu
    h_ee = l_e * l_e * ((p - 1.0) / p) * inv_mu

    def comb(ca: "jax.Array | None", ce: "jax.Array", ck: "jax.Array") -> "jax.Array":
        out = ce * eps_d
        if a_d is not None and ca is not None:
            out = out + ca * a_d[:, None]
        if kq_d is not None:
            out = out + ck * kq_d
        return out

    mu_d = comb(l_a, l_e, l_k)
    la_d = comb(None, h_ae, l_a)  # ∂²μ/∂A² ≡ 0
    le_d = comb(h_ae, h_ee, l_e)
    lk_d = comb(l_a, l_e, mu)
    return mu_d, la_d, le_d, lk_d


def fo_residual_tangent(
    u: jax.Array,
    grid: FOGrid,
    fields: dict,
    fields_dot: dict,
    geometry: tuple,
    state: tuple,
    *,
    dirichlet_values: jax.Array | None = None,
    coords: jax.Array | None = None,
    coords_dot: jax.Array | None = None,
    elem_weight: jax.Array | None = None,
    elem_weight_dot: jax.Array | None = None,
    node_constraint: jax.Array | None = None,
    lateral_weight: jax.Array | None = None,
    lateral_weight_dot: jax.Array | None = None,
    lateral_nodes: jax.Array | None = None,
    lateral_valid: jax.Array | None = None,
    elem_block: int | None = ELEM_BLOCK,
) -> jax.Array:
    """The residual's tangent in its fields, coordinates and weights, at fixed ``u``.

    ``(∂F/∂(fields, coords, elem_weight, lateral_weight)) · (dots)`` at fixed ``u``: the
    tangent-linear's right-hand side as a forward contraction over the retained linearization state.
    ``(n_nodes, 2)``, traced.

    The mirror of :func:`fo_residual_cotangent`, one mode over. That kernel is the transpose of the
    element physics at fixed ``(G, qmeas, S)``; this is its forward application, and every step has
    its dual there: the geometry's tangent in closed form from the table
    (:func:`geometry_tangent`), the strain and effective-strain tangents,
    ``dμ = μ_A dA + μ_ε dε² + μ_k dk`` from ``S`` (the law is not re-evaluated; its three partials
    are the retained state), the flow factor's own jvp on a thermal deck, the stress map's jvp with
    ``(ugrad, μ, G, qmeas, s)`` as arguments, then the capacity weight (and its tangent under the
    variant), the scatter, the basal kernel per side by ``jax.jvp`` at fixed ``u_b``, the lateral BC
    as a whole, and the linear tail ``(1 − w)`` with the SDBC rows zeroed. Forward mode carries no
    tape, so the cotangent kernel's memory saving does not apply here; what this removes is the
    geometry rebuild and the law's re-evaluation a closure's jvp pays. The cross-implementation row
    holds it to ``jax.jvp`` of the closure on every declared parameter.

    ``fields_dot`` may omit a key (a zero tangent); ``coords_dot`` / the weight dots ``None`` mean
    zero and skip their terms (a Python branch, so a caller that has no variant weights emits no
    dead work).

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        fields_dot: The fields' direction.
        geometry: The per-state QP geometry table ``(grad, qmeas)``.
        state: The retained linearization state ``(mu, dmu_dA, dmu_deps, dmu_dk)``.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        coords: The node coordinates, or None for the grid's.
        coords_dot: The coordinates' direction, or None.
        elem_weight: The capacity weight per element, or None.
        elem_weight_dot: The element weight's direction, or None.
        node_constraint: The capacity constraint weight per node, or None.
        lateral_weight: The lateral boundary condition's weight per side, or None.
        lateral_weight_dot: The lateral weight's direction, or None.
        lateral_nodes: Each lateral side's quad-face nodes, or None to read them through ``conn``.
        lateral_valid: Whether each lateral side is valid, or None.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.

    Returns:
        The tangent, ``(n_nodes, 2)``.
    """
    rho_g = grid.rho_ice * _G
    u_raw = jnp.asarray(u, dtype=jnp.float64)
    ncw = node_w(grid, node_constraint)
    u = apply_dirichlet(u_raw, grid, dirichlet_values, node_constraint=node_constraint)
    comps = tuple(grid.dirichlet_comps)
    conn = jnp.asarray(grid.conn)
    coords = jnp.asarray(grid.coords if coords is None else coords)
    n_nodes = int(coords.shape[0])
    coords_dot = (
        jnp.zeros_like(coords) if coords_dot is None else jnp.asarray(coords_dot, jnp.float64)
    )

    def fdot(key: str) -> jax.Array:
        v = fields_dot.get(key)
        return jnp.zeros_like(jnp.asarray(fields[key])) if v is None else jnp.asarray(v)

    s_n, s_d = jnp.asarray(fields["surface"]), fdot("surface")
    k_n, k_d = jnp.asarray(fields["stiffness_log"]), fdot("stiffness_log")
    thermal = grid.flow_rate_type == "temperature"
    te_all = jnp.asarray(fields["temperature_el"]) if thermal else jnp.zeros(int(conn.shape[0]))
    te_d = fdot("temperature_el") if thermal else jnp.zeros(int(conn.shape[0]))
    _qw, nb, _dnb = layered_rule(grid)
    nbj = jnp.asarray(nb)
    xc, xc_d = coords[conn], coords_dot[conn]
    g_tab, qm_tab = geometry
    mu_tab, la_tab, le_tab, lk_tab = state
    ew = elem_w(grid, elem_weight)
    ew_d = None if elem_weight_dot is None else jnp.asarray(elem_weight_dot, jnp.float64)

    def _to_nodes(vals_e: jax.Array, idx: jax.Array) -> jax.Array:
        return jax.ops.segment_sum(vals_e.reshape((-1,) + vals_e.shape[2:]), idx.ravel(), n_nodes)

    def stress_block(
        ug: "jax.Array", m: "jax.Array", g: "jax.Array", qm: "jax.Array", se: "jax.Array"
    ) -> "jax.Array":
        return jax.vmap(
            lambda ug1, m1, g1, qm1, s1: _volume_stress(
                ug1, m1, g1 * qm1[:, None, None], nbj * qm1[:, None], g1, s1, rho_g
            )
        )(ug, m, g, qm, se)

    def one_block(
        ue: "jax.Array",
        xe: "jax.Array",
        xe_d: "jax.Array",
        g: "jax.Array",
        qm: "jax.Array",
        mu: "jax.Array",
        l_a: "jax.Array",
        l_e: "jax.Array",
        l_k: "jax.Array",
        se: "jax.Array",
        se_d: "jax.Array",
        te: "jax.Array",
        te_dd: "jax.Array",
        ke: "jax.Array",
        ke_d: "jax.Array",
    ) -> tuple:
        g_d, qm_d = jax.vmap(geometry_tangent)(g, qm, xe_d)
        ugrad0 = jax.vmap(strain_rates)(ue, g)
        ugrad_d = jax.vmap(strain_rates)(ue, g_d)
        eps_d = jax.vmap(lambda a, b: jax.jvp(effective_strain, (a,), (b,))[1])(ugrad0, ugrad_d)
        kq_d = jnp.einsum("bn,qn->bq", ke_d, nbj)
        mu_d = l_e * eps_d + l_k * kq_d
        if thermal:
            _, a_d = jax.jvp(
                lambda te_, xe_, se_, qm_: flow_factor_el(
                    grid, {"temperature_el": te_}, xe_, se_, None, qmeas=qm_, s_el=se_
                ),
                (te, xe, se, qm),
                (te_dd, xe_d, se_d, qm_d),
            )
            mu_d = mu_d + l_a * a_d[:, None]
        r_b, r_d = jax.jvp(stress_block, (ugrad0, mu, g, qm, se), (ugrad_d, mu_d, g_d, qm_d, se_d))
        return r_b, r_d

    r_b, r_d = map_elements(
        one_block,
        (
            u[conn],
            xc,
            xc_d,
            g_tab,
            qm_tab,
            mu_tab,
            la_tab,
            le_tab,
            lk_tab,
            s_n[conn],
            s_d[conn],
            te_all,
            te_d,
            k_n[conn],
            k_d[conn],
        ),
        elem_block,
        batched=True,
    )
    r_el_d = r_d if ew is None else r_d * ew[:, None, None]
    if ew_d is not None:
        r_el_d = r_el_d + r_b * ew_d[:, None, None]
    res = jnp.zeros((n_nodes, 2))
    res = res.at[:, 0].add(_to_nodes(r_el_d[..., 0][..., None], conn)[:, 0])
    res = res.at[:, 1].add(_to_nodes(r_el_d[..., 1][..., None], conn)[:, 0])

    # ---- basal friction: the per-side jvp of the basal kernel at fixed u_b -------
    basal_elems = jnp.asarray(grid.basal_elems)
    bnodes = conn[basal_elems][:, jnp.asarray(np.array(WEDGE_BOTTOM))]
    tw, tb = (jnp.asarray(x) for x in basal_rule(grid))
    h_n, h_d = jnp.asarray(fields["thickness"]), fdot("thickness")
    b_n, b_d = jnp.asarray(fields["bed"]), fdot("bed")
    mu_n, mu_dn = jnp.asarray(fields["mu"]), fdot("mu")
    ne_n, ne_d = jnp.asarray(fields["n_eff"]), fdot("n_eff")

    def one_b(
        ub: "jax.Array",
        bce: "jax.Array",
        hb: "jax.Array",
        bb: "jax.Array",
        mb: "jax.Array",
        neb: "jax.Array",
        bce_d: "jax.Array",
        hb_d: "jax.Array",
        bb_d: "jax.Array",
        mb_d: "jax.Array",
        neb_d: "jax.Array",
    ) -> tuple:
        return jax.jvp(
            lambda bce_, hb_, bb_, mb_, neb_: basal_kernel(
                ub, bce_, hb_, bb_, mb_, neb_, tw, tb, grid
            ),
            (bce, hb, bb, mb, neb),
            (bce_d, hb_d, bb_d, mb_d, neb_d),
        )

    rb, rb_d = jax.vmap(one_b)(
        u[bnodes],
        coords[bnodes],
        h_n[bnodes],
        b_n[bnodes],
        mu_n[bnodes],
        ne_n[bnodes],
        coords_dot[bnodes],
        h_d[bnodes],
        b_d[bnodes],
        mu_dn[bnodes],
        ne_d[bnodes],
    )
    rb_el_d = rb_d if ew is None else rb_d * ew[basal_elems][:, None, None]
    if ew_d is not None:
        rb_el_d = rb_el_d + rb * ew_d[basal_elems][:, None, None]
    res = res.at[:, 0].add(_to_nodes(rb_el_d[..., 0][..., None], bnodes)[:, 0])
    res = res.at[:, 1].add(_to_nodes(rb_el_d[..., 1][..., None], bnodes)[:, 0])

    # ---- lateral floating BC: u-independent, its jvp as a whole ------------------
    n_lateral = (
        int(grid.lateral_elems.size) if lateral_nodes is None else int(lateral_nodes.shape[0])
    )
    if n_lateral:

        def lateral(
            coords_: "jax.Array", h_: "jax.Array", s_: "jax.Array", lw_: "jax.Array | None"
        ) -> "jax.Array":
            stress, nhat, qb, lseg = _lateral_traction(
                grid, coords_, h_, s_, lw_, lateral_nodes, lateral_valid, conn
            )
            out = jnp.zeros((n_nodes, 2))
            for d in range(2):
                rl = jnp.einsum("lq,qn->ln", stress * nhat[..., d], qb)
                out = out.at[:, d].add(jax.ops.segment_sum(rl.ravel(), lseg.ravel(), n_nodes))
            return out

        if lateral_weight_dot is not None:
            _, r_l = jax.jvp(
                lateral,
                (coords, h_n, s_n, lateral_weight),
                (coords_dot, h_d, s_d, jnp.asarray(lateral_weight_dot, jnp.float64)),
            )
        else:
            _, r_l = jax.jvp(
                lambda c_, h_, s_: lateral(c_, h_, s_, lateral_weight),
                (coords, h_n, s_n),
                (coords_dot, h_d, s_d),
            )
        res = res + r_l

    # ---- the linear tail: (1 - w) F + w u_raw, u fixed; the SDBC rows are zero -----
    if ncw is not None:
        res = (1.0 - ncw)[:, None] * res
    if grid.dirichlet_nodes.size and comps:
        for c in comps:
            res = res.at[jnp.asarray(grid.dirichlet_nodes), c].set(0.0)
    return res


def fo_residual_tangent_of_theta(
    static: "FOStatic",
    grid: FOGrid,
    fg: "FemGrid | FOSweepFem",
    live: tuple,
    names: tuple,
    *,
    lateral_traced: bool = False,
    elem_select: "np.ndarray | None" = None,
    lateral_select: "np.ndarray | None" = None,
    n_elems_full: "int | None" = None,
    elem_block: int | None = ELEM_BLOCK,
    owned_mask: "np.ndarray | None" = None,
    lateral_owned_mask: "np.ndarray | None" = None,
    fold_nodes: "int | None" = None,
) -> "Callable[..., jax.Array]":
    """The kernel of the residual's tangent with respect to theta.

    The tangent's kernel: ``(u*, masks, geometry, state, theta, dtheta) -> (dF/dtheta) dtheta``
    on ``grid``'s elements: :func:`fo_residual_tangent` over the retained tables, pushed forward
    through the θ-state map's own ``jax.jvp``, with the partition arguments, the ``live`` /
    ``names`` convention and the output of ``jax.jvp`` over :func:`fo_residual_of_theta`, which it
    replaces on the tangent path. The cover-with-masks convention of :func:`fo_residual_of_theta`
    applies: the owned masks multiply the weights and their tangents.

    Args:
        static: The FO head's static: the structure the construction found.
        grid: The FO grid.
        fg: The FEM grid's structure.
        live: The theta entries that are live (not None).
        names: The theta entries' field names.
        lateral_traced: Whether the lateral weight is recomputed in the graph.
        elem_select: The rank's elements in the full numbering, or None for every element.
        lateral_select: The rank's lateral sides in the full numbering, or None for every side.
        n_elems_full: The mesh's element count, or None for the grid's.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.
        owned_mask: The ownership indicator per element of ``grid``, or None.
        lateral_owned_mask: The ownership indicator per lateral side, or None.
        fold_nodes: The mesh's node count when ``fg`` is a compact worker's cover, or None.

    Returns:
        The kernel.
    """
    state_of_theta = theta_state(
        static,
        grid,
        fg,
        live,
        names,
        lateral_traced=lateral_traced,
        elem_select=elem_select,
        lateral_select=lateral_select,
        n_elems_full=n_elems_full,
        fold_nodes=fold_nodes,
    )
    om = None if owned_mask is None else jnp.asarray(owned_mask, dtype=jnp.float64)
    ramp_on, lat_on = state_of_theta.weights_of_theta

    def tangent_of_theta(
        u_s: "jax.Array",
        cell_m_: "np.ndarray",
        sel_: "FemGeometrySelection | None",
        lat_: tuple | None,
        geom: tuple,
        state: tuple,
        primals: "tuple[jax.Array, jax.Array, jax.Array]",
        tangents: "tuple[jax.Array, jax.Array, jax.Array]",
    ) -> "jax.Array":
        (ff, coords, ew, lw), (ff_d, coords_d, ew_d, lw_d), aux = jax.jvp(
            lambda *la: state_of_theta(cell_m_, sel_, lat_, *la),
            tuple(primals),
            tuple(tangents),
            has_aux=True,
        )
        dv, lat_nodes, nc_traced, lat_valid, lat_owned = aux
        if lat_owned is None and lateral_owned_mask is not None:
            lat_owned = jnp.asarray(lateral_owned_mask, dtype=jnp.float64)
        ew_m, lw_m = _owned_weights(ew, lw, om, lat_owned)
        # a weight's tangent is owed only where the weight is a function of theta
        ew_dm = _owned_weights(ew_d, None, om, None)[0] if (ramp_on and ew_d is not None) else None
        lw_dm = None
        if lat_on and lw_d is not None:
            lw_dm = _owned_weights(None, lw_d, None, lat_owned)[1]
        return fo_residual_tangent(
            u_s,
            grid,
            ff,
            ff_d,
            geom,
            state,
            dirichlet_values=dv,
            coords=coords,
            coords_dot=coords_d,
            elem_weight=ew_m,
            elem_weight_dot=ew_dm,
            node_constraint=nc_traced,
            lateral_weight=lw_m,
            lateral_weight_dot=lw_dm,
            lateral_nodes=lat_nodes,
            lateral_valid=lat_valid,
            elem_block=elem_block,
        )

    return tangent_of_theta


def fo_residual_second_order(
    u: jax.Array,
    grid: FOGrid,
    fields: dict,
    fields_dot: dict,
    lam: jax.Array,
    du: jax.Array,
    geometry: tuple,
    state: tuple,
    *,
    dirichlet_values: jax.Array | None = None,
    coords: jax.Array | None = None,
    coords_dot: jax.Array | None = None,
    elem_weight: jax.Array | None = None,
    elem_weight_dot: jax.Array | None = None,
    node_constraint: jax.Array | None = None,
    lateral_weight: jax.Array | None = None,
    lateral_weight_dot: jax.Array | None = None,
    lateral_nodes: jax.Array | None = None,
    lateral_valid: jax.Array | None = None,
    elem_block: int | None = ELEM_BLOCK,
    weight_cotangents: tuple[bool, bool] | None = None,
    owned_mask: jax.Array | None = None,
    lateral_owned_mask: jax.Array | None = None,
    diss_bar: jax.Array | None = None,
    fold_nodes: int | None = None,
) -> tuple:
    """The HVP's two second-order residual terms from one traversal of the retained tables.

    ``d/dε [ λᵀ ∂F/∂(fields, coords, weights) ]`` and ``d/dε [ Jᵀλ ]`` along
    ``(du, dfields, dcoords, dweights)`` at fixed ``λ``. Returns the primal cotangent beside its
    tangent, ``((fields_bar, coords_bar, ew_bar, lw_bar, u_bar), (…_dot))``, because the θ-state
    map's pullback is nonlinear in θ and its directional derivative needs both.

    Why this is not the recompute mode. `fo_residual_cotangent`'s recompute mode under `jax.jvp`
    re-forms the QP geometry and the viscosity law with its partials per block, at several times the
    sweep's FLOPs, because the fill's ``S`` alone does not give ``dS`` along a direction. The law's
    second partials are closed form in ``S`` (:func:`state_tangent`):
    ``dS = ∂S/∂(A, ε², k) · (dA, dε², dk)`` where ``∂μ/∂·`` is ``S`` itself and every second partial
    is a product of its entries; and the geometry's tangent is closed-form from the first-order
    table (:func:`geometry_tangent`), because coordinates enter the element Jacobian linearly. So
    per block this kernel forms the tables' tangents from retained data and the direction, and takes
    `jax.jvp` of the same block body the sweep runs (:func:`_retained_cotangent_block`): forward
    mode over the explicit transpose, with nothing recomputed. The stage-3 term that moves with
    ``dλ`` is linear and is not here: it is the first-order sweep at ``λ := dλ`` (`hvp_stage` 31).

    What moves and what is closed over. A block input whose tangent is absent (``None``: a parameter
    the factory knows to be dead for this ``live`` set: the coordinates unless thickness or bed is
    live, the temperature unless it or thickness is, the stiffening log unless its factor is) is
    closed over by the jvp rather than handed a zero tangent, so the inversion's own ``wrt``
    (muFriction, stiffnessFactor) pays no geometry tangent at all. ``λ`` is always closed over;
    under the variant its element weighting has a tangent (``elem_weight_dot``), and the body is
    linear in the cotangent it is handed, so that term is one more evaluation of the body at
    ``λ·dw``.

    The non-volume half (the basal kernel per side and the lateral BC) is `jax.jvp` of
    :func:`_basal_and_lateral_cotangents` as a whole (small); the linear tail is transposed by hand
    as the cotangent kernel transposes it. The cross-implementation row holds the whole to `jax.jvp`
    of the recompute kernel along ``(du, dθ)`` at 1e-10.

    ``diss_bar`` superposes the element dissipation's second order onto this traversal, exactly as
    it superposes the first order onto :func:`fo_residual_cotangent`'s. The heating export's
    cotangent lands on the same per-QP slots ``λ`` seeds (:func:`_retained_cotangent_block`'s step
    5b), and everything below them is this kernel's own chain, so its second derivative is one more
    seed and no second walk. Two things make it free rather than merely cheap: ``diss_bar`` is a
    constant of the linearization (the heat chain after the element kernel is linear with
    structure-only coefficients, so it does not move with θ), and the block body is linear in both
    seeds it is handed, so under the variant its capacity-weight tangent rides the same extra
    evaluation ``λ``'s does. The u-part comes back in the ``u_bar`` channel and the θ-part in the
    others, which is the same split the first order has.

    Args:
        u: The velocity per node and component [m/yr], on the grid's node ordering.
        grid: The FO grid.
        fields: The FO fields in MALI's names.
        fields_dot: The fields' direction.
        lam: The cotangent per node and component.
        du: The velocity's direction.
        geometry: The per-state QP geometry table ``(grad, qmeas)``.
        state: The retained linearization state ``(mu, dmu_dA, dmu_deps, dmu_dk)``.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        coords: The node coordinates, or None for the grid's.
        coords_dot: The coordinates' direction, or None.
        elem_weight: The capacity weight per element, or None.
        elem_weight_dot: The element weight's direction, or None.
        node_constraint: The capacity constraint weight per node, or None.
        lateral_weight: The lateral boundary condition's weight per side, or None.
        lateral_weight_dot: The lateral weight's direction, or None.
        lateral_nodes: Each lateral side's quad-face nodes, or None to read them through ``conn``.
        lateral_valid: Whether each lateral side is valid, or None.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.
        weight_cotangents: Whether each weight's cotangent is owed, ``(elem, lateral)``, or None for
            whenever the weight is traced.
        owned_mask: The ownership indicator per element of ``grid``, or None.
        lateral_owned_mask: The ownership indicator per lateral side, or None.
        diss_bar: The element dissipation's cotangent per element, or None.
        fold_nodes: The mesh's node count when ``fg`` is a compact worker's cover, or None.

    Returns:
        ``((fields_bar, coords_bar, ew_bar, lw_bar, u_bar), (...)_dot)``.
    """
    rho_g = grid.rho_ice * _G
    u_raw = jnp.asarray(u, dtype=jnp.float64)
    du_raw = jnp.asarray(du, dtype=jnp.float64)
    ncw = node_w(grid, node_constraint)
    u_b, du_b = jax.jvp(
        lambda uu: apply_dirichlet(uu, grid, dirichlet_values, node_constraint=node_constraint),
        (u_raw,),
        (du_raw,),
    )
    comps = tuple(grid.dirichlet_comps)
    conn = jnp.asarray(grid.conn)
    coords = jnp.asarray(grid.coords if coords is None else coords)
    n_nodes = int(coords.shape[0])
    coords_dot = None if coords_dot is None else jnp.asarray(coords_dot, dtype=jnp.float64)

    # ---- the linear tail, transposed first (the cotangent kernel's own order) ----
    lam = jnp.asarray(lam, dtype=jnp.float64)
    if grid.dirichlet_nodes.size and comps:
        for c in comps:
            lam = lam.at[jnp.asarray(grid.dirichlet_nodes), c].set(0.0)
    lam_z = lam
    if ncw is not None:
        lam = (1.0 - ncw)[:, None] * lam

    def _to_nodes(vals_e: jax.Array, idx: jax.Array) -> jax.Array:
        return jax.ops.segment_sum(vals_e.reshape((-1,) + vals_e.shape[2:]), idx.ravel(), n_nodes)

    def fdot(key: str) -> "jax.Array | None":
        v = fields_dot.get(key)
        return None if v is None else jnp.asarray(v, dtype=jnp.float64)

    _qw, nb, _dnb = layered_rule(grid)
    nbj = jnp.asarray(nb)
    xc = coords[conn]
    g_tab, qm_tab = geometry
    mu_tab, la_tab, le_tab, lk_tab = state
    p_glen = 0.5 * (1.0 / grid.n_glen - 1.0)  # the law's exponent: dS is closed-form in it
    ew = elem_w(grid, elem_weight)
    ew_d = None if elem_weight_dot is None else jnp.asarray(elem_weight_dot, dtype=jnp.float64)
    if weight_cotangents is None:
        weight_cotangents = (elem_weight is not None, lateral_weight is not None)
    ew_traced, lw_traced = (bool(weight_cotangents[0]), bool(weight_cotangents[1]))
    om = None if owned_mask is None else jnp.asarray(owned_mask, dtype=jnp.float64)
    lam_e = lam[conn]
    lam_w = lam_e if ew is None else lam_e * ew[:, None, None]
    lam_w_d = None if ew_d is None else lam_e * ew_d[:, None, None]
    if om is not None:
        lam_w = lam_w * om[:, None, None]
        lam_e = lam_e * om[:, None, None]
        if lam_w_d is not None:
            lam_w_d = lam_w_d * om[:, None, None]
    # the dissipation's seed, weighted and masked exactly as `lam_w` is: the export multiplies its
    # output by the capacity weight, so its cotangent carries it too
    c_diss = 4.0 / _SPY
    d_bar_w = d_bar_w_d = None
    if diss_bar is not None:
        d_bar_w = jnp.asarray(diss_bar, dtype=jnp.float64)
        if ew_d is not None:
            d_bar_w_d = d_bar_w * ew_d
        if ew is not None:
            d_bar_w = d_bar_w * ew
        if om is not None:
            d_bar_w = d_bar_w * om
            if d_bar_w_d is not None:
                d_bar_w_d = d_bar_w_d * om
    thermal = grid.flow_rate_type == "temperature"
    s_n, s_d = jnp.asarray(fields["surface"]), fdot("surface")
    k_d = fdot("stiffness_log")  # the log itself enters only through S and the Hessian
    te_all = jnp.asarray(fields["temperature_el"]) if thermal else jnp.zeros(int(conn.shape[0]))
    te_d = fdot("temperature_el") if thermal else None

    fixed = dict(
        ue=u_b[conn],
        xe=xc,
        g=g_tab,
        qm=qm_tab,
        mu=mu_tab,
        la=la_tab,
        le=le_tab,
        lk=lk_tab,
        se=s_n[conn],
        te=te_all,
        lw=lam_w,
    )
    if d_bar_w is not None:
        fixed["dw"] = d_bar_w
    dots = dict(ue_d=du_b[conn])
    if coords_dot is not None:
        dots["xe_d"] = coords_dot[conn]
    if s_d is not None:
        dots["se_d"] = s_d[conn]
    if te_d is not None:
        dots["te_d"] = te_d
    if k_d is not None:
        dots["ke_d"] = k_d[conn]
    if lam_w_d is not None:
        dots["lw_d"] = lam_w_d
    if d_bar_w_d is not None:
        dots["dw_d"] = d_bar_w_d
    keys = list(fixed) + list(dots)
    xs = tuple(fixed.values()) + tuple(dots.values())

    def one_block(*blk: "jax.Array") -> tuple:
        b = dict(zip(keys, blk))
        g, qm = b["g"], b["qm"]
        # ---- the tables' tangents, in closed form from the retained data ----------
        g_d = qm_d = None
        if "xe_d" in b:
            g_d, qm_d = jax.vmap(geometry_tangent)(g, qm, b["xe_d"])
        ugrad0 = jax.vmap(strain_rates)(b["ue"], g)
        ugrad_d = jax.vmap(strain_rates)(b["ue_d"], g)
        if g_d is not None:
            ugrad_d = ugrad_d + jax.vmap(strain_rates)(b["ue"], g_d)
        eps_d = jax.vmap(lambda a, t: jax.jvp(effective_strain, (a,), (t,))[1])(ugrad0, ugrad_d)
        kq_d = jnp.einsum("bn,qn->bq", b["ke_d"], nbj) if "ke_d" in b else None
        a_d = None
        if thermal and any(k in b for k in ("te_d", "xe_d", "se_d")):
            _, a_d = jax.jvp(
                lambda te_, xe_, se_, qm_: flow_factor_el(
                    grid, {"temperature_el": te_}, xe_, se_, None, qmeas=qm_, s_el=se_
                ),
                (b["te"], b["xe"], b["se"], qm),
                (
                    b.get("te_d", jnp.zeros_like(b["te"])),
                    b.get("xe_d", jnp.zeros_like(b["xe"])),
                    b.get("se_d", jnp.zeros_like(b["se"])),
                    jnp.zeros_like(qm) if qm_d is None else qm_d,
                ),
            )
        # dS = ∂S/∂(A, ε², k)·(dA, dε², dk), in closed form from S (`state_tangent`)
        mu_d, la_d, le_d, lk_d = state_tangent(
            b["mu"], b["la"], b["le"], b["lk"], p_glen, a_d, eps_d, kq_d
        )
        # ---- forward mode over the retained block body; the inputs that move are
        # its arguments, everything else — λ above all — is closed over ------------
        prim = dict(
            ue=b["ue"],
            xe=b["xe"],
            g=g,
            qm=qm,
            mu=b["mu"],
            la=b["la"],
            le=b["le"],
            lk=b["lk"],
            se=b["se"],
            te=b["te"],
        )
        tang: dict = dict(ue=b["ue_d"], mu=mu_d, la=la_d, le=le_d, lk=lk_d)
        if g_d is not None:
            tang.update(xe=b["xe_d"], g=g_d, qm=qm_d)
        if "se_d" in b:
            tang["se"] = b["se_d"]
        if "te_d" in b:
            tang["te"] = b["te_d"]
        moving = [k for k in prim if k in tang]

        def body(
            *vals: "jax.Array", le_: "jax.Array" = b["lw"], dw_: "jax.Array | None" = b.get("dw")
        ) -> tuple:
            p = dict(prim)
            p.update(zip(moving, vals))
            return _retained_cotangent_block(
                p["ue"],
                p["xe"],
                p["g"],
                p["qm"],
                p["mu"],
                p["la"],
                p["le"],
                p["lk"],
                p["se"],
                p["te"],
                le_,
                grid=grid,
                nbj=nbj,
                rho_g=rho_g,
                thermal=thermal,
                ew_traced=ew_traced,
                u_cotangent=True,
                diss=dw_,
                c_diss=c_diss,
            )

        outs_p, outs_d = jax.jvp(
            body, tuple(prim[k] for k in moving), tuple(tang[k] for k in moving)
        )
        if "lw_d" in b or "dw_d" in b:
            # the body is linear in both seeds it is handed, so the capacity weight's tangent is one
            # more evaluation at (λ·dw, d̄·dw) with everything else fixed
            extra = body(
                *[prim[k] for k in moving],
                le_=b.get("lw_d", jnp.zeros_like(b["lw"])),
                dw_=b.get("dw_d"),
            )
            outs_d = tuple(d + e for d, e in zip(outs_d, extra))
        return tuple(outs_p) + tuple(outs_d)

    outs = map_elements(one_block, xs, elem_block, batched=True)
    n_out = 5 + (1 if ew_traced else 0)
    outs_p, outs_d = outs[:n_out], outs[n_out:]

    def assemble(o: tuple) -> tuple:
        xc_bar, s_el_bar, te_bar, k_el_bar = o[:4]
        ew_bar = jnp.einsum("enc,enc->e", lam_e, o[4]) if ew_traced else None
        return (
            _to_nodes(xc_bar, conn),
            _to_nodes(s_el_bar, conn),
            te_bar,
            _to_nodes(k_el_bar, conn),
            ew_bar,
            _to_nodes(o[-1], conn),
        )

    _, sb_p, tb_p, kb_p, ewb_p, _ = assemble(outs_p)
    _, sb_d, tb_d, kb_d, ewb_d, _ = assemble(outs_d)

    # ---- basal friction and the lateral BC: the non-volume half's jvp as a whole --
    fkeys = ("surface", "thickness", "bed", "mu", "n_eff")
    f_p = {k: jnp.asarray(fields[k]) for k in fkeys}
    f_d = {k: (jnp.zeros_like(f_p[k]) if fdot(k) is None else fdot(k)) for k in fkeys}
    c_d = jnp.zeros_like(coords) if coords_dot is None else coords_dot
    ew_moving = ew_d is not None
    lw_moving = lateral_weight_dot is not None and lateral_weight is not None
    # the volume's per-element coords cotangent and its tangent ride the jvp, so the coords sum is
    # written out in `_basal_and_lateral_cotangents` in XLA's order (implicit here, XLA merged the
    # volume with the written-out lateral term)
    xv_p = outs_p[0].reshape((-1,) + outs_p[0].shape[2:])
    xv_d = outs_d[0].reshape((-1,) + outs_d[0].shape[2:])
    uv_p = outs_p[-1].reshape((-1,) + outs_p[-1].shape[2:])
    uv_d = outs_d[-1].reshape((-1,) + outs_d[-1].shape[2:])
    bl_prim: list = [u_b, f_p, coords, xv_p, sb_p, uv_p]
    bl_tang: list = [du_b, f_d, c_d, xv_d, sb_d, uv_d]
    if ew_moving:
        bl_prim.append(ew)
        bl_tang.append(ew_d)
    if lw_moving:
        bl_prim.append(jnp.asarray(lateral_weight))
        bl_tang.append(jnp.asarray(lateral_weight_dot, dtype=jnp.float64))

    def bl_fn(
        u_: "jax.Array",
        f_: dict,
        c_: "jax.Array",
        xv_: "jax.Array",
        sv_: "jax.Array",
        uv_: "jax.Array",
        *w: "jax.Array",
    ) -> tuple:
        moving = list(w)
        ew_ = moving.pop(0) if ew_moving else ew
        lw_ = moving.pop(0) if lw_moving else lateral_weight
        return _basal_and_lateral_cotangents(
            u_,
            grid,
            f_,
            lam,
            c_,
            conn,
            ew_,
            ew_traced,
            lw_traced,
            lw_,
            lateral_nodes,
            lateral_valid,
            owned_mask=om,
            lateral_owned_mask=lateral_owned_mask,
            u_cotangent=True,
            fold_nodes=fold_nodes,
            surface_into=(sv_, int(conn.size)),
            coords_into=(conn.ravel(), xv_),
            u_into=(conn.ravel(), uv_),
        )

    (fb, cb, ewb, lwb, ubb), (fb_d, cb_d2, ewb_d2, lwb_d, ubb_d) = jax.jvp(
        bl_fn, tuple(bl_prim), tuple(bl_tang)
    )

    def fields_bar_of(tb: "jax.Array", kb: "jax.Array", fbx: "jax.Array") -> dict:
        out = {
            "surface": fbx["surface"],
            "thickness": fbx["thickness"],
            "bed": fbx["bed"],
            "mu": fbx["mu"],
            "n_eff": fbx["n_eff"],
            "stiffness_log": kb,
        }
        if thermal:
            out["temperature_el"] = tb
        return {k: out.get(k, jnp.zeros_like(jnp.asarray(v))) for k, v in fields.items()}

    def tail(ub: "jax.Array", lam_term: "ArrayLike") -> "jax.Array":
        if ncw is not None:
            ub = (1.0 - ncw)[:, None] * ub + lam_term
        if grid.dirichlet_nodes.size and comps:
            for c in comps:
                ub = ub.at[jnp.asarray(grid.dirichlet_nodes), c].set(0.0)
        return ub

    primal = (
        fields_bar_of(tb_p, kb_p, fb),
        cb,
        (ewb_p + ewb) if ew_traced else None,
        lwb,
        tail(ubb, (ncw[:, None] * lam_z) if ncw is not None else 0.0),
    )
    tangent = (
        fields_bar_of(tb_d, kb_d, fb_d),
        cb_d2,
        (ewb_d + ewb_d2) if ew_traced else None,
        lwb_d,
        tail(ubb_d, 0.0),
    )
    return primal, tangent


def fo_residual_second_order_of_theta(
    static: "FOStatic",
    grid: FOGrid,
    fg: "FemGrid",
    live: tuple,
    names: tuple,
    *,
    lateral_traced: bool = False,
    elem_select: "np.ndarray | None" = None,
    lateral_select: "np.ndarray | None" = None,
    n_elems_full: "int | None" = None,
    elem_block: int | None = ELEM_BLOCK,
    owned_mask: "np.ndarray | None" = None,
    lateral_owned_mask: "np.ndarray | None" = None,
    moving: "tuple | None" = None,
    fold_nodes: "int | None" = None,
) -> "Callable[..., tuple]":
    """The retained HVP spelling's kernel.

    ``(u*, λ, du, masks, geometry, state, θ, dθ) -> (d/dε[(dF/dθ)ᵀλ] along (du, dθ) as a tuple over
    ``live``, d/dε[Jᵀλ])`` on ``grid``'s elements: :func:`fo_residual_second_order` over the
    retained tables, with ``dθ`` pushed through the θ-state map's own `jax.jvp` and the result
    pulled back through the map's `jax.vjp` under a second `jax.jvp`, because the pullback is
    nonlinear in θ: ``d/dε[pull_θ(ȳ)] = (∂pull/∂θ)[dθ](ȳ) + pull_θ(ȳ_dot)``, and the kernel returns
    ``ȳ`` beside ``ȳ_dot`` for exactly that. The partition arguments, the ``live`` / ``names``
    convention and the cover-with-masks spelling are the cotangent factory's. The tangents the
    factory knows to be dead for the direction's support ``moving`` (the ``live`` indices the
    direction actually moves, the caller's ``wrt``; every parameter is ``live`` on a template
    backend because `theta` fills all five from the template, so ``live`` alone cannot tell) are
    dropped before they reach the kernel (the coordinates', the temperature's, the stiffening
    log's), so the inversion's own ``wrt`` pays no geometry tangent. A non-moving parameter's
    tangent still travels through the θ-state map's jvp as the zeros the caller hands it (cheap); it
    is the element work the drop saves. ``None`` means every live parameter moves.

    ``diss_bar`` on the returned closure adds the element dissipation's cotangent as a per-block
    seed on the same traversal: the thermal node's second-order term, which rides this kernel
    exactly as its first-order term rides the sweep. `None` is an empty pytree to `jit`, so the
    seeded and unseeded shapes are two cached executables of one kernel, as the sweep's own `diss_`
    is.

    Args:
        static: The FO head's static: the structure the construction found.
        grid: The FO grid.
        fg: The FEM grid's structure.
        live: The theta entries that are live (not None).
        names: The theta entries' field names.
        lateral_traced: Whether the lateral weight is recomputed in the graph.
        elem_select: The rank's elements in the full numbering, or None for every element.
        lateral_select: The rank's lateral sides in the full numbering, or None for every side.
        n_elems_full: The mesh's element count, or None for the grid's.
        elem_block: The element block the kernels walk, or None for the plain ``vmap``.
        owned_mask: The ownership indicator per element of ``grid``, or None.
        lateral_owned_mask: The ownership indicator per lateral side, or None.
        moving: The ``live`` indices the direction moves, or None for all of them.
        fold_nodes: The mesh's node count when ``fg`` is a compact worker's cover, or None.

    Returns:
        The kernel.

    Raises:
        ValueError: If ``moving`` is not a subset of ``live``.
    """
    moving = tuple(live) if moving is None else tuple(moving)
    if any(i not in live for i in moving):
        raise ValueError(f"moving {moving} is not a subset of live {live}")
    state_of_theta = theta_state(
        static,
        grid,
        fg,
        live,
        names,
        lateral_traced=lateral_traced,
        elem_select=elem_select,
        lateral_select=lateral_select,
        n_elems_full=n_elems_full,
        fold_nodes=fold_nodes,
    )
    ramp_on, lat_on = state_of_theta.weights_of_theta
    om = None if owned_mask is None else jnp.asarray(owned_mask)
    # what `fo_state_fields` makes move (read off its construction): the coordinates
    # and the surface from thickness (0) and bed (1); the element temperature from
    # temperature (3) and thickness (0) — `_prism_temperature` takes h; the
    # stiffening log from stiffnessFactor (4) alone
    geom_live = 0 in moving or 1 in moving
    temp_live = 3 in moving or 0 in moving
    stiff_live = 4 in moving

    def second_order_of_theta(
        u_s: "jax.Array",
        lam: "jax.Array",
        du: "jax.Array",
        cell_m_: "np.ndarray",
        sel_: "FemGeometrySelection | None",
        lat_: tuple | None,
        geom: tuple,
        state: tuple,
        prim: tuple,
        tang: tuple,
        diss_bar: "jax.Array | None" = None,
    ) -> tuple:
        (ff, coords, ew, lw), (ff_d, coords_d, ew_d, lw_d), aux = jax.jvp(
            lambda *la: state_of_theta(cell_m_, sel_, lat_, *la),
            tuple(prim),
            tuple(tang),
            has_aux=True,
        )
        dv, lat_nodes, nc_traced, lat_valid, lat_owned = aux
        if lat_owned is None and lateral_owned_mask is not None:
            lat_owned = jnp.asarray(lateral_owned_mask)
        ff_dot = dict(ff_d)
        if not temp_live:
            ff_dot.pop("temperature_el", None)
        if not stiff_live:
            ff_dot.pop("stiffness_log", None)
        if not geom_live:
            for k in ("surface", "thickness", "bed"):
                ff_dot.pop(k, None)
        ybar, ybar_dot = fo_residual_second_order(
            u_s,
            grid,
            ff,
            ff_dot,
            lam,
            du,
            geom,
            state,
            dirichlet_values=dv,
            coords=coords,
            coords_dot=coords_d if geom_live else None,
            elem_weight=ew,
            elem_weight_dot=ew_d if (ramp_on and ew_d is not None) else None,
            node_constraint=nc_traced,
            lateral_weight=lw,
            lateral_weight_dot=lw_d if (lat_on and lw_d is not None) else None,
            lateral_nodes=lat_nodes,
            lateral_valid=lat_valid,
            elem_block=elem_block,
            weight_cotangents=state_of_theta.weights_of_theta,
            owned_mask=om,
            lateral_owned_mask=lat_owned,
            diss_bar=diss_bar,
            fold_nodes=fold_nodes,
        )

        def _shape(yb: tuple) -> tuple:
            ff_bar, coords_bar, ew_bar, lw_bar, _ub = yb
            if ew is not None and ew_bar is None:
                ew_bar = jnp.zeros_like(ew)
            if lw is not None and lw_bar is None:
                lw_bar = jnp.zeros_like(lw)
            return (ff_bar, coords_bar, ew_bar, lw_bar)

        def pull_of(th: tuple, yb: tuple) -> tuple:
            _, pull, _aux = jax.vjp(
                lambda *la: state_of_theta(cell_m_, sel_, lat_, *la), *th, has_aux=True
            )
            return pull(yb)

        _theta_bar, theta_bar_dot = jax.jvp(
            pull_of, (tuple(prim), _shape(ybar)), (tuple(tang), _shape(ybar_dot))
        )
        return tuple(theta_bar_dot), ybar_dot[4]

    return second_order_of_theta
