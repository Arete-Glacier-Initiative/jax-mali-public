"""The case's cost configuration: the numbers of the 4D-Var cost on the case's cells.

A calibrated case carries ``cost.jaxmali`` beside its ``namelist.jaxmali``, in the same syntax
(``key = value``, ``!`` comments). It states the regularization of
`problem.CellSetProblem`; the observation sets, their errors and their scales are the staged sets'
(`observations.cell_sets`). Every key is required, and an unknown key is refused.

=============================  ==============================================================
key                            meaning
=============================  ==============================================================
``tikhonov_friction``          ``α``, the coefficient of ``∫ |∇q_friction|² dA``
``tikhonov_stiffness``         ``α``, the coefficient of ``∫ |∇q_stiffness|² dA``
``background_stiffness``       ``α_b``, the coefficient of ``Σ_S A_i (q_stiffness − q⁰)²``
``background_support_height``  the support ``S``: the cells whose start thickness stands more
                               than this height [m] above flotation
``background_rho_ice``         the ice density flotation is read with there [kg m⁻³]
``background_rho_ocean``       the ocean density flotation is read with there [kg m⁻³]
``control_unit_scale``         ``c``: ``q_f² = c · p_f``, ``p_f`` the model's field (the
                               friction coefficient μ, or ``A^{-1/3}`` times the stiffness
                               factor) in Albany's units, so ``c`` sets the units the
                               coefficients are stated in
=============================  ==============================================================

``q_f`` is the square root of the physical field, so a Tikhonov term on it is the gradient
energy of ``√p_f``. ``q⁰`` is the field at ``z = 0``, the case's own field.
"""

import dataclasses
import re
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from jaxmali.inversion.problem import CellSetProblem

COST_FILENAME = "cost.jaxmali"


@dataclasses.dataclass(frozen=True)
class CostConfig:
    """The values of a case's ``cost.jaxmali`` (the module docstring names each)."""

    tikhonov_friction: float
    tikhonov_stiffness: float
    background_stiffness: float
    background_support_height: float
    background_rho_ice: float
    background_rho_ocean: float
    control_unit_scale: float


def cost_from_text(text: str) -> CostConfig:
    """The `CostConfig` a ``cost.jaxmali`` text states.

    An unknown, repeated or missing key is refused.

    Args:
        text: A ``cost.jaxmali`` text.

    Returns:
        The cost configuration.

    Raises:
        ValueError: If a key is unknown, stated twice or missing, or a value is not finite and at
            least zero.
    """
    fields = {f.name: f for f in dataclasses.fields(CostConfig)}
    values: dict = {}
    for m in re.finditer(r"^\s*(\w+)\s*=\s*(\S+)", text, re.MULTILINE):
        key, raw = m.group(1), m.group(2).strip().strip("'\"")
        if key not in fields:
            raise ValueError(f"{COST_FILENAME}: unknown key {key!r}, the keys are {sorted(fields)}")
        if key in values:
            raise ValueError(f"{COST_FILENAME}: {key} stated twice")
        values[key] = float(raw)
    missing = sorted(
        n for n, f in fields.items() if n not in values and f.default is dataclasses.MISSING
    )
    if missing:
        raise ValueError(f"{COST_FILENAME}: {missing} not stated (no value is defaulted)")
    cfg = CostConfig(**values)
    for n, v in dataclasses.asdict(cfg).items():
        if v is not None and not (np.isfinite(v) and v >= 0.0):
            raise ValueError(f"{COST_FILENAME}: {n} = {v!r} is not a finite value ≥ 0")
    return cfg


def read_cost(path: str) -> CostConfig:
    """The `CostConfig` of the ``cost.jaxmali`` at ``path``.

    Args:
        path: The ``cost.jaxmali`` file.

    Returns:
        The cost configuration.
    """
    with open(path) as f:
        return cost_from_text(f.read())


def background_support(cost: CostConfig, thickness: "np.ndarray", bed: "np.ndarray") -> np.ndarray:
    """Where the start's ice stands above flotation by the background height.

    ``(n_cells,)`` float, 1 where the start's ice stands more than
    ``background_support_height`` above flotation (``H > −b ρ_o / ρ_i + height``), else 0.

    Args:
        cost: The cost configuration.
        thickness: The start's ice thickness per cell [m].
        bed: The bed elevation per cell [m].

    Returns:
        1 where the start's ice stands above flotation by the height, else 0.
    """
    h, b = np.asarray(thickness, float), np.asarray(bed, float)
    rho_i, rho_o = cost.background_rho_ice, cost.background_rho_ocean
    return ((h - (-b * rho_o / rho_i)) > cost.background_support_height).astype(float)


def case_cost_problem(
    base: dict,
    *,
    cost: CostConfig,
    control_fields: "np.ndarray",
    h0: "np.ndarray",
    bed: "np.ndarray",
    sets: tuple,
) -> "CellSetProblem":
    r"""The case's `problem.CellSetProblem`.

    ``base`` holds the `problem.SurfaceVelocityProblem` fields (the mesh's areas and interior
    edges, the eq. 7 prior and its weights, which the trust-region metric reads); ``control_fields``
    ``(2, n_cells)`` the model's fields at ``z = 0`` per control row (the friction scale and the
    stiffness's ``A^{-1/3}``); ``h0`` and ``bed`` the start's thickness and the bed [m];
    ``sets`` the `observations.CellSetTerm`\\ s. The regularized variables are
    ``q_f = √(c p_f 10^{z_f})``, ``c`` the cost's ``control_unit_scale``; the background reads
    the stiffness on `background_support` against its value at ``z = 0``.

    Args:
        base: The `problem.SurfaceVelocityProblem` fields.
        cost: The cost configuration.
        control_fields: The model's fields at ``z = 0`` per control row, ``(2, n_cells)``.
        h0: The start's ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        sets: The observation sets the misfit reads.

    Returns:
        The problem.
    """
    from jaxmali.inversion.problem import CellSetProblem

    scale = np.stack([cost.control_unit_scale * np.asarray(f, float) for f in control_fields])
    q0 = np.sqrt(scale[1])
    w = background_support(cost, h0, bed)
    cells = np.where((w > 0.0) & (q0 > 0.0))[0]
    area = np.asarray(base["cell_area"], float)
    return CellSetProblem(
        **base,
        sets=sets,
        control_scale=scale,
        tikhonov=(cost.tikhonov_friction, cost.tikhonov_stiffness),
        background={
            "field": 1,
            "cells": cells,
            "weight": area[cells] * w[cells],
            "value": q0[cells],
            "coefficient": cost.background_stiffness,
        },
    )
