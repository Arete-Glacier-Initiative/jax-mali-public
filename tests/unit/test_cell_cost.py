"""The case's 4D-Var cost on its cells (`inversion.cost`, `problem.CellSetProblem`), 0 solves.

These rows hold the cost's pieces on a four-cell mesh: the cost file is read as stated and refused
otherwise, and the regularization is the stated sum
``Σ_f α_f Σ_e (dv/dc) Δq_f² + α_b Σ_S w (q_s − q⁰)²`` at ``q_f = √(c p_f 10^{z_f})``. Each row can
fail: the regularization row carries a control that drops the square root and is held unequal, and
each refusal is a raise the reader must make.
"""

import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import numpy as np
import pytest

from jaxmali.inversion.cost import (
    CostConfig,
    background_support,
    case_cost_problem,
    cost_from_text,
)

if TYPE_CHECKING:
    from jaxmali.inversion.problem import CellSetProblem

jax.config.update("jax_enable_x64", True)

TEXT = """! a comment line
tikhonov_friction = 2.0e-3
tikhonov_stiffness = 3.0e-3   ! an inline comment
background_stiffness = 5.0e-2
background_support_height = 5.0
background_rho_ice = 917.0
background_rho_ocean = 1027.0
control_unit_scale = 1000.0
"""


def test_the_cost_file_is_read_as_stated_and_refused_otherwise() -> None:
    """The cost file is read as stated, and refused otherwise."""
    cfg = cost_from_text(TEXT)
    assert cfg == CostConfig(2.0e-3, 3.0e-3, 5.0e-2, 5.0, 917.0, 1027.0, 1000.0)
    with pytest.raises(ValueError, match="unknown key"):
        cost_from_text(TEXT + "set_reference_area = 2.25e6\n")
    with pytest.raises(ValueError, match="unknown key"):
        cost_from_text(TEXT + "tikhonov_frictoin = 1.0\n")
    with pytest.raises(ValueError, match="stated twice"):
        cost_from_text(TEXT + "tikhonov_friction = 1.0\n")
    with pytest.raises(ValueError, match="not stated"):
        cost_from_text(TEXT.replace("control_unit_scale = 1000.0\n", ""))
    with pytest.raises(ValueError, match="finite value"):
        cost_from_text(TEXT.replace("= 5.0e-2", "= -5.0e-2"))
    with pytest.raises(ValueError, match="finite value"):
        cost_from_text(TEXT.replace("= 1000.0", "= inf"))


def _problem(
    cost: CostConfig,
) -> tuple["CellSetProblem", dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A four-cell line mesh (three interior edges) with its fields and a stand-in set term.

    The regularization reads no set term.

    Args:
        cost: The case's cost.

    Returns:
        The problem, its base fields, the friction and flow-rate fields, the thickness and the bed.
    """
    n = 4
    base = dict(
        u_obs=np.zeros((1, n)),
        v_obs=np.zeros((1, n)),
        err_u=np.ones((1, n)),
        err_v=np.ones((1, n)),
        observed=np.zeros((1, n), bool),
        cell_area=np.array([1.0e6, 2.0e6, 1.5e6, 1.0e6]),
        prior=[np.zeros(n), np.zeros(n)],
        cells_on_edge=np.array([[0, 1], [1, 2], [2, 3]]),
        dc_edge=np.array([1.0e3, 2.0e3, 1.5e3]),
        dv_edge=np.array([0.5e3, 1.0e3, 2.0e3]),
    )
    mu = np.array([0.5, 1.0, 2.0, 4.0])
    a_ref = np.array([1.0e-8, 2.0e-8, 3.0e-8, 4.0e-8])
    # cells 0-2 stand 20 m above flotation, cell 3 floats
    bed = np.array([-100.0, -100.0, -100.0, -100.0])
    h0 = -bed * cost.background_rho_ocean / cost.background_rho_ice + np.array([20, 20, 20, -20])
    p = case_cost_problem(
        base,
        cost=cost,
        control_fields=np.stack([mu, a_ref ** (-1.0 / 3.0)]),
        h0=h0,
        bed=bed,
        sets=(types.SimpleNamespace(name="stand-in"),),
    )
    return p, base, mu, a_ref, h0, bed


def _stated_sum(
    cost: CostConfig, base: dict, mu: np.ndarray, a_ref: np.ndarray, z: np.ndarray
) -> tuple[list[np.ndarray], Callable[[list[np.ndarray]], tuple[np.floating, np.floating]]]:
    """The stated regularization's fields at ``z``, and the stated sum over any fields.

    Args:
        cost: The case's cost.
        base: The mesh and observations the problem is built on.
        mu: The friction field.
        a_ref: The flow-rate factor.
        z: The controls, one row per field.

    Returns:
        ``q_f = √(c p_f 10^{z_f})``, and the sum's Tikhonov and background terms over given fields.
    """
    c = cost.control_unit_scale
    q = [np.sqrt(c * mu * 10.0 ** z[0]), np.sqrt(c * a_ref ** (-1.0 / 3.0) * 10.0 ** z[1])]
    q0 = np.sqrt(c * a_ref ** (-1.0 / 3.0))
    coe, k = base["cells_on_edge"], base["dv_edge"] / base["dc_edge"]

    def want(q: list[np.ndarray]) -> tuple[np.floating, np.floating]:
        tik = [np.sum(k * (qf[coe[:, 1]] - qf[coe[:, 0]]) ** 2) for qf in q]
        bg = np.sum(base["cell_area"][:3] * (q[1][:3] - q0[:3]) ** 2)
        return cost.tikhonov_friction * tik[0] + cost.tikhonov_stiffness * tik[1], bg

    return q, want


def test_the_regularization_is_the_stated_sum_and_a_missing_square_root_is_held_unequal() -> None:
    """The regularization is the stated sum, and one without the square root is held unequal."""
    cost = cost_from_text(TEXT)
    p, base, mu, a_ref, h0, bed = _problem(cost)
    np.testing.assert_array_equal(background_support(cost, h0, bed), [1.0, 1.0, 1.0, 0.0])
    z = np.array([[0.1, -0.2, 0.3, 0.0], [0.05, 0.0, -0.1, 0.2]])
    q, want = _stated_sum(cost, base, mu, a_ref, z)
    tik, bg = want(q)
    terms = p.regularization_terms(cast("jax.Array", z))
    np.testing.assert_allclose(
        float(terms["tikhonov:friction"] + terms["tikhonov:stiffness"]), tik, rtol=1e-14
    )
    np.testing.assert_allclose(
        float(terms["background:stiffness"]), cost.background_stiffness * bg, rtol=1e-14
    )
    np.testing.assert_allclose(
        float(p.regularization(cast("jax.Array", z))),
        tik + cost.background_stiffness * bg,
        rtol=1e-14,
    )
    # the control: the same sum on the fields themselves (no square root) is not this cost
    tik_c, bg_c = want([qf**2 for qf in q])
    assert abs(
        float(p.regularization(cast("jax.Array", z))) - (tik_c + cost.background_stiffness * bg_c)
    ) > 1e-3 * abs(tik + cost.background_stiffness * bg)
    # at z = 0 the background term is zero: its value is the case's own stiffness
    assert (
        float(p.regularization_terms(cast("jax.Array", np.zeros_like(z)))["background:stiffness"])
        == 0.0
    )


def test_a_cell_cost_refuses_no_sets_and_a_control_scale_of_the_wrong_shape() -> None:
    """A cell cost refuses no sets, and a control scale of the wrong shape."""
    cost = cost_from_text(TEXT)
    p, *_ = _problem(cost)
    from jaxmali.inversion.problem import CellSetProblem

    fields = {f: getattr(p, f) for f in p.__dataclass_fields__ if f != "cache"}
    with pytest.raises(ValueError, match="at least one observation set"):
        CellSetProblem(**{**fields, "sets": ()})
    with pytest.raises(ValueError, match="control_scale"):
        CellSetProblem(**{**fields, "control_scale": np.ones((2, 3))})
    with pytest.raises(ValueError, match="tikhonov"):
        CellSetProblem(**{**fields, "tikhonov": (1.0,)})
