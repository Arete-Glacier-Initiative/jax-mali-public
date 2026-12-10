"""Albany's depth-integrated model in the owned FO (`solver/fo/assembly.py`), at 0 solves.

Albany's ``Depth Integrated Model`` (a deck option) is one wedge layer whose solution basis is a P1
triangle times ``Basis_HGRAD_LINE_I4_FEM`` = {z⁴, 1 − z⁴}, z = (1 − ξ)/2, on the C1 wedge's geometry
map (``PHAL_ComputeBasisFunctions``), integrated by TRI4 ⊗ LINE7, its temperature per quadrature
point from the MALI layer holding the point, its velocity returned to MALI's levels by the same
profile.

The bank row holds the model to Albany's own residual and MALI's own velocity on a pass of the model
(``mali_depth_integrated``), with a negative control per mechanism. The other rows hold the basis,
the rule, the static's maps and the derivative path's refusal to identities and literal inputs.
"""

import math
import pathlib
import types
from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest
from test_fct import module_with

from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.parameterizations import rheology as rh
from jaxmali.reference import pin_mali_modes
from jaxmali.solver.fo import assembly as A
from jaxmali.solver.fo import head

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.solver.fo.assembly import FOGrid

jax.config.update("jax_enable_x64", True)

#: a ten-layer MALI column (top-first, as `layerThicknessFractions` holds it), uneven so the
#: layer lookup is not a uniform division
_LTF = np.array([0.04, 0.06, 0.08, 0.1, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12])


def _assert_gradients_are_central_differences(pts: np.ndarray, dnb: np.ndarray) -> None:
    """The basis's reference gradients are its values' central differences, at three points.

    Args:
        pts: The rule's points.
        dnb: The basis's reference gradients there.
    """
    e = 1e-6
    for q in (0, 7, 23):
        for d in range(3):
            dp = pts[q : q + 1].copy()
            dm = pts[q : q + 1].copy()
            dp[0, d] += e
            dm[0, d] -= e
            fd = (A.i4_wedge_basis(dp)[0] - A.i4_wedge_basis(dm)[0])[0] / (2 * e)
            np.testing.assert_allclose(dnb[q, :, d], fd, rtol=0, atol=1e-8)


def test_the_I4_wedge_basis_is_the_SIA_profile() -> None:
    """The I4 wedge basis is the P1 triangle times the SIA's vertical profile.

    At the rule's points the solution basis is the product of the P1 triangle and the profile
    ``(z⁴, 1 − z⁴)`` (the SIA shape at n = 3), nodes 0-2 the bed and 3-5 the surface. It is a
    partition of unity, and its reference gradients are its values' derivatives (central FD). The
    bank row holds it to Albany's residual. Can fail: the bed and surface swapped, z taken from the
    bed, or the gradient's sign or factor 1/2 wrong.
    """
    qw, nb, dnb, nb_map, dnb_map = A.DI_RULE
    pts = A.DI_QP
    assert nb.shape == (24, 6) and qw.shape == (24,)
    for q, (x, y, xi) in enumerate(pts):
        z = (1.0 - xi) / 2.0
        lam = (1.0 - x - y, x, y)
        for i in range(3):
            assert abs(nb[q, i] - lam[i] * z**4) < 1e-15
            assert abs(nb[q, 3 + i] - lam[i] * (1.0 - z**4)) < 1e-15
    np.testing.assert_allclose(nb.sum(axis=1), 1.0, rtol=0, atol=1e-15)
    _assert_gradients_are_central_differences(pts, dnb)
    # the map is the C1 wedge at the same points, and at the faces the I4 basis is the bed's or
    # the surface's alone
    np.testing.assert_array_equal(nb_map, A.wedge_basis(pts)[0])
    np.testing.assert_array_equal(dnb_map, A.wedge_basis(pts)[1])
    ends = A.i4_wedge_basis(np.array([[0.2, 0.3, -1.0], [0.2, 0.3, 1.0]]))[0]
    np.testing.assert_allclose(ends[0, 3:], 0.0, atol=0)
    np.testing.assert_allclose(ends[1, :3], 0.0, atol=0)


def test_the_depth_integrated_rule_is_TRI4_x_LINE7_EXACT_to_its_degrees() -> None:
    """The depth-integrated rule, TRI4 ⊗ LINE7, is exact to its degrees.

    TRI4 ⊗ LINE7 (Interface.cpp:756-759) integrates x^a y^b ξ^c exactly for a + b ≤ 4 and c ≤ 7 on
    the reference wedge, against the closed form (``∫_T x^a y^b = a! b! / (a+b+2)!``,
    ``∫ ξ^c = 2/(c+1)`` for even c); the line points are Gauss-Legendre's four, bitwise numpy's, and
    the weights Intrepid2's 40-digit literals, correctly rounded, which numpy's computed weights
    miss by 3-5 ulp. Can fail: a 3-point line (LINE4/5's), the wrong triangle, or a point dropped.
    """
    qw = A.DI_RULE[0]
    pts = A.DI_QP
    gp, gw = np.polynomial.legendre.leggauss(4)
    np.testing.assert_array_equal(A.LINE7_P, gp)
    assert (np.abs(A.LINE7_W - gw) <= 8 * np.spacing(gw)).all()
    n = 0
    for a in range(5):
        for b in range(5 - a):
            for c in range(8):
                exact = (math.factorial(a) * math.factorial(b) / math.factorial(a + b + 2)) * (
                    0.0 if c % 2 else 2.0 / (c + 1)
                )
                got = float(np.sum(qw * pts[:, 0] ** a * pts[:, 1] ** b * pts[:, 2] ** c))
                assert abs(got - exact) < 1e-15, (a, b, c, got, exact)
                n += 1
    assert n == 120


def test_each_quadrature_point_lies_in_the_MALI_layer_it_takes() -> None:
    """Each quadrature point lies in the MALI layer it takes.

    `assembly.di_qp_layers`: each point's height ``z = (ξ + 1)/2`` lies between its layer's
    interfaces, MALI's normalized interfaces from the bed, and the points reach at least three
    layers. The bank row holds the lookup to Albany's residual. Can fail: the layers counted from
    the surface, or the interfaces taken top-first.
    """
    from jaxmali.mesh.fem import normalized_interfaces

    lnt = normalized_interfaces(_LTF)
    got = A.di_qp_layers(_LTF)
    for q, z in enumerate(A.DI_QP_HEIGHT):
        il = int(got[q])
        assert lnt[il] <= z <= lnt[il + 1]
    assert len(set(got.tolist())) >= 3, "the rule's points reach too few layers to test"


def test_the_quadrature_temperature_is_the_interfaces_prism_at_each_points_layer() -> None:
    """The quadrature temperature is the interface's prism temperature at each point's layer.

    `assembly.di_qp_temperature`: the interface's prism temperature (MALI's averaging over the
    triangle's iced cells, `_prism_temperature`) at the point's layer. The oracle averages by hand
    on two triangles with one ice-free cell. Can fail: the layer read top-first, the thermal limit
    ignored, or the points' layers mixed between elements.
    """
    n_cells, n_lay = 4, _LTF.size
    temp = np.array([[240.0 + 2 * k + c for k in range(n_lay)] for c in range(n_cells)])
    thk = np.array([500.0, 800.0, 0.0, 1200.0])
    el_cells = np.array([[0, 1, 2], [1, 3, 0]])
    got = np.asarray(
        A.di_qp_temperature(
            cast("np.ndarray", jnp.asarray(temp)),
            cast("np.ndarray", jnp.asarray(thk)),
            el_cells,
            _LTF,
            0.0,
        )
    )
    layers = A.di_qp_layers(_LTF)
    assert got.shape == (2, 24)
    for e in range(2):
        iced = [c for c in el_cells[e] if thk[c] > 0.0]
        for q in range(24):
            file_layer = n_lay - 1 - layers[q]  # MALI's file layers are top-first
            want = sum(temp[c, file_layer] for c in iced) / len(iced)
            assert abs(got[e, q] - want) < 1e-12, (e, q)


def test_the_depth_integrated_static_maps_FEM_levels_to_MALIs_bed_and_surface() -> None:
    """The depth-integrated static maps the FEM's levels to MALI's bed and surface.

    `FOStatic`'s three FEM maps: under the model the FEM is one layer, its Dirichlet columns MALI's
    surface and bed (file order), and FEM level 0 / 1 MALI's file interfaces n_if - 1 / 0; on a
    layered deck each is MALI's own (the same object, so the default builds what it did). Can fail:
    the bed and surface swapped, or a layered deck routed through the one-layer maps.
    """
    n_if = _LTF.size + 1
    diri = np.arange(3 * n_if).reshape(3, n_if)
    fields = {f: None for f in A.FOStatic._fields}
    base = A.FOStatic(
        **cast("dict[str, Any]", {**fields, "ltf": _LTF, "n_if": n_if, "diri_mask": diri})
    )
    di = base._replace(depth_integrated=True)
    assert base.fem_layering() is _LTF and base.fem_dirichlet_mask() is diri
    np.testing.assert_array_equal(base.file_level(np.arange(n_if)), np.arange(n_if)[::-1])
    np.testing.assert_array_equal(di.fem_layering(), [1.0])
    np.testing.assert_array_equal(di.fem_dirichlet_mask(), diri[:, [0, n_if - 1]])
    np.testing.assert_array_equal(di.file_level(np.array([0, 1])), [n_if - 1, 0])


def test_the_derivative_path_REFUSES_the_depth_integrated_model() -> None:
    """The derivative path refuses the depth-integrated model.

    The tangent, cotangent and second-order kernels' closed forms take the solution basis as the map
    and one flow factor per element, so they refuse the model (`layered_rule`) and the backend
    declares nothing differentiable. Can fail: a derivative kernel silently taking the layered rule
    on a one-layer grid.
    """
    with pytest.raises(NotImplementedError, match="Depth Integrated Model"):
        A.layered_rule(cast("FOGrid", SimpleNamespace(depth_integrated=True, cub_vert_deg=3)))
    assert (
        A.layered_rule(cast("FOGrid", SimpleNamespace(depth_integrated=False, cub_vert_deg=3)))
        is (A.VOLUME_RULES[3])
    )
    assert A.volume_rule(cast("FOGrid", SimpleNamespace(depth_integrated=True))) is A.DI_RULE


def assembly_case(leaves: dict, a: dict, label: str, directory: pathlib.Path) -> str:
    """An assembly-truth bank's pass written as a case directory, for the model's own readers.

    The grid file holds the bank's fields with their dimensions, the time axis one record long, and
    the deck and the namelist are the pass's own bytes. On the depth-integrated bank's pass the
    model builds the same grid from it as from the pass's directory, bitwise.

    Args:
        leaves: The bank's leaves.
        a: The bank's arrays.
        label: The pass.
        directory: Where to write it.

    Returns:
        The directory.
    """
    with netCDF4.Dataset(directory / "landice_grid.nc", "w") as ds:
        for name, dims in leaves["grid_dims"].items():
            value = a.get(f"{label}.grid.{name}", a[f"grid.{name}"])
            timed = dims[0] == "Time"
            for dim, size in zip(dims, (1, *value.shape) if timed else value.shape, strict=True):
                if dim not in ds.dimensions:
                    ds.createDimension(dim, size)
            var = ds.createVariable(name, value.dtype, dims)
            if timed:
                var[0] = value
            else:
                var[:] = value
    (directory / "albany_input.yaml").write_bytes(a[f"{label}.deck"].tobytes())
    (directory / "namelist.landice").write_bytes(a[f"{label}.namelist"].tobytes())
    return str(directory)


def residual_on_bank(
    a: dict, label: str, case: str, assembly: types.ModuleType = A
) -> types.SimpleNamespace:
    """The model's residual on an assembly-truth bank's pass, at each banked iterate.

    The model's grid is built as a run builds it (`fo_static`, `fo_grid_at_state`), on MALI's modes
    (`reference.pin_mali_modes`). Each iterate's solution is Albany's, read through Albany's row
    map: a node's two components are Albany's rows ``2 g`` and ``2 g + 1``.

    Args:
        a: The bank's arrays.
        label: The pass.
        case: Its case directory (`assembly_case`).
        assembly: The assembly module.

    Returns:
        ``residuals``, per iterate the model's residual and Albany's at the grid's real nodes; and
        ``static``, ``grid``, ``fields``, ``fem`` and ``u_last`` (Albany's last iterate at every
        node).
    """
    static = pin_mali_modes(assembly.fo_static(case))
    grid, fields, fem = assembly.fo_grid_at_state(static)
    real = np.flatnonzero(np.asarray(grid.node_real))
    gpos = {int(g): i for i, g in enumerate(a[f"{label}.rhs_map"][0::2])}
    rows = np.array([[gpos[2 * int(g)], gpos[2 * int(g) + 1]] for g in grid.node_gid0[real]])
    residuals, u = {}, None
    for it in sorted(k.rsplit(".", 1)[1] for k in a if k.startswith(f"{label}.sol.")):
        u = np.zeros((grid.node_gid0.size, 2))
        u[real] = a[f"{label}.sol.{it}"][rows]
        res = assembly.fo_residual(u, grid, fields, dirichlet_values=fields.get("dirichlet_values"))
        residuals[it] = (np.asarray(res)[real], a[f"{label}.rhs.{it}"][rows])
    return types.SimpleNamespace(
        residuals=residuals, static=static, grid=grid, fields=fields, fem=fem, u_last=u
    )


def residual_misses(residuals: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, int]:
    """The nodes where the model's residual is not Albany's, per iterate.

    The band is the assembly-truth gate's (``benchmarks/test_fo_assembly.py``'s ``entry_rel``),
    1e-10 of the scale, the largest entry of Albany's residual at the banked iterates: room for the
    order of the sums alone.

    Args:
        residuals: Per iterate, the model's residual and Albany's.

    Returns:
        Per iterate, the nodes beyond the band in either component.
    """
    scale = max(float(np.abs(albany).max()) for _ours, albany in residuals.values())
    return {
        it: int((np.abs(ours - albany).max(axis=1) > 1.0e-10 * scale).sum())
        for it, (ours, albany) in residuals.items()
    }


@pytest.fixture(scope="module")
def di_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, str]:
    """The depth-integrated model's bank: its arrays and its pass's case directory.

    Args:
        mali_bank: The bank reader.
        tmp_path_factory: The session's directories.

    Returns:
        The arrays and the case.
    """
    leaves, a = mali_bank("mali_depth_integrated")
    return a, assembly_case(leaves, a, "humboldt", tmp_path_factory.mktemp("di_case"))


def _levels(a: dict, on: types.SimpleNamespace, module: types.ModuleType = head) -> int:
    """The values where Albany's last iterate, returned to MALI's levels, is not MALI's.

    Args:
        a: The bank's arrays.
        on: The model on the bank (`residual_on_bank`).
        module: The head module, whose backend returns the velocity.

    Returns:
        The values, in m/s, not bitwise MALI's startup ``uReconstructX/Y``.
    """
    host = SimpleNamespace(static=on.static)
    ux, uy = module.FOBackend.di_levels_from_nodes(host, jnp.asarray(on.u_last), on.fem)
    return sum(
        int((np.asarray(got) / SECONDS_PER_YEAR != a[f"humboldt.output.{name}"]).sum())
        for got, name in ((ux, "uReconstructX"), (uy, "uReconstructY"))
    )


def test_the_depth_integrated_model_is_Albanys_on_its_bank(di_bank: tuple[dict, str]) -> None:
    """The model's depth-integrated FO is Albany's, and its return to MALI's levels is MALI's.

    The bank is Albany's own pass of the model on the 3 km Humboldt case (``fab1754df3``): its case,
    Albany's solution and residual at Newton iterates 0 and 16, and MALI's startup velocity, which
    MALI takes from Albany's last iterate. On its own grid of the case the model's residual is
    Albany's within the assembly-truth gate's band at both iterates, and Albany's last iterate
    returned to MALI's levels by the model is MALI's velocity, bitwise.

    The fixture exercises the model: one wedge layer, quadrature points in several MALI layers,
    temperatures on both sides of PB1982's switch, partly floating elements, a floating front, and
    a solve that moved MALI's velocity at most of its values.

    Args:
        di_bank: The bank and its case.
    """
    a, case = di_bank
    on = residual_on_bank(a, "humboldt", case)
    misses = residual_misses(on.residuals)
    levels = _levels(a, on)
    grid, fields = on.grid, on.fields
    floating = grid.rho_ice * np.asarray(fields["thickness"]) < -grid.rho_ocean * np.asarray(
        fields["bed"]
    )
    bottoms = floating[np.asarray(grid.conn)[np.asarray(grid.basal_elems)][:, :3]]
    mixed = int((bottoms.any(axis=1) & ~bottoms.all(axis=1)).sum())
    t_el = np.asarray(fields["temperature_el"])
    moved = float((a["humboldt.output.uReconstructX"] != a["grid.uReconstructX"]).mean())
    layers = len(set(A.di_qp_layers(on.static.ltf).tolist()))
    print(
        f"\ndepth-integrated bank: nodes beyond the band {misses}, level values not MALI's "
        f"{levels} of {2 * a['humboldt.output.uReconstructX'].size}; layers reached {layers}, "
        f"partly floating elements {mixed}, lateral sides {np.asarray(grid.lateral_elems).size}, "
        f"velocity moved by the solve at {moved:.1%}"
    )
    assert on.static.depth_integrated and list(on.static.fem_layering()) == [1.0]
    assert layers >= 3, "the points reach too few MALI layers"
    assert (t_el < rh.PB1982_SWITCH_T).any() and (t_el > rh.PB1982_SWITCH_T).any()
    assert mixed > 0 and np.asarray(grid.lateral_elems).size > 0
    assert moved > 0.5, "the solve did not move MALI's velocity: the return is not exercised"
    assert not any(misses.values()), misses
    assert levels == 0, levels


#: Each mechanism the bank row holds, broken: the module, and its passages and replacements
_DI_DEFECTS = {
    "the_profile_linear": (
        A,
        (
            "    f = (1 - z) * (1.0 + z * (c0 + z * (c1 + z * c2)))\n",
            "    f = 1.0 - z\n",
            "    dfdz = c0 - 1.0 + z * (2.0 * (c1 - c0) + z * (3.0 * (c2 - c1) - z * 4.0 * c2))\n",
            "    dfdz = -1.0 + 0.0 * z\n",
        ),
    ),
    "the_layers_from_the_surface": (
        A,
        ("        out[q] = il\n", "        out[q] = n_layers - 1 - il\n"),
    ),
    "the_height_by_the_solution_basis": (
        A,
        (
            'z_q = jnp.einsum("qn,en->eq", jnp.asarray(nb_map), xc[..., 2])',
            'z_q = jnp.einsum("qn,en->eq", jnp.asarray(nb_sol), xc[..., 2])',
        ),
    ),
    "the_return_linear_in_height": (
        head,
        (
            "fz_file = jnp.asarray((1.0 - np.power(z, 4))[::-1])",
            "fz_file = jnp.asarray((1.0 - z)[::-1])",
        ),
    ),
}


@pytest.mark.parametrize("defect", sorted(_DI_DEFECTS))
def test_the_depth_integrated_row_is_red_on_a_defect(
    di_bank: tuple[dict, str], defect: str
) -> None:
    """The bank row is red on each mechanism broken.

    The mechanisms: the profile, the layer lookup, the point's height in the pressure correction
    (taken by the map, not the solution basis), and the return to MALI's levels. The surface's
    basis is not one: the surface is the same at a column's bed and surface nodes, and either basis
    sums to 1 down the column.

    Args:
        di_bank: The bank and its case.
        defect: The defect, a key of `_DI_DEFECTS`.
    """
    module, edits = _DI_DEFECTS[defect]
    changed = module_with(module, *edits)
    a, case = di_bank
    on = residual_on_bank(a, "humboldt", case, changed if module is A else A)
    misses = residual_misses(on.residuals)
    levels = _levels(a, on, changed if module is head else head)
    print(f"\n{defect}: nodes beyond the band {misses}, level values not MALI's {levels}")
    assert any(misses.values()) or levels > 0
