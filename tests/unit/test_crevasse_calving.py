"""Crevasse-depth calving and what it reads: fast rows, 0 solves.

The rows hold the strain rates' cell gradient and principal rates on linear fields, the crevasse
law's derivative against central differences, the crevasse process's place in li_calve_ice, and the
vertical grid against MALI's own banks (``mali_vertical_grid_setup``, ``mali_vertical_grid``).
"""

import dataclasses
import math
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_fct import module_with

from jaxmali.conservation import transport
from jaxmali.mesh import operators
from jaxmali.parameterizations import damage, front, front_geometry

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.parameterizations.damage import CrevasseGrid
    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.parameterizations.front_geometry import FrontGeometry

jax.config.update("jax_enable_x64", True)

_DIRS = [
    (1, 0),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (0, -1),
    (1, -1),
]  # counter-clockwise on the axial lattice


def _patch(nx: int = 6, ny: int = 5, seed: int = 11, jitter: float = 60.0) -> dict:
    """A planar MPAS-style hex patch with positions, 0-based, -1 for none.

    Cell centres are jittered, each edge sits at its two cells' midpoint, and a boundary edge half a
    spacing out from its one cell.

    Args:
        nx: The cells in a row.
        ny: The rows.
        seed: The jitter's seed.
        jitter: The jitter's standard deviation (m).

    Returns:
        The patch: its cell count, the centres, the edges' positions, and MPAS's connectivity and
        cell spacings.
    """
    rng = np.random.default_rng(seed)
    cells = [(q, r) for r in range(ny) for q in range(-(r // 2), nx - (r // 2))]
    index = {c: i for i, c in enumerate(cells)}
    n = len(cells)
    xy = np.array([[q + 0.5 * r, r * math.sqrt(3) / 2] for q, r in cells]) * 1000.0
    xy += rng.normal(0, jitter, xy.shape)
    edges, epos = cast("tuple[list[Any], Any]", ([], []))
    eoc = np.full((n, 6), -1)
    coc = np.full((n, 6), -1)
    seen = {}
    for i, (q, r) in enumerate(cells):
        for s, (dq, dr) in enumerate(_DIRS):
            j = index.get((q + dq, r + dr), -1)
            coc[i, s] = j
            key = (min(i, j), max(i, j)) if j >= 0 else (i, -1 - s)
            if key not in seen:
                seen[key] = len(edges)
                edges.append((i, j) if j >= 0 else (i, -1))
                if j >= 0:
                    epos.append(0.5 * (xy[i] + xy[j]))
                else:
                    d = np.array([dq + 0.5 * dr, dr * math.sqrt(3) / 2]) * 1000.0
                    epos.append(xy[i] + 0.5 * d)
            eoc[i, s] = seen[key]
    coe = np.array(edges)
    epos = np.array(epos)
    dc = np.where(
        coe[:, 1] >= 0,
        np.hypot(*(xy[np.maximum(coe[:, 1], 0)] - xy[coe[:, 0]]).T),
        1000.0,
    )
    return dict(n=n, xy=xy, epos=epos, noc=np.full(n, 6), eoc=eoc, coc=coc, coe=coe, dc=dc)


def _coeffs(g: dict) -> np.ndarray:
    n = g["n"]
    return operators.reconstruction_coefficients(
        g["xy"][:, 0],
        g["xy"][:, 1],
        np.zeros(n),
        g["epos"][:, 0],
        g["epos"][:, 1],
        np.zeros(len(g["coe"])),
        g["noc"],
        g["eoc"],
        np.where(g["coe"] >= 0, g["coe"], n),
    )


def _geom(g: dict) -> front_geometry.FrontGeometry:
    m = len(g["coe"])
    return front_geometry.front_geometry(
        g["noc"], g["eoc"], g["coc"], g["coe"], g["dc"], np.ones(m), np.zeros(m), np.ones(g["n"])
    )


# ---- the rows ------------------------------------------------------------------------------------


def test_the_cell_gradient_reproduces_a_LINEAR_field() -> None:
    """``cell_gradient`` (``li_compute_gradient_2d``) reproduces a linear field's slope.

    On a linear field the interior cells' gradient is the field's slope, the RBF's constant term
    reproducing a constant vector. Its slots against MALI's are the strain-rate bank's row.
    """
    g = _patch()
    geom = _geom(g)
    cf = _coeffs(g)[..., :2]
    f = 3.0e-3 * g["xy"][:, 0] - 1.7e-3 * g["xy"][:, 1] + 250.0
    gx, gy = (
        np.asarray(v)
        for v in jax.jit(
            lambda f_: operators.cell_gradient(
                f_,
                geom.cells_on_cell,
                geom.edges_on_cell,
                geom.valid,
                geom.cells_on_edge,
                geom.dc_edge,
                cf,
            )
        )(jnp.asarray(f))
    )
    interior = (g["coc"] >= 0).all(axis=1)
    assert interior.sum() >= 8
    np.testing.assert_allclose(gx[interior], 3.0e-3, rtol=1e-9)
    np.testing.assert_allclose(gy[interior], -1.7e-3, rtol=1e-9)


def _linear_flow(
    g: dict, a_: float, b_: float, c_: float, d_: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The linear flow u = (A x + B y, C x + D y) at every interface of a four-layer column.

    Args:
        g: The patch.
        a_: A.
        b_: B.
        c_: C.
        d_: D.

    Returns:
        The interface fractions, and the flow's two components at each cell and interface.
    """
    x, y = g["xy"][:, 0], g["xy"][:, 1]
    _, _, iface = damage.mali_vertical_grid(cast("np.ndarray", [0.4, 0.3, 0.2, 0.1]))
    ux = np.repeat((a_ * x + b_ * y)[:, None], iface.size, axis=1)
    uy = np.repeat((c_ * x + d_ * y)[:, None], iface.size, axis=1)
    return iface, ux, uy


def test_the_principal_strain_rates_of_a_LINEAR_flow_are_its_own() -> None:
    """``principal_strain_rates`` of a linear flow are the flow's own.

    u = (A x + B y, C x + D y) at every interface gives exx = A, eyy = D, exy = (B + C)/2 on the
    interior cells, and eMax/eMin the closed form.
    """
    g = _patch()
    geom = _geom(g)
    cf = _coeffs(g)[..., :2]
    a_, b_, c_, d_ = 2.0e-10, -5.0e-11, 1.5e-10, -3.0e-10
    iface, ux, uy = _linear_flow(g, a_, b_, c_, d_)
    emax, emin = (np.asarray(v) for v in damage.principal_strain_rates(geom, cf, ux, uy, iface))
    exy = 0.5 * (b_ + c_)
    root = math.sqrt((0.5 * (a_ - d_)) ** 2 + exy**2)
    interior = (g["coc"] >= 0).all(axis=1)
    np.testing.assert_allclose(emax[interior], 0.5 * (a_ + d_) + root, rtol=1e-8)
    np.testing.assert_allclose(emin[interior], 0.5 * (a_ + d_) - root, rtol=1e-8)


#: The vertical grid's arms in MALI's runs: the record MALI wrote, the record of the fractions it
#: read, and whether it restarted
_VERTICAL_GRID_ARMS = (("cold", "grid", False), ("restart", "restart_read", True))

#: The vertical grid row's negative controls: the module a change is in, the passage and its
#: replacement
_VERTICAL_GRID_DEFECTS = {
    "moved_onto_the_last_layer": (
        damage,
        "f[0] = f[0] - (total - 1.0)",
        "f[-1] = f[-1] - (total - 1.0)",
    ),
    "moved_on_a_restart": (
        damage,
        "    if not do_restart:\n        total = 0.0",
        "    if True:\n        total = 0.0",
    ),
    "centres_from_partial_sums": (
        damage,
        "centre.append(centre[k - 1] + 0.5 * f[k - 1] + 0.5 * f[k])",
        "centre.append(sum(f[:k]) + 0.5 * f[k])",
    ),
    "interfaces_as_layers": (
        damage,
        "[0.5 * (f[k - 1] + f[k]) for k in range(1, len(f))]",
        "[f[k] for k in range(1, len(f))]",
    ),
    "refusal_widened": (
        damage,
        "if abs(total - 1.0) > 0.001:",
        "if abs(total - 1.0) > 0.01:",
    ),
    "bed_unpinned": (transport, "si[n] = 1.0", "si[n] = si[n - 1] + f[n - 1]"),
}


def _vertical_grid_misses(
    a: dict, setup: types.ModuleType = damage, sigma: types.ModuleType = transport
) -> list[str]:
    """The fields of MALI's vertical grid a setup misses, and the refused grid if it accepts it.

    Args:
        a: The bank's arrays.
        setup: The module whose ``mali_vertical_grid`` sets the grid.
        sigma: The module whose ``mali_sigma_grid`` forms the sigma coordinates.

    Returns:
        Each field missed as ``<arm>.<field>`` (``mali_sigma_grid``'s centres as
        ``<arm>.sigma.layerCenterSigma``), and ``refused`` when the setup accepts the grid MALI
        refused.
    """
    misses = []
    for arm, read, restart in _VERTICAL_GRID_ARMS:
        f, c, i = setup.mali_vertical_grid(a[f"{read}.layerThicknessFractions"], do_restart=restart)
        sc, si = sigma.mali_sigma_grid(f)
        got = {
            "layerThicknessFractions": f,
            "layerCenterSigma": c,
            "layerInterfaceFractions": i,
            "sigma.layerCenterSigma": sc,
            "layerInterfaceSigma": si,
        }
        mali = {k: a[f"{arm}.{k.removeprefix('sigma.')}"] for k in got}
        misses += [f"{arm}.{k}" for k, v in got.items() if not np.array_equal(v, mali[k])]
    try:
        setup.mali_vertical_grid(a["refused.layerThicknessFractions"])
    except ValueError:
        return misses
    return [*misses, "refused"]


def test_the_vertical_grid_is_li_setup_vertical_grids(
    mali_bank: Callable[..., tuple[dict, dict]],
) -> None:
    """``mali_vertical_grid`` sets the vertical grid as ``li_setup_vertical_grid`` does.

    MALI fab1754df3 ran the dome case three ways (the bank ``mali_vertical_grid_setup``): a cold
    start on a grid whose fractions sum to 1 + 4e-7, the restart from its restart file, and a cold
    start on a grid 0.0015 off. ``li_setup_vertical_grid`` (``mpas_li_setup.F:205-245``) moves a
    cold start's excess onto layer 1, keeps on a restart the fractions it read, and refuses a sum
    more than 0.001 from 1; then it forms the centres, the interfaces and the interface fractions
    by its recursions. The function's fractions, centres and interface fractions, and
    ``mali_sigma_grid``'s centres and interfaces, are the ones MALI wrote, bitwise on both arms, and
    the function refuses the grid MALI refused. Each mechanism acts in MALI's runs: the cold
    start's written fractions are not the grid's, the restart's are the ones it read, and the third
    run ended on MALI's error.

    Args:
        mali_bank: The reader of MALI's banks.
    """
    leaves, a = mali_bank("mali_vertical_grid_setup")
    lines = leaves["run"]["lines"]
    print(f"\nMALI's refusal: {lines['refused']}")
    misses = _vertical_grid_misses(a)
    print(f"missed: {misses}")
    assert leaves["run"]["options"]["config_do_restart"] == ".false."
    assert lines["restart"] == ["config_do_restart = .true."]
    assert not np.array_equal(a["grid.layerThicknessFractions"], a["cold.layerThicknessFractions"])
    assert np.array_equal(
        a["restart_read.layerThicknessFractions"], a["restart.layerThicknessFractions"]
    )
    assert lines["refused"][0] == "config_do_restart = .false."
    assert "different from 1.0 by more than 0.001" in lines["refused"][1]
    assert lines["refused"][-1] == "MALI_EXIT_CODE=240"
    assert not misses, misses


@pytest.mark.parametrize("defect", list(_VERTICAL_GRID_DEFECTS))
def test_the_vertical_grid_row_is_red_on_a_defect(
    mali_bank: Callable[..., tuple[dict, dict]], defect: str
) -> None:
    """The vertical grid row is red on each defect.

    A cold start's excess moved onto the last layer, or moved on a restart; the centres from
    partial sums; the interface fractions as the layers'; the refusal widened to 0.01; and the bed
    interface left to the recursion rather than pinned to 1. Each change is checked to land.

    Args:
        mali_bank: The reader of MALI's banks.
        defect: The defect injected.
    """
    _leaves, a = mali_bank("mali_vertical_grid_setup")
    module, *edits = _VERTICAL_GRID_DEFECTS[defect]
    role = "setup" if module is damage else "sigma"
    misses = _vertical_grid_misses(a, **{role: module_with(module, *edits)})
    print(f"\n{defect}: misses {misses}")
    assert misses, defect


def test_the_vertical_grids_fractions_are_the_ones_MALI_writes(
    mali_bank: Callable[..., tuple[dict, dict]],
) -> None:
    """On a cold start, ``mali_vertical_grid``'s fractions are the ones MALI sets and writes.

    MALI fab1754df3 ran the registry's two dome cases (the bank ``mali_vertical_grid``). Their
    grids' ten fractions of 0.1 sum to 1 less an ulp in MALI's order, and MALI's setup moves the
    difference onto the top layer (``li_setup_vertical_grid``, ``mpas_li_setup.F:205-245``) before
    it writes them. The function gives them from the grid's, bitwise; the grid's as written miss
    them, the negative control.

    Args:
        mali_bank: The reader of MALI's banks.
    """
    leaves, arrays = mali_bank("mali_vertical_grid")
    for label, run in leaves["runs"].items():
        assert run["options"]["config_do_restart"] == ".false."
        grid = arrays[f"{label}.grid.layerThicknessFractions"]
        mali = arrays[f"{label}.output.layerThicknessFractions"]
        total = 0.0
        for f in grid:
            total += float(f)
        assert total != 1.0, label
        np.testing.assert_array_equal(np.asarray(damage.mali_vertical_grid(grid)[0]), mali)
        assert not np.array_equal(grid, mali), label


_LAW = dict(flow_law_exponent=3.0, rho_ice=910.0, rho_ocean=1028.0)


def _law_inputs() -> tuple:
    """Seven cells over every branch of the crevasse law.

    A floating shelf (basal > 0), a grounded column (basal 0), damage capped at 1, the thickness
    floor, the strain-rate floor, a non-dynamic cell, and A = 0.

    Returns:
        The thickness, the flow factor, the layer fractions, the stiffness, eMax, eMin, the bed and
        the dynamic mask.
    """
    h = np.array([400.0, 900.0, 60.0, 5.0e-7, 300.0, 250.0, 350.0])
    a = np.array([[2.0e-25, 4.0e-25, 9.0e-25]] * 7)
    a[6] = 0.0
    f = [0.5, 0.3, 0.2]
    s = np.array([0.8, 1.1, 1.0, 1.0, 1.0, 0.9, 1.0])
    emax = np.array([3.0e-9, 1.0e-9, 8.0e-8, 1.0e-9, 1.0e-13, 2.0e-9, 2.0e-9])
    emin = np.array([-1.0e-9, 4.0e-10, 1.0e-8, 0.0, -1.0e-13, -5.0e-10, 1.0e-10])
    bed = np.array([-800.0, -200.0, -300.0, -500.0, -700.0, -600.0, -650.0])
    dyn = np.array([True, True, True, True, True, False, True])
    return h, a, f, s, emax, emin, bed, dyn


def test_the_crevasse_damage_derivative_matches_central_differences_where_it_exists() -> None:
    """The crevasse damage's derivative matches central differences where the law is smooth.

    On a shelf below the cap, past every floor, its damage's derivative in eMax and in H matches
    central differences; the model reads damage only through the threshold's boolean (the
    nonfinite-gradient row's exemption), so this certifies the law's own differential, not a path
    the model takes.
    """
    h, a, f, s, emax, emin, bed, dyn = _law_inputs()

    def dmg(e0: float, h0: float) -> jax.Array:
        ee = jnp.asarray(emax).at[0].set(e0)
        hh = jnp.asarray(h).at[0].set(h0)
        return damage.crevasse_depths(hh, a, f, s, ee, emin, bed, dyn, **_LAW).damage[0]

    for i, x0 in ((0, float(emax[0])), (1, float(h[0]))):
        args = [float(emax[0]), float(h[0])]
        ad = float(jax.grad(dmg, argnums=i)(*args))
        eps = 1e-6 * x0
        up, dn = list(args), list(args)
        up[i] += eps
        dn[i] -= eps
        fd = (float(dmg(*up)) - float(dmg(*dn))) / (2 * eps)
        assert ad != 0.0 and abs(ad - fd) <= 1e-6 * abs(fd), (i, ad, fd)


def test_the_crevasse_process_is_first_in_li_calve_ice_and_refuses_missing_data() -> None:
    """The crevasse process is li_calve_ice's first, and its resolver refuses missing data.

    MALI runs li_calve_ice at every cold start, the calving law first
    (``mpas_li_calving.F:254-266``).
    """
    from jaxmali.core.config import Config

    cfg = Config(
        rho_ice=910.0,
        rho_ocean=1028.0,
        sea_level=0.0,
        dynamic_thickness=10.0,
        effective_pressure_max=1.0e12,
        default_flow_param_a=3.17e-24,
        flow_law_exponent=3.0,
        thermal_thickness=0.0,
        use_glp=True,
        restore_calving_front=False,
        restore_prevent_retreat=False,
        zero_smb_over_bare_land=False,
        remove_icebergs=True,
        remove_small_islands=True,
        adaptive_timestep=False,
        adaptive_cfl_fraction=1.0,
        adaptive_force_interval=80.0,
        adaptive_max_dt=1.0e12,
        adaptive_min_dt=0.0,
    )
    bed = np.array([-100.0, -100.0])
    crev = dataclasses.replace(cfg, calving="crevasse_depth")
    with pytest.raises(NotImplementedError, match="crevasse grid"):
        front.front_processes_from_config(
            crev,
            bed_topography=bed,
            mask_adjacency=cast("MaskAdjacency | None", object()),
            front_geometry=cast("FrontGeometry | None", object()),
        )
    procs = front.front_processes_from_config(
        crev,
        bed_topography=bed,
        mask_adjacency=cast("MaskAdjacency | None", object()),
        front_geometry=cast("FrontGeometry | None", object()),
        crevasse_grid=cast("CrevasseGrid | None", object()),
    )
    ordered = front.li_calve_ice_sequence(*procs)
    assert ordered[0].li_calve_ice_position == -1 and ordered[0].applies_at_init is True
    assert [p.li_calve_ice_position for p in ordered] == [-1, 1, 2]
