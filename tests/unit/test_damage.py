"""MALI's damage evolution under ``config_calculate_damage``: fast rows, 0 solves.

The damage step is held to MALI's own: a bank of hist_08's MALI run (``mali_damage``, MALI
fab1754df3), its second step on a patch of cells where each rule acts, each with its stencils, every
neighbour on its own rank. The rules' cases on literal inputs, MALI's sign-trick edge value, and the
property that keeps the step's program unchanged (nothing on the value path reads
``ModelState.damage``) are rows on literal inputs. A second bank (``mali_damage_np1``) is the same
run at one rank, where no cell reads a halo, drawn where its 16-rank decomposition puts a cell
beside another rank's. A third (``mali_damage_gl_extrapolate``) is the run under
``config_damage_gl_setting = 'extrapolate'``, drawn at its grounding line. MALI's damage at every
cell of its run off the partition's boundaries is ``tests/benchmarks/test_damage_vs_mali.py``'s
row.
"""

import ast
import pathlib
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_fct import bank_grid, module_with

from jaxmali.conservation.mass import apply_mass_balance_layers
from jaxmali.conservation.transport import advect_layers, mali_sigma_grid, vertical_remap
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.mesh.io import edge_field_on_mesh, file_edge_map, load_mpas_mesh
from jaxmali.mesh.operators import sign_trick_to_edge, upwind_to_edge
from jaxmali.parameterizations import damage as damage_law
from jaxmali.parameterizations import extent, front_geometry

if TYPE_CHECKING:
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.parameterizations.front_geometry import FrontGeometry

jax.config.update("jax_enable_x64", True)

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "jaxmali"
_ICE, _FLOATING, _DYNAMIC, _GL = 32, 4, 2, 256
RHO_I, RHO_O, G, N = 910.0, 1028.0, 9.80616, 3.0
#: The damage row's band, ``test_damage_vs_mali``'s: a cell's edge terms summed in another order
_BAND = 1.0e-14
#: The damage row's negative controls on the law: passages of `front` and their replacements
_LAW_DEFECTS = {
    "no_nye_floor": ("    d = jnp.where(d < nye, nye, d)\n", ""),
    "uncapped": (
        "    d = jnp.where(d < nye, nye, d)\n    d = jnp.where(d > 1.0, 1.0, d)\n",
        "    d = jnp.where(d < nye, nye, d)\n",
        "    d = jnp.where(d > 1.0, 1.0, d)\n    ice = (cm & ICE_BIT) != 0\n",
        "    ice = (cm & ICE_BIT) != 0\n",
        "    return jnp.where(d > 1.0, 1.0, d)\n",
        "    return d\n",
    ),
    "no_grounding_line_rule": (
        "        return jnp.where(floating & _neighbour_any(geom, gl), nye, damage)\n",
        "        return damage\n",
    ),
    "melt_per_column": (
        "        held_materialised(jnp.asarray(floating_basal_mass_bal, jnp.float64) / rho_ice)"
        " / guarded.h_s\n",
        "        held_materialised(jnp.asarray(floating_basal_mass_bal, jnp.float64) / rho_ice)\n",
    ),
}


def _geom(cells_on_cell: list[list[int]], n_cells: int) -> types.SimpleNamespace:
    coc = np.asarray(cells_on_cell, np.int64)
    valid = coc < n_cells
    return types.SimpleNamespace(cells_on_cell=coc, valid=valid)


def test_the_SIGN_TRICK_is_upwind_on_a_non_negative_field_and_MALIs_on_a_negative_one() -> None:
    """The sign trick is upwind on a non-negative field, and MALI's on a negative one."""
    mesh = types.SimpleNamespace(cells_on_edge=np.asarray([[0, 1], [1, 2], [2, 0]]))
    u = jnp.asarray([1.0, -1.0, 0.5])
    pos = jnp.asarray([0.3, 0.7, 0.2])
    np.testing.assert_array_equal(
        sign_trick_to_edge(cast("Mesh", mesh), pos, u), upwind_to_edge(cast("Mesh", mesh), pos, u)
    )
    neg = jnp.asarray([-0.4, 0.0, 0.6])
    # edge 0 flows 0 -> 1 from a negative cell: max(-0.4, -0.0) = 0, the negative value stays home
    # edge 1 flows 2 -> 1: max(-0.0, 0.6) = 0.6; edge 2 flows 2 -> 0: max(0.6, 0.4) = 0.6
    np.testing.assert_array_equal(sign_trick_to_edge(cast("Mesh", mesh), neg, u), [0.0, 0.6, 0.6])
    assert (
        float(upwind_to_edge(cast("Mesh", mesh), neg, u)[0]) == -0.4
    )  # the plain upwind carries it


def _damage(
    cm: list[int],
    h: tuple[float, float, float] = (400.0, 300.0, 0.0),
    d0: tuple[float, float, float] = (0.2, 0.5, 0.7),
    t_max: tuple[float, float, float] = (5.0e4, 8.0e4, 0.0),
) -> damage_law.DamageStep:
    """MALI's damage step on a three-cell chain whose missing neighbour is cell 3.

    Args:
        cm: The cells' mask bits.
        h: The cells' thickness.
        d0: The damage at the step's start.
        t_max: The largest principal stress.

    Returns:
        The step's damage, Nye damage and pre-floor damage.
    """
    coc = [[1, 3], [0, 2], [1, 3]]  # a 3-cell chain, the missing neighbour at 3
    return damage_law.calculate_damage(
        cast("FrontGeometry", _geom(coc, 3)),
        jnp.asarray(d0),
        jnp.zeros(3),
        jnp.asarray(h),
        jnp.asarray(cm, jnp.int32),
        jnp.asarray([1.0e-9, 2.0e-9, 0.0]),
        jnp.asarray(t_max),
        jnp.asarray([1.0e4, -2.0e4, 0.0]),
        jnp.asarray([-1.0e-4, -2.0e-4, 0.0]),
        1.0e6,
        flow_law_exponent=N,
        rho_ice=RHO_I,
        rho_ocean=RHO_O,
        preserve_threshold=0.0,
        gl_setting="nye",
    )


@pytest.fixture(scope="module")
def damage_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict, str]:
    """The damage bank: its leaves, its arrays and its patch's grid file.

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.

    Returns:
        The leaves, the arrays and the grid file.
    """
    leaves, a = mali_bank("mali_damage")
    return leaves, a, bank_grid(a, tmp_path_factory.mktemp("damage") / "landice_grid.nc")


def _masks(bank: tuple[dict, dict, str]) -> Callable[[np.ndarray], jax.Array]:
    """MALI's cell mask at a thickness, on the patch's bed (``li_calculate_mask``).

    Args:
        bank: The damage bank's leaves, arrays and grid file.

    Returns:
        The mask at a thickness.
    """
    leaves, a, path = bank
    opt = {k: float(v) for k, v in leaves["run"]["options"].items() if v[0] not in "'."}
    adj = extent.load_mask_adjacency(path)

    def masks(h: np.ndarray) -> jax.Array:
        cm, _ = extent.mali_masks_traced(
            adj,
            jnp.asarray(h),
            jnp.asarray(a["grid.bedTopography"]),
            rho_ice=opt["config_ice_density"],
            rho_ocean=opt["config_ocean_density"],
            sea_level=opt["config_sea_level"],
            dynamic_thickness=opt["config_dynamic_thickness"],
        )
        return cm

    return masks


def _source(
    bank: tuple[dict, dict, str], law: types.ModuleType, cell_mask: jax.Array
) -> damage_law.DamageStep:
    """The damage source at MALI's shelf melt, from the stresses of MALI's step-1 velocity.

    Args:
        bank: The damage bank's leaves, arrays and grid file.
        law: The damage module, or a copy of it with a defect.
        cell_mask: The mask at the step's start.

    Returns:
        The source's step.
    """
    leaves, a, path = bank
    opt = leaves["run"]["options"]
    n = float(opt["config_flowLawExponent"])
    geom, cg = front_geometry.front_geometry_from_grid(path), law.crevasse_grid_from_grid(path)
    h0 = a["start.thickness"]
    flow_a = jnp.full((h0.size, cg.fractions.size), float(opt["config_default_flowParamA"]))
    e_max, t_max, t_min = law.principal_stresses(
        geom,
        cg.coeffs,
        a["start.uReconstructX"],
        a["start.uReconstructY"],
        cg.interface_fractions,
        flow_a,
        cg.fractions,
        a["start.stiffnessFactor"],
        flow_law_exponent=n,
    )
    return law.calculate_damage(
        geom,
        a["start.damage"],
        a["grid.damageMax"],
        jnp.asarray(h0),
        cell_mask,
        e_max,
        t_max,
        t_min,
        a["step.floatingBasalMassBal"],
        a["step.deltat"].item(),
        flow_law_exponent=n,
        rho_ice=float(opt["config_ice_density"]),
        rho_ocean=float(opt["config_ocean_density"]),
        preserve_threshold=float(opt["config_damage_preserve_threshold"]),
        gl_setting=opt["config_damage_gl_setting"].strip("'"),
    )


def _transport(bank: tuple[dict, dict, str], damage: jax.Array, *, sign_trick: bool) -> jax.Array:
    """The post-source damage carried through the step's layers.

    The advection at MALI's layer velocities, the layered mass balance (new ice at damage 0), the
    remap and the layer average.

    Args:
        bank: The damage bank's leaves, arrays and grid file.
        damage: The post-source damage.
        sign_trick: Whether the advection's edge value is MALI's sign-trick form.

    Returns:
        The column's damage before the finalize.
    """
    leaves, a, path = bank
    per_year = SECONDS_PER_YEAR / float(leaves["run"]["options"]["config_ice_density"])
    frac = np.asarray(damage_law.crevasse_grid_from_grid(path).fractions)
    h0 = a["start.thickness"]
    dt = a["step.deltat"].item() / SECONDS_PER_YEAR
    u_lay = edge_field_on_mesh(a["step.layerNormalVelocity"], file_edge_map(path)).T
    h_adv, d_adv = advect_layers(
        load_mpas_mesh(path),
        jnp.asarray(frac[:, None] * h0[None, :]),
        jnp.asarray(u_lay * SECONDS_PER_YEAR),
        jnp.broadcast_to(damage[None, :], (frac.size, h0.size))[None],
        dt,
        sign_trick=sign_trick,
    )
    z = jnp.zeros((1, h0.size))
    h2, t2 = apply_mass_balance_layers(
        h_adv,
        d_adv,
        jnp.asarray(a["step.sfcMassBalApplied"]) * per_year,
        jnp.asarray(a["step.basalMassBalApplied"]) * per_year,
        z,
        z,
        dt,
    )
    t3 = vertical_remap(
        h2,
        t2,
        layer_fractions=jnp.asarray(frac),
        layer_interface_sigma=jnp.asarray(mali_sigma_grid(cast("np.ndarray", tuple(frac)))[1]),
    )[1]
    return sum((t3[0][k] * f_k for k, f_k in enumerate(frac)), jnp.zeros(h0.size))


def _damage_step(
    bank: tuple[dict, dict, str],
    law: types.ModuleType = damage_law,
    *,
    sign_trick: bool = True,
    finalize_at_start: bool = False,
) -> tuple[np.ndarray, damage_law.DamageStep]:
    """The model's damage step on MALI's step-2 inputs, at the bank's patch.

    The step is ``test_damage_vs_mali``'s: the source (`_source`), the layers' transport
    (`_transport`), and the finalize on the masks at the thickness the advection and mass balance
    left (MALI's ``thickness + calvingThickness − restoreThickness`` at the step's end).

    Args:
        bank: The damage bank's leaves, arrays and grid file.
        law: The damage module, or a copy of it with a defect.
        sign_trick: Whether the advection's edge value is MALI's sign-trick form.
        finalize_at_start: Whether the finalize reads the start's masks.

    Returns:
        The damage at the step's end, and the source's step.
    """
    leaves, a, path = bank
    opt = leaves["run"]["options"]
    masks = _masks(bank)
    cm0 = masks(a["start.thickness"])
    own = _source(bank, law, cm0)
    column = _transport(bank, own.damage, sign_trick=sign_trick)
    h_after = a["step.thickness"] + a["step.calvingThickness"] - a["step.restoreThickness"]
    out = law.finalize_damage(
        front_geometry.front_geometry_from_grid(path),
        column,
        own.damage_max,
        own.damage_nye,
        cm0 if finalize_at_start else masks(h_after),
        preserve=opt["config_preserve_damage"] == ".true.",
        gl_setting=opt["config_damage_gl_setting"].strip("'"),
    )
    return np.asarray(out), own


def test_the_damage_step_is_MALIs_on_its_patch(damage_bank: tuple[dict, dict, str]) -> None:
    """The model's damage step on MALI's state is MALI's damage at the step's end.

    hist_08's MALI run (the bank ``mali_damage``, ``config_calculate_damage``) at its second step,
    on a patch: cells drawn where each rule acts in MALI's fields, each with four rings of
    neighbours, and every neighbour of a drawn cell on its own rank, since MALI's damage beside
    another rank's cells reads a halo melt of 0. At every drawn cell the model's damage is MALI's to
    round-off: floating damage capped, grown, healed and at zero, floating ice beside grounded ice,
    grounded damage zeroed, and damage kept where the step then calved. The source's Nye floor
    binds at a drawn cell.

    Args:
        damage_bank: The bank's leaves, arrays and grid file.
    """
    leaves, a, _path = damage_bank
    assert leaves["run"]["options"]["config_calculate_damage"] == ".true."
    ours, own = _damage_step(damage_bank)
    core, mali = a["core"], a["step.damage"]
    miss = np.abs(ours[core] - mali[core])
    print(
        f"\n{core.size} drawn cells of {a['cells'].size}: max {miss.max():.3e}, "
        f"bitwise {(miss == 0).mean():.1%}"
    )
    assert miss.max() <= _BAND
    # what acts: each class in MALI's fields, and the Nye floor in the source
    for name in (k for k in a if k.startswith("class.")):
        assert a[name].size, name
    nye = np.asarray(own.damage_nye)[core]
    assert ((np.asarray(own.damage)[core] == nye) & (nye > 0.0)).any()


@pytest.mark.parametrize("defect", ["sign_trick_off", "finalize_at_start", *_LAW_DEFECTS])
def test_the_damage_row_is_red_on_a_defect(
    damage_bank: tuple[dict, dict, str], defect: str
) -> None:
    """The damage row is red on each defect.

    The advection's plain upwind edge value, the finalize on the step's start masks, the Nye floor
    dropped, the damage left uncapped (the source's cap and the finalize's both), the grounding
    line's rule dropped, and the shelf melt's term not taken per unit thickness. Each change is
    checked to land.

    Args:
        damage_bank: The bank's leaves, arrays and grid file.
        defect: The defect injected.
    """
    _leaves, a, _path = damage_bank
    if defect in _LAW_DEFECTS:
        ours, _own = _damage_step(damage_bank, module_with(damage_law, *_LAW_DEFECTS[defect]))
    else:
        ours, _own = _damage_step(
            damage_bank,
            sign_trick=defect != "sign_trick_off",
            finalize_at_start=defect == "finalize_at_start",
        )
    core = a["core"]
    missed = int((np.abs(ours[core] - a["step.damage"][core]) > _BAND).sum())
    print(f"\n{defect}: {missed} cells missed")
    assert missed > 0, defect


@pytest.fixture(scope="module")
def damage_np1_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict, str]:
    """The one-rank damage bank: its leaves, its arrays and its patch's grid file.

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.

    Returns:
        The leaves, the arrays and the grid file.
    """
    leaves, a = mali_bank("mali_damage_np1")
    return leaves, a, bank_grid(a, tmp_path_factory.mktemp("damage_np1") / "landice_grid.nc")


def _across(a: dict) -> np.ndarray:
    """The drawn cells' neighbours on another rank of the bank's decomposition.

    Args:
        a: The one-rank bank's arrays.

    Returns:
        Whether each patch cell neighbours a drawn cell from another rank.
    """
    coc = a["mesh.cellsOnCell"].astype(np.int64) - 1
    part = a["partition.cellProcID"]
    across = np.zeros(part.size, bool)
    for c in a["core"]:
        nb = coc[c][coc[c] >= 0]
        across[nb[part[nb] != part[c]]] = True
    return across


def test_the_damage_step_is_MALIs_at_one_rank_beside_another_ranks_cells(
    damage_np1_bank: tuple[dict, dict, str],
) -> None:
    """At one rank the model's damage step is MALI's where a decomposition reads a halo.

    hist_08's MALI run of ``mali_2000`` at one rank (the bank ``mali_damage_np1``), its second
    step, on a patch: cells drawn where each rule acts and where hist_08's 16-rank decomposition
    (``graph.info.part.16``, the one ``mali_2000`` ran on) puts the cell beside another rank's,
    among them cells into which a floating neighbour across the partition with shelf melt flows.
    At 16 ranks MALI reads such a neighbour's shelf melt as 0 (`mpas_li_iceshelf_melt.F:1368-1372`),
    so ``test_damage_vs_mali``'s row holds the model to that run only off them. At one rank no cell
    reads a halo, and at every drawn cell the model's damage is MALI's to round-off.

    Args:
        damage_np1_bank: The bank's leaves, arrays and grid file.
    """
    leaves, a, _path = damage_np1_bank
    assert leaves["run"]["options"]["config_calculate_damage"] == ".true."
    print("\n" + "\n".join(leaves["run"]["lines"]["albany_cells"]))
    ours, own = _damage_step(damage_np1_bank)
    core, mali = a["core"], a["step.damage"]
    miss = np.abs(ours[core] - mali[core])
    print(
        f"{core.size} drawn cells of {a['cells'].size}: max {miss.max():.3e}, "
        f"bitwise {(miss == 0).mean():.1%}"
    )
    assert miss.max() <= _BAND
    # what acts: each class in MALI's fields, every drawn cell beside another rank's, a melting
    # neighbour across the partition, and the Nye floor in the source
    for name in (k for k in a if k.startswith("class.")):
        assert a[name].size, name
    across = _across(a)
    coc = a["mesh.cellsOnCell"].astype(np.int64) - 1
    assert all(across[coc[c][coc[c] >= 0]].any() for c in core)
    assert (a["step.floatingBasalMassBal"][across] != 0.0).any()
    nye = np.asarray(own.damage_nye)[core]
    assert ((np.asarray(own.damage)[core] == nye) & (nye > 0.0)).any()


def test_the_one_rank_damage_row_is_red_on_a_halo_read(
    damage_np1_bank: tuple[dict, dict, str],
) -> None:
    """The one-rank row is red when the drawn cells read a halo's shelf melt as 0.

    Each drawn cell's neighbours on another rank of the 16-rank decomposition take a shelf melt
    of 0, as MALI's rank holding the cell reads a halo cell's (`mpas_li_iceshelf_melt.F:1368-1372`).
    The change is checked to land.

    Args:
        damage_np1_bank: The bank's leaves, arrays and grid file.
    """
    leaves, a, path = damage_np1_bank
    across = _across(a)
    melt = np.where(across, 0.0, a["step.floatingBasalMassBal"])
    assert (melt != a["step.floatingBasalMassBal"]).any()
    ours, _own = _damage_step((leaves, {**a, "step.floatingBasalMassBal": melt}, path))
    core = a["core"]
    missed = int((np.abs(ours[core] - a["step.damage"][core]) > _BAND).sum())
    print(f"\na halo read: {missed} cells missed")
    assert missed > 0


#: The grounding-line row's defects under ``extrapolate``: passages of `front` and their
#: replacements (a mean over every valid neighbour, a mean over the dynamic floating ones only)
_GL_DEFECTS = {
    "every_neighbour": ("        take = pad_f[coc] & valid\n", "        take = valid\n"),
    "dynamic_only": (
        "        take = pad_f[coc] & valid\n",
        "        dyn = jnp.concatenate([(cm & 2) != 0, jnp.zeros(1, dtype=bool)])\n"
        "        take = pad_f[coc] & dyn[coc] & valid\n",
    ),
}


@pytest.fixture(scope="module")
def damage_gl_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict, str]:
    """The grounding line's damage bank under ``extrapolate``: leaves, arrays, patch grid file.

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.

    Returns:
        The leaves, the arrays and the grid file.
    """
    leaves, a = mali_bank("mali_damage_gl_extrapolate")
    return leaves, a, bank_grid(a, tmp_path_factory.mktemp("damage_gl") / "landice_grid.nc")


def test_the_damage_step_is_MALIs_at_the_grounding_line_under_extrapolate(
    damage_gl_bank: tuple[dict, dict, str],
) -> None:
    """Under ``extrapolate`` the model's damage step is MALI's at the grounding line.

    hist_08's MALI run of ``mali_2000`` with ``config_damage_gl_setting = 'extrapolate'``, at 16
    ranks on its partition (the bank ``mali_damage_gl_extrapolate``), its second step, on a patch
    of four rings: grounding-line cells with one floating neighbour, with several, with one that is
    not dynamic, and with one beside a cell that is not floating, each with every cell within three
    rings on its own rank. MALI sets each to the mean of its floating neighbours' damage, every
    floating cell counted, in both routines (`mpas_li_calving.F:3700-3727`, `:3892-3924`), and the
    transport carries a grounding-line cell's mean into the shelf. At every drawn cell the model's
    damage is MALI's to round-off.

    Args:
        damage_gl_bank: The bank's leaves, arrays and grid file.
    """
    leaves, a, _path = damage_gl_bank
    assert leaves["run"]["options"]["config_damage_gl_setting"] == "'extrapolate'"
    ours, _own = _damage_step(damage_gl_bank)
    core, mali = a["core"], a["step.damage"]
    miss = np.abs(ours[core] - mali[core])
    print(
        f"\n{core.size} drawn cells of {a['cells'].size}: max {miss.max():.3e}, "
        f"bitwise {(miss == 0).mean():.1%}"
    )
    assert miss.max() <= _BAND
    # what acts: each class in MALI's fields, and damage on MALI's grounding-line cells
    for name in (k for k in a if k.startswith("class.")):
        assert a[name].size, name
    assert (mali[core] > 0.0).any()


@pytest.mark.parametrize("defect", ["nye", *_GL_DEFECTS])
def test_the_grounding_line_row_is_red_on_a_defect(
    damage_gl_bank: tuple[dict, dict, str], defect: str
) -> None:
    """The grounding-line row is red on each defect.

    ``'nye'`` in place of ``'extrapolate'``, the mean over every valid neighbour, and the mean over
    the dynamic floating neighbours only. Each change is checked to land.

    Args:
        damage_gl_bank: The bank's leaves, arrays and grid file.
        defect: The defect injected.
    """
    leaves, a, path = damage_gl_bank
    if defect == "nye":
        options = {**leaves["run"]["options"], "config_damage_gl_setting": "'nye'"}
        nye = ({**leaves, "run": {**leaves["run"], "options": options}}, a, path)
        ours, _own = _damage_step(nye)
    else:
        ours, _own = _damage_step(damage_gl_bank, module_with(damage_law, *_GL_DEFECTS[defect]))
    core = a["core"]
    missed = int((np.abs(ours[core] - a["step.damage"][core]) > _BAND).sum())
    print(f"\n{defect}: {missed} cells missed")
    assert missed > 0, defect


def test_the_damage_rules_on_literal_cells() -> None:
    """Grounded ice is zeroed; a grounding-line cell's floating neighbour takes its Nye damage."""
    floating = _ICE | _FLOATING | _DYNAMIC
    st = _damage([floating, floating, 0])
    assert float(st.damage[2]) == 0.0 and float(st.damage_nye[2]) == 0.0  # H = 0
    grounded_gl = _ICE | _DYNAMIC | _GL
    st2 = _damage([grounded_gl, floating, 0])
    assert float(st2.damage[0]) == 0.0
    assert float(st2.damage[1]) == pytest.approx(float(st2.damage_nye[1]), rel=0, abs=0)


def test_the_FINALIZE_bounds_and_zeroes_on_its_masks() -> None:
    """The finalize bounds the damage, and zeroes it on its masks."""
    floating = _ICE | _FLOATING | _DYNAMIC
    geom = _geom([[1, 3], [0, 2], [1, 3]], 3)
    d = jnp.asarray([1.3, -0.2, 0.4])
    out = damage_law.finalize_damage(
        cast("FrontGeometry", geom),
        d,
        jnp.asarray([0.0, 0.5, 0.0]),
        jnp.zeros(3),
        jnp.asarray([floating, floating, 0]),
        preserve=True,
        gl_setting="nye",
    )
    # capped at 1; raised to damageMax under preserve (0.5); an ice-free cell zeroed
    np.testing.assert_array_equal(np.asarray(out), [1.0, 0.5, 0.0])
    off = damage_law.finalize_damage(
        cast("FrontGeometry", geom),
        d,
        jnp.asarray([0.0, 0.5, 0.0]),
        jnp.zeros(3),
        jnp.asarray([floating, floating, 0]),
        preserve=False,
        gl_setting="nye",
    )
    np.testing.assert_array_equal(np.asarray(off), [1.0, 0.0, 0.0])
    with pytest.raises(NotImplementedError, match="config_damage_gl_setting"):
        damage_law.finalize_damage(
            cast("FrontGeometry", geom),
            d,
            jnp.zeros(3),
            jnp.zeros(3),
            jnp.asarray([floating] * 3),
            preserve=False,
            gl_setting="none",
        )


#: the modules that may read ModelState.damage: its source and transport, its finalize, the writer
_DAMAGE_READERS = {
    "parameterizations/damage.py",
    "conservation/energy.py",
    "solver/mali/output.py",
    "solver/mali/fields.py",
    "core/state.py",
}


def _damage_reads(tree: ast.AST) -> list:
    return [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute)
        and n.attr in ("damage", "damage_max", "damage_nye")
        and isinstance(n.ctx, ast.Load)
        and isinstance(n.value, ast.Name)
        and n.value.id in ("state", "s", "st", "s0", "new", "state0")
    ]


def test_NOTHING_on_the_steps_value_path_reads_the_damage() -> None:
    """Nothing on the step's value path reads the damage.

    The default program is unchanged and an opened damage moves nothing else because no process but
    the damage's own reads ``ModelState.damage``: under the constraints that admit it (the rheology
    coupling off, no damage calving) MALI's damage feeds nothing back. A read anywhere else is a
    coupling this model does not declare. Negative control: a seeded read in a module outside the
    set is caught.
    """
    offenders = []
    for path in sorted(_SRC.rglob("*.py")):
        rel = path.relative_to(_SRC).as_posix()
        if rel in _DAMAGE_READERS:
            continue
        lines = _damage_reads(ast.parse(path.read_text(encoding="utf-8")))
        offenders += [f"{rel}:{ln}" for ln in lines]
    assert not offenders, f"ModelState.damage read outside its own processes: {offenders}"
    seeded = ast.parse("def process(state):\n    return state.H * (1 - state.damage)\n")
    assert _damage_reads(seeded) == [2]
