"""MALI's front ablation (`front.front_ablation`), unit, 0 solves, against MALI's own output.

The bank is ``mali_front_ablation`` (``tests/baselines/banked/``): MALI 175ca1c47b's run of the
front-ablation fixture (``tools/mali_reference/author_face_melt_fixture.py``) under
``specified_calving_velocity``. That calls ``li_apply_front_ablation_velocity``
(``mpas_li_calving.F:2552-3287``) on the grounded face and the floating front together, once at the
start with a zero step (``mpas_li_core.F:947-957``) and once in the step. The row drives the model's
front ablation from MALI's inputs, with the masks the model computes, and holds its ablation and
bound to MALI's ``calvingThickness`` and ``calvingCFLdt`` bitwise. The calving is slow, so the
clean-up that follows the ablation in ``specified_calving_velocity`` acts nowhere, and the calving
thickness is the ablation's. The grounded face melt's arms and the cascade are held by
`test_face_melt`, on its own bank.

`case` is a marine margin built in MALI's mask bits, the input of `test_face_melt`'s tangent and
resolver rows.
"""

import pathlib
import shutil
import zipfile
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_fct import hex_patch

from jaxmali.parameterizations import extent, front, front_geometry

if TYPE_CHECKING:
    from typing import Any

jax.config.update("jax_enable_x64", True)

ICE, FLO, DYN, MAR, DMAR, GL = 32, 4, 2, 8, 16, 256
#: The cell-mask bits the front ablation reads.
FRONT_BITS = ICE | FLO | DYN | MAR | DMAR | GL


def bank_mesh(arrays: dict) -> tuple[front_geometry.FrontGeometry, extent.MaskAdjacency]:
    """A bank's mesh as the front ablation and the masks read it.

    Args:
        arrays: The bank's arrays; ``mesh.*`` hold the grid's fields, MPAS's 1-based indices with 0
            for none.

    Returns:
        The front geometry, and the mask adjacency with a missing neighbour as the cell count.
    """
    noc = arrays["mesh.nEdgesOnCell"]
    n = noc.size

    def idx(name: str) -> np.ndarray:
        return arrays[f"mesh.{name}"].astype(np.int64) - 1

    def pad(name: str) -> np.ndarray:
        return np.where(idx(name) < 0, n, idx(name))

    geom = front_geometry.front_geometry(
        noc,
        idx("edgesOnCell"),
        idx("cellsOnCell"),
        idx("cellsOnEdge"),
        arrays["mesh.dcEdge"],
        arrays["mesh.dvEdge"],
        arrays["mesh.angleEdge"],
        arrays["mesh.areaCell"],
    )
    adj = extent.MaskAdjacency(
        n_cells=n,
        n_edges_on_cell=noc,
        cells_on_cell=pad("cellsOnCell"),
        cells_on_vertex=pad("cellsOnVertex"),
        cells_on_edge=pad("cellsOnEdge"),
    )
    return geom, adj


def _bank_masks(adj: extent.MaskAdjacency, h: np.ndarray, bed: np.ndarray, options: dict) -> tuple:
    """The cell and edge masks the model computes at a bank's state.

    Args:
        adj: The mask adjacency (`bank_mesh`).
        h: The thickness.
        bed: The bed's elevation.
        options: A run's options in the bank, as MALI's namelist writes them.

    Returns:
        The cell mask, and the edge mask.
    """
    cm, _vm, em = extent.mali_masks(
        adj,
        h,
        bed,
        rho_ice=float(options["config_ice_density"]),
        rho_ocean=float(options["config_ocean_density"]),
        sea_level=float(options["config_sea_level"]),
        dynamic_thickness=float(options["config_dynamic_thickness"]),
    )
    return np.asarray(cm), np.asarray(em)


def neighbours(adj: extent.MaskAdjacency, c: int | np.integer) -> np.ndarray:
    """A cell's neighbours on the mesh.

    Args:
        adj: The mask adjacency.
        c: The cell.

    Returns:
        Its neighbours, the domain's edge left out.
    """
    nb = adj.cells_on_cell[c, : adj.n_edges_on_cell[c]]
    return nb[nb < adj.n_cells]


def case(
    seed: int = 5, nx: int = 14, ny: int = 12, speed: tuple[float, float] = (1e-5, 4e-5)
) -> tuple:
    """Build a marine margin in MALI's bit rules.

    Rows 0-5: grounded ice to column 7 facing open ocean (the grounded face), a thin non-dynamic
    floating fringe at column 8 and stranded thin cells at column 9. Rows 6-11: a floating tongue
    with its own thin fringe. Land at columns 0-1. Face-melt speeds of ~300-1300 m/a, so a thin
    dynamic margin cell runs out of ice and its leftover cascades.

    Args:
        seed: The patch's and the perturbations' seed.
        nx: The patch's columns.
        ny: The patch's rows.
        speed: The range the face-melt speed is drawn from [m/s].

    Returns:
        The patch, the thickness, the bed, the cell and edge masks, the velocity's two components
        and the face-melt speed.
    """
    g = hex_patch(nx=nx, ny=ny, seed=seed)
    rng = np.random.default_rng(seed)
    n = len(g["noc"])
    coc, h, bed, float_ = _case_geometry(g, nx, ny, n, rng)
    cm, em = _case_masks(g, coc, n, h, float_)
    u = rng.normal(0.0, 3e-6, n)
    v = rng.normal(0.0, 3e-6, n)
    u[::7] = 0.0
    v[::7] = 0.0  # scale_edge_length's mag = 0 branch
    av = rng.uniform(*speed, n)
    return g, h, bed, cm.astype(np.int64), em.astype(np.int64), u, v, av


def _case_geometry(g: dict, nx: int, ny: int, n: int, rng: np.random.Generator) -> tuple:
    """Lay out the margin's thickness and bed, and the cells that float.

    Args:
        g: The patch.
        nx: Its columns.
        ny: Its rows.
        n: Its cell count.
        rng: The perturbations' generator.

    Returns:
        The patch's neighbours, the thickness, the bed and the floating cells.
    """
    coc = g["coc"]
    cols = np.tile(np.arange(nx), ny)[:n]
    rows = np.repeat(np.arange(ny), nx)[:n]
    low = rows < 6
    bed = np.where(cols < 2, 50.0, -250.0 - 25.0 * cols)
    h = np.zeros(n)
    h = np.where(low & (cols < 8), 1300.0 - 70.0 * cols, h)
    h = np.where(low & (cols == 7) & (rows % 2 == 1), 14.0, h)  # thin dynamic margin cells
    h = np.where(low & (cols == 8) & (rows % 3 != 0), 6.0, h)  # the non-dynamic fringe
    h = np.where(low & (cols == 9), 8.0, h)  # stranded beyond it, removed in part
    h = np.where(~low & (cols < 5), 1300.0 - 70.0 * cols, h)
    h = np.where(~low & (cols >= 5) & (cols < 9), 320.0 - 30.0 * (cols - 5), h)  # the tongue
    h = np.where(~low & (cols == 9) & (rows % 2 == 0), 5.0, h)
    h = h * rng.uniform(0.97, 1.03, n)
    float_ = (h > 0) & (h * 910.0 / 1028.0 < -bed)
    float_ = float_ & ~(low & (cols < 8) & (h > 20.0))  # the lower rows' thick margin grounded
    bed = np.where(low & (cols < 8) & (h > 20.0), np.minimum(bed, -0.5 * h), bed)
    return coc, h, bed, float_


def _case_masks(g: dict, coc: np.ndarray, n: int, h: np.ndarray, float_: np.ndarray) -> tuple:
    """Write the margin's cell and edge masks in MALI's bits.

    Args:
        g: The patch.
        coc: Its neighbours, -1 for none.
        n: Its cell count.
        h: The thickness.
        float_: The floating cells.

    Returns:
        The cell mask and the edge mask.
    """
    dyn = h > 10.0
    ice = h > 0

    def nbv(a: np.ndarray) -> np.ndarray:
        return np.array([[a[j] if j >= 0 else False for j in coc[i]] for i in range(n)])

    margin = ice & np.any(~nbv(ice) & (coc >= 0), axis=1)
    dmargin = dyn & np.any(~nbv(dyn) & (coc >= 0), axis=1)
    gl = ice & ~float_ & np.any(nbv(float_), axis=1)
    cm = ICE * ice + FLO * float_ + DYN * dyn + MAR * margin + DMAR * dmargin + GL * gl
    coe = g["coe"]
    a, b_ = coe[:, 0], coe[:, 1]
    ice_e = np.where(b_ >= 0, ice[np.maximum(b_, 0)], False)
    dyn_e = np.where(b_ >= 0, dyn[np.maximum(b_, 0)], False)
    em = MAR * (ice[a] != ice_e) + DYN * (dyn[a] | dyn_e)
    return cm, em


def _calving_inputs(leaves: dict, a: dict, at: str) -> tuple:
    """The front ablation's inputs at MALI's calving run's start or step, and MALI's result.

    Args:
        leaves: The bank's leaves.
        a: The bank's arrays.
        at: ``init``, MALI's call at the start with a zero step, or ``step``.

    Returns:
        The geometry and adjacency; the thickness, bed, masks, top-level velocity and calving
        speed; the step [s]; whether the leftover passes on; and MALI's ablation and bound.
    """
    geom, adj = bank_mesh(a)
    opts = leaves["runs"]["calving"]["options"]
    bed = a["input.bedTopography"]
    h = a["input.thickness"] if at == "init" else a["calving.0.thickness"]
    cm, em = _bank_masks(adj, h, bed, opts)
    speed = np.full(h.size, float(opts["config_calving_velocity_const"]))
    t, dt = (0, 0.0) if at == "init" else (1, a["calving.1.deltat"].item())
    x = (h, bed, cm, em, a["calving.0.uReconstructX_top"], a["calving.0.uReconstructY_top"], speed)
    distribute = opts["config_distribute_unablatedVolumeDynCell"] == ".true."
    want = (a[f"calving.{t}.calvingThickness"], a[f"calving.{t}.calvingCFLdt"].item())
    return geom, adj, x, dt, distribute, want


def _ablate(
    geom: front_geometry.FrontGeometry, x: tuple, dt: float, distribute: bool, **flags: bool
) -> tuple:
    """The model's front ablation, as rate-based calving calls it unless ``flags`` say otherwise.

    Args:
        geom: The front geometry.
        x: The thickness, bed, masks, top-level velocity and speed.
        dt: The step [s].
        distribute: Whether a cell's leftover passes to its neighbours.
        **flags: Arms that replace calving's (grounded and floating, not the grounding line).

    Returns:
        The ablation and the bound [s].
    """
    arms = {"apply_to_grounded": True, "apply_to_floating": True, "apply_to_grounding_line": False}
    return cast("Any", front).front_ablation(
        geom,
        *(jnp.asarray(v) for v in x),
        dt,
        sea_level=0.0,
        distribute_unablated=distribute,
        **cast("dict[str, Any]", {**arms, **flags}),
    )


def _assert_calving_reach(
    a: dict, adj: extent.MaskAdjacency, x: tuple, want: tuple, at: str
) -> None:
    """Assert from MALI's output that the arms the calving run selects act, each in several cells.

    Args:
        a: The bank's arrays.
        adj: The mask adjacency.
        x: The front ablation's inputs (`_calving_inputs`).
        want: MALI's ablation and bound.
        at: ``init`` or ``step``.
    """
    h, cm, u, v = x[0], x[2], x[4], x[5]
    abl, max_dt = want
    assert np.count_nonzero(abl) >= 3 and max_dt < 1.0e15, (np.count_nonzero(abl), max_dt)
    floating = (cm & FLO) != 0
    if at == "init":
        # a zero step removes the stranded floating cells whole, and nothing else
        stranded = floating & ((cm & DYN) == 0) & (abl == h) & (h > 0)
        assert np.sum(stranded) >= 4 and np.all((abl == 0) | stranded)
        return
    fam = a["calving.1.frontAblationMask"]
    grounded = ((cm & ICE) != 0) & ~floating
    assert np.any((fam == 1) & floating) and np.any((fam == 1) & grounded)
    fdyn = floating & ((cm & DYN) != 0)
    nbs = [neighbours(adj, c) for c in np.flatnonzero(fam == 2)]
    assert any(grounded[nb].any() for nb in nbs)  # two cells back
    assert any(fdyn[nb].any() and not grounded[nb].any() for nb in nbs)
    assert np.any((fam == 1) & (u == 0.0) & (v == 0.0))  # a front cell at rest
    assert np.any((abl > 0) & (abl < h)) and np.any((abl == h) & (h > 0))


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("at", ["init", "step"])
def test_the_front_ablation_is_MALIs_bitwise(
    mali_bank: Callable[..., tuple[dict, dict]], at: str, jit: bool
) -> None:
    """The front ablation is MALI's, bitwise, at the start and in the step of MALI's calving run.

    MALI's ``calvingThickness`` and ``calvingCFLdt`` against the model's front ablation on the
    grounded face and the floating front (``specified_calving_velocity``'s arms), from MALI's state
    and top-level velocity, with the masks the model computes there. At the start MALI calls it with
    a zero step, which removes the stranded floating cells. Can fail: a branch, a sum's order, the
    two-cells-back list, the stranded cells, a product's rounding, the masks' bits.

    Args:
        mali_bank: The reader of MALI's banks.
        at: ``init`` or ``step``.
        jit: Whether the front ablation runs jitted.
    """
    leaves, a = mali_bank("mali_front_ablation")
    geom, adj, x, dt, distribute, want = _calving_inputs(leaves, a, at)
    if at == "step":
        # the masks the model computes are MALI's on every bit the front ablation reads
        np.testing.assert_array_equal(x[2] & FRONT_BITS, a["calving.0.cellMask"] & FRONT_BITS)
        np.testing.assert_array_equal(x[3], a["calving.0.edgeMask"])
    np.testing.assert_array_equal(a["calving.1.calvingVelocity"], x[-1])

    def run(*y: jax.Array) -> tuple:
        """The front ablation on ``y``.

        Args:
            *y: The thickness, bed, masks, velocity and speed.

        Returns:
            The ablation and the bound.
        """
        return _ablate(geom, y, dt, distribute)

    abl, max_dt = (jax.jit(run) if jit else run)(*x)
    np.testing.assert_array_equal(np.asarray(abl), want[0])
    assert float(max_dt) == want[1]
    _assert_calving_reach(a, adj, x, want, at)


@pytest.mark.parametrize("defect", ["no_floating_arm", "velocity_turned"])
def test_the_front_ablation_row_is_red_on_a_defect(
    mali_bank: Callable[..., tuple[dict, dict]], defect: str
) -> None:
    """The bank's row is red on a defect, each checked to change the input it targets.

    The floating arm left off, or the velocity's components swapped.

    Args:
        mali_bank: The reader of MALI's banks.
        defect: The defect injected.
    """
    leaves, a = mali_bank("mali_front_ablation")
    geom, _adj, x, dt, distribute, want = _calving_inputs(leaves, a, "step")
    flags = {}
    if defect == "no_floating_arm":
        flags = {"apply_to_floating": False}
    else:
        assert not np.array_equal(x[4], x[5])
        x = (*x[:4], x[5], x[4], x[6])
    abl = _ablate(geom, x, dt, distribute, **flags)[0]
    assert not np.array_equal(np.asarray(abl), want[0]), defect


def test_a_bank_of_MALIs_results_is_read_only_as_its_leaves_name_it(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path: pathlib.Path
) -> None:
    """A bank of MALI's results is read only as its leaves name it.

    An array changed by one ulp after the capture, or left out, is refused by name.

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path: A directory for the changed copy.
    """
    leaves, a = mali_bank("mali_front_ablation")
    name = "calving.1.calvingThickness"
    moved = dict(a)
    i = int(np.flatnonzero(a[name] > 0.0)[0])
    moved[name] = a[name].copy()
    moved[name][i] = np.nextafter(a[name][i], np.inf)
    assert moved[name][i] != a[name][i]
    banked = pathlib.Path(__file__).resolve().parents[1] / "baselines" / "banked"
    shutil.copy(banked / "mali_front_ablation.json", tmp_path)
    with zipfile.ZipFile(tmp_path / "mali_front_ablation.npz", "w") as zf:
        for k, v in moved.items():
            with zf.open(f"{k}.npy", "w") as fh:
                np.lib.format.write_array(fh, v, allow_pickle=False)
    with pytest.raises(ValueError, match=name):
        mali_bank("mali_front_ablation", tmp_path)
    del moved[name]
    np.savez(tmp_path / "mali_front_ablation.npz", **moved)
    with pytest.raises(ValueError, match=name):
        mali_bank("mali_front_ablation", tmp_path)
    assert leaves["provenance"]["mali_commit"].startswith("175ca1c47b")
