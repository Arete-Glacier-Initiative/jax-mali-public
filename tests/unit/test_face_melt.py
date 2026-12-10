"""MALI's grounded face melt, unit, 0 solves, against MALI's own output.

The laws are `melt.ismip6_tf_at_seafloor` and `melt.ismip6_face_melt_speed`, and the process is
`front.face_melt_process`, built by `front.face_melt_process_from_config`. The bank is
``mali_face_melt`` (``tests/baselines/banked/``): MALI 175ca1c47b's five runs of the front-ablation
fixture (``tools/mali_reference/author_face_melt_fixture.py``), one step each, under
``li_face_melt_grounded_ice`` (``mpas_li_iceshelf_melt.F:81-186``). They run the ISMIP6 law
(``grounded_face_melt_ismip6``, ``:1716-1978``) and the uniform rate, each with a shelf melt (the
front ablation at the grounded face) and without one (at the grounding line), and the ISMIP6 law
with the leftover kept. The rows hold the seafloor forcing to MALI's ``ismip6_2dThermalForcing``,
the speed to ``faceMeltSpeed``, and the process's thickness and bound to ``thickness -
faceMeltingThickness`` and ``faceMeltingCFLdt``, bitwise, each from MALI's inputs.
"""

import dataclasses
import math
import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_front_ablation import bank_mesh, case, neighbours

from jaxmali.core.config import config_from_namelist
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.parameterizations import extent, front, front_geometry, melt

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.core.config import Config
    from jaxmali.core.streams import InputStream
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Process

jax.config.update("jax_enable_x64", True)

_Z = np.array([-15.0, -60.0, -150.0, -300.0, -450.0, -600.0])  # shallowest first


def _tf_case(n: int = 40, seed: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beds above the first layer, between layers, below the last, and on land.

    Args:
        n: The random cells beside the nine set ones.
        seed: The random draw's seed.

    Returns:
        The 3-D thermal forcing, the beds, and the forcing's offset.
    """
    rng = np.random.default_rng(seed)
    bed = np.concatenate(
        [[-5.0, -15.0, -60.0, -100.0, -450.0, -600.0, -900.0, 20.0, 0.0], rng.uniform(-800, 50, n)]
    )
    tf3 = rng.uniform(-0.5, 4.0, (_Z.size, bed.size))
    delta_t = rng.uniform(-0.3, 0.4, bed.size)
    return tf3, bed, delta_t


#: The bank's runs: the law, the shelf melt (on: the grounded face's arm; 'none': the grounding
#: line's) and, in one, the leftover kept.
_RUNS = (
    "ismip6_shelf",
    "ismip6_no_shelf",
    "ismip6_shelf_kept",
    "uniform_shelf",
    "uniform_no_shelf",
)
_ISMIP6_RUNS = _RUNS[:3]
_FRONT, _STRANDED = 1, 3  # frontAblationMask: a dynamic front cell, a stranded floating cell


def _bank_config(options: dict) -> "Config":
    """A run's configuration, from the options its bank keeps.

    Args:
        options: The options, as MALI's namelist writes them.

    Returns:
        The configuration.
    """
    return config_from_namelist("".join(f"{k} = {v}\n" for k, v in sorted(options.items())))


def _ocean(a: dict) -> dict:
    """The fixture's ISMIP6 ocean forcing, as the laws read it.

    Args:
        a: The bank's arrays.

    Returns:
        ``tf_3d`` (layer by cell), ``z_ocean`` and ``delta_t``.
    """
    return {
        "tf_3d": a["input.ismip6shelfMelt_3dThermalForcing"].T,
        "z_ocean": a["input.ismip6shelfMelt_zOcean"],
        "delta_t": a["input.ismip6shelfMelt_deltaT"],
    }


def _speed(cfg: "Config", bed: np.ndarray, runoff: jax.Array, tf: jax.Array) -> jax.Array:
    """The ISMIP6 face-melt speed with a configuration's constants.

    Args:
        cfg: The configuration.
        bed: The bed's elevation.
        runoff: The runoff.
        tf: The seafloor thermal forcing.

    Returns:
        The speed [m s^-1].
    """
    return melt.ismip6_face_melt_speed(
        jnp.asarray(bed),
        runoff,
        tf,
        sea_level=cfg.sea_level,
        coefficient=cfg.subglacial_discharge_coefficient,
        alpha=cfg.alpha_subglacial_discharge,
        intercept=cfg.subglacial_discharge_intercept,
        beta=cfg.beta_ocean_thermal_forcing,
        add_tf=cfg.add_ocean_thermal_forcing,
    )


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_the_seafloor_thermal_forcing_is_MALIs_bitwise(
    mali_bank: Callable[..., tuple[dict, dict]], jit: bool
) -> None:
    """The seafloor thermal forcing is MALI's ``ismip6_2dThermalForcing``, bitwise.

    From the fixture's 3-D forcing, its layers and its offset, at every cell's bed. Can fail: the
    layer the loop stops at, the branch, the depth correction's rounding.

    Args:
        mali_bank: The reader of MALI's banks.
        jit: Whether the law runs jitted.
    """
    _leaves, a = mali_bank("mali_face_melt")
    oc, bed = _ocean(a), a["input.bedTopography"]
    fn = cast(
        "Callable[..., jax.Array]",
        jax.jit(melt.ismip6_tf_at_seafloor) if jit else melt.ismip6_tf_at_seafloor,
    )
    got = np.asarray(
        fn(
            *(jnp.asarray(oc[k]) for k in ("tf_3d", "z_ocean")),
            jnp.asarray(bed),
            jnp.asarray(oc["delta_t"]),
        )
    )
    for run in _ISMIP6_RUNS:
        np.testing.assert_array_equal(got, a[f"{run}.1.ismip6_2dThermalForcing"])
    # every branch acts: above the first layer, between layers, at or past the last, and land
    z, marine = oc["z_ocean"], bed < 0.0
    for branch in (bed > z[0], (bed <= z[0]) & (bed > z[-2]), bed <= z[-2]):
        assert np.sum(marine & branch) >= 3
    assert np.sum(~marine) >= 3 and np.any(oc["delta_t"] != 0.0)


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
def test_the_ISMIP6_face_melt_speed_is_MALIs_bitwise(
    mali_bank: Callable[..., tuple[dict, dict]], jit: bool
) -> None:
    """The ISMIP6 face-melt speed is MALI's ``faceMeltSpeed``, bitwise.

    From the runoff and MALI's own seafloor forcing, with each run's constants. Can fail: the order
    of the products, a constant divisor folded into a reciprocal, a power at a zero base.

    Args:
        mali_bank: The reader of MALI's banks.
        jit: Whether the law runs jitted.
    """
    leaves, a = mali_bank("mali_face_melt")
    bed, runoff = a["input.bedTopography"], a["input.ismip6Runoff"]
    for run in _ISMIP6_RUNS:
        cfg = _bank_config(leaves["runs"][run]["options"])
        tf = a[f"{run}.1.ismip6_2dThermalForcing"]

        def fn(r: jax.Array, t: jax.Array, c: "Config" = cfg) -> jax.Array:
            """The law at the fixture's beds.

            Args:
                r: The runoff.
                t: The seafloor thermal forcing.
                c: The run's configuration.

            Returns:
                The speed.
            """
            return _speed(c, bed, r, t)

        got = np.asarray((jax.jit(fn) if jit else fn)(jnp.asarray(runoff), jnp.asarray(tf)))
        np.testing.assert_array_equal(got, a[f"{run}.1.faceMeltSpeed"])
    # coverage: warm marine cells with and without runoff, cold ones, and land
    warm = (bed < 0.0) & (tf + cfg.add_ocean_thermal_forcing > 0.0)
    assert np.sum(warm & (runoff == 0.0)) >= 3 and np.sum(warm & (runoff > 0.0)) >= 3
    assert np.sum((bed < 0.0) & ~warm) >= 3 and np.sum(bed >= 0.0) >= 3


def _process_inputs(leaves: dict, a: dict, run: str, **change: str) -> tuple:
    """The face-melt process a run's options compose, its start, and its step.

    Args:
        leaves: The bank's leaves.
        a: The bank's arrays.
        run: The run.
        **change: Options that replace the run's, as a namelist writes them.

    Returns:
        The configuration, the process, the state at the step's start, and the step [a].
    """
    geom, adj = bank_mesh(a)
    cfg = _bank_config({**leaves["runs"][run]["options"], **change})
    runoff = jnp.asarray(a["input.ismip6Runoff"])
    proc = front.face_melt_process_from_config(
        cfg,
        bed_topography=a["input.bedTopography"],
        mask_adjacency=adj,
        front_geometry=geom,
        bmb_data={k: jnp.asarray(v) for k, v in _ocean(a).items()},
        runoff=cast("jax.Array | None", lambda t: runoff),
    )
    h = a[f"{run}.0.thickness"]
    seed = np.zeros((h.size, 3, 2))
    seed[:, 0, 0], seed[:, 0, 1] = a["input.u_m_per_a"], a["input.v_m_per_a"]
    seed[:, 1:, :] = 7.0  # a deeper level the face melt must not read
    state = ModelState(
        H=jnp.asarray(h),
        u_edge=jnp.zeros(a["mesh.dvEdge"].size),
        solver_seed=(jnp.asarray(seed),),
        face_melt_cfl_s=jnp.asarray(1.0e16),
    )
    return cfg, proc, state, a[f"{run}.1.deltat"].item() / SECONDS_PER_YEAR


def _step(cfg: "Config", proc: "Process", state: ModelState, dt: float, jit: bool) -> ModelState:
    """One step of the face-melt process.

    Args:
        cfg: The configuration.
        proc: The process.
        state: The state at the step's start.
        dt: The step [a].
        jit: Whether the step runs jitted.

    Returns:
        The state after the face melt.
    """

    def step(s: ModelState) -> ModelState:
        """The process on ``s``.

        Args:
            s: The state.

        Returns:
            The state after it.
        """
        return proc(cast("Mesh", None), cfg, s, None, dt, cast("jax.Array", 0.0))

    return (jax.jit(step) if jit else step)(state)


def _reach(a: dict, run: str) -> dict[str, int]:
    """How many cells each arm of the front ablation reached in MALI's run, from MALI's fields.

    Args:
        a: The bank's arrays.
        run: The run.

    Returns:
        The counts, by arm.
    """
    _geom, adj = bank_mesh(a)
    h, cm = a[f"{run}.0.thickness"], a[f"{run}.0.cellMask"]
    fam, abl = a[f"{run}.1.frontAblationMask"], a[f"{run}.1.faceMeltingThickness"]
    floating = (cm & 4) != 0
    grounded = ((cm & 32) != 0) & ~floating
    dyn_floating = floating & ((cm & 2) != 0)
    front_nb = np.array([np.any(fam[neighbours(adj, c)] == _FRONT) for c in range(h.size)])
    non_dyn = np.flatnonzero(fam == 2)
    # a stranded cell that reads a stranded neighbour MALI's loop updated before it
    lower_stranded = []
    for c in np.flatnonzero(fam == _STRANDED):
        nb = neighbours(adj, c)
        if np.any((fam[nb] == _STRANDED) & (nb < c)):
            lower_stranded.append(c)
    req_nd = a[f"{run}.1.requiredAblationVolumeNonDynCell"]
    return {
        "front_grounded": int(np.sum((fam == _FRONT) & grounded)),
        "front_floating": int(np.sum((fam == _FRONT) & floating)),
        "two_back": sum(bool(grounded[neighbours(adj, c)].any()) for c in non_dyn),
        "from_floating": sum(
            bool(dyn_floating[neighbours(adj, c)].any() and not grounded[neighbours(adj, c)].any())
            for c in non_dyn
        ),
        "stranded_in_order": sum(bool(req_nd[c] > 0.0) for c in lower_stranded),
        "part_non_dyn": int(np.sum((fam >= 2) & (abl > 0.0) & (abl < h))),
        "at_rest": int(
            np.sum(
                (fam == _FRONT)
                & (a[f"{run}.0.uReconstructX_top"] == 0.0)
                & (a[f"{run}.0.uReconstructY_top"] == 0.0)
            )
        ),
        "passed_on": int(
            np.sum((a[f"{run}.1.ablatedVolumeDynCell"] > 0.0) & ~front_nb & (fam != _FRONT))
        ),
        "kept": int(np.sum(a[f"{run}.1.unablatedVolumeDynCell"] > 0.0)),
    }


@pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
@pytest.mark.parametrize("run", _RUNS)
def test_the_face_melt_process_is_MALIs_bitwise(
    mali_bank: Callable[..., tuple[dict, dict]], run: str, jit: bool
) -> None:
    """The face-melt process is MALI's step, bitwise.

    ``thickness - faceMeltingThickness`` and ``faceMeltingCFLdt`` against the process, from MALI's
    thickness and the top level's velocity in m/a, at the step's thickness: the masks, the seafloor
    forcing, the speed, its depth average, the front ablation at the grounded face under a shelf
    melt and at the grounding line without one (``mpas_li_iceshelf_melt.F:121-128``), the leftover
    passed on or kept. Can fail: any stage's arithmetic, the arms, the velocity's level or units,
    the step's.

    Args:
        mali_bank: The reader of MALI's banks.
        run: The run.
        jit: Whether the step runs jitted.
    """
    leaves, a = mali_bank("mali_face_melt")
    cfg, proc, state, dt = _process_inputs(leaves, a, run)
    assert proc.conservation_position == -1 and proc.applies_at_init is False
    assert proc.initial_face_melt_cfl_s == 1.0e16
    # the top level in m/a, as the process converts it, is MALI's velocity
    seed = np.asarray(state.solver_seed[0])
    np.testing.assert_array_equal(seed[:, 0, 0] / SECONDS_PER_YEAR, a[f"{run}.0.uReconstructX_top"])
    np.testing.assert_array_equal(seed[:, 0, 1] / SECONDS_PER_YEAR, a[f"{run}.0.uReconstructY_top"])
    out = _step(cfg, proc, state, dt, jit)
    h, abl = a[f"{run}.0.thickness"], a[f"{run}.1.faceMeltingThickness"]
    np.testing.assert_array_equal(np.asarray(out.H), h - abl)
    assert float(cast("jax.Array", out.face_melt_cfl_s)) == a[f"{run}.1.faceMeltingCFLdt"].item()
    # coverage, from MALI's output: the arms the run selects act, each in more than one cell
    reach = _reach(a, run)
    assert np.sum(abl > 0.0) >= 20 and np.sum(abl == h) >= 3 and reach["at_rest"] >= 1, reach
    shelf = leaves["runs"][run]["options"]["config_basal_mass_bal_float"] != "'none'"
    assert reach["front_grounded"] >= 3 and reach["two_back"] >= 2, reach
    assert (reach["front_floating"] == 0) if shelf else (reach["front_floating"] >= 3), reach
    assert shelf or reach["from_floating"] >= 2, reach
    if run.startswith("ismip6"):
        assert reach["part_non_dyn"] >= 2 and reach["stranded_in_order"] >= 1, reach
    kept = leaves["runs"][run]["options"]["config_distribute_unablatedVolumeDynCell"] != ".true."
    assert (reach["kept"] >= 3 and reach["passed_on"] == 0) if kept else reach["passed_on"] >= 20


@pytest.mark.parametrize(
    "defect", ["offset_dropped", "forcing_not_added", "leftover_kept", "arms_swapped", "turned"]
)
def test_the_face_melt_rows_are_red_on_a_defect(
    mali_bank: Callable[..., tuple[dict, dict]], defect: str
) -> None:
    """The bank's rows are red on a defect, each checked to change the input it targets.

    The seafloor forcing without its offset; the speed without the added forcing; the leftover kept
    where MALI passed it on; the grounded face's arm where MALI took the grounding line's; the
    velocity's components swapped.

    Args:
        mali_bank: The reader of MALI's banks.
        defect: The defect injected.
    """
    leaves, a = mali_bank("mali_face_melt")
    bed = a["input.bedTopography"]
    if defect == "offset_dropped":
        oc = _ocean(a)
        assert np.any(oc["delta_t"] != 0.0)
        got = melt.ismip6_tf_at_seafloor(oc["tf_3d"], oc["z_ocean"], bed, 0.0 * oc["delta_t"])
        assert not np.array_equal(np.asarray(got), a["ismip6_shelf.1.ismip6_2dThermalForcing"])
        return
    if defect == "forcing_not_added":
        cfg = _bank_config(
            {**leaves["runs"]["ismip6_shelf"]["options"], "config_add_ocean_thermal_forcing": "0.0"}
        )
        assert cfg.add_ocean_thermal_forcing == 0.0
        got = _speed(cfg, bed, a["input.ismip6Runoff"], a["ismip6_shelf.1.ismip6_2dThermalForcing"])
        assert not np.array_equal(np.asarray(got), a["ismip6_shelf.1.faceMeltSpeed"])
        return
    run, change = {
        "leftover_kept": ("ismip6_shelf", {"config_distribute_unablatedVolumeDynCell": ".false."}),
        "arms_swapped": ("ismip6_no_shelf", {"config_basal_mass_bal_float": "'mismip'"}),
        "turned": ("ismip6_shelf", {}),
    }[defect]
    cfg, proc, state, dt = _process_inputs(leaves, a, run, **change)
    if change:
        assert cfg != _bank_config(leaves["runs"][run]["options"])
    else:
        seed = np.asarray(state.solver_seed[0])
        assert not np.array_equal(seed[:, 0, 0], seed[:, 0, 1])
        state = dataclasses.replace(state, solver_seed=(jnp.asarray(seed[:, :, ::-1]),))
    out = _step(cfg, proc, state, dt, jit=False)
    want = a[f"{run}.0.thickness"] - a[f"{run}.1.faceMeltingThickness"]
    assert not np.array_equal(np.asarray(out.H), want), defect


def test_the_face_melt_laws_gradients_match_central_differences() -> None:
    """The face-melt laws' gradients match central differences.

    d/d(runoff) and d/d(TF) of the speed, and d/d(tf_3d) and d/d(deltaT) of the seafloor forcing:
    AD against central FD (f64), away from the zero bases the guards select.
    """
    rng = np.random.default_rng(9)
    tf3, bed, delta_t = _tf_case(seed=6)
    runoff = jnp.asarray(rng.uniform(1e-5, 4e-4, bed.size))
    tf = jnp.asarray(rng.uniform(0.5, 4.0, bed.size))
    kw = dict(sea_level=0.0, coefficient=3.0e-4, alpha=0.39, intercept=0.15, beta=1.18, add_tf=0.0)
    w = jnp.asarray(rng.normal(size=bed.size))

    def speed(r: jax.Array, t: jax.Array) -> jax.Array:
        """The speed, weighted and summed.

        Args:
            r: The runoff.
            t: The seafloor thermal forcing.

        Returns:
            The weighted sum.
        """
        return jnp.sum(w * melt.ismip6_face_melt_speed(jnp.asarray(bed), r, t, **kw))

    def seafloor(a: jax.Array, d: jax.Array) -> jax.Array:
        """The seafloor forcing, weighted and summed.

        Args:
            a: The 3-D thermal forcing.
            d: The forcing's offset.

        Returns:
            The weighted sum.
        """
        return jnp.sum(w * melt.ismip6_tf_at_seafloor(a, jnp.asarray(_Z), jnp.asarray(bed), d))

    for f, x0 in ((speed, (runoff, tf)), (seafloor, (jnp.asarray(tf3), jnp.asarray(delta_t)))):
        grads = jax.grad(f, argnums=(0, 1))(*x0)
        for i in (0, 1):
            # a relative step: the powers' curvature grows as the base falls
            d = jnp.asarray(rng.normal(size=x0[i].shape)) * jnp.abs(x0[i])
            eps = 1e-6
            xp, xm = list(x0), list(x0)
            xp[i], xm[i] = x0[i] + eps * d, x0[i] - eps * d
            fd = (f(*xp) - f(*xm)) / (2 * eps)
            ad = jnp.sum(grads[i] * d)
            assert float(jnp.abs(ad)) > 0.0
            assert abs(float(fd - ad)) <= 1e-6 * abs(float(ad)), (f.__name__, i, fd, ad)


def _adjacency(g: dict) -> extent.MaskAdjacency:
    """The mask adjacency of a case's mesh.

    Args:
        g: The mesh's connectivity, as `test_front_ablation.case` gives it.

    Returns:
        The adjacency, with a missing neighbour as the cell count.
    """
    n = len(g["noc"])
    return extent.MaskAdjacency(
        n_cells=n,
        n_edges_on_cell=np.asarray(g["noc"], np.int64),
        cells_on_cell=np.where(g["coc"] < 0, n, g["coc"]).astype(np.int64),
        cells_on_vertex=np.zeros((0, 3), np.int64),
        cells_on_edge=np.where(g["coe"] < 0, n, g["coe"]).astype(np.int64),
    )


_BASE = (
    "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\nconfig_sea_level = 0.0\n"
    "config_dynamic_thickness = 10.0\nconfig_use_3d_thermal_forcing_for_face_melt = .true.\n"
    "config_distribute_unablatedVolumeDynCell = .true.\n"
)


def _ablation_case() -> tuple[
    np.ndarray, np.ndarray, np.random.Generator, Callable[[jax.Array, jax.Array], jax.Array], tuple
]:
    """The tangent row's case: the front ablation, weighted and summed, at a state with no switch.

    Returns:
        The thickness, the ablation velocity, the random generator the row draws on, the weighted
        ablation as a function of the thickness and the velocity, and the point.
    """
    g, h, bed, cm, em, u, v, av = case(speed=(1e-7, 1e-6))
    geom = front_geometry.front_geometry(
        g["noc"], g["eoc"], g["coc"], g["coe"], g["dc"], g["dv"], g["angle"], g["area"]
    )
    rng = np.random.default_rng(21)
    w = jnp.asarray(rng.normal(size=h.size))

    def f(hh: jax.Array, a: jax.Array) -> jax.Array:
        """The front ablation over a 30-day step, weighted and summed.

        Args:
            hh: The thickness.
            a: The ablation velocity.

        Returns:
            The weighted sum.
        """
        abl, _ = front.front_ablation(
            geom,
            hh,
            jnp.asarray(bed),
            jnp.asarray(cm),
            jnp.asarray(em),
            jnp.asarray(u),
            jnp.asarray(v),
            a,
            cast("jax.Array", 30.0 * 86400.0),
            sea_level=0.0,
            apply_to_grounded=True,
            apply_to_floating=False,
            apply_to_grounding_line=False,
            distribute_unablated=True,
        )
        return jnp.sum(w * abl)

    x0 = (jnp.asarray(h), jnp.asarray(av))
    return h, av, rng, f, x0


def test_the_front_ablations_tangent_matches_central_differences_and_reverse_mode_is_refused() -> (
    None
):
    """The front ablation's tangent matches central differences, and reverse mode is refused.

    The jvp along the ablation velocity and the thickness, against central FD (f64), at a state
    with no switch inside the step; reverse mode is JAX's refusal of the fixed-point loops.
    """
    h, av, rng, f, x0 = _ablation_case()
    for i, scale in ((1, float(np.max(av))), (0, 1.0)):
        d = jnp.asarray(rng.normal(size=h.size)) * jnp.where(x0[i] > 0, 1.0, 0.0)
        tangents = [jnp.zeros_like(x0[0]), jnp.zeros_like(x0[1])]
        tangents[i] = d
        _, ad = jax.jvp(f, x0, tuple(tangents))
        eps = 1e-6 * scale
        xp, xm = list(x0), list(x0)
        xp[i], xm[i] = x0[i] + eps * d, x0[i] - eps * d
        fd = (f(*xp) - f(*xm)) / (2 * eps)
        assert float(jnp.abs(ad)) > 0.0, i
        assert abs(float(fd - ad)) <= 1e-6 * abs(float(ad)), (i, float(fd), float(ad))
    with pytest.raises(ValueError, match="Reverse-mode differentiation does not work"):
        jax.grad(f, argnums=1)(*x0)


def test_the_face_melt_resolver_composes_what_the_namelist_names_and_refuses_by_name() -> None:
    """The face-melt resolver composes what the namelist names, and refuses by name.

    'none' composes nothing; 'uniform' and 'ismip6' on the 3-D forcing compose the process, each
    refused without the data it reads; the 2-D form composes nothing where the case supplies no
    2-D forcing (MALI's zero default: zero speed), and is refused where it does.
    """
    g, h, bed, *_ = case()
    adj = _adjacency(g)
    geom = front_geometry.front_geometry(
        g["noc"], g["eoc"], g["coc"], g["coe"], g["dc"], g["dv"], g["angle"], g["area"]
    )
    ocean = dict(tf_3d=np.zeros((2, h.size)), z_ocean=np.array([-10.0, -50.0]), delta_t=0.0 * h)

    def cfg(extra: str) -> "Config":
        """The configuration of the base namelist and ``extra``.

        Args:
            extra: The namelist's further lines.

        Returns:
            The configuration.
        """
        return config_from_namelist(_BASE + extra)

    def resolve(c: "Config", **kw: object) -> "Process | None":
        """The face-melt process a configuration composes on the case.

        Args:
            c: The configuration.
            **kw: The resolver's inputs that replace or join the case's.

        Returns:
            The process, or None where the namelist composes none.
        """
        base = dict(bed_topography=bed, mask_adjacency=adj, front_geometry=geom)
        return front.face_melt_process_from_config(c, **{**base, **kw})

    assert resolve(cfg("config_front_mass_bal_grounded = 'none'\n")) is None
    uni = cfg("config_front_mass_bal_grounded = 'uniform'\nconfig_uniform_face_melt_rate = 1.0\n")
    assert uni.front_mass_bal_grounded == "uniform" and uni.uniform_face_melt_rate == 1.0
    assert cast("Any", resolve(uni)).conservation_position == -1
    with pytest.raises(NotImplementedError, match="the front geometry"):
        resolve(uni, front_geometry=None)
    i3 = cfg("config_front_mass_bal_grounded = 'ismip6'\n")
    assert resolve(i3, bmb_data=ocean, runoff=lambda t: 0.0 * h) is not None
    with pytest.raises(NotImplementedError, match=r"the runoff \(ismip6Runoff\)"):
        resolve(i3, bmb_data=ocean)
    with pytest.raises(NotImplementedError, match="the ISMIP6 ocean data"):
        resolve(i3, runoff=lambda t: 0.0 * h)
    i2 = config_from_namelist(
        _BASE.replace(".true.\nconfig_distribute", ".false.\nconfig_distribute")
        + "config_front_mass_bal_grounded = 'ismip6'\n"
    )
    assert not i2.use_3d_thermal_forcing_for_face_melt
    assert resolve(i2) is None
    with pytest.raises(NotImplementedError, match="2-D thermal forcing"):
        resolve(i2, tf_2d=lambda t: 0.0 * h)
    # the strain-rate enhancement it feeds the calving is not built, and is refused
    with pytest.raises(NotImplementedError, match="outside the coverage contract"):
        cfg("config_apply_facemelt_strainrate_enhancement = .true.\n")
    assert math.isfinite(front.FACE_MELT_CFL_DT_DEFAULT_S)


def test_an_immutable_ismip6_gis_stream_lists_its_fields_from_MALIs_Registry(
    tmp_path: pathlib.Path,
) -> None:
    """An immutable ``ismip6-gis`` stream lists its fields from MALI's Registry.

    ``ismip6-gis`` is one of MALI's immutable streams: its fields are the Registry's
    (``Registry.xml:1172-1181``: ``ismip6Runoff``, ``ismip6_2dThermalForcing``), not the streams
    file's, so a case reading the 2-D forcing through it supplies the field, and the face melt's
    2-D form is refused rather than taken as MALI's zero default. Can fail: the stream read as
    listing nothing.

    Args:
        tmp_path: A directory for the case's streams file.
    """
    from jaxmali.core.streams import (
        REGISTRY_STREAM_FIELDS,
        forcing_stream_for,
        streams_from_template,
    )

    body = """<streams>
<immutable_stream name="input" type="input" filename_template="grid.nc"
    input_interval="initial_only"/>
<immutable_stream name="ismip6-gis" type="input" filename_template="gis.nc"
    reference_time="2000-07-01_00:00:00" input_interval="0001-00-00_00:00:00"/>
<stream name="ismip6_smb" type="input" filename_template="smb.nc" input_interval="initial_only">
    <var name="sfcMassBal"/>
</stream>
<stream name="ismip6_TF" type="input" filename_template="tf.nc" input_interval="initial_only">
    <var name="ismip6shelfMelt_3dThermalForcing"/>
</stream>
<stream name="ismip6_params" type="input" filename_template="par.nc" input_interval="initial_only">
    <var name="ismip6shelfMelt_basin"/>
</stream>
</streams>
"""
    (tmp_path / "streams.landice").write_text(body)
    streams = streams_from_template(str(tmp_path))["__forcing_streams__"]
    by = {s.name: s for s in streams}
    assert by["ismip6-gis"].variables == REGISTRY_STREAM_FIELDS["ismip6-gis"]
    assert by["input"].variables == () and by["ismip6_smb"].variables == ("sfcMassBal",)
    for var in ("ismip6Runoff", "ismip6_2dThermalForcing"):
        assert cast("InputStream", forcing_stream_for(tuple(streams), var)).name == "ismip6-gis"
    (tmp_path / "streams.landice").write_text(body.replace('name="ismip6-gis"', 'name="other"'))
    streams = streams_from_template(str(tmp_path))["__forcing_streams__"]
    assert {s.name: s for s in streams}["other"].variables == ()
