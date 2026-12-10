"""Front-maintenance providers (parameterizations/front.py), unit tier.

Semantics pinned against the source reading in the module docstring
(mpas_li_calving.F:li_restore_calving_front, advance-removal branch), plus the
two properties the forcing-class design promises: the amplitude is a smooth,
perturbable control (exact gradient), and the process composes into forward()
without editing the loop (the additivity gate).
"""

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from front_rigs import (
    MELT_DEFECTS,
    assert_the_shallow_and_linear_branches,
    check_flood_fill_fraction_closes_the_BMB_path_and_NOT_the_berg_path,
    check_islands_phase2_guard_reproduces_the_unguarded_loop_bitwise,
    check_islands_phase2_on_the_candidates_PATCH_is_the_whole_mesh_spelling_bit_for_bit,
    check_the_CALVING_MASK_is_READ_as_MALIs_integers_and_the_CONSTRUCTOR_passes_it,
    check_the_hop_bound_is_a_VALID_diameter_bound_and_is_tight,
    front_setup,
    front_state,
    ismip6_setup,
    melt_misses,
    melt_on_bank,
    removal_cfg,
)

from jaxmali.core.controls import Controls
from jaxmali.core.state import ModelState
from jaxmali.mesh.synthetic import synthetic_planar_mesh
from jaxmali.model import forward
from jaxmali.parameterizations import melt as melt_module
from jaxmali.parameterizations.front import restore_calving_front_process

if TYPE_CHECKING:
    from typing import TypedDict

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh

    _MismipBmbProviderOptions = TypedDict(
        "_MismipBmbProviderOptions", {"rho_ice": float, "rho_ocean": float, "sea_level": float}
    )


def test_restore_semantics_match_the_source_reading() -> None:
    """The restore removes marine advance past the initial front and leaves the rest untouched."""
    mesh, cfg, h_init, bed = front_setup()
    proc = restore_calving_front_process(h_init, bed)
    # advected state: ice grew everywhere, including past the front and onto land
    h = jnp.asarray(h_init) + 5.0
    out = proc(
        mesh,
        cfg,
        ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges)),
        Controls(),
        1.0,
        cast("jax.Array", 0.0),
    )
    h_new = np.asarray(out.H)
    # initial-ice cells untouched (retreat/advance of covered cells is not this branch)
    np.testing.assert_array_equal(h_new[:6], np.asarray(h)[:6])
    # marine cells beyond the initial front: removed entirely
    np.testing.assert_array_equal(h_new[6:9], 0.0)
    # bare land advance untouched (bed >= sea level is outside the branch)
    np.testing.assert_array_equal(h_new[9:], np.asarray(h)[9:])


def test_restore_amplitude_is_a_smooth_control() -> None:
    """The forcing-class payoff: dJ/d(amplitude) exact, removal linear in it."""
    mesh, cfg, h_init, bed = front_setup()
    h = jnp.asarray(h_init) + 5.0
    state = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges))

    def removed_volume(amplitude: float) -> jax.Array:
        proc = restore_calving_front_process(h_init, bed, amplitude=amplitude)
        out = proc(mesh, cfg, state, Controls(), 1.0, cast("jax.Array", 0.0))
        return jnp.sum((state.H - out.H) * mesh.area_cell)

    # amplitude 0.5 removes exactly half of what amplitude 1 removes
    np.testing.assert_allclose(
        float(removed_volume(0.5)), 0.5 * float(removed_volume(1.0)), rtol=1e-14
    )
    # exact gradient: removed volume is linear in amplitude with slope = full removal
    g = float(jax.grad(removed_volume)(0.3))
    np.testing.assert_allclose(g, float(removed_volume(1.0)), rtol=1e-12)


def test_restore_composes_without_editing_forward() -> None:
    """Additivity: the process joins the tuple; forward() is untouched."""
    mesh, cfg, h_init, bed = front_setup()
    proc = restore_calving_front_process(h_init, bed)

    def icing_everywhere(
        _m: "Mesh", _c: "Config", s: ModelState, _ctrl: Controls, _dt: float, _t: jax.Array
    ) -> ModelState:  # stand-in for advection's eps-icing
        return s.with_(H=s.H + 1.0)

    traj = forward(
        mesh,
        cfg,
        ModelState(H=jnp.asarray(h_init), u_edge=jnp.zeros(mesh.n_edges)),
        Controls(),
        (icing_everywhere, proc),
        dt=1.0,
        n_steps=3,
        observe=lambda m, s: s.H,
    )
    h_final = np.asarray(traj.state.H)
    np.testing.assert_array_equal(h_final[6:9], 0.0)  # front held all 3 steps
    np.testing.assert_array_equal(h_final[:6], np.asarray(h_init)[:6] + 3.0)


def test_smb_application_mask_semantics() -> None:
    """MALI's positive-SMB application mask (mpas_li_advection.F:969-981), zero/non-zero pattern.

    Zeroed over ice-free ocean unconditionally; over bare land only under
    config.zero_smb_over_bare_land; applied on iced cells. Ablation on a bare cell applies exactly
    nothing (capping).
    """
    from dataclasses import replace

    from jaxmali.conservation.mass import continuity_process

    mesh, cfg, h_init, bed = front_setup()  # cells 0..5 iced; 6..8 bare ocean; 9..11 bare land
    smb = jnp.asarray([1.0] * 9 + [1.0, -1.0, 1.0])  # positive except cell 10 ablating
    state = ModelState(H=jnp.asarray(h_init), u_edge=jnp.zeros(mesh.n_edges))

    def step(config: "Config") -> np.ndarray:
        proc = continuity_process(bed_topography=bed)
        return np.asarray(
            proc(mesh, config, state, Controls(smb=smb), 1.0, cast("jax.Array", 0.0)).H
        ) - np.asarray(h_init)

    dh = step(cfg)
    np.testing.assert_array_equal(dh[:6], 1.0)  # iced: applied
    np.testing.assert_array_equal(dh[6:9], 0.0)  # bare ocean: zeroed, always
    np.testing.assert_array_equal(dh[9], 1.0)  # bare land, flag off: applied
    np.testing.assert_array_equal(dh[10], 0.0)  # ablation on a bare cell: capped to 0
    dh_flag = step(replace(cfg, zero_smb_over_bare_land=True))
    np.testing.assert_array_equal(dh_flag[9], 0.0)  # bare land, flag on: zeroed
    np.testing.assert_array_equal(dh_flag[10], 0.0)


def test_mismip_bmb_law_and_applicability() -> None:
    """The 'mismip' melt's zero/non-zero pattern (its values are held to MALI's in the next row).

    Melt fires on floating cells with deep drafts, is zero on grounded cells (grounded basal melt is
    a separate term), vanishes on truly bare ocean (cavity 0), and dBMB/dH is non-zero on floating
    cells and zero on grounded ones.
    """
    from jaxmali.parameterizations.melt import mismip_basal_melt

    rho = dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)
    # cells: deep-draft floating / grounded / bare ocean / shallow-draft floating
    h = jnp.asarray([300.0, 300.0, 0.0, 50.0])
    bed = jnp.asarray([-800.0, -200.0, -800.0, -800.0])

    melt = np.asarray(mismip_basal_melt(h, bed, **rho))
    assert melt[0] < -20.0  # deep draft melts hard
    assert melt[1] == 0.0  # grounded: this law contributes nothing
    assert melt[2] == 0.0  # bare ocean: cavity 0 -> tanh(0) -> 0
    # shallow draft (-44 m > z0=-100): max() clamps to zero melt
    assert melt[3] == 0.0

    g = np.asarray(jax.jacfwd(lambda hh: mismip_basal_melt(hh, bed, **rho))(h)).diagonal()
    assert g[0] != 0.0  # dBMB/dH non-zero where melt fires
    assert g[1] == 0.0  # zero on grounded


#: The melt row's negative controls: each changes one line of the melt module.


@pytest.fixture(scope="module")
def melt_bank(
    mali_bank: Callable[..., tuple[dict, dict]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict, dict, str]:
    """The 'mismip' melt's bank: its leaves, its arrays, and its patch's grid file.

    Args:
        mali_bank: The reader of MALI's banks.
        tmp_path_factory: Where the grid file is written.

    Returns:
        The leaves, the arrays and the grid file.
    """
    from test_fct import bank_grid

    leaves, a = mali_bank("mali_mismip_melt")
    path = pathlib.Path(tmp_path_factory.mktemp("mismip_melt")) / "landice_grid.nc"
    return leaves, a, bank_grid(a, path)


def test_the_mismip_melt_is_MALIs_on_its_bank(melt_bank: tuple[dict, dict, str]) -> None:
    """The model's 'mismip' melt is MALI's, on MALI's two one-year steps of the 2 km MISMIP+ case.

    The bank is two strips along the domain, each reaching the open ocean at its end, so the
    connected-ocean fill on the patch is MALI's on every core cell. The fixture exercises the law:
    every class of the bank acts in MALI's output, the melting floating cells with nonzero melt and
    the shallow drafts, grounded cells and open ocean with none.

    Args:
        melt_bank: The leaves, the arrays and the grid file.
    """
    leaves, a, _ = melt_bank
    pairs = melt_on_bank(melt_bank)
    assert leaves["provenance"]["mpas_li_git_commit"].startswith("fab1754df3")
    assert leaves["run"]["options"]["config_basal_mass_bal_float"] == "'mismip'"
    core = list(a["core"])
    for k in (1, 2):
        mali = a[f"r{k}.floatingBasalMassBal"]
        assert (mali[a["class.floating_melting"]] < 0.0).all(), f"step {k}: a melting cell is not"
        for name in ("floating_shallow_draft", "grounded", "ice_free_ocean"):
            cells = a[f"class.{name}"]
            assert cells.size and (mali[cells] == 0.0).all(), f"step {k}: {name}"
            assert set(cells) <= set(core), name
    misses = melt_misses(pairs)
    print(f"\nmismip melt: {sum(p[1].size for p in pairs)} cell-steps, {misses} beyond the band")
    assert misses == 0


@pytest.mark.parametrize("defect", sorted(MELT_DEFECTS))
def test_the_mismip_melt_row_is_red_on_a_defect(
    melt_bank: tuple[dict, dict, str], defect: str
) -> None:
    """Each defect, injected into the melt module, is red on the bank.

    Args:
        melt_bank: The leaves, the arrays and the grid file.
        defect: The defect.
    """
    from test_fct import module_with

    changed = module_with(melt_module, *MELT_DEFECTS[defect])
    misses = melt_misses(melt_on_bank(melt_bank, changed))
    print(f"\n{defect}: {misses} cell-steps beyond the band")
    assert misses > 0


def test_ablation_capping_semantics() -> None:
    """MALI's ablation capping (mpas_li_advection.F:1001-1074), zero/non-zero pattern.

    Ablation is capped at the available post-transport column (SMB first, then BMB on the
    remainder, MALI's order); a sentinel-scale ablation on a bare cell applies exactly nothing;
    accumulation is untouched; thickness can never go negative through the source path.
    """
    from jaxmali.conservation.mass import continuity_process

    mesh, cfg, h_init, bed = front_setup()  # 0..5 iced(100m); 6..8 bare ocean; 9..11 bare land
    # cell 0: mild ablation (applies fully); cell 1: ablation 2x the column
    # (capped at -H/dt); cell 6: sentinel ablation on bare ocean (applies 0);
    # cell 2: accumulation (untouched).
    smb = jnp.asarray([-5.0, -200.0, 3.0, 0.0, 0.0, 0.0, -3.4e6, 0.0, 0.0, 0.0, 0.0, 0.0])
    state = ModelState(H=jnp.asarray(h_init), u_edge=jnp.zeros(mesh.n_edges))
    proc = continuity_process(bed_topography=bed)
    h_new = np.asarray(proc(mesh, cfg, state, Controls(smb=smb), 1.0, cast("jax.Array", 0.0)).H)
    assert h_new[0] == 95.0  # mild ablation applied in full
    assert h_new[1] == 0.0  # 2x-column ablation capped: zeroed, not negative
    assert h_new[6] == 0.0  # sentinel on bare ocean: nothing to melt, applied 0
    assert h_new[2] == 103.0  # accumulation untouched
    assert (h_new >= 0.0).all()  # the source path can never produce negatives

    # Order: SMB consumes the column, BMB melts the remainder — capped at it.
    from jaxmali.conservation.mass import continuity_process as cp

    def bmb_fn(t: float, s: ModelState) -> jax.Array:
        return jnp.full(mesh.n_cells, -60.0)  # would exceed the post-SMB remainder

    proc2 = cp(bed_topography=bed, bmb_fn=bmb_fn)
    h2 = np.asarray(proc2(mesh, cfg, state, Controls(smb=smb), 1.0, cast("jax.Array", 0.0)).H)
    assert h2[0] == 35.0  # 100 - 5 (smb) - 60 (bmb, fits in remainder)
    assert h2[1] == 0.0  # smb took the column; bmb capped at zero remainder
    assert (h2 >= 0.0).all()


# ---- iceberg / small-island removal (mpas_li_calving.F) ----------------------------


def test_icebergs_semantics_chain() -> None:
    """Iceberg removal on a 7-cell chain.

    Seeds {0,1} grounded dynamic; 2 = non-dynamic floating collar (kept by the fringe fill); 3 =
    dynamic floating isolated behind the collar (removed, the source's deliberate solver-stability
    rule); 4 = gap; 5,6 = detached dynamic floating (removed).
    """
    from jaxmali.parameterizations.front import remove_icebergs_process

    mesh = synthetic_planar_mesh(7, 1)
    cfg = removal_cfg()
    bed = np.array([-50.0, -50.0, -500.0, -500.0, -500.0, -500.0, -500.0])
    h = np.array([100.0, 100.0, 5.0, 100.0, 0.0, 100.0, 100.0])
    out = remove_icebergs_process(bed)(
        mesh, cfg, front_state(mesh, h), Controls(), 1.0, cast("jax.Array", 0.0)
    )
    h_new = np.asarray(out.H)
    np.testing.assert_array_equal(h_new[[0, 1, 2]], h[[0, 1, 2]])  # grounded + collar kept
    np.testing.assert_array_equal(h_new[[3, 5, 6]], 0.0)  # isolated + detached removed
    assert h_new[4] == 0.0  # gap unchanged


def test_icebergs_attached_dynamic_shelf_kept() -> None:
    """A dynamic shelf attached to the grounded seeds is kept; the detached berg is removed."""
    from jaxmali.parameterizations.front import remove_icebergs_process

    mesh = synthetic_planar_mesh(7, 1)
    cfg = removal_cfg()
    bed = np.array([-50.0, -50.0, -500.0, -500.0, -500.0, -500.0, -500.0])
    h = np.array([100.0, 100.0, 100.0, 100.0, 0.0, 100.0, 100.0])  # 2,3 dynamic shelf
    out = remove_icebergs_process(bed)(
        mesh, cfg, front_state(mesh, h), Controls(), 1.0, cast("jax.Array", 0.0)
    )
    h_new = np.asarray(out.H)
    np.testing.assert_array_equal(h_new[:4], h[:4])  # attached shelf kept
    np.testing.assert_array_equal(h_new[5:], 0.0)  # detached berg removed


def test_islands_isolated_singleton_and_pair_removed() -> None:
    """A grounded singleton islet and an adjacent grounded pair are removed as small islands."""
    from jaxmali.parameterizations.front import remove_small_islands_process

    mesh = synthetic_planar_mesh(5, 3)
    cfg = removal_cfg()
    bed = np.full(15, -500.0)
    # singleton islet at cell 7 (grounded: bed just below sea level)
    bed[7] = -2.0
    h = np.zeros(15)
    h[7] = 5.0
    out = remove_small_islands_process(bed)(
        mesh, cfg, front_state(mesh, h), Controls(), 1.0, cast("jax.Array", 0.0)
    )
    assert float(out.H[7]) == 0.0
    # adjacent pair 7,8: each has exactly one grounded neighbor
    bed = np.full(15, -500.0)
    bed[7] = bed[8] = -2.0
    h = np.zeros(15)
    h[7] = h[8] = 5.0
    out = remove_small_islands_process(bed)(
        mesh, cfg, front_state(mesh, h), Controls(), 1.0, cast("jax.Array", 0.0)
    )
    np.testing.assert_array_equal(np.asarray(out.H)[[7, 8]], 0.0)


def test_islands_pinning_point_kept() -> None:
    """Islet dynamically connected to an extensive shelf survives phase 2.

    Its dynamic neighbors have dynamic neighbors outside the island's list.
    """
    from jaxmali.parameterizations.front import remove_small_islands_process

    mesh = synthetic_planar_mesh(5, 3)
    cfg = removal_cfg()
    bed = np.full(15, -500.0)
    bed[7] = -2.0
    h = np.zeros(15)
    h[7] = 5.0  # grounded islet
    for c in (1, 2, 3, 11, 12, 13):  # dynamic floating shelf above and below
        h[c] = 100.0
    out = remove_small_islands_process(bed)(
        mesh, cfg, front_state(mesh, h), Controls(), 1.0, cast("jax.Array", 0.0)
    )
    h_new = np.asarray(out.H)
    assert h_new[7] == 5.0  # pinning point kept
    np.testing.assert_array_equal(h_new[[1, 2, 3, 11, 12, 13]], 100.0)


def test_islands_removal_takes_listed_dynamic_neighbors() -> None:
    """The intricate branch: removal takes the island's listed dynamic neighbors.

    Removal zeroes the island and its listed dynamic neighbors when the whole list is dynamically
    closed.
    """
    from jaxmali.parameterizations.front import remove_small_islands_process

    mesh = synthetic_planar_mesh(5, 3)
    cfg = removal_cfg()
    bed = np.full(15, -500.0)
    bed[7] = -2.0
    h = np.zeros(15)
    h[7] = 5.0  # grounded islet
    h[2] = 100.0  # its single dynamic floating neighbor, itself isolated
    out = remove_small_islands_process(bed)(
        mesh, cfg, front_state(mesh, h), Controls(), 1.0, cast("jax.Array", 0.0)
    )
    h_new = np.asarray(out.H)
    assert h_new[7] == 0.0 and h_new[2] == 0.0


def test_islands_phase2_guard_reproduces_the_unguarded_loop_bitwise() -> None:
    """MALI's ``islandMask`` guard (``mpas_li_calving.F:1172``) as a ``lax.cond`` is code motion.

    MALI's own ``if (islandMask(iCell) == 1)`` is a ``lax.cond`` in phase 2, gated as code motion:
    identical output to the unguarded loop, not a tolerance.

    Why it matters rather than being tidy: without the guard, phase 2 runs three whole-mesh
    ``neighbor_any`` calls for every cell instead of for every island candidate, which at
    continental scale is nearly the whole model step outside the velocity solve.

    Coverage is asserted, not reported, and in both directions (an equivalence row on fixtures where
    nothing fires is vacuous):
    * the true arm must fire (cells actually removed) on >= 3 fixtures;
    * the false arm must be taken (candidates < cells) on every fixture;
    * and at least one fixture must have a candidate that does not fire, which is the only case
      where the guard's predicate and the body's ``fire`` could disagree.
    """
    check_islands_phase2_guard_reproduces_the_unguarded_loop_bitwise()


def test_islands_phase2_on_the_candidates_PATCH_is_the_whole_mesh_spelling_bit_for_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 2 on each candidate's three-hop patch is the whole-mesh spelling, bit for bit.

    On a concrete mesh phase 2 evaluates MALI's closure test on each candidate's three-hop patch
    (`operators.neighbor_rows`); with the mesh traced it runs the whole-mesh `neighbor_any`
    spelling, which is the oracle here. Random grounded islets on a 9 x 7 mesh; the outputs must be
    the same bits.

    Coverage, asserted: cells are removed, some candidate declines to fire, and the patch spelling
    ran (`neighbor_rows` was called with a table). The negative control drops the first column of
    every patch row (the injection asserted to have landed) and must change an output.

    Args:
        monkeypatch: Installs the counting, then the narrowed, `operators.neighbor_rows`.
    """
    check_islands_phase2_on_the_candidates_PATCH_is_the_whole_mesh_spelling_bit_for_bit(monkeypatch)


def test_islands_cleanup_removes_stranded_fringe_only_after_a_removal() -> None:
    """The phase-3 cleanup removes a stranded non-dynamic fringe only after an island removal."""
    from jaxmali.parameterizations.front import remove_small_islands_process

    mesh = synthetic_planar_mesh(5, 3)
    cfg = removal_cfg()
    # (a) islet + non-dynamic floating neighbor: islet removed in phase 2,
    # the now-stranded fringe removed by the phase-3 cleanup.
    bed = np.full(15, -500.0)
    bed[7] = -2.0
    h = np.zeros(15)
    h[7] = 5.0
    h[2] = 5.0  # non-dynamic floating, attached only to the islet
    out = remove_small_islands_process(bed)(
        mesh, cfg, front_state(mesh, h), Controls(), 1.0, cast("jax.Array", 0.0)
    )
    np.testing.assert_array_equal(np.asarray(out.H)[[2, 7]], 0.0)
    # (b) the guard: with no island removed, a detached non-dynamic floating
    # blob survives this process (it is the icebergs op's job, not cleanup's).
    bed = np.full(15, -500.0)
    bed[[5, 6, 7]] = -2.0
    h = np.zeros(15)
    h[[5, 6, 7]] = 100.0  # grounded dynamic 3-cluster: middle has 2 grounded nbrs
    h[14] = 5.0  # detached non-dynamic floating blob
    out = remove_small_islands_process(bed)(
        mesh, cfg, front_state(mesh, h), Controls(), 1.0, cast("jax.Array", 0.0)
    )
    h_new = np.asarray(out.H)
    np.testing.assert_array_equal(h_new[[5, 6, 7]], 100.0)  # cluster kept
    assert h_new[14] == 5.0  # guard held


def test_removal_amplitude_gradients_and_retained_cell_passthrough() -> None:
    """Iceberg removal keeps the forcing-class promises in its amplitude.

    Removed volume linear in amplitude (exact gradient); dH/dH = 1 on retained cells and
    (1-amplitude) on removed.
    """
    from jaxmali.parameterizations.front import remove_icebergs_process

    mesh = synthetic_planar_mesh(7, 1)
    cfg = removal_cfg()
    bed = np.array([-50.0, -50.0, -500.0, -500.0, -500.0, -500.0, -500.0])
    h = jnp.asarray([100.0, 100.0, 100.0, 100.0, 0.0, 100.0, 100.0])
    state = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges))

    def removed_volume(amplitude: float) -> jax.Array:
        out = remove_icebergs_process(bed, amplitude=amplitude)(
            mesh, cfg, state, Controls(), 1.0, cast("jax.Array", 0.0)
        )
        return jnp.sum((state.H - out.H) * mesh.area_cell)

    g = float(jax.grad(removed_volume)(0.3))
    np.testing.assert_allclose(g, float(removed_volume(1.0)), rtol=1e-12)

    def out_h(hh: jax.Array) -> jax.Array:
        st = ModelState(H=hh, u_edge=jnp.zeros(mesh.n_edges))
        return remove_icebergs_process(bed)(
            mesh, cfg, st, Controls(), 1.0, cast("jax.Array", 0.0)
        ).H

    j = jax.jacrev(out_h)(h)
    assert float(j[0, 0]) == 1.0  # retained grounded cell passes dH through
    assert float(j[5, 5]) == 0.0  # removed berg: one-sided zero at amplitude 1


def test_forward_applies_init_front_maintenance_cold_start_only() -> None:
    """MALI runs li_calve_ice at init with dt=0, on a cold start only.

    MALI's guard is mpas_li_core.F:820-843's `.not. config_do_restart`: forward() applies flagged
    processes to state0 at t0 == 0 and skips them on a resumed segment (t0 > 0).
    """
    from jaxmali.model import forward
    from jaxmali.parameterizations.front import remove_icebergs_process

    mesh = synthetic_planar_mesh(7, 1)
    cfg = removal_cfg()
    bed = np.array([-50.0, -50.0, -500.0, -500.0, -500.0, -500.0, -500.0])
    h = np.array([100.0, 100.0, 100.0, 100.0, 0.0, 100.0, 100.0])  # detached berg at 5,6
    state0 = front_state(mesh, h)
    proc = remove_icebergs_process(bed)
    assert getattr(proc, "applies_at_init", False)

    # Cold start, zero steps: the returned state is state0 after init
    # maintenance — the berg is already gone before any step runs.
    traj = forward(mesh, cfg, state0, Controls(), (proc,), dt=1.0, n_steps=0)
    np.testing.assert_array_equal(np.asarray(traj.state.H)[[5, 6]], 0.0)
    # Resumed segment (t0 > 0): no init application.
    traj = forward(mesh, cfg, state0, Controls(), (proc,), dt=1.0, n_steps=0, t0=3.0)
    np.testing.assert_array_equal(np.asarray(traj.state.H)[[5, 6]], 100.0)


# ---- ismip6 quadratic-TF melt (mpas_li_iceshelf_melt.F) ----------------------------


def test_ismip6_tf_interpolation_branches() -> None:
    """The three source branches of the ISMIP6 melt's TF interpolation.

    Above the shallowest layer center, linear between centers, and below the deepest center
    (freezing-point corrected).
    """
    from jaxmali.parameterizations.melt import DTFREEZE_DZ, ismip6_basal_melt

    mesh, bed, h = ismip6_setup()
    rho = dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)
    z = np.array([-50.0, -150.0])
    ratio = rho["rho_ice"] / rho["rho_ocean"]

    def melt_for(h_shelf: float, tf_vals: list) -> np.ndarray:
        hh = h.copy()
        hh[2] = hh[3] = h_shelf
        tf = np.tile(np.asarray(tf_vals)[:, None], (1, mesh.n_cells))
        return np.asarray(
            ismip6_basal_melt(
                jnp.asarray(hh),
                bed,
                mesh=mesh,
                tf_3d=tf,
                z_ocean=z,
                basin=np.zeros(mesh.n_cells, dtype=np.int32),
                delta_t=0.0,
                gamma0=1.0e4,
                offset=np.zeros(mesh.n_cells),
                n_basins=1,
                **rho,
            )
        )

    # draft = -ratio*H. Shallow branch: H=30 -> draft -26.6 above z[0]=-50:
    # TF = layer-1 value only; two TF profiles differing only in layer 2 agree.
    assert_the_shallow_and_linear_branches(melt_for, ratio)
    # Deep branch: H=200 -> draft -177 below z[1]=-150: deepest layer with
    # the freezing-point correction relative to the constant profile.
    m_deep = melt_for(200.0, [3.0, 3.0])
    draft = -ratio * 200.0
    tf_expect = 3.0 - (z[1] - draft) * DTFREEZE_DZ
    cste = (rho["rho_ocean"] * 3.974e3 / (rho["rho_ice"] * 335.0e3)) ** 2
    # basin mean over cells 2,3 (equal areas, equal TF): |mean| = tf_expect
    np.testing.assert_allclose(m_deep[2], -1.0e4 * cste * tf_expect * abs(tf_expect), rtol=1e-10)


def test_ismip6_basin_mean_is_nonlocal_and_gated() -> None:
    """Two basins: the ISMIP6 basin mean is nonlocal, and gated by the ocean connection.

    Perturbing one basin's TF moves melt only there; grounded and open-ocean cells always zero; an
    isolated shelf (no ocean connection) gets zero melt though floating.
    """
    from jaxmali.parameterizations.melt import ismip6_basal_melt

    mesh = synthetic_planar_mesh(7, 1)
    bed = np.array([-50.0, -500.0, -500.0, -500.0, -500.0, -50.0, -500.0])
    #      grounded  shelf   shelf   ocean   shelf  grounded  enclosed shelf
    h = np.array([100.0, 100.0, 100.0, 0.0, 100.0, 100.0, 100.0])
    # cell 6 floats over deep bed but is fenced off by grounded cell 5 from
    # the open ocean at 3: 6 is adjacent only to 5 (chain end), so its
    # connection is blocked by grounded 5.
    basin = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int32)
    z = np.array([-50.0, -150.0])
    rho = dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)

    def melt(tf1_basin1: float) -> np.ndarray:
        tf = np.full((2, 7), 2.0)
        tf[:, basin == 1] = tf1_basin1
        return np.asarray(
            ismip6_basal_melt(
                jnp.asarray(h),
                bed,
                mesh=mesh,
                tf_3d=tf,
                z_ocean=z,
                basin=basin,
                delta_t=0.0,
                gamma0=1.0e4,
                offset=np.zeros(7),
                n_basins=2,
                **rho,
            )
        )

    m1, m2 = melt(2.0), melt(4.0)
    assert m1[1] == m2[1] and m1[2] == m2[2]  # basin-0 shelf unmoved
    assert m1[0] == 0.0 and m1[3] == 0.0 and m1[5] == 0.0  # grounded/ocean zero
    assert m1[6] == 0.0 and m2[6] == 0.0  # isolated shelf: no ocean connection
    assert m1[4] != m2[4]  # basin-1 connected shelf responds


def test_mismip_provider_gated_by_ocean_connection() -> None:
    """MALI's connected-ocean gate (``mpas_li_iceshelf_melt.F:544``) holds for 'mismip' too.

    An isolated floating blob gets zero melt from the provider while the raw law would melt it.
    """
    from jaxmali.core.state import ModelState
    from jaxmali.parameterizations.melt import mismip_basal_melt, mismip_bmb_provider

    mesh = synthetic_planar_mesh(5, 1)
    bed = np.array([-50.0, -500.0, -50.0, -500.0, -500.0])
    # floating cells need draft below the law's z0 = -100 m: H=150 -> -132.8
    # (H=100 -> -88.5 melts nothing).
    h = np.array([100.0, 150.0, 100.0, 150.0, 0.0])
    # cell 1 floats but is fenced by grounded 0 and 2; cells 3 floats,
    # connected to open ocean at 4.
    rho: _MismipBmbProviderOptions = dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)
    raw = np.asarray(mismip_basal_melt(jnp.asarray(h), cast("jax.Array", bed), **rho))
    assert raw[1] < 0.0 and raw[3] < 0.0  # the raw law melts both
    st = ModelState(H=jnp.asarray(h), u_edge=jnp.zeros(mesh.n_edges))
    gated = np.asarray(mismip_bmb_provider(mesh, bed, **rho)(0.0, st))
    assert gated[1] == 0.0  # isolated: connected-ocean mask zeroes it
    assert gated[3] == raw[3]  # connected: unchanged


def test_ismip6_gradient_flows_through_draft_and_basin_mean() -> None:
    """dBMB/dH through the ISMIP6 draft and basin mean.

    Local through the draft, nonlocal through the basin mean, both nonzero, checked against central
    differences.
    """
    from jaxmali.parameterizations.melt import ismip6_basal_melt

    mesh, bed, h = ismip6_setup()
    rho = dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)
    z = np.array([-50.0, -150.0])
    tf = np.tile(np.array([[2.0], [4.0]]), (1, mesh.n_cells))
    basin = np.zeros(mesh.n_cells, dtype=np.int32)
    h0 = jnp.asarray(h) + jnp.asarray([0.0, 0.0, 13.0, 5.0, 0.0, 0.0])  # drafts in linear branch

    def melt_at(hh: jax.Array, cell: int) -> jax.Array:
        return ismip6_basal_melt(
            hh,
            bed,
            mesh=mesh,
            tf_3d=tf,
            z_ocean=z,
            basin=basin,
            delta_t=0.0,
            gamma0=1.0e4,
            offset=np.zeros(mesh.n_cells),
            n_basins=1,
            **rho,
        )[cell]

    # d(melt at cell 3)/d(H at cell 2): purely the basin-mean path.
    g = jax.grad(lambda hh: melt_at(hh, 3))(h0)
    assert float(g[2]) != 0.0  # nonlocal term present
    eps = 1e-3
    hp = h0.at[2].add(eps)
    hm = h0.at[2].add(-eps)
    fd = (float(melt_at(hp, 3)) - float(melt_at(hm, 3))) / (2 * eps)
    np.testing.assert_allclose(float(g[2]), fd, rtol=1e-6)
    # d(melt at cell 2)/d(H at cell 2): draft + mean paths together.
    g2 = jax.grad(lambda hh: melt_at(hh, 2))(h0)
    fd2 = (float(melt_at(h0.at[2].add(eps), 2)) - float(melt_at(h0.at[2].add(-eps), 2))) / (2 * eps)
    np.testing.assert_allclose(float(g2[2]), fd2, rtol=1e-6)


def test_li_calve_ice_sequence_orders_and_refuses() -> None:
    """The sequence helper returns MALI's order regardless of input order.

    It refuses a process outside the family (restore declares position None).
    """
    from jaxmali.parameterizations.front import (
        calving_mask_process,
        li_calve_ice_sequence,
        remove_icebergs_process,
        remove_small_islands_process,
        restore_calving_front_process,
    )

    bed = np.array([-100.0, -100.0])
    mask = calving_mask_process(np.array([1, 0]), bed)
    islands = remove_small_islands_process(bed)
    bergs = remove_icebergs_process(bed)
    assert li_calve_ice_sequence(bergs, mask, islands) == (mask, islands, bergs)
    with pytest.raises(ValueError, match="no li_calve_ice position"):
        li_calve_ice_sequence(mask, restore_calving_front_process(np.array([1.0, 0.0]), bed))


def test_li_calve_ice_order_is_load_bearing() -> None:
    """Why the sequence contract exists: the li_calve_ice order changes the thickness.

    On a chain where the calving mask removes the connector cell, mask-first isolates the downstream
    dynamic ice into an iceberg the removal op then deletes; icebergs-first sees it still connected
    and keeps it: different H. The docstring's order is enforced by a test.
    """
    from jaxmali.parameterizations.front import (
        calving_mask_process,
        li_calve_ice_sequence,
        remove_icebergs_process,
    )

    mesh = synthetic_planar_mesh(5, 1)
    cfg = removal_cfg()
    # 0,1 grounded dynamic seeds; 2 floating connector (masked out);
    # 3,4 dynamic floating, connected only through 2.
    bed = np.array([-50.0, -50.0, -500.0, -500.0, -500.0])
    h = np.array([100.0, 100.0, 100.0, 100.0, 100.0])
    calving_mask = np.array([0, 0, 1, 0, 0])
    mask = calving_mask_process(calving_mask, bed)
    bergs = remove_icebergs_process(bed)

    def run(procs: tuple) -> np.ndarray:
        s = front_state(mesh, h)
        for p in procs:
            s = p(mesh, cfg, s, Controls(), 1.0, 0.0)
        return np.asarray(s.H)

    h_correct = run(li_calve_ice_sequence(bergs, mask))  # helper -> mask first
    h_wrong = run((bergs, mask))
    np.testing.assert_array_equal(h_correct, [100.0, 100.0, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(h_wrong, [100.0, 100.0, 0.0, 100.0, 100.0])


def test_flood_fill_fraction_closes_the_BMB_path_and_NOT_the_berg_path() -> None:
    """What `flood_fill_fraction` makes live, and what it does not.

    Flood-fill topology (connected-ocean gating; berg/island removal) has a zero gradient path.
    ``operators.flood_fill_fraction`` (or -> max, and -> multiply, bitwise the boolean fill at
    boolean input) is a remedy for part of it, and this row states which part as an assertion rather
    than as prose.

    The answer is: **the BMB consumer only.** The fraction supplies the recursion in differentiable
    form; it does not supply the inputs, and the berg fill's inputs are a different threshold
    entirely:

        BMB   (`melt.py`)         seed = ice-free marine (h <= 0, bed < sl)
                                         (a domain boundary, not a crossing, which
                                          is why its docstring keeps it boolean)
                                  grow = `floating_fraction`  <- smooth
        berg  (`front.py`)        seed = grounded & dynamic
                                  grow = floating & dynamic, then floating & ~dynamic

    ``dynamic = h > config_dynamic_thickness`` is the cell-mask staircase, so the berg fill's
    topology derivative is exactly zero however smooth the fill itself is. **The threshold blocking
    the berg half is the dynamic bit, and closing it is the cell-mask variant's deliverable, not
    flood fill's.**

    The fixture, physically: the 7-cell chain of ``test_icebergs_semantics_chain``, whose cell 2 is
    a 5 m non-dynamic collar under a 10 m ``config_dynamic_thickness``. Raising it past 10 m makes
    the collar dynamic, so fill 1 grows through it and cell 3 (dynamic floating ice isolated behind
    the collar) stops being an iceberg. One cell of thickness moves a whole column of removal, which
    is what "coherent" means for this threshold. Cell 2 sits at bed = -500 m, so its flotation
    fraction is saturated at 1 across the whole sweep: the only live threshold in the window is the
    dynamic one.

    The positive control is the point: arm 3 runs the same ``flood_fill_fraction`` on a flotation
    crossing and reads a smooth nonzero derivative. Without it, arm 2's zero would be
    indistinguishable from a broken probe, and this row's whole claim is that the machinery works
    and the input does not.
    """
    check_flood_fill_fraction_closes_the_BMB_path_and_NOT_the_berg_path()


def test_the_hop_bound_is_a_VALID_diameter_bound_and_is_tight() -> None:
    """``flood_fill_hop_bound`` is a valid diameter bound for the differentiable fill, and tight.

    The bound is a static trip count for the differentiable fill, so it is both a correctness
    precondition (undershooting truncates connectivity silently) and a reverse-mode tape length
    (overshooting costs memory and time per gradient, inside the prognostic scan). Both directions
    are asserted here against the mesh's true diameter, computed by brute force: an external oracle
    the bound's own two-bfs heuristic does not consult.

    The overshoot's cost is roughly linear in the trip count (`operators.flood_fill_hop_bound`'s
    docstring carries the table), which is why tightness is asserted and not merely hoped for.

    The bound's theorem is ``diam <= 2*ecc(c)`` for any c, so every choice of c is valid and only
    tightness distinguishes them. Choosing c = a double-sweep endpoint gives ~2x the diameter,
    because a longest path's endpoint has eccentricity ~= the diameter. The path centre gives ~=
    diam/2. The tightness assert below holds the centre choice against the endpoint one.
    """
    check_the_hop_bound_is_a_VALID_diameter_bound_and_is_tight()


def test_the_CALVING_MASK_is_READ_as_MALIs_integers_and_the_CONSTRUCTOR_passes_it(
    tmp_path: pathlib.Path,
) -> None:
    """`config_apply_calving_mask` from a case: the mask is read as MALI's integers and passed.

    `front_processes_from_config` refuses to compose without the mask ("supply calving_mask"), and
    the model may not import the adapter that reads the field, so `Model.from_case` reads it
    itself. Three clauses:

    1. `calving_mask_from_grid` returns the file's raw integers (MALI's ``calvingMask`` is an
       integer field, `Registry.xml:1342`) and a grid without it raises naming the option;
    2. `calving_mask_process` on them calves exactly MALI's set (`mpas_li_calving.F:4328`):
       floating and ``>= 1``; a grounded masked cell keeps its ice, a negative mask is not ``>= 1``;
    3. the constructor reads it under the option and passes it: `Model.from_case`'s
       `compose_from_config` call carries ``calving_mask=``, read by `calving_mask_from_grid`.
       Negative control: the keyword removed from the source (landed) is caught.

    Args:
        tmp_path: A temporary directory, for the two grid files.
    """
    check_the_CALVING_MASK_is_READ_as_MALIs_integers_and_the_CONSTRUCTOR_passes_it(tmp_path)
