"""The front rows' setups, reference loops and checks: what `test_front`'s rows build and assert.

The planar mesh and its configuration, the melt banks, the removal configuration, the islands'
unguarded reference loop and its candidates, the ISMIP6 setup, and the checks of the islands'
phase-2 guard, the flood fill's fraction, the hop bound and the calving mask, each one row's body.
"""

import pathlib
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.core.config import config_from_namelist
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.controls import Controls
from jaxmali.core.state import ModelState
from jaxmali.mesh.io import load_mpas_mesh
from jaxmali.mesh.synthetic import synthetic_planar_mesh
from jaxmali.parameterizations import melt as melt_module

if TYPE_CHECKING:
    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh

_NAMELIST = """
    config_ice_density = 910.0
    config_ocean_density = 1028.0
    config_sea_level = 0.0
    config_dynamic_thickness = 10.0
    config_default_flowParamA = 3.17e-24
    config_flowLawExponent = 3.0
    config_restore_calving_front = .true.
"""


def front_setup() -> tuple:
    """The front rows' planar mesh, its configuration and its initial extent.

    Returns:
        The 4 x 3 planar mesh; its configuration, with no front-maintenance smoothing, as these
        rows assert MALI's boolean semantics; the initial thickness, cells 0 to 5 iced; and the
        bed, cells 0 to 8 marine and 9 to 11 land.
    """
    mesh = synthetic_planar_mesh(4, 3)  # 12 cells
    cfg = config_from_namelist(
        _NAMELIST, fo_modes={"front_maintenance_smoothing": "none"}
    )  # these rows assert MALI's boolean semantics
    # initial extent: cells 0..5 iced; 6..8 bare marine; 9..11 bare land
    h_init = np.array([100.0] * 6 + [0.0] * 6)
    bed = np.array([-500.0] * 9 + [50.0] * 3)
    return mesh, cfg, h_init, bed


MELT_DEFECTS = {
    "no_draft_clamp": ("jnp.maximum(MISMIP_Z0 - z_draft, 0.0)", "(MISMIP_Z0 - z_draft)"),
    "cavity_scale": ("MISMIP_H0 = 75.0", "MISMIP_H0 = 80.0"),
    "draft_from_the_bed": ("    z_draft = lower - sea_level\n", "    z_draft = bed - sea_level\n"),
}


def melt_on_bank(
    bank: tuple[dict, dict, str], module: types.ModuleType = melt_module
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The model's 'mismip' melt beside MALI's, for each of the bank's two steps.

    MALI's dt is its output interval, so record k's ``floatingBasalMassBal`` is step k's, evaluated
    on record k - 1's state. The model's provider (the law times the connected-ocean fill) runs on
    the bank's patch, and its melt in m/a of ice becomes MALI's kg m-2 s-1.

    Args:
        bank: The leaves, the arrays and the grid file.
        module: The melt module, or a changed copy of it.

    Returns:
        For each step, the model's melt and MALI's, at the bank's core cells.
    """
    leaves, a, grid = bank
    options = leaves["run"]["options"]
    rho_ice = float(options["config_ice_density"])
    mesh = load_mpas_mesh(grid)
    bmb = module.mismip_bmb_provider(
        mesh,
        a["grid.bedTopography"],
        rho_ice=rho_ice,
        rho_ocean=float(options["config_ocean_density"]),
        sea_level=float(options["config_sea_level"]),
    )
    core = a["core"]
    out = []
    for k in (1, 2):
        state = ModelState(H=jnp.asarray(a[f"r{k - 1}.thickness"]), u_edge=jnp.zeros(mesh.n_edges))
        ours = np.asarray(bmb(0.0, state)) * rho_ice / SECONDS_PER_YEAR
        out.append((ours[core], a[f"r{k}.floatingBasalMassBal"][core]))
    return out


def melt_misses(pairs: list[tuple[np.ndarray, np.ndarray]]) -> int:
    """The cells where the model's melt is not MALI's.

    The band is four units in the last place of MALI's largest melt: MALI divides the law's rate by
    the year before the product and multiplies by the density after it
    (``mpas_li_iceshelf_melt.F:298, :504-511``), and the model converts its m/a after, so the two
    round apart by a few units there (measured: 2.7). Where MALI's melt is zero, the model's is.

    Args:
        pairs: For each step, the model's melt and MALI's.

    Returns:
        The count, over both steps.
    """
    misses = 0
    for ours, mali in pairs:
        band = 4.0 * np.spacing(np.abs(mali).max())
        misses += int(((np.abs(ours - mali) > band) | ((ours == 0.0) != (mali == 0.0))).sum())
    return misses


_REMOVAL_NAMELIST = """
    config_ice_density = 910.0
    config_ocean_density = 1028.0
    config_sea_level = 0.0
    config_dynamic_thickness = 10.0
    config_default_flowParamA = 3.17e-24
    config_flowLawExponent = 3.0
    config_remove_icebergs = .true.
    config_remove_small_islands = .true.
"""


def removal_cfg() -> "Config":
    """The configuration with iceberg and small-island removal on.

    Returns:
        The configuration `_REMOVAL_NAMELIST` resolves to, with no front-maintenance smoothing.
    """
    return config_from_namelist(_REMOVAL_NAMELIST, fo_modes={"front_maintenance_smoothing": "none"})


def front_state(mesh: "Mesh", h: np.ndarray | jax.Array) -> ModelState:
    """A model state of thickness ``h`` at rest.

    Args:
        mesh: The mesh, whose edge count sizes the velocity.
        h: The thickness per cell.

    Returns:
        The state with thickness ``h`` in float64 and zero edge velocity.
    """
    return ModelState(H=jnp.asarray(h, dtype=jnp.float64), u_edge=jnp.zeros(mesh.n_edges))


def _islands_phase2_unguarded(
    mesh: "Mesh", cfg: "Config", bed: np.ndarray, h: np.ndarray | jax.Array
) -> tuple:
    """The oracle for the guard: phases 2 and 3 of small-island removal without control flow.

    Phases 2+3 with MALI's ``islandMask`` skip (``mpas_li_calving.F:1172``) not expressed as control
    flow: the algebra of the module's guarded loop without the guard, so the guarded loop has
    something to be bitwise against.

    The oracle is the same algebra without the control flow, the one element the guarded loop
    does not supply; phase 1 and the masks are imported from the module, so it holds no second copy
    of the physics.

    Args:
        mesh: The mesh.
        cfg: The removal configuration.
        bed: The bed topography, per cell.
        h: The thickness, per cell.

    Returns:
        ``(thickness after phases 2 and 3, island candidates, cells phase 2 removed)``.
    """
    from jaxmali.mesh import operators
    from jaxmali.parameterizations.front import front_masks

    h = jnp.asarray(h, dtype=jnp.float64)
    bed_j = jnp.asarray(bed)
    grounded, floating, dynamic = front_masks(h, bed_j, cfg)
    n = mesh.n_cells
    body, island = _the_unguarded_scan_body_and_its_candidates(dynamic, grounded, mesh, n)

    (_, removed), _ = jax.lax.scan(body, (island, jnp.zeros(n, dtype=bool)), jnp.arange(n))
    h1 = jnp.where(removed, 0.0, h)
    grounded2, floating2, _ = front_masks(h1, bed_j, cfg)
    reached = operators.flood_fill(mesh, grounded2, h1 > 0.0)
    h2 = jnp.where(removed.any() & (floating2 & ~reached), 0.0, h1)
    return np.asarray(h2), int(np.asarray(island).sum()), int(np.asarray(removed).sum())


def _the_unguarded_scan_body_and_its_candidates(
    dynamic: jax.Array, grounded: jax.Array, mesh: "Mesh", n: int
) -> tuple:
    """The phase-2 scan body without the guard, and the island candidates it starts from.

    Args:
        dynamic: The dynamic cells.
        grounded: The grounded cells.
        mesh: The mesh.
        n: The cell count.

    Returns:
        ``(body, island)``.
    """
    from jaxmali.mesh import operators

    ngn = operators.neighbor_count(mesh, grounded)
    worst = operators.neighbor_max(mesh, jnp.where(dynamic, ngn, 0))
    island = grounded & (ngn <= 1) & (worst <= 1)

    def nbr(m: jax.Array) -> jax.Array:
        return operators.neighbor_any(mesh, m)

    def body(carry: tuple, i: jax.Array) -> tuple:
        island_left, remove = carry
        onehot = jnp.zeros(n, dtype=bool).at[i].set(True)
        nbrs_i = nbr(onehot)
        ell = onehot | (nbrs_i & dynamic) | (nbr(nbrs_i & grounded) & dynamic)
        isolated = ~(nbr(ell) & dynamic & ~ell).any()
        fire = island_left[i] & isolated
        return (island_left & ~(fire & ell), remove | (fire & ell)), None

    return body, island


def check_islands_phase2_guard_reproduces_the_unguarded_loop_bitwise() -> None:
    """MALI's ``islandMask`` guard (``mpas_li_calving.F:1172``) as a ``lax.cond`` is code motion."""
    from jaxmali.parameterizations.front import remove_small_islands_process

    cfg = removal_cfg()
    m15 = synthetic_planar_mesh(5, 3)

    def _b(**over: float) -> np.ndarray:
        bed = np.full(15, -500.0)
        for k, v in over.items():
            bed[int(k[1:])] = v
        return bed

    fixtures = []
    # singleton islet — fires
    bed = _b(c7=-2.0)
    h = np.zeros(15)
    h[7] = 5.0
    fixtures.append(("singleton", m15, bed, h))
    # adjacent grounded pair — fires
    bed = _b(c7=-2.0, c8=-2.0)
    h = np.zeros(15)
    h[7] = h[8] = 5.0
    fixtures.append(("pair", m15, bed, h))
    # pinning point under an extensive shelf — candidate that does not fire
    bed = _b(c7=-2.0)
    h = np.zeros(15)
    h[7] = 5.0
    for c in (1, 2, 3, 11, 12, 13):
        h[c] = 100.0
    fixtures.append(("pinning_point", m15, bed, h))
    # removal takes the listed dynamic neighbour — fires, and clears a member
    bed = _b(c7=-2.0)
    h = np.zeros(15)
    h[7] = 5.0
    h[2] = 100.0
    fixtures.append(("with_dynamic_neighbour", m15, bed, h))
    # grounded dynamic pair: both are candidates, one firing removes both, and
    # the second is skipped by the islandMask clear — the guard's own path.
    bed = _b(c7=-2.0, c8=-2.0)
    h = np.zeros(15)
    h[7] = h[8] = 100.0
    fixtures.append(("dynamic_pair", m15, bed, h))
    # 3-cluster: no candidate at all -> the guard skips every cell
    bed = _b(c5=-2.0, c6=-2.0, c7=-2.0)
    h = np.zeros(15)
    h[[5, 6, 7]] = 100.0
    h[14] = 5.0
    fixtures.append(("no_candidate", m15, bed, h))

    fired, non_firing_candidate, no_candidate = 0, 0, 0
    for name, mesh, bed, h in fixtures:
        out = remove_small_islands_process(bed)(
            mesh, cfg, front_state(mesh, h), Controls(), 1.0, cast("jax.Array", 0.0)
        )
        got = np.asarray(out.H)
        ref, n_cand, n_removed = _islands_phase2_unguarded(mesh, cfg, bed, h)
        np.testing.assert_array_equal(got, ref, err_msg=f"guarded != unguarded on {name}")
        assert n_cand < mesh.n_cells, f"{name}: the false arm is never taken"
        if n_removed:
            fired += 1
        if n_cand and not n_removed:
            non_firing_candidate += 1
        if n_cand == 0:
            no_candidate += 1

    assert fired >= 3, f"the true arm fires on only {fired} fixtures — equivalence is vacuous"
    assert non_firing_candidate >= 1, "no fixture has a candidate that declines to fire"
    assert no_candidate >= 1, "no fixture skips every cell"


def check_islands_phase2_on_the_candidates_PATCH_is_the_whole_mesh_spelling_bit_for_bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase 2 on each candidate's three-hop patch is the whole-mesh spelling, bit for bit.

    Args:
        monkeypatch: The ``monkeypatch`` parameter.
    """
    import jax

    from jaxmali.mesh import operators
    from jaxmali.parameterizations.front import remove_small_islands_process

    isl = _the_random_islet_cases_and_the_row_spy()

    monkeypatch.setattr(operators, "neighbor_rows", isl.counted)
    removed, declined = 0, 0
    for bed, h in isl.cases:
        proc = remove_small_islands_process(bed)
        state = front_state(isl.mesh, h)
        got = np.asarray(proc(isl.mesh, isl.cfg, state, Controls(), 1.0, cast("jax.Array", 0.0)).H)
        ref = np.asarray(
            jax.jit(lambda m, s, _p=proc: _p(m, isl.cfg, s, Controls(), 1.0, 0.0).H)(
                isl.mesh, state
            )
        )
        np.testing.assert_array_equal(got, ref)
        _, n_cand, n_removed = _islands_phase2_unguarded(isl.mesh, isl.cfg, bed, h)
        removed += int(n_removed > 0)
        declined += int(n_cand > 0 and not n_removed) + int(n_cand > n_removed > 0)
    assert removed >= 3, f"phase 2 removed cells on only {removed} fixtures"
    assert declined >= 1, "no candidate declined to fire"
    assert isl.calls and any(isl.calls), "the patch spelling never ran"

    # Negative control: every patch row short of its first column
    landed = []

    def narrowed(m: "Mesh", cells: object) -> jax.Array | None:
        r = isl.orig_rows(m, cells)
        landed.append(r is not None)
        return None if r is None else jnp.concatenate([r[..., 1:], r[..., :1] * 0 + isl.n], axis=-1)

    monkeypatch.setattr(operators, "neighbor_rows", narrowed)
    moved = 0
    for bed, h in isl.cases:
        proc = remove_small_islands_process(bed)
        state = front_state(isl.mesh, h)
        got = np.asarray(proc(isl.mesh, isl.cfg, state, Controls(), 1.0, cast("jax.Array", 0.0)).H)
        ref = np.asarray(
            jax.jit(lambda m, s, _p=proc: _p(m, isl.cfg, s, Controls(), 1.0, 0.0).H)(
                isl.mesh, state
            )
        )
        moved += int(not np.array_equal(got, ref))
    assert landed and any(landed), "the injection never reached a patch"
    assert moved >= 1, "a patch short of a neighbour changed nothing: the comparison cannot fail"


def _the_random_islet_cases_and_the_row_spy() -> types.SimpleNamespace:
    """Twelve random islet cases on a 9 x 7 mesh, and a spy on `operators.neighbor_rows`.

    Returns:
        ``calls``, ``cases``, ``cfg``, ``counted``, ``mesh``, ``n``, ``orig_rows``, by name.
    """
    from jaxmali.mesh import operators

    cfg = removal_cfg()
    mesh = synthetic_planar_mesh(9, 7)
    n = mesh.n_cells
    rng = np.random.default_rng(31)
    cases = []
    for _ in range(12):
        bed = np.where(rng.random(n) < 0.2, -2.0, -500.0)
        h = np.where(rng.random(n) < 0.5, rng.choice([5.0, 100.0], n), 0.0)
        cases.append((bed, h))
    calls = []
    orig_rows = operators.neighbor_rows

    def counted(m: "Mesh", cells: "ArrayLike") -> "jax.Array | None":
        r = orig_rows(m, cells)
        calls.append(r is not None)
        return r

    return types.SimpleNamespace(
        calls=calls, cases=cases, cfg=cfg, counted=counted, mesh=mesh, n=n, orig_rows=orig_rows
    )


def ismip6_setup(nx: int = 6) -> tuple:
    """A 1-row chain of grounded, floating and open-ocean cells.

    Cells 0-1 grounded (bed above flotation for H=100), 2-3 floating shelf over deep bed, 4 open
    ocean, 5 open ocean.

    Args:
        nx: The chain's length, at most 6.

    Returns:
        ``(mesh, bed, h)``.
    """
    mesh = synthetic_planar_mesh(nx, 1)
    bed = np.array([-50.0, -50.0, -500.0, -500.0, -500.0, -500.0][:nx])
    h = np.array([100.0, 100.0, 100.0, 100.0, 0.0, 0.0][:nx])
    return mesh, bed, h


def assert_the_shallow_and_linear_branches(
    melt_for: Callable[[float, list], np.ndarray], ratio: float
) -> None:
    """Assert the shallow branch reads layer 1 only and the linear branch interpolates midway.

    Args:
        melt_for: The shelf's melt, by shelf thickness and TF profile.
        ratio: The ice-to-ocean density ratio.
    """
    m_a = melt_for(30.0, [2.0, 5.0])
    m_b = melt_for(30.0, [2.0, 9.0])
    np.testing.assert_allclose(m_a[2], m_b[2], rtol=1e-12)
    # Linear branch: H=113 -> draft -100, midway: TF = (T1+T2)/2 exactly.
    d = -100.0
    h_mid = -d / ratio
    m_lin = melt_for(h_mid, [2.0, 4.0])
    m_lo = melt_for(h_mid, [3.0, 3.0])  # constant profile, same mean at draft
    np.testing.assert_allclose(m_lin[2], m_lo[2], rtol=1e-10)


def check_flood_fill_fraction_closes_the_BMB_path_and_NOT_the_berg_path() -> None:
    """What `flood_fill_fraction` makes live, and what it does not."""
    from jaxmali.mesh.operators import flood_fill_fraction, flood_fill_hops
    from jaxmali.parameterizations.extent import floating_fraction

    fx = _the_staircase_arm_and_the_fraction_berg_fill()

    # the injection landed: the smooth fill really does still flip cell 3 discretely
    b_lo, b_hi = float(fx.berg_frac_cell3(9.999)), float(fx.berg_frac_cell3(10.001))
    assert b_lo > 0.99 and b_hi < 0.01, (
        f"the fraction-form berg fill reads {b_lo:.4f} -> {b_hi:.4f} at cell 3 across the "
        "threshold; it is no longer flipping, so this arm is not measuring the topology term"
    )
    gf_lo = float(jax.grad(fx.berg_frac_cell3)(9.999))
    gf_hi = float(jax.grad(fx.berg_frac_cell3)(10.001))
    assert gf_lo == 0.0 and gf_hi == 0.0, (
        f"d(berg_frac[3])/dh[2] reads {gf_lo:.3e} / {gf_hi:.3e} under the FRACTION fill. "
        "If it is nonzero, flood_fill_fraction DOES close the berg path and rank 5's "
        "berg half is closed by it — re-triage rank 5, and drop this row's premise"
    )

    # ---- arm 3: positive control — same machinery, flotation crossing --------
    def conn_frac_cell3(h3: float) -> jax.Array:
        h = jnp.array([100.0, 100.0, 100.0, h3, 0.0, 100.0, 100.0])
        ffrac = floating_fraction(h, fx.bed, width=fx.width, **fx.rho)
        seed = jnp.asarray((h <= 0.0) & (fx.bed < 0.0))  # the BMB seed: a domain boundary
        hops = flood_fill_hops(fx.mesh, seed, jnp.asarray(ffrac > 0.0))
        return flood_fill_fraction(fx.mesh, seed, ffrac, hops=hops)[3]

    # Probe points sit inside the kernel's support: the compact quintic is exactly 0/1 beyond
    # |excess| > w/2, so points several widths from flotation read exactly zero, which is the
    # kernel's defining property, asserted below as its own arm, not a dead control.
    h_flot3 = float((fx.rho["rho_ocean"] / fx.rho["rho_ice"]) * (0.0 - float(fx.bed[3])))
    probes = (h_flot3 - 0.4 * fx.width, h_flot3, h_flot3 + 0.4 * fx.width)
    g_flot = [float(jax.grad(conn_frac_cell3)(x)) for x in probes]
    assert all(abs(g) > 0.0 for g in g_flot), (
        f"the POSITIVE CONTROL is dead: d(conn_frac)/dH reads {g_flot} on a FLOTATION "
        "crossing INSIDE the ramp's support, so arm 2's exact zero proves nothing about "
        "the dynamic threshold — it could be a broken probe. Fix the control before "
        "reading arm 2"
    )
    # the quintic's slope peaks at the centre (rho'(1/2) = 15/8 against 0.243 at
    # t = 0.1), so the centre probe dominates both shoulders
    assert abs(g_flot[1]) > 2.0 * abs(g_flot[0]) and abs(g_flot[1]) > 2.0 * abs(g_flot[2]), (
        f"the control's derivative {g_flot} does not peak at the ramp's centre, so it "
        "is not resolving the crossing it claims to"
    )
    # And compact support itself: one width past flotation the derivative is
    # exactly zero, which a sigmoid is not (it reads ~1e-4 here)
    g_out = float(jax.grad(conn_frac_cell3)(h_flot3 - 1.0 * fx.width))
    assert g_out == 0.0, (
        f"d(conn_frac)/dH reads {g_out:.3e} a full width outside the transition — the "
        "kernel's support is no longer compact"
    )
    print(
        f"\nflood-fill re-triage: berg removal jumps {fx.lo:.1f} -> {fx.hi:.1f} (one column) with "
        f"d/dh EXACTLY {fx.g_lo}/{fx.g_hi}; the FRACTION fill still reads {gf_lo}/{gf_hi} because "
        f"`dynamic` stays boolean; the same machinery on a FLOTATION crossing reads {g_flot} "
        "— so rank 5's berg half is blocked by rank 2, not by flood fill"
    )


def _the_staircase_arm_and_the_fraction_berg_fill() -> types.SimpleNamespace:
    """Arm 1, the boolean removal's staircase asserted, and arm 2's fraction-form berg fill.

    Returns:
        ``bed``, ``berg_frac_cell3``, ``g_hi``, ``g_lo``, ``hi``, ``lo``, ``mesh``, ``rho``,
        ``width``, by name.
    """
    from jaxmali.mesh.operators import flood_fill_fraction, flood_fill_hops
    from jaxmali.parameterizations.extent import floating_cells, floating_fraction
    from jaxmali.parameterizations.front import remove_icebergs_process

    mesh = synthetic_planar_mesh(7, 1)
    cfg = removal_cfg()
    bed_np = np.array([-50.0, -50.0, -500.0, -500.0, -500.0, -500.0, -500.0])
    bed = jnp.asarray(bed_np)
    rho = dict(rho_ice=910.0, rho_ocean=1028.0, sea_level=0.0)
    width = 10.0  # == config_dynamic_thickness; inherited, never a second knob

    # ---- arm 1: the staircase itself, on the shipping boolean process ---------
    def removed_volume(h2: float) -> jax.Array:
        h = jnp.array([100.0, 100.0, h2, 100.0, 0.0, 100.0, 100.0])
        out = remove_icebergs_process(bed_np)(
            mesh, cfg, front_state(mesh, h), Controls(), 1.0, cast("jax.Array", 0.0)
        )
        return jnp.sum((h - out.H) * mesh.area_cell)

    lo, hi = float(removed_volume(9.999)), float(removed_volume(10.001))
    g_lo = float(jax.grad(removed_volume)(9.999))
    g_hi = float(jax.grad(removed_volume)(10.001))
    col3 = 100.0 * float(mesh.area_cell[3])
    assert abs((lo - hi) - col3) < 1e-9 * col3, (
        f"the removal jump across config_dynamic_thickness is {lo - hi:.6e}, not cell 3's "
        f"column {col3:.6e} — the fixture no longer isolates the collar's topology flip"
    )
    assert g_lo == 0.0 and g_hi == 0.0, (
        f"d(removed volume)/dh[2] reads {g_lo:.3e} / {g_hi:.3e} either side of the "
        "threshold, not exactly zero. rank 5's 'grad path zero' claim is then wrong "
        "and the staircase class must be re-derived, not merely re-cited"
    )

    # ---- arm 2: the same fill in fraction form — still exactly zero -----------
    def berg_frac_cell3(h2: float) -> jax.Array:
        h = jnp.array([100.0, 100.0, h2, 100.0, 0.0, 100.0, 100.0])
        ffrac = floating_fraction(h, bed, width=width, **rho)
        dyn = (h > width).astype(h.dtype)  # <-- the boolean the fraction does not touch
        grounded = jnp.asarray((h > 0.0) & ~floating_cells(h, bed, **rho))
        seed = jnp.asarray(grounded & (h > width))
        grow = ffrac * dyn
        hops = flood_fill_hops(mesh, seed, jnp.asarray(grow > 0.0))
        reached = flood_fill_fraction(mesh, seed, grow, hops=hops)
        return (ffrac * (1.0 - reached))[3]

    return types.SimpleNamespace(
        bed=bed,
        berg_frac_cell3=berg_frac_cell3,
        g_hi=g_hi,
        g_lo=g_lo,
        hi=hi,
        lo=lo,
        mesh=mesh,
        rho=rho,
        width=width,
    )


def check_the_hop_bound_is_a_VALID_diameter_bound_and_is_tight() -> None:
    """``flood_fill_hop_bound`` is a valid diameter bound for the differentiable fill, and tight."""
    from collections import deque

    from jaxmali.mesh.operators import flood_fill_hop_bound
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    for nx, ny in ((13, 1), (7, 5), (9, 9), (20, 3)):
        mesh = synthetic_planar_mesh(nx, ny)
        n = int(mesh.n_cells)
        coe = np.asarray(mesh.cells_on_edge)
        adj: list[list[int]] = [[] for _ in range(n)]
        for a, b in coe:
            a, b = int(a), int(b)
            if 0 <= a < n and 0 <= b < n and a != b:
                adj[a].append(b)
                adj[b].append(a)

        def _ecc(s: int, adj: list = adj, n: int = n) -> int:
            d = np.full(n, -1, np.int64)
            d[s] = 0
            q = deque([s])
            while q:
                c = q.popleft()
                for j in adj[c]:
                    if d[j] < 0:
                        d[j] = d[c] + 1
                        q.append(j)
            return int(np.max(np.where(d >= 0, d, -1)))

        diameter = max(_ecc(s) for s in range(n))  # brute force: the external oracle
        bound = flood_fill_hop_bound(mesh)
        # A lattice's diameter is (nx-1)+(ny-1) — asserted so the oracle itself is not
        # silently wrong on a mesh whose adjacency changed shape.
        assert diameter == (nx - 1) + (ny - 1), (
            f"{nx}x{ny}: brute-force diameter {diameter} != the lattice's "
            f"{(nx - 1) + (ny - 1)} — the oracle is measuring a different graph"
        )
        # Validity: no cell can be farther than the diameter from any seed.
        assert bound >= diameter, (
            f"{nx}x{ny}: hop bound {bound} is BELOW the graph diameter {diameter}. The "
            "differentiable fill would truncate, under-reporting connectivity far from "
            "open water — silently, because the recursion has no convergence test"
        )
        # Tightness: the endpoint choice reads ~2x the diameter; the centre reads ~1x.
        assert bound <= 1.35 * diameter, (
            f"{nx}x{ny}: hop bound {bound} is {bound / diameter:.2f}x the diameter "
            f"{diameter}. The theorem allows any c, so this is a choice-of-centre "
            "regression, and it is paid for once per gradient evaluation in tape length"
        )


def check_the_CALVING_MASK_is_READ_as_MALIs_integers_and_the_CONSTRUCTOR_passes_it(
    tmp_path: pathlib.Path,
) -> None:
    """`config_apply_calving_mask` from a case: the mask is read as MALI's integers and passed.

    Args:
        tmp_path: The ``tmp_path`` parameter.
    """
    import ast
    import inspect

    import netCDF4

    import jaxmali.model as model_mod
    from jaxmali.parameterizations.front import calving_mask_from_grid, calving_mask_process

    grid = tmp_path / "g.nc"
    with netCDF4.Dataset(grid, "w") as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", 6)
        d.createVariable("calvingMask", "i4", ("Time", "nCells"))[0, :] = [0, 1, 2, -1, 1, 0]
    m = calving_mask_from_grid(str(grid))
    assert m.dtype.kind == "i" and m.tolist() == [0, 1, 2, -1, 1, 0]
    bare = tmp_path / "bare.nc"
    with netCDF4.Dataset(bare, "w") as d:
        d.createDimension("nCells", 6)
    with pytest.raises(NotImplementedError, match="config_apply_calving_mask"):
        calving_mask_from_grid(str(bare))

    mesh = synthetic_planar_mesh(3, 2)
    cfg = config_from_namelist(_NAMELIST, fo_modes={"front_maintenance_smoothing": "none"})
    bed = np.array([-500.0, -500.0, -500.0, -500.0, 50.0, -500.0])  # cell 4 grounded
    h = jnp.full(6, 100.0)
    out = calving_mask_process(m, bed)(
        mesh,
        cfg,
        ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges)),
        Controls(),
        1.0,
        cast("jax.Array", 0.0),
    )
    assert np.asarray(out.H).tolist() == [100.0, 0.0, 0.0, 100.0, 100.0, 100.0]

    def passes(src: str) -> bool:
        defs = {n.name: n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)}

        def calls(node: "ast.AST") -> "list[ast.Call]":
            return [c for c in ast.walk(node) if isinstance(c, ast.Call)]

        # the constructor composes with its stage's grid data, and the stage reads the mask into
        # the composer's `calving_mask`
        composed = any(
            getattr(c.func, "id", None) == "compose_from_config"
            and any(
                k.arg is None
                and isinstance(k.value, ast.Call)
                and getattr(k.value.func, "id", None) == "_composition_data"
                for k in c.keywords
            )
            for c in calls(defs["from_case"])
        )
        read = any(
            k.arg == "calving_mask"
            and any(getattr(r.func, "id", None) == "calving_mask_from_grid" for r in calls(k.value))
            for c in calls(defs["_composition_data"])
            for k in c.keywords
        )
        return composed and read

    src = inspect.getsource(model_mod)
    assert passes(src), "Model.from_case does not read and pass the calving mask"
    cut = src.replace(
        "        calving_mask=calving_mask_from_grid(grid_path)"
        " if cfg.apply_calving_mask else None,\n",
        "",
        1,
    )
    assert cut != src, "the NC did not land: the keyword line is gone from the constructor's stage"
    assert not passes(cut), "the NC did not FIRE"
