"""The mass (thickness-objective) contract of the front's smooth path.

It is the acceptance instrument, built before the path it judges.

Why the velocity contract cannot cover this: `front.py` acts on `state.H` in the prognostic loop, so
no velocity objective can see a calving event at all: a passing velocity row would read "the variant
works" while the calving path is untested. This file is the thickness-objective twin, and it is
deliberately solver-free (0 solves; the whole path is pure JAX on H).

Form: blindness (`thresholds.py: cell_dynamic_thickness_mask`, consumer 4 = front maintenance; the
berg/island topology itself is `flood_fill_berg_island_removal`). The admissible instrument for
blindness is a coherent finite step against the realised objective, as a vector norm, never AD-vs-FD
on the variant's own forward (that reads the variant against itself):

    v_fd = (H_out(H - eps*d) - H_out(H)) / eps      the hard model's realised change
    v_an = J_hard @ (-d)                            the gradient's prediction
    share = <v_an, v_fd> / <v_fd, v_fd>             how much of the real change is predicted
    M     = ||v_fd - v_an|| / ||v_fd||              the misprediction norm

the mechanism the fixture injects (no staged bundle carries a demotable collar, so the degeneracy is
built and the injection is asserted to land): a floating dynamic collar strictly inside (H_dyn,
H_dyn+eps] connects a grounded seed to a thick floating shelf. The coherent step demotes the collar
below `config_dynamic_thickness`; `remove_icebergs_process`'s first fill then stops at the collar,
the fringe fill keeps the collar itself, and the shelf behind it (dynamic, floating, unreached) is
removed entirely (the source's deliberate solver-stability rule, `mpas_li_calving.F:4434-4588`). The
mass jump is the shelf's whole column; the hard gradient at the base state is the identity (bergs is
empty and stays empty for infinitesimal perturbations), so it predicts none of it.

The positional census is banked with the arrays (h, bed, H_dyn, eps: never the ramp values
themselves, from which positions cannot be recovered) so the acceptance twin's target can be derived
at 0 solves from the composition law (capacity_n = weighted mean of n*rho^(n-1)*rho' at the crossing
positions) before the smooth berg path is built: bank the prediction, then close by matching it.
"""

import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.core.config import config_from_namelist
from jaxmali.core.controls import Controls
from jaxmali.core.state import ModelState
from jaxmali.mesh.synthetic import synthetic_planar_mesh
from jaxmali.parameterizations.front import remove_icebergs_process
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh

_NAMELIST = """
    config_ice_density = 910.0
    config_ocean_density = 1028.0
    config_sea_level = 0.0
    config_dynamic_thickness = 10.0
    config_default_flowParamA = 3.17e-24
    config_flowLawExponent = 3.0
    config_remove_icebergs = .true.
"""

H_DYN = 10.0
CROSS_EPS = 10.0  # = H_dyn: the support and the probe coincide

# 8-cell chain: 0,1 grounded dynamic seeds | 2,3,4 floating dynamic collar
# strictly inside (H_dyn, H_dyn + eps] | 5,6,7 thick floating dynamic shelf.
# Seeds at bed -10: their flotation excess (-88.7 m of ice) sits outside the
# derived ramp half-width (43.75), so the smooth grounded fraction is exactly 1
# there by compact support and the closed-form chain oracle needs no seed term.
_BED = np.array([-10.0, -10.0, -800.0, -800.0, -800.0, -800.0, -800.0, -800.0])
_H0 = np.array([100.0, 100.0, H_DYN + 2.5, H_DYN + 5.0, H_DYN + 7.5, 100.0, 100.0, 100.0])
_COLLAR = np.array([2, 3, 4])
_SHELF = np.array([5, 6, 7])


def _artifact(name: str, **arrays: np.ndarray) -> None:
    d = artifacts_dir()
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, name), **cast("dict[str, Any]", arrays))


def _setup() -> tuple["Mesh", "Config", Callable[[jax.Array], jax.Array]]:
    mesh = synthetic_planar_mesh(8, 1)
    cfg = config_from_namelist(
        _NAMELIST, fo_modes={"front_maintenance_smoothing": "none"}
    )  # MALI's boolean semantics, explicit (clause 2)
    proc = remove_icebergs_process(_BED)

    def h_out(h: jax.Array) -> jax.Array:
        state = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges))
        return proc(mesh, cfg, state, Controls(), 1.0, cast("jax.Array", 0.0)).H

    return mesh, cfg, h_out


def _instrument(
    h_out: Callable[[jax.Array], jax.Array],
    h0: "np.typing.ArrayLike",
    d: "np.typing.ArrayLike",
    eps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """The admissible pair (v_fd, v_an) for a coherent step of amplitude eps along -d.

    Both are per unit eps.

    Args:
        h_out: The hard model's thickness out, as a function of the thickness in.
        h0: The base thickness.
        d: The step's direction.
        eps: The step's amplitude.

    Returns:
        The realised change, and the gradient's prediction.
    """
    h0 = jnp.asarray(h0, dtype=jnp.float64)
    d = jnp.asarray(d, dtype=jnp.float64)
    v_fd = (h_out(h0 - eps * d) - h_out(h0)) / eps
    _, v_an = jax.jvp(h_out, (h0,), (-d,))
    return np.asarray(v_fd), np.asarray(v_an)


def _collar_step(h_out: Callable[[jax.Array], jax.Array], h0: jax.Array) -> np.ndarray:
    """The coherent step's direction along the collar, after asserting the injection lands.

    At the base state nothing is removed; the step flips exactly the collar's dynamic bits, and
    removes exactly the shelf.

    Args:
        h_out: The hard model's thickness out, as a function of the thickness in.
        h0: The base thickness.

    Returns:
        The direction, one on the collar.
    """
    d = np.zeros(8)
    d[_COLLAR] = 1.0
    base = np.asarray(h_out(h0))
    stepped = np.asarray(h_out(h0 - CROSS_EPS * jnp.asarray(d)))
    np.testing.assert_array_equal(base, np.asarray(h0))  # no removal at base
    dyn_base = _H0 > H_DYN
    dyn_step = (_H0 - CROSS_EPS * d) > H_DYN
    flipped = np.flatnonzero(dyn_base != dyn_step)
    np.testing.assert_array_equal(flipped, _COLLAR)  # the flip is the collar, coherently
    removed = np.flatnonzero((stepped == 0.0) & (np.asarray(h0) > 0.0))
    np.testing.assert_array_equal(removed, _SHELF)  # the berg is the whole shelf
    return d


def _blind_probe(h_out: Callable[[jax.Array], jax.Array], h0: jax.Array) -> tuple[float, float]:
    """The instrument where nothing flips: a step on the thick interior shelf.

    Args:
        h_out: The hard model's thickness out, as a function of the thickness in.
        h0: The base thickness.

    Returns:
        The share and the misprediction norm.
    """
    d_blind = np.zeros(8)
    d_blind[_SHELF] = 1.0
    v_fd_b, v_an_b = _instrument(h_out, h0, d_blind, CROSS_EPS)
    share_blind = float(np.dot(v_an_b, v_fd_b) / np.dot(v_fd_b, v_fd_b))
    m_blind = float(np.linalg.norm(v_fd_b - v_an_b) / np.linalg.norm(v_fd_b))
    return share_blind, m_blind


def test_the_hard_front_maintenance_gradient_misses_the_berg_mass_jump() -> None:
    """The hard front maintenance's gradient misses the berg mass jump.

    Characterization (the mass-path analogue of the velocity row's 0.6065): the hard model's own
    gradient against the hard model's realised change.

    Coverage is asserted, not reported: the injection must land (the step flips exactly the collar's
    dynamic bits and creates exactly the shelf's bergs), the misprediction must sit on the berg
    cells where the base gradient is exactly zero, and the blind probe must read the instrument's
    floor.
    """
    mesh, cfg, h_out = _setup()
    h0 = jnp.asarray(_H0)

    # --- injection landed: base state has no berg; the step demotes exactly
    # the collar and the shelf becomes the berg set.
    d = _collar_step(h_out, h0)

    # --- the coherent arm.
    v_fd, v_an = _instrument(h_out, h0, d, CROSS_EPS)
    e_fd = float(np.dot(v_fd, v_fd))
    share = float(np.dot(v_an, v_fd) / e_fd)
    m_norm = float(np.linalg.norm(v_fd - v_an) / np.linalg.norm(v_fd))

    # --- the blind probe: the same instrument where nothing flips (thick
    # interior shelf, 100 -> 90 crosses neither threshold). The process is the
    # identity there, so the floor is exact, not a tolerance.
    share_blind, m_blind = _blind_probe(h_out, h0)

    # Bank before asserting (evidence survives a red gate), including the
    # positional census the acceptance twin's derived target needs.
    _artifact(
        "front_mass_contract_characterization.npz",
        h0=np.asarray(h0),
        bed=_BED,
        dynamic_thickness=np.array([H_DYN]),
        cross_eps=np.array([CROSS_EPS]),
        direction=d,
        v_fd=v_fd,
        v_an=v_an,
        share=np.array([share]),
        m_norm=np.array([m_norm]),
        share_blind=np.array([share_blind]),
        m_blind=np.array([m_blind]),
        collar=_COLLAR,
        shelf=_SHELF,
    )
    print(
        f"\nmass contract, hard model: share {share:.6f}  M {m_norm:.6f}  "
        f"(blind probe: share {share_blind:.6f}, M {m_blind:.3e})\n"
        f"expected from the geometry: share 3/303 = {3 / 303:.6f}, "
        f"M sqrt(300/303) = {np.sqrt(300 / 303):.6f}"
    )

    # The gradient at the base state is exactly zero on the berg cells (the
    # structural claim: the selection switch severs the path, it does not
    # attenuate it) ...
    np.testing.assert_array_equal(v_an[_SHELF], 0.0)
    # ... so the realised change is dominated by cells the gradient cannot see.
    shelf_energy = float(np.dot(v_fd[_SHELF], v_fd[_SHELF]) / e_fd)
    assert shelf_energy > 0.9, f"berg cells carry only {shelf_energy:.3f} of the realised energy"
    # The headline pair, closed-form on this fixture: v_an = -d, v_fd adds the
    # shelf columns (-H/eps = -10 per shelf cell), so share = 3/303 exactly.
    assert abs(share - 3.0 / 303.0) < 1e-12
    assert abs(m_norm - float(np.sqrt(300.0 / 303.0))) < 1e-12
    # The instrument cannot false-alarm: the blind probe is exact.
    assert m_blind == 0.0 and share_blind == 1.0


def test_the_smooth_front_maintenance_recovers_the_berg_mass_jump() -> None:
    """The smooth front maintenance recovers the berg mass jump.

    Acceptance twin: the thickness contract's berg half, on
    `remove_icebergs_process(smoothing_width=...)`.

    The contract as written, each clause driven (criteria derived, never banded):

    1. the smooth berg path is `flood_fill_fraction` with the projection kernel's leaves
       (``OR`` -> max, ``AND`` -> multiply, ``NOT`` -> 1 - x) (`front_fractions`; the widths are
       derived: `neighbor_abs_diff_max` clipped by the domain bound); `smoothing_width=None` stays
       the boolean path (asserted bitwise on this fixture's states);
    2. judged by this instrument: the variant's `v_an` against the hard model's realised `v_fd`
       (never its own forward);
    3. the variant's derivative must match a closed-form chain derived independently of the process
       code: reached(shelf) is the product of the collar's grow fractions, so d(berg)/d(h_collar) is
       six lines of algebra on (h, widths) alone. Positions recomputed from (h, H_dyn), never
       inverted from ramp values;
    4. Conservation: at a boolean-equivalent state the variant's output is bitwise the hard model's:
       smoothing creates and destroys no mass outside the transition.
    """
    mesh, cfg, h_out = _setup()
    proc_s = remove_icebergs_process(_BED, smoothing_width=1.0)

    def h_out_s(h: jax.Array) -> jax.Array:
        state = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges))
        return proc_s(mesh, cfg, state, Controls(), 1.0, cast("jax.Array", 0.0)).H

    h0 = jnp.asarray(_H0)
    d = np.zeros(8)
    d[_COLLAR] = 1.0

    # ---- (4) the boolean-equivalent state: bitwise, both directions ---------
    h_bool = jnp.asarray(_H0).at[jnp.asarray(_COLLAR)].set(60.0)  # all saturated
    np.testing.assert_array_equal(np.asarray(h_out_s(h_bool)), np.asarray(h_out(h_bool)))
    # and at the base state the default path is bitwise the boolean too.
    np.testing.assert_array_equal(
        np.asarray(h_out(h0)),
        np.asarray(
            remove_icebergs_process(_BED, smoothing_width=None)(
                mesh,
                cfg,
                ModelState(H=h0, u_edge=jnp.zeros(mesh.n_edges)),
                Controls(),
                1.0,
                cast("jax.Array", 0.0),
            ).H
        ),
    )

    # ---- (2) the admissible pair: variant tangent vs the hard realised ------
    v_fd, _ = _instrument(h_out, h0, d, CROSS_EPS)  # hard realised (cheap, exact)
    _, v_an = jax.jvp(h_out_s, (h0,), (-jnp.asarray(d),))
    v_an = np.asarray(v_an)
    e_fd = float(np.dot(v_fd, v_fd))
    share = float(np.dot(v_an, v_fd) / e_fd)
    m_norm = float(np.linalg.norm(v_fd - v_an) / np.linalg.norm(v_fd))

    # ---- (3) the closed-form chain, independent of the process code ---------
    # reached(shelf) = prod_k rho(t_k) over the collar (flotation saturated at 1
    # on the deep bed, dyn saturated at 1 on seeds and shelf), so
    # berg(shelf) = 1 - prod rho(t_k) and d(H_s)/d(eps) = -h_s * d(berg)/d(eps).
    from jaxmali.parameterizations.extent import compact_ramp

    def chain_shelf_tangent(hc: jax.Array) -> jax.Array:
        """d(H_out at one shelf cell)/d(collar thicknesses), closed form.

        Args:
            hc: The collar's thicknesses.

        Returns:
            One shelf cell's output thickness, whose tangent the row takes.
        """
        # per-collar-cell derived width, from this fixture's geometry: the max
        # neighbour |dh| clipped at 2*H_dyn — recomputed, not transcribed.
        h_all = jnp.asarray(_H0).at[jnp.asarray(_COLLAR)].set(hc)
        w = []
        for i, c in enumerate(_COLLAR):
            nb = [c - 1, c + 1]
            jac = jnp.max(jnp.asarray([jnp.abs(h_all[n] - h_all[c]) for n in nb]))
            w.append(jnp.minimum(jac, 2.0 * H_DYN))
        r: jax.Array | float = 1.0
        for i in range(3):
            r = r * compact_ramp(hc[i] - H_DYN, w[i])
        return cast("jax.Array", 100.0 * (1.0 - (1.0 - r)))  # H_s * (1 - berg) with flot = 1

    hc0 = jnp.asarray(_H0)[jnp.asarray(_COLLAR)]
    _, chain_tan = jax.jvp(chain_shelf_tangent, (hc0,), (-jnp.ones(3),))
    for s in _SHELF:
        np.testing.assert_allclose(
            v_an[s],
            float(chain_tan),
            rtol=1e-12,
            err_msg=(
                f"the variant's shelf tangent {v_an[s]} does not match the "
                f"closed-form chain {float(chain_tan)} — the fill composition "
                "is not the product the algebra derives"
            ),
        )

    _artifact(
        "front_mass_contract_acceptance.npz",
        v_fd=np.asarray(v_fd),
        v_an=v_an,
        share=np.array([share]),
        m_norm=np.array([m_norm]),
        chain_tangent=np.array([float(chain_tan)]),
    )
    print(
        f"\nmass contract, smooth variant: share {share:.6f}  M {m_norm:.6f}  "
        f"(hard model: 3/303 = {3 / 303:.6f} / {np.sqrt(300 / 303):.6f}); "
        f"shelf tangent = closed-form chain = {float(chain_tan):.6f}"
    )

    # ---- (1)+(2): the variant carries real derivative through the event ------
    assert float(np.abs(v_an[_SHELF]).min()) > 0.0, (
        "a shelf cell's variant derivative is exactly zero — the smoothing did "
        "not reach the berg event"
    )
    assert share > 0.1, (
        f"the variant's share {share:.4f} barely exceeds the hard model's 0.0099 — "
        "the recovered derivative is not material"
    )
    assert m_norm < float(np.sqrt(300.0 / 303.0)), (
        f"the variant's M {m_norm:.4f} does not improve on the hard model's 0.9950"
    )


def _assert_the_share_is_the_chain_capacity(
    h0: np.ndarray,
    v_an_s: np.ndarray,
    v_fd: np.ndarray,
    denom: float,
    share_s: float,
) -> None:
    """The smooth share equals the chain capacity derived by hand from the fixture's positions.

    Args:
        h0: The base thickness.
        v_an_s: The smooth variant's tangent.
        v_fd: The realised change.
        denom: The realised change's energy.
        share_s: The smooth variant's share.
    """
    w5 = min(max(abs(h0[4] - h0[5]), abs(h0[6] - h0[5])), 2.0 * 10.0)
    t0 = (h0[5] - 10.0) / w5 + 0.5
    f = 10 * t0**3 - 15 * t0**4 + 6 * t0**5
    dfdh = (30 * t0**2 * (1 - t0) ** 2) / w5
    van4 = -(50.0 * dfdh)
    van5 = -((1 - f + f * f) + 15.0 * (2 * f - 1) * dfdh)
    v_an_chain = np.zeros(9)
    v_an_chain[4], v_an_chain[5] = van4, van5
    # the chain oracle is independent hand algebra — assert AD equals it tightly
    np.testing.assert_allclose(v_an_s, v_an_chain, rtol=0, atol=1e-12)
    assert v_an_s[6] == 0.0  # the structural zero, exactly
    capacity = float(v_an_chain @ v_fd) / denom
    assert abs(share_s - capacity) < 1e-9, (
        f"measured share {share_s:.6f} vs derived chain capacity {capacity:.6f} — "
        "the variant does not deliver its own composition's slope"
    )
    print(f"  derived chain capacity {capacity:.6f} (f0 {f:.6f}, w {w5:.1f})")


def _assert_the_saturated_state_is_hard(
    run: Callable[[Callable[..., ModelState], np.typing.ArrayLike], jax.Array],
    proc_s: Callable[..., ModelState],
    proc_h: Callable[..., ModelState],
    h0: np.ndarray,
) -> None:
    """At a saturated state the smooth process is the hard one, bitwise.

    Args:
        run: Runs a process on a thickness.
        proc_s: The smooth process.
        proc_h: The hard process.
        h0: The base thickness.
    """
    h_sat = h0.copy()
    h_sat[5] = 40.0
    np.testing.assert_array_equal(
        np.asarray(run(proc_s, jnp.asarray(h_sat))), np.asarray(run(proc_h, jnp.asarray(h_sat)))
    )


def _island_fixture() -> types.SimpleNamespace:
    """The island fixture: a 3-cell mainland, a bare gap, and the cluster with its escape cell.

    Returns:
        The mesh, the configuration, the bed, the base thickness, and the hard and smooth processes.
    """
    from jaxmali.parameterizations.front import remove_small_islands_process

    mesh = synthetic_planar_mesh(9, 1)
    cfg = config_from_namelist(
        _NAMELIST.replace(
            "config_remove_icebergs = .true.", "config_remove_small_islands = .true."
        ),
        fo_modes={"front_maintenance_smoothing": "none"},
    )
    bed = np.array([-10.0, -10.0, -10.0, -900.0, -10.0, -900.0, -900.0, -900.0, -900.0])
    h0 = np.array([100.0, 100.0, 100.0, 0.0, 50.0, 15.0, 40.0, 0.0, 0.0])
    proc_h = remove_small_islands_process(bed)
    proc_s = remove_small_islands_process(bed, smoothing_width=1.0)
    return types.SimpleNamespace(mesh=mesh, cfg=cfg, bed=bed, h0=h0, proc_h=proc_h, proc_s=proc_s)


def test_the_smooth_island_removal_predicts_the_isolation_flip() -> None:
    """The smooth island removal predicts the isolation flip.

    The island half (phases 1-3 smooth): the coherent-step acceptance on the mass objective, same
    instrument as the berg twin.

    The fixture injects the isolation flip (asserted to land): a 3-cell mainland (the middle cell
    blocks its ends' candidacy; a 2-cell mainland is a legitimate island), a bare gap, then an
    island cluster {grounded core, thin dynamic escape, floating shelf}. Thinning the escape cell
    across the 10 m threshold removes the cluster's only outside-dynamic route: phase 2 fires on the
    core, phase 3 strands the shelf, and the whole cluster calves. The hard tangent carries only the
    escape cell's pass-through; the smooth variant (neighbor_at_least_two + the scan over frozen
    fractions + flood_fill_fraction) predicts a first-class share of it.
    """
    import jax

    fx = _island_fixture()

    def run(proc: Callable[..., ModelState], h: "np.typing.ArrayLike") -> jax.Array:
        st = ModelState(H=jnp.asarray(h, dtype=jnp.float64), u_edge=jnp.zeros(fx.mesh.n_edges))
        return proc(fx.mesh, fx.cfg, st, Controls(), 1.0, 0.0).H

    h0j = jnp.asarray(fx.h0)
    d = np.zeros(9)
    d[5] = 1.0
    eps = 10.0
    base = np.asarray(run(fx.proc_h, h0j))
    stepped = np.asarray(run(fx.proc_h, h0j - eps * jnp.asarray(d)))
    # Injection landed: nothing removed at base, the whole cluster at the step.
    np.testing.assert_array_equal(base, fx.h0)
    np.testing.assert_array_equal(np.flatnonzero((stepped == 0.0) & (fx.h0 > 0.0)), [4, 5, 6])

    v_fd = (stepped - base) / eps
    _, v_an_h = jax.jvp(lambda hh: run(fx.proc_h, hh), (h0j,), (-jnp.asarray(d),))
    _, v_an_s = jax.jvp(lambda hh: run(fx.proc_s, hh), (h0j,), (-jnp.asarray(d),))
    v_an_h, v_an_s = np.asarray(v_an_h), np.asarray(v_an_s)
    assert np.isfinite(v_an_s).all()
    denom = float(v_fd @ v_fd)
    share_h = float(v_an_h @ v_fd) / denom
    m_h = float(np.linalg.norm(v_fd - v_an_h) / np.sqrt(denom))
    share_s = float(v_an_s @ v_fd) / denom
    m_s = float(np.linalg.norm(v_fd - v_an_s) / np.sqrt(denom))
    _artifact(
        "islands_smooth_acceptance.npz",
        v_fd=v_fd,
        v_an_hard=v_an_h,
        v_an_smooth=v_an_s,
        share=np.array([share_h, share_s]),
        m=np.array([m_h, m_s]),
        h0=fx.h0,
        bed=fx.bed,
        eps=np.array([eps]),
        direction=d,
    )
    print(
        f"\nislands acceptance: hard share {share_h:.4f} M {m_h:.4f}  "
        f"smooth share {share_s:.4f} M {m_s:.4f}"
    )
    # the hard model's blindness is real here (coverage), and the variant recovers a first-class
    # share of it with M falling
    assert share_h < 0.1 and m_h > 0.9
    assert share_s > 3.0 * share_h, f"smooth share {share_s:.4f} vs hard {share_h:.4f}"
    assert m_s < m_h

    # ---- the criterion is derived, not a tripwire ----------------------------
    # `share_s > 3x hard` above is a tripwire; the target is the chain capacity, derived by hand
    # from the fixture's own positions. The closed form holds by the fixture'S design: every leaf
    # but cell 5's dynamic fraction is saturated to exactly 0/1 (compact support), so the smooth
    # output at the base state is a closed-form function of one ramp value f:
    #
    #   f       = rho(t0), t0 = (h5 - H_dyn)/w + 1/2, w = min(jac5, 2 H_dyn)
    #             (the clip is active: jac5 = 35 > 20, so dw/dh5 = 0 exactly)
    #   out_4   = 50 f                     (phase 2: r4 = fire = 1 - f)
    #   out_5   = 15 (1 - f + f^2)         (r5 = fire * ell_5 = (1 - f) f)
    #   out_6   = 40, constant             (phase 3's chain saturates: `reached`
    #             flows through the still-present core at exactly 1, so the
    #             stranded-shelf channel's base-state derivative is exactly 0 —
    #             the capacity's structural complement, ~37 % of the realised
    #             energy, named rather than banded)
    #
    # so the tangent is v_an = -(50 rho'/w, (1 - f + f^2) + 15(2f - 1) rho'/w, 0) and the capacity
    # is its share against the realised v_fd. The measured share must equal the capacity: the
    # variant delivers its own chain's slope, nothing measured-and-accepted.
    _assert_the_share_is_the_chain_capacity(fx.h0, v_an_s, v_fd, denom, share_s)

    # The hard limit, bitwise at a saturated state (every ramp at 0/1: the
    # escape cell moved far from both thresholds).
    _assert_the_saturated_state_is_hard(run, fx.proc_s, fx.proc_h, fx.h0)
