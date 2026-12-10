"""The factory's gate: the variant's derivative paths are first-order consistent with its forward.

That is the property the closure factory exists to hold by construction.

Eight consumers of the capacity weight were found by eight failing measurements (see
`head.residual_closure`'s docstring), the last three in the derivative paths themselves: the element
weight and the keep factor were captured as constants, so dF/dtheta and the output map carried none
of the variant's own chain. Measured on the blind (no-flip) probe before the factory: the variant's
AD-vs-FD read **M = 0.94** (the keep-value term alone was 2.2x the entire tangent) where the hard
model reads 5.28e-04. After: **M = 0.005893**.

The blind probe is the instrument because it isolates machinery from physics: nothing flips, the
ramp is traversed smoothly, so any AD-vs-FD gap is a severed chain and not a staircase. The crossing
probe's finite-step number is the acceptance row's business, not this one's.
"""

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import Any

    import jax

    from jaxmali.mesh.fem import FemGrid
    from jaxmali.parameterizations.extent import MaskAdjacency
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.fo.solve import FOSolveContext

pytestmark = [pytest.mark.petsc, pytest.mark.gradient]
pytest.importorskip("petsc4py")

_BUNDLE = "assemblytruth_humboldt3km"
# the banked coherent band (test_fo_mask_staircase's probe cells)
_BAND = (
    199,
    287,
    341,
    512,
    613,
    866,
    935,
    1138,
    1226,
    1414,
    1444,
    1508,
    1605,
    1677,
    1718,
    1860,
    2031,
)
_EPS_BLIND = 1.0
# measured 0.005893 on first firing; the band is derived headroom (~3x), not a
# fit — the hard model's blind M is 5.28e-04, and the variant's linear regime
# adds the ramp's own second-order term at eps/w ~ 0.05.
_M_BLIND_MAX = 0.02


@pytest.fixture(scope="module")
def variant_root(
    suite_bundle: Callable[[str], str], tmp_path_factory: pytest.TempPathFactory
) -> str:
    """The bundle with `dynamic_extent_smoothing = 'inherit'` selected in its `namelist.jaxmali`.

    The file sits beside the deck: the config is parsed end-to-end, not injected by a back door. The
    FO modes never live in MALI's namelist: the deck stays MALI's, valid to both parsers, which is
    what makes the twin-from-files experiment expressible at all.

    Args:
        suite_bundle: The fixture that stages a bundle and gives its path.
        tmp_path_factory: Pytest's temporary directories.

    Returns:
        The bundle's directory, its files linked and the variant's namelist written.
    """
    src = suite_bundle(_BUNDLE)
    root = tmp_path_factory.mktemp("variant_bundle")
    vroot = os.path.join(str(root), "bundle")
    os.makedirs(vroot)
    for f in cast("Any", os.listdir(src)):
        os.symlink(os.path.join(src, f), os.path.join(vroot, f))
    assert not os.path.exists(os.path.join(src, "namelist.jaxmali")), "fixture already selects it"
    with open(os.path.join(vroot, "namelist.jaxmali"), "w") as f:
        f.write("    dynamic_extent_smoothing = 'inherit'\n")
    return vroot


def _blind(
    variant_root: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int]:
    """The variant's tangent on the blind probe, against central FD, with the probe's coverage.

    The probe lowers the banked band's thickness. It must traverse the ramp smoothly: fractional
    keep entries exist and move, and no mask word flips.

    Args:
        variant_root: The bundle with the variant selected.

    Returns:
        The thickness, the probe's direction, the variant's tangent, the FD tangent, their relative
        misfit and the count of fractional keep entries.
    """
    from jaxmali.solver.fo.assembly import fo_static
    from jaxmali.solver.fo.head import FOBackend

    st = fo_static(variant_root)
    assert st.dyn_extent_width is not None, "the namelist round-trip failed to select"
    h0 = np.asarray(st.h_file, dtype=np.float64)
    d = np.zeros_like(h0)
    d[list(_BAND)] = -1.0

    be = FOBackend(variant_root)
    try:
        v_an = np.asarray(be.tangent({"thickness": d}, fields={"thickness": h0}))
        u_p = np.asarray(be.solve({"thickness": h0 + _EPS_BLIND * d}))
        u_m = np.asarray(be.solve({"thickness": h0 - _EPS_BLIND * d}))
        # coverage: the probe must traverse the ramp smoothly — fractional keep
        # entries exist and move, and no mask word flips.
        from jaxmali.parameterizations.extent import mali_masks

        kw = dict(
            sea_level=st.sea_level,
            dynamic_thickness=st.dynamic_thickness,
            rho_ice=st.params["rho_ice"],
            rho_ocean=st.params["rho_ocean"],
        )
        c_p = np.asarray(
            mali_masks(cast("MaskAdjacency", st.adj), h0 + _EPS_BLIND * d, st.bed_file, **kw)[0]
        )
        c_m = np.asarray(
            mali_masks(cast("MaskAdjacency", st.adj), h0 - _EPS_BLIND * d, st.bed_file, **kw)[0]
        )
        flips = int((c_p != c_m).sum())
        assert flips == 0, f"the BLIND probe flips {flips} mask words — pick a smaller eps"
        keep0 = np.asarray(cast("dict[Any, Any]", be.lin)["keep"])
        frac_keep = int(((keep0 > 0.0) & (keep0 < 1.0)).sum())
        assert frac_keep > 0, "no fractional keep entries — the variant is not engaged"
    finally:
        be.close()

    v_fd = (u_p - u_m) / (2.0 * _EPS_BLIND)
    M = float(np.linalg.norm(v_fd - v_an) / np.linalg.norm(v_fd))
    return h0, d, v_an, v_fd, M, frac_keep


def _severed_jvp(
    be2: "FOBackend", h0: np.ndarray, d: np.ndarray
) -> tuple["jax.Array", np.ndarray, object, np.ndarray]:
    """The residual's derivative along the probe with both variant chains severed (the old wiring).

    Args:
        be2: The backend.
        h0: The thickness.
        d: The probe's direction.

    Returns:
        The residual's derivative, the converged velocity, the FEM grid and the keep weights.
    """
    import jax
    import jax.numpy as jnp

    theta0 = be2.theta({"thickness": h0})
    grid, ffields, fg = be2.construct(theta0)
    u_star = be2.u_star_at(theta0, grid, ffields, None, fg)
    keep, cell_m, sel = be2.edge_semantics(theta0)
    names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
    live = tuple(i for i, n in enumerate(names) if theta0[n] is not None)
    from jaxmali.solver.fo.assembly import fo_residual, fo_state_fields

    def rot_severed(*a: jax.Array) -> jax.Array:
        full = [a[live.index(i)] if i in live else None for i in range(len(names))]
        ff, coords = fo_state_fields(
            be2.static,
            fg,
            cell_m,
            thickness=cast("jax.Array", full[0]),
            bed_topography=cast("jax.Array", full[1]),
            mu_friction=cast("jax.Array", full[2]),
            temperature=full[3],
            stiffness_factor=full[4],
            selection=sel,
        )
        dv = ff.pop("dirichlet_values", None)
        # elem_weight omitted and keep constant below: the old wiring
        return fo_residual(jnp.asarray(u_star), grid, ff, dirichlet_values=dv, coords=coords)

    primals = tuple(jnp.asarray(theta0[names[i]]) for i in live)
    tangents = tuple(
        jnp.asarray(
            d if names[i] == "thickness" else np.zeros_like(theta0[names[i]]),
            dtype=jnp.float64,
        )
        for i in live
    )
    _, dF = jax.jvp(rot_severed, primals, tangents)
    return dF, u_star, fg, keep


def _severed_velocity(
    be2: "FOBackend", dF: "jax.Array", u_star: np.ndarray, fg: object, keep: np.ndarray
) -> np.ndarray:
    """The severed chain's edge-velocity tangent: the linear solve, then the output map.

    Args:
        be2: The backend.
        dF: The residual's derivative along the probe, severed.
        u_star: The converged velocity.
        fg: The FEM grid.
        keep: The keep weights, held constant.

    Returns:
        The edge-velocity tangent.
    """
    import jax
    import jax.numpy as jnp

    du, _r, reason = cast("FOSolveContext", be2.ctx).tangent_solve(
        -np.asarray(dF), u_star, state_key=None
    )
    assert reason > 0
    _, v_sev = jax.jvp(
        lambda un: be2.u_edge_from_nodes(un, cast("FemGrid", fg), jnp.asarray(keep)),
        (jnp.asarray(u_star),),
        (jnp.asarray(du),),
    )
    v_sev = np.asarray(v_sev)
    return v_sev


def test_the_variants_own_derivative_is_first_order_consistent_blind(variant_root: str) -> None:
    """The variant's own derivative is first-order consistent with its forward on the blind probe.

    Args:
        variant_root: The bundle with the variant selected.
    """
    from jaxmali.solver.fo.head import FOBackend

    h0, d, v_an, v_fd, M, frac_keep = _blind(variant_root)

    # the negative control, the pre-factory defect reconstructed: sever both variant chains by
    # scoring the hard-chain tangent (keep and weight captured as constants) against the
    # variant's own FD. It must be orders worse, or this row cannot fail on the severance it
    # exists to catch.
    be2 = FOBackend(variant_root)
    try:
        dF, u_star, fg, keep = _severed_jvp(be2, h0, d)
        v_sev = _severed_velocity(be2, dF, u_star, fg, keep)
    finally:
        be2.close()
    M_sev = float(np.linalg.norm(v_fd - v_sev) / np.linalg.norm(v_fd))

    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_variant_blind_consistency.npz"),
        v_an=v_an,
        v_fd=v_fd,
        v_severed=v_sev,
        M=np.array([M]),
        M_severed=np.array([M_sev]),
    )
    print(
        f"\nvariant blind consistency [{_BUNDLE}]: M = {M:.6f} (band {_M_BLIND_MAX}), "
        f"severed-chain NC M = {M_sev:.6f}; {frac_keep} fractional keep entries, 0 flips"
    )
    assert M_sev > 10.0 * _M_BLIND_MAX, (
        f"the severed-chain NC reads only {M_sev:.4f} — the probe cannot see the "
        "severance this row exists to catch (the pre-factory defect read 0.94)"
    )
    assert M <= _M_BLIND_MAX, (
        f"the variant's own AD-vs-FD on a NO-FLIP probe reads {M:.6f} — a severed "
        "chain in a derivative path (the factory's failure mode), not a staircase. "
        "Enumerate the closure builders before banding anything"
    )
