"""FO's basal traction coefficient against MALI's own ``betaSolve``, on the production AIS mesh.

The gate on the constant effective pressure.

The oracle is external and it is free (one element the implementation does not supply): MALI's
reference run writes ``betaSolve`` into ``output_state_2000.nc``, and record 0 is the t = 0 startup
write, MALI's own geometry and MALI's own converged velocity at the same instant. So the comparison
needs no container, no solve and no bank: FO evaluates the same law on the same state and the two
numbers must agree.

Why it is on the production case and nowhere else, physically: ``betaSolve = mu * N * |u|^(p-1)``,
and the constant branch's units act entirely in N. The production case is the only staged deck
declaring ``Effective Pressure Type: Constant`` (every other is ``Field``, ``Hydrostatic``, or
absent), so it is the only fixture on which the constant branch is reachable at all.

``beta_FO / beta_MALI`` is 1 to round-off and flat in speed, so a scalar error in N (its units, a
factor of 1000) shows on every cell alike.

The cells that do not agree are a finding, not a filter: they are the grounding line, grounded and
floating alike, against an agreeing set that is grounded, and an order of magnitude closer to the
flotation threshold. The band is asserted by size and by membership below, so it cannot silently
grow. This row compares the raw law, while the residual applies ``_glp_grounded_factor`` on top, so
a GL cell is the one place the two conventions can legitimately differ, and whether they should is
open.
"""

import os
import types
from typing import cast

import numpy as np
import pytest

pytestmark = pytest.mark.benchmark

#: Cells whose |ratio - 1| may exceed this are counted, never excused silently.
_TIGHT = 1.0e-9
#: The grounding-line band's ceiling: asserted, not a description.
_MAX_BAND_CELLS = 20


@pytest.fixture(scope="module")
def _hist08() -> tuple[str, str]:
    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if ref is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set — the production template is not staged")
    d = os.path.join(ref, "production", "hist_08")
    out = os.path.join(d, "output", "output_state_2000.nc")
    if not os.path.isfile(out):
        pytest.skip(f"hist_08 reference output not staged at {out}")
    return d, out


def _startup(_hist08: tuple[str, str]) -> types.SimpleNamespace:
    """MALI's startup record of the production case, and FO's grid at its state under MALI's modes.

    Args:
        _hist08: The production case's directory and its reference output.

    Returns:
        MALI's ``betaSolve`` and reconstructed velocity at record 0, and FO's static configuration,
        grid, fields and FEM grid at its thickness.
    """
    import netCDF4

    from jaxmali.core.constants import SECONDS_PER_YEAR as _SPY
    from jaxmali.reference import named_config_modes
    from jaxmali.solver.fo.assembly import apply_fo_modes, fo_grid_at_state, fo_static

    template, out_path = _hist08
    with netCDF4.Dataset(out_path) as ds:
        thickness = np.asarray(ds["thickness"][0])
        beta_mali = np.asarray(ds["betaSolve"][0])
        urx = np.asarray(ds["uReconstructX"][0]) * _SPY
        ury = np.asarray(ds["uReconstructY"][0]) * _SPY

    # `mali` explicitly: the production case carries no `namelist.jaxmali`, so an unselected run
    # resolves to the resolver defaults and would compare a different model.
    static = apply_fo_modes(fo_static(template), named_config_modes("mali"))
    grid, fields, fg = cast(
        "tuple",
        fo_grid_at_state(static, thickness=thickness, dyn_extent_width=static.dyn_extent_width),
    )
    assert grid.n_eff_type == "constant", (
        f"hist_08's deck declares 'Effective Pressure Type: Constant' and FO resolved "
        f"{grid.n_eff_type!r} — the branch this row exists for is not being taken"
    )
    return types.SimpleNamespace(
        beta_mali=beta_mali, urx=urx, ury=ury, static=static, grid=grid, fields=fields, fg=fg
    )


def _fo_beta(
    startup: types.SimpleNamespace,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """FO's basal traction coefficient at MALI's startup velocity, at the basal nodes.

    Args:
        startup: MALI's startup record and FO's grid at its state.

    Returns:
        The nodes' cells, thickness and bed, the squared speed, and FO's coefficient in Pa.
    """
    import jax.numpy as jnp

    from jaxmali.parameterizations import friction as _friction
    from jaxmali.solver.fo.assembly import ALBANY_STRESS_UNIT_PA, fo_file_velocity

    u = fo_file_velocity(startup.static, startup.fg, urx=startup.urx, ury=startup.ury)
    nb = np.where(np.asarray(startup.fg.node_level) == 0)[0]  # basal nodes = MPAS cell centres
    cell = np.asarray(startup.fg.node_cell)[nb]
    h_b, b_b = np.asarray(startup.fields["thickness"])[nb], np.asarray(startup.fields["bed"])[nb]
    u_sq = u[nb, 0] ** 2 + u[nb, 1] ** 2
    beta_fo = (
        np.asarray(
            _friction.power_law_beta(
                jnp.asarray(np.asarray(startup.fields["mu"])[nb]),
                jnp.asarray(np.asarray(startup.fields["n_eff"])[nb]),
                jnp.asarray(u_sq),
                power=startup.grid.basal_power,
                u_norm_reg=startup.grid.u_norm_reg,
            )
        )
        * ALBANY_STRESS_UNIT_PA  # FO's kernel is kPa-based; MALI's betaSolve is Pa
    )
    return cell, h_b, b_b, u_sq, beta_fo


def test_fo_beta_matches_malis_own_betaSolve_on_the_production_mesh(
    _hist08: tuple[str, str],
) -> None:
    """FO's beta matches MALI's own ``betaSolve`` on the production mesh.

    Args:
        _hist08: The production case's directory and its reference output.
    """
    import jax.numpy as jnp

    from jaxmali.parameterizations import extent as _extent

    startup = _startup(_hist08)
    cell, h_b, b_b, u_sq, beta_fo = _fo_beta(startup)

    bm = startup.beta_mali[cell]
    live = (bm > 0) & (beta_fo > 0)
    ratio = beta_fo[live] / bm[live]
    dev = np.abs(ratio - 1.0)
    off = dev > _TIGHT
    grounded = np.asarray(
        _extent.albany_grounded(
            jnp.asarray(h_b),
            jnp.asarray(b_b),
            rho_ice=startup.grid.rho_ice,
            rho_ocean=startup.grid.rho_ocean,
        )
    )[live]

    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(  # before the asserts
        os.path.join(art, "fo_beta_vs_mali_betaSolve_hist08.npz"),
        beta_fo=beta_fo,
        beta_mali=bm,
        cell=cell,
        u_sq=u_sq,
        live=live,
        grounded=grounded,
    )

    # coverage, asserted: a row that compared three cells could not have failed at
    # 1e-3 either, and the branch has to be reached on a real population.
    assert live.sum() > 40000, f"only {live.sum()} cells carry a positive beta on both sides"

    assert np.quantile(dev, 0.99) < 1.0e-12, (
        f"FO's beta disagrees with MALI's own betaSolve: median ratio "
        f"{np.median(ratio):.9e}, p99 |ratio-1| {np.quantile(dev, 0.99):.6e} over "
        f"{live.sum()} cells. A FLAT ratio is a scalar units error — 1.0e-03 was the "
        f"'Effective Pressure Type: Constant' branch installing the marshaled "
        f"field's 1/1000 instead of the deck's 1.0 kPa."
    )
    assert off.sum() <= _MAX_BAND_CELLS, (
        f"{off.sum()} cells exceed |ratio-1| = {_TIGHT:.0e}, above the recorded "
        f"grounding-line band of {_MAX_BAND_CELLS}"
    )
    # and the band is the grounding line, asserted rather than assumed — if these
    # cells stop straddling flotation, the disagreement has moved somewhere else
    # and the band no longer describes it.
    if off.sum():
        assert 0 < grounded[off].sum() < off.sum(), (
            "the disagreeing cells are no longer a mixed grounded/floating set: "
            f"{int(grounded[off].sum())} grounded of {off.sum()}"
        )
        phi = startup.grid.rho_ice * h_b + startup.grid.rho_ocean * b_b
        assert np.median(np.abs(phi[live][off])) < np.median(np.abs(phi[live][~off])), (
            "the disagreeing cells are no longer closer to flotation than the "
            "agreeing ones — the grounding-line explanation has stopped holding"
        )
