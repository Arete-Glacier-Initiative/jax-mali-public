"""The basal friction heat flux on MALI's own output (0 solves).

``basalFrictionFlux`` is MALI's ``li_basal_friction``, ``betaSolve · basalSpeed² · scyr`` on
grounded ice by the cell mask (``mpas_li_thermal.F:1754-1759``), and 0 elsewhere whatever the
traction.

The fixture is the production run's own restarts (``rst.2001-01-01.nc``, ``rst.2002-01-01.nc`` and
``rst.2003-01-01.nc``, written at the step's last velocity solve, so the thickness, ``betaSolve``,
``uReconstruct`` and ``cellMask`` they carry are the solve's): MALI's ``betaSolve`` is nonzero on
~2,200 cells whose ``basalFrictionFlux`` is 0 — Albany's margin neighbours on bare land and cells
Albany grounds while MALI's mask floats them — so the mask is visibly acting in MALI's output. The
row forms MALI's product from MALI's own fields (``basalSpeed`` as ``mpas_li_velocity.F:655`` forms
it) and applies this model's closure, ``friction.grounded_ice_friction_flux``, on the restart's
thickness and bed.

The pre-fix arm is the parent's composition (``_PARENT``): its FO thermal arm composes the velocity
cap and nothing after it (asserted from its own source), so the head's nodal product reaches the
state unmasked.
"""

import os
import pathlib

import numpy as np
import pytest

pytestmark = pytest.mark.fidelity

_REF = os.environ.get("JAXMALI_REFERENCE_DIR", "")
_CASE = os.path.join(_REF, "production", "hist_08")
#: the fix's parent: the FO thermal arm passed the head's friction product through unmasked
_PARENT = "54f32410"
#: the masked set is compared bitwise (0 against MALI's 0)
BAND_EXACT = 0.0
#: the pre-fix arm leaves MALI's product on the masked cells: up to ~47 W m^-2 on the production run
_PRE_FIX_FLUX = 1.0
#: descriptive where the flux is kept: the product formed from MALI's fields in MALI's order
BAND_KEPT = 1.0e-12


def _rst(name: str) -> dict[str, np.ndarray]:
    from netCDF4 import Dataset

    names = (
        "basalFrictionFlux",
        "betaSolve",
        "uReconstructX",
        "uReconstructY",
        "thickness",
        "bedTopography",
        "cellMask",
    )
    with Dataset(os.path.join(_CASE, "output", name)) as d:
        d.set_auto_mask(False)
        return {n: np.asarray(d[n][0]) for n in names}


def _parent_factory() -> str:

    return (
        pathlib.Path(__file__).resolve().parents[1]
        / "baselines"
        / "banked"
        / "pre_fix"
        / _PARENT
        / "src/jaxmali/solver/factory.py.txt"
    ).read_text()


def test_basalFrictionFlux_is_MALIs_on_MALIs_restarts_GROUNDED_ICE_only() -> None:
    """The closure gives MALI's flux on MALI's restarts: 0 off grounded ice, the product on it.

    The pre-fix arm, which leaves MALI's product on the masked cells, must read otherwise.
    """
    if not _REF or not os.path.exists(os.path.join(_CASE, "output", "rst.2001-01-01.nc")):
        pytest.skip("JAXMALI_REFERENCE_DIR not set, or no hist_08 case there")
    import jax

    jax.config.update("jax_enable_x64", True)
    from jaxmali.core.config import case_config_from_template
    from jaxmali.parameterizations.friction import grounded_ice_friction_flux
    from jaxmali.solver.mali import fields

    cfg = case_config_from_template(_CASE)
    rho = dict(rho_ice=cfg.rho_ice, rho_ocean=cfg.rho_ocean, sea_level=cfg.sea_level)
    # the pre-fix arm: the parent's FO thermal arm applies no friction rule after the cap
    parent = _parent_factory()
    assert "limited_velocity_process(vel, _fast_ice_limit(" in parent
    assert "grounded_friction" not in parent and "grounded_ice_friction_flux" not in parent
    report = {}
    for year in ("rst.2001-01-01.nc", "rst.2002-01-01.nc", "rst.2003-01-01.nc"):
        r = _rst(year)
        ub = np.hypot(
            r["uReconstructX"][:, -1], r["uReconstructY"][:, -1]
        )  # mpas_li_velocity.F:655
        product = r["betaSolve"] * ub**2 * fields.SCYR
        mali = r["basalFrictionFlux"]
        ours = np.asarray(
            grounded_ice_friction_flux(product, r["thickness"], r["bedTopography"], **rho)
        )
        pre = product
        # MALI's mask and the closure's agree on every cell (li_mask_is_grounded_ice)
        m = r["cellMask"].astype(np.int64)
        grounded_mask = ((m & 32) != 0) & ((m & 4) == 0)
        masked = (product != 0) & (mali == 0)
        kept = mali != 0
        report[year] = {
            "masked_cells": int(masked.sum()),
            "ours_on_masked": float(np.abs(ours[masked] - mali[masked]).max()),
            "pre_fix_on_masked": float(np.abs(pre[masked] - mali[masked]).max()),
            "kept_rel": float((np.abs(ours[kept] - mali[kept]) / np.abs(mali[kept])).max()),
            "mask_disagree": int(((ours != 0) != grounded_mask & (product != 0)).sum()),
        }
    print("basalFrictionFlux on MALI's restarts:", report)
    for year, rep in report.items():
        assert rep["masked_cells"] > 1000, (year, rep)
        assert rep["mask_disagree"] == 0, (year, rep)
        assert rep["ours_on_masked"] <= BAND_EXACT, (year, rep)
        assert rep["kept_rel"] <= BAND_KEPT, (year, rep)
        assert rep["pre_fix_on_masked"] > _PRE_FIX_FLUX, (year, rep)
