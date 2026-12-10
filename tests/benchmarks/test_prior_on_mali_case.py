"""The driver's prior and the premise of the regularizer's ×3, on MALI's humboldt case.

0 solves. The fixture is the humboldt-3km template, COMPASS's ``landice/humboldt`` case as MALI runs
it: Albany's power-law friction at exponent 1/3 under a hydrostatic effective pressure, Glen's n = 3
and a temperature-based rate factor, with the case's observed surface velocity on its grid. Both
mechanisms act on it: the effective pressure spans three orders of magnitude over the iced cells, so
the converted friction is not uniform, and the column rate factor varies with the case's
temperature, so the converted stiffness is not either.

- The premise (`inversion.CONTROL_GAMMA_SCALE`): our controls ``log10 μ`` and ``log10 s`` deviate
  as the paper's ``log10 C`` and ``log10 A`` divided by 3 only where the deck's friction is Albany's
  power law in μ, Glen's n is 3 and, for the controls to be the paper's own variables, the friction
  exponent is the paper's 1/3. Read through the solver's own reader
  (`solver.fo.assembly.grid_params`) and the deck's structure (`core.config.deck_leaves`).
- The prior (`inversion.regularization.case_converted_prior`): Priors1 carried into the case's
  laws. Per cell, the converted μ at the case's own effective pressure and the deck's exponent
  gives Priors1's basal stress at the observed speed, and the converted stiffness under the deck's
  Glen's n gives Priors1's rate factor.

The grid carries the observed velocity without the per-component errors the driver's reader asks
for, so the fixture's copy adds them from the grid's own uncertainty; the prior reads only the
speed. Each control is a deck, a namelist or the driver's source changed in a copy, its edit
asserted to have landed, and read red.

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
"""

import os
import re
import shutil

import numpy as np
import pytest
from netCDF4 import Dataset

from jaxmali.core.config import deck_leaves
from jaxmali.inversion import (
    CONTROL_GAMMA_SCALE,
    conversion_effective_pressure,
    nearest_fill,
    surface_velocity_observations_from_grid,
)
from jaxmali.inversion.regularization import case_converted_prior
from jaxmali.mesh.io import initial_thickness_from_grid
from jaxmali.parameterizations.extent import bed_topography_from_grid
from jaxmali.reference import resolve
from jaxmali.solver.fo.assembly import grid_params

_FRICTION = "Problem.LandIce BCs.BC 0.Basal Friction Coefficient."
_CASE_FILES = ("albany_input.yaml", "namelist.landice", "streams.landice", "landice_grid.nc")
#: the reference rate factor the driver passes, which a case in another model's laws does not read
_A_REF = 3.1709792e-24 * 3.1536e16


def _template() -> str:
    """The humboldt-3km template's directory; skips where it is not staged.

    Returns:
        The directory.
    """
    case = resolve("humboldt-3km")
    if case is None:
        pytest.skip("the humboldt-3km template is not staged")
    return case


def _case(out: str, edits: "dict[str, tuple[str, str]] | None" = None) -> str:
    """A copy of the case whose grid carries the observed velocity's errors, its files edited.

    Args:
        out: The directory to write.
        edits: Per file, a pattern and its replacement, each asserted to land; or None.

    Returns:
        The case's directory.
    """
    src = _template()
    os.makedirs(out, exist_ok=True)
    for name in _CASE_FILES:
        shutil.copy(os.path.join(src, name), os.path.join(out, name))
    with Dataset(os.path.join(out, "landice_grid.nc"), "a") as g:
        sigma = np.asarray(g["observedSurfaceVelocityUncertainty"][0, :], float)
        for name, data in (
            ("observedSurfaceVelocityErrorX", sigma),
            ("observedSurfaceVelocityErrorY", sigma),
            ("observedVelocityValid", np.ones_like(sigma)),
        ):
            g.createVariable(name, "f8", ("Time", "nCells"))[0, :] = data
    for name, (pattern, new) in (edits or {}).items():
        path = os.path.join(out, name)
        text = open(path).read()
        changed = re.sub(pattern, new, text)
        assert changed != text, f"the edit of {name} did not land"
        open(path, "w").write(changed)
    return out


def _premise_defects(case: str) -> list:
    """Where a case's laws depart from the premise of the regularizer's ×3.

    Args:
        case: The case's directory.

    Returns:
        The departures, empty where the premise holds.
    """
    params, _ = grid_params(case)
    law = deck_leaves(os.path.join(case, "albany_input.yaml")).get(_FRICTION + "Type")
    out = []
    if law != "Power Law":
        out.append(f"the basal friction is {law!r}, not Albany's power law in μ")
    n = float(params["n_glen"])
    if n != CONTROL_GAMMA_SCALE:
        out.append(f"Glen's n = {n!r} is not the identity's {CONTROL_GAMMA_SCALE}")
    p = float(params["basal_power"])
    # the deck writes 1/3 to twelve digits
    if abs(p * CONTROL_GAMMA_SCALE - 1.0) > 1e-9:
        out.append(f"the friction exponent {p!r} is not the paper's 1/{CONTROL_GAMMA_SCALE}")
    return out


def _prior_misses(case: str) -> dict:
    """The driver's prior on a case against Priors1's stress and rate factor, per cell.

    Args:
        case: The case's directory.

    Returns:
        Each clause's largest relative departure, and the fields the clauses read.
    """
    grid = os.path.join(case, "landice_grid.nc")
    params, _ = grid_params(case)
    pr = case_converted_prior(case, grid, _A_REF)
    with Dataset(grid) as g:
        xy = np.column_stack([g["xCell"][:], g["yCell"][:]]).astype(float)
    n_kpa = np.asarray(
        conversion_effective_pressure(
            params, initial_thickness_from_grid(grid), bed_topography_from_grid(grid), xy
        ),
        float,
    )
    snap = surface_velocity_observations_from_grid(grid)
    spd = np.hypot(snap["u_obs"], snap["v_obs"])
    ok = np.asarray(snap["valid"], bool) & np.isfinite(spd) & (spd > 0.0)
    speed = nearest_fill(xy, np.where(ok, spd, 0.0), ok)
    prior = pr["prior"]
    mu = np.broadcast_to(np.asarray(prior["mu_friction"], float), speed.shape)
    s = np.broadcast_to(np.asarray(prior["stiffness_factor"], float), speed.shape)
    tau = 1000.0 * mu * n_kpa * speed ** float(params["basal_power"])
    a_eff = np.asarray(pr["a_ref"], float) * s ** (-float(params["n_glen"]))
    return {
        "stress": float(np.max(np.abs(tau / (prior["beta2"] * speed ** (1.0 / 3.0)) - 1.0))),
        "rate factor": float(np.max(np.abs(a_eff / prior["a_prior"] - 1.0))),
        "n_kpa": n_kpa,
        "log10_mu": np.asarray(pr["log10_mu"]),
        "log10_s": np.asarray(pr["log10_s"]),
        "meta": pr["meta"],
    }


def test_the_x3_premise_holds_on_the_mali_case_and_each_departure_reads_red(
    tmp_path: "os.PathLike[str]",
) -> None:
    """Check the deck's laws are the ×3's premise, and each departure, in a copy, reads red.

    Args:
        tmp_path: The row's scratch directory.
    """
    case = _case(os.path.join(tmp_path, "case"))
    assert _premise_defects(case) == []
    controls = {
        "glen": (
            "namelist.landice",
            r"config_flowLawExponent = 3\.0",
            "config_flowLawExponent = 4.0",
        ),
        "exponent": ("albany_input.yaml", r"Power Exponent: [-+0-9.eE]+", "Power Exponent: 1.0"),
        "law": ("albany_input.yaml", r"Type: Power Law", "Type: Regularized Coulomb"),
    }
    red = {}
    for name, (f, pattern, new) in controls.items():
        red[name] = _premise_defects(_case(os.path.join(tmp_path, name), {f: (pattern, new)}))
    print(f"\nthe premise's controls: {red}")
    assert "Glen's n" in " ".join(red["glen"]), red
    assert "friction exponent" in " ".join(red["exponent"]), red
    assert "power law" in " ".join(red["law"]), red


def test_the_driver_prior_is_priors1_in_the_mali_case_laws(tmp_path: "os.PathLike[str]") -> None:
    """Check the driver's prior gives Priors1's stress and rate factor on every cell of the case.

    The mechanisms act: the case's effective pressure is hydrostatic and spans three orders of
    magnitude, and the converted controls are not uniform.

    Args:
        tmp_path: The row's scratch directory.
    """
    got = _prior_misses(_case(os.path.join(tmp_path, "case")))
    n_kpa = got["n_kpa"]
    print(
        f"\nthe prior on the case: stress {got['stress']:.3g}, rate factor {got['rate factor']:.3g}"
        f"; N p05/p95 {np.percentile(n_kpa, [5, 95])} kPa; {got['meta']}"
    )
    assert "effective_pressure=hydrostatic" in got["meta"], got["meta"]
    assert np.percentile(n_kpa, 95) > 100.0 * np.percentile(n_kpa, 5)
    assert np.ptp(got["log10_mu"]) > 1.0 and np.ptp(got["log10_s"]) > 0.05
    assert got["stress"] < 1e-12 and got["rate factor"] < 1e-12, got


@pytest.mark.parametrize("control", ["constant N in the driver", "Glen's n of 4 in the case"])
def test_the_prior_row_is_red_on_a_defect(
    tmp_path: "os.PathLike[str]", monkeypatch: pytest.MonkeyPatch, control: str
) -> None:
    """Check the prior's clauses read red on the driver given Albany's constant N, or n = 4.

    Args:
        tmp_path: The row's scratch directory.
        monkeypatch: Replaces the driver's effective pressure for the first control.
        control: The defect.
    """
    import jaxmali.inversion

    edit = {"namelist.landice": (r"config_flowLawExponent = 3\.0", "config_flowLawExponent = 4.0")}
    if control.startswith("constant N"):
        # the driver reads the effective pressure through the package at each call
        monkeypatch.setattr(jaxmali.inversion, "conversion_effective_pressure", lambda *a: 1.0)
        got = _prior_misses(_case(os.path.join(tmp_path, "case")))
        clause = "stress"
    else:
        got = _prior_misses(_case(os.path.join(tmp_path, "case"), edit))
        clause = "rate factor"
    print(f"\n{control}: stress {got['stress']:.3g}, rate factor {got['rate factor']:.3g}")
    assert got[clause] > 1e-3, got
