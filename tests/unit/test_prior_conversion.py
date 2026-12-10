"""The prior's conversion into the model's laws, held to the paper's at the hard limit.

Literal inputs, 0 solves: the conversion's hard limit, the basal stress at the observed speed under
the case's effective pressure, the x3 identity, and the grid a case declares for the conversion.

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
"""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_the_PRIOR_IN_PRODUCTIONs_LAWS_reduces_to_the_OLD_conversion_keeps_x3_identity() -> None:
    """Check the prior converted into production's laws reduces to the old one and keeps x3.

    **PRIORS1 carried into a model whose laws are not the paper's** (`fast`, literal inputs).
    Production slides at p = 0.2 over a temperature-based rate factor; Priors1 is uniform in the
    paper's p = 1/3 over a uniform B. `uniform_prior_controls(a_ref, power=, speed=)` matches the
    basal stress at the cell's observed speed and the column's integrated hardness
    (`column_rate_factor`):

    1. **The hard limit** — at ``power = 1/3`` over a uniform ``a_ref`` it is the old call bitwise;
    2. **The stress** — at p = 0.2, ``1000 μ u^p`` [Pa] equals the paper's ``β² u^(1/3)`` per cell;
    3. **The hardness** — ``s · A_col^(-1/3)`` equals the paper's ``A_prior^(-1/3)`` per cell, and
    the
       column rate factor is the depth mean of the hardness, by hand on a two-layer column (the
       pressure coefficient zero, so the layer temperatures are the law's input), a uniform column
       returning its own rate factor;
    4. **The ×3 identity** survives: eq. 7 on the paper's log10 C at γ equals ours on the converted
    log10 μ
       at 3γ, for a non-uniform prior converted by the same rule;
    5. ``nearest_fill`` fills from the nearest valid cell and refuses an empty set.

    Negative control, the injection asserted: the speed's exponent sign-flipped in a copy of
    `uniform_prior_controls` fails clause 2.
    """
    import numpy as np

    from jaxmali.inversion import uniform_prior_controls

    _assert_the_hard_limit()

    # 2. the stress at the observed speed
    speed = np.array([0.5, 3.0, 40.0, 700.0, 4000.0])  # m/a
    a_cell = np.array([1.0e-8, 2.5e-8, 6.0e-8, 1.2e-7, 3.0e-7])  # kPa^-3 a^-1
    pr = uniform_prior_controls(a_cell, power=0.2, speed=speed)
    tau_ours = 1000.0 * pr["mu_friction"] * speed**0.2
    tau_prior_law = pr["beta2"] * speed ** (1.0 / 3.0)
    assert np.allclose(tau_ours, tau_prior_law, rtol=1e-13, atol=0.0), tau_ours / tau_prior_law
    with pytest.raises(ValueError, match="observed speed"):
        uniform_prior_controls(a_cell, power=0.2)

    _assert_the_hardness_and_the_column_law(pr, a_cell)

    _assert_the_x3_identity(a_cell)

    _assert_the_fill()

    _assert_the_flipped_exponent_fails_the_stress(a_cell, speed, tau_prior_law)


def _assert_the_hard_limit() -> None:
    """Check the conversion at the paper's p over a uniform rate factor is the old call, bitwise."""
    import numpy as np

    from jaxmali.inversion import uniform_prior_controls

    # 1. the hard limit
    old = uniform_prior_controls(2.5e-8)
    new = uniform_prior_controls(np.full(5, 2.5e-8), power=1.0 / 3.0)
    assert old["mu_friction"] == new["mu_friction"] == 19952.6 / 1000.0
    assert np.array_equal(new["stiffness_factor"], np.full(5, old["stiffness_factor"]))
    assert np.array_equal(new["log10_s"], np.full(5, old["log10_s"]))


def _assert_the_hardness_and_the_column_law(pr: dict, a_cell: np.ndarray) -> None:
    """Check the converted hardness per cell, and the column rate factor by hand.

    Args:
        pr: The converted prior.
        a_cell: The cells' rate factors.
    """
    import numpy as np

    from jaxmali.inversion import column_rate_factor
    from jaxmali.parameterizations.rheology import paterson_budd_flow_rate_albany

    # 3. the hardness, per cell, and the column law by hand
    assert np.allclose(
        pr["stiffness_factor"] * a_cell ** (-1.0 / 3.0), pr["a_prior"] ** (-1.0 / 3.0), rtol=1e-13
    )
    t = np.array([[250.0, 268.0], [260.0, 260.0]])  # (cells, levels), top-first
    f = np.array([0.4, 0.6])
    col = column_rate_factor(
        t,
        np.array([900.0, 300.0]),
        f,
        n=3.0,
        clausius=0.0,
        rho_ice=910.0,
        gravity=9.8,
        melting_t=273.15,
    )
    ak = np.asarray(paterson_budd_flow_rate_albany(cast("jax.Array", t)), float)
    want = (0.4 * ak[:, 0] ** (-1 / 3) + 0.6 * ak[:, 1] ** (-1 / 3)) ** -3
    assert np.allclose(col, want, rtol=1e-13) and np.isclose(col[1], ak[1, 0], rtol=1e-13)
    assert np.isnan(
        column_rate_factor(
            t,
            np.array([0.0, 1.0]),
            f,
            n=3.0,
            clausius=0.0,
            rho_ice=910.0,
            gravity=9.8,
            melting_t=273.15,
        )[0]
    )


def _assert_the_x3_identity(a_cell: np.ndarray) -> None:
    """Check eq. 7 on the paper's log10 C at γ equals ours on the converted log10 μ at 3γ.

    Args:
        a_cell: The cells' rate factors.
    """
    import numpy as np

    from jaxmali.inversion import CONTROL_GAMMA_SCALE, tikhonov_terms, uniform_prior_controls

    # 4. the x3 identity on a non-uniform converted prior
    rng = np.random.default_rng(298)
    n = 300
    area = jnp.asarray(rng.uniform(1.0e6, 4.0e8, n))
    u = rng.uniform(1.0, 3000.0, n)
    c, c_prior = 10.0 ** rng.uniform(-6.0, 1.0, n), np.full(n, (19952.6 / 1000.0) ** -3)
    log_mu = np.log10(c ** (-1.0 / 3.0) * u ** (1.0 / 3.0 - 0.2))  # the same rule, at C
    log_mu_prior = np.asarray(uniform_prior_controls(a_cell[:1], power=0.2, speed=u)["log10_mu"])

    def energy(q: jax.Array) -> jax.Array:
        return jnp.sum(jnp.square(jnp.diff(q)))

    prior_law = tikhonov_terms(
        jnp.log10(c), jnp.log10(c_prior), cell_area=area, slope_energy=energy
    )
    ours = tikhonov_terms(
        jnp.asarray(log_mu),
        jnp.asarray(log_mu_prior),
        cell_area=area,
        slope_energy=energy,
        gamma_s=1.0e4 * CONTROL_GAMMA_SCALE,
        gamma_a=1.0 * CONTROL_GAMMA_SCALE,
    )
    for got, w in zip(ours, prior_law):
        assert abs(float(got) - float(w)) <= 1e-9 * abs(float(w)), (got, w)


def _assert_the_fill() -> None:
    """Check `nearest_fill` fills from the nearest valid cell and refuses an empty set."""
    import numpy as np

    from jaxmali.inversion import nearest_fill

    # 5. the fill
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [9.0, 0.0]])
    out = nearest_fill(xy, np.array([7.0, 0.0, 0.0, 3.0]), np.array([True, False, False, True]))
    assert out.tolist() == [7.0, 7.0, 3.0, 3.0]
    with pytest.raises(ValueError):
        nearest_fill(xy, np.zeros(4), np.zeros(4, bool))


def _assert_the_flipped_exponent_fails_the_stress(
    a_cell: np.ndarray, speed: np.ndarray, tau_prior_law: np.ndarray
) -> None:
    """Check a copy of the conversion with the speed's exponent sign-flipped fails clause 2.

    Args:
        a_cell: The cells' rate factors.
        speed: The observed speeds.
        tau_prior_law: The prior law's basal stress.
    """
    import inspect
    import textwrap

    import numpy as np

    from jaxmali.inversion import observations as obs

    # Negative control: the exponent sign-flipped in a copy of the function
    src = textwrap.dedent(inspect.getsource(obs.uniform_prior_controls))
    bad = src.replace("u ** (1.0 / 3.0 - float(power))", "u ** (float(power) - 1.0 / 3.0)")
    assert bad != src, "the injection did not land"
    ns = dict(vars(obs))
    exec(compile(bad, "<nc>", "exec"), ns)
    pr_bad = ns["uniform_prior_controls"](a_cell, power=0.2, speed=speed)
    assert not np.allclose(1000.0 * pr_bad["mu_friction"] * speed**0.2, tau_prior_law, rtol=1e-6), (
        "the negative control did not fire"
    )


def test_the_CONVERSION_matches_the_basal_stress_at_the_CASEs_OWN_effective_pressure() -> None:
    """Check the prior's conversion matches the basal stress at the case's own N.

    **The prior's conversion reads the case's N** (`fast`, literal inputs). Albany's friction is
    ``τ_b = μ N |u|^p``, so `uniform_prior_controls` matches the basal stress at the observed speed
    under the deck's `Effective Pressure Type`. At a fixed 1 kPa a ``Hydrostatic`` deck would
    mis-scale the prior's μ and the regularizer's β² by the cell's N (every staged deck is
    ``Constant`` at 1 kPa).

    1. **The hard limit**: at the deck's constant 1 kPa the call is the N-free one bitwise: μ, log10
       μ and the factor (``speed^(p − 1/3)``, ``ua_mu_scale``);
    2. **The N**: `conversion_effective_pressure`: the deck's scalar for ``constant`` / ``field``;
       Albany's ``g (ρ_i H − max(−ρ_w b, 0)) / 1000`` kPa at MALI's gravity for ``hydrostatic``, a
       floating cell and a cell at flotation taking the nearest positive cell's N;
    3. **The stress**: ``1000 μ N u^p = β² u^(1/3)`` per cell under the hydrostatic N, and
       ``β² = 1000 μ · ua_mu_scale``, the regularizer's variable;
    4. the refusals: an unknown N type, a non-positive N, the paper's laws at another N;
    5. the driver passes the law's N and takes the returned factor (`case_converted_prior`'s
    source).

    Negative controls, each injection asserted landed, in copies of the functions: μ not divided by
    N fails clause 3's stress; the factor not multiplied by N fails its β²; the fill dropped fails
    clause 2.
    """
    import inspect
    import textwrap

    from jaxmali.core.constants import GRAVITY
    from jaxmali.inversion import conversion_effective_pressure, uniform_prior_controls
    from jaxmali.inversion import observations as obs

    speed = np.array([0.5, 3.0, 40.0, 700.0, 4000.0])
    a_cell = np.array([1.0e-8, 2.5e-8, 6.0e-8, 1.2e-7, 3.0e-7])
    p = 0.2
    law_c = _assert_the_constant_n_is_the_n_free_call(a_cell, p, speed)

    # 2. the hydrostatic N: grounded on land, grounded marine, at flotation, afloat
    law_h = {**law_c, "n_eff_type": "hydrostatic"}
    h = np.array([1500.0, 1200.0, 1028.0 * 400.0 / 910.0, 300.0, 900.0])
    b = np.array([200.0, -300.0, -400.0, -800.0, -100.0])
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0], [31.0, 0.0], [40.0, 0.0]])
    n_h = cast("np.ndarray", conversion_effective_pressure(law_h, h, b, xy))
    want = GRAVITY * (910.0 * h - np.maximum(-1028.0 * b, 0.0)) / 1000.0
    pos = want > 1e-9
    assert pos.tolist() == [True, True, False, False, True]
    assert np.allclose(n_h[pos], want[pos], rtol=1e-14, atol=0.0)
    assert n_h[2] == n_h[1] and n_h[3] == n_h[4], "a cell without N takes the nearest positive N"

    # 3. the stress at the observed speed, at the cell's N, and the regularizer's variable
    pr = uniform_prior_controls(a_cell, power=p, speed=speed, effective_pressure=n_h)
    tau = 1000.0 * pr["mu_friction"] * n_h * speed**p
    assert np.allclose(tau, pr["beta2"] * speed ** (1.0 / 3.0), rtol=1e-13, atol=0.0)
    assert np.allclose(pr["beta2"], 1000.0 * pr["mu_friction"] * pr["ua_mu_scale"], rtol=1e-13)

    # 4. the refusals
    with pytest.raises(ValueError, match="no conversion"):
        conversion_effective_pressure({**law_c, "n_eff_type": "ocean"}, h, b, xy)
    with pytest.raises(ValueError, match="finite and positive"):
        uniform_prior_controls(a_cell, power=p, speed=speed, effective_pressure=np.zeros(5))
    with pytest.raises(ValueError, match="the paper's laws"):
        uniform_prior_controls(2.5e-8, effective_pressure=2.0)
    assert uniform_prior_controls(2.5e-8, effective_pressure=1.0) == uniform_prior_controls(2.5e-8)

    _assert_the_driver_converts_at_the_laws_n()

    # Negative controls
    def patched(fn: Callable, old_s: str, new_s: str) -> Callable:
        src = textwrap.dedent(inspect.getsource(fn))
        bad = src.replace(old_s, new_s)
        assert bad != src, f"the injection did not land: {old_s!r}"
        ns = dict(vars(obs))
        exec(compile(bad, "<nc>", "exec"), ns)
        return ns[fn.__name__]

    bad = patched(obs.uniform_prior_controls, "mu = mu / nk", "mu = mu")(
        a_cell, power=p, speed=speed, effective_pressure=n_h
    )
    assert not np.allclose(
        1000.0 * bad["mu_friction"] * n_h * speed**p, bad["beta2"] * speed ** (1.0 / 3.0), rtol=1e-6
    ), "NC 1 did not fire"
    bad = patched(obs.uniform_prior_controls, "scale = scale * nk", "scale = scale")(
        a_cell, power=p, speed=speed, effective_pressure=n_h
    )
    assert not np.allclose(
        bad["beta2"], 1000.0 * bad["mu_friction"] * bad["ua_mu_scale"], rtol=1e-6
    ), "NC 2 did not fire"
    n_bad = patched(
        obs.conversion_effective_pressure, "return nearest_fill(xy, n, n > 0.0)", "return n"
    )(law_h, h, b, xy)
    assert not (n_bad[2] == n_bad[1] and n_bad[3] == n_bad[4]), "NC 3 did not fire"


def _assert_the_constant_n_is_the_n_free_call(
    a_cell: np.ndarray, p: float, speed: np.ndarray
) -> dict:
    """Check the conversion at the deck's constant 1 kPa is the N-free call, bitwise.

    Args:
        a_cell: The cells' rate factors.
        p: The friction power.
        speed: The observed speeds.

    Returns:
        The constant-N law.
    """
    from jaxmali.inversion import conversion_effective_pressure, uniform_prior_controls

    # 1. the hard limit, bitwise
    old = uniform_prior_controls(a_cell, power=p, speed=speed)
    law_c = {"n_eff_type": "constant", "n_eff_const": 1.0, "rho_ice": 910.0, "rho_ocean": 1028.0}
    n1 = conversion_effective_pressure(law_c, np.ones(5), np.zeros(5), np.zeros((5, 2)))
    assert n1 == 1.0 and np.ndim(n1) == 0
    new = uniform_prior_controls(a_cell, power=p, speed=speed, effective_pressure=n1)
    for k in ("mu_friction", "log10_mu", "stiffness_factor"):
        assert np.array_equal(old[k], new[k]), k
    assert np.array_equal(new["ua_mu_scale"], speed ** (p - 1.0 / 3.0))
    assert (
        conversion_effective_pressure(
            {**law_c, "n_eff_type": "field", "n_eff_const": 1e-3},
            np.ones(5),
            np.zeros(5),
            np.zeros((5, 2)),
        )
        == 1e-3
    )
    return law_c


def _assert_the_driver_converts_at_the_laws_n() -> None:
    """Check the driver imports `case_converted_prior`, which passes the law's N."""
    import pathlib

    # 5. the driver's prior, `case_converted_prior`: in `inversion/regularization.py`, and the
    # driver    imports it from there
    root = pathlib.Path(__file__).parents[2]
    assert (
        "from jaxmali.inversion.regularization import ("
        in (root / "examples" / "run_case.py").read_text()
        + "\n"
        + (root / "src" / "jaxmali" / "inversion" / "run.py").read_text()
        + "\n"
        + (root / "src" / "jaxmali" / "runtime" / "run.py").read_text()
    )
    drv = (root / "src" / "jaxmali" / "inversion" / "regularization.py").read_text()
    for needle in (
        "n_kpa = conversion_effective_pressure(\n"
        "        law, initial_thickness_from_grid(grid_path)",
        "uniform_prior_controls(a_col, power=p, speed=speed, effective_pressure=n_kpa)",
        '"ua_mu_scale": prior["ua_mu_scale"],',
    ):
        assert drv.count(needle) == 1, needle


def test_a_case_DECLARES_its_PRIOR_CONVERSION_GRID_and_undeclared_it_reads_its_OWN(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check a case declares its prior's conversion grid, and undeclared reads its own.

    Priors1 matches the basal stress at the observed speed, so a case whose start is not the
    observed state (a spun-up start) declares the grid its conversion reads
    (`regularization.PRIOR_CONVERSION_GRID_FILE`, a link in the case to a grid on the same mesh). On
    a spun-up start the case's own grid can move the conversion's factor by over 10x near the
    grounding line.

    The readers the conversion calls are replaced by recorders, so the row asserts which grid each
    one is handed (0 solves, no reference data):
    1. Undeclared: every reader gets the case's own grid, and the say/meta lines carry no note;
    2. DECLARED: every reader gets the declared grid, and the say/meta lines name it;
    3. a declared grid on another mesh is refused.

    Negative control, its injection asserted landed: the declaration's file name changed in a copy
    of the function, so the copy reads the case's grid with the file present, and clause 2 fails.

    Args:
        tmp_path: The directory the case and the grids are written in.
        monkeypatch: The fixture that replaces the conversion's readers with recorders.
    """
    import os

    from netCDF4 import Dataset

    import jaxmali.inversion as inv
    import jaxmali.mesh.io as mio
    import jaxmali.parameterizations.extent as ext
    import jaxmali.solver.fo.assembly as asm
    from jaxmali.inversion import regularization as reg

    n = 6
    xy = np.column_stack([np.arange(n) * 1.0e3, np.zeros(n)])

    def grid(path: Path, x: np.ndarray) -> str:
        with Dataset(path, "w") as g:
            g.createDimension("nCells", n)
            for k, v in (("xCell", x[:, 0]), ("yCell", x[:, 1])):
                g.createVariable(k, "f8", ("nCells",))[:] = v
        return str(path)

    case = tmp_path / "case"
    case.mkdir()
    own = grid(case / "landice_grid.nc", xy)
    obs_grid = grid(tmp_path / "observed_grid.nc", xy)
    other = grid(tmp_path / "other_mesh.nc", xy + 1.0)
    seen = []
    law = {
        "basal_power": 0.2,
        "flow_rate_type": "temperature",
        "n_eff_type": "hydrostatic",
        "rho_ice": 910.0,
        "rho_ocean": 1028.0,
    }
    monkeypatch.setattr(asm, "grid_params", lambda t: (law, None))

    def rec(name: str, value: object) -> Callable:
        def f(path: str, *a: object) -> object:
            seen.append((name, path))
            return value

        return f

    monkeypatch.setattr(mio, "initial_thickness_from_grid", rec("thickness", np.full(n, 900.0)))
    monkeypatch.setattr(ext, "bed_topography_from_grid", rec("bed", np.full(n, -100.0)))

    def rate(template: str, path: str) -> np.ndarray:
        seen.append(("rate", path))
        return np.full(n, 2.4e-8)

    monkeypatch.setattr(reg, "case_rate_factor", rate)
    monkeypatch.setattr(
        inv,
        "surface_velocity_observations_from_grid",
        rec("speed", {"u_obs": np.full(n, 100.0), "v_obs": np.zeros(n), "valid": np.ones(n, bool)}),
    )
    want = {"thickness", "bed", "rate", "speed"}

    # 1. undeclared: the case's own grid, no note
    r0 = reg.case_converted_prior(str(case), own, 2.4e-8)
    assert {k for k, _ in seen} == want and {g for _, g in seen} == {own}, seen
    assert "conversion_grid" not in r0["meta"] and "declared" not in r0["say"]

    # 2. declared: the declared grid, named
    seen.clear()
    os.symlink(obs_grid, case / reg.PRIOR_CONVERSION_GRID_FILE)
    declared = str(case / reg.PRIOR_CONVERSION_GRID_FILE)
    r1 = reg.case_converted_prior(str(case), own, 2.4e-8)
    assert {k for k, _ in seen} == want and {g for _, g in seen} == {declared}, seen
    assert (
        f"conversion_grid={os.path.realpath(obs_grid)}" in r1["meta"] and "(declared)" in r1["say"]
    )

    _assert_the_undeclared_copy_reads_the_cases_grid(case, own, seen)

    # 3. another mesh: refused
    os.remove(declared)
    os.symlink(other, declared)
    with pytest.raises(SystemExit, match="is not the case's mesh"):
        reg.case_converted_prior(str(case), own, 2.4e-8)


def _assert_the_undeclared_copy_reads_the_cases_grid(case: Path, own: str, seen: list) -> None:
    """Check a copy that does not read the declaration reads the case's grid.

    Args:
        case: The case directory, its declaration linked.
        own: The case's own grid.
        seen: The readers' record of their grids.
    """
    import inspect
    import textwrap

    from jaxmali.inversion import regularization as reg

    # Negative control: the declaration not read
    src = textwrap.dedent(inspect.getsource(reg.case_converted_prior))
    bad_src = src.replace(
        "os.path.join(template, PRIOR_CONVERSION_GRID_FILE)", 'os.path.join(template, "nc")'
    )
    assert bad_src != src, "the injection did not land"
    ns = dict(vars(reg))
    exec(compile(bad_src, "<nc>", "exec"), ns)
    seen.clear()
    ns["case_converted_prior"](str(case), own, 2.4e-8)
    assert {g for _, g in seen} == {own}, "NC did not fire: the copy still read the declared grid"
