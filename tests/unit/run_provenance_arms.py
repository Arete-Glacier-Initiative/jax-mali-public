"""The run-provenance rows' arms (`test_run_provenance`, `test_run_launch_and_records`).

The run-config line's round trip and its one-key flip, the mapping of every error type that
carries a refusal, a refused trust-region trial's shrink, and the certify split's source check.
"""

import os
from collections.abc import Callable

import pytest


def assert_the_line_round_trips_and_a_flip_is_one_key(
    base: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Assert the derivative block, the line's round trip and refusal, and a default flip's diff.

    Args:
        base: The operator configuration resolved at the shipped defaults.
        monkeypatch: Sets the flipped default and the derivative-PC override.
    """
    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.runtime.records import (
        OPERATOR_CONFIGURATION_MARKER,
        configuration_diff,
        format_configuration_line,
        parse_configuration_line,
    )
    from jaxmali.solver.factory import operator_configuration
    from jaxmali.solver.fo.assembly import ELEM_BLOCK
    from jaxmali.solver.fo.solve import banked_block_kw

    walk = banked_block_kw().get("elem_block", ELEM_BLOCK)
    assert base["fo_derivative_elem_block"] == str(walk) == "32", base["fo_derivative_elem_block"]
    for k, spec in FO_SPELLINGS.items():
        assert base[k] in spec["values"], (k, base[k])
    # 2 — round trip, and the refusal
    line = format_configuration_line(OPERATOR_CONFIGURATION_MARKER, base)
    meta = "commit abc1234  x\n" + line + "\nrc=0\n"
    assert parse_configuration_line(meta, OPERATOR_CONFIGURATION_MARKER) == base
    marker = OPERATOR_CONFIGURATION_MARKER
    assert parse_configuration_line("commit abc1234\n", marker) is None
    with pytest.raises(ValueError, match="round-trip"):
        format_configuration_line("x:", {"k": "a value"})
    with pytest.raises(ValueError, match="round-trip"):
        format_configuration_line("x:", {"k": "a=b"})
    # 3 — the defect: one default flipped
    monkeypatch.setenv("JAXMALI_FO_STORE_INSTALL", "always")
    flipped = operator_configuration("primitive", derivative_pc="own")
    assert flipped["fo_store_install"] == "always", "the injection did not LAND"
    assert base["fo_store_install"] == "skip_when_held"
    assert format_configuration_line(OPERATOR_CONFIGURATION_MARKER, flipped) != line
    assert configuration_diff(base, flipped) == {"fo_store_install": ("skip_when_held", "always")}
    assert configuration_diff(base, base) == {}
    # 3b — the derivative PC is the backend's: the line records the value the context was built
    # with, handed in by the driver from `FOBackend.derivative_pc` — the environment does not move
    # it (the override reaches the backend, through the factory's one resolver, and the backend's
    # value is what is written), a flip of the argument is one key, and an undeclared value is
    # refused at write time
    monkeypatch.setenv("JAXMALI_FO_DERIVATIVE_PC", "shared")
    assert operator_configuration("primitive", derivative_pc="own") == flipped
    monkeypatch.delenv("JAXMALI_FO_DERIVATIVE_PC")
    shared = operator_configuration("primitive", derivative_pc="shared")
    assert configuration_diff(flipped, shared) == {
        "fo_derivative_preconditioner": ("own", "shared")
    }


def assert_every_carrier_of_a_refusal_is_mapped() -> None:
    """Assert every carrier of the served refusal is mapped; a narrower catch lets one escape."""
    import jax

    from jaxmali.inversion.walks import STATE_REFUSALS, materialised_or_refused

    carried = (
        "INTERNAL: CpuCallback error calling callback: Traceback (most recent call last):\n"
        '  File "solver/fo/head.py", line 1832, in solve\n'
        "RuntimeError: FO solve diverged: SNES reason -3 (the cold fallback — context rebuilt, "
        "guess zeroed — also diverged, so this state is genuinely unsolvable rather than badly "
        "seeded)"
    )

    def raises(exc: Exception) -> Callable[[], None]:
        def call() -> None:
            raise exc

        return call

    for carrier in (ValueError, RuntimeError, jax.errors.JaxRuntimeError):
        out, why = materialised_or_refused(raises(carrier(carried)))
        assert out is None and why == "FO solve diverged", (carrier, why)
        with pytest.raises(carrier, match="a defect"):
            materialised_or_refused(raises(carrier("INTERNAL: a defect, not a state")))
    # Negative control: a catch of the runtime error alone lets the served carrier escape
    import inspect

    src = inspect.getsource(materialised_or_refused)
    assert "(jax.errors.JaxRuntimeError, ValueError, RuntimeError)" in src

    def prefix_catch(call: Callable[[], object]) -> tuple:
        try:
            return jax.block_until_ready(call()), None
        except jax.errors.JaxRuntimeError as exc:
            hit = [m for m in STATE_REFUSALS if m in str(exc)]
            if not hit:
                raise
            return None, hit[0]

    with pytest.raises(ValueError, match="FO solve diverged"):
        prefix_catch(raises(ValueError(carried)))


def assert_a_refused_trial_shrinks_the_region() -> None:
    """Assert a refused trial shrinks the trust region and the unmapped cost raises at it."""
    import math

    import jax.numpy as jnp

    from jaxmali.inversion.walks import materialised_or_refused
    from jaxmali.optimize import fit_newton_cg

    runs = os.environ.get("JAXMALI_RUNS_DIR", "")
    stager = os.path.join(runs, "perf-2y", "s297_stage_window_case2.py")
    if runs and os.path.exists(stager):
        assert 'np.load(POINT)["z"]' in open(stager).read()
    # 2
    target = jnp.array([3.0, 0.0])
    carried = (
        "INTERNAL: CpuCallback error calling callback: Traceback (most recent call last):\n"
        "RuntimeError: FO solve diverged: SNES reason -6 (the cold fallback — context rebuilt, "
        "guess zeroed — also diverged, so this state is genuinely unsolvable rather than badly "
        "seeded)"
    )
    seen: list = []

    def cost(z: jnp.ndarray) -> float:
        n = float(jnp.linalg.norm(z))
        seen.append(n)
        if n > 2.5:
            raise ValueError(carried)
        return float(0.5 * jnp.sum((z - target) ** 2))

    def vg(z: jnp.ndarray) -> tuple:
        return 0.5 * jnp.sum((z - target) ** 2), z - target

    def hvp(z: jnp.ndarray, v: jnp.ndarray) -> jnp.ndarray:
        return v

    def mapped(z: jnp.ndarray) -> float:
        out, why = materialised_or_refused(lambda: cost(z))
        return float("inf") if why is not None else out

    res = fit_newton_cg(
        vg,
        hvp,
        jnp.zeros(2),
        cost_fn=mapped,
        radius=4.0,
        max_iters=6,
        globalization="trust_region",
    )
    rows = [list(r) for r in res.inner]
    assert seen[0] == pytest.approx(3.0), seen
    assert rows[0][3] == 4.0 and rows[0][8] == -math.inf and rows[0][9] == 0.0, rows[0]
    assert rows[1][3] == 1.0 and rows[1][9] == 1.0, rows[1]
    refused = [r for r, n in zip(rows, seen) if n > 2.5]
    assert refused and all(r[9] == 0.0 for r in refused), rows
    assert float(res.cost) < float(res.cost0) and float(jnp.linalg.norm(res.controls)) <= 2.5
    # 3
    with pytest.raises(ValueError, match="FO solve diverged"):
        fit_newton_cg(
            vg,
            hvp,
            jnp.zeros(2),
            cost_fn=cost,
            radius=4.0,
            max_iters=6,
            globalization="trust_region",
        )


def certify_gn_split_holds(src: str) -> None:
    """Assert the driver's certify block reads the spec first and splits Gauss-Newton from Newton.

    Under Gauss-Newton the products are the line's own (its held linearization), and nothing
    linearizes the adaptive-dt map; the Newton branch keeps the linearization and the seed.

    Args:
        src: The driver's source.
    """
    import ast

    tree = ast.parse(src)
    ifs = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.If) and ast.unparse(n.test) == "certify_hessian"
    ]
    assert len(ifs) == 1, "no single `if certify_hessian:` block"
    blk = ifs[0]
    body = ast.unparse(blk)
    # the spec is read before the refusal, which admits gauss-newton for the split alone
    spec, refusal = (
        "_taylor = bool(_spec_c.get('taylor', True))",
        "if method != 'newton-cg' and (not _gn_c):",
    )
    assert spec in body and refusal in body, "the refusal does not read the spec's `taylor`"
    assert body.index(spec) < body.index(refusal), "the refusal is decided before the spec is read"
    assert "_gn_c = method == 'gauss-newton' and (not _taylor)" in body, body[:400]
    # under gauss-newton the products are the line's (`hvp`, its held linearization at its own
    # forward), the arm's product is the Gauss–Newton one, nothing linearizes the adaptive-dt map
    gn = [n for n in ast.walk(blk) if isinstance(n, ast.If) and ast.unparse(n.test) == "_gn_c"]
    assert len(gn) == 1, "no `if _gn_c:` branch"
    gsrc = "\n".join(ast.unparse(s) for s in gn[0].body)
    assert "_hv_c[_nm] = _hgn_c[_nm] = np.asarray(hvp(_zc, jnp.asarray(_v)))" in gsrc, gsrc
    assert "surface_and_seed" not in gsrc and "hessian_linearize" not in gsrc, gsrc
    esrc = "\n".join(ast.unparse(s) for s in gn[0].orelse)
    assert "hessian_linearize" in esrc and "surface_and_seed" in esrc, "the Newton branch moved"
    # no tangent and no observation walk beside the gauss-newton products: the bank holds them only
    # when computed
    assert "**({} if _u_c is None else {'u': _u_c})" in body
    assert "du=_du_c.get(_nm)" in body
