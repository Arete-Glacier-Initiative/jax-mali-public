"""The conformance suite bound to the toy solver — unit tier, no container.

Every row from ``jaxmali.validation.conformance`` runs here in milliseconds, against the general
engine over the toy backend — one shared ``DiagnosticSolver``, two backends: the 'second solver
slots in' goal gate on the machinery itself, not on a parallel implementation.
"""

import pathlib
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import ArrayLike
from toy import toy_solver

from jaxmali.core.state import ModelState
from jaxmali.mesh.mesh import Mesh
from jaxmali.validation import conformance

if TYPE_CHECKING:
    from typing import Any


@pytest.fixture()
def harness(mesh: Mesh) -> conformance.ConformanceHarness:
    """The conformance harness over the toy solver on a dome.

    The solve, two gradient cases (friction and thickness), the toy's refusal, and two entry points
    for the order-independence row.

    Args:
        mesh: The synthetic planar mesh.

    Returns:
        The harness.
    """
    solver = toy_solver(mesh)
    rng = np.random.default_rng(8)
    r2 = (mesh.x_cell - jnp.mean(mesh.x_cell)) ** 2 + (mesh.y_cell - jnp.mean(mesh.y_cell)) ** 2
    h0 = 800.0 * jnp.exp(-r2 / (2 * (2000.0**2))) + 50.0
    mu0 = jnp.asarray(1.0 + 0.5 * rng.random(mesh.n_cells))
    cot = jnp.asarray(rng.standard_normal(mesh.n_edges))

    def u_at(h: ArrayLike, mu: ArrayLike) -> jax.Array:
        state = ModelState(H=cast("jax.Array", h), u_edge=jnp.zeros(mesh.n_edges))
        return solver.solve(mesh, state, {"muFriction": mu})

    def cost(h: ArrayLike, mu: ArrayLike) -> float:
        return float(jnp.vdot(cot, u_at(h, mu)))

    g_h, g_mu = jax.grad(lambda h, mu: jnp.vdot(cot, u_at(h, mu)), argnums=(0, 1))(h0, mu0)

    cases = [
        conformance.GradientCase(
            name="muFriction",
            base=np.asarray(mu0),
            gradient=lambda: np.asarray(g_mu),
            cost=lambda mu: cost(h0, jnp.asarray(mu)),
            probe_eps=1e-5,
            rtol=1e-5,
        ),
        conformance.GradientCase(
            name="thickness",
            base=np.asarray(h0),
            gradient=lambda: np.asarray(g_h),
            cost=lambda h: cost(jnp.asarray(h), mu0),
            probe_eps=1e-2,
            rtol=1e-5,
        ),
    ]
    return conformance.ConformanceHarness(
        name="toy",
        capabilities=solver.capabilities,
        n_edges=mesh.n_edges,
        solve=lambda: np.asarray(u_at(h0, mu0)),
        gradient_cases=lambda: cases,
        # The declared refusal must be reachable — check_refusals (an existing row)
        # caught this the moment forward_mode was declared: a table entry with no
        # raise is a comment. The toy has no tangent, so requesting one raises the
        # declaration itself rather than an AttributeError three frames down.
        request_refused=_refuse,
        # The toy binds order independence too, and it is not ceremonial: the toy
        # backend is stateful by design (`toy.py`), so a warm cache there has
        # the same failure mode as FO's retained (J, PC). Milliseconds, no
        # container. Two entry points, because the toy declares reverse only.
        entry_points=lambda: {
            "solve": lambda i: np.asarray(u_at(h0 if i == 0 else h0 * 1.05, mu0)),
            "adjoint": lambda i: np.asarray(cases[0].gradient() if i == 0 else cases[0].gradient()),
        },
    )


def _refuse(name: str) -> None:
    from toy import TOY_CAPABILITIES

    from jaxmali.solver.capabilities import SolverRefusal

    if name in TOY_CAPABILITIES.refused:
        raise SolverRefusal(name, TOY_CAPABILITIES.refused[name])


@pytest.mark.parametrize("row", conformance.ALL_ROWS, ids=lambda r: r.__name__)
def test_toy_conformance(
    harness: conformance.ConformanceHarness,
    row: Callable[[conformance.ConformanceHarness], None],
) -> None:
    """Each conformance row holds on the toy solver.

    Args:
        harness: The toy solver's harness.
        row: The conformance row.
    """
    row(harness)


def test_link_2_subtracts_an_option_a_refusal_actually_removes() -> None:
    """Link 2 subtracts an option a refusal actually removes, and only that.

    ``check_obligations_total`` computes *chosen, not refused*: an option counts unless a refusal
    names it in ``Refusal.options``. The key is shared because the census's names (``config_``
    options) and a capability table's (``forward_mode``, ``glenExponent``, ``surfaceHeight``) are
    disjoint vocabularies, and a subtraction keyed on either alone removes nothing.

    **The assertion is that the arithmetic can produce a non-equal result**: that is the difference
    between a link and a no-op. hist_08's numbers alone read 55 = 55 on both arms (every one of
    MALI's nine refusals declares ``options=()``) and could not distinguish "nothing is refused
    here" from "nothing can ever be refused".

    The fixture is synthetic and that is deliberate: two capability tables differing in one refusal,
    against one census. `fast`, no reference data, no solver.
    """
    from jaxmali.solver.capabilities import Refusal, SolverCapabilities
    from jaxmali.validation.conformance import check_obligations_total

    # `config_sea_level` and `config_use_glp` are both real reader keys the
    # production case sets, so the fixture ranges over options that exist.
    census = {
        "supported": ["config_use_glp", "config_remove_icebergs"],
        "constrained": ["config_sea_level", "config_thermal_solver"],
    }

    def caps(refused: dict[str, Refusal]) -> SolverCapabilities:
        return SolverCapabilities(
            differentiable={}, refused=refused, output=cast("Any", None), adjoint_style="ift"
        )

    honours = caps({})
    # A refusal that names a config option — the only kind that can subtract.
    removes = caps(
        {
            "nonzero_sea_level": Refusal(
                cause="the kernel and the masks would disagree about the grounding line",
                receipt="solver/fo/assembly.py",
                options=("config_sea_level",),
            )
        }
    )
    # A refusal of a derivative mode — real, declared, and correctly subtracting
    # nothing. This is the shape all nine of MALI's refusals have.
    variant = caps({"forward_mode": Refusal(cause="reverse-only seam", receipt="justification")})

    a = check_obligations_total(honours, census)
    b = check_obligations_total(removes, census)
    c = check_obligations_total(variant, census)

    print(
        f"\nlink 2: honours-everything {a['checked']} · refusal-that-removes "
        f"{b['checked']} · refusal-of-a-mode {c['checked']} "
        f"(removed: {b['refused_options_in_case']})"
    )

    # ---- the link subtracts ------------------------------------------------
    assert b["checked"] == a["checked"] - 1, (
        f"a refusal naming config_sea_level left the ranged-over set at "
        f"{b['checked']} of {a['checked']} — `chosen - refused` is still a "
        "structural no-op and 'chosen, not refused' still means 'chosen'"
    )
    assert "config_sea_level" not in b["options"] and "config_sea_level" in a["options"]
    assert b["refused_options_in_case"] == ["config_sea_level"]

    # ---- and only when it should -------------------------------------------
    # The complement matters as much: a capability-name refusal must not remove a
    # config option, or the shared key would just be a second way to be wrong.
    assert c["checked"] == a["checked"], (
        "a refusal of `forward_mode` — a derivative mode, not a config option — "
        f"removed {a['checked'] - c['checked']} option(s). A refusal subtracts "
        "only what it DECLARES in `Refusal.options`"
    )
    assert c["refused_options"] == [] and c["refused_and_declared"] == ["forward_mode"]

    # ---- coverage: the fixture must actually range over something ----------
    assert a["checked"] == 4, (
        f"the census ranged over {a['checked']} options — with too few, the "
        "subtraction has nothing to bite on and this row passes for free"
    )


def test_a_production_run_directory_carries_its_own_provenance(tmp_path: pathlib.Path) -> None:
    """A production run directory carries its own provenance: one output contract, checked.

    The defects were found by hand because the evidence was scattered — the driver wrote the npz and
    the `.nc`, and each of 23 launcher scripts wrote the log to a path of its own choosing. This is
    the contract's checker, gated on synthetic directories so the `fast` half always runs; the
    banked run dirs are checked by the `fidelity` twin when they are staged.

    Beyond the file list, it holds the commit: a `meta.txt` that records the wrong commit
    attributes numbers to code that did not produce them, and every citation downstream inherits
    the error, so the checker parses it rather than checking it exists.

    Args:
        tmp_path: Where the synthetic run directories are made.
    """
    from jaxmali.validation.conformance import RUN_CONTRACT, check_run_directory

    def _make(
        d: pathlib.Path, *, omit: tuple[str, ...] = (), commit: str | None = "4a15585"
    ) -> str:
        d.mkdir(exist_ok=True)
        files = {
            # `box` is free text the checker does not parse; a synthetic fixture
            # names a synthetic box rather than one person's stack.
            "meta.txt": f"commit {commit} the message\nbox dev-testbox\n" if commit else "box x\n",
            "run.log": "TRANSIENT DONE\n",
            "hist_trajectory.npz": "",
            "jaxmali_output_state_2000.nc": "",
            "PREDICTION_arms.md": "",
        }
        for name, body in files.items():
            if name in omit:
                continue
            (d / name).write_text(body)
        return str(d)

    full = check_run_directory(_make(tmp_path / "full"))
    n_ok, n_all = len(full["present"]), len(RUN_CONTRACT)
    print(f"\nrun contract: {n_ok}/{n_all} present, commit {full['commit']}")

    # ---- 1. a conforming directory passes ---------------------------------
    assert full["missing"] == [], f"a complete run directory reported {full['missing']} missing"
    assert full["commit"] == "4a15585"
    assert len(full["present"]) == len(RUN_CONTRACT) >= 5, (
        f"the contract has {len(RUN_CONTRACT)} elements — at fewer than five it no "
        "longer covers meta, log, trajectory, outputs and prediction"
    )

    # ---- 2. each element is individually required -------------------------
    # A contract whose absence is only detected in aggregate cannot say which
    # piece a run is missing, which is what a person needs in order to fix it.
    for omit, expect in (
        ("meta.txt", "meta.txt"),
        ("run.log", "run.log"),
        ("hist_trajectory.npz", "*_trajectory.npz"),
        ("jaxmali_output_state_2000.nc", "*_output_state_*.nc"),
        ("PREDICTION_arms.md", "PREDICTION*"),
    ):
        got = check_run_directory(_make(tmp_path / f"no_{omit}", omit=(omit,)))
        assert got["missing"] == [expect], (
            f"removing {omit} reported missing={got['missing']}, not [{expect!r}] — the "
            "checker cannot name which element a run directory lacks"
        )

    # ---- 3. the one that matters: a meta with no commit ---------------------
    no_commit = check_run_directory(_make(tmp_path / "nocommit", commit=None))
    assert no_commit["missing"] == [] and no_commit["commit"] is None, (
        "a meta.txt with no commit line passed as complete — the file's presence is "
        "not the contract, the provenance is, and a meta that records no commit "
        "attributes its numbers to nothing"
    )
