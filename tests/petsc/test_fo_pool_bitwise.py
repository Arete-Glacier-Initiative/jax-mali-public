"""The pool fix is bitwise on the forward, and that is why it could ship.

`runtime.form_xla_pool` narrows the affinity while jax builds its XLA:CPU intra-op pool and widens
back, so production's SMT-sibling mask stops producing a two-thread pool on one core's FP64 units
(+9.1 % residual / +12.4 % Jacobian). It changes the parallel-task partitioning baked into every
executable, i.e. the reduction order, and a four-run table recorded what that costs: the forward
never moves (`u_edge` / `u_nodes` bitwise across affinities) and the adjoint does (158 of 1105
entries, max abs 3.55e-15).

That table was measured with `taskset`, at a mask. This row asserts the same property of the
mechanism that ships (narrow, form, widen) on a real FO solve, because "compiling at parallelism 1"
and "being run under a 1-CPU mask" are the same claim only if the narrowing actually reached the
compiler.

Measured on one host, humboldt-3km, pools 4 / 1 / 1 / 2, three distinct cache directories: `u*`
sha256 `2392024c947ab669` on all four, Newton 8 / KSP 37 on all four. This row keeps that answer.

Why a subprocess: the pool is formed once per process and baked into every executable compiled
afterwards, so an in-process row could only ever exercise the width this pytest already built: it
could not fail on the defect it targets. Two solves.
"""

import json
import os
import subprocess
import sys
from collections.abc import Callable

import pytest

pytest.importorskip("petsc4py")

pytestmark = [pytest.mark.petsc]

_BUNDLE = "assemblytruth_humboldt3km"

_PROBE = """
import hashlib, json, os, sys
sys.path.insert(0, {src!r})
import numpy as np
import jaxmali
from jaxmali.reference import named_config_modes
from jaxmali.runtime import configure_compilation_cache, form_xla_pool, observed_xla_pool
from jaxmali.solver.fo.assembly import apply_fo_modes, fo_grid_at_state, fo_static
from jaxmali.solver.fo.solve import FOSolveContext

form_xla_pool()
cache = configure_compilation_cache()
static = apply_fo_modes(fo_static(sys.argv[1]), named_config_modes("mali"))
grid, fields, fg = fo_grid_at_state(static, dyn_extent_width=static.dyn_extent_width)
res = FOSolveContext(grid).solve(fields, dirichlet_values=fields.get("dirichlet_values"))
u = np.ascontiguousarray(np.asarray(res.u), dtype=np.float64)
print(json.dumps({{
    "pool": observed_xla_pool(),
    "cache": cache,
    "mask": len(os.sched_getaffinity(0)),
    "u_sha": hashlib.sha256(u.tobytes()).hexdigest(),
    "newton": int(res.newton_iterations),
    "ksp": int(res.ksp_iterations),
    "umax": float(np.abs(u).max()),
}}))
"""


def _arm(template: str, pool: int) -> dict:
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    py = os.path.join(repo, ".venv", "bin", "python")
    env = dict(os.environ, JAXMALI_XLA_POOL=str(pool))
    env.pop("JAXMALI_JAX_CACHE_DIR", None)
    p = subprocess.run(
        [
            py if os.path.exists(py) else sys.executable,
            "-c",
            _PROBE.format(src=os.path.join(repo, "src")),
            template,
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=repo,
        timeout=3600,
    )
    assert p.returncode == 0, (
        f"pool-{pool} arm failed rc={p.returncode}\n{p.stdout[-3000:]}\n{p.stderr[-3000:]}"
    )
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_the_FO_FORWARD_is_BITWISE_across_XLA_POOL_WIDTHS(
    suite_bundle: Callable[[str], str],
) -> None:
    """Two solves, two pool widths, two compilation caches, one `u*`.

    Coverage asserted, not reported: the two arms must actually have run at different pools and out
    of different cache directories. A row that solved twice at the same width would pass while
    proving nothing, which is exactly what would happen if `form_xla_pool` silently became a no-op,
    the failure this row is the standing instrument for.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
    """
    template = suite_bundle(_BUNDLE)
    narrow = _arm(template, 1)
    wide = _arm(template, 2)

    assert (narrow["pool"], wide["pool"]) == (1, 2), (
        f"the two arms ran at pools {narrow['pool']} and {wide['pool']} — the "
        "discriminator does not exist, so this row cannot fail on a reduction-order "
        "change"
    )
    assert narrow["cache"] != wide["cache"], (
        f"both arms used {narrow['cache']!r}: an executable compiled at one "
        "parallelism would be reused at the other, which is the contamination the "
        "cache keying exists to prevent and would make this comparison vacuous"
    )
    assert narrow["u_sha"] == wide["u_sha"], (
        f"u* moved with the XLA pool width: {narrow['u_sha'][:16]} at pool "
        f"{narrow['pool']} against {wide['u_sha'][:16]} at pool {wide['pool']} "
        f"(|u|max {narrow['umax']:.12e} vs {wide['umax']:.12e}). The FORWARD is "
        "bitwise across parallelisms in `tests/conftest.py`'s four-run table; if it "
        "is not here, the pool fix is a BEHAVIOUR change on the trajectory and every "
        "banked FO arm is re-priced"
    )
    assert (narrow["newton"], narrow["ksp"]) == (wide["newton"], wide["ksp"]), (
        f"{narrow['newton']}/{narrow['ksp']} against {wide['newton']}/{wide['ksp']} "
        "Newton/KSP — the iterate path differs across pool widths"
    )
    print(
        f"\nPOOL BITWISE [{_BUNDLE}]: u* sha {narrow['u_sha'][:16]} at pool "
        f"{narrow['pool']} ({narrow['cache']}) and pool {wide['pool']} "
        f"({wide['cache']}); Newton/KSP {narrow['newton']}/{narrow['ksp']}"
    )
