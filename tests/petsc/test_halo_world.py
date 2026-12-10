"""The halo exchange in a real np = 2 world over `FoMpi`.

Why this row exists: the unit rows (`tests/unit/test_halo.py`) stand ranks up as threads behind a
fake `alltoallv`, or lay every rank's cells end to end in one JAX program. Neither runs the real
`FoMpi.alltoallv` (the ids sent as float64 bytes), nor a rank's own program compiled at its own
length, nor the halo callbacks' order in one rank's compiled program. Each rank runs
`tests/harness/halo_world.py` and writes its verdict.

Coverage, asserted: owned cells have contributors on the other rank; the one-ring-short step, the
wrong transpose and a reorder injected on one rank each go red, so the rows they guard can fail; and
the halo callbacks sit on the token chain that fixes their order. This world, one program per rank
at its own length, carries the bitwise and order verdicts; the unit rows' disjoint-union mesh
carries only the algebra. The first control, the unordered callbacks under a skewed delay, did not
reorder on JAX 0.11: it is kept as a reported trip-wire.
"""

import json
import os
import pathlib
import subprocess
import sys

import pytest

pytestmark = [pytest.mark.petsc]
petsc4py = pytest.importorskip("petsc4py")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_PROBE = os.path.join(_REPO, "tests", "harness", "halo_world.py")


def test_the_HALO_in_a_REAL_np2_world_bitwise_VJP_dot_test_and_ONE_ORDER_on_every_rank(
    tmp_path: pathlib.Path,
) -> None:
    """The halo in a real np = 2 world: bitwise, its VJP dot-tested, one order on every rank.

    Args:
        tmp_path: Where the ranks write their verdicts.
    """
    mpiexec = os.path.join(petsc4py.get_config()["PETSC_DIR"], "bin", "mpiexec")
    if not os.path.exists(mpiexec):
        pytest.skip("pinned mpiexec not found — serial PETSc build")
    ranks = 2
    prefix = str(tmp_path / "halo")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(_REPO, "src"), env.get("PYTHONPATH", "")])
    proc = subprocess.run(
        [mpiexec, "-n", str(ranks), sys.executable, _PROBE, prefix],
        capture_output=True,
        text=True,
        timeout=900,
        env=env,
    )
    recs = []
    for r in range(ranks):
        path = f"{prefix}.r{r}.json"
        assert os.path.exists(path), (
            f"rank {r} wrote no verdict:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}"
        )
        recs.append(json.load(open(path)))
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "halo_world_np2.json"), "w") as fh:
        json.dump(recs, fh, indent=1)
    for rec in recs:
        print(f"\n  rank {rec['rank']}: {json.dumps(rec)}")

    # 1. the exchange over the real binding
    assert all(r["exchange_bitwise"] and r["ghosts"] > 0 for r in recs), (
        "a ghost is not its owner's"
    )
    # 2. the program-level VJP: bitwise on every owned cell at 4 rings, contributors across ranks
    assert all(r["spans"] > 0 for r in recs), "no owned cell has a contributor on the other rank"
    assert all(r["vjp_moved_4"] == 0 for r in recs), (
        f"the distributed VJP is not the whole-mesh VJP: {[r['vjp_moved_4'] for r in recs]}"
    )
    assert all(r["ghost_rows_zero"] for r in recs), "a ghost row kept a cotangent"
    fd, ad = recs[0]["fd"], recs[0]["ad"]
    assert all(r["ad"] == ad for r in recs), "the ranks disagree on the summed derivative"
    assert abs(fd - ad) <= 1e-6 * max(abs(fd), 1.0), f"FD {fd!r} against the gradient {ad!r}"
    #    ...and one ring short is refused by the combinator and red under the private pair
    assert all(r["combinator_refused_3"] for r in recs), "halo_stencil accepted 3 rings at radius 2"
    assert sum(r["vjp_moved_3"] for r in recs) > 0, "one ring short reproduced the VJP: cannot fire"
    # 3. the adjoint dot test, and its control, a wrong transpose
    assert all(r["dot_rel"] <= 1e-10 for r in recs), [r["dot_rel"] for r in recs]
    assert all(r["dot_wrong_transpose_raised"] for r in recs), (
        "the dot test passed a wrong transpose"
    )
    # 4. one order: every transform's collectives in the same order on every rank...
    for form in recs[0]["order"]:
        orders = [r["order"][form] for r in recs]
        assert all(o == orders[0] for o in orders), f"{form}: the ranks issued {orders}"
        assert set(orders[0]) == {"A", "B"}, f"{form}: the step issued {orders[0]}"
    #    ...what fixes it: every halo callback in the ordered forms is a side-effecting custom call
    #    on the halo's token chain, and d-2's unordered spelling carries no token (the structure,
    #    which holds whatever XLA's runtime does)...
    for rec in recs:
        for form in ("jit", "jit grad"):
            n, chained = rec["lowering"][form]
            assert n > 0 and chained == n, f"{form}: {chained} of {n} halo callbacks on the token"
        n, chained = rec["lowering"]["unordered control"]
        assert n > 0 and chained == 0, f"the unordered control put {chained} of {n} on a token"
    #    ...and the clause can fail: a reorder injected on rank 1 (B before A) reads as two orders
    inj = [r["order_injected"] for r in recs]
    assert sorted(inj[0]) == sorted(inj[1]) == ["A", "A", "B", "B"], f"injected: {inj}"
    assert inj[0] != inj[1], f"an injected reorder issued {inj}: the order clause cannot fire"
    # the order control did not fire: the unordered callbacks under a rank-skewed delay do not
    # reorder, since XLA:CPU on JAX 0.11 runs Python callbacks one at a time in program order. Kept
    # as a trip-wire, reported: the day it reorders, XLA exercises the freedom the token above
    # removes.
    ctl = [r["order_control"] for r in recs]
    assert all(sorted(c) == ["A", "B"] for c in ctl), f"the control issued {ctl}"
    print(
        f"\n  the unordered control issued {ctl}: "
        + ("XLA REORDERED IT (the trip-wire)" if ctl[0] != ctl[1] else "program order on both")
    )
