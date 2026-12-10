"""`runtime.petsc.reduce_add` sums every row in ascending rank order, bit for bit, at its owner.

The reduction runs off rank 0: each block of rows is summed by the rank that owns it and the owned
sums are gathered. It equals rank 0 summing every rank's full copy only if every element sees the
same operands in the same order, and the np = 2 served row cannot show it: with two ranks there is
one addition per element, which no order can change. So the probe runs at np = 4 and np = 5 (unequal
blocks), every rank rebuilding every rank's contribution and checking the result against the
documented construction bit for bit, signed zeros included, in the replicated world and in the
served one.

Coverage, asserted: the fixture's descending-order sum differs from the ascending one, and its −0.0
and +0.0 rows read as the construction says; a reduction in another order fails here.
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
_PROBE = os.path.join(_REPO, "tests", "harness", "reduce_add_probe.py")


@pytest.mark.parametrize("ranks", [4, 5])
def test_reduce_add_sums_each_row_in_ASCENDING_RANK_ORDER_bitwise_at_its_owner(
    ranks: int, tmp_path: pathlib.Path
) -> None:
    """Every rank reads the ascending-rank-order sum, bitwise, by rows too, in both worlds.

    Args:
        ranks: The world's size.
        tmp_path: Where the ranks write their verdicts.
    """
    mpiexec = os.path.join(petsc4py.get_config()["PETSC_DIR"], "bin", "mpiexec")
    if not os.path.exists(mpiexec):
        pytest.skip("pinned mpiexec not found — serial PETSc build")
    prefix = str(tmp_path / "reduce")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(_REPO, "src"), env.get("PYTHONPATH", "")])
    proc = subprocess.run(
        [mpiexec, "-n", str(ranks), sys.executable, _PROBE, prefix],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    recs = []
    for r in range(ranks):
        path = f"{prefix}.r{r}.json"
        assert os.path.exists(path), (
            f"rank {r} wrote no verdict:\n{proc.stdout[-2000:]}\n{proc.stderr[-3000:]}"
        )
        recs.append(json.load(open(path)))
    # the fixture can fail: another order gives other bits, and the zero rows carry their signs
    assert all(r["descending_differs"] for r in recs), (
        "the fixture cannot tell one order from another"
    )
    assert all(r["neg_zero_row"] and r["pos_zero_row"] for r in recs), (
        "the signed-zero rows lost their signs"
    )
    # by rows: the fixture needs the signed-zero rule, its zero rows read as the construction says,
    # and the sum is the dense one bit for bit in both worlds
    assert all(r["by_rows_needs_the_zero_rule"] for r in recs), (
        "the by-rows fixture cannot tell the signed-zero rule from its absence"
    )
    assert all(r["by_rows_neg_zero_row"] and r["by_rows_pos_zero_row"] for r in recs), (
        "the by-rows signed-zero rows lost their signs"
    )
    bad_rows = [
        (r["rank"], r["by_rows_replicated_bitwise"], r["by_rows_served_bitwise"])
        for r in recs
        if not (r["by_rows_replicated_bitwise"] and r["by_rows_served_bitwise"])
    ]
    assert not bad_rows, (
        f"reduce_add by rows is not the dense ascending-rank-order sum at np = {ranks}: "
        f"(rank, replicated, served) {bad_rows}"
    )
    bad = [
        (r["rank"], r["replicated_bitwise"], r["served_bitwise"])
        for r in recs
        if not (r["replicated_bitwise"] and r["served_bitwise"])
    ]
    assert not bad, (
        f"reduce_add is not the ascending-rank-order sum at np = {ranks}: "
        f"(rank, replicated, served) {bad}"
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
