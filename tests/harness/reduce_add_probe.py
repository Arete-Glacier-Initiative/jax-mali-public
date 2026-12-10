"""`runtime.petsc.reduce_add`'s exactness under mpiexec.

The probe `tests/petsc/test_runtime_reduce.py` runs it at np = 4 and np = 5.

    mpiexec -n <P> python tests/harness/reduce_add_probe.py <out prefix>

Every rank builds every rank's contribution from one seed, so each computes the reference itself by
the documented construction — ``c_0 + c_1 + … + c_{P-1}``, ascending rank order — and compares
`reduce_add`'s result bit for bit (uint64 views, so a signed zero counts): on every rank in the
replicated world, and on rank 0 in a served one, where a worker must get zeros. The contributions
make the order visible: magnitudes that cancel, ±0.0 (a row every rank holds as −0.0 sums to −0.0,
one +0.0 makes it +0.0), subnormals, lengths that leave the ranks unequal blocks, and a list of
several shapes (one element and an empty array among them). Its coverage is asserted, not assumed:
the descending-order sum of the same contributions differs from the reference on the fixture, so a
reduction in another order cannot pass. Each rank writes ``<out prefix>.r<k>.json``.
"""

import json
import sys
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _ReduceAddOptions = TypedDict("_ReduceAddOptions", {"rows": list | None, "shapes": list | None})


def _contributions(rank: int, size: int) -> list:
    """Rank ``rank``'s arrays: a function of (rank, size) alone, so any rank can build any.

    Args:
        rank: The rank.
        size: The ranks.

    Returns:
        The rank's arrays.
    """
    rng = np.random.default_rng(1000 + rank)
    a = rng.standard_normal(37) * 10.0 ** rng.uniform(-3, 16, 37)
    a[0] = (1e16, 1.0, -1e16, 3.0, -2.0)[rank % 5]  # cancels differently by order
    a[1] = -0.0  # every rank -0.0: the sum is -0.0
    a[2] = 0.0 if rank == 1 else -0.0  # one +0.0: the sum is +0.0
    a[3] = 5e-324 * (rank + 1)  # subnormals
    a[4] = (2.0**53, 1.0, 1.0, -(2.0**53), 0.5)[rank % 5]
    b = rng.standard_normal((3, 5)) * 1e8
    # one element: `reduce_add` hands a 0-d input back as (1,) (`np.ascontiguousarray` promotes
    # it), as it did before item (a); no caller passes one
    c = np.asarray([float(rng.standard_normal()) * 1e-300])
    d = np.zeros(0)
    e = rng.standard_normal(200_003) * 10.0 ** rng.uniform(-8, 8, 200_003)
    return [a, b, c, d, e]


def _by_rows(rank: int, size: int) -> tuple:
    """Rank ``rank``'s by-rows contribution: sorted rows of an ``(N, 2)`` array and their values.

    The array is +0.0 at every other row. Row 0 every rank holds at -0.0 (the sum is -0.0); row 1
    ranks 0 and 1 alone hold at -0.0 (the dense sum is +0.0, the others' +0.0 added); row 2 no rank
    holds (+0.0); the rest a random half each.

    Args:
        rank: The rank.
        size: The ranks.

    Returns:
        The rows, their values, and the array's length.
    """
    rng = np.random.default_rng(2000 + rank)
    n = 1009
    rows = set(rng.choice(n, size=n // 2, replace=False).tolist()) | {0}
    rows.discard(2)
    if rank in (0, 1):
        rows.add(1)
    else:
        rows.discard(1)
    rows = cast("Any", np.asarray(sorted(rows), dtype=np.int64))
    vals = rng.standard_normal((rows.size, 2)) * 10.0 ** rng.uniform(-3, 12, (rows.size, 1))
    vals[rows <= 1] = -0.0
    return rows, vals, n


def _dense_of(rows: np.ndarray, vals: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((n,) + vals.shape[1:])
    out[rows] = vals
    return out


def _ordered_sum(parts: list, order: "range | list") -> list:
    out = []
    for k in range(len(parts[0])):
        rs = list(order)
        t = np.asarray(parts[rs[0]][k], dtype=np.float64).copy()
        for r in rs[1:]:
            t += parts[r][k]
        out.append(t)
    return out


def _bits_equal(x: list, y: list) -> bool:
    return all(
        np.asarray(p).shape == np.asarray(q).shape
        and np.array_equal(
            np.asarray(p, np.float64).view(np.uint64), np.asarray(q, np.float64).view(np.uint64)
        )
        for p, q in zip(x, y, strict=True)
    )


def _reference(parts: list, rank: int, size: int) -> tuple[list, list, dict]:
    """The ascending-order reference, this rank's contributions, and its record of the fixture.

    The record says whether the descending-order sum differs from the reference, so a reduction in
    another order cannot pass, and whether the signed-zero rows sum as the construction says.

    Args:
        parts: Every rank's contributions.
        rank: This rank.
        size: The ranks.

    Returns:
        The reference, this rank's contributions, and its record.
    """
    ref = _ordered_sum(parts, range(size))
    rev = _ordered_sum(parts, range(size - 1, -1, -1))
    mine = _contributions(rank, size)
    rec = {"rank": rank, "size": size, "n": int(sum(np.asarray(a).size for a in mine))}
    # the fixture can fail: another order gives other bits on it
    rec["descending_differs"] = not _bits_equal(ref, rev)
    rec["neg_zero_row"] = bool(np.signbit(ref[0][1]) and ref[0][1] == 0.0)
    rec["pos_zero_row"] = bool(not np.signbit(ref[0][2]) and ref[0][2] == 0.0)
    return ref, mine, rec


def _by_rows_reference(
    parts: list, rank: int, size: int, rec: dict
) -> tuple[np.ndarray, np.ndarray, int, list]:
    """The by-rows reference: the dense ascending sum of every rank's array at the mesh's length.

    The record gains whether the fixture needs the signed-zero rule (the by-rows sum without it
    differs from the reference) and whether the signed-zero rows sum as the construction says.

    Args:
        parts: Every rank's contributions.
        rank: This rank.
        size: The ranks.
        rec: This rank's record.

    Returns:
        This rank's rows and values, the mesh's length, and the reference.
    """
    sp = [_by_rows(r, size) for r in range(size)]
    srows, svals, sn = sp[rank]
    sref = _ordered_sum([[parts[r][0], _dense_of(*sp[r])] for r in range(size)], range(size))
    # the fixture needs the signed-zero rule: the by-rows sum without it differs from the
    # reference (row 1: -0.0 + -0.0 where the dense sum added the other ranks' +0.0)
    naive = np.zeros((sn, 2))
    for r in range(size):
        if r == 0:
            naive[sp[r][0]] = sp[r][1]
        else:
            naive[sp[r][0]] += sp[r][1]
    rec["by_rows_needs_the_zero_rule"] = not _bits_equal([naive], [sref[1]])
    rec["by_rows_neg_zero_row"] = bool(np.signbit(sref[1][0, 0]) and sref[1][0, 0] == 0.0)
    rec["by_rows_pos_zero_row"] = bool(not np.signbit(sref[1][1, 0]) and sref[1][1, 0] == 0.0)
    return srows, svals, sn, sref


def main() -> int:
    """Check `reduce_add` on this rank in both worlds, and write the rank's record.

    Returns:
        0 when every check holds, else 1.
    """
    from jaxmali.runtime import petsc as P

    comm = P.communicator()
    rank, size = comm.getRank(), comm.getSize()
    parts = [_contributions(r, size) for r in range(size)]
    ref, mine, rec = _reference(parts, rank, size)
    # 1. the replicated world: every rank reads the sum
    rec["replicated_bitwise"] = _bits_equal(P.reduce_add(mine), ref)
    # by rows: a list mixing a whole array and one given by rows
    srows, svals, sn, sref = _by_rows_reference(parts, rank, size, rec)
    kw: _ReduceAddOptions = dict(rows=[None, srows], shapes=[mine[0].shape, (sn, 2)])
    rec["by_rows_replicated_bitwise"] = _bits_equal(P.reduce_add([mine[0], svals], **kw), sref)
    # 2. the served world: rank 0 reads the sum, a worker reads zeros
    P.enter_served_world()
    got = P.reduce_add(mine)
    sgot = P.reduce_add([mine[0], svals], **kw)
    if rank == 0:
        rec["served_bitwise"] = _bits_equal(got, ref)
        rec["by_rows_served_bitwise"] = _bits_equal(sgot, sref)
    else:
        rec["served_bitwise"] = all(
            np.asarray(g).shape == np.asarray(m).shape and not np.asarray(g).any()
            for g, m in zip(got, mine, strict=True)
        )
        rec["by_rows_served_bitwise"] = all(
            np.asarray(g).shape == np.asarray(m).shape and not np.asarray(g).any()
            for g, m in zip(sgot, [mine[0], svals], strict=True)
        )
    P.leave_served_world()  # the probe ran no serve loop: nothing to release
    with open(f"{sys.argv[1]}.r{rank}.json", "w") as f:
        json.dump(rec, f)
    ok = all(
        rec[k]
        for k in (
            "replicated_bitwise",
            "served_bitwise",
            "descending_differs",
            "by_rows_replicated_bitwise",
            "by_rows_served_bitwise",
            "by_rows_needs_the_zero_rule",
        )
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
