"""The element-block map's remainder path is slice-free.

`lax.map(batch_size=block)` spells a leading axis that is not a multiple of the block as
`xs[:n_full].reshape(...)` plus a separate `vmap` over the tail, and XLA:CPU materialises that
prefix slice as a fresh buffer on every call. With the QP geometry hoisted per state the table is
~11.6 kB per element, so at a production-size rank's element count every residual and every Jacobian
would copy hundreds of MB before any arithmetic, and that copy would set every rank's peak.
`map_elements(fn, xs, block)` avoids it.

Three clauses, 0 solves, synthetic kernel and data:

1. bitwise against the oracle (`lax.map(batch_size)` kept inline as the replaced spelling) and
   against the plain `vmap`, on a non-divisible axis with a data-dependent nonlinear kernel, so a
   misplaced or duplicated tail row cannot pass;
2. memory, asserted so the instrument can fail: the per-call scratch in XLA's buffer assignment
   (``memory_analysis().temp_size_in_bytes``) of the fixed spelling stays under half the operand
   table, while the oracle's reaches the table's size: the oracle is the negative control, and it
   is what the assertion fires on;
3. the divisible case is left on `lax.map` and emits the same jaxpr it always did, so every graph
   that never had a remainder is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.solver.fo.assembly import map_elements

if TYPE_CHECKING:
    from typing import Any

_NQ, _K = 80, 19  # the hoisted table's trailing shape at deg 8: (nqp, 6*3 + 1)


def _oracle(fn: Callable[..., jax.Array], xs: tuple[jax.Array, ...], block: int) -> jax.Array:
    """The replaced spelling, verbatim: `jax.lax.map` with a batch size.

    Args:
        fn: The element kernel.
        xs: The kernel's operands, mapped over their leading axis.
        block: The batch size.

    Returns:
        The kernel's value on each element, stacked.
    """
    return jax.lax.map(lambda t: fn(*t), xs, batch_size=block)


def _kern(ge: jax.Array, ue: jax.Array) -> jax.Array:
    # nonlinear in both operands and in every row of the block, so a tail row
    # computed from the wrong element differs by O(1), not by an ulp
    return jnp.tanh(jnp.einsum("qk,q->k", ge, jnp.sin(ue[:, 0]) @ jnp.ones((2, _NQ)))) * ue[0, 0]


@pytest.mark.parametrize("n", [26, 32 + 26, 6 * 32 + 1, 6 * 32 + 31])
def test_the_remainder_path_is_BITWISE_the_oracle_and_the_vmap(n: int) -> None:
    """The remainder path is bitwise the oracle and the plain `vmap`, its tail rows included.

    Args:
        n: The element count, not a multiple of the block.
    """
    rng = np.random.default_rng(n)
    g = jnp.asarray(rng.standard_normal((n, _NQ, _K)))
    u = jnp.asarray(rng.standard_normal((n, 2, 3)))
    new = np.asarray(jax.jit(lambda a, b: map_elements(_kern, (a, b), 32))(g, u))
    ora = np.asarray(jax.jit(lambda a, b: _oracle(_kern, (a, b), 32))(g, u))
    vm = np.asarray(jax.jit(lambda a, b: jax.vmap(_kern)(a, b))(g, u))
    assert new.shape == (n, _K)
    assert np.array_equal(new, ora), f"n={n}: {int(np.sum(new != ora))} entries differ from lax.map"
    assert np.array_equal(new, vm), f"n={n}: {int(np.sum(new != vm))} entries differ from vmap"
    # the tail rows are the elements they claim to be
    tail = np.asarray(jax.vmap(_kern)(g[-(n % 32 or 32) :], u[-(n % 32 or 32) :]))
    assert np.array_equal(new[-(n % 32 or 32) :], tail)


def _copy_temps() -> tuple[float, float, float]:
    """Read the per-call scratch of each spelling from XLA's buffer assignment.

    ``compiled.memory_analysis().temp_size_in_bytes`` is the per-call scratch the executable
    allocates. Deterministic: no execution, no process history, no release timing.

    Returns:
        The table's size, the fixed spelling's temp and the oracle's temp, in MB.
    """
    # 44,954 is a production-size np=16 local element count (remainder 26); the table is shrunk 8x
    # in the trailing axis to keep the row cheap (65 MB), still far above anything the kernel's own
    # temporaries reach.
    n, nq, k = 44954, 10, _K
    g = jax.ShapeDtypeStruct((n, nq, k), jnp.float64)
    u = jax.ShapeDtypeStruct((n, 2, 3), jnp.float64)
    table_mb = n * nq * k * 8 / 1024.0**2

    def kern(ge: jax.Array, ue: jax.Array) -> jax.Array:
        return jnp.tanh(jnp.einsum("qk,q->k", ge, jnp.sin(ue[:, 0]) @ jnp.ones((2, nq)))) * ue[0, 0]

    def temp_mb(impl: Callable[..., object]) -> float:
        c = jax.jit(lambda a, b: impl(kern, (a, b), 32)).lower(g, u).compile()
        return cast("Any", c.memory_analysis()).temp_size_in_bytes / 1024.0**2

    return table_mb, temp_mb(map_elements), temp_mb(_oracle)


def test_the_fixed_spelling_does_not_copy_the_table_and_the_oracle_DOES() -> None:
    """The fixed spelling allocates no table-sized scratch per call, and the oracle does.

    The copy is read from XLA's buffer assignment. RSS answers the process's history, not the
    kernel's: in an xdist worker the oracle's copy lands in pages earlier rows freed, and in a fresh
    process an execution's temporaries are released after ``block_until_ready`` returns, so a
    concurrent run reads the copy only sometimes. The claim is about the executable (does it
    allocate a table-sized scratch per call), and the compiled temp answers exactly that, every
    time: the fixed spelling's is a few MB, the oracle's exceeds the table. The oracle is still the
    negative control, and it is what the coverage clause fires on.
    """
    table_mb, t_fixed, t_oracle = _copy_temps()
    print(
        f"table {table_mb:.1f} MB: per-call temp fixed {t_fixed:.1f} MB, oracle {t_oracle:.1f} MB"
    )
    # Coverage: the oracle copies the table, so the instrument can fire
    assert t_oracle >= 0.9 * table_mb, (
        f"the oracle's temp {t_oracle:.1f} MB is under the table's {table_mb:.1f} MB — this "
        "row can no longer see the copy it exists to catch"
    )
    assert t_fixed < 0.5 * table_mb, (
        f"the fixed spelling still copies: temp {t_fixed:.1f} MB against a {table_mb:.1f} MB table"
    )


def test_the_divisible_case_is_UNCHANGED_lax_map() -> None:
    """The divisible case is left on `lax.map`: its jaxpr is the oracle's."""
    n = 5 * 32
    g = jax.ShapeDtypeStruct((n, _NQ, _K), jnp.float64)
    u = jax.ShapeDtypeStruct((n, 2, 3), jnp.float64)
    new = jax.make_jaxpr(lambda a, b: map_elements(_kern, (a, b), 32))(g, u)
    ora = jax.make_jaxpr(lambda a, b: _oracle(_kern, (a, b), 32))(g, u)
    assert str(new) == str(ora)


def test_the_dissipation_block_is_DERIVED_FROM_BYTES_and_leaves_every_staged_deck_bitwise() -> None:
    """The dissipation block is derived from a byte budget, and every staged deck stays bitwise.

    The heating export's `lax.map` block was a constant number of elements, and a constant number of
    elements does not bound a peak.

    `n_qp` is deck-dependent (12 at degree 3, 16 at 4, **80 at 8**, production's), so a fixed
    element count is a per-call transient that grows with the deck: at production shapes
    (`temp_size_in_bytes`, one rank's elements) the dissipation's scratch was about twenty times the
    residual's. The block is therefore derived from a byte budget, `DISSIPATION_PEAK_BYTES`, on by
    default: it lowers summed peak memory at no cost in Newton wall against a same-commit control.
    Every staged deck stays at the clamp, so their digests are bitwise; the production deck is
    byte-bound.

    Four clauses, 0 solves, no grid: the derivation only.
    """
    from jaxmali.solver.fo import assembly as _asm
    from jaxmali.solver.fo.assembly import (
        DISSIPATION_BLOCK,
        DISSIPATION_BYTES_PER_ELEM_QP,
        VOLUME_RULES,
        dissipation_block,
    )

    decks = {deg: int(np.asarray(r[0]).shape[0]) for deg, r in sorted(VOLUME_RULES.items())}

    # 1. The budget is the default (lighter at no cost in s/Newton against a same-commit, same-chain
    #    control: a comparison with a bank from another boot reads a trade that is not there).
    budget = _asm.DISSIPATION_PEAK_BYTES
    assert budget is not None and budget > 0, (
        "the peak budget is disabled. It is -0.95 % s/Newton AND -6.17 % summed peak "
        "RSS against a same-commit, same-chain control"
    )
    on = {deg: dissipation_block(nqp) for deg, nqp in decks.items()}
    print(f"\n  decks (degree -> n_qp): {decks}\n  budget {budget / 1e6:.0f} MB -> {on}")
    bytes_ = {d: on[d] * decks[d] * DISSIPATION_BYTES_PER_ELEM_QP for d in decks}
    for deg, nqp in decks.items():
        print(
            f"    degree {deg:2d}  n_qp {nqp:3d}  block {on[deg]:6d}  "
            f"transient {bytes_[deg] / 1e6:6.1f} MB"
            f"{'   (CLAMPED)' if on[deg] == DISSIPATION_BLOCK else '   (BYTE-BOUND)'}"
        )
    for deg, b in bytes_.items():
        assert b <= budget, (
            f"degree {deg} holds {b / 1e6:.1f} MB against a {budget / 1e6:.0f} MB budget — "
            "the block does not bound the peak it exists to bound"
        )

    # 2. Coverage both ways, or the row is vacuous. At least one deck must be
    #    byte-bound (else the budget never binds and this is the clamp renamed) and
    #    at least one clamped (else every staged bundle's digest moves).
    byte_bound = [d for d in decks if on[d] < DISSIPATION_BLOCK]
    clamped = [d for d in decks if on[d] == DISSIPATION_BLOCK]
    assert byte_bound, f"no deck is byte-bound: {on} — the budget never binds"
    assert clamped, f"every deck is byte-bound: {on} — no bundle stays bitwise"

    # 3. The production deck is the one that moves, and every staged deck is clamped
    #    — asserted on the deck list rather than a hard-coded pair, so a new
    #    low-order deck is covered too.
    assert 8 in byte_bound, f"degree 8 is not byte-bound ({on}) — production keeps the old peak"
    for deg in decks:
        if decks[deg] <= 16:
            assert on[deg] == DISSIPATION_BLOCK, (
                f"degree {deg} (n_qp {decks[deg]}) narrowed to {on[deg]} — a staged bundle's "
                "dissipation digest moves by ~1 ulp and every bank that reads it must be "
                "re-authored. Raise the budget or lower the clamp deliberately"
            )


def test_the_PINNED_map_INTO_writes_in_place_and_is_BITWISE_the_stacked_pinned_spelling() -> None:
    """The pinned map into writes in place, and is bitwise the stacked pinned spelling.

    `map_elements_into` under a block other than 32 ran `map_elements_pinned`, whose `concatenate`
    copies the whole output, so the QP-geometry table (518 MB at np = 16's 44,954 elements) was
    copied at every build. `_map_elements_pinned_into` writes each chunk into one preallocated
    output. Two clauses, 0 solves:

    1. memory, from XLA's buffer assignment: block 8's scratch stays under half the table, while the
       stacked pinned spelling's reaches it (the negative control: the replaced spelling, so the row
       is red on it);
    2. bitwise: the same chunks in the same order, only stored differently.
    """
    from jaxmali.solver.fo.assembly import map_elements_into, map_elements_pinned

    n, nq, k = 44954, 10, _K
    g = jax.ShapeDtypeStruct((n, nq, k), jnp.float64)
    u = jax.ShapeDtypeStruct((n, 2, 3), jnp.float64)
    table_mb = n * nq * k * 8 / 1024.0**2

    def kern(ge: jax.Array, ue: jax.Array) -> jax.Array:
        return jnp.tanh(ge * jnp.sin(ue[0, 0])) * ue[1, 2]

    def temp_mb(f: Callable[..., object]) -> float:
        return (
            cast("Any", jax.jit(f).lower(g, u).compile().memory_analysis()).temp_size_in_bytes
            / 1024.0**2
        )

    t_into = temp_mb(lambda a, b: map_elements_into(kern, (a, b), 8))
    t_stacked = temp_mb(lambda a, b: map_elements_pinned(jax.vmap(kern), (a, b), 8))
    print(f"table {table_mb:.1f} MB: block 8 into {t_into:.1f} MB, stacked {t_stacked:.1f} MB")
    assert t_stacked >= 0.9 * table_mb, (
        f"the stacked spelling's temp {t_stacked:.1f} MB is under the table's {table_mb:.1f} MB: "
        "this row can no longer see the copy it exists to catch"
    )
    assert t_into < 0.5 * table_mb, (
        f"block 8's map into still copies: temp {t_into:.1f} MB against a {table_mb:.1f} MB table"
    )

    rng = np.random.default_rng(8)
    for m in (6 * 32 + 26, 7 * 32 + 8 + 5, 44954 // 40):
        a = jnp.asarray(rng.standard_normal((m, nq, k)))
        b = jnp.asarray(rng.standard_normal((m, 2, 3)))
        for blk in (8, 16, 64):
            into = np.asarray(
                jax.jit(lambda p, q, blk=blk: map_elements_into(kern, (p, q), blk))(a, b)
            )
            stacked = np.asarray(
                jax.jit(lambda p, q, blk=blk: map_elements_pinned(jax.vmap(kern), (p, q), blk))(
                    a, b
                )
            )
            assert np.array_equal(into, stacked), (
                f"m={m}, block {blk}: {int(np.sum(into != stacked))} entries differ"
            )


@pytest.mark.parametrize("n", (5, 31, 32, 33, 64, 95, 200, 26110))
@pytest.mark.parametrize("block", (1, 2, 4, 8, 16, 64, 128))
def test_the_PINNED_element_map_covers_every_element_in_order_and_REFUSES_a_block_it_cannot_pin(
    n: int, block: int
) -> None:
    """The pinned map covers every element once, in order, and refuses a block it cannot pin.

    `assembly.map_elements_pinned` (a block other than 32) runs full chunks of the block, then full
    chunks of 32, then block 32's own remainder. 0 solves; its bitwise claim against block 32 on a
    real grid is the fidelity row
    `test_every_ELEMENT_BLOCK_is_BITWISE_block_32s_where_32_does_not_divide_the_elements`.

    Args:
        n: The element count.
        block: The pinned block.
    """
    from jaxmali.solver.fo.assembly import map_elements, map_elements_into

    x = jnp.arange(float(n))
    want = np.asarray(x) * 2.0 + 1.0
    assert np.array_equal(np.asarray(map_elements(lambda e: e * 2.0 + 1.0, (x,), block)), want)
    assert np.array_equal(np.asarray(map_elements_into(lambda e: e * 2.0 + 1.0, (x,), block)), want)
    with pytest.raises(ValueError, match="must divide it or be a multiple of it"):
        map_elements(lambda e: e, (x,), 24)
