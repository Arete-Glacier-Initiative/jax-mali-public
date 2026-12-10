"""The halo transport on ranks stood up as threads.

The halo transport (`runtime.petsc.halo_plan`, `halo_exchange`) on ranks stood up as THREADS
behind a fake `alltoallv` with `FoMpi`'s contract, and the distributed stencil
(`mesh.operators.halo_stencil`, its owner-computes backward, `adjoint_dot_test`, the ordered
`HaloEffect`) on every rank's local cells laid end to end in one JAX program. 0 solves, no MPI; the
real np = 2 world is `tests/petsc/test_halo_world.py`'s.
"""

import importlib.util
import pathlib
import threading
import types
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.mesh import operators
from jaxmali.mesh.mesh import Mesh
from jaxmali.mesh.partition import cell_partition, local_mesh
from jaxmali.mesh.synthetic import synthetic_planar_mesh
from jaxmali.runtime.petsc import halo_exchange, halo_plan

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from jaxmali.mesh.partition import CellPartition
    from jaxmali.runtime.petsc import FoMpi, HaloPlan


class _World:
    """`size` ranks in one process.

    Each rank's `alltoallv` deposits what it sends, waits for every rank, copies what each sends it,
    and waits again, as MPI_Alltoallv moves bytes.
    """

    def __init__(self, size: int) -> None:
        """Open the ranks' slots and their barrier.

        Args:
            size: The rank count.
        """
        self.size = size
        self.slot: list = [None] * size
        self.bar = threading.Barrier(size)

    def rank(self, r: int) -> "_Rank":
        return _Rank(self, r)


class _Rank:
    def __init__(self, world: _World, rank: int) -> None:
        self.world, self.rank, self.size = world, rank, world.size

    def alltoallv(
        self,
        send: "np.ndarray",
        send_rows: "np.ndarray",
        send_first: "np.ndarray",
        recv: "np.ndarray",
        recv_rows: "np.ndarray",
        recv_first: "np.ndarray",
    ) -> None:
        w = self.world
        w.slot[self.rank] = (np.asarray(send), np.asarray(send_rows), np.asarray(send_first))
        w.bar.wait()
        for r in range(self.size):
            s, rows, first = w.slot[r]
            n = int(rows[self.rank])
            assert n == int(recv_rows[r]), "a send count disagrees with its receive count"
            dst = int(recv_first[r])
            recv.reshape(-1)[dst : dst + n] = s.reshape(-1)[
                int(first[self.rank]) : int(first[self.rank]) + n
            ]
        w.bar.wait()


def _run(size: int, fn: "Callable[[_Rank], object]") -> list:
    """``fn(rank_transport)`` on every rank at once; the results in rank order.

    Args:
        size: The rank count.
        fn: The function each rank runs, of its transport.

    Returns:
        The results in rank order.
    """
    out: "list[Any]"
    world, out, err = _World(size), [None] * size, []

    def body(r: int) -> None:
        try:
            out[r] = fn(world.rank(r))
        except BaseException as e:  # re-raised on the main thread
            err.append(e)
            world.bar.abort()

    ts = [threading.Thread(target=body, args=(r,)) for r in range(size)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if err:
        raise err[0]
    return out


def _fixture(size: int) -> "tuple[Mesh, CellPartition, list]":
    mesh = synthetic_planar_mesh(37, 23, dx=1.0e3)
    x, y = np.asarray(mesh.x_cell), np.asarray(mesh.y_cell)
    cx, cy = x.mean(), y.mean()
    blob = ((x - cx) / 14e3) ** 2 + ((y - cy) / 8e3) ** 2 + 0.3 * np.sin(x / 3e3) < 1.0
    cols = np.random.default_rng(20261030).permutation(np.flatnonzero(blob))
    part = cell_partition(x, y, cols, size)
    lms = [local_mesh(mesh, part, r) for r in range(size)]
    return mesh, part, lms


@pytest.mark.parametrize("size", (2, 3, 5))
def test_the_HALO_EXCHANGE_gives_every_ghost_its_owners_bytes_and_closes_the_operators(
    size: int,
) -> None:
    """The halo exchange gives every ghost its owner's bytes and closes the operators.

    Args:
        size: The rank count.
    """
    mesh, part, lms = _fixture(size)
    f = np.random.default_rng(1).normal(size=(mesh.n_cells, 3))
    u = jnp.asarray(np.random.default_rng(2).normal(size=mesh.n_edges))

    def rank_fn(t: "_Rank") -> "tuple[HaloPlan, np.ndarray]":
        lm = lms[t.rank]
        plan = halo_plan(
            lm.cells,
            lm.n_owned,
            part.owner[lm.cells[lm.n_owned :]],
            transport=cast("FoMpi | None", t),
        )
        local = f[lm.cells].copy()
        local[lm.n_owned :] = np.nan  # the ghosts arrive only by the exchange
        return plan, halo_exchange(local, plan, transport=cast("FoMpi | None", t))

    got = _run(size, rank_fn)
    whole = np.asarray(operators.divergence(mesh, u))
    for lm, (plan, ex) in zip(lms, got, strict=True):
        assert plan.recv_index.size == lm.cells.size - lm.n_owned, "a ghost the plan does not fill"
        assert np.array_equal(ex, f[lm.cells]), f"rank {lm.rank}: a ghost is not its owner's bytes"
        # what the halo is for: an operator on the local mesh reads the ghosts, and its owned
        # outputs are the global operator's
        loc = np.asarray(operators.divergence(lm.mesh, u[lm.edges]))
        assert np.array_equal(loc[: lm.n_owned], whole[lm.cells[: lm.n_owned]])

    # a cell-field operator reads the ghosts' values: after the exchange its owned outputs are the
    # global operator's; the negative control, without the exchange (the ghosts as they arrived,
    # NaN), they are not, so the exchange is what closes it
    g_whole = np.asarray(operators.neighbor_max(mesh, jnp.asarray(f[:, 0])))
    for lm, (_, ex) in zip(lms, got, strict=True):
        with_halo = np.asarray(operators.neighbor_max(lm.mesh, jnp.asarray(ex[:, 0])))
        assert np.array_equal(with_halo[: lm.n_owned], g_whole[lm.cells[: lm.n_owned]])
    lm = lms[0]
    bare = f[lm.cells, 0].copy()
    bare[lm.n_owned :] = np.nan
    no_halo = np.asarray(operators.neighbor_max(lm.mesh, jnp.asarray(bare)))
    assert not np.array_equal(no_halo[: lm.n_owned], g_whole[lm.cells[: lm.n_owned]]), (
        "the operator closed without the exchange, so this row cannot see a missing ghost"
    )


class _Joined:
    """Every rank's local mesh as one disjoint union.

    The ranks' cells laid end to end, each rank's edges in its own order offset into its own block,
    so one JAX program runs every rank's stencil with no edge between blocks and no slicing (which
    the derivation refuses on the mesh axis), and the exchange copies each ghost row from its
    owner's block. The algebra of the distributed step is exact here with no cross-thread callback;
    the real np = 2 world is `tests/petsc/test_halo_world.py`'s.
    """

    def __init__(self, mesh: "Mesh", part: "CellPartition", lms: list) -> None:
        """Lay the ranks' local meshes end to end.

        Args:
            mesh: The whole mesh.
            part: The cell partition.
            lms: Each rank's local mesh.
        """
        self.lms = lms
        self.offs = np.cumsum([0] + [lm.cells.size for lm in lms])
        self.ring = np.concatenate([lm.ring for lm in lms])
        own_row = np.full(mesh.n_cells, -1, dtype=np.int64)
        for r, lm in enumerate(lms):
            own_row[lm.cells[: lm.n_owned]] = self.offs[r] + np.arange(lm.n_owned)
        assert (own_row >= 0).all(), "a cell no rank owns"
        self.ghost = np.concatenate(
            [self.offs[r] + np.arange(lm.n_owned, lm.cells.size) for r, lm in enumerate(lms)]
        )
        self.src = np.concatenate([own_row[lm.cells[lm.n_owned :]] for lm in lms])
        self.calls = 0

        def cat(f: "Callable[[Mesh], object]") -> np.ndarray:
            return np.concatenate([np.asarray(f(lm.mesh)) for lm in lms])

        coe = np.concatenate(
            [np.asarray(lm.mesh.cells_on_edge) + self.offs[r] for r, lm in enumerate(lms)]
        )
        self.mesh = Mesh(
            cells_on_edge=coe.astype(np.asarray(mesh.cells_on_edge).dtype),
            area_cell=cat(lambda m: m.area_cell),
            dv_edge=cat(lambda m: m.dv_edge),
            dc_edge=cat(lambda m: m.dc_edge),
            x_cell=cat(lambda m: m.x_cell),
            y_cell=cat(lambda m: m.y_cell),
            interior_cell_mask=cat(lambda m: m.interior_cell_mask),
        )

    def exchange(self, z: np.ndarray) -> np.ndarray:
        self.calls += 1
        y = np.array(z, copy=True)
        y[self.ghost] = z[self.src]
        return y

    def join(self, f: np.ndarray, ghost_value: float = np.nan) -> np.ndarray:
        z = np.concatenate([f[lm.cells] for lm in self.lms])
        z[self.ghost] = ghost_value
        return z

    def owned(self, z: "np.ndarray | jax.Array", r: int) -> np.ndarray:
        return np.asarray(z)[self.offs[r] : self.offs[r] + self.lms[r].n_owned]

    def stencil(
        self, fn: "Callable[[Mesh, jax.Array], jax.Array]"
    ) -> "Callable[[jax.Array], jax.Array]":
        return lambda z: fn(self.mesh, z)


def _stencil_r1(mesh: "Mesh", x: "jax.Array") -> "jax.Array":
    """Radius 1, through `mesh/operators.py` alone.

    An edge flux of the cell field with its divergence back to the cells, plus the square of the
    divergence of the edge means. The second term's Jacobian entry for a neighbour reads every
    neighbour of the cell, so the distributed backward needs 2 rings for any data (an edge flux
    alone needs 1).

    Args:
        mesh: The whole mesh.
        x: The cell field.

    Returns:
        The stencil's value per cell.
    """
    dv = jnp.asarray(mesh.dv_edge)
    flux = jnp.tanh(1e3 * operators.grad_edge(mesh, x)) * dv
    mean = operators.divergence(mesh, operators.cell_to_edge(mesh, x) * dv)
    return x - 0.3 * operators.divergence(mesh, flux) + 1e4 * mean**2


def _stencil_r2(mesh: "Mesh", x: "jax.Array") -> "jax.Array":
    """A radius-2 stencil: the radius-1 stencil applied twice.

    Radius 2: the radius-1 stencil applied twice with no halo update between; its backward
    needs 4 rings, and at 3 it is wrong for any data.

    Args:
        mesh: The whole mesh.
        x: The cell field.

    Returns:
        The stencil's value per cell.
    """
    return _stencil_r1(mesh, _stencil_r1(mesh, x))


def _contributors_span_ranks(mesh: "Mesh", part: "CellPartition", lms: list, radius: int) -> int:
    """Owned cells with a cell owned by another rank within ``radius`` hops.

    Where the whole-mesh VJP sums contributions that two ranks compute, so d-2's rank-ordered
    transpose associated them differently.

    Args:
        mesh: The whole mesh.
        part: The cell partition.
        lms: Each rank's local mesh.
        radius: The hops.

    Returns:
        The count.
    """
    coe = np.asarray(mesh.cells_on_edge, dtype=np.int64)
    n = int(mesh.n_cells)
    adj: "list[list[int]]" = [[] for _ in range(n)]
    for a, b in coe:
        adj[a].append(b)
        adj[b].append(a)
    count = 0
    for lm in lms:
        for c in lm.cells[: lm.n_owned]:
            seen, front = {int(c)}, {int(c)}
            for _ in range(radius):
                front = {k for j in front for k in adj[j]} - seen
                seen |= front
            count += int(any(part.owner[k] != lm.rank for k in seen))
    return count


@pytest.mark.parametrize("size", (2, 3, 5))
def test_the_OWNER_COMPUTES_ALGEBRA_gives_the_whole_mesh_VJP_at_2r_RINGS_and_not_one_ring_short(
    size: int,
) -> None:
    """The algebra on the disjoint-union mesh.

    A radius-2 step through `halo_stencil` at 4 rings (2r: every output that reads an owned cell
    computed on its owner) gives, on every owned cell, the whole-mesh VJP, at a partition where
    contributors span ranks (asserted), and agrees with central FD; one ring short (3 rings)
    `halo_stencil` refuses it, and under the private pair it is wrong. This is not the bitwise
    verdict: production runs each rank's own program at its own length, and XLA:CPU's scatter merge
    depends on that length, so the verdict is the real np = 2 world's
    (`tests/petsc/test_halo_world.py`).

    Args:
        size: The rank count.
    """
    mesh, part, _ = _fixture(size)
    rng = np.random.default_rng(5)
    x = rng.normal(size=mesh.n_cells)
    w = rng.normal(size=mesh.n_cells)
    whole = np.asarray(
        jax.grad(lambda z: jnp.sum(jnp.asarray(w) * _stencil_r2(mesh, z)))(jnp.asarray(x))
    )

    def distributed(
        rings: int, build: "Callable[[_Joined], Callable[[jax.Array], jax.Array]]"
    ) -> "tuple[_Joined, np.ndarray]":
        lms = [local_mesh(mesh, part, r, rings=rings) for r in range(size)]
        j = _Joined(mesh, part, lms)
        step = build(j)
        wj = jnp.asarray(j.join(w, 0.0))  # the loss reads owned outputs only
        g = np.asarray(jax.grad(lambda z: jnp.sum(wj * step(z)))(jnp.asarray(j.join(x))))
        return j, g

    j, g = distributed(
        4, lambda j: operators.halo_stencil(j.stencil(_stencil_r2), cast("Any", j), j.exchange)
    )
    spans = _contributors_span_ranks(mesh, part, j.lms, 2)
    assert spans > 0, "no owned cell has a contributor on another rank: this row cannot fire"
    for r, lm in enumerate(j.lms):
        got, want = j.owned(g, r), whole[lm.cells[: lm.n_owned]]
        moved = int(np.count_nonzero(got != want))
        assert moved == 0, f"rank {r}: {moved} owned cells differ from the whole-mesh VJP"
    _assert_vjp_matches_fd(g, j, mesh, rng, size, spans, w, x)

    # The negative control: one ring short. The combinator refuses it...
    lms1 = [local_mesh(mesh, part, r, rings=3) for r in range(size)]
    j1 = _Joined(mesh, part, lms1)
    with pytest.raises(operators.HaloReachError, match="rings must cover twice the radius"):
        operators.halo_stencil(j1.stencil(_stencil_r2), cast("Any", j1), j1.exchange)(
            jnp.asarray(j1.join(x))
        )

    # ...and built under the private pair, the same step goes red
    _assert_one_ring_short(distributed, whole)


def _assert_vjp_matches_fd(
    g: "np.ndarray",
    j: "_Joined",
    mesh: "Mesh",
    rng: "np.random._generator.Generator",
    size: "int",
    spans: "int",
    w: "np.ndarray",
    x: "np.ndarray",
) -> "None":
    """Assert the ranks' gradients match the whole-mesh loss's central FD.

    Args:
        g: The ranks' gradient, joined.
        j: The ranks' join.
        mesh: The mesh.
        rng: The random generator.
        size: The rank count.
        spans: The owned cells with a contributor on another rank.
        w: The loss's weights.
        x: The input.
    """
    assert np.all(g[j.ghost] == 0.0), "a ghost row kept a cotangent"
    # central FD of the whole-mesh loss along a random direction, against the ranks' gradients
    d = rng.normal(size=mesh.n_cells)
    eps = 1e-6

    def loss(z: "jax.Array | np.ndarray") -> float:
        return float(jnp.sum(jnp.asarray(w) * _stencil_r2(mesh, jnp.asarray(z))))

    fd = (loss(x + eps * d) - loss(x - eps * d)) / (2 * eps)
    ad = sum(float(np.dot(j.owned(g, r), d[lm.cells[: lm.n_owned]])) for r, lm in enumerate(j.lms))
    assert abs(fd - ad) <= 1e-6 * max(abs(fd), 1.0), f"FD {fd!r} against the gradient {ad!r}"
    print(f"\n  np = {size}: {spans} owned cells with a contributor on another rank; FD {fd:.12e}")


def _assert_one_ring_short(
    distributed: "Callable[..., tuple[_Joined, np.ndarray]]",
    whole: "np.ndarray",
) -> "None":
    """Assert a halo one ring short misses the whole-mesh VJP.

    Args:
        distributed: The ranks' VJP at a ring count, joined.
        whole: The whole-mesh gradient.
    """

    def shallow(j: "_Joined") -> "Callable[[jax.Array], jax.Array]":
        upd, res = operators.halo_pair(j.exchange, j.ghost, "halo_nc")
        st = j.stencil(_stencil_r2)
        return lambda z: res(st(upd(z)))

    j1, g1 = distributed(3, shallow)
    moved = sum(
        int(np.count_nonzero(j1.owned(g1, r) != whole[lm.cells[: lm.n_owned]]))
        for r, lm in enumerate(j1.lms)
    )
    assert moved > 0, "a halo one ring short reproduced the whole-mesh VJP: the row cannot fire"


def _adjoint_dot_test() -> "Callable":
    """The adjoint dot test, from the np = 2 world's harness, which runs as a script.

    Returns:
        `adjoint_dot_test`, the harness loaded from its file.
    """
    path = pathlib.Path(__file__).parents[1] / "harness" / "halo_world.py"
    spec = importlib.util.spec_from_file_location("_halo_world", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.adjoint_dot_test


@pytest.mark.parametrize("size", (2, 3))
def test_the_ADJOINT_DOT_TEST_holds_on_the_distributed_step_and_FIRES_on_a_WRONG_TRANSPOSE(
    size: int,
) -> None:
    """The adjoint dot test holds on the distributed step and fires on a wrong transpose.

    `adjoint_dot_test` (one jvp, one vjp, ⟨J v, w⟩ against ⟨v, Jᵀ w⟩ over the ranks' owned rows)
    holds at round-off on the radius-2 step on 4-ring meshes, and raises on a wrong transpose: the
    same step with its restrict written as plain JAX, whose backward drops the ghost rows instead of
    exchanging them. It does not guard the depth (the program-level row does: at 2 rings it passed a
    step whose gradient was wrong).

    Args:
        size: The rank count.
    """
    mesh, part, _ = _fixture(size)
    x = np.random.default_rng(6).normal(size=mesh.n_cells)
    lms = [local_mesh(mesh, part, r, rings=4) for r in range(size)]
    j = _Joined(mesh, part, lms)
    xj = jnp.asarray(j.join(x))
    st = operators.halo_stencil(j.stencil(_stencil_r2), cast("Any", j), j.exchange)
    rel = _adjoint_dot_test()(st, xj, cast("Any", j), lambda s: s)
    print(f"\n  np = {size}: the radius-2 step on 4 rings, relative {rel:.2e}")
    upd, _ = operators.halo_pair(j.exchange, j.ghost, "dot_nc")
    inner = j.stencil(_stencil_r2)

    def wrong(z: "jax.Array") -> "jax.Array":
        return inner(upd(z)).at[j.ghost].set(0.0)  # a restrict whose backward exchanges nothing

    with pytest.raises(ValueError, match="is not its transpose"):
        _adjoint_dot_test()(wrong, xj, cast("Any", j), lambda s: s)


def test_the_STENCIL_RADIUS_is_DERIVED_along_each_path_and_NO_FINITE_RADIUS_is_REFUSED() -> None:
    """The stencil radius is derived along each path, and no finite radius is refused.

    Three conditions: the radius is derived at trace time along each array's path through
    `mesh/operators.py` (the most hops on any path; radii add along a path and do not add across
    independent ones); a neighbour access outside the operators is REFUSED, so the count cannot be
    bypassed; and an operation with no finite radius (a loop whose body hops, a reduction over the
    mesh axis) is REFUSED. With the derivation off the operators run their bodies, so production's
    program is unchanged.

    Raises:
        AssertionError: If an operation with no finite radius is not refused.
    """
    mesh, _, _ = _fixture(2)
    x = jnp.asarray(np.random.default_rng(7).normal(size=mesh.n_cells))
    edge = jnp.asarray(np.random.default_rng(8).normal(size=int(np.shape(mesh.cells_on_edge)[0])))

    def flux_only(z: "jax.Array") -> "jax.Array":
        return operators.divergence(mesh, operators.grad_edge(mesh, z) * jnp.asarray(mesh.dv_edge))

    def walk3(z: "jax.Array") -> "jax.Array":
        return jax.lax.scan(lambda c, _: (_stencil_r1(mesh, c), None), z, None, length=3)[0]

    radii = {
        "edge flux": operators.stencil_radius(flux_only, x),
        "r1": operators.stencil_radius(lambda z: _stencil_r1(mesh, z), x),
        "r2": operators.stencil_radius(lambda z: _stencil_r2(mesh, z), x),
        "r1 in a 3-step scan": operators.stencil_radius(walk3, x),
        "upwind with a given velocity": operators.stencil_radius(
            lambda z: operators.divergence(mesh, operators.upwind_to_edge(mesh, z, edge) * edge), x
        ),
        "two independent paths": operators.stencil_radius(
            lambda zz: (_stencil_r1(mesh, zz[0]), _stencil_r2(mesh, zz[1])), (x, x)
        ),
        "neighbour max": operators.stencil_radius(lambda z: operators.neighbor_max(mesh, z), x),
        "pointwise": operators.stencil_radius(lambda z: jnp.sin(z) * 2.0, x),
    }
    assert radii == {
        "edge flux": 1,
        "r1": 1,
        "r2": 2,
        "r1 in a 3-step scan": 3,
        "upwind with a given velocity": 1,
        "two independent paths": 2,
        "neighbour max": 1,
        "pointwise": 0,
    }, radii

    def hand_fill(z: "jax.Array") -> "jax.Array":
        # a flood fill written by hand, not through the operators' mesh-wide form
        seed, grow = z > 0, z > -1

        def body(c: "tuple[jax.Array, jax.Array]") -> tuple:
            r, _ = c
            new = r | (grow & operators.neighbor_any(mesh, r))
            return new, (new != r).any()

        return jax.lax.while_loop(lambda c: c[1], body, (seed, jnp.asarray(True)))[0]

    refused = {
        "a flood fill written by hand": lambda z: hand_fill(z).astype(z.dtype),
        "a global sum": lambda z: z - jnp.sum(z),
        "a global minimum (the CFL step)": lambda z: z * jnp.min(z),
        "a gather outside the operators": lambda z: z[jnp.asarray(mesh.cells_on_edge[:, 0])],
        "a scatter outside the operators": lambda z: z.at[0].add(1.0),
    }
    for what, fn in refused.items():
        with pytest.raises(operators.HaloReachError):
            operators.stencil_radius(fn, x)
            raise AssertionError(f"{what} was not refused")
    # The census: it does not stop at a refusal, it lists each one; the operators' own flood fill is
    # a mesh-wide collective, listed apart
    mixed = operators.stencil_census(
        lambda z: (
            _stencil_r1(mesh, z) * jnp.min(z)
            + operators.flood_fill(mesh, z > 0, z > -1).astype(z.dtype)
            + hand_fill(z).astype(z.dtype)
        ),
        x,
    )
    whys = [r["why"] for r in mixed["refusals"]]
    assert mixed["radius"] is None, mixed
    assert any("global reduction" in w for w in whys) and any("flood fill" in w for w in whys), whys
    assert all(r["where"] for r in mixed["refusals"]), "a refusal without its source line"
    assert [c["kind"] for c in mixed["collectives"]] == ["flood_fill"], mixed["collectives"]
    assert operators.stencil_census(lambda z: _stencil_r2(mesh, z), x) == {
        "radius": 2,
        "segment_radius": 2,
        "refusals": [],
        "collectives": [],
    }
    # a refusal is a segment boundary: r2 of z scaled by the global minimum of r1(z) reads the
    # deepest segment (2, z -> r2; the minimum's path restarts at it) and the radius of the
    # segment that ends at the minimum (1); a path with no boundary on it adds, as before
    split = operators.stencil_census(
        lambda z: _stencil_r2(mesh, z * jnp.min(_stencil_r1(mesh, z))), x
    )
    assert split["radius"] is None and split["segment_radius"] == 2, split
    assert [(r["primitive"], r["radius_in"]) for r in split["refusals"]] == [("reduce_min", 1)]
    # with the derivation off, nothing stands in: the operators' own program
    plain = jax.make_jaxpr(lambda z: _stencil_r2(mesh, z))(x)
    assert "mesh_hop" not in str(plain) and not operators.REACH.get()


def test_MESH_WIDE_ops_are_TODAYS_on_one_program_COLLECTIVES_REFUSED_without_a_form() -> None:
    """The step's mesh-wide operations are each written once, in `mesh/operators.py`.

    The step's mesh-wide operations (the CFL minimum and its argmin, the basin sums, the flood fill)
    written once in `mesh/operators.py`. On one program each is today's `jnp` expression, the same
    program; under the derivation each is a collective, a segment boundary the census lists apart
    from the refusals, and a segment ending at one counts toward the radius the halo's rings must
    cover; in a WORLD each is that world's form, and a world carrying none refuses at trace time
    rather than reduce one rank's rows.

    Raises:
        AssertionError: If an operation runs in a world without its form.
    """
    mesh, _, _ = _fixture(2)
    rng = np.random.default_rng(12)
    x = jnp.asarray(rng.normal(size=mesh.n_cells))
    t = jnp.asarray(rng.normal(size=(5, int(np.shape(mesh.cells_on_edge)[0]))))
    seg = jnp.asarray(np.arange(mesh.n_cells) % 3)
    pairs = {
        "min": (lambda v: operators.mesh_min(v), lambda v: jnp.min(v), t),
        "any": (lambda v: operators.mesh_any(v > 1.5), lambda v: jnp.any(v > 1.5), t),
        "argmin": (lambda v: operators.mesh_argmin(v), lambda v: jnp.argmin(jnp.ravel(v)), t),
        "segment_sum": (
            lambda v: operators.mesh_segment_sum(v, seg, 3),
            lambda v: jax.ops.segment_sum(v, seg, num_segments=3),
            x,
        ),
    }
    for kind, (hook, today, v) in pairs.items():
        assert np.array_equal(hook(v), today(v)), kind
        assert str(jax.make_jaxpr(hook)(v)) == str(jax.make_jaxpr(today)(v)), f"{kind}: not today's"
    # under the derivation: collectives, listed with the segment that ends at each
    c = operators.stencil_census(lambda z: z * operators.mesh_min(_stencil_r2(mesh, z)), x)
    assert c["refusals"] == [] and [k["kind"] for k in c["collectives"]] == ["min"], c
    assert [k["radius_in"] for k in c["collectives"]] == [2], c["collectives"]
    # ...and that segment is what the rings must cover: radius 2, not the 0 after the boundary
    assert operators.stencil_radius(lambda z: z * operators.mesh_min(_stencil_r2(mesh, z)), x) == 2
    fill = operators.stencil_census(
        lambda z: operators.flood_fill(mesh, z > 0, z > -1).astype(z.dtype), x
    )
    assert fill["radius"] == 0 and [k["kind"] for k in fill["collectives"]] == ["flood_fill"], fill

    # a law's own declaration (`mesh_wide`, the islands' phase 2): its body on one program, a
    # collective of its kind under the derivation, the segment before it counted
    def declared(z: "jax.Array") -> "jax.Array":
        return operators.mesh_wide(
            "law_loop",
            lambda m, v: jnp.cumsum(v),
            mesh,
            _stencil_r1(mesh, z),
            shape=(mesh.n_cells,),
            dtype=z.dtype,
        )

    assert np.array_equal(declared(x), jnp.cumsum(_stencil_r1(mesh, x)))
    law = operators.stencil_census(declared, x)
    assert law["refusals"] == [] and [(k["kind"], k["radius_in"]) for k in law["collectives"]] == [
        ("law_loop", 1)
    ], law

    # in a world: the world's form, and a world carrying none refuses at trace time
    class _World:
        @staticmethod
        def min(v: object) -> "jax.Array":
            return jnp.asarray(-7.0)

    token = operators.WORLD.set(_World())
    try:
        assert float(operators.mesh_min(t)) == -7.0
        for what, fn in {
            "any": lambda: operators.mesh_any(t > 0),
            "argmin": lambda: operators.mesh_argmin(t),
            "segment_sum": lambda: operators.mesh_segment_sum(x, seg, 3),
            "flood_fill": lambda: operators.flood_fill(mesh, x > 0, x > -1),
            "a law's declaration": lambda: declared(x),
        }.items():
            with pytest.raises(operators.HaloReachError, match="no distributed form"):
                jax.jit(fn)()
                raise AssertionError(f"{what} ran in a world without its form")
    finally:
        operators.WORLD.reset(token)


def test_the_DERIVATION_cannot_UNDER_COUNT_allowlist_rows_the_loop_condition_and_ONE_THREAD() -> (
    None
):
    """Four places the derivation could under-count silently, each red on a spelling that did.

    (1) the elementwise set is an allowlist, so a custom primitive or a convolution whose shapes
    match is REFUSED, not counted elementwise; (2) a slice, concatenate or pad on the mesh axis is
    refused unless the output rows are the input rows (a roll, ``x[1:] - x[:-1]``); (3) a while
    loop's condition is walked, so a trip count reducing over the mesh is refused; (4) the switch is
    per thread: an operator traced on another thread during a derivation runs its own body, as a
    host callback on XLA's threads would.

    Raises:
        AssertionError: If an operation is counted rather than refused.
    """
    from jax.extend import core as jex_core
    from jax.interpreters import mlir

    mesh, _, _ = _fixture(2)
    x = jnp.asarray(np.random.default_rng(9).normal(size=mesh.n_cells))
    opaque = jex_core.Primitive("opaque_same_shape")
    opaque.def_impl(lambda z: z)
    opaque.def_abstract_eval(lambda z: jax.core.ShapedArray(z.shape, z.dtype))
    mlir.register_lowering(opaque, mlir.lower_fun(lambda z: z, multiple_results=False))
    refused = {
        "a custom primitive whose shapes match": lambda z: opaque.bind(z) + z,
        "a convolution on the mesh axis": lambda z: jnp.convolve(z, jnp.ones(3), mode="same"),
        "a roll on the mesh axis": lambda z: jnp.roll(z, 1) - z,
        "x[1:] - x[:-1]": lambda z: z[1:] - z[:-1],
        # the summed carry starts independent of the input, so only the loop's own condition
        # reduces it (the predicate on the initial carry, traced outside the loop, reads zeros)
        "a loop whose condition sums the mesh": lambda z: jax.lax.while_loop(
            lambda c: jnp.sum(c[0]) < 1e6,
            lambda c: (c[1] * 0.5, c[1] * 1.5 + 1.0),
            (jnp.zeros_like(z), z),
        )[1],
    }
    for what, fn in refused.items():
        with pytest.raises(operators.HaloReachError):
            operators.stencil_radius(fn, x)
            raise AssertionError(f"{what} was counted, not refused")
    # rows unchanged on the mesh axis are fine: a slice of the trailing axis, a column pad
    xx = jnp.stack([x, x], axis=1)
    assert (
        operators.stencil_radius(lambda z: z[:, :1] + jnp.pad(z, ((0, 0), (0, 1)))[:, :1], xx) == 0
    )
    # (4) One thread: a trace on another thread during the derivation sees the operators' bodies
    seen = {}

    def other_thread() -> None:
        e = jnp.asarray(np.ones(int(np.shape(mesh.cells_on_edge)[0])))
        seen["jaxpr"] = str(jax.make_jaxpr(lambda f: operators.divergence(mesh, f))(e))

    def stencil(z: "jax.Array") -> "jax.Array":
        t = threading.Thread(target=other_thread)
        t.start()
        t.join()
        return _stencil_r1(mesh, z)

    assert operators.stencil_radius(stencil, x) == 1
    assert "mesh_hop" not in seen["jaxpr"] and "scatter" in seen["jaxpr"], (
        "a trace on another thread saw the derivation's switch"
    )


def test_the_MESH_AXIS_is_TRACKED_so_a_LAYERED_field_is_CLASSIFIED_and_its_REDUCTIONS_REFUSED() -> (
    None
):
    """The census's layered fields.

    The model's state carries ``T``, ``u_layer`` and the dissipation as
    ``(n_levels, n_cells|n_edges)``, cells on axis 1, and the step applies the operators layer by
    layer under `vmap`. The derivation tracks each value's mesh axis, so a layered step is
    classified (the batched hop carries its axis) and a reduction, slice or contraction is refused
    only along the axis that holds the cells. The defect this closes: the first census closed the
    layered leaves over as constants, so the CFL rule's minimum over ``u_layer`` read radius 0 with
    no refusal, and the temperature and continuity steps raised (no batching rule).

    Raises:
        AssertionError: If an operation is counted rather than refused.
    """
    mesh, _, _ = _fixture(2)
    n_e = int(np.shape(mesh.cells_on_edge)[0])
    rng = np.random.default_rng(11)
    t = jnp.asarray(rng.normal(size=(5, mesh.n_cells)))
    u = jnp.asarray(rng.normal(size=(5, n_e)))
    x = jnp.asarray(rng.normal(size=mesh.n_cells))

    def r1(z: "jax.Array") -> "jax.Array":
        return operators.divergence(mesh, operators.grad_edge(mesh, z) * jnp.asarray(mesh.dv_edge))

    def upwind(z: "jax.Array", v: "jax.Array") -> "jax.Array":
        return operators.divergence(mesh, operators.upwind_to_edge(mesh, z, v) * v)

    radii = {
        "r1 on each layer (vmap)": operators.stencil_radius(jax.vmap(r1), t, [1]),
        "r1 twice on each layer": operators.stencil_radius(jax.vmap(lambda z: r1(r1(z))), t, [1]),
        "nested vmap": operators.stencil_radius(jax.vmap(jax.vmap(r1)), jnp.stack([t, t]), [2]),
        "r1 on each layer, summed over the layers": operators.stencil_radius(
            lambda z: jax.vmap(r1)(z).sum(0), t, [1]
        ),
        "upwind on each layer with its velocity": operators.stencil_radius(
            lambda tv: jax.vmap(upwind)(*tv), (t, u), [1, 1]
        ),
        "column work (a level slice, a cumsum over levels)": operators.stencil_radius(
            lambda z: z[0] * z[-1] + jnp.cumsum(z, axis=0)[2], t, [1]
        ),
        "a column function mapped over the cells": operators.stencil_radius(
            jax.vmap(lambda c: jnp.cumsum(c) * c[0], in_axes=1, out_axes=1), t, [1]
        ),
        "cells moved to the front, r1 on each column": operators.stencil_radius(
            lambda z: jax.vmap(r1, in_axes=1, out_axes=1)(z.T), t, [1]
        ),
    }
    assert radii == {
        "r1 on each layer (vmap)": 1,
        "r1 twice on each layer": 2,
        "nested vmap": 1,
        "r1 on each layer, summed over the layers": 1,
        "upwind on each layer with its velocity": 1,
        "column work (a level slice, a cumsum over levels)": 0,
        "a column function mapped over the cells": 0,
        "cells moved to the front, r1 on each column": 1,
    }, radii
    refused = {
        "the CFL rule's minimum over the layered velocity": (
            lambda v: jnp.min(jnp.abs(v)) * jnp.ones(3),
            u,
        ),
        "a sum over the cells of a layered field": (lambda z: z.sum(1), t),
        "cells moved to the front, then summed over axis 0": (lambda z: z.T.sum(0), t),
        "a roll along the cells": (lambda z: jnp.roll(z, 1, axis=1) - z, t),
        "a cumsum along the cells": (lambda z: jnp.cumsum(z, axis=1), t),
        "a product contracting the cells": (lambda z: z @ jnp.ones(mesh.n_cells), t),
        "a gather outside the operators, on a layer": (
            lambda z: z[:, jnp.asarray(mesh.cells_on_edge[:, 0])],
            t,
        ),
    }
    for what, (fn, inp) in refused.items():
        with pytest.raises(operators.HaloReachError):
            operators.stencil_radius(fn, inp, [1])
            raise AssertionError(f"{what} was counted, not refused")
    # an outer product of two cell rows meets the cells against the cells: refused
    with pytest.raises(operators.HaloReachError):
        operators.stencil_radius(lambda z: jnp.outer(z, z).sum(1), x)
    # Gathers and scatters by their dimension numbers: a level written or read whole along the
    # cells, a per-cell level index paired row to row, a depth table read by a per-cell index
    # (the model's `.at[k].set`, `take_along_axis` and `z[i_sup]`) are counted
    depth = jnp.linspace(0.0, 1.0, 5)

    def level(z: "jax.Array") -> "jax.Array":
        return jnp.clip(jnp.floor(z * 2.0), 0, 4).astype(jnp.int32)

    tables = jnp.asarray(rng.normal(size=(5, mesh.n_cells)))  # a per-cell forcing, closed over
    counted = {
        "a level written whole": (lambda z: z.at[2].set(z[0] * 2.0), t, [1]),
        "a level of a 3-d tracer written whole": (
            lambda z: z.at[:, 2, :].set(z[:, 0, :]),
            jnp.stack([t, t]),
            [2],
        ),
        "the last interface pinned": (lambda z: z.at[-1].set(1.0), t, [1]),
        "a per-cell level index into the state, row to row": (
            lambda z: jnp.take_along_axis(z, level(z[0])[None, :], axis=0)[0],
            t,
            [1],
        ),
        "a per-cell level index into a closed-over forcing, row to row": (
            lambda z: jnp.take_along_axis(tables, level(z)[None, :], axis=0)[0],
            x,
            [0],
        ),
        "a depth table read by a per-cell index": (lambda z: depth[level(z)], x, [0]),
    }
    for what, (fn, inp, ax) in counted.items():
        assert operators.stencil_radius(fn, inp, ax) == 0, what
    refused_indexing = {
        # the cell index is the row's own (arange), which the program does not say: owed the
        # row-to-row form above, as `melt.ismip6_tf_at_draft` is
        "a forcing read at (level, arange(cells))": (
            lambda z: tables[level(z), jnp.arange(mesh.n_cells)],
            x,
        ),
        "a segment sum of the cells into basins": (
            lambda z: jax.ops.segment_sum(z, jnp.asarray(np.arange(mesh.n_cells) % 3), 3),
            x,
        ),
        "a mesh-sized table read by a per-cell index": (
            lambda z: jnp.asarray(mesh.area_cell)[level(z)],
            x,
        ),
        "rows written by index": (lambda z: z.at[jnp.asarray([0, 5])].set(0.0), x),
    }
    for what, (fn, inp) in refused_indexing.items():
        with pytest.raises(operators.HaloReachError):
            operators.stencil_radius(fn, inp)
            raise AssertionError(f"{what} was counted, not refused")
    # The defect, as the first census read it: the layered velocity closed over as a constant,
    # so the CFL minimum reads nothing; as an input at its mesh axis it is the reduction it is
    _assert_layered_census(u, x)
    # a mesh axis outside the leaf's rank is refused before anything is traced
    with pytest.raises(ValueError, match="one mesh axis per input leaf"):
        operators.stencil_radius(r1, x, [1])


def _assert_layered_census(
    u: "jax.Array",
    x: "jax.Array",
) -> "None":
    """Assert the census classifies a layered field and refuses its reduction.

    Args:
        u: The layered field.
        x: The cell field.
    """
    closed = operators.stencil_census(lambda z: z * jnp.min(jnp.abs(u)), x)
    assert closed == {"radius": 0, "segment_radius": 0, "refusals": [], "collectives": []}, closed
    passed = operators.stencil_census(lambda zv: zv[0] * jnp.min(jnp.abs(zv[1])), (x, u), [0, 1])
    assert passed["radius"] is None and [r["primitive"] for r in passed["refusals"]] == [
        "reduce_min"
    ], passed


def test_the_HALO_PAIR_composes_under_jit_jvp_grad_REMAT_and_jvp_of_grad_carrying_its_EFFECT() -> (
    None
):
    """The upgrade guard of the private JAX it rests on.

    The upgrade guard of the private JAX it rests on (`jax._src.effects`,
    `callback.emit_python_callback`): two independent halo updates in one checkpointed scan step
    compose under jit, jvp, grad, remat and jvp(grad); every traced form carries `HaloEffect`; and a
    single process issues them in program order. The order across ranks under real concurrent
    dispatch is the np = 2 world's row (`tests/petsc/test_halo_world.py`).
    """
    log = []

    def toy(label: str) -> "Callable[[np.ndarray], np.ndarray]":
        def exchange(z: "np.ndarray") -> "np.ndarray":
            log.append(label)
            y = np.array(z, copy=True)
            y[7:] = z[[1, 3, 5]]
            return y

        return exchange

    ghost = np.arange(7, 10)
    ua, ra = operators.halo_pair(toy("A"), ghost, "toy_a")
    toy_pair_inputs = _toy_pair_inputs(ghost, toy)

    def body(c: "tuple[jax.Array, jax.Array]", _: None) -> tuple:
        p, q = c
        return (
            ra(jnp.sin(ua(p)) * ua(p)),
            toy_pair_inputs.rb(jnp.cos(toy_pair_inputs.ub(q)) + toy_pair_inputs.ub(q)),
        ), None

    def walk(p: "jax.Array", q: "jax.Array", remat: bool = False) -> "jax.Array":
        f = jax.checkpoint(body) if remat else body
        (p, q), _ = jax.lax.scan(f, (p, q), None, length=3)
        return jnp.sum(toy_pair_inputs.wa * p) + jnp.sum(toy_pair_inputs.wb * q)

    eff = jax.make_jaxpr(lambda p, q: walk(p, q, True))(
        toy_pair_inputs.a, toy_pair_inputs.b
    ).effects
    assert any(isinstance(e, operators.HaloEffect) for e in eff), f"no HaloEffect in {eff}"
    log.clear()
    jax.jit(lambda p, q: body((p, q), None)[0])(toy_pair_inputs.a, toy_pair_inputs.b)
    assert log == ["A", "A", "B", "B"], f"one step's updates out of program order: {log}"
    forms = {
        "jit": lambda: jax.jit(walk)(toy_pair_inputs.a, toy_pair_inputs.b),
        "jvp": lambda: jax.jvp(
            walk, (toy_pair_inputs.a, toy_pair_inputs.b), (toy_pair_inputs.ta, toy_pair_inputs.tb)
        ),
        "grad": lambda: jax.grad(walk, (0, 1))(toy_pair_inputs.a, toy_pair_inputs.b),
        "grad remat": lambda: jax.grad(lambda p, q: walk(p, q, True), (0, 1))(
            toy_pair_inputs.a, toy_pair_inputs.b
        ),
        "jit jvp(grad) remat": lambda: jax.jit(
            lambda p, q: jax.jvp(jax.grad(lambda u: walk(u, q, True)), (p,), (toy_pair_inputs.ta,))
        )(toy_pair_inputs.a, toy_pair_inputs.b),
    }
    out = {k: jax.block_until_ready(f()) for k, f in forms.items()}
    g, gr = out["grad"], out["grad remat"]
    assert all(np.array_equal(np.asarray(u), np.asarray(v)) for u, v in zip(g, gr, strict=True)), (
        "the checkpointed gradient is not the plain one"
    )
    # forward over reverse against central FD of the gradient, through the remat scan
    _assert_jvp_of_grad_fd(toy_pair_inputs.a, toy_pair_inputs.b, out, toy_pair_inputs.ta, walk)


def _toy_pair_inputs(
    ghost: "np.ndarray",
    toy: "Callable[[str], Callable[[np.ndarray], np.ndarray]]",
) -> "types.SimpleNamespace":
    """The toy halo pair and its random inputs, tangents and weights.

    Args:
        ghost: The ghost rows.
        toy: The toy's whole-mesh walk.

    Returns:
        A namespace: ``a``, the first rank's input; ``b``, the second rank's input; ``rb``, the
        second rank's inputs, ghosts filled; ``ta``, the first rank's tangent; ``tb``, the second
        rank's tangent; ``ub``, the second rank's update; ``wa``, the first rank's weights; ``wb``,
        the second rank's weights.
    """
    ub, rb = operators.halo_pair(toy("B"), ghost, "toy_b")
    rng = np.random.default_rng(4)
    a, b, ta, tb, wa, wb = (jnp.asarray(rng.normal(size=10)) for _ in range(6))
    return types.SimpleNamespace(a=a, b=b, rb=rb, ta=ta, tb=tb, ub=ub, wa=wa, wb=wb)


def _assert_jvp_of_grad_fd(
    a: "jax.Array",
    b: "jax.Array",
    out: "dict[str, Any]",
    ta: "jax.Array",
    walk: "Callable[..., jax.Array]",
) -> "None":
    """Assert the remat jvp of the gradient matches its central FD.

    Args:
        a: The first rank's input.
        b: The second rank's input.
        out: Each form's output, by name.
        ta: The first rank's tangent.
        walk: The toy's walk over the pair.
    """
    eps = 1e-6
    gfun = jax.grad(lambda u: walk(u, b, True))
    fd = (gfun(a + eps * ta) - gfun(a - eps * ta)) / (2 * eps)
    assert np.allclose(
        np.asarray(out["jit jvp(grad) remat"][1]), np.asarray(fd), rtol=1e-6, atol=1e-8
    )
