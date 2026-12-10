"""Spatial operators on the MPAS mesh — pure, JIT/grad-safe gather/scatter.

These are the only functions that may consume ``Mesh`` index arrays. Everything is
differentiable JAX; no in-place mutation.
"""

import contextvars
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import effects as _jax_effects

from jaxmali.mesh.mesh import Mesh

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any

    from jax.typing import ArrayLike, DTypeLike

    from jaxmali.mesh.partition import LocalMesh

# The reach derivation: the halo depth.
#
# Every neighbour access goes through this module, so a step's reach is counted, not declared:
# :func:`stencil_radius` traces a stencil with `REACH` on, under which each neighbour operator
# below stands in as one `mesh_hop` primitive carrying the half-hops each field input crosses (cell
# -> edge 1, edge -> cell 1, cell -> cell 2), and walks the jaxpr. With `REACH` off (every other
# trace) the operators run their bodies and the program is unchanged. The switch is a context
# variable, so it holds only for the deriving thread: a host callback re-entering JAX on one of
# XLA's threads during a derivation traces the operators' own bodies.

REACH: contextvars.ContextVar = contextvars.ContextVar("jaxmali_mesh_reach", default=False)


#: the classification's census (:func:`stencil_census`): when set, a refusal is recorded and the
#: refused value's reach is unbounded, so one walk lists every operation a step owes a distributed
#: form
_CENSUS: contextvars.ContextVar = contextvars.ContextVar("jaxmali_mesh_census", default=None)
_UNBOUNDED = 1 << 20
#: the mesh's axis lengths during a derivation (:func:`stencil_radius`): a table indexed by a
#: value read from the mesh is a neighbour access when it has an axis of one of these lengths
_SIZES: contextvars.ContextVar = contextvars.ContextVar("jaxmali_mesh_sizes", default=frozenset())
#: the census's list of the step's mesh-wide collectives (:func:`mesh_min` and its kin, the flood
#: fill), each a segment boundary owed its distributed form
_COLLECTIVES: contextvars.ContextVar = contextvars.ContextVar(
    "jaxmali_mesh_collectives", default=None
)
#: the world a step runs in: None on one program, where every mesh-wide operation below is its `jnp`
#: expression. A distributed step sets it per rank to an object carrying each operation's
#: distributed form by kind; an operation whose form it does not carry raises at trace time rather
#: than reduce this rank's rows alone.
WORLD: contextvars.ContextVar = contextvars.ContextVar("jaxmali_mesh_world", default=None)


class _Refused(Exception):
    pass


class HaloReachError(ValueError):
    """A stencil the halo cannot carry.

    A neighbour access outside `mesh/operators.py`, or an operation with no finite radius (a loop
    whose body hops, a reduction over the mesh axis).
    """


def _hop_primitive() -> "jax.extend.core.Primitive":
    from jax.extend import core as jex_core
    from jax.interpreters import batching

    p = jex_core.Primitive("mesh_hop")
    p.def_abstract_eval(lambda *xs, shape, dtype, adds, axis: jax.core.ShapedArray(shape, dtype))

    def batch(
        args: tuple,
        dims: tuple,
        *,
        shape: tuple,
        dtype: "DTypeLike",
        adds: tuple,
        axis: int,
    ) -> tuple:
        # the operator applied to each element of a batch (a layer of a layered field): one more,
        # leading, axis, so the output's mesh axis moves one place
        size = next(np.shape(a)[d] for a, d in zip(args, dims, strict=True) if d is not None)
        return p.bind(*args, shape=(size, *shape), dtype=dtype, adds=adds, axis=axis + 1), 0

    batching.primitive_batchers[p] = batch
    return p


_hop_p = _hop_primitive()


def _hop(shape: tuple, dtype: "np.dtype", *inputs: tuple) -> jax.Array:
    """Under the derivation only.

    A neighbour operator's output, of ``shape`` and ``dtype`` with its mesh axis leading, as one
    primitive over its field inputs, each paired with the half-hops it crosses.

    Args:
        shape: The output's shape.
        dtype: The output's dtype.
        *inputs: Each field input, paired with the half-hops it crosses.

    Returns:
        The output, as one primitive.
    """
    xs = [jnp.asarray(x) for x, _ in inputs]
    adds = tuple(int(a) for _, a in inputs)
    return _hop_p.bind(*xs, shape=tuple(shape), dtype=jnp.dtype(dtype), adds=adds, axis=0)


def _collective_primitive() -> "jax.extend.core.Primitive":
    from jax.extend import core as jex_core
    from jax.interpreters import batching

    p = jex_core.Primitive("mesh_collective")
    p.def_abstract_eval(lambda *xs, shape, dtype, kind, axis: jax.core.ShapedArray(shape, dtype))

    def batch(
        args: tuple,
        dims: tuple,
        *,
        shape: tuple,
        dtype: "DTypeLike",
        kind: str,
        axis: int | None,
    ) -> tuple:
        size = next(np.shape(a)[d] for a, d in zip(args, dims, strict=True) if d is not None)
        moved = None if axis is None else axis + 1
        return p.bind(*args, shape=(size, *shape), dtype=dtype, kind=kind, axis=moved), 0

    batching.primitive_batchers[p] = batch
    return p


_collective_p = _collective_primitive()


def _collective(
    kind: str, shape: tuple, dtype: "DTypeLike", axis: int | None, *inputs: "jax.Array"
) -> jax.Array:
    """Under the derivation only.

    A MESH-wide operation with a distributed form (a reduction, a flood fill), as one primitive. Its
    output is valid on every local row once its form has run, so the walk reads it as a segment
    boundary (reach 0) and the census lists it as a collective owed its world form, never as a
    refusal.

    Args:
        kind: The operation's kind.
        shape: The output's shape.
        dtype: The output's dtype.
        axis: The output's mesh axis, or None.
        *inputs: The operation's inputs.

    Returns:
        The output, as one primitive.
    """
    xs = [jnp.asarray(x) for x in inputs]
    return _collective_p.bind(*xs, shape=tuple(shape), dtype=jnp.dtype(dtype), kind=kind, axis=axis)


#: primitives that index a mesh array by rows: a neighbour access outside the operators (a
#: gather or scatter is classified by its dimension numbers below, and refused on the mesh rows)
_SCATTERS = {
    "scatter",
    "scatter-add",
    "scatter_add",
    "scatter-mul",
    "scatter_mul",
    "scatter-min",
    "scatter_min",
    "scatter-max",
    "scatter_max",
}
_ROW_INDEXING = {
    "select_and_scatter_add",
    "select_and_gather_add",
    "reduce_window_sum",
    "reduce_window_max",
    "reduce_window_min",
    "reduce_window",
    "pure_callback",
    "io_callback",
}
_REDUCTIONS = {
    "reduce_sum",
    "reduce_max",
    "reduce_min",
    "reduce_prod",
    "reduce_and",
    "reduce_or",
    "reduce_xor",
    "argmax",
    "argmin",
}
#: along one axis, named by a parameter: fine on any axis but the mesh's
_ALONG_AXIS = {
    "cumsum": "axis",
    "cumprod": "axis",
    "cummax": "axis",
    "cummin": "axis",
    "cumlogsumexp": "axis",
    "sort": "dimension",
    "split": "axis",
}
#: elementwise on the mesh axis, an allowlist: anything not here and not handled by name below is
#: refused (a custom primitive, the FO node's family, a linear solve, a convolution, linear
#: algebra), since a false refusal costs a read and a false pass a wrong gradient
_ELEMENTWISE = {
    "add",
    "add_any",
    "sub",
    "mul",
    "div",
    "rem",
    "pow",
    "integer_pow",
    "max",
    "min",
    "neg",
    "sign",
    "floor",
    "ceil",
    "round",
    "is_finite",
    "exp",
    "exp2",
    "log",
    "log1p",
    "expm1",
    "tanh",
    "logistic",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sinh",
    "cosh",
    "asinh",
    "acosh",
    "atanh",
    "sqrt",
    "rsqrt",
    "cbrt",
    "abs",
    "square",
    "erf",
    "erfc",
    "erf_inv",
    "lgamma",
    "digamma",
    "select_n",
    "clamp",
    "convert_element_type",
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "and",
    "or",
    "not",
    "xor",
    "nextafter",
    "copy",
    "copy_p",
    "reduce_precision",
    "real",
    "imag",
    "conj",
    "stop_gradient",
}
#: calls whose body is the same program, walked in place
_CALLS = {
    "pjit",
    "closed_call",
    "core_call",
    "remat",
    "checkpoint",
    "custom_jvp_call",
    "custom_vjp_call",
    "custom_vjp_call_jaxpr",
}


def _sub_jaxpr(eqn: "jax.extend.core.JaxprEqn") -> tuple:
    for key in ("jaxpr", "call_jaxpr", "fun_jaxpr"):
        sub = eqn.params.get(key)
        if sub is not None:
            return (
                (sub.jaxpr, [None] * len(sub.jaxpr.constvars))
                if hasattr(sub, "jaxpr")
                else (
                    sub,
                    [None] * len(sub.constvars),
                )
            )
    return None, None


def _walk(jaxpr: "jax.extend.core.Jaxpr", in_h: list, const_h: list) -> list:
    """Each variable's reach in half-hops and its mesh axis.

    Each variable's ``(reach in half-hops, its mesh axis)``, or None where it does not depend on
    the stencil's inputs. The mesh axis is tracked, never assumed leading: a layered field carries
    its cells on axis 1, a `vmap` over layers moves them, and a reduction, slice or index is global
    only along the axis that holds the cells. A value a census refusal produces reads ``_UNBOUNDED``
    and keeps its inputs' mesh axis where its operation keeps one (:func:`after_refusal`), so the
    census goes on classifying what reads it and lists every site that owes a form, not the first of
    a chain.

    Args:
        jaxpr: The step's jaxpr.
        in_h: Each input's reach and mesh axis, or None.
        const_h: Each constant's reach and mesh axis, or None.

    Returns:
        Each output's reach and mesh axis, or None.
    """
    walk_state = _walk_state()

    gather_axis = _gather_axis_rule(walk_state.refuse)

    scatter_axis = _scatter_axis_rule(walk_state.refuse)

    rule = _eqn_rule(
        walk_state.blank, walk_state.join, walk_state.refuse, gather_axis, scatter_axis
    )

    for v, h in zip(jaxpr.constvars, const_h, strict=True):
        walk_state.env[v] = h
    for v, h in zip(jaxpr.invars, in_h, strict=True):
        walk_state.env[v] = h
    for eqn in jaxpr.eqns:
        try:
            outs = rule(eqn, [walk_state.read(v) for v in eqn.invars])
        except _Refused:
            outs = walk_state.after_refusal(eqn, [walk_state.read(v) for v in eqn.invars])
        for v, h in zip(eqn.outvars, outs, strict=True):
            walk_state.env[v] = h
    return [walk_state.read(v) for v in jaxpr.outvars]


def _eqn_rule(
    blank: "Callable[..., Any]",
    join: "Callable[..., Any]",
    refuse: "Callable[..., Any]",
    gather_axis: "Callable[..., int]",
    scatter_axis: "Callable[..., int]",
) -> "Callable[[jax.extend.core.JaxprEqn, list], list]":
    """An equation's reach and mesh axis from its inputs', as a rule of the walk.

    Args:
        blank: The walk's no-reach for a number of outputs.
        join: The walk's join of two reaches at an equation.
        refuse: The walk's refusal of an equation, with its reason.
        gather_axis: A gather's output mesh axis.
        scatter_axis: A scatter's output mesh axis.

    Returns:
        The rule: an equation and its inputs' reaches and mesh axes to its outputs'.
    """

    def rule(eqn: "jax.extend.core.JaxprEqn", hs: list) -> list:
        name, p, n_out = eqn.primitive.name, eqn.params, len(eqn.outvars)

        def shape(i: int) -> tuple:
            return cast("Any", eqn.invars[i].aval).shape

        if any(isinstance(e, HaloEffect) for e in eqn.effects):
            refuse(
                eqn,
                "is a halo update inside a stencil (one update and one restrict each)",
            )
        dep = [h for h in hs if h is not None]
        if not dep:
            return blank(n_out)
        if name == "mesh_hop":
            adds = zip(hs, p["adds"], strict=True)
            return [
                (
                    min(_UNBOUNDED, max(h[0] + a for h, a in adds if h is not None)),
                    p["axis"],
                )
            ]
        if name == "mesh_collective":
            return _collective_rule(eqn, p, dep)
        # the inputs whose mesh axis is known; a value with none (only a census refusal's: a
        # reduction's replicated result) carries its reach and adds no refusal of its own
        known = [(i, h[1]) for i, h in enumerate(hs) if h is not None and h[1] is not None]
        reach = min(_UNBOUNDED, max(h[0] for h in dep))
        if not known:
            return [(reach, None)] * n_out
        return _structured_rule(
            eqn,
            hs,
            p,
            known,
            name,
            reach,
            n_out,
            shape,
            blank,
            join,
            refuse,
            gather_axis,
            scatter_axis,
        )

    return rule


def _collective_rule(
    eqn: "jax.extend.core.JaxprEqn",
    p: "dict[str, Any]",
    dep: "list",
) -> "list":
    """A mesh collective's reach: a boundary, so what reads it starts at reach 0.

    The census, where one is open, records the collective's kind, its place and its
    radius.

    Args:
        eqn: The equation.
        p: The equation's parameters.
        dep: The inputs' reaches and mesh axes that depend on the stencil.

    Returns:
        Each output's reach and mesh axis, or None.
    """
    # a boundary: its form runs between segments, so what reads it starts at reach 0
    census = _COLLECTIVES.get()
    if census is not None:
        from jax._src import source_info_util

        census.append(
            {
                "kind": p["kind"],
                "where": source_info_util.summarize(eqn.source_info),
                "radius_in": (min(_UNBOUNDED, max(h[0] for h in dep)) + 1) // 2,
            }
        )
    return [(0, p["axis"])]


def _structured_rule(
    eqn: "jax.extend.core.JaxprEqn",
    hs: "list",
    p: "dict[str, Any]",
    known: "list[tuple[int, Any]]",
    name: "str",
    reach: "int",
    n_out: "int",
    shape: "Callable[[int], tuple]",
    blank: "Callable[..., Any]",
    join: "Callable[..., Any]",
    refuse: "Callable[..., Any]",
    gather_axis: "Callable[..., int]",
    scatter_axis: "Callable[..., int]",
) -> "list":
    """An equation's reach and mesh axis where an input's mesh axis is known.

    Args:
        eqn: The equation.
        hs: Each input's reach and mesh axis, or None.
        p: The equation's parameters.
        known: Each input whose mesh axis is known, by position, with that axis.
        name: The primitive's name.
        reach: The inputs' greatest reach in half-hops.
        n_out: The equation's number of outputs.
        shape: An input's shape, by position.
        blank: The walk's no-reach for a number of outputs.
        join: The walk's join of two reaches at an equation.
        refuse: The walk's refusal of an equation, with its reason.
        gather_axis: A gather's output mesh axis.
        scatter_axis: A scatter's output mesh axis.

    Returns:
        Each output's reach and mesh axis, or None.
    """
    if name == "cond":
        return _cond_rule(eqn, hs, p, blank, join)
    if name == "scan":
        return _scan_rule(eqn, hs, p, known, blank, join, refuse)
    if name == "while":
        return _while_rule(eqn, hs, p, blank, join, refuse)
    if name in _CALLS and _sub_jaxpr(eqn)[0] is not None:
        sub, ch = _sub_jaxpr(eqn)
        return _walk(sub, hs[len(hs) - len(sub.invars) :], ch)
    return _indexed_rule(
        eqn, p, known, name, reach, n_out, shape, refuse, gather_axis, scatter_axis
    )


def _cond_rule(
    eqn: "jax.extend.core.JaxprEqn",
    hs: "list",
    p: "dict[str, Any]",
    blank: "Callable[..., Any]",
    join: "Callable[..., Any]",
) -> "list":
    """A `cond`'s reach: its branches joined, and the predicate's where it reads the mesh.

    Args:
        eqn: The equation.
        hs: Each input's reach and mesh axis, or None.
        p: The equation's parameters.
        blank: The walk's no-reach for a number of outputs.
        join: The walk's join of two reaches at an equation.

    Returns:
        Each output's reach and mesh axis, or None.
    """
    branches = [_walk(b.jaxpr, hs[1:], blank(len(b.jaxpr.constvars))) for b in p["branches"]]
    outs = []
    for col in zip(*branches, strict=True):
        o = None
        for x in col:
            o = join(eqn, o, x)
        if hs[0] is not None:
            # a branch chosen by a mesh-dependent predicate reads what the predicate read
            o = (hs[0][0], None) if o is None else (max(o[0], hs[0][0]), o[1])
        outs.append(o)
    return outs


def _scan_rule(
    eqn: "jax.extend.core.JaxprEqn",
    hs: "list",
    p: "dict[str, Any]",
    known: "list[tuple[int, Any]]",
    blank: "Callable[..., Any]",
    join: "Callable[..., Any]",
    refuse: "Callable[..., Any]",
) -> "list":
    """A `scan`'s reach: its body walked to the carries' fixed point, its outputs stacked.

    Args:
        eqn: The equation.
        hs: Each input's reach and mesh axis, or None.
        p: The equation's parameters.
        known: Each input whose mesh axis is known, by position, with that axis.
        blank: The walk's no-reach for a number of outputs.
        join: The walk's join of two reaches at an equation.
        refuse: The walk's refusal of an equation, with its reason.

    Returns:
        Each output's reach and mesh axis, or None.
    """
    nc, nk = p["num_consts"], p["num_carry"]
    body, length = p["jaxpr"], int(p["length"])
    consts, carry, xs = hs[:nc], hs[nc : nc + nk], hs[nc + nk :]
    if any(i >= nc + nk and ax == 0 for i, ax in known):
        refuse(eqn, "scans over a mesh array's rows: no finite radius")
    # each iteration sees one slice of xs along its leading axis
    xs = [None if h is None else (h[0], None if h[1] is None else h[1] - 1) for h in xs]
    ys = blank(len(body.jaxpr.outvars) - nk)
    for _ in range(min(length, 64)):
        res = _walk(body.jaxpr, consts + carry + xs, blank(len(body.jaxpr.constvars)))
        ys = [join(eqn, a, b) for a, b in zip(ys, res[nk:], strict=True)]
        if res[:nk] == carry:
            break
        carry = res[:nk]
    else:
        if length > 64:
            refuse(eqn, "accumulates reach over more than 64 iterations")
    # the stacked outputs gain the leading (iteration) axis
    return carry + [None if h is None else (h[0], None if h[1] is None else h[1] + 1) for h in ys]


def _while_rule(
    eqn: "jax.extend.core.JaxprEqn",
    hs: "list",
    p: "dict[str, Any]",
    blank: "Callable[..., Any]",
    join: "Callable[..., Any]",
    refuse: "Callable[..., Any]",
) -> "list":
    """A `while` loop's reach: the carries' fixed point, its condition walked at it.

    Args:
        eqn: The equation.
        hs: Each input's reach and mesh axis, or None.
        p: The equation's parameters.
        blank: The walk's no-reach for a number of outputs.
        join: The walk's join of two reaches at an equation.
        refuse: The walk's refusal of an equation, with its reason.

    Returns:
        Each output's reach and mesh axis, or None.
    """
    cn, bn = p["cond_nconsts"], p["body_nconsts"]
    body, cond = p["body_jaxpr"], p["cond_jaxpr"]
    carry = hs[cn + bn :]
    # The fixed point of the carries' reach: a carry may come to depend on the inputs (no
    # reach to reach 0), but a reach that grows through the body has no finite bound.
    for _ in range(len(carry) + 1):
        res = _walk(
            body.jaxpr,
            hs[cn : cn + bn] + carry,
            blank(len(body.jaxpr.constvars)),
        )
        if any(
            c is not None and r is not None and r[0] > c[0] for c, r in zip(carry, res, strict=True)
        ):
            refuse(
                eqn,
                "is a loop whose body hops (a flood fill): no finite radius",
            )
        new = [join(eqn, c, r) for c, r in zip(carry, res, strict=True)]
        if new == carry:
            break
        carry = new
    # the condition too, at that fixed point: a trip count that reduces over the mesh is
    # a global reduction
    _walk(cond.jaxpr, hs[:cn] + carry, blank(len(cond.jaxpr.constvars)))
    return carry


def _indexed_rule(
    eqn: "jax.extend.core.JaxprEqn",
    p: "dict[str, Any]",
    known: "list[tuple[int, Any]]",
    name: "str",
    reach: "int",
    n_out: "int",
    shape: "Callable[[int], tuple]",
    refuse: "Callable[..., Any]",
    gather_axis: "Callable[..., int]",
    scatter_axis: "Callable[..., int]",
) -> "list":
    """An indexing, product or axis-wise equation's reach and mesh axis.

    Args:
        eqn: The equation.
        p: The equation's parameters.
        known: Each input whose mesh axis is known, by position, with that axis.
        name: The primitive's name.
        reach: The inputs' greatest reach in half-hops.
        n_out: The equation's number of outputs.
        shape: An input's shape, by position.
        refuse: The walk's refusal of an equation, with its reason.
        gather_axis: A gather's output mesh axis.
        scatter_axis: A scatter's output mesh axis.

    Returns:
        Each output's reach and mesh axis, or None.
    """
    if name == "gather":
        return [(reach, gather_axis(eqn, known))]
    if name in _SCATTERS:
        return [(reach, scatter_axis(eqn, known))]
    if name in _ROW_INDEXING:
        refuse(eqn, "indexes a mesh array by rows outside mesh/operators.py")
    if name == "dot_general":
        return _dot_general_rule(eqn, p, known, reach, n_out, shape, refuse)
    return _axis_rule(eqn, p, known, name, reach, n_out, shape, refuse)


def _dot_general_rule(
    eqn: "jax.extend.core.JaxprEqn",
    p: "dict[str, Any]",
    known: "list[tuple[int, Any]]",
    reach: "int",
    n_out: "int",
    shape: "Callable[[int], tuple]",
    refuse: "Callable[..., Any]",
) -> "list":
    """A `dot_general`'s reach and mesh axis.

    The mesh axis must ride through as a batch or free dimension, never be contracted,
    and two mesh arrays may meet only row against row (a shared batch dimension).

    Args:
        eqn: The equation.
        p: The equation's parameters.
        known: Each input whose mesh axis is known, by position, with that axis.
        reach: The inputs' greatest reach in half-hops.
        n_out: The equation's number of outputs.
        shape: An input's shape, by position.
        refuse: The walk's refusal of an equation, with its reason.

    Returns:
        Each output's reach and mesh axis, or None.
    """
    # the mesh axis must ride through as a batch or free dimension, never be contracted,
    # and two mesh arrays may meet only row against row (a shared batch dimension)
    (lc, rc), (lb, rb) = p["dimension_numbers"]
    lfree = [d for d in range(len(shape(0))) if d not in (*lc, *lb)]
    rfree = [d for d in range(len(shape(1))) if d not in (*rc, *rb)]
    places = set()
    for i, a in known:
        contract, batch, free, base = (
            (lc, lb, lfree, len(lb)) if i == 0 else (rc, rb, rfree, len(lb) + len(lfree))
        )
        if a in tuple(contract):
            refuse(eqn, "contracts the mesh axis (a global reduction)")
        places.add(
            ("batch", tuple(batch).index(a))
            if a in tuple(batch)
            else ("free", base + free.index(a))
        )
    if len(places) > 1 or (len(known) > 1 and next(iter(places))[0] != "batch"):
        refuse(eqn, "multiplies two mesh arrays across their rows")
    return [(reach, next(iter(places))[1])] * n_out


def _axis_rule(
    eqn: "jax.extend.core.JaxprEqn",
    p: "dict[str, Any]",
    known: "list[tuple[int, Any]]",
    name: "str",
    reach: "int",
    n_out: "int",
    shape: "Callable[[int], tuple]",
    refuse: "Callable[..., Any]",
) -> "list":
    """An equation's reach and mesh axis where its inputs share one mesh axis.

    Args:
        eqn: The equation.
        p: The equation's parameters.
        known: Each input whose mesh axis is known, by position, with that axis.
        name: The primitive's name.
        reach: The inputs' greatest reach in half-hops.
        n_out: The equation's number of outputs.
        shape: An input's shape, by position.
        refuse: The walk's refusal of an equation, with its reason.

    Returns:
        Each output's reach and mesh axis, or None.
    """
    axes = {ax for _, ax in known}
    if len(axes) > 1:
        refuse(eqn, "combines arrays whose mesh axes differ")
    (ax,) = axes
    if name in _REDUCTIONS:
        if ax in tuple(p["axes"]):
            refuse(
                eqn,
                "reduces over the mesh axis (a global reduction): no finite radius",
            )
        ax -= sum(a < ax for a in p["axes"])
    else:
        ax = _axis_moved(eqn, p, name, ax, known, shape, refuse)
    if not all(ax < len(cast("Any", v.aval).shape) for v in eqn.outvars):
        refuse(eqn, "drops the mesh axis")
    return [(reach, ax)] * n_out


def _axis_moved(
    eqn: "jax.extend.core.JaxprEqn",
    p: "dict[str, Any]",
    name: "str",
    ax: "int",
    known: "list[tuple[int, Any]]",
    shape: "Callable[[int], tuple]",
    refuse: "Callable[..., Any]",
) -> "int":
    """The mesh axis through an operation that moves, keeps or refuses it.

    Args:
        eqn: The equation.
        p: The equation's parameters.
        name: The primitive's name.
        ax: The mesh axis of the inputs.
        known: Each input whose mesh axis is known, by position, with that axis.
        shape: An input's shape, by position.
        refuse: The walk's refusal of an equation, with its reason.

    Returns:
        The output's mesh axis.
    """
    if name in _ALONG_AXIS:
        if p[_ALONG_AXIS[name]] == ax:
            refuse(eqn, "scans, sorts or splits along the mesh axis")
    elif name == "rev":
        if ax in tuple(p["dimensions"]):
            refuse(eqn, "reverses the mesh axis")
    elif name == "transpose":
        ax = tuple(p["permutation"]).index(ax)
    elif name == "broadcast_in_dim":
        ax = tuple(p["broadcast_dimensions"])[ax]
    elif name == "squeeze":
        if ax in tuple(p["dimensions"]):
            refuse(eqn, "squeezes out the mesh axis (a single row selected by index)")
        ax -= sum(d < ax for d in p["dimensions"])
    else:
        ax = _rows_kept(eqn, p, name, ax, known, shape, refuse)
    return ax


def _rows_kept(
    eqn: "jax.extend.core.JaxprEqn",
    p: "dict[str, Any]",
    name: "str",
    ax: "int",
    known: "list[tuple[int, Any]]",
    shape: "Callable[[int], tuple]",
    refuse: "Callable[..., Any]",
) -> "int":
    """The mesh axis through a reshape, a slice or an elementwise operation.

    Args:
        eqn: The equation.
        p: The equation's parameters.
        name: The primitive's name.
        ax: The mesh axis of the inputs.
        known: Each input whose mesh axis is known, by position, with that axis.
        shape: An input's shape, by position.
        refuse: The walk's refusal of an equation, with its reason.

    Returns:
        The output's mesh axis.
    """
    if name == "reshape":
        # the mesh axis must survive as one output axis with the same extent before it
        src, dst = shape(0), cast("Any", eqn.outvars[0].aval).shape
        lead = int(np.prod(src[:ax]))
        hit = [j for j in range(len(dst)) if int(np.prod(dst[:j])) == lead and dst[j] == src[ax]]
        if p.get("dimensions") is not None or not hit:
            refuse(eqn, "reshapes the mesh axis")
        ax = hit[0]
    elif name in (
        "slice",
        "pad",
        "concatenate",
        "dynamic_slice",
        "dynamic_update_slice",
    ):
        # only when the output's rows are the input's rows: x[1:] - x[:-1], a roll, a pad or a
        # write on the mesh axis reads or moves a neighbouring row by index arithmetic
        rows = cast("Any", eqn.outvars[0].aval).shape[ax]
        same = (
            (
                name == "slice"
                and p["start_indices"][ax] == 0
                and p["limit_indices"][ax] == rows
                and (p["strides"] is None or p["strides"][ax] == 1)
            )
            or (name == "concatenate" and p["dimension"] != ax)
            or (name == "pad" and tuple(p["padding_config"][ax]) == (0, 0, 0))
            or (name == "dynamic_slice" and all(i == 0 for i, _ in known) and shape(0)[ax] == rows)
            or (
                name == "dynamic_update_slice"
                and all(i in (0, 1) for i, _ in known)
                and shape(1)[ax] == rows
            )
        )
        if not same:
            refuse(eqn, "selects or shifts rows on the mesh axis by index arithmetic")
    elif name not in _ELEMENTWISE:
        refuse(eqn, "is not classified for the halo (not on the elementwise allowlist)")
    return ax


def _walk_state() -> "types.SimpleNamespace":
    """The walk's environment and its readers, joiners and refusal.

    Returns:
        A namespace: ``after_refusal``, the walk's handler for an equation after a refusal;
        ``blank``, the reach of an array no mesh axis reaches; ``env``, the walk's environment: each
        variable's reach; ``join``, the join of two reaches; ``read``, the reach of a variable or
        literal; ``refuse``, the refusal, naming the equation and why.
    """
    env: dict = {}

    def read(v: "jax.extend.core.Var | jax.extend.core.Literal") -> tuple | None:
        return env.get(v) if not hasattr(v, "val") else None

    def refuse(eqn: "jax.extend.core.JaxprEqn", why: str) -> None:
        from jax._src import source_info_util

        where = source_info_util.summarize(eqn.source_info)
        census = _CENSUS.get()
        if census is not None:
            census.append({"primitive": eqn.primitive.name, "why": why, "where": where})
            raise _Refused
        raise HaloReachError(f"halo_stencil: `{eqn.primitive.name}` {why} ({where})")

    def join(eqn: "jax.extend.core.JaxprEqn", a: tuple | None, b: tuple | None) -> tuple | None:
        """The larger reach of two values bound for one output; their mesh axes must agree.

        Args:
            eqn: The jaxpr equation.
            a: One value's reach and mesh axis, or None.
            b: The other's.

        Returns:
            The larger reach with the shared axis, or None.
        """
        if a is None or b is None:
            return a if b is None else b
        axes = {h[1] for h in (a, b) if h[1] is not None}
        if len(axes) > 1:
            refuse(eqn, "returns a mesh array whose mesh axis differs by path")
        return (min(_UNBOUNDED, max(a[0], b[0])), axes.pop() if axes else None)

    def blank(n: int) -> list:
        return [None] * n

    def after_refusal(eqn: "jax.extend.core.JaxprEqn", hs: list) -> list:
        """A census refusal is a segment boundary.

        Its distributed form (a collective) and a halo update after it restart the reach at 0, and
        the segment it ends is recorded with the refusal (``radius_in``). Each output keeps its
        inputs' one mesh axis where the output still has it, so what reads it is classified too;
        none after a reduction, a contraction or a gather, which remove or replace it.

        Args:
            eqn: The jaxpr equation.
            hs: Each input's reach and mesh axis, or None.

        Returns:
            Each output's reach and mesh axis, or None.
        """
        reach_in = max((h[0] for h in hs if h is not None), default=0)
        _CENSUS.get()[-1]["radius_in"] = (min(reach_in, _UNBOUNDED) + 1) // 2
        name = eqn.primitive.name
        if name in _SCATTERS:
            # a scatter's output is its operand's shape: only the operand's axis carries over
            hs = hs[:1]
        axes = {h[1] for h in hs if h is not None and h[1] is not None}
        keeps = len(axes) == 1 and name not in (*_REDUCTIONS, "dot_general", "gather")
        ax = next(iter(axes)) if keeps else None
        return [
            (0, ax if ax is not None and ax < len(cast("Any", v.aval).shape) else None)
            for v in eqn.outvars
        ]

    return types.SimpleNamespace(
        after_refusal=after_refusal,
        blank=blank,
        env=env,
        join=join,
        read=read,
        refuse=refuse,
    )


def _gather_axis_rule(
    refuse: "Callable[..., None]",
) -> "Callable[..., int]":
    """The rule giving a gather's output axis that carries the mesh axis.

    Args:
        refuse: The refusal, naming the equation and why.

    Returns:
        The rule giving a gather's mesh axis.
    """

    def gather_axis(eqn: "jax.extend.core.JaxprEqn", known: list) -> int:
        """Whether a gather keeps each output row on its own mesh row.

        A gather keeps each output row on its own mesh row when the mesh axis rides through whole
        (a full window) or row to row (a batching dimension paired with the index's, as
        `take_along_axis` writes a per-cell level index); an index read from the mesh into a table
        is local only when the table has no mesh-sized axis (a depth or basin table).

        Args:
            eqn: The jaxpr equation.
            known: Each mesh-carrying input's position and mesh axis.

        Returns:
            The output's mesh axis.
        """
        d, sizes = eqn.params["dimension_numbers"], _SIZES.get()
        op, ind = (
            cast("Any", eqn.invars[0].aval).shape,
            cast("Any", eqn.invars[1].aval).shape,
        )
        # the output's non-offset axes are the index's batch axes in order (its last is the vector)
        batch_pos = [
            k for k in range(len(cast("Any", eqn.outvars[0].aval).shape)) if k not in d.offset_dims
        ]
        window = [
            k
            for k in range(len(op))
            if k not in d.collapsed_slice_dims and k not in d.operand_batching_dims
        ]
        places = set()
        for i, a in known:
            if i == 0 and a in d.start_index_map:
                refuse(eqn, "indexes a mesh array by rows outside mesh/operators.py")
            elif i == 0 and a in d.operand_batching_dims:
                k = d.start_indices_batching_dims[d.operand_batching_dims.index(a)]
                places.add(batch_pos[k])
            elif i == 0:
                if eqn.params["slice_sizes"][a] != op[a]:
                    refuse(eqn, "selects rows on the mesh axis by index arithmetic")
                places.add(d.offset_dims[window.index(a)])
            elif a == len(ind) - 1:
                refuse(eqn, "indexes by a mesh array's rows")
            else:
                if a not in d.start_indices_batching_dims and any(
                    op[k] in sizes for k in (*d.start_index_map, *window)
                ):
                    refuse(eqn, "indexes a mesh-sized table by a value read from the mesh")
                places.add(batch_pos[a])
        if len(places) != 1:
            refuse(eqn, "multiplies two mesh arrays across their rows")
        return places.pop()

    return gather_axis


def _scatter_axis_rule(
    refuse: "Callable[..., None]",
) -> "Callable[..., int]":
    """The rule giving a scatter's operand axis that carries the mesh axis.

    Args:
        refuse: The refusal, naming the equation and why.

    Returns:
        The rule giving a scatter's mesh axis.
    """

    def scatter_axis(eqn: "jax.extend.core.JaxprEqn", known: list) -> int:
        """A scatter keeps the mesh rows when the mesh axis is written whole.

        A scatter keeps the mesh rows when the mesh axis is written whole (a full update window, as
        ``h.at[k].set`` writes a level) or row to row (a batching dimension); writing mesh rows into
        slots by index (a segment sum over basins) is a global reduction.

        Args:
            eqn: The jaxpr equation.
            known: Each mesh-carrying input's position and mesh axis.

        Returns:
            The output's mesh axis.
        """
        d = eqn.params["dimension_numbers"]
        op, ind, upd = (cast("Any", eqn.invars[k].aval).shape for k in range(3))
        window = [
            k
            for k in range(len(op))
            if k not in d.inserted_window_dims and k not in d.operand_batching_dims
        ]
        # the updates' non-window axes are the index's batch axes, in order
        upd_scatter = [k for k in range(len(upd)) if k not in d.update_window_dims]
        places = set()
        for i, a in known:
            if i == 0:
                m = a
            elif i == 2 and a in d.update_window_dims:
                m = window[d.update_window_dims.index(a)]
            else:
                j = upd_scatter.index(a) if i == 2 else a
                if j not in d.scatter_indices_batching_dims:
                    refuse(
                        eqn,
                        "scatters mesh rows into slots by index (a segment reduction)",
                    )
                m = d.operand_batching_dims[d.scatter_indices_batching_dims.index(j)]
            if m in d.scatter_dims_to_operand_dims:
                refuse(eqn, "indexes a mesh array by rows outside mesh/operators.py")
            places.add(m)
        if len(places) != 1:
            refuse(eqn, "combines arrays whose mesh axes differ")
        m = places.pop()
        if m in window and upd[d.update_window_dims[window.index(m)]] != op[m]:
            refuse(eqn, "writes rows on the mesh axis by index arithmetic")
        return m

    return scatter_axis


def stencil_census(
    stencil: Callable, cells: object, axes: "list[int] | None" = None, sizes: tuple = ()
) -> dict:
    """The classification's read of one step.

    :func:`stencil_radius` that does not stop at a refusal. Returns ``{"radius": the derived radius,
    or None where the step has a refusal; "segment_radius": the deepest segment between the refused
    operations, each taken as the boundary its distributed form and a halo update make (what the
    halo's rings must cover once every refusal has its form); "refusals": [{"primitive", "why",
    "where", "radius_in"}, ...]; "collectives": [{"kind", "where", "radius_in"}, ...]}``. A refusal
    is an operation that owes a distributed form; a collective is one that has its form's
    single-program spelling (:func:`mesh_min` and its kin), a boundary owed its distributed form.
    Each carries the radius of the segment ending at it. 0 solves, nothing evaluated.

    Args:
        stencil: The step: a function of a pytree of cell arrays.
        cells: The input pytree, read for its shapes only.
        axes: Each input leaf's mesh axis in ``tree_flatten`` order, or None for the leading axis.
        sizes: Further mesh axis lengths the derivation reads as mesh-sized.

    Returns:
        The radius, the segment radius and the refusals, by name.
    """
    census: list = []
    collectives: list = []
    token, ctoken = _CENSUS.set(census), _COLLECTIVES.set(collectives)
    try:
        radius = stencil_radius(stencil, cells, axes, sizes)
    finally:
        _CENSUS.reset(token)
        _COLLECTIVES.reset(ctoken)
    deepest = max([radius, *(r["radius_in"] for r in census + collectives)])
    return {
        "radius": None if census else radius,
        "segment_radius": deepest,
        "refusals": census,
        "collectives": collectives,
    }


def _hop_sizes(jaxpr: "jax.extend.core.Jaxpr") -> set:
    """The mesh axis lengths the operators stood in for, anywhere in ``jaxpr``.

    Args:
        jaxpr: The jaxpr.

    Returns:
        The mesh axis lengths.
    """
    found = set()
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "mesh_hop":
            found.add(int(eqn.params["shape"][eqn.params["axis"]]))
        for v in eqn.params.values():
            for sub in v if isinstance(v, tuple | list) else (v,):
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    found |= _hop_sizes(cast("Any", sub))
    return found


def stencil_radius(
    stencil: Callable, cells: object, axes: "list[int] | None" = None, sizes: tuple = ()
) -> int:
    """The stencil's derived radius.

    The most edge-adjacency hops, from any input cell to any output cell, on any path through this
    module's operators. Raises :class:`HaloReachError` for a neighbour access outside the operators
    or an operation with no finite radius. ``cells`` gives the input pytree's shapes; nothing is
    evaluated. ``axes`` names each input leaf's mesh axis in `tree_flatten` order: the leading axis
    by default (the halo's contract), 1 for a layered field ``(n_levels, n_cells)``. ``sizes``: the
    mesh's axis lengths (cells, edges), to which the inputs' mesh axes and the operators' outputs
    are added; a table with an axis of one of them is a mesh array, not a lookup table.

    Args:
        stencil: The step: a function of a pytree of cell arrays.
        cells: The input pytree, read for its shapes only.
        axes: Each input leaf's mesh axis in ``tree_flatten`` order, or None for the leading axis.
        sizes: Further mesh axis lengths the derivation reads as mesh-sized.

    Returns:
        The radius, in edge-adjacency hops.

    Raises:
        ValueError: If ``axes`` does not name one axis inside each input leaf's rank.
    """
    leaves, tree = jax.tree_util.tree_flatten(cells)
    axes = [0] * len(leaves) if axes is None else [int(a) for a in axes]
    if len(axes) != len(leaves) or any(
        not 0 <= a < np.ndim(x) for x, a in zip(leaves, axes, strict=True)
    ):
        raise ValueError("stencil_radius: one mesh axis per input leaf, inside the leaf's rank")
    avals = [jax.ShapeDtypeStruct(np.shape(x), jnp.result_type(x)) for x in leaves]
    token = REACH.set(True)
    try:
        with jax.disable_jit():
            closed = jax.make_jaxpr(lambda *ls: stencil(cast("Any", tree).unflatten(ls)))(*avals)
    finally:
        REACH.reset(token)
    lengths = {int(n) for n in sizes} | _hop_sizes(closed.jaxpr)
    lengths |= {int(np.shape(x)[a]) for x, a in zip(leaves, axes, strict=True)}
    token = _SIZES.set(frozenset(lengths))
    # The collectives' own segments count too: the rings cover the deepest segment, and a segment
    # ending at a collective is one (a census already collecting keeps its list).
    own = _COLLECTIVES.get() is None
    ctoken = _COLLECTIVES.set([]) if own else None
    try:
        outs = _walk(closed.jaxpr, [(0, a) for a in axes], [None] * len(closed.jaxpr.constvars))
        segments = [c["radius_in"] for c in _COLLECTIVES.get()]
    finally:
        _SIZES.reset(token)
        if own:
            _COLLECTIVES.reset(cast("contextvars.Token", ctoken))
    reach = max((h[0] for h in outs if h is not None), default=0)
    return max([(reach + 1) // 2, *segments])


def divergence(mesh: Mesh, edge_flux: jax.Array) -> jax.Array:
    """Cell-wise divergence of an edge volume flux.

    Args:
        mesh: The MPAS mesh.
        edge_flux: (n_edges,) volume flux through each edge, positive from
            ``cells_on_edge[:, 0]`` to ``cells_on_edge[:, 1]`` (already multiplied by ``dv_edge``).

    Returns:
        (n_cells,) net outflow per unit area (positive = divergence).
    """
    if REACH.get():
        return _hop((mesh.n_cells,), jnp.result_type(edge_flux, mesh.area_cell), (edge_flux, 1))
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    net_out = (
        jnp.zeros(mesh.n_cells, dtype=edge_flux.dtype).at[c0].add(edge_flux).at[c1].add(-edge_flux)
    )
    return net_out / mesh.area_cell


def grad_edge(mesh: Mesh, cell_field: jax.Array) -> jax.Array:
    """Edge-normal gradient of a cell field: ``(f[c1] - f[c0]) / dc_edge``.

    Args:
        mesh: The MPAS mesh.
        cell_field: The cell field, ``(n_cells, ...)``.

    Returns:
        The gradient per edge.
    """
    if REACH.get():
        shape = (int(np.shape(mesh.cells_on_edge)[0]),) + jnp.shape(cell_field)[1:]
        return _hop(shape, jnp.result_type(cell_field, mesh.dc_edge), (cell_field, 1))
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    return (cell_field[c1] - cell_field[c0]) / mesh.dc_edge


def cell_to_edge(mesh: Mesh, cell_field: jax.Array) -> jax.Array:
    """Arithmetic mean of the two adjacent cell values at each edge.

    Args:
        mesh: The MPAS mesh.
        cell_field: The cell field, ``(n_cells, ...)``.

    Returns:
        The mean per edge.
    """
    if REACH.get():
        shape = (int(np.shape(mesh.cells_on_edge)[0]),) + jnp.shape(cell_field)[1:]
        return _hop(shape, jnp.result_type(cell_field, 0.5), (cell_field, 1))
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    return 0.5 * (cell_field[c0] + cell_field[c1])


def upwind_to_edge(mesh: Mesh, cell_field: jax.Array, u_edge: jax.Array) -> jax.Array:
    """Upwind cell value at each edge given the edge-normal velocity sign.

    Args:
        mesh: The MPAS mesh.
        cell_field: The cell field, ``(n_cells, ...)``.
        u_edge: The edge-normal velocity.

    Returns:
        The upwind value per edge.
    """
    if REACH.get():
        shape = (int(np.shape(mesh.cells_on_edge)[0]),) + jnp.shape(cell_field)[1:]
        return _hop(shape, jnp.result_type(cell_field), (cell_field, 1), (u_edge, 0))
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    return jnp.where(u_edge > 0, cell_field[c0], cell_field[c1])


def sign_trick_to_edge(mesh: Mesh, cell_field: jax.Array, u_edge: jax.Array) -> jax.Array:
    """MALI's tracer edge value in its upwind advection.

    MALI's tracer edge value in its upwind advection (``advect_thickness_tracers_upwind``,
    ``mpas_li_advection.F:1647-1650``): ``max(s·T1, −s·T2)`` with ``s = sign(1, u)``. It is the
    upwind cell's value for a non-negative field (:func:`upwind_to_edge`'s, value for value), and
    for a negative one it is not: a negative upwind value never leaves its cell (MALI's damage,
    floored to its Nye value at the grounding line, ``mpas_li_calving.F:3700-3727``).

    Args:
        mesh: The MPAS mesh.
        cell_field: The cell field, ``(n_cells, ...)``.
        u_edge: The edge-normal velocity.

    Returns:
        The value per edge.
    """
    if REACH.get():
        shape = (int(np.shape(mesh.cells_on_edge)[0]),) + jnp.shape(cell_field)[1:]
        return _hop(shape, jnp.result_type(cell_field), (cell_field, 1), (u_edge, 0))
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    s = jnp.where(u_edge >= 0, 1.0, -1.0)
    return jnp.maximum(s * cell_field[c0], -s * cell_field[c1])


#: ``cells_on_edge``'s adjacency as a gather table, one per concrete array: the array is held beside
#: its table, so its ``id`` cannot be reused while the entry lives.
_NEIGHBOR_TABLES: dict = {}


def neighbor_table(mesh: Mesh) -> "jax.Array | None":
    """Each cell's edge-neighbour cells, padded.

    ``(n_cells, width)`` int32: each cell's row lists the far cell of every edge it bounds, as
    ``neighbor_count``'s scatter adds them, padded with ``n_cells`` (an appended zero). None when
    ``cells_on_edge`` is traced or holds an index outside ``[0, n_cells)``, whose meaning the
    scatter's index rules decide; the scatter spelling then runs.

    Args:
        mesh: The MPAS mesh.

    Returns:
        The table, ``(n_cells, width)``, or None.
    """
    coe = mesh.cells_on_edge
    if isinstance(coe, jax.core.Tracer):
        return None
    hit = _NEIGHBOR_TABLES.get(id(coe))
    if hit is not None and hit[0] is coe:
        return hit[1]
    c = np.asarray(coe).astype(np.int64)
    n = int(mesh.n_cells)
    table = None
    if c.size and c.min() >= 0 and c.max() < n:
        src = np.concatenate([c[:, 0], c[:, 1]])
        dst = np.concatenate([c[:, 1], c[:, 0]])
        order = np.argsort(src, kind="stable")
        src, dst = src[order], dst[order]
        deg = np.bincount(src, minlength=n)
        slot = np.arange(src.size) - np.concatenate([[0], np.cumsum(deg)[:-1]])[src]
        rows = np.full((n, max(int(deg.max()), 1)), n, dtype=np.int32)
        rows[src, slot] = dst
        with jax.ensure_compile_time_eval():  # a concrete array, as the mesh's own, under any trace
            table = jnp.asarray(rows)
    _NEIGHBOR_TABLES[id(coe)] = (coe, table)
    return table


def neighbor_count(mesh: Mesh, cell_mask: jax.Array) -> jax.Array:
    """Per-cell count of edge-adjacent cells satisfying a boolean mask.

    Adjacency through ``cells_on_edge`` (each edge contributes its far cell to both endpoints), the
    JAX-side equivalent of MALI's ``cellsOnCell`` loops. On a concrete mesh it is a gather over each
    cell's row of :func:`neighbor_table`, about three times faster than XLA:CPU's scatter-add over
    every edge. Integer sums are exact in any order, so the two give the same values; the scatter
    stays the spelling for a traced mesh.

    Args:
        mesh: The MPAS mesh.
        cell_mask: The boolean cell mask.

    Returns:
        The count per cell.
    """
    if REACH.get():
        return _hop((mesh.n_cells,), jnp.int32, (cell_mask, 2))
    m = cell_mask.astype(jnp.int32)
    table = neighbor_table(mesh)
    if table is not None:
        return jnp.append(m, jnp.int32(0))[table].sum(axis=1, dtype=jnp.int32)
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    return jnp.zeros(mesh.n_cells, dtype=jnp.int32).at[c0].add(m[c1]).at[c1].add(m[c0])


def neighbor_rows(mesh: Mesh, cells: "ArrayLike") -> "jax.Array | None":
    """The cells edge-adjacent to each of ``cells``.

    The cells edge-adjacent to each of ``cells`` (any shape; the result gains a trailing axis of the
    gather table's width): :func:`neighbor_count`'s adjacency as indices, ``n_cells`` in a padded
    slot and throughout the row of ``cells == n_cells``, so rows compose hop on hop and read through
    :func:`cell_neighbors` with a fill. For a law that evaluates a rule on one cell's few-hop patch
    rather than on the whole mesh. None where the table is (a traced mesh, an index out of range).

    Args:
        mesh: The MPAS mesh.
        cells: The cells, any shape.

    Returns:
        Their neighbours, with a trailing axis, or None.
    """
    table = neighbor_table(mesh)
    if table is None:
        return None
    pads = jnp.full((1, table.shape[1]), table.shape[0], dtype=table.dtype)
    return jnp.concatenate([table, pads])[jnp.asarray(cells)]


def neighbor_any(mesh: Mesh, cell_mask: jax.Array) -> jax.Array:
    """Whether any edge-adjacent cell satisfies a boolean mask.

    A boolean mask on a concrete mesh reads its neighbours' booleans directly (a count of 0/1
    entries is positive exactly when one is set); any other dtype keeps the count's own test.

    Args:
        mesh: The MPAS mesh.
        cell_mask: The boolean cell mask.

    Returns:
        The bit per cell.
    """
    if not REACH.get() and jnp.result_type(cell_mask) == jnp.bool_:
        table = neighbor_table(mesh)
        if table is not None:
            return jnp.append(cell_mask, False)[table].any(axis=1)
    return neighbor_count(mesh, cell_mask) > 0


def neighbor_max(mesh: Mesh, cell_field: jax.Array, fill: float = 0.0) -> jax.Array:
    """Per-cell maximum of a field over edge-adjacent cells.

    Per-cell maximum of a field over edge-adjacent cells (``fill`` where a cell has no neighbors
    contributing).

    Args:
        mesh: The MPAS mesh.
        cell_field: The cell field, ``(n_cells, ...)``.
        fill: The value an absent slot reads.

    Returns:
        The maximum per cell.
    """
    if REACH.get():
        return _hop((mesh.n_cells,), jnp.result_type(cell_field), (cell_field, 2))
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    out = jnp.full(mesh.n_cells, fill, dtype=cell_field.dtype)
    return out.at[c0].max(cell_field[c1]).at[c1].max(cell_field[c0])


def neighbor_abs_diff_max(mesh: Mesh, cell_field: jax.Array) -> jax.Array:
    """Per-cell max of ``|field_neighbour − field|`` over edge-adjacent cells.

    The mesh-side change-of-variables Jacobian (the projection method: ``w = |grad phi| * Dx`` for a
    cell-centred field is the largest neighbour difference on the cell's own stencil;
    `extent.projection_width` is the MaskAdjacency-side twin). Zero where a cell has no neighbours,
    which the projection method reads as "unresolved contour -> the boolean" — correct, not
    degenerate.

    Args:
        mesh: The MPAS mesh.
        cell_field: The cell field, ``(n_cells, ...)``.

    Returns:
        The maximum per cell.
    """
    f = jnp.asarray(cell_field)
    if REACH.get():
        return _hop((mesh.n_cells,), f.dtype, (f, 2))
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    d = jnp.abs(f[c1] - f[c0])
    out = jnp.zeros(mesh.n_cells, dtype=f.dtype)
    return out.at[c0].max(d).at[c1].max(d)


def neighbor_at_least_two(mesh: Mesh, cell_fraction: jax.Array) -> jax.Array:
    """``count(neighbours satisfying f) > 1`` as a fraction.

    "At least two are true" is the pairwise disjunction of conjunctions,.

        at_least_two(f) = max_{i<j} (f_i * f_j),

    exact at boolean input and introducing no scale, where a ramp in the count would need a width in
    units of neighbours that no configuration supplies.

    Computed without materialising neighbour lists: with ``m1`` the largest and ``m2`` the
    second-largest neighbour fraction, ``max_{i<j} f_i f_j = m1*m2`` (fractions are non-negative).
    ``m2`` comes from one masked second pass over the edges, O(edges), the cost class of
    :func:`neighbor_max`.

    Args:
        mesh: The MPAS mesh.
        cell_fraction: The fraction per cell.

    Returns:
        The fraction per cell.
    """
    f = jnp.asarray(cell_fraction)
    if REACH.get():
        return _hop((mesh.n_cells,), f.dtype, (f, 2))
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    m1 = jnp.zeros(mesh.n_cells, dtype=f.dtype).at[c0].max(f[c1]).at[c1].max(f[c0])
    # second-largest: exclude one occurrence of the max per cell. Ties are the
    # subtle case (two neighbours both at m1 => m2 == m1): count the neighbours
    # attaining m1 and only mask where the count is exactly one.
    at_max_0 = f[c1] >= m1[c0]  # this edge's contribution to c0 attains c0's max
    at_max_1 = f[c0] >= m1[c1]
    n_at_max = (
        jnp.zeros(mesh.n_cells, dtype=jnp.int32)
        .at[c0]
        .add(at_max_0.astype(jnp.int32))
        .at[c1]
        .add(at_max_1.astype(jnp.int32))
    )
    unique_max = n_at_max == 1
    contrib_0 = jnp.where(unique_max[c0] & at_max_0, -jnp.inf, f[c1])
    contrib_1 = jnp.where(unique_max[c1] & at_max_1, -jnp.inf, f[c0])
    m2 = jnp.full(mesh.n_cells, -jnp.inf, dtype=f.dtype).at[c0].max(contrib_0).at[c1].max(contrib_1)
    m2 = jnp.maximum(m2, 0.0)  # cells with < 2 neighbours: no pair exists
    return m1 * m2


def cell_neighbors(
    cells_on_cell: "np.ndarray | jax.Array | None", cell_field: jax.Array, fill: float
) -> jax.Array:
    """Each cell's neighbours' values of a cell field, by MALI's ``cellsOnCell`` table.

    ``(n_cells, max_edges)``, a slot whose index is ``n_cells`` (past the last cell) reading
    ``fill``. The read `mali_masks`' neighbour tests make (``extent.demotion_boolean``), here so the
    halo derivation counts it as one hop.

    Args:
        cells_on_cell: MALI's ``cellsOnCell``, 0-based, ``n_cells`` for none, or None.
        cell_field: The cell field, ``(n_cells, ...)``.
        fill: The value an absent slot reads.

    Returns:
        The neighbours' values, ``(n_cells, max_edges)``.
    """
    f = jnp.asarray(cell_field)
    neigh = jnp.asarray(cells_on_cell)
    if REACH.get():
        return _hop(neigh.shape, jnp.result_type(f, fill), (f, 2))
    return jnp.append(f, fill)[neigh]


def edge_cells_values(mesh: Mesh, cell_field: jax.Array) -> jax.Array:
    """Each edge's two cells' values of a cell field, ``(n_edges, 2)`` in ``cells_on_edge``'s order.

    The read MALI's flux loops make (``cellsOnEdge(1:2, iEdge)``), one half-hop.

    Args:
        mesh: The MPAS mesh.
        cell_field: The cell field, ``(n_cells, ...)``.

    Returns:
        The values, ``(n_edges, 2)``.
    """
    f = jnp.asarray(cell_field)
    if REACH.get():
        return _hop(tuple(np.shape(mesh.cells_on_edge)), f.dtype, (f, 1))
    return f[mesh.cells_on_edge]


def cell_edges_values(cell_edges: "ArrayLike", edge_field: jax.Array, fill: float) -> jax.Array:
    """Each cell's edges' values of an edge field.

    Each cell's edges' values of an edge field, by MALI's ``edgesOnCell`` table
    ``(n_cells, max_edges)`` in its order, a slot holding ``n_edges`` reading ``fill``: the read
    MALI's per-cell flux sums make (`conservation.transport.fct_advect`), one half-hop.

    Args:
        cell_edges: MALI's ``edgesOnCell``, 0-based, ``n_edges`` for none.
        edge_field: The edge field.
        fill: The value an absent slot reads.

    Returns:
        The values, ``(n_cells, max_edges)``.
    """
    f = jnp.asarray(edge_field)
    tab = jnp.asarray(cell_edges)
    if REACH.get():
        return _hop(tab.shape, jnp.result_type(f, fill), (f, 1))
    return jnp.append(f, fill)[tab]


def edge_stencil_values(edge_stencil: "ArrayLike", cell_field: jax.Array, fill: float) -> jax.Array:
    """Each edge's high-order stencil cells' values of a cell field.

    Each edge's high-order stencil cells' values of a cell field, ``(n_edges, width)`` in the
    table's order, a slot holding ``n_cells`` reading ``fill``: MALI's ``advCellsForEdge`` read
    (`mpas_li_advection_fct.F:290-298`). The stencil is an edge's two cells and their neighbours,
    so three half-hops.

    Args:
        edge_stencil: MALI's ``advCellsForEdge``, 0-based, ``n_cells`` for none.
        cell_field: The cell field, ``(n_cells, ...)``.
        fill: The value an absent slot reads.

    Returns:
        The values, ``(n_edges, width)``.
    """
    f = jnp.asarray(cell_field)
    tab = jnp.asarray(edge_stencil)
    if REACH.get():
        return _hop(tab.shape, jnp.result_type(f, fill), (f, 3))
    return jnp.append(f, fill)[tab]


# The mesh-wide operations: the step's operations with no finite radius, each written once here.
#
# On one program its body is the `jnp` expression; under the derivation it is one collective, a
# segment boundary; in a world (`WORLD`) it is that world's distributed form, and a world carrying
# none raises at trace time. Minima, maxima, argmins and boolean reductions are exact in any order;
# a sum keeps the single-program order (its form gathers the summands in global cell order).


def _world_form(kind: str) -> "Callable | None":
    """This rank's distributed form of the mesh-wide ``kind``, or None on one program.

    Args:
        kind: The operation's kind.

    Returns:
        The distributed form, or None on one program.

    Raises:
        HaloReachError: If the world carries no form of ``kind``.
    """
    w = WORLD.get()
    if w is None:
        return None
    form = getattr(w, kind, None)
    if form is None:
        raise HaloReachError(
            f"`{kind}`: a mesh-wide operation with no distributed form in this world: "
            "it would reduce this rank's rows alone"
        )
    return form


def mesh_wide(
    kind: str,
    fn: Callable,
    mesh: "Mesh",
    *args: "jax.Array",
    shape: tuple,
    dtype: "DTypeLike",
    axis: int = 0,
) -> jax.Array:
    """A mesh-wide operation a law declares where it is written.

    A mesh-wide operation a law declares where it is written (the islands' sequential phase 2, the
    ISMIP6 basin means at the cells): ``fn(mesh, *args)`` on one program, unchanged; one collective
    under the derivation, of output ``shape`` / ``dtype`` with its mesh axis at ``axis`` (None when
    it has none); the world's ``kind`` form in a world, which raises when the world carries none.

    ``fn`` reads the mesh it is handed and nothing it closes over that is a mesh array: a world's
    gathered form runs it on the whole mesh with the cell arguments gathered whole, so a closure
    over this rank's local mesh would read the wrong rows.

    Args:
        kind: The operation's kind.
        fn: The operation on one program, ``fn(mesh, *args)``.
        mesh: The MPAS mesh.
        shape: The output's shape.
        dtype: The output's dtype.
        axis: The output's mesh axis, or None.
        *args: The operation's arguments.

    Returns:
        The output.
    """
    if REACH.get():
        return _collective(kind, shape, dtype, axis, *args)
    form = _world_form(kind)
    return fn(mesh, *args) if form is None else form(fn, mesh, *args)


def mesh_min(x: jax.Array) -> jax.Array:
    """The minimum over every entry of a mesh array, its mesh axis included.

    The minimum over every entry of a mesh array, its mesh axis included (``jnp.min``): the CFL
    bound's reduction.

    Args:
        x: The mesh array.

    Returns:
        The minimum.
    """
    x = jnp.asarray(x)
    if REACH.get():
        return _collective("min", (), x.dtype, None, x)
    form = _world_form("min")
    return jnp.min(x) if form is None else form(x)


def mesh_any(x: jax.Array) -> jax.Array:
    """Whether any entry of a mesh array is true (``jnp.any``).

    Args:
        x: The mesh array.

    Returns:
        Whether any entry is true.
    """
    x = jnp.asarray(x)
    if REACH.get():
        return _collective("any", (), jnp.bool_, None, x)
    form = _world_form("any")
    return jnp.any(x) if form is None else form(x)


def mesh_argmin(x: jax.Array) -> jax.Array:
    """The index of a mesh array's first minimum in its flattened order.

    The index of a mesh array's first minimum in its flattened order (``jnp.argmin(jnp.ravel(x))``):
    the CFL record's limiting entry, ``level * n_edges + edge``.

    Args:
        x: The mesh array.

    Returns:
        The index.
    """
    x = jnp.asarray(x)
    if REACH.get():
        dtype = jax.eval_shape(lambda v: jnp.argmin(jnp.ravel(v)), x).dtype
        return _collective("argmin", (), dtype, None, x)
    form = _world_form("argmin")
    return jnp.argmin(jnp.ravel(x)) if form is None else form(x)


def mesh_segment_sum(values: jax.Array, segment_ids: "jax.Array", num_segments: int) -> jax.Array:
    """The cells' values summed into segments (``jax.ops.segment_sum``): the ISMIP6 basin means.

    A segment table is no mesh array, so its output has no mesh axis.


    Args:
        values: The values per cell.
        segment_ids: Each cell's segment.
        num_segments: The number of segments.

    Returns:
        The sum per segment.
    """
    v = jnp.asarray(values)
    if REACH.get():
        shape = (int(num_segments), *v.shape[1:])
        return _collective("segment_sum", shape, v.dtype, None, v, segment_ids)
    form = _world_form("segment_sum")
    if form is not None:
        return form(v, segment_ids, num_segments)
    return jax.ops.segment_sum(v, segment_ids, num_segments=num_segments)


def flood_fill(mesh: Mesh, seed_mask: jax.Array, grow_mask: jax.Array) -> jax.Array:
    """MALI's flood fill through the grow mask from the seeds.

    MALI's ``li_flood_fill``: grow ``seed_mask`` through ``grow_mask`` cells via edge adjacency
    until a fixed point. Returns the reached-cell mask (seeds included). A boolean operation,
    non-differentiable by nature, used only inside piecewise-constant selection sets.

    Mesh-wide: no finite radius, so under the derivation it is one collective, and in a world it is
    that world's form (a local hop, a halo update and a mesh-wide ``any`` per iteration, exact in
    any order because it is boolean).

    Args:
        mesh: The MPAS mesh.
        seed_mask: The seed cells.
        grow_mask: The cells the fill grows through.

    Returns:
        The filled cells.
    """
    if REACH.get():
        return _collective("flood_fill", (mesh.n_cells,), jnp.bool_, 0, seed_mask, grow_mask)
    form = _world_form("flood_fill")
    if form is not None:
        return form(mesh, seed_mask, grow_mask)
    seed = seed_mask.astype(bool)
    grow = grow_mask.astype(bool)

    def body(carry: "tuple[jax.Array, jax.Array]") -> tuple:
        reached, _ = carry
        new = reached | (grow & neighbor_any(mesh, reached))
        return new, (new != reached).any()

    def cond(carry: "tuple[jax.Array, jax.Array]") -> "jax.Array":
        return carry[1]

    reached, _ = jax.lax.while_loop(cond, body, (seed, jnp.asarray(True)))
    return reached


def flood_fill_hops(mesh: Mesh, seed_mask: jax.Array, grow_mask: jax.Array) -> int:
    """How many hops :func:`flood_fill` needs to reach its fixed point here.

    The eccentricity of the seed set within the growable region, a structural property of (mesh,
    seed, grow), so the smooth form's static trip count is derived rather than tuned. Host-side and
    boolean, as :func:`flood_fill` is; one ``neighbor_any`` per hop over a mask.

    Args:
        mesh: The MPAS mesh.
        seed_mask: The seed cells.
        grow_mask: The cells the fill grows through.

    Returns:
        The hops.

    Raises:
        RuntimeError: If the fill does not converge within ``n_cells`` hops.
    """
    seed = np.asarray(seed_mask).astype(bool)
    grow = np.asarray(grow_mask).astype(bool)
    reached = seed
    for hop in range(int(mesh.n_cells) + 1):
        nxt = reached | (grow & np.asarray(neighbor_any(mesh, jnp.asarray(reached))))
        if not (nxt != reached).any():
            return hop
        reached = nxt
    raise RuntimeError("flood fill did not converge within n_cells hops")


def flood_fill_hop_bound(mesh: Mesh) -> int:
    """A state-independent hop bound for :func:`flood_fill_fraction`, from the mesh alone.

    The form the traced case needs. :func:`flood_fill_hops` gives the exact trip count wherever the
    state is concrete, but inside ``model.forward``'s ``lax.scan`` the seed is a function of
    ``state.H``, a tracer that ``np.asarray`` cannot read.

    The bound: ``diam <= 2 * ecc(c)`` holds for any vertex ``c`` by the triangle inequality through
    ``c``, so ``c`` is free to choose. It is taken from a graph-centre pool (the nodes minimising
    ``max(d_u, d_v)`` over a double sweep's two endpoints), whose eccentricity is about diam/2: the
    bound lands within about 1.1x of the double-sweep diameter lower bound, where a sweep endpoint
    gives about 2x. Ten BFS sweeps.

    The trip count is a reverse-mode tape length inside the prognostic loop, its cost and memory
    roughly linear in it, so a tight bound matters. Overshooting is free in correctness (the
    recursion ``max(r, gf * neighbor_max(r))`` is monotone and idempotent at its fixed point, so
    extra trips return the identical array); undershooting silently under-reports connectivity far
    from open water.

    The bound is over the full cell graph, and that is the right object: the differentiable fill
    grows through the flotation fraction, a sigmoid positive everywhere, so its growable set is the
    full graph (:func:`flood_fill` itself uses ``lax.while_loop`` and needs no bound). A compact
    ramp would make ``frac > 0`` a strict subgraph again; the gates' visited-state assertion stays
    for that case and measures the smooth grow set.

    Args:
        mesh: The MPAS mesh.

    Returns:
        The bound.
    """
    n = int(mesh.n_cells)
    coe = np.asarray(mesh.cells_on_edge)
    adj: list[list[int]] = [[] for _ in range(n)]
    for a, b in coe:
        a, b = int(a), int(b)
        if 0 <= a < n and 0 <= b < n and a != b:
            adj[a].append(b)
            adj[b].append(a)

    def _bfs(s: int) -> np.ndarray:
        d = np.full(n, -1, dtype=np.int64)
        d[s] = 0
        q = [s]
        while q:
            nxt = []
            for c in q:
                for j in adj[c]:
                    if d[j] < 0:
                        d[j] = d[c] + 1
                        nxt.append(j)
            q = nxt
        return d

    # Double sweep for a longest path, then bound through a graph centre rather than an endpoint:
    # `diam <= 2*ecc(c)` for any c, so every candidate below is a valid bound and taking the minimum
    # is free. The candidates are `argmin max(d_u, d_v)`, central in the graph, rather than the
    # midpoint of a BFS tree path, whose parent chain need not run straight and whose midpoint can
    # sit on the domain's edge.
    d0 = _bfs(0)
    u = int(np.argmax(np.where(d0 >= 0, d0, -1)))
    du = _bfs(u)
    v = int(np.argmax(np.where(du >= 0, du, -1)))
    dv = _bfs(v)
    reach = (du >= 0) & (dv >= 0)
    score = np.where(reach, np.maximum(du, dv), np.iinfo(np.int64).max)
    order = np.argsort(score, kind="stable")
    candidates = {
        u,
        v,
        *(int(c) for c in order[:8] if score[c] < np.iinfo(np.int64).max),
    }
    return max(1, 2 * min(int(_bfs(c).max()) for c in candidates))


def flood_fill_fraction(
    mesh: Mesh,
    seed_mask: jax.Array,
    grow_fraction: jax.Array,
    *,
    hops: int,
) -> jax.Array:
    """The flood fill as a fraction, its differentiable form.

    :func:`flood_fill` as a fraction in [0, 1], the differentiable form, which reduces to the
    boolean fill exactly at boolean input.

    The form follows from the hard limit. :func:`flood_fill`'s recursion is
    ``reached | (grow & neighbor_any(reached))``; substituting or -> max and and -> multiply gives
    ``max(reached, grow_fraction * neighbor_max(reached))``. At ``seed, grow_fraction in {0, 1}``
    the two agree identically: ``neighbor_max`` of a 0/1 field is ``neighbor_any``, multiplying by a
    0/1 grow is the conjunction, and ``max`` is the disjunction.

    A bounded loop, because ``lax.while_loop`` is not reverse-mode differentiable (its trip count is
    data-dependent). The static trip count comes from :func:`flood_fill_hops`; the caller asserts
    convergence, and this function does not truncate silently.

    The derivative: a cell counts as connected in proportion to its own growth fraction if any
    neighbour is connected, propagated along the graph. So a grounded cell thinning toward flotation
    acquires connectivity continuously as its flotation fraction rises, the term the boolean fill
    withholds.

    Args:
        mesh: The MPAS mesh.
        seed_mask: The seed cells.
        grow_fraction: The fraction per cell the fill grows through.
        hops: The hops.

    Returns:
        The filled fraction per cell.

    Raises:
        ValueError: If ``hops`` is negative.
    """
    if hops < 0:
        raise ValueError(f"hops must be non-negative, got {hops!r}")
    gf = jnp.asarray(grow_fraction)
    reached = jnp.asarray(seed_mask, dtype=gf.dtype)

    def body(_: int, r: "jax.Array") -> "jax.Array":
        return jnp.maximum(r, gf * neighbor_max(mesh, r))

    return jax.lax.fori_loop(0, hops, body, reached)


def barycentric_vertex_weights(
    x_cell: "np.ndarray",
    y_cell: "np.ndarray",
    x_vertex: "ArrayLike",
    y_vertex: "ArrayLike",
    cells_on_vertex: "np.ndarray",
    n_cells: int,
) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """Cell-to-vertex barycentric interpolation data, as MALI forms it.

    Cell-centre -> vertex barycentric interpolation data, mirroring MALI's
    ``mpas_calculate_barycentric_weights_for_points`` on a planar mesh: each vertex's weights are
    the signed-area barycentric coordinates within the triangle of its three ``cellsOnVertex``
    centres (init-time mesh geometry, numpy; the traced op is :func:`cells_to_vertices_bary`).

    MALI also searches neighbouring triangles when the vertex falls outside its own (obtuse Delaunay
    triangles, circumcentre outside), and falls back to nearest-triangle extrapolation. This helper
    implements the own-triangle case only, exact wherever the returned ``contained`` is True (a
    uniform hex mesh: everywhere); a consumer whose used vertices are not contained must fail loudly
    (the SIA gate asserts containment on every dynamic-adjacent vertex). Vertices with any invalid
    cell (pad slot) get zero weights and ``contained=False``.

    Inputs are numpy arrays; ``cells_on_vertex`` is 0-based with the pad-slot convention (invalid ==
    ``n_cells``). Returns ``(cells (V, 3) int, weights (V, 3) float64, contained (V,) bool)``.

    Args:
        x_cell: The cells' x [m].
        y_cell: The cells' y [m].
        x_vertex: The vertices' x [m].
        y_vertex: The vertices' y [m].
        cells_on_vertex: MPAS's ``cellsOnVertex``, 0-based, ``n_cells`` for none.
        n_cells: The number of cells.

    Returns:
        Each vertex's cells, their weights, and whether its triangle contains it.
    """
    import numpy as np

    vertex_cells = _vertex_cells(cells_on_vertex, n_cells)
    ax, ay = (
        np.asarray(x_cell)[vertex_cells.cv_safe[:, 0]],
        np.asarray(y_cell)[vertex_cells.cv_safe[:, 0]],
    )
    bx, by = (
        np.asarray(x_cell)[vertex_cells.cv_safe[:, 1]],
        np.asarray(y_cell)[vertex_cells.cv_safe[:, 1]],
    )
    cx, cy = (
        np.asarray(x_cell)[vertex_cells.cv_safe[:, 2]],
        np.asarray(y_cell)[vertex_cells.cv_safe[:, 2]],
    )
    px, py = np.asarray(x_vertex), np.asarray(y_vertex)

    def signed_area(
        x1: "np.ndarray",
        y1: "np.ndarray",
        x2: "np.ndarray",
        y2: "np.ndarray",
        x3: "np.ndarray",
        y3: "np.ndarray",
    ) -> "np.ndarray":
        return 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

    area = signed_area(ax, ay, bx, by, cx, cy)
    area = np.where(vertex_cells.valid, area, 1.0)  # invalid rows are zeroed below
    wa = signed_area(px, py, bx, by, cx, cy) / area
    wb = signed_area(ax, ay, px, py, cx, cy) / area
    wc = signed_area(ax, ay, bx, by, px, py) / area
    weights = np.stack([wa, wb, wc], axis=1)
    weights = np.where(vertex_cells.valid[:, None], weights, 0.0)
    contained = vertex_cells.valid & (weights >= 0.0).all(axis=1) & (weights <= 1.0).all(axis=1)
    return vertex_cells.cv_safe, weights, contained


def _vertex_cells(
    cells_on_vertex: "np.ndarray",
    n_cells: "int",
) -> "types.SimpleNamespace":
    """Each vertex's cells, padded rows zeroed, and which vertices have three real cells.

    Args:
        cells_on_vertex: MPAS's ``cellsOnVertex``, 0-based, ``n_cells`` for none.
        n_cells: The number of cells.

    Returns:
        A namespace: ``cv_safe``, each vertex's cells, a padded row's at cell 0; ``valid``, the
        vertices with three real cells.
    """
    import numpy as np

    cv = np.asarray(cells_on_vertex)
    valid = (cv < n_cells).all(axis=1)
    cv_safe = np.where(valid[:, None], cv, 0)
    return types.SimpleNamespace(cv_safe=cv_safe, valid=valid)


def cells_to_vertices_bary(
    cell_field: jax.Array, bary_cells: "ArrayLike", bary_weights: "ArrayLike"
) -> jax.Array:
    """Barycentric cell-to-vertex interpolation.

    Barycentric cell->vertex interpolation (MALI's
    ``mpas_cells_to_points_using_baryweights``): ``v_j = sum_i w_ji * f(c_ji)``.
    Pure traced gather over the init-time data from
    :func:`barycentric_vertex_weights`.

    Args:
        cell_field: The cell field, ``(n_cells, ...)``.
        bary_cells: Each vertex's cells.
        bary_weights: Their weights.

    Returns:
        The vertex field.
    """
    f = jnp.asarray(cell_field)[jnp.asarray(bary_cells)]  # (V, 3)
    return jnp.sum(jnp.asarray(bary_weights) * f, axis=1)


def wachspress_cell_weights(
    x_cell: "np.ndarray",
    y_cell: "np.ndarray",
    x_vertex: "ArrayLike",
    y_vertex: "ArrayLike",
    vertices_on_cell: "ArrayLike",
    n_edges_on_cell: "ArrayLike",
) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """Vertex-to-cell Wachspress interpolation data, as MALI forms it.

    Vertex -> cell-centre interpolation data, reproducing MALI's
    ``li_setup_wachspress_vertex_to_cell_weights`` (``mpas_li_setup.F:406-417``) on a planar mesh:
    each cell's weights are the generalized barycentric (Wachspress) coordinates of the cell centre
    within the polygon of its own ``verticesOnCell`` ring.

    The algorithm is ``mpas_wachspress_coordinates`` (``mpas_geometry_utils.F``). For a ring of
    ``k`` vertices ``v_0..v_{k-1}`` and the interpolation point ``p``:

    * ``B_i = area(v_{i-1}, v_i, v_{i+1})``, independent of ``p``
    * ``A_i = area(p, v_i, v_{i+1})``, the sub-triangle areas
    * ``w_i = B_i * prod_{j=i+1}^{i+k-2} A_{j mod k}``, every ``A`` except the two adjacent to
      ``v_i`` (``A_i`` and ``A_{i-1}``: the Fortran loop's index set)
    * ``lambda_i = w_i / sum_j w_j``

    ``area`` is ``mpas_triangle_signed_area``, on a planar mesh ``mpas_triangle_signed_area_plane``
    against the ``(0,0,1)`` normal: the 2-D signed area :func:`barycentric_vertex_weights` uses for
    the opposite direction. The spherical branch is not implemented; a consumer that needs it must
    add it.

    MALI's thermal equation consumes cell-centred dissipation while the velocity solver produces it
    per MPAS vertex (an Albany prism sits on a vertex triangle), so this map is part of MALI's
    model. Computing it from the mesh keeps the owned solver a function of (mesh, state) alone.

    Inputs are numpy arrays; ``vertices_on_cell`` is 0-based, ``(n_cells, max_edges)``, with entries
    beyond ``n_edges_on_cell[c]`` ignored. Returns
    ``(vertices (C, maxE) int, weights (C, maxE) float64, valid (C, maxE) bool)``; weights are zero
    outside the ring, so the traced interpolation (:func:`vertices_to_cells_wachspress`) is a plain
    masked gather.

    Args:
        x_cell: The cells' x [m].
        y_cell: The cells' y [m].
        x_vertex: The vertices' x [m].
        y_vertex: The vertices' y [m].
        vertices_on_cell: MPAS's ``verticesOnCell``, 0-based.
        n_edges_on_cell: MPAS's ``nEdgesOnCell``.

    Returns:
        Each cell's vertices, their weights, and whether the slot is valid.
    """
    import numpy as np

    voc = np.asarray(vertices_on_cell, dtype=np.int64)
    neoc = np.asarray(n_edges_on_cell, dtype=np.int64)
    n_cells, max_e = voc.shape
    xv, yv = (
        np.asarray(x_vertex, dtype=np.float64),
        np.asarray(y_vertex, dtype=np.float64),
    )
    px, py = np.asarray(x_cell, dtype=np.float64), np.asarray(y_cell, dtype=np.float64)

    slot = np.arange(max_e)[None, :]
    valid = slot < neoc[:, None]
    voc_safe = np.where(valid, np.clip(voc, 0, xv.size - 1), 0)
    vx, vy = xv[voc_safe], yv[voc_safe]  # (C, maxE)

    def signed_area(
        x1: "np.ndarray",
        y1: "np.ndarray",
        x2: "np.ndarray",
        y2: "np.ndarray",
        x3: "np.ndarray",
        y3: "np.ndarray",
    ) -> "np.ndarray":
        return 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))

    # Cyclic neighbour slots within each cell's own ring length (k = neoc[c]),
    # so a ring shorter than max_e wraps at k and not at max_e.
    wachspress_areas = _wachspress_areas(n_cells, neoc, px, py, signed_area, slot, valid, vx, vy)

    # w_i = B_i * prod over the k-2 A's not adjacent to v_i, built as a masked product so every cell
    # uses its own k without a Python loop over cells. include[c, i, j] == "A_j enters w_i": j
    # inside the ring, j != i, j != (i-1)%k. The two excluded are the sub-triangles adjacent to v_i,
    # which makes the remaining product the Wachspress numerator.
    weights = _wachspress_products(
        wachspress_areas.a, wachspress_areas.b, wachspress_areas.prv, slot, valid
    )
    return voc_safe, weights, valid


def _wachspress_areas(
    n_cells: "int",
    neoc: "np.ndarray",
    px: "np.ndarray",
    py: "np.ndarray",
    signed_area: "Callable[..., np.ndarray]",
    slot: "np.ndarray",
    valid: "np.ndarray",
    vx: "np.ndarray",
    vy: "np.ndarray",
) -> "types.SimpleNamespace":
    """The Wachspress construction's triangle areas at each of a cell's vertices.

    Args:
        n_cells: The cell count.
        neoc: The cells' edge counts.
        px: The cell centres' x [m].
        py: The cell centres' y [m].
        signed_area: The signed area of the triangles three point arrays make.
        slot: The vertex slots.
        valid: The cells' real vertex slots.
        vx: The cells' vertices' x [m].
        vy: The cells' vertices' y [m].

    Returns:
        A namespace: ``a``, the area of the triangle the cell centre makes with each edge; ``b``,
        the area of the triangle each vertex makes with its two neighbours; ``prv``, each vertex
        slot's previous slot.
    """
    import numpy as np

    k = np.maximum(neoc, 1)[:, None]
    nxt = np.where(valid, (slot + 1) % k, 0)
    prv = np.where(valid, (slot - 1) % k, 0)
    rows = np.arange(n_cells)[:, None]
    b = signed_area(vx[rows, prv], vy[rows, prv], vx, vy, vx[rows, nxt], vy[rows, nxt])
    a = signed_area(px[:, None], py[:, None], vx, vy, vx[rows, nxt], vy[rows, nxt])
    return types.SimpleNamespace(a=a, b=b, prv=prv)


def _wachspress_products(
    a: "np.ndarray",
    b: "np.ndarray",
    prv: "np.ndarray",
    slot: "np.ndarray",
    valid: "np.ndarray",
) -> "np.ndarray":
    """Each vertex's product of the other vertices' areas, the Wachspress weights unnormalised.

    Args:
        a: The area of the triangle the cell centre makes with each edge.
        b: The area of the triangle each vertex makes with its two neighbours.
        prv: Each vertex slot's previous slot.
        slot: The vertex slots.
        valid: The cells' real vertex slots.

    Returns:
        The unnormalised Wachspress weights.
    """
    import numpy as np

    include = valid[:, None, :] & (slot[:, :, None] != slot[:, None, :])
    include &= slot[:, None, :] != prv[:, :, None]
    a_masked = np.where(include, a[:, None, :], 1.0)
    w = np.where(valid, b * a_masked.prod(axis=2), 0.0)
    total = w.sum(axis=1)
    weights = np.where(
        valid & (total[:, None] != 0.0),
        w / np.where(total == 0.0, 1.0, total)[:, None],
        0.0,
    )
    return weights


def vertices_to_cells_wachspress(
    vertex_field: jax.Array, wach_vertices: "ArrayLike", wach_weights: "ArrayLike"
) -> jax.Array:
    """Vertex -> cell interpolation, MALI's ``li_interpolate_vertex_to_cell``.

    Vertex -> cell interpolation, MALI's ``li_interpolate_vertex_to_cell``
    (``mpas_li_setup.F:536-543`` for the 2-D form, ``:474-481`` for 1-D):
    ``f(c) = sum_v w_cv * f(vertices_on_cell[c, v])``. Pure traced gather over the init-time data
    from :func:`wachspress_cell_weights`; a trailing field axis (e.g. vertical layers) is carried
    through untouched.

    Args:
        vertex_field: The vertex field.
        wach_vertices: Each cell's vertices.
        wach_weights: Their weights.

    Returns:
        The cell field.
    """
    f = jnp.asarray(vertex_field)[jnp.asarray(wach_vertices)]  # (C, maxE[, L])
    w = jnp.asarray(wach_weights)
    if f.ndim == 3:
        w = w[:, :, None]
    return jnp.sum(w * f, axis=1)


def _unit_r3(v: "np.ndarray") -> "np.ndarray":
    """``mpas_unit_vec_in_r3`` (``mpas_vector_operations.F:97-103``) on (..., 3) rows.

    Args:
        v: The rows, ``(..., 3)``.

    Returns:
        The unit rows.
    """
    mag = np.sqrt(v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1] + v[..., 2] * v[..., 2])
    return v / mag[..., None]


def reconstruction_coefficients(
    x_cell: "np.ndarray",
    y_cell: "np.ndarray",
    z_cell: "ArrayLike",
    x_edge: "ArrayLike",
    y_edge: "ArrayLike",
    z_edge: "ArrayLike",
    n_edges_on_cell: "ArrayLike",
    edges_on_cell: "np.ndarray",
    cells_on_edge: "np.ndarray",
) -> "np.ndarray":
    """MPAS's RBF coefficients that reconstruct a cell's vector from its edges' normals.

    MPAS's ``coeffs_reconstruct`` (``mpas_init_reconstruct``,
    ``mpas_vector_reconstruction.F:56-186``): per cell the RBF coefficients that reconstruct a
    cell-centre vector from the normal components on its edges, ``(n_cells, max_edges, 3)``, zero
    past a cell's ``nEdgesOnCell``. MALI's gradient on cells reads them
    (``li_compute_gradient_2d``), and they are built once from the mesh at init.

    MPAS's IEEE arithmetic in its order, so the bits are MALI's (the objects carry no FMA): the edge
    normals and the cell's tangent plane (``mpas_initialize_vectors``,
    ``mpas_vector_operations.F:835-954``, the planar branch: ``rHat = (0, 0, 1)``, xHat toward the
    first edge), the length scale ``alpha`` (the mean centre-to-edge distance), the planar
    inverse-multiquadric system with the constant vector (``mpas_rbf_interpolation.F:1079-1145``,
    ``:1527-1559``) and Tao Pang's scaled-pivot elimination (``mpas_legs`` / ``elgs``,
    ``:1670-1846``). Cells of one edge count are solved together, each element by the scalar loop's
    own sequence of operations. Planar, non-periodic meshes only (``on_a_sphere = NO``,
    ``is_periodic = NO``): the caller refuses the others.

    ``edges_on_cell`` / ``cells_on_edge`` are 0-based, a missing cell at ``n_cells`` (MALI's
    ``nCells + 1``).

    Args:
        x_cell: The cells' x [m].
        y_cell: The cells' y [m].
        z_cell: The cells' z [m].
        x_edge: The edges' x [m].
        y_edge: The edges' y [m].
        z_edge: The edges' z [m].
        n_edges_on_cell: MPAS's ``nEdgesOnCell``.
        edges_on_cell: MPAS's ``edgesOnCell``, 0-based.
        cells_on_edge: MPAS's ``cellsOnEdge``, 0-based.

    Returns:
        The coefficients, ``(n_cells, max_edges, 3)``.
    """
    reconstruction_arrays = _reconstruction_arrays(
        cells_on_edge,
        edges_on_cell,
        n_edges_on_cell,
        x_cell,
        x_edge,
        y_cell,
        y_edge,
        z_cell,
        z_edge,
    )

    # edgeNormalVectors: cell 1 -> cell 2, or cell -> edge / edge -> cell on a boundary edge
    edge_normals = _edge_normals(
        reconstruction_arrays.coe,
        reconstruction_arrays.n_cells,
        reconstruction_arrays.xc,
        reconstruction_arrays.xe,
        reconstruction_arrays.yc,
        reconstruction_arrays.ye,
        reconstruction_arrays.zc,
        reconstruction_arrays.ze,
    )

    # cellTangentPlane: rHat = (0, 0, 1) on a plane, xHat the first edge's normal projected
    x_hat, y_hat = _cell_tangent_frames(
        reconstruction_arrays.eoc, reconstruction_arrays.n_cells, edge_normals.normal
    )

    def dot3(a: "np.ndarray", b: "np.ndarray") -> "np.ndarray":
        s = 0.0 + a[..., 0] * b[..., 0]
        s = s + a[..., 1] * b[..., 1]
        return s + a[..., 2] * b[..., 2]

    def rbf(r2: "np.ndarray") -> "np.ndarray":
        return 1.0 / np.sqrt(1.0 + r2)

    out = np.zeros((reconstruction_arrays.n_cells, reconstruction_arrays.max_edges, 3))
    for n in np.unique(reconstruction_arrays.noc):
        cells_of_order = _cells_of_order(
            edge_normals.edge_xyz,
            reconstruction_arrays.eoc,
            n,
            reconstruction_arrays.noc,
            edge_normals.normal,
        )
        centre = edge_normals.cell_xyz[cells_of_order.cells]  # (g, 3)
        alpha = np.zeros(cells_of_order.g)
        for i in range(n):
            d = centre - cells_of_order.loc[:, i]
            alpha = alpha + np.sqrt(dot3(d, d))
        alpha = alpha / float(n)
        reconstruction_system = _reconstruction_system(
            alpha,
            cells_of_order.cells,
            centre,
            dot3,
            cells_of_order.g,
            cells_of_order.loc,
            n,
            cells_of_order.nrm,
            x_hat,
            y_hat,
        )
        for j in range(n):
            for i in range(j, n):
                d = reconstruction_system.ps[:, i] - reconstruction_system.ps[:, j]
                r2 = (0.0 + d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]) / reconstruction_system.a2
                ud = (
                    0.0
                    + reconstruction_system.pu[:, i, 0] * reconstruction_system.pu[:, j, 0]
                    + reconstruction_system.pu[:, i, 1] * reconstruction_system.pu[:, j, 1]
                )
                reconstruction_system.mat[:, i, j] = rbf(r2) * ud
                reconstruction_system.mat[:, j, i] = reconstruction_system.mat[:, i, j]
        for j in range(n):
            d = reconstruction_system.pd - reconstruction_system.ps[:, j]
            r2 = (0.0 + d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1]) / reconstruction_system.a2
            reconstruction_system.rhs[:, j, :] = (
                rbf(r2)[:, None] * reconstruction_system.pu[:, j, :]
            )
        reconstruction_system.mat[:, :n, n : n + 2] = reconstruction_system.pu
        reconstruction_system.mat[:, n : n + 2, :n] = np.swapaxes(reconstruction_system.pu, 1, 2)
        reconstruction_system.rhs[:, n, 0] = 1.0
        reconstruction_system.rhs[:, n + 1, 1] = 1.0
        coeffs = pang_solve(reconstruction_system.mat, reconstruction_system.rhs)  # (g, size, 2)
        for dim in range(3):
            out[cells_of_order.cells, :n, dim] = (
                reconstruction_system.tp1[:, dim, None] * coeffs[:, :n, 0]
                + reconstruction_system.tp2[:, dim, None] * coeffs[:, :n, 1]
            )
    return out


def _reconstruction_arrays(
    cells_on_edge: "np.ndarray",
    edges_on_cell: "np.ndarray",
    n_edges_on_cell: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
    x_cell: "np.ndarray",
    x_edge: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
    y_cell: "np.ndarray",
    y_edge: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
    z_cell: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
    z_edge: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
) -> "types.SimpleNamespace":
    """The reconstruction's mesh arrays: cell and edge positions and the connectivity.

    Args:
        cells_on_edge: MPAS's ``cellsOnEdge``, 0-based.
        edges_on_cell: MPAS's ``edgesOnCell``, 0-based.
        n_edges_on_cell: MPAS's ``nEdgesOnCell``.
        x_cell: The cells' x [m].
        x_edge: The edges' x [m].
        y_cell: The cells' y [m].
        y_edge: The edges' y [m].
        z_cell: The cells' z [m].
        z_edge: The edges' z [m].

    Returns:
        A namespace: ``coe``, the edges' cells, ``cellsOnEdge`` as integers; ``eoc``, the cells'
        edges, ``edgesOnCell`` as integers; ``max_edges``, the maximum edges of a cell; ``n_cells``,
        the cell count; ``noc``, the cells' edge counts, ``nEdgesOnCell`` as integers; ``xc``, the
        cell centres' x [m]; ``xe``, the edge midpoints' x [m]; ``yc``, the cell centres' y [m];
        ``ye``, the edge midpoints' y [m]; ``zc``, the cell centres' z [m]; ``ze``, the edge
        midpoints' z [m].
    """
    xc, yc, zc = (np.asarray(a, np.float64) for a in (x_cell, y_cell, z_cell))
    xe, ye, ze = (np.asarray(a, np.float64) for a in (x_edge, y_edge, z_edge))
    noc = np.asarray(n_edges_on_cell, np.int64)
    eoc = np.asarray(edges_on_cell, np.int64)
    coe = np.asarray(cells_on_edge, np.int64)
    n_cells, max_edges = eoc.shape
    return types.SimpleNamespace(
        coe=coe,
        eoc=eoc,
        max_edges=max_edges,
        n_cells=n_cells,
        noc=noc,
        xc=xc,
        xe=xe,
        yc=yc,
        ye=ye,
        zc=zc,
        ze=ze,
    )


def _edge_normals(
    coe: "np.ndarray",
    n_cells: "int",
    xc: "np.ndarray",
    xe: "np.ndarray",
    yc: "np.ndarray",
    ye: "np.ndarray",
    zc: "np.ndarray",
    ze: "np.ndarray",
) -> "types.SimpleNamespace":
    """The cell and edge positions as vectors, and each edge's unit normal.

    Args:
        coe: The edges' cells, ``cellsOnEdge`` as integers.
        n_cells: The cell count.
        xc: The cell centres' x [m].
        xe: The edge midpoints' x [m].
        yc: The cell centres' y [m].
        ye: The edge midpoints' y [m].
        zc: The cell centres' z [m].
        ze: The edge midpoints' z [m].

    Returns:
        A namespace: ``cell_xyz``, the cell centres as vectors; ``edge_xyz``, the edge midpoints as
        vectors; ``normal``, each edge's unit normal.
    """
    c1, c2 = coe[:, 0], coe[:, 1]
    m1, m2 = c1 >= n_cells, c2 >= n_cells
    s1, s2 = np.where(m1, 0, c1), np.where(m2, 0, c2)
    cell_xyz = np.stack([xc, yc, zc], axis=1)
    edge_xyz = np.stack([xe, ye, ze], axis=1)
    normal = np.where(
        m1[:, None],
        cell_xyz[s2] - edge_xyz,
        np.where(m2[:, None], edge_xyz - cell_xyz[s1], cell_xyz[s2] - cell_xyz[s1]),
    )
    normal = _unit_r3(normal)
    return types.SimpleNamespace(cell_xyz=cell_xyz, edge_xyz=edge_xyz, normal=normal)


def _cell_tangent_frames(
    eoc: "np.ndarray",
    n_cells: "int",
    normal: "np.ndarray",
) -> "tuple[np.ndarray, np.ndarray]":
    """Each cell's two unit tangents to the sphere, from its first edge's normal.

    Args:
        eoc: The cells' edges, ``edgesOnCell`` as integers.
        n_cells: The cell count.
        normal: Each edge's unit normal.

    Returns:
        ``x_hat``, each cell's first unit tangent; ``y_hat``, each cell's second unit tangent.
    """
    first = normal[eoc[:, 0]]
    r_hat = np.zeros((n_cells, 3))
    r_hat[:, 2] = 1.0
    dot = 0.0 + first[:, 0] * r_hat[:, 0]
    dot = dot + first[:, 1] * r_hat[:, 1]
    dot = dot + first[:, 2] * r_hat[:, 2]
    x_hat = _unit_r3(first - dot[:, None] * r_hat)
    y_hat = np.stack(
        [
            r_hat[:, 1] * x_hat[:, 2] - r_hat[:, 2] * x_hat[:, 1],
            r_hat[:, 2] * x_hat[:, 0] - r_hat[:, 0] * x_hat[:, 2],
            r_hat[:, 0] * x_hat[:, 1] - r_hat[:, 1] * x_hat[:, 0],
        ],
        axis=1,
    )
    y_hat = _unit_r3(y_hat)
    return x_hat, y_hat


def _cells_of_order(
    edge_xyz: "np.ndarray",
    eoc: "np.ndarray",
    n: "int | np.integer",
    noc: "np.ndarray",
    normal: "np.ndarray",
) -> "types.SimpleNamespace":
    """The cells with ``n`` edges, and their edges' positions and normals.

    Args:
        edge_xyz: The edge midpoints as vectors.
        eoc: The cells' edges, ``edgesOnCell`` as integers.
        n: The edge count of the cells in turn.
        noc: The cells' edge counts, ``nEdgesOnCell`` as integers.
        normal: Each edge's unit normal.

    Returns:
        A namespace: ``cells``, the cells with ``n`` edges; ``g``, the count of those cells;
        ``loc``, those cells' edge midpoints; ``nrm``, those cells' edge normals.
    """
    cells = np.nonzero(noc == n)[0]
    g = cells.size
    edges = eoc[cells, :n]  # (g, n)
    loc = edge_xyz[edges]  # (g, n, 3)
    nrm = normal[edges]
    return types.SimpleNamespace(cells=cells, g=g, loc=loc, nrm=nrm)


def _reconstruction_system(
    alpha: "np.ndarray",
    cells: "np.ndarray",
    centre: "np.ndarray",
    dot3: "Callable[..., np.ndarray]",
    g: "int",
    loc: "np.ndarray",
    n: "int | np.integer",
    nrm: "np.ndarray",
    x_hat: "np.ndarray",
    y_hat: "np.ndarray",
) -> "types.SimpleNamespace":
    """The least-squares system for the cells with ``n`` edges, in their tangent frames.

    Args:
        alpha: The weights of the cells' least-squares fit.
        cells: The cells with ``n`` edges.
        centre: Those cells' centres.
        dot3: The row-wise dot product of two arrays of 3-vectors.
        g: The count of those cells.
        loc: Those cells' edge midpoints.
        n: The edge count of the cells in turn.
        nrm: Those cells' edge normals.
        x_hat: Each cell's first unit tangent.
        y_hat: Each cell's second unit tangent.

    Returns:
        A namespace: ``a2``, the cells' normal matrices; ``mat``, the cells' least-squares matrices;
        ``pd``, the edge midpoints' offsets in the tangent frame; ``ps``, the edge midpoints'
        positions in the tangent frame; ``pu``, the edge normals in the tangent frame; ``rhs``, the
        least-squares right-hand sides; ``tp1``, those cells' first tangents; ``tp2``, those cells'
        second tangents.
    """
    tp1, tp2 = x_hat[cells], y_hat[cells]
    ps = np.stack([dot3(loc, tp1[:, None]), dot3(loc, tp2[:, None])], axis=2)  # (g, n, 2)
    pu = np.stack([dot3(nrm, tp1[:, None]), dot3(nrm, tp2[:, None])], axis=2)
    pd = np.stack([dot3(centre, tp1), dot3(centre, tp2)], axis=1)  # (g, 2)
    a2 = alpha * alpha
    size = n + 2
    mat = np.zeros((g, size, size))
    rhs = np.zeros((g, size, 2))
    return types.SimpleNamespace(a2=a2, mat=mat, pd=pd, ps=ps, pu=pu, rhs=rhs, tp1=tp1, tp2=tp2)


def pang_solve(a: "np.ndarray", b: "np.ndarray") -> "np.ndarray":
    """MPAS's linear solve by Gaussian elimination, on a batch of systems.

    ``mpas_legs`` (``mpas_rbf_interpolation.F:1670-1698``) over ``elgs`` (``:1782-1846``) on a
    batch of systems, ``a`` (g, N, N) and the right-hand sides ``b`` (g, N, r): MPAS solves each
    column on its own copy of the matrix, and the elimination does not read the right-hand side, so
    one elimination serves both, element for element the scalar loop's.

    The rows are swapped in storage where ``elgs`` swaps ``indx``: storage row ``p`` always holds
    the source's row ``indx(p)``, with its scale beside it, so every element sees the source's
    operations in the source's order (bitwise the index-vector form) and each step reads contiguous
    slices instead of a per-cell gather.

    Args:
        a: The systems' matrices, batched.
        b: Their right-hand sides.

    Returns:
        The solutions.

    Raises:
        ValueError: If a system is singular.
    """
    a = a.copy()
    n, perm, rows = _pivot_order(a)
    b = b[rows[:, None], perm]  # b(indx(p)) at storage row p
    for i in range(n - 1):  # every row below i at once: b(j) - a(j,i) * b(i), the source's
        b[:, i + 1 :] = b[:, i + 1 :] - a[:, i + 1 :, i][:, :, None] * b[:, i, None, :]
    x = np.zeros_like(b)
    x[:, n - 1] = b[:, n - 1] / a[:, n - 1, n - 1][:, None]
    for i in range(n - 2, -1, -1):
        xi = b[:, i]
        for j in range(i + 1, n):
            xi = xi - a[:, i, j][:, None] * x[:, j]
        x[:, i] = xi / a[:, i, i][:, None]
    return x


def _pivot_order(
    a: "np.ndarray",
) -> "tuple[int, np.ndarray, np.ndarray]":
    """Each matrix eliminated in place with scaled partial pivoting: its size, pivots and rows.

    Args:
        a: The systems' matrices, batched.

    Returns:
        ``n``, the matrices' order; ``perm``, each matrix's pivot order; ``rows``, the matrix
        indices.

    Raises:
        ValueError: If a matrix has no pivot: a singular system.
    """
    g, n, _ = a.shape
    rows = np.arange(g)
    scale = np.zeros((g, n))
    for i in range(n):
        c1 = np.zeros(g)
        for j in range(n):
            c1 = np.maximum(c1, np.abs(a[:, i, j]))
        scale[:, i] = c1
    perm = np.tile(np.arange(n), (g, 1))  # the source's indx
    for j in range(n - 1):
        pi1 = np.zeros(g)
        k = np.full(g, -1)
        for i in range(j, n):
            pi = np.abs(a[:, i, j]) / scale[:, i]
            take = pi > pi1
            pi1 = np.where(take, pi, pi1)
            k = np.where(take, i, k)
        if (k < 0).any():
            raise ValueError(
                "reconstruction_coefficients: a singular RBF system (elgs found no pivot)"
            )
        for arr in (a, scale, perm):
            held = arr[:, j].copy()
            arr[:, j] = arr[rows, k]
            arr[rows, k] = held
        pj = a[:, j + 1 :, j] / a[:, j, j][:, None]  # every row below j at once: each element
        a[:, j + 1 :, j] = pj  # is the source's a(i,k) - pj(i) * a(j,k), unchanged
        a[:, j + 1 :, j + 1 :] = a[:, j + 1 :, j + 1 :] - pj[:, :, None] * a[:, j, None, j + 1 :]
    return n, perm, rows


def cell_gradient(
    field: jax.Array,
    cells_on_cell: "ArrayLike",
    edges_on_cell: "ArrayLike",
    valid: "np.ndarray",
    cells_on_edge: "np.ndarray",
    dc_edge: "ArrayLike",
    coeffs: "ArrayLike",
) -> "tuple[jax.Array, jax.Array]":
    """MALI's gradient of a cell field at cell centres.

    MALI's ``li_compute_gradient_2d`` (``shared/mpas_li_setup.F:705-818``): a cell field's
    gradient at cell centres, ``Σ_slots coeffs_reconstruct · normalGrad`` in slot order, where
    ``normalGrad = ±(f(neighbour) − f(cell)) / dcEdge`` (+ when the cell is the edge's first) and 0
    across a missing neighbour. ``cells_on_cell`` / ``edges_on_cell`` / ``valid`` (C, M) as
    ``parameterizations.front_geometry.FrontGeometry`` holds them (a missing neighbour at
    ``n_cells``), ``coeffs`` (C, M, 2) the x and y halves of :func:`reconstruction_coefficients`.

    Every product is materialised (``where(x == x, x, 0)``, `energy.py:308`'s guard) so XLA:CPU
    contracts no sum into a fused multiply-add, and ``dcEdge`` is gathered behind a barrier so the
    division is not rewritten into a reciprocal multiply: MALI's build does neither. An
    ``optimization_barrier`` around the product does not stop the contraction, which LLVM makes
    inside the fusion: with it, about a quarter of a continental mesh's cells came out one ulp off
    MALI's x gradient; with the select, none.

    Args:
        field: The cell field.
        cells_on_cell: MPAS's ``cellsOnCell``, 0-based.
        edges_on_cell: MPAS's ``edgesOnCell``, 0-based.
        valid: Whether each slot holds a neighbour.
        cells_on_edge: MPAS's ``cellsOnEdge``, 0-based.
        dc_edge: MPAS's ``dcEdge`` [m].
        coeffs: The x and y halves of ``reconstruction_coefficients``, ``(n_cells, max_edges, 2)``.

    Returns:
        The gradient's x and y components per cell.
    """
    gradient_inputs = _gradient_inputs(cells_on_cell, field)
    eoc = jnp.asarray(edges_on_cell)
    ok = jnp.asarray(valid)
    coe = jnp.asarray(cells_on_edge)
    has = ok & (gradient_inputs.coc < gradient_inputs.n)
    nbr = jnp.where(has, gradient_inputs.coc, 0)
    e = jnp.where(ok, eoc, 0)
    sign = jnp.where(jnp.arange(gradient_inputs.n)[:, None] == coe[e, 0], 1.0, -1.0)
    dc = jax.lax.optimization_barrier(jnp.asarray(dc_edge)[e])

    def held(x: jax.Array) -> jax.Array:
        return jnp.where(x == x, x, 0.0)

    ng = jnp.where(
        has, held(sign * (gradient_inputs.f[nbr] - gradient_inputs.f[:, None])) / dc, 0.0
    )
    cf = jnp.asarray(coeffs)
    gx = jnp.zeros(gradient_inputs.n, gradient_inputs.f.dtype)
    gy = jnp.zeros(gradient_inputs.n, gradient_inputs.f.dtype)
    for s in range(gradient_inputs.coc.shape[1]):
        tx = held(cf[:, s, 0] * ng[:, s])
        ty = held(cf[:, s, 1] * ng[:, s])
        gx = jnp.where(ok[:, s], gx + tx, gx)
        gy = jnp.where(ok[:, s], gy + ty, gy)
    return gx, gy


def _gradient_inputs(
    cells_on_cell: "jax.Array | np.ndarray | np.bool_ | np.number | bool | int | float | complex",
    field: "jax.Array",
) -> "types.SimpleNamespace":
    """The field and the cells' neighbours as arrays, and the cell count.

    Args:
        cells_on_cell: MPAS's ``cellsOnCell``, 0-based.
        field: The cell field.

    Returns:
        A namespace: ``coc``, the cells' neighbours; ``f``, the field; ``n``, the cell count.
    """
    f = jnp.asarray(field)
    n = f.shape[0]
    coc = jnp.asarray(cells_on_cell)
    return types.SimpleNamespace(coc=coc, f=f, n=n)


# The halo.


class HaloEffect(_jax_effects.Effect):
    """The halo update's side effect: a collective every rank issues.

    Ordered, so a rank's program issues its halo collectives in program order, one at a time, and
    every rank in the same order (the ranks run one program); XLA:CPU otherwise dispatches
    independent callbacks concurrently. Allowed in control flow and under `jax.checkpoint`, which
    JAX's own ordered IO effect is not (`Effects not supported in partial-eval of checkpoint/remat`)
    and the model's scan step is. Sound for a pure exchange: a re-run under remat copies the same
    bytes in the same order on every rank.
    """

    def __str__(self) -> str:
        """The effect's name.

        Returns:
            ``'Halo'``.
        """
        return "Halo"


_HALO_EFFECT = HaloEffect()
for _registry in (
    _jax_effects.lowerable_effects,
    _jax_effects.ordered_effects,
    _jax_effects.control_flow_allowed_effects,
    _jax_effects.custom_derivatives_allowed_effects,
    _jax_effects.remat_allowed_effects,
):
    _registry.add_type(HaloEffect)


def halo_pair(
    exchange: Callable[[np.ndarray], np.ndarray], ghost_rows: np.ndarray, name: str
) -> tuple:
    """A rank's halo update and restriction, as a pair of operators.

    Private: a rank's update H (each ghost row its owner's value, ``exchange``, a collective
    carrying :class:`HaloEffect`) and restrict R (``ghost_rows`` zero, local), each declared the
    other's transpose. They are not each other's operator transposes: the pair gives the true
    gradient only inside :func:`halo_stencil`'s pattern, which is why nothing else may build it. H's
    lowering follows `io_callback`'s (`jax._src.callback.emit_python_callback` with the effect's
    token), private JAX as `solver/diagnostic.py` uses; the halo rows are its upgrade guard.

    Args:
        exchange: The halo exchange: each ghost row its owner's value.
        ghost_rows: The rank's ghost rows.
        name: The halo's name.

    Returns:
        The update and the restriction.
    """
    from jax._src import callback as _jax_callback
    from jax.extend import core as jex_core
    from jax.interpreters import ad, mlir

    update_p = jex_core.Primitive(f"{name}_update")

    def _host(a: np.ndarray) -> tuple:
        return (np.asarray(exchange(np.asarray(a)), dtype=np.float64),)

    def _update_lowering(ctx: "mlir.LoweringRuleContext", x: "mlir.ir.Value") -> "Sequence":
        token = ctx.tokens_in.get(_HALO_EFFECT)
        result, token, _ = _jax_callback.emit_python_callback(
            ctx,
            _host,
            token,
            [x],
            cast("Sequence[jax.core.ShapedArray]", ctx.avals_in),
            ctx.avals_out,
            has_side_effect=True,
            returns_token=True,
        )
        ctx.set_tokens_out(ctx.tokens_in.update_tokens(mlir.TokenSet({_HALO_EFFECT: token})))
        return result

    update_p.def_impl(lambda x: jax.jit(update_p.bind)(x))
    update_p.def_effectful_abstract_eval(
        lambda x: (jax.core.ShapedArray(x.shape, x.dtype), {_HALO_EFFECT})
    )
    mlir.register_lowering(update_p, _update_lowering, cacheable=False)

    restrict_p = jex_core.Primitive(f"{name}_restrict")

    def _restrict(x: jax.Array) -> jax.Array:
        return x.at[ghost_rows].set(0.0)

    restrict_p.def_impl(_restrict)
    restrict_p.def_abstract_eval(lambda x: jax.core.ShapedArray(x.shape, x.dtype))
    mlir.register_lowering(restrict_p, mlir.lower_fun(_restrict, multiple_results=False))

    ad.deflinear2(update_p, lambda ct, x: [restrict_p.bind(ct)])
    ad.deflinear2(restrict_p, lambda ct, x: [update_p.bind(ct)])
    return update_p.bind, restrict_p.bind


def halo_stencil(
    stencil: Callable,
    local: "LocalMesh",
    exchange: Callable[[np.ndarray], np.ndarray],
    *,
    name: str = "halo",
) -> Callable:
    """The one spelling of a distributed stencil.

    ``stencil`` applied on the rank's local mesh (``local``, a `mesh.partition.LocalMesh`) between
    an update of its inputs and a restrict of its outputs. ``stencil`` maps a pytree of local cell
    arrays (the local cells on the leading axis, the owned first) to another; the returned function
    updates every input leaf (each ghost row its owner's value, ``exchange``), applies it and zeroes
    every output leaf's ghost rows, which this rank cannot compute.

    Its backward is owner-computes, which keeps it bitwise. The output cotangent's ghost rows take
    their owners' values, the local VJP runs in the whole mesh's edge order (the local mesh numbers
    its edges ascending by global id), and the input cotangent's ghost rows are dropped: their
    owners compute those contributions themselves. So an owned cell's cotangent is the same
    contributions in the same order as the whole-mesh VJP, with no partial sum crossing ranks.

    It is the true gradient only when every output that reads an owned cell is computed on its
    owner, Jacobian included: those outputs lie within the stencil's radius r of an owned cell, and
    each one's linearization reads the primal r further, so the local mesh needs 2r rings (at r
    rings a radius-2 composition moved owned cells by up to 1e-9 relative). The radius is derived at
    trace time (:func:`stencil_radius`, along each array's path through this module's operators),
    never declared, and a mesh with fewer than 2r rings is refused, as is a stencil with no finite
    radius.

    Args:
        stencil: The step: a function of a pytree of local cell arrays.
        local: The rank's local mesh.
        exchange: The halo exchange: each ghost row its owner's value.
        name: The halo's name.

    Returns:
        The distributed step.
    """
    rings = int(np.max(local.ring)) if np.size(local.ring) else 0
    update, restrict = halo_pair(exchange, np.flatnonzero(np.asarray(local.ring) > 0), name)
    checked: dict = {}

    def step(cells: object) -> object:
        leaves, tree = jax.tree_util.tree_flatten(cells)
        key = (tree, tuple((np.shape(x), str(jnp.result_type(x))) for x in leaves))
        if key not in checked:
            radius = stencil_radius(stencil, cells, sizes=(local.mesh.n_cells, local.mesh.n_edges))
            if 2 * radius > rings:
                raise HaloReachError(
                    f"halo_stencil: a stencil of radius {radius} on a local mesh of {rings} "
                    "ring(s). Its owner-computes backward needs every output that reads an owned "
                    "cell computed on the owner, so the mesh's rings must cover twice the radius"
                )
            checked[key] = radius
        return jax.tree_util.tree_map(restrict, stencil(jax.tree_util.tree_map(update, cells)))

    return step
