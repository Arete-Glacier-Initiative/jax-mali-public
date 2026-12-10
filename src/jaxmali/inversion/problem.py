"""The reduced problem: the assembled objective and its operators, in the layer that owns them.

The assembled cost, the observation operators, the error weighting and the priors are
`inversion/`'s; the run driver operates the model and assembles none of them. The
value-and-gradient, the logged cost and the Hessian-vector products are built here, over the
caller's forward, never as closures in the driver.

**The operator is the composed one.** `hessian_operator` takes one callable, the caller's forward
through the velocity node, and every derivative in it is JAX's. A hand composition (the solver's
tangent, adjoint and second-order product taken as callables, the log10 control's chain rule applied
by hand on both sides) is a second seam beside the velocity node: a node kind then reaches the
forward and not the derivatives, and the hand-written chain drops the transform's own curvature, the
diagonal `ln10 · g_z · v`, giving an operator that is neither Newton nor Gauss–Newton. Here the
chain term cannot be dropped because nobody writes it.

Nothing here imports a solver. `observation_of` (and the forward the value-and-gradient closes over)
arrive as callables, which is what keeps this layer above the model and below nothing (the
architecture test's layer rule).

**The value-and-gradient lives here too.** `cost_of` / `value_and_grad_seeded` / `cost_seeded` are
the objective over the caller's forward: the model through the velocity node, differentiated by JAX
and by nothing else.

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.inversion.objective import (
    velocity_misfit,
    velocity_misfit_curvature,
)
from jaxmali.inversion.regularization import (
    TIKHONOV_GAMMA_A,
    TIKHONOV_GAMMA_S,
    area_balanced_preconditioner,
    prior_preconditioner,
    tikhonov,
    tikhonov_operator,
    voronoi_slope_energy,
)

if TYPE_CHECKING:
    import scipy.sparse as sp
    from jax.typing import ArrayLike

    from jaxmali.inversion.hessian import LowRankHessian

#: how a trust-region method applies the reduced Hessian: ``per_product``, `hessian_operator`, which
#: re-traces the forward inside every product; ``held``, the forward linearized once per control and
#: applied per product (`hessian_linearize` / `hessian_product`). **Which one a method RUNS is the
#: method's (`study.TRUST_REGION_METHODS`' ``linearization``), because the two differ for a
#: structural reason.** Gauss–Newton's product is `jvp` then `vjp` of the forward: held stages the
#: node's tangent primitive and its registered transpose, the same two primitives: bitwise, the
#: default. Newton's is `jvp(grad(cost))`: held cuts the fused backward primitive into `adjoint_p`
#: at the linearize and `hvp_p` per product, and the misfit's cotangent arithmetic is compiled in a
#: split program: a third arithmetic (4.09e-12 on the gradient through the composed scan) under the
#: ``composed`` MISFIT SPELLING. Under ``curvature`` (`NEWTON_MISFIT_FORMS`) nothing is left to
#: fold, held is bitwise the per-product Newton product, and it is Newton-CG's default too.
HESSIAN_LINEARIZATIONS: tuple[str, ...] = ("per_product", "held")

#: How the Newton product spells eq. 6's second order. ``curvature``: the product differentiates eq.
#: 6 written with its own diagonal curvature, ``½ Σ D (u − u_obs)²`` (`misfit_curvature_form`; ``D``
#: = `curvature`, precomputed and concrete). It is the same function (eq. 6 is a sum of squares in
#: the model field, so ``D`` is its whole curvature) and it is the spelling Gauss–Newton's product
#: already uses. What it changes is that the cotangent's tangent is ``u̇ · D``, one multiply by a
#: concrete array, which leaves XLA nothing to CONSTANT-fold: so `held` and `per_product` compute
#: the same bits (on an analytic fixture 0 of 20 entries differ, where the composed spelling differs
#: on 2-7; on a Newton-CG twin through the FO node the controls, the `J` history, the inner record
#: and every derivative solve's (rhs, out) digest are identical). ``composed``: the replaced
#: spelling, selectable: ``jvp(grad(cost))`` of `misfit`, whose ``(model − obs) / safe_e`` divides
#: by a captured constant that the one-program executable folds into multiplies by ``1/e``, ``2/e``…
#: and a split (held) program performs as a true division (`objective.py`'s divide), which is why
#: `held` is a third arithmetic on Newton-CG under it and motion under ``curvature``. Moving the
#: default between them moves the Newton product at the ulp (8.3e-18 on the fixture) and is a
#: behaviour change, stated as one.
NEWTON_MISFIT_FORMS: tuple[str, ...] = ("curvature", "composed")


def host(obs: object) -> object:
    """The observable on the host for a ``record`` callback.

    An array for the velocity-only problem, the same channels as numpy arrays for one carrying the
    surface term; `np.asarray` of a dict is a 0-d object array no consumer can read.

    Args:
        obs: The observable.

    Returns:
        The observable as numpy arrays.
    """
    return jax.tree.map(np.asarray, obs)


# ---- The RECORD fires after the forward, before the transpose ----------------------------------
#
# The record reads the cost counters at the moment it runs, so where it runs is part of what it
# records. As a `jax.debug.callback` on J it has no data dependence on the transpose, and XLA:CPU
# places it wherever the compiled schedule puts it: one trace order records before the adjoint with
# a light payload and after it with a heavier one, and after it in every run once the payload holds
# a while loop, so a run's first evaluation can record its own adjoint's linear iterations. The
# record is therefore a host call that returns a token, and the transpose's seed cotangent is read
# through a host identity on that token: every derivative call waits for the record. The seed is
# exactly 1.0, so J and g are unchanged bit for bit.


def record_token(record: Callable, j: "jax.Array", z: "jax.Array", payload: object) -> jax.Array:
    """``record(z, J, payload)`` as a host call returning a zero token.

    Its inputs are primal values only (an `io_callback` has no derivative).

    Args:
        record: The host callback.
        j: The cost.
        z: The control, ``(n_fields, n_cells)``.
        payload: What the callback is handed beside the cost (``_record_payload``).

    Returns:
        A zero token the cost's value waits on.
    """

    def record_on_host(v: np.ndarray, zz: np.ndarray, uu: object) -> np.ndarray:
        record(np.asarray(zz), float(v), host(uu))
        return np.zeros((), dtype=np.asarray(v).dtype)

    from jax.experimental import io_callback

    j, z, payload = jax.lax.stop_gradient((j, z, payload))
    return io_callback(record_on_host, jax.ShapeDtypeStruct((), j.dtype), j, z, payload)


def after_record(tok: jax.Array, x: jax.Array) -> jax.Array:
    """``x`` unchanged, readable only once the record's host call has returned.

    A host identity, because XLA:CPU drops an `optimization_barrier` from the compiled program
    (measured: the adjoint then read the cotangent directly).

    Args:
        tok: The record's token.
        x: The value.

    Returns:
        ``x`` unchanged.
    """
    return jax.pure_callback(
        lambda t, v: np.asarray(v), jax.ShapeDtypeStruct(x.shape, x.dtype), tok, x
    )


@jax.custom_vjp
def _recorded(j: jax.Array, tok: jax.Array) -> jax.Array:
    """A cost value whose cotangent passes the record first.

    ``j`` unchanged; its cotangent passes `after_record`, so a reverse-mode derivative of
    ``j`` (`value_and_grad_seeded`, `optimize.fit`'s over `cost_of`) starts after the record.

    Args:
        j: The cost.
        tok: The record's token.

    Returns:
        ``j`` unchanged.
    """
    return j


def _recorded_fwd(j: jax.Array, tok: jax.Array) -> tuple:
    return j, tok


def _recorded_bwd(tok: jax.Array, ct: jax.Array) -> tuple:
    return after_record(tok, ct), jnp.zeros_like(tok)


_recorded.defvjp(_recorded_fwd, _recorded_bwd)


def _uv_half(push: Callable, v: "ArrayLike") -> "jax.Array":
    """The observation half of the velocity's linearized push.

    ``push(v)``'s observation half — `SurfaceVelocityProblem.uv_push`'s body, a module
    function so the `Partial` around it is a pytree with a static callable.

    Args:
        push: The held linearization's push-forward (``hessian_linearize``).
        v: A control direction.

    Returns:
        The push's velocity, ``push(v)[1]``.
    """
    return push(v)[1]


#: What the MODEL writes where it has no velocity. A cell outside the dynamic ice at an epoch
#: instant is not a cell of the velocity solve: the FO decode scatters the solve's nodes into zeros
#: (`solver/fo/head.py`, `seed_from_nodes`), as MALI zeroes `normalVelocity` off dynamic edges
#: (`mpas_li_velocity_external.F:673-675`), so the 0 there is a fill value, not a zero velocity. It
#: is left as it is (a NaN would poison the gradient) and the misfit's domain excludes it
#: (`SurfaceVelocityProblem.domain`).
MODEL_FILL: float = 0.0


def _support_cotangent(w: "jax.Array", du: "jax.Array") -> "jax.Array":
    """The velocity's Gauss-Newton cotangent completed to the observable's shape.

    ``w``, the velocity's Gauss–Newton cotangent ``(..., 2)``, completed to the observable's
    shape ``du``: the support channel (`observations.SUPPORT_CHANNEL`) carries no derivative, so its
    cotangent is zero. An observable without the channel is returned as is.

    Args:
        w: The velocity's cotangent, ``(..., n_cells, 2)``.
        du: The observable's tangent, whose shape the cotangent takes.

    Returns:
        ``w``, with a zero support channel where ``du`` carries one.
    """
    extra = jnp.shape(du)[-1] - jnp.shape(w)[-1]
    if extra == 0:
        return w
    return jnp.concatenate([w, jnp.zeros(jnp.shape(du)[:-1] + (extra,), jnp.result_type(w))], -1)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class HeldPush:
    """A held Gauss–Newton linearization with its domain.

    ``push`` the linear push-forward ``v -> du`` (`hessian_linearize`, `uv_push`), ``domain`` the
    misfit's per-epoch domain at the linearization point's trajectory, which the tabulated ``D``
    carries in `misfit_hessian_product`. Callable as the push it holds, so every consumer that
    applies or transposes a push is unchanged, and a pytree, so it crosses the product's `jax.jit`.
    """

    push: Any
    domain: Any

    def __call__(self, v: "ArrayLike") -> None:
        """The push-forward of ``v``.

        Args:
            v: A control direction.

        Returns:
            ``push(v)``.
        """
        return self.push(v)


@dataclass(frozen=True)
class _SurfaceVelocityCost:
    """The surface-velocity problem's fields and its cost.

    The misfit of eq. 6 and the regularizer of eq. 7 on the problem's fields, their sum, and the
    cost's seeded and recorded evaluations: `SurfaceVelocityProblem` adds its second-order
    operators on this base.
    """

    u_obs: Any

    v_obs: Any

    err_u: Any

    err_v: Any

    observed: Any

    cell_area: Any

    prior: Any  # (2, n) log10 prior, or a sequence of two fields

    cells_on_edge: Any  # interior edges only

    dc_edge: Any

    dv_edge: Any

    gamma_s: float = TIKHONOV_GAMMA_S

    gamma_a: float = TIKHONOV_GAMMA_A

    #: clause 6: `observations.VELOCITY_SUPPORTS`: ``dynamic`` the scored walk's dynamic ice under
    #: each observation's read, ``unmasked`` clause 4's domain
    velocity_support: str = "dynamic"

    cache: dict = field(default_factory=dict, compare=False, repr=False)

    # ---- the objective ---------------------------------------------------
    @property
    def n_epochs(self) -> "int | None":
        """The observation set's epoch count.

        ``None`` for a snapshot, whose observations are ``(n_cells,)``; ``n`` for a trajectory's
        ``(n, n_cells)`` (clause 3 above).
        """
        return None if np.ndim(self.u_obs) == 1 else int(np.shape(self.u_obs)[0])

    @staticmethod
    def walk_start(
        z: "np.ndarray | jax.Array", h0: "np.ndarray | jax.Array"
    ) -> "np.ndarray | jax.Array":
        """The thickness the walk starts from at a control.

        The thickness the walk starts from at the control ``z``, and so the start every staged
        set's first knot reads (the frame is declared in inversion/, and the driver decides neither
        it nor the prior). Without a start-surface control it is the state's ``h0``.

        Args:
            z: The control, ``(n_fields, n_cells)``.
            h0: The start state's ice thickness per cell [m].

        Returns:
            The walk's start thickness per cell [m]: ``h0`` without a start-surface control.
        """
        return h0

    def support(self) -> str:
        """The velocity support the misfit reads.

        Returns:
            ``velocity_support``.

        Raises:
            ValueError: If ``velocity_support`` is not one of ``VELOCITY_SUPPORTS``.
        """
        from jaxmali.inversion.observations import VELOCITY_SUPPORTS

        if self.velocity_support not in VELOCITY_SUPPORTS:
            raise ValueError(
                f"velocity_support must be one of {VELOCITY_SUPPORTS}, "
                f"got {self.velocity_support!r}"
            )
        return self.velocity_support

    def domain(self, uv: "jax.Array | dict") -> "jax.Array | dict":
        """The misfit's domain at ``uv``.

        Observed and, under the ``dynamic`` support (clause 6, the default), the cell is dynamic ice
        at that epoch's solve state in the scored walk (the observable's support channel); under
        ``unmasked`` (clause 4) the model carries a velocity there at that instant, either component
        off `MODEL_FILL`. Boolean, per epoch on a trajectory; it carries no derivative (the domain
        is the point's, as a mask is).

        Args:
            uv: The model's surface velocity per cell, ``(..., n_cells, 2)``, with or without its
                support.

        Returns:
            The misfit's domain per cell.
        """
        if self.support() == "dynamic":
            from jaxmali.inversion.observations import observed_support

            return jnp.asarray(self.observed) & observed_support(cast("jax.Array", uv))
        has = (jnp.asarray(uv[..., 0]) != MODEL_FILL) | (jnp.asarray(uv[..., 1]) != MODEL_FILL)
        return jnp.asarray(self.observed) & has

    def misfit(self, uv: "jax.Array | dict") -> "jax.Array":
        """Eq. 6 on the surface channel.

        ``uv`` is ``(n_cells, 2)``, or ``(n_epochs, n_cells, 2)`` against stacked observations,
        where it is the mean over the epochs of the per-instant eq. 6 (clause 3) — over `domain`
        (clause 4), the divisor the total area.

        Args:
            uv: The model's surface velocity per cell, ``(..., n_cells, 2)``, with or without its
                support.

        Returns:
            Eq. 6's misfit.
        """
        i = velocity_misfit(
            [(uv[..., 0], self.u_obs, self.err_u), (uv[..., 1], self.v_obs, self.err_v)],
            cell_area=self.cell_area,
            observed=self.observed,
            domain=cast("jax.Array", self.domain(uv)),
        )
        return i if self.n_epochs is None else i / self.n_epochs

    def regularization(self, z: "jax.Array") -> "float | jax.Array":
        """Eq. 7, joint over the two controls, on the Voronoi slope identity.

        Args:
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            Eq. 7's regularization.
        """
        return tikhonov(
            [z[0], z[1]],
            [self.prior[0], self.prior[1]],
            cell_area=self.cell_area,
            slope_energy=self._slope_energy,
            gamma_s=self.gamma_s,
            gamma_a=self.gamma_a,
        )

    def cost(self, uv: "jax.Array | dict", z: "jax.Array") -> "jax.Array":
        """The cost, the misfit plus the regularization.

        ``J = I + R``, the callable `optimize.fit` consumes once the caller has bound ``uv`` to its
        own forward.

        Args:
            uv: The model's surface velocity per cell, ``(..., n_cells, 2)``, with or without its
                support.
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            The cost.
        """
        return self.misfit(uv) + self.regularization(z)

    def _slope_energy(self, q: "jax.Array") -> "jax.Array":
        return voronoi_slope_energy(
            q, cells_on_edge=self.cells_on_edge, dc_edge=self.dc_edge, dv_edge=self.dv_edge
        )

    def weighted(self, d: "tuple | dict", du: "jax.Array | dict") -> "jax.Array | dict":
        """``D · du`` in observation space.

        The Gauss–Newton product's whole observation-space curvature (clause 1): per component on
        the ``(..., 2)`` velocity channel. One spelling for both products, so `hessian_operator` and
        `misfit_hessian_product` cannot drift; a problem whose observable carries more channels
        (`SurfaceVelocityElevationProblem`) overrides it. The support channel's cotangent is zero
        (`_support_cotangent`).

        Args:
            d: ``D`` per component.
            du: The observable's tangent.

        Returns:
            ``D du`` in observation space.
        """
        return _support_cotangent(
            jnp.stack([d[0] * du[..., 0], d[1] * du[..., 1]], axis=-1), cast("jax.Array", du)
        )

    # ---- the value-and-gradient, and the logged cost ------------------------------
    def _record_terms(self, obs: "object", z: "jax.Array") -> "dict | None":
        """The cost's terms for a ``record`` callback, or ``None``.

        The cost's terms for a ``record`` callback, or ``None`` (here: the record carries the
        observable alone). `CellSetProblem` returns its terms.

        Args:
            obs: The observable.
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            ``None``: the record carries the observable alone.
        """
        return None

    def _record_payload(self, uv: "jax.Array", z: "jax.Array") -> object:
        """What a ``record`` callback is handed.

        The observable, with the terms beside it under ``"terms"`` when `_record_terms` gives any (a
        dict observable only).

        Args:
            uv: The model's surface velocity per cell, ``(..., n_cells, 2)``, with or without its
                support.
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            The observable, with the cost's terms where the problem has them.
        """
        tt = self._record_terms(uv, z)
        return uv if tt is None else {**cast("dict", uv), "terms": tt}

    def cost_of(self, forward: Callable, *, record: "Callable | None" = None) -> Callable:
        """``z -> J`` over the caller's forward ``forward(z) -> uv``.

        ``z -> J`` over the caller's forward ``forward(z) -> uv`` (the model through the velocity
        node): the callable `optimize.fit` consumes for the first-order methods.
        ``record(z, J, uv)`` is a host callback per evaluation (the driver's rung ladder and rolling
        checkpoint); the derivative is `jax.grad`'s through the node, its cotangent passing the
        record first (`_recorded`, a custom VJP), and nothing here names a solver.

        Args:
            forward: The caller's forward, from the control to the observable.
            record: A host callback handed each evaluation's control, cost and payload, or None.

        Returns:
            The cost, ``z -> J``.
        """

        def cost(z: "jax.Array") -> "jax.Array":
            uv = forward(z)
            j = self.cost(uv, z)
            if record is not None:
                j = _recorded(j, record_token(record, j, z, self._record_payload(uv, z)))
            return j

        return cost

    def value_and_grad_seeded(
        self, forward: Callable, *, record: "Callable | None" = None
    ) -> "Callable":
        """The cost and its gradient with the solver's seed, jitted once.

        ``(z, seed) -> ((J, seed_out), dJ/dz)`` jitted once over
        ``forward(z, seed) -> (uv, seed_out)``: the trust-region loop's gradient. The solver's seed
        is a traced argument, so every solve after the first adopts it and the reverse graph is
        traced once rather than per call (an un-jitted `jax.value_and_grad(cost)` re-traces the
        reverse graph at every evaluation, minutes each on a 10^5-cell mesh). ``record`` as
        `cost_of`.

        Args:
            forward: The caller's forward, from the control to the observable.
            record: A host callback handed each evaluation's control, cost and payload, or None.

        Returns:
            ``(z, seed) -> ((J, seed_out), dJ/dz)``, jitted.
        """

        def cost_seeded(z: "jax.Array", seed: object) -> tuple:
            uv, s = forward(z, seed)
            j = self.cost(uv, z)
            if record is not None:
                j = _recorded(j, record_token(record, j, z, self._record_payload(uv, z)))
            return j, s

        return jax.jit(jax.value_and_grad(cost_seeded, has_aux=True))

    def cost_seeded(self, forward: Callable) -> "Callable":
        """The cost at a trial point with the solver's seed, jitted and unlogged.

        ``(z, seed) -> (J, seed_out)`` jitted and unlogged: the ratio test's value at a trial
        point: one solve, no adjoint, no record.

        Args:
            forward: The caller's forward, from the control to the observable.

        Returns:
            ``(z, seed) -> (J, seed_out)``, jitted.
        """

        def cost_seeded(z: "jax.Array", seed: object) -> tuple:
            uv, s = forward(z, seed)
            return self.cost(uv, z), s

        return jax.jit(cost_seeded)

    # ---- One walk per control: the trial linearizes and differentiates ------------------
    def value_and_grad_linearized_seeded(
        self, forward: Callable, *, record: "Callable | None" = None
    ) -> Callable:
        """One forward, linearized, and its gradient, jitted once over ``forward(z, seed, *args)``.

        ``(z, seed, *args) -> (J, seed_out, uv, push, g)`` jitted once over
        ``forward(z, seed, *args) -> (uv, seed_out)``: one forward, linearized, and its gradient.
        ``args`` are traced and never differentiated: the fixed-dt optimizer's step; none on every
        other walk, whose program is the one it was. ``push`` is the linearization of
        ``z -> (J, uv)``; the products take its ``uv`` half (`uv_push`). ``record`` as
        `value_and_grad_seeded`: fired after the forward and before the transpose, where that
        program fires it.

        **Why.** A Gauss–Newton trust-region step at a control would otherwise use three walks of
        one forward: the trial (`cost_seeded`), the gradient (`value_and_grad_seeded`) and the
        products' held linearization (`hessian_linearize`), each from the previous walk's output
        seed. On a snapshot the repeats adopt the seed and cost nothing; on a transient each
        re-solves all ``S`` steps, and the step's ``f``, ``g`` and ``H`` come from three
        neighbouring trajectories. This is the one walk the three are read from. ``push`` holds the
        forward's own residuals (every slot's converged root, which the scan's checkpoint saves,
        `model.STEP_CHECKPOINT`), so no product re-solves. The seed rides as ``jax.linearize``'s
        auxiliary output.

        **The gradient is the joint linearization's transpose, in this PROGRAM, and that is what
        makes it motion.** `value_and_grad_seeded` is `jax.linearize` of the whole cost then its
        transpose at 1, in one program; this is the same construction, so ``g`` and ``J`` are its
        bits. Every split spelling is not, on a Newton-CG twin at one (z, seed) through the FO node:
        ``pushᵀ(∂I/∂uv) + ∇R`` reads hundreds of entries one ulp off (the misfit's pullback and
        ``∇R`` are each bitwise; it is how the one backward pass combines the regularization's
        cotangent with the forward's that a sum of the two pieces does not reproduce), and the joint
        transpose in a second program reads thousands. The price is stated rather than hidden: the
        adjoint sweep runs at the trial, so a rejected trial spends one sweep the three-walk
        spelling does not (an accepted step spends exactly one either way).

        Args:
            forward: The caller's forward, from the control to the observable.
            record: A host callback handed each evaluation's control, cost and payload, or None.

        Returns:
            ``(z, seed, *args) -> (J, seed_out, uv, push, g)``, jitted.
        """

        def lin(z: "jax.Array", seed: object, *args: object) -> tuple:
            def full(q: "jax.Array") -> tuple:
                uv, s = forward(q, seed, *args)
                return (self.cost(uv, q), uv), s

            (j, uv), push, s = jax.linearize(full, z, has_aux=True)
            one = jnp.ones_like(j)
            if record is not None:
                one = after_record(record_token(record, j, z, self._record_payload(uv, z)), one)
            (g,) = jax.linear_transpose(push, z)((one, jax.tree.map(jnp.zeros_like, uv)))
            return j, s, uv, push, g

        return jax.jit(lin)

    def uv_push(self, push: Callable, uv: "jax.Array | None" = None) -> Callable:
        """The velocity half of the linearized push, as a pytree.

        The ``uv`` half of `value_and_grad_linearized_seeded`'s joint push, as a pytree the
        product executable takes across its `jax.jit` boundary: ``v -> du`` with its transpose
        ``w -> pushᵀ(0, w)``, so `hessian_product` and `misfit_hessian_product` apply it unchanged
        (Bitwise the products from `hessian_linearize`'s push of the same walk, on an analytic
        fixture and through the FO node). Given the walk's ``uv`` it carries that point's domain
        (clause 4, `HeldPush`), as `hessian_linearize`'s does.

        Args:
            push: The held linearization's push-forward (``hessian_linearize``).
            uv: The observable at the linearization point, or None.

        Returns:
            The velocity half of ``push``, held with its domain where ``uv`` is given.
        """
        half = jax.tree_util.Partial(_uv_half, push)
        return half if uv is None else HeldPush(half, self.domain(uv))


@dataclass(frozen=True)
class SurfaceVelocityProblem(_SurfaceVelocityCost):
    """The surface-velocity inversion problem of Barnes et al. (2021), eqs. 6 and 7.

    Barnes et al. (2021) eq. 6 + eq. 7 on surface ``(u, v)`` at cells, assembled once for a case and
    reused by every method.

    The control is ``z = (log10 p_1, log10 p_2)``: eq. 7 is written on ``log10`` and the base is
    load-bearing (`regularization.py`'s point 3), so the problem is stated in that space and the
    caller's chain rule is what maps it to the solver's fields.

    **The objective contract: what this class requires of its misfit ``I(u)``, and why a violation
    is silent.** ``∂I/∂u`` must be AFFINE in ``u`` with a CONSTANT DIAGONAL slope ``D``
    (`curvature`) and the offset `d_misfit_du` writes, ``D (u − u_obs)``:
    ``∇I(u₂) − ∇I(u₁) = D (u₂ − u₁)`` and ``∇²I = diag(D)``. The forward ``F`` may be arbitrarily
    nonlinear and return any stacked output; the misfit may not. What follows:

    1. **Gauss–Newton is defined by that split, Newton needs no ``D``.** The Gauss–Newton product's
       whole observation-space curvature is ``w = D · du`` (`hessian_operator`'s ``newton=False``
       branch, `misfit_hessian_product`); the Newton product is ``jvp(grad(J))`` of any
       differentiable cost. So as the objective generalizes, Gauss–Newton degrades first. The Newton
       default reads the same tabulated ``D`` (`misfit_curvature_form`, which is eq. 6 only under
       this contract); ``misfit_form="composed"`` (``jvp(grad)`` of `misfit` itself) stays the
       general spelling, the one to select for an objective outside the contract.
    2. **The failure is silent in the dangerous direction.** A non-diagonal error covariance
       (correlated velocity errors are physically real), an H¹ output norm, a Huber or an L1 misfit
       all still run: `curvature` keeps a diagonal, the gradient (`jax.grad` of the cost) stays
       correct, and the optimizer descends badly rather than failing.
    3. **The shape: the transient inversion.** The observations may carry a leading epoch axis
       (``u_obs`` / ``err_u`` / ``observed`` of shape ``(n_epochs, n_cells)`` and ``uv`` of shape
       ``(n_epochs, n_cells, 2)``), and every method here indexes the component axis last (``uv[...,
       0]``), which traces to the identical jaxpr on ``(n_cells, 2)`` (the value and its gradient),
       so the snapshot's program is unchanged by construction. **The time normalisation is eq. 6's
       own, extended**: eq. 6 divides by the measure of the domain it integrates over (``1/(2A)``,
       "normalised by area, not by cell count"), so a trajectory's misfit is the mean over its
       ``n_epochs`` instants of the per-instant eq. 6 (``1/(2 A n_epochs)``), which (a) is eq. 6
       exactly at one epoch (the hard limit), and (b) keeps the paper's ``gamma_s``/``gamma_a``,
       calibrated against one instant, in the same balance with the data however many epochs a
       window holds. The curvature ``D`` carries the same ``1/n_epochs``, so the contract (affine
       gradient, constant diagonal slope) holds on the stacked axis unchanged.
    4. **The domain.** The misfit compares observations only where the MODEL has a velocity: its
       domain is ``observed`` AND the cell carries a velocity at that epoch instant (`domain`;
       `MODEL_FILL` is what the model writes elsewhere). Eq. 6's divisor stays the total area. ``D``
       at a point is the tabulated diagonal on that point's domain (`curvature_at`), the gradient's
       source term (`d_misfit_du`) and the Newton spelling (`misfit_curvature_form`) read it, and a
       held Gauss–Newton linearization carries its point's domain (`HeldPush`). The contract above
       holds on the domain; across a fill cell the misfit is no longer a function of ``u`` there at
       all. Its consequence is bounded and stated: the fill has zero tangent, so ``du`` vanishes off
       the domain and a Gauss–Newton product is what it was; the gradient's source term at a fill
       cell reaches at most a CONSTRAINED row of the transpose solve (the padded build's zeroed
       Dirichlet nodes), whose θ-derivative is zero, so the gradient moves only within the
       derivative solves' tolerance. It is ``J``'s value that changes, by the constant
       ``(0 − u_obs)²/σ²`` a non-dynamic observed cell carried (rare, but one such cell can sit at
       ~10³ σ).
    6. **The support is the scored walk's dynamic ICE (``velocity_support``,
       `observations.VELOCITY_SUPPORTS`).** Under ``dynamic`` (the default) clause 4's "the cell
       carries a velocity" is replaced by "the cell is dynamic ice at the state that epoch's
       velocity was solved on, in the walk being scored": the observable's support channel
       (`observations.with_support`, read by `observations.observed_support`), built from bits the
       walk computes anyway. They differ: a non-dynamic FE node beside the margin carries a
       velocity, and a dynamic cell can read exactly 0. The domain is still the point's, so the
       contract holds on it as in clause 4. ``unmasked`` is clause 4 as it stood, selectable.

    Clause 5 is `SurfaceVelocityElevationProblem`'s. Enforced by
    `test_the_OBJECTIVE_CONTRACT_holds_and_a_HUBER_an_L1_or_a_CORRELATED_misfit_is_REFUSED` in
    `tests/unit/test_inversion_hessian.py` (the affine-gradient and Hessian clauses on random pairs;
    negative controls a Huber, an L1, a correlated-error and a re-weighted misfit, each refused by
    the clause it breaks).
    """

    # ---- the curvature, and the metric -----------------------------------
    @property
    def curvature(self) -> tuple | dict:
        """``d^2 I / du^2`` in observation space: diagonal, exactly (eq. 6 is a sum of squares).

        Built once, and concrete however it is first reached: the composed Gauss–Newton product
        reads it inside a `jax.jit` trace, and under omnistaging every `jnp` op in a trace stages a
        tracer, so a value first built inside a trace would cache that trace's tracers and fail on
        the next (an unexpected-tracer error). `ensure_compile_time_eval` evaluates the diagonal
        eagerly whatever the caller is doing.

        """
        if "curv" not in self.cache:
            # the trajectory's time mean (clause 3) divides the curvature as it divides `misfit`
            e = self.n_epochs
            with jax.ensure_compile_time_eval():
                self.cache["curv"] = tuple(
                    np.asarray(c, dtype=np.float64) / float(e)
                    if e is not None
                    else np.asarray(c, dtype=np.float64)
                    for c in velocity_misfit_curvature(
                        cast("Any", [(None, None, self.err_u), (None, None, self.err_v)]),
                        cell_area=self.cell_area,
                        observed=self.observed,
                    )
                )
        return self.cache["curv"]

    def curvature_on(self, domain: "np.ndarray | jax.Array") -> "tuple | dict":
        """The tabulated ``D`` on a domain.

        The tabulated ``D`` on a domain (clause 4): zero off it, the tabulated value on it —
        selected, never multiplied, so the domain's cells carry `curvature` bitwise.

        Args:
            domain: The domain per cell.

        Returns:
            ``D`` per component, zero off the domain.
        """
        return tuple(jnp.where(domain, c, 0.0) for c in self.curvature)

    def curvature_at(self, uv: "jax.Array | dict[Any, Any]") -> "tuple | dict":
        """``D`` at the point ``uv``: the tabulated diagonal on `domain` ``(uv)`` (clause 4).

        Args:
            uv: The model's surface velocity per cell, ``(..., n_cells, 2)``, with or without its
                support.

        Returns:
            ``D`` per component on ``domain(uv)``.
        """
        return self.curvature_on(cast("np.ndarray | jax.Array", self.domain(uv)))

    def misfit_curvature_form(self, uv: "jax.Array | dict") -> "jax.Array | int":
        """Eq. 6 with its curvature ``D`` concrete, for the Newton product.

        Eq. 6 as ``½ Σ D (u − u_obs)²``: the SAME function as `misfit` (eq. 6 is a sum of squares in
        the model field, so its curvature `curvature` is exactly ``D`` and it is zero off the
        observed set), spelled with ``D`` concrete so the Newton product's cotangent tangent is
        ``u̇ · D`` and no program boundary can refold it (``NEWTON_MISFIT_FORMS``). Used by the
        Newton product only: the gradient and every logged value are `misfit`'s, unchanged. ``D`` is
        the point's (clause 4).

        Args:
            uv: The model's surface velocity per cell, ``(..., n_cells, 2)``, with or without its
                support.

        Returns:
            The misfit's curvature form.
        """
        c = self.curvature_at(uv)
        r0 = jnp.asarray(uv[..., 0]) - jnp.asarray(self.u_obs)
        r1 = jnp.asarray(uv[..., 1]) - jnp.asarray(self.v_obs)
        return 0.5 * (jnp.sum(c[0] * r0 * r0) + jnp.sum(c[1] * r1 * r1))

    def _newton_misfit(self, misfit_form: str) -> Callable:
        if misfit_form not in NEWTON_MISFIT_FORMS:
            raise ValueError(
                f"misfit_form must be one of {NEWTON_MISFIT_FORMS}, got {misfit_form!r}"
            )
        return self.misfit_curvature_form if misfit_form == "curvature" else self.misfit

    def d_misfit_du(self, uv: "jax.Array | dict") -> "tuple | dict":
        """``dI/du`` on the observation channel, per component — zero off `domain` (clause 4).

        Args:
            uv: The model's surface velocity per cell, ``(..., n_cells, 2)``, with or without its
                support.

        Returns:
            ``dI/du`` per component.
        """
        c = self.curvature_at(uv)
        return (
            c[0] * (jnp.asarray(uv[..., 0]) - jnp.asarray(self.u_obs)),
            c[1] * (jnp.asarray(uv[..., 1]) - jnp.asarray(self.v_obs)),
        )

    @property
    def regularization_operator(self) -> "sp.csc_matrix":
        """Eq. 7's Hessian as a sparse SPD matrix, built once (it is constant in the control)."""
        if "T" not in self.cache:
            self.cache["T"] = tikhonov_operator(
                cells_on_edge=self.cells_on_edge,
                dc_edge=self.dc_edge,
                dv_edge=self.dv_edge,
                cell_area=self.cell_area,
                gamma_s=self.gamma_s,
                gamma_a=self.gamma_a,
            )
        return self.cache["T"]

    def preconditioner(
        self, n_fields: int = 2, *, balanced: bool = False
    ) -> "Callable[[ArrayLike], jax.Array]":
        """``T^-1`` as the callable an optimizer takes its metric from.

        One factorization for a whole run.

        ``balanced=True`` returns the area-balanced metric instead, ``M = D^(1/2) T^-1 D^(1/2)``
        with ``D = diag(area / mean area)``: the prior metric's conditioning without its cell-size
        redistribution (`regularization.area_balanced_preconditioner`). Both are the prior's, which
        is why they live here and not in `optimize.py`: a metric built from the prior's own operator
        is part of the prior.

        Args:
            n_fields: The number of control fields.
            balanced: Whether the area-balanced metric is returned.

        Returns:
            The metric's apply.
        """
        key = f"{'B' if balanced else 'M'}{n_fields}"
        if key not in self.cache:
            self.cache[key] = (
                area_balanced_preconditioner(
                    self.regularization_operator, cell_area=self.cell_area, n_fields=n_fields
                )
                if balanced
                else prior_preconditioner(self.regularization_operator, n_fields=n_fields)
            )
        return self.cache[key]

    # ---- the reduced Hessian: the composed operator -----------------------------------
    def hessian_operator(
        self, observation_of: Callable, *, newton: bool, misfit_form: str = "curvature"
    ) -> Callable:
        """The Hessian-vector product of the cost through the caller's forward.

        ``(z, v) -> H v``: JAX's derivatives of the caller's forward, and nobody's hand-written
        chain rule.

        ``observation_of(z) -> uv`` is the caller's forward through the velocity node: the same
        traced function its gradient is `jax.grad` of. The Gauss–Newton product is
        ``vjp(observation_of)(D · jvp(observation_of)(v)) + T v`` with ``D`` eq. 6's diagonal
        curvature in observation space; the Newton product is ``jvp(grad(J))(v)`` with
        ``J = I(observation_of(z)) + R(z)``; ``T v`` is ``jvp(grad(R))``, exact and traced. Through
        the primitive node these bind the backend's tangent, adjoint and fused adjoint-jvp: the
        composition `tests/petsc/test_fo_forward_mode.py` certifies (the composed tangent and hvp
        are the backend's operators and cost no extra forward; jvp and jvp-of-grad through the
        composed transient against central FD; every HVP spelling agrees), `test_fo_adjoint.py`'s
        HVP-vs-FD-of-the-gradient row gates, and `test_fo_perf_ratchet.py`'s t/h ratchet prices. The
        log10 control's chain, including its own curvature ``ln10 · g_z · v`` under ``newton``, is
        JAX's from ``theta = 10**z`` inside the caller's forward. It needs the primitive node: the
        default node's `custom_vjp` has no JVP rule, and the caller refuses a Hessian method without
        it rather than producing a plausible number by another route.

        No linearization point is held here: the forward inside a product is a store hit or a
        0-Newton solve at the root the caller's gradient established (the u* store), and the
        caller's Hv heartbeat prints the Newton count as the instrument.

        ``newton`` HAS NO DEFAULT, here or in `hessian_linearize` / `hessian_product`: with
        ``False`` as a default, a call site that forwarded a linearization without the flag would
        run Gauss–Newton curvature under a Newton-CG label, and nothing in a descent need tell the
        two apart (a long Newton-CG run can meet no negative curvature at all). The driver proves
        the operator at its first product.

        ``misfit_form`` (``NEWTON_MISFIT_FORMS``) picks how the Newton product spells eq. 6:
        ``curvature`` (the default) differentiates `misfit_curvature_form`, the same function with
        its concrete curvature, so this per-product spelling and the held one (`hessian_linearize` /
        `hessian_product`) are bitwise; ``composed`` is the replaced spelling. The Gauss–Newton
        branch never reads it.

        Args:
            observation_of: The caller's forward, from the control to the observable.
            newton: Whether the product is Newton's (else Gauss-Newton's).
            misfit_form: The misfit's form the product reads: ``'curvature'`` or the exact misfit.

        Returns:
            The Hessian-vector product, ``v -> H v``.
        """
        misfit = self._newton_misfit(misfit_form)

        def _cost(z: "jax.Array") -> "jax.Array":
            return misfit(observation_of(z)) + self.regularization(z)

        def apply(z: "jax.Array", v: "ArrayLike") -> "jax.Array":
            z = jnp.asarray(z)
            v = jnp.asarray(v)
            if newton:
                return jax.jvp(jax.grad(_cost), (z,), (v,))[1]
            uv, du = jax.jvp(observation_of, (z,), (v,))
            d = self.curvature_at(uv)  # clause 4: D on the point's domain
            w = self.weighted(d, du)
            _, pull = jax.vjp(observation_of, z)
            reg = jax.jvp(jax.grad(self.regularization), (z,), (v,))[1]
            return pull(w)[0] + reg

        return apply

    # ---- the same operator with its linearization held ---------------------------------
    def hessian_linearize(
        self,
        observation_of: Callable,
        z: "jax.Array",
        *,
        newton: bool,
        misfit_form: str = "curvature",
    ) -> "Callable | HeldPush":
        """The forward, once per ``z``.

        `jax.linearize` of the caller's forward (of the cost's gradient under ``newton``) through
        the velocity node, returned as the linear push-forward `hessian_product` applies. It is a
        pytree of residuals (`jax.tree_util.Partial`), so it crosses a `jax.jit` boundary: the
        caller jits this once and `hessian_product` once, and the second executable serves every
        ``z`` (on a dense IFT fixture: cache size 1 across three controls).

        **Why.** `hessian_operator` re-traces the forward inside every product, and through the
        primitive node that binds the SOLVE primitive per product: a store hit or a 0-Newton walk,
        never a Newton step, which is why its cost hides: ``(0 newton)`` on every heartbeat, and a
        large share of each product's wall in no tangent or adjoint row. A trust-region step applies
        the operator many times at one ``z``; the forward belongs to the ``z``, not to the product.
        Nothing here is a new derivative: `jax.linearize` stages the node's own tangent primitive
        with the converged seed as its residual, and `jax.linear_transpose` of it binds the adjoint
        primitive: the node's own transpose rule, the pair `jax.vjp` uses per product.

        Args:
            observation_of: The caller's forward, from the control to the observable.
            z: The control, ``(n_fields, n_cells)``.
            newton: Whether the product is Newton's (else Gauss-Newton's).
            misfit_form: The misfit's form the product reads: ``'curvature'`` or the exact misfit.

        Returns:
            The linear push-forward ``hessian_product`` applies.
        """
        z = jnp.asarray(z)
        if newton:
            misfit = self._newton_misfit(misfit_form)
            return jax.linearize(
                jax.grad(lambda zz: misfit(observation_of(zz)) + self.regularization(zz)), z
            )[1]
        uv, push = jax.linearize(observation_of, z)
        # clause 4: the held push carries its point's domain, which `misfit_hessian_product`'s D
        return HeldPush(push, self.domain(uv))

    def hessian_product(
        self, push: Callable, z: "jax.Array", v: "jax.Array", *, newton: bool
    ) -> "jax.Array":
        """``H v`` from a held linearization.

        ``H v`` from a HELD linearization (`hessian_linearize`'s ``push`` at this ``z``):
        Gauss–Newton ``pushᵀ(D · push(v)) + T v``, or ``push(v)`` under ``newton`` (the push-forward
        is the Hessian of the cost there). The product makes no forward: one tangent and one adjoint
        solve on the retained (J, PC).

        Args:
            push: The held linearization's push-forward (``hessian_linearize``).
            z: The control, ``(n_fields, n_cells)``.
            v: A control direction.
            newton: Whether the product is Newton's (else Gauss-Newton's).

        Returns:
            ``H v``.
        """
        z = jnp.asarray(z)
        v = jnp.asarray(v)
        if newton:
            return push(v)
        return (
            self.misfit_hessian_product(push, z, v)
            + jax.jvp(jax.grad(self.regularization), (z,), (v,))[1]
        )

    def misfit_hessian_product(self, push: Callable, z: "jax.Array", v: "jax.Array") -> "jax.Array":
        """The misfit's half of the Gauss–Newton product from a held linearization.

        ``pushᵀ(D · push(v))``, no ``T v``. It is the ``hvp`` the low-rank factorisation
        (`low_rank_preconditioner`) needs: the generalized problem is ``H_mis v = λ T v`` and a
        sketch of ``H_mis + T`` would return ``λ + 1``. `hessian_product` is THIS plus ``T v``, so
        the two cannot drift.

        Args:
            push: The held linearization's push-forward (``hessian_linearize``).
            z: The control, ``(n_fields, n_cells)``.
            v: A control direction.

        Returns:
            The misfit's Gauss-Newton product ``J^T D J v``.
        """
        z = jnp.asarray(z)
        v = jnp.asarray(v)
        # clause 4: D on the linearization point's domain when the push carries it
        d = self.curvature_on(push.domain) if isinstance(push, HeldPush) else self.curvature
        du = push(v)
        w = self.weighted(cast("tuple[Any, ...]", d), du)
        (pulled,) = jax.linear_transpose(push, z)(w)
        return pulled

    # ---- The low-rank misfit Hessian as a preconditioner ------------------------------
    def low_rank_preconditioner(
        self,
        misfit_hvp: Callable,
        *,
        rank: int,
        oversample: int = 10,
        seed: int = 0,
        n_fields: int = 2,
    ) -> "LowRankHessian":
        """The low-rank preconditioner of the regularized Hessian.

        ``(T + H_mis)^-1 ≈ T^-1 − V D Vᵀ``: the low-rank preconditioner for
        `optimize.fit_newton_cg(precondition=…)`, built here because it is the objective's
        construction: eq. 7's operator ``T`` and its factorisation are this problem's, and
        ``misfit_hvp(v)`` is the caller's composed misfit product in the control's own space
        (`misfit_hessian_product` at a held linearization). Costs ``2 (rank + oversample)`` products
        once; the returned `LowRankHessian` is the callable, and carries its eigenvalues (whether
        they straddle 1 is the reading) and its ``n_products``. ``rank = 0`` with ``oversample = 0``
        is exactly ``T^-1``, the prior preconditioner.

        Args:
            misfit_hvp: The misfit Hessian's product in the control space.
            rank: The number of eigenpairs.
            oversample: The sketch's extra columns.
            seed: The random sketch's seed.
            n_fields: The number of control fields.

        Returns:
            The low-rank preconditioner.
        """
        from jaxmali.inversion.hessian import low_rank_misfit_hessian

        t_op = self.regularization_operator
        n = t_op.shape[0]
        t_inv = self.preconditioner(n_fields=n_fields)
        _t, _t_inv = self._metric_pair(n_fields, t_op, t_inv)

        return low_rank_misfit_hessian(
            misfit_hvp,
            t_apply=_t,
            t_inv_apply=_t_inv,
            shape=(n_fields, n),
            rank=int(rank),
            oversample=int(oversample),
            seed=int(seed),
        )

    def low_rank_from_bank(
        self, eigenvalues: "np.ndarray", vectors: "np.ndarray", *, n_fields: int = 2
    ) -> "LowRankHessian":
        """The `LowRankHessian` another run banked.

        The `LowRankHessian` another run banked (its `lowrank_eigenvalues` / `lowrank_vectors`),
        re-armed with this problem's ``T``: how a factorisation built at one control is read at
        another, the question of its staleness. Costs no products; `n_products` reads 0.

        Args:
            eigenvalues: The banked eigenvalues.
            vectors: The banked eigenvectors, one per column.
            n_fields: The number of control fields.

        Returns:
            The low-rank preconditioner.

        Raises:
            ValueError: If the vectors' length is not the control's.
        """
        from jaxmali.inversion.hessian import LowRankHessian

        t_op = self.regularization_operator
        n = t_op.shape[0]
        t_inv = self.preconditioner(n_fields=n_fields)
        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.shape[0] != n_fields * n:
            raise ValueError(
                f"the banked vectors are {vectors.shape[0]} long; this problem's control is "
                f"{n_fields} x {n} = {n_fields * n}"
            )
        _t, _t_inv = self._metric_pair(n_fields, t_op, t_inv)
        return LowRankHessian(
            np.asarray(eigenvalues, dtype=np.float64),
            vectors,
            (n_fields, n),
            t_apply=_t,
            t_inv_apply=_t_inv,
            n_products=0,
        )

    @staticmethod
    def _metric_pair(n_fields: int, t_op: "sp.csc_matrix", t_inv: Callable) -> tuple:
        """``(T v, T⁻¹ v)`` per control field.

        The metric the low-rank factorisation is built in, eq. 7's.

        Args:
            n_fields: The number of control fields.
            t_op: Eq. 7's operator ``T``.
            t_inv: ``T``'s inverse apply.

        Returns:
            The applies of ``T`` and of ``T^-1`` per control field.
        """
        n = t_op.shape[0]

        def _t(v: np.ndarray) -> np.ndarray:
            a = np.asarray(v, dtype=np.float64).reshape(n_fields, n)
            return np.stack([t_op @ row for row in a])

        def _t_inv(v: np.ndarray) -> np.ndarray:
            return np.asarray(t_inv(np.asarray(v, dtype=np.float64).reshape(n_fields, n)))

        return _t, _t_inv


#: Which observation terms an objective carries: ``velocity`` builds `SurfaceVelocityProblem`; the
#: other two build `SurfaceVelocityElevationProblem`
OBJECTIVE_TERMS: tuple[str, ...] = ("velocity", "velocity+surface", "surface")


@dataclass(frozen=True)
class SurfaceVelocityElevationProblem(SurfaceVelocityProblem):
    """Eq. 6 on the surface velocity and the surface-elevation change.

    A surface-elevation constraint in our misfit's form, beside or instead of the velocity. Eq. 7,
    the prior, the optimizer and the step rule are the parent's, untouched; the parent's own program
    is untouched too (`SurfaceVelocityProblem` is what every velocity-only run builds, so its path
    cannot move with this class).

    **The observable** is ``{"uv": (n_e, n_cells, 2), "ds": (n_s, n_cells)}``: the velocity at the
    velocity epochs, and ``s(t) − s(t₀)`` at the surface epochs
    (`observations.surface_elevation_change`, MALI's upper surface). The surface term is eq. 6 with
    one component, ``(1/2A) ∫ ((Δs − Δs_obs)/σ_s)² dA`` over ``s_observed``
    (`objective.velocity_misfit`, the function the velocity term is, so area normalisation, the
    total-area divisor and the double-`where` are the same code); its curvature is the same
    diagonal, ``area / (A σ_s²)``, so the objective contract (clauses 1-4) holds channel by channel.
    The surface term's domain is ``s_observed``, static: the model has a surface at every cell
    (clause 4's velocity rule has no analogue), so no cell enters or leaves the sum with the
    control.

    **Clause 5: the normalisation, each data set's own time mean.** Clause 3's time mean treats a
    data set's epochs as one observation repeated (the annual mosaics of one glacier, whose shared
    processing and dominant model error make them so), which is why it divides by the epoch count
    instead of summing N independent likelihoods. A surface-elevation product is a separate
    observation from a velocity product (another instrument, another processing), so it is not a
    repeat of them: each data set enters as its own time mean and the two add,
    ``I_v / n_v + I_s / n_s``, ``n`` each set's own epoch count. It is clause 3 exactly when only
    velocity is observed, it adds no weight (each observation enters through its error alone), and
    with no surface data the problem is the velocity problem bitwise. ``velocity=False`` drops the
    velocity term (the surface-only ablation): its curvature and domain are zero, the observable
    still carries ``uv`` (the forward computes it anyway).
    """

    ds_obs: Any = None  # (n_s, n_cells) the observed surface-elevation change
    err_s: Any = None  # (n_s, n_cells) its error
    s_observed: Any = None  # (n_s, n_cells) bool
    velocity: bool = True

    def __post_init__(self) -> None:
        """Check the surface term's fields and tabulate its curvature.

        Raises:
            ValueError: If a surface field is missing, or ``ds_obs`` is not (epochs, cells).
        """
        if self.ds_obs is None or self.err_s is None or self.s_observed is None:
            raise ValueError("the surface term needs ds_obs, err_s and s_observed")
        if np.ndim(self.ds_obs) != 2:
            raise ValueError("ds_obs is (n_surface_epochs, n_cells): clause 5 reads its epoch axis")

    @property
    def n_velocity_epochs(self) -> int:
        """Clause 5's ``n_v`` — the velocity data set's epoch count (1 for a snapshot's)."""
        return self.n_epochs or 1

    @property
    def n_surface_epochs(self) -> int:
        """Clause 5's ``n_s`` — the surface data set's epoch count."""
        return int(np.shape(self.ds_obs)[0])

    # ---- the objective ---------------------------------------------------
    def domain(self, obs: "dict | jax.Array") -> dict:
        """Per channel (clause 4 on the velocity; the surface's is ``s_observed``, static).

        Args:
            obs: The model's observable: each channel by name.

        Returns:
            The point's domain, per channel.
        """
        uv = obs["uv"]
        dom_uv = (
            SurfaceVelocityProblem.domain(self, uv)
            if self.velocity
            else jnp.zeros(jnp.shape(uv)[:-1], dtype=bool)
        )
        return {"uv": dom_uv, "ds": jnp.asarray(self.s_observed)}

    def surface_misfit(self, ds: "jax.Array") -> "jnp.ndarray":
        """The surface term's eq. 6 summed over its epochs, before clause 5's division.

        Args:
            ds: The model's surface change per epoch and cell [m].

        Returns:
            The surface term's misfit summed over its epochs.
        """
        return velocity_misfit(
            [(ds, self.ds_obs, self.err_s)],
            cell_area=self.cell_area,
            observed=self.s_observed,
        )

    def _velocity_term(self, uv: "jax.Array") -> "jnp.ndarray":
        """The velocity term's eq. 6 summed over its epochs, before clause 5's division.

        Args:
            uv: The model's surface velocity per cell, ``(..., n_cells, 2)``, with or without its
                support.

        Returns:
            The velocity term's misfit summed over its epochs.
        """
        return velocity_misfit(
            [(uv[..., 0], self.u_obs, self.err_u), (uv[..., 1], self.v_obs, self.err_v)],
            cell_area=self.cell_area,
            observed=self.observed,
            domain=cast("jax.Array", SurfaceVelocityProblem.domain(self, uv)),
        )

    def misfit(self, obs: "dict | jax.Array") -> "jax.Array":
        """Clause 5: each data set's own time mean, the two added.

        Args:
            obs: The model's observable: each channel by name.

        Returns:
            The two terms' time means, added.
        """
        i = self.surface_misfit(obs["ds"]) / float(self.n_surface_epochs)
        if self.velocity:
            i = self._velocity_term(obs["uv"]) / float(self.n_velocity_epochs) + i
        return i

    # ---- the curvature -----------------------------------------------------
    @property
    def curvature(self) -> dict:
        """The eq.-6 diagonal curvature of each data set.

        ``{"uv": (D_u, D_v), "ds": D_s}``, each the eq.-6 diagonal over its own data set's
        epoch count (clause 5), the velocity's zero under ``velocity=False``; concrete, as the
        parent's.
        """
        if "curv" not in self.cache:
            n = float(self.n_velocity_epochs)
            ns = float(self.n_surface_epochs)
            with jax.ensure_compile_time_eval():
                cv = velocity_misfit_curvature(
                    cast("Any", [(None, None, self.err_u), (None, None, self.err_v)]),
                    cell_area=self.cell_area,
                    observed=self.observed,
                )
                (cs,) = velocity_misfit_curvature(
                    cast("Any", [(None, None, self.err_s)]),
                    cell_area=self.cell_area,
                    observed=self.s_observed,
                )
                uv = tuple(
                    np.asarray(c, dtype=np.float64) / n
                    if self.velocity
                    else np.zeros(np.shape(c), dtype=np.float64)
                    for c in cv
                )
                self.cache["curv"] = {"uv": uv, "ds": np.asarray(cs, dtype=np.float64) / ns}
        return self.cache["curv"]

    def curvature_on(self, domain: "np.ndarray | jax.Array | dict") -> dict:
        """``D`` per channel, zero off the domain.

        Args:
            domain: The point's domain, per channel.

        Returns:
            ``D`` per channel.
        """
        c = self.curvature
        return {
            "uv": tuple(jnp.where(cast("dict", domain)["uv"], ci, 0.0) for ci in c["uv"]),
            "ds": jnp.where(cast("dict", domain)["ds"], c["ds"], 0.0),
        }

    def misfit_curvature_form(self, obs: "dict | jax.Array") -> "jax.Array":
        """The misfit's curvature form over both channels.

        Args:
            obs: The model's observable: each channel by name.

        Returns:
            The misfit's curvature form.
        """
        c = cast("dict", self.curvature_at(obs))
        uv, ds = obs["uv"], obs["ds"]
        r0 = jnp.asarray(uv[..., 0]) - jnp.asarray(self.u_obs)
        r1 = jnp.asarray(uv[..., 1]) - jnp.asarray(self.v_obs)
        rs = jnp.asarray(ds) - jnp.asarray(self.ds_obs)
        return 0.5 * (
            jnp.sum(c["uv"][0] * r0 * r0)
            + jnp.sum(c["uv"][1] * r1 * r1)
            + jnp.sum(c["ds"] * rs * rs)
        )

    def d_misfit_du(self, obs: "dict | jax.Array") -> dict:
        """``dI/du`` per channel, zero off the domain.

        Args:
            obs: The model's observable: each channel by name.

        Returns:
            ``dI/du`` per channel.
        """
        c = cast("dict", self.curvature_at(obs))
        uv, ds = obs["uv"], obs["ds"]
        return {
            "uv": (
                c["uv"][0] * (jnp.asarray(uv[..., 0]) - jnp.asarray(self.u_obs)),
                c["uv"][1] * (jnp.asarray(uv[..., 1]) - jnp.asarray(self.v_obs)),
            ),
            "ds": c["ds"] * (jnp.asarray(ds) - jnp.asarray(self.ds_obs)),
        }

    @staticmethod
    def weighted(d: "dict | tuple", du: "dict | jax.Array") -> dict:
        """``D du`` per channel.

        Args:
            d: ``D`` per channel.
            du: The observable's tangent, per channel.

        Returns:
            ``D du`` per channel.
        """
        w_uv = jnp.stack(
            [
                cast("dict", d)["uv"][0] * du["uv"][..., 0],
                cast("dict", d)["uv"][1] * du["uv"][..., 1],
            ],
            -1,
        )
        return {"uv": _support_cotangent(w_uv, du["uv"]), "ds": cast("dict", d)["ds"] * du["ds"]}


#: the control fields a cell cost regularizes, in the order of the control vector's rows: the basal
#: friction coefficient and the stiffness factor (`core.controls.Controls`)
CONTROL_FIELDS: tuple[str, ...] = ("friction", "stiffness")


@dataclass(frozen=True)
class CellSetProblem(SurfaceVelocityProblem):
    """The 4D-Var cost on the case's cells.

    The observation sets through their footprints, a Tikhonov term on each control field and a
    background term, every number a declared value of the case's cost configuration
    (`inversion.cost`):

        J(z) = Σ_k (H_k(x(z)) − y_k)ᵀ W_k (H_k(x(z)) − y_k)
               + Σ_f α_f ∫ |∇q_f|² dA  +  α_b Σ_{i∈S} w_i (q_b,i − q⁰_b,i)²

    **The misfit.** Each set ``k`` is an `observations.CellSetTerm`: its values ``y`` at its epochs,
    its precision ``W`` (per entry ``1 / (s² (floor + σ²))`` at the set's own errors and scale
    ``s``, times its epoch weight, or a dense precision), and its footprint, the cells each value is
    the model's area-weighted mean over. The model's equivalents ``H_k(x)`` arrive in the
    observable, ``obs["sets"][name]``: the values with a last row that says which entries the
    walk's ice supports (`observations._set_term_observable`). An entry is read where it is kept and
    supported.

    **The regularization.** The regularized variables are ``q_f = √(c_f · 10^{z_f})``: ``z_f`` the
    control row (log10 of the model's field over its scale) and ``c_f`` the per-cell factor
    (``control_scale``) that takes ``10^{z_f}`` to the physical field in the units the coefficients
    are stated in. The Tikhonov integral ``∫ |∇q|² dA`` is the Voronoi identity over the interior
    edges (`regularization.voronoi_slope_energy`), with coefficient ``α_f`` (``tikhonov``, one per
    field). The background term (``background``) reads one field on its support ``S``: each cell
    ``i`` with weight ``w_i`` (its area times its support weight) against ``q⁰`` (the field's
    value at ``z = 0``), coefficient ``α_b``.

    **The trust-region metric** is the base's eq. 7 operator (`preconditioner`); the Gauss–Newton
    product weights each set's tangent by its quadratic's own curvature (`weighted`). The
    observable may carry a velocity channel ``obs["uv"]`` beside the sets; no term reads it, and its
    Gauss–Newton weighting is zero.
    """

    sets: tuple = ()
    #: ``(n_fields, n_cells)``: ``q_f² = control_scale[f] · 10^{z_f}``
    control_scale: Any = None
    #: ``α_f`` per field, the coefficient of ``∫ |∇q_f|² dA``
    tikhonov: tuple = (0.0, 0.0)
    #: ``{"field", "cells", "weight", "value", "coefficient"}``: the background term on ``field``
    #: (an index of `CONTROL_FIELDS`) at ``cells``, ``weight`` = area × support weight there,
    #: ``value`` = ``q⁰`` there, ``coefficient`` = ``α_b``; None: no background term
    background: Any = None

    def __post_init__(self) -> None:
        """Tabulate each set's curvature.

        Raises:
            ValueError: If there is no observation set, or the control scale, the Tikhonov
                coefficients or a background is malformed.
        """
        n = int(np.asarray(self.cell_area).size)
        if not self.sets:
            raise ValueError("a cell cost needs at least one observation set")
        cs = np.asarray(self.control_scale, float)
        if cs.shape != (len(CONTROL_FIELDS), n) or not np.all(np.isfinite(cs) & (cs > 0.0)):
            raise ValueError(
                f"control_scale is one positive factor per field and cell, "
                f"{(len(CONTROL_FIELDS), n)}"
            )
        if len(self.tikhonov) != len(CONTROL_FIELDS) or min(self.tikhonov) < 0.0:
            raise ValueError(f"tikhonov is one coefficient ≥ 0 per field, {CONTROL_FIELDS}")
        if self.background is not None:
            b = self.background
            if set(b) != {"field", "cells", "weight", "value", "coefficient"}:
                raise ValueError(
                    f"background: field, cells, weight, value and coefficient, got {sorted(b)}"
                )
            cells = np.asarray(b["cells"])
            if not (
                0 <= int(b["field"]) < len(CONTROL_FIELDS)
                and np.shape(b["weight"]) == cells.shape == np.shape(b["value"])
                and float(b["coefficient"]) >= 0.0
            ):
                raise ValueError("background: one weight and one value per cell, a coefficient ≥ 0")

    def _control_variable(self, z: "jax.Array", f: int) -> "jax.Array":
        """``q_f = √(c_f · 10^{z_f})``, the field the regularization reads.

        Args:
            z: The control, ``(n_fields, n_cells)``.
            f: The control field's index.

        Returns:
            The field the regularization reads.
        """
        return jnp.sqrt(jnp.asarray(self.control_scale[f]) * 10.0 ** jnp.asarray(z)[f])

    def _slope_energy(self, q: "jax.Array") -> "jax.Array":
        """``∫ |∇q|² dA`` over the interior edges (`regularization.voronoi_slope_energy`).

        Args:
            q: A cell field.

        Returns:
            Its squared gradient's integral.
        """
        return voronoi_slope_energy(
            q, cells_on_edge=self.cells_on_edge, dc_edge=self.dc_edge, dv_edge=self.dv_edge
        )

    def regularization_terms(self, z: "jax.Array") -> dict:
        """``tikhonov:<field>`` per field and ``background:<field>`` (traced).

        Args:
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            Each regularization term, by name.
        """
        q = [self._control_variable(z, f) for f in range(len(CONTROL_FIELDS))]
        out = {
            f"tikhonov:{name}": self.tikhonov[f] * self._slope_energy(q[f])
            for f, name in enumerate(CONTROL_FIELDS)
        }
        b = self.background
        if b is not None:
            qb = q[int(b["field"])]
            out[f"background:{CONTROL_FIELDS[int(b['field'])]}"] = float(
                b["coefficient"]
            ) * jnp.sum(
                jnp.asarray(b["weight"])
                * (qb[jnp.asarray(b["cells"])] - jnp.asarray(b["value"])) ** 2
            )
        return out

    def regularization(self, z: "jax.Array") -> "jax.Array":
        """The regularization: its terms summed.

        Args:
            z: The control, ``(n_fields, n_cells)``.

        Returns:
            The regularization.
        """
        t = self.regularization_terms(z)
        r = t["tikhonov:friction"] + t["tikhonov:stiffness"]
        if self.background is not None:
            r = r + t[f"background:{CONTROL_FIELDS[int(self.background['field'])]}"]
        return r

    # ---- the observation sets ---------------------------------------------------------------
    def _sets_domain(self, sets: dict) -> dict:
        """Per set, the entries its term reads at the walk scored.

        Kept, and supported by the walk's ice (the observable's last row).

        Args:
            sets: Each set's observable, by name.

        Returns:
            Each set's entries, by name.
        """
        return {
            t.name: jnp.asarray(t.keep) & (jnp.asarray(sets[t.name])[-1] > 0.5) for t in self.sets
        }

    def _sets_terms(self, sets: dict, d: dict) -> dict:
        """Each set's misfit at the observable under the weights ``d``.

        Each set's misfit at the observable under the weights ``d`` (its domain's), by part
        (`observations.set_term_parts`).

        Args:
            sets: Each set's observable, by name.
            d: The misfit's weights ``D`` on the point's domain.

        Returns:
            Each set's misfit, by name.
        """
        from jaxmali.inversion.observations import set_term_parts

        out = {}
        for t in self.sets:
            out.update(set_term_parts(t, jnp.asarray(sets[t.name])[:-1] - t.y, d[t.name]))
        return out

    def _sets_slopes(self, sets: dict, d: dict, *, residual: bool) -> dict:
        """Each set's quadratic's gradient, at its residual.

        Each set's quadratic's gradient, at its residual (``residual``) or at ``sets`` itself (a
        Gauss–Newton tangent), with a zero row for the support, which carries no derivative.

        Args:
            sets: Each set's observable, by name.
            d: The misfit's weights ``D`` on the point's domain.
            residual: Whether the gradient is at the residual or at ``sets`` itself.

        Returns:
            Each set's gradient, by name.
        """
        from jaxmali.inversion.observations import set_term_quadratic

        out = {}
        for t in self.sets:
            x = jnp.asarray(sets[t.name])
            v = x[:-1] - t.y if residual else x[:-1]
            g = jax.grad(lambda q, t=t: set_term_quadratic(t, q, d[t.name]))(v)
            out[t.name] = jnp.concatenate([g, jnp.zeros_like(x[-1:])], axis=0)
        return out

    # ---- the objective ----------------------------------------------------------------------
    def terms(self, obs: dict, z: "jax.Array | None" = None) -> dict:
        """The cost's terms by name at a control.

        ``set:<name>`` per set and their sum ``sets``, and at ``z`` the regularization's
        terms.

        Args:
            obs: The model's observable: each channel by name.
            z: The control, for the regularization's terms, or None.

        Returns:
            Each set's misfit, their sum and the regularization's terms, by name.
        """
        each = self._sets_terms(obs["sets"], self.curvature_on(self.domain(obs))["sets"])
        out = {f"set:{k}": v for k, v in each.items()}
        out["sets"] = sum(each.values())
        if z is not None:
            out.update(self.regularization_terms(z))
        return out

    def misfit(self, obs: "dict | jax.Array") -> "jax.Array":
        """The sets' misfit summed.

        Args:
            obs: The model's observable: each channel by name.

        Returns:
            The misfit.
        """
        return self.terms(cast("dict[Any, Any]", obs))["sets"]

    def _record_terms(self, obs: "object", z: "jax.Array") -> dict:
        return self.terms(cast("dict[Any, Any]", obs), z)

    @property
    def curvature(self) -> dict:
        """Each set's per-entry weights (its quadratic's diagonal), static."""
        if "curv" not in self.cache:
            with jax.ensure_compile_time_eval():
                self.cache["curv"] = {"sets": {t.name: jnp.asarray(t.w) for t in self.sets}}
        return self.cache["curv"]

    def domain(self, obs: "dict | jax.Array") -> dict:
        """Each set's entries at the observable.

        Args:
            obs: The model's observable: each channel by name.

        Returns:
            The point's domain, per channel.
        """
        return {"sets": self._sets_domain(cast("dict[Any, Any]", obs["sets"]))}

    def curvature_on(self, domain: "np.ndarray | jax.Array | dict") -> dict:
        """Each set's weights, zero off the domain.

        Args:
            domain: The point's domain, per channel.

        Returns:
            Each set's weights.
        """
        return {
            "sets": {
                k: jnp.where(cast("dict", domain)["sets"][k][None], w, 0.0)
                for k, w in self.curvature["sets"].items()
            }
        }

    def misfit_curvature_form(self, obs: "dict | jax.Array") -> "jax.Array | int":
        """The sets' misfit under their weights on the domain.

        Args:
            obs: The model's observable: each channel by name.

        Returns:
            The misfit's curvature form.
        """
        c = cast("dict", self.curvature_at(obs))
        return sum(self._sets_terms(cast("dict[Any, Any]", obs["sets"]), c["sets"]).values())

    def d_misfit_du(self, obs: "dict | jax.Array") -> dict:
        """Each set's quadratic's gradient at its residual.

        Args:
            obs: The model's observable: each channel by name.

        Returns:
            ``dI/du`` per set.
        """
        c = cast("dict", self.curvature_at(obs))
        out: dict[str, Any] = {
            "sets": self._sets_slopes(cast("dict[Any, Any]", obs["sets"]), c["sets"], residual=True)
        }
        if "uv" in obs:
            out["uv"] = jnp.zeros_like(jnp.asarray(obs["uv"]))
        return out

    def weighted(self, d: "dict | tuple", du: "dict | jax.Array") -> dict:
        """Each set's ``D du``, its quadratic's gradient along ``du`` on the point's domain.

        A velocity channel's weighting is zero.

        Args:
            d: Each set's weights.
            du: The observable's tangent, per set.

        Returns:
            Each set's ``D du``.
        """
        out: dict[str, Any] = {
            "sets": self._sets_slopes(
                cast("dict[Any, Any]", du["sets"]), cast("dict", d)["sets"], residual=False
            )
        }
        if "uv" in du:
            out["uv"] = jnp.zeros_like(jnp.asarray(du["uv"]))
        return out
