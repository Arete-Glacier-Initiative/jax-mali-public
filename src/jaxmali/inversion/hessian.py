"""The low-rank misfit Hessian.

Built once and amortised across steps.

Why it lives here. `optimize.fit_newton_cg` applies the reduced misfit Hessian inside CG and
discards every product when the solve ends; the products are the expensive thing (one tangent and
one adjoint solve each) and the Hessian's data-informed part is low rank: a handful of directions
the observations constrain against a prior that regularises the rest. Factorising it is an
objective-side construction: it needs the prior's operator ``T`` (the metric the inversion layer
already owns) and the misfit's Hessian-vector product, and what it yields is the Newton step's
inverse and the Laplace-approximation posterior covariance later, so it is the application layer's,
exactly as the prior preconditioner is.

The construction: the generalized randomized eigensolver, double pass (Saibaba, Lee & Kitanidis
2016), for

    H_mis v_i = lambda_i T v_i,     V^T T V = I

Draw ``Omega`` (n x (k + p)) Gaussian, form ``Y = H_mis Omega`` (k + p products), T-orthonormalise
``T^-1 Y`` to ``Q`` (``Q^T T Q = I``, a Gram–Schmidt in the T-inner product), form the small
``Q^T H_mis Q`` (k + p products more), diagonalise it and take the leading ``k``: ``V = Q S``. Then,
by Sherman–Morrison–Woodbury on ``T + H_mis ~ T + T V Lambda V^T T``,

    (T + H_mis)^-1  ~  T^-1 - V D V^T,    D = diag(lambda_i / (1 + lambda_i))

which is the Newton step's inverse on the retained directions and the prior's elsewhere:
``2 (k + p)`` products once per linearization, reused by every CG solve (as its preconditioner) or
applied directly as the step.

The chain rule is the caller's: the products come in the caller's control space (``z = log10 theta``
for the log10 controls, with the chain on both sides), and ``T`` is eq. 7's operator in that same
space.

References:
    Saibaba, A. K., Lee, J. and Kitanidis, P. K. (2016). Randomized algorithms for generalized
        Hermitian eigenvalue problems with application to computing Karhunen-Loeve expansion.
        Numerical Linear Algebra with Applications, 23(2), 314-339.
    Tropp, J. A., Yurtsever, A., Udell, M. and Cevher, V. (2017). Fixed-rank approximation of a
        positive-semidefinite matrix from streaming data. Advances in Neural Information
        Processing Systems 30.
    Giraud, L., Langou, J. and Rozloznik, M. (2005). The loss of orthogonality in the
        Gram-Schmidt orthogonalization process. Computers and Mathematics with Applications,
        50(7), 1069-1075.
"""

import types
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

if TYPE_CHECKING:
    from jax.typing import ArrayLike


class LowRankHessian:
    """A low-rank misfit Hessian and its Woodbury inverse.

    ``H_mis ~ T V Lambda V^T T`` with ``V^T T V = I``, and the Woodbury apply of
    ``(T + H_mis)^-1``. Arrays are plain numpy in the control's own layout
    (``(n_fields, n_cells)``), flattened internally.
    """

    def __init__(
        self,
        eigenvalues: np.ndarray,
        vectors: np.ndarray,
        shape: tuple,
        *,
        t_apply: Callable[[np.ndarray], np.ndarray],
        t_inv_apply: Callable[[np.ndarray], np.ndarray],
        n_products: int,
    ) -> None:
        """Hold the eigenpairs and the metric's two applies.

        Args:
            eigenvalues: The generalized eigenvalues ``Lambda``.
            vectors: The eigenvectors ``V``, one per column, ``T``-orthonormal.
            shape: The control's shape, ``(n_fields, n_cells)``.
            t_apply: Eq. 7's operator ``T`` applied to a control.
            t_inv_apply: ``T``'s inverse applied to a control.
            n_products: The Hessian products the eigensolve took.
        """
        self.eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
        self.vectors = np.asarray(vectors, dtype=np.float64)  # (n, k), T-orthonormal
        self.shape = tuple(shape)
        self.t = t_apply
        self.t_inv = t_inv_apply
        #: the Hessian-vector products the factorisation cost: the number a run that uses it reports
        #: beside its own
        self.n_products = int(n_products)

    @property
    def rank(self) -> int:
        """The number of eigenpairs held."""
        return int(self.eigenvalues.size)

    def apply_hessian(self, v: "ArrayLike") -> np.ndarray:
        """The low-rank ``H_mis v`` (the misfit part only).

        Args:
            v: A control direction.

        Returns:
            The low-rank misfit Hessian's product, in the control's layout.
        """
        vv = np.asarray(v, dtype=np.float64).reshape(-1)
        tv = self.t(vv.reshape(self.shape)).reshape(-1)
        w = self.vectors.T @ tv
        out = self.t((self.vectors @ (self.eigenvalues * w)).reshape(self.shape)).reshape(-1)
        return out.reshape(self.shape)

    def apply_inverse(self, g: "ArrayLike") -> np.ndarray:
        """Apply the low-rank inverse of the regularized Hessian.

        ``(T + H_mis)^-1 g ~ T^-1 g - V D V^T g``: the amortised Newton step's inverse, and the
        callable `optimize.fit_newton_cg(precondition=…)` takes.

        Args:
            g: A gradient.

        Returns:
            The regularized Hessian's low-rank inverse applied to ``g``.
        """
        gg = np.asarray(g, dtype=np.float64).reshape(-1)
        d = self.eigenvalues / (1.0 + self.eigenvalues)
        out = self.t_inv(gg.reshape(self.shape)).reshape(-1) - self.vectors @ (
            d * (self.vectors.T @ gg)
        )
        return out.reshape(self.shape)

    def __call__(self, g: "ArrayLike") -> np.ndarray:
        """``apply_inverse(g)``: the preconditioner's apply.

        Args:
            g: A gradient.

        Returns:
            The regularized Hessian's low-rank inverse applied to ``g``.
        """
        return self.apply_inverse(g)

    def recycled(
        self, theta: np.ndarray, u: np.ndarray, *, max_rank: int, drop: float = 1.0e-10
    ) -> "LowRankHessian":
        """The CG's own Ritz pairs, carried step to step.

        The set merged with the pairs ``(theta, u)`` of a CG that ran preconditioned by this set
        (`optimize.cg_ritz_pairs`: ``u`` orthonormal in ``M_P^-1``), in the BASE metric ``T``, with
        no Hessian product.

        For Gauss–Newton preconditioned by ``T^-1`` a Ritz pair is a generalized pair,
        ``H u ~ theta T u``: this class's own ``(1 + lambda, V)``. Under
        ``M_P = (T + H_mis)^-1 ~ T^-1 − V D Vᵀ`` the new CG's pairs satisfy
        ``H u' ~ theta' M_P^-1 u'`` instead, with ``M_P^-1 = T + T V Λ Vᵀ T`` exactly for this set
        (``V`` T-orthonormal), so the stiff directions it already deflated reappear at
        ``theta' ~ 1`` and the new ones are what it had not captured. The merge is a Rayleigh–Ritz
        on ``W = [V, U']``: ``Wᵀ H W`` from those two relations (``H V ~ T V (1 + Λ)``,
        ``H U' ~ M_P^-1 U' Θ'``, symmetrised), ``Wᵀ T W`` from ``T`` itself, the generalized problem
        solved in the span its Gram keeps above ``drop`` of its largest eigenvalue, and the
        ``max_rank`` largest values above 1 kept: T-orthonormal and SPD by construction. From the
        rank-0 set (``T^-1``) it returns the new pairs themselves, the one-step recycling. The
        carried pairs are stale by the steps since they were formed, which only a descent can price.

        Args:
            theta: The CG's Ritz values.
            u: The CG's Ritz vectors, one per column.
            max_rank: The most eigenpairs the merged set keeps.
            drop: The least eigenvalue the merged set keeps.

        Returns:
            The merged set, or this one where the CG adds no pair.
        """
        n = u.shape[0]
        if u.shape[1] == 0:
            return self

        def t_cols(x: np.ndarray) -> np.ndarray:
            if x.shape[1] == 0:
                return np.zeros((n, 0))
            return np.column_stack(
                [
                    np.asarray(self.t(x[:, i].reshape(self.shape))).reshape(-1)
                    for i in range(x.shape[1])
                ]
            )

        v, lam = self.vectors, self.eigenvalues
        tv, tu = t_cols(v), t_cols(np.asarray(u, dtype=np.float64))
        mp_inv_u = tu + tv @ (lam[:, None] * (v.T @ tu))
        w = np.hstack([v, u])
        g = w.T @ np.hstack([tv, tu])
        g = 0.5 * (g + g.T)
        a = w.T @ np.hstack([tv * (1.0 + lam)[None, :], mp_inv_u * np.asarray(theta)[None, :]])
        a = 0.5 * (a + a.T)
        b, s, th, order = _ritz_in_kept_span(a, drop, g, max_rank)
        return LowRankHessian(
            th[order] - 1.0,
            w @ (b @ s[:, order]),
            self.shape,
            t_apply=self.t,
            t_inv_apply=self.t_inv,
            n_products=0,
        )


def _ritz_in_kept_span(
    a: np.ndarray, drop: float, g: np.ndarray, max_rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """The generalized problem ``a x = theta g x``, solved in the span ``g`` keeps.

    Args:
        a: The projected Hessian, symmetric.
        drop: The least eigenvalue of ``g`` the span keeps, relative to its largest.
        g: The projected metric's Gram matrix, symmetric.
        max_rank: The most values kept.

    Returns:
        The span's ``g``-orthonormal basis, the problem's eigenvectors in it, its eigenvalues, and
        the indices of the ``max_rank`` largest of them above 1, largest first.
    """
    gv, q = np.linalg.eigh(g)
    keep = gv > drop * gv.max()
    b = q[:, keep] / np.sqrt(gv[keep])[None, :]
    th, s = np.linalg.eigh(b.T @ a @ b)
    order = [i for i in np.argsort(th)[::-1] if th[i] > 1.0][: int(max_rank)]
    return b, s, th, order


def low_rank_misfit_hessian(
    hvp: Callable[[Any], Any],
    *,
    t_apply: Callable[[np.ndarray], np.ndarray],
    t_inv_apply: Callable[[np.ndarray], np.ndarray],
    shape: tuple,
    rank: int,
    oversample: int = 10,
    seed: int = 0,
    passes: int = 2,
    warm: "np.ndarray | None" = None,
) -> LowRankHessian:
    """The double-pass generalized randomized eigensolver for ``H_mis v = lambda T v``.

    The double-pass generalized randomized eigensolver for ``H_mis v = lambda T v`` (the module
    docstring). ``hvp(v)`` is the misfit Hessian's product in the control space (no regularisation
    in it); ``t_apply`` / ``t_inv_apply`` are eq. 7's operator and its inverse, both in the same
    space. Costs ``2 (rank + oversample)`` products.

    **``passes = 1``: THE SINGLE-PASS NYSTRÖM SKETCH.** ``H_mis`` is PSD (Gauss–Newton), so from one
    sketch ``Y = H Ω`` the Nyström approximation ``Ĥ = Y (Ωᵀ Y)⁻¹ Yᵀ`` (exact on span(Ω); Tropp,
    Yurtsever, Udell & Cevher 2017, their shifted and Cholesky-stable form, the shift ``ν T`` so the
    generalized problem's) gives the pairs of ``Ĥ v = λ T v`` in span(T⁻¹ Y) from an ``m × m``
    problem: ``rank + oversample`` products, half the double pass's, and no Gram–Schmidt. ``warm``
    (``(n, k)``, ``k ≤ rank + oversample``) puts ``k`` given columns in Ω in place of as many random
    ones: the previous factorisation's modes, whose span changes little between linearizations. Its
    accuracy is a property of span(Ω) and is checked a posteriori by the caller.

    Args:
        hvp: The misfit Hessian's product in the control space.
        t_apply: Eq. 7's operator ``T`` applied to a control.
        t_inv_apply: ``T``'s inverse applied to a control.
        shape: The control's shape, ``(n_fields, n_cells)``.
        rank: The number of eigenpairs.
        oversample: The sketch's extra columns.
        seed: The random sketch's seed.
        passes: 1 (Nyström) or 2 (the double pass).
        warm: Columns that seed the single-pass sketch, or None.

    Returns:
        The low-rank Hessian.

    Raises:
        ValueError: If ``passes`` is neither 1 nor 2, ``warm`` is given with two passes or has too
            many columns, ``rank + oversample`` exceeds the control's dimension, or the sketch loses
            rank.
    """
    sketch_size = _sketch_size(oversample, passes, rank, shape, warm)
    if sketch_size.m == 0:
        # the rank-0 factorisation is the prior's metric: the preconditioner with no low-rank part
        return LowRankHessian(
            np.zeros(0),
            np.zeros((sketch_size.n, 0)),
            shape,
            t_apply=t_apply,
            t_inv_apply=t_inv_apply,
            n_products=0,
        )
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((sketch_size.n, sketch_size.m))

    def _h(v: np.ndarray) -> np.ndarray:
        return np.asarray(hvp(v.reshape(shape)), dtype=np.float64).reshape(-1)

    def _tinv(v: np.ndarray) -> np.ndarray:
        return np.asarray(t_inv_apply(v.reshape(shape)), dtype=np.float64).reshape(-1)

    def _t(v: np.ndarray) -> np.ndarray:
        return np.asarray(t_apply(v.reshape(shape)), dtype=np.float64).reshape(-1)

    if passes == 1:
        _seed_warm_columns(sketch_size.m, sketch_size.n, omega, warm)
        y = np.column_stack([_h(omega[:, i]) for i in range(sketch_size.m)])
        # the shift ν T keeps Ωᵀ Y_ν positive definite in floating point (Tropp et al. 2017,
        # Algorithm 3, with T for the identity); its eigenvalue is taken off below
        mu, nu, s, z = _nystrom_pairs(_t, _tinv, sketch_size.m, sketch_size.n, omega, rank, y)
        return LowRankHessian(
            np.maximum(mu - nu, 0.0),
            (z @ s) / np.sqrt(mu)[None, :],
            shape,
            t_apply=t_apply,
            t_inv_apply=t_inv_apply,
            n_products=sketch_size.m,
        )
    # pass 1: Y = H Omega, then the T-orthonormal basis of T^-1 Y: classical Gram–Schmidt in the T
    # inner product, twice per column ("twice is enough", Giraud et al. 2005): each sweep is two
    # matrix–vector products against every finished column. The modified form does the same
    # projections one column at a time in Python (m² vector passes, ~2.3M at rank 1,500) to the same
    # accuracy; a block form loses 7e-8 on a numerically rank-deficient sketch (its in-block
    # subtractions re-admit the earlier blocks' components).
    y = np.column_stack([_h(omega[:, i]) for i in range(sketch_size.m)])
    z = np.column_stack([_tinv(y[:, i]) for i in range(sketch_size.m)])
    q = np.zeros_like(z)
    tq = np.zeros_like(z)
    for i in range(sketch_size.m):
        v = z[:, i].copy()
        if i:
            for _ in range(2):
                v -= q[:, :i] @ (tq[:, :i].T @ v)
        _t_normalize_column(_t, i, q, tq, v)
    # pass 2: the small T-orthonormal projection of H, diagonalised
    hq = np.column_stack([_h(q[:, i]) for i in range(sketch_size.m)])
    small = q.T @ hq
    small = 0.5 * (small + small.T)
    lam, s = np.linalg.eigh(small)
    order = np.argsort(lam)[::-1][: int(rank)]
    return LowRankHessian(
        lam[order],
        q @ s[:, order],
        shape,
        t_apply=t_apply,
        t_inv_apply=t_inv_apply,
        n_products=2 * sketch_size.m,
    )


def _sketch_size(
    oversample: int, passes: int, rank: int, shape: tuple, warm: "np.ndarray | None"
) -> types.SimpleNamespace:
    """The sketch's column count and the control's dimension, the arguments checked.

    Args:
        oversample: The columns sketched beyond the rank.
        passes: 1 for the single-pass (Nyström) sketch, 2 for the double pass.
        rank: The eigenpairs kept.
        shape: The control's shape.
        warm: Columns that seed the single-pass sketch, or None.

    Returns:
        ``m``, the sketch's column count (``rank + oversample``), and ``n``, the control's
        dimension.

    Raises:
        ValueError: If ``rank + oversample`` exceeds the control's dimension, ``passes`` is neither
            1 nor 2, or ``warm`` is given with two passes.
    """
    n = int(np.prod(shape))
    m = int(rank) + int(oversample)
    if m > n:
        raise ValueError(f"rank + oversample = {m} exceeds the control's dimension {n}")
    if passes not in (1, 2):
        raise ValueError(f"passes is 1 (Nyström) or 2 (the double pass), got {passes}")
    if warm is not None and passes != 1:
        raise ValueError("warm columns seed the single-pass sketch (passes = 1)")
    return types.SimpleNamespace(m=m, n=n)


def _seed_warm_columns(m: int, n: int, omega: np.ndarray, warm: "np.ndarray | None") -> None:
    """Seed the single-pass sketch's leading columns with the warm columns, in place.

    Args:
        m: The sketch's column count.
        n: The control's dimension.
        omega: The sketch's test matrix, ``(n, m)``, written in place.
        warm: The warm columns, or None.

    Raises:
        ValueError: If there are more warm columns than the sketch has.
    """
    if warm is not None:
        w = np.asarray(warm, dtype=np.float64).reshape(n, -1)
        if w.shape[1] > m:
            raise ValueError(f"{w.shape[1]} warm columns exceed rank + oversample = {m}")
        omega[:, : w.shape[1]] = w


def _nystrom_pairs(
    _t: Callable[[np.ndarray], np.ndarray],
    _tinv: Callable[[np.ndarray], np.ndarray],
    m: int,
    n: int,
    omega: np.ndarray,
    rank: int,
    y: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """The single-pass sketch's eigenpairs in the ``T`` metric, from ``Y = H Omega`` alone.

    The shifted Nyström approximation ``Y_nu (Omegaᵀ Y_nu)^-1 Y_nuᵀ``, with
    ``Y_nu = Y + nu T Omega``, factored through the Cholesky factor of ``Omegaᵀ Y_nu``
    and diagonalised in the ``T^-1`` inner product.

    Args:
        _t: The metric's product on a flat vector.
        _tinv: The metric's inverse on a flat vector.
        m: The sketch's column count.
        n: The control's dimension.
        omega: The sketch's test matrix, ``(n, m)``.
        rank: The eigenpairs kept.
        y: The Hessian's products with ``omega``'s columns, ``(n, m)``.

    Returns:
        The kept eigenvalues of the shifted approximation (largest first), the shift ``nu``, their
        eigenvectors in the small basis, and ``T^-1`` applied to the factor's columns.

    Raises:
        ValueError: If a kept eigenvalue is not positive (the sketch lost rank).
    """
    t_om = np.column_stack([_t(omega[:, i]) for i in range(m)])
    nu = float(np.sqrt(n) * np.finfo(np.float64).eps * np.linalg.norm(y))
    y_nu = y + nu * t_om
    b = omega.T @ y_nu
    b = 0.5 * (b + b.T)
    c = np.linalg.cholesky(b)  # b = c cᵀ
    f = np.linalg.solve(c, y_nu.T).T  # Ĥ_ν = f fᵀ
    z = np.column_stack([_tinv(f[:, i]) for i in range(m)])
    small = f.T @ z
    small = 0.5 * (small + small.T)
    mu, s = np.linalg.eigh(small)
    order = np.argsort(mu)[::-1][: int(rank)]
    mu, s = mu[order], s[:, order]
    if (mu <= 0.0).any():
        raise ValueError("the sketch lost rank: reduce `rank` or change `seed`")
    return mu, nu, s, z


def _t_normalize_column(
    _t: Callable[[np.ndarray], np.ndarray], i: int, q: np.ndarray, tq: np.ndarray, v: np.ndarray
) -> None:
    """Write ``v``, normalised in the ``T`` inner product, as column ``i`` of the basis, in place.

    Args:
        _t: The metric's product on a flat vector.
        i: The column.
        q: The ``T``-orthonormal basis, written in place.
        tq: ``T`` applied to the basis, written in place.
        v: The column, orthogonalised against the earlier ones.

    Raises:
        ValueError: If ``v`` has no ``T``-norm (the sketch lost rank).
    """
    tv = _t(v)
    nrm = float(np.sqrt(max(v @ tv, 0.0)))
    if nrm <= 0.0:
        raise ValueError("the sketch lost rank: reduce `rank` or change `seed`")
    q[:, i] = v / nrm
    tq[:, i] = tv / nrm
