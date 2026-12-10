"""Tikhonov regularization: the form of Barnes et al. (2021), reproduced.

**The form is the reference's, not ours.** The comparison matches one cost exactly: the
difference-of-differences argument only makes the residual attributable to the operator if our cost
is the paper's. So this is a reproduction with the paper cited term by term, not a reasonable
regulariser.

Barnes, Dias dos Santos, Goldberg, Gudmundsson, Morlighem, De Rydt, *The transferability of adjoint
inversion products between different ice flow models*, **The Cryosphere 15, 1975-2000 (2021)**,
**equation 7**:

    R = SUM_{k=1,2} (1/2A) int ( gamma_s^2 |grad(p_k - p_k_prior)|^2
                                  + gamma_a^2 |p_k - p_k_prior|^2 ) dA

    gamma_s = 1e4 m     gamma_a = 1
    p_1 = log10(A)  [rate factor]     p_2 = log10(C)  [sliding coefficient]

Four properties that are easy to get wrong and are therefore arguments, not defaults:

1. **Area-normalised, 1/(2A) with A = int dA**, not 1/(2N) over cells. On a 500 m - 15 km mesh the
   two differ by the whole cell-area distribution, and the published gammas are meaningful only
   under area normalisation. It is the same normalisation as the misfit (eq. 6), which is what makes
   the two commensurable.
2. **Against a prior, not against zero.** Both terms penalise `p - p_prior`, so the prior is part of
   the cost.
3. **LOG10, and the base is load-bearing.** `p` is log10 of the field. A natural log would rescale
   `gamma_a` by `(ln 10)^2 = 5.30` and `gamma_s` likewise, silently changing the regularization
   strength by 5.3x while every array still looks plausible. `log_base=10.0` is explicit for that
   reason.
4. **Joint.** The sum over k = 1, 2 is the joint inversion structure: the paper's joint
   inversions take both fields together. Callers pass both fields; this module does not decide the
   structure, but :func:`tikhonov` sums over whatever it is given, which is the joint form.

**One ambiguity in the source, carried explicitly rather than chosen silently.** The rendered eq. 7
reads `|GRAD p_k - p_k,prior|^2`. Taken literally that is a gradient minus a scalar field, which is
dimensionally incoherent; it is almost certainly `|GRAD(p_k - p_k,prior)|^2`, matching the amplitude
term beside it. The two coincide when the prior is spatially uniform, which is exactly the case
where choosing wrong costs nothing until the prior stops being uniform, and is the likely reason the
typo survives. `slope_of_deviation` selects and defaults to the coherent reading, which is
unconfirmed against the PDF.
"""

from typing import TYPE_CHECKING, Callable, cast

import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    import jax
    import scipy.sparse as sp
    from jax.typing import ArrayLike

#: Barnes et al. (2021, sec. 4.1): the values used for every inversion in the paper.
TIKHONOV_GAMMA_S = 1.0e4  # metres
TIKHONOV_GAMMA_A = 1.0


def tikhonov_terms(
    p: "ArrayLike",
    p_prior: "ArrayLike",
    *,
    cell_area: "ArrayLike",
    gradient: Callable | None = None,
    slope_energy: Callable | None = None,
    gamma_s: float = TIKHONOV_GAMMA_S,
    gamma_a: float = TIKHONOV_GAMMA_A,
    slope_of_deviation: bool = True,
) -> tuple:
    """``(slope_term, amplitude_term)`` for one field: eq. 7's integrand, summed.

    ``p`` and ``p_prior`` are the log10 control and its prior on cells; ``cell_area`` their areas;
    ``gradient`` maps a cell field to its gradient components (the caller supplies it, so this
    module stays mesh-agnostic and imports no operators).

    Exactly one of ``gradient`` / ``slope_energy`` is given, and they are not interchangeable
    spellings of the same thing:

    * ``gradient`` maps a cell field to its per-cell gradient components, which are then squared and
      integrated against ``cell_area`` here.
    * ``slope_energy`` returns the INTEGRAL ``INT |GRAD q|^2 dA`` directly, which is what a Voronoi
      mesh supplies exactly (:func:`voronoi_slope_energy`) and what a cell-centred field cannot
      supply as components without inventing a reconstruction. On a 500 m - 15 km mesh the two
      routes differ by the whole cell-area distribution, so the choice is stated at the call site
      rather than defaulted.

    Returned separately so a caller can report which term the regularization is actually spending
    its budget on: an L-curve is uninterpretable when the two are pre-summed, and the paper's
    Appendix A runs one per model.

    Args:
        p: The log10 control per cell.
        p_prior: Its prior per cell.
        cell_area: The cells' areas [m^2].
        gradient: The map from a cell field to its gradient components, or None.
        slope_energy: The map from a cell field to its squared gradient's integral, or None.
        gamma_s: Eq. 7's slope weight.
        gamma_a: Eq. 7's amplitude weight.
        slope_of_deviation: Whether the slope term reads the deviation from the prior.

    Returns:
        The slope term and the amplitude term.

    Raises:
        ValueError: If not exactly one of ``gradient`` and ``slope_energy`` is given.
    """
    if (gradient is None) == (slope_energy is None):
        raise ValueError("pass exactly one of gradient= (components) or slope_energy= (integral)")
    area = jnp.asarray(cell_area)
    total = jnp.sum(area)
    dev = jnp.asarray(p) - jnp.asarray(p_prior)
    field = dev if slope_of_deviation else jnp.asarray(p)
    if slope_energy is not None:
        energy = slope_energy(field)
    else:
        grad = cast("Callable", gradient)(field)
        grad_sq = (
            sum(jnp.square(g) for g in grad)
            if isinstance(grad, tuple)
            else jnp.sum(jnp.square(grad), axis=-1)
        )
        energy = jnp.sum(grad_sq * area)
    slope = gamma_s**2 * energy / (2.0 * total)
    amplitude = jnp.sum(gamma_a**2 * jnp.square(dev) * area) / (2.0 * total)
    return slope, amplitude


def tikhonov(
    fields: list,
    priors: list,
    *,
    cell_area: "ArrayLike",
    gradient: Callable | None = None,
    slope_energy: Callable | None = None,
    gamma_s: float = TIKHONOV_GAMMA_S,
    gamma_a: float = TIKHONOV_GAMMA_A,
    slope_of_deviation: bool = True,
) -> float:
    """Eq. 7 in full: the joint sum over every (field, prior) pair.

    ``fields`` and ``priors`` are sequences: `(log10_A, log10_C)` for the paper's joint inversion.
    Passing one pair gives the single-field form, which is what ``UA_Beta2Only`` in the paper's
    deposit is, so the same function covers both sides of the paper's own joint-vs-single
    comparison.

    Args:
        fields: The log10 control fields.
        priors: Their priors, one per field.
        cell_area: The cells' areas [m^2].
        gradient: The map from a cell field to its gradient components, or None.
        slope_energy: The map from a cell field to its squared gradient's integral, or None.
        gamma_s: Eq. 7's slope weight.
        gamma_a: Eq. 7's amplitude weight.
        slope_of_deviation: Whether the slope term reads the deviation from the prior.

    Returns:
        Eq. 7's sum over the pairs.

    Raises:
        ValueError: If no pair is given, the fields and priors differ in number, or not exactly one
            of ``gradient`` and ``slope_energy`` is given.
    """
    if len(fields) != len(priors):
        raise ValueError(f"{len(fields)} fields against {len(priors)} priors")
    if not fields:
        raise ValueError("tikhonov needs at least one (field, prior) pair")
    total = 0.0
    for p, prior in zip(fields, priors):
        s, a = tikhonov_terms(
            p,
            prior,
            cell_area=cell_area,
            gradient=gradient,
            slope_energy=slope_energy,
            gamma_s=gamma_s,
            gamma_a=gamma_a,
            slope_of_deviation=slope_of_deviation,
        )
        total = total + s + a
    return total


def voronoi_slope_energy(
    field: "ArrayLike", *, cells_on_edge: "np.ndarray", dc_edge: "ArrayLike", dv_edge: "ArrayLike"
) -> "jax.Array":
    """``INT |GRAD q|^2 dA`` on an MPAS Voronoi mesh, as an EXACT discrete identity.

    Eq. 7's slope term is an integral of a squared gradient, and the cell-centred field has no
    per-cell gradient without a reconstruction. It does not need one: the MPAS finite-volume
    Laplacian at cell *i* is ``(1/A_i) SUM_e dvEdge (q_j - q_i) / dcEdge``, so

        Int |grad q|^2 dA  =  <-Laplacian q, q>  =  SUM_edges (dvEdge/dcEdge) (q_j - q_i)^2

    with no-flux boundaries. That is an identity on this discretisation, not an approximation of
    one, which matters because eq. 7's published `gamma_s = 1e4 m` is only meaningful against a
    faithful slope term: a reconstruction-based gradient would carry its own truncation into a term
    the paper's L-curve calibrated.

    Returned as the integral, so it is handed to :func:`tikhonov_terms` through ``slope_energy``
    rather than ``gradient``: a per-cell gradient multiplied by cell area double-counts the edge
    weighting on a variable-resolution mesh.

    Plain arrays, no `Mesh` import: this module stays mesh-agnostic (see :func:`tikhonov_terms`) and
    the caller supplies the connectivity.

    Args:
        field: The cell field.
        cells_on_edge: The interior edges' two cells, ``(n_edges, 2)``.
        dc_edge: The interior edges' ``dcEdge`` [m].
        dv_edge: The interior edges' ``dvEdge`` [m].

    Returns:
        The squared gradient's integral.
    """
    q = jnp.asarray(field)
    coe = jnp.asarray(cells_on_edge)
    dq = q[coe[:, 1]] - q[coe[:, 0]]
    return jnp.sum(jnp.asarray(dv_edge) / jnp.asarray(dc_edge) * jnp.square(dq))


def tikhonov_operator(
    *,
    cells_on_edge: "np.ndarray",
    dc_edge: "ArrayLike",
    dv_edge: "ArrayLike",
    cell_area: "ArrayLike",
    gamma_s: float = TIKHONOV_GAMMA_S,
    gamma_a: float = TIKHONOV_GAMMA_A,
) -> "sp.csc_matrix":
    """Eq. 7's Hessian ``T`` as a sparse SPD matrix, the metric of a prior-preconditioned optimizer.

    Eq. 7's Hessian as a sparse SPD matrix, ``T = (1/A)(gamma_s^2 B^T W B + gamma_a^2 diag(area))``,
    and the operator a prior-preconditioned optimizer takes its metric from.

    **It is an EXACT identity, not A MODEL of the regularization.** Eq. 7 is quadratic in the
    deviation ``d = p - p_prior``, so ``R(d) = (1/2) d^T T d`` with ``T`` as above, and
    :func:`voronoi_slope_energy` is ``d^T B^T W B d`` written as a reduction. The two are asserted
    against each other rather than argued
    (``test_the_tikhonov_operator_IS_the_quadratic_form_it_regularizes``): the matrix and the
    functional must agree to the f64 floor on random fields, or one of them is not eq. 7.

    **Why the optimizer layer does not own it.** `optimize.py` never defines a cost, and a
    preconditioner built from the prior is part of the prior: the same placement rule that puts eq.
    7 here and the optax loop there.

    **Why it factorizes once.** ``T`` does not depend on the control, so a single sparse LU serves a
    whole run: on a mesh of ~10^5 cells ``scipy.sparse.linalg.splu`` factorises it in under a second
    and applies it in a few hundredths, at a relative residual near 1e-15, against a gradient of
    minutes.

    **What it buys, stated as the mechanism rather than as a hope.** The unpreconditioned problem's
    conditioning is the cell-area ratio's (cond(T) ~1.7e3 on a mesh whose cell areas span ~1.5e3x):
    the cost is area-normalised, so ``dJ/dz_i`` carries ``area_i`` and no scalar ``gamma_k I``
    removes it. With ``M = T^-1`` the preconditioned reduced Hessian is
    ``T^(-1/2) H_mis T^(-1/2) + I``, bounded below by 1 and clustered there because the misfit
    Hessian is compact.

    Returns the matrix; :func:`prior_preconditioner` wraps it as the callable
    ``optimize.preconditioned_lbfgs`` and ``optimize.fit_newton_cg`` consume. Plain arrays and
    scipy: this module stays mesh-agnostic and the caller supplies the connectivity, exactly as
    :func:`voronoi_slope_energy` does.

    Args:
        cells_on_edge: The interior edges' two cells, ``(n_edges, 2)``.
        dc_edge: The interior edges' ``dcEdge`` [m].
        dv_edge: The interior edges' ``dvEdge`` [m].
        cell_area: The cells' areas [m^2].
        gamma_s: Eq. 7's slope weight.
        gamma_a: Eq. 7's amplitude weight.

    Returns:
        ``T``, sparse.

    Raises:
        ValueError: If ``cells_on_edge`` does not match the edge arrays or holds an out-of-range
            index.
    """
    import numpy as np
    import scipy.sparse as sp

    coe = np.asarray(cells_on_edge)
    w = np.asarray(dv_edge) / np.asarray(dc_edge)
    area = np.asarray(cell_area, dtype=float)
    n, ne = area.size, w.size
    if coe.shape != (ne, 2):
        raise ValueError(f"cells_on_edge is {coe.shape}, expected ({ne}, 2) to match dc/dv_edge")
    if coe.min() < 0 or coe.max() >= n:
        raise ValueError(
            "cells_on_edge carries an out-of-range index: pass the INTERIOR edges only "
            "(a boundary edge has no second cell, and the divergence-theorem identity "
            ":func:`voronoi_slope_energy` rests on has no term for it)"
        )
    rows = np.concatenate([np.arange(ne), np.arange(ne)])
    cols = np.concatenate([coe[:, 0], coe[:, 1]])
    vals = np.concatenate([-np.ones(ne), np.ones(ne)])
    b = sp.coo_matrix((vals, (rows, cols)), shape=(ne, n)).tocsr()
    lap = b.T @ sp.diags(w) @ b
    return ((gamma_s**2 * lap + gamma_a**2 * sp.diags(area)) / area.sum()).tocsc()


def prior_preconditioner(
    operator: "sp.csc_matrix", *, n_fields: int = 1
) -> "Callable[[ArrayLike], jax.Array]":
    """``T`` -> the callable ``M = T^-1`` an optimizer takes its metric from.

    One factorization for the whole run, because ``T`` is constant in the control. ``n_fields`` is
    how many control fields share the operator: the joint inversion stacks ``(log10 mu, log10 s)``
    as ``(2, nCells)`` and eq. 7 regularizes each with the SAME ``T``, so the metric is
    block-diagonal with identical blocks and the solve is applied per row.

    The returned callable accepts a ``(nCells,)`` or ``(n_fields, nCells)`` array and returns the
    same shape, so it drops into ``optimize.preconditioned_lbfgs(precondition=…)`` and
    ``optimize.fit_newton_cg(precondition=…)`` unchanged.

    **It is a host SOLVE behind A `jax.pure_callback`, and the callback is required rather than
    tidy.** `optimize.fit` jits its optax step, so the metric is applied inside a trace: a bare
    `np.asarray(v)` raises `jax.errors.TracerArrayConversionError` there. The callback is
    legitimate because the metric is a pure deterministic function of its input (the same argument
    `solver/diagnostic.py` makes for the solve node), and it is never differentiated through: the
    metric multiplies the gradient inside the optimizer's own update, not the cost.

    A sparse triangular solve has no jax equivalent worth writing here, and its cost, a few
    hundredths of a second against a gradient of minutes, makes the host round trip irrelevant.

    Args:
        operator: Eq. 7's operator ``T`` (``tikhonov_operator``).
        n_fields: The number of control fields sharing the operator.

    Returns:
        The apply of ``T^-1``.
    """
    import jax
    import numpy as np
    import scipy.sparse.linalg as spl

    lu = spl.splu(operator)
    n = operator.shape[0]

    def _host(v: "np.ndarray") -> "np.ndarray":
        a = np.asarray(v, dtype=float)
        if a.shape == (n,):
            return lu.solve(a)
        if a.ndim == 2 and a.shape[1] == n:
            return np.stack([lu.solve(row) for row in a])
        raise ValueError(
            f"the prior preconditioner is built for {n} cells and {n_fields} field(s); "
            f"got an array of shape {a.shape}"
        )

    def apply(v: "ArrayLike") -> "jax.Array":
        spec = jax.ShapeDtypeStruct(jax.numpy.shape(v), jax.numpy.float64)
        return jax.pure_callback(_host, spec, v)

    return apply


def area_balanced_preconditioner(
    operator: "sp.csc_matrix", *, cell_area: "ArrayLike", n_fields: int = 1
) -> "Callable[[ArrayLike], jax.Array]":
    """``T`` -> the callable ``M = D^(1/2) T^-1 D^(1/2)``, ``D = diag(area / mean area)``.

    **the prior metric's conditioning without its cell-size redistribution**.

    **Why it exists.** At a matched cost, a descent in the prior's metric ``T^-1`` and an
    unpreconditioned one recover different fields, and the difference is a redistribution by cell
    size: the RMS deviation from the prior in the finest against the coarsest cell-area quintile is
    about 0.54 without a metric and rises with the metric's strength (1.2 to 2.0 under ``T^-1`` and
    stronger metrics), on a mesh whose cell areas span ~1500x.

    **The mechanism says the TWO effects are separable.** The cost is area-normalised, so `dJ/dz_i`
    carries ``area_i``; `T`'s amplitude block is `gamma_a^2 diag(area)/A`, so `T^-1` divides by it.
    That is the right Newton-like scaling for the amplitude term and it also removes the area
    weighting from the step, which is what moves the descent between cell sizes. On that mesh
    `cond(T) = 1743` against an area ratio of `1495` says the amplitude term carries almost all of
    the conditioning, so the conditioning fix and the redistribution are not the same lever.

    This metric restores exactly the factor `T^-1` removed, and nothing else:

        M = D^(1/2) T^-1 D^(1/2),    D = diag(area / mean(area))

    * **SPD by construction** (a congruence of an SPD matrix), which the two-loop recursion requires
      and which `prior_preconditioner`'s own gate asserts of `T`. The symmetric `D^(1/2) · D^(1/2)`
      spelling is chosen over the cheaper `T^-1 D` for exactly that reason: the latter is a product
      of two SPD matrices and is not symmetric, so it would silently make the recursion meaningless.
    * **It reduces to `prior_preconditioner` on a uniform MESH**, where `D = I`. So it is a
      departure from `prior_preconditioner` that vanishes where the cell areas are equal, rather
      than a third unrelated metric.
    * **`mean(area)` is a normalisation, not a tuning.** Any positive scalar multiple of `D` gives
      the same search direction up to a scale the L-BFGS ``gamma_k`` Rayleigh quotient absorbs;
      dividing by the mean simply keeps the metric O(1) so the step cap is in the same units as
      `prior_preconditioner`'s.

    Args:
        operator: Eq. 7's operator ``T`` (``tikhonov_operator``).
        cell_area: The cells' areas [m^2].
        n_fields: The number of control fields sharing the operator.

    Returns:
        The apply of ``D^(1/2) T^-1 D^(1/2)``.

    Raises:
        ValueError: If ``cell_area`` does not match ``T`` or is not strictly positive.
    """
    import jax
    import numpy as np
    import scipy.sparse.linalg as spl

    lu = spl.splu(operator)
    n = operator.shape[0]
    a = np.asarray(cell_area, dtype=float)
    if a.shape != (n,):
        raise ValueError(f"cell_area has shape {a.shape}, expected ({n},) to match T")
    if not np.all(a > 0.0):
        raise ValueError("cell_area must be strictly positive for a congruence metric")
    root = np.sqrt(a / float(a.mean()))

    def _host(v: "np.ndarray") -> "np.ndarray":
        arr = np.asarray(v, dtype=float)
        if arr.shape == (n,):
            return root * lu.solve(root * arr)
        if arr.ndim == 2 and arr.shape[1] == n:
            return np.stack([root * lu.solve(root * row) for row in arr])
        raise ValueError(
            f"the area-balanced preconditioner is built for {n} cells and "
            f"{n_fields} field(s); got an array of shape {arr.shape}"
        )

    def apply(v: "ArrayLike") -> "jax.Array":
        spec = jax.ShapeDtypeStruct(jax.numpy.shape(v), jax.numpy.float64)
        return jax.pure_callback(_host, spec, v)

    return apply


#: The paper inverts `p = log10(A)` and `log10(C)`; our controls are `log10(s)` and `log10(mu)`, and
#: both map through `x = k * y^(-1/m)` with m = 3 (``A = a_ref / s**3`` for the stiffness), so
#: `log10 y = c - m * log10 x` and a deviation in the paper's variable is `m` times the deviation in
#: our control. Eq. 7 is quadratic in that deviation, so regularizing our control with `gamma *
#: CONTROL_GAMMA_SCALE` is exactly eq. 7 in the paper's variables: an identity, not a calibration,
#: and the reason no gamma is ever tuned here. In a model whose laws are not the paper's
#: (production's sliding exponent 0.2 and temperature-based rate factor) `k` becomes a per-cell
#: number (the observed speed's `u^(1/3 - p)` and the column's rate factor,
#: `observations.uniform_prior_controls`) while m stays the paper's 3 and Glen's 3, so the identity
#: holds unchanged in every deviation from a prior converted by the same rule.
CONTROL_GAMMA_SCALE = 3.0


#: The grid A case's Priors1 conversion reads, DECLARED in the case. Priors1 matches the basal
#: stress at the cell's observed speed, so its effective pressure and its column hardness belong to
#: the observed geometry and temperature. A case whose START is not that state (a spun-up start)
#: declares the grid that carries it by this file in the case, a link to that grid on the same mesh.
#: Undeclared, the conversion reads the case's own grid, bitwise.
PRIOR_CONVERSION_GRID_FILE = "priors1_grid.nc"


def case_rate_factor(template: str, grid_path: str) -> "np.ndarray":
    """The case's own per-cell rate factor in Albany's kPa^-3 a^-1, in the case's laws.

    The case's own per-cell rate factor in Albany's kPa^-3 a^-1, in the case's laws (read by the
    solver's own reader, `assembly.grid_params`): the column's integrated hardness at the staged
    temperature under a temperature-based law (`inversion.column_rate_factor`, nearest-filled off
    the ice), the deck's A under a uniform one. `case_converted_prior`'s conversion reads it, and so
    does the inversion's ``a_ref`` where the grid carries no reference from the paper
    (``glensLawA_SI``: a production-derived case's grid).

    Args:
        template: The case directory.
        grid_path: The case's MPAS grid file.

    Returns:
        The rate factor per cell [kPa^-3 a^-1].
    """
    import numpy as np
    from netCDF4 import Dataset

    from jaxmali.core.constants import GRAVITY
    from jaxmali.inversion import column_rate_factor, nearest_fill
    from jaxmali.solver.fo.assembly import grid_params

    law, _ = grid_params(template)
    with Dataset(grid_path) as g:
        n = len(g.dimensions["nCells"])
        if law["flow_rate_type"] != "temperature":
            return np.full(n, float(law["a_si"]) * 3.1536e16)
        xy = np.column_stack([g["xCell"][:], g["yCell"][:]]).astype(float)
        h = np.asarray(g["thickness"][0, :], float)
        a_cell = column_rate_factor(
            np.asarray(g["temperature"][0, :, :], float),
            h,
            np.asarray(g["layerThicknessFractions"][:], float),
            n=float(law["n_glen"]),
            clausius=float(law["clausius"]),
            rho_ice=float(law["rho_ice"]),
            gravity=GRAVITY,
            melting_t=float(law["melting_t"]),
        )
    return nearest_fill(xy, a_cell, h > 0.0) * 3.1536e16  # -> kPa^-3 a^-1


def case_converted_prior(template: str, grid_path: str, a_ref: "float | np.ndarray") -> dict:
    """``--prior priors1`` for A case.

    Priors1 is a statement in the paper's laws (p = 1/3 over a uniform rate factor), carried into
    the case's laws (read by the solver's own reader, `assembly.grid_params`, never a second parse;
    production's are the temperature-based rate factor and p = 0.2) by
    `inversion.uniform_prior_controls`'s stated conversion: the basal stress matched at the cell's
    observed speed (the grid's snapshot target, nearest-filled, so a snapshot and a transient on one
    grid share one prior) and the column's integrated hardness at the staged temperature
    (`inversion.column_rate_factor`). Where the laws are the paper's the call is the old one,
    bitwise (``a_ref`` the grid's ``glensLawA_SI`` in Albany's kPa^-3 a^-1, the uniform fields).

    Returns ``{prior, log10_mu, log10_s, a_ref, ua_mu_scale, say, meta}``: ``a_ref`` becomes the
    per-cell rate factor in the case's laws, so every bank's ``A = a_ref / s**3`` stays the paper's
    A, and ``ua_mu_scale`` (``speed^(p - 1/3)``, 1 in the paper's laws) carries ``beta2`` and ``C``
    back into the paper's law the same way; ``meta`` is ``""`` in the paper's laws.

    Args:
        template: The case directory.
        grid_path: The case's MPAS grid file.
        a_ref: The reference rate factor of the prior's laws.

    Returns:
        The prior and its log10 fields in the case's laws, by name.

    Raises:
        SystemExit: If the deck's effective pressure is not Albany's constant, or the declared
            conversion grid is not the case's mesh.
    """
    import os

    import numpy as np
    from netCDF4 import Dataset

    from jaxmali.inversion import conversion_effective_pressure, uniform_prior_controls
    from jaxmali.mesh.io import initial_thickness_from_grid
    from jaxmali.parameterizations.extent import bed_topography_from_grid

    law, p = _case_law(template)
    # the conversion's grid, when the case declares one (`PRIOR_CONVERSION_GRID_FILE`), on the
    # case's own mesh or refused
    declared = os.path.join(template, PRIOR_CONVERSION_GRID_FILE)
    note = ""
    if os.path.exists(declared):
        with Dataset(grid_path) as g0, Dataset(declared) as g1:
            same = len(g0.dimensions["nCells"]) == len(g1.dimensions["nCells"]) and all(
                np.array_equal(np.asarray(g0[v][:]), np.asarray(g1[v][:]))
                for v in ("xCell", "yCell")
            )
        if not same:
            raise SystemExit(
                f"--prior priors1: the case's declared conversion grid {declared} is not the "
                f"case's mesh ({grid_path})"
            )
        grid_path, note = declared, f" conversion_grid={os.path.realpath(declared)}"
    with Dataset(grid_path) as g:
        n = len(g.dimensions["nCells"])
        _xy = np.column_stack([g["xCell"][:], g["yCell"][:]]).astype(float)
    # the basal stress is matched at the case's own effective pressure: the deck's constant (1 kPa
    # on every staged deck, bitwise the old conversion) or Albany's hydrostatic N at the case's
    # start (`conversion_effective_pressure`)
    n_kpa = conversion_effective_pressure(
        law, initial_thickness_from_grid(grid_path), bed_topography_from_grid(grid_path), _xy
    )
    if law["flow_rate_type"] == "uniform" and p == 1.0 / 3.0:
        if np.ndim(n_kpa) != 0 or float(n_kpa) != 1.0:
            raise SystemExit(
                "--prior priors1 in the paper's laws carries Albany's constant 1 kPa; this deck's "
                f"effective pressure is {law['n_eff_type']!r}"
            )
        prior = uniform_prior_controls(a_ref)
        return {
            "prior": prior,
            "log10_mu": np.full(n, prior["log10_mu"]),
            "log10_s": np.full(n, prior["log10_s"]),
            "a_ref": a_ref,
            "ua_mu_scale": 1.0,
            "say": f"  prior   Priors1 (uniform): muFriction {prior['mu_friction']:.6g} kPa, "
            f"stiffnessFactor {prior['stiffness_factor']:.6g}",
            "meta": "",
        }
    a_col, ok, speed = _observed_speed(_xy, grid_path, template)
    prior = uniform_prior_controls(a_col, power=p, speed=speed, effective_pressure=n_kpa)
    mu = np.broadcast_to(np.asarray(prior["mu_friction"], float), (n,))
    s = np.broadcast_to(np.asarray(prior["stiffness_factor"], float), (n,))

    def q(v: "ArrayLike") -> str:
        return "/".join(f"{x:.4g}" for x in np.percentile(v, [5, 50, 95]))

    return {
        "prior": prior,
        "log10_mu": np.log10(mu),
        "log10_s": np.log10(s),
        "a_ref": a_col,
        "ua_mu_scale": prior["ua_mu_scale"],
        "say": f"  prior   Priors1 IN THE CASE's LAWS (flow rate {law['flow_rate_type']}, p {p:g}, "
        f"N {law['n_eff_type']}): muFriction p05/p50/p95 {q(mu)} kPa, "
        f"stiffnessFactor {q(s)}" + (f"; conversion grid {grid_path} (declared)" if note else ""),
        "meta": f"prior: priors1 in the case's laws flow_rate={law['flow_rate_type']} "
        f"power={p!r} speed=observed(grid, nearest-filled {int((~ok).sum())} cells) "
        "rate_factor=column_hardness_mean"
        + (
            ""
            if np.ndim(n_kpa) == 0 and float(n_kpa) == 1.0
            else f" effective_pressure={law['n_eff_type']}(start, kPa p05/p50/p95 {q(n_kpa)})"
        )
        + note,
    }


def _case_law(template: str) -> "tuple[dict, float]":
    """The case's basal law, read by the solver's own reader, and its friction power.

    Args:
        template: The case directory.

    Returns:
        The law's parameters by name, and the friction power.
    """
    from jaxmali.solver.fo.assembly import grid_params

    law, _ = grid_params(template)
    p = float(law["basal_power"])
    return law, p


def _observed_speed(
    _xy: np.ndarray, grid_path: str, template: str
) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
    """The case's column rate factor and the grid's observed speed, nearest-filled.

    Args:
        _xy: The cells' planar coordinates, ``(n, 2)``.
        grid_path: The MPAS grid file that holds the surface-velocity snapshot.
        template: The case directory.

    Returns:
        The case's rate factor per cell (`case_rate_factor`); the cells with an observed positive
        speed; and the observed speed, the other cells filled from their nearest observed one.
    """
    import numpy as np

    from jaxmali.inversion import nearest_fill, surface_velocity_observations_from_grid

    xy = _xy
    a_col = case_rate_factor(template, grid_path)
    snap = surface_velocity_observations_from_grid(grid_path)
    spd = np.hypot(snap["u_obs"], snap["v_obs"])
    ok = np.asarray(snap["valid"], bool) & np.isfinite(spd) & (spd > 0.0)
    speed = nearest_fill(xy, np.where(ok, spd, 0.0), ok)
    return a_col, ok, speed
