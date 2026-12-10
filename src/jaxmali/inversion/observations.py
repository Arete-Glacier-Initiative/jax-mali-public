"""Observation operators: the observations a case's cost reads, and the model's value of each.

**Readers LIVE here, beside the objective that consumes them**: MALI-output readers live with their
model, so observational readers live with the misfit. Nothing in this module imports the adapter or
the solver.

What it holds:

* the velocity observations on the case's own mesh, a snapshot
  (`surface_velocity_observations_from_grid`) or annual epochs
  (`surface_velocity_epochs_from_case`), and the epoch operator that forms the model's value at an
  epoch (`EPOCH_OPERATORS`: an instant, or the annual mean over the observation's window);
* the velocity support: MALI's dynamic-ice bit at the state each epoch's velocity was solved on
  (`VELOCITY_SUPPORTS`, `epoch_support`), carried as the observable's support channel;
* the surface-elevation observations and their operator (`surface_elevation_epochs_from_case`,
  `surface_elevation_change`);
* the **Priors1** of Barnes et al. (2021) carried into the model's laws (`uniform_prior_controls`,
  `column_rate_factor`, `conversion_effective_pressure`);
* the staged observation sets as cost terms (`CellSetTerm`, `cell_sets`): effective discharge over
  footprints under the sets' joint error covariance, and each set's model value from a walk
  (`_set_term_observable`);
* the gradient driver's thickness target (`thickness_target`).

References:
    Barnes, J. M., Dias dos Santos, T., Goldberg, D., Gudmundsson, G. H., Morlighem, M. and De
        Rydt, J. (2021). The transferability of adjoint inversion products between different ice
        flow models. The Cryosphere, 15, 1975-2000.
"""

import dataclasses
import os
import types
from typing import TYPE_CHECKING, Any, cast

import jax.numpy as jnp
import numpy as np

#: beside a staging's ``obs_<name>.nc``: each set's measured error structure beyond its diagonal
#: terms (``{name: {"trend_error": {"sigma": m/a, "rule": ..., "artifact": ...}}}``), merged into
#: the set's ``source`` by `read_staged_sets` — the measurement travels with the targets it was
#: measured on, never as a constant in code. The data layer's name for it (its stagings write it)
from jaxmali.data.observations import ERROR_STRUCTURE_FILE

if TYPE_CHECKING:
    import jax
    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.data.grids import Footprint
    from jaxmali.data.observations import ObservationSet
    from jaxmali.parameterizations.extent import MaskAdjacency


def surface_velocity_observations_from_grid(grid_path: str) -> dict:
    """The surface-velocity observations on a case's grid.

    The observation set an eq.-6 velocity inversion reduces over, read off the case's own grid
    file.

    Returns ``{u_obs, v_obs, err_u, err_v, valid}``: MALI's own ``observedSurfaceVelocity{X,Y}``,
    ``observedSurfaceVelocityError{X,Y}`` and ``observedVelocityValid``, the fields
    `create_landice_grid_from_generic_mpas_grid --obs` allocates and a case's mesh build fills from
    the native velocity product (per-component errors).

    **A reader beside its consumer, and on the case's grid rather than on a raster.** MALI-output
    readers live with their model; an observational reader lives with the objective that consumes
    it. And the observations are on the MESH here, not on the product's raster, because the
    interpolation is part of the MESH build: done once, banked in the grid file, and therefore
    identical for every run that reads the case. Re-interpolating per run would make the observation
    operator a property of the driver.

    **Per component, and REFUSED otherwise.** Eq. 6 divides `u` and `v` by their own errors, so a
    grid carrying one error field cannot serve it: the reader raises rather than reusing a single
    field for both.

    The `valid` set is the file's, not a threshold applied here. Which cells carry an observation is
    a property of the data; which cells the misfit scores is the caller's physics (dynamic ice, off
    the prescribed rim), and fusing the two here would hide a modelling choice inside a reader.

    Args:
        grid_path: The case's MPAS grid file.

    Returns:
        The observed velocity's components, their errors and the valid bit, by name.
    """
    from netCDF4 import Dataset

    with Dataset(grid_path) as g:
        missing = [
            n
            for n in (
                "observedSurfaceVelocityX",
                "observedSurfaceVelocityY",
                "observedSurfaceVelocityErrorX",
                "observedSurfaceVelocityErrorY",
                "observedVelocityValid",
            )
            if n not in g.variables
        ]
        if missing:
            raise NotImplementedError(
                f"{grid_path} carries no {missing}. Eq. 6 is PER COMPONENT and weighted "
                "by the observational error, so a grid with one error field (or none) "
                "cannot serve it — build the mesh with the per-component fields rather "
                "than reusing one for both"
            )
        out = {
            "u_obs": np.asarray(g["observedSurfaceVelocityX"][0, :], float),
            "v_obs": np.asarray(g["observedSurfaceVelocityY"][0, :], float),
            "err_u": np.asarray(g["observedSurfaceVelocityErrorX"][0, :], float),
            "err_v": np.asarray(g["observedSurfaceVelocityErrorY"][0, :], float),
            "valid": np.asarray(g["observedVelocityValid"][0, :], float) > 0.5,
        }
    return out


#: the file a case's annual velocity epochs are staged into, beside the case's own grid
VELOCITY_EPOCHS_FILE = "velocity_epochs.nc"


def surface_velocity_epochs_from_case(case_dir: str) -> dict:
    """The observation set a transient eq.-6 velocity inversion reduces over.

    The same five fields `surface_velocity_observations_from_grid` reads, with a leading epoch axis,
    read off ``<case>/velocity_epochs.nc``.

    Returns ``{u_obs, v_obs, err_u, err_v, valid}`` of shape ``(n_epochs, n_cells)`` plus
    ``offset_years`` (the model instant each epoch is compared at, whole years from the case's
    ``config_start_time``), ``start_year`` (the case start the file was staged against, so a caller
    can refuse a case whose start moved), ``epoch_start_years`` and the source files' names and
    sha256: the provenance a banked run carries.

    **On the MESH, staged once**, for the snapshot reader's reason: re-interpolating per run would
    make the observation operator a property of the driver. **Per component, and REFUSED
    otherwise**, likewise. Which cells the misfit scores stays the caller's physics.

    Args:
        case_dir: The case's directory.

    Returns:
        The observed velocity's components, their errors and the valid bit per epoch, and each
        epoch's model instant, by name.

    Raises:
        FileNotFoundError: If the case has no velocity epochs staged.
        NotImplementedError: If the epochs file lacks a field the term reads.
    """
    import os

    from netCDF4 import Dataset

    path = os.path.join(case_dir, VELOCITY_EPOCHS_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} does not exist — stage the case's annual velocity epochs before the run"
        )
    with Dataset(path) as g:
        missing = [
            n
            for n in (
                "observedSurfaceVelocityX",
                "observedSurfaceVelocityY",
                "observedSurfaceVelocityErrorX",
                "observedSurfaceVelocityErrorY",
                "observedVelocityValid",
                "epochOffsetYears",
            )
            if n not in g.variables
        ]
        if missing:
            raise NotImplementedError(
                f"{path} carries no {missing}. Eq. 6 is PER COMPONENT and weighted by the "
                "observational error, and each epoch is compared at a DECLARED model instant"
            )
        # the error's MODEL-class term, staged beside the formal error when the case carries it;
        # None otherwise
        rep = {
            k: (np.asarray(g[n][:], float) if n in g.variables else None)
            for k, n in (
                ("rep_u", "observedSurfaceVelocityRepresentativenessX"),
                ("rep_v", "observedSurfaceVelocityRepresentativenessY"),
            )
        }
        return {
            **rep,
            "u_obs": np.asarray(g["observedSurfaceVelocityX"][:], float),
            "v_obs": np.asarray(g["observedSurfaceVelocityY"][:], float),
            "err_u": np.asarray(g["observedSurfaceVelocityErrorX"][:], float),
            "err_v": np.asarray(g["observedSurfaceVelocityErrorY"][:], float),
            "valid": np.asarray(g["observedVelocityValid"][:], float) > 0.5,
            "offset_years": np.asarray(g["epochOffsetYears"][:], int),
            "epoch_start_years": np.asarray(g["epochStartYear"][:], int),
            "start_year": int(g.case_start_year),
            "source_files": str(g.source_files).split(";"),
            "source_sha256": str(g.source_sha256).split(";"),
        }


# ---- The epoch operator: an instant, or the annual mean over the observation's window ----------
#
# How an epoch's modelled velocity is formed. ``instant``: one solve, the seed of the interval's
# last live step, compared at the epoch's declared model instant (`epochOffsetYears`); the default.
# ``annual_mean``: the time-weighted mean of the modelled surface velocity over the window the
# observation covers (`epoch_windows`), from the per-step `observe` hook (`model.forward`'s per-slot
# output: slot k's velocity is the one solved at step k's START and in force over the step),
# `window_mean`. Why: the observations are annual mosaics, and on a front cycling at MALI's
# floating-margin demotion threshold (`mpas_li_mask.F:396-420`) one instant catches the cycle's
# phase.
EPOCH_OPERATORS: tuple[str, ...] = ("instant", "annual_mean")
#: The annual window opens on 1 July: day 181 of a 365-day year (the model's noleap calendar,
#: `SECONDS_PER_YEAR`). An annual velocity mosaic labelled by its year pair (Y, Y+1) covers 1 July Y
#: to 30 June Y+1 by its own coverage metadata, and an epoch labelled Y is assigned that window by
#: the same convention: a declaration where a series file carries no coverage attributes of its own.
ANNUAL_WINDOW_OPEN_DAY: int = 181
ANNUAL_WINDOW_DAYS: int = 365


def epoch_windows(epoch_start_years: "ArrayLike", case_start_year: int) -> np.ndarray:
    """``(n_epochs, 2)`` observation windows ``[open, close)`` in model years from the case's start.

    The epoch labelled Y covers 1 July Y to 30 June Y+1 inclusive, i.e.
    ``[Y − start + 181/365, Y − start + 1 + 181/365)``.

    Args:
        epoch_start_years: Each epoch's start year.
        case_start_year: The case's start year.

    Returns:
        The windows, ``(n_epochs, 2)``.
    """
    y = np.asarray(epoch_start_years, dtype=float) - float(case_start_year)
    open_ = y + ANNUAL_WINDOW_OPEN_DAY / ANNUAL_WINDOW_DAYS
    return np.stack([open_, open_ + 1.0], axis=1)


def _window_weights(
    t_ends: "np.ndarray | jax.Array",
    dts: "np.ndarray | jax.Array",
    live: "np.ndarray",
    windows: "np.ndarray | None",
) -> "jax.Array":
    """``(n_epochs, n_slots)`` time weights.

    Slot k (live, covering ``[t_k − dt_k, t_k]``) weighs the length of its overlap with each window,
    in years. Traced (jnp).

    Args:
        t_ends: Each padded slot's end time [yr].
        dts: Each padded slot's step [yr].
        live: Whether each padded slot took a step.
        windows: Each epoch's window ``[open, close)`` in model years.

    Returns:
        The time weights, ``(n_epochs, n_slots)``.
    """
    t_ends, dts = jnp.asarray(t_ends), jnp.asarray(dts)
    lo, hi = (t_ends - dts)[None, :], t_ends[None, :]
    w = jnp.asarray(windows)
    a, b = w[:, 0:1], w[:, 1:2]
    overlap = jnp.clip(jnp.minimum(hi, b) - jnp.maximum(lo, a), 0.0, None)
    return jnp.where(jnp.asarray(live)[None, :], overlap, 0.0)


def window_mean(
    observed: "jax.Array",
    t_ends: "np.ndarray",
    dts: "np.ndarray",
    live: "np.ndarray",
    windows: "np.ndarray | None",
) -> "jax.Array":
    """The time-weighted mean of the per-slot observable over each window.

    The annual-mean operator (`EPOCH_OPERATORS`): ``(n_epochs, ...)`` — for each window, the
    time-weighted mean of the per-slot ``observed`` ``(n_slots, ...)``,
    ``Σ_k w_ek u_k / Σ_k w_ek`` with `_window_weights`. Traced and differentiable in
    ``observed``; a window the run does not cover is the caller's to refuse
    (`window_coverage`), never silently averaged over its covered part.

    Args:
        observed: The per-slot observable.
        t_ends: Each padded slot's end time [yr].
        dts: Each padded slot's step [yr].
        live: Whether each padded slot took a step.
        windows: Each epoch's window ``[open, close)`` in model years.

    Returns:
        The observable's mean over each window.
    """
    w = _window_weights(t_ends, dts, live, windows)
    obs = jnp.asarray(observed)
    num = jnp.tensordot(w, obs, axes=([1], [0]))
    den = jnp.sum(w, axis=1).reshape((-1,) + (1,) * (obs.ndim - 1))
    return num / den


def window_coverage(
    t_ends: "ArrayLike", dts: "np.ndarray", live: "np.ndarray", windows: "np.ndarray | None"
) -> np.ndarray:
    """``(n_epochs,)`` the fraction of each window the run's live steps cover.

    1.0 exactly when the run spans it (host, numpy). The driver refuses any other value.

    Args:
        t_ends: Each padded slot's end time [yr].
        dts: Each padded slot's step [yr].
        live: Whether each padded slot took a step.
        windows: Each epoch's window ``[open, close)`` in model years.

    Returns:
        The fraction of each window the live steps cover.
    """
    w = np.asarray(_window_weights(np.asarray(t_ends), np.asarray(dts), np.asarray(live), windows))
    span = np.asarray(windows)[:, 1] - np.asarray(windows)[:, 0]
    return w.sum(axis=1) / span


# ---- The velocity support: an observation counts where the scored walk has dynamic ice ---------
#
# Which (cell or pixel, epoch) a velocity term observes. ``dynamic`` (the default): an observation
# counts only where every model cell its read touches is dynamic ICE (`dynamic_ice`, MALI's bit) at
# the state that epoch's velocity was solved on, in the walk being scored. It is per state: read off
# the states the evaluation computes anyway, it moves with the controls. A cell outside the dynamic
# ice can still carry a velocity (an FE node beside dynamic ice), and a dynamic cell can read
# exactly 0, so "the model carries a velocity" is not the dynamic bit and the bit is carried
# explicitly, as the observable's support channel (`with_support`). ``unmasked``: each term's domain
# without the bit, clause 4's (observed and the model carries a velocity,
# `problem.SurfaceVelocityProblem.domain`).
VELOCITY_SUPPORTS: tuple[str, ...] = ("dynamic", "unmasked")
#: the observable's support channel, ``uv[..., 2]``: the epoch's dynamic bit at the cell as 0.0 /
#: 1.0, carrying no derivative; ``uv[..., 0]`` / ``uv[..., 1]`` are the velocity as before
SUPPORT_CHANNEL: int = 2


def dynamic_ice(
    h: "jax.Array", config: "Config", adj: "MaskAdjacency", bed: "jax.Array"
) -> "jax.Array":
    """MALI's dynamic-ICE bit on a thickness, traced.

    `extent.dynamic_fraction` at width None (`mali_masks`' two-stage boolean: ``h > H_dyn`` and not
    the floating-margin demotion, `mpas_li_mask.F:396-420`) under the case's own front rule
    (``config.fed_tip_rule``). ``adj`` / ``bed`` are the grid's (`extent.load_mask_adjacency`,
    `bed_topography_from_grid`).

    Args:
        h: The ice thickness per cell [m].
        config: The case's configuration.
        adj: The mesh's mask adjacency.
        bed: The bed elevation per cell [m].

    Returns:
        The dynamic-ice bit per cell.
    """
    from jaxmali.parameterizations.extent import dynamic_fraction

    return (
        dynamic_fraction(
            h,
            dynamic_thickness=config.dynamic_thickness,
            adj=adj,
            bed_topography=bed,
            rho_ice=config.rho_ice,
            rho_ocean=config.rho_ocean,
            sea_level=config.sea_level,
            fed_tip=config.fed_tip_rule == "ceiling",
        )
        > 0.5
    )


def epoch_support(
    initial: "ArrayLike",
    post: "np.ndarray | jax.Array",
    live: "np.ndarray",
    *,
    n_intervals: int,
    step_capacity: int,
    offsets: list,
    windows: "ArrayLike | None" = None,
    t_ends: "np.ndarray | None" = None,
    dts: "np.ndarray | None" = None,
) -> "jax.Array":
    """``(n_epochs, n_cells)`` bool, traced.

    The dynamic bit at the state each epoch's modelled velocity was solved on. ``initial`` is the
    start state's bit, ``post`` ``(n_slots, n_cells)`` each slot's post-step bit (`model.run`'s
    per-slot ``observe``). Slot k's head solve runs on the state the scan carries into slot k: the
    previous slot's post-step state, which a dead slot holds unchanged (`model.py`'s scan), or the
    start state for slot 0, so the per-slot solve states are ``post`` shifted by one slot.

    * the ``instant`` operator: offset 0 reads slot 0's velocity (solved on the start state); offset
      ``o`` the interval close's, solved at the head of interval ``o − 1``'s last live slot;
    * the ``annual_mean`` operator (``windows`` given, with ``t_ends`` / ``dts``): the epoch reads
      every slot its window overlaps by more than `SLIVER` (any positive overlap would let a window
      bound one representation sliver past a step end read the neighbouring slot), so a cell is
      dynamic for it only where it is dynamic at the start state of every one of them.

    Args:
        initial: The start state's dynamic bit.
        post: Each slot's post-step dynamic bit.
        live: Whether each padded slot took a step.
        n_intervals: The forcing intervals.
        step_capacity: The slots per interval.
        offsets: Each epoch's interval offset.
        windows: Each epoch's window ``[open, close)`` in model years, or None to read each epoch at
            its offset.
        t_ends: Each padded slot's end time [yr].
        dts: Each padded slot's step [yr].

    Returns:
        Each epoch's dynamic bit, ``(n_epochs, n_cells)``.
    """
    post = jnp.asarray(post, dtype=bool)
    solved = jnp.concatenate([jnp.asarray(initial, dtype=bool)[None], post[:-1]], axis=0)
    if windows is not None:
        reads = _read_states(
            windows, _slot_knots(cast("np.ndarray", t_ends), live), starts_only=True
        )[:, :-1]
        hit = jnp.tensordot(reads.astype(jnp.float32), (~solved).astype(jnp.float32), axes=1)
        return hit == 0.0
    n_live = jnp.sum(jnp.reshape(jnp.asarray(live), (n_intervals, step_capacity)), axis=1)
    rows = []
    for o in offsets:
        o = int(o)
        rows.append(solved[0] if o == 0 else solved[(o - 1) * step_capacity + n_live[o - 1] - 1])
    return jnp.stack(rows)


def with_support(uv: "jax.Array", dynamic: "jax.Array") -> "jax.Array":
    """The observable with its support channel.

    The observable with its support channel (`SUPPORT_CHANNEL`): ``(..., n_cells, 3)`` — the
    velocity ``uv`` ``(..., n_cells, 2)`` and the dynamic bit ``dynamic`` ``(..., n_cells)`` as 0.0
    / 1.0. The bit is a mask, so it carries no derivative (`jax.lax.stop_gradient`): its tangent is
    zero and a cotangent on it is discarded.

    Args:
        uv: The surface velocity, ``(..., n_cells, 2)``.
        dynamic: The dynamic bit, ``(..., n_cells)``.

    Returns:
        The velocity with the bit as its third channel.
    """
    import jax

    uv = jnp.asarray(uv)
    bit = jax.lax.stop_gradient(jnp.asarray(dynamic).astype(uv.dtype))
    return jnp.concatenate([uv, bit[..., None]], axis=-1)


def observed_support(uv: "ArrayLike") -> "jax.Array":
    """The observable's dynamic bit, bool ``(..., n_cells)``.

    An observable built without the channel raises: the default operator reads it, and a silent
    fallback to another domain is how a scored set changes unnoticed.

    Args:
        uv: The surface velocity per cell, ``(..., n_cells, 2)``, with or without its support.

    Returns:
        The dynamic bit, ``(..., n_cells)``.

    Raises:
        ValueError: If the observable carries no support channel.
    """
    if jnp.shape(uv)[-1] != SUPPORT_CHANNEL + 1:
        raise ValueError(
            f"the observable is {jnp.shape(uv)}: it carries no support channel — the "
            "`velocity_support = dynamic` operator reads the scored walk's dynamic bit, built by "
            "`observations.with_support` (or select `unmasked`, the operator without it)"
        )
    return jnp.asarray(uv)[..., SUPPORT_CHANNEL] > 0.5


# ---- The surface-elevation observations ----------------------------------------------------
#
# the file a case's surface-elevation epochs are staged into, beside the case's own grid and its
# `VELOCITY_EPOCHS_FILE`
SURFACE_EPOCHS_FILE = "surface_epochs.nc"


def surface_elevation_epochs_from_case(case_dir: str) -> dict:
    """The surface-elevation epochs a transient surface term reads from a case.

    The observation set a transient eq.-6 surface term reduces over, read off
    ``<case>/surface_epochs.nc`` (`SURFACE_EPOCHS_FILE`): on the MESH, staged once, for the velocity
    epochs' reason (`surface_velocity_epochs_from_case`).

    Returns ``{ds_obs, err_s, valid}`` of shape ``(n_epochs, n_cells)``: the observed
    surface-elevation change since the case start, its error and where it exists, plus
    ``offset_years`` (the model instant each epoch is compared at, whole years from the case's
    start), ``epoch_years``, ``start_year`` and the sources' names and sha256. Which cells the
    misfit scores stays the caller's, as for the velocity.

    Args:
        case_dir: The case's directory.

    Returns:
        The observed surface change, its error and the valid bit per epoch, by name.

    Raises:
        FileNotFoundError: If the case has no surface epochs staged.
        NotImplementedError: If the epochs file lacks a field the term reads.
    """
    import os

    from netCDF4 import Dataset

    path = os.path.join(case_dir, SURFACE_EPOCHS_FILE)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} does not exist — stage the case's surface epochs before the run"
        )
    with Dataset(path) as g:
        missing = [
            n
            for n in (
                "observedSurfaceElevationChange",
                "observedSurfaceElevationChangeError",
                "observedSurfaceElevationValid",
                "epochOffsetYears",
            )
            if n not in g.variables
        ]
        if missing:
            raise NotImplementedError(
                f"{path} carries no {missing}. The surface term is error-weighted and each epoch "
                "is compared at a DECLARED model instant"
            )
        return {
            "ds_obs": np.asarray(g["observedSurfaceElevationChange"][:], float),
            "err_s": np.asarray(g["observedSurfaceElevationChangeError"][:], float),
            "valid": np.asarray(g["observedSurfaceElevationValid"][:], float) > 0.5,
            "offset_years": np.asarray(g["epochOffsetYears"][:], int),
            "epoch_years": np.asarray(g["epochYear"][:], int),
            "start_year": int(g.case_start_year),
            "source_files": str(g.source_files).split(";"),
            "source_sha256": str(g.source_sha256).split(";"),
        }


def surface_elevation_change(
    thickness: "ArrayLike",
    thickness0: "ArrayLike",
    bed_topography: "np.ndarray | jax.Array",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
) -> "jax.Array":
    """The surface observation operator.

    The change of MALI's upper surface since the case start, ``s(H) − s(H₀)`` with
    ``s = lowerSurface + H`` (`mpas_li_advection.F:834`) and the lower surface MALI's (`:821-825`,
    `extent.lower_surface`): the bed where grounded, flotation depth afloat. Over a fixed bed a
    grounded cell's change is its thickness change; a floating cell's is ``(1 − ρi/ρw)`` of it.
    Continuous in ``H`` across flotation (MALI's floating test is ``<=``), traced and
    differentiable. ``thickness0`` is the case's initial state, not a control, so the operator
    compares the change the data observe (the staged ``ds``).

    Args:
        thickness: The ice thickness per cell [m].
        thickness0: The reference ice thickness per cell [m].
        bed_topography: The bed elevation per cell [m].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        The upper surface's change per cell [m].
    """
    from jaxmali.parameterizations.extent import lower_surface

    def upper(h: "ArrayLike") -> "jax.Array":
        h = jnp.asarray(h)
        return (
            lower_surface(
                h, bed_topography, rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level
            )
            + h
        )

    return upper(thickness) - upper(thickness0)


def column_rate_factor(
    temperature: np.ndarray,
    thickness: np.ndarray,
    fractions: np.ndarray,
    *,
    n: float,
    clausius: float,
    rho_ice: float,
    gravity: float,
    melting_t: float,
) -> np.ndarray:
    """The column's Glen rate factor under Albany's temperature-based law [Pa^-n s^-1].

    The one value per column a depth-uniform hardness ``B = A^(-1/n)`` stands for. ``temperature``
    is the grid's ``(nCells, nVertLevels)``, top-first; per layer the rate factor is the solver's
    own law (:func:`rheology.paterson_budd_flow_rate_albany` on
    :func:`rheology.pressure_corrected_temperature_albany` at the layer midpoint's depth ``σ_k H``,
    the deck's coefficient), and the column's is the depth mean of the hardness,
    ``A_col = (Σ_k f_k A_k^(-1/n))^(-n)``, because a depth-uniform ``B`` (the paper's, an SSA
    model's) is a vertically integrated viscosity, ``∫ μ dz ∝ ∫ A^(-1/n) dz``. A uniform temperature
    column returns that layer's rate factor. Ice-free columns are NaN (the caller fills them; no
    value of the law exists there).

    Args:
        temperature: Each layer's temperature per cell [K].
        thickness: The ice thickness per cell [m].
        fractions: The layer thickness fractions.
        n: Glen's exponent.
        clausius: The Clausius-Clapeyron coefficient [K Pa^-1].
        rho_ice: The ice density [kg m^-3].
        gravity: The gravitational acceleration [m s^-2].
        melting_t: The melting temperature [K].

    Returns:
        The column's rate factor per cell [Pa^-n s^-1].
    """
    from jaxmali.parameterizations.rheology import (
        paterson_budd_flow_rate_albany,
        pressure_corrected_temperature_albany,
    )

    f = np.asarray(fractions, float).ravel()
    h = np.asarray(thickness, float)
    sig = np.cumsum(f) - 0.5 * f  # layer midpoints, top-first
    t_star = pressure_corrected_temperature_albany(
        cast("Any", np.asarray(temperature, float)),
        cast("Any", h[:, None] * sig[None, :] / 1000.0),  # depth [km]
        clausius=clausius,
        rho_ice=rho_ice,
        gravity=gravity,
        melting_t=melting_t,
    )
    a_k = np.asarray(paterson_budd_flow_rate_albany(t_star), float)
    col = np.sum(f[None, :] * a_k ** (-1.0 / n), axis=1) ** (-n)
    return np.where(h > 0.0, col, np.nan)


def nearest_fill(xy: np.ndarray, values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """``values`` where ``valid``, else the nearest valid cell's value (planar ``xy``).

    The conversion's fill rule: a rule, not a parameter.

    Args:
        xy: The cells' planar coordinates, ``(n_cells, 2)`` [m].
        values: The values per cell.
        valid: Where the values hold.

    Returns:
        The filled values.

    Raises:
        ValueError: If no cell is valid.
    """
    from scipy.spatial import cKDTree

    v = np.asarray(values, float)
    ok = np.asarray(valid, bool)
    if not ok.any():
        raise ValueError("nearest_fill: no valid cell to fill from")
    _, j = cKDTree(np.asarray(xy, float)[ok]).query(np.asarray(xy, float)[~ok])
    out = v.copy()
    out[~ok] = v[ok][j]
    return out


def conversion_effective_pressure(
    law: dict, thickness: np.ndarray, bed: np.ndarray, xy: np.ndarray
) -> "float | np.ndarray":
    """The effective pressure the prior's conversion reads, in Albany's kPa.

    `uniform_prior_controls` carries the paper's β² into the case's law by matching the basal stress
    at the cell's observed speed, and the case's law is Albany's ``τ_b = μ N |u|^p``. So the match
    reads the N the FO evaluates for the case's deck (``law`` is
    `solver.fo.assembly.grid_params`'s):

    * ``constant`` and ``field``: the deck's N, ``law["n_eff_const"]``, a scalar: the FO installs
      that one number (`assembly.n_eff_constant`). It is 1 kPa on every staged deck, where the
      conversion is the old one bitwise (``x / 1.0`` and ``x * 1.0`` are exact);
    * ``hydrostatic``: Albany's ``N = g max(ρ_i H − max(−ρ_w b, 0), 0)`` at the case's start
      (``thickness``, ``bed`` per cell, m), the law the FO evaluates
      (`hydrology.hydrostatic_effective_pressure` at MALI's gravity), in kPa. Where it is 0 (afloat,
      or at flotation) the basal stress carries no μ, so the cell takes the nearest cell's N where
      it is positive (`nearest_fill`, the conversion's fill rule: a rule, not a parameter). The
      conversion is fixed per case (the start's N), never the walk's: it defines the control's
      variable, and a state-dependent one would couple the friction to the thickness control.

    Args:
        law: The deck's friction law.
        thickness: The ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        xy: The cells' planar coordinates, ``(n_cells, 2)`` [m].

    Returns:
        The effective pressure [kPa]: a constant, or per cell.

    Raises:
        ValueError: If the law's effective pressure has no conversion.
    """
    kind = law["n_eff_type"]
    if kind in ("constant", "field"):
        return float(law["n_eff_const"])
    if kind != "hydrostatic":
        raise ValueError(
            f"conversion_effective_pressure: no conversion for effective pressure {kind!r}"
        )
    from jaxmali.core.constants import GRAVITY
    from jaxmali.parameterizations.hydrology import hydrostatic_effective_pressure

    n = (
        np.asarray(
            hydrostatic_effective_pressure(
                np.asarray(thickness, float),
                np.asarray(bed, float),
                rho_ice=float(law["rho_ice"]),
                rho_ocean=float(law["rho_ocean"]),
                gravity=GRAVITY,
            ),
            float,
        )
        / 1000.0
    )
    return nearest_fill(xy, n, n > 0.0)


def uniform_prior_controls(
    a_ref: "float | np.ndarray",
    *,
    power: "float | None" = None,
    speed: "np.ndarray | None" = None,
    effective_pressure: "float | np.ndarray | None" = None,
) -> dict:
    """The deposited **Priors1** of Barnes et al. (2021) in our control variables.

    Returns ``{mu_friction, stiffness_factor, log10_mu, log10_s, beta2, a_prior}`` and, for a call
    with ``power``, ``ua_mu_scale``: the per-cell factor with ``β² = 1000 μ · ua_mu_scale``,
    ``N u^(p − 1/3)``, which carries a friction coefficient back into the paper's law. Scalars,
    because Priors1 is spatially uniform, which is a property of the archive and not a
    simplification: ``ISSM_Cprior`` has ``min == max == 19952.6`` and
    ``ISSM_Bprior == 501187``.

    **The uniformity resolves eq. 7's ambiguity outright.** Eq. 7's rendered
    ``|GRAD p_k - p_k,prior|^2`` and the coherent ``|GRAD(p_k - p_k,prior)|^2`` coincide exactly at
    a spatially uniform prior, so the unconfirmed reading cannot affect any run that uses this prior
    in the paper's laws (below: in another model's laws the carried prior is not uniform, and
    `tikhonov`'s coherent reading is what runs, as for ``--prior case``).

    Priors1 is the prior read: the paper's default prior is not in the archive while Priors1 is,
    and Priors1 is shared across all three models.

    The algebra is the controls' two chains evaluated at a constant: ``mu = beta^2 / 1000`` (the
    kPa/Pa boundary) and ``s = (A_ref / A_prior)^(1/3)`` with ``A_prior = (1000 / B)^3``, ``a_ref``
    the case's own ``glensLawA_SI`` converted to Albany's kPa^-3 a^-1.

    **In a model whose laws are not the paper's: production's, the temperature-based rate factor and
    a sliding exponent p = 0.2.** Priors1 is a statement in the paper's laws (``τ_b = β² |u|^(1/3)``
    and a depth-uniform ``B``), and it is carried into another model's by matching the two
    quantities those laws produce: the basal stress at the cell's observed speed and the column's
    integrated hardness. ``mu = (β² / 1000) · speed^(1/3 − power)`` (``speed`` in m/a per cell;
    Albany's ``τ_b = μ N |u|^p`` with the constant 1 kPa N) and ``s = (a_ref / A_prior)^(1/3)`` with
    ``a_ref`` the column's rate factor per cell (:func:`column_rate_factor`, in Albany's kPa^-3
    a^-1). It reduces to the old conversion where the laws match (at ``power = 1/3`` the speed's
    exponent is 0 and ``mu`` is ``β² / 1000``; a uniform ``a_ref`` gives the uniform ``s``), and it
    carries no parameter: the speed is the observation's, the rate factor the staged temperature's
    through the solver's law. Two power laws with different exponents agree at one speed only, so
    the match needs a speed per cell; the observation is the one the data supplies, and any single
    reference speed would be a tuned number. The ×3 regularization identity
    (`regularization.CONTROL_GAMMA_SCALE`) holds unchanged: the conversion is
    ``log10 x = c(cell) − (1/3) log10 y`` with the paper's m = 3 and Glen's n = 3, and ``c(cell)``
    cancels in every deviation from a prior converted by the same rule. ``power=None`` is the old
    call exactly (scalars).

    **The effective pressure.** The match is ``1000 μ N u^p = β² u^(1/3)`` with ``N`` the case's own
    (`conversion_effective_pressure`, kPa): ``effective_pressure=None`` is Albany's constant 1 kPa,
    the form above, and so is ``1.0``, bitwise. Under Albany's hydrostatic N it is the cell's N at
    the case's start, so the converted μ and the β² the regularizer reads keep the start's basal
    drag at the observed speed. The paper's own laws (``power=None``) carry the constant 1 kPa only,
    and any other N is refused there.

    Args:
        a_ref: The reference rate factor, a constant or per cell.
        power: The sliding exponent, or None for the paper's 1/3.
        speed: The observed speed per cell, or None.
        effective_pressure: The effective pressure [kPa], or None.

    Returns:
        The prior's controls and their fields, by name.

    Raises:
        ValueError: If ``a_ref``, ``speed`` or the effective pressure is not finite and positive,
            another exponent is given without ``speed``, or the paper's laws are given another
            effective pressure.
    """
    beta2, b_prior = 19952.6, 501187.0  # Pa m^-1/3 a^1/3 ; Pa a^1/3
    mu: float | np.ndarray = beta2 / 1000.0
    a_prior = (1000.0 / b_prior) ** 3
    if power is not None:
        a = np.asarray(a_ref, float)
        if not np.all(np.isfinite(a)) or np.any(a <= 0.0):
            raise ValueError(
                "uniform_prior_controls: a_ref must be finite and positive on every cell"
            )
        s_cell = (a / a_prior) ** (1.0 / 3.0)
        if float(power) != 1.0 / 3.0:
            if speed is None:
                raise ValueError(
                    f"uniform_prior_controls: a sliding exponent {power!r} != 1/3 needs the "
                    "observed speed to carry the paper's β² into it"
                )
            u = np.asarray(speed, float)
            if not np.all(np.isfinite(u)) or np.any(u <= 0.0):
                raise ValueError("uniform_prior_controls: speed must be finite and positive")
            mu = mu * u ** (1.0 / 3.0 - float(power))
            scale: np.ndarray | float = u ** (float(power) - 1.0 / 3.0)
        else:
            scale = 1.0
        if effective_pressure is not None:
            nk = np.asarray(effective_pressure, float)
            if not np.all(np.isfinite(nk)) or np.any(nk <= 0.0):
                raise ValueError(
                    "uniform_prior_controls: the effective pressure must be finite and positive "
                    "(kPa)"
                )
            mu = mu / nk
            scale = scale * nk
        return {
            "mu_friction": mu,
            "stiffness_factor": s_cell,
            "log10_mu": np.log10(mu),
            "log10_s": np.log10(s_cell),
            "beta2": beta2,
            "a_prior": a_prior,
            "ua_mu_scale": scale,
        }
    if effective_pressure is not None and np.any(np.asarray(effective_pressure, float) != 1.0):
        raise ValueError(
            "uniform_prior_controls: the paper's laws (power=None) carry Albany's constant 1 "
            "kPa; another effective pressure needs power="
        )
    s = (float(a_ref) / a_prior) ** (1.0 / 3.0)
    return {
        "mu_friction": mu,
        "stiffness_factor": s,
        "log10_mu": float(np.log10(mu)),
        "log10_s": float(np.log10(s)),
        "beta2": beta2,
        "a_prior": a_prior,
    }


#: the shortest overlap a window reads a step by, and the tolerance of every window-bound
#: comparison [yr] (~0.03 s). The bound it sits ABOVE: a window bound staged as a decimal year
#: (``Y + k/12``, ``Y + k/4``, ``Y + k/365``) is the nearest double to it, off by at most half an
#: ulp of the year — measured exactly over Y = 1995 … 2300, at most 2.16e-13 yr (half an ulp of
#: 4096 is 4.5e-13) — and a step end ``t ≤ 32`` yr by at most 3.6e-15; so a representation sliver
#: is ≤ 2.2e-13, 4,600x below this. A genuine overlap shorter than it would need a window bound
#: within 0.03 s of a step end without coinciding with it, which whole-second steps and
#: day-resolution product windows do not produce (`test_set_operators.py` holds the measured bound)
SLIVER = 1e-9


def _set_windows(obs: "ObservationSet") -> np.ndarray:
    """``(n_epochs, 2)`` a set's windows in model years from its case start.

    Args:
        obs: The observation set.

    Returns:
        The set's windows, ``(n_epochs, 2)``.
    """
    cs = float(obs.case_start_year)
    return np.asarray([[e.start - cs, e.end - cs] for e in obs.epochs], float)


def start_masks(
    h0: "ArrayLike", bed: "np.ndarray", config: "Config", calving_mask: "ArrayLike | None" = None
) -> dict:
    """``{"iced", "grounded", "reach"}`` ``(n_cells,)`` bool at the case start.

    The one definition the cost, the scorer and the innovation statistics cut footprints by: iced
    ``H0 > 0``; floating where ``ρi H0 ≤ ρw (z_sl − b)`` (`mpas_li_mask.F`'s ``<=``), grounded the
    iced rest; ``reach`` the cells the ice can reach: the iced cells under the calving-front
    restore, and with the restore off and the calving mask on (``config.apply_calving_mask``;
    ``calving_mask``, `front.calving_mask_from_grid`, required then) the marine cells it leaves open
    besides.

    Args:
        h0: The start's ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        config: The case's configuration.
        calving_mask: The calving mask, or None.

    Returns:
        The iced, grounded and reach bits per cell, by name.

    Raises:
        ValueError: If ``calving_mask`` is None.
    """
    h = np.asarray(h0, float)
    b = np.asarray(bed, float)
    iced = h > 0.0
    floating = iced & (config.rho_ice * h <= config.rho_ocean * (config.sea_level - b))
    reach = iced.copy()
    if config.apply_calving_mask and not config.restore_calving_front:
        if calving_mask is None:
            raise ValueError("the calving mask is the front line here: start_masks needs it")
        reach |= (b < config.sea_level) & (np.asarray(calving_mask) < 1)
    return {"iced": iced, "grounded": iced & ~floating, "reach": reach}


def _footprint_mean(footprint: "Footprint", field: "jax.Array") -> "jax.Array":
    """The area-weighted mean of a cell field over each superobbed value's footprint.

    ``(..., n_values)``, traced: a superobbed set's model values: the area-weighted mean of a
    cell field ``(..., n_cells)`` over each value's footprint (`data.grids.Footprint`); ``None`` (a
    set sampled at cell centres) returns ``field``. Linear, so its derivative is the same gather and
    its transpose the scatter.

    Args:
        footprint: The set's footprints over the cells.
        field: The cell field.

    Returns:
        Its mean over each value's footprint.
    """
    if footprint is None:
        return field
    import jax

    f = jnp.asarray(field)
    g = f[..., np.asarray(footprint.cell)] * jnp.asarray(footprint.weight)
    s = jax.ops.segment_sum(
        jnp.moveaxis(g, -1, 0), jnp.asarray(footprint.row), num_segments=footprint.n_values
    )
    return jnp.moveaxis(s, 0, -1)


def set_split(
    obs: "ObservationSet",
    *,
    calibration: tuple = (2005.0, 2015.0),
    held_out: tuple = (2015.0, 2026.0),
    run_end: "float | None" = None,
) -> np.ndarray:
    """Each epoch's split: calibration or validation.

    ``(n_epochs,)`` str: ``calibration`` when the epoch's window lies inside the calibration span
    (a window ``[start, end)`` ending at its close included, an instant at its close not: the close
    is the held-out period's t0, and the calibration's data runs up to it); ``held_out`` when it
    lies inside the held-out span or straddles the boundary (it carries time the calibration never
    fitted); ``outside`` when it reaches beyond both. ``run_end``: the calibration run reaches past
    the span's close to ``run_end``, so an epoch that starts inside the span and ends by ``run_end``
    holds calibration time the run covers, and is ``calibration``.

    Args:
        obs: The observation set.
        calibration: The calibration span [yr].
        held_out: The held-out span [yr].
        run_end: The run's end [yr], where it outlasts the span, or None.

    Returns:
        Each epoch's split, ``calibration``, ``held_out`` or another.
    """
    out = []
    for e in obs.epochs:
        a, b = e.start, e.end
        inside = a >= calibration[0] - SLIVER and b <= calibration[1] + SLIVER
        if inside and b - a <= SLIVER and a >= calibration[1] - SLIVER:
            inside = False  # an instant at the close is the held-out period's t0
        if run_end is not None and a >= calibration[0] - SLIVER and a < calibration[1] - SLIVER:
            inside = inside or b <= float(run_end) + SLIVER
        if inside:
            out.append("calibration")
        elif a >= calibration[0] - SLIVER and b <= held_out[1] + SLIVER:
            out.append("held_out")
        else:
            out.append("outside")
    return np.asarray(out)


#: a staged set whose ``source["role"]`` is this is a guard, a set observed at weight 0. REFUSED: an
#: observation set is in a cost with its weight, or it is not in the cost (`cell_sets`,
#: `_scale_entry`)
GUARD_ROLE = "guard"


#: The epoch weight. ``entry`` (the default): every entry weighs 1: a set weighs only through its
#: error covariance R at its own aggregation period, and a time factor outside R is not part of the
#: cost. ``year_fraction`` (selectable): an entry weighs the fraction of a year its epoch stands
#: for, at most 1 (`_epoch_year_fraction`).
EPOCH_WEIGHTS: tuple[str, ...] = ("entry", "year_fraction")


def _epoch_year_fraction(windows: "ArrayLike") -> np.ndarray:
    """``(n_epochs,)`` the fraction of a year each epoch stands for, at most 1.

    Its window's span [yr]; an instant's (span 0) is the set's epoch spacing (the median step
    between its epochs); a set's lone instant (a snapshot) weighs 1.

    Args:
        windows: Each epoch's window ``[open, close)`` in model years.

    Returns:
        Each epoch's year fraction, at most 1.
    """
    w = np.asarray(windows, float)
    span = w[:, 1] - w[:, 0]
    if (span <= SLIVER).any() and w.shape[0] > 1:
        step = float(np.median(np.diff(np.sort(w[:, 0]))))
        span = np.where(span > SLIVER, span, step)
    return np.where(span > SLIVER, np.minimum(span, 1.0), 1.0)


@dataclasses.dataclass(frozen=True)
class CellSetTerm:
    """One staged set as a cost term, static.

    Its calibration epochs' ``windows`` ``(n_epochs, 2)`` [model years from the case start], ``y``
    ``(n_comp, n_epochs, n_values)``, ``keep`` the entries that enter, ``w`` the keep mask, and
    ``precision``, the dense precision over the entries flattened ``(n_comp, n_epochs, n_values)``
    in C order: the misfit is ``rᵀ P r`` (`set_term_quadratic`). ``footprint`` (a
    `data.grids.Footprint`) the cells each value integrates; ``mass`` the operator's inputs
    (`_set_term_observable`) and the covariance the precision came from (`_joint_discharge_terms`).
    """

    name: str
    cls: str
    quantity: str
    correlation: str
    windows: np.ndarray
    y: np.ndarray
    w: np.ndarray
    keep: np.ndarray
    labels: tuple
    operator: str = ""
    footprint: Any = None
    #: which ice a value needs at the states it reads
    support: str = "ice"
    mass: Any = None
    precision: Any = None


def _read_staged_set(path: str) -> "ObservationSet":
    """Read one staged observation set with its errors.

    One staged set (``<targets>/obs_<name>.nc``, `data.observations.read`), its errors the
    set's own. A measured error structure staged beside it (`ERROR_STRUCTURE_FILE`) is refused.

    Args:
        path: The staged set's file.

    Returns:
        The observation set.

    Raises:
        ValueError: If a measured error structure is staged beside it.
    """
    from jaxmali.data.observations import read

    es = os.path.join(os.path.dirname(path), ERROR_STRUCTURE_FILE)
    if os.path.exists(es):
        raise ValueError(f"{es}: a measured error structure beside the staged sets is not read")
    return read(path)


def read_staged_sets(targets: str) -> dict:
    """Every set staged in ``targets`` (``obs_<name>.nc``), by name (`_read_staged_set`).

    Args:
        targets: The directory of staged sets.

    Returns:
        The observation sets, by name.
    """
    return {
        f[len("obs_") : -len(".nc")]: _read_staged_set(os.path.join(targets, f))
        for f in sorted(os.listdir(targets))
        if f.startswith("obs_") and f.endswith(".nc")
    }


def _scale_entry(sigma_scale: "dict | None", name: str) -> tuple:
    """One set's entry in a ``sigma_scale`` map, as ``(s, value_weight)``.

    A number is ``s`` with no value weight. ``{"scale": s, "value_weight": [one factor per value]}``
    is ``s`` with a weight per value, which multiplies the value's error weighting at every epoch,
    every error left at its measured value. Absent: ``(1.0, None)``.

    Args:
        sigma_scale: Each set's error scale and value weights, by name, or None.
        name: The set's name.

    Returns:
        The set's scale and value weights.

    Raises:
        ValueError: If the entry reads other keys, or weighs the set to zero or below.
    """
    e = (sigma_scale or {}).get(name, 1.0)
    if isinstance(e, dict) and set(e) - {"scale", "value_weight"}:
        raise ValueError(f"{name}: a scale entry reads 'scale' and 'value_weight', not {sorted(e)}")
    s, vw = (
        (float(e), None)
        if not isinstance(e, dict)
        else (float(e.get("scale", 1.0)), e.get("value_weight"))
    )
    vw = None if vw is None else np.asarray(vw, float)
    # a set is in the cost with its weight, or not in the cost: a scale that zeroes its weight (s ∞)
    # or a value weight of 0 is a guard by another name
    if not (np.isfinite(s) and s > 0.0) or (
        vw is not None and not np.all(np.isfinite(vw) & (vw > 0.0))
    ):
        raise ValueError(
            f"{name}: a scale entry weighs the set (s {s}, value weights {vw}); a set at weight 0 "
            "is not in the cost (working rule 9): leave it out of the staged sets"
        )
    return s, vw


def cell_sets(
    sets: dict,
    *,
    calibration: tuple = (2005.0, 2015.0),
    epoch_weight: str = "entry",
    run_end: "float | None" = None,
    sigma_scale: "dict | None" = None,
) -> tuple:
    """The observation sets as cost terms.

    The staged sets (``sets``, by name: `read_staged_sets`) under their joint error covariance, each
    a `CellSetTerm` with a dense precision over its calibration entries (`set_split`, the span
    ``calibration``, ``run_end`` the run's own end when it outlasts the span). The sets are a
    per-region and a per-basin effective-discharge set, entering as `_joint_discharge_terms`' pair;
    a set of another quantity, a third set or a lone one is refused, as is a guard. ``sigma_scale``
    (``{set name: s}``, `_scale_entry`) scales a set's stated error, and ``epoch_weight``
    (`EPOCH_WEIGHTS`) is checked against the entries. Returns ``(terms, census)``: the terms, the
    conditioning basin set first, and per set what entered.

    Args:
        sets: The staged observation sets, by name.
        calibration: The calibration span [yr].
        epoch_weight: How the epochs are weighted: one of ``EPOCH_WEIGHTS``.
        run_end: The run's end [yr], where it outlasts the span, or None.
        sigma_scale: Each set's error scale and value weights, by name, or None.

    Returns:
        The cell-set terms.

    Raises:
        ValueError: If a set is a guard, or the sets are not one per-region and one per-basin
            effective-discharge set.
    """
    guards = sorted(n for n, o in sets.items() if o.source.get("role") == GUARD_ROLE)
    if guards:
        # a set observed at weight 0
        raise ValueError(
            f"{guards}: a guard (a set observed at weight 0) is never in a cost — an observation "
            "set is in a cost with its weight, or it is not in the cost; what a scorer reads from "
            "the walk is the run's own output"
        )
    other = {n: o.quantity for n, o in sets.items() if o.quantity != "effective_discharge"}
    if other:
        raise ValueError(f"{other}: the cost's set terms are effective-discharge sets")
    regions = [n for n, o in sets.items() if "regions" in o.source]
    basins = [n for n, o in sets.items() if "groups" in o.source]
    if len(regions) != 1 or len(basins) != 1 or len(sets) != 2:
        raise ValueError(
            f"the effective-discharge cost: one per-region set {regions} and one per-basin set "
            f"{basins}, of {sorted(sets)}"
        )
    tb, ti = _joint_discharge_terms(
        sets[regions[0]],
        sets[basins[0]],
        calibration=calibration,
        run_end=run_end,
        sigma_scale=sigma_scale,
        epoch_weight=epoch_weight,
    )
    census = {
        t.name: {
            "enters": True,
            "class": t.cls,
            "epochs": list(t.labels),
            "values": int(np.shape(t.y)[-1]),
            "labels": list(t.mass["labels"]),
            "conditioned_on": cond,
            "share": t.mass.get("share"),
            "sigma": [[float(v) for v in row] for row in np.sqrt(t.mass["variance"][0]).tolist()],
        }
        for t, cond in ((tb, None), (ti, tb.name))
    }
    return (tb, ti), census


def _slot_knots(t_ends: "np.ndarray", live: "np.ndarray") -> tuple:
    """A padded scan's slots as knots.

    Slot k spans ``(t0_k, t1_k]`` (``t0`` the previous slot's end, 0 for the first), its state the
    field after it; a dead slot spans nothing.

    Args:
        t_ends: Each padded slot's end time [yr].
        live: Whether each padded slot took a step.

    Returns:
        Each slot's start and end [yr], and its liveness.
    """
    t1 = jnp.asarray(t_ends, dtype=jnp.float64)
    t0 = jnp.concatenate([jnp.zeros(1), t1[:-1]])
    lv = jnp.asarray(live, dtype=bool)
    return t0, t1, lv, jnp.where(lv, t1 - t0, 1.0)


def _instant_weights(s: "ArrayLike", knots: tuple) -> "jax.Array":
    """The linear-in-time weights of the state at each instant over the padded slots.

    ``(n, n_slots + 1)``: the linear-in-time read of the state at each instant ``s`` over the
    padded slots (state 0 the start): the live slot holding it, ``t0 < s <= t1``.

    Args:
        s: The instants [yr].
        knots: The padded slots as knots (``_slot_knots``).

    Returns:
        The weights, ``(n, n_slots + 1)``.
    """
    t0, t1, lv, dt = knots
    s = jnp.asarray(s, dtype=jnp.float64)[:, None]
    hold = lv[None] & (t0[None] < s) & (s <= t1[None])
    phi = (s - t0[None]) / dt[None]
    w = jnp.zeros((s.shape[0], t1.shape[0] + 1))
    w = w.at[:, :-1].add(jnp.where(hold, 1.0 - phi, 0.0)).at[:, 1:].add(jnp.where(hold, phi, 0.0))
    return w.at[:, 0].add(jnp.where(s[:, 0] <= 0.0, 1.0, 0.0))


def _read_states(windows: "ArrayLike", knots: tuple, *, starts_only: bool = False) -> "jax.Array":
    """The states each window reads over the padded slots.

    ``(n, n_slots + 1)`` bool: the states a window reads over the padded slots: both ends of
    every live slot a window overlaps by more than `SLIVER` (``starts_only``: the slot's START
    state, the one its velocity was solved on), an instant on a knot that state alone.

    Args:
        windows: Each epoch's window ``[open, close)`` in model years.
        knots: The padded slots as knots (``_slot_knots``).
        starts_only: Whether only each slot's start state is read.

    Returns:
        The states each window reads, ``(n, n_slots + 1)``.
    """
    t0, t1, lv, _ = knots
    w = jnp.asarray(windows, dtype=jnp.float64)
    a, b = w[:, 0:1], w[:, 1:2]
    hi = jnp.minimum(jnp.maximum(b, a + 2.0 * SLIVER), t1[None])
    seg = lv[None] & (hi - jnp.maximum(a, t0[None]) > SLIVER)
    pad = jnp.zeros((w.shape[0], 1), bool)
    reads = jnp.concatenate([seg, pad], 1)
    if not starts_only:
        reads = reads | jnp.concatenate([pad, seg], 1)
    on = jnp.concatenate([jnp.abs(a) <= SLIVER, lv[None] & (jnp.abs(t1[None] - a) <= SLIVER)], 1)
    return jnp.where((b <= a) & on.any(axis=1, keepdims=True), on, reads)


def _set_term_observable(
    term: CellSetTerm,
    *,
    t_ends: "np.ndarray",
    live: "np.ndarray",
    dynamic0: "ArrayLike | None",
    dynamic: "jax.Array",
    dts: "np.ndarray | None" = None,
    h0: "ArrayLike | None" = None,
    h: "ArrayLike | None" = None,
    uv: "jax.Array | None" = None,
    bed: "np.ndarray | None" = None,
    config: "Config | None" = None,
    smb: "ArrayLike | None" = None,
) -> "jax.Array":
    """One cell-set term's model values from the walk being scored.

    ``(n_comp + 1, n_epochs, n_values)``, traced: ONE `CellSetTerm`'s model values from the walk
    being scored, over a padded scan's slots (``t_ends`` / ``live`` / ``dts`` its own; ``h``
    ``(n_slots, n_cells)`` the thickness after each slot, ``smb`` each slot's applied balance), and,
    as the last row, its support (0.0 / 1.0, no derivative): the term's ``keep`` where the walk
    covers the window. Each value is a region's or basin's effective discharge over its window
    (`effective_discharge`), on the set's frame (`_frame_book`, `_frame_time`), through its time
    operator (`_time_operator`) and offset (`_model_offset`) where it declares them. ``dynamic0``,
    ``dynamic`` and ``uv`` are the walk's, read by no effective-discharge value.

    Args:
        term: The cell-set term.
        t_ends: Each padded slot's end time [yr].
        live: Whether each padded slot took a step.
        dynamic0: The start state's dynamic bit, or None.
        dynamic: Each slot's dynamic bit.
        dts: Each padded slot's step [yr].
        h0: The start's ice thickness per cell [m].
        h: The ice thickness after each slot, ``(n_slots, n_cells)`` [m].
        uv: The surface velocity per cell, ``(..., n_cells, 2)``, with or without its support.
        bed: The bed elevation per cell [m].
        config: The case's configuration.
        smb: Each slot's applied surface mass balance per cell.

    Returns:
        The term's model values and, as the last row, its support.

    Raises:
        ValueError: If the term is not effective discharge, or the walk gives no SMB or thickness.
    """
    import jax

    knots = _slot_knots(t_ends, live)
    w = np.asarray(term.windows, float)
    if term.quantity != "effective_discharge":
        raise ValueError(
            f"{term.name}: the set operator forms effective discharge, not {term.quantity!r}"
        )
    if smb is None or h is None:
        raise ValueError(f"{term.name}: D_eff reads each slot's applied SMB and thickness")
    m = term.mass
    rho = dict(
        rho_ice=cast("Config", config).rho_ice,
        rho_ocean=cast("Config", config).rho_ocean,
        sea_level=cast("Config", config).sea_level,
    )
    walk = dict(t_ends=t_ends, dts=dts, live=live, windows=w, **rho)

    def booked(book: "types.SimpleNamespace") -> "ArrayLike":
        # a frame's cells book no SMB into the value (`_frame_book`)
        return smb if book is None else jnp.asarray(smb) * jnp.asarray(book)

    def framed(
        book: "types.SimpleNamespace", ft: "ArrayLike | None", fp: "Footprint", area: "np.ndarray"
    ) -> "jax.Array":
        v = effective_discharge(
            booked(book),
            cast("ArrayLike", h0),
            h,
            cast("np.ndarray", bed),
            fp,
            area,
            **cast("dict[str, Any]", walk),
        )
        if ft is None:
            return v
        # like for like in time on the frame (`_frame_time`): the frame's booked SMB less F on it
        # stays booked, so the value takes out F on the frame's series
        fs = _grounded_smb(
            jnp.asarray(smb) * (1.0 - jnp.asarray(book)),
            cast("ArrayLike", h0),
            h,
            cast("np.ndarray", bed),
            fp,
            area,
            **cast("dict[str, Any]", walk),
        )
        return v + fs - jnp.tensordot(jnp.asarray(ft), fs, axes=([1], [0]))

    vals = framed(m.get("book"), m.get("frame_time"), term.footprint, m["area"])
    if m.get("time") is not None:
        # like for like in time: the walk's series through the target's own time operator, over
        # the calibration entries
        vals = jnp.tensordot(jnp.asarray(m["time"]), vals, axes=([1], [0]))
    if m.get("offset") is not None:
        # the model side: the walk's D_eff less its booked SMB's departure from the reference on
        # the frame (`_model_offset`)
        vals = vals + jnp.asarray(m["offset"])
    _, t1, lv, _ = knots
    end = jnp.max(jnp.where(lv, t1, 0.0))
    covered = (jnp.asarray(w[:, 0]) >= -SLIVER) & (jnp.asarray(w[:, 1]) <= end + SLIVER)
    sup = jax.lax.stop_gradient((jnp.asarray(term.keep) & covered[:, None]).astype(vals.dtype))
    return jnp.concatenate([vals[None], sup[None]], axis=0)


def _grounded_smb(
    smb: "jax.Array",
    h0: "ArrayLike",
    h: "ArrayLike",
    bed: "np.ndarray",
    footprint: "Footprint",
    area: "np.ndarray",
    *,
    t_ends: "np.ndarray",
    dts: "np.ndarray",
    live: "np.ndarray",
    windows: "np.ndarray",
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
) -> "jax.Array":
    """``(n_epochs, n_values)`` Gt/yr, traced.

    ``(n_epochs, n_values)`` Gt/yr, traced (factored from `effective_discharge`): each value's
    booked grounded SMB over each window, MALI's ``groundedSfcMassBalApplied``
    (`mpas_li_advection.F:1077-1081`): each slot's applied ``smb`` [m/yr of ice] on the cells
    grounded ice at the slot's START (``H > 0`` and not floating) or whose bed is above sea level,
    ``Σ ρ_ice a smb / 1e12`` over the footprint, its window mean by each slot's time in the window
    (`window_mean`). The bit is piecewise constant and carries no derivative. `effective_discharge`
    is this less the VAF change (the budget, an identity of the two operators).

    Args:
        smb: Each slot's applied surface mass balance per cell.
        h0: The start's ice thickness per cell [m].
        h: The ice thickness after each slot, ``(n_slots, n_cells)`` [m].
        bed: The bed elevation per cell [m].
        footprint: The set's footprints over the cells.
        area: The cells' areas [m^2].
        t_ends: Each padded slot's end time [yr].
        dts: Each padded slot's step [yr].
        live: Whether each padded slot took a step.
        windows: Each epoch's window ``[open, close)`` in model years.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        The grounded SMB per epoch and value [Gt yr^-1].
    """
    import jax

    from jaxmali.parameterizations.extent import floating_cells

    rho = dict(rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level)
    hh = jnp.concatenate([jnp.asarray(h0)[None], jnp.asarray(h)], axis=0)
    b = jnp.asarray(bed)
    hs = jax.lax.stop_gradient(hh[:-1])
    grounded = (hs > 0.0) & jnp.logical_not(floating_cells(hs, b, **rho))
    gbit = jax.lax.stop_gradient((grounded | (b > float(sea_level))).astype(hh.dtype))
    s_slot = _footprint_mean(footprint, jnp.asarray(smb) * gbit) * jnp.asarray(area)
    return window_mean(s_slot * (float(rho_ice) / 1e12), t_ends, dts, live, windows)


#: an effective-discharge set whose ``source["observable"]`` is this observed the walk's booked
#: grounded SMB (`_grounded_smb`) as a guard. Refused as a cost term (an SMB is the walk's own book,
#: not an observation of it): `cell_sets`, `_joint_discharge_terms`
BOOKED_SMB = "booked_smb"


def _frame_book(obs: "ObservationSet") -> "np.ndarray | None":
    """The per-cell factor an effective-discharge set's frame puts on the applied SMB.

    ``(n_cells,)`` the per-cell factor on the walk's applied SMB that an effective-discharge
    set's frame (`data.observations.ObservationSet.frame`) implies: 0.0 on the footprint cells whose
    fixed SMB the value was built on, 1.0 elsewhere, so the model's value is its D_eff less its
    booked SMB there; None when the set declares no frame.

    Args:
        obs: The observation set.

    Returns:
        The per-cell factor, or None without a frame.
    """
    if getattr(obs, "frame", None) is None:
        return None
    book = np.ones(int(cast("Footprint", obs.footprint).n_cells))
    book[np.asarray(cast("Footprint", obs.footprint).cell)[np.asarray(obs.frame, bool)]] = 0.0
    return book


#: Like for like in time on a frame: the rules a set's ``source["frame_time"]`` may name
#: (`_frame_time`)
FRAME_TIME_RULES = ("window_mean",)


def _frame_time(obs: "ObservationSet", k: "np.ndarray") -> "np.ndarray | None":
    """Like for like in time on a frame.

    ``(ne, ne)`` over a framed set's entries ``k``, the part of the frame's booked SMB its model
    value takes out, as an operator ``F`` on the walk's per-entry series (`_set_term_observable`:
    the value is the walk's D_eff less ``F`` on the frame's booked SMB). None, the default, is the
    identity: each entry takes out its own year's booked SMB (`_frame_book` alone).
    ``source["frame_time"]`` rule ``window_mean`` takes out the walk's mean over the entries it was
    built for, for values a product holds at a balance with no year-to-year content (balance-only
    values, D = G in every year): a walk whose discharge there is flat at its window-mean booked SMB
    reads zero, its year-to-year SMB staying booked as SMB, and the window mean of the residual is
    the identity's. Refused on a set with no frame, on an unknown rule, or on any entry set other
    than the one it names by label.

    Args:
        obs: The observation set.
        k: The set's entries.

    Returns:
        The frame's time operator, or None for the identity.

    Raises:
        ValueError: If the set has no frame, its rule is unknown, or its operator is built on other
            entries.
    """
    t = obs.source.get("frame_time")
    if t is None:
        return None
    if getattr(obs, "frame", None) is None:
        raise ValueError(f"{obs.name}: a frame time operator acts on a frame's booked SMB")
    if t.get("rule") not in FRAME_TIME_RULES:
        raise ValueError(f"{obs.name}: frame time rule {t.get('rule')!r} not in {FRAME_TIME_RULES}")
    labels = [obs.epochs[i].label for i in k]
    if list(t["epochs"]) != labels:
        raise ValueError(
            f"{obs.name}: its frame time operator is built on {t['epochs']}, the entries are "
            f"{labels}"
        )
    n = len(labels)
    return np.full((n, n), 1.0 / n)


def _region_vaf(
    h: "jax.Array",
    bed: "np.ndarray",
    footprint: "Footprint",
    area: "np.ndarray",
    *,
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
) -> "jax.Array":
    """Each value's mass above flotation over its footprint's cells [Gt].

    ``(..., n_values)`` Gt: each value's mass ABOVE flotation over its footprint's cells (the
    reader the cost and its scorers share), ``Σ ρ_ice a_c max(H_c − H_f,c, 0) / 1e12`` with
    ``H_f = max(0, (z_sl − b) ρ_ocean / ρ_ice)``: the regional VAF, written as the footprint's
    area-weighted mean times the value's ``area`` [m²]. ``h`` ``(..., n_cells)`` [m], host or
    traced.

    Args:
        h: The ice thickness per cell at each state, ``(..., n_cells)`` [m].
        bed: The bed elevation per cell [m].
        footprint: The set's footprints over the cells.
        area: The cells' areas [m^2].
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        Each value's mass above flotation per state [Gt].
    """
    hf = jnp.maximum(0.0, (float(sea_level) - jnp.asarray(bed)) * (float(rho_ocean) / rho_ice))
    above = jnp.maximum(jnp.asarray(h) - hf, 0.0)
    return _footprint_mean(footprint, above) * jnp.asarray(area) * (float(rho_ice) / 1e12)


def _model_offset(obs: "ObservationSet") -> "np.ndarray | None":
    """The constant a model-side walk-frame set adds to the framed discharge.

    ``(n_epochs, n_values)`` the constant a model-side walk-frame set adds to the walk's framed
    D_eff: the reference SMB its departure is taken from, and under a time operator the operator's
    reach outside the walk, so the model's value is the walk's D_eff less its booked SMB's departure
    from the reference; None on any other set.

    Args:
        obs: The observation set.

    Returns:
        The offset per value, or None.

    Raises:
        ValueError: If the offset's shape does not match the values'.
    """
    mo = obs.source.get("model_offset")
    if mo is None:
        return None
    mo = np.asarray(mo, float)
    if mo.shape != np.shape(obs.values)[1:]:
        raise ValueError(f"{obs.name}: a model offset {mo.shape} for values {np.shape(obs.values)}")
    return mo


def _time_operator(region: "ObservationSet", kr: "np.ndarray") -> tuple:
    """Like for like in time.

    A per-region effective-discharge set's time operator over its entries ``kr``,
    ``(A (ne, ne), F (ne n_values, ne n_values))``: ``A`` maps the walk's per-epoch values to the
    target's operator applied to them (a 36-month trend over the same months), ``F`` the covariance
    its fill carries (the release's own values where the operator reaches outside the walk, already
    taken out of the staged values). ``source["time_operator"]`` names the entries it was built for
    by label; any other entry set, or a mis-shaped matrix, is refused.

    Args:
        region: The per-region effective-discharge set.
        kr: The per-region set's calibration entries.

    Returns:
        The time operator ``A`` and its fill's covariance ``F``.

    Raises:
        ValueError: If the operator is built on other entries, or its shapes do not match.
    """
    t = region.source["time_operator"]
    labels = [region.epochs[i].label for i in kr]
    if list(t["epochs"]) != labels:
        raise ValueError(
            f"{region.name}: its time operator is built on {t['epochs']}, the entries are {labels}"
        )
    a = np.asarray(t["matrix"], float)
    f = np.asarray(t["fill_covariance"], float)
    n = len(labels) * np.shape(region.values)[-1]
    if a.shape != (len(labels), len(labels)) or f.shape != (n, n) or not np.allclose(f, f.T):
        raise ValueError(f"{region.name}: time operator {a.shape}, fill covariance {f.shape}")
    return a, f


def split_precision(sigma: "ArrayLike", split: list) -> np.ndarray:
    """The balance rows only through the basin total.

    The precision ``(n, n)`` over a per-basin set's values (one entry) whose ``source["split"]``
    declares, per basin, its total (every top-level row, balance-only rows included, at ``σ_b``) and
    its measured values beside it: the basin total's residual ``S_b`` at its σ, and the measured
    residuals ``r_m`` conditioned on their own sum,.

        ``J_b = S_b² / σ_b² + Σ_m r_m² / σ_m² − (Σ_m r_m)² / Σ_m σ_m²``.

    ``S_b`` and the split ``d_m = r_m − w_m Σ r_m`` (``w_m = σ_m² / Σ σ_m²``) are independent
    (``Cov(d_m, S_b) = σ_m² − w_m Σ σ_m² = 0``), so ``J_b`` is their joint Gaussian's quadratic: the
    statistic it omits is the measured rows' sum against the basin's balance remainder, so a balance
    row enters only through ``S_b``. On a basin with no balance row (``S_b = Σ r_m``,
    ``σ_b² = Σ σ_m²``) it is ``Σ r_m² / σ_m²``, the rows independent. The measured block has rank
    ``k − 1`` (its null direction ``σ_m²``, the measured sum), so the matrix is a precision with no
    covariance. ``sigma`` ``(n,)``. Refused: a value in no basin or in two, a basin with exactly one
    measured value (its split is empty), a σ not positive.

    Args:
        sigma: Each value's σ.
        split: Each basin's total and measured values.

    Returns:
        The precision, ``(n, n)``.

    Raises:
        ValueError: If a σ is not positive, a basin has one measured value, or a value lies in no
            basin or in two.
    """
    sg = np.asarray(sigma, float)
    n = sg.size
    if not np.all(np.isfinite(sg) & (sg > 0.0)):
        raise ValueError("split precision: every σ positive")
    seen = np.zeros(n, int)
    p = np.zeros((n, n))
    for e in split:
        t, m = int(e["total"]), [int(j) for j in e["measured"]]
        if len(m) == 1:
            raise ValueError(f"split precision: basin {e.get('basin')} has one measured value")
        seen[t] += 1
        seen[m] += 1
        p[t, t] += 1.0 / sg[t] ** 2
        if m:
            v = sg[m] ** 2
            p[np.ix_(m, m)] += np.diag(1.0 / v) - 1.0 / v.sum()
    if not np.all(seen == 1):
        raise ValueError(
            f"split precision: values {np.flatnonzero(seen != 1).tolist()} not in one basin"
        )
    return (p + p.T) / 2.0


def window_series_weight(n: int) -> np.ndarray:
    """A window's per-year series in the fit.

    The time weight ``W (n, n)`` over a window's ``n`` per-year entries
    (``source["window_error"]``), ``W = P / n + Q``, with ``P = 11ᵀ / n`` the projection on the
    window mean and ``Q = I − P`` its complement. A value's precision over its years is ``W / σ²``,
    so a residual series ``r`` costs.

        ``r̄² / σ² + |Q r|² / σ²``:

    its window mean ``r̄`` at σ (the value's stated σ, not reduced by averaging years: the window
    form's one entry, bitwise its cost) and its deviations from that mean at σ per year, independent
    by year (the per-year form's ``|Q r|²`` part: there, ``rᵀ r / σ² = n r̄² / σ² + |Q r|² / σ²``).
    Its inverse, the covariance over the years, is ``σ² (n P + Q)``. Over a set's values the
    precision is ``W ⊗ Λ`` (entry-major), ``Λ`` the one-entry precision (`split_precision`), so the
    split and the roll-up hold on the mean and on every deviation alike. A flat residual costs the
    window form's; a residual with zero window mean costs the deviations alone, which the window
    form cannot see. ``n`` at least 2.

    Args:
        n: The window's entries.

    Returns:
        The time weight, ``(n, n)``.

    Raises:
        ValueError: If ``n`` is less than 2.
    """
    if int(n) < 2:
        raise ValueError(f"window series weight: {n} entries, a series needs at least 2")
    m = int(n)
    pm = np.full((m, m), 1.0 / m)
    return pm / m + (np.eye(m) - pm)


def _discharge_joint_covariance(
    region: "ObservationSet", basins: "ObservationSet", kr: "np.ndarray", kb: "np.ndarray"
) -> tuple:
    """The joint covariance of the per-region and per-basin discharge sets.

    The joint covariance of a per-region effective-discharge set and the per-basin set beside it,
    over their calibration entries ``kr`` / ``kb``, each set's entries flattened epoch-major (entry
    ``e n_values + v``). Returns ``(C_II, C_IR, C_RR)``: ``C_II`` the region set's diagonal (its
    stated σ) plus, where it declares a time operator (``source["time_operator"]``,
    `_time_operator`), its ``fill_covariance``: the error of the values the operator reads outside
    the walk, carried into each target it offsets. The basin set declares a split
    (`split_precision`): its precision is singular along each basin's measured sum, so it has no
    covariance and ``C_RR`` is None. The cross term ``C_IR`` is the declared one
    (``source["joint"]["cross"]``), rule ``gap`` with every region's ``cov`` 0: it enters 0, and the
    two sets' windows need not pair.

    Args:
        region: The per-region effective-discharge set.
        basins: The per-basin effective-discharge set.
        kr: The per-region set's calibration entries.
        kb: The per-basin set's calibration entries.

    Returns:
        ``C_II``, ``C_IR`` and ``C_RR``.

    Raises:
        ValueError: If the per-basin set carries a shared error or no split, or the region's frame
            error carries an autocovariance.
        NotImplementedError: If the cross covariance is not zero.
    """
    regions = list(region.source["regions"])
    joint = region.source.get("joint") or {}
    cross = joint.get("cross") or {}
    if cross.get("rule") != "gap" or any(float(cross["cov"][r]) != 0.0 for r in regions):
        raise NotImplementedError(
            f"{region.name} / {basins.name}: a cross covariance C_IR other than 0 ({cross}). The "
            "pair's joint Gaussian enters in its conditional form, the basin term r_Rᵀ P_R r_R and "
            "the region term (r_I − K r_R)ᵀ S⁻¹ (r_I − K r_R), K = C_IR C_RR⁻¹, S = C_II − K C_RI, "
            "the region's observable less K times the basins'; the zero cross term (K = 0, "
            "S = C_II) is the one implemented"
        )
    if (joint.get("frame_error") or {}).get("autocovariance") is not None:
        raise ValueError(f"{region.name}: a frame error's autocovariance in C_II is not supported")
    if basins.source.get("split") is None or basins.shared:
        raise ValueError(
            f"{basins.name}: the per-basin set enters by its split's precision, no shared error"
        )
    ne, ni, nb = len(kr), len(regions), len(basins.source["groups"])
    sI = np.asarray(region.sigma, float)[0][kr]
    cii = np.diag((sI**2).reshape(-1))
    if region.source.get("time_operator") is not None:
        cii = cii + _time_operator(region, kr)[1]
    return cii, np.zeros((ne * ni, len(kb) * nb)), None


def _joint_discharge_terms(
    region: "ObservationSet",
    basins: "ObservationSet",
    *,
    calibration: tuple,
    run_end: "float | None" = None,
    sigma_scale: "dict | None" = None,
    epoch_weight: str = "entry",
) -> tuple:
    """The effective-discharge pair as two terms under their joint covariance.

    The effective-discharge pair: the per-basin set and the per-region set under their joint
    covariance (`_discharge_joint_covariance`) as two terms, the joint Gaussian's quadratic in its
    conditional form, each a term with a dense ``precision`` over its flattened entries. The cross
    term is 0, so ``K = 0`` and ``S = C_II``: the basins' term is ``r_Rᵀ P_R r_R``, ``P_R`` the
    split's precision (`split_precision`) over the window series (`window_series_weight`), and the
    regions' ``r_Iᵀ C_II⁻¹ r_I``. Each set's scale ``s`` (`_scale_entry`) scales its own block
    (``C_II`` by ``s_I²``, ``P_R`` by ``1 / s_R²``); value weights are refused, as is an invalid
    calibration entry or a covariance that is not positive definite. The epoch weight is ``entry``;
    ``year_fraction`` is taken where it IS ``entry``, every entering entry's year fraction exactly
    1, and refused on any entry below 1, which a dense precision cannot weigh. Each set's frame
    enters its observable (`_frame_book`), the region set's time operator its model values
    (`_time_operator`; its fill in ``C_II``). Returns ``(basin term, region term)``.

    Args:
        region: The per-region effective-discharge set.
        basins: The per-basin effective-discharge set.
        calibration: The calibration span [yr].
        run_end: The run's end [yr], where it outlasts the span, or None.
        sigma_scale: Each set's error scale and value weights, by name, or None.
        epoch_weight: How the epochs are weighted: one of ``EPOCH_WEIGHTS``.

    Returns:
        The per-basin term and the per-region term.

    Raises:
        ValueError: If the sets are not the footprinted effective-discharge pair the joint cost
            reads, an entry or weight is not as the cost takes it, or a covariance is not positive
            definite.
    """
    for o in (region, basins):
        if o.quantity != "effective_discharge" or o.footprint is None:
            raise ValueError(f"{o.name}: the joint cost reads footprinted effective-discharge sets")
        if o.source.get("observable") == BOOKED_SMB:
            raise ValueError(f"{o.name}: a booked-SMB set is the walk's book, never a cost term")
    if basins.source.get("time_operator") is not None:
        raise ValueError(f"{basins.name}: a time operator is the per-region set's")
    if "regions" not in region.source or "groups" not in basins.source:
        raise ValueError(f"{region.name} / {basins.name}: a per-region and a per-basin set")
    if epoch_weight not in EPOCH_WEIGHTS:
        raise ValueError(f"the joint discharge cost weights entries alike, not {epoch_weight!r}")
    ks = []
    for o in (region, basins):
        k = np.flatnonzero(set_split(o, calibration=calibration, run_end=run_end) == "calibration")
        if not k.size or not np.asarray(o.valid, bool)[k].all():
            raise ValueError(f"{o.name}: the joint cost needs every calibration entry valid")
        if epoch_weight == "year_fraction":
            # a year fraction of 1 on every entering entry is the entry weight itself
            _check_whole_years(k, o)
        ks.append(k)
    kr, kb = ks
    joint_discharge_precisions = _joint_discharge_precisions(basins, kb, kr, region, sigma_scale)
    yb = np.asarray(basins.values, float)[:, kb]
    ne, ni, nb = len(kr), joint_discharge_precisions.yr.shape[-1], yb.shape[-1]
    yc = joint_discharge_precisions.yr.reshape(1, ne, ni)
    joint_discharge_labels = _joint_discharge_labels(basins, kb, region)
    cov = {
        "C_II": joint_discharge_precisions.cii,
        "C_IR": joint_discharge_precisions.cir,
        "C_RR": joint_discharge_precisions.crr,
        "S": joint_discharge_precisions.sc,
        "P_RR": joint_discharge_precisions.pr,
    }
    tb = CellSetTerm(
        name=basins.name,
        cls="effective_discharge",
        quantity=basins.quantity,
        correlation="independent",
        windows=_set_windows(basins)[kb],
        y=yb,
        w=np.ones_like(yb),
        keep=np.ones(yb.shape[1:], bool),
        labels=tuple(basins.epochs[i].label for i in kb),
        operator=basins.operator,
        footprint=basins.footprint,
        mass={
            "area": np.asarray(basins.cell_area, float),
            "labels": joint_discharge_labels.groups,
            # each value's own σ² (a split set's precision is singular, `split_precision`)
            "variance": (joint_discharge_precisions.s_r * joint_discharge_precisions.sR).reshape(
                1, joint_discharge_labels.ne_b, nb
            )
            ** 2,
            "joint": cov,
            "book": _frame_book(basins),
            "frame_time": _frame_time(basins, kb),
            "offset": None
            if _model_offset(basins) is None
            else cast("np.ndarray", _model_offset(basins))[kb],
        },
        precision=joint_discharge_precisions.pr,
    )
    ti = CellSetTerm(
        name=region.name,
        cls="effective_discharge",
        quantity=region.quantity,
        correlation="independent",
        windows=_set_windows(region)[kr],
        y=yc,
        w=np.ones_like(yc),
        keep=np.ones(yc.shape[1:], bool),
        labels=tuple(region.epochs[i].label for i in kr),
        operator=region.operator,
        footprint=region.footprint,
        mass={
            "area": np.asarray(region.cell_area, float),
            "labels": joint_discharge_labels.regions,
            # K = 0 conditions nothing: the term reads its own observable
            "cross": None,
            "basin_footprint": basins.footprint,
            "basin_area": np.asarray(basins.cell_area, float),
            "basin_labels": joint_discharge_labels.groups,
            "variance": np.diag(joint_discharge_precisions.sc).reshape(1, ne, ni),
            "joint": cov,
            "book": _frame_book(region),
            "frame_time": _frame_time(region, kr),
            "basin_book": _frame_book(basins),
            "basin_frame_time": _frame_time(basins, kb),
            "offset": None
            if _model_offset(region) is None
            else cast("np.ndarray", _model_offset(region))[kr],
            "basin_offset": None
            if _model_offset(basins) is None
            else cast("np.ndarray", _model_offset(basins))[kb],
            "time": (
                None
                if region.source.get("time_operator") is None
                else _time_operator(region, kr)[0]
            ),
        },
        precision=joint_discharge_precisions.ps,
    )
    return tb, ti


def _check_whole_years(
    k: "np.ndarray",
    o: "ObservationSet",
) -> "None":
    """Refuse a set whose calibration entries are not whole years (the joint cost weighs alike).

    Args:
        k: The set's calibration entries.
        o: The observation set.

    Raises:
        ValueError: If a calibration entry's year fraction is not one.
    """
    frac = _epoch_year_fraction(_set_windows(o)[k])
    if not np.all(frac == 1.0):
        raise ValueError(
            f"{o.name}: the joint discharge cost weights entries alike, and year_fraction "
            f"reads {sorted(set(np.round(frac, 6).tolist()))} on its calibration entries"
        )


def _joint_discharge_precisions(
    basins: "ObservationSet",
    kb: "np.ndarray",
    kr: "np.ndarray",
    region: "ObservationSet",
    sigma_scale: "dict[Any, Any] | None",
) -> "types.SimpleNamespace":
    """The joint discharge cost's covariances and precisions, each refused where not definite.

    Args:
        basins: The per-basin effective-discharge set.
        kb: The basin set's calibration entries.
        kr: The region set's calibration entries.
        region: The per-region effective-discharge set.
        sigma_scale: Each set's error scale and value weights, by name, or None.

    Returns:
        A namespace: ``cii``, the region set's covariance, scaled; ``cir``, the region-basin cross
        covariance, scaled; ``crr``, the basin set's covariance; ``pr``, the basin set's precision,
        symmetrised; ``ps``, the region set's precision, symmetrised; ``sR``, the basin set's sigma
        at each calibration entry; ``s_r``, the basin set's sigma scale; ``sc``, the region set's
        covariance, scaled; ``yr``, the region set's values at its calibration entries.

    Raises:
        ValueError: If a value weight is given, the window series is not the set's entries or its
            sigma differs, or a covariance or precision is not definite.
    """
    (s_i, vw_i), (s_r, vw_r) = (
        _scale_entry(sigma_scale, region.name),
        _scale_entry(sigma_scale, basins.name),
    )
    if vw_i is not None or vw_r is not None:
        raise ValueError("the joint discharge cost takes no value weight")
    cii, cir, crr = _discharge_joint_covariance(region, basins, kr, kb)
    split = basins.source["split"]
    sR = np.asarray(basins.sigma, float)[0][kb]
    we = basins.source.get("window_error")
    if we is None:
        raise ValueError(
            f"{basins.name}: a split set's precision is its window series' (window_error)"
        )
    # the window mean at σ D and each year's deviation at σ D (`window_series_weight`), over
    # exactly the window's per-year entries, one σ per value
    if [basins.epochs[int(i)].label for i in kb] != [str(x) for x in we["entries"]]:
        raise ValueError(
            f"{basins.name}: a window series costs exactly its entries {we['entries']}"
        )
    if not np.all(sR == sR[:1]):
        raise ValueError(f"{basins.name}: a window series carries one σ per value")
    pr = np.kron(window_series_weight(len(kb)), split_precision(sR[0], split) / s_r**2)
    cii, cir = s_i**2 * cii, s_i * s_r * cir
    sc = cii
    ev = np.linalg.eigvalsh(pr)
    try:
        np.linalg.cholesky(sc)
    except np.linalg.LinAlgError as e:
        raise ValueError(f"{region.name}: the region covariance is not positive definite") from e
    if ev.min() < -1e-12 * ev.max():
        raise ValueError(f"{basins.name}: the split precision is not positive semi-definite")
    ps = np.linalg.inv(sc)
    ps, pr = (ps + ps.T) / 2.0, (pr + pr.T) / 2.0
    yr = np.asarray(region.values, float)[:, kr]
    return types.SimpleNamespace(
        cii=cii, cir=cir, crr=crr, pr=pr, ps=ps, sR=sR, s_r=s_r, sc=sc, yr=yr
    )


def _joint_discharge_labels(
    basins: "ObservationSet",
    kb: "np.ndarray",
    region: "ObservationSet",
) -> "types.SimpleNamespace":
    """The region set's regions, the basin set's group labels and the basin set's entry count.

    Args:
        basins: The per-basin effective-discharge set.
        kb: The basin set's calibration entries.
        region: The per-region effective-discharge set.

    Returns:
        A namespace: ``groups``, the basin set's group labels; ``ne_b``, the basin set's entry
        count; ``regions``, the region set's regions.
    """
    ne_b = len(kb)  # a window's single entry beside the region set's years
    regions = list(region.source["regions"])
    groups = [str(g["label"]) for g in basins.source["groups"]]
    return types.SimpleNamespace(groups=groups, ne_b=ne_b, regions=regions)


def effective_discharge(
    smb: "ArrayLike",
    h0: "ArrayLike",
    h: "ArrayLike",
    bed: "np.ndarray",
    footprint: "Footprint",
    area: "np.ndarray",
    *,
    t_ends: "np.ndarray",
    dts: "np.ndarray",
    live: "np.ndarray",
    windows: "np.ndarray",
    rho_ice: float,
    rho_ocean: float,
    sea_level: float = 0.0,
) -> "jax.Array":
    """``(n_epochs, n_values)`` Gt/yr, traced.

    Each value's effective discharge over each window ``[a, b)``,
    ``D_eff = SMB − (VAF(b) − VAF(a)) / (b − a)`` on its footprint's cells: the flux a discharge
    estimate represents, every sink the mass budget carries (the line flux, grounded calving and
    melt, the line's migration). SMB is MALI's grounded applied balance
    (`mpas_li_advection.F:1077-1081`, `analysis.py`'s ``groundedSfcMassBalApplied``): each slot's
    applied ``smb`` ``(n_slots, n_cells)`` [m/yr of ice, `ModelState.diagnostics`'
    ``sfcMassBalApplied``] on the cells grounded ice at the slot's START (``H > 0`` and not
    floating, `extent.floating_cells`) or whose bed is above sea level, ``Σ ρ_ice a smb / 1e12``,
    its window mean by each slot's time in the window (`window_mean`, the slot's step over [t_k −
    dt_k, t_k]); the bit is piecewise constant and carries no derivative. VAF is `_region_vaf` at
    the window's two instants (`_instant_weights`, state 0 the start ``h0``, ``h`` each slot's
    post-step thickness).

    Args:
        smb: Each slot's applied surface mass balance per cell.
        h0: The start's ice thickness per cell [m].
        h: The ice thickness after each slot, ``(n_slots, n_cells)`` [m].
        bed: The bed elevation per cell [m].
        footprint: The set's footprints over the cells.
        area: The cells' areas [m^2].
        t_ends: Each padded slot's end time [yr].
        dts: Each padded slot's step [yr].
        live: Whether each padded slot took a step.
        windows: Each epoch's window ``[open, close)`` in model years.
        rho_ice: The ice density [kg m^-3].
        rho_ocean: The ocean water density [kg m^-3].
        sea_level: The sea level [m].

    Returns:
        The effective discharge per epoch and value [Gt yr^-1].
    """
    rho = dict(rho_ice=rho_ice, rho_ocean=rho_ocean, sea_level=sea_level)
    hh = jnp.concatenate([jnp.asarray(h0)[None], jnp.asarray(h)], axis=0)
    s_win = _grounded_smb(
        cast("jax.Array", smb),
        h0,
        h,
        bed,
        footprint,
        area,
        t_ends=t_ends,
        dts=dts,
        live=live,
        windows=windows,
        **rho,
    )
    v = _region_vaf(hh, bed, footprint, area, **rho)
    w = np.asarray(windows, float)
    knots = _slot_knots(t_ends, live)
    wa, wb = _instant_weights(w[:, 0], knots), _instant_weights(w[:, 1], knots)
    dv = jnp.tensordot(wb - wa, v, axes=([1], [0])) / jnp.asarray(w[:, 1] - w[:, 0])[:, None]
    return s_win - dv


def cell_sets_observable(terms: tuple, **walk: object) -> dict:
    """Every `CellSetTerm`'s observable from one walk, by name.

    Every `CellSetTerm`'s observable from one walk, by name (`_set_term_observable`'s arguments,
    shared).

    Args:
        terms: The cell-set terms.
        **walk: The walk's fields `_set_term_observable` reads.

    Returns:
        Each term's observable, by name.
    """
    return {t.name: _set_term_observable(t, **cast("dict[str, Any]", walk)) for t in terms}


def set_term_parts(term: CellSetTerm, r: "jax.Array", d: "jax.Array") -> dict:
    """One set's misfit by part, ``{name: the term}`` (`set_term_quadratic`).

    Args:
        term: The cell-set term.
        r: The residual, ``(n_comp, n_epochs, n_values)``.
        d: The term's weights.

    Returns:
        The misfit's parts, by name.
    """
    return {term.name: set_term_quadratic(term, r, d)}


def set_term_quadratic(term: CellSetTerm, r: "jax.Array", d: "jax.Array") -> "jax.Array":
    """One set's misfit at residual ``r`` ``(n_comp, n_epochs, n_values)`` under the weights ``d``.

    One set's misfit at residual ``r`` ``(n_comp, n_epochs, n_values)`` under the weights ``d`` (the
    term's ``w`` on the point's domain): ``rᵀ P r`` over the term's dense precision, an entry the
    domain drops (``d = 0``) at a zero residual. Quadratic in ``r``, so its gradient at ``r`` and
    its Hessian product along ``du`` are one function's (`jax.grad`).

    Args:
        term: The cell-set term.
        r: The residual, ``(n_comp, n_epochs, n_values)``.
        d: The term's weights.

    Returns:
        The misfit.
    """
    r, d = jnp.asarray(r), jnp.asarray(d)
    rm = jnp.where(d > 0.0, r, 0.0).reshape(-1)
    return rm @ (jnp.asarray(term.precision) @ rm)


def thickness_target(template: str, year_offset: int) -> tuple:
    """MALI's own thickness at the start year plus ``year_offset``.

    The objective's target, the case's banked ``output/output_state_*.nc`` record whose ``xtime`` is
    that year (the start year is read off record 0, never assumed). Returns
    ``(thickness, "<file>[<record>]")`` or ``(None, None)`` when no such record is staged: a
    gradient run without a target is refused rather than pointed at a made-up field.

    **The default offset is 0 (the START record), and the reason is a measurement.** A target at the
    run's own final year reads an objective near 1e-19: this model's state there sits within ~1e-7 m
    of MALI's own at every cell, so the misfit to that record is at its minimum, its gradient is
    ~1e-13 and a finite-difference gate on it measures roundoff. Against the start record the
    objective is the run's change's energy, whose gradient with respect to the friction is the
    quantity a transient inversion moves. `--target-year N` selects another record.

    Args:
        template: The case directory.
        year_offset: The target's years after the start.

    Returns:
        The thickness and its record's name, or ``(None, None)``.
    """
    import glob

    import netCDF4

    for pat in ("output/output_state_*.nc", "output/mali_full/output_state_*.nc"):
        for p in sorted(glob.glob(os.path.join(template, pat))):
            with netCDF4.Dataset(p) as d:
                if "xtime" not in d.variables or "thickness" not in d.variables:
                    continue
                xt = ["".join(r).strip() for r in np.asarray(d["xtime"][:]).astype(str)]
                if not xt:
                    continue
                y0 = int(xt[0][:4])
                for i, s in enumerate(xt):
                    if s.startswith(f"{y0 + int(year_offset):04d}-01-01"):
                        return np.asarray(d["thickness"][i], dtype=np.float64), f"{p}[{i}]"
    return None, None
