"""The data side of a 4D-Var term: an observation set, shaped for the cost it feeds.

A transient (4D-Var-style) inversion's cost is a sum of terms ``½ Σ_k w_k (H_k(x) − y_k)²`` over
observation sets k. Each set needs, and `ObservationSet` holds, exactly:

* what is observed: ``quantity`` (a key of `QUANTITIES`: the model output its operator reads) and
  its ``components`` (``x``/``y`` for a velocity, one for a scalar);
* ``values`` y, per component, epoch and cell; ``valid``, where an observation exists (joint over
  the components: eq. 6 needs both or neither);
* its error, as named terms combined in quadrature (``sigma_terms``: the product's formal error, a
  representativeness term, an assigned floor, each named, never merged silently), ``sigma`` their
  total; the weights follow from it (`ObservationSet.weights`);
* when: the ``epochs`` it stands for and the ``operator`` that turns a model trajectory into it:
  ``instant`` (the model at ``instants``, years from the case start), ``window_mean`` (the time mean
  over each epoch), ``change`` (the model's change since the case start, at ``instants``), ``rate``
  (the change over each epoch / its length) or ``fit_rate`` (the least-squares slope over each
  epoch: a product whose values are linear fits over their windows);
* where: ``cell_area`` (the area weight eq. 6 integrates with) on the case's cells, or, for a
  superobbed set (`grids.superob`), its ``footprint``: value ``i`` stands for the model's
  area-weighted mean over its footprint's cells, ``cell_area`` the footprint's area, and the set's
  last axis then runs over its values, one per independent footprint;
* whence: ``source``, the product, the objects read and their identities, the sampling rule.

`ObservationSet.packed` flattens the valid entries into index arrays: the cost is then a gather and
a weighted sum, with no masked divide to guard (`objective.velocity_misfit`'s double-`where` exists
because a dense masked divide forms ``inf`` off the observed set). `ObservationSet.chi` is the
discrepancy statistic: the rms normalised residual of a model (or of another product) against the
set. `data.derived` forms a set from another (rates, levels, changes, window means).

The objective stays `inversion/`'s. How the terms are normalised and weighted against each other
and against the regularization (eq. 6's ``1/2A``, a term's weight) is the cost's design, not the
data's; a set carries what any such design reads. The case files the driver reads
(`inversion.observations.VELOCITY_EPOCHS_FILE` / `SURFACE_EPOCHS_FILE`) are written from a set by
`write_velocity_epochs` / `write_surface_epochs`, in exactly the staged format, so a case staged by
this layer runs on the driver's path.
"""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING, cast

import numpy as np

from jaxmali.data.grids import CellSeries, Epoch, Footprint

if TYPE_CHECKING:
    import numpy.typing as npt
    from netCDF4 import Dataset

#: What A set can observe, and what the model's operator reads for it. Adding a quantity is
#: adding a row here and the model-side operator in `inversion/`; a source names its row.
QUANTITIES: dict[str, dict] = {
    "surface_velocity": {
        "components": ("x", "y"),
        "units": "m yr-1",
        "model": "the FO solve's surface velocity at the cell centre",
    },
    "surface_elevation_change": {
        "components": ("",),
        "units": "m",
        "model": (
            "s(t) - s(t_start), s = lowerSurface + H "
            "(`inversion.observations.surface_elevation_change`)"
        ),
    },
    "surface_elevation_rate": {
        "components": ("",),
        "units": "m yr-1",
        "model": "(s(t1) - s(t0)) / (t1 - t0) over the epoch",
    },
    "ice_thickness_rate": {
        "components": ("",),
        "units": "m yr-1 ice equivalent",
        "model": "(H(t1) - H(t0)) / (t1 - t0) over the epoch",
    },
    "surface_elevation": {
        "components": ("",),
        "units": "m above the WGS84 ellipsoid",
        "model": "s at the instant (plus the case's geoid and datum; a LEVEL, not a change)",
    },
    "surface_elevation_anomaly": {
        "components": ("",),
        "units": "m",
        "model": (
            "s(t) - s(t_ref) at the instant, t_ref = the set's ``source['reference_year']`` "
            "(the PRODUCT's datum, the surface at its reference epoch) — "
            "offset-free, so no geoid; the case must span t_ref"
        ),
    },
    "ice_thickness": {
        "components": ("",),
        "units": "m",
        "model": "H at the instant",
    },
    # the grounding-line discharge: a value per drainage group (a basin, or a set of glaciers), its
    # gates the case start's grounding-line edges (``ObservationSet.gates``), ice equivalent as
    # the published flux gates
    "grounding_line_discharge": {
        "components": ("",),
        "units": "Gt yr-1",
        "model": (
            "the window mean of Σ_gates ρ_ice l u·n (H − firn)_upwind: the edge-normal mean "
            "surface velocity of the gate's two cells times the UPWIND cell's ice-equivalent "
            "thickness, the model's own transport (`inversion.observations.gate_discharge`)"
        ),
    },
    # a mass change: a value per region (its footprint the region's cells, area-weighted;
    # ``cell_area`` the region's area), the change between the window's two instants
    "mass_change": {
        "components": ("",),
        "units": "Gt",
        "model": (
            "the change over the window of the mass above flotation of the value's cells, "
            "Σ ρ_ice a max(H − H_f, 0) / 1e12 with H_f = max(0, (z_sl − b) ρ_ocean / ρ_ice), "
            "read at the window's two instants (`inversion.observations._region_vaf`)"
        ),
    },
    # ``flux_divergence``, the snapshot's balance term: a value per grounded cell, the SMB the model
    # applies less the observed ∂H/∂t over one window. ``effective_discharge`` (below), D_eff as the
    # target: the flux a discharge estimate represents, a value per drainage basin or region (an
    # implied D), its footprint the value's cells
    "flux_divergence": {
        "components": ("",),
        "units": "m yr-1 ice equivalent",
        "model": (
            "the start's ∇·(H u) by the model's own upwind flux on the solved state's edge "
            "velocity (`inversion.observations.start_flux_divergence`), a SNAPSHOT's observable "
            "(`inversion.observations.snapshot_sets_observable`)"
        ),
    },
    "effective_discharge": {
        "components": ("",),
        "units": "Gt/yr",
        "model": (
            "the value's cells' applied grounded surface balance over the window less the change "
            "of their mass above flotation over it, D_eff = SMB − ΔVAF / T: MALI's grounded "
            "sfcMassBalApplied (the step's start mask's grounded ice or a bed above sea level, "
            "`mpas_li_advection.F:1077-1081`) and `inversion.observations._region_vaf` at the "
            "window's two instants (`inversion.observations.effective_discharge`)"
        ),
    },
}
#: beside a staging's ``obs_<name>.nc``: each set's measured error structure beyond its diagonal
#: terms (``{name: {"representativeness": {...}, "trend_error": {...}}}``), which the cost's
#: reader (`inversion.observations._read_staged_set`) merges into the set as named terms
ERROR_STRUCTURE_FILE = "error_structure.json"


#: the arrays a ``grounding_line_discharge`` set's ``gates`` carry, one entry per gate edge:
#: its value index, its inner (grounded at the case start) and outer cell, ``½ l n`` [m] along the
#: outward normal (x, y), and the firn air each cell's thickness carries [m]
GATE_KEYS: tuple[str, ...] = (
    "value",
    "inner",
    "outer",
    "half_lnx",
    "half_lny",
    "firn",
    "firn_outer",
)

#: how an epoch's model value is formed from a trajectory (see the module docstring)
OPERATORS: tuple[str, ...] = ("instant", "window_mean", "change", "rate", "fit_rate")


@dataclasses.dataclass(frozen=True)
class Packed:
    """The valid entries of a set, flattened for a gather-based cost.

    Entry ``i`` is component ``comp[i]`` at epoch ``epoch[i]`` on cell ``cell[i]``, observed
    ``y[i]`` with total error ``sigma[i]`` and area weight ``area[i]``.
    """

    comp: np.ndarray
    epoch: np.ndarray
    cell: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    area: np.ndarray

    @property
    def size(self) -> int:
        """The number of entries.

        Returns:
            The entry count.
        """
        return int(self.y.size)


@dataclasses.dataclass(frozen=True)
class ObservationSet:
    """One observation term's data.

    Arrays: ``values`` / ``sigma`` ``(n_comp, n_epochs, n_cells)``, each ``sigma_terms`` entry the
    same shape, ``valid`` ``(n_epochs, n_cells)``, ``instants`` ``(n_epochs,)`` (years from the case
    start; NaN for an operator that reads a window instead), ``cell_area`` ``(n_cells,)``. Off
    ``valid``, ``values`` hold 0.0 and ``sigma`` 1.0 (the staged files' convention, so a dense
    consumer divides by no zero). ``footprint`` (a `grids.Footprint`) makes the last axis the set's
    values rather than the case's cells; ``None`` is a set sampled at cell centres.

    ``shared`` (the reference level's error; empty by default) names the error terms that are one
    draw per value, shared by every epoch of it: a change since a reference level carries the
    level's error into each later entry (`derived.change_since`'s ``reference_error``). A shared
    term is constant along the epochs, outside `sigma` (the diagonal), and read by `shared_sigma`:
    the value's covariance is ``D + σ_s² 11ᵀ``. ``shared_group`` (None by default) ``(n_values,)``
    labels values that share one draw of the shared terms between them as well: every epoch of every
    value with one label carries the same draw, each scaled by its own σ_s (a product that sums its
    errors linearly within a group, the published regional totals), so the covariance is
    ``D + (σ_s σ_sᵀ ∘ G) ⊗ 11ᵀ``, ``G`` 1 within a label; None: one draw per value.

    ``gates`` (a ``grounding_line_discharge`` set's, and only its): the `GATE_KEYS` arrays, one
    entry per gate edge; the last axis is then the set's values (its drainage groups) and
    ``cell_area`` one per value.

    ``frame`` (None by default): an ``effective_discharge`` set's frame, ``(nFootprint,)`` bool
    aligned with ``footprint.cell``: the footprint cells whose fixed SMB the value was built on and
    has had removed (an implied D's SMB, a balance flux's SMB). The model's value is then its D_eff
    less its booked SMB on those cells, so on them the term reads the walk's mass change against the
    observation's, whatever either SMB is.
    """

    name: str
    quantity: str
    values: np.ndarray
    sigma_terms: dict
    valid: np.ndarray
    epochs: tuple[Epoch, ...]
    operator: str
    instants: np.ndarray
    case_start_year: int
    cell_area: np.ndarray
    source: dict
    footprint: Footprint | None = None
    shared: tuple[str, ...] = ()
    gates: dict | None = None
    shared_group: np.ndarray | None = None
    frame: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Refuse a set whose arrays, errors, epochs or operator do not fit together.

        Raises:
            ValueError: The values' shape fits neither the quantity's components nor ``valid``, the
                operator is not one of `OPERATORS`, an anomaly set names no reference year, or the
                epochs and instants do not match the epoch axis.
        """
        self._check_frame_and_group()
        self._check_gates()
        self._check_shared_and_footprint()
        q = QUANTITIES[self.quantity]
        n_c = len(q["components"])
        if self.values.ndim != 3 or self.values.shape[0] != n_c:
            raise ValueError(f"{self.name}: values {self.values.shape} for {n_c} component(s)")
        if self.valid.shape != self.values.shape[1:]:
            raise ValueError(f"{self.name}: valid {self.valid.shape} vs {self.values.shape[1:]}")
        self._check_error_terms()
        if self.operator not in OPERATORS:
            raise ValueError(f"{self.name}: operator {self.operator!r} is not one of {OPERATORS}")
        if self.quantity == "surface_elevation_anomaly" and "reference_year" not in self.source:
            raise ValueError(f"{self.name}: an anomaly set names its reference_year (its datum)")
        if len(self.epochs) != self.valid.shape[0] or self.instants.shape != (len(self.epochs),):
            raise ValueError(f"{self.name}: epochs / instants do not match the epoch axis")

    def _check_frame_and_group(self) -> None:
        """Refuse a frame or a shared group that does not fit the set.

        Raises:
            ValueError: A frame on a set other than an effective-discharge one with a footprint, or
                not one bool per footprint entry; or a shared group on a set without shared terms,
                or not one label per value.
        """
        if self.frame is not None and (
            self.quantity != "effective_discharge"
            or self.footprint is None
            or np.asarray(self.frame).dtype != bool
            or np.shape(self.frame) != np.shape(self.footprint.cell)
        ):
            raise ValueError(
                f"{self.name}: a frame marks an effective-discharge set's footprint cells, one "
                f"bool per footprint entry, got {np.shape(self.frame)} ({self.quantity})"
            )
        if self.shared_group is not None and (
            not self.shared or np.shape(self.shared_group) != (self.values.shape[-1],)
        ):
            raise ValueError(
                f"{self.name}: a shared group labels each value ({self.values.shape[-1]}) of a set "
                f"with shared terms, got {np.shape(self.shared_group)} and {self.shared}"
            )

    def _check_gates(self) -> None:
        """Refuse gates on a set other than a grounding-line discharge, or gates that do not fit.

        Raises:
            ValueError: Gates on another quantity or none on a discharge set, gates without every
                `GATE_KEYS` array, gate arrays of unequal lengths or a value index outside the set's
                values, or a gated set with a footprint or with other than one area per value.
        """
        if (self.gates is not None) != (self.quantity == "grounding_line_discharge"):
            raise ValueError(
                f"{self.name}: gates are a grounding_line_discharge set's, and it needs them"
            )
        if self.gates is not None:
            if set(self.gates) != set(GATE_KEYS):
                raise ValueError(f"{self.name}: gates carry {GATE_KEYS}, got {sorted(self.gates)}")
            n = {np.shape(v) for v in self.gates.values()}
            v = np.asarray(self.gates["value"])
            if len(n) != 1 or v.size == 0 or v.min() < 0 or v.max() >= self.values.shape[-1]:
                raise ValueError(
                    f"{self.name}: gate arrays {n} or value index out of the set's values"
                )
            if self.footprint is not None or np.shape(self.cell_area) != (self.values.shape[-1],):
                raise ValueError(
                    f"{self.name}: a gated set has no footprint and one area per value"
                )

    def _check_shared_and_footprint(self) -> None:
        """Refuse shared terms that are not some of the errors, or a footprint that does not fit.

        Raises:
            ValueError: The shared terms are not some, but not all, of the error terms; or the
                footprint's value count differs from the values' or from the areas'.
        """
        if not set(self.shared) <= set(self.sigma_terms) or (
            self.shared and set(self.shared) == set(self.sigma_terms)
        ):
            raise ValueError(
                f"{self.name}: shared terms {self.shared} must be some, not all, of "
                f"{list(self.sigma_terms)}"
            )
        if self.footprint is not None and (
            self.footprint.n_values != self.values.shape[-1]
            or np.shape(self.cell_area) != (self.footprint.n_values,)
        ):
            raise ValueError(
                f"{self.name}: a footprint of {self.footprint.n_values} values for "
                f"{self.values.shape[-1]} entries and {np.shape(self.cell_area)} areas"
            )

    def _check_error_terms(self) -> None:
        """Refuse a set without an error term, or with one of the wrong shape or not positive.

        Raises:
            ValueError: No error term, a term whose shape is not the values', or one not positive on
                a valid entry.
        """
        if not self.sigma_terms:
            raise ValueError(f"{self.name}: an observation set carries at least one error term")
        for k, s in self.sigma_terms.items():
            if s.shape != self.values.shape:
                raise ValueError(f"{self.name}: error term {k!r} {s.shape} vs {self.values.shape}")
            if not np.all(np.where(self.valid[None], s, 1.0) > 0.0):
                raise ValueError(f"{self.name}: error term {k!r} is not positive on a valid entry")

    @property
    def components(self) -> tuple[str, ...]:
        """The quantity's components, in `QUANTITIES`' order.

        Returns:
            The components' names.
        """
        return QUANTITIES[self.quantity]["components"]

    @property
    def sigma(self) -> np.ndarray:
        """The total error: the named terms in quadrature (independent by declaration).

        One term is returned as stored, so a single-term set writes the product's error bits. A
        ``shared`` term is not in it (`shared_sigma`).

        Returns:
            ``(n_comp, n_epochs, n_cells)``, 1.0 off ``valid``.
        """
        terms = [s for k, s in self.sigma_terms.items() if k not in self.shared]
        tot = terms[0] if len(terms) == 1 else np.sqrt(sum(np.square(s) for s in terms))
        return np.where(self.valid[None], tot, 1.0)

    @property
    def shared_sigma(self) -> np.ndarray | None:
        """The ``shared`` terms in quadrature, each value's.

        Returns:
            ``(n_comp, n_values)``, 0 where a value has no valid entry; None when the set declares
            no shared term.
        """
        if not self.shared:
            return None
        s2 = sum(np.square(self.sigma_terms[k]) for k in self.shared)
        return np.sqrt(np.max(np.where(self.valid[None], s2, 0.0), axis=1))

    def weights(self) -> np.ndarray:
        """The diagonal of R⁻¹: ``1/σ²`` on valid entries, 0 elsewhere.

        Returns:
            ``(n_comp, n_epochs, n_cells)``.
        """
        return np.where(self.valid[None], 1.0 / np.square(self.sigma), 0.0)

    def packed(self) -> Packed:
        """The valid entries, flattened for a gather-based cost.

        Returns:
            The entries' components, epochs, cells, values, total errors and areas.
        """
        e, c = np.nonzero(self.valid)
        n_c = self.values.shape[0]
        comp = np.repeat(np.arange(n_c), e.size)
        ee, cc = np.tile(e, n_c), np.tile(c, n_c)
        sig = self.sigma
        return Packed(
            comp=comp,
            epoch=ee,
            cell=cc,
            y=self.values[comp, ee, cc],
            sigma=sig[comp, ee, cc],
            area=self.cell_area[cc],
        )

    def chi(
        self, model: np.ndarray, *, mask: np.ndarray | None = None, area: bool = False
    ) -> float:
        """The discrepancy statistic: the rms of the normalised residual over the valid entries.

        1 is a fit at the stated error.

        Args:
            model: The model's (or another product's) values, ``(n_comp, n_epochs, n_cells)``.
            mask: ``(n_epochs, n_cells)``: only the entries within it count (None: all).
            area: Weight each entry by its area.

        Returns:
            The statistic; NaN when no entry counts.
        """
        p = self.packed()
        r = (np.asarray(model, float)[p.comp, p.epoch, p.cell] - p.y) / p.sigma
        keep = np.ones(r.size, bool) if mask is None else np.asarray(mask)[p.epoch, p.cell]
        if not keep.any():
            return float("nan")
        w = p.area[keep] if area else np.ones(int(keep.sum()))
        return float(np.sqrt(np.sum(w * r[keep] ** 2) / np.sum(w)))

    def with_term(self, name: str, sigma: np.ndarray) -> ObservationSet:
        """This set with one more named error term (a representativeness, a floor) in quadrature.

        Args:
            name: The term's name.
            sigma: The term [the values' units], broadcast to the values' shape.

        Returns:
            The set with the term added.
        """
        s = np.broadcast_to(np.asarray(sigma, float), self.values.shape).copy()
        return dataclasses.replace(self, sigma_terms={**self.sigma_terms, name: s})

    def where(self, keep: np.ndarray) -> ObservationSet:
        """This set restricted to ``keep``, the caller's cell set.

        The caller's cell set is a stratum, the dynamic ice or a common domain.
        The observations themselves are unchanged: an entry off ``keep`` leaves ``valid``, its value
        0.0 and its errors 1.0.

        Args:
            keep: ``(n_epochs, n_cells)`` bool.

        Returns:
            The restricted set.
        """
        valid = self.valid & np.asarray(keep, bool)
        z = ~valid[None]
        return dataclasses.replace(
            self,
            values=np.where(z, 0.0, self.values),
            sigma_terms={k: np.where(z, 1.0, s) for k, s in self.sigma_terms.items()},
            valid=valid,
        )


def from_series(
    name: str,
    quantity: str,
    series: list[CellSeries],
    *,
    form: tuple[str, npt.ArrayLike, int],
    cells: tuple[np.ndarray, Footprint | None],
) -> ObservationSet:
    """An observation set from one sampled series per component.

    The series are `grids.sample`'s output, in `QUANTITIES`' component order. Valid is joint: a cell
    counts at an epoch only where every component and every component's error is valid. Each series'
    error enters as the ``formal`` term. Superobbed series (`grids.superob`) pass their footprint,
    and the set's areas are the footprints'.

    Args:
        name: The set's name.
        quantity: A key of `QUANTITIES`.
        series: One `grids.CellSeries` per component.
        form: ``(operator, instants, case_start_year)``: how each epoch's model value is formed (one
            of `OPERATORS`), the epochs' instants [years from the case start], and the case's start
            year.
        cells: ``(cell_area, footprint)``: the case's cell areas [m²] and the superobbing footprint
            (None for a set sampled at cell centres).

    Returns:
        The set.

    Raises:
        ValueError: The series are not one per component, or a component carries no error.
    """
    cell_area, footprint = cells
    operator, instants, case_start_year = form
    comps = QUANTITIES[quantity]["components"]
    if len(series) != len(comps):
        raise ValueError(f"{quantity} has {len(comps)} component(s), got {len(series)} series")
    if any(s.error is None for s in series):
        raise ValueError(
            f"{name}: a component carries no error — attach the product's error, or state an "
            "assigned rule, before it becomes an observation"
        )
    valid = np.logical_and.reduce([s.valid for s in series])
    vals = np.stack([np.where(valid, s.values, 0.0) for s in series])
    err = np.stack([np.where(valid, cast("np.ndarray", s.error), 1.0) for s in series])
    src = dict(series[0].source)
    src["error_rule"] = series[0].error_rule
    return ObservationSet(
        name=name,
        quantity=quantity,
        values=vals,
        sigma_terms={"formal": err},
        valid=valid,
        epochs=series[0].epochs,
        operator=operator,
        instants=np.asarray(instants, float),
        case_start_year=int(case_start_year),
        cell_area=(
            np.asarray(cell_area, float) if footprint is None else footprint.area(cell_area)
        ),
        source=src,
        footprint=footprint,
    )


# ---- the case's target files, in the format the driver reads ------------------------------------
# `inversion.observations.VELOCITY_EPOCHS_FILE` / `SURFACE_EPOCHS_FILE`: restated rather than
# imported (`data/` imports no other layer) and held equal by a unit row
VELOCITY_EPOCHS_FILE = "velocity_epochs.nc"
SURFACE_EPOCHS_FILE = "surface_epochs.nc"


def _provenance(d: Dataset, obs: ObservationSet) -> None:
    """Write a set's provenance as a case file's attributes.

    Args:
        d: The open netCDF dataset.
        obs: The set.
    """
    files = obs.source.get("objects", [])
    d.source = str(obs.source.get("product", obs.name))
    d.source_files = ";".join(os.path.basename(str(f["uri"])) for f in files)
    d.source_sha256 = ";".join(str(f.get("identity", "")) for f in files)
    d.sampling = str(obs.source.get("sampling", ""))
    d.error_terms = ";".join(
        f"{k}: {obs.source.get('error_rules', {}).get(k, '')}" for k in obs.sigma_terms
    )


def write_velocity_epochs(
    out_dir: str, obs: ObservationSet, *, epoch_start_years: npt.ArrayLike, epoch_convention: str
) -> str:
    """Write a ``surface_velocity`` set as the case's `VELOCITY_EPOCHS_FILE`.

    The set is compared at an instant or through each epoch's mean. The file holds the variables,
    dtypes and fill of the staged case file, so
    `inversion.observations.surface_velocity_epochs_from_case` reads it unchanged; the epochs'
    instants are written, and the driver's ``--epoch-operator`` chooses how it compares them. The
    error is written as ``obs.sigma`` (every term in quadrature). A per-cell file: a superobbed set
    (a footprint) is refused.

    Args:
        out_dir: The case directory.
        obs: The velocity set.
        epoch_start_years: Each epoch's start year.
        epoch_convention: How an epoch is compared, written as the file's attribute.

    Returns:
        The file's path.

    Raises:
        ValueError: ``obs`` is not a velocity set at an instant or a window mean, or is superobbed.
    """
    from netCDF4 import Dataset

    if obs.quantity != "surface_velocity" or obs.operator not in ("instant", "window_mean"):
        raise ValueError(f"{obs.name}: {obs.quantity}/{obs.operator} is not a velocity epoch set")
    if obs.footprint is not None:
        raise ValueError(
            f"{obs.name}: the case's velocity file is per cell; this set is superobbed"
        )
    path = os.path.join(out_dir, VELOCITY_EPOCHS_FILE)
    sig = obs.sigma
    with Dataset(path, "w") as d:
        d.createDimension("nEpochs", obs.valid.shape[0])
        d.createDimension("nCells", obs.valid.shape[1])
        for name, arr in (
            ("observedSurfaceVelocityX", obs.values[0]),
            ("observedSurfaceVelocityY", obs.values[1]),
            ("observedSurfaceVelocityErrorX", np.where(obs.valid, sig[0], 0.0)),
            ("observedSurfaceVelocityErrorY", np.where(obs.valid, sig[1], 0.0)),
        ):
            var = d.createVariable(name, "f8", ("nEpochs", "nCells"))
            var[:] = np.asarray(arr)
            var.units = "m yr-1"
        d.createVariable("observedVelocityValid", "f8", ("nEpochs", "nCells"))[:] = np.asarray(
            obs.valid, float
        )
        d.createVariable("epochOffsetYears", "i4", ("nEpochs",))[:] = np.asarray(
            np.rint(obs.instants), dtype=np.int32
        )
        d.createVariable("epochStartYear", "i4", ("nEpochs",))[:] = np.asarray(epoch_start_years)
        d.case_start_year = int(obs.case_start_year)
        d.epoch_convention = epoch_convention
        _provenance(d, obs)
    return path


def write_surface_epochs(out_dir: str, obs: ObservationSet, *, epoch_years: npt.ArrayLike) -> str:
    """Write a ``surface_elevation_change`` set as the case's `SURFACE_EPOCHS_FILE`.

    The set is under the ``change`` operator. The file holds the staged case file's variables, read
    by `inversion.observations.surface_elevation_epochs_from_case` unchanged.

    Args:
        out_dir: The case directory.
        obs: The surface-change set.
        epoch_years: Each epoch's year.

    Returns:
        The file's path.

    Raises:
        ValueError: ``obs`` is not a surface-change set under ``change``, or is superobbed.
    """
    from netCDF4 import Dataset

    if obs.quantity != "surface_elevation_change" or obs.operator != "change":
        raise ValueError(f"{obs.name}: {obs.quantity}/{obs.operator} is not a surface-change set")
    if obs.footprint is not None:
        raise ValueError(f"{obs.name}: the case's surface file is per cell; this set is superobbed")
    path = os.path.join(out_dir, SURFACE_EPOCHS_FILE)
    with Dataset(path, "w") as d:
        d.createDimension("nEpochs", obs.valid.shape[0])
        d.createDimension("nCells", obs.valid.shape[1])
        v = d.createVariable("observedSurfaceElevationChange", "f8", ("nEpochs", "nCells"))
        v[:] = np.asarray(obs.values[0])
        v.units = "m"
        v = d.createVariable("observedSurfaceElevationChangeError", "f8", ("nEpochs", "nCells"))
        v[:] = np.where(obs.valid, obs.sigma[0], 0.0)
        v.units = "m"
        d.createVariable("observedSurfaceElevationValid", "f8", ("nEpochs", "nCells"))[:] = (
            np.asarray(obs.valid, float)
        )
        d.createVariable("epochOffsetYears", "i4", ("nEpochs",))[:] = np.asarray(
            np.rint(obs.instants), dtype=np.int32
        )
        d.createVariable("epochYear", "i4", ("nEpochs",))[:] = np.asarray(epoch_years)
        d.case_start_year = int(obs.case_start_year)
        d.epoch_convention = "epoch Y compared at model time Y.0 (the change since the case start)"
        _provenance(d, obs)
    return path


# ---- the general format: any set, every term, round-tripped -------------------------------------
def write(path: str, obs: ObservationSet) -> str:
    """Write any observation set to netCDF, with every error term, the epochs and the provenance.

    The bank a set is cited from; `read` is its inverse. The provenance is JSON. A superobbed set's
    last axis is ``nValues`` and its footprint is written beside it (``footprint_ptr`` /
    ``footprint_cell`` / ``footprint_weight``, the mesh's cell count and the rule as attributes); a
    sampled set's is ``nCells``.

    Args:
        path: The file to write.
        obs: The set.

    Returns:
        ``path``.
    """
    import json

    from netCDF4 import Dataset

    fp = obs.footprint
    ax = "nCells" if fp is None and obs.gates is None else "nValues"
    with Dataset(path, "w") as d:
        n_c, n_e, n_cells = obs.values.shape
        d.createDimension("nComponents", n_c)
        d.createDimension("nEpochs", n_e)
        d.createDimension(ax, n_cells)
        d.createVariable("values", "f8", ("nComponents", "nEpochs", ax))[:] = obs.values
        for k, s in obs.sigma_terms.items():
            d.createVariable(f"sigma_{k}", "f8", ("nComponents", "nEpochs", ax))[:] = s
        d.createVariable("valid", "i1", ("nEpochs", ax))[:] = obs.valid.astype(np.int8)
        d.createVariable("instants", "f8", ("nEpochs",))[:] = obs.instants
        d.createVariable("epoch_start", "f8", ("nEpochs",))[:] = [e.start for e in obs.epochs]
        d.createVariable("epoch_end", "f8", ("nEpochs",))[:] = [e.end for e in obs.epochs]
        d.createVariable("cell_area", "f8", (ax,))[:] = obs.cell_area
        if fp is not None:
            d.createDimension("nValuesPlusOne", fp.n_values + 1)
            d.createDimension("nFootprint", int(np.asarray(fp.cell).size))
            d.createVariable("footprint_ptr", "i8", ("nValuesPlusOne",))[:] = fp.ptr
            d.createVariable("footprint_cell", "i8", ("nFootprint",))[:] = fp.cell
            d.createVariable("footprint_weight", "f8", ("nFootprint",))[:] = fp.weight
            d.footprint_n_cells = int(fp.n_cells)
            d.footprint_rule = fp.rule
            if fp.overlap:
                d.footprint_overlap = 1
            if obs.frame is not None:
                d.createVariable("frame", "i1", ("nFootprint",))[:] = obs.frame.astype(np.int8)
        if obs.gates is not None:
            d.createDimension("nGate", int(np.asarray(obs.gates["value"]).size))
            for k in GATE_KEYS:
                a = np.asarray(obs.gates[k])
                d.createVariable(
                    f"gate_{k}", "i8" if k in ("value", "inner", "outer") else "f8", ("nGate",)
                )[:] = a
        d.set_name = obs.name
        d.quantity = obs.quantity
        d.operator = obs.operator
        d.case_start_year = int(obs.case_start_year)
        d.epoch_labels = json.dumps([e.label for e in obs.epochs])
        d.sigma_term_names = json.dumps(list(obs.sigma_terms))
        if obs.shared:
            d.shared_terms = json.dumps(list(obs.shared))
        if obs.shared_group is not None:
            d.createVariable("shared_group", "i8", (ax,))[:] = np.asarray(obs.shared_group)
        d.source_json = json.dumps(obs.source, default=str)
    return path


def read(path: str) -> ObservationSet:
    """Read a set `write` wrote.

    Args:
        path: The file.

    Returns:
        The set.
    """
    import json

    from netCDF4 import Dataset

    with Dataset(path) as d:
        labels = json.loads(d.epoch_labels)
        starts, ends = np.asarray(d["epoch_start"][:]), np.asarray(d["epoch_end"][:])
        fp = None
        if "footprint_ptr" in d.variables:
            fp = Footprint(
                ptr=np.asarray(d["footprint_ptr"][:], np.int64),
                cell=np.asarray(d["footprint_cell"][:], np.int64),
                weight=np.asarray(d["footprint_weight"][:], float),
                n_cells=int(d.footprint_n_cells),
                rule=str(d.footprint_rule),
                overlap=bool(getattr(d, "footprint_overlap", 0)),
            )
        return ObservationSet(
            name=str(d.set_name),
            quantity=str(d.quantity),
            values=np.asarray(d["values"][:], float),
            sigma_terms={
                k: np.asarray(d[f"sigma_{k}"][:], float) for k in json.loads(d.sigma_term_names)
            },
            valid=np.asarray(d["valid"][:]).astype(bool),
            epochs=tuple(Epoch(float(a), float(b), lab) for a, b, lab in zip(starts, ends, labels)),
            operator=str(d.operator),
            instants=np.asarray(d["instants"][:], float),
            case_start_year=int(d.case_start_year),
            cell_area=np.asarray(d["cell_area"][:], float),
            source=json.loads(d.source_json),
            footprint=fp,
            shared=tuple(json.loads(d.shared_terms)) if "shared_terms" in d.ncattrs() else (),
            gates=(
                {
                    k: np.asarray(
                        d[f"gate_{k}"][:], np.int64 if k in ("value", "inner", "outer") else float
                    )
                    for k in GATE_KEYS
                }
                if "gate_value" in d.variables
                else None
            ),
            shared_group=(
                np.asarray(d["shared_group"][:], np.int64)
                if "shared_group" in d.variables
                else None
            ),
            frame=np.asarray(d["frame"][:]).astype(bool) if "frame" in d.variables else None,
        )
