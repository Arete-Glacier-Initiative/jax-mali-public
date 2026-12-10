"""A gridded product on a region, and on a case's cells.

The general classes every source reads into and every target is built from.

* :class:`Region`: an EPSG:3031 box (the case's cells, padded), what a source reads.
* :class:`Epoch`: the time a value stands for, ``[start, end)`` in decimal years: an annual mosaic's
  July–June, a rate's fitting window, a static map's nominal date.
* :class:`GriddedField`: one quantity on a regular raster: values, its error (or a declared
  statement that the product carries none), the epochs, and provenance. Ascending axes, NaN where
  the product has no value: every source normalises to this before anything else.
* :class:`CellSet`: the case's cells (centres, areas) and the strata a comparison reads (grounded /
  floating at the case start, dynamic ice, the Dirichlet rim).
* :func:`sample`: a field onto cells by the staging rule: bilinear at cell centres
  (``RegularGridInterpolator``), a stencil touching a missing pixel is missing, a value is valid
  where it and its error are finite and the error strictly positive.
* :func:`transfer_cells`: a field on one MPAS mesh's cells onto another's, the staging rule: linear
  on the source's Delaunay triangulation, the nearest source cell outside its hull, nearest
  throughout for a label, and a destination cell that is a source cell takes that cell's own value.
* :func:`superob`: a field onto cells one independent value per entry, at the coarser of the
  product's resolution and the cell's: pixels finer than their cell are averaged into it, a pixel
  coarser than the cells it covers is one value over all of them, and the value's :class:`Footprint`
  says which cells the model is averaged over to form it. :func:`block_mean` first takes a product
  staged finer than it was measured (a coarse product upsampled) back to its own lattice.
* :func:`geometry_on_cells`: a start's thickness and bed onto a case's cells, the bed by each cell's
  mean and the class by flotation.
"""

from __future__ import annotations

import dataclasses
import types
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from typing import Any

    from scipy.spatial import cKDTree


@dataclasses.dataclass(frozen=True)
class Region:
    """An EPSG:3031 box, metres."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float

    @classmethod
    def around(cls, x: np.ndarray, y: np.ndarray, pad: float) -> Region:
        """The box around a set of points, padded.

        Args:
            x: The points' eastings (m).
            y: The points' northings (m).
            pad: The padding on every side (m).

        Returns:
            The box.
        """
        x, y = np.asarray(x, float), np.asarray(y, float)
        return cls(x.min() - pad, x.max() + pad, y.min() - pad, y.max() + pad)

    def window(self, x: np.ndarray, y: np.ndarray) -> tuple[slice, slice]:
        """``(rows, cols)`` slices of an axis pair (either orientation) covering the box.

        Args:
            x: The raster's eastings (m).
            y: The raster's northings (m).

        Returns:
            The row and column slices.

        Raises:
            ValueError: The box does not meet the raster.
        """
        ix = np.where((x >= self.xmin) & (x <= self.xmax))[0]
        iy = np.where((y >= self.ymin) & (y <= self.ymax))[0]
        if ix.size == 0 or iy.size == 0:
            raise ValueError(f"the region {self} does not meet the raster")
        return slice(int(iy.min()), int(iy.max()) + 1), slice(int(ix.min()), int(ix.max()) + 1)


@dataclasses.dataclass(frozen=True)
class Epoch:
    """``[start, end)`` in decimal years and the product's own label for it."""

    start: float
    end: float
    label: str

    @property
    def centre(self) -> float:
        """The epoch's midpoint, in decimal years."""
        return 0.5 * (self.start + self.end)


@dataclasses.dataclass(frozen=True)
class GriddedField:
    """One quantity on a regular raster window.

    ``values`` and ``error`` are ``(n_epochs, ny, nx)`` float64 on ascending ``x`` / ``y``
    cell-centre axes, NaN where the product has no value. ``error`` is None only when the product
    carries none, and ``error_rule`` then says so; a source that assigns an error (a constant, a
    function of another field) states the rule — an error is never silently invented. ``source`` is
    the provenance a target carries: the product, the objects read with their identities, the
    variables, the citation.
    """

    name: str
    units: str
    x: np.ndarray
    y: np.ndarray
    values: np.ndarray
    error: np.ndarray | None
    error_rule: str
    epochs: tuple[Epoch, ...]
    source: dict

    def __post_init__(self) -> None:
        """Check the values' shape against the axes and epochs, and the axes' order.

        Raises:
            ValueError: The values, epochs or error do not match the axes, or an axis is not
                strictly ascending.
        """
        if self.values.ndim != 3 or self.values.shape[1:] != (self.y.size, self.x.size):
            raise ValueError(
                f"{self.name}: values {self.values.shape} vs axes {self.y.size}x{self.x.size}"
            )
        if len(self.epochs) != self.values.shape[0]:
            raise ValueError(
                f"{self.name}: {len(self.epochs)} epochs for {self.values.shape[0]} slabs"
            )
        if self.error is not None and self.error.shape != self.values.shape:
            raise ValueError(f"{self.name}: error {self.error.shape} vs values {self.values.shape}")
        for a in (self.x, self.y):
            if a.size > 1 and not np.all(np.diff(a) > 0):
                raise ValueError(f"{self.name}: an axis is not strictly ascending")


def ascending(axis: np.ndarray, *arrays: np.ndarray, along: int = -2) -> tuple:
    """``(axis, *arrays)`` with ``axis`` made ascending, the arrays flipped to match.

    Products commonly store y descending and the interpolator needs it ascending.

    Args:
        axis: The axis.
        *arrays: The arrays on it.
        along: The arrays' dimension that runs along the axis.

    Returns:
        The ascending axis and the arrays, flipped where the axis was.
    """
    axis = np.asarray(axis, float)
    if axis.size > 1 and axis[0] > axis[-1]:
        return (axis[::-1], *(np.flip(a, axis=along) for a in arrays))
    return (axis, *arrays)


@dataclasses.dataclass(frozen=True)
class CellSet:
    """A case's cells: centres, areas, and the strata a comparison reads, at the case start."""

    x: np.ndarray
    y: np.ndarray
    area: np.ndarray
    thickness: np.ndarray
    bed: np.ndarray
    rim: np.ndarray
    grid: str = ""
    #: each cell's circumradius [m] — the largest centre-to-vertex distance of its polygon, the
    #: bound :func:`superob` admits a pixel by; None reads a regular hexagon's of the cell's area
    radius: np.ndarray | None = None

    @property
    def size(self) -> int:
        """The number of cells."""
        return int(self.x.size)

    def circumradius(self) -> np.ndarray:
        """:attr:`radius`, or a regular hexagon's of each cell's area, ``sqrt(2A / (3√3))``.

        Returns:
            Each cell's circumradius (m).
        """
        if self.radius is not None:
            return np.asarray(self.radius, float)
        return np.sqrt(2.0 * np.asarray(self.area, float) / (3.0 * np.sqrt(3.0)))

    def region(self, pad: float = 5.0e3) -> Region:
        """The box a source reads for these cells, padded by ``pad`` (m).

        Args:
            pad: The padding on every side (m).

        Returns:
            The box.
        """
        return Region.around(self.x, self.y, pad)


@dataclasses.dataclass(frozen=True)
class CellSeries:
    """A :class:`GriddedField` on a case's cells.

    ``(n_epochs, n_cells)`` values and error, and ``valid``: finite value, finite and strictly
    positive error (the staging rule). Invalid entries hold NaN; a target file writes them as the
    staged files do.
    """

    name: str
    units: str
    values: np.ndarray
    error: np.ndarray | None
    valid: np.ndarray
    error_rule: str
    epochs: tuple[Epoch, ...]
    source: dict


def sample(field: GriddedField, cells: CellSet) -> CellSeries:
    """``field`` at ``cells``' centres, bilinear; NaN poisons its stencil (the established rule).

    Args:
        field: The gridded field.
        cells: The case's cells.

    Returns:
        The field on the cells, each entry valid where its value and error are finite and the error
        strictly positive.
    """
    from scipy.interpolate import RegularGridInterpolator

    pts = np.column_stack([cells.y, cells.x])

    def at(a: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                RegularGridInterpolator(
                    (field.y, field.x), a[k], bounds_error=False, fill_value=np.nan
                )(pts)
                for k in range(a.shape[0])
            ]
        )

    v = at(field.values)
    e = at(field.error) if field.error is not None else None
    ok = np.isfinite(v)
    if e is not None:
        ok &= np.isfinite(e)
        ok &= np.where(ok, e, -1.0) > 0.0
    return CellSeries(
        field.name,
        field.units,
        np.where(ok, v, np.nan),
        None if e is None else np.where(ok, e, np.nan),
        ok,
        field.error_rule,
        field.epochs,
        field.source,
    )


#: what a destination cell that is a source cell takes (`transfer_cells`): ``own`` the source's own
#: value; ``interpolant`` the linear interpolant's arithmetic there, the replaced rule (a case whose
#: manifest names no ``at_source_cells`` was staged under it), kept to re-stage such a case
AT_SOURCE_CELLS: tuple[str, ...] = ("own", "interpolant")


def coincident_rows(src_xy: np.ndarray, dst_xy: np.ndarray) -> np.ndarray:
    """The row of ``src_xy`` whose centre is each ``dst_xy`` centre, ``-1`` where none is.

    Both coordinates are equal as floats: a cut culled from a mesh, or the mesh itself, keeps its
    cells' coordinates, so its cells are found exactly. (``x + iy`` sorts by ``x`` then ``y``, and
    an exact complex compare is an exact compare of both parts.)

    Args:
        src_xy: The source cells' centres, ``(n_src, 2)``.
        dst_xy: The destination cells' centres, ``(n_dst, 2)``.

    Returns:
        Each destination cell's source row, or ``-1``.
    """
    s = np.asarray(src_xy[:, 0], float) + 1j * np.asarray(src_xy[:, 1], float)
    d = np.asarray(dst_xy[:, 0], float) + 1j * np.asarray(dst_xy[:, 1], float)
    order = np.argsort(s, kind="stable")
    ss = s[order]
    pos = np.clip(np.searchsorted(ss, d), 0, max(ss.size - 1, 0))
    hit = ss[pos] == d if ss.size else np.zeros(d.size, bool)
    return np.where(hit, order[pos], -1)


def transfer_cells(
    meshes: tuple[np.ndarray, np.ndarray],
    values: np.ndarray,
    *,
    label: bool = False,
    valid: np.ndarray | None = None,
    at_source_cells: str = "own",
) -> np.ndarray:
    """``values`` on one mesh's cells onto another's (the staging rule).

    Linear on the source's Delaunay triangulation, the nearest source cell outside its hull; a
    ``label`` (an integer id: a basin, a mask) is nearest throughout, because a blend of two labels
    is a cell in neither. ``valid`` restricts both interpolants to the source cells whose value is a
    value of the field (a sentinel, a convention for 'none', is dropped).

    A destination cell that is a source cell takes the source's own value
    (``at_source_cells = 'own'``, the default): the interpolant's value there is that value, and the
    barycentric arithmetic returns it only to round-off, so a case whose cells are the mesh's would
    not carry the processed object's own values. ``interpolant`` is the replaced arithmetic, for
    re-staging a case staged under it.

    Args:
        meshes: ``(src_xy, dst_xy)``: the source and destination cells' centres, ``(n, 2)`` each.
        values: The field on the source cells.
        label: The field is a label, read nearest throughout.
        valid: The source cells whose value is a value of the field, or ``None`` for all.
        at_source_cells: What a destination cell that is a source cell takes (`AT_SOURCE_CELLS`).

    Returns:
        The field on the destination cells.

    Raises:
        ValueError: ``at_source_cells`` is not one of `AT_SOURCE_CELLS`.
    """
    src_xy, dst_xy = meshes
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

    if at_source_cells not in AT_SOURCE_CELLS:
        raise ValueError(
            f"at_source_cells must be one of {AT_SOURCE_CELLS}, got {at_source_cells!r}"
        )
    if valid is not None:
        src_xy, values = src_xy[valid], values[valid]
    near = NearestNDInterpolator(src_xy, values)
    if label:
        return near(dst_xy)
    out = LinearNDInterpolator(src_xy, values)(dst_xy)
    holes = ~np.isfinite(out) if out.ndim == 1 else ~np.isfinite(out).all(axis=-1)
    if holes.any():
        out[holes] = near(dst_xy[holes])
    if at_source_cells == "own":
        rows = coincident_rows(src_xy, dst_xy)
        hit = rows >= 0
        out[hit] = np.asarray(values)[rows[hit]]
    return out


# ---- one independent value per entry -------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Footprint:
    """Which cells each value of a set observes.

    Value ``i`` stands for the area-weighted mean of the model over cells
    ``cell[ptr[i]:ptr[i + 1]]`` with ``weight`` (each value's summing to 1): CSR, every cell in at
    most one value's footprint, so no cell is counted twice by one set. ``n_cells`` is the mesh's;
    ``rule`` how it was built. A set sampled at cell centres has none (value ``i`` is cell ``i``).

    ``overlap``: the values are declared to overlap (a split set's values inside their group's
    total), and the cost reads them through a precision that counts no cell twice
    (`inversion.observations.split_precision`). Each value's own cells stay distinct.
    """

    ptr: np.ndarray
    cell: np.ndarray
    weight: np.ndarray
    n_cells: int
    rule: str = ""
    overlap: bool = False

    def __post_init__(self) -> None:
        """Check the CSR structure, the cells and the weights.

        Raises:
            ValueError: ``ptr`` does not run over the cells, a value covers no cell, a cell is out
                of the mesh or counted twice, or the weights are not positive and summing to 1 per
                value.
        """
        ptr, cell, w = np.asarray(self.ptr), np.asarray(self.cell), np.asarray(self.weight)
        if ptr.ndim != 1 or ptr.size < 1 or ptr[0] != 0 or ptr[-1] != cell.size:
            raise ValueError(f"footprint: ptr must run 0 … {cell.size}")
        if np.any(np.diff(ptr) < 1):
            raise ValueError("footprint: every value covers at least one cell")
        if cell.shape != w.shape or (cell.size and (cell.min() < 0 or cell.max() >= self.n_cells)):
            raise ValueError("footprint: cell indices out of the mesh, or weights mis-shaped")
        if not self.overlap and np.unique(cell).size != cell.size:
            raise ValueError("footprint: a cell sits in two values' footprints")
        if self.overlap and any(
            np.unique(cell[a:b]).size != b - a for a, b in zip(ptr[:-1], ptr[1:])
        ):
            raise ValueError("footprint: a cell sits twice in one value's footprint")
        if cell.size and (np.any(w <= 0.0) or not np.allclose(np.add.reduceat(w, ptr[:-1]), 1.0)):
            raise ValueError("footprint: weights must be positive and sum to 1 per value")

    @property
    def n_values(self) -> int:
        """The number of values."""
        return int(np.asarray(self.ptr).size - 1)

    @property
    def row(self) -> np.ndarray:
        """``(nnz,)`` the value each footprint entry belongs to."""
        return np.repeat(np.arange(self.n_values), np.diff(np.asarray(self.ptr)))

    def area(self, cell_area: np.ndarray) -> np.ndarray:
        """``(n_values,)`` each value's footprint area.

        Args:
            cell_area: The mesh's cell areas, ``(n_cells,)``.

        Returns:
            Each value's footprint area.
        """
        a = np.asarray(cell_area, float)[np.asarray(self.cell)]
        return np.bincount(self.row, weights=a, minlength=self.n_values)

    def mean(self, field: np.ndarray) -> np.ndarray:
        """``(..., n_values)`` the footprint mean of a cell field ``(..., n_cells)`` (host).

        Args:
            field: The cell field.

        Returns:
            Each value's weighted mean of the field over its footprint.
        """
        f = np.asarray(field, float)[..., np.asarray(self.cell)] * np.asarray(self.weight)
        return np.add.reduceat(f, np.asarray(self.ptr)[:-1], axis=-1)

    @classmethod
    def identity(cls, n_cells: int) -> Footprint:
        """The footprint of a set sampled at cell centres: value ``i`` is cell ``i``.

        Args:
            n_cells: The mesh's number of cells.

        Returns:
            The identity footprint.
        """
        return cls(
            np.arange(n_cells + 1), np.arange(n_cells), np.ones(n_cells), n_cells, "identity"
        )

    def restricted(self, cells: np.ndarray, why: str) -> tuple[Footprint, np.ndarray]:
        """Each footprint cut to the cells in ``cells``, its weights renormalised over what remains.

        The values no such cell remains in keep their original cells (the structure stays valid) and
        are the caller's to drop.

        Args:
            cells: The cells kept, ``(n_cells,)`` bool.
            why: The reason, recorded in the rule.

        Returns:
            ``(footprint, empty)``: the cut footprint, and ``(n_values,)`` the values no kept cell
            remains in.
        """
        on = np.asarray(cells, bool)[np.asarray(self.cell)]
        row = self.row
        empty = np.bincount(row[on], minlength=self.n_values) == 0
        keep = on | empty[row]  # an emptied value keeps its cells
        w = np.where(on, np.asarray(self.weight), 0.0)
        tot = np.bincount(row, weights=w, minlength=self.n_values)
        w = np.where(empty[row], np.asarray(self.weight), w / np.where(tot > 0, tot, 1.0)[row])
        fp = Footprint(
            ptr=np.concatenate([[0], np.cumsum(np.bincount(row[keep], minlength=self.n_values))]),
            cell=np.asarray(self.cell)[keep],
            weight=w[keep],
            n_cells=self.n_cells,
            rule=f"{self.rule}; restricted to {why}",
        )
        return fp, empty


def superob_plan(x: np.ndarray, y: np.ndarray, cells: CellSet) -> tuple[Footprint, np.ndarray]:
    """The superob's structure for a raster's pixel lattice on ``cells``.

    ``x``, ``y`` are ascending centres at a regular spacing; the structure is static, the same for
    every epoch of a product:

    * each pixel belongs to the cell holding its centre — the nearest cell centre (an MPAS mesh is
      a Voronoi tessellation of its centres), and only within that cell's circumradius, so a pixel
      past the mesh's edge belongs to no cell;
    * a cell holding at least one pixel centre is a value — the mean of its pixels (the product
      finer than the cell there: several pixels; about as fine: one);
    * a cell holding none (the product coarser than the cell there) lies inside the pixel its
      centre falls in, and joins the footprint of the value that pixel belongs to — so a coarse
      pixel is one value over every cell it covers, never one per cell.

    Args:
        x: The pixel centres' eastings (m).
        y: The pixel centres' northings (m).
        cells: The case's cells.

    Returns:
        ``(footprint, member)``: the values' footprints (cell-area weights) and ``member``
        ``(ny, nx)``, the value each pixel is averaged into (−1: none).
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    pixel_ownership = _pixel_ownership(cells, x, y)
    iy = np.floor((cells.y - (y[0] - 0.5 * pixel_ownership.dy)) / pixel_ownership.dy).astype(int)
    on = (
        (pixel_ownership.held == 0)
        & (pixel_ownership.ix >= 0)
        & (pixel_ownership.ix < x.size)
        & (iy >= 0)
        & (iy < y.size)
    )
    joins = np.full(pixel_ownership.n, -1)
    joins[on] = pixel_ownership.member[
        np.clip(iy, 0, y.size - 1) * x.size + np.clip(pixel_ownership.ix, 0, x.size - 1)
    ][on]
    value_cells = np.concatenate([pixel_ownership.anchors, np.flatnonzero(joins >= 0)])
    value_rows = np.concatenate([np.arange(pixel_ownership.anchors.size), joins[joins >= 0]])
    order = np.lexsort((value_cells, value_rows))
    value_cells, value_rows = value_cells[order], value_rows[order]
    a = np.asarray(cells.area, float)[value_cells]
    tot = np.bincount(value_rows, weights=a, minlength=pixel_ownership.anchors.size)
    ptr = np.concatenate(
        [[0], np.cumsum(np.bincount(value_rows, minlength=pixel_ownership.anchors.size))]
    )
    fp = Footprint(
        ptr=ptr,
        cell=value_cells,
        weight=a / tot[value_rows],
        n_cells=pixel_ownership.n,
        rule=(
            f"superob: {x.size}x{y.size} pixels of {abs(pixel_ownership.dx):g} x "
            f"{abs(pixel_ownership.dy):g} m; a pixel belongs to the cell holding its centre "
            "(nearest centre, within its circumradius); a cell holding a pixel centre is a value "
            "(its pixels' mean), a cell holding none joins the value of the pixel its centre "
            "lies in; area weights"
        ),
    )
    return fp, pixel_ownership.member.reshape(y.size, x.size)


def _pixel_ownership(cells: CellSet, x: np.ndarray, y: np.ndarray) -> types.SimpleNamespace:
    """Each pixel's owning cell and value, and the pixel each unowning cell lies in.

    Args:
        cells: The case's cells.
        x: The pixel centres' eastings (m).
        y: The pixel centres' northings (m).

    Returns:
        ``anchors``, ``dx``, ``dy``, ``held``, ``ix``, ``member``, ``n``, by name.

    Raises:
        ValueError: The raster's spacing is not regular.
    """
    from scipy.spatial import cKDTree

    dx = float(np.diff(x).mean()) if x.size > 1 else 1.0
    dy = float(np.diff(y).mean()) if y.size > 1 else 1.0
    for a, d in ((x, dx), (y, dy)):
        if a.size > 1 and not np.allclose(np.diff(a), d, rtol=1e-9, atol=1e-6):
            raise ValueError("superob_plan: the raster's spacing is not regular")
    n = cells.size
    yy, xx = np.meshgrid(y, x, indexing="ij")
    dist, near = cKDTree(np.column_stack([cells.x, cells.y])).query(
        np.column_stack([xx.ravel(), yy.ravel()])
    )
    inside = dist <= cells.circumradius()[near]
    owner = np.where(inside, near, -1)  # (ny * nx,) the cell holding each pixel
    held = np.bincount(owner[inside], minlength=n)
    anchors = np.flatnonzero(held > 0)
    value_of_cell = np.full(n, -1)
    value_of_cell[anchors] = np.arange(anchors.size)
    member = np.where(inside, value_of_cell[np.maximum(owner, 0)], -1)
    # a cell holding no pixel centre: the pixel its centre lies in, and that pixel's value
    ix = np.floor((cells.x - (x[0] - 0.5 * dx)) / dx).astype(int)
    return types.SimpleNamespace(
        anchors=anchors, dx=dx, dy=dy, held=held, ix=ix, member=member, n=n
    )


def superob(
    field: GriddedField, cells: CellSet, plan: tuple | None = None
) -> tuple[CellSeries, Footprint]:
    """``field`` onto ``cells`` one value per independent footprint (`superob_plan`).

    Per epoch, each value the mean of its valid pixels (finite value, finite and strictly positive
    error — `sample`'s rule), its error the mean of those pixels' errors (their errors taken as
    correlated within one footprint: no product here states its pixels' errors independent at the
    scale of a cell), valid where at least one pixel is.

    Args:
        field: The gridded field.
        cells: The case's cells.
        plan: A structure built for the same lattice (`superob_plan`'s), or ``None`` to build it.

    Returns:
        The series on the values (``(n_epochs, n_values)``) and the footprint.

    Raises:
        ValueError: The plan's lattice is not the field's.
    """
    fp, member = superob_plan(field.x, field.y, cells) if plan is None else plan
    if member.shape != field.values.shape[1:]:
        raise ValueError(f"{field.name}: the plan's lattice {member.shape} is not the field's")
    nv = fp.n_values
    m = member.ravel()
    vals, errs, valid = [], [], []
    for k in range(field.values.shape[0]):
        v = field.values[k].ravel()
        ok = np.isfinite(v) & (m >= 0)
        e = None
        if field.error is not None:
            e = field.error[k].ravel()
            ok &= np.isfinite(e)
            ok &= np.where(ok, e, -1.0) > 0.0
        cnt = np.bincount(m[ok], minlength=nv)
        good = cnt > 0
        den = np.where(good, cnt, 1)
        vals.append(np.where(good, np.bincount(m[ok], weights=v[ok], minlength=nv) / den, np.nan))
        if e is not None:
            errs.append(
                np.where(good, np.bincount(m[ok], weights=e[ok], minlength=nv) / den, np.nan)
            )
        valid.append(good)
    src = dict(field.source)
    src["sampling"] = fp.rule + "; value = mean of its valid pixels, error = their mean error"
    return (
        CellSeries(
            field.name,
            field.units,
            np.stack(vals),
            None if field.error is None else np.stack(errs),
            np.stack(valid),
            field.error_rule,
            field.epochs,
            src,
        ),
        fp,
    )


def block_mean(field: GriddedField, spacing: float) -> GriddedField:
    """A product staged on a lattice finer than it was measured on, back on its own.

    Blocks of ``k = spacing / dx`` pixels a side, each block the mean of its finite pixels (and of
    their errors), NaN where none. The phase is read off the data, not assumed: across a block
    boundary a nearest-neighbour upsample's neighbours differ and inside a block they are equal, so
    the boundary is the phase whose equal-neighbour fraction is lowest, and it is refused unless
    that phase reads below 0.1 while every other phase reads above 0.9, in x and in y.

    Args:
        field: The staged product.
        spacing: The product's own spacing (m).

    Returns:
        The product on its own lattice.

    Raises:
        ValueError: ``spacing`` is not a whole number of the staged pixels, or the data show no
            block structure.
    """
    import warnings

    dx = float(np.diff(field.x).mean())
    dy = float(np.diff(field.y).mean())
    k = int(round(spacing / dx))
    if k < 2 or abs(k * dx - spacing) > 1e-6 * spacing or abs(abs(dy) - dx) > 1e-6 * dx:
        raise ValueError(f"{field.name}: {spacing} m is not a whole number of {dx} m pixels")
    a, phase = _block_phase(field, k)
    px, py = phase
    nx = (a.shape[2] - px) // k
    ny = (a.shape[1] - py) // k

    def blocks(arr: np.ndarray) -> np.ndarray:
        sub = arr[:, py : py + ny * k, px : px + nx * k].reshape(arr.shape[0], ny, k, nx, k)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # an all-NaN block is NaN, as intended
            return np.nanmean(sub, axis=(2, 4))

    vals = blocks(field.values)
    err = None if field.error is None else blocks(field.error)
    x = field.x[px : px + nx * k].reshape(nx, k).mean(axis=1)
    y = field.y[py : py + ny * k].reshape(ny, k).mean(axis=1)
    src = {**field.source, "native_lattice": f"{k}x{k} blocks of {dx:g} m (phase {px}, {py})"}
    return dataclasses.replace(field, x=x, y=y, values=vals, error=err, source=src)


def _block_phase(field: GriddedField, k: int) -> tuple:
    """The block boundary's phase in x and in y, read off the equal-neighbour fractions.

    Args:
        field: The staged product.
        k: The block's side, in staged pixels.

    Returns:
        ``(a, phase)``: the product's values, and the first pixel of a whole block along x and y.

    Raises:
        ValueError: An axis shows no ``k``-pixel block structure.
    """
    a = field.values
    phase = []
    for axis in (2, 1):
        n_b = a.shape[axis] - 1  # boundaries between pixel j and j + 1
        p0 = np.take(a, np.arange(1, n_b + 1), axis=axis)
        p1 = np.take(a, np.arange(0, n_b), axis=axis)
        ok = np.isfinite(p0) & np.isfinite(p1)
        eq = (p0 == p1) & ok
        frac: Any = []  # the phases' fractions, a list and then their array
        for p in range(k):
            sel = np.flatnonzero((np.arange(n_b) % k) == p)
            frac.append(
                np.take(eq, sel, axis=axis).sum() / max(np.take(ok, sel, axis=axis).sum(), 1)
            )
        frac = np.asarray(frac)
        j = int(np.argmin(frac))
        if frac[j] >= 0.1 or np.delete(frac, j).min() <= 0.9:
            raise ValueError(
                f"{field.name}: no {k}-pixel block structure along axis {axis} "
                f"(equal-neighbour fraction by phase {np.round(frac, 3).tolist()})"
            )
        phase.append((j + 1) % k)  # the first pixel of a whole block
    return a, phase


def geometry_on_cells(
    raster: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, CellSet],
    *,
    rho_ice: float,
    rho_ocean: float,
    step: float = 250.0,
    rows_per_chunk: int = 512,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """A start's thickness and bed onto ``cells``.

    The fields are ``(ny, nx)`` on the ascending pixel centres ``x``, ``y``:

    * the fields are read bilinearly on a ``step`` lattice inside each cell (each point to its
      nearest cell centre, within the cell's circumradius: :func:`superob_plan`'s ownership);
    * the bed is the cell's own best estimate, the mean over its points, never chosen by class;
    * the class is carried by thickness and surface from that bed: the surface per pixel s = H +
      max(b, −(ρi/ρw) H) (the exact inverse of the flotation at ``rho_ice`` / ``rho_ocean``), the
      cell's surface the mean over its points, and its thickness the flotation of that surface on
      its bed, H = s − max(b, s − s ρw / (ρw − ρi));
    * the front keeps its ice: a cell is iced where any of its points is, no majority needed.

    A cell holding no point (off the raster) is NaN, the caller's to keep, and so is a cell holding
    a NaN pixel's footprint (``cells_read_nan``). The lattice is walked in row chunks with
    sequential accumulation (``np.add.at``), the same additions in the same order as one
    ``bincount`` over the whole lattice.

    The thickness is nonnegative: a negative pixel (a construction's thickness is negative where its
    adjusted surface lies below the bed) lowers a cell's mean surface below its mean bed, and the
    cell reads no thickness while holding iced points: the front rule broken silently.

    Args:
        raster: ``(x, y, thick, bed, cells)``: the pixel centres' eastings and northings (m), the
            thickness and bed on them (m), and the cells they are read onto.
        rho_ice: The ice density (kg m^-3).
        rho_ocean: The ocean density (kg m^-3).
        step: The lattice spacing (m).
        rows_per_chunk: The lattice rows read at once.

    Returns:
        ``(H, b, census)``: each cell's thickness and bed (m), and the census of the read.

    Raises:
        ValueError: A pixel's thickness is negative.
    """
    lattice_and_interpolants = _lattice_and_interpolants(raster, rho_ice, rho_ocean, step)
    cell_sums = _cell_sums(lattice_and_interpolants.n)
    for j0 in range(0, lattice_and_interpolants.ly.size, rows_per_chunk):
        gx, gy = np.meshgrid(
            lattice_and_interpolants.lx, lattice_and_interpolants.ly[j0 : j0 + rows_per_chunk]
        )
        lattice_points_owned = _lattice_points_owned(
            lattice_and_interpolants.circ, gx, gy, lattice_and_interpolants.tree
        )
        t, b, s = (
            lattice_and_interpolants.f_t(lattice_points_owned.p),
            lattice_and_interpolants.f_b(lattice_points_owned.p),
            lattice_and_interpolants.f_s(lattice_points_owned.p),
        )
        np.add.at(lattice_and_interpolants.npt, lattice_points_owned.c, 1.0)
        np.add.at(cell_sums.nice, lattice_points_owned.c, (t > 0.0).astype(float))
        np.add.at(cell_sums.b_sum, lattice_points_owned.c, b)
        np.add.at(cell_sums.s_sum, lattice_points_owned.c, s)
    held = lattice_and_interpolants.npt > 0
    b_cell = np.where(held, cell_sums.b_sum / np.maximum(lattice_and_interpolants.npt, 1), np.nan)
    s_cell = np.where(held, cell_sums.s_sum / np.maximum(lattice_and_interpolants.npt, 1), np.nan)
    tf = s_cell * rho_ocean / (rho_ocean - rho_ice)
    with np.errstate(invalid="ignore"):
        H = np.where(
            cell_sums.nice > 0, np.maximum(s_cell - np.maximum(b_cell, s_cell - tf), 0.0), 0.0
        )
    H = np.where(held, H, np.nan)
    census = {
        "lattice_m": step,
        "cells_held": int(held.sum()),
        "cells_iced": int((cell_sums.nice > 0).sum()),
        "cells_iced_under_half": int(
            ((cell_sums.nice > 0) & (2 * cell_sums.nice < lattice_and_interpolants.npt)).sum()
        ),
        "cells_iced_without_thickness": int(
            ((cell_sums.nice > 0) & np.isfinite(H) & ~(H > 0)).sum()
        ),
        "cells_read_nan": int((held & ~np.isfinite(H)).sum()),
        "rule": "bed: the cell's lattice mean; H: the flotation of the cell's mean surface on it; "
        "iced where any point is",
    }
    return H, b_cell, census


def _lattice_and_interpolants(
    raster: tuple, rho_ice: float, rho_ocean: float, step: float
) -> types.SimpleNamespace:
    """The flotation surface, the cells' tree, the interpolants and the lattice.

    Args:
        raster: ``(x, y, thick, bed, cells)``, as :func:`geometry_on_cells` takes it.
        rho_ice: The ice density (kg m^-3).
        rho_ocean: The ocean density (kg m^-3).
        step: The lattice spacing (m).

    Returns:
        ``circ``, ``f_b``, ``f_s``, ``f_t``, ``lx``, ``ly``, ``n``, ``npt``, ``tree``, by name.

    Raises:
        ValueError: A pixel's thickness is negative.
    """
    x, y, thick, bed, cells = raster
    from scipy.interpolate import RegularGridInterpolator
    from scipy.spatial import cKDTree

    if np.any(thick < 0.0):
        raise ValueError(
            f"{int((thick < 0.0).sum())} pixels of negative thickness: a cell holding ice would "
            "read none (read a start's case_thickness() or construction_thickness())"
        )
    surf = thick + np.maximum(bed, -(rho_ice / rho_ocean) * thick)
    n = cells.size
    tree = cKDTree(np.column_stack([cells.x, cells.y]))
    circ = cells.circumradius()
    f_t = RegularGridInterpolator((y, x), thick)
    f_b = RegularGridInterpolator((y, x), bed)
    f_s = RegularGridInterpolator((y, x), surf)
    lx = np.arange(x[0], x[-1] + 1e-6, step)
    ly = np.arange(y[0], y[-1] + 1e-6, step)
    npt = np.zeros(n)
    return types.SimpleNamespace(
        circ=circ, f_b=f_b, f_s=f_s, f_t=f_t, lx=lx, ly=ly, n=n, npt=npt, tree=tree
    )


def _cell_sums(n: int) -> types.SimpleNamespace:
    """The per-cell accumulators: iced points, bed sum and surface sum.

    Args:
        n: The number of cells.

    Returns:
        ``b_sum``, ``nice``, ``s_sum``, by name.
    """
    nice = np.zeros(n)
    b_sum = np.zeros(n)
    s_sum = np.zeros(n)
    return types.SimpleNamespace(b_sum=b_sum, nice=nice, s_sum=s_sum)


def _lattice_points_owned(
    circ: np.ndarray, gx: np.ndarray, gy: np.ndarray, tree: "cKDTree"
) -> types.SimpleNamespace:
    """A chunk's lattice points, each to its nearest cell within the cell's circumradius.

    Args:
        circ: Each cell's circumradius (m).
        gx: The chunk's eastings (m).
        gy: The chunk's northings (m).
        tree: The cells' centres as a k-d tree.

    Returns:
        ``c``, ``p``, by name: each kept point's cell, and its ``(y, x)``.
    """
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    d, c = cast("tuple[np.ndarray, np.ndarray]", tree.query(pts, workers=-1))
    inside = d <= circ[c]
    p, c = pts[inside][:, ::-1], c[inside]
    return types.SimpleNamespace(c=c, p=p)
