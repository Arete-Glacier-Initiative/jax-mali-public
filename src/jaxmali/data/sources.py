"""The product sources: one declared class per product, in a registry.

A source states what is specific to its product and nothing else: where its objects live, which
variables carry the value and the error, how a file name or a time axis maps to an
:class:`~jaxmali.data.grids.Epoch`, the units conversion, and how an epoch's model value is formed
(`observations.OPERATORS`). Reading, windowing, sampling onto a case's cells and assembling the
4D-Var observation set are the base class's, written once, so a new product is one subclass
(`register` it, name its `quantity`), and every product reaches the cost through the same path.
This module holds the bases; a product's subclass registers itself where it is defined.

A source never invents an error. A product with an error field returns it; a product without one
returns ``error=None`` with ``error_rule`` saying so, and `observations.from_series` refuses to
make an observation of it until an error is attached by a stated rule (`with_error`).
"""

from __future__ import annotations

import dataclasses
import re
from typing import TYPE_CHECKING, ClassVar, Sequence, cast

import numpy as np

from jaxmali.data.access import Location, list_objects
from jaxmali.data.grids import (
    CellSeries,
    CellSet,
    Epoch,
    GriddedField,
    Region,
    ascending,
    block_mean,
    sample,
    superob,
    superob_plan,
)
from jaxmali.data.observations import ObservationSet, from_series

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    import xarray as xr

    from jaxmali.data.grids import Footprint

    class _SuperobMap(Protocol):
        """The map onto a case's cells by superob, with the footprint its first field set."""

        footprint: Footprint | None

        def __call__(self, f: GriddedField) -> CellSeries: ...


#: name -> source class; `register` fills it
SOURCES: dict[str, type] = {}


def register(cls: "type[Source]") -> "type[Source]":
    """Register a source class in :data:`SOURCES` under its ``name``: a class decorator.

    Args:
        cls: The source class.

    Returns:
        ``cls``.

    Raises:
        ValueError: Where the class declares no name, or its name is registered already.
    """
    if not getattr(cls, "name", ""):
        raise ValueError(f"{cls.__name__} declares no name")
    if cls.name in SOURCES:
        raise ValueError(f"source {cls.name!r} is registered twice")
    SOURCES[cls.name] = cls
    return cls


def read_raster(
    variable: tuple["xr.Dataset", str],
    region: Region,
    *,
    x: str = "x",
    y: str = "y",
    index: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A product variable's raster on a region's window, on ascending axes.

    The values are float64, NaN where the product's fill is (xarray applies ``_FillValue``).

    Args:
        variable: ``(ds, var)``, the product's dataset, read in place, and the variable's name.
        region: The region whose window is read.
        x: The name of the dataset's x axis.
        y: The name of the dataset's y axis.
        index: The index on a leading axis (an epoch) selected first; ``None`` for none.

    Returns:
        ``(x, y, values)``: the window's axes, ascending, and its values.
    """
    ds, var = variable
    xa, ya = np.asarray(ds[x].values, float), np.asarray(ds[y].values, float)
    rows, cols = region.window(xa, ya)
    da = ds[var]
    if index is not None:
        da = da[index]
    a = np.asarray(da[..., rows, cols].values, dtype=np.float64)
    yy, a = ascending(ya[rows], a)
    return xa[cols], yy, a


def _concat(parts: list) -> CellSeries:
    """Epoch-wise series of one component joined along the epoch axis.

    Each part is a :class:`~jaxmali.data.grids.CellSeries`; the provenance's object lists are
    concatenated.

    Args:
        parts: The series, in epoch order.

    Returns:
        The joined series, the first part's in every other attribute.
    """
    first = parts[0]
    src = dict(first.source)
    src["objects"] = [o for p in parts for o in p.source.get("objects", [])]
    return dataclasses.replace(
        first,
        values=np.concatenate([p.values for p in parts]),
        error=None if first.error is None else np.concatenate([p.error for p in parts]),
        valid=np.concatenate([p.valid for p in parts]),
        epochs=tuple(e for p in parts for e in p.epochs),
        source=src,
    )


def with_error(field: GriddedField, error: np.ndarray, rule: str) -> GriddedField:
    """A field with an error attached by a stated rule: the rule is carried, never implied.

    Args:
        field: The product's field.
        error: The error, broadcast to the field's values.
        rule: The rule that assigns it, carried as the field's ``error_rule``.

    Returns:
        The field with the error and its rule.
    """
    return dataclasses.replace(
        field, error=np.broadcast_to(error, field.values.shape).astype(float), error_rule=rule
    )


class Source:
    """One product.

    Subclasses declare the class attributes and implement :meth:`epochs` and :meth:`read`;
    :meth:`observations` is the whole path to an observation set.
    """

    name: ClassVar[str] = ""
    quantity: ClassVar[str] = ""
    product: ClassVar[str] = ""
    citation: ClassVar[str] = ""
    operator: ClassVar[str] = "instant"
    #: the lattice spacing the product was measured on [m] where it is staged finer (a
    #: nearest-neighbour upsample): a superob first takes it back (`grids.block_mean`); None: the
    #: staged lattice is the product's own
    native_spacing: ClassVar[float | None] = None

    def epochs(self) -> tuple[Epoch, ...]:
        """The product's epochs.

        Returns:
            Each epoch the product holds, in time order.

        Raises:
            NotImplementedError: In the base; a product's subclass implements it.
        """
        raise NotImplementedError(f"{type(self).__name__}: a product's subclass lists its epochs")

    def read(self, region: Region, epochs: Sequence[Epoch] | None = None) -> list[GriddedField]:
        """The product's component fields on a region, for some of its epochs.

        Args:
            region: The region whose window is read.
            epochs: The epochs read; all of the product's by default.

        Returns:
            One field per component, in `observations.QUANTITIES`' component order.

        Raises:
            NotImplementedError: In the base; a product's subclass implements it.
        """
        raise NotImplementedError

    @staticmethod
    def instants(epochs: Sequence[Epoch], case_start_year: int) -> np.ndarray:
        """The model instant each epoch is compared at, in years from the case's start.

        The base takes each epoch's centre; a subclass whose operator reads a window takes NaN.

        Args:
            epochs: The epochs.
            case_start_year: The case's start year.

        Returns:
            One instant per epoch.
        """
        return np.asarray([e.centre - case_start_year for e in epochs], float)

    def observations(
        self,
        cells: CellSet,
        *,
        case_start_year: int,
        epochs: Sequence[Epoch] | None = None,
        fields: list[GriddedField] | None = None,
        superob: bool = False,
    ) -> ObservationSet:
        """The product's observation set on a case's cells.

        The fields are read (or ``fields`` taken), sampled onto ``cells`` (`grids.sample`, the
        staging rule) and assembled into the set. Where the fields are not given they are read one
        epoch at a time: a fine monthly product's window is hundreds of MB per month, so stacking
        the rasters first would hold many GB; sampled, an epoch is a few hundred kB. Under
        ``superob`` each value is one independent footprint's instead (`grids.superob`, on the
        product's own lattice, :attr:`native_spacing`), the set carrying its footprint; one plan
        serves every epoch of the lattice, and an epoch on another lattice is refused.

        Args:
            cells: The case's cells.
            case_start_year: The case's start year.
            epochs: The epochs read; all of the product's by default.
            fields: The product's fields, already read, in place of a read.
            superob: Superob the fields onto the cells instead of sampling them.

        Returns:
            The observation set, its provenance carrying the formal error's rule.
        """
        onto = self._onto_cells(cells, superob)
        if fields is not None:
            series = [onto(f) for f in fields]
        else:
            region = cells.region()
            per = [
                [onto(f) for f in self.read(region, [e])]
                for e in (epochs if epochs is not None else self.epochs())
            ]
            series = [_concat([p[i] for p in per]) for i in range(len(per[0]))]
        eps = series[0].epochs
        obs = from_series(
            self.name,
            self.quantity,
            series,
            form=(self.operator, self.instants(eps, case_start_year), case_start_year),
            cells=(cells.area, cast("_SuperobMap", onto).footprint if superob else None),
        )
        src = dict(obs.source)
        src.setdefault("error_rules", {})["formal"] = series[0].error_rule
        return dataclasses.replace(obs, source=src)

    def _onto_cells(self, cells: CellSet, superob_: bool) -> "Callable[[GriddedField], CellSeries]":
        """The map from one of this product's fields to a series on a case's cells.

        The map is `grids.sample`, or under ``superob_`` `grids.superob` on the product's own
        lattice with one plan shared by every field it is handed (its ``footprint`` attribute set by
        the first).

        Args:
            cells: The case's cells.
            superob_: Superob instead of sampling.

        Returns:
            The map.
        """
        if not superob_:
            return lambda f: sample(f, cells)
        native = self.native_spacing

        class _Onto:
            footprint = None
            plan: tuple | None = None
            axes: tuple | None = None

            def __call__(self, f: GriddedField) -> CellSeries:
                if native is not None:
                    f = block_mean(f, native)
                if self.plan is None:
                    self.plan = superob_plan(f.x, f.y, cells)
                    self.footprint = self.plan[0]
                    self.axes = (f.x.copy(), f.y.copy())
                elif not (
                    np.array_equal(f.x, cast("tuple", self.axes)[0])
                    and np.array_equal(f.y, cast("tuple", self.axes)[1])
                ):
                    raise ValueError(f"{f.name}: an epoch on another lattice than the first's")
                return superob(f, cells, self.plan)[0]

        return _Onto()

    def _provenance(self, objects: list, variables: list) -> dict:
        return {
            "product": self.product,
            "citation": self.citation,
            "objects": objects,
            "variables": variables,
            "sampling": "bilinear at cell centres (RegularGridInterpolator)",
        }


class FileSeriesSource(Source):
    """A product delivered as one object per epoch under a prefix, matched by ``pattern``."""

    pattern: ClassVar[str] = ""

    def __init__(self, prefix: Location | str = "") -> None:
        """Locate the product's objects.

        Args:
            prefix: Where the objects live; the class's default prefix where empty.
        """
        loc = prefix if isinstance(prefix, Location) else Location(prefix or self._default_prefix())
        self.prefix = loc
        self._files: dict[Epoch, str] | None = None

    @classmethod
    def _default_prefix(cls) -> str:
        raise NotImplementedError(f"{cls.__name__}: a product's subclass names its default prefix")

    def _epoch_of(self, match: re.Match) -> Epoch:
        raise NotImplementedError(
            f"{type(self).__name__}: a product's subclass reads an epoch from its file name"
        )

    def files(self) -> dict[Epoch, str]:
        """The product's objects by epoch, listed once.

        Returns:
            Each epoch's object name, in order of the epochs' starts.
        """
        if self._files is None:
            out = {}
            for name in list_objects(self.prefix):
                m = re.match(self.pattern, name)
                if m:
                    out[self._epoch_of(m)] = name
            self._files = dict(sorted(out.items(), key=lambda kv: kv[0].start))
        return self._files

    def epochs(self) -> tuple[Epoch, ...]:
        """The product's epochs: those its objects' names match.

        Returns:
            Each epoch, in order of its start.
        """
        return tuple(self.files())
