"""The data layer: the observations an inversion fits, built from gridded products.

The layer holds the observations a (4D-Var-style) transient inversion fits, with their errors and
masks, read from the products where they live and assembled on a case's cells into the observation
sets the cost consumes. It does not store the products: a product is read in place (`access.py`),
and what the layer writes is a case's targets.

Its modules, each general and each extended by a subclass or a row rather than by an edit:

* `access.py`: where a product lives (a local path, S3, a public S3-compatible store) and how it is
  opened in place: by signature, HDF5 through h5netcdf, netCDF-3 by the lazy byte-range reader.
* `grids.py`: `Region`, `Epoch`, `GriddedField` (values, the product's error, epochs and
  provenance), `CellSet`, `sample` (the raster-to-cell rule), `transfer_cells` (the mesh-to-mesh
  rule), `superob` and its `Footprint` (one value per independent footprint) and `geometry_on_cells`
  (a start's thickness and bed on a case's cells).
* `sources.py`: the `Source` base and its registry (`SOURCES`), one declared class per product. A
  new product is one subclass: its name, quantity, location, variables, error rule and epoch rule.
* `observations.py`: `ObservationSet`, the data side of one cost term: its quantity, values, named
  error terms in quadrature, validity, epochs, the operator that forms the model's value, cell areas
  and provenance; `packed()` for a gather-based cost and `chi()` for the discrepancy statistic; the
  derived sets (a change, a rate, a window mean); the case's target files in the driver's own
  format; `QUANTITIES` and `OPERATORS`.

The package exports the product-reader base of `sources.py` (`Source`, `FileSeriesSource`, the
registry and its `register`, `read_raster` and `with_error`), imported on first use.

The direction: `data/` imports no other `jaxmali` layer (a product does not know the model, and
`tests/unit/test_architecture.py` refuses the objective and the optimizer here), and no model layer
imports `data/`. The objective (`inversion/`) consumes it, through the case's target files and
through the observation sets directly where it chooses. The S3 stack is the ``data`` extra, imported
lazily.
"""

# `sources` imports the layer's other modules, so its base is imported lazily: reading a grid does
# not load the product readers.
_SOURCE_NAMES = ("Source", "FileSeriesSource", "SOURCES", "register", "read_raster", "with_error")


#: name -> the module that defines it, imported on first use: importing the package loads none
#: of these modules
_LAZY = {
    "Footprint": "jaxmali.data.grids",
    "ObservationSet": "jaxmali.data.observations",
    "carried_back_surface": "jaxmali.data.derived",
    "change_from_rates": "jaxmali.data.derived",
    "change_over_windows": "jaxmali.data.derived",
    "change_since": "jaxmali.data.derived",
    "coincident_rows": "jaxmali.data.grids",
    "geometry_on_cells": "jaxmali.data.grids",
    "rates_from_levels": "jaxmali.data.derived",
    "screen_spikes": "jaxmali.data.derived",
    "transfer_cells": "jaxmali.data.grids",
    "window_means": "jaxmali.data.derived",
    "write_surface_epochs": "jaxmali.data.observations",
    "write_velocity_epochs": "jaxmali.data.observations",
}


def __getattr__(name: str) -> object:
    """Import a name of the package's modules on first use.

    The product-reader base is `jaxmali.data.sources`'s, and any other name is the
    module's that `_LAZY` maps it to.

    Args:
        name: The attribute requested of the package.

    Returns:
        The named class, registry or function.

    Raises:
        AttributeError: The package has no attribute of that name.
    """
    target = _LAZY.get(name)
    if target is not None:
        import importlib

        return getattr(importlib.import_module(target), name)
    if name in _SOURCE_NAMES:
        import jaxmali.data.sources as _sources

        return getattr(_sources, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
