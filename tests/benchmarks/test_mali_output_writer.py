"""The writer is a mirror of the reader, and this is the round trip.

`solver/mali/output.py` carries a writer so a full FO run can produce the same output MALI produces:
the output layout and its transpose belong to the adapter, so it lives beside the reader.

**The gate is a round trip, not a schema inspection**, and the difference matters: a test that
asserted "the file has 18 time-varying variables" would pass on a file whose values were transposed,
mis-scaled or written to the wrong record. Write known arrays, read them back through
`open_output_state` — the same entry point every benchmark uses — and assert bitwise.

**The schema source is MALI's own file**, so this row also pins that nothing about the format is
invented here: the dimensions, dtypes, `units`, `long_name`, the static mesh block and MALI's ~200
global config attributes are all carried across, and the row asserts a sample of each.
"""

import os
import pathlib
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import Any

pytestmark = pytest.mark.benchmark


@pytest.fixture(scope="module")
def _schema() -> str:
    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if ref is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set — no MALI output to mirror")
    p = os.path.join(ref, "production", "hist_08", "output", "output_state_2000.nc")
    if not os.path.isfile(p):
        pytest.skip(f"MALI reference output not staged at {p}")
    return p


def test_the_writer_round_trips_bitwise_through_the_reader(
    _schema: str, tmp_path: pathlib.Path
) -> None:
    """The writer's file reads back bitwise through the reader, in MALI's schema.

    Args:
        _schema: MALI's output file, the schema.
        tmp_path: Where the file is written.
    """
    import netCDF4

    from jaxmali.solver.mali.output import open_output_state, read_xtime, write_output_state

    with cast("Any", netCDF4.Dataset(_schema)) as ds:
        n_cells = len(ds.dimensions["nCells"])
        n_if = len(ds.dimensions["nVertInterfaces"])
        static_names = [n for n, v in ds.variables.items() if "Time" not in v.dimensions]
        time_names = [n for n, v in ds.variables.items() if "Time" in v.dimensions]
        src_static = {n: np.asarray(ds[n][:]) for n in ("xCell", "areaCell", "cellsOnCell")}
        src_attrs = dict(ds.__dict__)
        src_units = {n: getattr(ds[n], "units", None) for n in ("thickness", "uReconstructX")}

    rng = np.random.default_rng(20260825)
    records = []
    for t in range(3):
        records.append(
            {
                "xtime": f"200{t}-01-01_00:00:00",
                "daysSinceStart": float(365 * t),
                "deltat": 2.6784e06 + t,
                "thickness": rng.standard_normal(n_cells) * 1000.0,
                "uReconstructX": rng.standard_normal((n_cells, n_if)) * 1e-4,
                "uReconstructY": rng.standard_normal((n_cells, n_if)) * 1e-4,
                "betaSolve": np.abs(rng.standard_normal(n_cells)) * 1e4,
                "cellMask": rng.integers(0, 1 << 12, n_cells).astype(np.int32),
            }
        )

    out = str(tmp_path / "output_state_2000.nc")
    write_output_state(out, records, schema_from=_schema, global_attrs={"source": "jax-mali FO"})

    ds = open_output_state(out)
    try:
        # 1. Values, bitwise, through the reader every benchmark uses.
        for t, rec in enumerate(records):
            for name in ("thickness", "uReconstructX", "uReconstructY", "betaSolve", "cellMask"):
                got = np.asarray(ds[name].isel(Time=t).values)
                assert np.array_equal(got, np.asarray(rec[name])), (
                    f"{name} at record {t} did not round-trip bitwise"
                )
            assert float(ds["daysSinceStart"].isel(Time=t)) == rec["daysSinceStart"]
        assert read_xtime(ds) == [r["xtime"] for r in records]

        # 2. The schema came from MALI, not from us.
        assert set(ds.dims) >= {"Time", "nCells", "nVertInterfaces", "nEdges", "nVertices"}
        assert len(ds["Time"]) == 3
        for n in static_names:
            assert n in ds.variables, f"static variable {n} was dropped"
        for n in time_names:
            assert n in ds.variables, f"time-varying variable {n} was dropped"
        for n, arr in src_static.items():
            assert np.array_equal(np.asarray(ds[n].values), arr), (
                f"static mesh variable {n} was not copied verbatim"
            )
        for n, u in src_units.items():
            assert ds[n].attrs.get("units") == u, f"{n} lost its units attribute"
        # MALI's config dump travels with the file; the override lands on top.
        assert ds.attrs["config_velocity_solver"] == src_attrs["config_velocity_solver"]
        assert ds.attrs["config_ice_density"] == src_attrs["config_ice_density"]
        assert ds.attrs["source"] == "jax-mali FO"
    finally:
        ds.close()


def test_an_omitted_field_leaves_a_readable_file(_schema: str, tmp_path: pathlib.Path) -> None:
    """An omitted field leaves a readable file, the field zero.

    A long run's value is mostly in surviving. A partial record must produce a file the reader
    opens, not a broken one — the FO run is hours long and a checkpoint that cannot be read is worth
    nothing.

    Args:
        _schema: MALI's output file, the schema.
        tmp_path: Where the file is written.
    """
    from jaxmali.solver.mali.output import open_output_state, write_output_state

    out = str(tmp_path / "partial.nc")
    write_output_state(
        out, [{"xtime": "2000-01-01_00:00:00", "daysSinceStart": 0.0}], schema_from=_schema
    )
    ds = open_output_state(out)
    try:
        assert len(ds["Time"]) == 1
        assert "thickness" in ds.variables
        # And the omitted fields are exactly zero, not uninitialised disk content.
        # The first version of this row asserted only that the file opened, and
        # the writer shipped returning |u|max = 4.4e+44 m/yr on records that
        # omitted the velocity — 15 of MALI's 18 time-varying variables were
        # garbage in the first real output it produced. Asserting readability is
        # not asserting a value.
        for name in ("thickness", "uReconstructX", "betaSolve", "surfaceSpeed", "cellMask"):
            arr = np.asarray(ds[name].isel(Time=0).values)
            assert np.all(arr == 0), (
                f"omitted field {name} is not zero-filled: "
                f"min {arr.min()}, max {arr.max()} — uninitialised NETCDF3 content"
            )
    finally:
        ds.close()


def test_the_xtime_decoder_reads_MALIs_OWN_file(_schema: str) -> None:
    """The xtime decoder reads MALI's own file: the external oracle.

    The one element the implementation does not supply: the round trip above is self-consistent by
    construction — it would pass if the writer and the decoder shared the same wrong convention.
    This row reads a file MALI wrote, so only the reference can satisfy it.

    It fires: the decoder's first version handled netCDF4's ``S1``-per-Time shape and was handed
    xarray's joined ``|S64`` scalar per Time instead, and returned four empty strings from this
    exact file while the round trip still passed.

    Args:
        _schema: MALI's output file.
    """
    from jaxmali.solver.mali.output import open_output_state, read_xtime

    ds = open_output_state(_schema)
    try:
        stamps = read_xtime(ds)
    finally:
        ds.close()
    assert stamps == [
        "2000-01-01_00:00:00",
        "2001-01-01_00:00:00",
        "2002-01-01_00:00:00",
        "2003-01-01_00:00:00",
    ], f"MALI's own xtime did not decode: {stamps}"


def test_the_velocity_write_back_inverts_the_gather_bitwise(_schema: str) -> None:
    """The velocity scatter is the gather's inverse, bitwise, and no two nodes collide.

    The FO run writes `uReconstructX/Y` in MALI's ``(nCells, nVertInterfaces)`` layout by scattering
    its nodal answer, and `assembly.fo_file_velocity` gathers the same layout back. The two are
    inverses or the output is silently transposed in the vertical.

    Asserted without a unit round trip, deliberately: writing m/yr -> m/s and reading back
    multiplies and divides by SECONDS_PER_YEAR, which is a 2.8e-14 floating-point artifact of the
    check rather than of the map, and folding it in would have turned a bitwise property into a
    banded one for no reason.

    And the scatter must not collide: every FEM node needs its own (cell, level) slot, or two nodes
    silently overwrite each other and the last writer wins.

    Args:
        _schema: MALI's output file, in its case's output directory.
    """
    import numpy as np

    from jaxmali.reference import named_config_modes
    from jaxmali.solver.fo.assembly import (
        apply_fo_modes,
        fo_file_velocity,
        fo_grid_at_state,
        fo_static,
    )

    template = os.path.dirname(os.path.dirname(_schema))
    static = apply_fo_modes(fo_static(template), named_config_modes("mali"))
    grid, _fields, fg = cast(
        "tuple", fo_grid_at_state(static, dyn_extent_width=static.dyn_extent_width)
    )
    n_if, n_cells = int(static.n_if), int(static.h_file.size)

    u_nodes = (
        np.random.default_rng(20260825).standard_normal((np.asarray(grid.coords).shape[0], 2))
        * 100.0
    )
    cell = np.asarray(fg.node_cell)
    file_lvl = (n_if - 1) - np.asarray(fg.node_level)

    key = cell.astype(np.int64) * n_if + file_lvl
    assert len(np.unique(key)) == len(key), (
        f"the scatter collides: {len(key)} nodes onto {len(np.unique(key))} "
        "(cell, level) slots — one node's velocity would overwrite another's"
    )

    ux = np.zeros((n_cells, n_if))
    uy = np.zeros((n_cells, n_if))
    ux[cell, file_lvl] = u_nodes[:, 0]
    uy[cell, file_lvl] = u_nodes[:, 1]
    back = fo_file_velocity(static, fg, urx=ux, ury=uy)

    real = (
        np.asarray(fg.node_real)
        if fg.node_real is not None
        else np.ones(u_nodes.shape[0], dtype=bool)
    )
    assert np.array_equal(back[real], u_nodes[real]), "the write-back is not the gather's inverse"
    if (~real).any():
        assert np.abs(back[~real]).max() == 0.0, "padded nodes must carry exactly zero"


# `petsc` marks a mechanism — this row constructs an FOBackend — and it is
# orthogonal to `benchmark`, which marks data availability. It builds no
# context and takes no Newton step, but the taxonomy is about the
# construction site, not the cost.
@pytest.mark.petsc
def test_the_backends_own_seed_scatter_is_the_uReconstruct_layout(_schema: str) -> None:
    """The backend's own seed scatter is MALI's ``uReconstruct`` layout, and its inverse is exact.

    The run's record (`runtime/records.py`, through `solver/mali/output.py`'s writer) writes
    `uReconstructX/Y` from `FOBackend.last_seed`, which is `seed_from_nodes(u*, fg)`. This pins that
    the backend's scatter is MALI's `(nCells, nVertInterfaces)` layout and its inverse is exact, so
    the driver needs no map of its own.

    A map built at the initial state and reused is safe only under the fixed capacity: the culled
    FEM changes shape every step, so its guard would fire and silently omit the velocity from every
    checkpoint of the run it matters for. `seed_index(fg)` is rebuilt from the current fg at every
    solve, which removes the hazard rather than detecting it, and removes a second copy of a
    construction `u_edge_from_nodes` already depends on.

    Args:
        _schema: MALI's output file, in its case's output directory.
    """
    import numpy as np

    from jaxmali.reference import named_config_modes
    from jaxmali.solver.fo.assembly import apply_fo_modes, fo_grid_at_state
    from jaxmali.solver.fo.head import FOBackend

    template = os.path.dirname(os.path.dirname(_schema))
    be = FOBackend(template)
    be.static = apply_fo_modes(be.static, named_config_modes("mali"))
    static = be.static
    grid, _fields, fg = cast(
        "tuple", fo_grid_at_state(static, dyn_extent_width=static.dyn_extent_width)
    )

    u_nodes = (
        np.random.default_rng(20260825).standard_normal((np.asarray(grid.coords).shape[0], 2))
        * 100.0
    )
    seed = be.seed_from_nodes(u_nodes, fg)

    # 1. MALI's layout, exactly.
    with __import__("netCDF4").Dataset(_schema) as ds:
        n_cells = len(ds.dimensions["nCells"])
        n_if = len(ds.dimensions["nVertInterfaces"])
        assert ds["uReconstructX"].dimensions == ("Time", "nCells", "nVertInterfaces")
    assert seed.shape == (n_cells, n_if, 2), f"seed shape {seed.shape} is not MALI's layout"

    # 2. The index pair is the file's level order, not the FEM's.
    assert np.array_equal(
        np.asarray(be.seed_index(fg)[1]), (n_if - 1) - np.asarray(fg.node_level)
    ), "the seed's vertical index is not the file's top-first order"

    # 3. Exact inverse on the real nodes — a permuted write would survive (1) and (2).
    back = be.seed_to_nodes(seed, fg)
    real = (
        np.asarray(fg.node_real)
        if fg.node_real is not None
        else np.ones(u_nodes.shape[0], dtype=bool)
    )
    assert np.array_equal(back[real], u_nodes[real]), "scatter/gather is not an exact inverse"
