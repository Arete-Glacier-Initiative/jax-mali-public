"""A case derived from production RUNS production's configuration.

A case staged from another study's namelist and deck carried five undeclared departures from
production: `config_thermal_solver = 'none'`, a `LandIce Viscosity` sublist with
`Flow Rate Type: Uniform`, basal friction `Power Exponent` 1/3 against 0.2, `Cubature Degree` 4
against 8, and 3 vertical levels against 5, every one the other study's own choice; nothing compared
a case to the production it was derived from.

These rows hold the case-level `refuse_config_delta`: a derived case declares its parent in
`derivation.jaxmali`, `core.config.case_departures` names every model option on which it departs
(the namelist outside its data half, the deck's leaves, the grid's vertical structure), and
`refuse_undeclared_departures` refuses an undeclared one, records a declared one in the census, and
refuses a stale declaration. Negative controls assert their injection landed before reading the
refusal.
"""

import json
import os
import pathlib
from typing import TYPE_CHECKING, Never, cast

import pytest

from jaxmali.core.config import (
    DERIVATION_FILENAME,
    case_departures,
    derivation_from_template,
    refuse_undeclared_departures,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from pathlib import Path
    from typing import Any

    import netCDF4
    import numpy

    from jaxmali.core.config import ForcingDigests

_NAMELIST = """&velocity_solver
    config_velocity_solver = 'FO'
/
&thermal_solver
    config_thermal_solver = 'temperature'
    config_thermal_calculate_bmb = .true.
/
&time_management
    config_start_time = '2000-01-01_00:00:00'
    config_stop_time = '2015-01-01_00:00:00'
    config_run_duration = 'none'
/
&io
    config_pio_num_iotasks = 0
/
&AM_regionalStats
    config_AM_regionalStats_enable = .true.
/
"""

_DECK = """%YAML 1.1
---
ANONYMOUS:
  Problem:
    LandIce BCs:
      BC 0:
        Basal Friction Coefficient:
          Type: Power Law
          Power Exponent: 0.2
    Cubature Degree: 8
...
"""


def _grid(path: str, fractions: tuple[float, ...]) -> None:
    from netCDF4 import Dataset

    with Dataset(path, "w", format="NETCDF3_64BIT_OFFSET") as g:
        g.createDimension("nVertLevels", len(fractions))
        g.createVariable("layerThicknessFractions", "f8", ("nVertLevels",))[:] = list(fractions)


def _case(
    root: "Path",
    name: str,
    *,
    namelist: str = _NAMELIST,
    deck: str = _DECK,
    fractions: tuple[float, ...] = (0.5, 0.5),
) -> "pathlib.Path":
    d = root / name
    d.mkdir()
    (d / "namelist.landice").write_text(namelist)
    (d / "albany_input.yaml").write_text(deck)
    _grid(str(d / "landice_grid.nc"), fractions)
    return d


def _derive(d: "pathlib.Path", parent: "str | Path", *departures: str) -> None:
    lines = [f"production_parent = {parent}"] + list(departures)
    (d / DERIVATION_FILENAME).write_text("\n".join(lines) + "\n")


def test_a_DERIVED_case_matches_its_production_parent_or_declares_each_departure(
    tmp_path: "pathlib.Path",
) -> None:
    """Seven clauses, because they fail differently.

    Args:
        tmp_path: A temporary directory.
    """
    census = str(tmp_path / "art")
    census_path = os.path.join(census, "config_delta_census.json")
    parent = _case(tmp_path, "parent")

    # (1) The positive control: a case that is the parent's configuration with only the data
    # half changed — the run length, an analysis member, an I/O option — departs on nothing,
    # and a case with no derivation file is its own configuration (a no-op).
    same = _case(
        tmp_path,
        "same",
        namelist=_NAMELIST.replace("2015-01-01", "2004-01-01")
        .replace("regionalStats_enable = .true.", "regionalStats_enable = .false.")
        .replace("config_pio_num_iotasks = 0", "config_pio_num_iotasks = 4"),
    )
    assert case_departures(str(same), str(parent)) == {}
    assert refuse_undeclared_departures(str(same), census_dir=census) == {}
    assert derivation_from_template(str(same)) is None
    _derive(same, parent)
    assert refuse_undeclared_departures(str(same), census_dir=census) == {}
    assert not os.path.exists(census_path), "a case with no departure must write no census row"

    # (2) The receipt, undeclared: thermal off with no reason refuses, naming the option.
    off = _case(tmp_path, "off", namelist=_NAMELIST.replace("'temperature'", "'none'"))
    assert "'none'" in (off / "namelist.landice").read_text(), "the injection did not land"
    _derive(off, parent)
    assert case_departures(str(off), str(parent)) == {
        "config_thermal_solver": ("'temperature'", "'none'")
    }
    with pytest.raises(ValueError, match="DERIVED CASE REFUSED"):
        refuse_undeclared_departures(str(off), census_dir=census)
    with pytest.raises(ValueError, match="config_thermal_solver"):
        refuse_undeclared_departures(str(off), census_dir=census)
    assert not os.path.exists(census_path), "a REFUSED case must leave no census row"

    # (3) DECLARED with a reason: proceeds and is recorded.
    _derive(off, parent, "departure.config_thermal_solver = the comparison case has no temperature")
    dep = refuse_undeclared_departures(str(off), census_dir=census)
    assert dep == {"config_thermal_solver": ("'temperature'", "'none'")}
    with open(census_path) as fh:
        runs = json.load(fh)["runs"]
    assert runs[-1]["delta"] == {"config_thermal_solver": ["'temperature'", "'none'"]}
    assert "comparison case" in runs[-1]["because"]

    # (4) The deck is compared leaf by leaf: the comparison deck's sublist, exponent and cubature.
    _assert_declared_departures(census, parent, same, tmp_path)


def _assert_declared_departures(
    census: "str",
    parent: "Path",
    same: "Path",
    tmp_path: "Path",
) -> "None":
    """Assert each departure a derived case declares, and the refusals of stale ones.

    Args:
        census: The census's artifact directory.
        parent: The production parent's case.
        same: The derived case that matches its parent.
        tmp_path: A temporary directory.
    """
    ua_deck = _DECK.replace("Power Exponent: 0.2", "Power Exponent: 0.3333").replace(
        "    Cubature Degree: 8",
        "    LandIce Viscosity:\n      Type: Glen's Law\n      Flow Rate Type: Uniform\n"
        "    Cubature Degree: 4",
    )
    assert "Uniform" in ua_deck and "Cubature Degree: 4" in ua_deck, "the injection did not land"
    ua = _case(tmp_path, "ua", deck=ua_deck)
    _derive(ua, parent)
    found = case_departures(str(ua), str(parent))
    assert set(found) == {
        "deck:Problem.Cubature Degree",
        "deck:Problem.LandIce BCs.BC 0.Basal Friction Coefficient.Power Exponent",
        "deck:Problem.LandIce Viscosity.Flow Rate Type",
        "deck:Problem.LandIce Viscosity.Type",
    }, found
    assert found["deck:Problem.Cubature Degree"] == (8, 4)
    with pytest.raises(ValueError, match="Cubature Degree"):
        refuse_undeclared_departures(str(ua), census_dir=census)

    # (5) The vertical structure is configuration: 3 levels against the parent's 2 refuses.
    lev = _case(tmp_path, "lev", fractions=(0.5, 0.3, 0.2))
    _derive(lev, parent)
    assert case_departures(str(lev), str(parent)) == {
        "grid:layerThicknessFractions": ([0.5, 0.5], [0.5, 0.3, 0.2])
    }
    with pytest.raises(ValueError, match="layerThicknessFractions"):
        refuse_undeclared_departures(str(lev), census_dir=census)

    # (6) A stale declaration is REFUSED too: a reason for a departure that is not there.
    _derive(same, parent, "departure.config_thermal_solver = stale")
    with pytest.raises(ValueError, match="not there"):
        refuse_undeclared_departures(str(same), census_dir=census)

    # (7) The derivation file itself: an unknown key, a missing parent, a parent that is
    # not a directory — each refused by name.
    (same / DERIVATION_FILENAME).write_text(f"production_parent = {parent}\nfoo = 1\n")
    with pytest.raises(ValueError, match="unknown key"):
        derivation_from_template(str(same))
    (same / DERIVATION_FILENAME).write_text("departure.x = y\n")
    with pytest.raises(ValueError, match="production_parent"):
        derivation_from_template(str(same))
    (same / DERIVATION_FILENAME).write_text("production_parent = /nonexistent/parent\n")
    with pytest.raises(ValueError, match="not a directory"):
        derivation_from_template(str(same))


def test_a_derivation_read_at_another_data_root_finds_its_parent_beside_the_case(
    tmp_path: pathlib.Path,
) -> None:
    """A parent named by the path its tree had when the case was staged is found where it is now.

    The derivation names ``/staged-elsewhere/data/reference/production/hist_08``, and the tree sits
    under another root. Four clauses: the parent is found under the case's ancestor and the case
    reads it; a parent that exists is read as named; a tail that names two directories is refused;
    one name alone is not a tail, so a parent matched only by its last component is refused.

    Args:
        tmp_path: A scratch data tree.
    """
    root = tmp_path / "moved-root"
    for d in ("reference/production", "cases/regional", "cases/solo"):
        (root / d).mkdir(parents=True)
    parent = _case(root / "reference" / "production", "hist_08")
    case = _case(root / "cases" / "regional", "derived")
    named = "/staged-elsewhere/data/reference/production/hist_08"
    assert not os.path.exists(named), "the named path exists here, so the row tests nothing"

    # (1) found beside the case, and read by the departures check
    _derive(case, named)
    assert cast("dict[Any, Any]", derivation_from_template(str(case)))["production_parent"] == str(
        parent
    )
    assert refuse_undeclared_departures(str(case), census_dir=str(tmp_path / "art")) == {}

    # (2) a parent that exists is read as the derivation names it
    _derive(case, parent)
    assert cast("dict[Any, Any]", derivation_from_template(str(case)))["production_parent"] == str(
        parent
    )

    # (3) the longest tail naming two directories is refused
    twin = root / "cases" / "reference" / "production"
    twin.mkdir(parents=True)
    _case(twin, "hist_08")
    _derive(case, named)
    with pytest.raises(ValueError, match="more than one"):
        derivation_from_template(str(case))

    # (4) one name alone is not a tail: 'solo' sits under the case's ancestor and is not taken
    _derive(case, "/staged-elsewhere/solo")
    with pytest.raises(ValueError, match="not a directory"):
        derivation_from_template(str(case))


# ---- The forcing half of a derivation, and a reference build's case names the reference ------

_FORCING_STREAMS = """<streams>
<immutable_stream name="input"
                  type="input"
                  filename_template="landice_grid.nc"
                  input_interval="initial_only"/>

<stream name="smb"
        type="input"
        filename_template="smb.nc"
        input_interval="0000-01-00_00:00:00"
        REFTIME
        runtime_format="single_file">
    <var name="sfcMassBal"/>
</stream>

<stream name="tf"
        type="input"
        filename_template="tf.nc"
        input_interval="0001-00-00_00:00:00"
        REFTIME
        runtime_format="single_file">
    <var name="ismip6shelfMelt_3dThermalForcing"/>
    <var name="ismip6shelfMelt_zOcean"/>
</stream>

<stream name="params"
        type="input"
        filename_template="params.nc"
        input_interval="initial_only"
        runtime_format="single_file">
    <var name="ismip6shelfMelt_basin"/>
    <var name="ismip6shelfMelt_deltaT"/>
    <var name="ismip6shelfMelt_gamma0"/>
</stream>
EXTRA
</streams>
"""

_RUNOFF_STREAM = """<stream name="runoff"
        type="input"
        filename_template="runoff.nc"
        input_interval="0000-01-00_00:00:00"
        reference_time="2000-01-01_00:00:00"
        runtime_format="single_file">
    <var name="ismip6Runoff"/>
</stream>"""


def _forcing_case(
    root: "Path",
    name: str,
    *,
    cells: "Sequence[int] | numpy.ndarray",
    months: "Iterable[int]",
    start: str,
    ref_time: bool = True,
    runoff: bool = False,
    interval: str | None = None,
) -> "pathlib.Path":
    """A case on ``cells`` of the reference mesh.

    A case on ``cells`` of the reference mesh (6 cells, ``x = 10 c``, ``y = 3 c``) and the monthly
    records ``months`` (0 = 2000-01) of a 2000-2001 forcing; the yearly TF on the years those span.

    Args:
        root: The directory the case is made in.
        name: The case's directory name.
        cells: The reference mesh's cells.
        months: The monthly records, 0 at 2000-01.
        start: The case's start time.
        ref_time: Whether the forcing streams state a reference time.
        runoff: Whether the case carries the runoff stream.
        interval: The forcing's input interval, or None for the streams' own.

    Returns:
        The case directory.
    """
    import numpy as np
    from netCDF4 import Dataset

    d = root / name
    d.mkdir()
    nml = _NAMELIST.replace("2000-01-01_00:00:00", start)
    (d / "namelist.landice").write_text(nml)
    (d / "albany_input.yaml").write_text(_DECK)
    st = _FORCING_STREAMS.replace(
        "REFTIME", 'reference_time="2000-01-01_00:00:00"' if ref_time else ""
    ).replace("EXTRA", _RUNOFF_STREAM if runoff else "")
    if interval:
        st = st.replace(
            'input_interval="0000-01-00_00:00:00"\n        ',
            f'input_interval="{interval}"\n        ',
            1,
        )
    (d / "streams.landice").write_text(st)
    cells = np.asarray(cells)
    n = cells.size

    def stamp(ds: "netCDF4.Dataset", labels: list[str]) -> None:
        ds.createDimension("Time", None)
        ds.createDimension("StrLen", 64)
        x = ds.createVariable("xtime", "S1", ("Time", "StrLen"))
        for k, t in enumerate(labels):
            x[k, :] = np.array(list(t.ljust(64)), "S1")

    with Dataset(str(d / "landice_grid.nc"), "w") as g:
        g.createDimension("nCells", n)
        g.createDimension("nVertLevels", 2)
        g.createVariable("xCell", "f8", ("nCells",))[:] = 10.0 * cells
        g.createVariable("yCell", "f8", ("nCells",))[:] = 3.0 * cells
        g.createVariable("layerThicknessFractions", "f8", ("nVertLevels",))[:] = [0.5, 0.5]
    labels = [f"{2000 + m // 12}-{m % 12 + 1:02d}-01_00:00:00" for m in months]
    with Dataset(str(d / "smb.nc"), "w") as f:
        f.createDimension("nCells", n)
        stamp(f, labels)
        f.createVariable("sfcMassBal", "f8", ("Time", "nCells"))[:] = [
            [1e-5 * (m + 1) + 1e-7 * c for c in cells] for m in months
        ]
    years = sorted({m // 12 for m in months})
    with Dataset(str(d / "tf.nc"), "w") as f:
        f.createDimension("nCells", n)
        f.createDimension("nISMIP6OceanLayers", 2)
        stamp(f, [f"{2000 + y}-01-01_00:00:00" for y in years])
        f.createVariable(
            "ismip6shelfMelt_3dThermalForcing", "f8", ("Time", "nCells", "nISMIP6OceanLayers")
        )[:] = [[[y + 0.1 * c + 0.01 * z for z in range(2)] for c in cells] for y in years]
        f.createVariable("ismip6shelfMelt_zOcean", "f8", ("nISMIP6OceanLayers",))[:] = [
            -30.0,
            -90.0,
        ]
    with Dataset(str(d / "params.nc"), "w") as f:
        f.createDimension("nCells", n)
        for v, k in (
            ("ismip6shelfMelt_basin", 1.0),
            ("ismip6shelfMelt_deltaT", 0.5),
            ("ismip6shelfMelt_gamma0", 2.0),
        ):
            f.createVariable(v, "f8", ("nCells",))[:] = k * (cells % 3)
    if runoff:
        with Dataset(str(d / "runoff.nc"), "w") as f:
            f.createDimension("nCells", n)
            stamp(f, labels)
            f.createVariable("ismip6Runoff", "f8", ("Time", "nCells"))[:] = 0.0
    return d


def test_a_FORCING_REFERENCEs_case_departs_on_its_FORCING_and_a_manifest_case_REACHES_a_reference(
    tmp_path: "pathlib.Path",
) -> None:
    """A parent that records its forcing makes the derived case's forcing part of its configuration.

    The record grid of every field read, and its content against the parent's at the case's cells
    and records — and a case carrying a reference's forcing must reach that reference through its
    parents. Eight clauses; every negative control asserts its injection landed.

    Args:
        tmp_path: A temporary directory.
    """
    import numpy as np

    from jaxmali.core.config import (
        FORCING_MANIFEST_FILENAME,
        REFERENCE_MARKER_FILENAME,
        record_forcing_digests,
        refuse_unreferenced_case,
        verify_forcing_lineage,
    )

    census = str(tmp_path / "art")
    ref = _forcing_case(
        tmp_path, "ref", cells=range(6), months=range(24), start="2000-01-01_00:00:00", runoff=True
    )
    record_forcing_digests(str(ref))
    (ref / REFERENCE_MARKER_FILENAME).write_text("name = reference\nmali_build = ff9d3cc150\n")
    # the case's window 2001-01 -> 2001-12 on four of the six cells, permuted; its streams carry no
    # reference time (MPAS anchors it at the start, 2001-01-01: the same monthly and yearly phase)
    cut: dict[str, Any] = dict(
        cells=[4, 1, 5, 2], months=range(12, 24), start="2001-01-01_00:00:00", ref_time=False
    )

    # (1) The positive control: the parent's own forcing on its cells and records departs on nothing
    # but the field it does not read (runoff), which it declares
    ok = _forcing_case(tmp_path, "ok", **cut)
    _derive(ok, ref, "departure.forcing:ismip6Runoff = the face melt is not run")
    lin = verify_forcing_lineage(str(ok))
    assert {v: e["differ"] for v, e in lin["variables"].items()} == {
        "ismip6shelfMelt_3dThermalForcing": 0,
        "ismip6shelfMelt_basin": 0,
        "ismip6shelfMelt_deltaT": 0,
        "ismip6shelfMelt_gamma0": 0,
        "ismip6shelfMelt_zOcean": 0,
        "sfcMassBal": 0,
    }, lin
    assert lin["variables"]["sfcMassBal"]["compared"] == 12 * 4
    dep = refuse_undeclared_departures(str(ok), census_dir=census)
    assert set(dep) == {"forcing:ismip6Runoff"}, dep
    assert dep["forcing:ismip6Runoff"] == ("0000-01-00_00:00:00@01_00:00:00", "grid")

    # (2) A field read on one side only, undeclared, refuses
    _derive(ok, ref)
    with pytest.raises(ValueError, match="forcing:ismip6Runoff"):
        refuse_undeclared_departures(str(ok), census_dir=census)
    _derive(ok, ref, "departure.forcing:ismip6Runoff = the face melt is not run")

    # (3) A painted value (the bare-land SMB paint's shape): refused on the content, passes declared
    paint = _painted_forcing_case(census, cut, ref, tmp_path)

    # (8) A case staged with a reference's forcing reaches a reference: a manifest case whose
    # parents never reach a marked reference refuses; through a chain that reaches it, it passes; a
    # marker that declares no MALI build marks no reference; a case without the manifest is not one
    (paint / FORCING_MANIFEST_FILENAME).write_text("{}")
    with pytest.raises(ValueError, match="CASE REFUSED"):
        refuse_unreferenced_case(str(paint))
    mid_ref = tmp_path / "ours"
    mid_ref.mkdir()
    _derive(mid_ref, ref)
    _derive(paint, mid_ref)
    assert refuse_unreferenced_case(str(paint)) == str(ref)
    (ref / REFERENCE_MARKER_FILENAME).write_text("name = reference\n")
    with pytest.raises(ValueError, match="CASE REFUSED"):
        refuse_unreferenced_case(str(paint))
    assert refuse_unreferenced_case(str(ok)) is None
    assert np.isfinite(lin["variables"]["sfcMassBal"]["compared"])

    # (9) Records past the parent's years (an experiment's forcing beyond the reference's): the case
    # reads 2001-2002 against a 2000-2001 parent. 2001's records are compared value for value and
    # 2002's, absent from the parent, count every value as differing; undeclared it refuses on the
    # content, declared it passes.
    past = _forcing_case(
        tmp_path,
        "past",
        cells=[4, 1, 5, 2],
        months=range(12, 36),
        start="2001-01-01_00:00:00",
        ref_time=False,
    )
    _derive(past, ref, "departure.forcing:ismip6Runoff = the face melt is not run")
    plin = verify_forcing_lineage(str(past))["variables"]
    assert (plin["sfcMassBal"]["differ"], plin["sfcMassBal"]["compared"]) == (12 * 4, 24 * 4), plin
    assert plin["sfcMassBal"]["records the parent lacks"] == 12, plin
    assert plin["ismip6shelfMelt_3dThermalForcing"]["records the parent lacks"] == 1, plin
    assert plin["ismip6shelfMelt_zOcean"]["differ"] == 0, plin
    with pytest.raises(ValueError, match=r"forcing:sfcMassBal:content"):
        refuse_undeclared_departures(str(past), census_dir=census)
    tf_dep = "departure.forcing:ismip6shelfMelt_3dThermalForcing:content = the experiment's TF"
    _derive(
        past,
        ref,
        "departure.forcing:ismip6Runoff = the face melt is not run",
        "departure.forcing:sfcMassBal:content = the experiment's SMB",
        tf_dep,
    )
    assert set(refuse_undeclared_departures(str(past), census_dir=census)) == {
        "forcing:ismip6Runoff",
        "forcing:sfcMassBal:content",
        "forcing:ismip6shelfMelt_3dThermalForcing:content",
    }


def _painted_forcing_case(
    census: "str",
    cut: "dict[str, Any]",
    ref: "Path",
    tmp_path: "Path",
) -> "Path":
    """A forcing case painted on one value, its lineage refusals asserted.

    Args:
        census: The census's artifact directory.
        cut: The derivation's settings.
        ref: The forcing reference's case.
        tmp_path: A temporary directory.

    Returns:
        A forcing file painted on one value.
    """
    from netCDF4 import Dataset

    from jaxmali.core.config import FORCING_LINEAGE_FILENAME, verify_forcing_lineage

    paint = _forcing_case(tmp_path, "paint", **cut)
    with Dataset(str(paint / "smb.nc"), "a") as f:
        f["sfcMassBal"][3, 2] = -0.00288888
    with Dataset(str(paint / "smb.nc")) as f:
        assert float(f["sfcMassBal"][3, 2]) == -0.00288888, "the injection did not land"
    _derive(paint, ref, "departure.forcing:ismip6Runoff = the face melt is not run")
    assert verify_forcing_lineage(str(paint))["variables"]["sfcMassBal"]["differ"] == 1
    with pytest.raises(ValueError, match=r"forcing:sfcMassBal:content"):
        refuse_undeclared_departures(str(paint), census_dir=census)
    _derive(
        paint,
        ref,
        "departure.forcing:ismip6Runoff = the face melt is not run",
        "departure.forcing:sfcMassBal:content = a declared paint",
    )
    assert "forcing:sfcMassBal:content" in refuse_undeclared_departures(
        str(paint), census_dir=census
    )

    # (4) A file changed after its lineage was verified refuses
    late = _forcing_case(tmp_path, "late", **cut)
    _derive(late, ref, "departure.forcing:ismip6Runoff = the face melt is not run")
    verify_forcing_lineage(str(late))
    assert refuse_undeclared_departures(str(late), census_dir=census).keys() == {
        "forcing:ismip6Runoff"
    }
    with Dataset(str(late / "tf.nc"), "a") as f:
        f["ismip6shelfMelt_3dThermalForcing"][0, 0, 0] += 1.0
    with pytest.raises(ValueError, match=r"forcing:ismip6shelfMelt_3dThermalForcing:content"):
        refuse_undeclared_departures(str(late), census_dir=census)

    # (5) No lineage: content never compared departs on every field read from a forcing stream
    bare = _forcing_case(tmp_path, "bare", **cut)
    _derive(bare, ref, "departure.forcing:ismip6Runoff = the face melt is not run")
    assert not os.path.exists(bare / FORCING_LINEAGE_FILENAME)
    with pytest.raises(ValueError, match="forcing:sfcMassBal:content"):
        refuse_undeclared_departures(str(bare), census_dir=census)

    # (6) An interval change (the SMB on a yearly grid) departs on the record grid
    yearly = _forcing_case(tmp_path, "yearly", interval="0001-00-00_00:00:00", **cut)
    assert (
        'input_interval="0001-00-00_00:00:00"'
        in (yearly / "streams.landice")
        .read_text()
        .split('<stream name="smb"', 1)[1]
        .split("</stream>", 1)[0]
    ), "the injection did not land"
    _derive(yearly, ref, "departure.forcing:ismip6Runoff = the face melt is not run")
    verify_forcing_lineage(str(yearly))
    found = case_departures(str(yearly), str(ref))
    assert set(found) == {"forcing:ismip6Runoff", "forcing:sfcMassBal"}, found
    assert found["forcing:sfcMassBal"] == (
        "0000-01-00_00:00:00@01_00:00:00",
        "0001-00-00_00:00:00@01-01_00:00:00",
    )
    with pytest.raises(ValueError, match="DERIVED CASE REFUSED"):
        refuse_undeclared_departures(str(yearly), census_dir=census)
    # ... and a reference time off the monthly phase does too (mid-month records)
    mid = _forcing_case(tmp_path, "mid", **cut)
    (mid / "streams.landice").write_text(
        (mid / "streams.landice")
        .read_text()
        .replace(
            'filename_template="smb.nc"',
            'filename_template="smb.nc"\n        reference_time="2000-01-15_00:00:00"',
        )
    )
    _derive(mid, ref, "departure.forcing:ismip6Runoff = the face melt is not run")
    verify_forcing_lineage(str(mid))
    found = case_departures(str(mid), str(ref))
    assert found["forcing:sfcMassBal"] == (
        "0000-01-00_00:00:00@01_00:00:00",
        "0000-01-00_00:00:00@15_00:00:00",
    ), found
    assert "forcing:sfcMassBal:content" not in found, found

    # (7) A parent that records no forcing (production's shape) keeps the comparison it had: no
    # forcing key, whatever the case's forcing is
    plain = _forcing_case(
        tmp_path, "plain", cells=range(6), months=range(24), start="2000-01-01_00:00:00"
    )
    _derive(paint, plain)
    assert not os.path.exists(plain / FORCING_LINEAGE_FILENAME)
    assert refuse_undeclared_departures(str(paint), census_dir=census) == {}
    return paint


def test_the_FORCING_DIGESTS_run_BESIDE_the_constructor_and_the_refusal_READS_them(
    tmp_path: "pathlib.Path", monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """The departure check digests every forcing file whose content stands on it.

    Seconds of reads in `Model.from_case` on a 4 km case. `forcing_digests_beside` starts them in a
    child process, `from_case` starts it where its refusal stood and refuses at its end, so the
    reads run beside the geometry builds. The child's digests are `forcing_digest`'s, the refusal
    reading them returns and refuses as the inline one, and a child that fails raises.

    Args:
        tmp_path: A temporary directory.
        monkeypatch: pytest's attribute and environment patcher.
    """
    import pathlib
    import subprocess

    from netCDF4 import Dataset

    import jaxmali
    from jaxmali.core import config as C

    census = str(tmp_path / "art")
    ref = _forcing_case(
        tmp_path, "ref", cells=range(6), months=range(24), start="2000-01-01_00:00:00", runoff=True
    )
    C.record_forcing_digests(str(ref))
    (ref / C.REFERENCE_MARKER_FILENAME).write_text("name = reference\nmali_build = ff9d3cc150\n")
    cut: dict[str, Any] = dict(
        cells=[4, 1, 5, 2], months=range(12, 24), start="2001-01-01_00:00:00", ref_time=False
    )
    runoff = "departure.forcing:ismip6Runoff = the face melt is not run"
    ok = _forcing_case(tmp_path, "ok", **cut)
    _derive(ok, ref, runoff)
    C.verify_forcing_lineage(str(ok))

    # (1) The child: started on exactly the fields whose content stands on a digest, with no MPI
    # rank's environment, the parent's own jaxmali first on its path
    seen: dict = {}
    real_popen = subprocess.Popen

    def popen(cmd: str, **kw: object) -> "subprocess.Popen":
        seen["cmd"], seen["env"] = cmd, kw["env"]
        return real_popen(cmd, **cast("Any", kw))

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setenv("PMI_RANK", "3")
    monkeypatch.setenv("HYDRA_CONTROL_FD", "9")
    fd = C.forcing_digests_beside(str(ok))
    assert sorted(v for _p, v in cast("ForcingDigests", fd).items) == [
        "ismip6shelfMelt_3dThermalForcing",
        "ismip6shelfMelt_basin",
        "ismip6shelfMelt_deltaT",
        "ismip6shelfMelt_gamma0",
        "ismip6shelfMelt_zOcean",
        "sfcMassBal",
    ], cast("ForcingDigests", fd).items
    assert "PMI_RANK" not in seen["env"] and "HYDRA_CONTROL_FD" not in seen["env"], seen["env"]
    src = str(pathlib.Path(jaxmali.__file__).resolve().parents[1])
    assert seen["env"]["PYTHONPATH"].split(os.pathsep)[0] == src, seen["env"]["PYTHONPATH"]

    # (2) Its digests are `forcing_digest`'s, and the refusal reading them is the inline refusal
    assert {k: cast("ForcingDigests", fd).digest(*k) for k in cast("ForcingDigests", fd).items} == {
        k: C.forcing_digest(*k) for k in cast("ForcingDigests", fd).items
    }
    inline = C.refuse_undeclared_departures(str(ok), census_dir=census)
    assert C.refuse_undeclared_departures(str(ok), census_dir=census, digests=fd) == inline
    assert set(inline) == {"forcing:ismip6Runoff"}, inline

    # (3) A file changed since its lineage, digested by the child, refuses as inline
    late = _forcing_case(tmp_path, "late", **cut)
    _derive(late, ref, runoff)
    C.verify_forcing_lineage(str(late))
    with Dataset(str(late / "tf.nc"), "a") as f:
        f["ismip6shelfMelt_3dThermalForcing"][0, 0, 0] += 1.0
    fd_late = C.forcing_digests_beside(str(late))
    with pytest.raises(ValueError, match=r"forcing:ismip6shelfMelt_3dThermalForcing:content"):
        C.refuse_undeclared_departures(str(late), census_dir=census, digests=fd_late)

    # (4) NC: a child that FAILS raises; a digest is never assumed
    gone = str(tmp_path / "gone.nc")
    with pytest.raises(RuntimeError, match="the forcing digests' child failed"):
        C.ForcingDigests([(gone, "sfcMassBal")]).digest(gone, "sfcMassBal")
    # a field the child was not handed is digested in the caller
    k0 = cast("ForcingDigests", fd).items[0]
    assert C.ForcingDigests([]).digest(*k0) == C.forcing_digest(*k0)
    # a case with no production parent starts nothing
    assert C.forcing_digests_beside(str(ref)) is None

    # (5) The placement: `from_case` starts the digests before its geometry builds and refuses,
    # reading them, after the builds
    _assert_digests_beside_constructor()


def _assert_digests_beside_constructor() -> "None":
    """Assert from_case computes the forcing digests and the refusal reads them."""
    import ast
    import pathlib

    import jaxmali

    tree = ast.parse(pathlib.Path(jaxmali.__file__).with_name("model.py").read_text())
    defs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}

    def calls(fn: "ast.FunctionDef") -> "dict[str | None, list[tuple[int, ast.Call]]]":
        found: "dict[str | None, list[tuple[int, ast.Call]]]" = {}
        for n in ast.walk(fn):
            if isinstance(n, ast.Call):
                f = n.func
                name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
                found.setdefault(name, []).append((n.lineno, n))
        return found

    lines = calls(defs["from_case"])
    # the geometry builds, each in the stage `from_case` calls
    stages = {
        "_case_grids": "load_mpas_mesh",
        "_thermal_composition": "fct_geometry_from_grid",
        "_composition_data": "crevasse_grid_from_grid",
    }
    for stage, build in stages.items():
        assert build in calls(defs[stage]), f"{stage} does not build {build}"
    builds = [ln for k in stages for ln, _ in lines[k]]
    assert max(ln for ln, _ in lines["forcing_digests_beside"]) < min(builds), lines.keys()
    (ref_line, ref_call), *more = lines["refuse_undeclared_departures"]
    assert not more and ref_line > max(builds), "the refusal is not after the builds"
    assert "digests" in {k.arg for k in ref_call.keywords}, "the refusal does not read the digests"


def test_a_lineage_IDENTIFIED_BY_FILE_reads_no_forcing_value_and_REFUSES_a_file_that_moved(
    tmp_path: "pathlib.Path", monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """A lineage by file decides a derived case's forcing from each file's identity.

    A lineage by file decides a derived case's forcing from each file's identity (real path, size,
    record times) and the two grids' cells, reading no forcing value, at staging and at the
    constructor. Five clauses; every negative control asserts its injection landed.

    Args:
        tmp_path: A temporary directory.
        monkeypatch: pytest's attribute and environment patcher.
    """
    import re

    import numpy as np
    from netCDF4 import Dataset

    from jaxmali.core import config as C

    census = str(tmp_path / "art")
    ref = _forcing_case(
        tmp_path, "ref", cells=range(6), months=range(24), start="2000-01-01_00:00:00", runoff=True
    )
    C.record_forcing_digests(str(ref))
    (ref / C.REFERENCE_MARKER_FILENAME).write_text("name = reference\nmali_build = ff9d3cc150\n")
    runoff = "departure.forcing:ismip6Runoff = the face melt is not run"
    fields = {
        "ismip6shelfMelt_3dThermalForcing",
        "ismip6shelfMelt_basin",
        "ismip6shelfMelt_deltaT",
        "ismip6shelfMelt_gamma0",
        "ismip6shelfMelt_zOcean",
        "sfcMassBal",
    }

    def linked(
        name: str,
        cells: "Sequence[int]" = range(6),
        files: tuple[str, ...] = ("smb.nc", "tf.nc", "params.nc"),
        *declared: str,
    ) -> "pathlib.Path":
        d = _forcing_case(
            tmp_path, name, cells=cells, months=range(24), start="2000-01-01_00:00:00"
        )
        for f in files:
            (d / f).unlink()
            (d / f).symlink_to(ref / f)
        _derive(d, ref, runoff, *declared)
        return d

    def departures(d: "pathlib.Path") -> set:
        try:
            return set(C.refuse_undeclared_departures(str(d), census_dir=census))
        except ValueError as e:
            return {"REFUSED", *re.findall(r"forcing:[A-Za-z0-9_]+(?::[a-z]+)?", str(e))}

    # No value is digested, at staging or at the check
    def no_digest(*_a: object) -> Never:
        raise AssertionError("a forcing value was digested")

    monkeypatch.setattr(C, "forcing_digest", no_digest)

    # (1) The positive control: the parent's own files on its cells in order depart on nothing but
    # the field the case does not read, and the constructor starts no digest
    same = linked("same")
    doc = C.verify_forcing_lineage(str(same), by="file")
    assert doc["by"] == "file" and doc["cells"]["the parent's, in order"], doc["cells"]
    assert {v for v, e in doc["variables"].items() if e["same file"]} == fields, doc["variables"]
    assert doc["variables"]["sfcMassBal"]["identity"]["records"] == 24
    assert C.forcing_digests_beside(str(same)) is None
    assert departures(same) == {"forcing:ismip6Runoff"}

    # (2) Another file of equal values departs on content by file, its values never compared (the
    # test's own oracle: the two files' values are equal); declared, it is accepted
    copy = linked("copy", range(6), ("tf.nc", "params.nc"))
    with Dataset(str(copy / "smb.nc")) as a, Dataset(str(ref / "smb.nc")) as b:
        assert np.array_equal(a["sfcMassBal"][:], b["sfcMassBal"][:])
    assert not os.path.samefile(copy / "smb.nc", ref / "smb.nc")
    C.verify_forcing_lineage(str(copy), by="file")
    assert departures(copy) == {"REFUSED", "forcing:sfcMassBal:content"}
    _derive(copy, ref, runoff, "departure.forcing:sfcMassBal:content = the experiment's file")
    assert departures(copy) == {"forcing:ismip6Runoff", "forcing:sfcMassBal:content"}

    # (3) NC: a file that moved since its lineage is an identity departure, refused though its
    # content is declared: a record appended to the case's own file
    with Dataset(str(copy / "smb.nc"), "a") as f:
        f["xtime"][24, :] = np.array(list("2002-01-01_00:00:00".ljust(64)), "S1")
        f["sfcMassBal"][24, :] = 0.0
    assert C.forcing_identity(str(copy / "smb.nc"))["records"] == 25  # the injection landed
    assert departures(copy) == {"REFUSED", "forcing:sfcMassBal:identity"}

    # (4) NC: the parent's file on other cells is a content departure (cells permuted, same files)
    _assert_permuted_lineage(departures, linked)

    # (5) NC: the parent's file moved (a variable added to its params file) is an identity departure
    # of the case reading it; and a lineage is by content or by file
    size = os.path.getsize(ref / "params.nc")
    with Dataset(str(ref / "params.nc"), "a") as f:
        f.createVariable("extra", "f8", ("nCells",))[:] = 1.0
    assert os.path.getsize(ref / "params.nc") != size  # the injection landed
    assert departures(same) == {
        "REFUSED",
        "forcing:ismip6shelfMelt_basin:identity",
        "forcing:ismip6shelfMelt_deltaT:identity",
        "forcing:ismip6shelfMelt_gamma0:identity",
    }
    with pytest.raises(ValueError, match="by content or by file"):
        C.verify_forcing_lineage(str(same), by="digest")


def _assert_permuted_lineage(
    departures: "Callable[..., set[Any]]",
    linked: "Callable[..., Path]",
) -> "None":
    """Assert a lineage identified by file refuses a permuted forcing.

    Args:
        departures: The departures a derived case declares.
        linked: A derived case whose forcing is linked to its parent's.
    """
    from jaxmali.core import config as C

    perm = linked("perm", [1, 0, 2, 3, 4, 5])
    pdoc = C.verify_forcing_lineage(str(perm), by="file")
    assert not pdoc["cells"]["the parent's, in order"]
    assert departures(perm) >= {"REFUSED", "forcing:sfcMassBal:content"}


def test_a_lineage_by_file_read_at_another_data_root_finds_its_files_beside_the_case(
    tmp_path: pathlib.Path,
) -> None:
    """A lineage by file records real paths, and read at another data root each is found there.

    The case is staged under one root, identified by file against its parent, and read under
    another. Three clauses: the moved case departs on what it departed on where it was staged; a
    recorded grid whose tail names two files stays as recorded, so every field is an identity
    departure; and a file changed in the moved tree is still one.

    Args:
        tmp_path: A scratch data tree.
    """
    import re
    import shutil

    import numpy as np
    from netCDF4 import Dataset

    from jaxmali.core import config as C

    census = str(tmp_path / "art")
    staged = tmp_path / "staged" / "inversion"
    staged.mkdir(parents=True)
    ref = _forcing_case(
        staged, "ref", cells=range(6), months=range(24), start="2000-01-01_00:00:00", runoff=True
    )
    C.record_forcing_digests(str(ref))
    (ref / C.REFERENCE_MARKER_FILENAME).write_text("name = reference\nmali_build = ff9d3cc150\n")
    case = _forcing_case(
        staged, "case", cells=range(6), months=range(24), start="2000-01-01_00:00:00"
    )
    f: "Any"
    for f in ("smb.nc", "tf.nc", "params.nc"):
        (case / f).unlink()
        (case / f).symlink_to(os.path.join("..", "ref", f))
    _derive(case, ref, "departure.forcing:ismip6Runoff = the face melt is not run")
    doc = C.verify_forcing_lineage(str(case), by="file")
    fields = {v for v, e in doc["variables"].items() if e["same file"]}

    def departures(d: pathlib.Path) -> set:
        try:
            return set(C.refuse_undeclared_departures(str(d), census_dir=census))
        except ValueError as e:
            return {"REFUSED", *re.findall(r"forcing:[A-Za-z0-9_]+(?::[a-z]+)?", str(e))}

    assert departures(case) == {"forcing:ismip6Runoff"}
    (tmp_path / "staged").rename(tmp_path / "elsewhere")
    moved = tmp_path / "elsewhere" / "inversion" / "case"
    assert not ref.exists(), "the staged tree is still there, so the row tests nothing"

    # (1) every recorded path is found beside the case, and the case departs as it did when staged
    assert departures(moved) == {"forcing:ismip6Runoff"}

    # (2) NC: the case's grid at its tail under two of the case's ancestors stays as recorded
    twin = tmp_path / "inversion" / "case"
    twin.mkdir(parents=True)
    shutil.copy(moved / "landice_grid.nc", twin / "landice_grid.nc")
    assert departures(moved) == {"REFUSED", *(f"forcing:{v}:identity" for v in fields)}
    shutil.rmtree(tmp_path / "inversion")

    # (3) NC: a file changed in the moved tree is an identity departure (a record appended)
    with Dataset(str(tmp_path / "elsewhere" / "inversion" / "ref" / "smb.nc"), "a") as f:
        f["xtime"][24, :] = np.array(list("2002-01-01_00:00:00".ljust(64)), "S1")
        f["sfcMassBal"][24, :] = 0.0
    assert C.forcing_identity(str(moved / "smb.nc"))["records"] == 25  # the injection landed
    assert departures(moved) == {"REFUSED", "forcing:sfcMassBal:identity"}


def test_a_REFERENCE_MARKER_names_its_MALI_build_and_a_cases_chain_reaches_it(
    tmp_path: "pathlib.Path",
) -> None:
    """A reference marker names its MALI build, and `reference_build` reads it from a case's chain.

    A reference configuration's marker (`core.config.REFERENCE_MARKER_FILENAME`) declares the MALI
    build its outputs are MALI's at. `reference_build` reads it from a case's chain of declared
    parents: the reference itself, its case and its case's case resolve it, and a chain that reaches
    no marked reference (production's shape) resolves None. A marker that declares no build is the
    negative control.

    Args:
        tmp_path: A temporary directory.
    """
    import jaxmali.core.config as cc

    ref = _case(tmp_path, "reference")
    (ref / cc.REFERENCE_MARKER_FILENAME).write_text("name = reference\nmali_build = ff9d3cc150\n")
    child = _case(tmp_path, "child")
    _derive(child, ref)
    grand = _case(tmp_path, "grand")
    _derive(grand, child)
    for d in (ref, child, grand):
        got = cast("dict[Any, Any]", cc.reference_build(str(d)))
        assert got == {"reference": "reference", "dir": str(ref), "mali_build": "ff9d3cc150"}, (
            d,
            got,
        )
    plain = _case(tmp_path, "plain")
    other = _case(tmp_path, "other")
    _derive(other, plain)
    assert cc.reference_build(str(other)) is None
    (plain / cc.REFERENCE_MARKER_FILENAME).write_text("name = something_else\n")
    assert cc.reference_build(str(other)) is None

    # The negative control: a marker without its build marks no reference
    (ref / cc.REFERENCE_MARKER_FILENAME).write_text("name = reference\n")
    assert "mali_build" not in (ref / cc.REFERENCE_MARKER_FILENAME).read_text()  # it landed
    assert cc.reference_build(str(grand)) is None
