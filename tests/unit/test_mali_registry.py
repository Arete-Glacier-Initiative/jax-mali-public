"""The unit half of MALI's output streams.

The output-stream reader on a literal ``streams.landice``, the stream resolution's order / dedupe /
package rules on literal streams, and MALI's package activation one rule at a time (literal options;
the stored Registry is source, no reference data). `tests/benchmarks/test_mali_registry_vs_files.py`
holds the same code to MALI's own files.
"""

import pytest

from jaxmali.core.config import namelist_options
from jaxmali.core.streams import OutputStream, output_streams_from_text
from jaxmali.solver.mali import registry

_STREAMS = """
<streams>
<immutable_stream name="basicmesh" type="none" filename_template="not-to-be-used.nc"/>
<immutable_stream name="input" type="input" filename_template="grid.nc"
                  input_interval="initial_only"/>
<immutable_stream name="restart" type="input;output" filename_template="rst.$Y-$M-$D.nc"
                  filename_interval="output_interval" reference_time="2000-01-01_00:00:00"
                  clobber_mode="overwrite" precision="double" input_interval="initial_only"
                  output_interval="0001-00-00_00:00:00" input_interal="initial_only"/>
<stream name="output" type="output" filename_template="output/output_state_$Y.nc"
        filename_interval="005-00-00_00:00:00" reference_time="2000-01-01_00:00:00"
        clobber_mode="overwrite" precision="double" output_interval="0001-00-00_00:00:00">
    <!-- a comment MALI's parser skips -->
    <stream name="basicmesh"/>
    <var name="xtime"/>
    <var name="thickness"/>
    <var name="temperature" packages="thermal"/>
</stream>
<stream name="regionsInput" type="input" filename_template="masks.nc"
        input_interval="initial_only">
    <var name="regionCellMasks"/>
</stream>
<stream name="stats" type="output" filename_template="output/globalStats.nc"
        filename_interval="none" packages="globalStatsAMPKG"
        output_interval="0000-00-00_01:00:00" runtime_format="single_file">
    <var_struct name="globalStatsAM"/>
    <var name="xtime"/>
    <var name="deltat"/>
    <var name="xtime"/>
</stream>
</streams>
"""
_HO = frozenset({"higherOrderVelocity", "thermal", "globalStatsAMPKG"})


def _streams() -> dict:
    return {s.name: s for s in output_streams_from_text(_STREAMS)}


def test_the_OUTPUT_streams_are_every_stream_whose_type_holds_output_attributes_VERBATIM() -> None:
    """The output streams are those whose type holds ``output``, with their attributes verbatim."""
    s = _streams()
    assert list(s) == ["restart", "output", "stats"]
    assert s["restart"] == OutputStream(
        name="restart",
        type="input;output",
        immutable=True,
        filename_template="rst.$Y-$M-$D.nc",
        filename_interval="output_interval",
        reference_time="2000-01-01_00:00:00",
        output_interval="0001-00-00_00:00:00",
        clobber_mode="overwrite",
        precision="double",
    )
    assert s["output"].members == (
        ("stream", "basicmesh", ""),
        ("var", "xtime", ""),
        ("var", "thickness", ""),
        ("var", "temperature", "thermal"),
    )
    assert not s["output"].immutable and s["output"].packages == ""
    st = s["stats"]
    assert (st.packages, st.runtime_format, st.precision, st.filename_interval) == (
        "globalStatsAMPKG",
        "single_file",
        "",
        "none",
    )
    assert st.members[0] == ("var_struct", "globalStatsAM", "")


def test_an_IMMUTABLE_stream_that_lists_members_is_REFUSED_as_MALI_refuses_it() -> None:
    """An immutable stream that lists members is refused, as MALI refuses it."""
    text = (
        '<streams><immutable_stream name="restart" type="output" filename_template="r.nc">'
        '<var name="thickness"/></immutable_stream></streams>'
    )
    with pytest.raises(ValueError, match="immutable"):
        output_streams_from_text(text)


def test_RUNTIME_stream_members_resolve_VARS_BEFORE_included_streams_under_their_packages() -> None:
    """A runtime stream resolves its vars before an included stream, under their packages."""
    out = _streams()["output"]
    mesh = registry.stream_members("basicmesh", _HO)
    assert len(mesh) == 37 and mesh[0] == "latCell"
    assert registry.resolve_members(out, _HO) == ("xtime", "thickness", "temperature") + mesh
    no_thermal = registry.resolve_members(out, _HO - {"thermal"})
    assert no_thermal == ("xtime", "thickness") + mesh


def test_a_STRUCT_resolves_after_vars_a_repeat_is_added_once_an_inactive_stream_is_EMPTY() -> None:
    """A struct resolves after the vars, a repeat is added once, and an inactive stream is empty."""
    st = _streams()["stats"]
    got = registry.resolve_members(st, _HO)
    assert got == ("xtime", "deltat") + registry.struct_members("globalStatsAM")
    assert len(registry.struct_members("globalStatsAM")) == 36
    assert registry.resolve_members(st, _HO - {"globalStatsAMPKG"}) == ()


def test_a_VARIABLEs_own_packages_and_scratch_persistence_gate_it_in_every_stream() -> None:
    """A variable's own packages and its scratch persistence gate it in every stream."""
    s = OutputStream(
        name="s",
        type="output",
        immutable=False,
        filename_template="s.nc",
        members=(
            ("var", "wachspressWeightVertex", ""),  # packages="higherOrderVelocity"
            ("var", "albanyVelocityError", ""),  # its struct is velocity, packages HO
            ("var", "cellMaskTemporary", ""),  # persistence="scratch"
            ("var", "thickness", ""),
        ),
    )
    assert registry.resolve_members(s, {"higherOrderVelocity"}) == (
        "wachspressWeightVertex",
        "albanyVelocityError",
        "thickness",
    )
    assert registry.resolve_members(s, {"SIAvelocity"}) == ("thickness",)


def test_a_field_MALI_does_not_have_is_REFUSED() -> None:
    """A field MALI does not have is refused."""
    s = OutputStream(
        name="s",
        type="output",
        immutable=False,
        filename_template="s.nc",
        members=(("var", "notAField", ""),),
    )
    with pytest.raises(KeyError, match="notAField"):
        registry.resolve_members(s, _HO)


def test_the_RESTARTs_members_are_the_Registrys_under_the_packages() -> None:
    """The restart's members are the Registry's, under the packages."""
    rst = _streams()["restart"]
    with_t = registry.resolve_members(rst, _HO)
    without_t = registry.resolve_members(rst, _HO - {"thermal"})
    assert with_t[:37] == registry.stream_members("basicmesh", _HO)
    assert {"basalWaterThickness", "waterFrac", "heatDissipation"} <= set(with_t)
    assert not {"basalWaterThickness", "waterFrac", "heatDissipation"} & set(without_t)
    assert "temperature" in without_t  # the restart lists it with no package
    assert "deltatSGH" not in with_t and "deltatSGH" in registry.resolve_members(
        rst, _HO | {"hydro"}
    )


_FO = {"config_velocity_solver": "'FO'"}


@pytest.mark.parametrize(
    "options, fires, absent",
    [
        ({}, {"SIAvelocity"}, {"higherOrderVelocity", "thermal", "hydro"}),  # the defaults
        (_FO, {"higherOrderVelocity"}, {"SIAvelocity"}),
        ({**_FO, "config_SGH": ".true."}, {"hydro"}, set()),
        ({**_FO, "config_write_albany_ascii_mesh": ".true."}, {"observations"}, set()),
        (
            {**_FO, "config_ocean_data_extrapolation": ".true."},
            {"extrapOceanData", "ismip6ShelfMelt"},
            set(),
        ),
        ({**_FO, "config_basal_mass_bal_float": "'ismip6'"}, {"ismip6ShelfMelt"}, set()),
        (
            {**_FO, "config_front_mass_bal_grounded": "'ismip6'"},
            {"ismip6GroundedFaceMelt"},
            {"ismip6ShelfMelt"},
        ),
        (
            {
                **_FO,
                "config_front_mass_bal_grounded": "'ismip6'",
                "config_use_3d_thermal_forcing_for_face_melt": ".true.",
            },
            {"ismip6GroundedFaceMelt", "ismip6ShelfMelt"},
            set(),
        ),
        ({**_FO, "config_calving": "'ismip6_retreat'"}, {"ismip6GroundedFaceMelt"}, set()),
        ({**_FO, "config_thermal_solver": "'temperature'"}, {"thermal"}, set()),
        ({**_FO, "config_thermal_solver": "'enthalpy'"}, {"thermal"}, set()),
        ({**_FO, "config_thermal_solver": "'none'"}, set(), {"thermal"}),
        ({**_FO, "config_AM_globalStats_enable": ".true."}, {"globalStatsAMPKG"}, set()),
        ({**_FO, "config_AM_regionalStats_enable": ".true."}, {"regionalStatsAMPKG"}, set()),
        ({**_FO, "config_AM_fluxGates_enable": ".true."}, {"fluxGatesAMPKG"}, set()),
    ],
)
def test_each_PACKAGE_RULE_is_MALIs(
    options: dict[str, str], fires: set[str], absent: set[str]
) -> None:
    """Each package rule activates MALI's packages, one rule at a time.

    Args:
        options: The case's namelist options, their values as the namelist spells them.
        fires: The packages the options activate.
        absent: The packages they leave inactive.
    """
    got = registry.active_packages(options)
    assert fires <= got and not (absent & got), sorted(got)


def test_the_package_rules_read_a_NAMELIST_and_MALIs_own_FILE_ATTRIBUTES_alike() -> None:
    """The package rules read a namelist and MALI's own file attributes alike."""
    nml = (
        "&velocity_solver\n    config_velocity_solver = 'FO'\n/\n"
        "&thermal_solver\n    config_thermal_solver = 'temperature'\n/\n"
        "&AM_globalStats\n    config_AM_globalStats_enable = .true.\n/\n"
    )
    from_nml = registry.active_packages(namelist_options(nml))
    attrs = {
        "config_velocity_solver": "FO",
        "config_thermal_solver": "temperature",
        "config_AM_globalStats_enable": "YES",
        "config_SGH": "NO",
    }
    assert (
        from_nml
        == registry.active_packages(attrs)
        == {
            "higherOrderVelocity",
            "thermal",
            "globalStatsAMPKG",
        }
    )


@pytest.mark.parametrize(
    "text, written",
    [
        ("ice thickness", "ice thickness"),
        ("model time, with format 'YYYY-MM-DD_HH:MM:SS'", "'"),  # xtime's
        ("Time of ... with format 'YYYY-MM-DD_HH:MM:SS.", "'YYYY-MM-DD_HH:MM:SS."),
        (
            "total melt rate in the subglacial hydrologic system ",
            "total melt rate in the subglacial hydrologic system",
        ),
    ],
)
def test_an_attribute_is_WRITTEN_as_the_generated_code_and_MPAS_IO_write_it(
    text: str, written: str
) -> None:
    """An attribute is written as MALI's generated code and MPAS IO write it.

    Args:
        text: The Registry's attribute.
        written: The attribute as the file carries it.
    """
    assert registry.attribute_as_written(text) == written


def test_the_banked_schema_is_in_the_FILEs_dimension_order_and_dtype() -> None:
    """The banked schema is in the file's dimension order and dtype."""
    assert registry.variable("cellsOnEdge")["dimensions"] == ("nEdges", "TWO")
    assert registry.variable("temperature")["dimensions"] == ("Time", "nCells", "nVertLevels")
    assert registry.variable("xtime")["dimensions"] == ("Time", "StrLen")
    assert registry.variable("simulationStartTime")["dimensions"] == ("StrLen",)
    # the Registry lists `Time nCells` here; the file's Time is outermost either way
    assert registry.variable("distGroundingLineDischargeCell")["dimensions"] == ("Time", "nCells")
    assert registry.variable("xtime")["long_name"] == "'"
    assert registry.variable("xCell")["units"] is None
    assert registry.variable("calvingMask")["units"] == ""
    assert registry.file_dtype("thickness", "double") == "float64"
    assert registry.file_dtype("thickness", "") == "float64"
    assert registry.file_dtype("thickness", "single") == "float32"
    assert registry.file_dtype("cellMask") == "int32"
    assert registry.file_dtype("xtime") == "S1"


def test_the_bank_RECORDS_its_provenance() -> None:
    """The bank records its provenance: MALI's commit, the source file and its digest."""
    p = registry.bank()["provenance"]
    assert p["mali_commit"] == "fab1754df3178bc8a1439b3ba65e0a268060152e"
    assert p["source"].endswith("mpas-albany-landice/src/Registry_processed.xml")
    assert len(p["sha256"]) == 64
    assert set(registry.bank()["streams"]) == {"basicmesh", "input", "restart", "ismip6-gis"}


def test_the_CLOSURE_members_are_REFUSED_by_default_and_placed_after_the_migration_member() -> None:
    """The closure members are refused under the default, and placed after the migration member.

    ``registry.CLOSURE_BUDGET_VARIABLES``: the per-step closure members
    (``budget_closure_rule = per_step``). Under the default (MALI's members) a stream naming one is
    refused and every struct is the stored Registry's; under the variant (``closure``) the six join
    each stats struct after ``groundingLineMigrationFlux`` / its regional twin, in ``analysis``'s
    order, with the budget members' schema.
    """
    from jaxmali.solver.mali import analysis

    st = _streams()["stats"]
    one = OutputStream(
        name="s",
        type="output",
        immutable=False,
        filename_template="s.nc",
        members=(("var", "groundedFaceMeltUnbookedFlux", ""),),
    )
    with pytest.raises(KeyError, match="per-step closure"):
        registry.resolve_members(one, _HO)
    old = registry.struct_members("globalStatsAM")
    assert registry.resolve_members(st, _HO) == ("xtime", "deltat") + old
    new = registry.resolve_members(st, _HO, closure=True)[2:]
    i = old.index("groundingLineMigrationFlux")
    assert new == old[: i + 1] + analysis.CLOSURE_GLOBAL_MEMBERS + old[i + 1 :]
    both = registry.struct_members("regionalStatsAM", closure=True)
    j = both.index("regionalSumGroundingLineMigrationFlux")
    assert both[j + 1 : j + 7] == analysis.CLOSURE_REGIONAL_MEMBERS
    for name in analysis.CLOSURE_GLOBAL_MEMBERS + analysis.CLOSURE_REGIONAL_MEMBERS:
        v = registry.variable(name)
        assert v["units"] == "kg yr^-1" and v["type"] == "real", name
        assert v["struct"] == (
            "regionalStatsAM" if name.startswith("regional") else "globalStatsAM"
        )
