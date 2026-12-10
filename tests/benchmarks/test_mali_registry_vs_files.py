"""MALI's Registry transcription against MALI's own production files, at 0 solves.

MALI ran, and the rows read its files. The bank (``solver/mali/registry.json``,
``registry.registry_from_xml`` on the container's ``Registry_processed.xml`` at MALI
``fab1754df31``) and a case's output streams (``core.config.output_streams_from_template``) are held
to the files MALI wrote:

* **the schema**: every variable of every file has the bank's dimensions (the file's order), dtype
  (by the stream's ``precision``), ``units`` and ``long_name``, and no other attribute;
* **the members**: each stream's members resolved by ``registry.resolve_members`` under
  ``registry.active_packages(namelist.landice)`` are the file's variables, in the file's order;
* **the packages**: the namelist's packages are those of the configuration MALI recorded in each
  file's global attributes, so the resolution runs under the configuration that wrote the file.

**The fixtures** (:data:`_FIXTURES`), each file found by its stream's own ``filename_template``
(``$Y $M $D $h $m $s`` -> any): ``mali_full``, MALI's 15-year production run (2000 -> 2015,
``output/mali_full/``) with the production run's own restarts (``output/rst.*``); and two of the
analysis members' fixture runs, ``mali_2000`` (the cold start, banked beside the streams it ran) and
``m1_mali_r2008`` (the 2008 restart), MALI run directly on their cases, each with its 88-variable
``output_fullstep`` stream. A stream whose files were not banked is declared per fixture, and one
that has files anyway is a disagreement.

**The streams ``mali_full`` ran are not the case's, by two fields.** The harness that ran
``mali_full`` edited the case's streams before MALI started: it inserted ``normalVelocity`` right
after the ``output`` stream's opening tag and ``vertexMask`` after it (`_add_harness_outputs`). Its
``output_state_*.nc`` therefore carry 59 variables with those two first (the file's order says where
they were declared), and the production case's ``streams.landice`` resolves to the other 57. The
gate resolves the streams MALI ran (the case's, with that edit applied to a copy), and a second row
holds the case's own streams to exactly that difference.

The negative controls are rows: a wrong package rule (one too few or one too many), a dropped
member, dimensions in the Registry's order, the generator's apostrophe rule dropped.
"""

import dataclasses
import glob
import json
import os
import re
import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest

from jaxmali.core.config import namelist_options
from jaxmali.core.streams import output_streams_from_template
from jaxmali.runtime.records import artifacts_dir
from jaxmali.solver.mali import registry

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable, Mapping

    import netCDF4

    from jaxmali.core.streams import OutputStream

pytestmark = pytest.mark.benchmark

_REF = os.environ.get("JAXMALI_REFERENCE_DIR", "")
_RUNS = os.environ.get("JAXMALI_RUNS_DIR", "")
#: tag -> (the directory holding the streams.landice + namelist.landice MALI ran, where its
#: `output/` streams' files are, where its restarts are or None, whether it ran through the batch
#: harness's streams edit, the streams whose files were not banked)
_FIXTURES = {
    "mali_full": (
        lambda: os.path.join(_REF, "production/hist_08"),
        lambda: os.path.join(_REF, "production/hist_08/output/mali_full"),
        lambda: os.path.join(_REF, "production/hist_08/output"),
        True,
        (),
    ),
    # the cold start, banked beside the streams.landice and namelist.landice it ran (its restarts
    # and regionalStats.nc were not copied). Not an earlier run of the same start, which ran an
    # older streams.landice than the case's, so its output_state_2000.nc lacks 12 of the case's
    # fields
    "mali_2000": (
        lambda: os.path.join(_REF, "production/hist_08/output/mali_2000"),
        lambda: os.path.join(_REF, "production/hist_08/output/mali_2000"),
        None,
        False,
        ("restart", "regionalStatsOutput"),
    ),
    # the 2008 restart arm, on its case's streams (its restarts were not banked)
    "m1_mali_r2008": (
        lambda: os.path.join(_REF, "production/hist_08_mali_r2008"),
        lambda: os.path.join(_RUNS, "perf-2y/m1_mali_r2008"),
        None,
        False,
        ("restart",),
    ),
}
#: the five files the row requires among ``mali_full``'s, relative to the production case
_NAMED = (
    "output/mali_full/globalStats.nc",
    "output/mali_full/regionalStats.nc",
    "output/mali_full/output_flux_all_timesteps_2001.nc",
    "output/mali_full/output_state_2000.nc",
    "output/rst.2001-01-01.nc",
)
#: what the harness that ran ``mali_full`` adds to the `output` stream (`_add_harness_outputs`)
_HARNESS_ADDS = ("normalVelocity", "vertexMask")


def _fixture(tag: str) -> tuple:
    """A fixture's directories; the row skips where its run is not staged.

    Args:
        tag: The fixture (:data:`_FIXTURES`).

    Returns:
        The case's directory, its output streams' directory, its restarts' directory or ``None``,
        whether it ran through the harness's streams edit, and its unbanked streams.
    """
    if not _REF:
        pytest.skip("JAXMALI_REFERENCE_DIR not set — no MALI hist_08 output to read")
    case_fn, out_fn, rst_fn, edited, unbanked = _FIXTURES[tag]
    if tag == "m1_mali_r2008" and not _RUNS:
        pytest.skip(f"MALI's {tag} run not staged: JAXMALI_RUNS_DIR (<data root>/artifacts) unset")
    case, out = case_fn(), out_fn()
    for p in (os.path.join(case, "streams.landice"), out):
        if not os.path.exists(p):
            pytest.skip(f"MALI's {tag} run not staged at {p}")
    return case, out, (rst_fn() if rst_fn else None), edited, unbanked


def _streams_mali_ran(case: str, edited: bool, tmp: str) -> tuple:
    """The case's output streams as MALI ran them.

    For a run through the harness, the case's ``streams.landice`` with the harness's edit applied to
    a copy.

    Args:
        case: The case's directory.
        edited: Whether the run went through the harness's streams edit.
        tmp: A scratch directory, for the copy.

    Returns:
        The output streams.
    """
    if not edited:
        return output_streams_from_template(case)
    shutil.copy(os.path.join(case, "streams.landice"), os.path.join(tmp, "streams.landice"))
    _add_harness_outputs(os.path.join(tmp, "streams.landice"))
    return output_streams_from_template(tmp)


def _add_harness_outputs(path: str) -> None:
    """Apply the harness's streams edit: its output variables, beside `normalVelocity`.

    The harness added the dynamic-ice masks its node map read (``vertexMask``, ``cellMask``) to
    the output stream, after ``normalVelocity``, which it declared first where the template did
    not: output declarations, which change what MALI writes and nothing it computes.

    Args:
        path: The copy of the case's ``streams.landice``, edited in place.

    Raises:
        ValueError: If the file has no output stream.
    """
    with open(path) as f:
        text = f.read()
    anchor = '<var name="normalVelocity"/>'
    if anchor not in text:
        m = re.search(r'<stream name="output"[\s\S]*?>\n', text)
        if m is None:
            raise ValueError(f"{path} has no output stream")
        text = text[: m.end()] + f"    {anchor}\n" + text[m.end() :]
    for var in ("vertexMask", "cellMask"):
        if f'"{var}"' not in text:
            text = text.replace(anchor, anchor + f'\n    <var name="{var}"/>', 1)
    with open(path, "w") as f:
        f.write(text)


def _options(case: str) -> dict:
    """The case's namelist options.

    Args:
        case: The case's directory.

    Returns:
        ``namelist.landice``'s options, as `namelist_options` reads them.
    """
    with open(os.path.join(case, "namelist.landice")) as f:
        return namelist_options(f.read())


def _files(stream: "OutputStream", out: str, rst: "str | None") -> list:
    """The files a stream wrote, found by its ``filename_template`` (each time token any).

    Args:
        stream: The output stream.
        out: The run's output directory.
        rst: The run's restart directory, or ``None`` where its restarts were not banked.

    Returns:
        The matching paths, sorted.
    """
    pattern = stream.filename_template
    for token in ("$Y", "$M", "$D", "$h", "$m", "$s"):
        pattern = pattern.replace(token, "*")
    if pattern.startswith("output/"):
        return sorted(glob.glob(os.path.join(out, pattern[len("output/") :])))
    return sorted(glob.glob(os.path.join(rst, pattern))) if rst else []


def _package_problems(d: "netCDF4.Dataset", rel: str, active: frozenset, rep: dict) -> None:
    """The packages of the configuration a file records against the namelist's.

    Args:
        d: The open file.
        rel: Its path in the report.
        active: The namelist's active packages.
        rep: The report, whose problems this adds to.
    """
    config = {k: d.getncattr(k) for k in registry.PACKAGE_OPTIONS if k in d.ncattrs()}
    if set(config) != set(registry.PACKAGE_OPTIONS):
        lacks = sorted(set(registry.PACKAGE_OPTIONS) - set(config))
        rep["problems"].append(f"{rel}: its configuration lacks {lacks}")
    elif registry.active_packages(config) != active:
        rep["problems"].append(
            f"{rel}: the file's configuration activates "
            f"{sorted(registry.active_packages(config))}, the namelist {sorted(active)}"
        )


def _member_problems(got: tuple, names: tuple, rel: str, rep: dict) -> None:
    """A file's variables against its stream's resolved members, as a set and in order.

    Args:
        got: The file's variables, in its order.
        names: The stream's resolved members.
        rel: The file's path in the report.
        rep: The report, whose problems this adds to.
    """
    if set(got) != set(names):
        rep["problems"].append(
            f"{rel}: file-only {sorted(set(got) - set(names))}, "
            f"resolved-only {sorted(set(names) - set(got))}"
        )
    elif got != names:
        rep["problems"].append(f"{rel}: the members' ORDER differs")


def _mismatches(
    streams: tuple,
    active: frozenset,
    dirs: "tuple[str, str | None]",
    unbanked: tuple = (),
    variable: "Callable[[str], dict]" = registry.variable,
) -> dict:
    """Every disagreement between the bank and the resolved streams and MALI's files, per file.

    A stream with no file is a disagreement unless the fixture declares it unbanked.

    Args:
        streams: The output streams MALI ran.
        active: The namelist's active packages.
        dirs: The run's output directory, and its restart directory or ``None``.
        unbanked: The streams the fixture declares unbanked.
        variable: The bank's schema of one variable.

    Returns:
        The report: each file's stream and variables, the disagreements, and the count of variables
        checked.
    """
    out, rst = dirs
    from netCDF4 import Dataset

    rep: dict = {"files": {}, "problems": [], "n_variables": 0}
    for st in streams:
        names = registry.resolve_members(st, active, streams)
        paths = _files(st, out, rst)
        if not paths and st.name not in unbanked:
            rep["problems"].append(f"{st.name}: no file matches {st.filename_template!r}")
        if paths and st.name in unbanked:
            rep["problems"].append(f"{st.name}: declared unbanked, and {len(paths)} files match")
        for path in paths:
            rel = os.path.relpath(path, os.path.dirname(out))
            with Dataset(path) as d:
                got = tuple(d.variables)
                rep["files"][rel] = {"stream": st.name, "variables": list(got)}
                _package_problems(d, rel, active, rep)
                _member_problems(got, names, rel, rep)
                for v in got:
                    rep["n_variables"] += 1
                    try:
                        b = variable(v)
                    except KeyError:
                        rep["problems"].append(f"{rel}: {v} is not in the bank")
                        continue
                    var = d.variables[v]
                    if tuple(var.dimensions) != tuple(b["dimensions"]):
                        rep["problems"].append(
                            f"{rel}: {v} dims {var.dimensions} != {b['dimensions']}"
                        )
                    want = np.dtype(registry.file_dtype(v, st.precision))
                    if var.dtype != want:
                        rep["problems"].append(f"{rel}: {v} dtype {var.dtype} != {want}")
                    attrs = {a: var.getncattr(a) for a in var.ncattrs()}
                    banked = {a: b[a] for a in ("units", "long_name") if b[a] is not None}
                    if attrs != banked:
                        rep["problems"].append(f"{rel}: {v} attributes {attrs} != {banked}")
    return rep


def _bank_evidence(name: str, rep: dict) -> None:
    """Write a row's report to the run's artifacts.

    Args:
        name: The report's name.
        rep: The report.
    """
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, f"mali_registry_vs_files_{name}.json"), "w") as fh:
        json.dump(rep, fh, indent=1)


@pytest.mark.parametrize("tag", sorted(_FIXTURES))
def test_G_S2_every_file_is_the_banks_schema_and_its_streams_resolved_members(
    tmp_path: "pathlib.Path", tag: str
) -> None:
    """Every file of every output stream is the bank's schema and its stream's resolved members.

    No disagreement over every file of every output stream. On ``mali_full`` the five files
    :data:`_NAMED` lists are among them, and the restart has 36 time-varying and 46 static
    variables; on the fixture runs, each file of their 88-variable ``output_fullstep``.

    Args:
        tmp_path: A scratch directory, for the streams MALI ran.
        tag: The fixture.
    """
    from netCDF4 import Dataset

    case, out, rst, edited, unbanked = _fixture(tag)
    streams = _streams_mali_ran(case, edited, str(tmp_path))
    active = registry.active_packages(_options(case))
    rep = _mismatches(streams, active, (out, rst), unbanked)
    rep["active_packages"] = sorted(active)
    _bank_evidence(f"G_S2_{tag}", rep)
    names = {s.name for s in streams}
    assert {"restart", "output", "globalStatsOutput", "regionalStatsOutput", "output_flux"} <= names
    by_stream = {s: sum(f["stream"] == s for f in rep["files"].values()) for s in names}
    assert all(n >= 1 for s, n in by_stream.items() if s not in unbanked), by_stream
    if tag == "mali_full":
        named = {os.path.relpath(os.path.join(case, n), os.path.dirname(out)) for n in _NAMED}
        assert named <= set(rep["files"]), sorted(named - set(rep["files"]))
        assert len(rep["files"]) >= 25 and rep["n_variables"] > 1000, (
            len(rep["files"]),
            rep["n_variables"],
        )
        with Dataset(os.path.join(case, "output", "rst.2001-01-01.nc")) as d:
            timed = sum("Time" in d.variables[v].dimensions for v in d.variables)
            assert (timed, len(d.variables) - timed) == (36, 46)
    else:
        full = [f for f in rep["files"].values() if f["stream"] == "output_fullstep"]
        assert full and all(len(f["variables"]) == 88 for f in full), [
            len(f["variables"]) for f in full
        ]
    assert not rep["problems"], "\n".join(rep["problems"][:40])


def test_G_S2_the_CASEs_own_output_stream_lacks_exactly_the_two_fields_the_batch_harness_adds(
    tmp_path: "pathlib.Path",
) -> None:
    """The case's own ``output`` stream is its file's variables less the two the harness adds.

    The trace of the one disagreement the production case's own streams have with ``mali_full``:
    its ``output`` resolves to ``output_state_*.nc`` less ``normalVelocity`` and ``vertexMask``, in
    the file's order; every other stream is unchanged by the harness.

    Args:
        tmp_path: A scratch directory, for the streams MALI ran.
    """
    from netCDF4 import Dataset

    case, out, _, _, _ = _fixture("mali_full")
    active = registry.active_packages(_options(case))
    ran = {s.name: s for s in _streams_mali_ran(case, True, str(tmp_path))}
    own = {s.name: s for s in output_streams_from_template(case)}
    assert set(own) == set(ran)
    for name in own:
        if name != "output":
            assert own[name] == ran[name], name
    with Dataset(os.path.join(out, "output_state_2000.nc")) as d:
        got = tuple(d.variables)
    assert got[: len(_HARNESS_ADDS)] == _HARNESS_ADDS
    resolved = registry.resolve_members(own["output"], active, tuple(own.values()))
    assert resolved == got[len(_HARNESS_ADDS) :]


def _wrong_package_rule(drop: str = "", add: str = "") -> "Callable[[Mapping], frozenset]":
    """MALI's package rule with one package dropped or one added.

    Args:
        drop: The package the rule no longer activates.
        add: A package the rule activates besides.

    Returns:
        The seeded rule.
    """
    real = registry.active_packages

    def seeded(options: "Mapping") -> frozenset:
        """The real rule's packages, less ``drop`` and with ``add``.

        Args:
            options: The namelist's options.

        Returns:
            The active packages.
        """
        return (real(options) - {drop}) | ({add} if add else set())

    return seeded


def _dropped_member(streams: tuple, control: str) -> tuple:
    """The streams with the control's member dropped from its stream.

    Args:
        streams: The output streams.
        control: ``"<stream> drops <member>"``.

    Returns:
        The streams, the named one without the member.
    """
    sname, _, member = control.split()
    before = {s.name: s for s in streams}[sname]
    kept = tuple(m for m in before.members if m[1] != member)
    assert len(kept) == len(before.members) - 1  # landed
    streams = tuple(dataclasses.replace(s, members=kept) if s.name == sname else s for s in streams)
    return streams


@pytest.mark.parametrize(
    "control",
    [
        "package rule drops thermal",
        "package rule drops ismip6ShelfMelt",
        "package rule drops higherOrderVelocity",
        "package rule drops regionalStatsAMPKG",
        "package rule adds hydro",
        "output_flux drops dHdt",
        "output drops basicmesh",
        "dimensions in the Registry's order",
        "long_name is the raw description",
    ],
)
def test_G_S2_NEGATIVE_CONTROLS_each_seeded_defect_turns_the_gate_red(
    tmp_path: "pathlib.Path", monkeypatch: pytest.MonkeyPatch, control: str
) -> None:
    """Each seeded defect turns the gate red on ``mali_full``.

    Each yields at least one disagreement, and its injection is shown to have landed before its
    verdict is read.

    Args:
        tmp_path: A scratch directory, for the streams MALI ran.
        monkeypatch: Pytest's, for the seeded package rule.
        control: The seeded defect.
    """
    case, out, rst, edited, unbanked = _fixture("mali_full")
    streams = _streams_mali_ran(case, edited, str(tmp_path))
    opts = _options(case)
    active = registry.active_packages(opts)
    variable = registry.variable
    if control.startswith("package rule"):
        name = control.split()[-1]
        seeded = _wrong_package_rule(**({"drop": name} if "drops" in control else {"add": name}))
        assert seeded(opts) != registry.active_packages(opts)  # landed
        monkeypatch.setattr(registry, "active_packages", seeded)
        active = registry.active_packages(opts)
    elif " drops " in control:
        streams = _dropped_member(streams, control)
    elif control.startswith("dimensions"):

        def variable(name: str) -> dict:
            """The bank's schema of a variable, its dimensions in the Registry's order.

            Args:
                name: The variable.

            Returns:
                The schema.
            """
            v = registry.variable(name)
            return {**v, "dimensions": tuple(reversed(v["dimensions"]))}

        assert variable("cellsOnEdge")["dimensions"] == ("TWO", "nEdges")  # landed
    else:

        def variable(name: str) -> dict:
            """The bank's schema of a variable, its long name the raw description.

            Args:
                name: The variable.

            Returns:
                The schema.
            """
            v = registry.variable(name)
            return {**v, "long_name": v["description"]}

        assert variable("xtime")["long_name"] != registry.variable("xtime")["long_name"]  # landed
    rep = _mismatches(streams, active, (out, rst), unbanked, variable=variable)
    assert rep["problems"], f"{control}: the gate stayed green"


def test_the_bank_IS_its_readers_output_on_MALIs_registry() -> None:
    """The bank is its reader's output on MALI's Registry, re-run and compared whole.

    The bank is a second copy of MALI's Registry, so the reader is re-run on the Registry and
    compared whole, with the file's sha256 the bank records. MALI's source tree is the container's;
    ``JAXMALI_MALI_REGISTRY`` names a copy of ``Registry_processed.xml``.
    """
    path = os.environ.get(
        "JAXMALI_MALI_REGISTRY", os.path.join(registry.MALI_SOURCE, registry.REGISTRY_FILE)
    )
    if not os.path.exists(path):
        pytest.skip(
            f"MALI's Registry is read in the container ({path}); export JAXMALI_MALI_REGISTRY "
            "to a copy to run it on the host"
        )
    bank = registry.bank()
    again = registry.registry_from_xml(path, mali_commit=bank["provenance"]["mali_commit"])
    assert again["provenance"]["sha256"] == bank["provenance"]["sha256"]
    assert again == bank
    with open(registry.BANK) as f:
        assert f.read() == registry.bank_text(again)
