"""A case's streams as data: ``streams.landice`` read as MALI reads it.

The input streams a run needs (the grid's and each forcing stream's, by the field it carries, with
its file and interval) and the output streams it writes, each with its members. A case missing a
required stream or field is refused by name, as an unsupported option is. `core.config` builds a
case's configuration from them.
"""

import os
import re
from dataclasses import dataclass
from typing import cast

#: The streams a production case must declare for the JAX model to run it, each mapped to the module
#: that consumes the file. A case missing one of these is refused by name, the way an unsupported
#: option is refused by option name: the same contract, on the data half: the grid by its stream's
#: name, a forcing stream by the field it carries (:data:`REQUIRED_FIELDS`).
REQUIRED_STREAMS = {
    "input": "the MPAS grid (mesh/io.load_mpas_mesh)",
    "ismip6_smb": "the surface mass balance (forcing/smb.smb_provider_from_file)",
    "ismip6_TF": "the ocean thermal forcing (forcing/thermal.ismip6_forcing_from_files)",
    "ismip6_params": "the ISMIP6 melt coefficients (same reader)",
}


#: the field each forcing stream of :data:`REQUIRED_STREAMS` is found by. MALI reads a field from
#: the input stream that lists it, whatever its name, so a required forcing stream is the one
#: listing this variable, else the one named as the key (`forcing_stream_for`), whatever a case
#: names it. The grid stays the stream named ``input``, as MALI names it.
REQUIRED_FIELDS = {
    "ismip6_smb": "sfcMassBal",
    "ismip6_TF": "ismip6shelfMelt_3dThermalForcing",
    "ismip6_params": "ismip6shelfMelt_basin",
}


@dataclass(frozen=True)
class InputStream:
    """One input stream of ``streams.landice`` as MALI's stream manager reads it.

    ``path`` resolved against the case, ``variables`` the ``<var>`` it lists (empty for the
    immutable grid stream, whose fields are the Registry's; an immutable stream's Registry list
    where it carries a consumed field, :data:`REGISTRY_STREAM_FIELDS`), ``input_interval`` and
    ``reference_time`` verbatim (``""`` when absent: the alarm is then anchored at the start,
    `xml_stream_parser.c:1323-1328`).
    """

    name: str
    path: str
    variables: tuple
    input_interval: str
    reference_time: str = ""


#: MALI's immutable input streams other than the grid list their fields in its Registry, not in
#: ``streams.landice``: ``ismip6-gis`` (``Registry.xml:1172-1181``), the face melt's runoff and 2-D
#: thermal forcing, the one such stream carrying a field the model consumes
REGISTRY_STREAM_FIELDS = {"ismip6-gis": ("ismip6Runoff", "ismip6_2dThermalForcing")}


#: The FIELDS the MODEL consumes from a forcing stream, each with the stream it falls back to when
#: no input stream lists it (`REQUIRED_STREAMS` by name, and the grid for `'file'`'s melt). MALI
#: reads a field from the input stream that lists it.
FORCING_FIELDS = {
    "sfcMassBal": "ismip6_smb",
    "ismip6shelfMelt_3dThermalForcing": "ismip6_TF",
    "ismip6shelfMelt_zOcean": "ismip6_TF",
    "ismip6shelfMelt_basin": "ismip6_params",
    "ismip6shelfMelt_gamma0": "ismip6_params",
    "ismip6shelfMelt_deltaT": "ismip6_params",
    "floatingBasalMassBal": "input",
    # the air temperature (the thermal solve's boundary, the grid's until a stream lists it) and the
    # lapse rule's three fields, which MALI reads from the grid when no stream lists them (their
    # package is active only under config_apply_smb_sat_lapse_rate)
    "surfaceAirTemperature": "input",
    "sfcMassBalLapseRate": "input",
    "surfaceAirTemperatureLapseRate": "input",
    "surfaceElevationRef": "input",
    # the 'ismip6' face melt's runoff and its 2-D thermal forcing, on MALI's input stream when no
    # stream lists them (their package is active only under
    # config_front_mass_bal_grounded = 'ismip6')
    "ismip6Runoff": "input",
    "ismip6_2dThermalForcing": "input",
}


def forcing_stream_for(streams: "tuple[InputStream, ...]", var: str) -> "InputStream | None":
    """The input stream MALI reads ``var`` from.

    The one that lists it, else its :data:`FORCING_FIELDS` fallback by name (``None`` when the case
    has neither).

    Args:
        streams: The case's input streams.
        var: The forcing field's variable name.

    Returns:
        The stream, or None.
    """
    listing = [s for s in streams if var in s.variables]
    if listing:
        return listing[0]
    return next((s for s in streams if s.name == FORCING_FIELDS[var]), None)


def forcing_stream_census(streams: "tuple[InputStream, ...]", *, where: str) -> None:
    """Refuse the case's input streams the forcing-stream rule does not reproduce.

    The stream census: any stream configuration the forcing-stream rule does not reproduce is
    refused, with its reason, over the case's input streams. REFUSED, by stream and field: a
    consumed field two input streams list (MALI reads it at both streams' alarms, and which record
    is in force is then their interleaving); a consumed field on a ``none`` stream (never read) or a
    ``final_only`` one (read at the stop, after every step); a time-templated file name (a file per
    interval). The rule's file half (record times against the alarm grid, an exact read MALI would
    fail) is `forcing.streams`'.

    Args:
        streams: The case's input streams.
        where: The file the text is read from, for the refusal's message.
    """
    for var in FORCING_FIELDS:
        listing = [s for s in streams if var in s.variables]
        if len(listing) > 1:
            raise NotImplementedError(
                f"{where}: {var} is listed by {len(listing)} input streams "
                f"({[s.name for s in listing]}) — MALI reads it at every one's alarms and the "
                "record in force is their interleaving, which the forcing-stream rule does not "
                "reproduce"
            )
        s = forcing_stream_for(streams, var)
        if s is None:
            continue
        iv = s.input_interval
        if not iv or iv.startswith("stream:"):
            raise NotImplementedError(
                f"{where}: stream {s.name!r} carries {var} with "
                + (
                    "no input_interval — MALI refuses such an input stream "
                    "(`xml_stream_parser.c:386`)"
                    if not iv
                    else f"input_interval={iv!r}, another stream's interval by reference, which "
                    "the forcing-stream rule does not resolve"
                )
            )
        if iv in ("none", "final_only"):
            raise NotImplementedError(
                f"{where}: stream {s.name!r} carries {var} with input_interval={iv!r} — MALI "
                + ("never reads it" if iv == "none" else "reads it only at the stop")
                + "; the model consumes it at every step"
            )
        if "$" in os.path.basename(s.path):
            raise NotImplementedError(
                f"{where}: stream {s.name!r} carries {var} from a time-templated file name "
                f"({os.path.basename(s.path)!r}) — a file per interval; the rule reads one file "
                "of records"
            )


def streams_from_template(template_dir: str) -> dict:
    """A case's stream files and its input streams, from its streams.landice.

    ``<case>/streams.landice`` -> ``{stream name: absolute path}``, plus
    ``__output_filename_interval_years__`` and ``__forcing_streams__``, every input stream as an
    :class:`InputStream` (its interval and reference time are what the forcing-stream rule,
    `forcing.streams`, reads), after :func:`forcing_stream_census`.

    **Why this exists.** *A case is a definition*, its data as much as its namelist: a driver that
    names a case's files itself cannot run a case whose files are named otherwise, and the case's
    own ``streams.landice`` names them. Reading them is the same act as reading
    ``namelist.landice``, so it lives beside it, in the adapter.

    MALI resolves ``filename_template`` relative to the case directory, and the templates in a
    production case are plain filenames (the ``$Y`` substitution applies to OUTPUT streams, which we
    do not read here). A ``$`` in an input template is refused rather than guessed at.

    Args:
        template_dir: The case directory.

    Returns:
        Each stream's file by name, the output interval and the input streams.

    Raises:
        FileNotFoundError: If the case has no ``streams.landice``.
        NotImplementedError: If a required stream is missing, a read stream's filename is
            time-templated, or an input-output stream carries forcing at a cold start.
    """
    path = os.path.join(template_dir, "streams.landice")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} does not exist — a production case declares its input files "
            "in streams.landice, exactly as MALI reads them. Cases without one "
            "are staged diagnostic bundles, not production runs"
        )
    text = open(path, errors="replace").read()
    out: dict = {}
    melt_stream = None
    inputs: list = []
    for m in re.finditer(
        r'<(?:immutable_)?stream\s+name="([^"]+)"([\s\S]*?)>([\s\S]*?)(?=<(?:immutable_)?stream\s|</streams>)',
        text,
    ):
        name, body, inner = m.group(1), m.group(2), m.group(3)
        fm = re.search(r'filename_template="([^"]+)"', body)
        if not fm:
            continue
        out[name] = fm.group(1)
        # an input stream by its `type`: a per-step OUTPUT stream listing a forcing field (the
        # core-MALI cases' `output_fullstep`) is what MALI writes, never where it reads it, so a
        # forcing field taken from one is a field MALI never read. An "input;output" stream is not
        # read at a cold init nor forced (`mpas_li_core.F:151`, `:177`), so one carrying a forcing
        # field is refused rather than modelled
        if body.rstrip().endswith("/"):
            inner = ""  # a self-closing stream lists nothing
        tm = re.search(r'\btype="([^"]+)"', body)
        kinds = tm.group(1).split(";") if tm else []
        if "input" in kinds and "output" in kinds:
            _refuse_forcing_in_input_output(inner, name, path, cast("re.Match[str]", tm))
        elif "input" in kinds:
            im = re.search(r'input_interval="([^"]+)"', body)
            rm = re.search(r'reference_time="([^"]+)"', body)
            listed = tuple(re.findall(r'<var\s+name="([^"]+)"', inner))
            if m.group(0).startswith("<immutable_"):
                listed = listed or REGISTRY_STREAM_FIELDS.get(name, ())
            inputs.append(
                InputStream(
                    name=name,
                    path=os.path.join(template_dir, fm.group(1)),
                    variables=listed,
                    input_interval=im.group(1) if im else "",
                    reference_time=rm.group(1) if rm else "",
                )
            )
            # the input stream that lists floatingBasalMassBal (MALI's 'file' reads it)
            if "floatingBasalMassBal" in inputs[-1].variables:
                melt_stream = name
        _output_interval(body, name, out)
    # each forcing file by the variable it carries (REQUIRED_FIELDS), the grid by its name
    resolved = _resolved_streams(inputs, melt_stream, out, path, template_dir)
    # every input stream, as the forcing-stream rule reads it, once the census passes
    forcing_stream_census(tuple(inputs), where=path)
    resolved["__forcing_streams__"] = tuple(inputs)
    return resolved


def _refuse_forcing_in_input_output(inner: str, name: str, path: str, tm: "re.Match[str]") -> None:
    """Refuse an input;output stream that carries a forcing field.

    MALI reads no input;output stream at a cold init and forces none, which the forcing-stream rule
    does not reproduce.

    Args:
        inner: The stream's declaration body.
        name: Its name.
        path: The streams file.
        tm: The match of its ``type`` attribute.

    Raises:
        NotImplementedError: Where it carries one.
    """
    carried = set(re.findall(r'<var\s+name="([^"]+)"', inner)) & set(FORCING_FIELDS)
    if carried:
        raise NotImplementedError(
            f"{path}: stream {name!r} is type={tm.group(1)!r} and carries "
            f"{sorted(carried)} — MALI reads no input;output stream at a cold init and "
            "forces none, which the forcing-stream rule does not reproduce"
        )


def _output_interval(body: str, name: str, out: dict) -> None:
    """Record the output stream's file interval, in years.

    Args:
        body: The stream's declaration.
        name: Its name.
        out: The streams read, the interval added as ``__output_filename_interval_years__``.
    """
    if name == "output":
        iv = re.search(r'filename_interval="(\d+)-', body)
        if iv:
            out["__output_filename_interval_years__"] = int(iv.group(1))


def _resolved_streams(
    inputs: list, melt_stream: "str | None", out: dict, path: str, template_dir: str
) -> dict:
    """Resolve the required streams' files and the melt stream's.

    Args:
        inputs: The input streams declared.
        melt_stream: The stream carrying ``floatingBasalMassBal``, or None.
        out: Each stream's filename, by its name.
        path: The streams file.
        template_dir: The case directory its filenames are relative to.

    Returns:
        Each required stream's file by its key, the output interval and the melt stream's file.

    Raises:
        NotImplementedError: Where a required stream is missing or its filename is time-templated.
    """
    found = {"input": out.get("input")}
    for k, var in REQUIRED_FIELDS.items():
        spec = forcing_stream_for(tuple(inputs), var)
        found[k] = None if spec is None else out[spec.name]
    missing = sorted(k for k in REQUIRED_STREAMS if found[k] is None)
    if missing:
        raise NotImplementedError(
            f"{path} declares no {missing} stream(s) — required by "
            + "; ".join(
                f"{k}: {REQUIRED_STREAMS[k]}"
                + (f", the stream listing {REQUIRED_FIELDS[k]}" if k in REQUIRED_FIELDS else "")
                for k in missing
            )
        )
    resolved: dict = {}
    for k in REQUIRED_STREAMS:
        tmpl = cast("str", found[k])
        if "$" in tmpl:
            raise NotImplementedError(
                f"stream {k!r} has a time-templated filename ({tmpl!r}); only "
                "initial_only input streams are read here, and their templates "
                "are plain filenames"
            )
        resolved[k] = os.path.join(template_dir, tmpl)
    resolved["__output_filename_interval_years__"] = int(
        out.get("__output_filename_interval_years__", 5) or 5
    )
    if melt_stream is not None:
        if "$" in out[melt_stream]:
            raise NotImplementedError(
                f"stream {melt_stream!r} (floatingBasalMassBal) has a time-templated filename; "
                "one file of records is what the forcing reader takes"
            )
        resolved["__floatingBasalMassBal__"] = os.path.join(template_dir, out[melt_stream])
    return resolved


#: the member elements of a stream MALI's runtime parser reads (`xml_stream_parser.c:1781-1911`)
OUTPUT_STREAM_MEMBER_KINDS = ("file", "var", "var_array", "var_struct", "stream")


@dataclass(frozen=True)
class OutputStream:
    """One OUTPUT stream of ``streams.landice`` as MALI's stream manager reads it.

    Every ``<stream>`` / ``<immutable_stream>`` whose ``type`` holds ``output`` (MALI tests it with
    ``strstr``, `xml_stream_parser.c:1166`), its attributes VERBATIM (``""`` when absent: their
    defaults are the writer's to apply, as MALI's parser applies them,
    `xml_stream_parser.c:1140-1198`), and its ``members`` as DECLARED, in document order:
    ``(kind, name, packages)`` for each ``<var>``, ``<var_struct>``, ``<var_array>``, ``<stream>``
    and ``<file>``. Resolving members to MALI's variables is the adapter's
    (``solver/mali/registry.resolve_members``); an immutable stream's members are its Registry's, so
    it declares none.
    """

    name: str
    type: str
    immutable: bool
    filename_template: str
    filename_interval: str = ""
    reference_time: str = ""
    output_interval: str = ""
    clobber_mode: str = ""
    precision: str = ""
    packages: str = ""
    runtime_format: str = ""
    members: tuple = ()


def output_streams_from_text(text: str, where: str = "streams.landice") -> tuple:
    """A ``streams.landice`` text -> its :class:`OutputStream` s, in the file's order.

    MALI refuses an immutable stream that lists members (`xml_stream_parser.c:520-535`), and so does
    this reader; an attribute MALI does not read (``input_interal``, a case's typo) is ignored as
    MALI's parser ignores it.

    Args:
        text: A ``streams.landice`` text.
        where: The file the text is read from, for the refusal's message.

    Returns:
        The output streams, in the file's order.

    Raises:
        ValueError: If the root element is not ``<streams>``, or an immutable stream lists members.
    """
    import xml.etree.ElementTree as ET

    root = ET.fromstring(text.lstrip())
    if root.tag != "streams":
        raise ValueError(f"{where}: the root element is <{root.tag}>, not <streams>")
    out = []
    for el in root:
        if el.tag not in ("stream", "immutable_stream"):
            continue
        kind = el.get("type") or ""
        if "output" not in kind:
            continue
        members = tuple(
            (m.tag, m.get("name") or "", m.get("packages") or "")
            for m in el
            if m.tag in OUTPUT_STREAM_MEMBER_KINDS
        )
        immutable = el.tag == "immutable_stream"
        if immutable and members:
            raise ValueError(
                f"{where}: immutable stream {el.get('name')!r} lists members — MALI refuses "
                "fields added to an immutable stream (`xml_stream_parser.c:520-535`)"
            )
        out.append(
            OutputStream(
                name=el.get("name") or "",
                type=kind,
                immutable=immutable,
                filename_template=el.get("filename_template") or "",
                filename_interval=el.get("filename_interval") or "",
                reference_time=el.get("reference_time") or "",
                output_interval=el.get("output_interval") or "",
                clobber_mode=el.get("clobber_mode") or "",
                precision=el.get("precision") or "",
                packages=el.get("packages") or "",
                runtime_format=el.get("runtime_format") or "",
                members=members,
            )
        )
    return tuple(out)


def output_streams_from_template(template_dir: str) -> tuple:
    """``<case>/streams.landice`` -> every OUTPUT stream.

    ``<case>/streams.landice`` -> every OUTPUT stream (:func:`output_streams_from_text`): what MALI
    writes for this case, beside the input streams :func:`streams_from_template` reads.

    Args:
        template_dir: The case directory.

    Returns:
        The output streams, in the file's order.

    Raises:
        FileNotFoundError: If the case has no ``streams.landice``.
    """
    path = os.path.join(template_dir, "streams.landice")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} does not exist — a case declares its output streams in streams.landice, "
            "exactly as MALI reads them"
        )
    with open(path, errors="replace") as f:
        return output_streams_from_text(f.read(), where=path)
