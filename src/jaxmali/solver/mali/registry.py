"""MALI's Registry as data: what MALI's files are, per variable and per stream.

An adapter (solver-specific translation): MALI's own schema of every field it can write (type, the
dimensions in the order its files carry them, ``units`` and ``long_name`` as its files carry them),
the memberships of its immutable streams (``basicmesh``, ``input``, ``restart``, ``ismip6-gis``) and
of its var_structs (``globalStatsAM``, ``regionalStatsAM``, …), the packages that gate them, and
MALI's own package activation from a case's namelist. The bank, ``registry.json`` beside this
module, is :func:`registry_from_xml`'s output on the container's
``components/mpas-albany-landice/src/Registry_processed.xml`` at MALI ``fab1754df31``; its
``provenance`` names the file, its sha256 and the commit. A writer reads the bank, never the XML.

Every rule below is MPAS's or MALI's, cited where it is implemented:

* dimensions: the Registry lists them in Fortran order; MPAS's files carry them reversed, the
  unlimited ``Time`` outermost wherever the Registry lists it (``gen_inc.c:363-420`` takes ``Time``
  out of the list as ``hasTimeDimension``), and a ``text`` field's ``StrLen`` innermost;
* units / long_name: written as the attribute the generated code adds (``gen_inc.c:1829-1938``). Its
  quote-doubling loop formats ``sprintf(temp_str, "%s''%s", temp_str, token)`` (source and
  destination overlap), and the build in the container leaves ``''`` + the token on each pass, so a
  description holding an apostrophe is written as ``'`` + the text after its last apostrophe:
  ``xtime``'s *"model time, with format 'YYYY-MM-DD_HH:MM:SS'"* is generated as ``''''``
  (``inc/structs_and_variables.inc:1351``) and MALI's files carry ``long_name = "'"``. MPAS's I/O
  then writes the value Fortran-trimmed and cut at ``StrKIND`` = 512 (``mpas_io.F:4615-4624``,
  ``:4743``): ``totalChannelMelt``'s description ends in a blank its file does not carry.
  :func:`attribute_as_written` is both;
* a variable's packages: its own ``packages``, else its var_struct's (``gen_inc.c:2394-2470``,
  ``push_attributes``); it is active when any is (``gen_inc.c:1971-1990``). A ``scratch`` variable
  is never written (``mpas_io_streams.F:507``);
* a stream's members: a field is added only if it exists (else MALI refuses the stream,
  ``mpas_stream_manager.F:879-885``), is active (``:913-923``) and is not already in the stream
  (``:888-898``); it is written when the packages attached to it in that stream are (``:4383-4391``,
  ``parse_package_list`` ``:4641-4716``: any one active). A runtime stream adds its ``<file>``,
  ``<var>``, ``<var_array>``, ``<var_struct>`` and ``<stream>`` members in that order
  (``xml_stream_parser.c:1781-1911``); an immutable one its sub-streams, var_structs, var_arrays and
  vars (``gen_inc.c:2269-2369``). A stream included in another contributes its fields under the
  including element's packages only (``mpas_stream_manager.F:1003-1047``, ``gen_inc.c:2273-2296``);
* dimension sizes: the bank's ``dims`` holds each Registry ``definition`` verbatim, which MPAS
  applies only to a dimension no file read supplied (``inc/block_dimension_routines.inc:180-187``:
  ``nRegions`` is defined ``1`` and is read from a case's region masks, 16 where it has 16);
* packages: :func:`active_packages`, MALI's ``li_setup_packages``
  (``mpas_li_core_interface.F:143-196``) and ``li_analysis_setup_packages``
  (``mpas_li_analysis_driver.F:132-151``); every package starts ``.false.``
  (``inc/define_packages.inc``).
"""

import hashlib
import json
import os
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import cast

from jaxmali.core.streams import OutputStream

BANK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "registry.json")

#: MALI's source tree in the container, and the Registry the bank is read from inside it
MALI_SOURCE = "/software/mali/source"
REGISTRY_FILE = "components/mpas-albany-landice/src/Registry_processed.xml"


def _closure_variables() -> dict:
    """The per-step closure members' schema (``budget_closure_rule = per_step``), by name.

    Each half's (grounded, floating) unbooked flux at the face melt, the continuity and the calving
    stage, global and regional, each after the member before it, from the migration member (MALI's
    last budget member). No MALI writes them: the schema is the budget members' own (kg yr^-1, the
    struct's package).

    Returns:
        Each member's schema as the bank holds a variable's, with the member it follows
        (``after``).
    """
    out: dict = {}
    stages = (
        ("FaceMelt", "the face melt (the step-start column to the face-melted one)"),
        ("Continuity", "the continuity step, beyond the grounding-line flux and the migration"),
        ("Calving", "calving and the front's maintenance, beyond the calving members"),
    )
    for struct, prefix, after, dims, pkg in (
        ("globalStatsAM", "", "groundingLineMigrationFlux", ["Time"], "globalStatsAMPKG"),
        (
            "regionalStatsAM",
            "regionalSum",
            "regionalSumGroundingLineMigrationFlux",
            ["Time", "nRegions"],
            "regionalStatsAMPKG",
        ),
    ):
        for half in ("grounded", "floating"):
            for stage, what in stages:
                name = f"{half}{stage}UnbookedFlux"
                if prefix:
                    name = prefix + name[0].upper() + name[1:]
                out[name] = {
                    "struct": struct,
                    "type": "real",
                    "dimensions": dims,
                    "units": "kg yr^-1",
                    "long_name": (
                        f"mass flux into the {half} ice that no budget member books, over "
                        f"{what}{' within region' if prefix else ''}. Positive values "
                        f"represent {half} ice gained."
                    ),
                    "packages": pkg,
                    "after": after,
                }
                after = name
    return out


#: the per-step closure members a case declares by ``budget_closure_rule = per_step``
#: (``analysis.closure_members``). No MALI writes them; under the default (MALI's members) none
#: exists, and a stream naming one is refused as MALI refuses an unknown variable
CLOSURE_BUDGET_VARIABLES: dict = _closure_variables()

#: the namelist options MALI's package rules read (`mpas_li_core_interface.F:124-132`; the
#: analysis members' `config_AM_<member>_enable`, `mpas_li_analysis_driver.F:143`)
ANALYSIS_MEMBERS = (
    "globalStats",
    "regionalStats",
    "fluxGates",
)  # `mpas_li_analysis_driver.F:133-135`
PACKAGE_OPTIONS = (
    "config_velocity_solver",
    "config_SGH",
    "config_calving",
    "config_write_albany_ascii_mesh",
    "config_basal_mass_bal_float",
    "config_front_mass_bal_grounded",
    "config_use_3d_thermal_forcing_for_face_melt",
    "config_ocean_data_extrapolation",
    "config_thermal_solver",
) + tuple(f"config_AM_{m}_enable" for m in ANALYSIS_MEMBERS)

#: a member element of a stream, in the order MALI's runtime parser adds them
#: (`xml_stream_parser.c:1781-1911`) and the order the generator adds an immutable stream's
#: (`gen_inc.c:2269-2369`)
_RUNTIME_ORDER = ("file", "var", "var_array", "var_struct", "stream")
_IMMUTABLE_ORDER = ("stream", "var_struct", "var_array", "var")


#: MPAS's string kind, the longest attribute value its I/O writes (`mpas_kind_types.F:32`)
STRKIND = 512


def attribute_as_written(text: str) -> str:
    """A Registry ``description`` or ``units`` attribute as MALI's files carry it.

    Without an apostrophe the text is unchanged, else it is ``'`` + the text after its last
    apostrophe (the generated attribute, ``gen_inc.c:1926-1938`` as built,
    ``inc/structs_and_variables.inc:1351``); then it is trimmed of trailing blanks and cut at
    :data:`STRKIND` as MPAS's I/O writes it (``mpas_io.F:4615-4624``, ``:4743``).

    Args:
        text: The Registry's attribute text.

    Returns:
        The attribute's value as written.
    """
    if "'" in text:
        text = "'" + text.split("'")[-1]
    return text.rstrip(" ")[:STRKIND].rstrip(" ")


def _file_dimensions(registry_dims: str, vtype: str | None) -> list:
    """A variable's dimensions in the order MALI's files carry them (``gen_inc.c:363-420``).

    The Registry lists them in Fortran order; the file carries ``Time`` outermost, the rest
    reversed, and ``StrLen`` innermost for a text field.

    Args:
        registry_dims: The Registry's ``dimensions`` attribute, blank-separated.
        vtype: The variable's Registry type.

    Returns:
        The file's dimension names, outermost first.
    """
    dims = registry_dims.split()
    out = ["Time"] if "Time" in dims else []
    out += [d for d in reversed(dims) if d != "Time"]
    if vtype == "text":
        out.append("StrLen")
    return out


def registry_from_xml(path: str, *, mali_commit: str = "") -> dict:
    """Read ``Registry_processed.xml`` into the bank.

    The bank holds every variable's schema, the immutable streams and the var_structs with their
    packages, the package names, and the defaults of the options the package rules read. What the
    transcription does not model (a nested var_struct, a var_array, a var carrying ``streams=``) is
    refused rather than dropped.

    Args:
        path: The processed Registry file.
        mali_commit: The MALI commit the file is built at, recorded in the bank's ``provenance``.

    Returns:
        The bank: ``provenance``, ``dims``, ``packages``, ``package_options``, ``variables``,
        ``structs`` and ``streams``.

    Raises:
        ValueError: Where the Registry lacks an option the package rules read, or declares a
            variable twice.
        NotImplementedError: Where a var_struct nests a struct or a var_array, or a variable
            declares ``streams=``.
    """
    raw = open(path, "rb").read()
    # cpp leaves blank lines before the XML declaration
    root = ET.fromstring(raw.decode().lstrip())
    defaults: dict = {}
    for rec in root.findall("nml_record"):
        for opt in rec.findall("nml_option"):
            if opt.get("name") in PACKAGE_OPTIONS:
                defaults[opt.get("name")] = {
                    "type": opt.get("type"),
                    "default": opt.get("default_value"),
                }
    missing = sorted(set(PACKAGE_OPTIONS) - set(defaults))
    if missing:
        raise ValueError(f"{path}: the package rules read options the Registry lacks: {missing}")
    variables: dict = {}
    structs: dict = {}
    for struct in root.findall("var_struct"):
        sname = struct.get("name")
        if struct.find("var_struct") is not None or struct.find("var_array") is not None:
            raise NotImplementedError(f"{path}: var_struct {sname!r} nests a struct or var_array")
        spk = struct.get("packages") or ""
        members = []
        for v in struct.findall("var"):
            entry, name = _variable_entry(path, sname, spk, v, variables)
            variables[name] = entry
            members.append(name)
        structs[sname] = {"members": members}
        if spk:
            structs[sname]["packages"] = spk
    streams = _immutable_streams(root)
    return {
        "provenance": {
            "source": f"{MALI_SOURCE}/{REGISTRY_FILE}",
            "sha256": hashlib.sha256(raw).hexdigest(),
            "mali_commit": mali_commit,
            "reader": "jaxmali.solver.mali.registry.registry_from_xml",
        },
        "dims": {
            d.get("name"): d.get("definition")
            for g in root.findall("dims")
            for d in g.findall("dim")
        },
        "packages": [p.get("name") for g in root.findall("packages") for p in g.findall("package")],
        "package_options": defaults,
        "variables": variables,
        "structs": structs,
        "streams": streams,
    }


def _variable_entry(
    path: str, sname: str | None, spk: str, v: ET.Element, variables: dict
) -> tuple:
    """One Registry ``var`` element's bank entry: its schema as MALI's files carry it.

    Args:
        path: The processed Registry file, named in a refusal.
        sname: The var_struct the variable belongs to.
        spk: The var_struct's packages, the variable's where it names none.
        v: The ``var`` element.
        variables: The entries read so far, by name.

    Returns:
        ``(entry, name)``: the variable's schema (`variable`'s keys less ``name``, the ones the
        Registry gives) and its name.

    Raises:
        ValueError: Where the variable is declared twice.
        NotImplementedError: Where the variable declares ``streams=``.
    """
    name = v.get("name")
    if name in variables:
        raise ValueError(f"{path}: variable {name!r} is declared twice")
    if v.get("streams") is not None:
        raise NotImplementedError(f"{path}: variable {name!r} declares streams=")
    vtype = v.get("type")
    entry: dict = {
        "struct": sname,
        "type": vtype,
        "dimensions": _file_dimensions(v.get("dimensions") or "", vtype),
    }
    if v.get("units") is not None:
        entry["units"] = attribute_as_written(cast("str", v.get("units")))
    desc = v.get("description")
    if desc is not None:
        entry["long_name"] = attribute_as_written(desc)
        if entry["long_name"] != desc:
            entry["description"] = desc
    if v.get("default_value") is not None:
        entry["default_value"] = v.get("default_value")
    pk = v.get("packages") or spk
    if pk:
        entry["packages"] = pk
    if v.get("persistence") is not None:
        entry["persistence"] = v.get("persistence")
    return entry, name


def _immutable_streams(root: ET.Element) -> dict:
    """The Registry's immutable streams: each one's attributes and its member elements in order.

    Args:
        root: The processed Registry's root element.

    Returns:
        ``streams``.
    """
    streams: dict = {}
    for group in root.findall("streams"):
        for st in group.findall("stream"):
            if st.get("immutable") != "true":
                continue  # a runtime stream is the case's (`streams.landice`), not the Registry's
            entry: dict = {k: v for k, v in st.attrib.items() if k not in ("name", "immutable")}
            entry["members"] = [
                {
                    "kind": m.tag,
                    "name": m.get("name"),
                    **({"packages": m.get("packages")} if m.get("packages") else {}),
                }
                for m in st
                if m.tag in _RUNTIME_ORDER
            ]
            streams[st.get("name")] = entry
    return streams


def bank_text(registry: dict) -> str:
    """The bank's JSON as ``registry.json`` holds it: one variable, struct or stream per line.

    One entry per line keeps a re-bank's diff to the entries that changed.

    Args:
        registry: :func:`registry_from_xml`'s output.

    Returns:
        The text.
    """
    lines = ["{"]
    keys = list(registry)
    for i, key in enumerate(keys):
        tail = "," if i < len(keys) - 1 else ""
        value = registry[key]
        if key in ("variables", "structs", "streams"):
            lines.append(f"  {json.dumps(key)}: {{")
            items = list(value.items())
            for j, (name, entry) in enumerate(items):
                sep = "," if j < len(items) - 1 else ""
                lines.append(f"    {json.dumps(name)}: {json.dumps(entry)}{sep}")
            lines.append(f"  }}{tail}")
        else:
            lines.append(f"  {json.dumps(key)}: {json.dumps(value)}{tail}")
    lines.append("}")
    return "\n".join(lines) + "\n"


@lru_cache(maxsize=1)
def bank() -> dict:
    """The banked Registry (``registry.json``).

    Returns:
        :func:`registry_from_xml`'s output on the pinned MALI's Registry.
    """
    with open(BANK) as f:
        return json.load(f)


def variable(name: str) -> dict:
    """One variable's schema as MALI writes it.

    The variable is the bank's, or one of :data:`CLOSURE_BUDGET_VARIABLES`.

    Args:
        name: The variable's MALI name.

    Returns:
        ``name``, ``struct`` (the var_struct it belongs to), ``type``, ``dimensions`` (the file's
        order), ``units`` (``None`` when MALI writes no units attribute), ``long_name`` (the
        attribute), ``description`` (the Registry's), ``default_value``, ``packages`` (effective)
        and ``persistence``.

    Raises:
        KeyError: Where ``name`` is not a variable of MALI's Registry, which MALI refuses in a
            stream (`mpas_stream_manager.F:879-885`).
    """
    v = bank()["variables"].get(name, CLOSURE_BUDGET_VARIABLES.get(name))
    if v is None:
        raise KeyError(
            f"{name!r} is not a variable of MALI's Registry ({bank()['provenance']['source']}) — "
            "MALI refuses a stream listing it (`mpas_stream_manager.F:879-885`)"
        )
    return {
        "name": name,
        "struct": v["struct"],
        "type": v["type"],
        "dimensions": tuple(v["dimensions"]),
        "units": v.get("units"),
        "long_name": v.get("long_name"),
        "description": v.get("description", v.get("long_name")),
        "default_value": v.get("default_value"),
        "packages": v.get("packages", ""),
        "persistence": v.get("persistence", ""),
    }


def file_dtype(name: str, precision: str = "") -> str:
    """The numpy dtype MALI's file carries a variable in, for a stream's precision.

    A real is ``float32`` under ``single`` and the build's real kind (double) otherwise
    (`xml_stream_parser.c:1683-1697`); an integer is ``int32``; text is ``S1``.

    Args:
        name: The variable's MALI name.
        precision: The stream's ``precision`` attribute; empty for the build's own.

    Returns:
        The dtype's name.

    Raises:
        NotImplementedError: Where the variable's Registry type has no file dtype here.
    """
    vtype = variable(name)["type"]
    if vtype == "real":
        return "float32" if "single" in (precision or "") else "float64"
    if vtype == "integer":
        return "int32"
    if vtype == "text":
        return "S1"
    raise NotImplementedError(f"{name!r}: Registry type {vtype!r} has no file dtype here")


def struct_members(struct_name: str, *, closure: bool = False) -> tuple:
    """A var_struct's variables in the Registry's order.

    The order is the pool's insertion order, which ``MPAS_stream_mgr_add_pool`` iterates
    (`mpas_stream_manager.F:761-811`).

    Args:
        struct_name: The var_struct's name.
        closure: Include the per-step closure members (:data:`CLOSURE_BUDGET_VARIABLES`), each
            after the member it follows.

    Returns:
        The member names.

    Raises:
        KeyError: Where ``struct_name`` is not a var_struct of MALI's Registry, which MALI refuses
            in a stream (`mpas_stream_manager.F:751-756`).
    """
    s = bank()["structs"].get(struct_name)
    if s is None:
        raise KeyError(
            f"{struct_name!r} is not a var_struct of MALI's Registry — MALI refuses a stream "
            "listing it (`mpas_stream_manager.F:751-756`)"
        )
    members = list(s["members"])
    if closure:
        for name, v in CLOSURE_BUDGET_VARIABLES.items():
            if v["struct"] == struct_name:
                members.insert(members.index(v["after"]) + 1, name)
    return tuple(members)


def _any_active(packages: str, active: frozenset) -> bool:
    """Whether a stream's package list is active, as ``parse_package_list`` reads it.

    The list is active when it is empty or any one of its packages is
    (`mpas_stream_manager.F:4641-4716`).

    Args:
        packages: The ``;``-separated package names.
        active: The active packages.

    Returns:
        True where the list is empty or names an active package.
    """
    names = [p for p in (packages or "").split(";") if p]
    return not names or any(p in active for p in names)


def _variable_active(name: str, active: Iterable) -> bool:
    """Whether MALI allocates a variable and can write it.

    Its effective packages are active (`gen_inc.c:1971-1990`) and it is not ``scratch``
    (`mpas_io_streams.F:507`).

    Args:
        name: The variable's MALI name.
        active: The active packages.

    Returns:
        True where MALI writes the variable in a stream that lists it.
    """
    v = variable(name)
    return v["persistence"] != "scratch" and _any_active(v["packages"], frozenset(active))


def _add(entries: dict, name: str, packages: str, active: frozenset, closure: bool) -> None:
    """Add a field to a stream's pool as ``MPAS_stream_mgr_add_field`` does.

    The field must exist; it is skipped when inactive or already in the stream, and carries the
    packages attached here (`mpas_stream_manager.F:879-923`).

    Args:
        entries: The stream's pool so far, ``{name: packages}``, extended in place.
        name: The field's MALI name.
        packages: The packages the stream attaches to the field.
        active: The active packages.
        closure: Whether the per-step closure members (:data:`CLOSURE_BUDGET_VARIABLES`) exist.

    Raises:
        KeyError: Where the field is not a variable of the Registry in use, which MALI refuses in a
            stream (`mpas_stream_manager.F:879-885`).
    """
    if name in CLOSURE_BUDGET_VARIABLES and not closure:
        raise KeyError(
            f"{name!r} is a per-step closure member, not a variable of MALI's "
            "Registry — MALI refuses a stream listing it (`mpas_stream_manager.F:879-885`); a case "
            "declares it by budget_closure_rule = per_step"
        )
    variable(name)  # raises for a field MALI does not have
    if name in entries or not _variable_active(name, active):
        return
    entries[name] = packages


def _immutable_pool(stream_name: str, active: frozenset) -> dict:
    """An immutable stream's field pool, as the generated ``li_setup_immutable_streams`` builds it.

    Its sub-streams, var_structs, var_arrays and vars are added in that order
    (`gen_inc.c:2269-2369`).

    Args:
        stream_name: The immutable stream's name.
        active: The active packages.

    Returns:
        The pool, ``{name: packages}``, in the order the fields are added.

    Raises:
        KeyError: Where ``stream_name`` is not an immutable stream of MALI's Registry.
    """
    st = bank()["streams"].get(stream_name)
    if st is None:
        raise KeyError(f"{stream_name!r} is not an immutable stream of MALI's Registry")
    entries: dict = {}
    for kind in _IMMUTABLE_ORDER:
        for m in st["members"]:
            if m["kind"] != kind:
                continue
            _add_immutable_member(active, entries, kind, m, stream_name)
    return entries


def _add_immutable_member(
    active: frozenset, entries: dict, kind: str, m: dict, stream_name: str
) -> None:
    """Add one immutable-stream member's fields to the pool: a sub-stream, a var_struct or a var.

    Args:
        active: The active packages.
        entries: The stream's pool so far, ``{name: packages}``, extended in place.
        kind: The member's element: ``stream``, ``var_struct``, ``var_array`` or ``var``.
        m: The member as the bank holds it: its ``kind``, ``name`` and ``packages``.
        stream_name: The immutable stream's name, named in a refusal.

    Raises:
        ValueError: Where a sub-stream is not an immutable stream, which MALI's generator refuses
            (`gen_inc.c:2320-2323`).
    """
    pk = m.get("packages", "")
    if kind == "stream":
        sub = bank()["streams"].get(m["name"])
        if sub is None:
            raise ValueError(
                f"immutable stream {stream_name!r} contains the mutable stream "
                f"{m['name']!r}, which MALI's generator refuses (`gen_inc.c:2320-2323`)"
            )
        for k2 in ("var", "var_array", "var_struct"):
            for m2 in sub["members"]:
                if m2["kind"] == k2:
                    names = struct_members(m2["name"]) if k2 == "var_struct" else (m2["name"],)
                    for n in names:
                        _add(entries, n, pk, active, False)
    elif kind == "var_struct":
        for n in struct_members(m["name"]):
            _add(entries, n, pk, active, False)
    else:
        _add(entries, m["name"], pk, active, False)


def stream_members(stream_name: str, active_packages: Iterable) -> tuple:
    """An immutable stream's variables as MALI writes them, in its order.

    The pool is the one the generator builds, each field written when its packages in the stream are
    active (`mpas_stream_manager.F:4383-4391`).

    Args:
        stream_name: The immutable stream's name.
        active_packages: The active packages (:func:`active_packages`).

    Returns:
        The names of the variables MALI writes.
    """
    active = frozenset(active_packages)
    pool = _immutable_pool(stream_name, active)
    return tuple(n for n, pk in pool.items() if _any_active(pk, active))


def _stream_active(stream: OutputStream, active_packages: Iterable) -> bool:
    """Whether MALI writes a stream at all, by its ``packages``.

    It does when the stream names none or any one is active: ``stream_active_pkg_check``
    (`mpas_stream_manager.F:4590-4623`).

    Args:
        stream: The case's output stream.
        active_packages: The active packages.

    Returns:
        True where the stream is written.
    """
    return _any_active(stream.packages, frozenset(active_packages))


def resolve_members(
    stream: OutputStream,
    active_packages: Iterable,
    streams: tuple = (),
    *,
    closure: bool = False,
) -> tuple:
    """The variables MALI writes in a case's output stream, in its order.

    An immutable stream's members are the Registry's (:func:`stream_members`). A runtime stream's
    are its declared members added in MALI's order (`xml_stream_parser.c:1781-1911`), a ``<stream>``
    member resolving to an immutable stream's pool or else to the matching runtime stream of
    ``streams`` (its ``var``, ``var_array`` and ``var_struct`` members, under the including
    element's packages, `:1877-1909`).

    Args:
        stream: The case's output stream.
        active_packages: The active packages (:func:`active_packages`).
        streams: The case's runtime streams, which a ``<stream>`` member may include.
        closure: Include the per-step closure members (:data:`CLOSURE_BUDGET_VARIABLES`) in a
            runtime stream's analysis structs; the immutable streams are the bank's.

    Returns:
        The variable names, empty where the stream's packages are inactive.

    Raises:
        ValueError: Where an immutable stream lists members, which MALI refuses
            (`xml_stream_parser.c:520-535`).
        NotImplementedError: Where a ``<file>`` member lists its fields in another file.
    """
    active = frozenset(active_packages)
    if not _stream_active(stream, active):
        return ()
    if stream.immutable:
        if stream.members:
            raise ValueError(
                f"immutable stream {stream.name!r} lists members — MALI refuses fields added to "
                "an immutable stream (`xml_stream_parser.c:520-535`)"
            )
        return stream_members(stream.name, active)
    entries: dict = {}
    for kind in _RUNTIME_ORDER:
        for k, name, pk in stream.members:
            if k != kind:
                continue
            if kind == "file":
                raise NotImplementedError(
                    f"stream {stream.name!r}: a <file> member lists its fields in another file "
                    f"({name!r}, `xml_stream_parser.c:1781-1809`), which is not resolved here"
                )
            _add_a_member(entries, (kind, name, pk), active, closure, (stream, streams))
    return tuple(n for n, pk in entries.items() if _any_active(pk, active))


def _add_a_member(
    entries: dict,
    member: tuple[str, str, str],
    active: frozenset,
    closure: bool,
    including: tuple[OutputStream, tuple],
) -> None:
    """Add one declared member of a runtime stream to its pool, as its kind resolves.

    A ``var`` or ``var_array`` adds the field, a ``var_struct`` its members, and a ``<stream>``
    an immutable stream's pool, or else the matching runtime stream's members
    (`xml_stream_parser.c:1781-1911`).

    Args:
        entries: The stream's pool so far, extended in place.
        member: ``(kind, name, pk)``, the member's kind, its name and its packages.
        active: The active packages.
        closure: Whether the per-step closure members exist (:func:`_add`).
        including: ``(stream, streams)``, the including stream and the case's runtime
            streams, which a ``<stream>`` member may include.
    """
    kind, name, pk = member
    stream, streams = including
    if kind in ("var", "var_array"):
        _add(entries, name, pk, active, closure)
    elif kind == "var_struct":
        for n in struct_members(name, closure=closure):
            _add(entries, n, pk, active, closure)
    elif name in bank()["streams"]:
        for n in _immutable_pool(name, active):
            _add(entries, n, pk, active, False)
    else:
        match = _included_stream(name, stream, streams)
        _add_the_included_members(entries, match, pk, active, closure)


def _add_the_included_members(
    entries: dict, match: OutputStream, pk: str, active: frozenset, closure: bool
) -> None:
    """Add an included runtime stream's members to a stream's pool, kind by kind.

    Its ``var``, ``var_array`` and ``var_struct`` members are added in that order, under the
    including element's packages (`xml_stream_parser.c:1877-1909`).

    Args:
        entries: The including stream's pool so far, extended in place.
        match: The included runtime stream.
        pk: The including element's packages.
        active: The active packages.
        closure: Whether the per-step closure members exist (:func:`_add`).
    """
    for k2 in ("var", "var_array", "var_struct"):
        for kk, n2, _ in match.members:
            if kk == k2:
                names = struct_members(n2, closure=closure) if k2 == "var_struct" else (n2,)
                for n in names:
                    _add(entries, n, pk, active, closure)


def _included_stream(name: str, stream: OutputStream, streams: tuple) -> OutputStream:
    """The runtime stream of ``streams`` that a ``<stream>`` member of ``stream`` includes.

    Args:
        name: The included stream's name.
        stream: The including stream, named in a refusal.
        streams: The case's runtime streams.

    Returns:
        ``match``.

    Raises:
        KeyError: Where ``name`` is neither an immutable stream of MALI's Registry nor one of
            ``streams``.
    """
    match = next((s for s in streams if s.name == name), None)
    if match is None:
        raise KeyError(
            f"stream {stream.name!r} includes {name!r}, neither an immutable stream "
            "of MALI's Registry nor one of the given streams"
        )
    return match


def _option(options: dict, name: str) -> "bool | str":
    """One package option's value read as Fortran reads it; the Registry's default where omitted.

    A logical is read from ``.true.``, ``T`` or ``F`` (or MALI's own file attribute, ``YES`` or
    ``NO``); a character option is trimmed and unquoted.

    Args:
        options: The namelist's options, ``{name: value}``.
        name: The option's name.

    Returns:
        A logical option as a bool, a character option as its text.

    Raises:
        ValueError: Where a logical option's value is not a Fortran logical.
    """
    spec = bank()["package_options"][name]
    raw = options.get(name, spec["default"])
    if spec["type"] == "logical":
        if isinstance(raw, bool):
            return raw
        text = str(raw).strip().strip("'\"").lstrip(".").upper()
        if text in ("YES", "NO"):
            return text == "YES"
        if text[:1] in ("T", "F"):
            return text[:1] == "T"
        raise ValueError(f"{name} = {raw!r} is not a Fortran logical")
    return str(raw).strip().strip("'\"").rstrip()


# MALI's velocity package by ``config_velocity_solver``; every other balance is the higher-order one
_VELOCITY_PACKAGE = {"sia": "SIAvelocity"}


def active_packages(options: Mapping) -> frozenset:
    """MALI's package activation from a case's namelist options.

    The options are ``{name: value}``, or :func:`jaxmali.core.config.namelist_options`'
    ``{(section, name): value}``; an option the namelist omits takes the Registry's default. Each
    rule is MALI's:

    * ``SIAvelocity`` when ``config_velocity_solver == 'sia'``, else ``higherOrderVelocity``
      (`mpas_li_core_interface.F:143-151`);
    * ``hydro`` under ``config_SGH`` (`:153-156`);
    * ``observations`` under ``config_write_albany_ascii_mesh`` (`:158-162`);
    * ``extrapOceanData`` under ``config_ocean_data_extrapolation`` (`:164-168`);
    * ``ismip6ShelfMelt`` when ``config_basal_mass_bal_float == 'ismip6'``, or
      ``config_front_mass_bal_grounded == 'ismip6'`` with
      ``config_use_3d_thermal_forcing_for_face_melt``, or under
      ``config_ocean_data_extrapolation`` (`:170-179`);
    * ``ismip6GroundedFaceMelt`` when ``config_front_mass_bal_grounded == 'ismip6'`` or
      ``config_calving == 'ismip6_retreat'`` (`:181-185`);
    * ``thermal`` when ``config_thermal_solver`` is ``'temperature'`` or ``'enthalpy'``
      (`:187-191`);
    * ``<member>AMPKG`` under ``config_AM_<member>_enable`` for globalStats, regionalStats and
      fluxGates (`mpas_li_analysis_driver.F:132-151`).

    Args:
        options: The namelist's options.

    Returns:
        The active package names.
    """
    opts = {(k[1] if isinstance(k, tuple) else k): v for k, v in options.items()}

    def o(name: str) -> "bool | str":
        return _option(opts, name)

    active = set()
    # the velocity package by the namelist's momentum balance (`mpas_li_core_interface.F`), a MALI
    # rule on config_velocity_solver, not the backend flag
    active.add(_VELOCITY_PACKAGE.get(str(o("config_velocity_solver")), "higherOrderVelocity"))
    if o("config_SGH"):
        active.add("hydro")
    if o("config_write_albany_ascii_mesh"):
        active.add("observations")
    if o("config_ocean_data_extrapolation"):
        active.add("extrapOceanData")
    if (
        o("config_basal_mass_bal_float") == "ismip6"
        or (
            o("config_front_mass_bal_grounded") == "ismip6"
            and o("config_use_3d_thermal_forcing_for_face_melt")
        )
        or o("config_ocean_data_extrapolation")
    ):
        active.add("ismip6ShelfMelt")
    if o("config_front_mass_bal_grounded") == "ismip6" or o("config_calving") == "ismip6_retreat":
        active.add("ismip6GroundedFaceMelt")
    if o("config_thermal_solver") in ("temperature", "enthalpy"):
        active.add("thermal")
    for member in ANALYSIS_MEMBERS:
        if o(f"config_AM_{member}_enable"):
            active.add(f"{member}AMPKG")
    return frozenset(active)


if __name__ == "__main__":
    import sys

    # python -m jaxmali.solver.mali.registry <Registry_processed.xml> <MALI commit>: re-banks
    with open(BANK, "w") as f:
        f.write(bank_text(registry_from_xml(sys.argv[1], mali_commit=sys.argv[2])))
