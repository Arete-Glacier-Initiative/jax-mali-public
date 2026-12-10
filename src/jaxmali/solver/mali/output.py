"""Readers and the writer for MALI run outputs.

A MALI run's ``output`` directory holds the global statistics (domain-integrated diagnostics per
timestep) and the annual state files (thickness, velocity and basal fields). The
helpers are thin xarray wrappers, so tests and validation code share one entry point.
"""

import concurrent.futures
import functools
import json
import os
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import numpy as np
import xarray as xr

from jaxmali.runtime import NETCDF_LOCK

if TYPE_CHECKING:
    from tracemalloc import Snapshot
    from typing import Any, Literal

    import netCDF4

    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.core.streams import OutputStream
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Model
    from jaxmali.solver.fo.head import FOBackend
    from jaxmali.solver.mali.providers import Record, Statics


def open_output_state(paths: str | list[str]) -> xr.Dataset:
    """Open one or more MALI ``output_state_YYYY.nc`` files as a single dataset.

    Args:
        paths: The file or files.

    Returns:
        The dataset.
    """
    if isinstance(paths, str):
        return xr.open_dataset(paths)
    return xr.open_mfdataset(paths, combine="by_coords")


def annual_records(case_dir: str, run_dir: str) -> dict:
    """A run's ``output`` stream at 1 January, read as MALI writes it.

    MALI's own run or ours, whatever the stream's file template (``output/output_2d_$Y.nc``,
    ``output/output_state_$Y.nc``).

    The files are those the case's ``streams.landice`` declares for its ``output`` stream, under
    ``run_dir`` (MALI resolves the template against the directory it runs in); each record at
    ``YYYY-01-01_00:00:00`` is taken once, in time order, a record two files hold read from the
    first. Returns ``{"xtime": [...], "years": (n,), "thickness": (n, nCells), "u_surface",
    "v_surface": (n, nCells)}``, the velocity ``uReconstructX/Y`` at the top interface in MALI's m
    s⁻¹, and ``"bed_topography": (n, nCells)`` when every record carries ``bedTopography``: each
    record's own bed, because a run whose bed moves (``config_uplift_method = fastisostasy``) floats
    and grounds its ice on that record's bed.

    Args:
        case_dir: The case directory.
        run_dir: The run's directory.

    Returns:
        The records' times, years, thickness and surface velocity.

    Raises:
        FileNotFoundError: If no file of the stream's template is found.
    """
    import glob
    import re

    import netCDF4

    from jaxmali.core.streams import output_streams_from_template

    stream = next(s for s in output_streams_from_template(case_dir) if s.name == "output")
    pattern = re.sub(r"\$[YMDhms]", "*", stream.filename_template)
    files = sorted(glob.glob(os.path.join(run_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"{os.path.join(run_dir, pattern)}: no file of the output stream")
    recs: dict = {}
    for path in files:
        with netCDF4.Dataset(path) as d:
            d.set_auto_mask(False)
            xt = [s.strip() for s in netCDF4.chartostring(np.asarray(d[_XTIME][:]))]
            for k, x in enumerate(xt):
                if x[5:] != "01-01_00:00:00" or x in recs:
                    continue
                recs[x] = (
                    np.asarray(d["thickness"][k], np.float64),
                    np.asarray(d["uReconstructX"][k, :, 0], np.float64),
                    np.asarray(d["uReconstructY"][k, :, 0], np.float64),
                    np.asarray(d["bedTopography"][k], np.float64)
                    if "bedTopography" in d.variables
                    else None,
                )
    order = sorted(recs)
    out = {
        "xtime": order,
        "years": np.asarray([int(x[:4]) for x in order]),
        "thickness": np.stack([recs[x][0] for x in order]),
        "u_surface": np.stack([recs[x][1] for x in order]),
        "v_surface": np.stack([recs[x][2] for x in order]),
    }
    if all(recs[x][3] is not None for x in order):
        out["bed_topography"] = np.stack([recs[x][3] for x in order])
    return out


# ---- the writer ----------------------------------------------------------
# Placement: "output layout and its transpose" is adapter work, `solver/mali/`, and nowhere else. It
# goes beside the reader because they are the two halves of one convention: a writer that drifted
# from the reader would be discovered by a consumer, not by a gate.
#
# It is a mirror, not a design. `schema_from` is required and it is a MALI output file: the
# dimensions, the variable names, their dtypes, their `units` and `long_name`, the unlimited Time
# axis, the static mesh block and MALI's own global-attribute config dump all come from it verbatim.
# Nothing here decides what MALI's format is.
#
# Why required rather than optional: an invented schema that merely "looks like" MALI's is the
# failure this exists to prevent, and a default would make it the easy path. A run with no reference
# output to mirror has to say so.

#: MALI writes `xtime` as a (Time, StrLen) array of single characters.
_XTIME = "xtime"


#: The output field declaration: every time-varying variable in MALI's `output` stream, with its
#: disposition.
#:
#: Zero is a legitimate value here (`vonMisesStress` is exactly zero in MALI's own output under
#: `config_calving = 'none'`), so "unfilled" and "correctly zero" would be the same empty cell, the
#: shape `FieldSpec.conversion` was given two states to break (solver/capabilities.py). A round-trip
#: gate that asserts only the fields it wrote come back bitwise is blind to every field not written.
#:
#: Three dispositions:
#:
#: - ``("filled", <source>)``: written from the trajectory; the source names where the values come
#:   from, so a reader can check the claim.
#: - ``("zero", <receipt>)``: MALI itself writes zero here under this case's configuration, asserted
#:   against MALI's own file rather than assumed.
#: - ``("absent", <reason>)``: not derivable from what a run banks, with what it would take. A
#:   declared gap, not a silent one.
OUTPUT_FIELDS: dict[str, tuple[str, str]] = {
    "xtime": ("filled", "the record's year as YYYY-01-01_00:00:00, NUL-padded to StrLen"),
    "daysSinceStart": ("filled", "t_years * 365"),
    "thickness": ("filled", "the trajectory's H at this instant"),
    "bedTopography": ("filled", "the run's bed (static, but MALI writes it every record)"),
    "lowerSurface": ("filled", "parameterizations.extent.lower_surface — the model's own law"),
    "upperSurface": ("filled", "lowerSurface + H"),
    "cellMask": ("filled", "parameterizations.extent.mali_masks, cell mask"),
    "vertexMask": (
        "filled",
        "parameterizations.extent.mali_masks, VERTEX mask — the "
        "second return, which the writer was discarding",
    ),
    "deltat": ("filled", "the dt of the step that ended at this record (MALI's convention)"),
    "uReconstructX": ("filled", "the solve's reconstructed velocity at this record"),
    "uReconstructY": ("filled", "the solve's reconstructed velocity at this record"),
    "surfaceSpeed": ("filled", "hypot(uReconstructX, uReconstructY) at interface 0"),
    "xvelmean": (
        "filled",
        "the SIGMA-WEIGHTED depth average of uReconstructX "
        "(layerThicknessFractions over layer midpoints), which is what MALI's "
        "own xvelmean is — not a plain mean over interfaces",
    ),
    "yvelmean": ("filled", "the sigma-weighted depth average of uReconstructY"),
    "basalTemperature": (
        "filled",
        "state.basal_T — banked per record and never written to the .nc",
    ),
    "surfaceTemperature": (
        "filled",
        "the surface layer of state.T (index 0 is the top interface, the layout seed_index writes)",
    ),
    "damage": (
        "filled",
        "the grid file's own damage field (static input; MALI carries it "
        "through every record and hist_08's is 27.66 % non-zero)",
    ),
    "vonMisesStress": (
        "zero",
        "MALI's OWN hist_08 output is EXACTLY zero here (|max| 0.0, "
        "0.00 % non-zero) because config_calving = 'none'. Asserted against "
        "MALI's file by test_the_writer_fills_MALIs_OWN_field_set, never assumed",
    ),
    "normalVelocity": (
        "absent",
        "MALI's is (nEdges, nVertInterfaces) — the LAYERED edge "
        "velocity. A run banks only the depth-averaged u_edge at state0 "
        "(u_edge_start), so the per-record layered field is not recoverable "
        "from the trajectory. It would take banking the solver's layered edge "
        "velocity per record — a driver change costing memory, not a writer fix",
    ),
    "betaSolve": (
        "absent",
        "the basal friction coefficient the SOLVE used. The FO backend can "
        "recompute it from parameterizations.friction, but it is not banked per "
        "record, so the writer has nothing to read",
    ),
}


def sigma_depth_average(u_interfaces: np.ndarray, layer_fractions: np.ndarray) -> np.ndarray:
    """The sigma-weighted depth average of an interface-valued field.

    What MALI's ``xvelmean``/``yvelmean`` are.

    ``u_interfaces`` is ``(nCells, nVertInterfaces)`` surface-first (index 0 is the top interface,
    the layout ``seed_index`` writes and the one ``basal_speed`` reads from the other end).
    ``layer_fractions`` is ``layerThicknessFractions``, one per layer, summing to 1.

    A plain mean over interfaces would be a different quantity, and on a non-uniform sigma grid a
    visibly wrong one: MALI averages the layer midpoints weighted by each layer's own thickness
    fraction (``li_layer_normal_velocity``, the same convention the seam's depth-average forward
    uses). With n_layers = n_interfaces - 1, the midpoint of layer k is the mean of interfaces k and
    k+1.

    Args:
        u_interfaces: The field per cell and interface, surface first.
        layer_fractions: MALI's ``layerThicknessFractions``.

    Returns:
        The depth average per cell.

    Raises:
        ValueError: If the shapes disagree.
    """
    u = np.asarray(u_interfaces, dtype=np.float64)
    f = np.asarray(layer_fractions, dtype=np.float64).reshape(-1)
    if u.shape[-1] != f.size + 1:
        raise ValueError(
            f"{u.shape[-1]} interfaces against {f.size} layer fractions — the "
            "sigma convention is interfaces = layers + 1"
        )
    midpoints = 0.5 * (u[..., :-1] + u[..., 1:])
    return np.einsum("...l,l->...", midpoints, f) / f.sum()


def output_record(
    *,
    year: int,
    t_years: float,
    thickness: np.ndarray,
    bed: np.ndarray,
    lower_surface: np.ndarray,
    cell_mask: np.ndarray,
    vertex_mask: np.ndarray | None = None,
    damage: np.ndarray | None = None,
    u_pair: tuple | None = None,
    layer_fractions: np.ndarray | None = None,
    surface_temperature: np.ndarray | None = None,
    basal_temperature: np.ndarray | None = None,
    deltat: float | None = None,
) -> dict:
    """One output record, in MALI's field names: the writer's half of the contract.

    It is here because the module map puts MALI-output readers and writers with their model, and
    this is the writer's field set: which variables a record carries, under which MALI names, in
    which layout.

    The physics is not computed here. ``lower_surface`` and the masks come from
    ``parameterizations/extent`` (the model's own laws, so these fields are not a second derivation
    of MALI's), and this function does field naming, layout and pure array arithmetic. That is the
    adapter's job and nothing more.

    Fields the caller omits are left out of the record and the writer zero-fills them;
    :data:`OUTPUT_FIELDS` is where each one's disposition is declared.

    Args:
        year: The record's year.
        t_years: The record's time [yr].
        thickness: The ice thickness per cell [m].
        bed: The bed elevation per cell [m].
        lower_surface: The lower surface per cell [m].
        cell_mask: MALI's cell mask words.
        vertex_mask: MALI's vertex mask words, or None.
        damage: The damage per cell, or None.
        u_pair: The velocity's x and y components per cell and interface, or None.
        layer_fractions: MALI's ``layerThicknessFractions``, or None.
        surface_temperature: The surface temperature per cell [K], or None.
        basal_temperature: The basal temperature per cell [K], or None.
        deltat: The step's length [s], or None.

    Returns:
        The record.
    """
    rec: dict = {
        "xtime": f"{year:04d}-01-01_00:00:00",
        "daysSinceStart": t_years * 365.0,
        "thickness": thickness,
        # Static but time-varying in the schema, and MALI writes it every record: a comparison that
        # has to reach for a different file for the bed is one join away from a bug.
        "bedTopography": bed,
        "lowerSurface": lower_surface,
        "upperSurface": lower_surface + thickness,
        "cellMask": cell_mask,
    }
    if vertex_mask is not None:
        rec["vertexMask"] = vertex_mask
    if damage is not None:
        rec["damage"] = damage
    if surface_temperature is not None:
        rec["surfaceTemperature"] = surface_temperature
    if basal_temperature is not None:
        rec["basalTemperature"] = basal_temperature
    if deltat is not None:
        rec["deltat"] = deltat
    if u_pair is not None:
        ux, uy = (np.asarray(a) for a in u_pair)
        rec["uReconstructX"], rec["uReconstructY"] = ux, uy
        # Surface-first: index 0 is the top interface.
        rec["surfaceSpeed"] = np.hypot(ux[:, 0], uy[:, 0])
        if layer_fractions is not None:
            rec["xvelmean"] = sigma_depth_average(ux, layer_fractions)
            rec["yvelmean"] = sigma_depth_average(uy, layer_fractions)
    return rec


def append_output_state(
    path: str,
    records: list[dict],
    *,
    schema_from: str,
    global_attrs: dict | None = None,
) -> str:
    """Append records to a MALI-format output file.

    Append ``records`` to a MALI-format output file, creating it from ``schema_from`` when
    absent. Cost is O(len(records)), not O(file): `Time` is an unlimited dimension in MALI's own
    schema and in ours.

    :func:`write_output_state` is this function on a fresh file, so there is one implementation and
    a whole-file write is the special case.

    Args:
        path: The file's path.
        records: One dict per output time, keyed by MALI's variable names.
        schema_from: The MALI file whose schema, statics and attributes the file mirrors.
        global_attrs: Global attributes merged over the schema's, or None.

    Returns:
        The path written.
    """
    import netCDF4

    exists = os.path.exists(path)
    with netCDF4.Dataset(schema_from) as src:
        mode: Literal["a", "w"] = "a" if exists else "w"
        with netCDF4.Dataset(path, mode, format="NETCDF3_64BIT_OFFSET") as dst:
            if not exists:
                for name, dim in src.dimensions.items():
                    dst.createDimension(name, None if dim.isunlimited() else len(dim))
                attrs = {k: v for k, v in src.__dict__.items()}
                attrs.update(global_attrs or {})
                dst.setncatts(attrs)
                for name, var in src.variables.items():
                    out = dst.createVariable(name, var.dtype, var.dimensions)
                    out.setncatts({k: v for k, v in var.__dict__.items()})
                    if "Time" in var.dimensions:
                        continue
                    out[:] = var[:]  # the static mesh block, verbatim
            t0 = len(dst.dimensions["Time"])
            for i, rec in enumerate(records):
                t = t0 + i
                for name, var in src.variables.items():
                    if "Time" not in var.dimensions:
                        continue
                    # Every time-varying variable the caller does not supply is zero-filled first.
                    # NETCDF3 declares a variable without initialising it, so a field the caller
                    # does not supply would read back as uninitialised disk content. Only where the
                    # caller supplies nothing: a supplied field overwrites the whole slab, so
                    # zero-filling it first would write every record twice. The file is bitwise the
                    # same either way; the sentinel census below is what says so.
                    if name not in rec:
                        shape = tuple(len(src.dimensions[d]) for d in var.dimensions if d != "Time")
                        dst[name][t] = np.zeros(shape, dtype=var.dtype)
                        continue
                    value = rec[name]
                    if name == _XTIME:
                        # NUL-padded, which is what MALI writes: `netCDF4.stringtochar`
                        # refuses an "S" dtype and left-justifying with spaces would
                        # produce a file that reads back differently.
                        n_str = len(src.dimensions["StrLen"])
                        buf = np.zeros(n_str, dtype="S1")
                        raw = str(value).encode("utf-8")[:n_str]
                        buf[: len(raw)] = np.frombuffer(raw, dtype="S1")
                        dst[name][t] = buf
                    else:
                        dst[name][t] = np.asarray(value)
    return path


def write_output_state(
    path: str,
    records: list[dict],
    *,
    schema_from: str,
    global_attrs: dict | None = None,
) -> str:
    """Write a MALI-format ``output_state_YYYY.nc``, mirroring ``schema_from``.

    ``records`` is one dict per output time. Keys are MALI variable names (``thickness``,
    ``uReconstructX``, ``daysSinceStart``, ``xtime``, …); a time-varying variable the caller omits
    is written as zero, which is what MALI writes off the dynamic set, and which matters because
    NETCDF3 declares a variable without initialising it, so an unwritten field reads back as
    uninitialised disk content.

    Static variables (the mesh block, ``simulationStartTime``) are copied from ``schema_from``
    unchanged. Global attributes likewise, with ``global_attrs`` merged on top so a run can record
    which solver produced it.

    This is :func:`append_output_state` on a fresh file, so a whole-file write is the special case.
    Callers that append per record call the other one and pay O(new records) instead of O(file).

    Returns ``path``.

    Args:
        path: The file's path.
        records: One dict per output time, keyed by MALI's variable names.
        schema_from: The MALI file whose schema, statics and attributes the file mirrors.
        global_attrs: Global attributes merged over the schema's, or None.

    Returns:
        The path written.
    """
    if os.path.exists(path):
        os.remove(path)  # "write", not "append": the caller means a fresh file
    return append_output_state(path, records, schema_from=schema_from, global_attrs=global_attrs)


def read_xtime(ds: xr.Dataset) -> list[str]:
    """``xtime`` back as python strings: the inverse of the writer's encoding.

    MALI stores it as (Time, StrLen) single characters padded with NULs; a round-trip gate that
    compared the raw char arrays would pass on a padding difference that every downstream reader
    trips over, so the comparison belongs on the decoded value.

    The shape depends on the door, which is the reason for one decoder: xarray joins the StrLen axis
    itself and hands back one ``|S64`` scalar per Time, while netCDF4 hands back an ``S1`` array per
    Time; raw code points and object arrays are also reachable. A caller that wrote its own decoder
    would get the S1 case right and silently mis-read the others, and a decoder that reads the
    reference as blank is exactly the silent failure a shared one prevents.

    Args:
        ds: The dataset.

    Returns:
        Each record's ``xtime``.
    """
    out = []
    for row in np.asarray(ds[_XTIME].values):
        if isinstance(row, (bytes, np.bytes_)):
            blob = bytes(row)  # xarray joins StrLen itself -> one |S64 per Time
        elif isinstance(row, str):
            blob = row.encode("utf-8")
        else:
            arr = np.asarray(row)
            if arr.ndim == 0:
                item = arr.item()
                blob = bytes(item) if isinstance(item, bytes) else str(item).encode("utf-8")
            elif arr.dtype.kind == "S":  # netCDF4's own read: an array of b"c"
                blob = b"".join(arr.tolist())
            elif arr.dtype.kind in "iu":  # raw code points
                blob = bytes(int(c) & 0xFF for c in arr.tolist())
            else:
                blob = b"".join(
                    c if isinstance(c, bytes) else str(c).encode("utf-8") for c in arr.tolist()
                )
        out.append(blob.decode("utf-8", "replace").replace("\x00", "").strip())
    return out


# ---- the stream manager --------------------------------------------------
# A run's output is MALI's: every output stream the case's `streams.landice` declares is written as
# MPAS's stream manager writes it: its variables (`registry.resolve_members`), its interval, its
# file template and its split, all read from the case's files and none decided here or in the run
# script. The values come from `solver.mali.fields` (one provider per MALI variable) and the
# analysis members from `solver.mali.analysis`; the schema (dimensions, dtype, units, long_name)
# from the Registry bank.

#: MPAS's noleap calendar (`mpas_timekeeping.F`), the cases' (`config_calendar_type = 'noleap'`)
_DAYS_IN_MONTH = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def _parse_interval(text: str) -> tuple:
    """MPAS's interval ``[Y-]M-D_h:m:s`` or ``D_h:m:s`` as ``(years, months, seconds)``.

    Calendar parts kept apart, since a year or a month is not a fixed number of days.

    Args:
        text: The interval.

    Returns:
        ``(years, months, seconds)``.

    Raises:
        ValueError: If ``text`` is not an MPAS interval.
    """
    import re

    m = re.fullmatch(r"(?:(\d+)-)?(\d+)-(\d+)_(\d+):(\d+):(\d+)", text.strip())
    if m is None:
        m2 = re.fullmatch(r"(\d+)_(\d+):(\d+):(\d+)", text.strip())
        if m2 is None:
            raise ValueError(f"not an MPAS interval: {text!r}")
        d, h, mi, s = (int(x) for x in m2.groups())
        return 0, 0, ((d * 24 + h) * 60 + mi) * 60 + s
    y, mo, d, h, mi, s = (int(x or 0) for x in m.groups())
    return y, mo, ((d * 24 + h) * 60 + mi) * 60 + s


def xtime_to_seconds(xtime: str) -> int:
    """An MPAS ``xtime`` (``YYYY-MM-DD_hh:mm:ss``) as seconds since 0000-01-01, noleap.

    Args:
        xtime: The time.

    Returns:
        The seconds.
    """
    date, clock = xtime.strip().split("_")
    y, mo, d = (int(x) for x in date.split("-"))
    h, mi, s = (int(x) for x in clock.split(":"))
    days = 365 * y + sum(_DAYS_IN_MONTH[: mo - 1]) + d - 1
    return ((days * 24 + h) * 60 + mi) * 60 + s


def seconds_to_xtime(sec: int) -> str:
    """The inverse of :func:`xtime_to_seconds`.

    Args:
        sec: Seconds since 0000-01-01, noleap.

    Returns:
        The ``xtime``.
    """
    days, rem = divmod(int(sec), 86400)
    y, doy = divmod(days, 365)
    mo = 0
    while doy >= _DAYS_IN_MONTH[mo]:
        doy -= _DAYS_IN_MONTH[mo]
        mo += 1
    h, rem = divmod(rem, 3600)
    mi, s = divmod(rem, 60)
    return f"{y:04d}-{mo + 1:02d}-{doy + 1:02d}_{h:02d}:{mi:02d}:{s:02d}"


def _add_interval(sec: int, interval: tuple, k: int = 1) -> int:
    """``sec + k * interval`` on the calendar.

    Years and months moved on the date, the rest in seconds.

    Args:
        sec: Seconds since 0000-01-01, noleap.
        interval: ``(years, months, seconds)``.
        k: The multiple.

    Returns:
        The seconds.
    """
    y, mo, s = interval
    x = seconds_to_xtime(sec)
    months = int(x[5:7]) - 1 + k * (12 * y + mo)
    yy, mm = int(x[:4]) + months // 12, months % 12
    return xtime_to_seconds(f"{yy:04d}-{mm + 1:02d}{x[7:]}") + k * s


def _ring_index(ref: int, interval: tuple, t: int) -> int:
    """The largest ``k`` with ``ref + k * interval <= t``: the alarm's ring at or before ``t``.

    Args:
        ref: The alarm's reference time [s].
        interval: ``(years, months, seconds)``.
        t: The time [s].

    Returns:
        The ring's index.

    Raises:
        ValueError: If ``interval`` is zero.
    """
    y, mo, s = interval
    if (y, mo, s) == (0, 0, 0):
        raise ValueError("a zero interval rings nowhere")
    if y == 0 and mo == 0:
        return (t - ref) // s
    xr, xt = seconds_to_xtime(ref), seconds_to_xtime(t)
    k = ((int(xt[:4]) - int(xr[:4])) * 12 + int(xt[5:7]) - int(xr[5:7])) // (12 * y + mo)
    while _add_interval(ref, interval, k) > t:
        k -= 1
    while _add_interval(ref, interval, k + 1) <= t:
        k += 1
    return k


def file_name(template: str, sec: int) -> str:
    """MPAS's filename template at a time (``$Y $M $D $h $m $s``).

    Args:
        template: The filename template.
        sec: Seconds since 0000-01-01, noleap.

    Returns:
        The name.
    """
    x = seconds_to_xtime(sec)
    out = template
    for tok, val in (
        ("$Y", x[0:4]),
        ("$M", x[5:7]),
        ("$D", x[8:10]),
        ("$h", x[11:13]),
        ("$m", x[14:16]),
        ("$s", x[17:19]),
    ):
        out = out.replace(tok, val)
    return out


def _flag(options: dict, name: str, default: bool) -> bool:
    v = options.get(name, default)
    return v if isinstance(v, bool) else str(v).strip(".'\" ").lower() in ("true", "t", "yes")


#: MALI's ``timeAveraging`` accumulator (`mpas_li_time_average_coupled.F:106-182`): each member, the
#: step field it averages, and whether that field is a thickness booked per step [m] (the calving
#: and the face melt, averaged as ``thickness * deltat * (rhoi / deltat)``)
AVERAGED = (
    ("avgBareIceAblationApplied", "bareIceAblationApplied", False),
    ("avgCalvingFlux", "calvingThickness", True),
    ("avgFaceMeltFlux", "faceMeltingThickness", True),
    ("avgFloatingBMBFlux", "floatingBasalMassBalApplied", False),
)


class TimeAveraging:
    """MALI's time-averaging accumulator, as ``li_time_average_coupled_*`` keep it.

    * init (`:49-93`, ``reset``): every member and ``timeAccumulatedCoupled`` zero. MALI calls it in
      ``li_core_init`` (`mpas_li_core.F:391`), at a restart too, after the restart's read, so a
      restart's averages are never used, and when the ``timeAveragingInterval`` alarm rings, after
      the step's streams are written (`:660-669`);
    * accumulate (`:106-182`): at every step's end (`mpas_li_time_integration.F:185`, after the
      integrator formed ``dHdt``, `fe_rk.F:657`), each member's dt-weighted running mean
      ``(avg * T + x * deltat) / (T + deltat)``, then ``T += deltat``;
    * ``avgBareIceAblation`` is in the struct and neither routine sets it: MALI writes its
      allocation, 0 (0 on every cell of MALI's files).

    The alarm is set at the clock's start with ``config_timeaveraging_interval`` (`:1325-1340`; the
    Registry default, a zero interval, sets none: the accumulators are never reset).
    """

    def __init__(self, n_cells: int, rho_ice: float, interval: "tuple | None") -> None:
        """Open the accumulator at zero.

        Args:
            n_cells: The number of cells.
            rho_ice: The ice density [kg m^-3].
            interval: The averaging alarm's interval, or None for no alarm.
        """
        self.n_cells, self.rho_ice, self.every = int(n_cells), float(rho_ice), interval
        self.reset()

    def reset(self) -> None:
        """Set every member and the accumulated time to zero."""
        self.avg = {m: np.zeros(self.n_cells) for m, _, _ in AVERAGED}
        self.time = 0.0

    def accumulate(self, inputs: dict, deltat: float) -> None:
        """Fold a step's inputs into each member's dt-weighted running mean.

        Args:
            inputs: The step's source fields, by name.
            deltat: The step's length [s].
        """
        t, dt = self.time, float(deltat)
        for m, src, thick in AVERAGED:
            x = np.asarray(inputs[src], np.float64)
            add = x * dt * (self.rho_ice / dt) if thick else x * dt
            self.avg[m] = (self.avg[m] * t + add) / (t + dt)
        self.time = t + dt

    def value(self, name: str) -> np.ndarray:
        """A member's value.

        Args:
            name: The member's MALI name.

        Returns:
            The value.
        """
        if name == "timeAccumulatedCoupled":
            return np.asarray(self.time, np.float64)
        if name == "avgBareIceAblation":
            return np.zeros(self.n_cells)
        return self.avg[name].copy()


def _averaging_interval(options: dict) -> "tuple | None":
    """The time-averaging alarm's interval, or None.

    ``config_timeaveraging_interval`` (Registry default ``'0000-00-00_00:00:00'``): the alarm's
    interval, or None for a zero interval (MALI sets no alarm, `mpas_li_core.F:1334`).

    Args:
        options: The case's namelist options.

    Returns:
        The interval, or None for a zero interval.
    """
    text = str(options.get("config_timeaveraging_interval", "0000-00-00_00:00:00")).strip("'\" ")
    iv = _parse_interval(text)
    return None if not any(iv) else iv


class StreamManager:
    """The case's output streams written as MPAS writes them.

    A stream's alarm rings at ``reference_time + k · output_interval``; after a step whose end is at
    or past the next ring the stream writes a record, and the next ring is the first after that end
    (an interval shorter than the step rings every step). At startup only the writes MALI makes are
    made: ``output`` under ``config_write_output_on_startup`` and an analysis member's stream under
    its ``config_AM_<member>_write_on_startup``; MALI's files hold no other startup record. A
    record's file is ``filename_template`` at the start of the ``filename_interval`` period holding
    it (``none``: at the stream's reference time, ``mpas_stream_manager.F:3173``;
    ``output_interval``: the record's own).

    The clock's start is the run's, and a restart is MALI's. ``start_xtime`` is the case's
    ``config_start_time``, the origin of a record's ``t_s``; ``t0_s`` is where the run's clock
    starts on it (a restart from a saved state at that instant, the driver's ``--state0``);
    ``restart`` is the case's ``config_do_restart``. MPAS creates an output alarm at the clock's
    start (``mpas_stream_manager.F:6223``, the restart's time on a restart) calibrated to the
    stream's ``reference_time`` (``:6237-6243``), whose default is that start (``:382``), and
    ``li_core_init`` resets every output alarm there (``mpas_li_core.F:160-161``): the first ring is
    the first after the clock's start. On a restart MALI writes no startup record in any stream:
    ``output``'s is skipped under ``config_do_restart`` (``mpas_li_core.F:872-878``) and the
    analysis members' startup computation with it (``:861``); a MALI restart writes its
    ``globalStats`` from its first step's end where the cold start writes a startup record, both
    under ``write_on_startup = .true.``.
    """

    def __init__(
        self,
        streams: tuple,
        active: frozenset,
        options: dict,
        statics: "Statics",
        out_dir: str,
        start_xtime: str,
        *,
        t0_s: int = 0,
        restart: bool = False,
        background: bool = False,
    ) -> None:
        """Open the case's streams.

        Args:
            streams: The case's output streams.
            active: The active packages.
            options: The case's namelist options.
            statics: The run's static fields.
            out_dir: The run's output directory.
            start_xtime: The case's ``config_start_time``, the origin of a record's ``t_s``.
            t0_s: Where the run's clock starts on it [s].
            restart: The case's ``config_do_restart``.
            background: Whether file builds and record writes run on a worker thread.
        """
        from jaxmali.solver.mali import fields, registry

        self.statics, self.out_dir, self.options = statics, out_dir, options
        self.start_s = xtime_to_seconds(start_xtime)
        self._do_restart = bool(restart)
        # the mesh block is the input grid's own (MALI's `basicmesh`, written as read)
        fields.mesh_providers(registry.stream_members("basicmesh", active))
        am = {
            str(options.get(f"config_AM_{m}_stream_name", "")).strip("'\" "): m
            for m in ("globalStats", "regionalStats")
            if _flag(options, f"config_AM_{m}_enable", False)
        }
        self.streams: list = []
        self._averaged_names: set = set()
        for s in streams:
            if "output" not in s.type or s.output_interval in ("", "none"):
                continue
            names = registry.resolve_members(
                s,
                active,
                streams,
                closure=fields.closure_budget(statics),
            )
            if not names:
                continue
            members = tuple(
                n
                for n in names
                if registry.variable(n)["struct"] in ("globalStatsAM", "regionalStatsAM")
            )
            # the timeAveraging struct's members are the accumulator's, not providers'
            averaged = tuple(n for n in names if registry.variable(n)["struct"] == "timeAveraging")
            fields.check_providers(
                [n for n in names if n not in members and n not in averaged], analysis=members
            )
            self._averaged_names |= set(averaged)
            if s.name == "output":
                on_startup = _flag(options, "config_write_output_on_startup", True)
            else:
                on_startup = s.name in am and _flag(
                    options, f"config_AM_{am[s.name]}_write_on_startup", False
                )
            self.streams.append(
                dict(
                    s=s,
                    names=names,
                    analysis=members,
                    on_startup=on_startup,
                    every=_parse_interval(s.output_interval),
                    files={},
                )
            )
        self.averaging = None
        if self._averaged_names:
            fields.check_providers([src for _, src, _ in AVERAGED])
            self.averaging = TimeAveraging(
                np.size(statics.area_cell), statics.config.rho_ice, _averaging_interval(options)
            )
        self.set_clock(t0_s)
        self.records_written: dict = {}
        #: new files built off the run's path when ``background`` (RunWriter's)
        self.background = bool(background)
        self.worker: concurrent.futures.ThreadPoolExecutor | None = None
        self.jobs: list = []
        #: per stream, the records written and the host seconds forming them (``provide_s`` the
        #: providers, ``analysis_s`` the globalStats/regionalStats books) and writing them
        #: (``append_s``, netCDF)
        self.timing: dict = {}

    def set_clock(self, t0_s: int) -> None:
        """The run's clock starts ``t0_s`` after the case's start.

        Every stream's alarm, its reference time's default and its startup write as MALI sets them
        there (the class's clause). Called before the first record is written.

        Args:
            t0_s: Where the run's clock starts on it [s].
        """
        #: MALI's clock start (``MPAS_START_TIME``): the restart's instant on a restart
        self.clock_s = self.start_s + int(t0_s)
        self.restart = self._do_restart or int(t0_s) != 0
        for st in self.streams:
            s = st["s"]
            st["startup"] = st["on_startup"] and not self.restart
            st["ref"] = xtime_to_seconds(s.reference_time) if s.reference_time else self.clock_s
            st["next_k"] = _ring_index(st["ref"], st["every"], self.clock_s) + 1
        if self.averaging is not None:
            # `li_core_init` zeroes the accumulators at the clock's start (a restart's too) and the
            # alarm rings from there (`mpas_li_core.F:391`, `:1331-1340`)
            self.averaging.reset()
            self._avg_next_k = 1

    def needs(self) -> set:
        """The books and the velocity the declared streams read (`fields.needs`).

        Returns:
            The books and the velocity.
        """
        from jaxmali.solver.mali import fields

        out: set = set()
        for st in self.streams:
            out |= fields.needs(list(st["names"]))
            if st["analysis"]:
                out |= set(fields.AM_NEEDS)
        if self.averaging is not None:
            out |= fields.needs([src for _, src, _ in AVERAGED])
        return out

    def _due(self, st: dict, rec: "Record") -> bool:
        if rec.startup:
            return st["startup"]
        t = self.start_s + int(round(rec.t_s))
        if t >= _add_interval(st["ref"], st["every"], st["next_k"]):
            st["next_k"] = _ring_index(st["ref"], st["every"], t) + 1
            return True
        return False

    def _path(self, st: dict, t: int) -> str:
        s = st["s"]
        fi = s.filename_interval or "none"
        if fi == "none":
            when = st["ref"]
        elif fi == "output_interval":
            when = t
        else:
            iv = _parse_interval(fi)
            when = _add_interval(st["ref"], iv, _ring_index(st["ref"], iv, t))
        return os.path.join(self.out_dir, file_name(s.filename_template, when))

    def write(self, rec: "Record") -> None:
        """Write one record of every stream whose alarm rings.

        One record: every stream whose alarm rings writes it (at startup, the writes MALI
        makes).

        Args:
            rec: The record.
        """
        from jaxmali.solver.mali import fields

        t = self.start_s + int(round(rec.t_s))
        av = self.averaging
        if av is not None and not rec.startup:
            # the step's end: MALI accumulates before its streams write
            # (`mpas_li_time_integration.F:185`)
            av.accumulate(
                {src: fields.provide(src, self.statics, rec) for _, src, _ in AVERAGED},
                rec.deltat_s,
            )
        am_values = None
        for st in self.streams:
            if not self._due(st, rec):
                continue
            tm = self.timing.setdefault(
                st["s"].name, dict(records=0, provide_s=0.0, analysis_s=0.0, append_s=0.0)
            )
            values = {}
            for n in st["names"]:
                t0 = time.perf_counter()
                if n in st["analysis"]:
                    if am_values is None:
                        am_values = self.analysis(rec)
                    values[n] = am_values[n]
                    tm["analysis_s"] += time.perf_counter() - t0
                elif n in self._averaged_names:
                    values[n] = cast("TimeAveraging", av).value(n)
                    tm["provide_s"] += time.perf_counter() - t0
                else:
                    values[n] = fields.provide(n, self.statics, rec)
                    tm["provide_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            self.append(st, self._path(st, t), values)
            tm["append_s"] += time.perf_counter() - t0
            tm["records"] += 1
        if av is not None and av.every is not None and not rec.startup:
            # after the streams: the alarm, set at the clock's start, resets the accumulators
            # (`mpas_li_core.F:660-669`), rung as a stream's alarm is (the first step at or past it)
            if t >= _add_interval(self.clock_s, av.every, self._avg_next_k):
                av.reset()
                self._avg_next_k = _ring_index(self.clock_s, av.every, t) + 1

    def analysis(self, rec: "Record") -> dict:
        """The analysis members' values at a record.

        Args:
            rec: The record.

        Returns:
            The globalStatsAM members, and the regionalStatsAM members with regions.
        """
        from jaxmali.solver.mali import analysis, fields

        c = self.statics.config
        f = fields.analysis_fields(self.statics, rec)
        kw = dict(
            deltat=rec.deltat_s,
            config_ice_density=c.rho_ice,
            config_ocean_density=c.rho_ocean,
            config_sea_level=c.sea_level,
            config_SGH=False,
        )
        out: dict[str, Any] = dict(analysis.global_stats(f, **kw))
        if self.statics.region_cell_masks is not None:
            f["regionCellMasks"] = self.statics.region_cell_masks
            out.update(analysis.regional_stats(f, **kw))
        return out

    def append(self, st: dict, path: str, values: dict) -> None:
        """Append one record of a stream to its file.

        Args:
            st: The stream's state.
            path: The file's path.
            values: The record's values, by MALI name.

        Raises:
            RuntimeError: If the file is appended to before its first record is written.
        """
        import netCDF4

        from jaxmali.solver.mali import registry

        s = st["s"]
        new = path not in st["files"]
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

        def file_value(n: str, v: dict) -> np.ndarray:
            arr = values[n]
            if v["type"] == "text":
                raw = np.zeros(64, "S1")
                b = str(arr).encode()[:64]
                raw[: len(b)] = np.frombuffer(b, "S1")
                return raw
            return np.asarray(arr, dtype=registry.file_dtype(n, s.precision))

        # the record's variables in the stream's order: a file's fixed ones on its first record only
        rows = []
        for n in st["names"]:
            v = registry.variable(n)
            timed = "Time" in v["dimensions"]
            if new or timed:
                rows.append((n, v, timed))
        self.records_written[s.name] = self.records_written.get(s.name, 0) + 1
        if new:
            # A new file is built in memory and written in one piece: netCDF-3's own buffered writes
            # reach the file system in small pieces, so a large file written in place costs many
            # times its build in memory (netCDF4's ``memory=``, the same library calls in the same
            # order); the bytes are the in-place file's byte for byte
            # (tests/unit/test_mali_output.py). The values are copied at the call, so nothing the
            # caller changes after it reaches the file.
            st["files"][path] = 1
            fv = {n: np.array(file_value(n, v), copy=True) for n, v, _t in rows}
            job = functools.partial(self.create, st["s"].name, path, s, rows, fv)
            if self.background and not self._on_worker():
                # off the run's path: the host step drains before it next takes the lock
                self.submit(job, path)
            else:
                job()
            return
        if path in self._pending_paths():
            raise RuntimeError(f"{path}: appended to before its first record was written (drain)")
        fv = {n: file_value(n, v) for n, v, _t in rows}
        with netCDF4.Dataset(path, "a", format="NETCDF3_64BIT_OFFSET") as ds:
            k = st["files"][path]
            self._fill(ds, path, s, rows, fv, k)
            st["files"][path] = k + 1

    def create(self, name: str, path: str, s: "OutputStream", rows: list, fv: dict) -> None:
        """Create a stream's new file.

        A stream's new file, built in memory under the process's netCDF lock and its bytes
        written in one piece, through a temporary name so a reader never sees part of it.

        Args:
            name: The stream's name.
            path: The file's path.
            s: The stream.
            rows: The records the file starts with.
            fv: The fill values, by name.
        """
        import netCDF4

        t0 = time.perf_counter()
        with NETCDF_LOCK:
            ds = netCDF4.Dataset(path, "w", format="NETCDF3_64BIT_OFFSET", memory=1)
            try:
                ds.setncatts(self.global_attrs())
                ds.setncattr("file_id", file_id(self.statics.mesh_attributes, path))
                ds.createDimension("Time", None)
                self._fill(ds, path, s, rows, fv, 0)
            finally:
                buf = ds.close()
        part = path + ".part"
        with open(part, "wb") as f:
            f.write(buf)
        os.replace(part, path)
        tm = self.timing.setdefault(name, {})
        tm["create_s"] = tm.get("create_s", 0.0) + time.perf_counter() - t0
        tm["created"] = tm.get("created", 0) + 1

    @staticmethod
    def _fill(
        ds: "netCDF4.Dataset", path: str, s: "OutputStream", rows: list, fv: dict, k: int
    ) -> None:
        from jaxmali.solver.mali import registry

        # Every dimension and variable is defined before the first value is written. netCDF-3 lays
        # its header and fixed-size variables before the records, so a variable defined after data
        # exists re-enters define mode and moves every byte already written (netCDF4-python's
        # implicit redef/enddef). The order of definition is the stream's, so the header, the layout
        # and the bytes are those of definition beside each write (tests/unit/test_mali_output.py).
        for n, v, _timed in rows:
            if v["type"] == "text":
                shape, dtype = (64,), np.dtype("S1")
            else:
                shape = np.shape(fv[n])
                dtype = np.dtype(registry.file_dtype(n, s.precision))
            dims = v["dimensions"]
            for d, size in zip([d for d in dims if d != "Time"], shape):
                if d not in ds.dimensions:
                    ds.createDimension(d, size)
                elif len(ds.dimensions[d]) != size:
                    raise ValueError(
                        f"{path}: {n}'s {d} is {size}, the file's {len(ds.dimensions[d])}"
                    )
            if n not in ds.variables:
                out = ds.createVariable(n, dtype, dims)
                out.setncatts({a: v[a] for a in ("units", "long_name") if v.get(a) is not None})
        for n, _v, timed in rows:
            if timed:
                ds[n][k] = fv[n]
            else:
                ds[n][:] = fv[n]

    def _pending_paths(self) -> set:
        return {p for p, j in self.jobs if not j.done()}

    def submit(self, job: Callable[[], None], path: "str | None" = None) -> None:
        """Run ``job`` on the manager's one worker thread, in submission order.

        A new file's build, or a whole record's write (``RunWriter``). A job already on the worker
        runs inline, so a record's new file is built in its record's turn. Without ``background``
        (the stager's check) every job runs at the call.

        Args:
            job: The job.
            path: The file it writes.
        """
        if not self.background or self._on_worker():
            job()
            return
        if self.worker is None:
            self.worker = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"jaxmali-writer-{id(self)}"
            )
        self.jobs.append(
            (path, cast("concurrent.futures.ThreadPoolExecutor", self.worker).submit(job))
        )

    def _on_worker(self) -> bool:
        return threading.current_thread().name.startswith(f"jaxmali-writer-{id(self)}_")

    def drain(self) -> None:
        """Wait for every job the worker holds, and raise the first failure.

        Called with the netCDF lock not held (the worker takes it).
        """
        jobs, self.jobs = self.jobs, []
        for _p, j in jobs:
            j.result()

    def global_attrs(self) -> dict:
        """The output files' global attributes.

        Returns:
            The attributes.
        """
        return global_attrs(self.options, getattr(self.statics, "mesh_attributes", {}))


def file_id(mesh: dict, path: str) -> str:
    """A new file's ``file_id``: ten characters of ``[a-z0-9]``.

    MPAS draws them at random (``mpas_stream_manager.F:4358-4362``, ``gen_random``); here they are a
    digest of the file's ``parent_id`` and name, so a run repeated writes the same bytes. Nothing
    reads it but the next run's ``parent_id`` (``mpas_bootstrapping.F:317-320``).

    Args:
        mesh: The mesh's MPAS domain attributes.
        path: The file's path.

    Returns:
        The id.
    """
    import hashlib

    h = int(
        hashlib.sha256(
            f"{mesh.get('parent_id', '')}|{os.path.basename(path)}".encode()
        ).hexdigest(),
        16,
    )
    abc = "abcdefghijklmnopqrstuvwxyz0123456789"
    return "".join(abc[(h >> (6 * i)) % 36] for i in range(10))


def global_attrs(options: dict, mesh: "dict | None" = None) -> dict:
    """The output file's global attributes.

    MALI's model identity, the case's namelist options as the file's config dump, and the mesh's
    MPAS domain attributes (``fields.mesh_attributes_from_grid``; MALI reads them from a restart,
    `mpas_bootstrapping.F:270-370`, and a restart without them sets ``on_a_sphere`` to 'YES').

    Args:
        options: The case's namelist options.
        mesh: The mesh's MPAS domain attributes, or None.

    Returns:
        The attributes.
    """
    out: dict = {"model_name": "mpas", "core_name": "landice", "source": "jax-mali"}
    for k, v in options.items():
        if isinstance(v, bool):
            out[k] = "YES" if v else "NO"
        elif isinstance(v, (int, float, str)):
            out[k] = v
        elif v is not None:
            out[k] = str(v)
    out.update(mesh or {})
    return out


#: set (not ``0``) to book rank 0's memory each model year (:meth:`RunWriter.census`)
MEM_CENSUS_ENV = "JAXMALI_MEM_CENSUS"


class RunWriter:
    """A run's MALI output, fed from its scan.

    The case's streams (:class:`StreamManager`), the step books they read opened on the start state,
    and each live step's final state handed to the host as it completes
    (``Model.run(observe_step=)``, an ordered callback that holds nothing in the trajectory). MALI
    writes a step's record with the velocity it solves on the step's final state
    (``fe_rk.F:636-640``), which inside the run is the next step's head: each record waits for the
    next step's solve, the last for :meth:`close`'s closing solve. The startup record is MALI's
    post-``li_calve_ice`` state (``Model.startup_state``) with the first step's head solve. Only the
    writing rank writes; on a replicated world every rank calls :meth:`close`, whose solve is
    collective. Nothing it does steps or changes the run. The run's clock starts where its first
    step does (its end less its length: ``Model.run``'s ``t0``), so a run started from a saved state
    at ``t0`` is MALI's restart at that instant (:meth:`StreamManager.set_clock`).
    """

    #: what a step hands the records (the velocity side is the solve's, at the next step's head)
    _STATE = ("H", "T", "basal_T", "basal_water", "damage", "damage_max")
    _SOLVE = ("heat_dissipation", "basal_friction_flux")

    def __init__(
        self,
        case_dir: str,
        model: "Model",
        out_dir: str,
        *,
        backend: "FOBackend | None" = None,
        n_ranks: int = 1,
        writes: bool = True,
    ) -> None:
        """Open the case's streams for a run.

        Args:
            case_dir: The case directory.
            model: The composed model.
            out_dir: The run's output directory.
            backend: The FO backend, or None.
            n_ranks: The MPI rank count.
            writes: Whether this rank writes.

        Raises:
            NotImplementedError: If a stream reads ``betaSolve`` and the solver exports none.
        """
        from jaxmali.core.config import namelist_options, namelist_text
        from jaxmali.core.state import DIAGNOSTIC_FIELDS
        from jaxmali.core.streams import output_streams_from_template
        from jaxmali.solver.mali import fields, registry

        self.model, self.writes = model, writes
        opts_raw = namelist_options(namelist_text(case_dir))
        self.statics = fields.statics_from_case(
            case_dir, model.config, initial_thickness=np.asarray(model.state0.H), n_ranks=n_ranks
        )
        self.manager = StreamManager(
            output_streams_from_template(case_dir),
            registry.active_packages(opts_raw),
            self.statics.options,
            self.statics,
            out_dir,
            self.statics.start_time or "0000-01-01_00:00:00",
            restart=bool(getattr(model.config, "do_restart", False)),
            background=writes,
        )
        need = self.manager.needs()
        self.books = sorted(n for n in need if n in DIAGNOSTIC_FIELDS)
        self.beta = writes and any("betaSolve" in s["names"] for s in self.manager.streams)
        if self.beta:
            if backend is None:
                raise NotImplementedError("betaSolve: the run's solver exports no nodal traction")
            cast("Any", backend).beta_exports = {}
        self._backend = backend
        self._pending: Record | None = None
        self._prev_H: np.ndarray | None = None
        self.started = False
        #: the host step's seconds: ``to_host_s`` the step's arrays copied off the device,
        #: ``write_s`` the records it completes (the streams' split is the manager's), ``startup_s``
        #: the startup record's program, written beside the streams at close
        #: (``writer_timing.json``); under :data:`MEM_CENSUS_ENV`, each model year's first step
        #: books rank 0's memory (``mem_census.jsonl``, :meth:`census`)
        self.timing = dict(steps=0, host_step_s=0.0, to_host_s=0.0, write_s=0.0, startup_s=0.0)
        self._census_year = None
        self.census_prev: Snapshot | None = None
        if writes and os.environ.get(MEM_CENSUS_ENV, "") not in ("", "0"):
            import tracemalloc

            if not tracemalloc.is_tracing():
                tracemalloc.start(1)
            self._census_year = ""

    def open(self, state: "ModelState") -> "ModelState":
        """Open the run's output at its start state.

        The start state with the step books the declared streams read opened at zero, and under
        ``config_calculate_damage`` the damage the streams read opened at the case's input
        (``ModelState.damage``).

        Args:
            state: The start state.

        Returns:
            The opened state.
        """
        import jax.numpy as jnp

        from jaxmali.core.state import open_diagnostics

        reads = {n for s in self.manager.streams for n in s["names"]}
        if (
            self.statics.options.get("config_calculate_damage", False)
            and reads & {"damage", "damageMax"}
            and state.damage is None
        ):
            d0 = np.asarray(self.statics.input_field("damage"), np.float64)
            m0 = np.asarray(self.statics.input_field("damageMax"), np.float64)
            state = state.with_(
                damage=jnp.asarray(d0), damage_max=jnp.asarray(m0), damage_nye=jnp.zeros_like(d0)
            )

        if self.books:
            n_c, n_e = int(np.asarray(state.H).size), int(np.asarray(state.u_edge).size)
            state = state.with_(diagnostics=open_diagnostics(self.books, n_c, n_e))
        self._state0 = state
        return state

    @property
    def observe_step(self) -> "Callable[..., None] | None":
        """The per-step hook of a run's output.

        ``Model.run``'s per-step hook (traced, the live branch only), or None off the writing
        rank: one ordered callback per step carrying the step's state, its head solve and books.
        """
        if not self.writes:
            return None
        import jax

        def hook(
            mesh: "Mesh",
            s: "ModelState",
            t_end_s: "jax.Array",
            dt_s: "jax.Array",
            cfl_s: "jax.Array",
        ) -> None:
            at = {k: getattr(s, k) for k in self._STATE + self._SOLVE if getattr(s, k) is not None}
            if s.solver_seed is not None:
                at["seed"] = s.solver_seed[0]
            at["u_edge"] = s.u_edge
            if s.diagnostics is not None:
                at["books"] = s.diagnostics
            jax.debug.callback(self.host_step, t_end_s, dt_s, cfl_s, at, ordered=True)

        return hook

    def host_step(
        self, t_end_s: "np.ndarray", dt_s: "np.ndarray", cfl_s: "np.ndarray", at: dict
    ) -> None:
        """Take a completed step's state on the host and write what it completes.

        Args:
            t_end_s: The step's end [s].
            dt_s: The step's length [s].
            cfl_s: The step's CFL bound [s].
            at: The step's state, head solve and books.
        """
        from jaxmali.solver.mali import fields

        t_in = time.perf_counter()
        # the new files the last step queued: written by now, or waited for here (its seconds the
        # host step's), before the lock the worker builds them under is taken
        self.manager.drain()
        at = {k: (dict(v) if k == "books" else np.asarray(v)) for k, v in at.items()}
        t_host = time.perf_counter()
        self.timing["to_host_s"] += t_host - t_in
        # this step's head solved on the previous record's state: that record is now complete. The
        # files are written under the process's netCDF lock: this runs on XLA's callback threads,
        # beside the forcing reads (`runtime.NETCDF_LOCK`)
        with NETCDF_LOCK:
            if not self.started:
                # the run's clock starts at its first step's head
                self.manager.set_clock(int(round(float(t_end_s) - float(dt_s))))
                self._write_startup(at)
                self.started = True
                self.timing["startup_s"] += time.perf_counter() - t_host
            elif self._pending is not None:
                self.complete(
                    self._pending,
                    at.get("seed"),
                    self._solve_side(at),
                    cast("np.ndarray", self._prev_H),
                )
                self.timing["write_s"] += time.perf_counter() - t_host
        books = at.get("books")
        self._pending = fields.Record(
            t_s=float(t_end_s),
            xtime=seconds_to_xtime(self.manager.start_s + int(round(float(t_end_s)))),
            deltat_s=float(dt_s),
            state={k: at[k] for k in self._STATE if k in at},
            u_cells=None,
            books=None if books is None else {k: np.asarray(v) for k, v in books.items()},
            prev_H=self._prev_H,
            cfl_s=float(cfl_s),
        )
        self._prev_H = at["H"]
        if self._census_year is not None and self._pending.xtime[:4] != self._census_year:
            self._census_year = self._pending.xtime[:4]
            self.census(self._pending.t_s, self._pending.xtime)
        self.timing["steps"] += 1
        self.timing["host_step_s"] += time.perf_counter() - t_in

    def census(self, t_s: float, xtime: str) -> None:
        """Rank 0's memory at a model year's first step.

        Rank 0's memory at a model year's first step, one JSON line in ``mem_census.jsonl``
        beside the streams: VmRSS / VmHWM, JAX's live arrays (count, bytes, the largest ten by
        shape), and the Python heap tracemalloc traces (numpy's data included) with the twenty lines
        that grew most since the last census. Nothing it reads steps the run.

        Args:
            t_s: The run's time [s].
            xtime: The record's ``xtime``.
        """
        import tracemalloc

        import jax

        status = dict(
            ln.split(":", 1)
            for ln in open("/proc/self/status").read().splitlines()
            if ln.startswith(("VmRSS", "VmHWM"))
        )
        live = [(tuple(a.shape), str(a.dtype), int(a.nbytes)) for a in jax.live_arrays()]
        snap = tracemalloc.take_snapshot()
        grew: list[Any] = (
            []
            if self.census_prev is None
            else [
                [str(d.traceback[0]), round(d.size_diff / 1024.0, 1), d.count_diff]
                for d in snap.compare_to(self.census_prev, "lineno")[:20]
            ]
        )
        self.census_prev = snap
        row = dict(
            t_s=t_s,
            xtime=xtime,
            vmrss_kb=int(status["VmRSS"].split()[0]),
            vmhwm_kb=int(status["VmHWM"].split()[0]),
            jax_live=dict(
                count=len(live),
                bytes=sum(b for _, _, b in live),
                largest=sorted(live, key=lambda x: -x[2])[:10],
            ),
            traced_kb=round(tracemalloc.get_traced_memory()[0] / 1024.0, 1),
            grew_since_last_kb=grew,
        )
        os.makedirs(self.manager.out_dir, exist_ok=True)
        with open(os.path.join(self.manager.out_dir, "mem_census.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    def write_timing(self) -> None:
        """``writer_timing.json`` beside the streams: the host step's seconds and each stream's."""
        os.makedirs(self.manager.out_dir, exist_ok=True)
        with open(os.path.join(self.manager.out_dir, "writer_timing.json"), "w") as f:
            json.dump(dict(host=self.timing, streams=self.manager.timing), f, indent=1)

    def _solve_side(self, at: dict) -> dict:
        return {k: at[k] for k in self._SOLVE if k in at}

    def complete(
        self, rec: "Record", seed: "np.ndarray | None", solve_side: dict, solved_at: "np.ndarray"
    ) -> None:
        """Complete a waiting record with its step's head solve and write it.

        Args:
            rec: The record.
            seed: The solve's velocity per cell and interface, or None.
            solve_side: The solve's outputs the record reads.
            solved_at: The thickness the solve ran at.
        """
        rec.u_cells = None if seed is None else np.asarray(seed)
        rec.state = {**rec.state, **solve_side}
        if self.beta:
            from jaxmali.solver.fo.head import thickness_key

            exports = cast("Any", self._backend).beta_exports
            beta = exports.pop(thickness_key(solved_at), None)
            exports.clear()  # one solve per head: nothing older is any record's
            if beta is not None:
                rec.state["betaSolve"] = beta
        # The record's write is off the run's path: its providers, the globalStats analysis and
        # every append run on the manager's one worker, in record order, while the model steps; the
        # next host step drains it before it takes the lock (the backend's beta export above is the
        # host's, read before the next solve)
        self.manager.submit(functools.partial(self._write_record, rec))

    def _write_record(self, rec: "Record") -> None:
        t0 = time.perf_counter()
        with NETCDF_LOCK:
            self.manager.write(rec)
        self.timing["record_write_s"] = self.timing.get("record_write_s", 0.0) + (
            time.perf_counter() - t0
        )

    def _write_startup(self, first: dict) -> None:
        import jax
        import jax.numpy as jnp

        from jaxmali.solver.mali import fields

        s0 = self._state0
        head = s0.with_(
            u_edge=jnp.asarray(first["u_edge"]),
            solver_seed=None
            if s0.solver_seed is None
            else (jnp.asarray(first["seed"]),) + tuple(s0.solver_seed[1:]),
            **{k: jnp.asarray(first[k]) for k in self._SOLVE if k in first},
        )
        # One program on ready inputs: this runs inside the scan's ordered callback, where a chain
        # of dependent eager ops could fill XLA:CPU's in-flight bound
        st = jax.jit(self.model.startup_state)(s0, head)
        st = jax.block_until_ready(st)
        books = st.diagnostics
        rec = fields.Record(
            t_s=float(self.manager.clock_s - self.manager.start_s),
            xtime=seconds_to_xtime(self.manager.clock_s),
            deltat_s=_config_dt_s(self.statics.options),
            state={
                k: np.asarray(getattr(st, k)) for k in self._STATE if getattr(st, k) is not None
            },
            u_cells=None,
            books=None if books is None else {k: np.asarray(v) for k, v in books.items()},
            startup=True,
            solved_H=np.asarray(s0.H),
        )
        # the startup solve is on the state as read
        self.complete(rec, first.get("seed"), self._solve_side(first), np.asarray(s0.H))
        self._prev_H = rec.state["H"]

    def close(
        self, final_state: "ModelState", controls: "Controls | None" = None, t: float = 0.0
    ) -> dict:
        """The run's last record, with MALI's solve on its final state.

        The run's last record, with MALI's solve on its final state (collective: every rank of a
        replicated world calls it); the records written per stream.

        Args:
            final_state: The run's final state.
            controls: The run's controls, or None.
            t: The run's end [s].

        Returns:
            The records written per stream.
        """
        if self._pending is None and self.writes:
            self.manager.drain()
            self.write_timing()
            return dict(self.manager.records_written)
        import jax

        # an eager node call readies its inputs first
        final_state, controls = jax.block_until_ready((final_state, controls))
        s = self.model.closing_solve(final_state, controls, t)
        if not self.writes:
            return {}
        side = {k: np.asarray(getattr(s, k)) for k in self._SOLVE if getattr(s, k) is not None}
        seed = None if s.solver_seed is None else np.asarray(s.solver_seed[0])
        self.manager.drain()
        with NETCDF_LOCK:
            self.complete(cast("Record", self._pending), seed, side, np.asarray(final_state.H))
        self._pending = None
        t_d = time.perf_counter()
        self.manager.drain()  # every file whole on disk before close returns
        self.timing["close_drain_s"] = time.perf_counter() - t_d
        self.write_timing()
        return dict(self.manager.records_written)


def _config_dt_s(options: dict) -> float:
    """``config_dt`` in seconds (MALI's startup record's ``deltat``).

    Args:
        options: The case's namelist options.

    Returns:
        The step [s].
    """
    y, mo, s = _parse_interval(str(options.get("config_dt", "0000-00-01_00:00:00")))
    # MPAS's month interval from the start is the calendar's (31 d from 1 January)
    return float(y * 365 * 86400 + mo * 31 * 86400 + s)
