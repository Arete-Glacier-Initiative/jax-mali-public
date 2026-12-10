"""Surface and basal mass-balance providers: ``smb(t)`` functions of space and time.

The surface and basal terms are separate: ``conservation/mass`` resolves the basal term from its own
provider or ``Controls.bmb`` (never a fused net source), so they can be driven by different physics
and either can be inverted for independently.

The net source is traced: ``jax.grad`` through the scan with respect to ``smb`` is reverse mode over
the continuity step. Forcing never crosses the velocity seam, so it needs none of the node's
machinery.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.mesh.mesh import Mesh


def constant_smb(mesh: Mesh, value: float) -> jax.Array:
    """Spatially uniform net mass balance [m/yr ice equivalent].

    Args:
        mesh: The mesh whose cells it covers.
        value: The balance [m/yr ice equivalent].

    Returns:
        The field, one value per cell.
    """
    return jnp.full((mesh.n_cells,), value)


def piecewise_constant_smb(
    times: ArrayLike, values: ArrayLike, *, t0: float | None = None
) -> Callable[[ArrayLike], jax.Array]:
    """An ``smb(t)`` provider: the field of the last epoch at or before ``t``.

    That is MALI's own between-record rule for forcing streams
    (``whence=MPAS_STREAM_LATEST_BEFORE``, mpas_li_core.F:492-500). Traceable in ``t``, so it runs
    inside the scan.

    Before the first epoch this provider holds the first field (ISMIP6's spin-up convention), while
    MALI holds whatever its init read loaded. They agree if and only if the run starts at or after
    the first record, so that premise is asserted: pass the run's ``t0`` and a start before
    ``times[0]`` refuses (a projection run starting inside a spin-up period would otherwise diverge
    silently).

    Args:
        times: Ascending epochs [yr].
        values: ``(n_times, n_cells)``, or ``(n_times,)`` for uniform fields.
        t0: The run's start [yr]; None skips the guard, for epoch-relative callers whose axis starts
            at 0.

    Returns:
        The provider, ``t`` [yr] to the field in force.

    Raises:
        ValueError: ``t0`` precedes the first epoch.
    """
    if t0 is not None and float(t0) < float(jnp.asarray(times)[0]):
        raise ValueError(
            f"run start t0={t0} precedes the first forcing epoch "
            f"{float(jnp.asarray(times)[0])} — before the first record our "
            "hold-first (ISMIP6 spin-up convention) and MALI's init-read "
            "hold DIVERGE; refuse rather than silently differ"
        )
    times = jnp.asarray(times)
    values = jnp.asarray(values)

    def smb(t: ArrayLike) -> jax.Array:
        idx = jnp.clip(jnp.searchsorted(times, t, side="right") - 1, 0, times.shape[0] - 1)
        return values[idx]

    return smb


def smb_from_file(path: str, *, record: "int | None" = None) -> "np.ndarray":
    """SMB ingestion for ``config_smb_source = 'file'``, a passthrough by MALI's own definition.

    Registry.xml:134: 'file' uses whatever value has been read into the sfcMassBal field from an
    input or forcing file; 'coupler' behaves the same standalone. An
    ``input_interval='initial_only'`` stream over a single-record climatology maps to record 0,
    verbatim, in MALI's units (kg m-2 s-1, negative = ablation). A multi-record file is time-varying
    forcing, read through `forcing.streams`; without ``record`` it refuses here rather than
    truncating silently to record 0.

    The gate (tests/benchmarks/test_ingestion.py): a static SMB file through this reader is bitwise
    the ``sfcMassBal`` MALI carried in its restart states.

    Args:
        path: The SMB file.
        record: The record the forcing-stream rule selects (`forcing.streams`, an
            ``initial_only`` stream's initial read); None keeps the single-record contract and its
            refusal.

    Returns:
        ``sfcMassBal`` [kg m-2 s-1], float64, one value per cell.

    Raises:
        ValueError: The file carries no ``sfcMassBal``.
        NotImplementedError: The file holds several records and none is selected.
    """
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        if "sfcMassBal" not in ds.variables:
            raise ValueError(f"{path} carries no sfcMassBal field")
        var = ds["sfcMassBal"]
        if record is not None:
            return np.asarray(var[record]).squeeze().astype(np.float64)
        n_time = ds.dimensions["Time"].size if "Time" in ds.dimensions else 1
        if n_time != 1:
            raise NotImplementedError(
                f"{path}: {n_time} time records — this is the SINGLE-RECORD "
                "static reader; which record MALI applies is the forcing-stream "
                "rule's (forcing/streams.py)"
            )
        return np.asarray(var[:]).squeeze().astype(np.float64)


def smb_provider_from_file(
    path: str, *, rho_ice: float, record: "int | None" = None
) -> Callable[[ArrayLike], jax.Array]:
    """The one ingest-and-convert seam for a static SMB file.

    :func:`smb_from_file` is a verbatim passthrough in MALI's units (kg m^-2 s^-1), because its gate
    is bitwise against the ``sfcMassBal`` MALI carried, which a converting reader could not have.
    :func:`smb_ice_equivalent` is the conversion the thickness update needs (m ice/yr). Composed
    here, no caller can feed the mass flux straight into a source term expecting m/yr, which would
    scale the surface mass balance down by ``SECONDS_PER_YEAR / rho_ice`` (about 3.5e4) and turn it
    effectively off.

    A provider rather than a field, because that is what
    :func:`jaxmali.conservation.mass.continuity_process` consumes and what a time-varying stream
    also returns, so the call site cannot drift back to handing over a raw array.

    Args:
        path: The SMB file.
        rho_ice: Ice density [kg m-3].
        record: The record :func:`smb_from_file` reads; None for a single-record file.

    Returns:
        The provider, ``t`` to the field [m ice/yr].
    """
    field = jnp.asarray(smb_ice_equivalent(smb_from_file(path, record=record), rho_ice=rho_ice))

    def smb(t: ArrayLike) -> jax.Array:
        return field

    return smb


def smb_ice_equivalent(sfc_mass_bal: "np.ndarray", *, rho_ice: float) -> "np.ndarray":
    """MALI's mass flux (kg m-2 s-1) to the loop's source units (m ice/yr).

    Divided by rho_i and multiplied by the seconds in a year, the conversion MALI applies at the
    thickness update.

    Args:
        sfc_mass_bal: The mass flux [kg m-2 s-1].
        rho_ice: Ice density [kg m-3].

    Returns:
        The balance [m ice/yr].
    """
    return sfc_mass_bal / rho_ice * SECONDS_PER_YEAR


_NOLEAP_DOY = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)


def _xtime_to_years(stamp: str) -> float:
    """MPAS ``YYYY-MM-DD_hh:mm:ss`` to decimal years on the noleap calendar.

    The 365-day year; every gated configuration runs 'noleap'/'gregorian_noleap'.

    Args:
        stamp: The time stamp.

    Returns:
        Decimal years.
    """
    date, _, clock = stamp.partition("_")
    y, m, d = (int(x) for x in date.split("-"))
    hh, mm, ss = (int(x) for x in clock.split(":")) if clock else (0, 0, 0)
    doy = _NOLEAP_DOY[m - 1] + (d - 1)
    return y + (doy + (hh * 3600 + mm * 60 + ss) / 86400.0) / 365.0


def field_series_from_file(path: str, var: str) -> tuple["np.ndarray", "np.ndarray"]:
    """A multi-record forcing stream file as ``(times_yr, values)``.

    The series is for :func:`piecewise_constant_smb`, which is MALI's between-record rule: the run
    loop reads forcing streams with ``whence=MPAS_STREAM_LATEST_BEFORE`` (the developers' comment:
    'so we have piecewise-constant forcing. Could add, e.g., linear interpolation later',
    ``mpas_li_core.F:492-500``), and the seek takes the latest record with ``sliceTime <= now``
    (``mpas_io_streams.F:284-291``), holding after the last record. Before the first record MALI
    holds whatever the init read loaded; our provider holds the first record, equivalent for runs
    starting at or after record 1, stated rather than assumed.

    Variable-agnostic. Times are decimal years, noleap. A file without ``xtime`` has no seekable
    axis (MALI warns and forces record 0, ``mpas_stream_manager.F:3835``); we refuse instead of
    guessing.

    Args:
        path: The forcing file.
        var: The variable to read.

    Returns:
        The record times [yr] and the variable's values per record, float64.

    Raises:
        NotImplementedError: The file has no ``xtime``.
        ValueError: The records are not strictly ascending in time.
    """
    import netCDF4

    with netCDF4.Dataset(path) as ds:
        if "xtime" not in ds.variables:
            raise NotImplementedError(
                f"{path}: no xtime variable — a multi-record file without a "
                "seekable time axis (MALI would warn and force record 0; "
                "refusing instead). Single-record static files go through "
                "smb_from_file."
            )
        stamps = ["".join(x.astype(str)).strip() for x in ds["xtime"][:]]
        times = np.asarray([_xtime_to_years(s) for s in stamps])
        values = np.asarray(ds[var][:]).astype(np.float64)
    if not (np.diff(times) > 0).all():
        raise ValueError(f"{path}: xtime records are not strictly ascending")
    return times, values
