"""MALI's two analysis members, ``globalStats`` and ``regionalStats``, transcribed.

An adapter: these are MALI's output definitions, what MALI writes into ``globalStats.nc`` /
``regionalStats.nc`` from the fields it holds after a step, so they live beside the reader and
writer (:mod:`jaxmali.solver.mali.output`), on MALI-named fields, in MALI's units. Nothing here is
physics: every quantity is a sum, an extremum or a quotient of fields the model (or MALI) already
computed. Pure numpy, no state.

Source (MALI ``fab1754df31``, read in the container at
``/software/mali/source/components/mpas-albany-landice/src/``):

* ``analysis_members/mpas_li_global_stats.F`` (``li_compute_global_stats``, ``:123-707``) and
  ``analysis_members/mpas_li_regional_stats.F`` (``li_compute_regional_stats``, ``:123-840``); the
  members' variables are the ``globalStatsAM`` / ``regionalStatsAM`` structs of
  ``Registry_global_stats.xml`` / ``Registry_regional_stats.xml``.
* ``shared/mpas_li_mask.F``, the cell-mask tests the members call:
  ``li_mask_is_ice_int = iand(mask, 32) / 32`` (``:724``);
  ``li_mask_is_floating_ice_int = iand(mask, 4) / 4`` (``:864``, which does not test the ice bit:
  the floating bit is set only on ice cells, ``:372-375``);
  ``li_mask_is_grounded_ice_int = 1 - floating`` where ice, else 0 (``:891-900``);
  ``li_mask_is_grounding_line`` on an edge mask, ``iand(mask, 256)`` (``:913-918``). The bit values
  are :mod:`jaxmali.parameterizations.extent`'s (``:22-31``), MALI's ``li_mask_Value*``
  (``mpas_li_mask.F:37-48``).
* ``shared/mpas_li_constants.F``: ``scyr = 31536000.0`` (``:72``, a 365-day year, which is
  :data:`jaxmali.core.constants.SECONDS_PER_YEAR`), ``rho_water = 1000.0`` (``:47``) and
  ``gravity = 9.80616`` (``:51``, :data:`jaxmali.core.constants.GRAVITY`), the last two read only
  under ``config_SGH``.

What each member is (``global_stats.F`` line; regional is the same term times
``regionCellMasks(iRegion, iCell)``, ``regional_stats.F:416-555``). Every sum runs over MALI's owned
cells (``nCellsSolve``) or edges (``nEdgesSolve``), i.e. the whole mesh once:

=================================  ======================================================
member                             per-cell (per-edge) term, in the Fortran's own order
=================================  ======================================================
totalIceArea                       ``ice * areaCell`` (``:371``)
totalIceVolume                     ``ice * areaCell * thickness`` (``:373``)
volumeAboveFloatation              ``grounded * areaCell * (thickness + (rhow/rhoi) *
                                   min(0, bedTopography - config_sea_level))`` (``:376``)
groundedIceArea / -Volume          ``grounded * areaCell [* thickness]`` (``:379-383``)
floatingIceArea / -Volume          ``floating * areaCell [* thickness]`` (``:385-389``)
iceThicknessMax                    max of ``thickness`` over every cell, from 0 (``:392``)
iceThicknessMin                    min of ``thickness > 0``, from 100000 (``:395``)
totalSfcMassBal                    ``areaCell * sfcMassBalApplied * scyr`` (``:400``)
totalGroundedSfcMassBal            ``areaCell * groundedSfcMassBalApplied * scyr`` (``:401``)
totalFloatingSfcMassBal            ``(sfcMassBalApplied - groundedSfcMassBalApplied) *
                                   areaCell * scyr`` (``:402``)
totalBasalMassBal                  ``areaCell * basalMassBalApplied * scyr`` (``:406``)
totalGroundedBasalMassBal          ``areaCell * groundedBasalMassBalApplied * scyr`` (``:407``)
totalFloatingBasalMassBal          ``areaCell * floatingBasalMassBalApplied * scyr`` (``:408``)
totalCalvingFlux                   ``calvingThickness * areaCell * rhoi / (deltat / scyr)``
                                   (``:411``)
totalFaceMeltingFlux               ``faceMeltingThickness * areaCell * rhoi / (deltat /
                                   scyr)`` (``:415``)
surfaceSpeedMax / basalSpeedMax    max over every cell from 0, then ``* scyr`` (``:419-426``,
                                   ``:685-686``)
groundingLineMigrationFlux         ``groundedToFloatingThickness * areaCell * rhoi / (deltat /
                                   scyr)`` (``:429``)
groundingLineFlux                  per edge, ``fluxAcrossGroundingLine * dvEdge * scyr *
                                   rhoi`` (``:469``)
iceThicknessMean                   ``totalIceVolume / totalIceArea``, 0 when no ice (``:627``)
avgNetAccumulation                 ``totalSfcMassBal / totalIceArea / rhoi`` (``:629``)
avgGroundedBasalMelt               ``-1 * totalGroundedBasalMassBal / groundedIceArea /
                                   rhoi`` (``:636``)
avgSubshelfMelt                    ``-1 * totalFloatingBasalMassBal / floatingIceArea /
                                   rhoi`` (``:642``)
=================================  ======================================================

The regional differences (``regional_stats.F``): the thickness extrema and the speed maxima are
taken over ice cells of the region only (``:490-509``: the test is on ``thickness * region * ice``),
the thickness minimum starts at 10000 rather than the global 100000 (``:391``), and the
grounding-line flux is assigned to the region of the edge's upwind cell on the grounding-line edges
of the analysis-time ``edgeMask`` alone (``:558-577``): ``cellsOnEdge(1, iEdge)`` when
``normalVelocity(1, iEdge) > 0`` (the top interface's normal velocity), else
``cellsOnEdge(2, iEdge)``. The global flux sums ``fluxAcrossGroundingLine`` over every edge (it is
nonzero only on the advection-time grounding-line edges, ``mpas_li_advection.F:653-685``), so the
two agree only when the grounding-line edge sets of the step's advection and of its analysis
coincide. The regional quotients are the global ones per region (``:744-762``).

The grounding-line flux's input is decomposition-dependent in MALI, not this member:
``fluxAcrossGroundingLine`` is decided on a mask (``mpas_li_advection.F:648``) whose halo cells
still hold the step's starting thickness, and each edge's value is the one its owning rank computed,
so MALI's ``groundingLineFlux`` at np 16 differs from a decomposition-free one on partition-boundary
edges. The member here sums whatever edge flux it is handed; the gate reproduces MALI's np-16 edge
flux to reach it.

The hydrology members are computed only under ``config_SGH`` (``global_stats.F:432-460``,
``:472-489``, ``:538-549``; ``regional_stats.F:517-553``, ``:580-607``). Without it MALI never
assigns them and writes their Registry default, which is 0.0 in MALI's own files on every record
(asserted by ``tests/benchmarks/test_analysis_members_vs_mali.py``), so that is what is returned.

Order of arithmetic. Each term is formed in the Fortran's left-to-right order (a product chain is
not associative in floating point, so ``(c * a) * rho / (dt / scyr)`` is kept as written). The sums
are not ordered like MALI's: MALI sums each rank's cells sequentially and then reduces the per-rank
partials (``mpas_dmpar_sum_real_array``), an order that depends on the decomposition; here the sum
is numpy's. Both are orders of the same terms, so they differ by at most the summation round-off,
``n * eps * sum(|terms|)``, the band ``tests/benchmarks/test_analysis_members_vs_mali.py`` gates,
which is why the per-term arrays are public (:func:`global_stats_terms`,
:func:`regional_stats_terms`). The extrema are order-free and exact.

Missing inputs. ``fields`` maps MALI variable names to arrays. A member whose inputs
(:data:`GLOBAL_STATS_INPUTS`, :data:`REGIONAL_STATS_INPUTS`) are not all present is omitted from the
result, never filled: a caller that needs the complete record compares the result's keys with the
declared ones.
"""

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import numpy as np

from jaxmali.core.constants import GRAVITY, SECONDS_PER_YEAR
from jaxmali.parameterizations.extent import (
    MASK_FLOATING,
    MASK_GROUNDING_LINE,
    MASK_ICE,
)

if TYPE_CHECKING:
    from typing import Any

#: MALI's ``scyr`` (``mpas_li_constants.F:72``): "seconds in a 365-day year; used for
#: diagnostics" — the same constant as the model's year.
SCYR = SECONDS_PER_YEAR

#: MALI's ``rho_water`` (``mpas_li_constants.F:47``), the fresh-water density the
#: hydrology members' fluxes are in.
RHO_WATER = 1000.0

#: The extrema's initial values: ``blockThickMin = 100000.0`` (``global_stats.F:311``) and
#: ``blockRegionThickMin = 10000.0`` (``regional_stats.F:391``), different, and each is what MALI
#: writes when no cell qualifies.
GLOBAL_THICKNESS_MIN_START = 100000.0
REGIONAL_THICKNESS_MIN_START = 10000.0

#: The hydrology members, global and regional (``Registry_global_stats.xml``,
#: ``Registry_regional_stats.xml``), in the order of MALI's ``sums(18:28)``.
GLOBAL_HYDRO_MEMBERS = (
    "totalSubglacialWaterVolume",
    "totalBasalMeltInput",
    "totalExternalWaterInput",
    "totalChannelMelt",
    "totalSubglacialLakeVolume",
    "totalSubglacialLakeArea",
    "totalDistWaterFluxMarineMargin",
    "totalDistWaterFluxTerrestrialMargin",
    "totalChnlWaterFluxMarineMargin",
    "totalChnlWaterFluxTerrestrialMargin",
    "avgFlotationFraction",
)
REGIONAL_HYDRO_MEMBERS = (
    "regionalSumSubglacialWaterVolume",
    "regionalSumBasalMeltInput",
    "regionalSumExternalWaterInput",
    "regionalSumChannelMelt",
    "regionalSumSubglacialLakeVolume",
    "regionalSumSubglacialLakeArea",
    "regionalSumDistWaterFluxMarineMargin",
    "regionalSumDistWaterFluxTerrestrialMargin",
    "regionalSumChnlWaterFluxMarineMargin",
    "regionalSumChnlWaterFluxTerrestrialMargin",
    "regionalAvgFlotationFraction",
)

#: the per-step closure members (``budget_closure_rule = per_step``, a declared variant;
#: :func:`closure_members`), each half's unbooked flux at each stage of the step, and the stage
#: inputs they read: each stage's thickness and cell mask (stage 3 is the record's own ``thickness``
#: / ``cellMask``)
CLOSURE_STAGES = ("FaceMelt", "Continuity", "Calving")
CLOSURE_GLOBAL_MEMBERS = tuple(
    f"{half}{stage}UnbookedFlux" for half in ("grounded", "floating") for stage in CLOSURE_STAGES
)
CLOSURE_REGIONAL_MEMBERS = tuple(
    "regionalSum" + m[0].upper() + m[1:] for m in CLOSURE_GLOBAL_MEMBERS
)
CLOSURE_INPUTS = (
    "thicknessStepStart",
    "cellMaskStepStart",
    "thicknessBeforeContinuity",
    "cellMaskBeforeContinuity",
    "thicknessAfterContinuity",
    "cellMaskAfterContinuity",
)
#: the budget members a stage's unbooked flux nets out, global -> regional
_CLOSURE_BOOKED = {
    "totalGroundedSfcMassBal": "regionalSumGroundedSfcMassBal",
    "totalFloatingSfcMassBal": "regionalSumFloatingSfcMassBal",
    "totalGroundedBasalMassBal": "regionalSumGroundedBasalMassBal",
    "totalFloatingBasalMassBal": "regionalSumFloatingBasalMassBal",
    "groundingLineFlux": "regionalSumGroundingLineFlux",
    "groundingLineMigrationFlux": "regionalSumGroundingLineMigrationFlux",
    "totalFaceMeltingFlux": "regionalSumFaceMeltingFlux",
    "totalCalvingFlux": "regionalSumCalvingFlux",
}

_ICE_AREA = ("cellMask", "areaCell")
_ICE_VOLUME = ("cellMask", "areaCell", "thickness")

#: Every globalStatsAM member and the MALI-named inputs it is formed from (``deltat``
#: included where the member divides by the step). The hydrology members' inputs are those
#: of the ``config_SGH`` branch; without it they need none (the Registry default).
GLOBAL_STATS_INPUTS: dict[str, tuple[str, ...]] = {
    "totalIceArea": _ICE_AREA,
    "totalIceVolume": _ICE_VOLUME,
    "volumeAboveFloatation": _ICE_VOLUME + ("bedTopography",),
    "groundedIceArea": _ICE_AREA,
    "groundedIceVolume": _ICE_VOLUME,
    "floatingIceArea": _ICE_AREA,
    "floatingIceVolume": _ICE_VOLUME,
    "iceThicknessMax": ("thickness",),
    "iceThicknessMin": ("thickness",),
    "iceThicknessMean": _ICE_VOLUME,
    "totalSfcMassBal": ("areaCell", "sfcMassBalApplied"),
    "totalGroundedSfcMassBal": ("areaCell", "groundedSfcMassBalApplied"),
    "totalFloatingSfcMassBal": ("areaCell", "sfcMassBalApplied", "groundedSfcMassBalApplied"),
    "avgNetAccumulation": _ICE_AREA + ("sfcMassBalApplied",),
    "totalBasalMassBal": ("areaCell", "basalMassBalApplied"),
    "totalGroundedBasalMassBal": ("areaCell", "groundedBasalMassBalApplied"),
    "avgGroundedBasalMelt": _ICE_AREA + ("groundedBasalMassBalApplied",),
    "totalFloatingBasalMassBal": ("areaCell", "floatingBasalMassBalApplied"),
    "avgSubshelfMelt": _ICE_AREA + ("floatingBasalMassBalApplied",),
    "totalCalvingFlux": ("areaCell", "calvingThickness", "deltat"),
    "totalFaceMeltingFlux": ("areaCell", "faceMeltingThickness", "deltat"),
    "groundingLineFlux": ("fluxAcrossGroundingLine", "dvEdge"),
    "groundingLineMigrationFlux": ("areaCell", "groundedToFloatingThickness", "deltat"),
    "surfaceSpeedMax": ("surfaceSpeed",),
    "basalSpeedMax": ("basalSpeed",),
}

#: The SGH branch's inputs, per hydrology member (``global_stats.F:433-489``).
_HYDRO_INPUTS: dict[str, tuple[str, ...]] = {
    "SubglacialWaterVolume": ("areaCell", "waterThickness"),
    "BasalMeltInput": ("cellMask", "areaCell", "basalMeltInput"),
    "ExternalWaterInput": ("cellMask", "areaCell", "externalWaterInput"),
    "ChannelMelt": ("channelMelt", "dcEdge"),
    "SubglacialLakeVolume": ("areaCell", "waterThickness"),
    "SubglacialLakeArea": ("areaCell", "waterThickness"),
    "DistWaterFluxMarineMargin": ("hydroMarineMarginMask", "waterFlux", "dvEdge"),
    "DistWaterFluxTerrestrialMargin": ("hydroTerrestrialMarginMask", "waterFlux", "dvEdge"),
    "ChnlWaterFluxMarineMargin": ("hydroMarineMarginMask", "channelDischarge"),
    "ChnlWaterFluxTerrestrialMargin": ("hydroTerrestrialMarginMask", "channelDischarge"),
    "FlotationFraction": ("cellMask", "areaCell", "waterPressure", "thickness"),
}
#: The hydrology sums over edges (``global_stats.F:466-490``); the rest are over cells.
_HYDRO_EDGE_SUMS = frozenset(
    (
        "ChannelMelt",
        "DistWaterFluxMarineMargin",
        "DistWaterFluxTerrestrialMargin",
        "ChnlWaterFluxMarineMargin",
        "ChnlWaterFluxTerrestrialMargin",
    )
)
_HYDRO_GLOBAL_NAME = dict(zip(_HYDRO_INPUTS, GLOBAL_HYDRO_MEMBERS, strict=True))
_HYDRO_REGIONAL_NAME = dict(zip(_HYDRO_INPUTS, REGIONAL_HYDRO_MEMBERS, strict=True))

#: The regionalStatsAM members' inputs: each global member's, plus ``regionCellMasks``; the
#: grounding-line flux also needs the analysis-time ``edgeMask``, the top-interface
#: ``normalVelocity`` and ``cellsOnEdge`` for its upwind cell (``regional_stats.F:558-577``).
REGIONAL_STATS_INPUTS: dict[str, tuple[str, ...]] = {
    "regionalIceArea": _ICE_AREA,
    "regionalIceVolume": _ICE_VOLUME,
    "regionalVolumeAboveFloatation": _ICE_VOLUME + ("bedTopography",),
    "regionalGroundedIceArea": _ICE_AREA,
    "regionalGroundedIceVolume": _ICE_VOLUME,
    "regionalFloatingIceArea": _ICE_AREA,
    "regionalFloatingIceVolume": _ICE_VOLUME,
    "regionalIceThicknessMin": ("cellMask", "thickness"),
    "regionalIceThicknessMax": ("cellMask", "thickness"),
    "regionalIceThicknessMean": _ICE_VOLUME,
    "regionalSumSfcMassBal": ("areaCell", "sfcMassBalApplied"),
    "regionalSumGroundedSfcMassBal": ("areaCell", "groundedSfcMassBalApplied"),
    "regionalSumFloatingSfcMassBal": (
        "areaCell",
        "sfcMassBalApplied",
        "groundedSfcMassBalApplied",
    ),
    "regionalAvgNetAccumulation": _ICE_AREA + ("sfcMassBalApplied",),
    "regionalSumBasalMassBal": ("areaCell", "basalMassBalApplied"),
    "regionalSumGroundedBasalMassBal": ("areaCell", "groundedBasalMassBalApplied"),
    "regionalAvgGroundedBasalMelt": _ICE_AREA + ("groundedBasalMassBalApplied",),
    "regionalSumFloatingBasalMassBal": ("areaCell", "floatingBasalMassBalApplied"),
    "regionalAvgSubshelfMelt": _ICE_AREA + ("floatingBasalMassBalApplied",),
    "regionalSumCalvingFlux": ("areaCell", "calvingThickness", "deltat"),
    "regionalSumFaceMeltingFlux": ("areaCell", "faceMeltingThickness", "deltat"),
    "regionalSumGroundingLineFlux": (
        "fluxAcrossGroundingLine",
        "dvEdge",
        "edgeMask",
        "normalVelocity",
        "cellsOnEdge",
    ),
    "regionalSumGroundingLineMigrationFlux": (
        "areaCell",
        "groundedToFloatingThickness",
        "deltat",
    ),
    "regionalSurfaceSpeedMax": ("cellMask", "surfaceSpeed"),
    "regionalBasalSpeedMax": ("cellMask", "basalSpeed"),
}
REGIONAL_STATS_INPUTS = {k: v + ("regionCellMasks",) for k, v in REGIONAL_STATS_INPUTS.items()}

#: The quotient members, as (member, numerator, denominator) — MALI's guarded divisions
#: (``global_stats.F:627-645``, ``regional_stats.F:744-762``).
GLOBAL_QUOTIENTS: tuple[tuple[str, str, str], ...] = (
    ("iceThicknessMean", "totalIceVolume", "totalIceArea"),
    ("avgNetAccumulation", "totalSfcMassBal", "totalIceArea"),
    ("avgGroundedBasalMelt", "totalGroundedBasalMassBal", "groundedIceArea"),
    ("avgSubshelfMelt", "totalFloatingBasalMassBal", "floatingIceArea"),
)
REGIONAL_QUOTIENTS: tuple[tuple[str, str, str], ...] = (
    ("regionalIceThicknessMean", "regionalIceVolume", "regionalIceArea"),
    ("regionalAvgNetAccumulation", "regionalSumSfcMassBal", "regionalIceArea"),
    (
        "regionalAvgGroundedBasalMelt",
        "regionalSumGroundedBasalMassBal",
        "regionalGroundedIceArea",
    ),
    ("regionalAvgSubshelfMelt", "regionalSumFloatingBasalMassBal", "regionalFloatingIceArea"),
)

#: Global member -> its regional twin, for the members the two share term for term.
_REGIONAL_OF = {
    "totalIceArea": "regionalIceArea",
    "totalIceVolume": "regionalIceVolume",
    "volumeAboveFloatation": "regionalVolumeAboveFloatation",
    "groundedIceArea": "regionalGroundedIceArea",
    "groundedIceVolume": "regionalGroundedIceVolume",
    "floatingIceArea": "regionalFloatingIceArea",
    "floatingIceVolume": "regionalFloatingIceVolume",
    "totalSfcMassBal": "regionalSumSfcMassBal",
    "totalGroundedSfcMassBal": "regionalSumGroundedSfcMassBal",
    "totalFloatingSfcMassBal": "regionalSumFloatingSfcMassBal",
    "totalBasalMassBal": "regionalSumBasalMassBal",
    "totalGroundedBasalMassBal": "regionalSumGroundedBasalMassBal",
    "totalFloatingBasalMassBal": "regionalSumFloatingBasalMassBal",
    "totalCalvingFlux": "regionalSumCalvingFlux",
    "totalFaceMeltingFlux": "regionalSumFaceMeltingFlux",
    "groundingLineMigrationFlux": "regionalSumGroundingLineMigrationFlux",
}


def _mask_is_ice_int(mask: np.ndarray) -> np.ndarray:
    """``li_mask_is_ice_int`` (``mpas_li_mask.F:724``): ``iand(mask, 32) / 32``, as 0/1.

    Args:
        mask: MALI's mask words.

    Returns:
        The ice bit, 0/1.
    """
    return (np.asarray(mask) & MASK_ICE) // MASK_ICE


def mask_is_floating_ice_int(mask: np.ndarray) -> np.ndarray:
    """MALI's floating bit of a mask.

    ``li_mask_is_floating_ice_int`` (``mpas_li_mask.F:864``): ``iand(mask, 4) / 4`` — the
    floating bit alone, with no ice test (the bit is set only on ice, ``:372-375``).

    Args:
        mask: MALI's mask words.

    Returns:
        The floating bit, 0/1.
    """
    return (np.asarray(mask) & MASK_FLOATING) // MASK_FLOATING


def mask_is_grounded_ice_int(mask: np.ndarray) -> np.ndarray:
    """MALI's grounded bit of a mask.

    ``li_mask_is_grounded_ice_int`` (``mpas_li_mask.F:891-900``): ``1 - floating`` where
    the ice bit is set, else 0.

    Args:
        mask: MALI's mask words.

    Returns:
        The grounded bit, 0/1.
    """
    ice = _mask_is_ice_int(mask)
    return np.where(ice == 1, 1 - mask_is_floating_ice_int(mask), 0)


def mask_is_grounding_line(mask: np.ndarray) -> np.ndarray:
    """``li_mask_is_grounding_line`` (``mpas_li_mask.F:913-918``), on an edge mask.

    Args:
        mask: MALI's edge mask words.

    Returns:
        The grounding-line bit per edge.
    """
    return (np.asarray(mask) & MASK_GROUNDING_LINE) == MASK_GROUNDING_LINE


def _has(fields: Mapping[str, np.ndarray], deltat: float | None, names: tuple[str, ...]) -> bool:
    return all((deltat is not None) if n == "deltat" else (n in fields) for n in names)


def _f64(fields: Mapping[str, np.ndarray], name: str) -> np.ndarray:
    return np.asarray(fields[name], dtype=np.float64)


def global_stats_terms(
    fields: Mapping[str, np.ndarray],
    *,
    deltat: float | None,
    config_ice_density: float,
    config_ocean_density: float,
    config_sea_level: float,
    config_SGH: bool = False,
    config_SGH_bed_roughness_max: float | None = None,
) -> dict[str, np.ndarray]:
    """The per-cell and per-edge summands of MALI's summed global statistics.

    The per-cell (per-edge) summands of every summed globalStatsAM member whose inputs ``fields``
    holds, each formed as ``mpas_li_global_stats.F`` forms it (the table in the module docstring).
    Under ``config_SGH`` the hydrology sums' summands too, keyed by their members
    (``avgFlotationFraction``'s entry is its numerator, MALI's local ``totalFlotationFraction``,
    ``global_stats.F:458``).

    The member is the plain sum of its summands; MALI's own value is another order of the same
    summands (per-rank partials, then a reduction), so the two differ by at most
    ``n * eps * sum(|summands|)``.

    Args:
        fields: MALI-named fields.
        deltat: The step's length [s], or None.
        config_ice_density: MALI's ``config_ice_density`` [kg m^-3].
        config_ocean_density: MALI's ``config_ocean_density`` [kg m^-3].
        config_sea_level: MALI's ``config_sea_level`` [m].
        config_SGH: MALI's ``config_SGH``: whether the hydrology members are formed.
        config_SGH_bed_roughness_max: MALI's ``config_SGH_bed_roughness_max`` [m], or None.

    Returns:
        Each member's summands, keyed by MALI's name.
    """
    rhoi = float(config_ice_density)
    rhow = float(config_ocean_density)
    out: dict[str, np.ndarray] = {}
    if "cellMask" in fields:
        ice = _mask_is_ice_int(fields["cellMask"]).astype(np.float64)
        grounded = mask_is_grounded_ice_int(fields["cellMask"]).astype(np.float64)
        floating = mask_is_floating_ice_int(fields["cellMask"]).astype(np.float64)
    if _has(fields, deltat, _ICE_AREA):
        a = _f64(fields, "areaCell")
        out["totalIceArea"] = ice * a
        out["groundedIceArea"] = grounded * a
        out["floatingIceArea"] = floating * a
    if _has(fields, deltat, _ICE_VOLUME):
        a, h = _f64(fields, "areaCell"), _f64(fields, "thickness")
        out["totalIceVolume"] = ice * a * h
        out["groundedIceVolume"] = grounded * a * h
        out["floatingIceVolume"] = floating * a * h
        if "bedTopography" in fields:
            draft = np.minimum(0.0, _f64(fields, "bedTopography") - float(config_sea_level))
            out["volumeAboveFloatation"] = grounded * a * (h + (rhow / rhoi) * draft)
    _mass_balance_terms(deltat, fields, out, rhoi)
    if _has(fields, deltat, GLOBAL_STATS_INPUTS["groundingLineFlux"]):
        out["groundingLineFlux"] = (
            _f64(fields, "fluxAcrossGroundingLine") * _f64(fields, "dvEdge") * SCYR * rhoi
        )
    if config_SGH:
        out.update(_hydro_terms(fields, rhoi, config_SGH_bed_roughness_max, _HYDRO_GLOBAL_NAME))
    return out


def _mass_balance_terms(
    deltat: "float | None",
    fields: "Mapping[str, np.ndarray]",
    out: "dict[str, np.ndarray]",
    rhoi: "float",
) -> "None":
    """The per-cell surface and basal mass-balance totals and the per-step fluxes, into ``out``.

    Args:
        deltat: The step's length [s], or None.
        fields: MALI-named fields.
        out: The members, written in place.
        rhoi: The ice density [kg m^-3].
    """
    if "areaCell" in fields:
        a = _f64(fields, "areaCell")
        if "sfcMassBalApplied" in fields:
            out["totalSfcMassBal"] = a * _f64(fields, "sfcMassBalApplied") * SCYR
        if "groundedSfcMassBalApplied" in fields:
            gs = _f64(fields, "groundedSfcMassBalApplied")
            out["totalGroundedSfcMassBal"] = a * gs * SCYR
            if "sfcMassBalApplied" in fields:
                s = _f64(fields, "sfcMassBalApplied")
                out["totalFloatingSfcMassBal"] = (s - gs) * a * SCYR
        for member, name in (
            ("totalBasalMassBal", "basalMassBalApplied"),
            ("totalGroundedBasalMassBal", "groundedBasalMassBalApplied"),
            ("totalFloatingBasalMassBal", "floatingBasalMassBalApplied"),
        ):
            if name in fields:
                out[member] = a * _f64(fields, name) * SCYR
        if deltat is not None:
            per_step = float(deltat) / SCYR
            for member, name in (
                ("totalCalvingFlux", "calvingThickness"),
                ("totalFaceMeltingFlux", "faceMeltingThickness"),
                ("groundingLineMigrationFlux", "groundedToFloatingThickness"),
            ):
                if name in fields:
                    out[member] = _f64(fields, name) * a * rhoi / per_step


def _hydro_terms(
    fields: Mapping[str, np.ndarray],
    rhoi: float,
    bed_bump_max: float | None,
    names: dict[str, str],
) -> dict[str, np.ndarray]:
    """The ``config_SGH`` branch's summands.

    The ``config_SGH`` branch's summands (``global_stats.F:433-489``; the regional twin,
    ``regional_stats.F:517-607``, is the same term times the region mask: cells by
    ``regionCellMasks``, edges by ``regionEdgeMasks``). ``avgFlotationFraction``'s entry is its
    numerator's summands.

    Args:
        fields: MALI-named fields.
        rhoi: The ice density [kg m^-3].
        bed_bump_max: ``config_SGH_bed_roughness_max`` [m], or None.
        names: Each hydrology member's key in the output.

    Returns:
        The hydrology members' summands.

    Raises:
        ValueError: If ``bed_bump_max`` is None.
    """
    out: dict[str, np.ndarray] = {}
    have = {k: all(n in fields for n in v) for k, v in _HYDRO_INPUTS.items()}
    if have["SubglacialWaterVolume"]:
        w, a = _f64(fields, "waterThickness"), _f64(fields, "areaCell")
        out[names["SubglacialWaterVolume"]] = w * a
        if bed_bump_max is None:
            raise ValueError("config_SGH needs config_SGH_bed_roughness_max for the lake terms")
        lake = w > bed_bump_max
        out[names["SubglacialLakeVolume"]] = np.where(lake, (w - bed_bump_max) * a, 0.0)
        out[names["SubglacialLakeArea"]] = np.where(lake, a, 0.0)
    _hydro_input_terms(fields, have, names, out, rhoi)
    for key, mask in (
        ("ChnlWaterFluxMarineMargin", "hydroMarineMarginMask"),
        ("ChnlWaterFluxTerrestrialMargin", "hydroTerrestrialMarginMask"),
    ):
        if have[key]:
            out[names[key]] = np.abs(
                _f64(fields, mask) * _f64(fields, "channelDischarge") * RHO_WATER
            )
    return out


def _hydro_input_terms(
    fields: "Mapping[str, np.ndarray]",
    have: "dict[str, bool]",
    names: "dict[str, str]",
    out: "dict[str, np.ndarray]",
    rhoi: "float",
) -> "None":
    """The hydrology's per-cell inputs and margin fluxes, into ``out``.

    Args:
        fields: MALI-named fields.
        have: Per input group, whether the fields hold all of its inputs.
        names: Each hydrology member's key in the output.
        out: The members, written in place.
        rhoi: The ice density [kg m^-3].
    """
    if "cellMask" in fields:
        grounded = mask_is_grounded_ice_int(fields["cellMask"]).astype(np.float64)
        for key, name in (
            ("BasalMeltInput", "basalMeltInput"),
            ("ExternalWaterInput", "externalWaterInput"),
        ):
            if have[key]:
                out[names[key]] = grounded * _f64(fields, name) * _f64(fields, "areaCell")
        if have["FlotationFraction"]:
            p, h = _f64(fields, "waterPressure"), _f64(fields, "thickness")
            with np.errstate(divide="ignore", invalid="ignore"):
                frac = p / rhoi / GRAVITY / h * _f64(fields, "areaCell")
            out[names["FlotationFraction"]] = np.where(grounded == 1.0, frac, 0.0)
    if have["ChannelMelt"]:
        out[names["ChannelMelt"]] = np.abs(_f64(fields, "channelMelt") * _f64(fields, "dcEdge"))
    for key, mask in (
        ("DistWaterFluxMarineMargin", "hydroMarineMarginMask"),
        ("DistWaterFluxTerrestrialMargin", "hydroTerrestrialMarginMask"),
    ):
        if have[key]:
            out[names[key]] = np.abs(
                _f64(fields, mask) * _f64(fields, "waterFlux") * _f64(fields, "dvEdge") * RHO_WATER
            )


def _quotient(num: float, den: float, rhoi: float | None, negate: bool) -> float:
    """MALI's guarded quotient.

    MALI's guarded quotient: 0 when the area is not positive, else ``num / den [/ rhoi]``
    with the ``-1.0 *`` written first where MALI writes it (``global_stats.F:627-645``).

    Args:
        num: The numerator.
        den: The area.
        rhoi: The ice density [kg m^-3], or None for no division by it.
        negate: Whether MALI writes the ``-1.0 *`` first.

    Returns:
        The quotient, 0 where the area is not positive.
    """
    if not den > 0.0:
        return 0.0
    q = (-1.0 * num if negate else num) / den
    return q / rhoi if rhoi is not None else q


def global_stats(
    fields: Mapping[str, np.ndarray],
    *,
    deltat: float | None,
    config_ice_density: float,
    config_ocean_density: float,
    config_sea_level: float,
    config_SGH: bool = False,
    config_SGH_bed_roughness_max: float | None = None,
) -> dict[str, float]:
    """MALI's global statistics on MALI-named fields.

    ``li_compute_global_stats`` (``mpas_li_global_stats.F:123-707``) on MALI-named
    ``fields`` — the globalStatsAM members, keyed by MALI's names, in MALI's units (m, m^2,
    m^3, kg yr^-1, m yr^-1). ``deltat`` is the step's length in seconds (MALI's mesh-pool
    ``deltat``). A member whose inputs are not all supplied is omitted
    (:data:`GLOBAL_STATS_INPUTS`); without ``config_SGH`` the hydrology members are MALI's
    Registry default, 0.0.

    Args:
        fields: MALI-named fields.
        deltat: The step's length [s], or None.
        config_ice_density: MALI's ``config_ice_density`` [kg m^-3].
        config_ocean_density: MALI's ``config_ocean_density`` [kg m^-3].
        config_sea_level: MALI's ``config_sea_level`` [m].
        config_SGH: MALI's ``config_SGH``: whether the hydrology members are formed.
        config_SGH_bed_roughness_max: MALI's ``config_SGH_bed_roughness_max`` [m], or None.

    Returns:
        The globalStatsAM members, keyed by MALI's names.
    """
    rhoi = float(config_ice_density)
    terms = global_stats_terms(
        fields,
        deltat=deltat,
        config_ice_density=config_ice_density,
        config_ocean_density=config_ocean_density,
        config_sea_level=config_sea_level,
        config_SGH=config_SGH,
        config_SGH_bed_roughness_max=config_SGH_bed_roughness_max,
    )
    out: dict[str, float] = {k: float(np.sum(v)) for k, v in terms.items()}
    if "thickness" in fields:
        h = _f64(fields, "thickness")
        out["iceThicknessMax"] = float(max(0.0, h.max(initial=0.0)))
        positive = h[h > 0.0]
        out["iceThicknessMin"] = float(
            min(GLOBAL_THICKNESS_MIN_START, positive.min(initial=GLOBAL_THICKNESS_MIN_START))
        )
    for member, name in (("surfaceSpeedMax", "surfaceSpeed"), ("basalSpeedMax", "basalSpeed")):
        if name in fields:
            out[member] = float(max(0.0, _f64(fields, name).max(initial=0.0)) * SCYR)
    for member, num, den in GLOBAL_QUOTIENTS:
        if num in out and den in out:
            negate = member in ("avgGroundedBasalMelt", "avgSubshelfMelt")
            out[member] = _quotient(
                out[num], out[den], None if member == "iceThicknessMean" else rhoi, negate
            )
    if config_SGH:
        if "avgFlotationFraction" in out:
            numerator = out.pop("avgFlotationFraction")
            if "groundedIceArea" in out:
                out["avgFlotationFraction"] = _quotient(
                    numerator, out["groundedIceArea"], None, False
                )
    else:
        out.update({member: 0.0 for member in GLOBAL_HYDRO_MEMBERS})
    if _closure_ready(fields, deltat):  # the per-step closure (the writer's stage inputs)
        out.update(
            cast(
                "dict[str, float]",
                closure_members(fields, out, deltat=cast("float", deltat), config_ice_density=rhoi),
            )
        )
    return out


def _split(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The grounded and floating halves the volume members split ice by.

    The (grounded, floating) halves the volume members split ice by, 0/1 floats: the grounded and
    the floating bits.

    Args:
        cm: MALI's cell mask words.

    Returns:
        The grounded and floating halves, 0/1 floats.
    """
    grounded = mask_is_grounded_ice_int(cm).astype(np.float64)
    floating = mask_is_floating_ice_int(cm).astype(np.float64)
    return grounded, floating


def closure_members(
    fields: Mapping[str, np.ndarray],
    booked: Mapping[str, "float | np.ndarray"],
    *,
    deltat: float,
    config_ice_density: float,
    region: "np.ndarray | None" = None,
) -> dict[str, "float | np.ndarray"]:
    """The per-step closure members.

    The per-step closure members (``budget_closure_rule = per_step``): each half's flux that no
    budget member books, at each stage of the step, kg yr^-1, positive where the half gains.

    A column that changes class inside a step moves its volume between the halves, and MALI books
    that move only as ``groundingLineMigrationFlux``, on the post-continuity masks: neither MALI
    books the face melt's class changes, the continuity's beyond the grounding-line flux and the
    migration, or calving's (the default MALI books no grounded calving at all), so no MALI's halves
    close per step. Stage ``s`` holds the half's volume
    ``V_s = sum(areaCell * half(mask_s) * thickness_s)`` (the split of :func:`global_stats_terms`)
    at: 0 the step's start (the previous record), 1 the face-melted column continuity starts from, 2
    the post-continuity column calving starts from, 3 the record. With
    ``k = rho_i / (deltat / scyr)``:

    ===========  ============================================  ====================================
    stage        grounded                                      floating
    ===========  ============================================  ====================================
    face melt    ``k (Vg1 - Vg0) + FM``                        ``k (Vf1 - Vf0)``
    continuity   ``k (Vg2 - Vg1) - (SMBg + BMBg - GL - M)``    ``k (Vf2 - Vf1) - (SMBf + BMBf + GL
                                                               + M)``
    calving      ``k (Vg3 - Vg2) + Cg``                        ``k (Vf3 - Vf2) + (C - Cg)``
    ===========  ============================================  ====================================

    so ``k (Vg3 - Vg0) = SMBg + BMBg - GL - FM - M - Cg + (the grounded three)`` and the floating
    half likewise, every step, by construction: the content is each stage's term, which is the
    volume that changed class at that stage (a face-melted column the face melt floats or empties, a
    column continuity carries across an edge that is not a grounding-line edge, a calved grounded
    column the default MALI does not book). ``booked`` holds the record's budget members by MALI's
    names (global, or regional with ``region``, ``(nCells, nRegions)``); a member it lacks refuses;
    MALI's members are never changed.

    Args:
        fields: MALI-named fields.
        booked: The record's budget members, by MALI's names.
        deltat: The step's length [s].
        config_ice_density: MALI's ``config_ice_density`` [kg m^-3].
        region: The region masks ``(nCells, nRegions)``, or None for the global members.

    Returns:
        Each closure member [kg yr^-1], global or per region.
    """
    k = float(config_ice_density) / (float(deltat) / SCYR)
    vf, vg = _stage_volumes(fields, region)

    def b(name: str) -> "float | np.ndarray":
        key = name if region is None else _CLOSURE_BOOKED[name]
        if key in booked:
            return booked[key]
        raise KeyError(
            f"closure_members: the record's members carry no {key!r}, which a stage's unbooked "
            "flux nets out"
        )

    smb_g, smb_f = b("totalGroundedSfcMassBal"), b("totalFloatingSfcMassBal")
    bmb_g, bmb_f = b("totalGroundedBasalMassBal"), b("totalFloatingBasalMassBal")
    gl, mig = b("groundingLineFlux"), b("groundingLineMigrationFlux")
    fm, cal = b("totalFaceMeltingFlux"), b("totalCalvingFlux")
    values = (
        k * (vg[1] - vg[0]) + fm,
        k * (vg[2] - vg[1]) - (smb_g + bmb_g - gl - mig),
        k * (vg[3] - vg[2]),
        k * (vf[1] - vf[0]),
        k * (vf[2] - vf[1]) - (smb_f + bmb_f + gl + mig),
        k * (vf[3] - vf[2]) + cal,
    )
    names = CLOSURE_GLOBAL_MEMBERS if region is None else CLOSURE_REGIONAL_MEMBERS
    return {n: (float(v) if region is None else np.asarray(v)) for n, v in zip(names, values)}


def _stage_volumes(
    fields: "Mapping[str, np.ndarray]",
    region: "np.ndarray | None",
) -> "tuple[list[Any], list[Any]]":
    """The grounded and floating ice volumes at each of the step's four stages.

    Args:
        fields: MALI-named fields.
        region: The region masks ``(nCells, nRegions)``, or None for the global members.

    Returns:
        ``vf``, the floating ice volume at each stage; ``vg``, the grounded ice volume at each
        stage.
    """
    a = _f64(fields, "areaCell")
    member = None if region is None else (np.asarray(region).T == 1).astype(np.float64)
    stages = (
        ("thicknessStepStart", "cellMaskStepStart"),
        ("thicknessBeforeContinuity", "cellMaskBeforeContinuity"),
        ("thicknessAfterContinuity", "cellMaskAfterContinuity"),
        ("thickness", "cellMask"),
    )
    vg, vf = cast("tuple[list[Any], list[Any]]", ([], []))
    for h_name, m_name in stages:
        g, f = _split(np.asarray(fields[m_name]))
        h = _f64(fields, h_name)
        for out, half in ((vg, g), (vf, f)):
            cell = a * half * h
            out.append(cell.sum() if member is None else member @ cell)
    return vf, vg


def _closure_ready(fields: Mapping[str, np.ndarray], deltat: float | None) -> bool:
    return deltat is not None and all(n in fields for n in CLOSURE_INPUTS + _ICE_VOLUME)


def upwind_cell(fields: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The grounding-line edges and each one's upwind cell.

    The grounding-line edges of the analysis-time ``edgeMask`` and each one's upwind cell,
    0-based (``regional_stats.F:560-568``): ``cellsOnEdge(1, iEdge)`` when the top interface's
    ``normalVelocity(1, iEdge) > 0``, else ``cellsOnEdge(2, iEdge)``.

    ``cellsOnEdge`` is MALI's (``(nEdges, 2)`` in the file, 1-based); ``normalVelocity`` is the
    file's ``(nEdges, nVertInterfaces)``, interface 0 the surface.

    Args:
        fields: MALI-named fields.

    Returns:
        The grounding-line edges and each one's upwind cell, 0-based.

    Raises:
        ValueError: If a grounding-line edge has no upwind cell.
    """
    gl = np.flatnonzero(mask_is_grounding_line(fields["edgeMask"]))
    coe = np.asarray(fields["cellsOnEdge"])[gl]
    top = np.asarray(fields["normalVelocity"], dtype=np.float64)[gl, 0]
    upwind = np.where(top > 0.0, coe[:, 0], coe[:, 1]).astype(np.int64) - 1
    if np.any(upwind < 0):
        raise ValueError("a grounding-line edge has no upwind cell (cellsOnEdge holds 0)")
    return gl, upwind


def regional_stats_terms(
    fields: Mapping[str, np.ndarray],
    *,
    deltat: float | None,
    config_ice_density: float,
    config_ocean_density: float,
    config_sea_level: float,
    config_SGH: bool = False,
    config_SGH_bed_roughness_max: float | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per summed regionalStatsAM member.

    ``(summands, membership)``, the region ``j`` member being ``membership[j] @ summands``.
    ``membership`` is ``(nRegions, nTerms)`` of 0/1: ``regionCellMasks`` for a cell sum (one shared
    array), the upwind cell's region for the grounding-line flux, ``regionEdgeMasks`` for the
    hydrology edge sums.

    The summands are the global ones. MALI's regional term is the global term with
    ``real(regionCellMasks(iRegion, iCell))`` multiplied in (``regional_stats.F:421-514``), a 0/1
    factor that is exact in any position of the product chain, so the regional term is the global
    term bitwise where the region holds the cell and 0 where it does not. The grounding-line flux's
    summand is ``fluxAcrossGroundingLine * dvEdge * scyr * config_ice_density`` on the GL edges only
    (``:573``).

    Args:
        fields: MALI-named fields.
        deltat: The step's length [s], or None.
        config_ice_density: MALI's ``config_ice_density`` [kg m^-3].
        config_ocean_density: MALI's ``config_ocean_density`` [kg m^-3].
        config_sea_level: MALI's ``config_sea_level`` [m].
        config_SGH: MALI's ``config_SGH``: whether the hydrology members are formed.
        config_SGH_bed_roughness_max: MALI's ``config_SGH_bed_roughness_max`` [m], or None.

    Returns:
        Each member's summands and its region membership.
    """
    region = np.asarray(fields["regionCellMasks"])
    cell_member = (region.T == 1).astype(np.float64)
    terms = global_stats_terms(
        fields,
        deltat=deltat,
        config_ice_density=config_ice_density,
        config_ocean_density=config_ocean_density,
        config_sea_level=config_sea_level,
        config_SGH=False,
    )
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {
        _REGIONAL_OF[k]: (v, cell_member) for k, v in terms.items() if k in _REGIONAL_OF
    }
    if all(n in fields for n in REGIONAL_STATS_INPUTS["regionalSumGroundingLineFlux"]):
        gl, upwind = upwind_cell(fields)
        flux = _f64(fields, "fluxAcrossGroundingLine")[gl] * _f64(fields, "dvEdge")[gl]
        summands = flux * SCYR * float(config_ice_density)
        out["regionalSumGroundingLineFlux"] = (summands, (region[upwind].T == 1).astype(float))
    if config_SGH:
        hydro = _hydro_terms(
            fields, float(config_ice_density), config_SGH_bed_roughness_max, _HYDRO_REGIONAL_NAME
        )
        edge_member = (np.asarray(fields["regionEdgeMasks"]).T == 1).astype(np.float64)
        for key, member in _HYDRO_REGIONAL_NAME.items():
            if member in hydro:
                on_edges = key in _HYDRO_EDGE_SUMS
                out[member] = (hydro[member], edge_member if on_edges else cell_member)
    return out


def regional_stats(
    fields: Mapping[str, np.ndarray],
    *,
    deltat: float | None,
    config_ice_density: float,
    config_ocean_density: float,
    config_sea_level: float,
    config_SGH: bool = False,
    config_SGH_bed_roughness_max: float | None = None,
) -> dict[str, np.ndarray]:
    """MALI's regional statistics on MALI-named fields.

    ``li_compute_regional_stats`` (``mpas_li_regional_stats.F:123-840``) on MALI-named
    ``fields`` (``regionCellMasks`` as the regions file holds it, ``(nCells, nRegions)``):
    the regionalStatsAM members, keyed by MALI's names, each ``(nRegions,)``. A member whose
    inputs are not all supplied is omitted (:data:`REGIONAL_STATS_INPUTS`); without
    ``config_SGH`` the hydrology members are MALI's Registry default, 0.0.

    Args:
        fields: MALI-named fields.
        deltat: The step's length [s], or None.
        config_ice_density: MALI's ``config_ice_density`` [kg m^-3].
        config_ocean_density: MALI's ``config_ocean_density`` [kg m^-3].
        config_sea_level: MALI's ``config_sea_level`` [m].
        config_SGH: MALI's ``config_SGH``: whether the hydrology members are formed.
        config_SGH_bed_roughness_max: MALI's ``config_SGH_bed_roughness_max`` [m], or None.

    Returns:
        The regionalStatsAM members, each per region.
    """
    rhoi = float(config_ice_density)
    region = np.asarray(fields["regionCellMasks"])
    n_regions = region.shape[1]
    terms = regional_stats_terms(
        fields,
        deltat=deltat,
        config_ice_density=config_ice_density,
        config_ocean_density=config_ocean_density,
        config_sea_level=config_sea_level,
        config_SGH=config_SGH,
        config_SGH_bed_roughness_max=config_SGH_bed_roughness_max,
    )
    out: dict[str, np.ndarray] = {k: m @ v for k, (v, m) in terms.items()}
    if "cellMask" in fields:
        in_ice = (region == 1) & (_mask_is_ice_int(fields["cellMask"]) == 1)[:, None]
        if "thickness" in fields:
            h = _f64(fields, "thickness")[:, None]
            out["regionalIceThicknessMax"] = np.where(in_ice, h, 0.0).max(axis=0, initial=0.0)
            positive = in_ice & (h > 0.0)
            out["regionalIceThicknessMin"] = np.where(
                positive, h, REGIONAL_THICKNESS_MIN_START
            ).min(axis=0, initial=REGIONAL_THICKNESS_MIN_START)
        for member, name in (
            ("regionalSurfaceSpeedMax", "surfaceSpeed"),
            ("regionalBasalSpeedMax", "basalSpeed"),
        ):
            if name in fields:
                s = _f64(fields, name)[:, None]
                out[member] = np.where(in_ice, s, 0.0).max(axis=0, initial=0.0) * SCYR
    for member, num, den in REGIONAL_QUOTIENTS:
        if num in out and den in out:
            negate = member in ("regionalAvgGroundedBasalMelt", "regionalAvgSubshelfMelt")
            out[member] = np.array(
                [
                    _quotient(
                        float(out[num][j]),
                        float(out[den][j]),
                        None if member == "regionalIceThicknessMean" else rhoi,
                        negate,
                    )
                    for j in range(n_regions)
                ]
            )
    if config_SGH:
        if "regionalAvgFlotationFraction" in out and "regionalGroundedIceArea" in out:
            numerator = out.pop("regionalAvgFlotationFraction")
            out["regionalAvgFlotationFraction"] = np.array(
                [
                    _quotient(
                        float(numerator[j]), float(out["regionalGroundedIceArea"][j]), None, False
                    )
                    for j in range(n_regions)
                ]
            )
    else:
        out.update({member: np.zeros(n_regions) for member in REGIONAL_HYDRO_MEMBERS})
    if _closure_ready(fields, deltat):  # the per-step closure (the writer's stage inputs)
        out.update(
            cast(
                "dict[str, np.ndarray]",
                closure_members(
                    fields,
                    out,
                    deltat=cast("float", deltat),
                    config_ice_density=rhoi,
                    region=region,
                ),
            )
        )
    return out
