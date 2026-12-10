"""MALI's fixtures for its analysis members, and the fields its records give.

Where each fixture's streams and stats files are, the streams' records merged by instant, the mesh
block, the stored records, and the fields MALI derives from a record that the members read: the
grounded surface mass balance, the layer velocity, the grounding-line edges' flux and its halo, the
grounded-to-floating thickness, and the basal and face melt inputs.
"""

import os
import types
from typing import TYPE_CHECKING, cast

import netCDF4
import numpy as np
import pytest

from jaxmali.parameterizations import extent
from jaxmali.solver.mali import analysis

if TYPE_CHECKING:
    from typing import Any

EPS = float(np.finfo(np.float64).eps)


REFERENCE_DIR = os.environ.get("JAXMALI_REFERENCE_DIR")


RUNS_DIR = os.environ.get("JAXMALI_RUNS_DIR")


_REGIONS = ("production", "hist_08", "AIS_8to30km_r01_20220607.regionMask_ismip6.nc")


_PARTITION = ("production", "hist_08", "graph.info.part.16")


FIXTURES: "dict[str, Any]" = {
    "m1_mali_r2008": dict(
        root=("runs", "perf-2y", "m1_mali_r2008"),
        streams=("output_fullstep_*.nc",),
        first_pre=("ref", "production", "hist_08_mali_r2008", "rst.2008-01-01.nc"),
        records=2,
    ),
    "m2_mali_2000": dict(
        root=("runs", "perf-2y", "m2_mali_2000"),
        streams=("output_fullstep_*.nc", "output_state_*.nc"),
        first_pre=None,
        records=3,
    ),
    "mali_full": dict(
        root=("ref", "production", "hist_08", "output", "mali_full"),
        streams=("output_flux_all_timesteps_*.nc", "output_state_*.nc"),
        first_pre=None,
        records=31,
    ),
}


_STATE_VARS = (
    "deltat",
    "thickness",
    "cellMask",
    "edgeMask",
    "bedTopography",
    "normalVelocity",
    "layerNormalVelocity",
    "uReconstructX",
    "uReconstructY",
    "surfaceSpeed",
    "sfcMassBalApplied",
    "basalMassBalApplied",
    "groundedBasalMassBalApplied",
    "floatingBasalMassBalApplied",
    "calvingThickness",
    "restoreThickness",
    "groundedToFloatingThickness",
    "fluxAcrossGroundingLineOnCells",
)


NOT_MEMBERS = {
    "xtime",
    "deltat",
    "daysSinceStart",
    "simulationStartTime",
    "allowableDtACFL",
    "allowableDtDCFL",
    "albanyVelocityError",
}


def _xtimes(ds: netCDF4.Dataset) -> list:
    return [
        b"".join(row).decode().strip("\x00 ")
        for row in np.asarray(ds.variables["xtime"][:]).astype("S1")
    ]


def fixture_path(spec: tuple) -> str:
    """A fixture's directory, under the runs root or the reference root.

    Args:
        spec: The root's kind (``runs`` or ``ref``) and the path under it.

    Returns:
        The path.
    """
    base = {"runs": RUNS_DIR, "ref": REFERENCE_DIR}[spec[0]]
    return os.path.join(cast("str", base), *spec[1:])


def _instants(paths: list) -> dict:
    """Every instant the streams hold.

    The streams merged: an instant written by two streams carries both's fields, and a field both
    hold must agree bitwise (asserted).

    Args:
        paths: The stream files.

    Returns:
        ``{xtime: {MALI name: array}}``.
    """
    out: dict = {}
    for path in paths:
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_mask(False)
            _merge_one_streams_records(ds, out)
    return out


def _merge_one_streams_records(ds: netCDF4.Dataset, out: dict) -> None:
    """Merge one stream's records into the instants, a field two streams hold asserted equal.

    Args:
        ds: The open stream.
        out: The instants, merged into in place.
    """
    for i, xt in enumerate(_xtimes(ds)):
        rec = out.setdefault(xt, {})
        for name in _STATE_VARS:
            if name in ds.variables:
                a = np.asarray(ds.variables[name][i])
                if name in rec:
                    assert np.array_equal(rec[name], a), f"{xt}: {name} differs by stream"
                rec[name] = a


def _static(path: str) -> dict:
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        out: dict[str, Any] = {
            k: np.asarray(ds.variables[k][:])
            for k in ("areaCell", "dvEdge", "cellsOnEdge", "layerThicknessFractions")
        }
        out["config"] = {k: ds.getncattr(k) for k in ds.ncattrs() if k.startswith("config_")}
    return out


def stats(path: str) -> tuple:
    """A stats file's instants and its variables.

    Args:
        path: The stats file.

    Returns:
        ``(xtimes, values by variable)``, ``xtime`` excluded.
    """
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        vals = {k: np.asarray(v[:]) for k, v in ds.variables.items() if k != "xtime"}
        return _xtimes(ds), vals


def grounded_sfc_mass_bal_applied(
    smb: np.ndarray, pre_mask: np.ndarray, bed: np.ndarray, sea_level: float
) -> np.ndarray:
    """``mpas_li_advection.F:1077-1081`` on the step's pre-step mask.

    Args:
        smb: MALI's ``sfcMassBalApplied``.
        pre_mask: The step's pre-step cell mask.
        bed: The bed topography, per cell.
        sea_level: The sea level (``config_sea_level``).

    Returns:
        ``groundedSfcMassBalApplied``, per cell.
    """
    grounded = analysis.mask_is_grounded_ice_int(pre_mask) == 1
    return np.where(grounded | (bed > sea_level), smb, 0.0)


def _basal_speed(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """``mpas_li_velocity.F:655``: the bottom interface's reconstructed speed.

    Args:
        ux: ``uReconstructX``, per cell and interface.
        uy: ``uReconstructY``, per cell and interface.

    Returns:
        ``basalSpeed``, per cell.
    """
    return np.sqrt(ux[:, -1] ** 2 + uy[:, -1] ** 2)


def layer_normal_velocity(nv_pre: np.ndarray, edge_mask_pre: np.ndarray) -> np.ndarray:
    """``li_layer_normal_velocity`` (``mpas_li_advection.F:1923-1946``).

    The layer midpoints' mean of the step's starting ``normalVelocity`` on dynamic-ice edges, else
    0.

    Args:
        nv_pre: The step's starting ``normalVelocity``, per edge and interface.
        edge_mask_pre: The step's starting edge mask.

    Returns:
        ``layerNormalVelocity``, per edge and layer.
    """
    dyn = (np.asarray(edge_mask_pre) & extent.MASK_DYNAMIC_ICE) == extent.MASK_DYNAMIC_ICE
    return np.where(dyn[:, None], 0.5 * (nv_pre[:, :-1] + nv_pre[:, 1:]), 0.0)


def gl_edge_flux(
    lnv: np.ndarray,
    thickness_pre: np.ndarray,
    frac: np.ndarray,
    coe0: np.ndarray,
    masks: tuple,
) -> np.ndarray:
    """``mpas_li_advection.F:653-685`` (``'fo'``).

    On the grounding-line edges of ``edge_mask``,
    ``GLfluxSign * sum_k lnv(k) * layerThicknessEdge(k)``, the sign +1 when ``cellsOnEdge(1)`` is
    grounded. ``layerThicknessEdge`` is the FO upwind layer thickness of the step's starting
    thickness (``calculate_layerThicknessEdge``, ``mpas_li_time_integration_fe_rk.F:1540-1556``:
    ``VelSign = sign(1, lnv)``, ``max(VelSign * h1, -VelSign * h2)``,
    ``h = layerThicknessFractions * thickness``, ``mpas_li_setup.F:632``).

    Args:
        lnv: ``layerNormalVelocity``, per edge and layer.
        thickness_pre: The step's starting thickness.
        frac: ``layerThicknessFractions``.
        coe0: ``cellsOnEdge``, 0-based, the absent cell at the cell count.
        masks: ``(cell_mask, edge_mask)``.

    Returns:
        The flux on each edge, 0 off the grounding line.
    """
    cell_mask, edge_mask = masks
    c1, c2 = coe0[:, 0], coe0[:, 1]
    lt = thickness_pre[:, None] * frac[None, :]
    lt_pad = np.vstack([lt, np.zeros((1, lt.shape[1]))])  # the 0 (absent) cell
    vel_sign = np.where(lnv >= 0.0, 1.0, -1.0)
    lte = np.maximum(vel_sign * lt_pad[c1], vel_sign * -1.0 * lt_pad[c2])
    gl = analysis.mask_is_grounding_line(edge_mask)
    mask_pad = np.append(np.asarray(cell_mask), 0)  # the absent cell: no ice
    sign = np.where(analysis.mask_is_grounded_ice_int(mask_pad[c1]) == 1, 1.0, -1.0)
    acc = np.zeros(lnv.shape[0])
    for k in range(lnv.shape[1]):
        acc = acc + sign * (lnv[:, k] * lte[:, k])
    return np.where(gl, acc, 0.0)


def the_halo_thickness_and_empty_views(
    cfg: dict, free: np.ndarray, n: int, post: dict, pre: dict
) -> types.SimpleNamespace:
    """A halo cell's thickness at ``:648`` and the empty as-MALI flux and on-cells views.

    Args:
        cfg: The fixture's configuration.
        free: The decomposition-free flux, per edge.
        n: The cell count.
        post: The record.
        pre: The step's starting record.

    Returns:
        ``as_mali``, ``halo``, ``on_cells``, by name.
    """
    dt = float(post["deltat"])
    # A halo cell's thickness at :648: the start's (the advection writes owned cells only) plus
    # the surface mass balance alone — its basal mass balance is 0 there, because every basal
    # source is zeroed and then set on owned cells only, never halo-exchanged
    # (floatingBasalMassBal, mpas_li_iceshelf_melt.F:1368-1372; groundedBasalMassBal and
    # drainedInternalMeltRate, mpas_li_thermal.F:2805-2808), and basalMassBal is formed from
    # them on every cell (mpas_li_advection.F:573-583). The clip is the ablation cap (:1000-1021).
    halo = np.maximum(pre["thickness"] + post["sfcMassBalApplied"] * dt / cfg["rhoi"], 0.0)
    as_mali = np.zeros_like(free)
    on_cells = np.zeros(n)
    return types.SimpleNamespace(as_mali=as_mali, halo=halo, on_cells=on_cells)


def the_owned_gl_edges_and_their_cells(
    cmr: np.ndarray, coe0: np.ndarray, emr: np.ndarray, part: np.ndarray, r: int
) -> types.SimpleNamespace:
    """Rank ``r``'s GL edges, their grounded cells and which of those cells the rank owns.

    Args:
        cmr: Rank ``r``'s cell mask.
        coe0: ``cellsOnEdge``, 0-based, the absent cell at the cell count.
        emr: Rank ``r``'s edge mask.
        part: The owning rank of each cell.
        r: The rank.

    Returns:
        ``gcell``, ``gl``, ``keep``, by name.
    """
    gl = np.flatnonzero(analysis.mask_is_grounding_line(emr))
    c1, c2 = coe0[gl, 0], coe0[gl, 1]
    gcell = np.where(analysis.mask_is_grounded_ice_int(cmr[c1]) == 1, c1, c2)
    keep = part[gcell] == r
    return types.SimpleNamespace(gcell=gcell, gl=gl, keep=keep)


def derived_grounded_to_floating(
    pre_mask: np.ndarray, mask_adv: np.ndarray, h_adv: np.ndarray
) -> np.ndarray:
    """``li_grounded_to_floating`` (``mpas_li_advection.F:2157-2169``).

    Args:
        pre_mask: The step's pre-step cell mask (``cellMaskPrev``).
        mask_adv: The cell mask of ``h_adv``.
        h_adv: The thickness after advection and mass balance, before calving.

    Returns:
        ``groundedToFloatingThickness``, per cell.
    """
    g0 = analysis.mask_is_grounded_ice_int(pre_mask) == 1
    f0 = analysis.mask_is_floating_ice_int(pre_mask) == 1
    g1 = analysis.mask_is_grounded_ice_int(mask_adv) == 1
    f1 = analysis.mask_is_floating_ice_int(mask_adv) == 1
    return np.where(g0 & f1, h_adv, np.where(f0 & g1, -1.0 * h_adv, 0.0))


def the_fixtures_stream_files(name: str) -> types.SimpleNamespace:
    """A fixture's declaration, directory and stream files, sorted.

    Args:
        name: The fixture.

    Returns:
        ``paths``, ``root``, ``spec``, by name.
    """
    import glob

    spec = FIXTURES[name]
    root = fixture_path(spec["root"])
    paths = sorted(p for g in spec["streams"] for p in glob.glob(os.path.join(root, g)))
    return types.SimpleNamespace(paths=paths, root=root, spec=spec)


def the_fixtures_files_mesh_config_and_instants(
    name: str, paths: list, root: str, spec: dict
) -> types.SimpleNamespace:
    """A fixture's stats, regions and partition, mesh block, configuration, instants and bed.

    Args:
        name: The fixture.
        paths: The fixture's stream files.
        root: The fixture's directory.
        spec: The fixture's declaration.

    Returns:
        ``bed``, ``cfg``, ``first_pre``, ``gs_path``, ``instants``, ``part_path``, ``region_masks``,
        ``rs_path``, ``static``, by name.
    """
    gs_path, rs_path = os.path.join(root, "globalStats.nc"), os.path.join(root, "regionalStats.nc")
    regions = os.path.join(REFERENCE_DIR, *_REGIONS[0:]) if REFERENCE_DIR else ""
    part_path = os.path.join(REFERENCE_DIR, *_PARTITION) if REFERENCE_DIR else ""
    first_pre = fixture_path(spec["first_pre"]) if spec["first_pre"] else None
    needed = [gs_path, rs_path, regions, part_path] + ([first_pre] if first_pre else [])
    if not paths or not all(os.path.exists(p) for p in needed):
        pytest.skip(f"{name}: MALI's streams / stats / regions / partition not staged under {root}")

    static = _static(paths[0])
    for p in paths[1:]:
        other = _static(p)
        for k in ("areaCell", "dvEdge", "cellsOnEdge", "layerThicknessFractions"):
            assert np.array_equal(static[k], other[k]), f"{p}: the mesh block differs ({k})"
    raw = static["config"]
    with netCDF4.Dataset(gs_path) as ds:
        attrs = {k: ds.getncattr(k) for k in ds.ncattrs() if k.startswith("config_")}
    cfg = dict(
        rhoi=float(attrs["config_ice_density"]),
        rhow=float(attrs["config_ocean_density"]),
        sea_level=float(attrs["config_sea_level"]),
        dynamic_thickness=float(attrs["config_dynamic_thickness"]),
        SGH=str(attrs["config_SGH"]).upper() in ("YES", "TRUE", ".TRUE."),
        face_melt=str(attrs["config_front_mass_bal_grounded"]),
        advection=str(attrs["config_thickness_advection"]),
        integration=str(attrs["config_time_integration"]),
    )
    assert raw["config_ice_density"] == attrs["config_ice_density"]
    # the derivations below are MALI's for this configuration and no other
    assert cfg["advection"] == "fo" and cfg["integration"] == "forward_euler", cfg
    assert not cfg["SGH"], "the hydrology branch has no fixture here; see the report"

    instants = _instants(paths + ([first_pre] if first_pre else []))
    beds = [v["bedTopography"] for v in instants.values() if "bedTopography" in v]
    assert beds and all(np.array_equal(beds[0], b) for b in beds), "the bed moved"
    bed = beds[0]  # config_uplift_method 'none': MALI writes the same bed every record
    with netCDF4.Dataset(regions) as ds:
        region_masks = np.asarray(ds.variables["regionCellMasks"][:])
    return types.SimpleNamespace(
        bed=bed,
        cfg=cfg,
        first_pre=first_pre,
        gs_path=gs_path,
        instants=instants,
        part_path=part_path,
        region_masks=region_masks,
        rs_path=rs_path,
        static=static,
    )


def the_stats_and_the_restart_instant(
    first_pre: str | None, gs_path: str, paths: list, rs_path: str, spec: dict
) -> types.SimpleNamespace:
    """The mask adjacency, the stats files' instants and values, and the restart's instant.

    Args:
        first_pre: The restart file before the first record, or None for a cold start.
        gs_path: The fixture's globalStats file.
        paths: The fixture's stream files.
        rs_path: The fixture's regionalStats file.
        spec: The fixture's declaration.

    Returns:
        ``adj``, ``gs_times``, ``gs_vals``, ``records``, ``restart_xt``, ``rs_vals``, by name.
    """
    adj = extent.load_mask_adjacency(paths[0])
    gs_times, gs_vals = stats(gs_path)
    rs_times, rs_vals = stats(rs_path)
    assert gs_times == rs_times and len(gs_times) == spec["records"], (gs_times, spec["records"])

    restart_xt = None
    if first_pre:
        with netCDF4.Dataset(first_pre) as ds:
            restart_xt = _xtimes(ds)[0]
    records: list[Any] = []
    return types.SimpleNamespace(
        adj=adj,
        gs_times=gs_times,
        gs_vals=gs_vals,
        records=records,
        restart_xt=restart_xt,
        rs_vals=rs_vals,
    )


def the_records_stored_fields(
    post: dict, region_masks: np.ndarray, static: dict
) -> types.SimpleNamespace:
    """The record's stored fields under MALI's names, with ``basalSpeed`` derived.

    Args:
        post: The record.
        region_masks: The regions' cell masks.
        static: The mesh block.

    Returns:
        ``checks``, ``derived``, ``fields``, by name.
    """
    derived, checks = cast("tuple[dict[Any, Any], dict[Any, Any]]", ({}, {}))
    fields = {
        "cellMask": post["cellMask"],
        "thickness": post["thickness"],
        "bedTopography": post["bedTopography"],
        "areaCell": static["areaCell"],
        "dvEdge": static["dvEdge"],
        "cellsOnEdge": static["cellsOnEdge"],
        "regionCellMasks": region_masks,
    }
    for k in (
        "surfaceSpeed",
        "sfcMassBalApplied",
        "groundedBasalMassBalApplied",
        "floatingBasalMassBalApplied",
        "calvingThickness",
        "groundedToFloatingThickness",
        "edgeMask",
        "normalVelocity",
    ):
        if k in post:
            fields[k] = post[k]
    if "uReconstructX" in post:
        fields["basalSpeed"] = _basal_speed(post["uReconstructX"], post["uReconstructY"])
        derived["basalSpeed"] = "mpas_li_velocity.F:655 on uReconstructX/Y"
    return types.SimpleNamespace(checks=checks, derived=derived, fields=fields)


def the_steps_deltat_asserted(gs_vals: dict, i: int, post: dict, xt: str) -> object:
    """The step's ``deltat``, asserted equal to the globalStats one.

    Args:
        gs_vals: The globalStats values, by variable.
        i: The record's index.
        post: The record.
        xt: The record's xtime.

    Returns:
        ``fields_dt``.
    """
    dt = float(post["deltat"])
    assert dt == float(gs_vals["deltat"][i]), (xt, dt, gs_vals["deltat"][i])
    fields_dt = dt
    return fields_dt


def form_the_basal_and_face_melt_inputs(
    cfg: dict, checks: dict, derived: dict, fields: dict, post: dict
) -> None:
    """Form ``faceMeltingThickness`` and ``basalMassBalApplied``, checking the stored split.

    Args:
        cfg: The fixture's configuration.
        checks: The record's checks.
        derived: The record's derived inputs, by name.
        fields: The record's fields, by MALI name.
        post: The record.
    """
    if cfg["face_melt"] == "none":
        fields["faceMeltingThickness"] = np.zeros_like(post["thickness"])
        derived["faceMeltingThickness"] = "0: config_front_mass_bal_grounded 'none'"
    g, f = post.get("groundedBasalMassBalApplied"), post.get("floatingBasalMassBalApplied")
    if "basalMassBalApplied" in post:
        fields["basalMassBalApplied"] = post["basalMassBalApplied"]
        if g is not None and f is not None:
            checks["basalMassBalApplied == grounded + floating"] = int(
                np.sum(post["basalMassBalApplied"] != g + f)
            )
    elif g is not None and f is not None:
        fields["basalMassBalApplied"] = g + f
        derived["basalMassBalApplied"] = "grounded + floating (advection.F:1083-1095)"


def member_scalars(cfg: dict) -> dict:
    """The members' scalar options, by MALI's names, from the fixture's configuration.

    Args:
        cfg: The fixture's configuration.

    Returns:
        The ice and ocean densities, the sea level and ``config_SGH``.
    """
    return dict(
        config_ice_density=cfg["rhoi"],
        config_ocean_density=cfg["rhow"],
        config_sea_level=cfg["sea_level"],
        config_SGH=cfg["SGH"],
    )
