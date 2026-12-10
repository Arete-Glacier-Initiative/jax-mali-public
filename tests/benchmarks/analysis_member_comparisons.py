"""Our analysis members against MALI's stats files, record by record, with their bounds.

Each fixture's records with the masks and grounding-line flux they derive, MALI's globalStats and
regionalStats values, and ours from the shipping module or one seeded with an injected defect,
compared per member under the bound its kind allows (a sum's rounding, a quotient's propagated
rounding, an extremum's or a registry default's exact zero); and each fixture's run, banked as an
artifact.
"""

import json
import os
import types
from typing import TYPE_CHECKING, cast

import numpy as np
from analysis_member_records import (
    EPS,
    NOT_MEMBERS,
    derived_grounded_to_floating,
    form_the_basal_and_face_melt_inputs,
    gl_edge_flux,
    grounded_sfc_mass_bal_applied,
    layer_normal_velocity,
    member_scalars,
    the_fixtures_files_mesh_config_and_instants,
    the_fixtures_stream_files,
    the_halo_thickness_and_empty_views,
    the_owned_gl_edges_and_their_cells,
    the_records_stored_fields,
    the_stats_and_the_restart_instant,
    the_steps_deltat_asserted,
)

from jaxmali.parameterizations import extent
from jaxmali.runtime.records import artifacts_dir
from jaxmali.solver.mali import analysis

if TYPE_CHECKING:
    from typing import Any


def _masks(adj: extent.MaskAdjacency, thickness: np.ndarray, bed: np.ndarray, cfg: dict) -> tuple:
    """MALI's ``li_calculate_mask``, through our transcription (``extent.mali_masks``).

    This row asserts the transcription's cell and edge bits against MALI's stored masks before it
    uses them.

    Args:
        adj: The mesh's mask adjacency.
        thickness: The thickness, per cell.
        bed: The bed topography, per cell.
        cfg: The fixture's densities, sea level and dynamic thickness.

    Returns:
        ``(cell mask, edge mask)``.
    """
    cm, _vm, em = extent.mali_masks(
        adj,
        thickness,
        bed,
        rho_ice=cfg["rhoi"],
        rho_ocean=cfg["rhow"],
        sea_level=cfg["sea_level"],
        dynamic_thickness=cfg["dynamic_thickness"],
    )
    return np.asarray(cm), np.asarray(em)


def _flux_across_grounding_line(
    adj: extent.MaskAdjacency,
    step: tuple,
    h_adv: np.ndarray,
    fixture: tuple,
    part: np.ndarray,
) -> tuple:
    """The step's ``fluxAcrossGroundingLine``, decomposition-free and as MALI's run holds it.

    Decomposition-free, every cell's mask is from ``H_adv``; as MALI's np-16 run holds it, each edge
    is on the rank owning its first cell (``mpas_block_decomp.F:329-342``), whose halo cells carry
    ``H_pre + sfcMassBalApplied * deltat / rhoi`` at ``mpas_li_advection.F:648``.

    Args:
        adj: The mesh's mask adjacency.
        step: ``(pre, post)``.
        h_adv: The thickness after advection and mass balance, before calving.
        fixture: ``(static, cfg)``.
        part: The owning rank of each cell (``graph.info.part.16``).

    Returns:
        ``(as_mali, decomposition_free, on_cells, lnv)``: ``on_cells`` is MALI's
        ``fluxAcrossGroundingLineOnCells`` (``:683``: each GL edge's flux over the grounded cell's
        thickness, times ``rhoi``, accumulated on the rank that owns that cell, in its view), the
        derivation's own check against the field MALI stores.
    """
    pre, post = step
    static, cfg = fixture
    step0 = _the_starting_bed_and_layer_velocity(adj, cfg, h_adv, post, pre)
    geo = _the_edges_cells_layers_and_advected_masks(adj, cfg, h_adv, static, step0)
    free = gl_edge_flux(step0.lnv, pre["thickness"], geo.frac, geo.coe0, (geo.cm, geo.em))
    owner = part[np.where(geo.coe0[:, 0] < step0.n, geo.coe0[:, 0], geo.coe0[:, 1])]
    views = the_halo_thickness_and_empty_views(cfg, free, step0.n, post, pre)
    for r in range(int(part.max()) + 1):
        h_r = np.where(part == r, h_adv, views.halo)
        cmr, emr = _masks(adj, h_r, step0.bed, cfg)
        fr = gl_edge_flux(step0.lnv, pre["thickness"], geo.frac, geo.coe0, (cmr, emr))
        mine = owner == r
        views.as_mali[mine] = fr[mine]
        owned_gl = the_owned_gl_edges_and_their_cells(cmr, geo.coe0, emr, part, r)
        np.add.at(
            views.on_cells,
            owned_gl.gcell[owned_gl.keep],
            fr[owned_gl.gl][owned_gl.keep] / h_r[owned_gl.gcell[owned_gl.keep]] * cfg["rhoi"],
        )
    return views.as_mali, free, views.on_cells, step0.lnv


def _the_edges_cells_layers_and_advected_masks(
    adj: extent.MaskAdjacency,
    cfg: dict,
    h_adv: np.ndarray,
    static: dict,
    step0: types.SimpleNamespace,
) -> types.SimpleNamespace:
    """The edges' cells (0-based), the layer fractions and the masks of ``H_adv``.

    Args:
        adj: The mesh's mask adjacency.
        cfg: The fixture's configuration.
        h_adv: The thickness after advection and mass balance, before calving.
        static: The fixture's mesh block.
        step0: The bed, the cell count and the step's starting layer velocity.

    Returns:
        ``cm``, ``coe0``, ``em``, ``frac``, by name.
    """
    coe0 = static["cellsOnEdge"].astype(np.int64) - 1
    coe0 = np.where(coe0 < 0, step0.n, coe0)
    frac = static["layerThicknessFractions"]
    cm, em = _masks(adj, h_adv, step0.bed, cfg)
    return types.SimpleNamespace(cm=cm, coe0=coe0, em=em, frac=frac)


def _the_starting_bed_and_layer_velocity(
    adj: extent.MaskAdjacency, cfg: dict, h_adv: np.ndarray, post: dict, pre: dict
) -> types.SimpleNamespace:
    """The bed, the cell count and the step's ``layerNormalVelocity`` on the starting mask.

    Args:
        adj: The mesh's mask adjacency.
        cfg: The fixture's configuration.
        h_adv: The thickness after advection and mass balance, before calving.
        post: The record.
        pre: The step's starting record.

    Returns:
        ``bed``, ``lnv``, ``n``, by name.
    """
    bed = post["bedTopography"]
    n = len(h_adv)
    _, em_pre = _masks(adj, pre["thickness"], bed, cfg)
    lnv = layer_normal_velocity(pre["normalVelocity"], em_pre)
    return types.SimpleNamespace(bed=bed, lnv=lnv, n=n)


def fixture_records(name: str) -> dict:
    """Every record of a fixture.

    The MALI-named fields (stored and derived), MALI's values, and which inputs were derived or are
    missing.

    Args:
        name: The fixture, a key of `FIXTURES`.

    Returns:
        The records and the fixture's configuration, by name.
    """
    stream_files = the_fixtures_stream_files(name)
    fxin = the_fixtures_files_mesh_config_and_instants(
        name, stream_files.paths, stream_files.root, stream_files.spec
    )
    part = np.loadtxt(fxin.part_path, dtype=np.int64)
    stats_in = the_stats_and_the_restart_instant(
        fxin.first_pre, fxin.gs_path, stream_files.paths, fxin.rs_path, stream_files.spec
    )
    for i, xt in enumerate(stats_in.gs_times):
        post = dict(fxin.instants[xt])
        post.setdefault("bedTopography", fxin.bed)
        startup = i == 0 and fxin.first_pre is None
        pre = None
        if not startup:
            pre = dict(fxin.instants[stats_in.gs_times[i - 1] if i > 0 else stats_in.restart_xt])
        recf = the_records_stored_fields(post, fxin.region_masks, fxin.static)
        _add_the_records_edge_mask(fxin, post, recf, stats_in)
        if not startup:
            fields_dt = the_steps_deltat_asserted(stats_in.gs_vals, i, post, xt)
            form_the_basal_and_face_melt_inputs(
                fxin.cfg, recf.checks, recf.derived, recf.fields, post
            )
            h_adv = _add_the_advection_fields_and_checks(
                fxin, post, cast("dict[Any, Any]", pre), recf, stats_in
            )
            if (
                "normalVelocity" in cast("dict[Any, Any]", pre)
                and "basalMassBalApplied" in recf.fields
            ):
                as_mali, free, on_cells, lnv = _flux_across_grounding_line(
                    stats_in.adj,
                    (pre, {**post, "basalMassBalApplied": recf.fields["basalMassBalApplied"]}),
                    h_adv,
                    (fxin.static, fxin.cfg),
                    part,
                )
                recf.fields["fluxAcrossGroundingLine"] = as_mali
                recf.derived["fluxAcrossGroundingLine"] = (
                    "advection.F:653-685 on the edge owner's mask (np 16, graph.info.part.16)"
                )
                recf.derived["_gl_free"] = free
                recf.derived["_gl_edges_decomposition_decides"] = int(np.sum(as_mali != free))
                _check_the_layer_velocity_and_flux_on_cells(recf.checks, lnv, on_cells, post)
        else:
            fields_dt = None
        # MALI's stored masks, against our transcription of li_calculate_mask
        _check_the_recomputed_masks_against_malis(
            stats_in.adj, fxin.bed, fxin.cfg, recf.checks, post
        )
        stats_in.records.append(
            dict(
                xtime=xt,
                startup=startup,
                fields=recf.fields,
                deltat=fields_dt,
                derived=recf.derived,
                checks=recf.checks,
                mali_global={
                    k: float(v[i]) for k, v in stats_in.gs_vals.items() if k not in NOT_MEMBERS
                },
                mali_regional={
                    k: np.asarray(v[i]) for k, v in stats_in.rs_vals.items() if k not in NOT_MEMBERS
                },
            )
        )
    return dict(records=stats_in.records, cfg=fxin.cfg)


def _add_the_records_edge_mask(
    fxin: types.SimpleNamespace,
    post: dict,
    recf: types.SimpleNamespace,
    stats_in: types.SimpleNamespace,
) -> None:
    """Add the record's edge mask from its thickness, where it stores velocity but no mask.

    Args:
        fxin: The fixture's files, mesh block, configuration, instants and bed.
        post: The record.
        recf: The record's stored, derived and checked fields, added to in place.
        stats_in: The mask adjacency, the stats files' instants and values, and the restart's
            instant.
    """
    if "edgeMask" not in post and "normalVelocity" in post:
        _, em = _masks(stats_in.adj, post["thickness"], fxin.bed, fxin.cfg)
        recf.fields["edgeMask"] = em
        recf.derived["edgeMask"] = "li_calculate_mask on the record's thickness"


def _add_the_advection_fields_and_checks(
    fxin: types.SimpleNamespace,
    post: dict,
    pre: dict,
    recf: types.SimpleNamespace,
    stats_in: types.SimpleNamespace,
) -> np.ndarray:
    """Add the record's grounded SMB and grounded-to-floating fields, and their checks.

    Args:
        fxin: The fixture's files, mesh block, configuration, instants and bed.
        post: The record.
        pre: The step's starting record.
        recf: The record's stored, derived and checked fields, added to in place.
        stats_in: The mask adjacency, the stats files' instants and values, and the restart's
            instant.

    Returns:
        The thickness after advection and mass balance, before calving.
    """
    if "sfcMassBalApplied" in post:
        recf.fields["groundedSfcMassBalApplied"] = grounded_sfc_mass_bal_applied(
            post["sfcMassBalApplied"], pre["cellMask"], fxin.bed, fxin.cfg["sea_level"]
        )
        recf.derived["groundedSfcMassBalApplied"] = "advection.F:1077-1081, the PRE-step mask"
        recf.derived["_gsmb_post_mask"] = grounded_sfc_mass_bal_applied(
            post["sfcMassBalApplied"], post["cellMask"], fxin.bed, fxin.cfg["sea_level"]
        )
    h_adv = post["thickness"] + post["calvingThickness"]
    if "restoreThickness" in post:
        recf.checks["restoreThickness nonzero cells"] = int(np.sum(post["restoreThickness"] != 0))
    cm_adv, _ = _masks(stats_in.adj, h_adv, fxin.bed, fxin.cfg)
    g2f = derived_grounded_to_floating(pre["cellMask"], cm_adv, h_adv)
    if "groundedToFloatingThickness" in post:
        recf.checks["groundedToFloatingThickness derived != stored cells"] = int(
            np.sum(g2f != post["groundedToFloatingThickness"])
        )
    else:
        recf.fields["groundedToFloatingThickness"] = g2f
        recf.derived["groundedToFloatingThickness"] = (
            "advection.F:2157-2169 on (pre mask, mask(H + calvingThickness))"
        )
    return h_adv


def _check_the_layer_velocity_and_flux_on_cells(
    checks: dict, lnv: np.ndarray, on_cells: np.ndarray, post: dict
) -> None:
    """Check the derived layer velocity and flux on cells against MALI's stored fields.

    Args:
        checks: The record's checks.
        lnv: The derived ``layerNormalVelocity``.
        on_cells: The derived ``fluxAcrossGroundingLineOnCells``.
        post: The record.
    """
    if "layerNormalVelocity" in post:
        checks["layerNormalVelocity derived != stored entries"] = int(
            np.sum(lnv != post["layerNormalVelocity"])
        )
    if "fluxAcrossGroundingLineOnCells" in post:
        stored = post["fluxAcrossGroundingLineOnCells"]
        checks["fluxAcrossGroundingLineOnCells max rel diff"] = float(
            np.abs(on_cells - stored).max() / max(np.abs(stored).max(), 1e-300)
        )
        checks["fluxAcrossGroundingLineOnCells nonzero cells differing"] = int(
            np.sum((on_cells != 0.0) != (stored != 0.0))
        )


def _check_the_recomputed_masks_against_malis(
    adj: extent.MaskAdjacency, bed: np.ndarray, cfg: dict, checks: dict, post: dict
) -> None:
    """Check the recomputed cell bits and GL edge bits against MALI's stored masks.

    Args:
        adj: The mesh's mask adjacency.
        bed: The bed topography, per cell.
        cfg: The fixture's configuration.
        checks: The record's checks.
        post: The record.
    """
    cm_rec, em_rec = _masks(adj, post["thickness"], bed, cfg)
    bits = extent.MASK_ICE | extent.MASK_FLOATING | extent.MASK_DYNAMIC_ICE
    checks["cellMask bits differing (recomputed vs MALI)"] = int(
        np.sum((cm_rec & bits) != (post["cellMask"] & bits))
    )
    if "edgeMask" in post:
        checks["edgeMask GL bits differing (recomputed vs MALI)"] = int(
            np.sum(
                analysis.mask_is_grounding_line(em_rec)
                != analysis.mask_is_grounding_line(post["edgeMask"])
            )
        )


def global_compare(mod: types.ModuleType, rec: dict, cfg: dict) -> dict:
    """Per formed global member: ours, MALI's, the bound, the kind.

    Args:
        mod: The analysis module, shipping or seeded.
        rec: The record.
        cfg: The fixture's configuration.

    Returns:
        Per member: ours, MALI's, the bound and the kind, by name.
    """
    kw = member_scalars(cfg)
    ours = mod.global_stats(rec["fields"], deltat=rec["deltat"], **kw)
    terms = mod.global_stats_terms(rec["fields"], deltat=rec["deltat"], **kw)
    bound = {k: t.size * EPS * float(np.abs(t).sum()) for k, t in terms.items()}
    out = {}
    for member, value in ours.items():
        mali = rec["mali_global"][member]
        if member in bound:
            kind, b = "sum", bound[member]
        elif member in mod.GLOBAL_HYDRO_MEMBERS:
            kind, b = "registry default", 0.0
        elif any(member == q[0] for q in mod.GLOBAL_QUOTIENTS):
            _, num, den = next(q for q in mod.GLOBAL_QUOTIENTS if q[0] == member)
            kind, b = (
                "quotient",
                _quotient_bound((value, mali), (ours, bound), (num, den), member, cfg),
            )
        else:
            kind, b = "extremum", 0.0
        out[member] = dict(ours=value, mali=mali, bound=b, kind=kind)
    return out


def _quotient_bound(values: tuple, ours: tuple, quotient: tuple, member: str, cfg: dict) -> float:
    """First-order propagation of the operands' bounds through ``[-1 *] num / den [/ rhoi]``.

    The bound adds the operations' own rounding (three).

    Args:
        values: ``(value, mali)``.
        ours: ``(vals, bounds)``.
        quotient: ``(num, den)``.
        member: The quotient's member.
        cfg: The fixture's configuration.

    Returns:
        The quotient's bound; 0 when the denominator is 0.
    """
    value, mali = values
    vals, bounds = ours
    num, den = quotient
    d = abs(vals[den])
    if not d > 0.0:
        return 0.0
    scale = (
        1.0 if member.endswith("IceThicknessMean") or member == "iceThicknessMean" else cfg["rhoi"]
    )
    q = max(abs(value), abs(mali))
    return bounds[num] / d / scale + q * bounds[den] / d + 3.0 * EPS * q


def regional_compare(mod: types.ModuleType, rec: dict, cfg: dict) -> dict:
    """Per formed regional member: ours, MALI's, the bound, the kind, per region.

    Args:
        mod: The analysis module, shipping or seeded.
        rec: The record.
        cfg: The fixture's configuration.

    Returns:
        Per member: ours, MALI's, the bound and the kind, by name.
    """
    kw = member_scalars(cfg)
    ours = mod.regional_stats(rec["fields"], deltat=rec["deltat"], **kw)
    terms = mod.regional_stats_terms(rec["fields"], deltat=rec["deltat"], **kw)
    bound = {k: m.sum(axis=1) * EPS * (m @ np.abs(t)) for k, (t, m) in terms.items()}
    out = {}
    for member, value in ours.items():
        mali = rec["mali_regional"][member]
        if member in bound:
            kind, b = "sum", bound[member]
        elif member in mod.REGIONAL_HYDRO_MEMBERS:
            kind, b = "registry default", np.zeros_like(value)
        elif any(member == q[0] for q in mod.REGIONAL_QUOTIENTS):
            _, num, den = next(q for q in mod.REGIONAL_QUOTIENTS if q[0] == member)
            b = np.array(
                [
                    _quotient_bound(
                        (value[j], mali[j]),
                        (
                            {num: ours[num][j], den: ours[den][j]},
                            {num: bound[num][j], den: bound[den][j]},
                        ),
                        (num, den),
                        member,
                        cfg,
                    )
                    for j in range(len(value))
                ]
            )
            kind = "quotient"
        else:
            kind, b = "extremum", np.zeros_like(value)
        out[member] = dict(ours=value, mali=mali, bound=b, kind=kind)
    return out


def bound_excess(row: dict) -> float:
    """``max |ours - MALI| / bound`` (an exact quantity reads 0 or inf).

    Args:
        row: A member's comparison: ours, MALI's and the bound.

    Returns:
        The largest ratio.
    """
    diff = np.abs(np.asarray(row["ours"], dtype=float) - np.asarray(row["mali"], dtype=float))
    b = np.asarray(row["bound"], dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(diff == 0.0, 0.0, diff / b)
    return float(np.max(r))


def members_artifacts_dir() -> str:
    """The directory the rows bank their records in, made if absent.

    Returns:
        The path.
    """
    d = os.path.join(
        artifacts_dir(),
        "analysis_members_vs_mali",
    )
    os.makedirs(d, exist_ok=True)
    return d


def _jsonable(x: object) -> object:
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


_RUNS: dict = {}


def run_fixture(fixture: str) -> dict:
    """Compare every record of ``fixture`` and bank the evidence before any assert.

    Once per process: the fixture rows and the coverage row share it.

    Args:
        fixture: The fixture, a key of `FIXTURES`.

    Returns:
        The report and the misses, by name.
    """
    if fixture in _RUNS:
        return _RUNS[fixture]
    fx = fixture_records(fixture)
    cfg = fx["cfg"]
    every_g, every_r = ALL_GLOBAL, ALL_REGIONAL
    report, arrays, misses = cast("tuple[list[Any], dict[Any, Any], list[Any]]", ([], {}, []))
    for i, rec in enumerate(fx["records"]):
        g = global_compare(analysis, rec, cfg)
        r = regional_compare(analysis, rec, cfg)
        entry = dict(
            record=i,
            xtime=rec["xtime"],
            startup=rec["startup"],
            derived={k: v for k, v in rec["derived"].items() if not k.startswith("_")},
            gl_edges_the_decomposition_decides=rec["derived"].get(
                "_gl_edges_decomposition_decides"
            ),
            checks=rec["checks"],
            mali_global_members=sorted(rec["mali_global"]),
            mali_regional_members=sorted(rec["mali_regional"]),
            unformed_global=sorted(every_g - set(g)),
            unformed_regional=sorted(every_r - set(r)),
            global_={k: {kk: _jsonable(vv) for kk, vv in v.items()} for k, v in g.items()},
            regional={k: {kk: _jsonable(vv) for kk, vv in v.items()} for k, v in r.items()},
            excess={},
        )
        for member, row in list(g.items()) + list(r.items()):
            x = bound_excess(row)
            entry["excess"][member] = x
            if not x <= 1.0:
                misses.append((rec["xtime"], member, x))
        _add_the_decomposition_free_rows(arrays, cfg, entry, i, rec)
        report.append(entry)
    out = members_artifacts_dir()
    with open(os.path.join(out, f"{fixture}.json"), "w") as fh:
        json.dump(
            dict(fixture=fixture, cfg=cfg, eps=EPS, records=report, misses=misses), fh, indent=1
        )
    np.savez_compressed(os.path.join(out, f"{fixture}_derived.npz"), **arrays)
    _RUNS[fixture] = dict(report=report, misses=misses)
    return _RUNS[fixture]


def _add_the_decomposition_free_rows(
    arrays: dict, cfg: dict, entry: dict, i: int, rec: dict
) -> None:
    """Add the decomposition-free flux and post-step-mask SMB rows, and their arrays to bank.

    Args:
        arrays: The derived arrays banked beside the report.
        cfg: The fixture's configuration.
        entry: The record's report entry.
        i: The record's index.
        rec: The record.
    """
    if "_gl_free" in rec["derived"]:
        free = rec["derived"]["_gl_free"]
        t = free * rec["fields"]["dvEdge"] * analysis.SCYR * cfg["rhoi"]
        entry["groundingLineFlux_decomposition_free"] = dict(
            ours=float(t.sum()),
            mali=rec["mali_global"]["groundingLineFlux"],
            bound=t.size * EPS * float(np.abs(t).sum()),
        )
        gl = np.flatnonzero((rec["fields"]["fluxAcrossGroundingLine"] != 0.0) | (free != 0.0))
        arrays[f"r{i:02d}_gl_edges"] = gl
        arrays[f"r{i:02d}_gl_flux_as_mali"] = rec["fields"]["fluxAcrossGroundingLine"][gl]
        arrays[f"r{i:02d}_gl_flux_decomposition_free"] = free[gl]
    if "_gsmb_post_mask" in rec["derived"]:
        t = rec["fields"]["areaCell"] * rec["derived"]["_gsmb_post_mask"] * analysis.SCYR
        entry["totalGroundedSfcMassBal_post_step_mask"] = dict(
            ours=float(t.sum()),
            mali=rec["mali_global"]["totalGroundedSfcMassBal"],
            bound=t.size * EPS * float(np.abs(t).sum()),
        )
    if "groundedToFloatingThickness" in rec["derived"]:
        g2f = rec["fields"]["groundedToFloatingThickness"]
        nz = np.flatnonzero(g2f)
        arrays[f"r{i:02d}_g2f_cells"], arrays[f"r{i:02d}_g2f"] = nz, g2f[nz]


ALL_GLOBAL = set(analysis.GLOBAL_STATS_INPUTS) | set(analysis.GLOBAL_HYDRO_MEMBERS)


ALL_REGIONAL = set(analysis.REGIONAL_STATS_INPUTS) | set(analysis.REGIONAL_HYDRO_MEMBERS)


INJECTIONS = (
    (
        "a wrong mask bit: the floating test reads the margin bit (8)",
        "return (np.asarray(mask) & MASK_FLOATING) // MASK_FLOATING",
        "return (np.asarray(mask) & 8) // 8",
        ("floatingIceArea", "groundedIceArea", "volumeAboveFloatation", "regionalFloatingIceArea"),
    ),
    (
        "a dropped scyr on the surface mass balance",
        'out["totalSfcMassBal"] = a * _f64(fields, "sfcMassBalApplied") * SCYR',
        'out["totalSfcMassBal"] = a * _f64(fields, "sfcMassBalApplied")',
        ("totalSfcMassBal", "avgNetAccumulation", "regionalSumSfcMassBal"),
    ),
    (
        "the regional grounding-line flux's upwind cell swapped",
        "upwind = np.where(top > 0.0, coe[:, 0], coe[:, 1])",
        "upwind = np.where(top > 0.0, coe[:, 1], coe[:, 0])",
        ("regionalSumGroundingLineFlux",),
    ),
)
