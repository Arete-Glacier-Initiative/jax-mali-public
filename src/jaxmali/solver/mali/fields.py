"""MALI's output variables from a run's records: the field providers.

Adapter work (output layout and its transpose): every variable an output stream of the case
declares, by MALI's name, in MALI's units and layout, from one record of the run: the state the
record is written at, the step's books (``ModelState.diagnostics``), the velocity MALI solves on
that state, the case's time-invariant inputs. The physics is not computed here: the masks are
``parameterizations.extent``'s, the edge projection ``mesh.fem``'s, the books the processes'; what
this module does is MALI's naming, units, layout and the arithmetic MALI's own output fields are
formed with, each citing the MALI line (MALI ``fab1754df31``) that forms it. A declared variable
with no provider is refused (:func:`check_providers`) before a run starts; it is never written
empty.

The record MALI writes at a step's end (``fe_rk.F:554-640``): the state after the step's calving and
restore, the step's books, and the velocity MALI solves on that final state, which inside our run is
the next step's head (``Model.closing_solve`` after the last). The startup record is MALI's
post-``li_calve_ice`` state with the startup solve's velocity (``Model.startup_state``), its books
the init removals, its ``deltat`` the namelist's ``config_dt`` (as MALI's own startup record carries
it, with ``allowableDtACFL`` 0).
"""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, Callable

import numpy as np

from jaxmali.solver.mali.providers import (
    CARRIED_IF,
    INPUT_CARRIED,
    SCYR,
    Record,
    Statics,
    acfl_field,
    albany_error,
    basal_temperature_field,
    basal_water_field,
    beta_solve_field,
    bmb_applied,
    book,
    calving_field,
    calving_threshold,
    calving_velocity,
    case_inputs,
    cell_proc_id_field,
    closure_budget,
    damage_max_field,
    days,
    dcfl_field,
    deltat_field,
    dhdt,
    evolved_field,
    face_melt_field,
    floating_bmb_law,
    in_force_field,
    input_readers,
    lower_field,
    mask_bits,
    mask_floating,
    mask_grounded,
    on_file_edges,
    run_origin,
    sim_start,
    smb_applied,
    solve_field,
    surface_temperature_field,
    temperature_field,
    tf_draft_field,
    thickness_field,
    upper_field,
    von_mises,
    xtime_field,
)

if TYPE_CHECKING:
    from jaxmali.core.config import Config

#: MALI's ``scyr`` (``mpas_li_constants.F``): the noleap year the model's time axis is in.


def masks(st: Statics, h: np.ndarray, rec: Record, key: str) -> tuple:
    """MALI's cell, vertex and edge masks at a thickness, cached per record.

    The masks are ``mpas_li_mask.F``'s, as ``extent.mali_masks`` forms them.

    Args:
        st: The case's statics.
        h: The thickness the masks are formed at [m].
        rec: The record whose cache holds them.
        key: The cache key: which of the record's thicknesses ``h`` is.

    Returns:
        ``(cellMask, vertexMask, edgeMask)``.
    """
    if key not in rec.cache:
        import jax.numpy as jnp

        from jaxmali.parameterizations.extent import mali_masks

        c = st.config
        cm, vm, em = mali_masks(
            st.mask_adjacency,
            jnp.asarray(h),
            jnp.asarray(st.bed),
            rho_ice=c.rho_ice,
            rho_ocean=c.rho_ocean,
            sea_level=c.sea_level,
            dynamic_thickness=c.dynamic_thickness,
            initial_extent=jnp.asarray(st.initial_extent),
            fed_tip=c.fed_tip_rule == "ceiling",
        )
        rec.cache[key] = (np.asarray(cm), np.asarray(vm), np.asarray(em))
    return rec.cache[key]


def closure_inputs(st: Statics, rec: Record) -> dict:
    """The stage inputs of ``analysis.closure_members``: each stage's thickness and cell mask.

    The stages are the step's start (the previous record), before continuity (the face-melted
    column) and after it (before calving), as the forward books them. At startup the one stage is
    the state as read, before ``li_calve_ice`` at dt = 0 (``mpas_li_core.F:819-843``), so the
    record's closure members are the init removals' class changes.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        ``thickness<stage>`` and ``cellMask<stage>`` for the stages ``StepStart``,
        ``BeforeContinuity`` and ``AfterContinuity``.

    Raises:
        KeyError: Where a step's record carries no previous thickness.
    """
    if rec.startup or "thicknessAfterContinuity" not in (rec.books or {}):
        h0 = (
            rec.solved_H
            if rec.solved_H is not None
            else thickness_field(st, rec) + calving_field(st, rec)
        )
        h0 = np.asarray(h0, np.float64)
        cm0 = masks(st, h0, rec, "pre_calving")[0]
        stages = ((h0, cm0), (h0, cm0), (h0, cm0))
    else:
        if rec.prev_H is None:
            raise KeyError("the record carries no previous thickness: the step's start")
        h_start = np.asarray(rec.prev_H, np.float64)
        h_after = book(rec, "thicknessAfterContinuity")
        stages = (
            (h_start, masks(st, h_start, rec, "step_start")[0]),
            (book(rec, "thicknessBeforeContinuity"), _prev_mask(st, rec)),
            (h_after, masks(st, h_after, rec, "after")[0]),
        )
    out = {}
    for (h, cm), name in zip(stages, ("StepStart", "BeforeContinuity", "AfterContinuity")):
        out[f"thickness{name}"] = h
        out[f"cellMask{name}"] = cm
    return out


def _vel(rec: Record) -> np.ndarray:
    if rec.u_cells is None:
        raise KeyError("the record carries no velocity (MALI's solve on its state)")
    return np.asarray(rec.u_cells, np.float64) / SCYR  # m/s, MALI's


# ---- the providers, by MALI variable ------------------------------------------------------------


def _bed(st: Statics, rec: Record) -> np.ndarray:
    return np.asarray(st.bed, np.float64)


def _cell_mask(st: Statics, rec: Record) -> np.ndarray:
    return masks(st, rec.state["H"], rec, "end")[0].astype(np.int32)


def _vertex_mask(st: Statics, rec: Record) -> np.ndarray:
    return masks(st, rec.state["H"], rec, "end")[1].astype(np.int32)


def _ux(st: Statics, rec: Record) -> np.ndarray:
    return _vel(rec)[..., 0]


def _uy(st: Statics, rec: Record) -> np.ndarray:
    return _vel(rec)[..., 1]


def _surface_speed(st: Statics, rec: Record) -> np.ndarray:
    # `mpas_li_velocity.F`: sqrt(uReconstructX(1)**2 + uReconstructY(1)**2), the top interface
    u = _vel(rec)
    return np.sqrt(u[:, 0, 0] ** 2 + u[:, 0, 1] ** 2)


def basal_speed(st: Statics, rec: Record) -> np.ndarray:
    """MALI's basalSpeed: the bottom interface's speed (``mpas_li_velocity.F``).

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The speed per cell [m/s].
    """
    u = _vel(rec)
    return np.sqrt(u[:, -1, 0] ** 2 + u[:, -1, 1] ** 2)


def _velmean(component: int) -> Callable[[Statics, Record], np.ndarray]:
    def f(st: Statics, rec: Record) -> np.ndarray:
        from jaxmali.solver.mali.output import sigma_depth_average

        return sigma_depth_average(_vel(rec)[..., component], st.layer_fractions)

    return f


def _normal_velocity(st: Statics, rec: Record) -> np.ndarray:
    # MALI's normalVelocity is P·uReconstruct (`mesh.fem.apply_edge_projection`'s fidelity
    # statement), (nEdges, nVertInterfaces), m/s, zeroed on every edge that is not dynamic ice right
    # after the solve (`mpas_li_velocity_external.F:659`) and then on every uphill dynamic-margin
    # edge, `li_velocity_solve`'s quality control (`mpas_li_velocity.F:545-558`): the field the
    # record carries is the cleaned one, as the backend's transport velocity is (`head.py`'s keep)
    import jax.numpy as jnp

    from jaxmali.mesh.fem import apply_edge_projection
    from jaxmali.parameterizations.extent import MASK_DYNAMIC_ICE, uphill_margin_edges

    u = _vel(rec)
    nv = np.asarray(apply_edge_projection(st.edge_projection, u[..., 0], u[..., 1]))
    # the masks and surface of the state the solve ran on (the startup record's: the state as read)
    h = rec.state["H"] if rec.solved_H is None else rec.solved_H
    cm, _vm, em = masks(st, h, rec, "end" if rec.solved_H is None else "solved")
    c = st.config
    uphill = np.asarray(
        uphill_margin_edges(
            st.mask_adjacency,
            jnp.asarray(h),
            jnp.asarray(st.bed),
            jnp.asarray(cm),
            jnp.asarray(em),
            rho_ice=c.rho_ice,
            rho_ocean=c.rho_ocean,
            sea_level=c.sea_level,
        )
    ).astype(bool)
    keep = ((em & MASK_DYNAMIC_ICE) != 0) & ~uphill
    return np.where(keep[:, None], nv, 0.0)


def _static(name: str) -> Callable[[Statics, Record], np.ndarray]:
    def f(st: Statics, rec: Record) -> np.ndarray:
        v = st.grid_field(name)
        if v is None:
            raise KeyError(f"{name}: not in the case's input grid")
        return np.asarray(v)

    return f


def _damage(st: Statics, rec: Record) -> np.ndarray:
    # a calving law that forms damage writes it each step (crevasse depth's fraction,
    # `mpas_li_calving.F:4121-4126`); MALI evolves it under config_calculate_damage
    # (`li_calculate_damage`, a tracer of the step's advection: the state's own,
    # `ModelState.damage`, which the writer opens); otherwise MALI carries the input's
    if rec.books is not None and "damage" in rec.books:
        return book(rec, "damage")
    if st.options.get("config_calculate_damage", False):
        return evolved_field(rec, "damage")
    return np.asarray(st.grid_field("damage"), np.float64)


def _prev_mask(st: Statics, rec: Record) -> np.ndarray:
    # the mask MALI books the step's grounded / floating split on: its step-start mask, after the
    # face melt and the column solve (`fe_rk.F:308-315`), i.e. at the thickness continuity
    # starts from
    return masks(st, book(rec, "thicknessBeforeContinuity"), rec, "prev")[0]


def _bare_ice_ablation_applied(st: Statics, rec: Record) -> np.ndarray:
    # `mpas_li_advection.F:1031-1035`: the applied SMB's ablation, -sfcMassBalApplied where it is
    # negative and 0 elsewhere (the time-averaging accumulator's input)
    smb = smb_applied(st, rec)
    return np.where(smb < 0.0, -smb, 0.0)


def grounded_smb_applied(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``groundedSfcMassBalApplied``: the applied SMB on grounded ice.

    Where the step-start mask is grounded ice or the bed is above sea level
    (``mpas_li_advection.F:1077-1081``).

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The rate per cell [kg m^-2 s^-1], 0 elsewhere.
    """
    keep = mask_grounded(_prev_mask(st, rec)) | (st.bed > st.config.sea_level)
    return np.where(keep, smb_applied(st, rec), 0.0)


def grounded_bmb(st: Statics, rec: Record) -> np.ndarray:
    # `mpas_li_advection.F:1083-1095`, on the step-start mask
    """MALI's ``groundedBasalMassBalApplied``: the applied basal mass balance on grounded ice.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The rate per cell [kg m^-2 s^-1], 0 elsewhere.
    """
    return np.where(mask_grounded(_prev_mask(st, rec)), bmb_applied(st, rec), 0.0)


def floating_bmb(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``floatingBasalMassBalApplied``: the applied basal mass balance on floating ice.

    On the step-start mask, as :func:`grounded_bmb`.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The rate per cell [kg m^-2 s^-1], 0 elsewhere.
    """
    return np.where(mask_floating(_prev_mask(st, rec)), bmb_applied(st, rec), 0.0)


def grounding_line_flux(st: Statics, rec: Record) -> tuple:
    """MALI's grounding-line flux, on the step's post-continuity masks, cached per record.

    ``mpas_li_advection.F:651-685``: the edge's sign is +1 from its first cell when that cell is
    grounded ice, and the flux is booked onto the grounded cell divided by its thickness times the
    ice density.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        ``(fluxAcrossGroundingLine, fluxAcrossGroundingLineOnCells)``: per edge [m^2/s] and per
        cell.
    """
    if "glf" in rec.cache:
        return rec.cache["glf"]
    edges = _grounding_line_edges(rec, st)
    grounded_cell = np.where(edges.first_grounded, edges.coe[:, 0], edges.coe[:, 1])
    f_edge = np.where(edges.gl, edges.sign * edges.flux, 0.0)
    on_cells = np.zeros(edges.n + 1)
    idx = np.flatnonzero(edges.gl)
    gc = grounded_cell[idx]
    h_pad = np.concatenate([edges.h_after, [1.0]])
    np.add.at(on_cells, gc, f_edge[idx] / h_pad[gc] * st.config.rho_ice)
    rec.cache["glf"] = (f_edge, on_cells[: edges.n])
    return rec.cache["glf"]


def _grounding_line_edges(rec: Record, st: Statics) -> types.SimpleNamespace:
    """The grounding-line flux's edge terms: each edge's flux, sign and grounding-line bit.

    Args:
        rec: The record.
        st: The case's statics.

    Returns:
        ``coe``, ``first_grounded``, ``flux``, ``gl``, ``h_after``, ``n``, ``sign``, by name.
    """
    h_after = book(rec, "thicknessAfterContinuity")
    cm, _vm, em = masks(st, h_after, rec, "after")
    _, _, gl_bit = mask_bits()
    flux = on_file_edges(st, book(rec, "layerThicknessEdgeFluxSum")) / SCYR  # m^2/s
    coe = st.cells_on_edge
    n = st.area_cell.size
    cm_pad = np.concatenate([cm, [0]])
    gl = (em & gl_bit) != 0
    first_grounded = mask_grounded(cm_pad[np.minimum(coe[:, 0], n)])
    sign = np.where(first_grounded, 1.0, -1.0)
    return types.SimpleNamespace(
        coe=coe, first_grounded=first_grounded, flux=flux, gl=gl, h_after=h_after, n=n, sign=sign
    )


def grounded_to_floating(st: Statics, rec: Record) -> np.ndarray:
    """``li_grounded_to_floating``: the column that changes class over the step, signed.

    The step-start mask (``cellMaskPrev``, after the face melt) against the post-continuity mask
    (``mpas_li_advection.F:2125-2170``, ``fe_rk.F:571``): grounded -> floating books the
    post-continuity column, floating -> grounded minus it, on any floating ice.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The thickness per cell [m]: positive grounded to floating, negative floating to grounded.
    """
    prev = _prev_mask(st, rec)
    h_after = book(rec, "thicknessAfterContinuity")
    new = masks(st, h_after, rec, "after")[0]
    return np.where(
        mask_grounded(prev) & mask_floating(new),
        h_after,
        np.where(mask_floating(prev) & mask_grounded(new), -h_after, 0.0),
    )


#: MALI's fields this configuration carries unchanged from its input (no process of the run writes
#: them), so MALI's restart holds the input's values, or the Registry default (an allocation's zero
#: where it declares none) when no input stream provides the field: each equal to MALI's own restart
#: against its inputs. The mesh block is the input grid's. A field the run would change refuses
#: (`_carried`).

#: why each carried field stays the input's, by the option that would move it


def _carried(name: str) -> Callable[[Statics, Record], np.ndarray | str]:
    def f(st: Statics, rec: Record) -> np.ndarray | str:
        rule = CARRIED_IF.get(name)
        if rule is not None:
            opt, ok = rule
            v = st.options.get(opt, ok[0])
            v = v.strip("'\" ") if isinstance(v, str) else v
            if v not in ok:
                raise NotImplementedError(
                    f"{name}: carried from the input only under {opt} in {ok}"
                )
        v = st.input_field(name)
        if name == "passiveTracer2d" and v is not None and np.any(np.asarray(v) != 0):
            raise NotImplementedError("passiveTracer2d: a nonzero input tracer is advected by MALI")
        return v

    return f


#: every MALI variable a provider forms, and what it reads (so a stream's needs are known before
#: the run: the books it must open, whether it needs the velocity).
PROVIDERS: dict[str, tuple[Callable, tuple[str, ...]]] = {
    "xtime": (xtime_field, ()),
    "simulationStartTime": (sim_start, ()),
    "daysSinceStart": (days, ()),
    "deltat": (deltat_field, ()),
    "allowableDtACFL": (acfl_field, ()),
    "allowableDtDCFL": (dcfl_field, ()),
    "albanyVelocityError": (albany_error, ()),
    "thickness": (thickness_field, ()),
    "bedTopography": (_bed, ()),
    "lowerSurface": (lower_field, ()),
    "upperSurface": (upper_field, ()),
    "cellMask": (_cell_mask, ()),
    "vertexMask": (_vertex_mask, ()),
    "uReconstructX": (_ux, ("velocity",)),
    "uReconstructY": (_uy, ("velocity",)),
    "surfaceSpeed": (_surface_speed, ("velocity",)),
    "basalSpeed": (basal_speed, ("velocity",)),
    "xvelmean": (_velmean(0), ("velocity",)),
    "yvelmean": (_velmean(1), ("velocity",)),
    "normalVelocity": (_normal_velocity, ("velocity",)),
    "surfaceTemperature": (surface_temperature_field, ("surfaceTemperature",)),
    "basalTemperature": (basal_temperature_field, ()),
    "damage": (_damage, ()),
    "damageMax": (damage_max_field, ()),
    "vonMisesStress": (von_mises, ()),
    "betaSolve": (beta_solve_field, ("velocity",)),
    "sfcMassBalApplied": (smb_applied, ("sfcMassBalApplied", "thicknessBeforeContinuity")),
    "bareIceAblationApplied": (
        _bare_ice_ablation_applied,
        ("sfcMassBalApplied", "thicknessBeforeContinuity"),
    ),
    "groundedBasalMassBalApplied": (
        grounded_bmb,
        ("basalMassBalApplied", "thicknessBeforeContinuity"),
    ),
    "floatingBasalMassBalApplied": (
        floating_bmb,
        ("basalMassBalApplied", "thicknessBeforeContinuity"),
    ),
    "calvingThickness": (calving_field, ("calvingThickness",)),
    "calvingThicknessFromThreshold": (calving_threshold, ()),
    "calvingVelocity": (calving_velocity, ("calvingVelocity",)),
    # the step's grounded face melt [m], zero where the step books none (MALI zeroes it when the
    # face melt is off, `mpas_li_iceshelf_melt.F:176`)
    "faceMeltingThickness": (face_melt_field, ("faceMeltingThickness",)),
    "fluxAcrossGroundingLineOnCells": (
        lambda st, rec: grounding_line_flux(st, rec)[1],
        ("layerThicknessEdgeFluxSum", "thicknessAfterContinuity"),
    ),
    "dHdt": (dhdt, ()),
    "cellProcID": (cell_proc_id_field, ()),
    "temperature": (temperature_field, ()),
    "basalWaterThickness": (basal_water_field, ()),
    "heatDissipation": (solve_field("heat_dissipation", transpose=True), ("velocity",)),
    "basalFrictionFlux": (solve_field("basal_friction_flux"), ("velocity",)),
    "floatingBasalMassBal": (floating_bmb_law, ("floatingBasalMassBal",)),
    "sfcMassBal": (in_force_field("sfcMassBal"), ()),
    "surfaceAirTemperature": (in_force_field("surfaceAirTemperature"), ()),
    "ismip6shelfMelt_3dThermalForcing": (in_force_field("ismip6shelfMelt_3dThermalForcing"), ()),
    "ismip6shelfMelt_TFdraft": (tf_draft_field, ()),
    "ismip6Runoff": (in_force_field("ismip6Runoff"), ()),
    **{n: (_carried(n), ()) for n in INPUT_CARRIED},
}


def statics_from_case(
    case_dir: str,
    config: "Config",
    *,
    initial_thickness: np.ndarray,
    n_ranks: "int | None" = None,
) -> Statics:
    """A case's frame for its records, as MALI reads the case.

    Its mesh and masks' inputs from the grid, the namelist's options, each field as MALI's input
    streams hold it (the stream that lists it, its initial record; else the Registry default; else
    an allocation's zero), each forcing stream's record in force at a time
    (`forcing.streams.ForcingStream`, MALI's latest-alarm read), the region mask from
    ``regionsInput``, and MALI's decomposition ``graph.info.part.<n_ranks>`` where the case holds
    it.

    Args:
        case_dir: The case directory.
        config: The case's configuration.
        initial_thickness: The start's thickness [m], which sets the initial ice extent on a cold
            start.
        n_ranks: The run's MPI rank count: its decomposition file above one rank, every cell on
            rank 0 at one; ``None`` for none.

    Returns:
        The statics.
    """
    import os

    import netCDF4

    from jaxmali.mesh.io import edge_projection_from_file, file_edge_map
    from jaxmali.parameterizations.extent import load_mask_adjacency

    grid_path = os.path.join(case_dir, "landice_grid.nc")
    case = case_inputs(case_dir, grid_path)
    for s in case.inputs:
        if case.do_restart and s.name == "input":
            continue
        case.reads.setdefault(s.path, set()).update(
            s.variables or (case.grid_reads if s.name == "input" else ())
        )
    for p in [case.pool_path] + case.files:
        with netCDF4.Dataset(p) as d:
            for k, dim in d.dimensions.items():
                if k != "Time":
                    case.sizes.setdefault(k, len(dim))

    input_field, read = input_readers(case.files, case.pool_path, case.reads, case.sizes)

    origin = run_origin(config, case.do_restart, initial_thickness, case.options, case.pool_path)

    forcing_record = _forcing_reader(
        input_field, case.inputs, origin.spans, origin.start, origin.streams
    )

    region = None
    reg_spec = next((s for s in case.inputs if "regionCellMasks" in s.variables), None)
    if reg_spec is not None and os.path.exists(reg_spec.path):
        region = read(reg_spec.path, "regionCellMasks")
    part = None
    if n_ranks is not None and n_ranks > 1:
        pf = os.path.join(case_dir, f"graph.info.part.{n_ranks}")
        if os.path.exists(pf):
            part = np.loadtxt(pf, dtype=np.int32)
    with netCDF4.Dataset(grid_path) as g:
        g.set_auto_mask(False)
        area = np.asarray(g["areaCell"][:], np.float64)
        dv_edge = np.asarray(g["dvEdge"][:], np.float64)
        coe = np.asarray(g["cellsOnEdge"][:], np.int64) - 1
        bed = np.asarray(g["bedTopography"][0], np.float64)
        ltf = np.asarray(g["layerThicknessFractions"][:], np.float64).reshape(-1)
    return Statics(
        config=config,
        area_cell=area,
        dv_edge=dv_edge,
        cells_on_edge=np.where(coe < 0, area.size, coe),
        bed=bed,
        layer_fractions=ltf,
        mask_adjacency=load_mask_adjacency(grid_path),
        initial_extent=origin.initial_extent,
        edge_projection=edge_projection_from_file(grid_path),
        grid_field=lambda name: input_field(name),
        region_cell_masks=region,
        start_time=origin.start,
        simulation_start_time=origin.sim_start,
        days_origin_s=origin.days_origin_s,
        calves=getattr(config, "calving", "none"),
        edge_file_map=np.asarray(file_edge_map(grid_path), np.int64),
        cell_proc_id=part
        if part is not None
        else (np.zeros(area.size, np.int32) if n_ranks == 1 else None),
        options=case.options,
        input_field=input_field,
        forcing_record=forcing_record,
        mesh_attributes=mesh_attributes_from_grid(grid_path),
    )


def _forcing_reader(
    input_field: Callable[[str], np.ndarray | str],
    inputs: tuple,
    spans: dict,
    start: str,
    streams: dict,
) -> Callable[[str, float], np.ndarray]:
    """The reader of a forcing field's record in force at a time: MALI's latest-alarm read.

    Args:
        input_field: A field as MALI's input streams hold it, for a field no stream lists.
        inputs: The case's input streams.
        spans: Each stream's alarm-grid span [s], extended as later times are read.
        start: ``config_start_time``, the origin of a record's time.
        streams: Each stream's `ForcingStream`, rebuilt as its span grows.

    Returns:
        ``forcing_record``.
    """
    from jaxmali.forcing.streams import ForcingStream, field_series

    def forcing_record(name: str, t_s: float) -> np.ndarray:
        from jaxmali.core.streams import forcing_stream_for

        spec = forcing_stream_for(tuple(inputs), name)
        if spec is None:
            return np.asarray(input_field(name))
        # the alarm grid covers this time: a stream built at an earlier write is rebuilt to the
        # later one, or every write past the first span reads the first span's last record
        if spans.get(spec.name, -1) < int(t_s) + 1:
            spans[spec.name] = int(t_s) + 1
            streams[spec.name] = ForcingStream(spec, start, span_s=spans[spec.name])
        fs = streams[spec.name]
        if not fs.recurring or fs.grid_s is None:
            k = fs.initial_record
        else:
            grid = np.asarray(fs.grid_s)
            read_s = grid[max(int(np.searchsorted(grid, round(t_s), side="right")) - 1, 0)]
            k = int(fs.record_index(read_s))
        return np.asarray(field_series(spec.path, name, slice(k, k + 1))[0])

    return forcing_record


def mesh_attributes_from_grid(grid_path: str) -> dict:
    """The mesh's MPAS domain attributes as MALI propagates them from its input to every file.

    MPAS reads them at bootstrap (``mpas_bootstrapping.F:270-370``) and the stream manager writes
    the domain's values on each new file (``mpas_stream_manager.F:4328-4356``). ``sphere_radius``,
    ``mesh_spec``, ``x_period`` and ``y_period`` are the input's (MPAS's defaults 1.0, '0.0', 0.0,
    0.0 where absent); ``parent_id`` is the input's ``file_id`` over its ``parent_id``
    (``:317-320``). ``on_a_sphere`` and ``is_periodic`` are the mesh the run used: our mesh reader
    runs a planar mesh only and refuses ``on_a_sphere = YES`` (``mesh.io.load_mpas_mesh``), so both
    read ``'NO'``; where the input lacks ``on_a_sphere`` MPAS sets 'YES' and MALI then refuses an
    external velocity solver (``li_velocity_external_init``).

    Args:
        grid_path: The case's input grid.

    Returns:
        Each attribute's value by its name.
    """
    import netCDF4

    with netCDF4.Dataset(grid_path) as d:
        a = {k: d.getncattr(k) for k in d.ncattrs()}
    fid, pid = str(a.get("file_id", "")).strip(), str(a.get("parent_id", "")).strip()
    return {
        "on_a_sphere": "NO",
        "sphere_radius": float(a.get("sphere_radius", 1.0)),
        "is_periodic": "NO",
        "x_period": float(a.get("x_period", 0.0)),
        "y_period": float(a.get("y_period", 0.0)),
        "parent_id": f"{fid}\n{pid}" if fid else pid,
        "mesh_spec": str(a.get("mesh_spec", "0.0")),
    }


def mesh_providers(names: "tuple[str, ...] | list[str]") -> None:
    """Register the mesh block's variables (MALI's ``basicmesh``) as the input grid's own fields.

    Args:
        names: The mesh block's variable names.
    """
    for n in names:
        if n not in PROVIDERS:
            PROVIDERS[n] = (_static(n), ())


#: what the analysis members read (`mpas_li_global_stats.F:338-353`), as books and velocity
AM_NEEDS = (
    "velocity",
    "sfcMassBalApplied",
    "basalMassBalApplied",
    "calvingThickness",
    "faceMeltingThickness",
    "layerThicknessEdgeFluxSum",
    "thicknessBeforeContinuity",
    "thicknessAfterContinuity",
)


def mali_cells_on_edge(st: Statics) -> np.ndarray:
    """The statics' ``cells_on_edge`` as MALI's file and its analysis members hold it.

    The statics hold it 0-based, ``n_cells`` where the edge has no cell; MALI's is 1-based, 0 off
    the mesh (``analysis.upwind_cell`` subtracts 1).

    Args:
        st: The case's statics.

    Returns:
        ``(n_edges, 2)`` cell indices.
    """
    coe = np.asarray(st.cells_on_edge, np.int64)
    return np.where(coe >= st.area_cell.size, 0, coe + 1)


def analysis_fields(st: Statics, rec: Record) -> dict:
    """The analysis members' per-cell inputs at a record, by MALI's names.

    ``mpas_li_global_stats.F:338-353``. At startup the books are the init removals and every applied
    rate is zero (MALI's startup record: ``totalSfcMassBal`` 0.0, ``totalCalvingFlux`` the init
    calving's). Under ``budget_closure_rule = per_step`` the closure members' stage inputs
    (:func:`closure_inputs`) are added.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        Each input by its MALI name.
    """
    zeros = np.zeros_like(st.area_cell)
    out = {
        "cellMask": _cell_mask(st, rec),
        "thickness": thickness_field(st, rec),
        "bedTopography": _bed(st, rec),
        "areaCell": st.area_cell,
        "surfaceSpeed": _surface_speed(st, rec),
        "basalSpeed": basal_speed(st, rec),
        "calvingThickness": calving_field(st, rec) if rec.books is not None else zeros,
        "faceMeltingThickness": face_melt_field(st, rec),
        "dvEdge": st.dv_edge,
        "cellsOnEdge": mali_cells_on_edge(st),
        # the regional GL flux's upwind cell, by the record's own top-interface normalVelocity
        # (`mpas_li_regional_stats.F`, the solve on this state)
        "normalVelocity": _normal_velocity(st, rec),
    }
    if rec.startup or "sfcMassBalApplied" not in (rec.books or {}):
        for k in (
            "sfcMassBalApplied",
            "groundedSfcMassBalApplied",
            "basalMassBalApplied",
            "groundedBasalMassBalApplied",
            "floatingBasalMassBalApplied",
            "groundedToFloatingThickness",
        ):
            out[k] = zeros
        out["fluxAcrossGroundingLine"] = np.zeros_like(st.dv_edge)
        out["edgeMask"] = masks(st, rec.state["H"], rec, "end")[2]
        if closure_budget(st):
            out.update(closure_inputs(st, rec))
        return out
    f_edge, _ = grounding_line_flux(st, rec)
    out.update(
        sfcMassBalApplied=smb_applied(st, rec),
        groundedSfcMassBalApplied=grounded_smb_applied(st, rec),
        basalMassBalApplied=bmb_applied(st, rec),
        groundedBasalMassBalApplied=grounded_bmb(st, rec),
        floatingBasalMassBalApplied=floating_bmb(st, rec),
        groundedToFloatingThickness=grounded_to_floating(st, rec),
        fluxAcrossGroundingLine=f_edge,
        edgeMask=masks(st, book(rec, "thicknessAfterContinuity"), rec, "after")[2],
    )
    if closure_budget(st):  # the per-step closure members' stage inputs
        out.update(closure_inputs(st, rec))
    return out


def needs(variables: "tuple[str, ...] | list[str]") -> set:
    """The books and the velocity a set of MALI variables reads (``AM`` for an analysis struct).

    Args:
        variables: MALI variable names, an analysis struct's (``globalStatsAM``,
            ``regionalStatsAM``) among them.

    Returns:
        The book names, and ``velocity`` where the solve's velocity is read.
    """
    out: set = set()
    for v in variables:
        if v in ("globalStatsAM", "regionalStatsAM"):
            out |= set(AM_NEEDS)
        elif v in PROVIDERS:
            out |= set(PROVIDERS[v][1])
    return out


def check_providers(variables: "tuple[str, ...] | list[str]", *, analysis: tuple = ()) -> None:
    """Refuse a declared variable no provider forms (the run must not start and write it empty).

    Args:
        variables: The variables the case's output streams declare.
        analysis: The declared variables the analysis members form.

    Raises:
        NotImplementedError: Where a declared variable has no provider.
    """
    missing = sorted(v for v in variables if v not in PROVIDERS and v not in analysis)
    if missing:
        raise NotImplementedError(
            f"the case's output streams declare {missing}, which no provider forms "
            "(solver/mali/fields.PROVIDERS): MALI writes them, so the run would not be MALI's"
        )


def provide(name: str, st: Statics, rec: Record) -> np.ndarray | str:
    """The variable ``name`` at a record, in MALI's units and layout.

    Args:
        name: The variable's MALI name.
        st: The case's statics.
        rec: The record.

    Returns:
        The variable's value at the record.
    """
    return PROVIDERS[name][0](st, rec)
