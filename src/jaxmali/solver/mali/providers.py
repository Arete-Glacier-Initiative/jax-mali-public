"""MALI's output fields, each from the case's statics and a record.

One provider per field of MALI's output streams, taking ``(Statics, Record)``: the time and step
fields, the geometry and its masks, the velocity, temperature and damage fields, the step's applied
mass balances and their grounded and floating parts, the calving, face-melt and grounding-line
books, and the fields carried from the input. ``fields.PROVIDERS`` maps each MALI variable to its
provider and the record entries it reads.
"""

from __future__ import annotations

import dataclasses
import types
from typing import TYPE_CHECKING, Any, Callable, Mapping, cast

import numpy as np

from jaxmali.core.constants import SECONDS_PER_YEAR

if TYPE_CHECKING:
    from jaxmali.core.config import Config

SCYR = SECONDS_PER_YEAR


@dataclasses.dataclass(frozen=True)
class Statics:
    """A case's time-invariant inputs, the record's frame."""

    config: Any
    area_cell: np.ndarray
    dv_edge: np.ndarray
    cells_on_edge: np.ndarray  # (n_edges, 2), 0-based, n_cells off the mesh
    bed: np.ndarray
    layer_fractions: np.ndarray
    mask_adjacency: Any
    initial_extent: np.ndarray  # bool: MALI's li_mask_ValueInitialIceExtent
    edge_projection: Any  # mesh.fem.EdgeInterp, MALI's P (uReconstruct -> normalVelocity)
    grid_field: Callable[[str], "np.ndarray | None"]  # the input grid's own field, as read
    region_cell_masks: "np.ndarray | None" = None  # (n_cells, n_regions)
    cell_proc_id: "np.ndarray | None" = None  # MALI's decomposition: graph.info.part.<np>
    options: dict = dataclasses.field(default_factory=dict)  # the namelist's, as MALI reads them
    input_field: Callable[[str], Any] = lambda name: None  # a field as MALI's inputs hold it
    forcing_record: Callable[[str, float], "np.ndarray | None"] = lambda name, t_s: None  # at t
    start_time: str = ""  # config_start_time: the origin of a record's t_s (the stream clock's)
    #: MALI's ``simulationStartTime``: ``start_time`` on a cold start, a restart's original run's
    #: start, read from the restart (`mpas_li_core.F:324-342`); "" = ``start_time``
    simulation_start_time: str = ""
    #: seconds from ``simulation_start_time`` to ``start_time``, which MALI's ``daysSinceStart``
    #: counts from: 0 on a cold start
    days_origin_s: float = 0.0
    calves: str = "none"  # config_calving
    # each mesh edge's position on the file's edges (`mesh.io.file_edge_map`): the model's edge
    # books live on the mesh's interior edges, MALI's fields on every file edge
    edge_file_map: "np.ndarray | None" = None
    #: the mesh's MPAS domain attributes as MALI propagates them from its input
    #: (:func:`mesh_attributes_from_grid`), written on every file (``output.global_attrs``)
    mesh_attributes: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Record:
    """One record's inputs, in the model's units (m, m/yr, K)."""

    t_s: float  # seconds since the simulation's start
    xtime: str
    deltat_s: float
    state: Mapping[str, np.ndarray]  # H, T, basal_T, basal_water, ...
    u_cells: "np.ndarray | None"  # (n_cells, n_if, 2) m/yr, file order: MALI's solve on this state
    books: "Mapping[str, np.ndarray] | None"  # the step's (the init removals at startup)
    prev_H: "np.ndarray | None" = None  # the previous record's thickness (MALI's thicknessOld)
    cfl_s: "float | None" = None  # the step's raw advective bound (allowableDtACFL)
    startup: bool = False
    # the thickness MALI's solve ran on, when not the record's own: the startup solve is on the
    # state as read, before li_calve_ice at dt = 0 (`mpas_li_core.F:819-843`)
    solved_H: "np.ndarray | None" = None
    cache: dict = dataclasses.field(default_factory=dict)


def closure_budget(st: Statics) -> bool:
    """Whether the case declares the per-step closure members (``budget_closure_rule = per_step``).

    The members are each half's unbooked flux at each stage of the step
    (``analysis.closure_members``), formed from the stage inputs :func:`analysis_fields` adds.

    Args:
        st: The case's statics.

    Returns:
        True under ``per_step``, False under ``mali``.

    Raises:
        ValueError: Where ``budget_closure_rule`` is neither.
    """
    rule = getattr(st.config, "budget_closure_rule", "mali")
    if rule not in ("mali", "per_step"):
        raise ValueError(f"budget_closure_rule must be 'mali' or 'per_step', got {rule!r}")
    return rule == "per_step"


def mask_bits() -> tuple[int, int, int]:
    """The cell mask's ice, floating and grounding-line bits, the model's own (``extent``).

    Returns:
        ``(ice, floating, grounding_line)``.
    """
    from jaxmali.parameterizations.extent import (
        MASK_FLOATING,
        MASK_GROUNDING_LINE,
        MASK_ICE,
    )

    return MASK_ICE, MASK_FLOATING, MASK_GROUNDING_LINE


def mask_grounded(cm: np.ndarray) -> np.ndarray:
    """The cells a cell mask marks as grounded ice: ice and not floating.

    Args:
        cm: The cell mask's bits per cell.

    Returns:
        The grounded cells, boolean.
    """
    ice, floating, _ = mask_bits()
    return ((cm & ice) != 0) & ((cm & floating) == 0)


def mask_floating(cm: np.ndarray) -> np.ndarray:
    """The cells a cell mask marks as floating ice.

    Args:
        cm: The cell mask's bits per cell.

    Returns:
        The floating cells, boolean.
    """
    ice, floating, _ = mask_bits()
    return ((cm & ice) != 0) & ((cm & floating) != 0)


def book(rec: Record, name: str) -> np.ndarray:
    """One of the step's books at a record, as float64.

    Args:
        rec: The record.
        name: The book's name, a key of ``ModelState.diagnostics``.

    Returns:
        The book.

    Raises:
        KeyError: Where the record carries no such book.
    """
    if rec.books is None or name not in rec.books:
        raise KeyError(f"the record carries no step book {name!r} (ModelState.diagnostics)")
    return np.asarray(rec.books[name], np.float64)


def _scalar(v: float) -> np.ndarray:
    return np.asarray(v, np.float64)


def xtime_field(st: Statics, rec: Record) -> str:
    """MALI's ``xtime``: the record's timestamp.

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The timestamp string.
    """
    return rec.xtime


def days(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``daysSinceStart``: the record's days since ``simulationStartTime``.

    A restart counts from the original run's start, the statics' ``days_origin_s`` before its own.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The days, a float64 scalar.
    """
    return _scalar((rec.t_s + st.days_origin_s) / 86400.0)


def deltat_field(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``deltat``: the step's length.

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The length [s], a float64 scalar.
    """
    return _scalar(rec.deltat_s)


def acfl_field(st: Statics, rec: Record) -> np.ndarray:
    # MALI's set_timestep (`fe_rk.F:1380-1409`) stores the raw advective bound it reads for the
    # step; at startup it has not run (MALI's startup record: 0.0)
    """MALI's ``advectiveCFLdt``: the advective bound the step read.

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The bound [s], a float64 scalar; 0 at startup.
    """
    return _scalar(0.0 if rec.startup or rec.cfl_s is None else rec.cfl_s)


def dcfl_field(st: Statics, rec: Record) -> np.ndarray:
    # the diffusive bound is SIA's alone (`config_adaptive_timestep_include_DCFL` is constrained to
    # .false., core/config.py); MALI leaves 1e11 under FO (its globalStats: 1e11 on every record
    # after the start, 0.0 at startup)
    """MALI's ``diffusiveCFLdt``: the diffusive bound, 1e11 under FO.

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The bound [s], a float64 scalar; 0 at startup.
    """
    return _scalar(0.0 if rec.startup else 1.0e11)


def albany_error(st: Statics, rec: Record) -> np.ndarray:
    # Albany's error flag: 0 for a solve that returned (a failed one ends MALI's run)
    """MALI's ``albanyVelocityError``: Albany's error flag, 0 for a solve that returned.

    Args:
        st: The case's statics (unread).
        rec: The record (unread).

    Returns:
        The flag, an int32 scalar.
    """
    return np.asarray(0, np.int32)


def thickness_field(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``thickness``: the record's ice thickness.

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The thickness per cell [m].
    """
    return np.asarray(rec.state["H"], np.float64)


def lower_field(st: Statics, rec: Record) -> np.ndarray:
    # li_update_geometry (`mpas_li_setup.F`): the grounded ice's base at the bed, the floating's at
    # its draft — `extent.lower_surface`, the model's own law
    """MALI's ``lowerSurface``: the ice's base, its bed where grounded, its draft where floating.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The elevation per cell [m].
    """
    import jax.numpy as jnp

    from jaxmali.parameterizations.extent import lower_surface

    c = st.config
    return np.asarray(
        lower_surface(
            jnp.asarray(rec.state["H"]),
            jnp.asarray(st.bed),
            rho_ice=c.rho_ice,
            rho_ocean=c.rho_ocean,
            sea_level=c.sea_level,
        )
    )


def upper_field(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``upperSurface``: the ice's base plus its thickness.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The elevation per cell [m].
    """
    return lower_field(st, rec) + thickness_field(st, rec)


def beta_solve_field(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``betaSolve`` [Pa yr m^-1]: Albany's nodal traction coefficient at this state's solve.

    Per cell, 0 off Albany's mesh (``exportBeta``, ``Interface_velocity_solver.cpp:1352-1361``): the
    solve's own evaluation (``FOBackend.beta_solve_cells``, the friction flux's nodes and fields,
    margin-neighbour nodes included), which the record carries as ``state["betaSolve"]``.

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The coefficient per cell.

    Raises:
        KeyError: Where the solve at this state exported none.
    """
    b = rec.state.get("betaSolve")
    if b is None:
        raise KeyError("betaSolve: the solve at this state exported none (FOBackend.beta_exports)")
    return np.asarray(b, np.float64)


def surface_temperature_field(st: Statics, rec: Record) -> np.ndarray:
    # the column's boundary, booked by the step; at startup no column has run and MALI's file holds
    # the Registry default (273.15 on every cell)
    """MALI's ``surfaceTemperature``: the column's upper boundary the step booked.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The temperature per cell [K]; 273.15 at startup, MALI's Registry default.
    """
    if rec.startup or rec.books is None:
        return np.full(st.area_cell.size, 273.15)
    return book(rec, "surfaceTemperature")


def basal_temperature_field(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``basalTemperature``: the record's basal temperature.

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The temperature per cell [K].
    """
    return np.asarray(rec.state["basal_T"], np.float64)


def evolved_field(rec: Record, key: str) -> np.ndarray:
    """A damage field ``config_calculate_damage`` evolves, from the record's state.

    Args:
        rec: The record.
        key: The state's entry.

    Returns:
        The field per cell, float64.

    Raises:
        KeyError: The record's state carries no such entry.
    """
    v = rec.state.get(key)
    if v is None:
        raise KeyError(
            f"{key}: config_calculate_damage evolves it, and this record's state carries none "
            "(RunWriter.open opens it where a stream reads it)"
        )
    return np.asarray(v, np.float64)


def damage_max_field(st: Statics, rec: Record) -> np.ndarray:
    # `li_calculate_damage`'s running record where damage exceeds the preserve threshold
    # (`mpas_li_calving.F:3667-3671`) under config_calculate_damage; the input's otherwise
    """MALI's ``damageMax``: the running maximum under damage evolution, else the input's.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The field per cell, float64.
    """
    if st.options.get("config_calculate_damage", False):
        return evolved_field(rec, "damage_max")
    return np.asarray(st.input_field("damageMax"), np.float64)


def von_mises(st: Statics, rec: Record) -> np.ndarray:
    # formed by the von Mises calving law and damage evolution (`mpas_li_calving.F:1939-2044`);
    # MALI's Registry default, 0, otherwise (exactly zero in MALI's output under 'none')
    """MALI's ``vonMisesStress``: its Registry default, 0, where no calving law forms it.

    Args:
        st: The case's statics.
        rec: The record (unread).

    Returns:
        Zeros per cell.

    Raises:
        NotImplementedError: The case's calving law forms the stress.
    """
    if st.calves in ("von_Mises_stress", "damagecalving"):
        raise NotImplementedError(f"vonMisesStress under config_calving = {st.calves!r}")
    return np.zeros_like(st.area_cell)


def _kg_per_m2_s(rate_m_per_yr: np.ndarray, st: Statics) -> np.ndarray:
    # an applied rate of ice thickness [m/yr] as MALI books it [kg m^-2 s^-1]
    return rate_m_per_yr * st.config.rho_ice / SCYR


def smb_applied(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``sfcMassBalApplied`` [kg m^-2 s^-1]: the step's applied surface mass balance.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The rate per cell.
    """
    return _kg_per_m2_s(book(rec, "sfcMassBalApplied"), st)


def bmb_applied(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``basalMassBalApplied`` [kg m^-2 s^-1]: the step's applied basal mass balance.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The rate per cell.
    """
    return _kg_per_m2_s(book(rec, "basalMassBalApplied"), st)


def calving_field(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``calvingThickness``: the thickness the step calved.

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The thickness per cell [m].
    """
    return book(rec, "calvingThickness")


def calving_threshold(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``calvingThicknessFromThreshold``: the step's threshold calving, else 0.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The thickness per cell [m].
    """
    if rec.books is not None and "calvingThicknessFromThreshold" in rec.books:
        return book(rec, "calvingThicknessFromThreshold")
    return np.zeros_like(st.area_cell)  # zeroed at each step's start (`fe_rk.F:211`)


def calving_velocity(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``calvingVelocity``: the step's calving velocity, 0 where none was booked.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The velocity per cell.
    """
    if rec.books is not None and "calvingVelocity" in rec.books:
        return book(rec, "calvingVelocity")
    return np.zeros_like(st.area_cell)  # zeroed at each step's start (`fe_rk.F:212`)


def face_melt_field(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``faceMeltingThickness``: the step's face melt, 0 where none was booked.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The thickness per cell [m].
    """
    if rec.books is not None and "faceMeltingThickness" in rec.books:
        return book(rec, "faceMeltingThickness")
    return np.zeros_like(st.area_cell)


def on_file_edges(st: Statics, v: np.ndarray) -> np.ndarray:
    """A mesh-edge book on MALI's file edges, 0 on the edges the mesh does not carry.

    Such an edge is a boundary edge, one cell off the mesh: no flux crosses it.

    Args:
        st: The case's statics.
        v: The book on the mesh's edges, or already on the file's.

    Returns:
        The book on the file's edges.

    Raises:
        ValueError: Where the book is on neither the file's edges nor the mesh's, by the statics'
            ``edge_file_map``.
    """
    n_file = st.dv_edge.size
    if v.shape[0] == n_file:
        return v
    if st.edge_file_map is None or st.edge_file_map.size != v.shape[0]:
        raise ValueError(
            f"an edge book of {v.shape[0]} edges against the file's {n_file}, and no map"
        )
    out = np.zeros((n_file,) + v.shape[1:], v.dtype)
    out[st.edge_file_map] = v
    return out


def dhdt(st: Statics, rec: Record) -> np.ndarray:
    # `mpas_li_diagnostic_vars.F:155`: (thickness - thicknessOld) / deltat * scyr, step end to step
    # end
    """MALI's ``dHdt``: the thickness's change from the last record over the step.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The rate per cell [m/yr]; 0 at the first record.
    """
    if rec.prev_H is None:
        return np.zeros_like(st.area_cell)
    return (thickness_field(st, rec) - np.asarray(rec.prev_H)) / rec.deltat_s * SCYR


def cell_proc_id_field(st: Statics, rec: Record) -> np.ndarray:
    # MALI's block decomposition, the case's graph.info.part.<np> (MPAS reads it at start)
    """MALI's ``cellProcID``: the rank each cell belongs to in MALI's block decomposition.

    Args:
        st: The case's statics.
        rec: The record (unread).

    Returns:
        The rank per cell, int32.

    Raises:
        KeyError: The case carries no partition for the run's rank count.
    """
    if st.cell_proc_id is None:
        raise KeyError("cellProcID: the case carries no graph.info.part.<np> for the run's np")
    return np.asarray(st.cell_proc_id, np.int32)


def sim_start(st: Statics, rec: Record) -> str:
    """MALI's ``simulationStartTime``: the original run's start, the case's own on a cold start.

    Args:
        st: The case's statics.
        rec: The record (unread).

    Returns:
        The timestamp.
    """
    return st.simulation_start_time or st.start_time


INPUT_CARRIED = (
    "waterFrac",
    "basalHeatFlux",
    "stiffnessFactor",
    "muFriction",
    "dirichletVelocityMask",
    "beta",
    "calvingCFLdt",
    "eigencalvingParameter",
    "groundedVonMisesThresholdStress",
    "floatingVonMisesThresholdStress",
    "calvingStrainRateScaling",
    "crevasseWaterDepth",
    "calvingMask",
    "upliftRate",
    "effectivePressure",
    "passiveTracer2d",
    "calvingVelocityData",
    "regionCellMasks",
    "regionEdgeMasks",
    "ismip6shelfMelt_basin",
    "ismip6shelfMelt_gamma0",
    "ismip6shelfMelt_deltaT",
    "ismip6shelfMelt_zOcean",
    "ismip6shelfMelt_offset",
    "ismip6shelfMelt_zBndsOcean",
    "ismip6_2dThermalForcing",
    "ismip6RunoffPrevious",
    "ismip6_2dThermalForcingPrevious",
    "ismip6RunoffCurrent",
    "ismip6_2dThermalForcingCurrent",
    "forcingTimeStamp",
)


CARRIED_IF = {
    "upliftRate": ("config_uplift_method", ("none", "")),
    "effectivePressure": ("config_SGH", (False,)),
    "calvingCFLdt": (
        "config_calving",
        ("none", "crevasse_depth", "thickness_threshold", "floating"),
    ),
    "ismip6RunoffPrevious": ("config_calving", ("none", "crevasse_depth")),
    "ismip6RunoffCurrent": ("config_calving", ("none", "crevasse_depth")),
    "ismip6_2dThermalForcingPrevious": ("config_calving", ("none", "crevasse_depth")),
    "ismip6_2dThermalForcingCurrent": ("config_calving", ("none", "crevasse_depth")),
    "forcingTimeStamp": ("config_calving", ("none", "crevasse_depth")),
    "ismip6_2dThermalForcing": ("config_use_3d_thermal_forcing_for_face_melt", (True,)),
}


def _connected(cells_on_edge: np.ndarray, seed: np.ndarray, grow: np.ndarray) -> np.ndarray:
    # `operators.flood_fill` on the host: the cells reached from `seed` through `grow` across
    # edges, i.e. the components of the (seed | grow) cells' edge graph holding a seed (a path from
    # a seed through grow cells is the fill's own induction; seed and grow are disjoint here)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = seed.shape[0]
    node = seed | grow
    c0, c1 = cells_on_edge[:, 0], cells_on_edge[:, 1]
    on = (c0 < n) & (c1 < n) & (c0 >= 0) & (c1 >= 0)
    c0, c1 = c0[on], c1[on]
    keep = node[c0] & node[c1]
    g = coo_matrix((np.ones(int(keep.sum())), (c0[keep], c1[keep])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return node & np.isin(lab, np.unique(lab[seed]))


def tf_draft_field(st: Statics, rec: Record) -> np.ndarray:
    # MALI's ismip6shelfMelt_TFdraft (`mpas_li_iceshelf_melt.F:1299-1329`), the forcing files'
    # ``thdrflf``: the TF at the draft, 0 off the active set (floating and connectedOceanMask), from
    # the melt law's start-of-step state (`fe_rk.F:284`) and the TF record the step ran on (MALI
    # reads a forcing stream at the end of the step crossing its alarm, so the record in force at
    # the step's start). The model's arithmetic (`melt.tf_at_draft`, numpy) and its mask multiply;
    # bitwise MALI's on its own every-step run. At startup the melt has not run, so the field as
    # read, as `floatingBasalMassBal` is.
    """MALI's ``ismip6shelfMelt_TFdraft``: the thermal forcing at the draft, 0 off the active set.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The thermal forcing per cell [K]; the input's at startup.
    """
    if rec.startup or rec.prev_H is None:
        return st.input_field("ismip6shelfMelt_TFdraft")
    from jaxmali.parameterizations.melt import tf_at_draft

    cfg = st.config
    if "tf_draft" not in rec.cache:
        h = np.asarray(rec.prev_H, np.float64)
        bed, sl = np.asarray(st.bed, np.float64), float(cfg.sea_level)
        lower = np.maximum(bed, sl - h * (cfg.rho_ice / cfg.rho_ocean))
        floating = (h > 0.0) & (lower > bed)
        active = floating & _connected(st.cells_on_edge, (h <= 0.0) & (bed < sl), floating)
        name = "ismip6shelfMelt_3dThermalForcing"
        tf = np.asarray(st.forcing_record(name, rec.t_s - rec.deltat_s), np.float64).T
        z = np.asarray(st.input_field("ismip6shelfMelt_zOcean"), np.float64).reshape(-1)
        rec.cache["tf_draft"] = tf_at_draft(tf, z, lower, bed, xp=np) * active.astype(np.float64)
    return rec.cache["tf_draft"]


def in_force_field(name: str) -> Callable[[Statics, Record], np.ndarray]:
    # the stream's record in force at the record's time: MALI reads a recurring stream at the end of
    # the step that crosses its alarm (`mpas_li_core.F:489-502`), so the record at its latest alarm
    # at or before the record's time; an initial_only stream's initial record
    """The provider of a forcing stream's record in force at the record's time.

    Args:
        name: The stream's variable.

    Returns:
        The provider ``(st, rec) -> field``.
    """

    def f(st: Statics, rec: Record) -> np.ndarray:
        return cast("np.ndarray", st.forcing_record(name, rec.t_s))

    return f


def temperature_field(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``temperature``: the record's layer temperatures, cell-major.

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The temperature per cell and layer [K].
    """
    return np.ascontiguousarray(np.asarray(rec.state["T"], np.float64).T)  # (nCells, nVertLevels)


def basal_water_field(st: Statics, rec: Record) -> np.ndarray:
    """MALI's ``basalWaterThickness``: the record's basal water.

    Args:
        st: The case's statics (unread).
        rec: The record.

    Returns:
        The thickness per cell [m].

    Raises:
        KeyError: The run carries no basal water.
    """
    v = rec.state.get("basal_water")
    if v is None:
        raise KeyError(
            "basalWaterThickness: the run carries no basal water (ModelState.basal_water)"
        )
    return np.asarray(v, np.float64)


def solve_field(key: str, transpose: bool = False) -> Callable[[Statics, Record], np.ndarray]:
    # a field of the solve on this state (the next step's head, or the closing solve)
    """The provider of a field of the solve at the record's state.

    Args:
        key: The state's entry.
        transpose: Whether the field is written cell-major.

    Returns:
        The provider ``(st, rec) -> field``.
    """

    def f(st: Statics, rec: Record) -> np.ndarray:
        v = rec.state.get(key)
        if v is None:
            raise KeyError(f"{key}: the solve at this state carried none")
        v = np.asarray(v, np.float64)
        return np.ascontiguousarray(v.T) if transpose else v

    return f


def floating_bmb_law(st: Statics, rec: Record) -> np.ndarray:
    # MALI's floatingBasalMassBal [kg m^-2 s^-1]: the shelf melt law at the step's start
    # (`fe_rk.F:284`, `li_basal_melt_floating_ice`), the step's book
    """MALI's ``floatingBasalMassBal``: the shelf melt law at the step's start, as booked.

    Args:
        st: The case's statics.
        rec: The record.

    Returns:
        The rate per cell [kg m^-2 s^-1]; the input's where the step booked none.
    """
    if rec.books is None or "floatingBasalMassBal" not in rec.books:
        return st.input_field("floatingBasalMassBal")
    return book(rec, "floatingBasalMassBal")


def _flat_options(raw: Mapping) -> dict:
    """A namelist's options by key, MALI's namelist literals read.

    ``core.config.namelist_options``' ``{(section, key): text}``: ``.true.`` and ``.false.`` become
    bools, a quoted string its text, a number a float, and anything else stays its text.

    Args:
        raw: The options, keyed by ``(section, key)`` or by key.

    Returns:
        The options, ``{key: value}``.
    """
    out: dict = {}
    for k, v in raw.items():
        key = k[1] if isinstance(k, tuple) else k
        t = str(v).strip()
        if t.lower() in (".true.", "true", "t"):
            out[key] = True
        elif t.lower() in (".false.", "false", "f"):
            out[key] = False
        elif t[:1] in ("'", '"'):
            out[key] = t.strip("'\"")
        else:
            try:
                out[key] = float(t.replace("d", "e").replace("D", "e"))
            except ValueError:
                out[key] = t
    return out


def case_inputs(case_dir: str, grid_path: str) -> types.SimpleNamespace:
    """A case's input streams and options, and the fields each input file's stream reads.

    Args:
        case_dir: The case directory.
        grid_path: The case's input grid.

    Returns:
        ``do_restart``, ``files``, ``grid_reads``, ``inputs``, ``options``, ``pool_path``,
        ``reads``, ``sizes``, by name.
    """
    import os

    from jaxmali.core.config import namelist_options, namelist_text
    from jaxmali.core.streams import streams_from_template
    from jaxmali.solver.mali import registry

    inputs = streams_from_template(case_dir)["__forcing_streams__"]
    nl = namelist_options(namelist_text(case_dir))
    options = _flat_options(nl)
    sizes: dict = {"StrLen": 64}
    files = [s.path for s in inputs if os.path.exists(s.path)]
    # what each file's stream reads: the immutable ``input`` stream its Registry pool under the
    # case's packages, a runtime stream its ``<var>`` list. A field a file holds and no stream lists
    # is not read, and MALI's is its Registry default (a grid's ``damageMax``). A restart reads the
    # ``restart`` stream alone (`mpas_li_core.F:177-185`): its pool (``damageMax``, ``cellMask``,
    # ``simulationStartTime``, ...) from the stream's file, its ``filename_template`` at the start
    # (a restart file beside the grid), and no ``input`` stream. A case staged with the restart as
    # its grid holds no such file, and the grid is that file
    do_restart = bool(options.get("config_do_restart", False))
    pool_path = grid_path
    if do_restart:
        from jaxmali.core.streams import output_streams_from_template
        from jaxmali.solver.mali.output import file_name, xtime_to_seconds

        t0 = str(options.get("config_start_time", "")).strip("'\" ")
        rs = next((s for s in output_streams_from_template(case_dir) if s.name == "restart"), None)
        if rs is not None and rs.filename_template and t0:
            named = os.path.join(case_dir, file_name(rs.filename_template, xtime_to_seconds(t0)))
            if os.path.exists(named):
                pool_path = named
    grid_reads = set(
        registry.stream_members("restart" if do_restart else "input", registry.active_packages(nl))
    )
    reads: dict = {pool_path: grid_reads}
    return types.SimpleNamespace(
        do_restart=do_restart,
        files=files,
        grid_reads=grid_reads,
        inputs=inputs,
        options=options,
        pool_path=pool_path,
        reads=reads,
        sizes=sizes,
    )


def input_readers(files: list, pool_path: str, reads: dict, sizes: dict) -> tuple:
    """The case's field readers: a field as MALI's input streams hold it, and one file's field.

    Args:
        files: The input streams' files that exist.
        pool_path: The file the grid's stream (or the restart's) reads.
        reads: The fields each file's stream reads, by path.
        sizes: The dimension sizes the files carry: a Registry default's shape.

    Returns:
        ``(input_field, read)``.
    """
    import netCDF4

    from jaxmali.solver.mali import registry

    def read(path: str, name: str) -> np.ndarray:
        with netCDF4.Dataset(path) as d:
            d.set_auto_mask(False)
            v = d[name]
            a = np.asarray(v[0] if v.dimensions and v.dimensions[0] == "Time" else v[:])
            return a

    cache: dict = {}

    def input_field(name: str) -> np.ndarray | str:
        if name in cache:
            return cache[name]
        for p in [pool_path] + files:
            if name not in reads.get(p, ()):
                continue
            with netCDF4.Dataset(p) as d:
                has = name in d.variables
            if has:
                cache[name] = read(p, name)
                return cache[name]
        v = registry.variable(name)
        shape = tuple(sizes[d] for d in v["dimensions"] if d not in ("Time", "StrLen"))
        dv = v["default_value"]
        if v["type"] == "text":
            cache[name] = "" if dv is None else str(dv)
        else:
            fill = 0 if dv is None else float(dv)
            cache[name] = np.full(shape, fill, np.int32 if v["type"] == "integer" else np.float64)
        return cache[name]

    return input_field, read


def run_origin(
    config: "Config", do_restart: bool, initial_thickness: np.ndarray, options: dict, pool_path: str
) -> types.SimpleNamespace:
    """The run's clock origins and initial ice extent, and the forcing streams' empty caches.

    Args:
        config: The case's configuration (its calendar).
        do_restart: Whether the run restarts (``config_do_restart``).
        initial_thickness: The start's thickness [m].
        options: The namelist's options, by key.
        pool_path: The file the run's start is read from: the grid, or the restart.

    Returns:
        ``days_origin_s``, ``initial_extent``, ``sim_start``, ``spans``, ``start``, ``streams``, by
        name.
    """
    import netCDF4

    start = options.get("config_start_time", "")
    start = start.strip("'\" ") if isinstance(start, str) else ""
    streams: dict = {}
    spans: dict = {}
    # MALI's simulationStartTime: the start on a cold start, read from the restart on a restart (the
    # original run's; "no_date_available" there falls back to the start, `mpas_li_core.F:324-331`)
    sim_start, days_origin_s = start, 0.0
    if do_restart:
        with netCDF4.Dataset(pool_path) as g:
            if "simulationStartTime" in g.variables:
                g.set_auto_mask(False)
                raw = np.asarray(g["simulationStartTime"][:]).reshape(-1)
                stamp = raw.tobytes().decode().strip("\x00 ")
                if stamp and stamp != "no_date_available":
                    sim_start = stamp
        if sim_start != start:
            from jaxmali.core.calendar import stamp_seconds

            cal = getattr(config, "calendar", "noleap")
            days_origin_s = float(stamp_seconds(start, cal) - stamp_seconds(sim_start, cal))
    # the initial ice extent (cellMask bit 1): set from the thickness on a cold start only; a
    # restart carries the original run's bit (`mpas_li_mask.F:246-252`), as the model's restore
    # law reads it (`parameterizations.extent.initial_ice_extent_from_grid`)
    initial_extent = np.asarray(initial_thickness) > 0.0
    if do_restart:
        from jaxmali.parameterizations.extent import initial_ice_extent_from_grid

        carried = initial_ice_extent_from_grid(pool_path)
        if carried is not None:
            initial_extent = np.asarray(carried, bool)
    return types.SimpleNamespace(
        days_origin_s=days_origin_s,
        initial_extent=initial_extent,
        sim_start=sim_start,
        spans=spans,
        start=start,
        streams=streams,
    )
