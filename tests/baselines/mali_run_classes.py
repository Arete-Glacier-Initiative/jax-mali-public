"""Where each mechanism acts in an existing MALI run's output: the classes a run bank draws.

Each selection takes the run's fields at every cell, by record, and the grid's topology, and gives
each class's cells, the cells where that branch of the mechanism acts in MALI's fields.
``mali_run_banks.py``'s `RUN_BANKS` names a selection per bank.
"""

import numpy as np

#: MALI's cell-mask bits a selection reads (``mpas_li_mask.F``): dynamic, floating, ice and
#: grounding line.
_DYN, _FLOATING, _ICE, _GL = 2, 4, 32, 256


def ring(coc: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """The cells and their neighbours.

    Args:
        coc: ``cellsOnCell``, 0-based, -1 for none.
        cells: The cells.

    Returns:
        The cells and every neighbour of theirs, sorted.
    """
    nb = coc[cells].ravel()
    return np.union1d(cells, nb[nb >= 0])


def _sides(f: dict, topo: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where cells hold ice, where every neighbour holds ice, and where a side is open.

    Args:
        f: MALI's fields at the record, ``thickness`` among them.
        topo: The grid's ``coc`` (``cellsOnCell``, 0-based, -1 for none) and ``noc``
            (``nEdgesOnCell``).

    Returns:
        Whether each cell holds ice, whether each of its neighbours does (a side the grid leaves
        open counting as one that does), and whether one of its sides is open.
    """
    coc, noc = topo["coc"], topo["noc"]
    slot = np.arange(coc.shape[1])[None, :] < noc[:, None]
    iced = f["solve.thickness"] > 0.0
    nb_iced = np.where(slot & (coc >= 0), iced[np.where(coc >= 0, coc, 0)], True)
    return iced, nb_iced.all(axis=1), (slot & (coc < 0)).any(axis=1)


def boundary_cells(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """The strain rates' cells on the domain boundary: ice on a cell with an open side.

    Args:
        f: MALI's fields at the record.
        topo: The grid's ``coc`` (``cellsOnCell``, 0-based, -1 for none) and ``noc``
            (``nEdgesOnCell``).

    Returns:
        Each class's cells, grounded and floating.
    """
    iced, _nb_iced, open_side = _sides(f, topo)
    floating = (f["solve.cellMask"] & _FLOATING) != 0
    return {
        "domain_boundary_grounded": np.flatnonzero(open_side & iced & ~floating),
        "domain_boundary_floating": np.flatnonzero(open_side & iced & floating),
    }


def _neighbours(topo: dict) -> tuple[np.ndarray, np.ndarray]:
    """Each cell's neighbour slots that hold a cell, and the slots' cells with 0 where none.

    Args:
        topo: The grid's ``coc`` (``cellsOnCell``, 0-based, -1 for none) and ``noc``
            (``nEdgesOnCell``).

    Returns:
        Whether each slot holds a neighbour, and the neighbour in each slot (0 where none).
    """
    coc, noc = topo["coc"], topo["noc"]
    slot = (np.arange(coc.shape[1])[None, :] < noc[:, None]) & (coc >= 0)
    return slot, np.where(slot, coc, 0)


def _damage_classes(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """Where each rule of MALI's damage step acts in the run's fields, at every cell.

    Args:
        f: MALI's fields by record: the step's start (``start.<field>``) and its end
            (``step.<field>``).
        topo: The grid's ``coc`` (``cellsOnCell``, 0-based, -1 for none) and ``noc``
            (``nEdgesOnCell``).

    Returns:
        Each class as a mask on the cells: floating damage capped, grown, healed and at zero,
        floating ice beside grounded ice, grounded damage zeroed, and damage kept where the step
        then calved.
    """
    slot, safe = _neighbours(topo)
    cm = f["step.cellMask"]
    ice, floating = (cm & _ICE) != 0, (cm & _FLOATING) != 0
    grounded = ice & ~floating
    d0, d1 = f["start.damage"], f["step.damage"]
    return {
        "capped": floating & (d1 == 1.0),
        "grown": floating & (d1 > d0) & (d1 < 1.0),
        "healed": floating & (d1 < d0) & (d1 > 0.0),
        "floating_zero": floating & (d1 == 0.0),
        "beside_grounded": floating & (slot & grounded[safe]).any(axis=1),
        "grounded_zeroed": grounded & (d0 > 0.0),
        "kept_where_calved": (f["step.calvingThickness"] > 0.0) & (d1 > 0.0),
    }


def damage_cells(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """The damage step's cells, each with every neighbour on its own rank: where each rule acts.

    MALI's damage depends on its decomposition at a cell beside another rank's (a halo cell's shelf
    melt is 0 on its rank), so only cells whose neighbours are all on their rank are drawn.

    Args:
        f: MALI's fields by record: the step's start (``start.<field>``), its end
            (``step.<field>``) and the run's ranks (``ranks.cellProcID``).
        topo: The grid's ``coc`` (``cellsOnCell``, 0-based, -1 for none) and ``noc``
            (``nEdgesOnCell``).

    Returns:
        Each class's cells: floating damage capped, grown, healed and at zero, floating ice beside
        grounded ice, grounded damage zeroed, and damage kept where the step then calved.
    """
    slot, safe = _neighbours(topo)
    proc = f["ranks.cellProcID"]
    own = (np.where(slot, proc[safe], proc[:, None]) == proc[:, None]).all(axis=1)
    return {name: np.flatnonzero(own & where) for name, where in _damage_classes(f, topo).items()}


def gl_extrapolate_cells(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """The grounding line's cells under ``config_damage_gl_setting = 'extrapolate'``.

    MALI sets a grounding-line cell's damage to the mean of its floating neighbours' over its
    ``nEdgesOnCell`` slots, every floating cell counted, dynamic or not
    (`mpas_li_calving.F:3700-3727`, `:3892-3924`). That mean reads the floating neighbours'
    damage after the transport, which carries in their neighbours' damage, a grounding-line cell's
    among them its own mean over the next ring's. Each drawn cell therefore has every cell within
    three rings on its own rank of the run's decomposition (``partition.cellProcID``), since a cell
    its rank holds as a halo cell reads a shelf melt of 0 (`mpas_li_iceshelf_melt.F:1368-1372`).

    Args:
        f: MALI's fields by record: the step's end (``step.<field>``) and the run's decomposition
            (``partition.cellProcID``).
        topo: The grid's ``coc`` (``cellsOnCell``, 0-based, -1 for none) and ``noc``
            (``nEdgesOnCell``).

    Returns:
        Each class's cells: grounding-line cells with one floating neighbour, with several, with a
        floating neighbour that is not dynamic, and with floating neighbours beside one that is not
        floating (grounded or ice-free), which a mean over every neighbour would count.
    """
    slot, safe = _neighbours(topo)
    part = f["partition.cellProcID"]
    near = (slot & (part[safe] != part[:, None])).any(axis=1)
    for _ in range(2):  # a cell within three rings on another rank: one within two beside it
        near = near | (slot & near[safe]).any(axis=1)
    own = ~near
    cm = f["step.cellMask"]
    ice, floating = (cm & _ICE) != 0, (cm & _FLOATING) != 0
    floating = ice & floating
    gl = (cm & _GL) != 0
    n_floating = (slot & floating[safe]).sum(axis=1)
    still = floating & ((cm & _DYN) == 0)
    other = slot & ~floating[safe]
    return {
        name: np.flatnonzero(own & gl & where)
        for name, where in {
            "one_floating": n_floating == 1,
            "several_floating": n_floating > 1,
            "floating_not_dynamic": (slot & still[safe]).any(axis=1),
            "beside_other": (n_floating > 0) & other.any(axis=1),
        }.items()
    }


def partition_damage_cells(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """The damage step's cells that a decomposition the run did not use puts beside another rank's.

    On a run at one rank no cell reads a halo. At the ranks of ``partition.cellProcID`` (MALI's
    decomposition file for that count) these cells sit beside another rank's, where MALI's rank
    reads a halo cell's shelf melt as 0 (`mpas_li_iceshelf_melt.F:1368-1372`): each class of the
    damage step there, and the cells into which a floating neighbour across the partition with
    shelf melt flows, in some layer, at the step's velocity. Grounded damage zeroed is not drawn: in
    hist_08's run it acts at 9 cells, none beside another rank's at 16.

    Args:
        f: MALI's fields by record: the step's start (``start.<field>``), its end
            (``step.<field>``) and the decomposition (``partition.cellProcID``).
        topo: The grid's ``coc`` (``cellsOnCell``, 0-based, -1 for none), ``noc``
            (``nEdgesOnCell``) and ``coe`` (``cellsOnEdge``, 0-based, -1 for none).

    Returns:
        Each class's cells: floating damage capped, grown, healed and at zero, floating ice beside
        grounded ice, damage kept where the step then calved, and the cells a melting neighbour
        across the partition flows into.
    """
    slot, safe = _neighbours(topo)
    part = f["partition.cellProcID"]
    beside = (slot & (part[safe] != part[:, None])).any(axis=1)
    classes = _damage_classes(f, topo)
    del classes["grounded_zeroed"]
    coe = topo["coe"]
    edge = (coe >= 0).all(axis=1)
    i, j = coe[edge, 0], coe[edge, 1]
    across = part[i] != part[j]
    melting = ((f["start.cellMask"] & _FLOATING) != 0) & (f["step.floatingBasalMassBal"] != 0.0)
    u = f["step.layerNormalVelocity"][edge]  # positive from the edge's first cell to its second
    inflow = np.zeros(part.size, bool)
    inflow[j[across & melting[i] & (u > 0.0).any(axis=1)]] = True
    inflow[i[across & melting[j] & (u < 0.0).any(axis=1)]] = True
    classes["halo_inflow"] = inflow
    return {name: np.flatnonzero(beside & where) for name, where in classes.items()}


def _drained_split(f: dict, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Where MALI's basal term drops a step's drained melt, and where it carries it.

    MALI's base is the grounded or floating basal term on the step start's mask; its drained form
    subtracts each level's drained melt (``mpas_li_advection.F:571-602``).

    Args:
        f: MALI's fields by record: the run's start (``start.<field>``) and each step's end
            (``step<n>.<field>``).
        step: The step, from 1.

    Returns:
        The columns whose basal term is the base where a drained melt is nonzero, and those whose
        basal term is the drained form.
    """
    start = "start" if step == 1 else f"step{step - 1}"
    cm, s = f[f"{start}.cellMask"], f"step{step}."
    ice, floating = (cm & _ICE) != 0, (cm & _FLOATING) != 0
    base = np.where(ice & ~floating, f[s + "groundedBasalMassBal"], 0.0)
    base = np.where(floating, f[s + "floatingBasalMassBal"], base)
    drained, b = f[s + "drainedInternalMeltRate"], f[s + "basalMassBal"]
    sub = base.copy()
    for level in range(drained.shape[1]):
        sub = sub - drained[:, level]
    has = np.any(drained != 0.0, axis=1)
    return has & (b == base) & (b != sub), has & (b == sub)


def drained_cells(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """The drained melt's columns over the run's steps: where each form is MALI's.

    Args:
        f: MALI's fields by record, as `_drained_split` reads them.
        topo: The grid's ``coc`` (unused: the classes are columns).

    Returns:
        The columns whose basal term drops the drained melt at some step, and those that carry it
        at every step.
    """
    del topo
    steps = range(1, sum(k.endswith(".deltat") for k in f) + 1)
    excluded = np.zeros(f["start.thickness"].size, bool)
    carried = np.ones(f["start.thickness"].size, bool)
    for step in steps:
        dropped, kept = _drained_split(f, step)
        excluded |= dropped
        carried &= kept
    return {"excluded": np.flatnonzero(excluded), "carried": np.flatnonzero(carried)}


#: The fields of a record of the lapse rule's run
def film_cells(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """The cells of each class of MALI's basal film update in its restart run's first step.

    The start is MALI's restart file, the step its first full-step record. On grounded ice: a film
    the freeze-on exhausts to exactly 0 (MALI backs the bed off the pressure-melting point), one it
    leaves as a residue below 1e-12 m (MALI does not), a film that grows, one that freezes on and
    keeps water, and a dry bed; and floating ice, where the film is not updated.

    Args:
        f: The run's fields, at every cell.
        topo: The grid's topology (unused: the classes are columns).

    Returns:
        Each class's cells.
    """
    del topo
    h, w0 = f["start.thickness"], f["start.basalWaterThickness"]
    w1, gb = f["step.basalWaterThickness"], f["step.groundedBasalMassBal"]
    floating = (f["start.cellMask"] & _FLOATING) != 0
    grounded = (h > 0.0) & ~floating
    return {
        name: np.flatnonzero(m)
        for name, m in {
            "exhausted_to_zero": grounded & (w0 > 0.0) & (w1 == 0.0),
            "residue": grounded & (w0 > 0.0) & (w1 > 0.0) & (w1 < 1.0e-12),
            "melting": grounded & (gb < 0.0),
            "freezing_on_a_film_left": grounded & (gb > 0.0) & (w1 >= 1.0e-12),
            "dry": grounded & (w0 == 0.0) & (w1 == 0.0),
            "floating": (h > 0.0) & floating,
        }.items()
    }


def melt_strip(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """The cells of two strips along the MISMIP+ domain, by the melt law's branch at step 1.

    MALI multiplies the law by the connected-ocean mask (``mpas_li_iceshelf_melt.F:544``), a flood
    fill from the ice-free ocean through floating ice, so a patch holds MALI's melt only where its
    own cells join each floating cell to the open ocean. A strip along the flow, from the ice divide
    to the ice-free ocean at its end, does: the shelf is continuous along it. One strip runs down
    the middle, two cells wide; the other along the south wall, three cells wide, where the shelf
    thins and its draft rises above the law's ``z0``.

    Args:
        f: The run's fields, at every cell.
        topo: The grid's topology.

    Returns:
        Each class's cells in the strips: floating with a melting draft, floating with a draft above
        ``z0`` (clamped to zero), grounded, and ice-free ocean.
    """
    del topo
    y, h, bed = f["grid.yCell"], f["r0.thickness"], f["grid.bedTopography"]
    strip = (np.abs(y - 0.5 * (y.min() + y.max())) < 2500.0) | (y - y.min() < 5000.0)
    floating = (f["r0.cellMask"] & 4) != 0
    melting = f["r1.floatingBasalMassBal"] != 0.0
    classes = {
        "floating_melting": strip & floating & melting,
        "floating_shallow_draft": strip & floating & ~melting,
        "grounded": strip & (h > 0.0) & ~floating,
        "ice_free_ocean": strip & (h <= 0.0) & (bed < 0.0),
    }
    return {name: np.flatnonzero(at) for name, at in classes.items()}


def cap_cells(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """The cells of the uncapped startup record by what MALI's velocity cap does to them.

    The capped run and its twin solve the same startup state, the cap not read before the solve
    (``mpas_li_velocity.F:646``), so the twin's record is what the cap read. A cell is capped where
    its largest interface speed exceeds the cap; an edge with one capped cell is scaled by its two
    cells' speed-weighted factor, which with a still cell beside it is the capped cell's own.

    Args:
        f: The runs' fields, at every cell or edge.
        topo: The grid's topology.

    Returns:
        Each class's cells: capped, moving beside a capped cell, still beside one, and moving with
        no capped neighbour.
    """
    speed = np.sqrt(f["free.uReconstructX"] ** 2 + f["free.uReconstructY"] ** 2).max(axis=1)
    capped = speed > f["threshold"]
    pair = topo["coe"][(topo["coe"] >= 0).all(axis=1)]
    mixed = pair[capped[pair].any(axis=1) & ~capped[pair].all(axis=1)]
    beside = np.zeros(capped.size, bool)
    beside[mixed.ravel()] = True
    beside &= ~capped
    still = speed == 0.0
    classes = {
        "capped": capped,
        "moving_beside_capped": beside & ~still,
        "still_beside_capped": beside & still,
        "free": ~capped & ~beside & ~still,
    }
    return {name: np.flatnonzero(at) for name, at in classes.items()}


def cap_friction_cells(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """`cap_cells`'s classes, and the cells with basal friction the cap scales and leaves.

    MALI's friction flux follows the cap (``li_basal_friction``, ``mpas_li_velocity.F:677``,
    ``mpas_li_thermal.F:1754-1759``), so a capped grounded cell's flux is its capped basal
    speed's.

    Args:
        f: The runs' fields, at every cell or edge.
        topo: The grid's topology.

    Returns:
        Each class's cells.
    """
    classes = cap_cells(f, topo)
    speed = np.sqrt(f["free.uReconstructX"] ** 2 + f["free.uReconstructY"] ** 2).max(axis=1)
    friction = f["free.basalFrictionFlux"] > 0.0
    classes["capped_friction"] = np.flatnonzero(friction & (speed > f["threshold"]))
    classes["free_friction"] = np.flatnonzero(friction & (speed <= f["threshold"]))
    return classes


def boundary_mask_cells(f: dict, topo: dict) -> dict[str, np.ndarray]:
    """The cells of the vertices where the two boundary branches of MALI's vertex mask act.

    The Dirichlet special case: a vertex whose word raises the Albany margin neighbour bit, which
    on a vertex only that case writes. The validity guard: a vertex with an Albany-active cell and
    a cell outside the domain, which MALI leaves inactive.

    Args:
        f: The run's fields, at every cell and vertex.
        topo: The grid's topology.

    Returns:
        Each class's cells: every cell in the domain of each of its vertices.
    """
    active, margin_neighbour = 64, 128
    cm, vm, cov = f["step.cellMask"], f["step.vertexMask"], topo["cov"]
    vertices = {
        "dirichlet_special_case": (vm & margin_neighbour) != 0,
        "validity_guard": ((np.append(cm, 0)[cov] & active) != 0).any(axis=1)
        & (cov < 0).any(axis=1)
        & ((vm & active) == 0),
    }
    return {name: np.unique(cov[at][cov[at] >= 0]) for name, at in vertices.items()}
