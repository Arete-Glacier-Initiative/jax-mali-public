"""Banks of existing MALI run directories, for ``capture_mali_bank.py``.

A run bank (`RUN_BANKS`) reads a run MALI made before, at a sample of cells where each class of the
mechanism acts in its output, or at patches of cells that carry their stencils, re-indexed as a grid
of their own. Each output's MALI build is read from its version attribute and must be the commit
named, and the run's image, where its ``meta.txt`` names one, the image named.
"""

import hashlib
import json
import pathlib
import re
import sys
from typing import TYPE_CHECKING

import netCDF4
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import core
from mali_run_classes import (
    boundary_mask_cells,
    cap_cells,
    cap_friction_cells,
    damage_cells,
    drained_cells,
    film_cells,
    gl_extrapolate_cells,
    melt_strip,
    partition_damage_cells,
    ring,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Any


def option(text: str, name: str) -> str:
    """One option's value as a namelist writes it.

    Args:
        text: The namelist.
        name: The option.

    Returns:
        Its value.

    Raises:
        SystemExit: The option is not on exactly one line.
    """
    found = re.findall(rf"^\s*{name}\s*=\s*(.*?)\s*$", text, re.MULTILINE)
    if len(found) != 1:
        raise SystemExit(f"{name}: on {len(found)} lines of the namelist, not one")
    return found[0]


def _patch_mesh(
    ds: netCDF4.Dataset, cells: np.ndarray
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """A patch of a grid as MPAS's grid fields: its cells, their edges and vertices, re-indexed.

    Indices are 1-based with 0 for a cell or an edge outside the patch. An edge whose first cell is
    outside the patch lists its inside cell first, its angle unturned; an edge the grid leaves open
    keeps its order. A patch's results hold at cells whose neighbours are all in it.

    Args:
        ds: The grid.
        cells: The patch's cells, 0-based and sorted.

    Returns:
        The patch's fields by name, and its edges and its vertices in the grid, in the patch's
        order.
    """
    noc = np.asarray(ds["nEdgesOnCell"][:])
    eoc, coc, coe = (
        np.asarray(ds[v][:]) - 1 for v in ("edgesOnCell", "cellsOnCell", "cellsOnEdge")
    )
    width = int(noc[cells].max())
    slot = np.arange(width)[None, :] < noc[cells][:, None]
    edges = np.unique(eoc[cells, :width][slot])
    new_cell = np.zeros(coc.shape[0] + 1, np.int32)
    new_cell[cells] = np.arange(1, cells.size + 1)
    new_edge = np.zeros(coe.shape[0] + 1, np.int32)
    new_edge[edges] = np.arange(1, edges.size + 1)
    pair = new_cell[coe[edges]]
    swap = (pair[:, 0] == 0) & (coe[edges, 0] >= 0)
    pair[swap] = pair[swap][:, ::-1]
    voc, cov = (np.asarray(ds[v][:]) - 1 for v in ("verticesOnCell", "cellsOnVertex"))
    vertices = np.unique(voc[cells, :width][slot])
    mesh = {
        "nEdgesOnCell": noc[cells],
        "edgesOnCell": np.where(slot, new_edge[eoc[cells, :width]], 0),
        "cellsOnCell": np.where(slot, new_cell[coc[cells, :width]], 0),
        "cellsOnEdge": pair,
        "cellsOnVertex": new_cell[cov[vertices]],
    }
    for name in ("areaCell", "xCell", "yCell", "zCell", "indexToCellID"):
        mesh[name] = np.asarray(ds[name][:])[cells]
    for name in ("dcEdge", "dvEdge", "angleEdge", "xEdge", "yEdge", "zEdge"):
        mesh[name] = np.asarray(ds[name][:])[edges]
    mesh["layerThicknessFractions"] = np.asarray(ds["layerThicknessFractions"][:])
    return mesh, edges, vertices


def _classes(
    chosen: dict[str, np.ndarray], per_class: int | None, seed: int
) -> dict[str, np.ndarray]:
    """Up to ``per_class`` cells of each class, drawn without replacement.

    Args:
        chosen: Each class's cells.
        per_class: The most cells a class keeps, or None for every one.
        seed: The draw's seed.

    Returns:
        Each class's drawn cells, sorted.

    Raises:
        SystemExit: A class has no cell.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for name, cells in chosen.items():
        if cells.size == 0:
            raise SystemExit(f"no cell where {name} acts")
        keep = cells.size if per_class is None else min(per_class, cells.size)
        out[name] = np.sort(rng.choice(cells, keep, replace=False))
    return out


#: The fields of a step of the drained melt's run
_DRAINED_FIELDS = [
    "drainedInternalMeltRate",
    "basalMassBal",
    "groundedBasalMassBal",
    "floatingBasalMassBal",
    "layerNormalVelocity",
    "calvingThickness",
    "sfcMassBalApplied",
    "basalMassBalApplied",
    "thickness",
    "cellMask",
    "deltat",
]


#: The velocity cap's fields, each written after the cap (``mpas_li_velocity.F:648``), the
#: friction flux formed after it (``:677``)
_CAP_FIELDS = ["uReconstructX", "uReconstructY", "normalVelocity", "basalFrictionFlux"]
#: The vertical grid MALI's setup forms (``li_setup_vertical_grid``) and writes
_VERTICAL_GRID = [
    "layerThicknessFractions",
    "layerCenterSigma",
    "layerInterfaceSigma",
    "layerInterfaceFractions",
]

#: Banks of existing run directories (a run as its box copied it out, its case beside it): a sample
#: of cells, or a patch, the cells with ``rings`` of neighbours around them, where the mechanism
#: acts in MALI's output. Every output read must name MALI's commit (its ``git_version``), and a
#: run whose ``meta.txt`` names an image must name the one given, the image that builds that commit
#: (``settings.sh``). The options are the run's own namelist's where it holds one.
RUN_BANKS: "dict[str, Any]" = {
    "damage": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "records": {
            "start": (
                "output_fullstep_2000.nc",
                0,
                [
                    "thickness",
                    "damage",
                    "uReconstructX",
                    "uReconstructY",
                    "stiffnessFactor",
                    "cellMask",
                ],
            ),
            "step": (
                "output_fullstep_2001.nc",
                0,
                [
                    "damage",
                    "floatingBasalMassBal",
                    "sfcMassBalApplied",
                    "basalMassBalApplied",
                    "deltat",
                    "thickness",
                    "layerNormalVelocity",
                    "calvingThickness",
                    "restoreThickness",
                    "cellMask",
                ],
            ),
            "ranks": ("output_state_2000.nc", 0, ["cellProcID"]),
        },
        "select": damage_cells,
        "rings": 3,
        "per_class": 12,
        "grid": ["bedTopography", "damageMax"],
        "options": [
            "config_calculate_damage",
            "config_preserve_damage",
            "config_damage_preserve_threshold",
            "config_damage_gl_setting",
            "config_default_flowParamA",
            "config_flowLawExponent",
            "config_ice_density",
            "config_ocean_density",
            "config_sea_level",
            "config_dynamic_thickness",
            "config_do_restart",
        ],
    },
    "damage_np1": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "records": {
            "start": (
                "output/output_fullstep_2000.nc",
                0,
                [
                    "thickness",
                    "damage",
                    "uReconstructX",
                    "uReconstructY",
                    "stiffnessFactor",
                    "cellMask",
                ],
            ),
            "step": (
                "output/output_fullstep_2001.nc",
                0,
                [
                    "damage",
                    "floatingBasalMassBal",
                    "sfcMassBalApplied",
                    "basalMassBalApplied",
                    "deltat",
                    "thickness",
                    "layerNormalVelocity",
                    "calvingThickness",
                    "restoreThickness",
                    "cellMask",
                ],
            ),
        },
        "partition": "graph.info.part.16",
        "select": partition_damage_cells,
        "rings": 3,
        "per_class": 12,
        "grid": ["bedTopography", "damageMax"],
        "lines": {
            "albany_cells": [
                ("log.albany.0000.out", "elements of the triangular grid are stored on this")
            ],
        },
        "options": [
            "config_calculate_damage",
            "config_preserve_damage",
            "config_damage_preserve_threshold",
            "config_damage_gl_setting",
            "config_default_flowParamA",
            "config_flowLawExponent",
            "config_ice_density",
            "config_ocean_density",
            "config_sea_level",
            "config_dynamic_thickness",
            "config_do_restart",
        ],
    },
    "damage_gl_extrapolate": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "records": {
            "start": (
                "output/output_fullstep_2000.nc",
                0,
                [
                    "thickness",
                    "damage",
                    "uReconstructX",
                    "uReconstructY",
                    "stiffnessFactor",
                    "cellMask",
                ],
            ),
            "step": (
                "output/output_fullstep_2001.nc",
                0,
                [
                    "damage",
                    "floatingBasalMassBal",
                    "sfcMassBalApplied",
                    "basalMassBalApplied",
                    "deltat",
                    "thickness",
                    "layerNormalVelocity",
                    "calvingThickness",
                    "restoreThickness",
                    "cellMask",
                ],
            ),
        },
        "partition": "graph.info.part.16",
        "select": gl_extrapolate_cells,
        "rings": 4,
        "per_class": 12,
        "grid": ["bedTopography", "damageMax"],
        "options": [
            "config_calculate_damage",
            "config_preserve_damage",
            "config_damage_preserve_threshold",
            "config_damage_gl_setting",
            "config_default_flowParamA",
            "config_flowLawExponent",
            "config_ice_density",
            "config_ocean_density",
            "config_sea_level",
            "config_dynamic_thickness",
            "config_do_restart",
        ],
    },
    "masks_boundary": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "records": {
            "step": ("output.nc", 5, ["thickness", "cellMask", "vertexMask", "edgeMask"]),
        },
        "select": boundary_mask_cells,
        "rings": 4,
        "per_class": 4,
        "grid": ["bedTopography", "dirichletVelocityMask"],
        "options": [
            "config_dynamic_thickness",
            "config_ice_density",
            "config_ocean_density",
            "config_sea_level",
        ],
    },
    "film_exhaustion": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "records": {
            "start": (
                "../rst.2008-01-01.nc",
                0,
                [
                    "temperature",
                    "thickness",
                    "basalTemperature",
                    "basalWaterThickness",
                    "heatDissipation",
                    "basalFrictionFlux",
                    "basalHeatFlux",
                    "cellMask",
                ],
            ),
            "step": (
                "output_fullstep_2008.nc",
                0,
                [
                    "basalTemperature",
                    "basalWaterThickness",
                    "groundedBasalMassBal",
                    "deltat",
                ],
            ),
        },
        "select": film_cells,
        "rings": 0,
        "per_class": 12,
        "grid": ["layerThicknessFractions", "surfaceAirTemperature"],
        "options": [
            "config_ice_density",
            "config_ocean_density",
            "config_thermal_thickness",
            "config_thermal_solver",
            "config_do_restart",
        ],
    },
    "drained_melt": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "records": {
            "start": ("output_state_2000.nc", 0, ["thickness", "cellMask"]),
            **{f"step{k + 1}": ("output_fullstep_2000.nc", k, _DRAINED_FIELDS) for k in range(12)},
        },
        "select": drained_cells,
        "rings": 1,
        "per_class": 24,
        "grid": [],
        "options": [
            "config_thermal_thickness",
            "config_ice_density",
            "config_thermal_calculate_bmb",
            "config_do_restart",
        ],
    },
    "mismip_melt": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "records": {
            "r0": ("output.nc", 0, ["thickness", "cellMask"]),
            "r1": ("output.nc", 1, ["thickness", "cellMask", "floatingBasalMassBal"]),
            "r2": ("output.nc", 2, ["floatingBasalMassBal"]),
        },
        "select": melt_strip,
        "rings": 1,
        "per_class": None,
        "grid": ["bedTopography", "yCell"],
        "options": [
            "config_basal_mass_bal_float",
            "config_ice_density",
            "config_ocean_density",
            "config_sea_level",
            "config_thermal_thickness",
            "config_dt",
            "config_adaptive_timestep",
        ],
    },
    "velocity_cap": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "records": {
            "capped": ("output.nc", 0, _CAP_FIELDS),
            "free": ("../cap_high_2km/output.nc", 0, [*_CAP_FIELDS, "betaSolve", "cellMask"]),
        },
        "select": cap_cells,
        "threshold": "config_unrealistic_velocity",
        "rings": 1,
        "per_class": 8,
        "grid": [],
        "options": ["config_unrealistic_velocity", "config_velocity_solver"],
    },
    "velocity_cap_friction": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "records": {
            "capped": ("output.nc", 0, _CAP_FIELDS),
            "free": (
                "../../../../owed1/r1/runs/cap_high_2km/output.nc",
                0,
                [*_CAP_FIELDS, "betaSolve", "cellMask"],
            ),
        },
        "select": cap_friction_cells,
        "threshold": "config_unrealistic_velocity",
        "rings": 1,
        "per_class": 8,
        "grid": [],
        "options": ["config_unrealistic_velocity", "config_velocity_solver"],
    },
    "vertical_grid_setup": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "records": {
            "cold": ("output.nc", 0, _VERTICAL_GRID),
            "restart": ("../vg_restart/output.nc", 0, _VERTICAL_GRID),
            "restart_read": ("../vg_restart/rst.0002.nc", 0, ["layerThicknessFractions"]),
        },
        "case_records": {
            "refused": ("../vg_refuse/landice_grid.nc", 0, ["layerThicknessFractions"]),
        },
        "lines": {
            "restart": [("../vg_restart/namelist.landice", "config_do_restart")],
            "refused": [
                ("../vg_refuse/namelist.landice", "config_do_restart"),
                ("../vg_refuse/log.landice.0000.out", "ERROR"),
                ("../vg_refuse/run_staged.log", "MALI_EXIT_CODE"),
            ],
        },
        "select": None,
        "rings": 0,
        "per_class": None,
        "grid": ["layerThicknessFractions"],
        "options": ["config_do_restart", "config_start_time", "config_run_duration"],
    },
}


def _at(
    var: netCDF4.Variable,
    record: int,
    cells: np.ndarray | None,
    patch: "Sequence[np.ndarray] | None" = None,
) -> np.ndarray:
    """A field at one record (if it has a time axis), at the cells, edges or vertices it lies on.

    Args:
        var: The field.
        record: The record.
        cells: The cells, or None for every one.
        patch: A patch's edges and vertices, or None for every one.

    Returns:
        The values.
    """
    value = np.asarray(var[record] if var.dimensions[0] == "Time" else var[:])
    if "nCells" in var.dimensions and cells is not None:
        return value[cells]
    for dim, at in zip(("nEdges", "nVertices"), patch or (None, None)):
        if dim in var.dimensions and at is not None:
            return value[at]
    return value


def _run_build(spec: dict, run: pathlib.Path, datasets: dict[str, netCDF4.Dataset]) -> dict:
    """A run's record and each output's MALI build, checked against the bank's.

    A run of the harness (``tools/mali_reference/run_staged.sh``) records its build in
    ``mali_reference.json`` beside its outputs or, for an output in a directory of the run's, in the
    run's directory, each file's checked; an earlier run names its image in ``meta.txt``.

    Args:
        spec: The bank's entry in `RUN_BANKS`.
        run: The run's directory.
        datasets: The outputs read, by file name.

    Returns:
        The run's build as its bank's leaves hold it: the image and start lines of its ``meta.txt``
        (none where it has none), each output's ``git_version``, and the harness's record beside
        each output that has one, where any has.

    Raises:
        SystemExit: An output is not MALI's commit named, or the run's ``meta.txt`` or harness
            record names another image or commit.
    """
    meta = (run / "meta.txt").read_text() if (run / "meta.txt").exists() else ""
    if "image " in meta and f"image {spec['image']}" not in meta:
        raise SystemExit(f"{run.name}: not the image {spec['image']}")
    references = {}
    for name in datasets:
        places = ((run / name).parent / "mali_reference.json", run / "mali_reference.json")
        record = next((place for place in places if place.exists()), None)
        if record is None:
            continue
        references[name] = json.loads(record.read_text())
        if (references[name]["image_digest"], references[name]["mali_commit"]) != (
            spec["image"],
            spec["mali_commit"],
        ):
            raise SystemExit(f"{name}: the harness ran {references[name]['image_digest']}")
    versions = {name: str(getattr(ds, "git_version", "")) for name, ds in datasets.items()}
    for name, version in versions.items():
        if not version.endswith(f"-g{spec['mali_commit'][:10]}"):
            raise SystemExit(f"{name}: MALI {version!r}, not {spec['mali_commit'][:10]}")
    build = {
        "meta": [line for line in meta.splitlines() if line.startswith(("image", "started"))],
        "git_version": versions,
    }
    if references:
        build["harness"] = references
    return build


def _draw(
    spec: dict, whole: dict, topo: dict, g: netCDF4.Dataset
) -> tuple[dict, np.ndarray | None, list | None]:
    """The bank's cells: each class drawn where it acts in MALI's fields, with a patch's rings.

    A bank whose fields lie on no cell (``select`` None, the vertical grid's) draws none.

    Args:
        spec: The bank's entry in `RUN_BANKS`.
        whole: MALI's fields at every cell, by record.
        topo: The grid's topology.
        g: The grid.

    Returns:
        The draw's arrays (``cells``, ``class.<name>``, and a patch's ``mesh.<field>`` and
        ``core``), the cells (None for every one), and a patch's edges and vertices (None for
        none).
    """
    if spec["select"] is None:
        return {}, None, None
    chosen = _classes(spec["select"](whole, topo), spec["per_class"], seed=0)
    core_cells = np.unique(np.concatenate(list(chosen.values())))
    cells = core_cells
    for _ in range(spec["rings"]):
        cells = ring(topo["coc"], cells)
    arrays, patch = {"cells": cells}, None
    if spec["rings"]:
        mesh, *patch = _patch_mesh(g, cells)
        arrays.update({f"mesh.{k}": v for k, v in mesh.items()})
        arrays["core"] = np.searchsorted(cells, core_cells)
    arrays.update({f"class.{k}": np.searchsorted(cells, v) for k, v in chosen.items()})
    return arrays, cells, patch


def _partition(spec: dict, case: pathlib.Path) -> dict[str, np.ndarray]:
    """The decomposition a bank's draw reads: each cell's rank in a partition file of the case's.

    Args:
        spec: The bank's entry in `RUN_BANKS`; its ``partition``, where it has one, names MALI's
            block decomposition file (``graph.info.part.<ranks>``, one rank per cell).
        case: The case's directory, the file named from it.

    Returns:
        ``partition.cellProcID``, each cell's rank, or nothing where the bank names no file.
    """
    if "partition" not in spec:
        return {}
    return {"partition.cellProcID": np.loadtxt(case / spec["partition"], dtype=np.int64)}


def _lines(spec: dict, run: pathlib.Path) -> dict[str, list[str]]:
    """The lines of the runs' files a bank keeps: a refusal, a namelist's setting.

    Args:
        spec: The bank's entry in `RUN_BANKS`.
        run: The run's directory, the files named from it.

    Returns:
        Each label's lines, those of each file that hold its pattern, in the file's order.
    """
    return {
        label: [
            line.strip()
            for path, pattern in sources
            for line in (run / path).read_text().splitlines()
            if pattern in line
        ]
        for label, sources in spec.get("lines", {}).items()
    }


def collect_run(bank: str, run: pathlib.Path, case: pathlib.Path) -> tuple[dict, dict]:
    """A bank of an existing run directory: its leaves and arrays.

    Args:
        bank: The bank, a key of `RUN_BANKS`.
        run: The run's directory.
        case: The case it ran.

    Returns:
        The leaves, and the arrays by name: ``<record>.<field>`` and ``grid.<field>`` at the bank's
        cells (a field on edges at a patch's edges), ``cells`` (their indices in the run's grid),
        ``class.<name>`` (each class's positions in ``cells``), and a patch's ``mesh.<field>`` and
        ``core`` (the drawn cells' positions in ``cells``); a bank of fields on no cell holds them
        whole. The leaves hold the lines of the runs' files the bank names.
    """
    spec = RUN_BANKS[bank]
    text = next(
        d / "namelist.landice" for d in (run, case) if (d / "namelist.landice").exists()
    ).read_text()
    datasets = {name: netCDF4.Dataset(run / name) for name, _k, _f in spec["records"].values()}
    build = _run_build(spec, run, datasets)
    records = {**spec["records"], **spec.get("case_records", {})}
    datasets.update(
        {
            name: netCDF4.Dataset(case / name)
            for name, _k, _f in spec.get("case_records", {}).values()
        }
    )
    with netCDF4.Dataset(case / "landice_grid.nc") as g:
        for ds in (g, *datasets.values()):
            ds.set_auto_mask(False)
        topo = {
            "coc": np.asarray(g["cellsOnCell"][:]) - 1,
            "noc": np.asarray(g["nEdgesOnCell"][:]),
            "coe": np.asarray(g["cellsOnEdge"][:]) - 1,
            "cov": np.asarray(g["cellsOnVertex"][:]) - 1,
        }
        whole: dict[str, Any] = {
            f"{label}.{field}": _at(datasets[name][field], k, None)
            for label, (name, k, fields) in records.items()
            for field in fields
        }
        whole.update({f"grid.{name}": _at(g[name], 0, None) for name in spec["grid"]})
        partition = _partition(spec, case)
        whole.update(partition)
        if "threshold" in spec:
            whole["threshold"] = float(option(text, spec["threshold"]))
        arrays, cells, patch = _draw(spec, whole, topo, g)
        arrays.update({f"grid.{name}": _at(g[name], 0, cells, patch) for name in spec["grid"]})
        arrays.update({name: ranks[cells] for name, ranks in partition.items()})
        for label, (name, k, fields) in records.items():
            arrays.update({f"{label}.{f}": _at(datasets[name][f], k, cells, patch) for f in fields})
    for ds in datasets.values():
        ds.close()
    leaves = {
        "arrays": core.array_leaves(arrays),
        "run": {
            "meta": build["meta"],
            "git_version": build["git_version"],
            "namelist": "run" if (run / "namelist.landice").exists() else "case",
            "file_bytes": {
                name: (run / name if name in build["git_version"] else case / name).stat().st_size
                for name in [*datasets, "landice_grid.nc"]
            },
            "namelist_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "records": {label: [name, k] for label, (name, k, _f) in records.items()},
            "options": {k: option(text, k) for k in spec["options"]},
        },
        "provenance": {
            "container_image_digest": spec["image"],
            "mpas_li_git_commit": spec["mali_commit"],
        },
    }
    if "harness" in build:
        leaves["run"]["harness"] = build["harness"]
    if "lines" in spec:
        leaves["run"]["lines"] = _lines(spec, run)
    if partition:
        leaves["run"]["partition"] = {
            spec["partition"]: hashlib.sha256((case / spec["partition"]).read_bytes()).hexdigest()
        }
    return leaves, arrays
