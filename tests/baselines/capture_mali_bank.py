"""Capture a bank of MALI's results from a fixture's runs: ``banked/mali_<bank>.{json,npz}``.

A bank holds what a fast row compares the model with: the fixture's mesh and inputs, and the fields
MALI wrote at the start of each run and after its one step. MALI made them in the reference's
container at its pinned commit (``tools/mali_reference/run_staged.sh``); this reads its files, and
nothing here runs MALI or imports ``jaxmali``. The arrays go to the ``.npz``. The leaves are each
array's digest, each run's options and namelist digest, and the provenance ``run_staged.sh`` wrote
beside every run (the build, the image, MALI's commit and the recipe's pins), which the runs must
share. `core.capture` chains the leaves, and a bank made again declares its reason
(``--because``).

A bank of existing runs (`BUNDLE_BANKS`) reads registry bundles MALI ran before: each file read is
checked against the bundle's manifest, which also gives the provenance (the container, MALI's and
Albany's commits, the compass package's version). A bank of an existing run directory
(`RUN_BANKS`) is ``mali_run_banks.py``'s. A bank of assembly-truth passes (`ASSEMBLY_BANKS`) reads
the harness's solve-free passes (``author_assembly_truth.py``): each pass's case and Albany's
solution and residual at named Newton iterates, which the model's assembly gives at the same
iterate without a solve.

Usage:
    capture_mali_bank.py <bank> <runs dir> <cases dir> --because "<reason>"
    capture_mali_bank.py <bundle bank> <staged reference> --because "<reason>"
    capture_mali_bank.py <run bank> <run dir> <case dir> --because "<reason>"
    capture_mali_bank.py <assembly bank> <passes root> --because "<reason>"

``<runs dir>`` holds each run's directory as the box copied it out (``output.nc``,
``namelist.landice``, ``mali_reference.json``, ``run_staged.log``), and ``<cases dir>`` the
fixture's author's ``fixture.json``. ``<staged reference>`` is the directory holding ``bundles/``.
``<run dir>`` holds a run's outputs and ``meta.txt``, and ``<case dir>`` its grid and namelist.
``<passes root>`` is the directory each pass and its batch's ``box.log`` are named from.
"""

import hashlib
import json
import os
import pathlib
import sys
from typing import TYPE_CHECKING, cast

import netCDF4
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import core
from mali_run_banks import RUN_BANKS, collect_run, option

if TYPE_CHECKING:
    from typing import Any

#: The mesh's fields, as the input grid holds them (MPAS's 1-based indices, 0 for none).
MESH = [
    "nEdgesOnCell",
    "edgesOnCell",
    "cellsOnCell",
    "cellsOnEdge",
    "cellsOnVertex",
    "dcEdge",
    "dvEdge",
    "angleEdge",
    "areaCell",
]
#: The front-ablation fixture's inputs, from the input grid.
FRONT_INPUT = [
    "thickness",
    "bedTopography",
    "ismip6shelfMelt_3dThermalForcing",
    "ismip6shelfMelt_zOcean",
    "ismip6shelfMelt_deltaT",
    "ismip6Runoff",
]
#: The front ablation's own fields (``li_apply_front_ablation_velocity``).
FRONT = [
    "frontAblationMask",
    "requiredAblationVolumeDynCell",
    "requiredAblationVolumeNonDynCell",
    "ablatedVolumeDynCell",
    "ablatedVolumeNonDynCell",
    "unablatedVolumeDynCell",
    "unablatedVolumeNonDynCell",
]
#: The options the model reads for the mechanism, beside the densities, sea level and the dynamic
#: thickness every bank keeps.
SHARED_OPTIONS = [
    "config_ice_density",
    "config_ocean_density",
    "config_sea_level",
    "config_dynamic_thickness",
    "config_distribute_unablatedVolumeDynCell",
]
#: Each bank: its fixture's author; its runs; the grid's fields beside the mesh's, and the
#: fixture's inputs, each the first run's and, where a later run's grid differs, that run's too;
#: the fields read at the start (time 0) and after the step (time 1), and those only an ISMIP6 law
#: writes; whether the start's velocity is kept at its top level and as the fixture defined it
#: (m/a); and the options it keeps.
BANKS: "dict[str, Any]" = {
    "face_melt": {
        "author": "tools/mali_reference/author_face_melt_fixture.py",
        "runs": [
            "ismip6_shelf",
            "ismip6_no_shelf",
            "ismip6_shelf_kept",
            "uniform_shelf",
            "uniform_no_shelf",
        ],
        "mesh": [],
        "input": FRONT_INPUT,
        "top": True,
        "start": ["thickness", "cellMask", "edgeMask"],
        "step": ["deltat", "faceMeltingThickness", "faceMeltSpeed", "faceMeltingCFLdt", *FRONT],
        "ismip6": ["ismip6_2dThermalForcing"],
        "options": [
            "config_front_mass_bal_grounded",
            "config_use_3d_thermal_forcing_for_face_melt",
            "config_basal_mass_bal_float",
            "config_add_ocean_thermal_forcing",
            "config_beta_ocean_thermal_forcing",
            "config_alpha_subglacial_discharge",
            "config_subglacial_discharge_coefficient",
            "config_subglacial_discharge_intercept",
            "config_uniform_face_melt_rate",
            "config_TF_vertical_calc",
        ],
    },
    "front_ablation": {
        "author": "tools/mali_reference/author_face_melt_fixture.py",
        "runs": ["calving"],
        "mesh": [],
        "input": FRONT_INPUT,
        "top": True,
        "start": [
            "thickness",
            "cellMask",
            "edgeMask",
            "calvingThickness",
            "calvingCFLdt",
            *FRONT,
        ],
        "step": ["deltat", "calvingThickness", "calvingCFLdt", "calvingVelocity", *FRONT],
        "ismip6": [],
        "options": [
            "config_calving",
            "config_calving_specified_source",
            "config_calving_velocity_const",
        ],
    },
    "fct": {
        "author": "tools/mali_reference/author_fct_fixture.py",
        "runs": ["thermal_only", "fct_o3_c1", "fct_o3", "fct_o2", "fct_o4", "fo"],
        "mesh": ["indexToCellID", "layerThicknessFractions", "xCell", "yCell"],
        "input": ["thickness", "bedTopography", "temperature"],
        "top": False,
        "start": ["thickness", "layerThickness", "temperature", "cellMask", "edgeMask"],
        "step": [
            "deltat",
            "thickness",
            "layerThickness",
            "temperature",
            "layerNormalVelocity",
            "layerThicknessEdgeFlux",
            "sfcMassBalApplied",
            "basalMassBalApplied",
        ],
        "ismip6": [],
        "options": [
            "config_thickness_advection",
            "config_tracer_advection",
            "config_horiz_tracer_adv_order",
            "config_advection_coef_3rd_order",
            "config_thermal_solver",
        ],
    },
    "fct_step": {
        "author": "tools/mali_reference/author_fct_fixture.py",
        "runs": ["thermal_mb", "fct_mb", "fo_mb"],
        "mesh": ["indexToCellID", "layerThicknessFractions", "xCell", "yCell"],
        "input": [
            "thickness",
            "bedTopography",
            "temperature",
            "sfcMassBal",
            "floatingBasalMassBal",
        ],
        "top": False,
        "start": ["thickness", "layerThickness", "temperature", "cellMask", "edgeMask"],
        "step": [
            "deltat",
            "thickness",
            "layerThickness",
            "temperature",
            "basalTemperature",
            "layerNormalVelocity",
            "layerThicknessEdgeFlux",
            "sfcMassBalApplied",
            "basalMassBalApplied",
        ],
        "ismip6": [],
        "options": [
            "config_thickness_advection",
            "config_tracer_advection",
            "config_horiz_tracer_adv_order",
            "config_advection_coef_3rd_order",
            "config_thermal_solver",
            "config_basal_mass_bal_float",
            "config_ice_density",
            "config_sea_level",
            "config_zero_sfcMassBalApplied_over_bare_land",
            "config_surface_air_temperature_value",
        ],
    },
}
BANKS["negative_layer"] = {**BANKS["fct_step"], "runs": ["thermal_neg", "fct_neg", "fo_neg"]}
BANKS["ssp_rk"] = {
    **BANKS["fct_step"],
    "runs": ["thermal_mb", "fct_mb_rk2", "fct_mb_rk3", "fct_mb_rk3_4"],
    "options": [
        *BANKS["fct_step"]["options"],
        "config_time_integration",
        "config_rk_order",
        "config_rk3_stages",
        "config_velocity_solver",
    ],
}
#: Banks of existing runs: registry bundles (`jaxmali.reference`), each its run directory in the
#: staged reference, with the grid's and the output's fields kept and the options read.
BUNDLE_BANKS: "dict[str, Any]" = {
    "vertical_grid": {
        "bundles": {
            "dome_2000m": (
                "dome_2000m_fo_smoke_test_longrun",
                "landice/dome/2000m/fo_smoke_test/run_step",
            ),
            "dome_variable": (
                "dome_variable_resolution_fo",
                "landice/dome/variable_resolution/fo_smoke_test/run_step",
            ),
        },
        "grid": ["layerThicknessFractions"],
        "output": ["layerThicknessFractions"],
        "options": ["config_do_restart"],
    },
}


#: The grid fields the head's FO path reads from a case (``fo_static`` and ``fo_grid_at_state``),
#: of which a case's file holds those it has.
FO_GRID = [
    "bedTopography",
    "cellsOnCell",
    "cellsOnEdge",
    "cellsOnVertex",
    "dirichletVelocityMask",
    "layerThicknessFractions",
    "muFriction",
    "nEdgesOnCell",
    "stiffnessFactor",
    "temperature",
    "thickness",
    "uReconstructX",
    "uReconstructY",
    "verticesOnCell",
    "verticesOnEdge",
    "xCell",
    "xVertex",
    "yCell",
    "yVertex",
]
#: Banks of assembly-truth passes: each pass's directory and its batch's ``box.log``; the Newton
#: iterates whose solution and residual are kept; the fields of MALI's startup record kept; the
#: grid fields kept (else `FO_GRID`); and the options kept.
ASSEMBLY_BANKS: "dict[str, Any]" = {
    "depth_integrated": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "passes": {"humboldt": ("at/at_depthint_humboldt", "box.log")},
        "iterates": ["000", "016"],
        "output": ["uReconstructX", "uReconstructY"],
        "options": ["config_velocity_solver", "config_use_glp", "config_ice_density"],
    },
    "grounded_node_pressure": {
        "image": "sha256:4169d20cd39f08d0c85765f3b2eec92c3fbe4a0b6af2e39371df43cc617611a2",
        "mali_commit": "fab1754df3178bc8a1439b3ba65e0a268060152e",
        "passes": {
            "constant_1": ("owed1/r1/at/at_nodal_const_8km", "owed1/r1/box.log"),
            "constant_1p7": ("owed3/r1/at/at_nodal_const17_8km", "owed3/r1/box.log"),
            "field": ("owed1/r1/at/at_nodal_field_8km", "owed1/r1/box.log"),
        },
        "grid": sorted({*FO_GRID, "effectivePressure"}),
        "iterates": ["000", "001"],
        "output": ["uReconstructX", "uReconstructY"],
        "options": ["config_velocity_solver", "config_use_glp", "config_ice_density"],
    },
}


def _read_run(run_dir: pathlib.Path, spec: dict) -> dict[str, np.ndarray]:
    """One run's fields at its start and after its step, named ``<time>.<field>``.

    Args:
        run_dir: The run's directory.
        spec: The bank's entry in `BANKS`.

    Returns:
        The fields; where the bank keeps it, the start's ``uReconstructX/Y`` at their top level.

    Raises:
        SystemExit: MALI did not finish the run, or wrote other than two records.
    """
    if "MALI_EXIT_CODE=0" not in (run_dir / "run_staged.log").read_text():
        raise SystemExit(f"{run_dir}: MALI did not finish (run_staged.log)")
    out = {}
    with netCDF4.Dataset(run_dir / "output.nc") as ds:
        if ds.dimensions["Time"].size != 2:
            raise SystemExit(f"{run_dir}: {ds.dimensions['Time'].size} records, not 2")
        ismip6 = "ismip6_2dThermalForcing" in ds.variables
        for time, names in ((0, spec["start"]), (1, spec["step"] + (spec["ismip6"] * ismip6))):
            for name in names:
                out[f"{time}.{name}"] = np.asarray(ds[name][time])
        for name in ("uReconstructX", "uReconstructY") if spec["top"] else ():
            out[f"0.{name}_top"] = np.asarray(ds[name][0, :, 0])
    return out


def _collect(bank: str, runs_dir: pathlib.Path, cases_dir: pathlib.Path) -> tuple[dict, dict]:
    """The bank's leaves and arrays.

    Args:
        bank: The bank, a key of `BANKS`.
        runs_dir: The runs' directories.
        cases_dir: The fixture's cases (its ``fixture.json``).

    Returns:
        The leaves, and the arrays by name.

    Raises:
        SystemExit: The runs do not share one provenance.
    """
    spec = BANKS[bank]
    fixture = json.loads((cases_dir / "fixture.json").read_text())
    arrays = {}
    for axis in ("u", "v") if spec["top"] else ():
        arrays[f"input.{axis}_m_per_a"] = np.asarray(fixture["velocity_m_per_a"][axis], np.float64)
    provenance, runs = None, {}
    for i, run in enumerate(spec["runs"]):
        d = runs_dir / run
        # the first run's grid is the bank's; a later run's field is kept only where it differs
        with netCDF4.Dataset(d / "landice_grid.nc") as ds:
            for kind, names in (("mesh", MESH + spec["mesh"]), ("input", spec["input"])):
                for name in names:
                    v = ds[name]
                    value = np.asarray(v[0] if v.dimensions[0] == "Time" else v[:])
                    if i == 0:
                        arrays[f"{kind}.{name}"] = value
                    elif not np.array_equal(value, arrays[f"{kind}.{name}"]):
                        arrays[f"{run}.{kind}.{name}"] = value
        for name, value in _read_run(d, spec).items():
            arrays[f"{run}.{name}"] = value
        text = (d / "namelist.landice").read_text()
        runs[run] = {
            "namelist_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "options": {k: option(text, k) for k in SHARED_OPTIONS + spec["options"]},
        }
        prov = json.loads((d / "mali_reference.json").read_text())
        if provenance not in (None, prov):
            raise SystemExit(f"{run}: provenance {prov} differs from the first run's")
        provenance = prov
    leaves = {
        "arrays": core.array_leaves(arrays),
        "runs": runs,
        "provenance": provenance,
        "fixture": {
            "author": spec["author"],
            "grid_sha256": fixture["grid"]["sha256"],
            "default_namelist_sha256": fixture["namelist"]["sha256"],
        },
    }
    return leaves, arrays


def _manifest_files(root: pathlib.Path, run: str, manifest: dict) -> dict[str, str]:
    """The digests of a bundle run's grid, output and namelist, each checked against its manifest.

    Args:
        root: The bundle.
        run: The run's directory in the bundle.
        manifest: The bundle's manifest.

    Returns:
        Each file's sha256 digest, by name.

    Raises:
        SystemExit: A file differs from its manifest's digest.
    """
    digests = {f["path"]: f["sha256"] for f in manifest["files"]}
    files = {}
    for kind in ("landice_grid.nc", "output.nc", "namelist.landice"):
        path = f"{run}/{kind}"
        files[kind] = hashlib.sha256((root / path).read_bytes()).hexdigest()
        if files[kind] != digests.get(path):
            raise SystemExit(f"{root.name}/{path}: not the manifest's file")
    return files


def _collect_bundles(bank: str, reference: pathlib.Path) -> tuple[dict, dict]:
    """A bank of existing registry bundles: its leaves and arrays.

    Args:
        bank: The bank, a key of `BUNDLE_BANKS`.
        reference: The staged reference, the directory holding ``bundles/``.

    Returns:
        The leaves, and the arrays by name, ``<bundle label>.<grid|output>.<field>``.

    Raises:
        SystemExit: The bundles do not share one provenance.
    """
    spec = BUNDLE_BANKS[bank]
    keys = ("container_image_digest", "mpas_li_git_commit", "albany_git_commit", "compass_version")
    arrays, runs, provenance = {}, {}, None
    for label, (bundle, run) in spec["bundles"].items():
        root = reference / "bundles" / bundle
        manifest = json.loads((root / "manifest.json").read_text())
        files = _manifest_files(root, run, manifest)
        for kind, source in (("grid", "landice_grid.nc"), ("output", "output.nc")):
            with netCDF4.Dataset(root / run / source) as ds:
                for name in spec[kind]:
                    v = ds[name]
                    value = np.asarray(v[0] if v.dimensions[0] == "Time" else v[:])
                    arrays[f"{label}.{kind}.{name}"] = value
        text = (root / run / "namelist.landice").read_text()
        runs[label] = {
            "bundle": bundle,
            "run": run,
            "files_sha256": files,
            "options": {k: option(text, k) for k in spec["options"]},
        }
        prov = {k: manifest[k] for k in keys}
        if provenance not in (None, prov):
            raise SystemExit(f"{bundle}: provenance {prov} differs from the first bundle's")
        provenance = prov
    leaves = {"arrays": core.array_leaves(arrays), "runs": runs, "provenance": provenance}
    return leaves, arrays


def _mm_array(path: pathlib.Path) -> np.ndarray:
    """The values of a Matrix Market dense array of one column, as Albany writes them.

    Args:
        path: The file.

    Returns:
        The values, float64.
    """
    rows = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("%")]
    n = int(rows[0].split()[0])
    return np.array([float(v) for v in rows[1 : 1 + n]])


def _batch_build(spec: dict, log: pathlib.Path) -> dict[str, str]:
    """A batch's harness digests, its log checked to name the bank's image and MALI's commit.

    A pass with an output has MALI's commit checked by the output's version (`_pass_output`), so
    for its bank the log need name only the image.

    Args:
        spec: The bank's entry in `ASSEMBLY_BANKS`.
        log: The batch's ``box.log``.

    Returns:
        Each harness file's digest, as the log gives it.

    Raises:
        SystemExit: The log does not name the bank's image beside MALI's commit, nor, for a bank
            whose passes have an output, the image.
    """
    text = log.read_text()
    commit, image = spec["mali_commit"], spec["image"]
    named = f"MALI {commit} (build {commit[:10]}, image {image})" in text
    if not named and not (spec["output"] and f" image {image}\n" in text):
        raise SystemExit(f"{log}: not MALI {commit[:10]} in {image}")
    return dict(ln.split(" sha256 ") for ln in text.splitlines() if " sha256 " in ln)


def _pass_output(spec: dict, label: str, d: pathlib.Path, arrays: dict) -> str:
    """A pass's MALI output, its fields kept into ``arrays``.

    Args:
        spec: The bank's entry in `ASSEMBLY_BANKS`.
        label: The pass.
        d: Its directory.
        arrays: The bank's arrays, added to.

    Returns:
        The output's MALI version.

    Raises:
        SystemExit: The output is not MALI's commit named.
    """
    with netCDF4.Dataset(d / "output.nc") as ds:
        version = str(getattr(ds, "git_version", ""))
        if not version.endswith(f"-g{spec['mali_commit'][:10]}"):
            raise SystemExit(f"{d}: MALI {version!r}, not {spec['mali_commit'][:10]}")
        for name in spec["output"]:
            arrays[f"{label}.output.{name}"] = np.asarray(ds[name][0])
    return version


def _pass_files(spec: dict, label: str, d: pathlib.Path, arrays: dict) -> tuple[list[str], str]:
    """A pass's files after its grid, each into ``arrays`` as the bank keeps it.

    MALI's output, the deck and namelist, and Albany's iterates.

    Args:
        spec: The bank's entry in `ASSEMBLY_BANKS`.
        label: The pass.
        d: Its directory.
        arrays: The bank's arrays, added to.

    Returns:
        The files read, and the output's MALI version (empty for a pass without output).
    """
    files = ["landice_grid.nc", "albany_input.yaml", "namelist.landice"]
    version = ""
    if spec["output"]:
        files.append("output.nc")
        version = _pass_output(spec, label, d, arrays)
    for kind, file in (("deck", "albany_input.yaml"), ("namelist", "namelist.landice")):
        arrays[f"{label}.{kind}"] = np.frombuffer((d / file).read_bytes(), np.uint8)
    for it in spec["iterates"]:
        for kind in ("sol", "rhs"):
            arrays[f"{label}.{kind}.{it}"] = _mm_array(d / f"{kind}-{it}.mm")
        files += [f"{kind}-{it}.mm" for kind in ("sol", "rhs")]
    if spec["iterates"]:
        arrays[f"{label}.rhs_map"] = _mm_array(d / "rhs_map-000.mm").astype(np.int64)
        files.append("rhs_map-000.mm")
    return files, version


def _collect_assembly(bank: str, root: pathlib.Path) -> tuple[dict, dict]:
    """A bank of assembly-truth passes: its leaves and arrays.

    Args:
        bank: The bank, a key of `ASSEMBLY_BANKS`.
        root: The directory the bank's passes and batch logs are named from.

    Returns:
        The leaves, and the arrays by name: ``grid.<field>`` (the first pass's case; a later pass's
        ``<pass>.grid.<field>`` where it differs), and per pass ``<pass>.deck`` and
        ``<pass>.namelist`` (the texts' bytes), ``<pass>.sol.<iterate>``, ``<pass>.rhs.<iterate>``,
        ``<pass>.rhs_map`` (Albany's row of each residual entry) and ``<pass>.output.<field>``.

    Raises:
        SystemExit: A pass's output is not MALI's commit named.
    """
    spec = ASSEMBLY_BANKS[bank]
    arrays, passes, dims = cast(
        "tuple[dict[Any, Any], dict[Any, Any], dict[Any, Any]]", ({}, {}, {})
    )
    for i, (label, (directory, log)) in enumerate(spec["passes"].items()):
        d = root / directory
        harness = _batch_build(spec, root / log)
        with netCDF4.Dataset(d / "landice_grid.nc") as ds:
            for name in (n for n in spec.get("grid", FO_GRID) if n in ds.variables):
                value = np.asarray(ds[name][0] if ds[name].dimensions[0] == "Time" else ds[name][:])
                dims.setdefault(name, list(ds[name].dimensions))
                if i == 0:
                    arrays[f"grid.{name}"] = value
                elif not np.array_equal(value, arrays[f"grid.{name}"]):
                    arrays[f"{label}.grid.{name}"] = value
        files, version = _pass_files(spec, label, d, arrays)
        text = (d / "namelist.landice").read_text()
        passes[label] = {
            "directory": directory,
            "git_version": version,
            "files_sha256": {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in files},
            "options": {k: option(text, k) for k in spec["options"]},
            "harness": harness,
        }
    leaves = {
        "arrays": core.array_leaves(arrays),
        "passes": passes,
        "grid_dims": dims,
        "provenance": {
            "container_image_digest": spec["image"],
            "mpas_li_git_commit": spec["mali_commit"],
        },
    }
    return leaves, arrays


def main() -> int:
    """Capture the bank, or under ``JAXMALI_CHAIN_GATE=1`` verify it without writing it.

    Returns:
        The capture's exit code.
    """
    bank = sys.argv[1]
    if bank in BUNDLE_BANKS:
        leaves, arrays = _collect_bundles(bank, pathlib.Path(sys.argv[2]))
        rest = sys.argv[3:]
    elif bank in RUN_BANKS:
        leaves, arrays = collect_run(bank, pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
        rest = sys.argv[4:]
    elif bank in ASSEMBLY_BANKS:
        leaves, arrays = _collect_assembly(bank, pathlib.Path(sys.argv[2]))
        rest = sys.argv[3:]
    else:
        leaves, arrays = _collect(bank, pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]))
        rest = sys.argv[4:]
    name = f"mali_{bank}"
    rc = core.capture(name, lambda: leaves, argv=[sys.argv[0], *rest])
    if rc == 0 and os.environ.get("JAXMALI_CHAIN_GATE", "") != "1":
        core.write_arrays(core.BANK / f"{name}.npz", arrays)
        print(f"wrote {name}.npz: {len(arrays)} arrays")
    return rc


if __name__ == "__main__":
    sys.exit(main())
