"""The reference-suite registry: each MALI reference bundle, with its provenance and coverage.

Each entry declares either the gates that read it or the reason it is kept: there is no third
state, the shape of the configuration-coverage contract. Numeric tolerances stay with the gates,
each gate's own contract; the registry holds identity, provenance and coverage. It is a registry
rather than an environment address for each fixture, because a harvested bundle that no gate reads
is the state it refuses.

From the command line, ``python -m jaxmali.reference {list,index,harvest <name>}``; ``harvest``
prints the command and never harvests.
"""

import glob
import os
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from jaxmali.core.config import Config
    from jaxmali.solver.fo.assembly import FOGrid, FOStatic

_HARVEST = (
    "tools/mali_reference/run_batch.sh tools/mali_reference/cases/{tsv}   "
    "# in the build's container (tools/mali_reference/README.md)"
)


class Case(NamedTuple):
    """One reference bundle: identity, provenance, coverage."""

    name: str
    kind: str  # "bundle" | "template"
    run_subdir: str  # path from the bundle root to the case template
    provenance: str  # compass test + harvest recipe (the batch table that made it)
    gates: tuple  # consuming test modules — the standing coverage
    retention: str = ""  # required when gates is empty: why it is kept


_MISMIP_RUN = "landice/mismipplus/spin_up/8000m/run_model"
# the 2 km bundles are harvested from compass's smoke_test path, not spin_up: `resolve` refuses a
# staged bundle whose declared run directory is absent, so a wrong path here fails rather than
# rotting
_MISMIP2_RUN = "landice/mismipplus/smoke_test/2000m/run_model"

REGISTRY: dict[str, Case] = {
    c.name: c
    for c in (
        Case(
            "dome_2000m_fo_smoke_test_longrun",
            "bundle",
            "landice/dome/2000m/fo_smoke_test/run_step",
            (
                "compass landice/dome/2000m/fo_smoke_test run for 50 years (51 records); "
                "dome_transient.tsv"
            ),
            (
                "tests/gradient/test_twin_recovery.py",
                "tests/benchmarks/test_vs_mali.py",
            ),
        ),
        Case(
            "dome_variable_resolution_fo",
            "bundle",
            "landice/dome/variable_resolution/fo_smoke_test/run_step",
            "compass landice/dome/variable_resolution/fo_smoke_test, on the mesh COMPASS generates",
            (),
            retention="irregular-mesh fixture (dcEdge ratio 14.1): the adjoint on such a mesh",
        ),
        Case(
            "eismint2_decomposition_test",
            "bundle",
            "landice/eismint2/decomposition_test",
            "compass landice/eismint2; thermal_and_hydrology.tsv",
            (),
            retention=(
                "MALI's EISMINT2 run on one and on several ranks; the SIA solver's gate "
                "reads the fixture authored from it, eismint2_25km_siadiag"
            ),
        ),
        Case(
            "assemblytruth_dome2km",
            "bundle",
            "",
            (
                "authored by author_assembly_truth.py: Albany's assembled system at each Newton "
                "iterate, through its Debug Output sublist (the (sol-k, rhs-k) pairs, the pruned "
                "jac-k, the gid maps and IceSheet.exo). The template is the circular shelf's smoke"
                " case, not a dome: its lateral boundary condition, the grounding-line zeroing and"
                " the SDBC pin act"
            ),
            ("tests/benchmarks/test_assembly_truth.py", "tests/benchmarks/test_fo_assembly.py"),
        ),
        Case(
            "assemblytruth_mismip8km",
            "bundle",
            "",
            (
                "authored as assemblytruth_dome2km, on the 8 km MISMIP+ template's initial state "
                "(a uniform 100 m, before the spin-up): its grounding line crosses 300 basal "
                "sides, and it carries Weertman's law at p = 1/3, free-slip walls held by an SDBC "
                "on U1 alone, and the deck's rate factor"
            ),
            ("tests/benchmarks/test_assembly_truth.py", "tests/benchmarks/test_fo_assembly.py"),
        ),
        Case(
            "assemblytruth_stiffness8km",
            "bundle",
            "",
            (
                "authored by author_assembly_truth.py on mismipplus_8000m_stiffness2y_gl's "
                "run_model template: the 8 km MISMIP+ mesh and stock Uniform-A deck of "
                "assemblytruth_mismip8km, with stiffnessFactor painted from 0.5 to 2.0 on all 1105"
                " cells. 'Use Stiffening Factor' defaults to true, and on the other banks the "
                "stiffness is 1, where log s = 0 and its term vanishes; here the term acts. The "
                "painted stiffness changes the Newton path, so jac-007 pairs with sol-010 here, "
                "not sol-011"
            ),
            ("tests/benchmarks/test_fo_assembly.py",),
        ),
        Case(
            "assemblytruth_humboldt3km",
            "bundle",
            "",
            (
                "authored as assemblytruth_dome2km on the humboldt-3km template (19 (sol, rhs) "
                "pairs over 13 Newton fills), with output.nc (the state at the solve) and an "
                "ascii/ directory from the solve-free --ascii pass (temperature.ascii holds the "
                "per-prism P0 values Albany read, with albany.msh.0 and every marshaled field). "
                "The mesh is an irregular real geometry, with PB1982 temperature-based viscosity "
                "(both Arrhenius branches), hydrostatic effective pressure, an SDBC on both "
                "components (858 nodes, nonzero values), 1 m marine-extension columns and the "
                "deck's Cubature Degree 4 (the tri4xline4 volume rule)"
            ),
            ("tests/benchmarks/test_fo_assembly.py", "tests/benchmarks/test_fem_construction.py"),
        ),
        Case(
            "assemblytruth_shelf_carved",
            "bundle",
            "",
            (
                "authored: the shelf smoke template with its 5 thickest cells carved to zero, a "
                "second ice extent whose masks flip (10,860 to 10,795 elements), with 8 (sol, rhs)"
                " pairs and the ascii pass. Its entry identity runs on the constructed mesh alone "
                "(test_fem_construction.py); the exodus path's entry gate keeps its 3 banks, since"
                " a fourth would check a path they cover"
            ),
            (
                "tests/benchmarks/test_fem_construction.py",
                "tests/benchmarks/test_assembly_truth.py",
            ),
        ),
        Case(
            "eismint2_25km_siadiag",
            "bundle",
            "",
            (
                "authored by author_sia_diag_fixture.py from the decomposition test's 1proc_run: "
                "MALI's SIA velocity, solved with zero duration at the EISMINT2 record states 0, "
                "15 and 30, with normalVelocity in the output stream (the harvested bundle carries"
                " no edge velocity)"
            ),
            ("tests/benchmarks/test_sia_solver.py",),
        ),
        Case(
            "eismint2f_25km_thermaladv200y",
            "bundle",
            "landice/eismint2/decomposition_test/1proc_run",
            (
                "authored by author_advection_fixture.py: the EISMINT2-F forcing painted on the "
                "1proc_run's mesh, 200 years at a fixed 1-year step; physics_fixtures.tsv"
            ),
            ("tests/benchmarks/test_temperature_evolution.py",),
        ),
        Case(
            "enthalpy_benchmark_A",
            "bundle",
            "landice/enthalpy_benchmark/A",
            "compass landice/enthalpy_benchmark; thermal_and_hydrology.tsv",
            (),
            retention=(
                "MALI's enthalpy solver on its benchmark, beside the 'temperature' "
                "branch jax-mali implements"
            ),
        ),
        Case(
            "enthalpybenchA_1000m_temp100k_warm",
            "bundle",
            "landice/enthalpy_benchmark/A",
            (
                "authored by author_thermal_fixture.py: enthalpy benchmark A's phase1 run on the "
                "'temperature' solver, its surface warmed to 268.15 K, so the bed reaches the "
                "pressure melting point and the basal melt acts; physics_fixtures.tsv"
            ),
            ("tests/benchmarks/test_temperature_evolution.py",),
        ),
        Case(
            "mismipplus_2000m_bmbismip6_10y_gl",
            "bundle",
            _MISMIP2_RUN,
            (
                "authored by author_ismip6_fixture.py: ISMIP6 melt fields with a horizontal "
                "gradient of thermal forcing on the 2 km spun state; physics_fixtures.tsv"
            ),
            ("tests/benchmarks/test_premises.py",),
        ),
        Case(
            "mismipplus_2000m_bmbmismip10y_gl",
            "bundle",
            _MISMIP2_RUN,
            (
                "the 2 km spun state under the 'mismip' melt, 10 years at a fixed step; "
                "physics_fixtures.tsv"
            ),
            (),
            retention=(
                "MALI's own 10-year run under the mismip melt at 2 km, which "
                "test_vs_mali.py, test_fo_bmb_variant.py, test_fo_composition.py and "
                "test_premises.py read"
            ),
        ),
        Case(
            "mismipplus_2000m_fo_gl",
            "bundle",
            _MISMIP2_RUN,
            (
                "compass landice/mismipplus smoke_test at 2 km, zero duration, the grounding-line "
                "parameterization on; grounding_line.tsv"
            ),
            (),
            retention=(
                "the 2 km grounding-line diagnostic state (11,562 cells), which the "
                "premises sweep reads"
            ),
        ),
        Case(
            "mismipplus_2000m_fo_gl_noglp",
            "bundle",
            _MISMIP2_RUN,
            (
                "as mismipplus_2000m_fo_gl with the grounding-line parameterization off; "
                "grounding_line.tsv"
            ),
            (),
            retention=(
                "the grounding-line parameterization's effect on the velocity, by "
                "difference with mismipplus_2000m_fo_gl (11.9 % relative)"
            ),
        ),
        Case(
            "mismipplus_2000m_transient10y_gl",
            "bundle",
            _MISMIP2_RUN,
            "the 2 km spun state, 10 years at a fixed 1-year step; physics_fixtures.tsv",
            ("tests/benchmarks/test_premises.py",),
        ),
        Case(
            "mismipplus_8000m_bmbmismip10y_gl",
            "bundle",
            _MISMIP_RUN,
            (
                "the 8 km spun state under the 'mismip' melt, with apply_calving_mask on (20 "
                "masked cells) and a nonzero sfcMassBal on all 1105 cells, so four of the six "
                "physics categories act (removal and the adaptive step are off in its namelist); "
                "physics_fixtures.tsv"
            ),
            ("tests/petsc/test_fo_composition.py",),
        ),
        Case(
            "mismipplus_8000m_coupledtherm10y_gl",
            "bundle",
            _MISMIP_RUN,
            (
                "authored by author_coupled_thermal_fixture.py: thermal_solver='temperature', the "
                "deck's Viscosity sublist removed (the interface's default is temperature-based), "
                "and a 3D temperature painted; physics_fixtures.tsv"
            ),
            (),
            retention=(
                "MALI's own 10-year coupled thermal run at 8 km, which "
                "test_fo_heating.py, test_fo_coupled_thermal.py, "
                "test_fo_thermal_forward_mode.py and test_temperature_evolution.py read"
            ),
        ),
        Case(
            "mismipplus_8000m_removalberg10y_gl",
            "bundle",
            _MISMIP_RUN,
            (
                "authored by doctor_removal_fixture.py: one iceberg planted (doctoring.json "
                "carries its volume); physics_fixtures.tsv"
            ),
            (),
            retention=(
                "MALI's own 10-year run with iceberg removal at 8 km, which test_premises.py reads"
            ),
        ),
        Case(
            "mismipplus_8000m_removalislet10y_gl",
            "bundle",
            _MISMIP_RUN,
            (
                "authored by doctor_removal_fixture.py: one island planted (doctoring.json carries"
                " its volume); physics_fixtures.tsv"
            ),
            (),
            retention=(
                "MALI's own 10-year run with island removal at 8 km, which test_premises.py reads"
            ),
        ),
        Case(
            "mismipplus_8000m_restore10y_gl",
            "bundle",
            _MISMIP_RUN,
            "the 8 km spun state with restore_calving_front, 10 years; physics_fixtures.tsv",
            (),
            retention=(
                "MALI's own 10-year run of the calving front's restore at 8 km, which "
                "test_vs_mali.py and test_premises.py read"
            ),
        ),
        Case(
            "mismipplus_8000m_fedtip4y_gl",
            "bundle",
            _MISMIP_RUN,
            "authored fed-tip fixture (tools/mali_reference/doctor_fedtip_fixture.py from "
            "restore10y; doctoring.json carries the tongue): two 1e36 sentinels, one fed",
            ("tests/petsc/test_fo_front_variants.py", "tests/petsc/test_fo_served.py"),
        ),
        Case(
            "mismipplus_8000m_hinge4y_gl",
            "bundle",
            _MISMIP_RUN,
            (
                "authored hinge fixture (tools/mali_reference/doctor_hinge_fixture.py from "
                "restore10y; doctoring.json carries the piece): joined through one FE node"
            ),
            ("tests/petsc/test_fo_front_variants.py",),
        ),
        Case(
            "mismipplus_8000m_freebody4y_gl",
            "bundle",
            _MISMIP_RUN,
            "authored free-body fixture (tools/mali_reference/doctor_freebody_fixture.py from "
            "restore10y; doctoring.json carries the piece): FE-free for the year-1 solve",
            ("tests/petsc/test_fo_front_variants.py", "tests/petsc/test_fo_served.py"),
        ),
        Case(
            "mismipplus_8000m_spin100_gl",
            "bundle",
            _MISMIP_RUN,
            "a 100-year spin-up of the 8 km state",
            (),
            retention=(
                "the 8 km state spun up for 100 years, where its thickness takes 1069 "
                "distinct values (2 at the start): the margin's ties come from the "
                "mesh's symmetry, not the run's length"
            ),
        ),
        Case(
            "mismipplus_8000m_spin_up_gl",
            "bundle",
            _MISMIP_RUN,
            "compass landice/mismipplus spin_up @8 km; grounding_line.tsv",
            (),
            retention="the 8 km spun-up state at which MALI's banked adjoint gradient was taken "
            "(`assemblytruth_mismip8km`'s thickness is bitwise this state's); no gate reads it",
        ),
        Case(
            "mismipplus_8000m_stiffness2y_gl",
            "bundle",
            _MISMIP_RUN,
            (
                "authored by author_stiffness_fixture.py: stiffnessFactor painted from 0.5 to 2.0 "
                "across the domain, under the stock Uniform-A deck; physics_fixtures.tsv"
            ),
            (),
            retention=(
                "MALI's own 2-year run under a painted stiffnessFactor at 8 km, MALI's "
                "output for that comparison"
            ),
        ),
        Case(
            "mismipplus_8000m_transient10y_gl",
            "bundle",
            _MISMIP_RUN,
            "8 km spun state, 10 yr fixed dt transient; mismipplus_transient.tsv",
            ("tests/benchmarks/test_premises.py",),
        ),
        Case(
            "humboldt-3km",
            "template",
            ".",
            "compass landice/humboldt velo-none, staged via stage_case_template.py",
            ("tests/benchmarks/test_movingtop_invariant.py",),
        ),
        Case(
            "humboldt-3km-ringconsistent",
            "template",
            ".",
            "humboldt-3km with the fixture-edited consistent margin ring",
            (),
            retention=(
                "the moving-top consistency shim's pair: the invariant gate reads it as "
                "the control on which the shim is inert"
            ),
        ),
    )
}


def reference_dir() -> str | None:
    """The reference root, ``JAXMALI_REFERENCE_DIR``.

    Returns:
        The root, or `None` where the variable is unset.
    """
    return os.environ.get("JAXMALI_REFERENCE_DIR")


def resolve(name: str) -> str | None:
    """The staged run directory of a registry entry.

    Args:
        name: The entry.

    Returns:
        The directory, or `None` where the bundle is not staged.

    Raises:
        FileNotFoundError: Where the bundle is staged without the run directory it declares.
    """
    case = REGISTRY[name]
    ref = reference_dir()
    if ref is None:
        return None
    kind_dir = "bundles" if case.kind == "bundle" else "templates"
    hits = sorted(glob.glob(os.path.join(ref, "jaxmali-reference", "*", kind_dir, name)))
    if not hits:
        return None
    if case.run_subdir in ("", "."):
        return hits[-1]
    run = os.path.join(hits[-1], case.run_subdir)
    if not os.path.isdir(run):
        # No fallback: returning the bundle's root would make a wrong ``run_subdir`` a
        # plausible-looking directory that lacks the run files, and nothing could fail. A staged
        # bundle whose declared run directory is absent is an error in the registry, not a missing
        # bundle; an unstaged bundle returns None above, which is what a gate skips on.
        raise FileNotFoundError(
            f"registry entry {name!r} declares run_subdir {case.run_subdir!r}, "
            f"which is not a directory under the staged bundle {hits[-1]!r}. "
            "Fix the registry — do not fall back to the bundle root."
        )
    return run


def _main() -> int:
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        for name, case in sorted(REGISTRY.items()):
            staged = "staged" if resolve(name) else "UNSTAGED"
            cover = f"{len(case.gates)} gates" if case.gates else "retained"
            print(f"{name:44s} {case.kind:8s} {staged:9s} {cover}")
    elif cmd == "index":
        missing = [n for n, c in REGISTRY.items() if not c.gates and not c.retention]
        for name, case in sorted(REGISTRY.items()):
            print(f"{name}:")
            print(f"  provenance: {case.provenance}")
            for g in case.gates:
                print(f"  gate: {g}")
            if case.retention:
                print(f"  retention: {case.retention}")
        if missing:
            print(f"\nUNDECLARED (no gate, no retention reason): {missing}")
            return 1
    elif cmd == "harvest" and len(sys.argv) > 2:
        case = REGISTRY[sys.argv[2]]
        tsv = case.provenance.split(";")[-1].strip()
        print(f"# {case.name}: {case.provenance}")
        print(_HARVEST.format(tsv=tsv))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())


# MALI's reference configuration, requested explicitly. Each gate whose comparison basis is MALI or
# banked data pins MALI's modes rather than inheriting the resolver's defaults: where a default is
# MALI's the pin is an identity request, and where it is not the pin keeps a gate of agreement with
# MALI meaning what it claims. The pins live in this module, the reference's support, because
# conftest helpers are not importable across test files.


#: The named configurations, as files. `configs/` holds the repo's own `namelist.jaxmali` files: the
#: same syntax and the same parser a case directory's file takes, so a named configuration is data
#: that a gate loads rather than a Python helper that restates it.
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "configs")


def named_config_modes(name: str) -> dict:
    """The resolved FO modes of one of the repo's named configurations, ``configs/<name>.jaxmali``.

    The file is parsed by the reader a case directory's `namelist.jaxmali` takes
    (`jaxmali.core.config.fo_modes_from_text`), so an unsupported value in a shipped configuration
    raises where a user's would. A missing key resolves to the resolver's default: a named file
    states what it changes.

    Args:
        name: The configuration's name.

    Returns:
        The modes, by key.

    Raises:
        FileNotFoundError: Where the repo ships no configuration of that name.
    """
    from jaxmali.core.config import fo_modes_from_text

    path = os.path.join(CONFIG_DIR, f"{name}.jaxmali")
    if not os.path.exists(path):
        shipped = sorted(f[:-8] for f in os.listdir(CONFIG_DIR) if f.endswith(".jaxmali"))
        raise FileNotFoundError(
            f"no named configuration {name!r} at {path} — the repo ships {shipped}"
        )
    with open(path) as f:
        return fo_modes_from_text(f.read())


def pin_mali_modes(static: "FOStatic") -> "FOStatic":
    """The solver's static data with its three solver-side modes at MALI's kernel.

    ``glp_mode`` 'hard', no dynamic-extent ramp, and no softmin. It calls the one resolver,
    `jaxmali.solver.fo.assembly.apply_fo_modes`, on the named configuration
    ``configs/mali.jaxmali``: a pin with its own copy of the resolution would drift from the
    resolver and stop pinning what it names.

    Args:
        static: The solver's static data.

    Returns:
        The static data with MALI's modes.
    """
    from jaxmali.solver.fo.assembly import apply_fo_modes

    return apply_fo_modes(static, named_config_modes("mali"))


def select_variant_modes(
    static: "FOStatic", *, dyn_extent: bool = True, softmin: bool = True
) -> "FOStatic":
    """The solver-side variants, requested explicitly: `pin_mali_modes`'s inverse.

    The defaults of ``dynamic_extent_smoothing`` and ``marine_extension_smoothing`` are 'none' (the
    variants fail the jump invariant and are flagged by ``scale_separated``), so a gate that
    measures those variants cannot inherit them. Requesting them here changes nothing numerically
    for such a gate: it is the same configuration, asked for instead of assumed. The width for
    'inherit' is defined once, in `jaxmali.solver.fo.assembly.apply_fo_modes`, and this function
    asks for the mode.

    Args:
        static: The solver's static data.
        dyn_extent: Whether to request the dynamic-extent ramp ('inherit').
        softmin: Whether to request the marine extension's softmin.

    Returns:
        The static data with those modes.
    """
    from jaxmali.solver.fo.assembly import apply_fo_modes

    return apply_fo_modes(
        static,
        {
            "dynamic_extent_smoothing": "inherit" if dyn_extent else "none",
            "marine_extension_smoothing": "softmin" if softmin else "none",
        },
    )


def pin_mali_grid(grid: "FOGrid") -> "FOGrid":
    """The solver's grid with its GLP mode at MALI's kernel.

    The GLP mode is the one solver-side mode the grid carries rather than the static data.

    Args:
        grid: The solver's grid.

    Returns:
        The grid with ``glp_mode`` 'hard'.
    """
    import dataclasses

    return dataclasses.replace(grid, glp_mode="hard")


def pin_mali_config(cfg: "Config") -> "Config":
    """The configuration with its process-side modes at MALI's kernel.

    From the same named file, ``configs/mali.jaxmali``, through the process-side resolver.

    Args:
        cfg: The configuration.

    Returns:
        The configuration with MALI's modes.
    """
    from jaxmali.core.config import config_with_fo_modes

    return config_with_fo_modes(cfg, named_config_modes("mali"))
