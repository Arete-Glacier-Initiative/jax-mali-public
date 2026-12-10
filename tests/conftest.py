"""Test configuration for jax-mali.

Default ``pytest`` runs the small rows: unit tests and the architecture test, with no reference
data and no solver. The gates against MALI and the finite-difference gradient gates are marked
``fidelity`` by directory and run with ``pytest -m fidelity``; they need ``JAXMALI_REFERENCE_DIR``
(MALI's reference outputs) and skip, naming what they need, when it is absent. Rows that run
in-process FO solves carry ``petsc``.

Gradient tests run in float64.
"""

import ast
import glob
import json
import math
import os
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import pytest

if TYPE_CHECKING:
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec

    from jaxmali.core.state import ModelState
    from jaxmali.mesh.mesh import Mesh

jax.config.update("jax_enable_x64", True)
import jaxmali

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _jaxmali_import_is_under(jaxmali_file: str, repo_root: str) -> str:
    """The refusal when the imported ``jaxmali`` is not this tree's ``src/jaxmali``.

    The shared venv's editable install resolves ``jaxmali`` to one worktree for every checkout, so a
    session without ``PYTHONPATH=<checkout>/src`` would test another tree (and so would every
    process it starts). Compared as real paths.

    Args:
        jaxmali_file: The imported package's ``__file__``.
        repo_root: This tree's root.

    Returns:
        ``""`` when the import is this tree's, else the refusal.
    """
    want = os.path.realpath(os.path.join(repo_root, "src", "jaxmali"))
    got = os.path.realpath(os.path.dirname(jaxmali_file or ""))
    if got == want:
        return ""
    return (
        f"jaxmali is imported from {got}, but these tests belong to {repo_root}: the session "
        f"would test another tree. export PYTHONPATH={repo_root}/src"
    )


_REFUSAL = _jaxmali_import_is_under(jaxmali.__file__, _REPO_ROOT)
if _REFUSAL:
    raise pytest.UsageError(f"VENV GUARD: {_REFUSAL}")


#: What one worker of each tier holds at its peak and the floor below which a broad selection of the
#: tier is refused, in GiB: the default tier's largest single worker (5.17 GiB), the petsc tier's
#: worst worker at eight (8.90 GiB), and the fidelity tier's pytest beside MALI (9.49 GB), whose
#: floor is above the 15 GB host it was killed on (`tests/README.md`).
_TIER_NEEDS: dict[str, tuple[float, float]] = {
    "default": (5.2, 5.2),
    "petsc": (9.0, 9.0),
    "fidelity": (9.5, 16.0),
}

#: The marks each tier's rows carry; the default tier's carry neither.
_TIER_MARKS: dict[str, set[str]] = {"default": set(), "petsc": {"petsc"}, "fidelity": {"fidelity"}}

#: The session's sizing, as its report header shows it.
_SIZING = pytest.StashKey[str]()


def _marks_select(node: ast.expr, marks: set[str]) -> bool:
    """Whether a ``-m`` expression selects a row that carries the given marks.

    Args:
        node: The expression, parsed.
        marks: The row's marks.

    Returns:
        Whether the row is selected.

    Raises:
        ValueError: The expression holds what a mark expression does not.
    """
    if isinstance(node, ast.BoolOp):
        values = [_marks_select(value, marks) for value in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _marks_select(node.operand, marks)
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id in marks
    raise ValueError(f"not a mark expression: {ast.dump(node)}")


def _selected_tiers(markexpr: str) -> list[str]:
    """The tiers whose rows a ``-m`` expression selects; every tier where it cannot be read.

    Args:
        markexpr: The session's ``-m`` expression.

    Returns:
        The tiers' names.
    """
    if not markexpr.strip():
        return list(_TIER_NEEDS)
    try:
        tree = ast.parse(markexpr, mode="eval").body
        return [tier for tier, marks in _TIER_MARKS.items() if _marks_select(tree, marks)]
    except (SyntaxError, ValueError):
        return list(_TIER_NEEDS)


def _cgroup_headroom() -> float:
    """The bytes this process's control groups let it allocate beyond what they hold now.

    Returns:
        The least headroom of the process's control group and its ancestors (cgroup v2), or
        infinity where none sets a limit.
    """
    try:
        with open("/proc/self/cgroup") as fh:
            path = next((ln.split("::", 1)[1].strip() for ln in fh if ln.startswith("0::")), "")
    except OSError:
        return math.inf
    headroom = math.inf
    parts = [p for p in path.split("/") if p]
    for depth in range(len(parts), -1, -1):
        base = os.path.join("/sys/fs/cgroup", *parts[:depth])
        try:
            with open(os.path.join(base, "memory.max")) as fh:
                limit = fh.read().strip()
            with open(os.path.join(base, "memory.current")) as fh:
                current = int(fh.read().strip())
        except (OSError, ValueError):
            continue
        if limit != "max":
            headroom = min(headroom, int(limit) - current)
    return headroom


def _host_available() -> tuple[float, int, float]:
    """What this host can give a session now.

    Returns:
        The memory available, in GiB (the kernel's ``MemAvailable``, within the control group's
        headroom), the cores free (this process's CPU affinity less the one-minute load), and the
        load.
    """
    with open("/proc/meminfo") as fh:
        kib = next(int(ln.split()[1]) for ln in fh if ln.startswith("MemAvailable:"))
    gib = min(kib * 1024.0, _cgroup_headroom()) / 2**30
    load = os.getloadavg()[0]
    return gib, max(1, len(os.sched_getaffinity(0)) - round(load)), load


def _size_session(config: pytest.Config) -> str:
    """Start only what this host holds: cap the workers, refuse a broad selection below its floor.

    Each selected tier declares its memory per worker and its floor (`_TIER_NEEDS`). A selection is
    broad when it names a directory, as the default does. The workers, an explicit ``-n`` or
    ``-n auto`` alike, are capped to the cores free and to the memory available over the largest
    per-worker need.

    Args:
        config: The session's configuration, on the controller.

    Returns:
        The sizing, for the report header.

    Raises:
        pytest.UsageError: A broad selection of a tier whose floor this host lacks.
    """
    tiers = _selected_tiers(config.option.markexpr or "")
    gib, cores, load = _host_available()
    need = max((_TIER_NEEDS[t][0] for t in tiers), default=0.0)
    here = str(config.invocation_params.dir)
    broad = any(os.path.isdir(os.path.join(here, arg.split("::", 1)[0])) for arg in config.args)
    for tier in tiers:
        floor = _TIER_NEEDS[tier][1]
        if broad and gib < floor:
            raise pytest.UsageError(
                f"HOST: the {tier} tier needs {floor:g} GiB available to run as a whole, and this "
                f"host has {gib:.1f} GiB (tests/README.md gives each tier's needs); run one file "
                "or row, or use a larger host"
            )
    line = f"host: {gib:.1f} GiB available, cores free {cores} (load {load:.1f}); tiers {tiers}"
    workers = getattr(config.option, "numprocesses", None)
    if isinstance(workers, int) and workers > 0 and need > 0:
        cap = max(1, min(workers, int(gib // need), cores))
        if cap < workers:
            config.option.numprocesses = cap
            config.option.tx = ["popen"] * cap
        line += f"; workers {cap} of {workers} asked, at {need:g} GiB each"
    return line


def pytest_report_header(config: pytest.Config) -> list[str]:
    """Where this session loaded ``jaxmali`` from, and how it was sized, in the run's own output.

    Args:
        config: The session's configuration.

    Returns:
        The header lines.
    """
    lines = [f"jaxmali: {os.path.realpath(os.path.dirname(jaxmali.__file__))}"]
    if _SIZING in config.stash:
        lines.append(config.stash[_SIZING])
    return lines


def pytest_configure(config: pytest.Config) -> None:
    """Size the session to its host, and configure the persistent compilation cache.

    The controller sizes the session (`_size_session`); a worker and a collection alone do not.
    The cache's directory is keyed on the parallelism the process compiles at
    (`runtime.configure_compilation_cache`): a cache filled at one affinity and read at another
    substitutes a different reduction order. Held by `unit/test_velocity_inputs.py`'s
    `test_the_persistent_compilation_cache_is_actually_configured`.

    Args:
        config: The session's configuration.
    """
    from jaxmali.runtime import configure_compilation_cache

    if not hasattr(config, "workerinput") and not config.option.collectonly:
        config.stash[_SIZING] = _size_session(config)
    configure_compilation_cache()


REFERENCE_DIR = os.environ.get("JAXMALI_REFERENCE_DIR")

#: Test directories whose rows read MALI's reference data or build a solver.
_FIDELITY_DIRS = {"gradient", "benchmarks", "integration"}


def pytest_itemcollected(item: pytest.Item) -> None:
    """Mark ``fidelity`` by directory, at collection, so ``-m`` sees the mark.

    Args:
        item: The collected row.
    """
    tests_root = os.path.dirname(os.path.abspath(__file__))
    try:
        rel = os.path.relpath(str(item.fspath), tests_root)
    except ValueError:
        return
    top = rel.split(os.sep)[0]
    if top in _FIDELITY_DIRS:
        item.add_marker(pytest.mark.fidelity)
    if top == "petsc":
        item.add_marker(pytest.mark.petsc)


def data_root() -> str:
    """The data root: ``$JAXMALI_DATA``, the setting the README names.

    Returns:
        The root, or ``""`` when the setting is unset.
    """
    return os.environ.get("JAXMALI_DATA", "")


def assert_physics_live(
    term: str,
    magnitude: jax.typing.ArrayLike,
    *,
    floor: float,
    fixture: str,
    otherwise: str,
) -> float:
    """Assert that the physics a row targets acts on its fixture, before the verdict is read.

    A row whose target is inert cannot fail, so this raises rather than skips.

    Args:
        term: The term the row targets.
        magnitude: The term's measured size on this fixture.
        floor: The size below which the row cannot discriminate it.
        fixture: The fixture's name.
        otherwise: A fixture that would exercise the term.

    Returns:
        The measured size, as a float.

    Raises:
        AssertionError: When the size is at or below the floor.
    """
    m = float(cast("float", magnitude))
    if not (abs(m) > float(floor)):
        raise AssertionError(
            f"COVERAGE: '{term}' measures {m:.6e} on {fixture}, at or below the "
            f"{float(floor):.6e} floor this row needs to discriminate it. The row "
            f"cannot fail on its own target here and a pass carries no information. "
            f"Use {otherwise}."
        )
    return m


#: The kind of host the timing rows' banked walls are held on, and the rows that compare with them.
_TIMING_HOST = os.path.join(_REPO_ROOT, "tests", "baselines", "banked", "timing_host.json")


def host_kind() -> dict:
    """This host's kind, as a timing bank records it.

    The CPU model the kernel names, and the number of CPUs online.

    Returns:
        The kind, its ``cpu`` and ``cpus``.
    """
    with open("/proc/cpuinfo") as fh:
        cpu = next((ln.split(":", 1)[1].strip() for ln in fh if ln.startswith("model name")), "")
    return {"cpu": cpu, "cpus": os.cpu_count()}


@pytest.fixture
def same_host_kind() -> Callable[..., None]:
    """A timing row's host check, which skips the row on another kind of host.

    It skips unless this host is of the kind the row's banked walls were read on. On another kind a
    wall compared with them measures the host, not the code.

    Called with no kind, the kind is `banked/timing_host.json`'s; a bank that records its own (the
    twin gate's readings) passes it, with any reading of this host beyond `host_kind`'s as keywords.
    Only the keys the banked kind names are compared.

    Returns:
        The check.
    """

    def check(
        banked: "dict | None" = None, what: str = "the banked walls", **here_more: object
    ) -> None:
        if banked is None:
            with open(_TIMING_HOST) as fh:
                banked = json.load(fh)["kind"]
        here = {**host_kind(), **here_more}
        here = {k: here.get(k) for k in banked}
        if here != banked:
            pytest.skip(
                f"environment: {what} were read on a host of kind {banked}; this host is {here}"
            )

    return check


@pytest.fixture
def subprocess_solves() -> Callable[..., None]:
    """Accept a row's count of the solves its child process ran (kept for the gates' signature).

    Returns:
        The counter, which records nothing.
    """

    def add(solves: int = 0, newton: int = 0, ksp: int = 0) -> None:
        return None

    return add


class MeasurementMemo:
    """A measuring row's evidence store.

    ``hit`` is always False here: every row measures, and ``bank`` writes its values to
    ``$JAXMALI_ARTIFACTS_DIR``.
    """

    def __init__(self, name: str, path: str) -> None:
        """Hold the store's name and file.

        Args:
            name: The row's evidence name.
            path: The file the values are written to.
        """
        self.name = name
        self.key = ""
        self.path = path
        self.payload = None

    @property
    def hit(self) -> bool:
        """False: every row measures."""
        return False

    def citation(self) -> str:
        """Name the evidence and its file.

        Returns:
            ``name: path``.
        """
        return f"{self.name}: {self.path}"

    def bank(self, **values: object) -> None:
        """Write the row's values to the store's file.

        Args:
            **values: The values, by name.
        """
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump({"name": self.name, "values": values}, f, indent=1, default=str)


@pytest.fixture
def measurement_memo(request: pytest.FixtureRequest) -> Callable[..., MeasurementMemo]:
    """A maker of measuring rows' evidence stores.

    ``memo = measurement_memo("name", bundles=[...])``, then ``memo.bank(**values)`` keeps the row's
    evidence.

    Args:
        request: The requesting row, which the maker does not read.

    Returns:
        The maker.
    """

    def make(name: str, bundles: Sequence[str] = ()) -> MeasurementMemo:
        from jaxmali.runtime.records import artifacts_dir

        art = artifacts_dir()
        return MeasurementMemo(name, os.path.join(art, "memo", f"{name}.json"))

    return make


@pytest.fixture(scope="session")
def smoke_bundle_dir() -> str:
    """The mali-smoke-test bundle (a circular-shelf MALI case); skips when not staged.

    Returns:
        The bundle's directory.
    """
    if REFERENCE_DIR is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set")
    path = os.path.join(REFERENCE_DIR, "mali-smoke-test")
    if not os.path.isdir(path):
        pytest.skip(f"mali-smoke-test bundle not staged at {path}")
    return path


@pytest.fixture(scope="session")
def suite_bundle() -> Callable[[str], str]:
    """``name -> bundle dir`` for the MALI reference bundles; skips when one is not staged.

    Returns:
        The finder.
    """

    def find(name: str) -> str:
        if REFERENCE_DIR is None:
            pytest.skip("JAXMALI_REFERENCE_DIR not set")
        hits = sorted(
            glob.glob(os.path.join(REFERENCE_DIR, "jaxmali-reference", "*", "bundles", name))
        )
        if not hits:
            pytest.skip(f"reference bundle {name} not staged under {REFERENCE_DIR}")
        return hits[-1]

    return find


@pytest.fixture(scope="session")
def mali_bank() -> Callable[..., tuple[dict, dict]]:
    """``name -> (leaves, arrays)`` for a committed bank of MALI's results.

    A bank is ``tests/baselines/banked/<name>.{json,npz}``, each array held to its leaf. A row
    reading one is a fast row: it needs no reference data and runs no MALI. A second argument reads
    the bank from another directory.

    Returns:
        The reader.
    """
    import functools
    import importlib.util

    path = os.path.join(_REPO_ROOT, "tests", "baselines", "core.py")
    spec = importlib.util.spec_from_file_location("_baselines_core", path)
    core = importlib.util.module_from_spec(cast("ModuleSpec", spec))
    cast("Loader", cast("ModuleSpec", spec).loader).exec_module(core)
    return functools.cache(core.read_mali_bank)


@pytest.fixture(scope="session")
def smoke_mesh(smoke_bundle_dir: str) -> "Mesh":
    """The mali-smoke-test grid: a 1250 m planar hex lattice of 1840 cells, almost all floating.

    Args:
        smoke_bundle_dir: The bundle's directory.

    Returns:
        The grid's mesh.
    """
    from jaxmali.mesh.io import load_mpas_mesh

    return load_mpas_mesh(os.path.join(smoke_bundle_dir, "landice_grid.nc"))


@pytest.fixture
def mesh() -> "Mesh":
    """A small synthetic planar Voronoi mesh (square lattice) in MPAS conventions.

    Returns:
        The mesh, 8 by 6 cells at 1 km.
    """
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    return synthetic_planar_mesh(nx=8, ny=6, dx=1000.0)


@pytest.fixture
def state(mesh: "Mesh") -> "ModelState":
    """A dome-like thickness blob with zero cached velocity.

    Args:
        mesh: The synthetic planar mesh.

    Returns:
        The state on that mesh.
    """
    from jaxmali.core.state import ModelState

    r2 = (mesh.x_cell - jnp.mean(mesh.x_cell)) ** 2 + (mesh.y_cell - jnp.mean(mesh.y_cell)) ** 2
    thickness = 1000.0 * jnp.exp(-r2 / (2 * (1500.0**2)))
    return ModelState(H=thickness, u_edge=jnp.zeros(mesh.n_edges))
