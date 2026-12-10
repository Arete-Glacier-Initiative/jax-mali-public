"""The layers CLAUDE.md states, held on the source by AST, 0 solves.

Each rule is a function of a tree's root that returns its violations, so the last row can show
every rule red on a violation injected into a copy of the tree. An import inside an
``if TYPE_CHECKING:`` block is not read: it imports nothing when the code runs.
"""

import ast
import pathlib
import re
import shutil

REPO = pathlib.Path(__file__).resolve().parents[2]

#: the physics layers: they import no solver backend (CLAUDE.md)
PHYSICS = ("mesh", "conservation", "forcing", "parameterizations")
#: the model's layers: the cost, the optimizer and the observations are built on them
MODEL = (
    "mesh",
    "core",
    "conservation",
    "forcing",
    "parameterizations",
    "solver",
    "model",
    "runtime",
)
#: layer -> the layers it may not import
FORBIDDEN = {
    **{layer: {"solver", "inversion", "optimize", "data"} for layer in PHYSICS},
    **{layer: {"inversion", "optimize", "data"} for layer in MODEL if layer not in PHYSICS},
    "optimize": {"inversion", "data"},  # the optimizer never defines a cost
    "data": {"inversion", "optimize"},  # the weights and the cost are the objective's
}
#: the fidelity harness's support, which CLAUDE.md names in its harness section
HARNESS_SUPPORT = ("reference.py", "validation")
#: laws are written once in parameterizations/, and the owned solver imports them
LAW_MODULES = ("rheology", "hydrology", "extent", "friction")
LAW_LITERALS = ("3.613e-13", "1.733e3", "263.15", "9.7456e-8", "7.9e-8", "139.0e3", "1.39e5")


def _src(repo: pathlib.Path) -> pathlib.Path:
    return repo / "src" / "jaxmali"


def _py(repo: pathlib.Path) -> list[pathlib.Path]:
    return sorted(p for p in _src(repo).rglob("*.py") if "__pycache__" not in p.parts)


def _layer(rel: pathlib.PurePath) -> str:
    return rel.parts[0].removesuffix(".py")


def _imports(path: pathlib.Path, src: pathlib.Path) -> list[tuple[str, int]]:
    """List the imports a file makes when it runs.

    Args:
        path: The file.
        src: The package's directory, `src/jaxmali`.

    Returns:
        ``(module, line)`` for each import, a relative import resolved against the file's package.
    """
    tree = ast.parse(path.read_text())
    typing_only = {
        id(n)
        for top in ast.walk(tree)
        if isinstance(top, ast.If)
        and ast.unparse(top.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING")
        for b in top.body
        for n in ast.walk(b)
    }
    package = list(path.relative_to(src.parent).with_suffix("").parts)
    out = []
    for n in ast.walk(tree):
        if id(n) in typing_only:
            continue
        if isinstance(n, ast.Import):
            out += [(a.name, n.lineno) for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            if n.level:
                base = package[: len(package) - n.level]
                out.append((".".join(base + ([n.module] if n.module else [])), n.lineno))
            elif n.module:
                out.append((n.module, n.lineno))
    return out


def _homes(repo: pathlib.Path) -> set[str]:
    """The top-level entries of `src/jaxmali` that CLAUDE.md's layer table names as homes.

    Args:
        repo: The repository root.

    Returns:
        Each home's first path component.
    """
    lines = (repo / "CLAUDE.md").read_text().splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("| layer | home |"))
    out = set()
    for ln in lines[start + 2 :]:
        if not ln.startswith("|"):
            break
        home = ln.split("|")[2]
        out |= {h.split("/")[0] for h in re.findall(r"`([^`]+)`", home)}
    return out


def _check_entries(repo: pathlib.Path) -> list[str]:
    """Every top-level entry of `src/jaxmali` is a layer's home or the harness's support.

    Args:
        repo: The repository root.

    Returns:
        One violation per stray entry, per home missing from the package, and per harness support
        CLAUDE.md does not name.
    """
    named, text = _homes(repo), (repo / "CLAUDE.md").read_text()
    entries = {p.name for p in _src(repo).iterdir() if p.name != "__pycache__"}
    out = [
        f"{e}: not a home in CLAUDE.md's layer table"
        for e in sorted(entries - named)
        if e != "__init__.py" and e not in HARNESS_SUPPORT
    ]
    out += [f"{h}: CLAUDE.md's home is not in src/jaxmali" for h in sorted(named - entries)]
    out += [f"{s}: CLAUDE.md does not name it" for s in HARNESS_SUPPORT if s not in text]
    return out


def _check_imports(repo: pathlib.Path) -> list[str]:
    src, out = _src(repo), []
    for path in _py(repo):
        rel = path.relative_to(src)
        layer = _layer(rel)
        for module, line in _imports(path, src):
            parts = module.split(".")
            if parts[0] == "jaxmali" and len(parts) > 1 and parts[1] in FORBIDDEN.get(layer, ()):
                out.append(f"{rel}:{line} imports {module} ({layer} may not import {parts[1]})")
    return out


def _check_forcing_takes_no_state(repo: pathlib.Path) -> list[str]:
    src, out = _src(repo), []
    for path in sorted((src / "forcing").rglob("*.py")):
        for n in ast.walk(ast.parse(path.read_text())):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if "state" in [a.arg for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs]:
                    out.append(f"{path.relative_to(src)}:{n.lineno} {n.name} takes the state")
    return out


def _check_laws_written_once(repo: pathlib.Path) -> list[str]:
    fo = _src(repo) / "solver" / "fo"
    imported = set()
    for n in ast.walk(ast.parse((fo / "assembly.py").read_text())):
        if isinstance(n, ast.Import):
            imported |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            imported |= {f"{n.module}.{a.name}" for a in n.names}
    out = [
        f"solver/fo/assembly.py does not import parameterizations.{m}"
        for m in LAW_MODULES
        if not any(i.startswith(f"jaxmali.parameterizations.{m}") for i in imported)
    ]
    for path in sorted(fo.rglob("*.py")):
        hits = [lit for lit in LAW_LITERALS if lit in path.read_text()]
        if hits:
            out.append(f"solver/fo/{path.relative_to(fo)} spells law constants {hits}")
    return out


CHECKS = (_check_entries, _check_imports, _check_forcing_takes_no_state, _check_laws_written_once)


def test_each_src_entry_is_a_layer_home_CLAUDE_md_names() -> None:
    """Every top-level entry of the package is a home CLAUDE.md's layer table names."""
    assert _check_entries(REPO) == []


def test_imports_follow_the_layers() -> None:
    """No layer imports a layer it may not."""
    assert _check_imports(REPO) == []


def test_forcing_takes_no_state() -> None:
    """No forcing function takes the state."""
    assert _check_forcing_takes_no_state(REPO) == []


def test_the_owned_solver_imports_its_laws_and_defines_none() -> None:
    """The owned FO solver imports its laws and spells none of their constants."""
    assert _check_laws_written_once(REPO) == []


def test_each_rule_is_red_on_its_injected_violation(tmp_path: pathlib.Path) -> None:
    """A copy of the tree is green, then each rule is red on its own injection.

    Each injection is checked to have landed and is named in the violation.

    Args:
        tmp_path: Where the tree is copied.
    """
    copy = tmp_path / "repo"
    copy.mkdir()
    shutil.copy(REPO / "CLAUDE.md", copy / "CLAUDE.md")
    shutil.copytree(_src(REPO), _src(copy), ignore=shutil.ignore_patterns("__pycache__"))
    assert [c(copy) for c in CHECKS] == [[], [], [], []]

    injections = [
        (_check_entries, "stray.py", "x = 1\n"),
        (_check_imports, "forcing/smb.py", "from jaxmali.inversion import cost\n"),
        (
            _check_imports,
            "parameterizations/friction.py",
            "from jaxmali.solver import diagnostic\n",
        ),
        (_check_imports, "optimize.py", "import jaxmali.inversion.cost\n"),
        (_check_imports, "data/grids.py", "from jaxmali.inversion import cost\n"),
        (_check_forcing_takes_no_state, "forcing/smb.py", "def f(state):\n    return state\n"),
        (_check_laws_written_once, "solver/fo/assembly.py", "_A = 3.613e-13\n"),
    ]
    for _, rel, text in injections:
        path = _src(copy) / rel
        path.write_text((path.read_text() if path.exists() else "") + text)
        assert text in path.read_text(), rel
    for check, rel, _ in injections:
        assert any(rel in v for v in check(copy)), (check.__name__, rel, check(copy))
    # a home dropped from CLAUDE.md's table leaves its entry unplaced
    md = copy / "CLAUDE.md"
    row = next(ln for ln in md.read_text().splitlines() if ln.startswith("| data | `data/` |"))
    md.write_text(md.read_text().replace(row + "\n", ""))
    assert row not in md.read_text()
    assert "data: not a home in CLAUDE.md's layer table" in _check_entries(copy)
