"""What an install brings, checked from the source.

Every third-party module the package imports is installed by a dependency ``pyproject.toml``
declares. A package that another dependency happens to bring is not the install's: a fresh
environment built from the declarations alone lacks it. An import under ``if TYPE_CHECKING:`` is
not read: it imports nothing when the code runs. The test parses the tree and runs nothing, and
first shows that its check reports an injected violation of each kind: that is its negative
control.
"""

import ast
import pathlib
import re
import sys
import tomllib
from collections.abc import Iterator

ROOT = pathlib.Path(__file__).resolve().parents[2]
#: the trees whose imports an install must satisfy
TREES = ("src", "examples")
INJECTED = "src/jaxmali/injected.py"
#: the distribution each third-party module that src and examples import is installed from
DISTRIBUTIONS = {
    "fsspec": "fsspec",
    "jax": "jax",
    "netCDF4": "netcdf4",
    "numpy": "numpy",
    "optax": "optax",
    "petsc4py": "petsc4py",
    "s3fs": "s3fs",
    "scipy": "scipy",
    "xarray": "xarray",
    "yaml": "pyyaml",
}


#: the tests under which an import never runs
_TYPE_CHECKING = ("TYPE_CHECKING", "typing.TYPE_CHECKING")


def _imported_modules(tree: ast.Module) -> Iterator[tuple[int, str, bool]]:
    """List a module's absolute imports, but not those under ``if TYPE_CHECKING:``.

    Args:
        tree: The module's syntax tree.

    Yields:
        Each import's line, the top-level module it names, and whether a function holds it.
    """

    def visit(node: ast.AST, lazy: bool) -> Iterator[tuple[int, str, bool]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and ast.unparse(child.test) in _TYPE_CHECKING:
                yield from visit(ast.Module(body=child.orelse, type_ignores=[]), lazy)
                continue
            if isinstance(child, ast.Import):
                for alias in child.names:
                    yield child.lineno, alias.name.split(".")[0], lazy
            elif isinstance(child, ast.ImportFrom) and child.level == 0 and child.module:
                yield child.lineno, child.module.split(".")[0], lazy
            inner = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            yield from visit(child, lazy or inner)

    yield from visit(tree, False)


def _requirement(spec: str) -> str:
    """Read the distribution a requirement names.

    Args:
        spec: A requirement as ``pyproject.toml`` writes it, such as ``"pyyaml>=6.0"``.

    Returns:
        The distribution's name, in lower case.
    """
    return re.split(r"[\s<>=!~;\[]", spec, maxsplit=1)[0].lower()


def _undeclared_imports(root: pathlib.Path) -> list[str]:
    """Find the imports in src and examples that no declared dependency installs.

    A core dependency may be imported anywhere. A module from an extra is imported only inside a
    function, so the package imports without the extra.

    Args:
        root: The repository root.

    Returns:
        One finding per import whose distribution is not declared, is declared only by an extra
        and imported at module level, or is not named in the distribution table.
    """
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    core = {_requirement(s) for s in project.get("dependencies", [])}
    extras = {
        _requirement(s)
        for specs in project.get("optional-dependencies", {}).values()
        for s in specs
    }
    found = []
    for top in TREES:
        for path in sorted((root / top).rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            for line, module, lazy in _imported_modules(ast.parse(path.read_text())):
                if module in sys.stdlib_module_names or module == "jaxmali":
                    continue
                dist = DISTRIBUTIONS.get(module)
                if dist is None:
                    found.append(
                        f"{rel}:{line} imports {module}, which no distribution is named for"
                    )
                elif dist in extras and dist not in core and not lazy:
                    found.append(f"{rel}:{line} imports {module} at module level, from an extra")
                elif dist not in core | extras:
                    found.append(
                        f"{rel}:{line} imports {module}, from {dist}, which is not declared"
                    )
    return found


def test_every_module_src_imports_is_installed_by_a_declared_dependency(
    tmp_path: pathlib.Path,
) -> None:
    """Every third-party module that src or examples import comes from a declared dependency.

    The negative control: a module importing an undeclared package, an extra's at module level
    (in a type-checking test's ``else`` too), and a package with no named distribution is reported
    at each of those lines, and not for a core dependency, an extra's import inside a function, or
    an import under ``if TYPE_CHECKING:``.

    Args:
        tmp_path: A scratch repository for the injected violations.
    """
    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndependencies = ["numpy>=1.26"]\n\n'
        '[project.optional-dependencies]\ndata = ["s3fs>=2024.6"]\n'
    )
    (tmp_path / "src" / "jaxmali").mkdir(parents=True)
    (tmp_path / "src" / "jaxmali" / "injected.py").write_text(
        "import numpy\nimport yaml\nimport s3fs\nimport leftpad\n"
        "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    import leftpad\nelse:\n"
        "    import s3fs\n\n\n"
        "def read():\n    import s3fs\n"
    )
    found = _undeclared_imports(tmp_path)
    expected = [f"{INJECTED}:{n}" for n in (2, 3, 4, 10)]
    assert [f.split(" imports")[0] for f in found] == expected, found
    found = _undeclared_imports(ROOT)
    assert not found, "\n".join(found)
