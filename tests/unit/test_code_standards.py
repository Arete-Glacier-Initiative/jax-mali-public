"""The code standards ruff and pylint cannot read, checked from the source.

Each test parses the tree and runs nothing. It fails on a violation in any file, and first shows
that its check reports an injected violation of its kind: that is its negative control.

The exception list is ruff's ``per-file-ignores`` table in ``pyproject.toml``: the files whose
function size is deferred, each excepted from the size rules alone. These tests read every file.
"""

import ast
import builtins
import collections
import contextlib
import functools
import io
import keyword
import os
import pathlib
import re
import sys
import textwrap
import tokenize
import tomllib
from collections.abc import Iterator
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
TREES = ("src", "examples", "tests", "tools")
INJECTED = "src/jaxmali/injected.py"
MODEL = "src/jaxmali/model.py"
SKIPPED_DIRS = frozenset({".git", ".venv", "__pycache__", ".ruff_cache", ".pytest_cache"})
#: the size rules, the only codes the exception list excepts its files from
SIZE_RULES = frozenset(
    {"C901", "PLR0904", "PLR0911", "PLR0912", "PLR0914", "PLR0915", "PLR0916", "PLR1702"}
)

#: the trees whose code counts as a user of a name each tree defines (tests do not count for src)
USERS = {"src": ("src", "examples")} | {top: (top,) for top in ("examples", "tests", "tools")}
#: methods a library calls by name: JAX's pytree registry
LIBRARY_PROTOCOL = frozenset({"tree_flatten", "tree_unflatten"})
#: a line importing jaxmali, which makes a string a module holds a program it runs (a subprocess's)
PROGRAM = re.compile(r"^\s*(?:from|import) .*\bjaxmali\b", re.M)
#: words in capitals that are names rather than emphasis: acronyms, units and initialisms
ACRONYMS = frozenset(
    """
    ABI ACFL AD ADAM AIS AMG API ASCII AST BC BFGS BFS BLAS BMB BP CCW CF CFL CG CLI COMPASS COO CPU
    CSE CSR CSV CWD DCFL DFS DMI DOF DOFS DRAM ENL ENV EPSG ESM ESMF FCT FD FE FEM FGMRES FMA FO GB
    GC GCV GIS GL GMRES GN GPU GSPMD HLO HO HTTP HVP HWM ID IEEE IFT ILU INB INV IO IP ISMIP JAX
    JIT JSON JVP KB KSP LAPACK LBFGS LLVM LU MALI MB MG MISMIP MLIR MPAS MPI MPIAIJ MPICH MUMPS NC
    NFS NOX NUL NUMA ODE OOM OS PC PCG PCMG PCVPBJACOBI PDE PDF PEP PID PMP PSD QP QR RAM RBF RHS RK
    RMS RSS SIA SIAM SLE SMB SMT SNES SOR SPD SPMD SSA SSP STE STK SVD TF THP TPU TRPO ULP
    URL UTC VAF VJP WLS XLA XML YAML YYYY
    """.split()
)
#: words a sentence writes in capitals only for emphasis, even where a name shares the spelling
COMMON = frozenset(
    """
    a all also always an and any are as at be before both but by each every exactly first for from
    here if in is it its itself last must never new no none not nothing of old on once one only or
    own same that the then there this to when where which why with without what
    """.split()
)
#: what a docstring or comment must not name: the project's record, its sections and its dates (a
#: date of the project's own era; an earlier one is a data epoch)
RECORD = (
    ("a section mark", re.compile(r"§")),
    ("the record", re.compile(r"\b\w+_(?:plan|log)\.md\b|\bthe plan\b|\blog (?:issue|entry)\b")),
    ("a record label", re.compile(r"\b(?:core P\d+|(?:issue|proof|ruling|decision) \d+)\b")),
    ("a section", re.compile(r"\bsections? \d")),
    ("a date", re.compile(r"\b202[5-9]-[01]\d-[0-3]\d\b")),
)
#: a commit's abbreviated hash; a number in scientific notation is not one
COMMIT = re.compile(r"(?<![.\w])(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,12}(?![+\-.]?\d)\b")
#: references that are MALI's: a namelist option, a routine, a source or registry file or a citation
#: into one, a field (MPAS spells fields in camel case)
MALI_REFERENCE = re.compile(
    r"^(?:config|li|mpas)_\w+$|\.(?:F|F90|inc|xml|cpp|hpp|h)(?::\d+(?:-\d+)?)?$|^[a-z]+[A-Z]\w*$"
)
LIBRARIES = frozenset(sys.stdlib_module_names) | set(
    "jax jnp np numpy scipy petsc4py PETSc mpi4py MPI netCDF4 xarray pytest lax yaml h5py h5netcdf "
    "optax matplotlib ruff pylint".split()
)
#: What names a machine, which nothing but the MPI rank count may: an instance type or family, the
#: CPU model a bank records, the cloud or the shared store a workspace mounts, a box or its role, an
#: absolute path on a mount or in a home directory (the reference container's runner user aside),
#: and the pin to one host's CPUs. Each word is spelled with a class so the pattern does not match
#: itself.
MACHINE = re.compile(
    r"\b[a-z]\d+[a-z]{0,3}\.(?:nano|micro|small|medium|large|\d*xlarge|metal)\b"
    r"|\b(?:[r]6a|[r]7a|[c]7a|[m]7a|[c]6a|[m]6a|[r]6i|[c]6i|[m]6i)\b"
    r"|\b(?:E[C]2|E[F]S|E[P]YC|N[i]tro)\b"
    r"|(?i:\bde[v][ -](?:box|host)\b|\bcomput[e][ -]?(?:box|host)\b|\bcomput[e]\d\b)"
    r"|(?<![\w.])/m[n]t/\w|(?<![\w.])/h[o]me/(?!runner\b)\w"
    r"|\b0-7,16-2[3]\b"
)
#: The text files the rule reads, and the banks it leaves to record the host they were read on.
MACHINE_SUFFIXES = frozenset(
    {".py", ".sh", ".md", ".toml", ".yaml", ".yml", ".cfg", ".txt", ".json", ".ini"}
)
BANKS = "tests/baselines/banked/"
#: a decorator that makes a custom derivative rule, and a call that makes one or a primitive
RULE_DECORATOR = re.compile(r"\bcustom_(?:vjp|jvp)\b")
RULE_CALL = re.compile(r"(?:\bcustom_(?:vjp|jvp)|\bPrimitive)$")

Parsed = dict[str, tuple[str, ast.Module]]


@functools.cache
def _parsed(root: pathlib.Path) -> Parsed:
    """Read and parse every Python module under the checked trees.

    Args:
        root: The repository root.

    Returns:
        Each module's source and syntax tree by its path relative to the root.
    """
    out = {}
    for top in TREES:
        for path in sorted((root / top).rglob("*.py")):
            if "__pycache__" not in path.parts:
                source = path.read_text()
                out[path.relative_to(root).as_posix()] = (source, ast.parse(source))
    return out


def _tool(root: pathlib.Path) -> dict:
    """Read the ``tool`` tables of the repository's ``pyproject.toml``.

    Args:
        root: The repository root.

    Returns:
        The tables by tool name.
    """
    return tomllib.loads((root / "pyproject.toml").read_text())["tool"]


def _excused(root: pathlib.Path) -> set[str]:
    """Read the exception list.

    Args:
        root: The repository root.

    Returns:
        The paths ruff's ``per-file-ignores`` table names.
    """
    return set(_tool(root)["ruff"]["lint"].get("per-file-ignores", {}))


def _module_names(rel: str) -> set[str]:
    """Name the module a path holds, as other modules import it.

    Args:
        rel: A path relative to the repository root.

    Returns:
        The dotted name under ``src``; elsewhere the dotted path and the bare stem, since tests and
        examples import each other by either.
    """
    parts = list(pathlib.PurePosixPath(rel).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    if parts[0] == "src":
        return {".".join(parts[1:])}
    return {".".join(parts), parts[-1]}


def _absolute(rel: str, node: ast.ImportFrom) -> str:
    """Resolve an import's module name, relative imports included.

    Args:
        rel: The importing module's path.
        node: The import.

    Returns:
        The dotted name of the module imported from.
    """
    if not node.level:
        return node.module or ""
    package = max(_module_names(rel), key=len).split(".")
    if not rel.endswith("__init__.py"):
        package = package[:-1]
    base = package[: len(package) - node.level + 1]
    return ".".join([*base, node.module] if node.module else base)


def _aliases(rel: str, tree: ast.Module) -> dict[str, str]:
    """Map each name a module binds by import to the dotted path of what it names.

    Args:
        rel: The module's path.
        tree: Its syntax tree.

    Returns:
        The dotted target of every imported name.
    """
    aliases: dict[Any, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = _absolute(rel, node)
            aliases |= {a.asname or a.name: f"{base}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = (
                    a.name if a.asname else a.name.split(".")[0]
                )
    return aliases


def _reached(rel: str, tree: ast.Module) -> set[str]:
    """Collect what a module reaches by name.

    That is the dotted paths of what it imports and of the attributes it reads off an imported
    module, every attribute it reads, and every identifier-shaped string it holds (``getattr`` and
    lazy export maps spell a name as one). A program it holds as a string reaches what its code
    reaches; a line of source it pins is text, not a program.

    Args:
        rel: The module's path.
        tree: Its syntax tree.

    Returns:
        The names and dotted paths.
    """
    aliases = _aliases(rel, tree)
    reached = set(aliases.values())
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            head, _, rest = ast.unparse(node.value).partition(".")
            reached.add(node.attr)
            if head in aliases:
                reached.add(".".join(filter(None, (aliases[head], rest, node.attr))))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value.isidentifier():
                reached.add(node.value)
            elif PROGRAM.search(node.value):
                with contextlib.suppress(SyntaxError):
                    reached |= _reached(rel, ast.parse(textwrap.dedent(node.value)))
    return reached


def _readers(parsed: Parsed) -> dict[str, set[str]]:
    """Index what every module reaches.

    Args:
        parsed: Each module's source and syntax tree by path.

    Returns:
        For each name or dotted path, the modules that reach it.
    """
    readers = collections.defaultdict(set)
    for rel, (_, tree) in parsed.items():
        for name in _reached(rel, tree):
            readers[name].add(rel)
    return readers


def _reached_elsewhere(names: set[str], rel: str, readers: dict[str, set[str]]) -> bool:
    """Tell whether a module of the users' trees, other than the defining one, reaches a name.

    Args:
        names: The spellings of one name: bare, and dotted through each module name.
        rel: The defining module's path.
        readers: The modules that reach each name.

    Returns:
        True when another module of the trees whose code counts as a user reaches one spelling.
    """
    users = USERS[rel.split("/", 1)[0]]
    return any(o != rel and o.split("/", 1)[0] in users for n in names for o in readers.get(n, ()))


def _name_lines(tree: ast.Module) -> dict[str, list[int]]:
    """Index where a module reads each attribute name or holds it as an identifier string.

    Args:
        tree: The module's syntax tree.

    Returns:
        The lines of each name.
    """
    lines = collections.defaultdict(list)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            lines[node.attr].append(node.lineno)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            lines[node.value].append(node.lineno)
    return lines


def _read_outside(name: str, cls: ast.ClassDef, lines: dict[str, list[int]]) -> bool:
    """Tell whether a module reads an attribute of a name outside one of its classes.

    Args:
        name: The attribute's name.
        cls: The class whose body does not count.
        lines: The lines where the module reads each name.

    Returns:
        True when an attribute read or an identifier string of the name lies outside the class.
    """
    span = range(cls.lineno, (cls.end_lineno or cls.lineno) + 1)
    return any(line not in span for line in lines.get(name, ()))


def _is_called_by_a_framework(node: ast.FunctionDef, source: str, rel: str) -> bool:
    """Tell whether pytest or the module's command line calls a function.

    Args:
        node: The function.
        source: Its module's source.
        rel: Its module's path.

    Returns:
        True for a test, a fixture, a pytest hook, or the function a ``__main__`` guard runs.
    """
    if rel.startswith("tests/") and node.name.startswith(("test_", "pytest_")):
        return True
    if any("fixture" in ast.unparse(d) for d in node.decorator_list):
        return True
    guard = source.split('if __name__ == "__main__":', 1)
    return len(guard) == 2 and re.search(rf"\b{node.name}\(", guard[1]) is not None


def _public_definitions(
    tree: ast.Module,
) -> Iterator[tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.ClassDef | None]]:
    """Walk the public module-level functions and the public methods of module-level classes.

    Args:
        tree: A module's syntax tree.

    Yields:
        Each function with the class that holds it, or None at module level.
    """
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if not node.name.startswith("_"):
                yield node, None
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef):
                    if not member.name.startswith("_"):
                        yield member, node


def _api_called_by_a_test(
    names: set[str],
    cls: ast.ClassDef | None,
    rel: str,
    parsed: Parsed,
    readers: dict[str, set[str]],
) -> bool:
    """Tell whether a test calls a function a package defines, or a method of a class it exports.

    The function, or the class's public methods, are then that package's API, and the test is the
    API's user.

    Args:
        names: The function's spellings, or the method's name.
        cls: The method's class, or None for a function.
        rel: The module's path.
        parsed: Each module's source and syntax tree by path.
        readers: The modules that reach each name.

    Returns:
        True when a test module reaches a spelling, and the function's module is a package's
        ``__init__.py``, or the ``__init__.py`` of a package above the method's module reaches the
        class, by an import or by its name in a lazy export map.
    """
    if not any(o.startswith("tests/") for n in names for o in readers.get(n, ())):
        return False
    if cls is None:
        return rel.endswith("/__init__.py")
    spellings = {cls.name} | {f"{m}.{cls.name}" for m in _module_names(rel)}
    inits = [str(p / "__init__.py") for p in pathlib.PurePosixPath(rel).parents]
    return any(
        spellings & _reached(init, parsed[init][1])
        for init in inits
        if init in parsed and init != rel
    )


def _called_on_a_stand_in(name: str, rel: str, readers: dict[str, set[str]]) -> bool:
    """Tell whether src calls a method of a test's class by name.

    A test's class can stand in for an object src calls, a communicator or a solver, so src's reads
    of the method's name are its uses.

    Args:
        name: The method's name.
        rel: The class's module's path.
        readers: The modules that reach each name.

    Returns:
        True when the class is a test's and a src module reads the name.
    """
    return rel.startswith("tests/") and any(o.startswith("src/") for o in readers.get(name, ()))


def _unused_outside(root: pathlib.Path) -> list[str]:
    """Find public functions and methods that nothing outside their module or class uses.

    A module-level function is used when another module of its users' trees imports it or reaches it
    by name (a package exporting it counts), or when a test calls it and a package's ``__init__``
    defines it. A method is used when code outside its class reads an attribute of its name, or
    when a test calls it and a package exports its class. Either is then that package's API.
    Otherwise tests count only as users of the tests' own helpers, and src as a user of a test's
    class only when it calls the class's methods.

    Args:
        root: The repository root.

    Returns:
        One finding per function or method, at its module.
    """
    parsed = _parsed(root)
    readers = _readers(parsed)
    found = []
    for rel, (source, tree) in parsed.items():
        home = _name_lines(tree)
        for node, cls in _public_definitions(tree):
            if (
                _is_called_by_a_framework(cast("ast.FunctionDef", node), source, rel)
                or cast("ast.FunctionDef", node).name in LIBRARY_PROTOCOL
            ):
                continue
            spellings = {node.name} | {f"{m}.{node.name}" for m in _module_names(rel)}
            if cls is None and not (
                _reached_elsewhere(spellings, rel, readers)
                or _api_called_by_a_test(spellings, None, rel, parsed, readers)
            ):
                found.append(f"{rel}:{node.lineno} {node.name} is used only in its module")
            elif cls is not None and not (
                _reached_elsewhere({node.name}, rel, readers)
                or _read_outside(node.name, cls, home)
                or _api_called_by_a_test({node.name}, cls, rel, parsed, readers)
                or _called_on_a_stand_in(node.name, rel, readers)
            ):
                found.append(
                    f"{rel}:{node.lineno} {cls.name}.{node.name} is used only in its class"
                )
    return found


def _texts(source: str, tree: ast.Module) -> Iterator[tuple[int, str]]:
    """Walk a module's docstrings and comments.

    Args:
        source: The module's source.
        tree: Its syntax tree.

    Yields:
        Each docstring or comment with its first line.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            doc = ast.get_docstring(node, clean=False)
            if doc is not None:
                yield node.body[0].lineno, doc
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            yield token.start[0], token.string


def _files(root: pathlib.Path) -> Iterator[pathlib.PurePosixPath]:
    """Walk the repository's files, outside version control, environments and caches.

    Args:
        root: The repository root.

    Yields:
        Each file's path relative to the root.
    """
    for top, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIPPED_DIRS]
        for name in files:
            yield pathlib.PurePosixPath(pathlib.Path(top, name).relative_to(root).as_posix())


def _bound(node: ast.AST) -> set[str]:
    """Name what one syntax node binds or spells.

    Args:
        node: A syntax node.

    Returns:
        The identifiers the node defines or reads, and the string it holds if it is short.
    """
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return {node.name}
    if isinstance(node, ast.alias):
        return {node.asname or node.name.split(".")[-1], node.name}
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 80:
        return {node.value}
    spelled = getattr(node, "arg", None) or getattr(node, "id", None) or getattr(node, "attr", None)
    return {spelled} if isinstance(spelled, str) else set()


@functools.cache
def _defined_names(root: pathlib.Path) -> frozenset[str]:
    """Collect every name the tree spells and every file it holds.

    Args:
        root: The repository root.

    Returns:
        Identifiers, short strings, dotted module names, and each file's path with every suffix of
        it and its stem.
    """
    names = set(dir(builtins))
    for path in _files(root):
        names |= {"/".join(path.parts[i:]) for i in range(len(path.parts))} | {path.stem}
    for rel, (_, tree) in _parsed(root).items():
        names |= _module_names(rel)
        for node in ast.walk(tree):
            names |= _bound(node)
    return frozenset(names)


def _resolves(ref: str, names: frozenset[str]) -> bool:
    """Tell whether a code reference names something in the tree, a library or MALI.

    Args:
        ref: The text between backticks, a call's parentheses removed.
        names: The names the tree defines.

    Returns:
        True when the reference resolves, or when it is an expression or literal rather than a name.
    """
    if MALI_REFERENCE.search(ref) or ref in names:
        return True
    path = re.fullmatch(r"([\w./-]+\.\w+)(?::\d+(?:-\d+)?)?", ref)
    if path and "/" in path.group(1):
        module, _, attribute = path.group(1).rpartition(".")
        return path.group(1) in names or (f"{module}.py" in names and attribute in names)
    if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", ref) or keyword.iskeyword(ref):
        return True
    parts = ref.split(".")
    return parts[0] in LIBRARIES or parts[-1] in names


def _references(text: str) -> list[str]:
    """Pick the code references out of a docstring or comment.

    Single backticks mark a name. Double backticks mark a literal, which is read as a reference only
    when it is dotted or a path: a bare word there is a value, such as an option's setting.

    Args:
        text: The docstring or comment.

    Returns:
        The references, a call's parentheses removed.
    """
    names = re.findall(r"(?<!`)`([^`\n]+)`(?!`)", text)
    literals = [r for r in re.findall(r"``([^`\n]+)``", text) if re.search(r"[./]", r)]
    return [r.removesuffix("()") for r in names + literals]


@functools.cache
def _pins(names: frozenset[str]) -> tuple[str, ...]:
    """Collect the commit hashes the code holds as data: the builds a configuration pins.

    Args:
        names: The names and strings the tree spells.

    Returns:
        Each string of seven to forty hexadecimal digits.
    """
    return tuple(n for n in names if re.fullmatch(r"[0-9a-f]{7,40}", n))


def _is_pinned(commit: str, names: frozenset[str]) -> bool:
    """Tell whether an abbreviated hash names a build the code pins, such as MALI's.

    Args:
        commit: The abbreviated hash.
        names: The names and strings the tree spells.

    Returns:
        True when the hash and a pinned one abbreviate each other.
    """
    return any(pin.startswith(commit) or commit.startswith(pin) for pin in _pins(names))


def _shouts(word: str, names: frozenset[str]) -> bool:
    """Tell whether a word in capitals is emphasis rather than a name.

    Args:
        word: A word of two or more capitals, possibly possessive.
        names: The names the tree defines.

    Returns:
        True unless the word is an acronym or a name the code defines.
    """
    bare = word.removesuffix("'s")
    return bare.lower() in COMMON or (bare not in ACRONYMS and bare not in names)


def _prose_findings(rel: str, source: str, tree: ast.Module, names: frozenset[str]) -> list[str]:
    """Check a module's docstrings and comments.

    Each code reference resolves, none names the project's record, and none writes in capitals for
    emphasis.

    Args:
        rel: The module's path.
        source: Its source.
        tree: Its syntax tree.
        names: The names the tree defines.

    Returns:
        One finding per docstring or comment and kind.
    """
    found = []
    for line, text in _texts(source, tree):
        bad = sorted({r for r in _references(text) if not _resolves(r, names)})
        if bad:
            found.append(f"{rel}:{line} does not resolve: {', '.join(bad)}")
        plain = re.sub(r"`[^`\n]+`", " ", text)
        found += [f"{rel}:{line} names {what}" for what, pattern in RECORD if pattern.search(plain)]
        if any(not _is_pinned(h, names) for h in COMMIT.findall(plain)):
            found.append(f"{rel}:{line} names a commit")
        loud = sorted(
            {w for w in re.findall(r"\b[A-Z][A-Z]+(?:'s)?\b", plain) if _shouts(w, names)}
        )
        if loud:
            found.append(f"{rel}:{line} capitals for emphasis: {', '.join(loud)}")
    return found


def _src_contents(root: pathlib.Path) -> list[str]:
    """Find what under ``src`` is neither a Python module nor data a module reads.

    Args:
        root: The repository root.

    Returns:
        One finding per launcher that is not a Python entry point, and per file no module names.
    """
    files = [p for p in (root / "src").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    code = "\n".join(p.read_text() for p in files if p.suffix == ".py")
    found = []
    for path in files:
        rel = path.relative_to(root).as_posix()
        if path.suffix == ".py" or ".egg-info" in rel:
            continue
        if path.suffix in {".sh", ".bash"} or os.access(path, os.X_OK):
            found.append(f"{rel}: a launcher that is not a Python entry point")
        elif path.name not in code:
            found.append(f"{rel}: data no module reads")
    return found


def _machine_findings(root: pathlib.Path) -> list[str]:
    """Find the lines that name a machine.

    Args:
        root: The repository root.

    Returns:
        One finding per line of a text file under the checked trees, outside the banks, that names
        a machine.
    """
    found = []
    for rel in _files(root):
        if rel.parts[0] not in TREES or rel.suffix not in MACHINE_SUFFIXES:
            continue
        if rel.as_posix().startswith(BANKS):
            continue
        text = (root / rel).read_text(errors="replace")
        for n, line in enumerate(text.splitlines(), 1):
            m = MACHINE.search(line)
            if m:
                found.append(f"{rel}:{n} names a machine: {m.group(0)}")
    return found


def _rule_name(node: ast.AST) -> str | None:
    """Name the custom derivative rule a statement defines, if it defines one.

    Args:
        node: A syntax node.

    Returns:
        A decorated function's name, or a primitive's own name (its literal, else the constant or
        variable that holds it); None for anything else.
    """
    if isinstance(node, ast.FunctionDef):
        rules = [d for d in node.decorator_list if RULE_DECORATOR.search(ast.unparse(d))]
        return node.name if rules else None
    if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
        return None
    if not RULE_CALL.search(ast.unparse(node.value.func)):
        return None
    arg = node.value.args[0] if node.value.args else None
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    return arg.id if isinstance(arg, ast.Name) else ast.unparse(node.targets[0])


def _is_inversion(rel: str) -> bool:
    """Tell whether a module is the inversion's or the optimizer's.

    Args:
        rel: The module's path.

    Returns:
        True for the modules under ``src/jaxmali/inversion/`` and ``src/jaxmali/optimize.py``.
    """
    return rel.startswith(("src/jaxmali/inversion/", "src/jaxmali/optimize.py"))


def _derivative_docs(parsed: Parsed, model: bool) -> str:
    """Join the docstrings a reader looks in for a derivative rule.

    Args:
        parsed: Each module's source and syntax tree by path.
        model: ``Model``'s public methods when True; otherwise the inversion's and the optimizer's
            public functions and methods.

    Returns:
        The docstrings, joined.
    """
    docs = []
    for rel, (_, tree) in parsed.items():
        for node, cls in _public_definitions(tree):
            in_model = rel == MODEL and cls is not None and cls.name == "Model"
            if in_model if model else _is_inversion(rel):
                docs.append(ast.get_docstring(node) or "")
    return "\n".join(docs)


def _unnamed_rules(parsed: Parsed) -> list[str]:
    """Find custom derivative rules that no public derivative method's docstring names.

    The model's rules are named in ``Model``'s public methods; the inversion's in its own.

    Args:
        parsed: Each module's source and syntax tree by path.

    Returns:
        One finding per rule, at the module that defines it.
    """
    docs = {model: _derivative_docs(parsed, model=model) for model in (True, False)}
    found = []
    for rel, (_, tree) in parsed.items():
        model = not _is_inversion(rel)
        for node in ast.walk(tree) if rel.startswith("src/") else ():
            name = _rule_name(node)
            if name is not None and not re.search(rf"\b{re.escape(name)}\b", docs[model]):
                where = "Model's" if model else "the inversion's"
                found.append(
                    f"{rel}:{cast('ast.stmt', node).lineno} {name} is named in none of "
                    f"{where} public methods"
                )
    return found


#: A comment that suppresses a check: ruff's and flake8's ``noqa`` (a line's or a file's), mypy's
#: ``type: ignore``, the formatters' ``fmt: skip``/``off`` and ``isort: skip``, pylint's
#: ``disable`` and coverage's ``pragma: no cover``.
_SUPPRESSION = re.compile(
    r"#\s*(noqa\b|ruff:\s*noqa|type:\s*ignore|fmt:\s*(skip|off)|isort:\s*skip|pylint:\s*disable"
    r"|pragma:\s*no\s*cover)"
)


def _inline_suppressions(rel: str, source: str) -> list[str]:
    """Find the comments that suppress a check, but ``noqa: F401`` in a package's ``__init__.py``.

    Args:
        rel: The module's path.
        source: Its source.

    Returns:
        One finding per suppressing comment.
    """
    init = rel.endswith("__init__.py")
    return [
        f"{rel}:{token.start[0]} suppresses a check: {token.string}"
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
        and _SUPPRESSION.search(token.string)
        and not (init and re.fullmatch(r"#\s*noqa:\s*F401\s*", token.string))
    ]


def _private_imports(rel: str, tree: ast.Module) -> list[str]:
    """Find imports of another module's private name.

    Ruff's import-private-name rule passes an import from a module of the same package, which every
    import inside ``jaxmali`` is, so this check reads every import.

    Args:
        rel: The importing module's path.
        tree: Its syntax tree.

    Returns:
        One finding per private name imported from another module.
    """
    return [
        f"{rel}:{node.lineno} imports {a.name} from {_absolute(rel, node)}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and _absolute(rel, node) not in _module_names(rel)
        for a in node.names
        if a.name.startswith("_") and not a.name.endswith("__")
    ]


def _list_findings(root: pathlib.Path) -> list[str]:
    """Check that the exception list excepts files that exist from the size rules alone.

    Each path it names exists and is excepted from exactly the size rules, pylint's
    ``ignore-paths`` names no path, and no ``ignore_errors`` override excuses a module from the
    type check.

    Args:
        root: The repository root.

    Returns:
        One finding per missing path, per path excepted from other than the size rules, per
        pattern of pylint's ``ignore-paths``, and per module an ``ignore_errors`` override excuses.
    """
    table = _tool(root)["ruff"]["lint"].get("per-file-ignores", {})
    found = [f"{p}: listed, and no such file" for p in sorted(table) if not (root / p).exists()]
    found += [f"{p}: excepted from {sorted(c)}" for p, c in table.items() if set(c) != SIZE_RULES]
    ignored = _tool(root).get("pylint", {}).get("main", {}).get("ignore-paths", [])
    found += [f"{pat}: pylint excuses it" for pat in ignored]
    excused = sorted(
        m
        for o in _tool(root).get("mypy", {}).get("overrides", [])
        if o.get("ignore_errors")
        for m in ([o["module"]] if isinstance(o["module"], str) else o["module"])
    )
    return found + [f"{m}: mypy excuses it" for m in excused]


def _long_module_findings(root: pathlib.Path) -> list[str]:
    """Check that the long modules' pylint hook excepts exactly the modules over the length limit.

    pylint runs as two hooks: one on every module but the long ones, and one on the long ones with
    ``too-many-lines`` alone turned off. The first excludes the pattern the second runs on.

    Args:
        root: The repository root.

    Returns:
        One finding per hook layout that is not those two, and per checked module that the pattern
        names within the limit or leaves out over it.
    """
    import yaml

    config = yaml.safe_load((root / ".pre-commit-config.yaml").read_text())
    hooks = [h for r in config["repos"] for h in r["hooks"] if h["id"] == "pylint"]
    if len(hooks) != 2:
        return [f"pylint runs as {len(hooks)} hooks, not the tree's and the long modules'"]
    tree, long = hooks
    pattern = long.get("files", "")
    found = []
    if tree.get("exclude") != pattern:
        found.append("the tree's pylint hook does not exclude exactly the long modules")
    if long.get("args") != ["--disable=too-many-lines"]:
        found.append(f"the long modules' pylint hook runs with {long.get('args')}")
    limit = _tool(root)["pylint"]["format"]["max-module-lines"]
    for rel, (source, _) in sorted(_parsed(root).items()):
        n, excepted = len(source.splitlines()), bool(re.search(pattern, rel))
        if excepted and n <= limit:
            found.append(f"{rel}: {n} lines, within {limit}, and excepted from the limit")
        elif not excepted and n > limit:
            found.append(f"{rel}: {n} lines, over {limit}, and not excepted")
    return found


def test_only_the_modules_over_the_length_limit_skip_its_check(tmp_path: pathlib.Path) -> None:
    """The long modules' pylint hook names exactly the modules over 3,000 lines.

    Each is excepted from ``too-many-lines`` alone and from no other check, so a module that comes
    within the limit leaves the list, and none joins it but by passing the limit.

    Args:
        tmp_path: A scratch repository whose long-module hook names a module within its limit, and
            leaves out one over it, and whose other hook excludes another pattern.
    """
    (tmp_path / "pyproject.toml").write_text("[tool.pylint.format]\nmax-module-lines = 3\n")
    (tmp_path / ".pre-commit-config.yaml").write_text(
        "repos:\n  - repo: r\n    hooks:\n"
        "      - id: pylint\n        exclude: ^src/other[.]py$\n"
        "      - id: pylint\n        files: ^src/short[.]py$\n"
        "        args: [--disable=too-many-lines]\n"
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "short.py").write_text("A = 1\n")
    (tmp_path / "src" / "long.py").write_text("A = 1\nB = 2\nC = 3\nD = 4\n")
    assert _long_module_findings(tmp_path) == [
        "the tree's pylint hook does not exclude exactly the long modules",
        "src/long.py: 4 lines, over 3, and not excepted",
        "src/short.py: 1 lines, within 3, and excepted from the limit",
    ], _long_module_findings(tmp_path)
    assert not _long_module_findings(ROOT), "\n".join(_long_module_findings(ROOT))


def test_a_public_function_or_method_is_used_outside_its_module_or_class(
    tmp_path: pathlib.Path,
) -> None:
    """A public function is used by another module, and a public method by code outside its class.

    One used only at home is private. A test's call counts for a function a package defines and a
    method of a class its package exports, and for nothing else in src; src's call counts for a
    method of a test's stand-in. A test's program's call is the test's; a pinned line is not.

    Args:
        tmp_path: A scratch repository for the injected violation.
    """
    for root in ("bare", "exported"):
        package = tmp_path / root / "src" / "jaxmali"
        package.mkdir(parents=True)
        (package / "injected.py").write_text(
            "def helper():\n    return 1\n\n\ndef law():\n    return helper()\n\n\n"
            "class Exported:\n    def shown(self):\n        return 1\n\n"
            "    def inner(self):\n        return self.shown()\n\n\n"
            "class Hidden:\n    def kept(self):\n        return 1\n"
        )
        (package / "caller.py").write_text(
            "from jaxmali.injected import law\n\nlaw()\n\n\n"
            "def _call(obj):\n    return obj.ping()\n"
        )
        (tmp_path / root / "tests").mkdir()
        (tmp_path / root / "tests" / "test_injected.py").write_text(
            "from jaxmali.injected import Exported, Hidden\n\nExported().shown()\nHidden().kept()\n"
            "\n\nclass Stand:\n    def ping(self):\n        return 1\n\n"
            "    def idle(self):\n        return 1\n"
            + ("\n\nRUN = 'from jaxmali import probe; probe()'\n" if root == "exported" else "")
            + ("\n\nPINNED = 'value = jaxmali.probe()'\n" if root == "bare" else "")
        )
        (package / "__init__.py").write_text("def probe():\n    return 1\n")
    (package / "__init__.py").write_text(
        '_EXPORTS = {"Exported": "jaxmali.injected"}\n\n\ndef probe():\n    return 1\n'
    )
    bare = [
        "src/jaxmali/__init__.py:1 probe is used only in its module",
        f"{INJECTED}:1 helper is used only in its module",
        f"{INJECTED}:10 Exported.shown is used only in its class",
        f"{INJECTED}:13 Exported.inner is used only in its class",
        f"{INJECTED}:18 Hidden.kept is used only in its class",
        "tests/test_injected.py:11 Stand.idle is used only in its class",
    ]
    assert _unused_outside(tmp_path / "bare") == bare
    assert _unused_outside(tmp_path / "exported") == [bare[1], *bare[3:]]
    found = _unused_outside(ROOT)
    assert not found, "\n".join(found)


def test_docstrings_and_comments_resolve_and_name_no_record() -> None:
    """A docstring or comment refers only to what exists, and names no record.

    A code reference resolves in the tree or is MALI's, and no docstring or comment names the
    record, a section, a date or a commit, or writes in capitals for emphasis.
    """
    names = _defined_names(ROOT)
    bad_texts = (
        "# see `no_such_name_anywhere`\n",
        "# THE RULE\n",
        "# as the plan says\n",
        "# since 2026-01-02\n",
        "# fixed at 1a2b3c4d\n",
    )
    for bad in bad_texts:
        assert _prose_findings(INJECTED, bad, ast.parse(bad), names), bad
    good = (
        "# `config_dt`, `_prose_findings`, `numpy.asarray`, ``on``, MALI 175ca1c47, 2.641857e+00\n"
    )
    assert not _prose_findings(INJECTED, good, ast.parse(good), names)
    found = [
        f
        for rel, (src, tree) in _parsed(ROOT).items()
        for f in _prose_findings(rel, src, tree, names)
    ]
    assert not found, "\n".join(found)


def test_src_holds_python_modules_and_the_data_they_read(tmp_path: pathlib.Path) -> None:
    """Everything under ``src`` is a Python module or data a module reads.

    A launcher is a Python entry point.

    Args:
        tmp_path: A scratch repository for the injected violations.
    """
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "run.sh").write_text("#!/bin/bash\n")
    (tmp_path / "src" / "table.json").write_text("{}\n")
    assert len(_src_contents(tmp_path)) == 2
    found = _src_contents(ROOT)
    assert not found, "\n".join(found)


def test_nothing_names_a_machine_but_the_mpi_rank_count(tmp_path: pathlib.Path) -> None:
    """Nothing in src, examples or tests names a machine; a bank records the host it was read on.

    The negative control: a module naming each kind of machine reference is reported once per
    line, and the same lines in a bank are not.

    Args:
        tmp_path: A scratch repository for the injected violations.
    """
    lines = [
        "# measured on an " + "r" + "6a.8xlarge",
        "# the " + "c" + "7a host",
        "# staged on " + "E" + "FS",
        "# an " + "E" + "C2 instance",
        "# AMD " + "E" + "PYC 7R13",
        "# on the " + "dev" + " box",
        "# on the " + "compute" + " box",
        "# " + "compute" + "3",
        "# /m" + "nt/shared/data",
        "# /h" + "ome/someone/runs",
        "# pinned to " + "0-7" + ",16-23",
    ]
    (tmp_path / "src" / "jaxmali").mkdir(parents=True)
    (tmp_path / "src" / "jaxmali" / "injected.py").write_text("\n".join(lines) + "\n")
    (tmp_path / "tests" / "baselines" / "banked").mkdir(parents=True)
    (tmp_path / "tests" / "baselines" / "banked" / "kind.json").write_text("\n".join(lines) + "\n")
    found = _machine_findings(tmp_path)
    assert [f.split(" names")[0] for f in found] == [
        f"{INJECTED}:{n}" for n in range(1, len(lines) + 1)
    ], found
    found = _machine_findings(ROOT)
    assert not found, "\n".join(found)


def test_every_custom_derivative_rule_is_named_where_its_derivative_is_documented() -> None:
    """A custom derivative rule is named in the docstring of a public derivative method.

    ``Model``'s methods name the model's rules, and the inversion's name its own.
    """
    rule = "import jax\n\n\n@jax.custom_vjp\ndef node(x):\n    return x\n"
    injected = {"src/jaxmali/solver/injected.py": (rule, ast.parse(rule))}
    expected = "src/jaxmali/solver/injected.py:5 node is named in none of Model's public methods"
    assert _unnamed_rules(injected) == [expected]
    found = _unnamed_rules(_parsed(ROOT))
    assert not found, "\n".join(found)


def test_no_inline_suppression_but_a_kept_import_in_an_init_module() -> None:
    """No comment suppresses a check, but ``noqa: F401`` on a re-export in an ``__init__.py``.

    The negative control: each spelling of a suppression in a module is found, and so is a
    ``noqa`` other than F401 in an ``__init__.py``.
    """
    for comment in (
        "# noqa: E731",
        "# noqa",
        "# ruff: noqa",
        "# type: ignore[attr-defined]",
        "# fmt: skip",
        "# isort: skip",
        "# pylint: disable=unused-argument",
        "# pragma: no cover",
        "# a reason  # noqa: BLE001",
        "# noqa: F401",
    ):
        assert _inline_suppressions(INJECTED, f"x = 1  {comment}\n"), comment
    assert _inline_suppressions("src/jaxmali/__init__.py", "f = 1  # noqa: E731\n")
    assert not _inline_suppressions("src/jaxmali/__init__.py", "import os  # noqa: F401\n")
    found = [f for rel, (src, _) in _parsed(ROOT).items() for f in _inline_suppressions(rel, src)]
    assert not found, "\n".join(found)


def test_no_module_imports_another_modules_private_name() -> None:
    """A private name stays in its module: no module imports another module's private name."""
    same_package = "from jaxmali.model import _step\n"
    assert _private_imports("src/jaxmali/injected.py", ast.parse(same_package))
    assert not _private_imports("src/jaxmali/model.py", ast.parse(same_package))
    found = [f for rel, (_, tree) in _parsed(ROOT).items() for f in _private_imports(rel, tree)]
    assert not found, "\n".join(found)


def test_the_exception_list_is_one_list(tmp_path: pathlib.Path) -> None:
    """The exception list excepts files that exist from the size rules alone; pylint and mypy none.

    Args:
        tmp_path: A scratch repository whose configuration lists a missing file and excepts a file
            from a rule other than size, excuses a path to pylint and excuses a module from the type
            check.
    """
    size = ", ".join(f'"{c}"' for c in sorted(SIZE_RULES))
    (tmp_path / "pyproject.toml").write_text(
        f'[tool.ruff.lint.per-file-ignores]\n"src/gone.py" = [{size}]\n'
        '"pyproject.toml" = ["E501"]\n\n'
        '[tool.pylint.main]\nignore-paths = ["^src/other\\\\.py$"]\n\n'
        '[[tool.mypy.overrides]]\nmodule = ["other"]\nignore_errors = true\n'
    )
    assert len(_list_findings(tmp_path)) == 4, _list_findings(tmp_path)
    assert not _list_findings(ROOT), "\n".join(_list_findings(ROOT))
