"""The rows that hold the code rules themselves, 0 solves.

CLAUDE.md's code rules section names every rule ruff, pylint and the code-rule rows enforce. Each
check is a function of its inputs, so its row also shows it red on an injected violation.
"""

import ast
import pathlib
import re
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[2]
#: the modules whose rows are code rules
ROW_MODULES = (
    "tests/unit/test_architecture.py",
    "tests/unit/test_code_standards.py",
    "tests/unit/test_code_rules.py",
)
#: the calls a module-level import may follow, each setting what the import reads: the precision jax
#: gives the arrays the imported modules build as they load, and the path a tree's imports resolve
#: through
SETS_WHAT_AN_IMPORT_READS = ("jax.config.update",)
#: the private members ruff's ``SLF001`` passes (its default ``ignore-names``, a named tuple's)
PASSED_MEMBERS = frozenset({"_make", "_asdict", "_replace", "_fields", "_field_defaults"})
TREES = ("src", "examples", "tests", "tools")
#: the library private modules the code imports, where the library exports no route to them
LIBRARY_PRIVATE_MODULES = ("jax._src", "_thread")


def _section(md: str) -> str:
    """Cut CLAUDE.md's code rules section out of its text.

    Args:
        md: CLAUDE.md's text.

    Returns:
        The text from the ``## Code rules`` heading to the next heading of its level.
    """
    start = md.index("\n## Code rules\n")
    end = md.find("\n## ", start + 1)
    return md[start : end if end >= 0 else len(md)]


def _enforced(root: pathlib.Path) -> list[str]:
    """List the rules the checks enforce, each spelled as CLAUDE.md names it.

    Args:
        root: The repository.

    Returns:
        Each ruff code selected, each limit as ``name = value``, the docstring convention, each
        pylint message enabled, and each code-rule row's name.
    """
    config = tomllib.loads((root / "pyproject.toml").read_text())
    ruff, pylint = config["tool"]["ruff"], config["tool"]["pylint"]
    lint = ruff["lint"]
    limits = {
        "line-length": ruff["line-length"],
        **lint["mccabe"],
        **lint["pylint"],
        "max-module-lines": pylint["format"]["max-module-lines"],
    }
    rules = [*lint["select"], *(f"{name} = {value}" for name, value in limits.items())]
    rules.append(f'convention = "{lint["pydocstyle"]["convention"]}"')
    rules += pylint["messages control"]["enable"]
    for rel in ROW_MODULES:
        body = ast.parse((root / rel).read_text()).body
        rules += [n.name for n in body if isinstance(n, ast.FunctionDef) and n.name[:5] == "test_"]
    return rules


def _unstated(md: str, rules: list[str]) -> list[str]:
    """List the rules CLAUDE.md's code rules section does not name.

    Args:
        md: CLAUDE.md's text.
        rules: The rules the checks enforce (`_enforced`).

    Returns:
        Each rule no backticked span of the section spells.
    """
    named = set(re.findall(r"`([^`]+)`", _section(md)))
    return [rule for rule in rules if rule not in named]


def _dotted(node: ast.AST) -> str:
    """Spell an attribute chain as its dotted name.

    Args:
        node: A name or an attribute of one.

    Returns:
        The dotted name, empty when the chain does not end in a name.
    """
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


def _holds_only_imports(stmt: ast.stmt) -> bool:
    """Whether a statement is an import, or an ``if`` or ``try`` whose blocks hold only imports.

    Args:
        stmt: The statement.

    Returns:
        Whether it does.
    """
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return True
    if not isinstance(stmt, (ast.If, ast.Try)):
        return False
    blocks = [stmt.body, stmt.orelse, *([stmt.finalbody] if isinstance(stmt, ast.Try) else [])]
    blocks += [h.body for h in getattr(stmt, "handlers", [])]
    inner = [s for block in blocks for s in block if not isinstance(s, ast.Pass)]
    return all(_holds_only_imports(s) for s in inner)


def _may_precede_an_import(stmt: ast.stmt, first: bool) -> bool:
    """Whether a module-level statement leaves the imports that follow it at the module's top.

    As ruff's ``E402`` reads it: the module's docstring, an import, a block of imports under an
    ``if`` or a ``try``, and a change of ``sys.path`` or ``os.environ``; and the case its rule
    states, a call that sets what an import reads (`SETS_WHAT_AN_IMPORT_READS`).

    Args:
        stmt: The statement.
        first: Whether it opens the module.

    Returns:
        Whether an import may follow it.
    """
    if _holds_only_imports(stmt):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        name = _dotted(stmt.value.func)
        sets = any(name == c or name.endswith("." + c) for c in SETS_WHAT_AN_IMPORT_READS)
        return sets or name.startswith(("sys.path.", "os.environ."))
    if isinstance(stmt, (ast.Assign, ast.AugAssign)):
        targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
        paths = [_dotted(t.value if isinstance(t, ast.Subscript) else t) for t in targets]
        return all(p in ("sys.path", "os.environ") for p in paths)
    return first and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)


def _late_imports(tree: ast.Module) -> list[int]:
    """List the module-level imports that follow a statement no import may follow.

    Args:
        tree: A module.

    Returns:
        Each such import's line.
    """
    late, ended = [], False
    for i, stmt in enumerate(tree.body):
        if isinstance(stmt, (ast.Import, ast.ImportFrom)) and ended:
            late.append(stmt.lineno)
        ended = ended or not _may_precede_an_import(stmt, first=i == 0)
    return late


def test_an_import_follows_only_imports_and_what_sets_what_it_reads() -> None:
    """An import leads its module, after what ruff's ``E402`` admits and what sets what it reads.

    A module's imports follow only its docstring, other imports, a change of ``sys.path`` or
    ``os.environ``, and a call that sets what the import reads: ``jax.config.update``, which sets
    the precision of the arrays the imported modules build as they load. Ruff reads no such call,
    so this row holds ``E402`` in its place.

    The negative control: an import after an assignment, and after a call that sets nothing, is
    reported; after ``jax.config.update`` it is not.
    """
    files = [p for d in ("src", "examples", "tests", "tools") for p in (ROOT / d).rglob("*.py")]
    found = [
        f"{p.relative_to(ROOT)}:{line}"
        for p in files
        for line in _late_imports(ast.parse(p.read_text()))
    ]
    assert len(files) > 200, len(files)
    assert not found, "\n".join(found)
    head = '"""A module."""\nimport jax\n'
    assert _late_imports(ast.parse(head + "x = 1\nimport os\n")) == [4]
    assert _late_imports(ast.parse(head + "jax.devices()\nimport os\n")) == [4]
    assert not _late_imports(ast.parse(head + 'jax.config.update("x", 1)\nimport os\n'))


def _sources(root: pathlib.Path) -> dict[str, ast.Module]:
    """Parse every module of the trees.

    Args:
        root: The repository.

    Returns:
        Each module's syntax tree, by its path.
    """
    paths = (p for d in TREES for p in (root / d).rglob("*.py") if "__pycache__" not in p.parts)
    return {str(p.relative_to(root)): ast.parse(p.read_text()) for p in paths}


def _is_private(name: str) -> bool:
    """Whether a name or a module's segment is private: a leading underscore, and not a dunder.

    Args:
        name: The name.

    Returns:
        Whether it is.
    """
    return name.startswith("_") and not name.endswith("__")


def _private_module_imports(tree: ast.Module, admitted: tuple[str, ...]) -> list[str]:
    """List the imports of a private module that the case does not admit.

    A module is private when a segment of its dotted path is (`_is_private`); a relative import's
    path counts. The case admits a module of `admitted` and a module inside one.

    Args:
        tree: A module.
        admitted: The private modules the case admits (`LIBRARY_PRIVATE_MODULES`).

    Returns:
        Each refused import's line and module.
    """
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            paths = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            paths = ["." * node.level + (node.module or "")]
        else:
            continue
        out += [
            f"line {node.lineno}: {path}"
            for path in paths
            if any(map(_is_private, path.lstrip(".").split(".")))
            if not any(path == a or path.startswith(a + ".") for a in admitted)
        ]
    return out


def _defined(trees: dict[str, ast.Module]) -> set[str]:
    """Name everything the tree defines: its functions, classes, and assigned names and attributes.

    Args:
        trees: The tree's modules (`_sources`).

    Returns:
        The names.
    """
    out = set()
    for tree in trees.values():
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(n.name)
            elif isinstance(n, (ast.Name, ast.Attribute)) and isinstance(n.ctx, ast.Store):
                out.add(n.id if isinstance(n, ast.Name) else n.attr)
    return out


def _built_from_source(scope: ast.AST, builders: set[str]) -> set[str]:
    """Name the modules a scope builds from source: bound to ``types.ModuleType(...)`` or a builder.

    Args:
        scope: A function or a module.
        builders: The module's functions that return a module they build (`_builders`).

    Returns:
        The names so bound in the scope's own statements.
    """
    return {
        t.id
        for n in ast.walk(scope)
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
        if _dotted(n.value.func) in ("types.ModuleType", *builders)
        for t in n.targets
        if isinstance(t, ast.Name)
    }


def _builders(tree: ast.Module) -> set[str]:
    """Name the module's functions that return a module they build from source.

    Args:
        tree: A module.

    Returns:
        Each function whose ``return`` gives a name it binds to ``types.ModuleType(...)``.
    """
    out = set()
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef):
            built = _built_from_source(fn, set())
            returns = (n.value for n in ast.walk(fn) if isinstance(n, ast.Return))
            if any(isinstance(r, ast.Name) and r.id in built for r in returns):
                out.add(fn.name)
    return out


def _private_member_reads(tree: ast.Module) -> list[tuple[ast.Attribute, ast.AST]]:
    """List each use of another object's private member, as ruff's ``SLF001`` reads it.

    A member is another object's unless it is read on ``self``, ``cls``, ``mcs``, ``super()`` or a
    class from within that class; ruff passes a name that also ends in an underscore (``_fields_``,
    a ctypes structure's) and the members in `PASSED_MEMBERS`.

    Args:
        tree: A module.

    Returns:
        Each such attribute, with the function or module it is read in.
    """
    out = []

    def visit(node: ast.AST, classes: frozenset[str], scope: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                visit(child, classes | {child.name}, scope)
                continue
            if isinstance(child, ast.Attribute) and child.attr[:1] == "_" != child.attr[-1:]:
                value = child.value
                own = isinstance(value, ast.Name) and value.id in {"self", "cls", "mcs", *classes}
                own = own or isinstance(value, ast.Call) and _dotted(value.func) == "super"
                if not own and child.attr not in PASSED_MEMBERS:
                    out.append((child, scope))
            is_function = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            visit(child, classes, child if is_function else scope)

    visit(tree, frozenset(), tree)
    return out


def _foreign_member_reads(tree: ast.Module, defined: set[str], admit: bool = True) -> list[str]:
    """List the private-member uses the rule refuses.

    The rule's case admits a member the tree defines nowhere (a library's, such as a jitted
    function's ``_cache_size``, or a past commit's) and a member of a module the scope builds from
    another commit's source.

    Args:
        tree: A module.
        defined: Everything the tree defines (`_defined`).
        admit: Whether the case is admitted.

    Returns:
        Each refused use's line and member.
    """
    builders = _builders(tree)
    out = []
    for attr, scope in _private_member_reads(tree):
        built = _built_from_source(scope, builders)
        on_built = isinstance(attr.value, ast.Name) and attr.value.id in built
        if not admit or (attr.attr in defined and not on_built):
            out.append(f"line {attr.lineno}: {attr.attr}")
    return out


def test_only_a_library_s_private_module_is_imported() -> None:
    """No module imports a private module but a library's that exports no route to what it needs.

    Ruff's ``PLC2701`` cannot tell a library's private module from the tree's, so this row holds it
    for modules, and `test_no_module_imports_another_modules_private_name` for names. The case is
    `LIBRARY_PRIVATE_MODULES`: jax's ``jax._src`` (its interpreters and its backend compile) and
    the standard library's ``_thread``.

    The negative control: a private module of ``jaxmali``, a relative one and another library's are
    reported; ``jax._src``'s is not.
    """
    trees = _sources(ROOT)
    found = [
        f"{rel}: {f}"
        for rel, tree in trees.items()
        for f in _private_module_imports(tree, LIBRARY_PRIVATE_MODULES)
    ]
    assert len(trees) > 200, len(trees)
    assert not found, "\n".join(found)
    for refused in ("from jaxmali.core._x import y", "from ._x import y", "import numpy._core"):
        assert _private_module_imports(ast.parse(refused), LIBRARY_PRIVATE_MODULES), refused
    assert not _private_module_imports(
        ast.parse("from jax._src import core"), LIBRARY_PRIVATE_MODULES
    )
    assert not _private_module_imports(ast.parse("import _thread"), LIBRARY_PRIVATE_MODULES)


def test_a_private_member_the_tree_defines_is_used_only_by_its_object() -> None:
    """No code uses another object's private member that the tree defines.

    Ruff's ``SLF001`` cannot tell whose a member is, so this row holds it, read as ruff reads it.
    The case: a member the tree defines nowhere, a library's with no public query (a jitted
    function's ``_cache_size``, an ``RLock``'s ``_is_owned``), and a member of a module a pre-fix
    arm builds from its parent's source (``types.ModuleType``, or a function returning one).

    The negative control: a private member the tree defines, read on another object, is reported;
    on ``self``, on a module built from source, or one the tree defines nowhere, it is not.
    """
    trees = _sources(ROOT)
    defined = _defined(trees)
    found = [
        f"{rel}: {f}" for rel, tree in trees.items() for f in _foreign_member_reads(tree, defined)
    ]
    assert not found, "\n".join(found)
    assert "_step" in defined and "_no_such_member" not in defined
    assert _foreign_member_reads(ast.parse("m.a._step()\n"), defined) == ["line 1: _step"]
    assert not _foreign_member_reads(ast.parse("m.a._no_such_member()\n"), defined)
    built = "import types\nm = types.ModuleType('m')\nm._step()\n"
    assert not _foreign_member_reads(ast.parse(built), defined)
    method = "class A:\n    def f(self):\n        return self._step()\n"
    assert not _foreign_member_reads(ast.parse(method), defined)


#: the decorators under which ruff's ``PLR6301`` reads no method: a static or class method, a
#: property and its accessors, an abstract method, an override and an overload
NOT_A_SELF_METHOD = frozenset(
    {
        "staticmethod",
        "classmethod",
        "property",
        "cached_property",
        "setter",
        "getter",
        "deleter",
        "abstractmethod",
        "override",
        "overload",
    }
)


def _is_stub(body: list[ast.stmt]) -> bool:
    """Whether a function's body is a stub: its docstring, ``pass``, ``...`` or a raise alone.

    Args:
        body: The function's statements.

    Returns:
        Whether every statement, its docstring aside, is ``pass``, ``...`` or a ``raise``.
    """
    return all(
        isinstance(s, (ast.Pass, ast.Raise))
        or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
        for s in body
    )


def _self_methods(cls: ast.ClassDef) -> dict[str, bool]:
    """Read each method as ruff's ``PLR6301`` does: whether it uses its first argument.

    Args:
        cls: The class.

    Returns:
        Each method's name and whether it uses ``self``: a method that is no dunder, takes an
        argument, is under none of `NOT_A_SELF_METHOD`, is no stub and calls no ``super()``. A
        use is a read of its first argument anywhere in its body, a nested scope's included.
    """
    out = {}
    for fn in cls.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        args = [*fn.args.posonlyargs, *fn.args.args]
        names = {_dotted(d.func if isinstance(d, ast.Call) else d) for d in fn.decorator_list}
        if (
            not args
            or (fn.name[:2] == "__" and fn.name[-2:] == "__")
            or {n.rsplit(".", 1)[-1] for n in names} & NOT_A_SELF_METHOD
            or _is_stub(fn.body)
        ):
            continue
        nodes = [n for s in fn.body for n in ast.walk(s)]
        if any(isinstance(n, ast.Call) and _dotted(n.func) == "super" for n in nodes):
            continue
        out[fn.name] = any(
            isinstance(n, ast.Name) and n.id == args[0].arg and isinstance(n.ctx, ast.Load)
            for n in nodes
        )
    return out


def _unused_self(trees: dict[str, ast.Module]) -> list[str]:
    """List each method that never uses ``self`` and that no subclass overrides using ``self``.

    Args:
        trees: Each module's syntax tree, by its path.

    Returns:
        ``path:line: Class.method`` for each. A subclass is any class of the trees whose bases, by
        name and through their own bases, reach the method's class.
    """
    classes = [
        (rel, c) for rel, t in trees.items() for c in ast.walk(t) if isinstance(c, ast.ClassDef)
    ]
    bases: dict[str, set[str]] = {}
    for _, c in classes:
        bases.setdefault(c.name, set()).update(_dotted(b).rsplit(".", 1)[-1] for b in c.bases)
    uses = {id(c): _self_methods(c) for _, c in classes}

    def reaches(name: str, target: str, seen: frozenset = frozenset()) -> bool:
        return target in bases.get(name, set()) or any(
            reaches(b, target, seen | {name}) for b in bases.get(name, set()) - seen
        )

    found = []
    for rel, c in classes:
        for name, used in uses[id(c)].items():
            overridden = any(
                uses[id(d)].get(name) and reaches(d.name, c.name)
                for _, d in classes
                if d.name != c.name
            )
            if not used and not overridden:
                line = next(f.lineno for f in c.body if getattr(f, "name", None) == name)
                found.append(f"{rel}:{line}: {c.name}.{name}")
    return found


def test_a_method_not_using_self_is_a_function_unless_a_subclass_override_uses_self() -> None:
    """A method that never uses ``self`` is a function, unless a subclass's override uses ``self``.

    Ruff's ``PLR6301`` cannot see a subclass, so this row holds it, read as ruff reads it. The case:
    a hook the class's own code reaches through ``self``, which a subclass overrides with a method
    that uses ``self`` (mypy refuses a static or class method under an instance override).

    The negative control: a method that never uses ``self`` is reported, and still is when its
    subclass's override does not use ``self`` either; under an override that does, or as a static
    method, a property, a dunder, a stub or a ``super()`` caller, it is not.
    """
    trees = _sources(ROOT)
    found = _unused_self(trees)
    assert not found, "\n".join(found)
    base = "class A:\n    def f(self, x):\n        return x\n"
    assert _unused_self({"m.py": ast.parse(base)}) == ["m.py:2: A.f"]
    plain = base + "\n\nclass B(A):\n    def f(self, x):\n        return 2 * x\n"
    assert _unused_self({"m.py": ast.parse(plain)}) == ["m.py:2: A.f", "m.py:7: B.f"]
    hook = base + "\n\nclass B(A):\n    def f(self, x):\n        return self.k * x\n"
    assert not _unused_self({"m.py": ast.parse(hook)})
    deep = hook.replace("class B(A)", "class C(A):\n    pass\n\n\nclass B(C)")
    assert not _unused_self({"m.py": ast.parse(deep)})
    for other in (
        "class A:\n    @staticmethod\n    def f(x):\n        return x\n",
        "class A:\n    @property\n    def f(self):\n        return 1\n",
        "class A:\n    def __len__(self):\n        return 1\n",
        "class A:\n    def f(self, x):\n        raise NotImplementedError\n",
        "class A(B):\n    def f(self, x):\n        return super().f(x)\n",
    ):
        assert not _unused_self({"m.py": ast.parse(other)}), other


def test_claude_md_states_every_rule_a_check_enforces() -> None:
    """CLAUDE.md's code rules section names every rule ruff, pylint and the code-rule rows enforce.

    The negative control: the section with the line naming one rule taken out reports that rule.
    """
    md = (ROOT / "CLAUDE.md").read_text()
    rules = _enforced(ROOT)
    assert len(rules) > 40, rules
    assert not _unstated(md, rules), _unstated(md, rules)
    line = next(ln for ln in _section(md).splitlines() if "`PLR0914`" in ln)
    cut = md.replace(line + "\n", "")
    assert line not in cut
    assert "PLR0914" in _unstated(cut, rules), _unstated(cut, rules)
