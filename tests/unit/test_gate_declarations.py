"""Every attribute names its gate, and every named gate collects.

The gates are declared once:
- in `core/variants.py`: each variant's MALI gate and reduction row (`FO_MODES`), each option's
  row (`FO_SPELLINGS`), each derivative operator's rows (`FO_OPERATORS`), and the production
  gates (`PRODUCTION_GATES`);
- in `core/config.py`: each setting's row (`FO_SETTINGS`);
- in `reference.py`: the modules that read each MALI reference case (`REGISTRY`).

A gate that does not collect cannot run, and an attribute that names none is held by nothing.
0 solves: the declared files are collected, never run.
"""

import ast
import copy
import fnmatch
import os
import pathlib
import subprocess
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

_REPO = pathlib.Path(__file__).resolve().parents[2]


#: where the derivative operators are methods: `FO_OPERATORS`' keys name them
_OPERATOR_HOME = ("src/jaxmali/solver/fo/head.py", "FOBackend")


def _name_table_rows(
    tables: dict, add: Callable[[str, str, str], None], pairs: Callable[..., list]
) -> None:
    """Add each gate a configuration table names, by the table, the key and the field naming it.

    Args:
        tables: The configuration's tables, by name.
        add: Adds a gate, its row and who names it.
        pairs: A field's value as its (file, row) pairs.
    """
    for table, fields in (
        ("FO_MODES", ("mali_gate", "reduction_row")),
        ("FO_SPELLINGS", ("gated_by",)),
        ("FO_SETTINGS", ("gated_by",)),
        ("FO_OPERATORS", ("gated_by", "ratchet")),
    ):
        for key, spec in tables[table].items():
            for field in fields:
                for f, row in pairs(spec.get(field)):
                    add(f, row, f"{table}[{key}].{field}")


def _declared(tables: dict, registry: dict) -> dict:
    """Each declared gate, with who names it.

    Args:
        tables: The configuration's tables, by name.
        registry: Each reference case's gates and retention, by name.

    Returns:
        ``{(file, row): [who names it]}``, ``row`` empty where a whole module is named.
    """
    out: dict = {}

    def add(f: str, row: str, who: str) -> None:
        out.setdefault((f, row), []).append(who)

    def pairs(value: tuple | list | None) -> list:
        if not value:
            return []
        return [tuple(value)] if isinstance(value[0], str) else [tuple(r) for r in value]

    _name_table_rows(tables, add, pairs)
    for f in tables["PRODUCTION_GATES"]:
        add(f, "", "PRODUCTION_GATES")
    for name, (gates, _retention) in registry.items():
        for f in gates:
            add(f, "", f"REGISTRY[{name}]")
    return out


def _collects(f: str, row: str, ids: set) -> bool:
    """Whether a declared gate is among the collected node ids.

    A module collects by any row of it (a glob by any module it matches), a row by its own id or any
    parametrize id of it.

    Args:
        f: The declared module, or a glob.
        row: The declared row, empty for a whole module.
        ids: The collected node ids.

    Returns:
        Whether it collects.
    """
    if not row:
        return any(fnmatch.fnmatch(i.split("::")[0], f) for i in ids)
    node = f"{f}::{row}"
    return node in ids or (not row.endswith("]") and any(i.startswith(node + "[") for i in ids))


def _unnamed_gates(tables: dict, bad: list) -> None:
    """Append each table entry that names no gate to ``bad``.

    A variant names its MALI gate, or the gate it owes (``mali_gate_owed``: the fixture a MALI
    row needs, where its MALI rows compared on a case that is not public), and its reduction row;
    an option or a setting names its row, and a production gate its MALI test case.

    Args:
        tables: The configuration's tables, by name.
        bad: The defects found so far.
    """
    for key, spec in tables["FO_MODES"].items():
        if not spec.get("mali_gate") and not spec.get("mali_gate_owed"):
            bad.append(f"FO_MODES[{key}] names no MALI gate")
        if spec.get("kind") == "variant" and not spec.get("reduction_row"):
            bad.append(f"FO_MODES[{key}] names no reduction row")
    for table in ("FO_SPELLINGS", "FO_SETTINGS"):
        for key, spec in tables[table].items():
            if not spec.get("gated_by"):
                bad.append(f"{table}[{key}] names no gate")
    for f, case in tables["PRODUCTION_GATES"].items():
        if not case:
            bad.append(f"PRODUCTION_GATES[{f}] names no MALI test case")


def _gate_declaration_defects(tables: dict, registry: dict, ids: set, methods: set) -> list:
    """Why the declarations do not hold; empty when they do.

    * a declared row or module that does not collect;
    * a declared variant without a MALI gate (or the one it owes) or without a reduction row; an
      option or a setting without a row; a production gate without its MALI test case;
    * a derivative operator that is no `FOBackend` method, names no row, or has a consumer that is
      no operator;
    * a reference case with neither a gate nor a retention.

    Args:
        tables: The configuration's tables, by name.
        registry: Each reference case's gates and retention, by name.
        ids: The collected node ids.
        methods: The backend's methods.

    Returns:
        One line per defect.
    """
    bad = []
    for (f, row), who in sorted(_declared(tables, registry).items()):
        if not _collects(f, row, ids):
            bad.append(f"{f}::{row} does not collect (named by {', '.join(who)})")
    _unnamed_gates(tables, bad)
    ops = tables["FO_OPERATORS"]
    for op, spec in ops.items():
        if op not in methods:
            bad.append(f"FO_OPERATORS[{op}] is no FOBackend method")
        if not spec.get("gated_by"):
            bad.append(f"FO_OPERATORS[{op}] names no gate")
        bad.extend(
            f"FO_OPERATORS[{op}]'s consumer {c} is no operator"
            for c in spec["consumers"]
            if c not in ops
        )
    for name, (gates, retention) in registry.items():
        if not gates and not retention:
            bad.append(f"REGISTRY[{name}] has neither a gate nor a retention")
    return bad


def _collect(files: list) -> set:
    """The node ids pytest collects from ``files``, with this tree's `src` first on the path.

    The conftest refuses another tree.

    Args:
        files: The declared modules.

    Returns:
        The collected node ids.
    """
    path = os.pathsep.join([str(_REPO / "src"), os.environ.get("PYTHONPATH", "")])
    env = dict(os.environ, PYTHONPATH=path)
    argv = ["-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
    argv += ["--continue-on-collection-errors", "-m", "", "--rootdir", str(_REPO), *files]
    r = subprocess.run(
        [sys.executable, *argv], cwd=_REPO, capture_output=True, text=True, env=env, timeout=900
    )
    return {ln.strip() for ln in r.stdout.splitlines() if "::" in ln and ln.startswith("tests/")}


def _methods(path: pathlib.Path, cls: str) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    return {n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _assert_a_variant_without_its_gate_is_reported(tables: dict, only: Callable[..., list]) -> None:
    """A variant stripped of its MALI gate, and one stripped of the gate it owes, is reported alone.

    Args:
        tables: The configuration's tables, by name.
        only: The defects of a copy of the tables.
    """
    var = next(k for k, s in tables["FO_MODES"].items() if s.get("mali_gate"))
    t2 = copy.deepcopy(tables)
    t2["FO_MODES"][var]["mali_gate"] = ()
    assert tables["FO_MODES"][var]["mali_gate"], "the variant had no gate to strip"
    d2 = only(t2)
    assert d2 == [f"FO_MODES[{var}] names no MALI gate"], d2
    owed = next(k for k, s in tables["FO_MODES"].items() if s.get("mali_gate_owed"))
    t2b = copy.deepcopy(tables)
    del t2b["FO_MODES"][owed]["mali_gate_owed"]
    assert "mali_gate_owed" in tables["FO_MODES"][owed], "the variant owed no gate to strip"
    d2b = only(t2b)
    assert d2b == [f"FO_MODES[{owed}] names no MALI gate"], d2b


def _assert_each_control_is_reported(
    tables: dict, registry: dict, only: Callable[..., list]
) -> None:
    """Each negative control, on a copy with its injection checked to land, is reported alone.

    Args:
        tables: The configuration's tables, by name.
        registry: Each reference case's gates and retention, by name.
        only: The defects of a copy of the tables, the registry or the node ids.
    """
    key = next(iter(tables["FO_SPELLINGS"]))
    t1 = copy.deepcopy(tables)
    t1["FO_SPELLINGS"][key]["gated_by"] = (t1["FO_SPELLINGS"][key]["gated_by"][0], "test_none")
    assert t1["FO_SPELLINGS"][key]["gated_by"] != tables["FO_SPELLINGS"][key]["gated_by"]
    d1 = only(t1)
    assert len(d1) == 1 and "::test_none does not collect" in d1[0] and key in d1[0], d1

    _assert_a_variant_without_its_gate_is_reported(tables, only)

    t3 = copy.deepcopy(tables)
    t3["PRODUCTION_GATES"]["tests/benchmarks/test_no_such_module.py"] = "landice/dome/2000m"
    d3 = only(t3)
    gone = "tests/benchmarks/test_no_such_module.py"
    assert d3 == [f"{gone}:: does not collect (named by PRODUCTION_GATES)"], d3

    t4 = copy.deepcopy(tables)
    t4["FO_OPERATORS"]["tangent"]["consumers"] += ("no_such_operator",)
    d4 = only(t4)
    assert d4 == ["FO_OPERATORS[tangent]'s consumer no_such_operator is no operator"], d4

    name = next(n for n, (g, _r) in registry.items() if g)
    r5 = {**registry, name: ((), "")}
    d5 = only(r=r5)
    assert f"REGISTRY[{name}] has neither a gate nor a retention" in d5, d5


def test_every_attribute_names_a_gate_and_every_named_gate_collects() -> None:
    """Every declared gate collects, and every attribute names one.

    Every operator is a method with consumers that are operators, and every reference case is read
    or retained (`_gate_declaration_defects`, over the declared files' collection).

    The negative controls, each on a copy whose injection is checked to have landed: a spelling's
    row renamed to one no module defines; a variant stripped of its MALI gate, and one stripped of
    the public fixture it owes; a production module
    that does not exist; an operator consumer that is no operator; a reference case without gate or
    retention. Each is reported, and only it.
    """
    from jaxmali import reference
    from jaxmali.core import config, variants

    tables = {
        "FO_MODES": variants.FO_MODES,
        "FO_SPELLINGS": variants.FO_SPELLINGS,
        "FO_SETTINGS": config.FO_SETTINGS,
        "FO_OPERATORS": variants.FO_OPERATORS,
        "PRODUCTION_GATES": variants.PRODUCTION_GATES,
    }
    registry = {n: (c.gates, c.retention) for n, c in reference.REGISTRY.items()}
    home, cls = _OPERATOR_HOME
    methods = _methods(_REPO / home, cls)
    named = _declared(tables, registry)
    files = sorted({f for f, _ in named if (_REPO / f).exists() and "*" not in f})
    ids = _collect(files)
    defects = _gate_declaration_defects(tables, registry, ids, methods)
    print(f"\n{len(named)} declared gates in {len(files)} modules; {len(ids)} node ids collected")
    print(f"defects: {defects}")
    assert len(ids) > len(named) // 2, "the collection did not run"
    assert defects == [], "\n".join(defects)

    # the controls
    def only(t: dict = tables, r: dict = registry, i: set = ids) -> list:
        return _gate_declaration_defects(t, r, i, methods)

    _assert_each_control_is_reported(tables, registry, only)
