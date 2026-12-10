"""A timing row compares a wall only on the kind of host its banked walls were read on.

A wall measured on one kind of host and compared with a number read on another measures the hosts,
not the code. `tests/conftest.py`'s `same_host_kind` reads this host's kind (the CPU model and the
CPUs online) and skips the row on another; `tests/baselines/banked/timing_host.json` records the
kind the timing rows' banked walls are held on, and lists those rows.
"""

import ast
import importlib.util
import json
import os
from collections.abc import Callable
from types import ModuleType
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec

_TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BANK = os.path.join(_TESTS, "baselines", "banked", "timing_host.json")


def _conftest() -> ModuleType:
    """Load the tests' conftest by path (the repository root need not be on `sys.path`).

    Returns:
        The conftest module.
    """
    spec = importlib.util.spec_from_file_location(
        "_timing_host_conftest", os.path.join(_TESTS, "conftest.py")
    )
    mod = importlib.util.module_from_spec(cast("ModuleSpec", spec))
    cast("Loader", cast("ModuleSpec", spec).loader).exec_module(mod)
    return mod


def _rows_without_the_check(rows: list) -> list:
    """List the rows that do not check the host's kind first.

    Args:
        rows: ``<file>::<function>`` row ids.

    Returns:
        The ids whose function does not take `same_host_kind`, or does not call it as its first
        statement after the docstring.
    """
    root = os.path.dirname(_TESTS)
    bad = []
    for spec in rows:
        rel, name = spec.split("::")
        with open(os.path.join(root, rel)) as fh:
            body = ast.parse(fh.read()).body
        fn = next((n for n in body if isinstance(n, ast.FunctionDef) and n.name == name), None)
        first = fn.body[1] if fn is not None and len(fn.body) > 1 else None
        calls_first = (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Call)
            and getattr(first.value.func, "id", "") == "same_host_kind"
        )
        if fn is None or "same_host_kind" not in [a.arg for a in fn.args.args] or not calls_first:
            bad.append(spec)
    return bad


def test_a_timing_row_RUNS_on_its_banked_host_kind_and_SKIPS_on_another(
    same_host_kind: Callable[..., None],
) -> None:
    """This host's own kind passes, and another kind skips.

    The negative controls: the same kind with one more CPU, or another CPU model, skips. A bank's
    own reading beyond `host_kind` (the twin gate's L3 domain) is compared when the bank names it.

    Args:
        same_host_kind: the conftest's host check.
    """
    here = _conftest().host_kind()
    assert here["cpus"] == os.cpu_count() and here["cpu"], here
    same_host_kind(dict(here))
    for other in ({**here, "cpus": here["cpus"] + 1}, {**here, "cpu": here["cpu"] + " (another)"}):
        with pytest.raises(pytest.skip.Exception, match="environment: .* host of kind"):
            same_host_kind(other)
    same_host_kind({"cpu": here["cpu"], "l3_domain": "0-3"}, "a bank", l3_domain="0-3")
    with pytest.raises(pytest.skip.Exception, match="environment: a bank were read"):
        same_host_kind({"cpu": here["cpu"], "l3_domain": "0-5,12-17"}, "a bank", l3_domain="0-3")


def test_the_timing_bank_records_a_kind_and_every_row_it_lists_checks_it() -> None:
    """The bank names a CPU model and a CPU count, and every row it lists checks it first.

    The negative control: a `timing` row that compares no banked wall (the dissipation row's
    in-run ratio) is reported as lacking the check.
    """
    with open(_BANK) as fh:
        bank = json.load(fh)
    assert set(bank["kind"]) == {"cpu", "cpus"}, bank["kind"]
    assert bank["kind"]["cpu"] and int(bank["kind"]["cpus"]) > 0, bank["kind"]
    assert bank["rows"], "the bank lists no row"
    assert _rows_without_the_check(bank["rows"]) == []
    control = (
        "tests/benchmarks/test_fo_scaling.py::"
        "test_the_dissipation_peak_divides_with_the_elements_a_rank_walks"
    )
    assert _rows_without_the_check([control]) == [control]
