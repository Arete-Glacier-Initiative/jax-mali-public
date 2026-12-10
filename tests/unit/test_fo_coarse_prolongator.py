"""`fo_coarse_prolongator`: the wiring and the reduction (0 solves).

The declared variant `per_solve` resets the SNES's coarse GAMG at each velocity solve's start, so
its first set-up builds the prolongator at that state and the later ones reuse it within the solve
(`gamg.c:559-620`). The default `options` leaves PETSc's options to decide and must touch nothing:
its `solve` command carries no new key and `solve_installed` makes no call. That the variant builds
the prolongator once a solve on a real context, and reaches the root, is the petsc row's
(`tests/petsc/test_fo_coarse_prolongator_solve.py`).
"""

import inspect
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from jaxmali.solver.fo.solve import FOSolveContext


class _PC:
    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1


class _KSP:
    def __init__(self) -> None:
        self.pc = _PC()
        self.ops: list = []

    def getPC(self) -> _PC:
        return self.pc

    def setOperators(self, a: object, b: object) -> None:
        self.ops.append((a, b))


class _MG:
    def __init__(self) -> None:
        self.coarse = _KSP()

    def getMGCoarseSolve(self) -> _KSP:
        return self.coarse


def test_the_COARSE_PROLONGATOR_default_TOUCHES_NOTHING_and_per_solve_RESETS_the_SNESs_coarse_PC(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default ``options`` touches nothing, and ``per_solve`` resets the SNES's coarse PC.

    Args:
        monkeypatch: Sets and clears the spelling's environment override.
    """
    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.solver.fo import solve as sv

    spec = FO_SPELLINGS["fo_coarse_prolongator"]
    assert spec["values"] == ("options", "per_solve") and spec["default"] == "options"
    assert spec["before"] == "options" and spec["env"] == "JAXMALI_FO_COARSE_PROLONGATOR"
    # the resolver: the table default, the override, and a refusal
    monkeypatch.delenv(spec["env"], raising=False)
    assert sv.coarse_prolongator() == "options"
    monkeypatch.setenv(spec["env"], "per_solve")
    assert sv.coarse_prolongator() == "per_solve"
    monkeypatch.setenv(spec["env"], "nonsense")
    with pytest.raises(ValueError, match="not one of"):
        sv.coarse_prolongator()

    # the reset: the SNES's own coarse KSP, its PC reset and the held coarse operator handed back
    snes_mg, adj_mg, coarse = _MG(), _MG(), object()
    ctx = SimpleNamespace(pc_mg=snes_mg, _mg_pcs=(snes_mg, adj_mg), _coarse=coarse)
    sv.FOSolveContext.reset_coarse_prolongator(cast("FOSolveContext", ctx))
    assert snes_mg.coarse.pc.resets == 1 and snes_mg.coarse.ops == [(coarse, coarse)]
    assert adj_mg.coarse.pc.resets == 0 and adj_mg.coarse.ops == [], "the derivative PC moved"
    # nothing to reset before the context's first Jacobian, or without a multigrid PC
    for c in (SimpleNamespace(pc_mg=_MG(), _coarse=None), SimpleNamespace(pc_mg=None, _coarse=1)):
        sv.FOSolveContext.reset_coarse_prolongator(cast("FOSolveContext", c))
        if c.pc_mg is not None:
            assert c.pc_mg.coarse.pc.resets == 0 and c.pc_mg.coarse.ops == []

    # the command: rank 0 resolves it and sends it only when it is not the default, and the worker
    # hands it to the half every rank runs; `solve_installed` acts on `per_solve` alone
    # read from the module's AST: `FOSolveContext.solve` is wrapped by a census decorator
    import ast

    text = inspect.getsource(sv)
    cls = next(
        n
        for n in ast.parse(text).body
        if isinstance(n, ast.ClassDef) and n.name == "FOSolveContext"
    )
    meth = {
        n.name: ast.get_source_segment(text, n) for n in cls.body if isinstance(n, ast.FunctionDef)
    }
    src_solve = meth["solve"]
    assert "coarse = coarse_prolongator()" in cast("str", src_solve)
    assert 'if coarse != "options":\n            meta["coarse_prolongator"] = coarse' in cast(
        "str", src_solve
    )
    assert "coarse_prolongator=coarse" in cast("str", src_solve)
    assert 'coarse_prolongator=meta.get("coarse_prolongator", "options")' in text
    src_inst = meth["solve_installed"]
    assert 'coarse_prolongator: str = "options"' in cast("str", src_inst)
    i_reset = cast("str", src_inst).index("self.reset_coarse_prolongator()")
    assert cast("str", src_inst).rfind('if coarse_prolongator == "per_solve":', 0, i_reset) > 0
    assert i_reset < cast("str", src_inst).index("self.snes.solve(None, self.x)"), (
        "reset after the solve"
    )
    assert cast("str", src_inst).count("reset_coarse_prolongator") == 1
