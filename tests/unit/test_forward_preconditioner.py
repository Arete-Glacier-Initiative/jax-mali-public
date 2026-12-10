"""The forward PC's declared variant, `fo_forward_preconditioner = linear` (unit, 0 solves).

The variant's reduction: where the variant is not
selected the backend is built from the caller's PETSc options unchanged, and where it is, the
variant's nine options follow the caller's in order, the dict a case's `petsc.jaxmali` would carry.
Wiring, not computation: the solves that price and gate the variant are the petsc rows'.
"""

import inspect

import pytest

from jaxmali.core.config import fo_spellings_from_text
from jaxmali.core.variants import FO_SPELLINGS
from jaxmali.solver.fo import solve as sv
from jaxmali.solver.fo.head import FOBackend

#: A case file's options as `fo_petsc_options_from_template` parses them: the right-side PC line,
#: then the variant's nine, checked against the constant below
_CASE_FILE = {
    "ksp_pc_side": "right",
    "mg_levels_1_ksp_type": "chebyshev",
    "mg_coarse_ksp_type": "preonly",
    "mg_coarse_pc_gamg_coarse_eq_limit": "2000",
    "mg_coarse_mg_levels_ksp_type": "richardson",
    "mg_coarse_mg_levels_pc_type": "sor",
    "mg_coarse_mg_levels_ksp_max_it": "4",
    "mg_coarse_mg_coarse_ksp_type": "richardson",
    "mg_coarse_mg_coarse_pc_type": "sor",
    "mg_coarse_mg_coarse_ksp_max_it": "4",
}


def test_linear_appends_its_nine_options_and_krylov_keeps_the_callers() -> None:
    """The ``linear`` PC appends its nine options; ``krylov`` keeps the caller's options."""
    spec = FO_SPELLINGS["fo_forward_preconditioner"]
    assert spec["values"] == ("krylov", "linear") and spec["default"] == spec["before"] == "krylov"
    assert fo_spellings_from_text(None)["fo_forward_preconditioner"] == "krylov"
    assert sv.SPELLING_KEYS[spec["env"]] == "fo_forward_preconditioner"

    case = {"snes_monitor": "", "ksp_pc_side": "right"}
    # 1 — the reduction: `krylov` hands back the caller's object itself, and None stays None
    assert sv.forward_petsc_options(case, "krylov", "own") is case
    assert sv.forward_petsc_options(None, "krylov", "own") is None
    # 2 — `linear`: the caller's keys first, then the nine in order; the caller's dict is
    # not mutated
    got = sv.forward_petsc_options(case, "linear", "own")
    assert got is not None
    assert list(got) == list(case) + list(sv.LINEAR_FORWARD_PC_OPTIONS)
    assert case == {"snes_monitor": "", "ksp_pc_side": "right"}
    # ... and on the right-side line alone it is the case file's dict, key for key and in order
    on_file = sv.forward_petsc_options({"ksp_pc_side": "right"}, "linear", "own")
    assert on_file is not None
    assert list(on_file.items()) == list(_CASE_FILE.items())
    # 3 — the derivative path reads none of it: no `ksp_*` key is added to what the adjoint forwards
    assert sv.adjoint_forwarded_options(got) == sv.adjoint_forwarded_options(case)
    assert not any(k.startswith("adj_") for k in sv.LINEAR_FORWARD_PC_OPTIONS)
    # 4 — refusals: a case option that disagrees, the shared derivative PC, an unknown spelling
    with pytest.raises(ValueError, match="the case's options set"):
        sv.forward_petsc_options({"mg_coarse_ksp_type": "gmres"}, "linear", "own")
    assert (
        sv.forward_petsc_options(dict(_CASE_FILE), "linear", "own") == _CASE_FILE
    )  # equal: no clash
    with pytest.raises(ValueError, match="derivative_preconditioner = shared"):
        sv.forward_petsc_options(case, "linear", "shared")
    with pytest.raises(ValueError, match="not one of"):
        sv.forward_petsc_options(case, "nonlinear", "own")
    # 5 — the wiring: the backend resolves the spelling once and builds from the merged options
    src = inspect.getsource(FOBackend.__init__)
    assert "forward_petsc_options(" in src and "forward_preconditioner()" in src
    assert src.index("self.derivative_pc: str") < src.index("forward_petsc_options(")


def test_the_forward_PC_spelling_resolves_ENV_then_the_CASE_then_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The spelling resolves from the environment, then the case, then the default.

    Args:
        monkeypatch: Sets and clears the spelling's environment override.
    """
    env = FO_SPELLINGS["fo_forward_preconditioner"]["env"]
    prev = dict(sv.ACTIVE_SPELLINGS)
    try:
        monkeypatch.delenv(env, raising=False)
        sv.set_active_spellings(None)
        assert sv.forward_preconditioner() == "krylov"
        sv.set_active_spellings({"fo_forward_preconditioner": "linear"})
        assert sv.forward_preconditioner() == "linear"
        monkeypatch.setenv(env, "krylov")
        assert sv.forward_preconditioner() == "krylov", "the arm-level override wins"
        monkeypatch.setenv(env, "nonsense")
        with pytest.raises(ValueError, match="not one of"):
            sv.forward_preconditioner()
    finally:
        sv.set_active_spellings(prev or None)
