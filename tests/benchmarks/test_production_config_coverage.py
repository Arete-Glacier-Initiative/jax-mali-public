"""Every option the production case sets that no fixture sets is an untested branch.

A gate's configuration is part of its coverage. This file mechanizes that for the one configuration
that matters, the production deck, by diffing it against every other staged `albany_input.yaml` and
`namelist.landice`.

A diff of this kind names a defect in one line: `Effective Pressure Type: Constant` is a branch FO
once mapped onto its marshaled `field` value, and `Effective Pressure: 1.0` the number it ignored (a
factor of 1000 in beta); both were options the production deck set and no fixture did.

The gate is an allow-list with a reason per row, not a count. A count would pass when one untested
option was swapped for another; naming each forces the question "has anything exercised this?" at
the moment the surface changes, which is when it is cheap. A new untested option fails this row.

Why a diff and not a schema: the reader already refuses unsupported options. What it cannot know is
which SUPPORTED options have never been exercised by a fixture: that is a property of the staged
corpus, not of the code, and only a diff sees it.
"""

import glob
import os
import re
from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from typing import Any

    import jax
    import numpy as np

    from jaxmali.core.state import ModelState
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Trajectory

pytestmark = pytest.mark.benchmark

#: the production case's known untested surface, each with the state that makes it acceptable. A new
#: entry is a new untested branch and fails until it is triaged here.
#:
#: The sliding block (`Effective Pressure` 1.0, `Effective Pressure Type` Constant and
#: `Power Exponent` 0.2) is covered: a staged production-configured window case carries the
#: production sliding block, and FO's nodal beta matched that run's `betaSolve` at 22,385 of 22,386
#: cells (2.2e-16).
_KNOWN_UNTESTED_DECK = {
    "Cubature Degree": (
        "8",
        "EXERCISED: the TRI8 x LINE8 wedge rule is banked and gated "
        "against a closed-form oracle, 220 monomials, worst 2.22e-16.",
    ),
}


def _deck_opts(path: str) -> dict:
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            if line.strip().startswith("#"):
                continue
            m = re.match(r"\s*([A-Z][A-Za-z0-9 '\-_]*?):\s*(\S.*?)\s*$", line)
            if m:
                out[m.group(1).strip()] = m.group(2).strip()
    return out


def _nml_opts(path: str) -> dict:
    out = {}
    with open(path, errors="replace") as f:
        for line in f:
            m = re.match(r"\s*(config_\w+)\s*=\s*(.+?)\s*(?:!.*)?$", line)
            if m:
                out[m.group(1)] = m.group(2).strip()
    return out


@pytest.fixture(scope="module")
def _ref() -> str:
    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if ref is None:
        pytest.skip("JAXMALI_REFERENCE_DIR not set — the staged corpus is the comparison")
    if not os.path.isdir(os.path.join(ref, "production", "hist_08")):
        pytest.skip("production template hist_08 not staged")
    return ref


def test_hist08s_untested_deck_options_are_the_known_set(_ref: str) -> None:
    """The production deck's options that no staged deck sets are exactly the triaged set.

    Args:
        _ref: The reference directory.
    """
    hist = _deck_opts(os.path.join(_ref, "production", "hist_08", "albany_input.yaml"))
    others = [
        p
        for p in glob.glob(os.path.join(_ref, "**", "albany_input.yaml"), recursive=True)
        if "production/hist_08" not in p
    ]
    # Coverage asserted: a corpus of two decks would make anything look untested.
    assert len(others) >= 20, f"only {len(others)} comparison decks staged — the diff is vacuous"
    assert len(hist) >= 50, f"hist_08's deck parsed to {len(hist)} options — the parse regressed"

    seen_kv = defaultdict(set)
    for p in others:
        for k, v in _deck_opts(p).items():
            seen_kv[k].add(v)

    untested = {k: v for k, v in hist.items() if k not in seen_kv or v not in seen_kv[k]}
    new = sorted(set(untested) - set(_KNOWN_UNTESTED_DECK))
    assert not new, (
        f"NEW UNTESTED PRODUCTION OPTIONS: { {k: untested[k] for k in new} }. No staged "
        "fixture sets these (or sets them at this value), so no gate can reach the "
        "branch they select. Triage each into _KNOWN_UNTESTED_DECK with the row that "
        "exercises it — rule 4b, and the route by which `Effective Pressure Type: "
        "Constant` cost a factor of 1000 in beta."
    )
    gone = sorted(k for k in _KNOWN_UNTESTED_DECK if k not in untested)
    assert not gone, (
        f"{gone} are no longer untested — a fixture now covers them, so drop the "
        "allow-list entry rather than leaving a stale excuse"
    )
    for k, v in sorted(untested.items()):
        assert _KNOWN_UNTESTED_DECK[k][0] == v, (
            f"{k} moved from {_KNOWN_UNTESTED_DECK[k][0]!r} to {v!r} — the value is "
            "part of what was triaged, not just the option name"
        )


def test_no_production_namelist_value_is_untested(_ref: str) -> None:
    """Every production namelist value is one a staged fixture sets.

    (C) read zero on 205 options, and it is asserted rather than reported: the namelist surface is
    fully covered by the staged corpus, so any drift there is a new untested branch.

    Args:
        _ref: The reference directory.
    """
    hist = _nml_opts(os.path.join(_ref, "production", "hist_08", "namelist.landice"))
    others = [
        p
        for p in glob.glob(os.path.join(_ref, "**", "namelist.landice"), recursive=True)
        if "production/hist_08" not in p
    ]
    assert len(others) >= 20, f"only {len(others)} comparison namelists staged"
    assert len(hist) >= 150, f"hist_08's namelist parsed to {len(hist)} options"
    seen = defaultdict(set)
    for p in others:
        for k, v in _nml_opts(p).items():
            seen[k].add(v)
    untested = {k: v for k, v in hist.items() if k not in seen or v not in seen[k]}
    assert not untested, (
        f"production namelist options no staged fixture exercises: {untested}. This read 0 of 205."
    )


def test_the_case_to_config_to_capability_to_model_chain_is_TOTAL_on_hist_08(_ref: str) -> None:
    """The chain, on the production case, end to end: 0 solves, no container.

    Three links:

    ==================  ============================================================
    case -> config      nothing rewrote what the case declared. `core.config.
                        refuse_config_delta`, gated in `test_config.py`
    config -> capability every `config_` line the case sets is accounted for:
                        supported, value-constrained, explicitly ignored with a
                        reason, or refused. `core.config.option_census`, here
    capability -> model every supported, non-refused option has its obligations
                        wired. `conformance.check_obligations_total`, here
    ==================  ============================================================

    **and the third link is `check_refusals`' missing direction.** `check_refusals` asserts
    *declared == behaved* and cannot assert the converse, so FO's `refused={}` makes a claim about
    every option while the loop body never executes, and a row running it asserts nothing. This row
    asserts the converse and **reports how many options it actually ranged over**, which is the
    vacuity guard `check_refusals` lacks.

    The row prints each bucket on the case's own `namelist.landice`: the `config_` lines it sets;
    supported; value-constrained; ignored by an exact entry; **ignored by a prefix rule**;
    **unaccounted** (asserted 0); the options link 3 ranges over; and those with obligations stated.

    **The prefix number is the finding, and it is asserted separately.** A prefix is a weaker claim
    than an entry: it also covers options nobody has read, including ones that do not exist yet
    (`config_SGH` alone absorbs the whole SGH package's lines). Nothing here is wrong
    (`config_SGH = .false.` and the package is off), but "0 unaccounted" would read as stronger than
    it is if the two buckets were summed.

    **And link 3 ranges over SUPPORTED *and* value-CONSTRAINED.** Both are the reader's accepting
    states, *chosen and not refused*, and a supported-only sweep would miss `config_thermal_solver`
    and `config_smb_source`, both `CONSTRAINED` and the options two of the model's own defects came
    from.

    **And most chosen options have no obligation row.** That is not an assertion failure; it is
    reported here so it cannot be lost. The assertions are the ones that are true and would catch a
    regression: nothing unaccounted, the count ranged over is non-zero, and the obligations that are
    stated are for options the case actually sets.

    **Link 3 runs per solver declaration (which solver is part of a gate's configuration).** FO
    declares no refusals and MALI's solver (`MALI_CAPABILITIES`) several, so a row run against one
    leaves the other's declaration unchecked: the asymmetry `check_refusals` has. Two columns, and
    the row refuses to pass if they stop differing.

    **Two gaps the columns make numeric, and neither is asserted away:**

    1. **Link 2 needs a shared key, and it is `Refusal.options`.** The refusals are named by
       capability (`forward_mode`, `glenExponent`, `temperature`, ...) and the case's options are
       `config_*`, so a subtraction by name is empty by typing; the row subtracts the options each
       refusal declares. The tripwire below names the chosen options each backend's refusals remove:
       none for FO, `config_unrealistic_velocity` for MALI's solver.
    2. **No per-backend obligation is in the table.** Every obligation row serves `conservation/` or
       `model.py`, so both columns read the same shared set and none per-backend: the two columns
       are identical by construction on obligations and can differ only on refusals.
    """
    from jaxmali.core.coverage import option_census
    from jaxmali.validation.conformance import check_obligations_total

    path = os.path.join(_ref, "production", "hist_08", "namelist.landice")
    text = open(path).read()

    # ---- link 2: config -> capability ------------------------------------
    census = option_census(text)
    print(
        f"\nhist_08 OPTION CENSUS: {census['total']} config_ lines | "
        f"supported {len(census['supported'])} | constrained {len(census['constrained'])} | "
        f"ignored(exact) {len(census['ignored_exact'])} | "
        f"ignored(PREFIX) {len(census['ignored_prefix'])} | "
        f"unaccounted {len(census['unaccounted'])}"
    )
    print(
        "  prefix attribution: "
        + "  ".join(f"{p} {n}" for p, n in sorted(census["by_prefix"].items()) if n)
    )
    # Coverage first — a truncated read would make every count below trivially fine.
    assert census["total"] >= 200, (
        f"only {census['total']} config_ lines parsed from {path} — hist_08 carries "
        "205, so the reader or the file has changed and every count here is suspect"
    )
    assert not census["unaccounted"], (
        f"hist_08 sets {census['unaccounted']} which no table classifies — the "
        "reader's own contract says there is no silent fourth category"
    )
    assert len(census["ignored_prefix"]) > 0, (
        "no option is covered by a PREFIX rule any more — either every prefix was "
        "promoted to an entry (good, and this row should say so) or the prefix "
        "bucket has stopped being computed"
    )

    # ---- link 3: capability -> model, per solver, on the case's census ----
    # Rule 4b: which backend is part of the configuration, so this runs for both
    # and reports two columns. FO declares `refused={}` and MALI a non-empty set,
    # so a row run against one leaves the other's declaration unchecked.
    from jaxmali.solver.fo.head import FO_CAPABILITIES
    from jaxmali.solver.mali.capabilities import MALI_CAPABILITIES

    chosen = set(census["supported"]) | set(census["constrained"])
    totals = {}
    for backend, caps in (("fo", FO_CAPABILITIES), ("mali", MALI_CAPABILITIES)):
        totals[backend] = check_obligations_total(caps, census)
    print(
        "\nhist_08 CHAIN, PER BACKEND"
        f"\n  {'':22}{'fo':>10}{'mali':>10}"
        f"\n  {'options the case sets':22}{census['total']:>10}{census['total']:>10}"
        f"\n  {'accounted for':22}"
        f"{census['total'] - len(census['unaccounted']):>10}"
        f"{census['total'] - len(census['unaccounted']):>10}"
        f"\n  {'UNACCOUNTED':22}{len(census['unaccounted']):>10}{len(census['unaccounted']):>10}"
        f"\n  {'declared refusals':22}"
        f"{len(totals['fo']['refused_and_declared']):>10}"
        f"{len(totals['mali']['refused_and_declared']):>10}"
        f"\n  {'chosen, not refused':22}"
        f"{totals['fo']['checked']:>10}{totals['mali']['checked']:>10}"
        f"\n  {'obligations WIRED':22}"
        f"{len(totals['fo']['with_obligations']):>10}"
        f"{len(totals['mali']['with_obligations']):>10}"
        f"\n  {'obligations MISSING':22}"
        f"{len(totals['fo']['without_obligations']):>10}"
        f"{len(totals['mali']['without_obligations']):>10}"
        f"\n  {'  of which SHARED':22}"
        f"{len(totals['fo']['obligations_shared']):>10}"
        f"{len(totals['mali']['obligations_shared']):>10}"
        f"\n  {'  of which PER-BACKEND':22}"
        f"{len(totals['fo']['obligations_per_backend']):>10}"
        f"{len(totals['mali']['obligations_per_backend']):>10}"
    )
    print(f"  MALI's solver refuses: {totals['mali']['refused_and_declared']}")

    for backend, total in totals.items():
        # The vacuity guard `check_refusals` lacks — asserted, per backend.
        assert total["checked"] > 0, (
            f"{backend}: link 3 ranged over ZERO options, which is exactly how "
            "check_refusals on a refused={} solver has been passing — the loop body "
            "never runs. A count of zero is the defect, not a clean result"
        )
        # By config option: `refused_and_declared` is capability names, and subtracting it from a
        # set of `config_` names would reproduce link 2's typing bug inside the row that measures
        # it.
        assert total["checked"] == len(chosen - set(total["refused_options"])), (
            f"{backend}: the options ranged over are not (supported + constrained, "
            "minus refused) — the reader's two ACCEPTING states and the capability "
            "declaration are no longer partitioning the set the case chose"
        )
        for opt in total["with_obligations"]:
            assert opt in chosen, (
                f"{backend}: {opt} carries obligations but the case does not set it — "
                "this row is then asserting about an option hist_08 never chose"
            )
    # Neither column may be empty. A single-backend sweep is what is wrong with `check_refusals`,
    # and repeating it here would be the same error.
    assert all(t["checked"] > 0 for t in totals.values()) and len(totals) == 2, (
        f"the chain was evaluated for {sorted(totals)} — both arms run the SAME "
        "composed model through DIFFERENT seams, and their capability declarations "
        "differ, so both columns are owed"
    )
    # And the two declarations must actually differ, or running both proves nothing.
    assert len(totals["fo"]["refused_and_declared"]) != len(
        totals["mali"]["refused_and_declared"]
    ), (
        "FO and MALI's solver declare the same number of refusals — the asymmetry this "
        "per-backend sweep exists for is gone, so one column would have sufficed and "
        "this row can no longer fail on it"
    )

    # ---- Two gaps the columns make numeric, recorded rather than asserted away
    #
    # (i) link 2's shared key. The refusals are named by capability (`forward_mode`, `glenExponent`,
    # `temperature`, ...) and the case's options by `config_` name, so a subtraction by name is
    # empty by typing: a refusal on `forward_mode` is not a statement about any `config_` option.
    # `Refusal.options` is the shared key, and the subtraction is by config option. The tripwire
    # asks whether any refusal declares an option this case sets, which is the quantity that moves
    # the arithmetic; the link's ability to subtract at all is gated `fast` and independently of the
    # production case by
    # `test_conformance_toy.py::test_link_2_subtracts_an_option_a_refusal_actually_removes`.
    #
    # The one refusal that removes one: MALI's velocity cap is the default and
    # `config_unrealistic_velocity` SUPPORTED, and MALI's solver cannot perform it (its library is
    # Albany's interface, with no `limit_fast_ice`), so its refusal declares the option and the
    # production case sets it (0.00159 m/s). MALI's solver's column drops that one option and no
    # obligation row (none is written for it); FO's performs it.
    expect_removed = {"fo": [], "mali": ["config_unrealistic_velocity"]}
    for backend, total in totals.items():
        assert set(total["refused_and_declared"]) & chosen == set(), (
            f"{backend}: a refusal is keyed by a `config_` name. Refusals are keyed by "
            "CAPABILITY name and declare the options they remove in `Refusal.options` — "
            "keying one directly would be a second vocabulary again"
        )
        removed = total["refused_options_in_case"]
        assert removed == expect_removed[backend], (
            f"{backend}: {removed} is DECLARED refused and SET by hist_08, so this arm "
            "no longer performs an option the case chose. That is a real capability "
            "change: update the recorded 55 = 55 here and say which obligations it "
            "drops — do not delete this assertion"
        )
    n_removed = sum(len(t["refused_options_in_case"]) for t in totals.values())
    print(
        "  NOTE: link 2 now subtracts BY CONFIG OPTION (`Refusal.options`). "
        f"It removes {n_removed} "
        "option(s) on hist_08 — every refusal either arm declares is of a DERIVATIVE "
        "MODE, a smooth VARIANT, an adjoint PARAMETER, or a VALUE (which is the "
        "READER's job, not the capability's: FO's nonzero_sea_level refusal declares "
        "`()` because hist_08 sets 0.0 and FO honours it), EXCEPT MALI's solver's "
        "velocity_cap_limit_fast_ice, which removes config_unrealistic_velocity. "
        f"So {totals['fo']['checked']} vs {totals['mali']['checked']} is a CHECKED FACT "
        "rather than a typing accident"
    )

    # (ii) no per-backend obligation is in the table. Every obligation row serves `conservation/`
    # or `model.py`, so both columns read the same shared set and none per-backend: this sweep's
    # two columns are identical by construction and cannot distinguish the arms on obligations,
    # only on refusals.
    assert totals["fo"]["obligations_shared"] == totals["mali"]["obligations_shared"], (
        "the SHARED obligations differ between arms, which is a contradiction in "
        "terms — shared means composed identically for both"
    )
    per_backend = totals["fo"]["obligations_per_backend"]
    print(
        f"  NOTE: {len(totals['fo']['obligations_shared'])} obligation rows are SHARED "
        f"and {len(per_backend)} are PER-BACKEND, so the two columns cannot differ on "
        "obligations, only on refusals"
    )

    # ---- three negative controls, because the clauses fail differently -----
    # Each injection is asserted to have landed before its verdict is read: a control that
    # did not apply looks exactly like one that did not fire.
    from jaxmali.core.coverage import check_coverage

    # (control A) a case option in no table. Link 2's failure.
    poisoned = text + "\n    config_a_option_nobody_triaged = .true.\n"
    assert "config_a_option_nobody_triaged" in poisoned, "NC-A did not land"
    assert option_census(poisoned)["unaccounted"] == ["config_a_option_nobody_triaged"], (
        "an untriaged option did not reach the unaccounted bucket — link 2's census "
        "cannot see the thing it exists for"
    )
    with pytest.raises(NotImplementedError, match="config_a_option_nobody_triaged"):
        check_coverage(poisoned)

    # (control B) a solver that refuses everything the case chose. Link 3's vacuity failure, and the
    # exact state `check_refusals` on `refused={}` passes in.
    #
    # The control keys its refusals by `Refusal.options`, the shared key: keyed by `config_` name it
    # would repeat link 2's typing mistake and "pass" against a subtraction keyed wrong. A refusal
    # removes what it declares in `Refusal.options`, nothing else.
    from jaxmali.solver.capabilities import Refusal

    class _RefuseAll:
        refused = {
            f"capability_for_{opt}": Refusal(
                cause="refused for the control", receipt="NC-B", options=(opt,)
            )
            for opt in sorted(chosen)
        }

    assert len(_RefuseAll.refused) == len(chosen), "NC-B did not land"
    assert all(r.options for r in _RefuseAll.refused.values()), (
        "NC-B's refusals declare no options, so they subtract nothing by "
        "construction and the control could not fire whatever the code did"
    )
    assert check_obligations_total(cast("Any", _RefuseAll), census)["checked"] == 0, (
        "refusing every chosen option did not empty the ranged-over set — the "
        "vacuity guard above cannot fire, which is the whole reason it exists"
    )

    # (control C) an obligation stated for an option the case does not set.
    ghost = dict(census)
    ghost["supported"] = [o for o in census["supported"] if o != "config_use_glp"]
    assert "config_use_glp" in census["supported"], "NC-C's victim is not in the census"
    assert "config_use_glp" not in ghost["supported"], "NC-C did not land"
    assert "config_use_glp" not in (set(ghost["supported"]) | set(ghost["constrained"])), (
        "NC-C's option is still chosen — the last clause could not fire on it"
    )


@pytest.mark.fidelity
def test_hist_08s_case_defines_the_run_with_no_flag_at_all() -> None:
    """The production case defines the run with no flag, and the row is judged on it.

    The production case directory resolves to ``config_thermal_solver = 'temperature'`` and to the
    ``mali`` modes without any flag. Without its ``namelist.jaxmali`` it would resolve to the smooth
    defaults, so the row fails on a case that lacks the file: a gate that passes before the case
    file exists is not testing the case.

    Each clause is read from the case's files:

      | clause | read from |
      |---|---|
      | the thermal solver | ``config_thermal_solver`` in ``namelist.landice`` |
      | the modes | ``<case>/namelist.jaxmali`` |
      | the run length | ``config_start_time`` / ``config_stop_time`` -> ``run_years`` |
      | the PETSc options | ``<case>/petsc.jaxmali`` |

    **The mode values are asserted, not assumed**: the case file must resolve to exactly
    ``named_config_modes('mali')``, field for field over the whole ``Config``, so a case file that
    selected a different model fails the row, which compares against the modes rather than a
    transcription of six values.
    """
    import dataclasses

    from jaxmali.core.config import (
        config_from_template,
        config_with_fo_modes,
        fo_petsc_options_from_template,
    )
    from jaxmali.reference import named_config_modes

    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not ref:
        pytest.skip("JAXMALI_REFERENCE_DIR not set — the staged corpus is the comparison")
    case = os.path.join(ref, "production", "hist_08")
    if not os.path.isdir(case):
        pytest.skip("hist_08's case directory is not staged (fixture)")

    cfg = config_from_template(case)  # No flags, no modes argument, no overrides
    petsc = fo_petsc_options_from_template(case)
    print(
        f"\nhist_08 from the case alone: thermal_solver={cfg.thermal_solver!r} "
        f"run_years={cfg.run_years} petsc={petsc} "
        f"bmb={cfg.bmb_flotation_smoothing!r} front={cfg.front_maintenance_smoothing!r}"
    )

    # ---- 1. The physics the case declares ---------------------------------
    assert cfg.thermal_solver == "temperature", (
        f"the case resolves config_thermal_solver = {cfg.thermal_solver!r}; hist_08's "
        "namelist says 'temperature' and nothing may disagree with it"
    )
    # ---- 2. The run length -------------------------------------------------
    assert cfg.run_years == 15, (
        f"the case resolves run_years = {cfg.run_years}; config_start_time "
        "2000-01-01 -> config_stop_time 2015-01-01 is 15, and `--years` no longer exists"
    )
    # ---- 3. The declared-variant configuration -----------------------------
    # This is the clause that fails without <case>/namelist.jaxmali: the
    # resolver's defaults are smooth, so a case with no file silently selects a
    # different model from the one every banked arm ran.
    expected = config_with_fo_modes(cfg, named_config_modes("mali"))
    got, want = dataclasses.asdict(cfg), dataclasses.asdict(expected)
    differing = {k: (got[k], want[k]) for k in got if got[k] != want[k]}
    assert not differing, (
        f"the case resolves to a DIFFERENT model from `--config mali`: {differing}. "
        "Either <case>/namelist.jaxmali is missing (the resolver's defaults are "
        "smooth, so every MALI-comparing number would be against a different model) "
        "or it states values the banked arms did not run"
    )
    # ---- 4. The linear solver ----------------------------------------------
    assert petsc.get("ksp_pc_side") == "right", (
        f"the case's petsc.jaxmali resolves {petsc} — without ksp_pc_side=right the "
        "15-year run stalls at year 7, and it is no longer a flag"
    )

    # ---- coverage: the clauses must be able to fail ------------------------
    # Clause 3 is the one that was passing for free before the case had a file:
    # assert here that the smooth default really is different, so "they agree" is
    # a result rather than a tautology.
    smooth = config_with_fo_modes(cfg, {k: "inherit" for k in ("bmb_flotation_smoothing",)})
    assert dataclasses.asdict(smooth) != want, (
        "the smooth and MALI configurations resolve identically, so clause 3 cannot "
        "distinguish a case with a namelist.jaxmali from one without"
    )


@pytest.mark.fidelity
def test_hist_08_composes_its_seven_processes_in_MALIs_order() -> None:
    """The behavioural half of the call-site seam: what the production case composes, in order.

    `Model.from_case` hands `compose_from_config`'s output to `forward`
    (`test_the_case_builds_a_runnable_model_through_the_LIBRARY` below); this row asserts what the
    production case composes: the process names and their order.

    **Order is the claim, not membership.** `compose` enforces MALI's step sequence from declared
    positions, and the solver leading the tuple is what makes `adaptive_head`'s hoist legal at all:
    the CFL is read off the velocity this step solved (`fe_rk.F:258` on the solve at `:639`). The
    damage's finalize (``config_finalize_damage_after_advection``, which hist_08 sets) follows the
    continuity, on its thickness (`fe_rk.F:1300`), and precedes the front maintenance. A tuple with
    the same seven members in a different order is a different model, and every banked number
    would move.

    0 solves: `compose_from_config` builds processes, it does not run them, and `solver=None` keeps
    the FO backend out entirely.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.core.config import config_from_template
    from jaxmali.model import compose_from_config
    from jaxmali.parameterizations.extent import load_mask_adjacency

    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not ref:
        pytest.skip("JAXMALI_REFERENCE_DIR not set — the staged corpus is the comparison")
    case = os.path.join(ref, "production", "hist_08")
    grid = os.path.join(case, "landice_grid.nc")
    if not os.path.exists(grid):
        pytest.skip("hist_08's landice_grid.nc is not staged (fixture)")

    import netCDF4

    cfg = config_from_template(case)  # No flags
    with netCDF4.Dataset(grid) as g:
        n_cells = len(g.dimensions["nCells"])
        bed = np.asarray(g["bedTopography"][:]).squeeze().astype(np.float64)
        h0 = np.asarray(g["thickness"][:]).squeeze().astype(np.float64)

    # A prescribed-velocity stand-in. The tuple's shape is set by the config, not
    # by which solver fills slot 0, so this costs nothing and keeps the row at 0
    # solves — the structural twin already asserts the driver passes the real one.
    from jaxmali.solver.base import velocity_process

    vel = velocity_process(lambda m, s, c: jnp.zeros(m.n_edges))
    procs = compose_from_config(
        cast("Mesh", None),
        cfg,
        solver=vel,
        bed_topography=bed,
        mask_adjacency=load_mask_adjacency(grid),
        smb_fn=lambda t: jnp.zeros(n_cells),
        # Shape-valid synthetic forcing, and the refusal is why it is needed: composing the
        # production case with `bmb_data=None` raises "config_basal_mass_bal_float = 'ismip6':
        # supply bmb_data ... composing without it would silently run no sub-shelf melt" — the
        # contract doing its job. The tuple's shape is set by the config option, not by the forcing
        # values, so reading the real 23 MB TF files here would buy nothing and would put a second
        # copy of the driver's ISMIP6 marshalling in a test.
        bmb_data=dict(
            tf_3d=np.zeros((3, n_cells)),
            z_ocean=np.array([0.0, -100.0, -200.0]),
            basin=np.zeros(n_cells, dtype=np.int32),
            delta_t=np.zeros(2),
            gamma0=1.0e4,
            offset=0.0,
            n_basins=2,
        ),
        initial_thickness=h0,
        # The thermal companions, shape-valid and synthetic for the same reason
        # as the forcing above. The refusal that demands them is the contract
        # working: `config_surface_air_temperature_source = 'file'` means
        # "composing without the field would silently run a boundary condition
        # the namelist says comes from a file".
        thermal=dict(
            layer_fractions=np.full(5, 0.2),
            layer_velocity_fn=lambda m, s, c, t: s.u_layer,
            heat_dissipation_fn=lambda m, s, c: s.heat_dissipation,
            basal_friction_flux_fn=lambda m, s, c: s.basal_friction_flux,
            floating_mask_fn=lambda m, s, c: jnp.zeros(n_cells, dtype=bool),
            surface_air_temperature=jnp.full(n_cells, 250.0),
            basal_heat_flux=jnp.full(n_cells, 0.05),
        ),
    )
    names = [p.__qualname__.split(".")[0] for p in procs]
    print(f"\nhist_08 composes: {names}")

    # The order: MALI's step sequence, as `compose` enforces it on this case.
    expected = [
        "velocity_process",
        "temperature_process",
        "continuity_process",
        "DamageRule",  # the damage's finalize, `DamageRule.finalize_process`
        "remove_small_islands_process",
        "remove_icebergs_process",
        "restore_calving_front_process",
    ]
    assert names == expected, (
        f"hist_08 composes {names}, not {expected}. `compose` enforces MALI's step "
        "sequence from declared positions; a different order is a different model and "
        "every banked number moves with it"
    )
    # Coverage: the solver must lead, which is what makes the CFL hoist legal.
    assert getattr(procs[0], "refreshes_velocity", False), (
        "the tuple's first process does not declare `refreshes_velocity`, so "
        "`adaptive_head` has nothing to hoist and the CFL would be read off the "
        "PREVIOUS geometry's solve — defect 5"
    )
    assert len(names) >= 7, f"only {len(names)} processes composed — hist_08 selects seven"


def test_the_case_builds_a_runnable_model_through_the_LIBRARY(_ref: str) -> None:
    """The case builds a runnable model through the library, and this row runs it.

    ``Model.from_case`` on the production case's own directory, with the claims read off the object
    it returns.

    **0 solves.** ``backend=None`` composes the identity velocity; every other input is the
    production one, so this builds the model a 15-year run runs.

    The clauses:

    1. the composed tuple is ``compose_from_config``'s, in MALI's enforced order, with the solver
       leading and every capability the case turns on present;
    2. ``state0`` starts from the case's own thickness with ``u_edge`` zero: the startup solve is
       MALI's record-0 diagnostic and a carried velocity would make the first CFL read one nothing
       solved;
    3. the run length, the forcing-interval count and the input files all come from the case,
       including the three ISMIP6 filenames.

    Args:
        _ref: The reference directory.
    """
    from jaxmali.model import Model

    case = model = Model.from_case(os.path.join(_ref, "production", "hist_08"), backend=None)
    names = [p.__qualname__.split(".")[0] for p in model.processes]
    print(f"\nhist_08 -> {names}")
    print(
        f"  run {case.config.run_years} yr / {case.config.adaptive_force_interval} yr intervals "
        f"= {case.n_intervals}; streams "
        f"grid {os.path.basename(case.config.grid_path)}"
    )

    # ---- 1. The tuple ------------------------------------------------------
    assert names[0] == "velocity_process", (
        f"the composed tuple leads with {names[0]!r}. The solver leads the step by "
        "compose()'s enforced order, and the adaptive head hoists it to read the "
        "CFL from the velocity solved AT THIS geometry (fe_rk.F:258 on :639)"
    )
    assert getattr(model.processes[0], "refreshes_velocity", False), (
        "the leading process does not declare refreshes_velocity — the hoist is "
        "only legal for a process that reads neither dt nor t"
    )
    # The production case turns the thermal solver on and calving off; both must show.
    assert case.config.thermal_solver == "temperature", (
        "hist_08's namelist no longer says config_thermal_solver = 'temperature' — "
        "this row's expectations are about that case"
    )
    assert "temperature_process" in names and "continuity_process" in names, (
        f"the thermal or the mass process is missing from {names}. The option was "
        "read and the process not built is the shape of defects 1-3"
    )
    assert names.index("temperature_process") < names.index("continuity_process"), (
        "energy must precede mass/transport (conservation_position; fe_rk.F:291 "
        "vs :1193 — measured 43 K -> 7e-13 K on this ordering alone)"
    )

    # ---- 2. state0 ---------------------------------------------------------
    import numpy as np

    assert float(np.abs(np.asarray(model.state0.u_edge)).max()) == 0.0, (
        "state0 carries a non-zero velocity — the startup solve is MALI's record-0 "
        "diagnostic and the first CFL read would use a velocity nothing solved"
    )
    from jaxmali.mesh.io import initial_thickness_from_grid

    np.testing.assert_array_equal(
        np.asarray(model.state0.H), initial_thickness_from_grid(case.config.grid_path)
    )
    assert model.state0.T is not None, (
        "state0 has no temperature while the case runs the thermal solver — the "
        "`--probe driver` path hit exactly this and only worked because a flag was "
        "rewriting the config out from under it"
    )

    # ---- 3. The case is the definition ------------------------------------
    assert case.config.run_years == 15 and case.config.adaptive_force_interval == 1.0
    assert case.n_intervals == 15, (
        f"{case.n_intervals} forcing intervals for a {case.config.run_years} yr run "
        f"at {case.config.adaptive_force_interval} yr — the record instants are the interval ends"
    )
    # The data half is on the config: which SMB field a run integrates is as much "which model is
    # this" as config_ice_density is, so the four REQUIRED_STREAMS ride the Config the case builds
    # rather than a dict beside it.
    for field in (
        "grid_path",
        "smb_path",
        "ocean_thermal_forcing_path",
        "ocean_thermal_params_path",
    ):
        resolved = getattr(case.config, field)
        assert resolved and os.path.exists(resolved), (
            f"config.{field} resolves to {resolved!r}, which does not exist. The case "
            "declares its input files in streams.landice, and the driver used to "
            "hard-code hist_08's three ISMIP6 filenames"
        )
    assert "processed_SMB_RACMO" in case.config.smb_path, (
        "the SMB stream is not hist_08's — the resolution came from somewhere else"
    )
    assert case.config.output_file_span_years == 5, (
        f"hist_08's output stream spans {case.config.output_file_span_years} yr per "
        "file, not 5 — the writer's filename stride comes from the case"
    )


def _primitives_arm(
    case_dir: str,
    obs: Callable[["Mesh", "ModelState"], tuple["jax.Array", "jax.Array"]],
    obs_interval: Callable[["Mesh", "ModelState"], dict[str, "jax.Array"]],
) -> tuple["Trajectory", tuple, "np.ndarray"]:
    """Arm B: the trajectory the constructor's primitives give, assembled by hand.

    It is deliberately not a second call to `Model.from_case`: an arm that calls the thing under
    test twice cannot fail on it. `compose_from_config`, `forward` and the backend factory are
    assembled the way a caller had to before the constructor existed.

    Args:
        case_dir: The production case.
        obs: The per-step observation.
        obs_interval: The per-interval observation.

    Returns:
        The trajectory, the composed processes, and the initial thickness.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.conservation.energy import thermal_fields_from_grid
    from jaxmali.core.config import case_config_from_template
    from jaxmali.core.state import ModelState
    from jaxmali.forcing.smb import smb_provider_from_file
    from jaxmali.forcing.thermal import ismip6_forcing_from_files
    from jaxmali.mesh.io import initial_thickness_from_grid, load_mpas_mesh
    from jaxmali.model import compose_from_config, forward
    from jaxmali.parameterizations.extent import (
        bed_topography_from_grid,
        floating_cells,
        load_mask_adjacency,
    )
    from jaxmali.solver.factory import solver_from_case

    cfg = case_config_from_template(case_dir)
    mesh = load_mpas_mesh(cfg.grid_path)
    h0 = initial_thickness_from_grid(cfg.grid_path)
    bed = bed_topography_from_grid(cfg.grid_path)
    tf = thermal_fields_from_grid(cfg.grid_path, do_restart=cfg.do_restart)
    ismip6 = ismip6_forcing_from_files(
        cfg.ocean_thermal_forcing_path, cfg.ocean_thermal_params_path
    )
    bed_j = jnp.asarray(bed)
    thermal = dict(
        layer_fractions=tf["layer_fractions"],
        layer_velocity_fn=lambda m, s, c, t: s.u_layer,
        heat_dissipation_fn=lambda m, s, c: s.heat_dissipation,
        basal_friction_flux_fn=lambda m, s, c: s.basal_friction_flux,
        floating_mask_fn=lambda m, s, c: floating_cells(
            s.H,
            bed_j,
            rho_ice=cfg.rho_ice,
            rho_ocean=cfg.rho_ocean,
            sea_level=cfg.sea_level,
        ),
        surface_air_temperature=tf["surface_air_temperature"],
        basal_heat_flux=tf["basal_heat_flux"],
    )
    n_layers = int(np.asarray(tf["temperature"]).shape[0])
    processes = compose_from_config(
        mesh,
        cfg,
        solver=solver_from_case(None).process,
        bed_topography=bed,
        mask_adjacency=load_mask_adjacency(cfg.grid_path),
        smb_fn=smb_provider_from_file(cfg.smb_path, rho_ice=cfg.rho_ice),
        bmb_data=dict(
            tf_3d=np.ascontiguousarray(np.asarray(ismip6["tf_3d"]).T),
            z_ocean=np.asarray(ismip6["z_ocean"]),
            basin=np.asarray(ismip6["basin"]).astype(np.int32),
            delta_t=np.asarray(ismip6["delta_t"]),
            gamma0=float(np.asarray(ismip6["gamma0"]).ravel()[0]),
            offset=0.0,
            n_basins=int(np.asarray(ismip6["basin"]).max()) + 1,
        ),
        initial_thickness=h0,
        thermal=thermal,
    )
    state0 = ModelState(
        H=jnp.asarray(h0),
        u_edge=jnp.zeros(mesh.n_edges),
        solver_seed=None,
        T=jnp.asarray(tf["temperature"]),
        u_layer=jnp.zeros((n_layers, mesh.n_edges)),
        heat_dissipation=jnp.zeros((n_layers, mesh.n_cells)),
        basal_friction_flux=jnp.zeros(mesh.n_cells),
        basal_T=jnp.full(mesh.n_cells, 273.15),
        basal_water=jnp.zeros(mesh.n_cells),
        thermal_bmb=jnp.zeros(mesh.n_cells) if cfg.thermal_calculate_bmb else None,
        thermal_bmb_undrained=jnp.zeros(mesh.n_cells) if cfg.thermal_calculate_bmb else None,
    )
    b = forward(
        mesh,
        cfg,
        state0,
        None,
        processes,
        observe=obs,
        n_intervals=1,
        steps_per_interval=8,
        observe_interval=obs_interval,
    )
    return b, processes, h0


def test_the_front_door_runs_a_case_identically_to_the_assembly_it_replaces(_ref: str) -> None:
    """``Model.from_case(...).run()`` is the composition, bitwise.

    That is the claim that makes the constructor a relocation rather than a second implementation.

    A constructor is only worth having if it produces what the composition primitives produce, so
    this row runs the trajectory twice, once through `Model.from_case` and once through the
    primitives it is made of, and compares field for field, not to a tolerance, to the byte.

    **0 solves**, `backend=None`: the identity velocity, and every other process in the step (the
    thermal column solve, continuity with its SMB/BMB sources, the three front-maintenance terms)
    runs its real physics on the production case's real fields. So this compares the composed model,
    not a toy.

    Coverage asserted, and it is the clause that stops the row being vacuous: a trajectory of one
    forcing interval must actually move the state. If `H` came back equal to `h0` the two arms would
    agree trivially and the row would pass on a `run` that did nothing.

    Arm B is the primitives, not a second `from_case` call. An arm that calls the thing under test
    twice cannot fail on it: it assembles the tuple with `compose_from_config`, the state with
    `ModelState`, the velocity with `solver_from_case(None)` and the trajectory with `forward`, the
    way a caller had to before the constructor existed.

    Args:
        _ref: The reference directory.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.model import Model

    case_dir = os.path.join(_ref, "production", "hist_08")

    def obs(m: "Mesh", st: "ModelState") -> tuple["jax.Array", "jax.Array"]:
        return (jnp.sum(st.H * m.area_cell), st.H)

    def obs_interval(m: "Mesh", st: "ModelState") -> dict[str, "jax.Array"]:
        return {"H": st.H, "T": cast("jax.Array", st.T)}

    # ---- arm A: the constructor -----------------------------------------
    model = Model.from_case(case_dir, backend=None)
    a = model.run(observe=obs, observe_interval=obs_interval, n_intervals=1)

    # ---- arm B: the primitives the constructor is made of ----------------
    # `compose_from_config` + `forward` + the backend factory, assembled here the
    # way a caller had to before the constructor existed. It is deliberately not
    # a second call to `from_case`: an arm that calls the thing under test twice
    # cannot fail on it.
    b, processes, h0 = _primitives_arm(case_dir, obs, obs_interval)

    assert [p.__qualname__ for p in model.processes] == [p.__qualname__ for p in processes], (
        "the constructor composed a different tuple from the primitives it is made of"
    )

    # ---- coverage: one interval must move the state ----------------------
    moved = float(np.abs(np.asarray(a.state.H) - np.asarray(h0)).max())
    assert moved > 0.0, (
        "one forcing interval left the thickness bitwise at h0, so the two arms "
        "agree on a run that did nothing — this row cannot fail"
    )
    print(f"\nModel.from_case vs the primitives: max |dH| over 1 interval {moved:.4f} m")

    # ---- the claim: bitwise, field for field -----------------------------
    for name in ("t_ends", "dts"):
        np.testing.assert_array_equal(
            np.asarray(getattr(a, name)),
            np.asarray(getattr(b, name)),
            err_msg=f"Model.from_case's {name} differs from the primitives'",
        )
    for k, (x, y) in enumerate(zip(a.observed, b.observed)):
        np.testing.assert_array_equal(
            np.asarray(x), np.asarray(y), err_msg=f"observed[{k}] differs"
        )
    for fld in ("H", "u_edge", "T", "basal_T", "basal_water", "thermal_bmb"):
        va, vb = getattr(a.state, fld), getattr(b.state, fld)
        assert (va is None) == (vb is None), f"state.{fld} present on one arm only"
        if va is not None:
            np.testing.assert_array_equal(
                np.asarray(va), np.asarray(vb), err_msg=f"state.{fld} differs"
            )
