"""The launch layer in code and the inversion's banked records, read from the sources, 0 solves.

`runtime/launch.py` exports the launch layer in code; the trajectory bank carries the PETSc event
report; the malloc pair is keyed to the rank count and the workers pair exported on every rank but
0; the driver writes the contract conformance declares. The inversion's records: the periodic
checkpoint carries the rungs crossed, a refused trust-region trial is rejected and shrinks the
region, the operator log keeps every context across a cold rebuild, the flicker census counts a
trial's flips against its point, the checkpoint's high-water read is concurrent, every accepted
point and trial banks its walk's fields, and the certify split under Gauss-Newton reads the line's
own product.
"""

import os
from pathlib import Path
from typing import TYPE_CHECKING, cast

from run_provenance_arms import (
    assert_a_refused_trial_shrinks_the_region,
    certify_gn_split_holds,
)

from jaxmali.validation.conformance import (
    RUN_CONTRACT,
)

if TYPE_CHECKING:
    from typing import Any

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_the_LAUNCHER_exports_the_layer_in_CODE_not_in_prose() -> None:
    """`runtime/launch.py` exports `JAXMALI_LAUNCH` in executable code, not in prose.

    The assertion is on executable code rather than on the file containing the string. A row on
    the file containing the string stays green against a tree where the setting is reduced to a
    comment, and the mistake is invisible: the run still runs, the meta still says something, and
    the line it says is `direct`.
    """
    import ast

    tree = ast.parse(open(os.path.join(_REPO, "src", "jaxmali", "runtime", "launch.py")).read())
    code = [node for node in ast.walk(tree) if isinstance(node, ast.stmt)]
    exports = [
        node
        for node in code
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Subscript) and getattr(t.slice, "value", None) == "JAXMALI_LAUNCH"
            for t in node.targets
        )
    ]
    print(f"\n  statements {len(code)}; JAXMALI_LAUNCH exports {len(exports)}")
    assert len(exports) == 1, (
        f"expected exactly one assignment of `JAXMALI_LAUNCH` in runtime/launch.py, "
        f"found {len(exports)} among {len(code)} statements"
    )
    line = ast.unparse(exports[0].value)
    for token in ("np={np}", "threads={threads}", "GLIBC_TUNABLES="):
        assert token in line, (
            f"the launch declaration does not carry {token!r}: {line!r}. It exists to "
            "record what `sys.argv` cannot see; a declaration missing the rank count or "
            "the page policy records the half that was already visible"
        )


def test_the_TRAJECTORY_bank_carries_the_PETSc_event_report_when_the_log_was_begun() -> None:
    """The trajectory bank carries PETSc's event report under the condition that begins the log.

    `JAXMALI_FO_PETSC_LOG=1` begins PETSc's event log on every rank, and the report must reach
    every bank, not only the inversion's (`runtime/records.operator_logs`). The trajectory bank (the
    dict that carries `**grad_bank`) carries it too, under the condition the log begins under (the
    FO backend and the variable), so a non-FO backend never initialises PETSc. Red on a driver
    whose dict has no such entry.
    """
    import ast

    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    banks = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Dict)
        and any(
            k is None and getattr(v, "id", None) == "grad_bank" for k, v in zip(n.keys, n.values)
        )
    ]
    assert len(banks) == 1, (
        f"expected one trajectory-bank dict carrying **grad_bank, found {len(banks)}"
    )
    spreads = [
        ast.get_source_segment(src, v) for k, v in zip(banks[0].keys, banks[0].values) if k is None
    ]
    carried = [s for s in spreads if '"petsc_events"' in cast("str", s)]
    assert carried, "the trajectory bank does not carry the PETSc event report"
    # the backend is the experiment's field (`--backend` read as it); the variable is read by
    # `_body`'s caller and handed in as `fo_petsc_log`
    assert 'fo_petsc_log == "1"' in cast("str", carried[0]) and "xcfg.backend.backend" in cast(
        "str", carried[0]
    ), "the report must be banked under the condition the log was begun under"
    assert src.count('fo_petsc_log=os.environ.get("JAXMALI_FO_PETSC_LOG"),') == 1


def test_the_MALLOC_PAIR_is_KEYED_to_the_RANK_COUNT_and_an_explicit_choice_WINS() -> None:
    """The malloc pair, split by rank.

    The launcher's own query (`runtime/launch.py --malloc-policy [NP]`, the one owner of the pair)
    resolves a launch with a rank count to the pair on the workers only (`workers`, exported as
    `JAXMALI_MALLOC_PAIR_RANKS` for the binding, with rank 0's own environment unset): on every
    rank, the pair puts its wall cost on rank 0's serial work while most of its memory saving is the
    workers'. `JAXMALI_MALLOC_PAIR` set to 0 (off everywhere) or 1 (on everywhere) wins, and a query
    with no rank count keeps the pair on every process. Can fail: a query that prints the pair at np
    = 181 or at 16, or prints it off at every rank count.
    """
    import subprocess
    import sys

    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "MALLOC_TRIM_THRESHOLD_",
            "MALLOC_MMAP_THRESHOLD_",
            "JAXMALI_MALLOC_PAIR",
            "JAXMALI_MALLOC_PAIR_RANKS",
        )
    }

    def policy(np_: str, **extra: str) -> str:
        argv = [
            sys.executable,
            "-I",
            os.path.join(_REPO, "src", "jaxmali", "runtime", "launch.py"),
            "--malloc-policy",
        ]
        r = subprocess.run(
            argv + ([np_] if np_ else []), env={**env, **extra}, capture_output=True, text=True
        )
        assert r.returncode == 0, r.stderr
        return r.stdout

    on = (
        "export MALLOC_TRIM_THRESHOLD_=0\nexport MALLOC_MMAP_THRESHOLD_=131072\n"
        "unset JAXMALI_MALLOC_PAIR_RANKS\n"
    )
    off = (
        "unset MALLOC_TRIM_THRESHOLD_\nunset MALLOC_MMAP_THRESHOLD_\n"
        "unset JAXMALI_MALLOC_PAIR_RANKS\n"
    )
    workers = (
        "unset MALLOC_TRIM_THRESHOLD_\nunset MALLOC_MMAP_THRESHOLD_\n"
        "export JAXMALI_MALLOC_PAIR_RANKS=workers\n"
    )
    assert policy("") == on, "the tier runners' bare query must keep the pair"
    for n in ("1", "16", "17", "64", "181"):
        assert policy(n) == workers, f"at {n} ranks the pair must be on the workers only (5e)"
    assert policy("181", JAXMALI_MALLOC_PAIR="1") == on, "an explicit pair-on must win"
    assert policy("16", JAXMALI_MALLOC_PAIR="1") == on, "an explicit pair-on must win at 16"
    assert policy("16", JAXMALI_MALLOC_PAIR="0") == off, "an explicit pair-off must win at 16"
    assert policy("", JAXMALI_MALLOC_PAIR="0") == off, "an explicit pair-off must win"


def test_the_WORKERS_pair_is_EXPORTED_by_the_binding_on_every_rank_BUT_0() -> None:
    """The per-rank binding exports the workers' malloc pair on every rank but rank 0.

    Glibc reads `MALLOC_*` at process start, so the pair on the workers only is set per rank by the
    per-rank binding, `runtime/launch.py --bind`, before its `exec`. Rank 0 keeps the dynamic
    thresholds; rank 1 gets the pair; with no `JAXMALI_MALLOC_PAIR_RANKS` no rank gets it from the
    wrapper (the negative control: the rule is the flag's).
    """
    import subprocess
    import sys

    base = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("MALLOC_", "JAXMALI_MALLOC_PAIR", "MPI_LOCAL", "PMI_"))
    }

    def malloc_env(rank: int, **extra: str) -> dict:
        r = subprocess.run(
            [
                sys.executable,
                "-I",
                os.path.join(_REPO, "src", "jaxmali", "runtime", "launch.py"),
                "--bind",
                "1",
                "env",
            ],
            env={**base, "MPI_LOCALRANKID": str(rank), "MPI_LOCALNRANKS": "2", **extra},
            capture_output=True,
            text=True,
        )
        assert r.returncode == 0, r.stderr
        return dict(ln.split("=", 1) for ln in r.stdout.splitlines() if ln.startswith("MALLOC_"))

    pair = {"MALLOC_TRIM_THRESHOLD_": "0", "MALLOC_MMAP_THRESHOLD_": "131072"}
    assert malloc_env(0, JAXMALI_MALLOC_PAIR_RANKS="workers") == {}, "rank 0 must keep glibc's own"
    assert malloc_env(1, JAXMALI_MALLOC_PAIR_RANKS="workers") == pair, "a worker must get the pair"
    assert malloc_env(1) == {}, "NC: without the flag the wrapper sets nothing"


def test_the_contract_the_driver_writes_to_is_the_one_conformance_DECLARES() -> None:
    """The two must not drift.

    The driver writes `meta.txt` because `RUN_CONTRACT` names it, and `check_run_directory` parses
    the commit out of that same file. A rename on either side breaks the ratchet and the staleness
    guard silently — both would read "no provenance" and skip.
    """
    assert "meta.txt" in RUN_CONTRACT, sorted(RUN_CONTRACT)
    drv_src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    assert 'os.path.join(out_dir, "meta.txt")' in drv_src, (
        "the driver no longer writes the contract's filename"
    )
    # The writer existing is not the writer being called. The rows above exercise
    # `open_arm_meta`/`close_arm_meta` directly, which cannot see a driver that
    # stopped invoking them — the same gap as a capture harness that is never run.
    drv_code = "\n".join(
        ln for ln in drv_src.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    )
    # The argument list is left open deliberately: this row's question is whether the driver calls
    # the writer, and pinning the closing paren makes it red on any added argument (`pool=`, say). A
    # row failing on a change it has no opinion about is a false alarm, and an instrument is tuned
    # toward false alarms rather than false passes only where the two trade off. Here they do not:
    # an argument the row does not name cannot make an uncalled writer look called.
    assert "_arm_meta = open_arm_meta(\n            out_dir,\n            template," in drv_code, (
        "the driver defines the provenance writer and never calls it — the run "
        "directory would carry only whatever a launcher happened to write"
    )
    assert "close_arm_meta(" in drv_code, "the outcome half is never appended"
    guard_src = open(os.path.join(_REPO, "tests", "benchmarks", "test_adaptive_dt.py")).read()
    assert "check_run_directory(os.path.dirname(marker))" in guard_src, (
        "the acceptance row's staleness guard no longer reads the commit through "
        "the contract's own checker — it carried a dual-name fallback and its own "
        "regex before, and neither name was written by anything in this repository"
    )
    # The dual name may appear in prose and not in code; asserting against the raw file text
    # would forbid a comment that names it. Strip comments and docstring lines the way the
    # launcher row above strips `#`.
    code = "\n".join(
        ln
        for ln in guard_src.splitlines()
        if ln.strip() and not ln.lstrip().startswith("#") and not ln.lstrip().startswith('"')
    )
    assert "jaxmali_arm_meta.txt" not in code, (
        "the dual-name fallback is back in the staleness guard's CODE"
    )


def test_the_periodic_checkpoint_CARRIES_the_rungs_crossed_through_the_banks_ONE_spelling() -> None:
    """A killed run's periodic checkpoint carries the rungs it crossed, in the banks' spelling.

    A killed run keeps its rung fields only if the periodic checkpoint carries them beside the cost
    columns. (1) `waypoint_bank_entries` is the one spelling (`waypoint_<rung>_<field>`, `.` ->
    `p`, a rung's `uv` absent rather than a placeholder) that every reader uses; (2) the periodic
    checkpoint writes it, with `waypoints_hit`, the ladder and `uv_final`, in the same `np.savez`
    as the cost columns — asserted on the source (the write is inside `record_point`), and the
    final bank writes the same call; (3) the size bound is stated in the function's docstring. A
    killed run's checkpoint therefore carries the rungs it crossed, and the petsc row
    `test_a_REJECTED_trust_region_step_costs_the_next_Hv_NO_velocity_solve` reads that off a real
    twin run (its checkpoint's rung set equals the final bank's).
    """
    import re

    import numpy as np

    from jaxmali.optimize import WAYPOINT_FIELDS, waypoint_bank_entries

    hit = {
        19.78: {
            "z": np.arange(6.0),
            "uv": np.ones((6, 2)),
            "J": 19.5,
            "evaluation": 7,
            "seconds": 12.0,
            "solves": 9,
            "newton": 40,
            "ksp_newton": 200,
            "ksp_linear": 300,
        },
        158.25: {
            "z": np.zeros(6),
            "uv": None,  # a method that banks no velocity
            "J": 150.0,
            "evaluation": 3,
            "seconds": 5.0,
            "solves": 4,
            "newton": 20,
            "ksp_newton": 90,
            "ksp_linear": 100,
        },
    }
    got = waypoint_bank_entries(hit)
    assert "waypoint_19p78_z" in got and "waypoint_19p78_uv" in got, sorted(got)
    assert "waypoint_158p25_z" in got and "waypoint_158p25_uv" not in got, sorted(got)
    assert set(got) == {
        f"waypoint_{r}_{f}"
        for r, fields in (("19p78", WAYPOINT_FIELDS), ("158p25", WAYPOINT_FIELDS))
        for f in fields
        if not (r == "158p25" and f == "uv")
    }
    assert got["waypoint_19p78_evaluation"] == 7 and got["waypoint_158p25_J"] == 150.0
    # (2) the periodic checkpoint and the final bank both write this spelling
    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    # the checkpoint is `inversion/walks.py`'s `record_point` (the driver's `_record`
    # a wrapper), its `_waypoints_hit` the parameter `waypoints_hit`
    wsrc = open(os.path.join(_REPO, "src", "jaxmali", "inversion", "walks.py")).read()
    ckpt = re.search(r"np\.savez\(\s*ckpt,(.*?)\n {8}\)", wsrc, re.S)
    assert ckpt, "the periodic checkpoint write is gone"
    body = ckpt.group(1)
    for must in (
        "**waypoint_bank_entries(waypoints_hit)",
        "waypoints_hit=",
        "waypoint_ladder=",
        "uv_final",
        "history=",
        "ksp_linear=",
    ):
        assert must in body, f"the checkpoint no longer carries {must!r}:\n{body}"
    assert src.count("**waypoint_bank_entries(_waypoints_hit)") == 1 and (
        wsrc.count("**waypoint_bank_entries(waypoints_hit)") == 1
    ), "the final bank and the checkpoint must share the ONE spelling"
    # (3) the bound is stated where the spelling lives
    doc = waypoint_bank_entries.__doc__
    assert (
        "MB" in cast("str", doc)
        and "102,943" in cast("str", doc)
        and "rewritten" in cast("str", doc)
    ), doc


def test_a_REFUSED_TRUST_REGION_trial_is_REJECTED_SHRINKS_the_region_the_driver_MAPS_it() -> None:
    """A refused trust-region trial is rejected and shrinks the region, and the driver maps it.

    A trust region's trial can diverge (SNES −6, the cold fallback −6 too), and a fit handed the
    unmapped cost (`cost_seeded`), on the premise that "its region bounds the step", dies there.
    The fit takes `trial_cost` under every globalization. Three clauses:

    1. the wiring: the fit call passes ``cost_fn=trial_cost`` with no trust-region exception; the
       ``shared`` trial cost (`WalkProtocol.trial_cost`) routes through `materialised_or_refused`
       and keeps the protocol's trial record; and both refusal branches bank the refused trial's
       controls (`_note_refused`, ``z`` — the key the window stager paints from), because the
       walk's own bank is one callback at its end and the refused one leaves nothing;
    2. the rule: on a quadratic whose forward refuses beyond |z| = 2.5, the trust region's first
       trial (the Newton step, |z| = 3) is refused. ρ = −inf rejects it, the region shrinks by the
       rule's own 0.25 (4 → 1), the next trial is accepted, and the fit never evaluates a control
       it was refused without rejecting it;
    3. Negative control — the unmapped cost raises the served carrier at that first trial.
    """
    # 1
    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    assert "cost_fn=trial_cost," in src
    assert 'cost_fn=trial_cost if _loop["globalization"] != "trust_region"' not in src
    # the shared trial cost is the walk protocol's (`inversion.walks.WalkProtocol`), handed the
    # driver's refusal map and its `_note_refused`
    walks = open(os.path.join(_REPO, "src", "jaxmali", "inversion", "walks.py")).read()
    body = walks.split('    def trial_cost(self, z: "ArrayLike") -> float:', 1)[1]
    assert 'self.materialised_or_refused(lambda: self._walk_linearized(z, "trial"))' in body
    assert "self.trials_here.append" in body
    assert "trial_cost = _walks.trial_cost" in src
    assert "materialised_or_refused=materialised_or_refused," in src
    assert "note_refused=_note_refused," in src
    refusal_says = 'say(f"  trial REFUSED by the forward ({refused}): +inf", flush=True)\n'
    # the driver's trial cost lives in `inversion/walks.py` (`seeded_trial_cost`),
    # its `_note_refused` the parameter `note_refused_hook`
    seeded = walks.split("\ndef seeded_trial_cost(", 1)[1].split("\ndef ", 1)[0]
    assert seeded.count(refusal_says + "        note_refused_hook(z, refused)\n") == 1
    assert body.count("self." + refusal_says + "            self.note_refused(z, refused)\n") == 1
    # the bodies live in `inversion/walks.py`; the driver keeps the wrappers
    note = walks.split("\ndef note_refused(", 1)[1].split("\ndef ", 1)[0]
    assert "np.savez(" in note and "z=z_np" in note and '"kind": "refused"' in note
    # and every trial the forward solves banks its controls too, beside its row (a solved trial
    # otherwise leaves only its flips)
    trial = walks.split("\ndef note_trial(", 1)[1].split("\ndef ", 1)[0]
    assert "np.savez(ctl, z=z_np" in trial and '"controls": os.path.basename(ctl)' in trial
    # and its cost terms from the walk's pending record (a trial's cost jump otherwise leaves no
    # term to read), the walk handing that record over
    assert 'row["terms"] = {k: float(np.asarray(v)) for k, v in _rec_uv["terms"].items()}' in trial
    assert "self.note_trial(bank, z, j, kind, self.pending[0])" in walks
    # the stager lives with the banked arms (JAXMALI_RUNS_DIR), outside the repo
    assert_a_refused_trial_shrinks_the_region()


def test_the_OP_LOG_keeps_every_CONTEXTs_rows_across_a_cold_fallback_rebuild() -> None:
    """The linear-solve log keeps every context's rows across a cold fallback's rebuild.

    The log lives on the context, and `FOBackend.solve`'s cold fallback replaces the context, so a
    bank of `be.ctx.linear_solve_log` alone loses every earlier row at a cold fallback. The
    guarantee is the backend's: `FOBackend.retire_context` carries a retiring context's rows (and
    its Krylov total) at every close site, the cold fallback included, so the driver does not
    depend on having observed a context. Three clauses:

    1. the driver banks the backend's log (`be.linear_solve_log`) at every bank, and the live
       context's nowhere;
    2. `FOBackend`'s own `retire_context` and readings, run on two stand-in contexts with a
       rebuild between them, keep the retired context's rows ahead of the new one's, and its
       Krylov total in the sum;
    3. Negative control — the live context's log alone loses the first context's rows on the same
       sequence.
    """
    import types

    from jaxmali.solver.fo.head import FOBackend

    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    rec = open(os.path.join(_REPO, "src", "jaxmali", "runtime", "records.py")).read()
    # 1: the inversion's bank (`runtime/records.operator_logs`) and the forward's two
    ops = rec.split('def operator_logs(backend: "FOBackend") -> dict:', 1)[1].split("\ndef ", 1)[0]
    assert 'list(getattr(backend, "linear_solve_log", None) or [])' in ops
    assert src.count('list(getattr(be, "linear_solve_log", None) or [])') == 2, "every bank"
    assert '"ctx", None), "linear_solve_log"' not in src + rec  # the live context's log, nowhere
    assert 'getattr(be.ctx, "linear_ksp_total"' not in src
    # 2: the backend's own retirement and readings, on stand-in contexts (no solver is built)
    be = object.__new__(FOBackend)
    be.linear_ksp_closed, be.linear_log_closed, be.lin_totals = 0, [], {}

    def _ctx(rows: list, ksp: int) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            linear_solve_log=rows, linear_ksp_total=ksp, lin_store_reading=lambda: {}
        )

    be.ctx = cast("Any", _ctx([{"n": 1}, {"n": 2}], 7))
    be.retire_context(be.ctx)  # the cold fallback retires it, then builds another
    be.ctx = cast("Any", _ctx([{"n": 3}], 5))
    assert [r["n"] for r in be.linear_solve_log] == [1, 2, 3], be.linear_solve_log
    assert be.linear_ksp_total == 12
    # 3: the live context's log alone, on the same sequence
    prefix = list(getattr(getattr(be, "ctx", None), "linear_solve_log", []) or [])
    assert [r["n"] for r in prefix] == [3] and cast("Any", be.ctx).linear_ksp_total == 5


def test_the_FLICKER_census_counts_the_records_cycles_and_a_trials_flips_against_its_point() -> (
    None
):
    """The census counts the in-run flicker and a trial's flips against its point, at 0 solves.

    `--bank-state` banks MALI's dynamic bit at t0 and after every live step
    (`extent.dynamic_fraction` at width None, traced in the walk); `flicker_census` reads one walk
    (a flip is the bit changing between consecutive states, a cell cycles on a run of >= 3 flips at
    consecutive steps) and `walk_flips` counts what a trial's walk switched against its point's —
    the (epoch, cell) pairs at the epoch instants, which enter or leave the misfit's domain, and
    the states that differ by index. On literal walks, against an explicit-loop oracle written
    here:

    1. the census's seven counts on an 8-state, 5-cell walk with a cycle of 7, a cycle of 4, a
       broken run of 2 and a single flip (coverage: every count non-trivial);
    2. ``walk_flips`` per epoch and by index, on walks of different lengths and closing rows;
    3. Negative control (the injection asserted landed): a census whose run counter does not
       accumulate reads no cycling cell and fails clause 1.
    """
    import numpy as np

    T, F = True, False
    walk = np.array(
        [
            [T, T, T, F, F],
            [T, F, T, T, F],
            [T, T, F, T, T],
            [T, F, F, F, F],
            [T, T, F, F, T],
            [T, F, F, T, F],
            [T, T, F, F, F],
            [T, F, F, F, F],
        ]
    )

    def oracle(d: np.ndarray) -> dict:
        n_s, n_c = d.shape
        flips, longest, cyc3, cyc6, in_cyc, any_flip = 0, 0, 0, 0, 0, 0
        for c in range(n_c):
            run = best = col = 0
            for k in range(n_s - 1):
                if d[k + 1, c] != d[k, c]:
                    run, col = run + 1, col + 1
                    best = max(best, run)
                else:
                    run = 0
            flips += col
            any_flip += col > 0
            longest = max(longest, best)
            if best >= 3:
                cyc3, in_cyc = cyc3 + 1, in_cyc + col
            cyc6 += best >= 6
        return {
            "states": n_s,
            "flips": flips,
            "cells_flipping": any_flip,
            "cycling_ge3": cyc3,
            "cycling_ge6": cyc6,
            "longest_run": longest,
            "cycling_flip_share": in_cyc / flips,
        }

    from jaxmali.inversion.walks import flicker_census, walk_flips

    want = oracle(walk)
    assert want == {
        "states": 8,
        "flips": 16,
        "cells_flipping": 4,
        "cycling_ge3": 2,
        "cycling_ge6": 1,
        "longest_run": 7,
        "cycling_flip_share": 11 / 16,
    }, want
    # 1
    assert flicker_census(walk) == want, flicker_census(walk)
    # 2
    trial = walk[:7].copy()
    trial[:, 2] = True
    trial[6, 0] = False
    got = walk_flips(trial, walk, cast("np.ndarray", [0, 3, 6]), cast("np.ndarray", [0, 3, 7]))
    pairs = ((0, 0), (3, 3), (6, 7))
    per = [int(sum(trial[i, c] != walk[j, c] for c in range(5))) for i, j in pairs]
    assert got["epoch_pairs_per_epoch"] == per and got["epoch_pairs"] == sum(per) > 0, (got, per)
    cells = [[c for c in range(5) if trial[i, c] != walk[j, c]] for i, j in pairs]
    assert got["epoch_pair_cells"] == cells and [len(c) for c in cells] == per, (got, cells)
    by_index = sum(trial[k, c] != walk[k, c] for k in range(7) for c in range(5))
    assert got["state_pairs"] == by_index and got["states_compared"] == 7, got
    # 3, negative control: the run counter reset at every flip, in the definition's home
    # (`inversion/walks.py`; the driver imports it back)
    assert flicker_census.__module__ == "jaxmali.inversion.walks"
    with open(
        os.path.join(_REPO, "src", "jaxmali", "inversion", "walks.py"), encoding="utf-8"
    ) as fh:
        src = fh.read()
    old, new = "cur = np.where(row, cur + 1, 0)", "cur = np.where(row, 1, 0)"
    assert src.count(old) == 1
    mutated = src.replace(old, new)
    assert new in mutated and mutated != src, "the injection did not land"
    mod: dict = {"__name__": "_walks_mutated"}
    exec(compile(mutated, "mutated:inversion/walks.py", "exec"), mod)
    assert mod["flicker_census"](walk) != want and mod["flicker_census"](walk)["cycling_ge3"] == 0


def test_the_CHECKPOINTs_HWM_read_is_CONCURRENT_in_FILE_ORDER_and_a_served_world_waits_NO_grace(
    tmp_path: Path,
) -> None:
    """The checkpoint reads its ranks' peak memory in file order, with no grace on a served world.

    A 0.4 s grace for late rank files plus one shared-filesystem read per rank, in series, is most
    of a checkpoint's io beside its writes.

    1. `read_rank_hwm` returns the files' values in their sorted-name order (the order of every
       banked sum and maximum) and skips a missing or unparsable file.
    2. A served FO world (and a single rank) reads with no grace: its workers write their file
       after every command. The replicated shape keeps it. Red on a driver whose checkpoint passes
       ``grace=0.4`` unconditionally.

    Args:
        tmp_path: A temporary directory.
    """
    from jaxmali.runtime.records import read_rank_hwm

    d = tmp_path / "_rss"
    d.mkdir()
    vals = {f"rank{k}.txt": f"{1000.0 + 3.25 * k:.3f}\n" for k in range(23)}
    vals["rank7.txt"] = "not a number\n"
    for name, v in vals.items():
        (d / name).write_text(v)
    want = []
    for name in sorted(vals):
        try:
            want.append(float(vals[name].strip()))
        except ValueError:
            pass
    got = read_rank_hwm(str(d))
    assert got.tolist() == want and len(want) == 22
    assert read_rank_hwm(str(tmp_path / "absent")).size == 0
    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    # the checkpoint's body lives in `runtime/records.py` (`write_checkpoint`)
    rec = open(os.path.join(_REPO, "src", "jaxmali", "runtime", "records.py")).read()
    assert "_pr = peak_rss_table(out_dir, rank, grace=0.0 if hwm_current else 0.4)" in rec
    assert 'hwm_current = backend_kind == "fo" and (size == 1 or fo_served())' in src


def test_every_ACCEPTED_POINT_banks_the_velocity_at_the_WINDOWs_END_beside_its_thickness() -> None:
    """The window's end velocity.

    A velocity set scored to a case's window end needs the velocity at that instant, and under the
    annual-mean operator the epochs' instants end a year before it. The walk already observes that
    instant: each interval's close is `observe_interval`'s velocity and thickness
    (`traj.interval_observed`), and the last close is the window's end. So the bank callback carries
    it as ``uv_end`` (`closes[-1]`, by the operator ``uv_instant`` reads) and `_bank_point` writes
    it beside ``state_H``, at 0 solves. AST, 0 solves; red on a driver that banks no ``uv_end``.
    """
    import ast

    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    tree = ast.parse(src)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    # the point file is written by `walks._bank_walk_point`, which `bank_point` calls
    wsrc = open(os.path.join(_REPO, "src", "jaxmali", "inversion", "walks.py")).read()
    funcs["_bank_point"] = next(
        n
        for n in ast.parse(wsrc).body
        if isinstance(n, ast.FunctionDef) and n.name == "_bank_walk_point"
    )
    # and `_observed_velocity`'s body too
    funcs["_observed_velocity"] = next(
        n
        for n in ast.parse(wsrc).body
        if isinstance(n, ast.FunctionDef) and n.name == "observed_velocity"
    )
    obs, bank = funcs["_observed_velocity"], funcs["_bank_point"]

    # `closes` is the closes' (velocity, thickness) pytree's velocity under --bank-state
    closes_src = [
        ast.unparse(a.value)
        for a in ast.walk(obs)
        if isinstance(a, ast.Assign) and any(getattr(t, "id", "") == "closes" for t in a.targets)
    ]
    assert closes_src and "traj.interval_observed[0]" in closes_src[0], closes_src
    # the walk's bank callback carries the last close's velocity as `uv_end`
    payloads = [
        c.args[1]
        for c in ast.walk(obs)
        if isinstance(c, ast.Call)
        and ast.unparse(c.func) == "jax.debug.callback"
        and c.args
        and ast.unparse(c.args[0])
        == "bank_walk"  # the captured `_bank_walk`, a parameter of `observed_velocity`
        and isinstance(c.args[1], ast.Dict)
    ]
    assert len(payloads) == 1, "the walk's point bank is not one callback with a dict payload"
    keys = {
        k.value: ast.unparse(v)
        for k, v in zip(payloads[0].keys, payloads[0].values, strict=True)
        if isinstance(k, ast.Constant)
    }
    assert keys.get("uv_end") == "closes[-1]", (
        f"the bank carries no velocity at the window's end (uv_end: {keys.get('uv_end')!r})"
    )
    # and the accepted point's file writes it beside the state the point banks
    saves = [
        c
        for c in ast.walk(bank)
        if isinstance(c, ast.Call)
        and ast.unparse(c.func) == "np.savez"
        and any(k.arg == "uv_instant" for k in c.keywords)
    ]
    assert len(saves) == 1, "no point-file write"
    kw = {k.arg: ast.unparse(k.value) for k in saves[0].keywords if k.arg}
    assert kw.get("uv_end") == "np.asarray(payload['uv_end'])", (
        f"the point file writes no uv_end ({kw.get('uv_end')!r})"
    )


def test_every_ACCEPTED_POINT_banks_the_velocity_of_the_walks_FIRST_STEP() -> None:
    """Every accepted point banks the velocity of the walk's first step, the window's start.

    Each step advects with the velocity solved at its start, and the banks hold it at the yearly
    closes (`uv_instant`), the window's end (`uv_end`) and the July-June means (`uv_annual`). The
    first step's (slot 0, solved at the start, in force over the first dt) is in none of them, and
    without it the window's first year cannot be budgeted. The bank callback carries ``uv_start``
    (`per_slot[0]`) and `_bank_point` writes it beside the point's other velocities. AST, 0
    solves; red on a driver that banks no ``uv_start``.
    """
    import ast

    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    tree = ast.parse(src)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    # the point file is written by `walks._bank_walk_point`, which `bank_point` calls
    wsrc = open(os.path.join(_REPO, "src", "jaxmali", "inversion", "walks.py")).read()
    funcs["_bank_point"] = next(
        n
        for n in ast.parse(wsrc).body
        if isinstance(n, ast.FunctionDef) and n.name == "_bank_walk_point"
    )
    # and `_observed_velocity`'s body too
    funcs["_observed_velocity"] = next(
        n
        for n in ast.parse(wsrc).body
        if isinstance(n, ast.FunctionDef) and n.name == "observed_velocity"
    )
    obs, bank = funcs["_observed_velocity"], funcs["_bank_point"]
    per_slot = [
        ast.unparse(a.value)
        for a in ast.walk(obs)
        if isinstance(a, ast.Assign) and any(getattr(t, "id", "") == "per_slot" for t in a.targets)
    ]
    assert per_slot and 'traj.observed.get("uv")' in per_slot[0].replace("'", '"'), per_slot
    payloads = [
        c.args[1]
        for c in ast.walk(obs)
        if isinstance(c, ast.Call)
        and ast.unparse(c.func) == "jax.debug.callback"
        and c.args
        and ast.unparse(c.args[0])
        == "bank_walk"  # the captured `_bank_walk`, a parameter of `observed_velocity`
        and isinstance(c.args[1], ast.Dict)
    ]
    assert len(payloads) == 1, "the walk's point bank is not one callback with a dict payload"
    keys = {
        k.value: ast.unparse(v)
        for k, v in zip(payloads[0].keys, payloads[0].values, strict=True)
        if isinstance(k, ast.Constant)
    }
    assert keys.get("uv_start") == "cast('Any', per_slot)[0]", (
        f"the bank carries no velocity of the first step (uv_start: {keys.get('uv_start')!r})"
    )
    saves = [
        c
        for c in ast.walk(bank)
        if isinstance(c, ast.Call)
        and ast.unparse(c.func) == "np.savez"
        and any(k.arg == "uv_instant" for k in c.keywords)
    ]
    assert len(saves) == 1, "no point-file write"
    kw = {k.arg: ast.unparse(k.value) for k in saves[0].keywords if k.arg}
    assert kw.get("uv_start") == "np.asarray(payload['uv_start'])", (
        f"the point file writes no uv_start ({kw.get('uv_start')!r})"
    )


def test_every_TRIAL_banks_its_walks_SLOT_BITS_EPOCH_THICKNESS_and_ANNUAL_VELOCITY() -> None:
    """A trial banks its walk's slot bits, epoch thickness and annual-mean velocity.

    A rejected trial whose cost jumped is the state a failure is read at, and its walk computes the
    slot bits, the epoch thickness and the annual-mean velocity; banking only its controls and J
    leaves unreadable where its cost moved. `_note_trial` writes them under the point file's keys
    (`_bank_point`). AST, 0 solves; red on a driver whose trial file holds ``z``,
    ``from_evaluation`` and ``J`` alone.
    """
    import ast

    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    tree = ast.parse(src)
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    # `_note_trial`'s body lives in `inversion/walks.py` (the driver keeps its wrapper)
    wsrc = open(os.path.join(_REPO, "src", "jaxmali", "inversion", "walks.py")).read()
    funcs["_note_trial"] = next(
        n for n in ast.parse(wsrc).body if isinstance(n, ast.FunctionDef) and n.name == "note_trial"
    )
    # and `_bank_point`'s body too
    funcs["_bank_point"] = next(
        n
        for n in ast.parse(wsrc).body
        if isinstance(n, ast.FunctionDef) and n.name == "_bank_walk_point"
    )

    def savez_kw(fn: str, marker: str) -> dict:
        saves = [
            c
            for c in ast.walk(funcs[fn])
            if isinstance(c, ast.Call)
            and ast.unparse(c.func) == "np.savez"
            and any(k.arg == marker for k in c.keywords)
        ]
        assert len(saves) == 1, f"{fn}: not one np.savez carrying {marker}"
        return {k.arg: ast.unparse(k.value) for k in saves[0].keywords if k.arg}

    # the trial file writes its controls as ``z`` and the rest from ``_trial_bank`` (one call, so
    # the refused-trial row's ``np.savez(ctl, z=z_np`` holds)
    banks = [
        a.value
        for a in ast.walk(funcs["_note_trial"])
        if isinstance(a, ast.AnnAssign) and getattr(a.target, "id", "") == "_trial_bank"
    ]
    assert len(banks) == 1 and isinstance(banks[0], ast.Call), "no single `_trial_bank = dict(...)`"
    assert "np.savez(ctl, z=z_np, **_trial_bank)" in ast.unparse(funcs["_note_trial"])
    trial = {k.arg: ast.unparse(k.value) for k in banks[0].keywords if k.arg}
    point = savez_kw("_bank_point", "uv_instant")
    for key in ("dynamic_states_packed", "dynamic_states_shape", "H_epochs", "uv_annual"):
        assert key in trial, f"the trial file writes no {key} (it writes {sorted(trial)})"
        assert key in point, (
            f"the point file's key {key} is gone: the trial's spelling has no reader"
        )
    assert trial["dynamic_states_packed"] == "np.packbits(rows, axis=1)", trial[
        "dynamic_states_packed"
    ]
    assert trial["H_epochs"] == point["H_epochs"] == "np.asarray(payload['H_epochs'])"
    assert "payload['uv_annual']" in trial["uv_annual"] and "np.nan" in trial["uv_annual"], (
        f"the trial's annual velocity is not the point's masked payload ({trial['uv_annual']!r})"
    )


def test_the_CERTIFY_SPLIT_under_GAUSS_NEWTON_reads_the_LINEs_own_product() -> None:
    """The curvature read under gauss–newton.

    A fitted point's Gauss–Newton curvature along given directions must be the line's own. A
    fixed-dt line (`--dt-control fixed`) runs only under gauss-newton, and a reading that linearizes
    `surface_and_seed` (MALI's adaptive dt) is a different forward from the line's. Under
    gauss-newton with `"taylor": false`, `--certify-hessian`'s split reads `hvp` itself (the held
    linearization at the line's own walk), banks it as both products, and walks no adaptive-dt
    observation or tangent. AST, 0 solves; red on a driver that refuses gauss-newton outright.
    """
    src = (
        open(os.path.join(_REPO, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(_REPO, "src", "jaxmali", "runtime", "run.py")).read()
    )
    certify_gn_split_holds(src)
