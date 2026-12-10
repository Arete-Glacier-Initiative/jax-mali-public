"""The threshold register's checks: its forms, its dispositions, its closing gates, its field gates.

The bodies of `test_declared_variants`'s register rows: each threshold declares a form, a rank and
an instrument; each gradient-inert disposition cites a declared threshold; a closed row names an
admissible gate; no physics module reads the dynamic-ice mask but its declared consumers; and every
boolean gate on a physical field in `src` is registered (`GATE_SITES`, by module and function).
"""

import ast
import os
import pathlib
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

PACKAGE_SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "jaxmali"


def check_no_physics_module_reads_the_dynamic_mask() -> None:
    """Check no physics module reads the dynamic-ice mask but the declared consumers."""
    import pathlib

    src = pathlib.Path(__file__).resolve().parents[2] / "src" / "jaxmali"
    definer = src / "parameterizations" / "extent.py"
    assert definer.exists(), f"{definer} is gone — the mask's definition site moved"
    definer_src = definer.read_text()
    # Coverage first: the token this row scans for must actually exist, or the
    # scan below passes because nothing is named that.
    assert "MASK_DYNAMIC_ICE" in definer_src, (
        "MASK_DYNAMIC_ICE is not defined in parameterizations/extent.py — the symbol "
        "was renamed, so this row is scanning for a name nobody uses and cannot fail"
    )

    # The register is excluded by name *and* proven inert. `parameterizations/thresholds.py` is the
    # declaration table for the surveyed thresholds, so it necessarily names `MASK_DYNAMIC_ICE` and
    # `mali_masks` — in `where=` strings, as documentation of where each threshold lives. Excluding
    # it by name alone would widen the exclusion exactly the way this row's docstring warns against,
    # so the exclusion is earned: the file must import nothing from jaxmali and every occurrence of
    # a scanned token must sit inside a string CONSTANT. If it ever grows a real read, the AST check
    # below fails and the exclusion evaporates with it.
    register = src / "parameterizations" / "thresholds.py"
    _code_refs = _dynamic_mask_reader(register)

    # The DECLARED consumer, with its provenance. `front.py`'s removal ops select on MALI's own mask
    # trio, and MALI's `li_calve_ice` interleaves `li_calculate_mask` calls between them
    # (`mpas_li_calving.F`), so the mask is part of the front-maintenance rule rather than an import
    # of the velocity solve's set. The timing question the docstring raises is answered for this
    # consumer: front maintenance runs after continuity, on the post-advection state, which is where
    # MALI recomputes it too.
    #
    # `model.Model.from_case` closes MALI's dynamic bit over the FCT scheme (`transport.fct_masks`)
    # through `front_geometry.dynamic_bit`, the front's one accessor, so `model.py` consumes no
    # `dynamic_fraction` of its own. Its timing is MALI's: the FCT's masks are set once a step from
    # the mask `li_calculate_mask` writes before the RK loop (`fe_rk.F:318`, then the shared init at
    # `:333-342`), on the state the transport processes are handed, not the velocity solve's (an RK
    # stage's are the step start's, `ModelState.mask_thickness`).
    #
    # The shelf melt under a grounded face melt zeroes the grounded-floating fringe
    # (`melt.grounded_fringe_excluded`, `mpas_li_iceshelf_melt.F:565-575`), which reads MALI's
    # dynamic bit. Its timing is MALI's, read off MALI's own run rather than inferred: the mask at
    # the melt's state, after the step's face melt, is MALI's raw melt active set at every cell of
    # every step of its fixture
    # (`test_vs_mali.py::test_the_shelf_melt_under_a_grounded_face_melt_is_MALIs_on_its_fixture`),
    # and the mask at the step's start is not.
    #
    # The free-component census (`free_components.free_fe_components`) is the velocity solve's
    # own: its one caller is the FO grid's construction (`assembly.fo_grid_at_state`), which takes
    # the census's cells out of the solve, so it reads the mask the solve reads, on the solve's
    # state.
    declared = {
        "parameterizations/free_components.py": ["MASK_DYNAMIC_ICE"],
        "parameterizations/front_geometry.py": ["dynamic_fraction"],
        "parameterizations/melt.py": ["MASK_DYNAMIC_ICE"],
    }

    physics = []
    for rel in ("conservation", "parameterizations", "forcing"):
        physics.extend(sorted((src / rel).rglob("*.py")))
    physics.append(src / "model.py")
    offenders, checked, seen_declared = [], [], {}
    for path in physics:
        if path in (definer, register) or path.name == "__init__.py":
            continue
        rel_path = path.relative_to(src).as_posix()
        checked.append(rel_path)
        hits = _code_refs(path)
        if not hits:
            continue
        if declared.get(rel_path) == hits:
            seen_declared[rel_path] = hits
            continue
        offenders.append((rel_path, hits))
    # The declaration is asserted to still bind: a declared consumer that stopped
    # consuming leaves a stale licence behind, which is how an exclusion widens.
    assert seen_declared == declared, (
        f"the declared dynamic-mask consumers {sorted(declared)} no longer read it "
        f"as declared (found {seen_declared}) — drop the declaration rather than "
        "leaving a licence nothing uses"
    )

    print(f"\ndynamic-mask consumer scan: {len(checked)} physics modules, {len(offenders)} read it")
    # Coverage: an empty scan would pass vacuously, so at least eight modules are scanned.
    assert len(checked) >= 8, (
        f"only {len(checked)} physics modules scanned — the layer directories moved, so "
        "this row can no longer see its target"
    )
    assert not offenders, (
        "these physics modules read the dynamic-ice mask, which the composed stack audit and the "
        "mesh-as-state decision both assumed nothing did: "
        f"{offenders}. MALI recomputes that mask TWICE per step, so a physics consumer "
        "reopens the timing question (the second-solver justification) — place the "
        "consumer explicitly or route through the zeroed velocity as conservation/ does."
    )


def _dynamic_mask_reader(register: "pathlib.Path") -> "Callable[[Path], list[str]]":
    """Assert the register is inert to the dynamic-ice mask, and return the code-reference reader.

    Args:
        register: The register's module, `parameterizations/thresholds.py`.

    Returns:
        ``_code_refs``.
    """
    if register.exists():
        reg_tree = ast.parse(register.read_text())
        reg_imports = [
            n
            for n in ast.walk(reg_tree)
            if isinstance(n, (ast.Import, ast.ImportFrom))
            and "jaxmali" in (getattr(n, "module", None) or "") + " ".join(a.name for a in n.names)
        ]
        assert not reg_imports, (
            "parameterizations/thresholds.py now IMPORTS from jaxmali, so it is no "
            "longer a pure declaration table and its exclusion from the dynamic-mask "
            "consumer scan is no longer earned — either drop the import or stop "
            "excluding the file"
        )
        in_strings = sum(
            1
            for n in ast.walk(reg_tree)
            if isinstance(n, ast.Constant)
            and isinstance(n.value, str)
            and ("MASK_DYNAMIC_ICE" in n.value or "mali_masks" in n.value)
        )
        code_hits = [
            n.id
            for n in ast.walk(reg_tree)
            if isinstance(n, ast.Name) and n.id in ("MASK_DYNAMIC_ICE", "mali_masks")
        ] + [
            n.attr
            for n in ast.walk(reg_tree)
            if isinstance(n, ast.Attribute) and n.attr in ("MASK_DYNAMIC_ICE", "mali_masks")
        ]
        assert in_strings > 0 and not code_hits, (
            f"the register's mask references are not documentation-only: {code_hits} "
            f"appear as CODE ({in_strings} string mentions). It is being excluded from "
            "the consumer scan on the strength of being inert"
        )

    # ---- the scan is AST-based: code references, not mentions ---------------
    # A substring scan fires on a token appearing in a COMMENT (a gate that fires on prose is a gate
    # people switch off), and a row that cannot distinguish a read from a mention has to be edited
    # every time someone explains the rule, and it gets relaxed rather than fixed. Code references
    # only, exactly as the register's own inertness check above.
    #
    # The token set includes `extent.dynamic_fraction`, which is `MASK_DYNAMIC_ICE`'s two-stage rule
    # as a function: a physics module calling it is reading the mask however the symbol is spelled.
    # It makes one consumer appear, `parameterizations/front.py`, and that consumer is DECLARED
    # below rather than excluded.
    tokens = ("MASK_DYNAMIC_ICE", "mali_masks", "dynamic_fraction")

    def _code_refs(path: "pathlib.Path") -> list[str]:
        tree = ast.parse(path.read_text())
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                names |= {a.asname or a.name for a in n.names}
        return sorted(t for t in tokens if t in names)

    return _code_refs


def check_every_threshold_declares_a_form() -> None:
    """Check each threshold's form, rank and instrument, and the controls on both directions."""
    import dataclasses
    import re

    import pytest

    from jaxmali.parameterizations import thresholds as th

    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def check(decls: tuple, ranks: frozenset[int]) -> None:
        """The whole contract, factored out so the negative controls can drive it.

        Args:
            decls: The register's threshold rows.
            ranks: The survey ranks a row may take.
        """
        seen_ranks = set()
        for t in decls:
            assert t.form in th.FORMS or t.form == th.UNCLASSIFIED, (
                f"{t.name} declares form {t.form!r}, which the table does not define. "
                f"Known forms: {th.FORMS} (or {th.UNCLASSIFIED!r}). An invented form "
                "gets no instrument assigned and the row silently owes nothing"
            )
            # (2) + (6): the instrument follows from the form.
            if t.form == th.UNCLASSIFIED:
                assert t.trigger, (
                    f"{t.name} is UNCLASSIFIED and states no trigger. An unclassified "
                    "row's FIRST DELIVERABLE is the classification, and it has to say so"
                )
                assert "CLASSIFY" in t.trigger.upper(), (
                    f"{t.name} is UNCLASSIFIED but its trigger does not name the "
                    f"classification as the deliverable: {t.trigger[:80]!r}"
                )
            else:
                assert t.instrument == th.FORM_INSTRUMENT[t.form], (
                    f"{t.name}'s instrument does not match the one its form owes"
                )
                # (3) the entailment
                assert t.fo_must_reproduce is th.FORM_FO_MUST_REPRODUCE[t.form], (
                    f"{t.name}: 'must FO reproduce it' is ENTAILED by the form "
                    f"({t.form}), and the entailment is broken"
                )
            # (5) a gateless row must have a trigger
            if not t.gates:
                assert t.trigger, (
                    f"{t.name} carries NO GATE and NO TRIGGER — that is a row that "
                    "owes work with nothing that could ever make it fail. A blindness "
                    "row without a coherent-step gate must state what would trigger one"
                )
            # (7) the gates exist on disk
            for g in t.gates:
                assert os.path.exists(os.path.join(repo, g)), (
                    f"{t.name} names gate {g!r}, which does not exist — a rename has "
                    "orphaned this declaration"
                )
            # (8) the discriminator, run on the declared answers
            if t.form == "blindness":
                verdict = th.screen(t.grad_path, t.a_live_gate_can_cross, t.crossing)
                assert verdict.startswith("blindness"), (
                    f"{t.name} declares BLINDNESS but its three diagnostic answers "
                    f"({t.grad_path!r}, live-gate-can-cross={t.a_live_gate_can_cross}, "
                    f"{t.crossing!r}) screen as {verdict!r}. The row 2 is the "
                    "confirmation, but the screen must not contradict the class"
                )
                if verdict == "blindness/trigger-only":
                    assert t.trigger, (
                        f"{t.name}'s crossing is EVENT-SPARSE, which makes it a trigger "
                        "rather than a gate — so it must state the trigger"
                    )
            if t.survey_rank is not None:
                assert t.survey_rank in ranks, (
                    f"{t.name} claims rank {t.survey_rank}, which is not in the "
                    f"survey {sorted(ranks)}"
                )
                seen_ranks.add(t.survey_rank)
        missing = sorted(ranks - seen_ranks)
        assert not missing, (
            f"survey rank(s) {missing} carry NO declaration. Every ranked threshold "
            "must declare a form and an instrument, or it is silently unclassified — "
            "which is exactly the state this row exists to make impossible"
        )

    check(th.THRESHOLDS, th.SURVEY_RANKS)

    # ---- the taxonomy is not vacuous: all four forms are exercised -----------
    forms_used = {t.form for t in th.THRESHOLDS}
    for f in th.FORMS:
        assert f in forms_used, (
            f"form {f!r} is defined and never declared, so the test cannot fail on it. "
            "A table carrying only the blindness ranks would not exercise the taxonomy "
            "it exists to enforce"
        )

    # ---- negative control 1: delete a declaration -> rank coverage must fire --
    victim = next(t for t in th.THRESHOLDS if t.survey_rank == 4)
    nc1 = tuple(t for t in th.THRESHOLDS if t is not victim)
    assert len(nc1) == len(th.THRESHOLDS) - 1 and all(t.survey_rank != 4 for t in nc1), (
        "NC1 did not APPLY: rank 4 is still declared after the deletion"
    )
    with pytest.raises(AssertionError, match="carry NO declaration"):
        check(nc1, th.SURVEY_RANKS)

    # ---- negative control 2: an undefined form -> the form assert must fire ---
    nc2_row = dataclasses.replace(th.THRESHOLDS[0], form="staircase")
    assert nc2_row.form not in th.FORMS and nc2_row.form != th.UNCLASSIFIED, (
        "NC2 did not APPLY: 'staircase' is apparently a defined form, so the "
        "injection cannot fire — pick a value the table really does not define"
    )
    with pytest.raises(AssertionError, match="which the table does not define"):
        check((nc2_row,) + th.THRESHOLDS[1:], th.SURVEY_RANKS)

    # ---- (c) docs/variants.md's threshold-FORMS block is populated from this table ---
    # The two records cannot diverge because the doc block (`docs/variants.md`) is parsed and
    # compared, not read. A row added here without its doc row (or vice versa) fails.
    plan = open(os.path.join(repo, "docs", "variants.md")).read()
    marker = "<!-- THRESHOLD-FORMS:"
    assert marker in plan, (
        "docs/variants.md carries no THRESHOLD-FORMS block, so the open "
        "rows have no form column and the classification lives in only one place"
    )
    block = plan.split(marker, 1)[1].split("<!-- /THRESHOLD-FORMS -->", 1)[0]
    doc_rows = dict(re.findall(r"^\|\s*`([a-z0-9_]+)`\s*\|\s*([a-z-]+)\s*\|", block, re.M))
    declared = {t.name: t.form for t in th.open_rows()}
    mismatch = {
        k: (doc_rows[k], declared[k])
        for k in set(doc_rows) & set(declared)
        if doc_rows[k] != declared[k]
    }
    assert doc_rows == declared, (
        "docs/variants.md's THRESHOLD-FORMS block and parameterizations/thresholds.py DISAGREE.\n"
        f"  only in the doc: {sorted(set(doc_rows) - set(declared))}\n"
        f"  only in the table: {sorted(set(declared) - set(doc_rows))}\n"
        f"  form mismatches: {mismatch}\n"
        "The doc's column is POPULATED FROM the table precisely so the two cannot "
        "drift; fix whichever is wrong, in the same commit"
    )
    print(
        f"\nthreshold register: {len(th.THRESHOLDS)} declarations "
        f"({len(th.open_rows())} open), forms "
        + ", ".join(f"{f}={sum(1 for t in th.THRESHOLDS if t.form == f)}" for f in th.FORMS)
        + f", unclassified={sum(1 for t in th.THRESHOLDS if t.form == th.UNCLASSIFIED)}; "
        f"ranks covered {sorted({t.survey_rank for t in th.THRESHOLDS if t.survey_rank})}"
    )


def check_every_grad_inert_disposition() -> None:
    """Check each gradient-inert disposition cites a declared threshold, with two controls."""
    import pytest

    from jaxmali.parameterizations import thresholds as th

    repo = pathlib.Path(__file__).resolve().parents[2]
    src = (repo / "tests" / "benchmarks" / "test_fo_assembly.py").read_text(encoding="utf-8")

    # The `_GRAD_INERT` literal only. `_GRAD_LIVE` terms are LIVE and owe no
    # threshold declaration — a live path is not a threshold disposition.
    assert "_GRAD_INERT = {" in src, (
        "test_fo_assembly.py no longer defines _GRAD_INERT — a rename has orphaned "
        "this row, which is the failure mode clause (7) of the register's parsing "
        "gate exists for"
    )
    body = src.split("_GRAD_INERT = {", 1)[1].split("\n}\n", 1)[0]

    # Entry keys are the top-level quoted strings at the dict's own indentation.
    entries = re.findall(r'^    "([^"]+)": \(\n(.*?)^    \),$', body, re.M | re.S)
    assert entries, "parsed no _GRAD_INERT entries — the regex has drifted from the literal"

    def check(parsed: list) -> None:
        """The contract, factored out so the negative controls can drive it.

        Args:
            parsed: Each disposition as ``(name, text)``.

        Raises:
            AssertionError: A disposition cites no declared threshold.
        """
        for name, text in parsed:
            cited = re.findall(r"thresholds\.py:([a-z0-9_]+)", text)
            assert cited, (
                f"_GRAD_INERT[{name!r}] states a gradient-inert disposition and names "
                "NO declaration it is a disposition OF. Every inert term is inert "
                "BECAUSE OF a threshold; cite it as "
                "'parameterizations/thresholds.py:<declared_name>'. This is the hole "
                "the lateral sideset fell through: absent from the register, its "
                "disposition could say anything and nothing compared it"
            )
            for dn in cited:
                try:
                    t = th.by_name(dn)
                except KeyError:
                    raise AssertionError(
                        f"_GRAD_INERT[{name!r}] cites thresholds.py:{dn}, which is not "
                        "declared. A dangling citation is worse than none — it reads as "
                        "a checked cross-reference"
                    ) from None
                # An inert disposition citing a LIVE-path threshold is a
                # mis-citation, and the taxonomy already holds the answer.
                assert t.grad_path in ("zero", "branch-only"), (
                    f"_GRAD_INERT[{name!r}] cites {dn}, whose declared grad_path is "
                    f"{t.grad_path!r}. A term is not inert because a table says so — "
                    "it is inert because the path is destroyed"
                )

    check(entries)

    # ---- NC1: an entry with no citation -> the naming assert must fire --------
    nc1 = entries + [("a new inert term", '"probe", "receipt", "no variant yet"')]
    assert not re.search(r"thresholds\.py:", nc1[-1][1]), (
        "NC1 did not APPLY: the injected entry already carries a citation, so the "
        "naming assert cannot fire"
    )
    with pytest.raises(AssertionError, match="names NO declaration"):
        check(nc1)

    # ---- NC2: a citation that does not resolve -> resolution must fire --------
    nc2 = [("bogus", "Declared: parameterizations/thresholds.py:no_such_threshold")]
    with pytest.raises(KeyError):
        th.by_name("no_such_threshold")  # the injection lands only if it is undeclared
    with pytest.raises(AssertionError, match="which is not declared"):
        check(nc2)

    print(
        f"\n_GRAD_INERT dispositions: {len(entries)} entries, all citing declared "
        "thresholds with a destroyed path — "
        + "; ".join(
            f"{n} -> {','.join(re.findall(r'thresholds[.]py:([a-z0-9_]+)', t))}" for n, t in entries
        )
    )


def closed_row_check() -> "Callable[[tuple], None]":
    """Assert the register's closed rows name admissible gates; return that check.

    Returns:
        ``check``.
    """
    from jaxmali.parameterizations import thresholds as th

    repo = pathlib.Path(__file__).resolve().parents[2]

    def check(rows: tuple) -> None:
        """Assert each closed row's gate kind is defined and admissible for its form.

        Args:
            rows: The register's threshold rows.
        """
        closed_kinds = 0
        for t in rows:
            if t.closing is not None:
                kind, gate = t.closing
                assert kind in th.GATE_KINDS, f"{t.name}: undefined gate kind {kind!r}"
                admissible = th.FORM_ADMISSIBLE_GATE_KINDS.get(t.form, ())
                bad = th.FORM_INADMISSIBLE_GATE_KINDS.get(t.form, {})
                assert kind not in bad, (
                    f"{t.name} ({t.form}) claims to be CLOSED by a {kind!r} gate, "
                    f"which is INADMISSIBLE for that form: {bad[kind]}"
                )
                assert kind in admissible, (
                    f"{t.name} ({t.form}) claims a {kind!r} closing gate; the only "
                    f"admissible kinds for that form are {admissible}"
                )
                assert gate in t.gates, (
                    f"{t.name}: closing gate {gate!r} is not among its declared gates "
                    f"{t.gates} — a closing citation nobody can follow"
                )
                assert (repo / gate).exists(), f"{t.name}: closing gate {gate} does not exist"
                if kind == "materiality_bound":
                    assert "band written BEFORE" in t.status, (
                        f"{t.name}: a materiality bound is admissible only with a "
                        "PRE-REGISTERED band, and the status does not say the band was "
                        "written before the measurement"
                    )
                # (6) the status string, not just the tuple. Case-insensitive: the record shouts its
                # instrument names ("the coherent-step arm"), and a lint that missed those would be
                # a lint on capitalisation.
                #
                # Deliberately blunt, and the failure mode is chosen: prose that names an
                # inadmissible instrument in order to say "not this one" trips it. That is a false
                # alarm, fixed by rewording, and it is the chosen direction: an
                # instrument tuned to false alarms rather than false passes. Do not soften it into a
                # parser.
                low = t.status.lower()
                for bad_kind in bad:
                    for marker in th.GATE_KIND_STATUS_MARKERS.get(bad_kind, ()):
                        assert marker.lower() not in low, (
                            f"{t.name} ({t.form}) is closed by a {kind!r} gate, but its "
                            f"STATUS advertises a {bad_kind!r} number ({marker!r}). "
                            f"{bad[bad_kind]} A closing tuple nobody reads does not "
                            "protect a number everybody quotes"
                        )
                good_markers = th.GATE_KIND_STATUS_MARKERS.get(kind, ())
                assert any(m.lower() in low for m in good_markers), (
                    f"{t.name} ({t.form}) is closed by a {kind!r} gate and its status "
                    f"cites no {kind!r} number — none of {good_markers} appears. The "
                    "status is what gets quoted; it has to carry the admissible number"
                )
                closed_kinds += 1
            elif t.status.startswith("CLOSED"):
                assert "by deprecation" in t.status or "DECLARED REFUSAL" in t.status, (
                    f"{t.name}: status says CLOSED but no closing gate is named and no "
                    "exemption is stated (closed by deprecation / a declared refusal)"
                )
            if t.milestone is None:
                assert t.trigger is not None or t.status.startswith(("CLOSED", "DECLARED")), (
                    f"{t.name}: owns no milestone, carries no trigger and is not closed — "
                    "that is exactly the shape that let the carried list grow"
                )
        # Coverage asserted, not reported: a check that found no closing gates
        # would pass while proving nothing.
        assert closed_kinds >= 4, f"only {closed_kinds} rows declare a closing gate"

    check(th.THRESHOLDS)
    return check


GATE_TREES = (
    "parameterizations",
    "conservation",
    "forcing",
    "mesh/operators.py",
    "model.py",
    "core/controls.py",
)


_GATE_OWNER_CLASSES = {
    "threshold": "resolves to a thresholds.THRESHOLDS declaration by name",
    "ramp": "resolves to a thresholds.RAMP_SITES call site by enclosing function",
    "domain": (
        "the DOMAIN BOUNDARY — `h > 0` (is there ice), `bed < sea_level` (is "
        "there ocean). No far side, so no sub-cell contour position exists to "
        "represent and nothing is owed. Stated at floating_fraction, "
        "front_fractions and projection_width independently"
    ),
    "guard": (
        "a GUARDED DENOMINATOR or a compact-support limit guard — the where-NaN register "
        "owns these; the comparison exists to keep a cotangent finite"
    ),
    "algebra": (
        "the smooth combining algebra (OR -> max, AND -> multiply) on fractions "
        "that are ALREADY smooth. Selects among values; introduces no threshold"
    ),
    "topology": "an index range, a pad slot, a count, or a static-mesh containment test",
    "numerics": "a tolerance, a solver control, or a physical-constant switch",
}


GATE_SITES = {
    ("conservation/energy.py", "column"): (1, "threshold:pressure_melting_point_basal_switch"),
    # the new ice's tracer under the step rules — the accumulation's denominator guard (twice: the
    # select and its safe divisor), where no interval of the step accumulates
    ("conservation/energy.py", "accumulation_weighted_air_temperature"): (2, "guard"),
    # the film update is MALI's own arithmetic (its exhaustion predicate,
    # `mpas_li_thermal.F:2847-2853`), and the `== 0` back-off predicate reads the film it produces.
    # The `prod == prod` select that materialises the product is a NaN-shaped identity, not a gate
    # on a field.
    ("conservation/energy.py", "vertical_temperature_solve"): (
        1,
        "threshold:pressure_melting_point_basal_switch",
    ),
    ("conservation/energy.py", "_basal_free_melt"): (
        1,
        "threshold:pressure_melting_point_basal_switch",
    ),
    ("conservation/energy.py", "_basal_melt_and_film"): (
        1,
        "threshold:pressure_melting_point_basal_switch",
    ),
    ("conservation/energy.py", "_limit_basal_temperature"): (
        2,
        "threshold:pressure_melting_point_basal_switch",
    ),
    # the accumulation blend is in the nested `accrete` (its `acc > 0` is MALI's own
    # `if (sfcMassBalApplied > 0)` branch, applied to the top layer before the basal term rather
    # than after both ablations), leaving the emptied-layer gate on the body.
    ("conservation/mass.py", "apply_mass_balance_layers"): (1, "domain"),
    # the blend's `new > 0`, the sign of the new layer, is a domain gate (a layer at or below zero
    # overlaps nothing in MALI's remap, `:2057`) and the declared variant
    # `negative_layer_rule = mali_loop`'s; the default's own `acc > 0` stands beside it
    ("conservation/mass.py", "accrete"): (3, "domain"),
    # the drained melt's mask: MALI's `thickness > config_thermal_thickness` after the stage's
    # advection (`mpas_li_advection.F:593-602`), at production's and the Antarctic case's 0 the
    # domain test (is there ice after the transport)
    ("conservation/mass.py", "basal_mass_balance_after_advection"): (1, "domain"),
    # crevasse-depth calving. MPAS's reconstruction coefficients (host numpy at init): the boundary
    # edges' normals (a missing cell) and the elimination's pivot; MALI's gradient on cells across a
    # missing neighbour; the grid reader's missing index; the law's activity floors, MALI's own
    # divide-by-zero guards (`mpas_li_calving.F:4214-4217`); the threshold's marine bed and damage
    # (`:4405-4416`)
    ("mesh/operators.py", "_edge_normals"): (2, "topology"),
    ("mesh/operators.py", "_pivot_order"): (1, "numerics"),
    ("mesh/operators.py", "cell_gradient"): (1, "topology"),
    ("parameterizations/damage.py", "crevasse_grid_from_grid"): (2, "topology"),
    ("parameterizations/damage.py", "_crevasse_inputs"): (3, "guard"),
    # MALI's damage bounds (li_calculate_damage's floors and cap, the preserve threshold; the
    # finalize's), on a field nothing reads back, and the grounding-line mean's count guard (twice:
    # the safe divisor and the select)
    ("parameterizations/damage.py", "calculate_damage"): (4, "numerics"),
    ("parameterizations/damage.py", "finalize_damage"): (5, "numerics"),
    ("parameterizations/damage.py", "_gl_damage_rule"): (2, "guard"),
    ("parameterizations/damage.py", "damage_threshold_calving"): (
        2,
        "threshold:crevasse_damage_threshold",
    ),
    # MALI's ablation loop on a column holding a negative layer: the layer's sign (which columns
    # take the loop), the demand's sign (MALI's `if (ablation > 0)`), and the loop's own reached /
    # melted-whole tests (`mpas_li_advection.F:1004-1015`). Every one is decided only outside the
    # physical domain (a negative layer), where there is no far side to represent. The fifth is the
    # default's `col < 0` selector: MALI's ablation loop on a column whose layers are all positive,
    # the closed form on one holding a negative layer, decided only outside the physical domain like
    # the four above
    ("conservation/mass.py", "eat"): (5, "domain"),
    # the grid's own lateral Dirichlet set, a static mask no state crosses
    ("conservation/mass.py", "dirichlet_cells_from_grid"): (1, "threshold:cell_lateral_dirichlet"),
    # Factored out of `process` for its second consumer, the temperature step. Same classification
    # it carried inline: MALI's SMB applicability set (ice-free ocean / bare land), not a threshold
    # on a physical magnitude.
    ("conservation/mass.py", "masked_surface_source"): (3, "domain"),
    # `process`'s two are in `stage` (the transport and source update one RK stage applies), with
    # the sources formed once a step in `sources`
    ("conservation/mass.py", "stage"): (2, "domain"),
    # The flotation-CROSSING step limit (`dt_limit = "flotation_crossing"`, off by default): six
    # gates that decide a step length — the flotation side (MALI's law), the tendency's sign toward
    # the switch (twice), the dynamic threshold, the marine-bed domain and the one-second quantum.
    # The gated value is the time step, a solver control, so they sit under the step limit's own
    # declared form
    ("conservation/mass.py", "step_limit_s"): (6, "threshold:flotation_crossing_step_limit"),
    ("conservation/transport.py", "advect_layers"): (1, "domain"),
    # MALI's SSP combination takes the stage's temperature where the combined layer is empty
    # (`fe_rk.F:457`, `if (layerThickness(k,iCell) > 0)`): ice presence, no far side
    ("conservation/transport.py", "ssp_combine"): (1, "domain"),
    ("conservation/transport.py", "advective_cfl_max_dt"): (1, "guard"),
    # the entry that set the bound — the same guarded quotient as the bound's
    ("conservation/transport.py", "advective_cfl_limiting_edge"): (1, "guard"),
    ("conservation/transport.py", "vertical_remap"): (3, "domain"),
    ("conservation/transport.py", "_remap_input_interfaces"): (1, "domain"),
    # the provisional thickness's `> eps` (MALI's own, the tracer zeroed below it, as
    # `advect_layers`' emptied layer) and the edge flux's `dvEdge > 0` denominator guard; the
    # coefficient setup's index bounds; the elimination's pivot choice
    ("conservation/transport.py", "_fct_edge_flux"): (1, "domain"),
    ("conservation/transport.py", "_fct_inverse_provisional_thickness"): (1, "domain"),
    ("conservation/transport.py", "fct_geometry"): (2, "topology"),
    ("conservation/transport.py", "_fct_edge_frames"): (1, "topology"),
    ("conservation/transport.py", "_fct_index_arrays"): (1, "topology"),
    ("conservation/transport.py", "_fct_mesh_edges"): (2, "topology"),
    ("conservation/transport.py", "_fct_stencil_cells"): (1, "topology"),
    ("conservation/transport.py", "_fct_stencil_coefficients"): (2, "topology"),
    ("conservation/transport.py", "_fct_stencil_sums"): (1, "topology"),
    ("conservation/transport.py", "_elgs"): (1, "numerics"),
    ("core/controls.py", "surface_anchored_thickness"): (
        1,
        "threshold:cell_dynamic_thickness_mask",
    ),
    # The forcing-stream rule, on the time axis alone — the alarm grid's span filter (a host index
    # range over a static grid) and `crossed`, whether a step holds a grid point (a count comparison
    # of two `searchsorted`s); neither reads a physical field
    ("forcing/streams.py", "alarm_grid"): (2, "topology"),
    ("forcing/streams.py", "crossed"): (1, "topology"),
    # the window mean, factored into the grid's intervals (its instants after the start) and a
    # step's shares of them (a step inside one interval selects its record, the span's guard); the
    # three step rules share the kernel
    ("forcing/streams.py", "_intervals"): (1, "threshold:smb_step_window"),
    # whether the step reaches past its block of intervals, the host's refusal (`RecordSource.host`)
    # — it decides whether the read is REFUSED, never a value (`intervals`' body is the module's
    # `_intervals`, which `step_blocks` also reads)
    ("forcing/streams.py", "block_parts"): (1, "guard"),
    ("forcing/streams.py", "interval_shares"): (2, "threshold:smb_step_window"),
    ("mesh/operators.py", "barycentric_vertex_weights"): (2, "topology"),
    ("mesh/operators.py", "_vertex_cells"): (1, "topology"),
    ("mesh/operators.py", "flood_fill_hop_bound"): (4, "topology"),
    # the halo derivation's jaxpr walk (`rule`: the mesh axis's index after a reduction or a squeeze
    # drops the axes before it, trace-time integers) and the stencil's ghost rows (`ring > 0` on the
    # static mesh)
    ("mesh/operators.py", "halo_stencil"): (1, "topology"),
    ("mesh/operators.py", "_axis_moved"): (1, "topology"),
    ("mesh/operators.py", "_axis_rule"): (1, "topology"),
    ("mesh/operators.py", "neighbor_any"): (1, "algebra"),
    ("mesh/operators.py", "neighbor_at_least_two"): (2, "algebra"),
    ("mesh/operators.py", "upwind_to_edge"): (1, "numerics"),
    # MALI's tracer edge value, the velocity's sign as upwind_to_edge's
    ("mesh/operators.py", "sign_trick_to_edge"): (1, "numerics"),
    ("mesh/operators.py", "wachspress_cell_weights"): (1, "topology"),
    ("model.py", "_preflight_adaptive"): (1, "threshold:adaptive_dt_whole_second_floor"),
    # The prescribed mode. A guard, not a physics gate: every comparison in it decides whether to
    # raise on a schedule handed in from outside (positivity, MALI's min-step hard error,
    # forcing-interval closure, a calendar force grid's instants inside the schedule's span) and
    # none of them selects a value the model then uses. Same class as `advective_cfl_max_dt`.
    ("model.py", "_preflight_prescribed"): (3, "guard"),
    # MALI's fixed-dt CFL abort read on a concrete record — `dt > bound`, a guard: it names the
    # steps a held schedule took above their own bound, and selects no value
    ("model.py", "cfl_violations"): (1, "guard"),
    # The one-scan conversion's post-flight, the same class as its sibling above and for the same
    # reason: its counted gate, the interval-closure test, decides whether to raise on the realised
    # schedule (MALI's min-step hard error, a live step that collapsed, a forcing interval that did
    # not close inside the compiled capacity, the abort's stopped intervals excused) and selects no
    # value the model then uses. It is one copy, which the driver's traced reading shares.
    ("model.py", "unclosed_intervals"): (1, "guard"),
    # The capacity padding's liveness test, `t_s < target_s - 0.5`. It is a domain gate on the time
    # axis, not a physical threshold: it asks whether this slot lies inside the forcing interval
    # that is still open. The 0.5 s is half MALI's own dt quantum, so the comparison is exact in the
    # only arithmetic the clock uses — `adaptive_dt` returns whole seconds, so `t_s` is either on
    # the boundary or a whole second short of it, never between. No value PATH: the false branch is
    # the identity on the carry, which is what `test_the_capacity_padding_is_bitwise_inert` measures
    # at 0.000e+00. The second, `dt_s > cfl_s`, is MALI's fixed-dt abort's stop — carried only under
    # the abort, it makes the slots after a violating step dead on a walk the gate then refuses, so
    # no value it selects reaches a consumer: a guard on the same time axis
    ("model.py", "slot"): (2, "domain"),
    # The production forward's chunk loop (`_forward_unbounded`), on the same time axis.
    # `chunk_open` asks whether the interval is still open (the slot's own 0.5 s test, the
    # interval's clock against its target); `chunk`'s halt ends the loop on MALI's min-step hard
    # error and on a zero-length live step, walks the post-flight then refuses. No value PATH: a
    # chunk run on a closed interval is all dead slots, the identity
    ("model.py", "chunk_open"): (1, "domain"),
    ("model.py", "chunk"): (2, "domain"),
    ("parameterizations/extent.py", "_demotion_test"): (
        5,
        "threshold:cell_dynamic_thickness_mask",
    ),
    # the traced demotion's pad-excluded neighbour bound, and its three neighbour reductions
    ("parameterizations/extent.py", "demotion_fraction"): (1, "ramp:demotion_fraction"),
    ("parameterizations/extent.py", "_margin_reductions"): (3, "ramp:demotion_fraction"),
    # MALI's `j = 1..nEdgesOnCell(i)` loop bound, the traced mask readers' one spelling of it
    ("parameterizations/extent.py", "slots"): (1, "topology"),
    # The fed-tip rule's traced fixed point: in its loop body MALI's own 0.95 demotion test against
    # the thinnest dynamic neighbour (the threshold `mali_masks` registers, re-referenced, not a new
    # one); its neighbour loop's index bound is `slots`'
    ("parameterizations/extent.py", "_promote"): (1, "threshold:cell_dynamic_thickness_mask"),
    ("parameterizations/extent.py", "_flotation_ramp"): (2, "guard"),
    # the hinge search's quotient — a node whose link is disconnected (`N − E ≥ 2`, integer counts
    # on MPAS's fans) is a cut candidate; the pieces are the dfs's bitwise
    # (`test_the_QUOTIENT_hinge_search_is_the_DFS_bitwise_on_fragmented_hexagonal_masks`)
    ("parameterizations/free_components.py", "cut_candidates"): (1, "topology"),
    ("parameterizations/extent.py", "albany_grounded"): (
        1,
        "threshold:glp_sub_element_grounded_fraction",
    ),
    ("parameterizations/extent.py", "compact_ramp"): (2, "guard"),
    ("parameterizations/extent.py", "dynamic_fraction"): (1, "ramp:dynamic_fraction"),
    # the MPAS pad-slot index guard the edge, vertex and dynamic-margin fractions read, which is
    # topology and not physics
    ("parameterizations/extent.py", "_fraction_on"): (2, "topology"),
    # the extended column's thin floor, which the softmin variant shares
    ("parameterizations/extent.py", "_front_columns"): (
        1,
        "threshold:marine_extension_source_argmin",
    ),
    # the host branch's in-range filter on the padded selection's target indices (`tgt < n_cells`) —
    # the same drop rule the traced branch gets from JAX's scatter mode; an index bound, topology
    # not physics.
    ("parameterizations/extent.py", "_full_length_extension"): (1, "topology"),
    # the fed-tip rule's host fixed point — MALI's 0.95 test, its reference the thinnest dynamic ice
    # neighbour
    ("parameterizations/extent.py", "fed_tip_promoted"): (
        1,
        "threshold:cell_dynamic_thickness_mask",
    ),
    ("parameterizations/extent.py", "fem_geometry_selection"): (
        1,
        "threshold:marine_extension_source_argmin",
    ),
    ("parameterizations/extent.py", "floating_cells"): (
        1 + 1,
        "threshold:ismip6_bmb_active_set",
    ),
    ("parameterizations/extent.py", "floating_fraction"): (1, "domain"),
    # li_basal_friction's `H > 0` (is there ice); its flotation half is floating_cells' own site
    ("parameterizations/friction.py", "grounded_ice_friction_flux"): (1, "domain"),
    ("parameterizations/extent.py", "grounded_area_fraction"): (
        3,
        "threshold:area_fraction_second_order_kink",
    ),
    ("parameterizations/extent.py", "immersed_ratio"): (2, "guard"),
    # `mali_masks`' stages: the cell stage's ice, flotation and dynamic tests and its loop
    # bounds, the floating-margin demotion, and the vertex stage's full-vertex and MISMIP tests
    ("parameterizations/extent.py", "_mali_cell_mask"): (
        5,
        "threshold:cell_dynamic_thickness_mask",
    ),
    ("parameterizations/extent.py", "_mali_demotion"): (
        3,
        "threshold:cell_dynamic_thickness_mask",
    ),
    ("parameterizations/extent.py", "_mali_vertex_mask"): (1, "topology"),
    ("parameterizations/extent.py", "_mismip_vertices"): (1, "topology"),
    ("parameterizations/extent.py", "marine_extension_fraction"): (
        3,
        "ramp:marine_extension_fraction",
    ),
    ("parameterizations/extent.py", "marine_extension_map"): (
        3,
        "threshold:marine_extension_source_argmin",
    ),
    # the softmin variant's eligible slots, its derived width's valid slots, and its kernel's
    # degenerate-weight fallback
    ("parameterizations/extent.py", "_softmin_eligible"): (
        2,
        "ramp:marine_extension_softmin_fields",
    ),
    ("parameterizations/extent.py", "_softmin_width"): (1, "ramp:marine_extension_softmin_fields"),
    ("parameterizations/extent.py", "_normalised_weights"): (
        1,
        "ramp:marine_extension_softmin_fields",
    ),
    ("parameterizations/extent.py", "pad"): (1, "topology"),
    # MALI's post-solve cap: the speed test in its cell test (one executable when the law is called
    # eagerly); in its touched-edge branch a zero speed's square root and a zero denominator (guards
    # that keep a cotangent finite), the selection's slot bound; the overflow's chunks bound their
    # rank, their slots and whether they run
    ("parameterizations/velocity_cap.py", "_capped_cells"): (
        1,
        "threshold:limit_fast_ice_velocity_cap",
    ),
    ("parameterizations/velocity_cap.py", "_speed"): (1, "guard"),
    ("parameterizations/velocity_cap.py", "_touched_ratios"): (1, "guard"),
    ("parameterizations/velocity_cap.py", "_edge_factor"): (1, "guard"),
    ("parameterizations/velocity_cap.py", "_chunk"): (1, "guard"),
    ("parameterizations/velocity_cap.py", "_run"): (2, "guard"),
    ("parameterizations/extent.py", "uphill_margin_edges"): (
        2,
        "threshold:uphill_margin_edge_zeroing",
    ),
    ("parameterizations/extent.py", "uphill_margin_fraction"): (1, "topology"),
    ("parameterizations/front.py", "front_fractions"): (1, "domain"),
    ("parameterizations/front_geometry.py", "dynamic_bit"): (
        2,
        "threshold:cell_dynamic_thickness_mask",
    ),
    ("parameterizations/front.py", "front_masks"): (
        1,
        "threshold:flood_fill_berg_island_removal",
    ),
    ("parameterizations/front.py", "_islands_smooth"): (1, "domain"),
    # the islands' phase 2 iterates its phase-1 candidates in a `while_loop`, and `k < n_cand` is
    # the loop's counter against the candidate count
    ("parameterizations/front.py", "_phase2"): (1, "topology"),
    ("parameterizations/front.py", "calving_mask_process"): (1, "numerics"),
    # the fourth: the restore's calving velocity where it removes ice
    ("parameterizations/front.py", "process"): (4, "threshold:flood_fill_berg_island_removal"),
    # the island removal's cleanup: the ice its flood fill reaches from grounded ice
    ("parameterizations/front.py", "_stranded_cleanup"): (
        1,
        "threshold:flood_fill_berg_island_removal",
    ),
    # the face melt's depth average's base, `h > 0` and `lower < 0`
    ("parameterizations/front.py", "face_melt"): (2, "domain"),
    ("parameterizations/front.py", "restore_calving_front_process"): (1, "domain"),
    # MALI's front ablation (`li_apply_front_ablation_velocity`), by the step that holds each gate:
    # the marine test (domain), the mask family's tests and the stranded cells' counts and slot
    # order (topology), the cell length's and the counts' denominator guards (guard), and MALI's
    # own tolerance `ablationSmallThk` five times — the volume left to ablate and the round-off
    # clean-ups (`mpas_li_calving.F:3171`, `:3202-3207`) — which owns the steps that apply it
    ("parameterizations/front.py", "_ablation_neighbours"): (1, "domain"),
    ("parameterizations/front.py", "_ablation_velocity"): (3, "topology"),
    ("parameterizations/front.py", "_fill_stranded_cells"): (4, "topology"),
    ("parameterizations/front.py", "_margin_thickness_from_behind"): (1, "guard"),
    ("parameterizations/front.py", "_dynamic_edge_requirement"): (3, "guard"),
    ("parameterizations/front.py", "_take_distributed"): (3, "numerics"),
    ("parameterizations/front.py", "_distribute_leftover"): (4, "numerics"),
    ("parameterizations/front.py", "_remove_stranded_floating"): (1, "numerics"),
    ("parameterizations/front.py", "front_ablation"): (1, "numerics"),
    ("parameterizations/front.py", "shares"): (2, "guard"),  # the cascade's giver and its count
    ("parameterizations/front_geometry.py", "open_ocean"): (
        1,
        "domain",
    ),  # find_open_ocean's marine test
    ("parameterizations/front_geometry.py", "front_geometry"): (
        4,
        "topology",
    ),  # the grid's valid slots
    ("parameterizations/melt.py", "bmb"): (2, "domain"),
    ("parameterizations/melt.py", "connected_ocean_mask"): (
        4,
        "threshold:flood_fill_connected_ocean",
    ),
    # `ismip6_tf_at_draft`'s gates in the two stages `ismip6_basal_melt` calls directly: the active
    # set and the draft interpolation's, and the basin mean's `sum_a > 0`
    ("parameterizations/melt.py", "_ismip6_tf_draft_and_weight"): (
        4,
        "threshold:ismip6_bmb_active_set",
    ),
    # the draft interpolation's two moved, unchanged, into `tf_at_draft` (the jaxpr of the law
    # identical), which the run's writer also calls with numpy for MALI's TFdraft
    ("parameterizations/melt.py", "tf_at_draft"): (2, "threshold:ismip6_bmb_active_set"),
    ("parameterizations/melt.py", "_ismip6_basin_mean_table"): (
        1,
        "threshold:ismip6_bmb_active_set",
    ),
    ("parameterizations/melt.py", "mismip_basal_melt"): (4, "threshold:ismip6_bmb_active_set"),
    # the face melt's laws: the marine cells and the two powers' zero bases; the seafloor layer the
    # loop stops at and the marine cells (the runoff power's zero base is `runoff_factor`'s, its
    # inverse's `runoff_of_factor`'s)
    ("parameterizations/melt.py", "ismip6_face_melt_speed"): (2, "domain"),
    ("parameterizations/melt.py", "runoff_factor"): (1, "domain"),
    ("parameterizations/melt.py", "runoff_of_factor"): (1, "domain"),
    ("parameterizations/melt.py", "ismip6_tf_at_seafloor"): (2, "domain"),
    # the shelf melt's grounded-floating fringe under a grounded face melt
    # (`li_basal_melt_floating_ice`, `mpas_li_iceshelf_melt.F:565-575`): MALI's mask bits at the
    # melt's state, read through the zeroing select — the melt's active set
    ("parameterizations/melt.py", "grounded_fringe_excluded"): (
        1,
        "threshold:ismip6_bmb_active_set",
    ),
    ("parameterizations/rheology.py", "paterson_budd_flow_param"): (
        2,
        "threshold:paterson_budd_switch_temperature",
    ),
    ("parameterizations/rheology.py", "paterson_budd_flow_rate_albany"): (
        1,
        "threshold:paterson_budd_switch_temperature",
    ),
}


_ORDERINGS = (ast.Lt, ast.Gt, ast.LtE, ast.GtE)


def _guard_positions(tree: ast.AST) -> set:
    """The comparisons in a test position: `if`, `while`, `assert`, ternary, comprehension.

    A host branch on a traced array raises, so these are scalars by construction and cannot
    be field gates.

    Args:
        tree: A module.

    Returns:
        The ids of the comparison nodes in a test position.
    """
    out = set()
    for n in ast.walk(tree):
        tests = []
        if isinstance(n, (ast.If, ast.While, ast.Assert, ast.IfExp)):
            tests = [n.test]
        elif isinstance(n, ast.comprehension):
            tests = list(n.ifs)
        for t in tests:
            for s in ast.walk(t):
                out.add(id(s))
    return out


def gate_walk() -> dict:
    """The field comparisons in `src`, by module and innermost enclosing function.

    Returns:
        The comparisons' sources, by ``(module, function)``.
    """
    import collections

    found = collections.defaultdict(list)
    for path in sorted(PACKAGE_SRC.rglob("*.py")):
        rel = path.relative_to(PACKAGE_SRC).as_posix()
        if not any(rel == t or rel.startswith(t + "/") for t in GATE_TREES):
            continue
        tree = ast.parse(path.read_text())
        guarded = _guard_positions(tree)
        owner: dict[Any, Any] = {}
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for n in ast.walk(fn):
                # Innermost wins: a nested `process` inside a factory owns its
                # own gates, and the factory must not absorb them.
                if isinstance(n, ast.Compare) and (
                    id(n) not in owner or fn.lineno > owner[id(n)][1]
                ):
                    owner[id(n)] = (fn.name, fn.lineno)
        for n in ast.walk(tree):
            if (
                isinstance(n, ast.Compare)
                and any(isinstance(o, _ORDERINGS) for o in n.ops)
                and id(n) not in guarded
            ):
                found[(rel, owner.get(id(n), ("<module>", 0))[0])].append(ast.unparse(n))
    return dict(found)


def gate_check(register: dict, found: dict) -> None:
    """Assert the comparison survey against the register.

    Factored out so the negative control can call it with a register that has had a row
    removed.

    Args:
        register: The register's comparison sites.
        found: The comparisons the survey found, by ``(module, function)``.
    """
    from jaxmali.parameterizations import thresholds as th

    missing = sorted(k for k in found if k not in register)
    assert not missing, (
        "UNREGISTERED boolean gate on a physical field — the survey found a "
        f"gating function no register row owns: {missing}. Each owes a row in "
        f"GATE_SITES naming one of {sorted(_GATE_OWNER_CLASSES)}"
    )
    stale = sorted(k for k in register if k not in found)
    assert not stale, (
        f"register rows with no site in src/: {stale} — either the gate was "
        "removed (delete the row) or the function was renamed (rename it). A "
        "stale row is a survey that reports coverage it does not have"
    )
    for key, (count, owner) in sorted(register.items()):
        got = len(found[key])
        assert got == count, (
            f"{key[0]}:{key[1]} now has {got} boolean gates, registered {count}. A "
            "NEW gate inside an already-registered function is exactly what the "
            f"count exists to catch. The gates are: {found[key]}"
        )
        cls = owner.split(":", 1)[0]
        assert cls in _GATE_OWNER_CLASSES, f"{key}: unknown owner class {cls!r}"
        if cls == "threshold":
            name = owner.split(":", 1)[1]
            assert name in {t.name for t in th.THRESHOLDS}, (
                f"{key} claims threshold {name!r}, which is not declared in THRESHOLDS"
            )
        elif cls == "ramp":
            func = owner.split(":", 1)[1]
            assert func in {r.func for r in th.RAMP_SITES}, (
                f"{key} claims ramp site {func!r}, which is not in RAMP_SITES"
            )
