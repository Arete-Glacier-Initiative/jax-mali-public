"""The configuration's coverage checks that `test_config`'s rows call.

The supported-value census counts each value the reader supports as set by a staged namelist, driven
by a gate, inert by a verified guard, or exercised by neither. The readiness matrix holds that every
value production's namelist sets on the consumed surface is set by some staged fixture, and that the
run length's derived surface is exercised across its branches. The production checks state the
flags and modes production's namelist resolves to, and build the data the composer needs.
"""

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import pathlib
    from collections.abc import Callable
    from typing import Any

    import jax

    from jaxmali.core.config import Config
    from jaxmali.mesh.mesh import Mesh


def check_production_flags_and_modes(cfg: "Config", paths: list[str]) -> None:
    """The flags and first-order modes production's namelist resolves to, stated.

    The flags are asserted against the file, so a namelist change re-derives the expectation. The
    modes are a literal, not computed from `FO_MODES`, and the literal names every registered mode.

    Args:
        cfg: The configuration production's namelist parses to.
        paths: The production namelist's paths, the one read first.
    """
    import os

    # the flags this row believes production sets, asserted against the file so a namelist change
    # re-derives the expectation instead of passing stale
    assert cfg.smb_source == "file"
    assert cfg.basal_mass_bal_float == "ismip6"
    assert cfg.thermal_solver == "temperature" and cfg.thermal_calculate_bmb
    assert cfg.restore_calving_front and not cfg.restore_prevent_retreat
    assert cfg.remove_icebergs and cfg.remove_small_islands
    assert cfg.calving == "none" and not cfg.apply_calving_mask
    # both boundary fields come from file in production, so the composer must
    # demand them as data (the 'constant' branch builds them from the config)
    assert cfg.surface_air_temperature_source == "file"
    assert cfg.basal_heat_flux_source == "file"
    # The FO modes, stated: production carries no `namelist.jaxmali`, so the composed model runs the
    # shipped defaults, and the production configuration's FO physics is stated in the one row that
    # claims production readiness.
    #
    # the literal is deliberate, not computed from `FO_MODES`. Deriving the expectation from the
    # registry would make the row a tautology (if everything separating pass from fail is computed
    # by the code under test, the gate cannot fail); the key-set assert below is what keeps it from
    # going stale silently, and the literal is what makes a silent default change loud: dict
    # equality catches an added key as well as a moved default.
    from jaxmali.core.config import fo_modes_from_template
    from jaxmali.core.variants import FO_MODES

    prod_dir = os.path.dirname(paths[0])
    assert not os.path.exists(os.path.join(prod_dir, "namelist.jaxmali")), (
        "production now carries a namelist.jaxmali — this row's whole premise is "
        "that it does not, so the resolved modes below are no longer the defaults"
    )
    modes = fo_modes_from_template(prod_dir)
    assert modes == {
        "glp_smoothing": "cut",  # the exact integral is the default
        "dynamic_extent_smoothing": "none",  # the jump invariant
        "marine_extension_smoothing": "none",  # the scale-separated criterion
        "bmb_flotation_smoothing": "inherit",
        "lateral_front_smoothing": "none",  # split from dynamic_extent_smoothing
        "margin_membership_smoothing": "none",  # split from dynamic_extent_smoothing
        "front_maintenance_smoothing": "derived",
        "fed_tip_rule": "none",  # MALI's front rule; the variant is declared per case
        "free_component_rule": "none",  # MALI's rule; the free-component variant likewise
        "velocity_cap_rule": "limit_fast_ice",  # MALI's cap is the default
        # the arithmetic every MALI-run fixture compared; a run past the refusal declares
        "negative_layer_rule": "none",
        # MALI advects a Dirichlet cell's thickness; an inflow-edge case declares `held`
        "dirichlet_thickness_rule": "none",
        # MALI's step-end read of each recurring stream (production steps monthly); a fixed-step
        # case declares `window_mean`
        "smb_step_rule": "read",
        "sat_step_rule": "read",
        "runoff_step_rule": "read",
        "budget_closure_rule": "mali",
        # MALI's SSP-RK combination (production steps forward Euler)
        "rk_prev_rule": "before_face_melt",
    }, f"production's resolved FO modes moved: {modes} — re-derive this row's claim"
    # Coverage, asserted: the literal above must name every registered mode, or a
    # key added to `FO_MODES` with a default this row never saw would resolve
    # into the production model with nothing here to say so.
    assert set(modes) == set(FO_MODES), (
        f"FO_MODES keys {sorted(set(FO_MODES) - set(modes))} are unstated by this row"
    )
    # What A fidelity comparison RUNS is MALI's configuration, and saying so is the point of the row
    # rather than a caveat on it: a comparison against MALI's stream runs MALI's own hard rule in
    # every mode (a smoothing default there misses MALI's target cells). The modes above are the
    # shipped defaults a caller gets who asks for nothing; they are not what a MALI comparison runs.
    assert cfg.bmb_flotation_smoothing == "inherit"
    assert cfg.front_maintenance_smoothing == "derived"


def production_data(mesh: "Mesh") -> tuple[dict, dict]:
    """The data the composer needs for production's processes, as stubs on a synthetic mesh.

    Args:
        mesh: The synthetic planar mesh.

    Returns:
        The composer's keyword data, and the thermal data within it.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.mesh.synthetic import synthetic_mask_adjacency, uniform_flow_on_edges
    from jaxmali.solver.base import velocity_process

    n = mesh.n_cells
    bed = np.full(n, -50.0)
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 10.0, 0.0))

    def smb_fn(t: float) -> "jax.Array":
        return jnp.zeros(n)

    n_layers, n_olayers = 10, 3
    bmb_data = dict(
        tf_3d=np.full((n_olayers, n), 1.0),
        z_ocean=np.array([-30.0, -300.0, -700.0]),
        basin=np.zeros(n, dtype=np.int32),
        delta_t=np.zeros(1),
        gamma0=14500.0,
        offset=0.0,
        n_basins=1,
    )
    thermal = dict(
        surface_air_temperature=np.full(n, 263.15),
        basal_heat_flux=np.full(n, 0.05),
        layer_fractions=np.full(n_layers, 1.0 / n_layers),
        layer_velocity_fn=lambda m, s, c, t: jnp.zeros((n_layers, m.n_edges)),
    )
    data = dict(
        solver=vel,
        bed_topography=bed,
        smb_fn=smb_fn,
        bmb_data=bmb_data,
        initial_thickness=np.full(n, 100.0),
        thermal=thermal,
        # production turns both removals on, and their dynamic bit is `mali_masks`' two-stage rule,
        # whose demotion stage needs grid adjacency the `Mesh` pytree does not carry. It is a
        # required datum like `initial_thickness` and joins the row's refusal walk.
        mask_adjacency=synthetic_mask_adjacency(mesh),
    )
    return data, thermal


# ---------------------------------------------------------------------------
# the SUPPORTED-value census: "running the configurations we declare SUPPORTED".
#
# Per-option triage is enforced (untriaged raises, refused raises, ignored-with-reason passes) and
# several negative coverage claims are asserted; this row is the positive form, that a SUPPORTED
# value is actually exercised, and it characterizes the claim with a number.
#
# TWO ways A SUPPORTED value can be exercised, and conflating them would make the number
# meaningless:
#
#   (a) a staged namelist sets it — the only route for a MALI option, because the
#       value has to come from a real configuration;
#   (b) a gate drives it — the only route for our own options
#       (`config_glp_smoothing`, `config_dynamic_extent_smoothing`), which no MALI
#       namelist can contain because MALI has no such option.
#
# The census prints the values set by a namelist, those driven only by gates (the variant
# selectors), and those exercised by neither: the band this row records.
#
# the acceptance twin is the count reaching zero, and it un-skips on a computed count exactly as the
# bed acceptance does — by staging a fixture (compass carries 108 landice cases in-container) or by
# moving the value to ignored/refused with A reason. Both are legitimate; silence is not.
# ---------------------------------------------------------------------------

#: The unexercised set, measured not assumed, with what each one owes. A value
#: leaves this dict by being staged or re-triaged — never by being deleted from it.
_UNEXERCISED_VALUES: "dict[tuple[str, str], str]" = {
    # Values the reader'S own constraint table records as inert under a value-constrained master (or
    # structurally file-governed) owe no staging: a choice settleable by reading is not a choice.
    # They sit in `_INERT_VALUES` below, each with a verified guard, the second legitimate exit
    # ("move to ignored/refused with A reason"). The variant selectors' values are driven by gates
    # (`test_fo_variant_consistency.py`'s namelist round-trip for 'inherit',
    # tests/benchmarks/test_config_roundtrip.py for all five).
}

#: Values that are SUPPORTED (a namelist carrying them parses) but inert by a
#: verifiable guard — the reader's own comments, made computable. Each entry's
#: guard is checked by the census row, so the inertness cannot rot silently:
#: the moment a master's constraint widens or a consumer appears, the check
#: fails and the value's exercise becomes owed again.
_INERT_VALUES = {
    ("config_invalid_value_TF", "1e+36"): (
        "master",
        "config_ocean_data_extrapolation",
        # consumed only by mpas_li_ocean_extrap.F (the reader's own note);
        # inert while the master is constrained to False
    ),
    ("config_ocean_data_extrap_ncells_extra", "3.0"): (
        "master",
        "config_ocean_data_extrapolation",
    ),
    # ("config_subglacial_discharge_coefficient", "0.0003") is not inert: the face melt reads it,
    # and it is supported, not value-constrained
    ("config_nISMIP6OceanLayers", "2.0"): (
        "unconsumed",
        # the layer count comes from the forcing file's dimension
        # (forcing/thermal.py reads tf_3d's shape); the option is inert on the
        # gated path — hist runs 0 with a 30-layer file (the reader's note)
        "config_nISMIP6OceanLayers",
    ),
}


#: Options on the consumed surface whose literal value the model never reads — consumption is
#: through a named derived quantity. Coverage is owed on the derived value, and it is asserted below
#: rather than waived.
#:
#: **Why this class exists.** `config_start_time` / `config_stop_time` are `SUPPORTED` so the case
#: can state its own run length, and no staged fixture sets production's literal instants
#: (`2000-01-01_00:00:00` -> `2015-01-01_00:00:00`). The run length's consumption is their
#: difference, through `run_years` -> `Config.run_years` -> `n_intervals`; nothing reads
#: `config_stop_time`'s absolute instant. Demanding a fixture that sets the identical instant
#: demands coverage of a value the model does not use.
#:
#: So the requirement is replaced, not relaxed: the derived quantity must be exercised across its
#: branches by the staged corpus, which is a stronger claim than "some fixture sets this string" and
#: one the corpus actually meets.
_DERIVED_SURFACE = {
    # `config_start_time` is not in this set: `config_from_namelist` reads it into
    # `Config.start_time`, MALI's clock stamp the forcing streams are read against, so its literal
    # value is consumed and a fixture is owed (`_GATED_PRODUCTION_FIXTURES` names the one);
    # `config_stop_time`'s derived quantity is also the force schedule's `run_end_s`, the same
    # difference in seconds
    "config_stop_time": "run_years",
}
# A production-derived fixture a gate RUNS, admitted for the options that gate exercises and for no
# other (production's own copies under production/ cover nothing: they would make this row vacuous).
# `config_start_time`: a MALI fixture on production's 2000-01-01 clock with compass expAE05_08's
# annual SMB / TF streams, run by MALI and compared on MALI's own applied fields at every record
# change (`tests/benchmarks/test_forcing_streams_vs_mali.py`).
_GATED_PRODUCTION_FIXTURES = {
    "config_start_time": (
        "production/hist_08_2y_ae05/",
        "tests/benchmarks/test_forcing_streams_vs_mali.py",
    ),
}


def _gate_drives(tests_txt: str, key: str, token: str) -> bool:
    """Whether some gate drives `key = token`: the value assigned to the option, or near it.

    A namelist assignment drives its value: the option, `=` with any spacing, and the value, ended
    by a character that cannot continue it. Otherwise the value must sit within 400 characters of
    the option's name, quoted or straight after `=`, since a short numeric literal such as '0.0'
    appears in many unrelated tests. The window errs toward false alarms: a gate that mentions the
    option far from the value reads as not driving it. A float may drop its trailing zero.

    Args:
        tests_txt: The text of every test module.
        key: The option.
        token: The value, as the supported table writes it.

    Returns:
        Whether the value is assigned to the option, or appears within the window around it.
    """
    import re

    forms = [token, token[:-2]] if token.endswith(".0") else [token]
    alternatives = "|".join(re.escape(form) for form in forms)
    if re.search(rf"{re.escape(key)}\s*=\s*(?:{alternatives})(?![\w.])", tests_txt):
        return True
    window = 400
    for m in re.finditer(re.escape(key), tests_txt):
        lo = max(0, m.start() - window)
        near = tests_txt[lo : m.end() + window]
        if f"'{token}'" in near or f'"{token}"' in near or f"={token}" in near:
            return True
        # a float written without its trailing zero, e.g. `2.0` as `2`
        if token.endswith(".0") and (f"'{token[:-2]}'" in near or f"={token[:-2]}" in near):
            return True
    return False


def _tests_text(repo: "pathlib.Path") -> str:
    """The text of every test module but the census's own.

    The census's module holds the register, the inert table, the detector and the checks the rows
    call, and sets no supported value. Read as a test, each value it names beside its option would
    count as driven by a gate, and a coverage census whose own prose is coverage cannot fail.

    Args:
        repo: The repository's root.

    Returns:
        The modules' text, joined.
    """
    import pathlib

    self_path = pathlib.Path(__file__).resolve()
    return "\n".join(
        f.read_text(errors="ignore")
        for f in sorted((repo / "tests").rglob("*.py"))
        if f.resolve() != self_path
    )


def _set_by_namelist(reference_dir: str, table: dict) -> dict:
    """The values each staged namelist sets for the supported table's options.

    Args:
        reference_dir: The staged reference data's root.
        table: The supported table, each option to its values.

    Returns:
        Each option some namelist sets, to the set of the values it is set to, lowercased.
    """
    import glob
    import os
    import pathlib
    import re

    set_by_namelist: dict[Any, Any] = {}
    pattern = os.path.join(reference_dir, "**", "namelist.landice*")
    for f in sorted(glob.glob(pattern, recursive=True)):
        try:
            txt = pathlib.Path(f).read_text(errors="ignore")
        except OSError:
            continue
        for key in table:
            m = re.search(rf"^\s*{re.escape(key)}\s*=\s*(.+?)\s*$", txt, re.M | re.I)
            if m:
                set_by_namelist.setdefault(key, set()).add(
                    m.group(1).strip().strip("'\"").strip(".").lower()
                )
    return set_by_namelist


def _set_by_bank(repo: "pathlib.Path", tests_txt: str) -> dict:
    """The values MALI's runs set each option to, as the banks of MALI's results record them.

    A bank counts only where some test names it, so its runs are ones a gate compares with. Each
    value is written as `_set_by_namelist` writes a namelist's.

    Args:
        repo: The repository's root.
        tests_txt: The text of every test module.

    Returns:
        Each option some read bank's run sets, to the set of the values it is set to, lowercased.
    """
    import json
    import re

    set_by_bank: dict = {}
    for f in sorted((repo / "tests" / "baselines" / "banked").glob("mali_*.json")):
        if not re.search(rf"\b{re.escape(f.stem)}\b", tests_txt):
            continue
        stack = [json.loads(f.read_text())["leaves"]]
        while stack:
            for key, value in stack.pop().items():
                if key == "options" and isinstance(value, dict):
                    for option, val in value.items():
                        set_by_bank.setdefault(option, set()).add(
                            str(val).strip().strip("'\"").strip(".").lower()
                        )
                elif isinstance(value, dict):
                    stack.append(value)
    return set_by_bank


def _supported_census(reference_dir: str, *, banks: bool = True) -> tuple[set, set, set]:
    """Each supported value as set by a staged namelist, driven only by a gate, or by neither.

    A gate drives a value when the value sits beside its option in the tests' text, or when a MALI
    run that a test compares with set the option to it, as the run's bank records. Pure over the
    tree, so a negative control can perturb its inputs. A value inert by a verified guard is in none
    of the three.

    Args:
        reference_dir: The staged reference data's root.
        banks: Whether the banks of MALI's results are read; the census's control reads none.

    Returns:
        ``(by_namelist, by_gate, unexercised)``, each a set of ``(option, value)``.
    """
    import pathlib

    from jaxmali.core import coverage as reader

    table = getattr(reader, "CONSTRAINED")
    repo = pathlib.Path(__file__).resolve().parents[2]
    tests_txt = _tests_text(repo)
    set_by_namelist = _set_by_namelist(reference_dir, table)
    set_by_bank = _set_by_bank(repo, tests_txt) if banks else {}
    by_namelist, by_gate, unexercised = set(), set(), set()
    for key, allowed in table.items():
        seen = set_by_namelist.get(key, set())
        for val in allowed:
            token = str(val)
            if token.lower() in seen:
                by_namelist.add((key, token))
            elif token.lower() in set_by_bank.get(key, set()) or _gate_drives(
                tests_txt, key, token
            ):
                by_gate.add((key, token))
            elif (key, token) in _INERT_VALUES:
                pass  # inert by a verified guard, which the census row checks
            else:
                unexercised.add((key, token))
    return by_namelist, by_gate, unexercised


def check_supported_values_exercised(ref: str) -> None:
    """Each supported value is set by a staged namelist or a gate, or the register lists it.

    The inert guards are verified before they are believed; the census's denominator and its
    namelist hit rate are bounded; and the unexercised band may only shrink: a new unexercised value
    fails, and a listed value now exercised must leave the register.

    Args:
        ref: The staged reference data's root.
    """
    # The inert guards, verified before they are believed (an inert claim whose
    # master un-constrains silently is the register rotting):
    from jaxmali.core import coverage

    _repo = __import__("pathlib").Path(__file__).resolve().parents[2]
    # The detector and its text, verified before they are believed: a namelist assignment drives
    # its value and a longer number does not, and this module, which names values beside their
    # options, is not read as a test.
    assert _gate_drives("\n    config_x = 0\n", "config_x", "0.0")
    assert not _gate_drives("\n    config_x = 0.5\n", "config_x", "0.0")
    assert "def _gate_drives(" not in _tests_text(_repo)
    _src = ""
    for _f in sorted((_repo / "src" / "jaxmali").rglob("*.py")):
        _txt = _f.read_text()
        if _f.name == "coverage.py" and _f.parent.name == "core":
            # The exclusion is the census tables, not the file: excluding `core/coverage.py` would
            # drop `check_coverage` and `option_census` out of the sweep too, shrinking the
            # coverage of a row whose whole claim is "nothing else in src/ consumes this option".
            # Excise the four table literals by their AST line spans and keep every other line of
            # the module.
            _tree = __import__("ast").parse(_txt)
            _tables = {"SUPPORTED", "CONSTRAINED", "IGNORED", "_IGNORED_PREFIXES"}
            _drop: set[Any] = set()
            for _n in _tree.body:
                if isinstance(_n, __import__("ast").Assign) and any(
                    getattr(_tg, "id", None) in _tables for _tg in _n.targets
                ):
                    _drop.update(range(_n.lineno, _n.end_lineno + 1))
            assert _drop, (
                "no census table was found in core/coverage.py — the exclusion "
                "matched nothing and the guards below would read the tables' own "
                "option names as consumers, passing for the wrong reason"
            )
            _txt = "".join(
                _l for _i, _l in enumerate(_txt.splitlines(keepends=True), 1) if _i not in _drop
            )
        _src += _txt
    for (_opt, _val), guard in _INERT_VALUES.items():
        if guard[0] == "master":
            master = guard[1]
            assert master in coverage.CONSTRAINED and coverage.CONSTRAINED[master] == {False}, (
                f"{_opt} = {_val} claims inertness under {master}, whose constraint is "
                f"{coverage.CONSTRAINED.get(master)!r} — no longer pinned False. The "
                "value's exercise is OWED again: stage it or re-derive the guard"
            )
        else:
            token = guard[1]
            assert token not in _src, (
                f"{_opt} = {_val} claims nothing outside the reader consumes it, but "
                f"{token!r} now appears in src/jaxmali — the option went LIVE and its "
                "exercise is OWED (rule 8's exact shape)"
            )

    by_namelist, by_gate, unexercised = _supported_census(ref)
    # The banks' reading, shown to act: without it, the values only a MALI bank holds are
    # unexercised.
    assert _supported_census(ref, banks=False)[2] - unexercised, (
        "the census reads no value from MALI's banks that the tests' text does not drive, "
        "so its reading of the banks is not shown to act"
    )
    total = len(by_namelist) + len(by_gate) + len(unexercised) + len(_INERT_VALUES)

    # Coverage asserted: a census that found almost nothing would pass while proving
    # nothing, so the denominator and the namelist hit rate are both bounded — a
    # broken parser makes every number below look like a coverage gap.
    assert total >= 40, f"the supported table has only {total} values — census too thin"
    assert len(by_namelist) >= 25, (
        f"only {len(by_namelist)} values are set by ANY staged namelist, against 33 "
        "measured. Either the reference tree shrank or the parser broke"
    )

    print(
        f"\nsupported-configuration capability census: {total} supported values — "
        f"{len(by_namelist)} set by a staged "
        f"namelist, {len(by_gate)} driven only by a gate, {len(unexercised)} by NEITHER "
        f"({100 * len(unexercised) / total:.1f} %)"
    )
    for k in sorted(unexercised):
        print(f"    unexercised: {k[0]} = {k[1]}")

    # The BAND may only shrink. A new unexercised value is a new supported value
    # nobody can run, which is exactly what this row exists to make un-addable.
    new = sorted(unexercised - set(_UNEXERCISED_VALUES))
    assert not new, (
        f"{len(new)} newly-unexercised supported value(s): {new}. A declared-supported "
        "value with no staged fixture and no gate has NEVER RUN — stage it, or move it "
        "to ignored/refused WITH A REASON. Silence is not one of the options"
    )
    stale = sorted(set(_UNEXERCISED_VALUES) - unexercised)
    assert not stale, (
        f"{len(stale)} entry/entries in _UNEXERCISED_VALUES are now exercised: {stale}. "
        "Delete them and record the count — the band is the measurable"
    )
    for k, why in _UNEXERCISED_VALUES.items():
        assert len(why) > 60, f"{k} is listed without saying what it owes"


def check_unexercised_count_reaches_zero(ref: str) -> None:
    """With the register empty, the computed census counts no unexercised value.

    Skipped while the register lists a value; once it is empty, a census that still counts one
    fails, so a rotted register cannot pass silently.

    Args:
        ref: The staged reference data's root.
    """
    if _UNEXERCISED_VALUES:
        pytest.skip(
            f"acceptance gate: {len(_UNEXERCISED_VALUES)} supported value(s) are exercised "
            "by no staged namelist and no gate, so the capability is not implemented "
            "here — it owes the variant of staging or a re-triage"
        )
    # Non-vacuous: the computed census must read zero, so a rotted register cannot silently pass
    # this row.
    _by_nml, _by_gate, unexercised = _supported_census(ref)
    assert not unexercised, (
        f"the register is empty but the census still counts {sorted(unexercised)} — "
        "the two drifted, which is the lock-step failure this twin exists to catch"
    )


def check_gated_fixtures(ref: str) -> None:
    """Each admitted production-derived fixture exists, and the gate it is admitted for runs it.

    Args:
        ref: The staged reference data's root.
    """
    import os
    import pathlib

    gated_root = pathlib.Path(__file__).resolve().parents[2]
    for k, (fix, gate) in _GATED_PRODUCTION_FIXTURES.items():
        # the admitted fixture exists and its gate names it, or the admission is a waiver
        assert os.path.isdir(os.path.join(ref, fix)), f"{k}: the admitted fixture {fix} is gone"
        assert fix.rstrip("/").split("/")[-1] in (gated_root / gate).read_text(), (
            f"{k}: {gate} no longer runs {fix}"
        )


def readiness_uncovered(
    ref: str,
    opts: dict[str, str],
    surface: dict[str, str],
    norm: "Callable[[str], str]",
    staged: dict,
) -> list[str]:
    """The options on production's consumed surface whose value no staged fixture sets.

    Each staged namelist's values are read into ``staged``; a production-derived fixture counts only
    for the options its gate exercises, and the derived surface is exempt here and checked by
    `check_derived_surface_exercised`.

    Args:
        ref: The staged reference data's root.
        opts: Every option production's namelist sets, to its value.
        surface: The options of ``opts`` on the consumed surface.
        norm: A value's normal form.
        staged: Each option to the normal forms of the values staged fixtures set; filled here.

    Returns:
        The uncovered options, sorted.
    """
    import glob
    import os
    import pathlib
    import re

    for f in glob.glob(os.path.join(ref, "**", "namelist.landice*"), recursive=True):
        if "production" in f:
            # a gated production-derived fixture, for the options its gate exercises only
            for k, (fix, _) in _GATED_PRODUCTION_FIXTURES.items():
                if fix in os.path.relpath(f, ref) + "/" and k in surface:
                    m = re.search(
                        rf"^\s*{re.escape(k)}\s*=\s*(\S+)", pathlib.Path(f).read_text(), re.M
                    )
                    if m:
                        staged.setdefault(k, set()).add(norm(m.group(1).strip().strip("'\"")))
            continue
        txt = pathlib.Path(f).read_text(errors="ignore")
        for k in surface:
            m = re.search(rf"^\s*{re.escape(k)}\s*=\s*(\S+)", txt, re.M)
            if m:
                staged.setdefault(k, set()).add(norm(m.group(1).strip().strip("'\"")))
    uncovered = sorted(
        k
        for k, v in surface.items()
        if k not in _DERIVED_SURFACE and norm(v) not in staged.get(k, set())
    )
    covered_by_some = sum(1 for k in surface if k in staged)
    print(
        f"\nreadiness matrix: hist_08 sets {len(opts)} options, {len(surface)} on the "
        f"consumed surface, {covered_by_some} set by >=1 staged fixture, "
        f"{len(uncovered)} with hist's VALUE set by none"
    )
    return uncovered


def check_derivation_split() -> None:
    """An option exempt as derived is read only inside a derivation, never into a `Config` field.

    `config_from_namelist`'s calls of a declared derivation take the run's two instants; an option
    read anywhere else is read directly, and its literal value is consumed.
    """
    # The derived surface pays its own way, and this is the clause that keeps the
    # exemption above from being a waiver. `run_years` must be exercised across its
    # branches by the staged corpus — the zero-length diagnostic, the mid-year
    # `None`, a positive length, and the refusal — or the two options really are
    # untested and the exemption is hiding it.
    # The exemption must not be usable to silence a real failure: an entry is legitimate only
    # when the option is read inside a derivation and not straight into a `Config` field. The
    # moment `config_from_namelist` passes the option name itself, the literal value is what the
    # model consumes and a staged fixture is genuinely owed.
    import ast as _ast
    import inspect as _inspect

    from jaxmali.core import config as _cfgmod

    # A name read only as an argument of a derivation's call is the derivation's, not a field's:
    # `_force_schedule` takes the run's two instants and returns their difference on the calendar
    # (`run_end_s`, `config.py`'s `stamp_seconds(stop) - stamp_seconds(start)`), which is
    # `run_years`' derivation in seconds. A name also read anywhere else stays direct, so
    # `config_start_time` (`Config.start_time`) is caught as before.
    _DERIVATIONS = {"_force_schedule"}
    _fn_src = _inspect.getsource(_cfgmod.config_from_namelist)
    _tree = _ast.parse(_fn_src.lstrip())

    def _literals(node: _ast.AST) -> set[str]:
        return {
            n.value
            for call in _ast.walk(node)
            if isinstance(call, _ast.Call)
            for n in call.args
            if isinstance(n, _ast.Constant) and isinstance(n.value, str)
        }

    _in_derivation = [
        node
        for node in _ast.walk(_tree)
        if isinstance(node, _ast.Call) and getattr(node.func, "id", None) in _DERIVATIONS
    ]
    assert _in_derivation, "config_from_namelist calls no declared derivation — the set is stale"
    _derived_only = set().union(*(_literals(a) for c in _in_derivation for a in c.args))
    for c in _in_derivation:  # remove the derivation calls, then read what is left
        c.args = []
    _direct = _literals(_tree)
    assert "config_stop_time" in _derived_only and "config_start_time" in _direct, (
        "the derivation split no longer reads the run's instants as recorded"
    )
    assert "config_ice_density" in _direct, (
        "the direct-read scan found no known field option — it is matching nothing, "
        "so the guard below cannot fire"
    )
    for _opt in _DERIVED_SURFACE:
        assert _opt not in _direct, (
            f"{_opt} is exempted as DERIVED, but config_from_namelist reads it "
            "directly into a Config field — its literal value IS consumed and a "
            "staged fixture setting that value is owed. The exemption is not a waiver"
        )


def check_derived_surface_exercised(ref: str) -> None:
    """Staged bundles exercise `run_years` on each branch: zero, `None`, a refusal and a length.

    This is what keeps the derived surface's exemption from the literal-value check from being a
    waiver.

    Args:
        ref: The staged reference data's root.
    """
    import glob
    import os
    import pathlib
    import re

    from jaxmali.core.config import run_years

    outcomes: dict = {}
    setters = 0
    for f in glob.glob(os.path.join(ref, "**", "namelist.landice*"), recursive=True):
        if "production" in f:
            continue
        txt = pathlib.Path(f).read_text(errors="ignore")
        if not re.search(r"^\s*config_start_time", txt, re.M):
            continue
        setters += 1
        try:
            got = repr(run_years(txt))
        except Exception as e:
            got = f"RAISED {type(e).__name__}"
        outcomes.setdefault(got, os.path.relpath(f, ref))
    print(
        f"  derived surface: {sorted(_DERIVED_SURFACE)} -> run_years, exercised by "
        f"{setters} staged bundles across {len(outcomes)} outcomes: {sorted(outcomes)}"
    )
    assert setters >= 20, (
        f"only {setters} staged bundles set config_start_time — the corpus that "
        "covers the derived surface has shrunk, and the exemption above is now hiding "
        "an untested production choice"
    )
    for need, why in (
        ("0", "the zero-length diagnostic bundle (start == stop) must not raise"),
        ("None", "a mid-year instant must return None, not refuse"),
        ("RAISED", "a non-absolute or reversed instant must REFUSE"),
    ):
        assert any(k.startswith(need) or k == need for k in outcomes), (
            f"no staged bundle exercises run_years == {need}: {why}. The derived "
            f"surface {sorted(_DERIVED_SURFACE)} is exempt from the literal-value "
            "check ONLY because this census covers it"
        )
    assert any(k not in ("0", "None") and not k.startswith("RAISED") for k in outcomes), (
        "no staged bundle yields a POSITIVE run_years — hist_08's own case is a "
        "positive length, so the exemption would cover every branch but the live one"
    )
