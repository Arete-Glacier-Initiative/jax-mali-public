"""The registry's separation: each mode of ``namelist.jaxmali`` is a declared variant.

Each mode is a declared variant, and it states what it owes. A declared variant names MALI's value,
what departs, the limit in which it reduces to MALI's, the gate that holds it against MALI (or the
public fixture it owes, where no row can run on a public case) and its reduction row, each a row
that exists; the smoothings are marked experimental. ``configs/mali.jaxmali``, the configuration
every MALI comparison pins, resolves to MALI's value at every variant. The variant register in
``parameterizations/thresholds.py`` declares the same modes, with MALI's value as its default.

Each row checks the real registry and then shows it can fail, on a copy with one defect injected. 0
solves.
"""

import copy
import pathlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any

_REPO = pathlib.Path(__file__).resolve().parents[2]


def _defines(pair: tuple) -> bool:
    """A ``(file, row)`` pair resolves: the file exists and defines the row.

    Args:
        pair: The file, relative to the repository, and the row's name.

    Returns:
        Whether it resolves.
    """
    path, row = pair
    p = _REPO / path
    return p.exists() and f"def {row}(" in p.read_text(encoding="utf-8")


def _variant_defects(out: list, key: str, e: dict) -> None:
    """A declared variant's defects, into ``out``.

    MALI's value is one of its values, it states its departure and its reduction, it is
    experimental exactly when it is a smoothing, and its reduction row resolves.

    Args:
        out: The defects found so far, which this extends.
        key: The mode.
        e: Its entry.
    """
    if e.get("mali") not in e["values"]:
        out.append(f"{key}: MALI's value {e.get('mali')!r} is not one of its values")
    for field in ("departs", "reduces"):
        if not isinstance(e.get(field), str) or len(e[field]) < 20:
            out.append(f"{key}: no {field!r}")
    if bool(e.get("experimental")) != key.endswith("_smoothing"):
        out.append(f"{key}: experimental is {e.get('experimental')!r}")
    rows = e.get("reduction_row")
    if not rows or not all(len(r) == 2 and _defines(r) for r in rows):
        out.append(f"{key}: its reduction row does not resolve ({rows!r})")


def _entry_defects(modes: dict) -> list:
    out = []
    for key, e in modes.items():
        kind = e.get("kind")
        gates = e.get("mali_gate")
        owed = e.get("mali_gate_owed")
        if gates or not isinstance(owed, str) or not owed:
            if not gates or not all(len(g) == 2 and _defines(g) for g in gates):
                out.append(f"{key}: its MALI gate does not resolve ({gates!r})")
        if kind == "variant":
            _variant_defects(out, key, e)
        else:
            out.append(f"{key}: kind {kind!r} is not 'variant'")
    return out


def _mali_file_defects(modes: dict, resolved: dict) -> list:
    out = []
    for key, e in modes.items():
        if resolved[key] != e["mali"]:
            out.append(
                f"{key}: configs/mali.jaxmali resolves to {resolved[key]!r}, not {e['mali']!r}"
            )
    return out


def _register_defects(modes: dict, records: list) -> list:
    out = []
    for r in records:
        mali = modes[r.selector]["mali"]
        if r.default != mali:
            out.append(f"{r.selector}: the register's {r.default!r} is not MALI's {mali!r}")
    return out


def test_every_mode_is_a_variant_that_names_what_it_owes() -> None:
    """Every mode is a declared variant, and each names what it owes.

    A variant's MALI gate is its rows, or, where none can run on a public case, the public fixture
    it owes (``mali_gate_owed``).
    """
    from jaxmali.core.variants import FO_MODES

    assert not _entry_defects(FO_MODES), _entry_defects(FO_MODES)
    # can fail, each on a copy: MALI's value outside the values, a variant with no reduction row
    # (a rule and a smoothing), a gate naming a row that does not exist, a smoothing not marked
    # experimental, an owed gate that names nothing
    for key, field, value in (
        ("glp_smoothing", "mali", "nonesuch"),
        ("smb_step_rule", "reduction_row", None),
        ("margin_membership_smoothing", "reduction_row", None),
        ("dynamic_extent_smoothing", "experimental", False),
        (
            "velocity_cap_rule",
            "mali_gate",
            (("tests/unit/test_limit_fast_ice.py", "test_nonesuch"),),
        ),
        ("smb_step_rule", "mali_gate_owed", ""),
    ):
        bad = copy.deepcopy(FO_MODES)
        bad[key][field] = value
        assert any(d.startswith(f"{key}:") for d in _entry_defects(bad)), key


def test_configs_mali_jaxmali_resolves_to_every_variants_MALI_value() -> None:
    """``configs/mali.jaxmali`` resolves to MALI's value at every variant."""
    from jaxmali.core.config import fo_modes_from_text
    from jaxmali.core.variants import FO_MODES
    from jaxmali.reference import named_config_modes

    resolved = named_config_modes("mali")
    assert not _mali_file_defects(FO_MODES, resolved), _mali_file_defects(FO_MODES, resolved)
    # can fail: the file with its GLP pin dropped resolves to the default `cut`, not MALI's
    text = (_REPO / "configs" / "mali.jaxmali").read_text(encoding="utf-8")
    dropped = "\n".join(ln for ln in text.splitlines() if not ln.startswith("glp_smoothing"))
    assert dropped != text
    defects = _mali_file_defects(FO_MODES, fo_modes_from_text(dropped))
    assert [d for d in defects if d.startswith("glp_smoothing:")], defects


def test_the_variant_register_declares_the_same_modes_with_MALIs_value_as_its_default() -> None:
    """The variant register declares the registry's modes, each with MALI's value as its default."""
    from jaxmali.core.variants import FO_MODES
    from jaxmali.parameterizations import thresholds as th

    records: list[Any] = [*th.VARIANTS, *th.RULE_VARIANTS, *th.MALI_RULE_VARIANTS]
    assert {r.selector for r in records} == set(FO_MODES)
    assert not _register_defects(FO_MODES, records), _register_defects(FO_MODES, records)
    # can fail: an entry whose MALI value disagrees with the register's
    bad = copy.deepcopy(FO_MODES)
    bad["fed_tip_rule"]["mali"] = "ceiling"
    assert any(d.startswith("fed_tip_rule:") for d in _register_defects(bad, records))


def test_the_resolution_report_names_each_departure_under_its_three_headings() -> None:
    """The resolution report names each departure from MALI, under its three headings."""
    from jaxmali.core.config import fo_modes_from_text, resolution_report
    from jaxmali.core.variants import FO_MODES

    modes = fo_modes_from_text(None)
    text = resolution_report(modes, {"fo_capacity": "one_ring"})
    heads = [ln for ln in text.splitlines() if ln.startswith("  RESOLUTION")]
    assert [h.split(". ", 1)[1] for h in heads] == [
        "MALI's configuration",
        "declared variants",
        "performance options",
    ]
    assert "    fo_capacity = one_ring" in text
    # a variant at MALI's value is not marked; at another, it departs and names MALI's
    for k, e in FO_MODES.items():
        (line,) = [ln for ln in text.splitlines() if ln.startswith(f"    {k} = ")]
        assert ("departs; MALI's is " + e["mali"] in line) == (modes[k] != e["mali"]), line
        assert line.endswith("[experimental]") == bool(e.get("experimental")), line
    # can fail: the velocity cap moved off MALI's value departs
    off = resolution_report({**modes, "velocity_cap_rule": "none"})
    assert "velocity_cap_rule = none  departs; MALI's is limit_fast_ice" in off
    assert "none: the backend is not FO" in off
