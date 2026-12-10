"""``docs/performance.md`` explains every performance option, 0 solves.

Every key the run prints under ``RESOLUTION 3. performance options``
(`solver.factory.operator_configuration`), and every entry of `FO_SPELLINGS` and `FO_SETTINGS`, has
its own section, a ``### `key` `` heading. Every such heading names one of them, so a section does
not outlive its option.

The row checks the real document, then shows it can fail on three injected defects: a section's
heading removed, an option added to the registry, and a section for an option that does not exist.
"""

import pathlib
import re

from jaxmali.core.config import FO_SETTINGS
from jaxmali.core.variants import FO_SPELLINGS
from jaxmali.solver.factory import operator_configuration

_DOC = pathlib.Path(__file__).resolve().parents[2] / "docs" / "performance.md"


def _sections(text: str) -> set[str]:
    return set(re.findall(r"^### `([a-z_]+)`$", text, re.M))


def _defects(keys: set[str], text: str) -> tuple[list[str], list[str]]:
    """Find the options without a section and the sections without an option.

    Args:
        keys: The options.
        text: The document.

    Returns:
        The options without a section and the sections without an option, each sorted.
    """
    have = _sections(text)
    return sorted(keys - have), sorted(have - keys)


def test_every_performance_option_has_its_section_in_docs_performance_md() -> None:
    """Each performance option has a section in `docs/performance.md`, and each section an option.

    The negative controls: a section's heading removed, an option added and a section for no option
    are each found, and only they.
    """
    text = _DOC.read_text(encoding="utf-8")
    recorded = set(operator_configuration("custom_vjp", derivative_pc="own"))
    keys = recorded | set(FO_SPELLINGS) | set(FO_SETTINGS)
    missing, stale = _defects(keys, text)
    print(
        f"\n{len(keys)} options ({len(recorded)} recorded, {len(FO_SPELLINGS)} spellings, "
        f"{len(FO_SETTINGS)} settings), {len(_sections(text))} sections; "
        f"missing {missing}, stale {stale}"
    )
    assert (missing, stale) == ([], [])

    # the negative controls: each injected defect is found, and only it
    first = sorted(keys)[0]
    cut = text.replace(f"### `{first}`\n", "", 1)
    assert cut != text and _defects(keys, cut) == ([first], [])
    assert _defects(keys | {"fo_new_option"}, text) == (["fo_new_option"], [])
    assert _defects(keys, text + "\n### `fo_gone_option`\n") == ([], ["fo_gone_option"])
