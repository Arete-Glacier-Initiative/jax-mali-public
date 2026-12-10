#!/usr/bin/env python3
"""Patch a COMPASS case's ``streams.landice`` so the run writes what the model reads.

Each fix is idempotent and textual (COMPASS's streams files are small, hand-laid XML, and a parser
would reformat them):

1. A ``globalStatsOutput`` stream. Turning ``config_AM_globalStats_enable`` on is not enough: MALI
   stops with an error unless the stream is declared. The block mirrors the analysis member's
   registered default (``Registry_global_stats.xml``).
2. The output file's name, normalised to ``output.nc`` (`_normalize_output_filename`).
3. The output stream's variables, topped up to `FIDELITY_VARS`. Each COMPASS case writes what its
   own validation compares, so the set varies (MISMIP+ writes no ``normalVelocity``); the gates read
   a fixed set. An extra output variable cannot change the physics.

Usage: patch_streams.py [--output-interval=<interval>] <streams.landice path> [...]
"""

import re
import sys

GLOBAL_STATS_BLOCK = """
<stream name="globalStatsOutput" type="output"
        filename_template="globalStats.nc"
        filename_interval="01-00-00_00:00:00"
        output_interval="00-00-01_00:00:00"
        reference_time="0000-01-01_00:00:00"
        packages="globalStatsAMPKG"
        clobber_mode="truncate"
        runtime_format="single_file">
    <var name="xtime"/>
    <var name="deltat"/>
    <var name="daysSinceStart"/>
    <var name="simulationStartTime"/>
    <var name="allowableDtACFL"/>
    <var name="allowableDtDCFL"/>
    <var name="calvingCFLdt"/>
    <var name="dtCalvingCFLratio"/>
    <var name="processLimitingTimestep"/>
    <var name="totalRatebasedCalvedVolume"/>
    <var name="totalRatebasedUncalvedVolume"/>
    <var name="albanyVelocityError"/>
    <var_struct name="globalStatsAM"/>
</stream>

</streams>
"""

# What jaxmali.solver.mali.output and the velocity-node fidelity gates read: the
# solved velocity (normalVelocity, which every velocity gate reads), the masks that
# define the FEM subset, the geometry fields the solver-input closures rebuild,
# and the cell-centred reconstruction (null-mode-insensitive speeds).
FIDELITY_VARS = (
    "xtime",
    "daysSinceStart",
    "normalVelocity",
    "uReconstructX",
    "uReconstructY",
    "surfaceSpeed",
    "cellMask",
    "vertexMask",
    "edgeMask",
    "thickness",
    "bedTopography",
    "lowerSurface",
    "upperSurface",
    "temperature",
)


def _inject_global_stats(text: str) -> str:
    """Declare the ``globalStatsOutput`` stream unless the file has it.

    Args:
        text: The streams file.

    Returns:
        The file with the stream declared.

    Raises:
        ValueError: When the file has no closing ``streams`` tag.
    """
    if "globalStatsOutput" in text:
        return text
    if "</streams>" not in text:
        raise ValueError("no </streams> closing tag found")
    return text.replace("</streams>", GLOBAL_STATS_BLOCK.strip() + "\n", 1)


def _normalize_output_filename(text: str) -> str:
    """Make the output stream write one file named ``output.nc``.

    COMPASS's MISMIP+ spin-up stream writes ``output.$Y.nc`` with a filename interval, so MALI
    writes ``output.00000.nc``, where the harvest, COMPASS's own output check and the readers look
    for ``output.nc``. The template is set to ``output.nc`` and the interval to none.

    Args:
        text: The streams file.

    Returns:
        The file with the output stream's name normalised.

    Raises:
        ValueError: When the file has no output stream.
    """
    m = re.search(r'<stream name="output".*?</stream>', text, re.S)
    if not m:
        raise ValueError('no <stream name="output"> block found')
    block = m.group(0)
    fixed = re.sub(r'filename_template="[^"]*"', 'filename_template="output.nc"', block, count=1)
    fixed = re.sub(r'filename_interval="[^"]*"', 'filename_interval="none"', fixed, count=1)
    return text.replace(block, fixed, 1) if fixed != block else text


def _top_up_output_vars(text: str) -> str:
    """Add the variables of `FIDELITY_VARS` the output stream does not write.

    Args:
        text: The streams file.

    Returns:
        The file with the output stream's variables topped up.

    Raises:
        ValueError: When the file has no output stream.
    """
    # The closing quote makes the name match exact (no globalStatsOutput). The
    # output block's own closer: <stream name="basicmesh"/> nested inside is
    # self-closing, so the first </stream> after the header is the right one.
    m = re.search(r'<stream name="output".*?</stream>', text, re.S)
    if not m:
        raise ValueError('no <stream name="output"> block found')
    block = m.group(0)
    present = set(re.findall(r'<var name="([^"]+)"', block))
    missing = [v for v in FIDELITY_VARS if v not in present]
    if not missing:
        return text
    added = "".join(f'    <var name="{v}"/>\n' for v in missing)
    return text.replace(block, block.replace("</stream>", added + "</stream>"), 1)


def patch(path: str) -> None:
    """Apply the three fixes to a streams file in place.

    Args:
        path: The streams file.
    """
    text = open(path).read()
    patched = _normalize_output_filename(_top_up_output_vars(_inject_global_stats(text)))
    if patched != text:
        open(path, "w").write(patched)


def _set_output_interval(text: str, interval: str) -> str:
    """Set the output stream's interval: a transient harvest needs yearly records.

    Args:
        text: The streams file.
        interval: The output interval, as MALI's streams spell one.

    Returns:
        The file with the output stream's interval set.
    """

    def repl(m: re.Match) -> str:
        return re.sub(r'output_interval="[^"]*"', f'output_interval="{interval}"', m.group(0))

    return re.sub(r'<stream name="output"[^>]*>', repl, text, count=1, flags=re.S)


def main() -> None:
    """Patch each streams file the arguments name, with the output interval when one is given."""
    interval = None
    paths = []
    for arg in sys.argv[1:]:
        if arg.startswith("--output-interval="):
            interval = arg.split("=", 1)[1]
        else:
            paths.append(arg)
    for p in paths:
        patch(p)
        if interval:
            with open(p) as f:
                text = f.read()
            with open(p, "w") as f:
                f.write(_set_output_interval(text, interval))


if __name__ == "__main__":
    main()
