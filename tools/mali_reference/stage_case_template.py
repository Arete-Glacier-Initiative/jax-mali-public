#!/usr/bin/env python3
"""Turn a COMPASS case that will not run at the ranks to hand into a case template that does.

Some COMPASS cases refuse a small host by design. Humboldt's first-order decomposition test takes
``max_tasks = max(smallest_acceptable_max_tasks, min(target, cores_per_node))`` with a floor of 10
for the first-order solver, which COMPASS's land-ice utilities state is intended for decomposition
testing. That is COMPASS's test, not MALI: ``compass setup`` still stages the case and fetches its
mesh, and the harness (``run_staged.sh``) runs the staged case at any rank count.

So the script runs the setup alone and turns the staged case into a self-contained template that
runs for no time:

1. the mesh is copied in as ``landice_grid.nc`` and the input stream pointed at that name (COMPASS
   cases read the mesh under its catalogue name);
2. ``config_run_duration = 'none'`` and the stop time set to the start time, so the one output
   record is the startup solve (MALI's run duration overrides its stop time, so the stop alone is
   not enough);
3. every other file an input stream reads is copied in beside the grid, the forcing above all
   (Humboldt's ``config_front_mass_bal_grounded = 'ismip6'`` reads its face melt from one), so
   the template's physics is the case's;
4. the output stream is topped up to the gates' variables (`patch_streams.patch`).

Run inside the reference's container as ``runner``:

    stage_case_template.py <compass_test_path> <work_dir> <template_dir>
"""

import os
import re
import shutil
import subprocess
import sys
from typing import TYPE_CHECKING, cast

import patch_streams

if TYPE_CHECKING:
    from re import Match

# COMPASS's environment and configuration are settings.sh's
_SETTINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.sh")
_CONDA = (
    f'source "{_SETTINGS}" && source "$MALI_REFERENCE_CONDA"'
    ' && conda activate "$MALI_REFERENCE_COMPASS_ENV"'
)
_MESH_NAME = "landice_grid.nc"


def _compass_setup(test_path: str, work_dir: str) -> None:
    """Run ``compass setup`` with the host's cores as ``cores_per_node``.

    Args:
        test_path: The COMPASS test's path.
        work_dir: The work directory, replaced when it exists.
    """
    cfg = "/tmp/stage-template.cfg"
    container_cfg = subprocess.run(
        f'source "{_SETTINGS}" && printf %s "$MALI_REFERENCE_COMPASS_CFG"',
        shell=True,
        check=True,
        executable="/bin/bash",
        capture_output=True,
        text=True,
    ).stdout
    shutil.copyfile(container_cfg, cfg)
    with open(cfg) as f:
        text = f.read()
    if not re.search(r"^\s*cores_per_node\s*=", text, re.M):
        text = text.replace("[parallel]", f"[parallel]\ncores_per_node = {os.cpu_count()}", 1)
        with open(cfg, "w") as f:
            f.write(text)
    shutil.rmtree(work_dir, ignore_errors=True)
    subprocess.run(
        f"{_CONDA} && compass setup -t {test_path} -w {work_dir} -f {cfg}",
        shell=True,
        check=True,
        executable="/bin/bash",
    )


def _find_staged_case(work_dir: str) -> str:
    """Find the deepest run directory COMPASS staged with a deck.

    Args:
        work_dir: The work directory.

    Returns:
        The run directory.

    Raises:
        RuntimeError: When no staged directory holds a namelist and a deck.
    """
    hits = [
        root
        for root, _, files in os.walk(work_dir)
        if "namelist.landice" in files and "albany_input.yaml" in files
    ]
    if not hits:
        raise RuntimeError(f"no staged case with a deck under {work_dir}")
    return sorted(hits, key=len)[-1]


def _mesh_filename(streams_path: str) -> str:
    """Read the file the input stream reads the mesh from.

    Args:
        streams_path: The case's streams file.

    Returns:
        The mesh's file name.

    Raises:
        RuntimeError: When the file has no input stream with a file name.
    """
    text = open(streams_path).read()
    m = re.search(r'<(?:immutable_)?stream name="input".*?filename_template="([^"]+)"', text, re.S)
    if not m:
        raise RuntimeError("no input stream with a filename_template in streams.landice")
    return m.group(1)


def _zero_duration(namelist: str) -> str:
    """Set a namelist to run for no time: no run duration, and the stop time at the start time.

    Args:
        namelist: The namelist.

    Returns:
        The namelist set to run for no time.
    """
    start = (
        cast("Match[str]", re.search(r"config_start_time\s*=\s*'?([^'\n]+)'?", namelist))
        .group(1)
        .strip()
    )
    namelist = re.sub(
        r"^(\s*config_run_duration\s*=).*$", r"\1 'none'", namelist, count=1, flags=re.M
    )
    return re.sub(r"^(\s*config_stop_time\s*=).*$", rf"\1 '{start}'", namelist, count=1, flags=re.M)


def _copy_input_files(case: str, template_dir: str, mesh: str) -> list[str]:
    """Copy every file an input stream reads, other than the mesh, into the template.

    These are the forcing files, links to catalogue downloads in the staged case, so each link is
    resolved before the copy.

    Args:
        case: The staged case.
        template_dir: The template.
        mesh: The mesh's file name in the staged case.

    Returns:
        The names copied.

    Raises:
        RuntimeError: When an input stream reads a file the staged case lacks.
    """
    streams = open(os.path.join(case, "streams.landice")).read()
    wanted = {
        f
        for block in re.findall(r"<(?:immutable_)?stream .*?/?>", streams, re.S)
        if 'type="input"' in block
        for f in re.findall(r'filename_template="([^"]+)"', block)
    }
    copied = []
    for name in sorted(wanted - {mesh, _MESH_NAME}):
        src = os.path.realpath(os.path.join(case, name))
        if not os.path.exists(src):
            raise RuntimeError(f"input stream reads {name}, which the staged case lacks")
        shutil.copyfile(src, os.path.join(template_dir, name))
        copied.append(name)
    return copied


def main() -> None:
    """Stage the case and write its template."""
    test_path, work_dir, template_dir = sys.argv[1:4]
    _compass_setup(test_path, work_dir)
    case = _find_staged_case(work_dir)
    print(f"staged case: {case}")

    os.makedirs(template_dir, exist_ok=True)
    mesh = _mesh_filename(os.path.join(case, "streams.landice"))
    shutil.copyfile(
        os.path.realpath(os.path.join(case, mesh)),
        os.path.join(template_dir, "landice_grid.nc"),
    )
    print(f"mesh {mesh} -> landice_grid.nc")

    namelist = _zero_duration(open(os.path.join(case, "namelist.landice")).read())
    streams = (
        open(os.path.join(case, "streams.landice"))
        .read()
        .replace(f'filename_template="{mesh}"', 'filename_template="landice_grid.nc"')
    )
    open(os.path.join(template_dir, "namelist.landice"), "w").write(namelist)
    open(os.path.join(template_dir, "streams.landice"), "w").write(streams)
    shutil.copyfile(
        os.path.join(case, "albany_input.yaml"),
        os.path.join(template_dir, "albany_input.yaml"),
    )
    forcing = _copy_input_files(case, template_dir, mesh)
    print(f"input-stream files copied (forcing kept on): {forcing or 'none'}")
    patch_streams.patch(os.path.join(template_dir, "streams.landice"))
    print(f"template ready: {template_dir}")


if __name__ == "__main__":
    main()
