"""The forward example runs from its README with nothing the host adds, 0 solves.

`examples/forward/README.md` sets MALI's Antarctic case up with COMPASS and runs it under the
launch. Each row holds one thing the run would otherwise ask of the host beside the README's steps:
the case's linear-solver options ship with the example, the launch starts a run that reads no
reference tree without one being named, and the run's key reads a case holding COMPASS's links into
its container.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from jaxmali.core.config import FO_PETSC_FILENAME, fo_petsc_options_from_template
from jaxmali.inversion.study import ExperimentConfig, experiment_key

_REPO = Path(__file__).resolve().parents[2]
_EXAMPLE = _REPO / "examples" / "forward"
_LAUNCH = _REPO / "src" / "jaxmali" / "runtime" / "launch.py"


def test_the_example_ships_its_case_options_and_the_readme_copies_them_in(
    tmp_path: Path,
) -> None:
    """The example's `petsc.jaxmali` selects right preconditioning, and the README copies it in.

    GMRES with left preconditioning tests the preconditioned residual, and on the example's case the
    15-year run's Newton solve stalls in its seventh year under it
    (`tests/petsc/test_fo_convergence_probe.py`). The case's own file selects right preconditioning
    (`core.config.FO_PETSC_FILENAME`). The row reads the shipped file through the reader a run uses,
    on a case directory holding only it, and finds the README's setup copying it into the case.

    Negative control: the shipped file less its option line, read the same way, resolves to PETSc's
    default; the copy lacks exactly that line.

    Args:
        tmp_path: Where the case directories are written.
    """
    text = (_EXAMPLE / FO_PETSC_FILENAME).read_text()
    case = tmp_path / "case"
    case.mkdir()
    (case / FO_PETSC_FILENAME).write_text(text)
    options = fo_petsc_options_from_template(str(case))
    readme = (_EXAMPLE / "README.md").read_text()
    step = f"cp <repository>/examples/forward/{FO_PETSC_FILENAME} {FO_PETSC_FILENAME}\n"

    stripped = "".join(
        line for line in text.splitlines(keepends=True) if not line.startswith("ksp_pc_side")
    )
    bare = tmp_path / "control"
    bare.mkdir()
    (bare / FO_PETSC_FILENAME).write_text(stripped)
    control = fo_petsc_options_from_template(str(bare))
    print(f"\nthe example's options {options}; the control's {control}")

    assert options == {"ksp_pc_side": "right"}, options
    assert step in readme, "the README's setup does not copy the example's options into the case"
    assert len(stripped.splitlines()) == len(text.splitlines()) - 1, "the control did not land"
    assert control == {}, control


def _launch_one_rank(
    launch: Path, tool: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run a tool on one rank under a launch module.

    Args:
        launch: The launch module's source file.
        tool: The script the rank runs.
        env: The environment the launch starts in.

    Returns:
        The finished launch.
    """
    return subprocess.run(
        [sys.executable, "-I", str(launch), "1", str(tool)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def test_the_launch_runs_a_tool_that_reads_no_reference_tree_without_one_named(
    tmp_path: Path,
) -> None:
    """The launch starts a run with `JAXMALI_REFERENCE_DIR` unset, and the run sees it unset.

    A forward run of a case reads nothing from the reference tree, so the launch requires nothing
    of it; the gates and captures that read the tree require it where they read it. The row launches
    a one-rank tool that prints the variable, from an environment without it.

    Negative control: the launch's own source with a refusal of the unset variable put before its
    run, written beside the tool and launched the same way, refuses with the variable named and
    starts no rank; the copy differs from the source by exactly the injected lines.

    Args:
        tmp_path: Where the tool and the control's copy are written.
    """
    pytest.importorskip("petsc4py")
    tool = tmp_path / "tool.py"
    tool.write_text('import os\nprint("ran", os.environ.get("JAXMALI_REFERENCE_DIR", "unset"))\n')
    env = {k: v for k, v in os.environ.items() if k != "JAXMALI_REFERENCE_DIR"}
    run = _launch_one_rank(_LAUNCH, tool, env)

    source = _LAUNCH.read_text()
    anchor = (
        "    # imported here: the queries and the binding read nothing but the standard library\n"
    )
    refusal = (
        '    if not environ.get("JAXMALI_REFERENCE_DIR"):\n'
        '        raise _Refused(2, "export JAXMALI_REFERENCE_DIR=<reference tree>")\n'
    )
    injected = source.replace(anchor, refusal + anchor, 1)
    copy = tmp_path / "launch.py"
    copy.write_text(injected)
    control = _launch_one_rank(copy, tool, env)
    print(
        f"\nlaunch rc {run.returncode}: {run.stdout.strip().splitlines()[-2:]}\n"
        f"control rc {control.returncode}: {control.stderr.strip()[-200:]}"
    )

    assert run.returncode == 0, run.stderr[-2000:]
    assert "ran unset" in run.stdout, run.stdout[-2000:]
    assert source.count(anchor) == 1 and len(injected) == len(source) + len(refusal)
    assert control.returncode == 2, "the control's refusal did not land"
    assert "JAXMALI_REFERENCE_DIR" in control.stderr and "ran" not in control.stdout


def test_a_link_into_compass_s_container_has_an_identity_the_key_follows(tmp_path: Path) -> None:
    """A case holding a link that resolves to nothing has a key, and the key follows the link.

    COMPASS links MALI's executable into a case by a path inside its container, so on the host the
    case holds a link that resolves to nothing. A run reads nothing through it, and its identity in
    the run's key (`inversion.study.experiment_key`) is its target. The key is the same for the same
    case, and changes when the link is pointed elsewhere, when its target appears (it is then the
    target's content), and when a file the run reads changes.

    The clauses fail on either wrong identity: a key that raises on the link fails the first, and
    one that leaves the link out fails the second, as the link pointed elsewhere changes nothing it
    reads.

    Args:
        tmp_path: Where the case is written.
    """
    case = tmp_path / "case"
    case.mkdir()
    (case / "grid.nc").write_bytes(b"one grid")
    link = case / "landice_model"
    link.symlink_to(tmp_path / "container" / "landice_model")
    out = tmp_path / "out"
    out.mkdir()
    config = ExperimentConfig.from_argv(
        ["drv", str(case), "--out-dir", str(out), "--tag", "t"], environ={}
    )

    def key() -> str:
        return experiment_key(config, commit="c", dirty=[])["key_sha256"]

    dangling = key()
    again = key()
    link.unlink()
    link.symlink_to(tmp_path / "elsewhere")
    repointed = key()
    (tmp_path / "elsewhere").write_bytes(b"an executable")
    resolved = key()
    (case / "grid.nc").write_bytes(b"another grid")
    regridded = key()
    print(f"\nkeys: {[k[:12] for k in (dangling, again, repointed, resolved, regridded)]}")

    assert again == dangling, "the same case keyed twice differs"
    assert len({dangling, repointed, resolved, regridded}) == 4, "a change the key does not follow"
