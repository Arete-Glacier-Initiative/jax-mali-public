"""Author an assembly-truth bundle: Albany's assembled system at each Newton iterate.

The bundle is made from Albany's deck alone.

Albany's ``Debug Output`` sublist writes, at each residual evaluation, the pair ``sol-k`` (the
iterate) and ``rhs-k`` (the residual there), from the same call and counters
(``Albany_Application.cpp:1466-1511``), with ``jac-k`` at each Jacobian fill and the row maps. With
``config_output_external_velocity_solver_data = .true.`` the interface also writes the extruded
finite-element mesh (``IceSheet.exo``, ``Interface.cpp:556``). The model's assembly is then held to
these files with no container: its residual at ``sol-k`` against ``rhs-k``, its Jacobian against
``jac-k``.

The Jacobians are pruned to the first, second and last fills; every (sol, rhs) pair is kept.
``output.nc``, the startup output written after the start's front maintenance and the solve, is
kept too: it holds the state the solve saw, where the grid file holds the input before the start's
island removal, calving mask and temperature diagnosis act.

With ``--ascii`` a second pass, with no solve, runs the template with
``config_write_albany_ascii_mesh = .true.``: MALI builds the finite-element grid, writes every field
it hands Albany in Albany's units (``temperature.ascii`` among them: the per-prism values the
viscosity reads, after the interface's averaging over iced vertices), then stops through
``MPAS_LOG_CRIT`` (``mpas_li_velocity_external.F:915-921``), so the pass is judged by its files,
not its exit code. ``--ascii-only`` runs that pass alone, for a template whose handed fields are
the bank and whose solve would be too large to keep.

Run inside the reference's container as ``runner``:
    python author_assembly_truth.py <template_dir> <out_dir> [--ascii | --ascii-only]
"""

import glob
import os
import re
import shutil
import subprocess
import sys

LANDICE_MODEL = "/software/mali/source/components/mpas-albany-landice/landice_model"


def _patch_deck(src: str, dst: str) -> None:
    """Write a copy of an Albany deck with every Debug Output matrix written at each evaluation.

    Args:
        src: The deck read.
        dst: The copy written.
    """
    with open(src) as f:
        text = f.read()
    assert "Debug Output" not in text
    text = text.replace(
        "ANONYMOUS:\n",
        "ANONYMOUS:\n"
        "  Debug Output:\n"
        "    Write Jacobian to MatrixMarket: -1\n"
        "    Write Residual to MatrixMarket: -1\n"
        "    Write Solution to MatrixMarket: -1\n",
        1,
    )
    with open(dst, "w") as f:
        f.write(text)


def _patch_namelist(src: str, dst: str) -> None:
    """Write a copy of a namelist that solves once, writes the solver's mesh and uses one I/O task.

    Args:
        src: The namelist read.
        dst: The copy written.
    """
    with open(src) as f:
        text = f.read()
    text = re.sub(
        r"config_run_duration = '[^']*'", "config_run_duration = '0000-00-00_00:00:00'", text
    )
    text = re.sub(
        r"config_output_external_velocity_solver_data = \.false\.",
        "config_output_external_velocity_solver_data = .true.",
        text,
    )
    if "config_output_external_velocity_solver_data" not in text:
        text = text.replace(
            "&velocity_solver\n",
            "&velocity_solver\n    config_output_external_velocity_solver_data = .true.\n",
            1,
        )
    text = re.sub(r"config_pio_num_iotasks = \d+", "config_pio_num_iotasks = 1", text)
    text = re.sub(r"config_pio_stride = \d+", "config_pio_stride = 1", text)
    with open(dst, "w") as f:
        f.write(text)


def _stage(template: str, work: str) -> None:
    """Copy a template's grids, namelist, streams and patched deck into a fresh work directory.

    Args:
        template: The case template.
        work: The work directory, replaced when it exists.
    """
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    for name in os.listdir(template):
        if name.endswith(".nc") or name in ("namelist.landice", "streams.landice"):
            shutil.copyfile(os.path.join(template, name), os.path.join(work, name))
    _patch_deck(
        os.path.join(template, "albany_input.yaml"), os.path.join(work, "albany_input.yaml")
    )
    _patch_namelist(
        os.path.join(template, "namelist.landice"), os.path.join(work, "namelist.landice")
    )


def _run(work: str, check: bool) -> None:
    """Run MALI at one rank in the work directory.

    Args:
        work: The work directory.
        check: Whether a failed run raises.
    """
    subprocess.run(
        ["mpirun", "-n", "1", LANDICE_MODEL],
        cwd=work,
        check=check,
        env=dict(os.environ, OMPI_MCA_hwloc_base_use_hwthreads_as_cpus="1"),
        capture_output=True,
    )


def _solve_pass(template: str, work: str, out_dir: str) -> None:
    """Run the solve pass and bank its matrices, mesh, deck, namelist, grid and output.

    Args:
        template: The case template.
        work: The work directory.
        out_dir: The bundle directory the pass's files are copied to.
    """
    _stage(template, work)
    _run(work, check=True)
    jacs = sorted(glob.glob(os.path.join(work, "jac-*.mm")))
    keep_jacs = {jacs[0], jacs[1], jacs[-1]} if len(jacs) >= 3 else set(jacs)
    kept = []
    for path in glob.glob(os.path.join(work, "*.mm")) + glob.glob(os.path.join(work, "*.exo")):
        base = os.path.basename(path)
        if base.startswith("jac-") and path not in keep_jacs:
            continue
        shutil.copyfile(path, os.path.join(out_dir, base))
        kept.append(base)
    names = ("albany_input.yaml", "namelist.landice", "landice_grid.nc", "output.nc")
    for name in names:
        if os.path.exists(os.path.join(work, name)):
            shutil.copyfile(os.path.join(work, name), os.path.join(out_dir, name))
    n_pairs = len(glob.glob(os.path.join(out_dir, "sol-*.mm")))
    print(
        f"banked {len(kept)} files, {n_pairs} (sol, rhs) pairs, jacs kept: "
        f"{sorted(b for b in kept if b.startswith('jac-'))}"
    )


def main() -> int:
    """Run the solve pass, the ascii pass or both, as the arguments ask.

    Returns:
        The exit code, 0.
    """
    template, out_dir = sys.argv[1], sys.argv[2]
    ascii_only = "--ascii-only" in sys.argv[3:]
    want_ascii = ascii_only or "--ascii" in sys.argv[3:]
    work = "/tmp/jaxmali-exchange/assemblytruth-work"
    os.makedirs(out_dir, exist_ok=True)
    if not ascii_only:
        _solve_pass(template, work, out_dir)
    if want_ascii:
        _stage(template, work)
        nml_path = os.path.join(work, "namelist.landice")
        with open(nml_path) as f:
            text = f.read()
        text = re.sub(
            r"config_write_albany_ascii_mesh = \.false\.",
            "config_write_albany_ascii_mesh = .true.",
            text,
        )
        assert "config_write_albany_ascii_mesh = .true." in text
        with open(nml_path, "w") as f:
            f.write(text)
        _run(work, check=False)  # terminates via MPAS_LOG_CRIT by design
        ascii_files = glob.glob(os.path.join(work, "*.ascii")) + glob.glob(
            os.path.join(work, "*.msh*")  # albany.msh.<rank>
        )
        assert any(p.endswith("temperature.ascii") for p in ascii_files), (
            "ascii pass produced no temperature.ascii — check log.landice.* in the work dir"
        )
        ascii_dir = os.path.join(out_dir, "ascii")
        os.makedirs(ascii_dir, exist_ok=True)
        for path in ascii_files:
            shutil.copyfile(path, os.path.join(ascii_dir, os.path.basename(path)))
        print(f"banked {len(ascii_files)} ascii-pass files into {ascii_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
