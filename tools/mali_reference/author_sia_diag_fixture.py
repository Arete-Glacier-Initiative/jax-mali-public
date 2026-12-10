"""Author the SIA diagnostic reference: MALI's SIA solve at EISMINT2 record states, run for no time.

For each requested record of the EISMINT2 decomposition case's one-rank output, the grid's
thickness and temperature are set to the record's, MALI runs for no time (its SIA velocity is solved
at the start and written by the startup write), and the one-record output is banked with
``normalVelocity`` added to the output stream, which the harvested case did not write. The banked
``normalVelocity`` and ``flowParamA`` are the references the model's SIA solver is held to.

Run inside the reference's container as ``runner``:
    python author_sia_diag_fixture.py <bundle_1proc_run_dir> <out_bundle_dir> [records...]
"""

import json
import os
import shutil
import subprocess
import sys

import netCDF4
import numpy as np

LANDICE_MODEL = "/software/mali/source/components/mpas-albany-landice/landice_model"
WORK = "/tmp/jaxmali-exchange/siadiag-work"


def _doctor_grid(src_grid: str, output_nc: str, record: int, dst_grid: str) -> None:
    """Copy a grid with its thickness and temperature set to an output record's.

    Args:
        src_grid: The grid read.
        output_nc: The output whose record is read.
        record: The record.
        dst_grid: The copy written.
    """
    shutil.copyfile(src_grid, dst_grid)
    with netCDF4.Dataset(output_nc) as out, netCDF4.Dataset(dst_grid, "a") as g:
        g["thickness"][0, :] = out["thickness"][record, :]
        g["temperature"][0, :, :] = out["temperature"][record, :, :]


def _zero_duration_namelist(src: str, dst: str) -> None:
    """Copy a namelist that runs for no time.

    Args:
        src: The namelist read.
        dst: The copy written.
    """
    with open(src) as f:
        text = f.read()
    text = text.replace(
        "config_run_duration = '3000-00-00_00:00:00'",
        "config_run_duration = '0000-00-00_00:00:00'",
    )
    assert "0000-00-00_00:00:00" in text, "run_duration rewrite failed"
    with open(dst, "w") as f:
        f.write(text)


def _streams_with_normal_velocity(src: str, dst: str) -> None:
    """Copy a streams file whose output also writes ``normalVelocity``.

    Args:
        src: The streams file read.
        dst: The copy written.
    """
    with open(src) as f:
        text = f.read()
    marker = '    <var name="flowParamA"/>'
    assert marker in text and "normalVelocity" not in text
    text = text.replace(marker, marker + '\n    <var name="normalVelocity"/>', 1)
    with open(dst, "w") as f:
        f.write(text)


def main() -> int:
    """Solve and bank each requested record.

    Returns:
        The exit code, 0.
    """
    run_dir, out_bundle = sys.argv[1], sys.argv[2]
    records = [int(r) for r in sys.argv[3:]] or [0, 15, 30]
    src_output = os.path.join(run_dir, "output.nc")
    for rec in records:
        work = os.path.join(WORK, f"rec{rec:02d}")
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        _doctor_grid(
            os.path.join(run_dir, "landice_grid.nc"),
            src_output,
            rec,
            os.path.join(work, "initial_condition.nc"),
        )
        _zero_duration_namelist(
            os.path.join(run_dir, "namelist.landice"), os.path.join(work, "namelist.landice")
        )
        _streams_with_normal_velocity(
            os.path.join(run_dir, "streams.landice"), os.path.join(work, "streams.landice")
        )
        subprocess.run(
            ["mpirun", "-n", "1", LANDICE_MODEL],
            cwd=work,
            check=True,
            env=dict(os.environ, OMPI_MCA_hwloc_base_use_hwthreads_as_cpus="1"),
            capture_output=True,
        )
        dst = os.path.join(out_bundle, f"rec{rec:02d}")
        os.makedirs(dst, exist_ok=True)
        for name in (
            "initial_condition.nc",
            "output.nc",
            "namelist.landice",
        ):
            shutil.copyfile(os.path.join(work, name), os.path.join(dst, name))
        with netCDF4.Dataset(os.path.join(dst, "output.nc")) as ds:
            u = ds["normalVelocity"][0]
            print(f"rec{rec:02d}: normalVelocity max |u| = {np.abs(u).max():.6e} m/s")
    with open(os.path.join(out_bundle, "manifest.json"), "w") as f:
        json.dump(
            dict(
                authored_by="author_sia_diag_fixture.py",
                base="eismint2_decomposition_test 1proc_run",
                records=records,
                note="zero-duration SIA diagnostic solves at doctored record states; "
                "normalVelocity added to the output stream",
            ),
            f,
            indent=1,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
