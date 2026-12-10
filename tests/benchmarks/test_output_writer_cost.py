"""The writer's annual checkpoint is linear in run length, not quadratic.

Three rows, all 0 solves — the trajectory is banked, so every one of these is a pure replay of the
writer over arrays that already exist:

1. **the field set** is MALI's own 20, with every unfilled field declared;
2. **the cost is linear** in the number of records, not quadratic;
3. **the append is bitwise** what a whole-file write produces.

Why a row: the checkpoint's I/O falls outside the run's timed terms, so a cost that grows with every
record shows in no timer.
"""

import os
import types
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast

import netCDF4
import numpy as np
import pytest

from jaxmali.solver.mali.output import (
    OUTPUT_FIELDS,
    append_output_state,
    output_record,
    sigma_depth_average,
    write_output_state,
)

if TYPE_CHECKING:
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec
    from typing import Any

pytestmark = pytest.mark.fidelity


@pytest.fixture(scope="module")
def banked() -> tuple[str, str]:
    """MALI's production run's output directory and its first ``output_state`` file.

    Skips without the reference directory or the staged file.

    Returns:
        ``(output directory, output_state_2000.nc)``.
    """
    ref = os.environ.get("JAXMALI_REFERENCE_DIR")
    if not ref:
        pytest.skip("JAXMALI_REFERENCE_DIR not set — the staged corpus is the comparison")
    out = os.path.join(ref, "production", "hist_08", "output")
    schema = os.path.join(out, "mali_full", "output_state_2000.nc")
    if not os.path.exists(schema):
        pytest.skip("hist_08's MALI output_state_2000.nc is not staged (fixture)")
    return out, schema


def test_the_writer_covers_MALIs_OWN_field_set_with_every_gap_DECLARED(
    banked: tuple[str, str],
) -> None:
    """Every field the writer leaves unfilled is declared, and the declaration is checked.

    Zero is a legitimate value here (MALI's own production output writes `vonMisesStress` as exactly
    zero because `config_calving = 'none'`), so "unfilled" and "correctly zero" would be the same
    empty cell. `FieldSpec.conversion` gives them two distinguishable states, which the round-trip
    gate cannot check: it asserts the fields it wrote come back bitwise, so it is blind to every
    field it does not write.

    **The oracle is MALI'S own file**, not our expectation of it: the `zero` disposition is checked
    against MALI's array, so a field we call "correctly zero" that MALI actually populates fails
    here.

    Args:
        banked: MALI's production output directory and its ``output_state_2000.nc``.
    """
    out, schema = banked
    with netCDF4.Dataset(schema) as src:
        time_varying = {n for n, v in src.variables.items() if "Time" in v.dimensions}

    # ---- 1. The declaration is total over MALI'S own stream ---------------
    undeclared = sorted(time_varying - set(OUTPUT_FIELDS))
    stale = sorted(set(OUTPUT_FIELDS) - time_varying)
    assert not undeclared, (
        f"{undeclared} are time-varying in MALI's output stream and carry NO "
        "disposition. A field with no entry is the silent zero this table exists "
        "to make impossible"
    )
    assert not stale, f"{stale} are declared but are not in MALI's stream — the table is stale"
    assert len(time_varying) == 20, (
        f"MALI's stream has {len(time_varying)} time-varying variables, not the 20 "
        "this table was written against — re-read streams.landice"
    )

    # ---- 2. Every disposition is one of the three, with a reason ----------
    for name, (kind, reason) in OUTPUT_FIELDS.items():
        assert kind in ("filled", "zero", "absent"), f"{name}: unknown disposition {kind!r}"
        # The length rule is scoped to the dispositions that owe a justification.
        # A `filled` field owes only its source, and a true source can be three
        # words ("t_years * 365"); requiring a paragraph there would push padding
        # into the table. `zero` and `absent` are claims — that MALI writes zero,
        # or that the value is not recoverable — and a claim without a reason is
        # the silent gap with a label on it.
        assert reason.strip(), f"{name}: the {kind!r} disposition names no source at all"
        if kind in ("zero", "absent"):
            assert len(reason) >= 60, (
                f"{name}: the {kind!r} disposition carries a {len(reason)}-character "
                "reason. 'absent' owes what it would take; 'zero' owes the receipt"
            )

    # ---- 3. The `zero` claim is checked against MALI, not asserted --------
    with netCDF4.Dataset(schema) as m:
        for name, (kind, _r) in OUTPUT_FIELDS.items():
            a = np.asarray(m[name][:])
            nonzero = 100.0 * np.count_nonzero(a) / a.size
            if kind == "zero":
                assert nonzero == 0.0, (
                    f"{name} is declared 'zero because MALI writes zero', but MALI's "
                    f"own file is {nonzero:.2f}% non-zero. The disposition is wrong "
                    "and the field is being silently dropped"
                )
            elif kind == "filled":
                assert nonzero > 0.0, (
                    f"{name} is declared 'filled', but MALI's own file is entirely "
                    "zero here — filling it cannot be verified against anything"
                )
    counts = {
        k: sum(1 for v in OUTPUT_FIELDS.values() if v[0] == k) for k in ("filled", "zero", "absent")
    }
    print(f"\noutput field set: {counts} of {len(time_varying)} time-varying")
    assert counts["filled"] >= 17, (
        f"only {counts['filled']} fields are filled — the writer shipped with 11 and "
        "this row exists to keep that number from sliding back"
    )


def test_the_annual_checkpoint_is_LINEAR_in_run_length_not_quadratic(
    banked: tuple[str, str], tmp_path: Path
) -> None:
    """The bug, measured as a shape rather than a wall clock.

    A whole-file checkpoint calls `write_output_state` with every record so far, so record *k*
    rewrites *k* records: total work ~ n^2/2. `append_output_state` writes the record alone: total
    work ~ n. This row measures bytes written, not seconds, because bytes are a property of the
    algorithm and seconds are a property of the box (a wall taken with other jobs on the box is not
    a measurement, and this row must be able to run alongside anything).

    The discriminator is the ratio, not the absolute: quadratic growth over n records writes (n+1)/2
    times what linear does, so at n = 16 the whole-file write writes ~8.5x. Asserting a ratio makes
    the row independent of the record size and of the fixture's dimensions.

    Args:
        banked: MALI's production output directory and its ``output_state_2000.nc``.
        tmp_path: A temporary directory.
    """
    out, schema = banked
    with netCDF4.Dataset(schema) as src:
        n_cells = len(src.dimensions["nCells"])
    n = 12
    recs = [
        output_record(
            year=2000 + k,
            t_years=float(k),
            thickness=np.full(n_cells, 100.0 + k),
            bed=np.zeros(n_cells),
            lower_surface=np.zeros(n_cells),
            cell_mask=np.zeros(n_cells, dtype=np.int32),
        )
        for k in range(n)
    ]

    # The instrument is `/proc/self/io`'s `write_bytes` — the bytes this process actually sends to
    # the block layer.
    #
    # Its first version measured file-size growth and could not fail, which is worth recording
    # because it is the shape of a gate that cannot fail. `size - prev` is invisible to a rewrite in
    # place: an injected `append` that re-wrote every record already on disk left the file the same
    # size and the row passed. Bytes-to-disk is the quantity the bug is about, and it is also immune
    # to contention in a way a wall clock is not.
    def _written() -> int:
        os.sync()
        for line in open("/proc/self/io"):
            if line.startswith("write_bytes:"):
                return int(line.split()[1])
        pytest.skip("/proc/self/io carries no write_bytes on this kernel (environment)")

    # The whole-file shape: rewrite everything so far, once per record.
    incremental_written, whole_written = _bytes_written_whole_and_incremental(
        _written, n, recs, schema, tmp_path
    )

    ratio = whole_written / max(incremental_written, 1)
    print(
        f"\ncheckpoint cost over {n} records: whole-file {whole_written / 1e6:.1f} MB written, "
        f"incremental {incremental_written / 1e6:.1f} MB, ratio {ratio:.2f}x "
        f"(quadratic predicts ~{(n + 1) / 2:.1f}x)"
    )
    # ---- coverage: the fixture must be able to show the difference --------
    assert n >= 8, "too few records for the two shapes to separate"
    assert whole_written > 0 and incremental_written > 0
    # The whole-file write's total must show the quadratic signature; the incremental one must not.
    assert ratio > 3.0, (
        f"the whole-file write cost only {ratio:.2f}x the incremental one over "
        f"{n} records — this fixture cannot distinguish O(n^2) from O(n) and the row "
        "proves nothing"
    )
    # And the incremental PATH is flat: the last record must cost about what the first did.
    # This is the clause that catches a rewrite-in-place, which the ratio alone
    # cannot: a quadratic append with a constant file size still shows a per-record
    # cost that climbs with how much is already there.
    _assert_the_per_record_bytes_are_flat(_written, n, recs, schema, tmp_path)


def _assert_the_per_record_bytes_are_flat(
    _written: Callable[[], int], n: int, recs: list, schema: str, tmp_path: Path
) -> None:
    """Assert each appended record writes about as many bytes as the first.

    Args:
        _written: The bytes this process has written so far.
        n: The number of records.
        recs: The records.
        schema: MALI's ``output_state`` file whose grid the writer copies.
        tmp_path: A temporary directory.
    """
    flat_path = str(tmp_path / "flat.nc")
    per_record = []
    for k in range(n):
        before = _written()
        append_output_state(flat_path, [recs[k]], schema_from=schema)
        per_record.append(_written() - before)
    first, last = per_record[1], per_record[-1]
    print(f"  per-record bytes: {[b // 1024 for b in per_record]} KiB")
    assert last <= 2.0 * first, (
        f"appending record {n} wrote {last} bytes against {first} for record 1 — the "
        "per-record cost grows with the file, so the write is not incremental"
    )


def _bytes_written_whole_and_incremental(
    _written: Callable[[], int], n: int, recs: list, schema: str, tmp_path: Path
) -> tuple:
    """Bytes written by the whole-file checkpoint and by the append, over ``n`` records.

    Args:
        _written: The bytes this process has written so far.
        n: The number of records.
        recs: The records.
        schema: MALI's ``output_state`` file whose grid the writer copies.
        tmp_path: A temporary directory.

    Returns:
        ``(incremental_written, whole_written)``.
    """
    whole_path = str(tmp_path / "whole_file.nc")
    b0 = _written()
    for k in range(n):
        write_output_state(whole_path, recs[: k + 1], schema_from=schema)
    whole_written = _written() - b0
    # The incremental shape: append the record alone.
    incremental_path = str(tmp_path / "incremental.nc")
    b1 = _written()
    for k in range(n):
        append_output_state(incremental_path, [recs[k]], schema_from=schema)
    incremental_written = _written() - b1
    return incremental_written, whole_written


def test_the_incremental_write_is_BITWISE_the_whole_file_write(
    banked: tuple[str, str], tmp_path: Path
) -> None:
    """The correctness half, and it is what makes the speed-up admissible.

    A faster writer that produces a different file is not a fix. Every variable,
    including the static mesh block and the nul-padded `xtime`, must come back
    byte-for-byte identical whichever path wrote it.

    Args:
        banked: MALI's production output directory and its ``output_state_2000.nc``.
        tmp_path: A temporary directory.
    """
    out, schema = banked
    with netCDF4.Dataset(schema) as src:
        n_cells = len(src.dimensions["nCells"])
        n_iface = len(src.dimensions["nVertInterfaces"])
        n_vert = len(src.dimensions["nVertices"])
    incr, recs, whole = _write_random_records_whole_and_appended(
        n_cells, n_iface, n_vert, schema, tmp_path
    )

    _assert_the_append_is_the_whole_write(incr, recs, whole)

    # ---- the row must be able to fail -------------------------------------
    # Without this, an empty `differing` could mean "identical" or "compared
    # nothing" — and the original round-trip gate failed in exactly that way, by
    # only ever looking at the fields it had written.
    _assert_a_perturbed_write_differs(recs, schema, tmp_path, whole)


def _assert_a_perturbed_write_differs(recs: list, schema: str, tmp_path: Path, whole: str) -> None:
    """Assert a write of perturbed records differs in that field alone.

    Args:
        recs: The records.
        schema: MALI's ``output_state`` file whose grid the writer copies.
        tmp_path: A temporary directory.
        whole: The file written whole.
    """
    other = str(tmp_path / "other.nc")
    perturbed = [dict(r) for r in recs]
    perturbed[1]["thickness"] = np.asarray(perturbed[1]["thickness"]) + 1.0
    write_output_state(other, perturbed, schema_from=schema)
    with netCDF4.Dataset(whole) as a, netCDF4.Dataset(other) as b:
        found = [
            n for n in a.variables if not np.array_equal(np.asarray(a[n][:]), np.asarray(b[n][:]))
        ]
    assert found == ["thickness"], (
        f"a one-metre perturbation of record 1's thickness was seen in {found} — the "
        "comparison is not reading the arrays it claims to"
    )


def _assert_the_append_is_the_whole_write(incr: str, recs: list, whole: str) -> None:
    """Assert the appended file is bitwise the whole-file write.

    Args:
        incr: The file written record by record.
        recs: The records.
        whole: The file written whole.
    """
    differing = []
    with netCDF4.Dataset(whole) as a, netCDF4.Dataset(incr) as b:
        assert set(a.variables) == set(b.variables)
        for name in a.variables:
            x, y = np.asarray(a[name][:]), np.asarray(b[name][:])
            if x.shape != y.shape or not np.array_equal(x, y):
                differing.append(name)
    n_supplied = len(set(recs[0])) if recs else 0
    print(f"\nappend-vs-whole: {n_supplied} fields supplied, differing {differing}")
    assert not differing, (
        f"{differing} differ between the whole-file write and the incremental one. "
        "A faster writer that produces a different file is not a fix"
    )


def _write_random_records_whole_and_appended(
    n_cells: int, n_iface: int, n_vert: int, schema: str, tmp_path: Path
) -> tuple:
    """Write random records on the schema's grid whole and appended one by one.

    Args:
        n_cells: The grid's cell count.
        n_iface: The grid's vertical interface count.
        n_vert: The grid's vertex count.
        schema: MALI's ``output_state`` file whose grid the writer copies.
        tmp_path: A temporary directory.

    Returns:
        ``(incr, recs, whole)``.
    """
    rng = np.random.default_rng(0)
    fracs = np.full(n_iface - 1, 1.0 / (n_iface - 1))
    recs = [
        output_record(
            year=2000 + k,
            t_years=float(k),
            thickness=rng.random(n_cells),
            bed=rng.random(n_cells),
            lower_surface=rng.random(n_cells),
            cell_mask=rng.integers(0, 512, n_cells).astype(np.int32),
            vertex_mask=rng.integers(0, 512, n_vert).astype(np.int32),
            damage=rng.random(n_cells),
            u_pair=(rng.random((n_cells, n_iface)), rng.random((n_cells, n_iface))),
            layer_fractions=fracs,
            surface_temperature=rng.random(n_cells),
            basal_temperature=rng.random(n_cells),
            deltat=float(k) * 1000.0,
        )
        for k in range(3)
    ]
    whole = str(tmp_path / "whole.nc")
    incr = str(tmp_path / "incr.nc")
    write_output_state(whole, recs, schema_from=schema)
    for r in recs:
        append_output_state(incr, [r], schema_from=schema)
    return incr, recs, whole


def test_the_sigma_depth_average_is_MALIs_not_a_mean_over_interfaces() -> None:
    """Check `xvelmean` is the sigma-weighted average of layer midpoints.

    A plain mean over interfaces is a different quantity on a non-uniform sigma grid.

    The discriminator is a non-uniform grid, which is why the fixture uses one:
    with equal layer fractions the two agree except at the end interfaces, so a
    uniform fixture would pass whichever the code computed.
    """
    # 4 interfaces, 3 layers, deliberately uneven.
    u = np.array([[0.0, 1.0, 2.0, 3.0]])
    fracs = np.array([0.7, 0.2, 0.1])
    got = sigma_depth_average(u, fracs)
    want = 0.7 * 0.5 + 0.2 * 1.5 + 0.1 * 2.5  # midpoints 0.5, 1.5, 2.5
    assert np.allclose(got, want), f"{got} != {want}"
    naive = u.mean(axis=-1)
    assert not np.allclose(got, naive), (
        "the sigma average equals a plain mean over interfaces on this fixture, so "
        "the row cannot tell the two apart — use a more uneven grid"
    )
    print(f"\nsigma average {got.ravel()[0]:.4f} vs plain interface mean {naive.ravel()[0]:.4f}")
    with pytest.raises(ValueError, match="interfaces"):
        sigma_depth_average(u, np.ones(9))


def test_the_banked_run_directories_conform_and_their_supersessions_are_NAMED() -> None:
    """The run contract against the real thing: the two banked 15-year run directories.

    They are the first two conforming runs, and this row makes that a checked claim rather than a
    sentence; it is why the contract is a declaration (`RUN_CONTRACT`) rather than whatever a
    launcher script happens to write.
    """
    import importlib.util
    import pathlib

    from jaxmali.validation.conformance import RUN_CONTRACT, check_run_directory

    # The runs live under the data root's `artifacts/` (`conftest.data_root`, `$JAXMALI_DATA`).
    _spec = importlib.util.spec_from_file_location(
        "_jaxmali_tests_conftest_writer",
        pathlib.Path(__file__).resolve().parents[1] / "conftest.py",
    )
    _ct = importlib.util.module_from_spec(cast("ModuleSpec", _spec))
    cast("Loader", cast("ModuleSpec", _spec).loader).exec_module(_ct)
    root = pathlib.Path(_ct.data_root() or "/nonexistent") / "artifacts"
    dirs = sorted(str(p) for p in (root.glob("postfix-*-15y") if root.exists() else []))
    if not dirs:
        pytest.skip(
            f"no banked 15-year run directories under {root} — this fixture has no "
            "conforming run to check the contract against (staging is the cost)"
        )

    rows = {d: check_run_directory(d) for d in dirs}
    n_all = len(RUN_CONTRACT)
    for d, got in rows.items():
        name, n_ok = os.path.basename(d), len(got["present"])
        print(f"\n{name}: {n_ok}/{n_all} present, commit {got['commit']}")
    assert len(dirs) >= 2, (
        f"only {len(dirs)} banked run dir(s) — the record names TWO as the first conforming "
        "runs, and one arm cannot show the contract holds across backends"
    )
    for d, got in rows.items():
        assert got["missing"] == [], f"{os.path.basename(d)} is missing {got['missing']}"
        assert got["commit"], (
            f"{os.path.basename(d)}/meta.txt records no commit — its numbers are "
            "attributed to nothing, which is worse than having no meta at all"
        )


def _bank_module() -> ModuleType:
    """The run's trajectory bank's module (`runtime.records`).

    Returns:
        The module.
    """
    from jaxmali.runtime import records

    return records


def _synthetic_trajectory(
    n_records: int, n_cells: int = 4096, n_layers: int = 5
) -> tuple[dict, dict]:
    """The driver's growing/static/small split, in miniature and deterministic.

    Args:
        n_records: The number of records.
        n_cells: The cell count.
        n_layers: The layer count.

    Returns:
        ``(growing arrays, index)``.
    """
    rng = np.random.default_rng(20260904)
    growing = {
        "thickness": rng.standard_normal((n_records, n_cells)),
        "temperature": rng.standard_normal((n_records, n_layers, n_cells)),
        "step_thickness": rng.standard_normal((2 * n_records, n_cells)),
    }
    index = {
        "t_years": np.arange(n_records, dtype=float),
        "wall_s": rng.standard_normal(n_records),
        "bed": rng.standard_normal(n_cells),
        "solve_ledger": np.asarray('[{"newton": 1}]'),
        "n_years": np.asarray(n_records - 1),
    }
    return growing, index


def test_the_npz_checkpoint_is_LINEAR_in_run_length_and_the_crash_path_is_BITWISE(
    tmp_path: Path,
) -> None:
    """The npz checkpoint, held the same way as the `.nc`.

    A whole-file `np.savez` of the accumulated trajectory every interval writes k years at record k.
    `TrajectoryBank` writes only the new rows per call and the whole file once at the end.

    Three clauses, and the instrument is bytes to the block layer (`/proc/self/io`), not a wall
    clock, the same choice the `.nc` row makes:
    1. Ratio: over n records the whole-file shape writes ~(n+1)/2 times the bank;
    2. Flat: the last checkpoint costs about what the first did (this clause catches a
       rewrite-in-place the ratio cannot);
    3. Bitwise, both ways: `finalize()`'s whole file equals a plain `np.savez` of the same arrays
       key for key, and `assemble()` of the parts left on disk before finalize equals it too — the
       crash path and the normal path produce one file. A bank that dropped or reordered a row-block
       would fail here and nowhere else.

    Args:
        tmp_path: A temporary directory.
    """
    traj = _the_synthetic_trajectory()

    def _written() -> int:
        os.sync()
        for line in open("/proc/self/io"):
            if line.startswith("write_bytes:"):
                return int(line.split()[1])
        pytest.skip("/proc/self/io carries no write_bytes on this kernel (environment)")

    _index_at, _prefix, whole_written = _bytes_written_by_the_whole_file(_written, tmp_path, traj)

    # ---- the bank's shape: the delta per interval, the whole file once ----------
    bank_run = _bytes_written_by_the_trajectory_bank(_index_at, _prefix, _written, tmp_path, traj)

    ratio = whole_written / max(bank_run.incremental_written, 1)
    print(
        f"\nnpz checkpoint over {traj.n} records: whole-file {whole_written / 1e6:.1f} MB "
        f"written, bank {bank_run.incremental_written / 1e6:.1f} MB (incl. the final whole file), "
        f"ratio {ratio:.2f}x; per-call KiB {[b // 1024 for b in bank_run.per_call]}"
    )
    assert traj.n >= 8
    assert whole_written > 0 and bank_run.incremental_written > 0
    assert ratio > 3.0, (
        f"the whole-file write cost only {ratio:.2f}x the bank over {traj.n} records — "
        "this fixture cannot distinguish O(n^2) from O(n)"
    )
    assert bank_run.per_call[-1] <= 2.0 * bank_run.per_call[1], (
        f"checkpoint {traj.n} wrote {bank_run.per_call[-1]} bytes against {bank_run.per_call[1]} "
        "for checkpoint 1 — the per-call cost grows with what is already banked"
    )
    assert not os.path.exists(bank_run.bank.parts_dir), "finalize left the parts behind"

    # ---- bitwise, both ways --------------------------------------------------
    _assert_the_crash_path_is_bitwise(_index_at, bank_run, traj)


def _assert_the_crash_path_is_bitwise(
    _index_at: Callable[[int], dict], bank_run: types.SimpleNamespace, traj: types.SimpleNamespace
) -> None:
    """Assert the finalized file and the assembled parts are the whole trajectory, bitwise.

    Args:
        _index_at: The index entries after a record.
        bank_run: The trajectory bank's bytes and outputs.
        traj: The bank's module and the synthetic trajectory.
    """
    ref = {**traj.growing, **_index_at(traj.n - 1)}
    with np.load(bank_run.incremental_path, allow_pickle=False) as z:
        assert set(z.files) == set(ref)
        for k in ref:
            assert np.array_equal(z[k], np.asarray(ref[k])), f"finalize: {k} differs"
    assert set(bank_run.assembled) == set(ref), (
        f"assemble keys {sorted(bank_run.assembled)} vs {sorted(ref)}"
    )
    for k in ref:
        assert bank_run.assembled[k].shape == np.asarray(ref[k]).shape and np.array_equal(
            bank_run.assembled[k], np.asarray(ref[k])
        ), f"assemble: {k} differs from the whole file"


def _bytes_written_by_the_trajectory_bank(
    _index_at: Callable[[int], dict],
    _prefix: Callable[[str, np.ndarray, int], np.ndarray],
    _written: Callable[[], int],
    tmp_path: Path,
    traj: types.SimpleNamespace,
) -> types.SimpleNamespace:
    """Bytes written by ``TrajectoryBank`` per call and in all, and its crash-path read.

    Args:
        _index_at: The index entries after a record.
        _prefix: A growing array's rows after a record.
        _written: The bytes this process has written so far.
        tmp_path: A temporary directory.
        traj: The bank's module and the synthetic trajectory.

    Returns:
        ``assembled``, ``bank``, ``incremental_path``, ``incremental_written``, ``per_call``, by
        name.
    """
    incremental_path = str(tmp_path / "bank.npz")
    bank = traj.bank_mod.TrajectoryBank(incremental_path)
    per_call = []
    b1 = _written()
    for r in range(traj.n):
        before = _written()
        n_new = bank.checkpoint(
            {k: _prefix(k, v, r) for k, v in traj.growing.items()}, _index_at(r)
        )
        assert n_new == 4, f"call {r} banked {n_new} rows (1 + 1 + 2 expected)"
        per_call.append(_written() - before)
    # the crash path, read before finalize removes the parts
    assembled = traj.bank_mod.TrajectoryBank.assemble(bank.parts_dir)
    bank.finalize(traj.growing, _index_at(traj.n - 1))
    incremental_written = _written() - b1
    return types.SimpleNamespace(
        assembled=assembled,
        bank=bank,
        incremental_path=incremental_path,
        incremental_written=incremental_written,
        per_call=per_call,
    )


def _bytes_written_by_the_whole_file(
    _written: Callable[[], int], tmp_path: Path, traj: types.SimpleNamespace
) -> tuple:
    """Bytes written by the whole-file ``np.savez`` checkpoint at every record.

    Args:
        _written: The bytes this process has written so far.
        tmp_path: A temporary directory.
        traj: The bank's module and the synthetic trajectory.

    Returns:
        ``(_index_at, _prefix, whole_written)``.
    """

    def _prefix(
        k: str, arr: np.ndarray, r: int
    ) -> np.ndarray:  # the driver's lists after r+1 records
        rows = (r + 1) * (2 if k == "step_thickness" else 1)
        return arr[:rows]

    def _index_at(r: int) -> dict:
        return {
            **traj.index,
            "t_years": traj.index["t_years"][: r + 1],
            "wall_s": traj.index["wall_s"][: r + 1],
        }

    # ---- the whole-file shape: the whole file, every interval -------------------
    whole_path = str(tmp_path / "whole_file.npz")
    b0 = _written()
    for r in range(traj.n):
        np.savez(
            whole_path,
            **cast("dict[str, Any]", {k: _prefix(k, v, r) for k, v in traj.growing.items()}),
            **cast("dict[str, Any]", _index_at(r)),
        )
    whole_written = _written() - b0
    return _index_at, _prefix, whole_written


def _the_synthetic_trajectory() -> types.SimpleNamespace:
    """The bank's module and a synthetic trajectory of 16 records.

    Returns:
        ``bank_mod``, ``growing``, ``index``, ``n``, by name.
    """
    bank_mod = _bank_module()
    n = 16  # whole-file ~ n(n+1)/2 blocks, bank ~ 2n (parts + one whole file): 4.25x predicted
    growing, index = _synthetic_trajectory(n)
    return types.SimpleNamespace(bank_mod=bank_mod, growing=growing, index=index, n=n)


@pytest.mark.skipif(
    not os.path.exists("/proc/self/clear_refs"), reason="environment: no VmHWM reset"
)
def test_the_npz_checkpoint_MEMORY_is_O_new_rows_and_the_stacked_list_is_the_control(
    tmp_path: Path,
) -> None:
    """Memory per call.

    The bytes row above certifies O(new records) bytes and the same wall. Stacking the whole record
    list into a fresh array on every interval (`np.asarray(Hs)`) before handing it to the bank would
    make the memory per call O(run length), growing with the record count. The bank takes the
    caller's list and stacks only the rows past `done`.

    Instrument: the per-call peak above the floor (`VmHWM` reset via `/proc/self/clear_refs`), on
    records big enough (12 MB each) that a stacked copy of k records is unmistakable against the
    interpreter's own noise. Two arms on the same records: the bank fed the list and the bank fed
    `np.asarray(list)` (the stacked spelling: the negative control, which is what makes the
    assertion able to fire). Each arm runs in a fresh interpreter, so the peak is the bank's and
    not absorbed by memory an earlier row left freed but resident in the worker.

    Args:
        tmp_path: A temporary directory.
    """
    n, n_cells = 12, 1_500_000  # 12 MB per f8 record
    rec_mb = n_cells * 8 / 1024.0**2
    p_list = _peak_series_in_a_fresh_process("list", n, n_cells, tmp_path)
    p_stack = _peak_series_in_a_fresh_process("stacked", n, n_cells, tmp_path)
    print(
        f"\nrecord {rec_mb:.1f} MB; per-call peak MB, list-fed: {[round(p) for p in p_list]}; "
        f"stacked (control): {[round(p) for p in p_stack]}"
    )
    # Coverage: the control grows with the record count — at least half of k records
    assert p_stack[-1] >= 0.5 * n * rec_mb, (
        f"the stacked control peaked at only {p_stack[-1]:.0f} MB at record {n} against "
        f"{n * rec_mb:.0f} MB of records — this row cannot see an O(n) stack"
    )
    # The claim: the list-fed bank's peak does not grow with what is already banked
    assert p_list[-1] <= 3.0 * rec_mb, (
        f"checkpoint {n} peaked at {p_list[-1]:.0f} MB for one new {rec_mb:.0f} MB record — "
        "the per-call MEMORY grows with the run length"
    )


#: one arm of the checkpoint memory row, run in a fresh interpreter: argv is the arm (``list`` or
#: ``stacked``), the record count, the cell count and the output directory; it prints the per-call
#: peaks in MB as JSON
_PEAK_SERIES_SCRIPT = """
import json
import sys

import numpy as np

from jaxmali.runtime import records

arm, n, n_cells, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rng = np.random.default_rng(20260906)
recs = [rng.standard_normal(n_cells) for _ in range(n)]


def status_kb(key):
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1])
    return 0


bank = records.TrajectoryBank(f"{out}/{arm}.npz")
peaks = []
for r in range(n):
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")
    r0 = status_kb("VmRSS:")
    rows = recs[: r + 1] if arm == "list" else np.asarray(recs[: r + 1])
    bank.checkpoint({"thickness": rows}, {"t": np.arange(r + 1)})
    peaks.append((status_kb("VmHWM:") - r0) / 1024.0)
print(json.dumps(peaks))
"""


def _peak_series_in_a_fresh_process(arm: str, n: int, n_cells: int, tmp_path: Path) -> list[float]:
    """The per-call peak resident memory of a bank fed one arm's records, in a fresh interpreter.

    Args:
        arm: ``list`` (the bank fed the caller's list) or ``stacked`` (fed ``np.asarray`` of it).
        n: The number of records.
        n_cells: The cells in a record.
        tmp_path: A temporary directory.

    Returns:
        The peak above the floor at each checkpoint, in MB.
    """
    import json
    import subprocess
    import sys

    import jaxmali

    src = str(Path(jaxmali.__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": src}
    done = subprocess.run(
        [sys.executable, "-c", _PEAK_SERIES_SCRIPT, arm, str(n), str(n_cells), str(tmp_path)],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return [float(p) for p in json.loads(done.stdout.strip().splitlines()[-1])]
