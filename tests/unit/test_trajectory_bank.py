"""The trajectory bank holds one interval, and its file is streamed.

`runtime.records.TrajectoryBank` is the run's npz checkpoint. A whole-run list (`Hs`, `step_H`, the
thermal series …) kept in memory grows by every stored record, which on a continental mesh over a
century is GBs, and stacking each list whole at the end doubles it. So a stored row leaves the
caller's list (its length is kept: that is how the bank counts what is on disk), and `finalize`
streams each growing member from the parts.

The row runs on literal inputs: four checkpoints of a driver-shaped trajectory, the lists the driver
hands over. Can fail: a row kept in memory after it is on disk, a block streamed out of order or
under the wrong dtype (one key mixes float32 and float64 records, as a stacked list promotes), a
placeholder member lost, the crash path and the normal path two files.
"""

import os
import zipfile
from types import ModuleType
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from typing import Any


def _bank_module() -> ModuleType:
    from jaxmali.runtime import records

    return records


def _assert_the_file_is(path: str, ref: dict[str, np.ndarray]) -> None:
    """The bank's file holds ``ref``'s members in order, each with its dtype, shape and values.

    Args:
        path: The bank's file.
        ref: The members expected, in the file's order.
    """
    with zipfile.ZipFile(path) as zf:  # np.savez's member order: growing, then index
        assert zf.namelist() == [k + ".npy" for k in ref]
    with np.load(path, allow_pickle=False) as z:
        for k, v in ref.items():
            got = z[k]
            assert got.dtype == v.dtype and got.shape == v.shape, (k, got.dtype, got.shape)
            assert np.array_equal(got, v), k


def _assert_the_crash_path_is(
    tb: ModuleType,
    d: str,
    kept: dict[str, list[np.ndarray]],
    times: list[float],
    ref: dict[str, np.ndarray],
) -> None:
    """A bank assembled from its parts, as after a crash, holds ``ref``'s growing members.

    Args:
        tb: The module that defines the bank.
        d: The directory the bank's file is written in.
        kept: The records the driver handed over, by key.
        times: The checkpoints' times.
        ref: The members expected.
    """
    bank2 = tb.TrajectoryBank(os.path.join(d, "y.npz"))
    lists = {k: [a.copy() for a in v] for k, v in kept.items()}
    bank2.checkpoint(
        {"thickness": lists["thickness"], "step_thickness": lists["step_thickness"]},
        {"t_years": np.asarray(times)},
    )
    crash = tb.TrajectoryBank.assemble(bank2.parts_dir)
    for k in ("thickness", "step_thickness"):
        assert crash[k].dtype == ref[k].dtype and np.array_equal(crash[k], ref[k]), k


def test_a_BANKED_row_LEAVES_the_drivers_list_and_the_STREAMED_file_is_the_STACKED_one() -> None:
    """A banked row leaves the driver's list, and the streamed file is the stacked one."""
    tb = _bank_module()
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x_hist_trajectory.npz")
        bank = tb.TrajectoryBank(path)
        Hs, step_H, tbmb, kept = cast(
            "tuple[list[Any], list[Any], list[Any], dict[str, list[Any]]]",
            ([], [], [], {"thickness": [], "step_thickness": [], "tb": []}),
        )
        times = []
        for r in range(4):
            h = np.full(5, 10.0 * r) + np.arange(5)
            Hs.append(h.copy())
            kept["thickness"].append(h.copy())
            for s in range(r + 1):  # a different count of steps per interval
                v = np.arange(5, dtype=np.float32 if r == 1 else np.float64) + 10 * r + s
                step_H.append(v.copy())
                kept["step_thickness"].append(v.copy())
            t = np.linspace(0.0, 1.0, 5) * (r + 1)
            tbmb.append(t.copy())
            kept["tb"].append(t.copy())
            times.append(float(r))
            growing = {
                "thickness": Hs,
                "step_thickness": step_H if step_H else np.zeros((0, 0)),
                "step_u_edge": np.zeros((0, 0)),  # a placeholder, never banked
                "thermal_bmb_series": tbmb if tbmb else np.zeros((0, 0)),
            }
            index = {"t_years": np.asarray(times), "ledger": np.asarray('[{"newton": 3}]')}
            if r < 3:
                bank.checkpoint(growing, index)
                # what is on disk is no longer in memory, and the list's length counts it
                assert len(Hs) == r + 1 and all(x is None for x in Hs)
                assert all(x is None for x in step_H) and all(x is None for x in tbmb)
        # the last interval's rows are still in memory: finalize banks them, then streams
        assert Hs[-1] is not None
        assembled_before = tb.TrajectoryBank.assemble(bank.parts_dir)
        assert assembled_before["thickness"].shape == (3, 5)
        bank.finalize(growing, index)
        assert not os.path.exists(bank.parts_dir), "finalize left the parts behind"
        ref = {
            "thickness": np.asarray(kept["thickness"]),
            "step_thickness": np.asarray(kept["step_thickness"]),
            "step_u_edge": np.zeros((0, 0)),
            "thermal_bmb_series": np.asarray(kept["tb"]),
            **index,
        }
        assert ref["step_thickness"].dtype == np.float64 and ref["step_thickness"].shape == (10, 5)
        _assert_the_file_is(path, ref)
        # the crash path is the same file: assemble over the parts the last call left
        _assert_the_crash_path_is(tb, d, kept, times, ref)
    # Coverage: the records differ block to block, so a reordered stream could not pass
    assert len({tuple(r) for r in ref["step_thickness"].tolist()}) == 10
