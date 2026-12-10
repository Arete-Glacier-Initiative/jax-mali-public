"""The forcing-stream rule against MALI's applied fields (`fidelity`, 0 solves: MALI ran, we read).

The MALI run, with a per-step stream of the fields MALI applied: **hist08ae05** (``_H08``), the
production case's own two-year base run with only its `ismip6_smb` and `ismip6_TF` streams replaced
by compass's expAE05_08 (306 annual records, `input_interval` 1 yr, `reference_time` 2000-01-01),
MALI at np = 16 2000-01-01 -> 2002-01-01, its outputs banked in the case's `output/` (the per-step
applied fields in `output_forcing_2000.nc` / `output_forcing_2001.nc`).

MALI writes its per-step stream after the step-end read (`mpas_li_core.F:489-509`) and from the end
of the first step (no startup record), so its record k carries the field in force after step k+1.
The rule's record for it is `ForcingStream.record_index(clock)`, the clock the model's own scan
leaves after that step when it runs the schedule (`model.forward`, prescribed mode) with the
composed step-end read (`model.compose(reads=...)`), so the row holds the model, not a re-statement
of the rule. A second row runs the same scan on jax-mali's own two-year run's banked step ends
(``_TWO_YEAR_ARM``, `step_t_days`) and holds them to MALI's. Every compare is bitwise against the
file's records, in MALI's units. It can fail on a read at the step start, a read every step, and
a field held at its initial record (the negative control, asserted to miss).
"""

import dataclasses
import glob
import json
import os
import re
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from jaxmali.core.config import Config
    from jaxmali.core.streams import InputStream

_REF = os.environ.get("JAXMALI_REFERENCE_DIR", "")
_RUNS = os.environ.get("JAXMALI_RUNS_DIR", "")
_FIELDS = ("sfcMassBal", "ismip6shelfMelt_3dThermalForcing")
_H08 = "production/hist_08_2y_ae05"
#: tag -> (case, MALI's per-step files), banked in the case
_FIXTURES = {
    "hist08ae05": (
        lambda: os.path.join(_REF, _H08),
        lambda: os.path.join(_REF, _H08, "output", "output_forcing_*.nc"),
    ),
}
_TWO_YEAR_ARM = "s312_h08ae_fo"


def _mali_records(pattern: str) -> list:
    """MALI's per-step records, ``(days since start, file, record)`` in time order.

    Args:
        pattern: The glob of MALI's per-step files.

    Returns:
        The records.
    """
    from netCDF4 import Dataset

    index = []
    for f in sorted(glob.glob(pattern)):
        with Dataset(f) as m:
            for r, d in enumerate(np.asarray(m["daysSinceStart"][:], float)):
                index.append((d, f, r))
    index.sort()
    return index


def _streams(
    case: str, ends_days: np.ndarray, fields: tuple
) -> tuple["Config", np.ndarray, dict, dict]:
    """The case's configuration, the schedule in seconds, and each field's stream and records.

    Args:
        case: The case directory.
        ends_days: The schedule's step ends, in days since the start.
        fields: The forcing fields.

    Returns:
        The configuration, the step ends in seconds from 0, and per field its stream and the file's
        records over its window.
    """
    from jaxmali.core.config import case_config_from_template
    from jaxmali.core.streams import forcing_stream_for
    from jaxmali.forcing.streams import ForcingStream, field_series

    cfg = case_config_from_template(case)
    ends_s = np.concatenate([[0.0], np.rint(np.asarray(ends_days) * 86400.0)])
    assert (np.diff(ends_s) > 0).all(), "the schedule's steps are not positive"
    span_s = int(ends_s[-1]) + 400 * 86400
    streams, recs = {}, {}
    for v in fields:
        spec = forcing_stream_for(cfg.forcing_streams, v)
        s = ForcingStream(
            cast("InputStream", spec), cfg.start_time, span_s=span_s, do_restart=cfg.do_restart
        )
        streams[v] = s
        recs[v] = field_series(cast("InputStream", spec).path, v, None if s.static else s.window)
    return cfg, ends_s, streams, recs


def _scan_clock(cfg: "Config", ends_s: np.ndarray, streams: dict) -> tuple[list, np.ndarray]:
    """The forcing clock the model's own scan leaves after each step of the schedule.

    The scan runs on a synthetic 3 x 3 mesh with the clocked streams' step-end reads composed.

    Args:
        cfg: The case's configuration.
        ends_s: The step ends in seconds from 0.
        streams: Each field's stream.

    Returns:
        The clocked streams, and the clock after each step.
    """
    import jax.numpy as jnp

    from jaxmali.core.constants import SECONDS_PER_YEAR
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.synthetic import synthetic_planar_mesh
    from jaxmali.model import compose, forward

    clocked = [s for s in dict.fromkeys(streams.values()) if not s.static]
    mesh = synthetic_planar_mesh(3, 3)
    state0 = ModelState(
        H=jnp.zeros(mesh.n_cells),
        u_edge=jnp.zeros(mesh.n_edges),
        forcing_clock=jnp.zeros(len(clocked)),
    )
    traj = forward(
        mesh,
        dataclasses.replace(cfg, adaptive_force_interval=0.0),  # the schedule is given, unclosed
        state0,
        None,
        compose(reads=tuple(clocked)),
        dts=np.diff(ends_s) / SECONDS_PER_YEAR,
        observe=lambda m, s: s.forcing_clock,
    )
    clock = np.asarray(traj.observed)
    return clocked, clock


def rule_records(case: str, ends_days: np.ndarray, fields: tuple = _FIELDS) -> dict:
    """The rule's records on the schedule ``ends_days``, through the model's own scan.

    Per field, ``(stream, rule, main, first, records)``: ``rule[k]`` the record the scan leaves in
    force after step k+1 (what MALI's per-step stream writes there, and what step k+2 applies),
    ``main[k]`` latest-before that step's end, ``first`` the window's first record and ``records``
    the file's records over it. Shared by `_score` and the melt rows (`vs_mali_melt_law.py`).

    Args:
        case: The case directory.
        ends_days: The schedule's step ends, in days since the start.
        fields: The forcing fields.

    Returns:
        Per field, the stream, the rule's and latest-before's records, the window's first record and
        the file's records.
    """
    cfg, ends_s, streams, recs = _streams(case, ends_days, fields)
    clocked, clock = _scan_clock(cfg, ends_s, streams)
    n = len(ends_s) - 1
    out = {}
    for v, s in streams.items():
        if s.static:
            rule = main = np.full(n, s.initial_record)
            first = 0
        else:
            slot = clocked.index(s)
            rule = np.asarray([int(s.record_index(c)) for c in clock[:n, slot]])
            main = np.asarray([int(s.record_index(t)) for t in ends_s[1 : n + 1]])
            first = s.window.start
        out[v] = (s, rule, main, first, recs[v])
    return out


def _score(case: str, index: list, ends_days: np.ndarray, fields: tuple = _FIELDS) -> dict:
    """The rule's record after each step of the schedule ``ends_days``, against MALI's, bitwise.

    Through the model's scan, against MALI's per-step record ``index[k]``, field by field, and the
    negative control beside it: the field held at its initial record, bitwise at ``held_bitwise``.

    Args:
        case: The case directory.
        index: MALI's per-step records, ``(days since start, file, record)``.
        ends_days: The schedule's step ends, in days since the start.
        fields: The forcing fields.

    Returns:
        The case, the record count and the step ends, and per field the counts the rows assert.
    """
    from netCDF4 import Dataset

    ends_s = np.concatenate([[0.0], np.rint(np.asarray(ends_days) * 86400.0)])
    rr = rule_records(case, ends_days, fields)
    n = min(len(index), len(ends_s) - 1)
    out = {"case": case, "n_records": int(n), "ends_days": (ends_s[1:] / 86400).tolist()}
    recs = {v: r[4] for v, r in rr.items()}
    for v, (s, rule, main, first, _) in rr.items():
        rule, main = rule[:n], main[:n]
        bit = np.zeros(n, bool)
        bit_main = np.zeros(n, bool)
        held = np.zeros(n, bool)
        for k in range(n):
            _, f, r = index[k]
            with Dataset(f) as m:
                got = np.asarray(m[v][r], float)
            bit[k] = np.array_equal(got, recs[v][rule[k] - first])
            bit_main[k] = np.array_equal(got, recs[v][min(main[k] - first, len(recs[v]) - 1)])
            held[k] = np.array_equal(got, recs[v][int(s.initial_record) - first])
        out[v] = dict(
            stream=s.name,
            interval=s.spec.input_interval,
            reference_time=s.spec.reference_time,
            static=bool(s.static),
            rule_bitwise=int(bit.sum()),
            record_changes=int(np.count_nonzero(np.diff(rule))),
            main_bitwise=int(bit_main.sum()),
            held_bitwise=int(held.sum()),
            rule_differs_from_main=int(np.count_nonzero(rule != main)),
            first_misses=np.nonzero(~bit)[0][:5].tolist(),
            rule_records=rule.tolist(),
        )
    return out


def _bank(name: str, rep: dict) -> None:
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, f"forcing_streams_vs_mali_{name}.json"), "w") as fh:
        json.dump(rep, fh, indent=1)


@pytest.mark.parametrize("tag", sorted(_FIXTURES))
def test_the_MODELs_forcing_records_are_MALIs_APPLIED_fields_at_every_step(tag: str) -> None:
    """MALI's applied fields are the rule's records at every step.

    Met when every MALI step's SMB and TF are bitwise the rule's records, with at least one SMB and
    one TF record change, and each field held at its initial record misses MALI's at >= 1 step.

    Args:
        tag: The fixture.
    """
    case, pattern = (f() for f in _FIXTURES[tag])
    index = _mali_records(pattern) if _REF else []
    if not index:
        pytest.skip(
            f"environment: {tag} needs JAXMALI_REFERENCE_DIR "
            f"(the case {case} and MALI's per-step files {pattern})"
        )
    rep = _score(case, index, np.asarray([d for d, _, _ in index]))
    _bank(tag, rep)
    n = rep["n_records"]
    for v in _FIELDS:
        assert rep[v]["rule_bitwise"] == n, (
            f"{tag} {v}: the rule's record is MALI's applied field at {rep[v]['rule_bitwise']} of "
            f"{n} steps (first misses {rep[v]['first_misses']})"
        )
        # the mechanism acts, and the negative control (the field held at its initial record)
        # misses MALI's applied field at >= 1 step
        assert rep[v]["record_changes"] >= 1, (
            f"{tag} {v}: the record in force changes {rep[v]['record_changes']} times inside "
            "MALI's window — the fixture's mechanism did not act"
        )
        assert rep[v]["held_bitwise"] < n, (
            f"{tag} {v}: held at its initial record it reads MALI's field at all {n} steps — "
            "the row cannot fail on the record in force"
        )


def test_jaxmalis_TWO_YEAR_ARM_applies_MALIs_forcing_record_at_every_step() -> None:
    """The two-year run of jax-mali takes MALI's steps and leaves MALI's forcing in force.

    On the hist08ae05 case, the forcing each step leaves in force is bitwise MALI's, with at least
    one SMB and one TF change; the initial read (the field step 1 applies, which MALI's per-step
    stream cannot show) is MALI's own logged forced read at the start, against the rule's initial
    record.
    """
    case = os.path.join(_REF, _H08)
    index = _mali_records(os.path.join(case, "output", "output_forcing_*.nc")) if _REF else []
    arm = os.path.join(_RUNS, "perf-2y", _TWO_YEAR_ARM, f"{_TWO_YEAR_ARM}_hist_trajectory.npz")
    if not (index and _RUNS and os.path.exists(arm)):
        pytest.skip(
            "environment: the two-year row needs JAXMALI_REFERENCE_DIR (the fixture and MALI's "
            f"banked per-step forcing) and JAXMALI_RUNS_DIR (the FO arm perf-2y/{_TWO_YEAR_ARM})"
        )
    with np.load(arm) as z:
        ends = np.asarray(z["step_t_days"], float)
    mali_days = np.asarray([d for d, _, _ in index])
    rep = _score(case, index, ends)
    rep["mali_ends_days"] = mali_days.tolist()
    log = os.path.join(case, "output", "log.landice.0000.out")
    forced = re.findall(
        r"Forced an initial read of input stream '(\w+)' from time: (\S+)", open(log).read()
    )
    rep["mali_initial_reads"] = forced
    _bank("two_year", rep)
    assert np.array_equal(np.rint(ends * 86400), np.rint(mali_days * 86400)), (
        f"the arm's step ends {ends.tolist()} are not MALI's {mali_days.tolist()}"
    )
    for v in _FIELDS:
        assert rep[v]["rule_bitwise"] == rep["n_records"] == len(index), (v, rep[v])
    assert rep["sfcMassBal"]["record_changes"] >= 1
    assert rep["ismip6shelfMelt_3dThermalForcing"]["record_changes"] >= 1
    assert (
        dict(forced).get("ismip6_smb") == dict(forced).get("ismip6_TF") == "2000-01-01_00:00:00"
    ), forced
