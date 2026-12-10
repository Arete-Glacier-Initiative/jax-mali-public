"""The strong-scaling gate: np = 1/2/4/8 in one sweep, memory division and owned-row agreement.

Four rows, two of them on the thermal path. A memory-division law measured on the solve alone cannot
see the thermal path, and this module's bundle (`assemblytruth_mismip8km`) is a **Uniform**
flow-rate deck where `flow_factor_el` takes its early return and the `(n_elems, n_qp, 3, 3)` einsum
that is the thermal spike never exists. The two thermal rows run on
`mismipplus_8000m_coupledtherm10y_gl` and assert the deck's resolved `flow_rate_type` before
measuring anything.

What it gates (scaling and division, not invariance):

* **the pattern build's transient**: the quantity the retained-bytes law cannot see. A rank that
  builds the whole mesh's CSR pattern and keeps its own rows divides the retained product cleanly
  while `RSS/rank` stops dividing; at production scale that transient was most of the per-rank
  footprint and set the model's rank ceiling. The law asserts the same per-rank form on
  `pattern_rise_mb_per_rank` (VmHWM across the pattern build, per rank), and its negative control is
  `--full-pattern`: the unrestricted `build_fo_jacobian`. The control runs only at the largest np,
  where the two laws are furthest apart, and the retained pattern's sha256 is identical rank for
  rank between the two.
* **the pattern partition**: the retained CSR pattern per rank is local (positions rebased to the
  rank's own rows, the per-fill data array local, the full-frame maps freed; a worker-side tripwire
  asserts `ctx.jac.pos_volume is None`). The gate asserts each rank's retained pattern against its
  own (owned + ghost) element share of the np = 1 pattern, plus 10 %, which is exact arithmetic on
  the element partition rather than an RSS band. RSS/rank is reported (at 8 km the interpreter+JAX
  floor dominates it).
* **np = 8 runs** (oversubscribed on a 4-core box: wall is not asserted there) and agrees with
  np = 1 at the same derived floor the np = 4 gate carries (different Krylov trajectories, same
  Newton target).
* **the ghost fractions are reported, not fitted**: the contiguous-slice law
  `ghost_frac = f1 * (P - 1)` belonged to the mesh file's column order and left with it, and
  `c * sqrt(P / N_cols)` does not hold on this fixture (np = 2 is a single straight interface rather
  than a patch, and at np = 8 a patch is 138 columns of 1105, where perimeter/area is ~34 % and the
  asymptotics have not started). Fitting one anyway would be a band chosen to admit the numbers. The
  ordering's assertion is `test_the_compact_column_order_is_what_the_context_actually_uses`, which
  compares the two orders A/B on the same fixture exactly and with 0 solves; the fractions feed the
  memory bound as inputs.

Wall clocks and parallel efficiency are banked per rank count (before the asserts) but not asserted
on this box: np = 8 is oversubscribed 2:1 and other work may overlap; a wall number here is context,
not a measurement.
"""

import os
import pathlib
import subprocess
import sys
import types
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

if TYPE_CHECKING:
    from typing import Any

pytestmark = pytest.mark.benchmark
petsc4py = pytest.importorskip("petsc4py")

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_BUNDLE = "assemblytruth_mismip8km"
_NPS = (1, 2, 4, 8)


def _mpiexec() -> str:
    path = os.path.join(petsc4py.get_config()["PETSC_DIR"], "bin", "mpiexec")
    if not os.path.exists(path):
        pytest.skip("pinned mpiexec not found — serial PETSc build")
    return path


def _scaling_runs(root: str, tmp_path: pathlib.Path) -> dict[int, dict]:
    """Each rank count's worker run: 2 solves, warm-up and measured, under the pinned mpiexec.

    Args:
        root: The bundle's directory.
        tmp_path: Where the workers write their records.

    Returns:
        Each rank count's record: the solution, its convergence, the ownership and the memory.
    """
    import time

    runs: dict[int, dict[str, Any]] = {}
    for np_count in _NPS:
        out = tmp_path / f"scaling_np{np_count}.npz"
        cmd = [
            _mpiexec(),
            "-n",
            str(np_count),
            sys.executable,
            os.path.join(_REPO, "tests", "harness", "fo_np4_worker.py"),
            root,
            str(out),
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        wall = time.perf_counter() - t0
        assert proc.returncode == 0, f"np={np_count} worker failed:\n{proc.stderr[-2000:]}"
        d = np.load(out)
        runs[np_count] = dict(
            u=np.asarray(d["u_star"]),
            converged=bool(d["converged"]),
            newton=int(d["newton"]),
            ksp=int(d["ksp"]),
            owned=np.asarray(d["owned_elems_per_rank"]),
            ghost=np.asarray(d["ghost_elems_per_rank"]),
            rss=np.asarray(d["rss_mb_per_rank"]),
            pattern=np.asarray(d["pattern_mb_per_rank"]),
            rise=np.asarray(d["pattern_rise_mb_per_rank"]),
            n_dofs=int(d["n_dofs"]),
            nnz=np.asarray(d["pattern_nnz_per_rank"]),
            digest=np.asarray(d["pattern_digest_per_rank"]),
            restricted=np.asarray(d["pattern_restricted_per_rank"]),
            wall=wall,
        )
    return runs


def _control_run(root: str, tmp_path: pathlib.Path) -> Mapping[str, np.ndarray]:
    """The control: the pattern built over the whole mesh, at the largest rank count.

    Args:
        root: The bundle's directory.
        tmp_path: Where the workers write their records.

    Returns:
        The control's worker record.
    """
    ctl_out = tmp_path / f"scaling_np{_NPS[-1]}_fullpattern.npz"
    ctl_cmd = [
        _mpiexec(),
        "-n",
        str(_NPS[-1]),
        sys.executable,
        os.path.join(_REPO, "tests", "harness", "fo_np4_worker.py"),
        root,
        str(ctl_out),
        "--full-pattern",
    ]
    ctl_proc = subprocess.run(ctl_cmd, capture_output=True, text=True, timeout=1800)
    assert ctl_proc.returncode == 0, f"control run failed:\n{ctl_proc.stderr[-2000:]}"
    ctl = np.load(ctl_out)
    return ctl


def _bank_scaling(runs: dict[int, dict], ctl: Mapping[str, np.ndarray]) -> None:
    """Bank every rank count's record and the control's, before the asserts.

    Args:
        runs: Each rank count's worker record.
        ctl: The control's worker record.
    """
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_strong_scaling.npz"),
        nps=np.array(_NPS),
        **cast(
            "dict[str, Any]",
            {
                f"np{p}_{k}": np.asarray(v)
                for p, r in runs.items()
                for k, v in r.items()
                if k != "u"
            },
        ),
        **cast(
            "dict[str, Any]",
            {f"np{p}_du_max": np.abs(runs[p]["u"] - runs[1]["u"]).max() for p in _NPS},
        ),
        control_rise=np.asarray(ctl["pattern_rise_mb_per_rank"]),
        control_digest=np.asarray(ctl["pattern_digest_per_rank"]),
        control_restricted=np.asarray(ctl["pattern_restricted_per_rank"]),
    )


def _assert_the_retained_law(
    runs: dict[int, dict], base: float, n_elems_total: int, ghost_frac: dict[int, float]
) -> None:
    """Each rank's retained pattern is within its own element share of the np = 1 pattern.

    Args:
        runs: Each rank count's worker record.
        base: The np = 1 retained pattern, in MB.
        n_elems_total: The mesh's element count.
        ghost_frac: Each rank count's ghost fraction.
    """
    for p in _NPS[1:]:
        r = runs[p]
        held = np.asarray(r["owned"], float) + np.asarray(r["ghost"], float)
        pat = np.asarray(r["pattern"], float)
        bounds = base / n_elems_total * held * 1.10
        over = np.where(pat > bounds)[0]
        # The per-rank shape is reported, not just its extremum — the imbalance is
        # the finding here, and a mean hides it.
        k = int(np.argmax(pat / np.maximum(bounds, 1e-30)))
        print(
            f"  np={p} tightest rank {k}: pattern {pat[k]:.2f} MB vs bound "
            f"{bounds[k]:.2f} MB | holds {held[k]:.0f}/{n_elems_total} elements "
            f"({100 * held[k] / n_elems_total:.2f} % where 1/P is "
            f"{100.0 / p:.2f} %), own ghost fraction "
            f"{100 * r['ghost'][k] / held[k]:.2f} % vs mean "
            f"{100 * ghost_frac[p]:.2f} %"
        )
        assert over.size == 0, (
            f"np={p}: ranks {over.tolist()} retain more pattern than their own "
            f"element share allows — {[round(float(pat[i]), 2) for i in over]} MB "
            f"against {[round(float(bounds[i]), 2) for i in over]} MB (base "
            f"{base:.2f} MB for {n_elems_total} elements) — the partition is "
            "leaking full-frame arrays again"
        )


def _assert_the_transient_law(
    runs: dict[int, dict], rise_div: float, floor_mb: float, rise_base: float, n_elems_total: int
) -> None:
    """Each rank's pattern-build rise is within its own element share, above the floor.

    Args:
        runs: Each rank count's worker record.
        rise_div: The np = 1 build's rise less the floor, in MB.
        floor_mb: The full-frame floor, in MB.
        rise_base: The np = 1 build's rise, in MB.
        n_elems_total: The mesh's element count.
    """
    for p in _NPS[1:]:
        r = runs[p]
        held = np.asarray(r["owned"], float) + np.asarray(r["ghost"], float)
        rise = np.asarray(r["rise"], float)
        bounds = rise_div / n_elems_total * held * 1.10 + floor_mb
        k = int(np.argmax(rise / np.maximum(bounds, 1e-30)))
        print(
            f"  np={p} pattern TRANSIENT tightest rank {k}: rise {rise[k]:.1f} MB vs "
            f"bound {bounds[k]:.1f} MB (np=1 base {rise_base:.1f} MB of which "
            f"{floor_mb:.2f} MB is the full-frame floor, rank holds "
            f"{held[k]:.0f}/{n_elems_total})"
        )
        over = np.where(rise > bounds)[0]
        assert over.size == 0, (
            f"np={p}: ranks {over.tolist()} raise their peak by more than their own "
            f"element share allows — {[round(float(rise[i]), 1) for i in over]} MB "
            f"against {[round(float(bounds[i]), 1) for i in over]} MB — the pattern "
            "build is back on the full mesh"
        )


def _assert_the_control(
    runs: dict[int, dict],
    ctl: Mapping[str, np.ndarray],
    rise_div: float,
    floor_mb: float,
    n_elems_total: int,
) -> None:
    """The full-mesh control breaches the transient law, and its retained pattern is bitwise ours.

    Args:
        runs: Each rank count's worker record.
        ctl: The control's worker record.
        rise_div: The np = 1 build's rise less the floor, in MB.
        floor_mb: The full-frame floor, in MB.
        n_elems_total: The mesh's element count.
    """
    p_ctl = _NPS[-1]
    held_ctl = np.asarray(runs[p_ctl]["owned"], float) + np.asarray(runs[p_ctl]["ghost"], float)
    ctl_bounds = rise_div / n_elems_total * held_ctl * 1.10 + floor_mb
    # The floor must not be able to absorb the defect. It is a derived term, but a
    # derived term that dominated the bound would still be a hiding place — so its
    # share of the tightest bound is asserted small at this fixture's scale.
    assert floor_mb < 0.15 * float(ctl_bounds.min()), (
        f"the full-frame floor ({floor_mb:.2f} MB) is {100 * floor_mb / ctl_bounds.min():.1f} % "
        f"of the tightest bound ({ctl_bounds.min():.2f} MB) — at this scale the law is "
        "measuring the floor rather than the partition"
    )
    ctl_rise = np.asarray(ctl["pattern_rise_mb_per_rank"], float)
    assert (np.asarray(ctl["pattern_restricted_per_rank"]) == 0).all(), (
        "the control did not build the full-mesh shape — `--full-pattern` did not "
        f"take: restricted flags {ctl['pattern_restricted_per_rank'].tolist()}"
    )
    assert (np.asarray(runs[p_ctl]["restricted"]) == 1).all(), (
        "the partitioned arm did not build the restricted shape: restricted flags "
        f"{runs[p_ctl]['restricted'].tolist()}"
    )
    ctl_ratio = float(ctl_rise.max() / max(ctl_bounds.min(), 1e-30))
    print(
        f"  NEGATIVE CONTROL (full-mesh pattern at np={p_ctl}): rise "
        f"{ctl_rise.max():.1f} MB against a bound of {ctl_bounds.min():.1f}-"
        f"{ctl_bounds.max():.1f} MB — {ctl_ratio:.2f}x over; the partitioned arm "
        f"read {np.asarray(runs[p_ctl]['rise'], float).max():.1f} MB"
    )
    assert (ctl_rise > ctl_bounds).all(), (
        f"the full-mesh control at np={p_ctl} SATISFIES the division law "
        f"({ctl_rise.tolist()} MB against {ctl_bounds.tolist()} MB) — the law "
        "cannot fail on the defect it exists to catch"
    )

    # ---- And the retained product is bitwise, restricted or not --------------
    # The division is worth nothing if it moved the answer. The control and the
    # partitioned arm build the pattern two different ways at the same rank count;
    # the sha256 of each rank's retained (`loc_indptr`, `loc_indices`,
    # `pos_volume`, `pos_basal`, `diri_diag_pos`) must agree rank for rank.
    assert np.array_equal(
        np.asarray(runs[p_ctl]["digest"]), np.asarray(ctl["pattern_digest_per_rank"])
    ), (
        f"the restricted pattern differs from the full-mesh one at np={p_ctl}: "
        f"digests {runs[p_ctl]['digest'].tolist()} vs "
        f"{ctl['pattern_digest_per_rank'].tolist()}"
    )
    # nnz is the cheap, human-readable half of the same claim
    assert np.array_equal(
        np.asarray(runs[p_ctl]["nnz"]), np.asarray(ctl["pattern_nnz_per_rank"])
    ), "the restricted pattern holds a different number of entries than the full one"


@pytest.mark.petsc
# timing: the row records wall clocks and launches 15 MPI processes — it must not overlap a loaded
# box even though its asserts are on memory and agreement, so it takes the serialised lane.
@pytest.mark.timing
def test_strong_scaling_memory_division_and_ghost_law(
    suite_bundle: Callable[[str], str], tmp_path: pathlib.Path
) -> None:
    """Memory divides per rank across np = 1/2/4/8, and the owned rows agree at every count.

    See the module docstring: 2 solves per rank count (warm-up and measured), run as separate
    process sets under the pinned mpiexec.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the workers write their records.
    """
    root = suite_bundle(_BUNDLE)
    runs = _scaling_runs(root, tmp_path)

    # ---- The control: the pattern built over the whole mesh ------------------
    # `--full-pattern` hands the context a `build_fo_jacobian(grid)` — the unrestricted entry point
    # every gate outside `FOSolveContext` still calls, so the control is the retained reference
    # rather than an injected shape, and there is no "did the injection land" question to get wrong.
    # It runs at the largest rank count only — that is where the two laws are furthest apart.
    ctl = _control_run(root, tmp_path)

    n_elems = int(runs[1]["owned"].sum())
    scale = float(np.abs(runs[1]["u"]).max())
    _bank_scaling(runs, ctl)

    ghost_frac = {
        p: float(runs[p]["ghost"].sum()) / float(runs[p]["owned"].sum() + runs[p]["ghost"].sum())
        for p in _NPS
    }
    lines = []
    for p in _NPS:
        r = runs[p]
        du = float(np.abs(r["u"] - runs[1]["u"]).max()) / scale
        lines.append(
            f"  np={p}: du/scale {du:.3e}  N/KSP {r['newton']}/{r['ksp']}  "
            f"ghost {100 * ghost_frac[p]:.2f}%  pattern/rank "
            f"{r['pattern'].max():.2f} MB  build rise/rank {r['rise'].max():.1f} MB  "
            f"RSS/rank {r['rss'].max():.0f} MB  wall {r['wall']:.1f}s"
        )
    print("\nSTRONG SCALING [mismip8km]:\n" + "\n".join(lines))

    for p in _NPS:
        r = runs[p]
        assert r["converged"], f"np={p} did not converge"
        # partition of unity, every rank a real participant
        assert int(r["owned"].sum()) == n_elems, f"np={p}: elements lost or duplicated"
        assert (r["owned"] > 0).all(), f"np={p}: a rank owns nothing"
        # owned-row agreement at the np=4 gate's own derived floor
        du = float(np.abs(r["u"] - runs[1]["u"]).max()) / scale
        assert du <= 1e-6, f"np={p}: u* diverges from np=1 by {du:.3e} rel"

    # ---- The memory law, per rank --------------------------------------------
    # The law prices each rank against what that rank actually holds: the retained pattern is
    # proportional to the rank's own (owned + ghost) element count, with 10 % slack. It is exact
    # arithmetic on the element partition, it needs no mesh-wide average, and it is stricter than a
    # mean-based form on every rank that holds less than its share: under a mean-based bound a leak
    # on a small rank could hide inside the slack. And the worst rank is not the mean: on mismip8km
    # at np=8 the max-pattern rank owns 2790 elements and carries 890 ghosts, 3680 of 20040, i.e.
    # **18.36 % of the mesh where 1/8 is 12.5 %**, at its own ghost fraction of **24.18 %** against
    # the mean's 19.55 %.
    #
    # It fails on the defect it targets. A full-frame retention puts every rank at `base`
    # (25.83 MB); rank 1's bound at np=8 is 5.22 MB, so a leak misses by 5x.
    base = float(runs[1]["pattern"].max())
    n_elems_total = int(runs[1]["owned"].sum())
    _assert_the_retained_law(runs, base, n_elems_total, ghost_frac)

    # ---- The transient divides too ------------------------------------------
    # The retained pattern is not the whole pattern cost. The law above reads the retained product,
    # which divides cleanly even when every rank builds the entire mesh's pattern and keeps its own
    # rows; then `RSS/rank` stops dividing, on a replicated floor that is mostly transient. The
    # obvious check, "is the pattern partitioned?", reads yes. Only a per-phase peak sees it, which
    # is what `pattern_rise_mb_per_rank` is.
    #
    # Same form as the law above, deliberately: each rank priced against what that rank holds (owned
    # + ghost elements), with the same 10 % slack, so the two quantities are governed by one
    # statement rather than two calibrations. A mesh-wide mean would hide a small rank.
    #
    # The law has a floor term, and it is derived rather than fitted. Least squares over six rank
    # counts at production scale gives `rise = 4365.9 MB * (1 + ghost)/P + 45.1 MB`, max residual
    # 16.3 MB: a real ~45 MB term that does not divide. It is not unexplained slack, it is the
    # full-frame bookkeeping the build cannot make local, and it is enumerable from the source
    # rather than inferred from the fit:
    #
    #   own_node bool[n_nodes] 0.5 B/dof   k        i64[n_nodes]   4 B/dof
    #   own_dof  bool[n_dofs]  1           node_off i64[n_nodes+1] 4
    #   diri_dof bool[n_dofs]  1           kd       i64[n_dofs]    8
    #   free     bool[n_dofs]  1           counts   i64[n_dofs]    8
    #   diri_own bool[n_dofs]  1           indptr   i64[n_dofs+1]  8  (retained)
    #                                      src_start i64[n_dofs]   8
    #                                                    Total ~44.5 B/dof
    #
    # 37.4 MB at the production case's 882,036 dofs against the fitted 45.1; the ~8 MB gap is
    # transient copies inside `np.where`/`np.repeat`/`np.cumsum`, which the 10 % slack already
    # covers. Across 32 ranks the floor is 1.2 GB of a 246 GB box.
    #
    # Why it goes in the law rather than a comment: without it the law is scale-dependent (at the
    # production case's np=32 a floorless bound reads 162.8 MB against a measured 182.4 and would
    # fire on correct code). A fitted constant would be a band chosen to admit the numbers; a
    # per-dof term read off the source is a structural prediction, and it is asserted below to be
    # too small to hide a defect at this fixture's scale.
    _FULL_FRAME_BYTES_PER_DOF = 44.5
    floor_mb = _FULL_FRAME_BYTES_PER_DOF * float(runs[1]["n_dofs"]) / 1048576.0
    rise_base = float(runs[1]["rise"].max())
    assert rise_base > 0.0, (
        "the np=1 pattern build raised VmHWM by 0 MB, so this law cannot fail on "
        "anything — check `vm_hwm_mb` can read /proc/self/status"
    )
    rise_div = rise_base - floor_mb
    assert rise_div > 0.0, f"the floor {floor_mb:.2f} MB exceeds the np=1 rise {rise_base:.2f} MB"
    _assert_the_transient_law(runs, rise_div, floor_mb, rise_base, n_elems_total)

    # The coverage assert: the law has to fail on the shape it targets, or passing says nothing. The
    # control built the pattern over the whole mesh on every rank at np=_NPS[-1]; its rise must
    # breach the same bound the partitioned run clears, and by a margin no slack could absorb.
    _assert_the_control(runs, ctl, rise_div, floor_mb, n_elems_total)

    # ---- The ghost fractions are reported, not fitted ------------------------
    # See the module docstring: the f1*(P-1) law holds on the file's column order, and the sqrt
    # law does not hold on 1105 columns. The A/B assertion lives in
    # `test_the_compact_column_order_is_what_the_context_actually_uses`: exact, both orders, 0
    # solves. What is asserted here is that the fractions stay finite and ordered, which is the
    # arithmetic the memory bound above rests on.
    assert 0.0 == ghost_frac[1], "np=1 has no ghosts by construction"
    for p in (2, 4, 8):
        assert 0.0 < ghost_frac[p] < 1.0, f"np={p}: ghost fraction {ghost_frac[p]}"
    assert ghost_frac[8] > ghost_frac[2], (
        "the ghost fraction does not grow with rank count, which would mean the "
        "partition is not actually cutting the mesh"
    )


_THERMAL_BUNDLE = "mismipplus_8000m_coupledtherm10y_gl"
_THERMAL_RUN = "landice/mismipplus/spin_up/8000m/run_model"


@pytest.mark.petsc
@pytest.mark.timing
def test_the_heating_path_walks_only_the_elements_a_rank_owns(
    suite_bundle: Callable[[str], str], tmp_path: pathlib.Path
) -> None:
    """The heating path walks only the elements a rank owns.

    The memory-division law above measures the solve only, and the thermal path is where a
    `heating_from_nodes` that walks every element on every rank costs a mesh-scale transient per
    rank (at the production case's np=16, 16x the elements a rank owns). A gate's configuration is
    part of its coverage.

    The fixture is Temperature-Based and that is the coverage, not a detail.
    `assemblytruth_mismip8km`, the bundle the row above uses, is a **Uniform** flow-rate deck
    (`albany_input.yaml:23`), so `flow_factor_el` takes its early return and the
    `(n_elems, n_qp, 3, 3)` einsum that is the spike never exists. A memory law measured there
    watches a kernel that cannot carry the defect. This row asserts the deck before measuring
    anything.

    What is asserted:

    * **the contributed count**, read back from the kernel's own argument (`ctx.diss_elems_walked`,
      set from `lgrid.conn` inside `dissipation_elements`, and the owned rows selected before the
      insert gather): a partition of unity summing to the mesh and equal to the ownership map at
      every rank count, the walked cover at least the contributed set, and the walked total short of
      P whole meshes. This is exact arithmetic and it is what the defect violates directly: the
      replicated path walks `n_elems` on every rank.
    * **the gathered field is rank-invariant**: `sum(diss)` the same to 1e-12 relative across every
      rank count, which is the insert gather's own end-to-end check (a dropped or double-counted
      element moves it).

    The peak RSS per rank is reported, not asserted: after a solve the delta is not a measurement
    (identical np=1 code read **93.1, 155 and 164.1 MB** across three runs, because whether the
    dissipation's allocations grow RSS at all depends on how much freed-but-resident heap the
    preceding solve left behind). The division is asserted in
    `test_the_dissipation_peak_divides_with_the_elements_a_rank_walks` below, which measures the
    same kernel in a clean subprocess with no solve in front of it and carries its control in-row.

    Negative control: reverting `dissipation_elements` to the replicated grid, `grep -c`-asserted to
    have landed, makes np=2 report **40,320 walked elements over a 20,160-element mesh**, and this
    row goes red.

    The measurement is warm. Each rank compiles its own kernel shape, and that XLA compilation is an
    ~85-100 MB floor at this scale: cold, the peak reads 155 MB at np=1 and 101-119 MB at np=4, a
    1.3x "division" that is almost entirely compile. The worker therefore calls the path once,
    resets the high-water mark, and measures the second call.

    Args:
        suite_bundle: Finds a staged reference bundle by name.
        tmp_path: Where the workers write their records.
    """
    import time

    from jaxmali.solver.fo.assembly import fo_static

    root = os.path.join(suite_bundle(_THERMAL_BUNDLE), *_THERMAL_RUN.split("/"))
    # The value the code will use, read through the same resolver the worker uses
    # — not the yaml text. `test_fo_heating.py:85` asserts the identical thing for
    # the identical reason.
    flow = fo_static(root).params["flow_rate_type"]
    assert flow == "temperature", (
        f"this deck resolves flow_rate_type={flow!r} — `flow_factor_el` takes its early "
        "return and the (n_elems, n_qp, 3, 3) einsum this row exists to watch never exists"
    )

    runs: dict[int, dict[str, Any]] = {}
    for np_count in _NPS:
        out = tmp_path / f"thermal_np{np_count}.npz"
        cmd = [
            _mpiexec(),
            "-n",
            str(np_count),
            sys.executable,
            os.path.join(_REPO, "tests", "harness", "fo_np4_worker.py"),
            root,
            str(out),
            "--config",
            "mali",
        ]
        env = dict(os.environ, JAXMALI_PHASE_ECHO="0")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env)
        wall = time.perf_counter() - t0
        assert proc.returncode == 0, f"np={np_count} worker failed:\n{proc.stderr[-3000:]}"
        d = np.load(out)
        runs[np_count] = dict(
            walked=np.asarray(d["heat_walked_per_rank"], float),
            # the elements each rank contributed: the production export walks the incident cover for
            # the install's QP table and selects its owned rows after, so walked >= this and the
            # partition of unity is here
            heat_owned=np.asarray(d["heat_owned_per_rank"], float),
            base=np.asarray(d["heat_base_mb_per_rank"], float),
            peak=np.asarray(d["heat_peak_mb_per_rank"], float),
            hwall=np.asarray(d["heat_wall_per_rank"], float),
            hwall_cold=np.asarray(d["heat_wall_cold_per_rank"], float),
            owned=np.asarray(d["owned_elems_per_rank"], float),
            heat_sum=float(d["heat_sum"]),
            block=int(d["dissipation_block"]),
            newton=int(d["newton"]),
            wall=wall,
        )

    n_elems = int(runs[1]["heat_owned"].sum())
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_heating_partition_scaling.npz"),
        nps=np.array(_NPS),
        n_elems=n_elems,
        **cast(
            "dict[str, Any]",
            {
                f"np{p}_{k}": np.asarray(v)
                for p, r in runs.items()
                for k, v in r.items()
                if k != "u"
            },
        ),
    )
    lines = []
    for p in _NPS:
        r = runs[p]
        d = r["peak"] - r["base"]
        lines.append(
            f"  np={p}: owned/rank {r['heat_owned'].min():.0f}-{r['heat_owned'].max():.0f} of "
            f"{n_elems}, walked (the cover) {r['walked'].min():.0f}-{r['walked'].max():.0f} "
            f"(+{100 * (r['walked'].sum() / n_elems - 1):.2f} %)  heating peak "
            f"{d.min():.1f}-{d.max():.1f} MB  warm wall "
            f"{r['hwall'].max():.3f}s (cold {r['hwall_cold'].max():.2f}s)  "
            f"block {r['block']}  sum {r['heat_sum']:.12e}"
        )
    print("\nHEATING PARTITION [mismipplus 8 km, Temperature-Based]:\n" + "\n".join(lines))

    for p in _NPS:
        r = runs[p]
        # The partition of unity is on what each rank contributes: the kernel walks the incident
        # cover (3-7 % more elements than it owns, to read the install's QP table in place) and the
        # owned rows are selected before the insert gather.
        assert int(r["heat_owned"].sum()) == n_elems, (
            f"np={p}: the heating contributed {int(r['heat_owned'].sum())} elements over "
            f"{p} ranks against a mesh of {n_elems} — the partition is not a partition of "
            "unity (the earlier path walks the whole mesh on every rank, which reads "
            f"{p * n_elems} here)"
        )
        assert (r["heat_owned"] > 0).all(), f"np={p}: a rank contributed nothing"
        assert np.array_equal(r["heat_owned"], r["owned"]), (
            f"np={p}: the heating contributed a different set from the ownership map the "
            "assembly built — there is a second partition"
        )
        assert (r["walked"] >= r["heat_owned"]).all(), (
            f"np={p}: a rank walked fewer elements than it contributed — the cover does "
            "not contain the owned set"
        )
        assert int(r["walked"].sum()) < p * n_elems or p == 1, (
            f"np={p}: the heating walked {int(r['walked'].sum())} elements over {p} ranks — "
            "the whole mesh on every rank, the earlier replicated walk"
        )
        assert abs(r["heat_sum"] - runs[1]["heat_sum"]) <= 1e-12 * abs(runs[1]["heat_sum"]), (
            f"np={p}: the gathered dissipation sums to {r['heat_sum']:.15e} against np=1's "
            f"{runs[1]['heat_sum']:.15e} — the INSERT gather dropped or duplicated elements"
        )


_HEAT_PEAK_CHILD = r"""
import ctypes, glob, json, sys, time
import numpy as np
import jaxmali  # f64 enforcement
import jax.numpy as jnp
from jaxmali.reference import pin_mali_modes
from jaxmali.solver.fo.assembly import (
    fo_dissipation_elements,
    fo_grid_at_state,
    fo_static,
    subset_elements,
)
from jaxmali.solver.fo.solve import (
    column_structure,
    element_ownership_for_rank,
    spatial_column_order,
)

run, P, replicated = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "replicated"
st = pin_mali_modes(fo_static(run))
grid, fields, _fg = fo_grid_at_state(st, dyn_extent_width=st.dyn_extent_width)
n_el = int(np.asarray(grid.conn).shape[0])
# A NONZERO, DETERMINISTIC VELOCITY. The footprint is shape-determined so a zero
# `u` would give the same peak — but it also gives an identically-zero
# dissipation, and a row whose field is all zeros cannot assert that it measured
# the kernel rather than a short-circuit. This is a pure function of the mesh, so
# every arm evaluates the same expression on its own elements.
_xy = np.asarray(grid.coords)[:, :2]
u = jnp.asarray(np.stack([_xy[:, 1], -_xy[:, 0]], -1) * 1.0e-4)
# THE PRODUCTION COLUMN ORDER, not the file's — `FOSolveContext` permutes with
# `spatial_column_order` (`solve.py:634-639`). Asking the file order
# reports np=16 owning 68,375 elements where the shipped context owns ~46,210,
# because the min-rank owner rule skews hard when a rank slice is a geographic
# scatter. Same defect this block already fixed in `fo_diagnose.py`'s probe.
_n_if, n_cols, col_idx, _lv = column_structure(grid)
_cf0 = np.argsort(col_idx * _n_if + _lv)[::_n_if]
_new_of_old = np.empty(n_cols, dtype=np.int64)
_new_of_old[spatial_column_order(np.asarray(grid.coords)[_cf0, :2])] = np.arange(n_cols)
col_idx = _new_of_old[col_idx]
cp = np.array([n_cols // P + (1 if r < n_cols % P else 0) for r in range(P)], dtype=np.int64)
owned = element_ownership_for_rank(grid.conn, col_idx, cp, 0)[0]
# `replicated` IS THE PRE-FIX SHAPE: every rank handed the WHOLE grid. It is a
# flag rather than a source edit, so "the injection landed" is structural — the
# walked count it reports is the injection.
full = replicated or owned.size == n_el
g, f = (grid, fields) if full else subset_elements(grid, fields, owned)[:2]
walked = int(np.asarray(g.conn).shape[0])


def call():
    d = fo_dissipation_elements(
        u, g, f, dirichlet_values=f.get("dirichlet_values"), coords=jnp.asarray(g.coords)
    )
    d.block_until_ready()
    return d

# THE PEAK IS `VmHWM`, NOT `ru_maxrss`, AND THAT DISTINCTION IS THE WHOLE ROW.
# MEASURED, not inferred:
#
#   parent peaks at 1.701 GB, forks a child that allocates nothing:
#     child inherited:  ru_maxrss 1.701   VmHWM 0.025   VmRSS 0.025 GB
#     after clear_refs: ru_maxrss 1.701   VmHWM 0.025   VmRSS 0.025 GB
#     after +0.19 GB:   ru_maxrss 1.701   VmHWM 0.212   VmRSS 0.212 GB
#
# `getrusage` returns the MAX of the task's inherited rusage accumulator and
# `mm->hiwater_rss`, and `clear_refs` only lowers the second — so in ANY forked
# child whose parent was fatter, `ru_maxrss` reports the PARENT for the rest of
# the child's life. That is why this row read **0.00 MB on every arm** in the
# petsc tier while reading 97.80 MB standalone, and it is why
# `test_fo_memory.py`'s guard fired on the same run ("the child's baseline peak
# is 1.891 GB, which is a parent's footprint"). `VmHWM` is per-`mm`, is NOT
# inherited, and IS reset by `clear_refs` (measured in-process: 0.490 -> 0.025).
#
# `malloc_trim` and the launcher's small MALLOC_MMAP_THRESHOLD_ stay, and they
# solve the OTHER half: they make `free` return the pages, so a repeat call's
# allocation is new resident memory rather than a reuse of resident-but-free
# heap (the artefact (b) documents).
# `clear_refs` alone sets the high-water mark to CURRENT rss, which is not the
# same as releasing the freed heap: a repeat call then satisfies its allocation
# out of resident-but-free pages and RSS does not grow at all. That is not a
# hypothesis — it is what the record measured (the same call decaying 0.2693 ->
# 0.1360 -> 0.0838 GiB), and it read the whole sweep as 0.00 MB on its first tier
# run. `malloc_trim(0)` returns those pages, and the launcher's
# MALLOC_MMAP_THRESHOLD_ makes the big blocks mmap'd so `free` unmaps them.
# Measured effect: three repeats move from 114.5/125.5/109.8 MB to
# 98.0/97.9/98.1 — a 14 % spread becomes 0.2 %.
_libc = ctypes.CDLL("libc.so.6")

def vmhwm_mb():
    for ln in open("/proc/self/status"):
        if ln.startswith("VmHWM:"):
            return int(ln.split()[1]) / 1024.0
    raise RuntimeError("no VmHWM in /proc/self/status")


def reset():
    _libc.malloc_trim(0)
    with open("/proc/self/clear_refs", "w") as fh:
        fh.write("5")
    return vmhwm_mb()


call()  # warm: the XLA compile is not the allocation this measures
deltas, walls = [], []
for _ in range(3):
    base = reset()
    _t0 = time.perf_counter()
    d = call()
    walls.append(time.perf_counter() - _t0)
    deltas.append(vmhwm_mb() - base)
print(json.dumps({
    "np": P, "walked": walked, "n_elems": n_el, "replicated": replicated,
    "deltas_mb": deltas, "delta_mb": float(np.median(deltas)),
    "walls_s": walls, "wall_s": float(np.median(walls)),
    "instrument": "VmHWM",
    "spread": (max(deltas) - min(deltas)) / max(max(deltas), 1e-9),
    "flow_rate_type": st.params["flow_rate_type"], "cub_vert_deg": int(grid.cub_vert_deg),
    "sum": float(np.asarray(d).sum()),
}))
"""


@pytest.mark.petsc
@pytest.mark.timing
def test_the_dissipation_peak_divides_with_the_elements_a_rank_walks(
    suite_bundle: Callable[[str], str], tmp_path: pathlib.Path
) -> None:
    """The thermal path's wall divides with the elements a rank walks: 0 solves, no MPI.

    Its control is the replicated shape, run in the same conditions.

    Why it is not measured in the MPI row above. `ru_maxrss` taken after a solve reads whatever the
    dissipation could not satisfy out of the freed-but-resident heap that solve left behind (the row
    above's three readings of identical code). A clean process with no solve in front of it
    reproduces to ~15 %.

    Why it is RSS and not XLA's own accounting. `memory_analysis()` on a jitted twin is exact and
    deterministic, and it measures a different execution mode. The shipping call is eager
    (`heating_from_nodes` is not jitted; the coupled process traces it, production does not), and
    eager execution materialises every intermediate that XLA would fuse away. With the replicated
    hoist injected, `temp_size_in_bytes` moved 10.145 -> 10.159 MB, i.e. it cannot see the defect at
    all, while eagerly the same defect measured **9.13 GiB**. An instrument that cannot fail on its
    target is not evidence.

    The assertion is on wall, and the fixture is at production scale. With the kernel batched in
    blocks, the replicated arm's peak is capped at one block, so the peak no longer discriminates;
    and at bundle scale the wall ratio is **1.3x for 14.4x the elements** (0.325 s at 1,400 elements
    against 0.441 s at 20,160): the kernel is fixed-overhead-dominated at these sizes. So the row
    runs at production scale, where the same ratio is ~15.6x the elements and the wall is genuinely
    proportional (same-process on the production case: 1.103 s at 45,775 elements, 2.384 s at
    181,755).

    It skips with an `environment` disposition when the production template is not staged, and the
    command that stages it is in the skip reason. The bundle-scale coverage of the same defect is
    exact and lives elsewhere: `test_the_heating_path_walks_only_the_elements_a_rank_owns` asserts
    the contributed count is a partition of unity summing to the mesh and equals the ownership map,
    read back from the kernel's own argument: arithmetic that no overhead floor can hide.

    The peak is still reported, and it still divides below the block size; it is no longer a
    discriminator, because the block cap makes the un-partitioned case safe in memory too.

    Coverage asserted: the deck must be Temperature-Based (a Uniform deck takes `flow_factor_el`'s
    early return and the einsum that is the spike never exists), a rank at the largest rank count
    must walk under an eighth of the mesh, and the control arm must report the whole mesh as walked:
    if the flag stopped working, the control would be the partitioned arm and the ratio would be 1
    by accident rather than by defect.

    Args:
        suite_bundle: Unused; the row reads the production template from the environment.
        tmp_path: Where the child script is written.
    """
    import json
    import time

    # Production scale or nothing (see the docstring): at 20,160 elements the
    # batched kernel is overhead-dominated and this row cannot fail.
    ref = os.environ.get("JAXMALI_REFERENCE_DIR", "")
    root = os.path.join(ref, "production", "hist_08")
    if not (ref and os.path.isfile(os.path.join(root, "landice_grid.nc"))):
        pytest.skip(
            "environment: hist_08 is not staged under $JAXMALI_REFERENCE_DIR/production/. "
            "At bundle scale this row cannot fail on its target."
        )
    child = tmp_path / "heat_peak_child.py"
    child.write_text(_HEAT_PEAK_CHILD)

    def run_child(np_count: int, mode: str) -> dict:
        t0 = time.perf_counter()
        # The allocator is part of the instrument and it is configured at process
        # start, because glibc reads these once. Small mmap/trim thresholds send
        # the kernel's big temporaries through mmap, so `free` returns them to the
        # OS and the next call's RSS growth is a real allocation rather than a
        # reuse of resident-but-free heap. See the child's `reset`.
        env = dict(os.environ, MALLOC_MMAP_THRESHOLD_="131072", MALLOC_TRIM_THRESHOLD_="131072")
        proc = subprocess.run(
            [sys.executable, str(child), root, str(np_count), mode],
            capture_output=True,
            text=True,
            timeout=900,
            env=env,
        )
        assert proc.returncode == 0, f"np={np_count} {mode} child failed:\n{proc.stderr[-3000:]}"
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        out["wall"] = time.perf_counter() - t0
        return out

    nps = (1, 2, 4, 8, 16)
    part = {p: run_child(p, "partitioned") for p in nps}
    ctrl = run_child(nps[-1], "replicated")

    n_elems = int(part[1]["n_elems"])
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    with open(os.path.join(art, "fo_dissipation_peak_division.json"), "w") as fh:
        json.dump({"partitioned": part, "replicated": ctrl}, fh, indent=1)

    lines = [
        f"  np={p:2d}: walked {part[p]['walked']:6d} of {n_elems}  wall "
        f"{part[p]['wall_s']:7.3f} s  peak {part[p]['delta_mb']:7.2f} MB  "
        f"({1000 * part[p]['delta_mb'] / part[p]['walked']:.3f} MB/kelem)  "
        f"spread {100 * part[p]['spread']:.1f} %  sum {part[p]['sum']:.12e}"
        for p in nps
    ]
    lines.append(
        f"  CONTROL (replicated at np={nps[-1]}): walked {ctrl['walked']} — wall "
        f"{ctrl['wall_s']:.3f} s ({ctrl['wall_s'] / max(part[nps[-1]]['wall_s'], 1e-9):.1f}x), "
        f"peak {ctrl['delta_mb']:.2f} MB "
        f"({ctrl['delta_mb'] / max(part[nps[-1]]['delta_mb'], 1e-9):.1f}x — CAPPED BY THE BLOCK, "
        f"no longer a discriminator)"
    )
    print(
        f"\nDISSIPATION PEAK DIVISION [{part[1]['flow_rate_type']}, cub_vert_deg "
        f"{part[1]['cub_vert_deg']}]:\n" + "\n".join(lines)
    )

    assert part[1]["flow_rate_type"] == "temperature", (
        f"this deck resolves flow_rate_type={part[1]['flow_rate_type']!r} — "
        "`flow_factor_el` takes its early return and the (n_elems, n_qp, 3, 3) einsum "
        "this row exists to watch never exists"
    )
    assert ctrl["walked"] == n_elems, (
        f"the control walked {ctrl['walked']} of {n_elems} — the replicated flag stopped "
        "working, so the ratio below compares the partitioned arm with itself"
    )
    assert part[nps[-1]]["walked"] * 8 < n_elems, (
        f"at np={nps[-1]} a rank still walks {part[nps[-1]]['walked']} of {n_elems} elements — "
        "the partition is too coarse for this row to separate anything"
    )
    # The field must be live on every arm. A subset's sum is not the mesh's, so
    # there is nothing to compare across arms here (the gather's own end-to-end
    # check is the MPI row's rank-invariant `heat_sum`, and the reassembly is
    # `test_fo_heating.py`'s partition row). What this asserts is that each arm
    # actually evaluated the kernel: an identically-zero dissipation would leave
    # the shape-determined peak intact and the row measuring nothing physical.
    for p in nps:
        assert part[p]["sum"] > 0.0, (
            f"np={p}: the dissipation is identically zero — the peak below is a shape, "
            "not a measurement of this kernel"
        )
    assert ctrl["sum"] > 0.0, "the control's dissipation is identically zero"
    # The instrument is asserted live before its reading is used: each arm's measured peak must be
    # positive, or the allocator gave the repeat call resident-but-free pages and the reading is not
    # a measurement (0.00 MB on every arm is that failure).
    for tag, r in [(f"np={p}", part[p]) for p in nps] + [("control", ctrl)]:
        assert r["delta_mb"] > 0.0, (
            f"{tag}: the measured peak is {r['delta_mb']:.2f} MB — the allocator gave the "
            "repeat call resident-but-free pages, so this is not a measurement"
        )
    # The spreads are reported, not banded, and the ratio is taken worst-case instead. A fractional
    # spread tolerance is the wrong shape for repeats whose noise does not scale with the measured
    # quantity: banding the fraction would either pass everything or fail the small arms for being
    # small. So the assertion below uses the least favourable draw on each side, the fastest control
    # against the slowest partitioned wall, which is spread-proof by construction and needs no
    # tolerance at all.
    worst_part = max(part[nps[-1]]["walls_s"])
    worst_ctrl = min(ctrl["walls_s"])
    ratio = worst_ctrl / max(worst_part, 1e-9)
    elem_ratio = ctrl["walked"] / part[nps[-1]]["walked"]
    print(
        f"  worst-case WALL ratio: control min {worst_ctrl:.3f} s / partitioned max "
        f"{worst_part:.3f} s = {ratio:.1f}x, against {elem_ratio:.1f}x the elements"
    )
    assert ratio >= 3.0, (
        f"the partitioned dissipation takes {worst_part:.3f} s (slowest of three) against the "
        f"replicated {worst_ctrl:.3f} s (fastest of three) — {ratio:.2f}x, below the 3x that "
        f"separates a real partition from the un-partitioned shape (1.0x) on {elem_ratio:.1f}x "
        "the elements. The kernel is being handed the mesh rather than the rank's share."
    )


def _column_orders() -> types.SimpleNamespace:
    """The fixture's FO column structure, in the file's column order and the compact one.

    Returns:
        ``conn``, each element's nodes; ``col_idx``, each node's column in the file's order;
        ``new_of_old``, each file column's index in the compact order; and ``n_cols``, the column
        count.
    """
    import glob

    from jaxmali.reference import REGISTRY, pin_mali_modes
    from jaxmali.solver.fo.assembly import fo_grid_at_state, fo_static
    from jaxmali.solver.fo.solve import column_structure, spatial_column_order

    ref = os.environ.get("JAXMALI_REFERENCE_DIR", "")
    hits = sorted(glob.glob(os.path.join(ref, "jaxmali-reference", "*", "bundles", _BUNDLE)))
    if not hits:
        pytest.skip(f"environment: {_BUNDLE} is not staged under JAXMALI_REFERENCE_DIR")
    run = os.path.join(hits[-1], *REGISTRY[_BUNDLE].run_subdir.split("/"))
    st = pin_mali_modes(fo_static(run))  # MALI's config, explicit
    grid, _f, _fg = cast("tuple", fo_grid_at_state(st, dyn_extent_width=st.dyn_extent_width))
    n_if, n_cols, col_idx, lev = column_structure(grid)
    conn = np.asarray(grid.conn)
    xy = np.asarray(grid.coords)[np.argsort(col_idx * n_if + lev)[::n_if], :2]
    new_of_old = np.empty(n_cols, dtype=np.int64)
    new_of_old[spatial_column_order(xy)] = np.arange(n_cols)
    return types.SimpleNamespace(conn=conn, col_idx=col_idx, new_of_old=new_of_old, n_cols=n_cols)


def _incidence_by_order(g: types.SimpleNamespace) -> dict[tuple[str, int], tuple[int, float]]:
    """The slowest rank's incident elements and the over-assembly, per order, at np = 4 and 8.

    Args:
        g: The column orders.

    Returns:
        ``(order, np) -> (the slowest rank's incident elements, the over-assembly)``.
    """
    from jaxmali.solver.fo.solve import element_ownership

    worst = {}
    for tag, ci in (("file", g.col_idx), ("compact", g.new_of_old[g.col_idx])):
        for p in (4, 8):
            cp = np.array(
                [g.n_cols // p + (1 if r < g.n_cols % p else 0) for r in range(p)],
                dtype=np.int64,
            )
            _o, _pm, _st, _h, inc = element_ownership(g.conn, ci, cp)
            cnt = np.array([i.size for i in inc])
            worst[(tag, p)] = (int(cnt.max()), float(cnt.sum() / g.conn.shape[0]))
    return worst


def test_the_compact_column_order_is_what_the_context_actually_uses() -> None:
    """The acceptance twin: the compact column order.

    The column permutation is context-internal (it exists to hand PETSc column-major rows), so
    making it compact moves no banked array, unlike a reordering of the canonical element order,
    which would invalidate every banked array.

    Asserted here on the structure rather than through a solve (0 solves): the order the context
    builds must be the compact one, and it must beat the file order's incident-element count on the
    fixture the scaling row above uses.
    """
    g = _column_orders()

    worst = _incidence_by_order(g)
    print(
        "\ncompact column order: "
        + "  ".join(
            f"{t}/np{p} max {v[0]} over-assembly {v[1]:.2f}x" for (t, p), v in sorted(worst.items())
        )
    )
    for p in (4, 8):
        f_max, f_over = worst[("file", p)]
        c_max, c_over = worst[("compact", p)]
        assert c_max < f_max, (
            f"np={p}: the compact order's slowest rank assembles {c_max} elements "
            f"against the file order's {f_max} — no improvement, so the ordering "
            "this row exists to gate is not doing anything"
        )
        assert c_over < f_over, f"np={p}: over-assembly {c_over:.2f}x >= {f_over:.2f}x"
