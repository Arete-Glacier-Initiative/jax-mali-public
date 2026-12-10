"""The owned FO solve: PETSc SNES over the validated residual.

Newton with the element-block Jacobian (``jacobian.py``: jacfwd of the residual's own element
kernels, vmapped: Sacado's algorithm, vectorised) and preconditioned GMRES. GAMG defaults fail the
linear solve on the thin-wedge fixtures even with the rigid-body near-nullspace and block size set:
the vertical anisotropy is exactly why the deck's MueLu carries line-detection + semicoarsening, and
vanilla GAMG has neither. The default is MueLu's structure in PETSc pieces: PETSc-side dofs are
permuted column-major (the JAX/gate frames are untouched; the permutation lives inside this context)
so each vertical line is one contiguous 2·n_if block, rank ownership is cut at column boundaries
(the precondition that makes the line smoother rank-independent: raised on here, never assumed), the
fine smoother is the line smoother (vpbjacobi over the column blocks inside 4 GMRES iterations;
MueLu smooths these lines with banded Gauss-Seidel, which PETSc lacks), and the coarse is GAMG on
the collapsed 2D operator with the 2D rigid family declared as its near-null space, wrapped in a few
GMRES iterations for the soft-mode fixtures. ``pc_recipe='direct'`` is the serial LU escape hatch;
plain ILU is not offered (ILU quality is ordering-dependent and the column-major frame degrades it
badly: a fallback that quietly got worse is not a fallback).

The context persists: ``FOSolveContext`` is one warm solver lifecycle per pattern: the CSR pattern,
the PETSc Mat/SNES/KSP and the jitted residual/Jacobian callables (fields are traced arguments, so a
new model state re-enters the same compiled code) all outlive the call. That retained (J, PC) is the
structural reason the backward pass can beat MALI's (which re-solves its forward every backward
step): the transpose solve reuses the retained operator and its preconditioner, one KSP solve with
no new set-up.

Convergence matches the deck's NOX Test 0 semantics so iteration counts compare like-for-like: NOX
'NormF, Scaled' is ``‖F‖₂/√n ≤ tol`` → SNES ``atol = tol·√n_dofs``, rtol 0. The linear tolerance is
the deck's 1e-8 (Forcing Term Method: Constant).

SDBC handling: the residual's constrained rows are exact zeros and u is overwritten with the
prescribed values inside the kernel; the Jacobian plants 1.0 on those diagonals, so the Newton
update is exactly zero there.

Every solve fills ``timings``, the attribution table (a wall-clock number detects, the table
diagnoses): residual evals, Jacobian blocks, CSR scatter + Mat update, and the remainder (KSP + PC
inside ``snes.solve``), each with call counts.
"""

import dataclasses
import hashlib
import itertools
import os
import time
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar, cast

import jax
import jax.numpy as jnp
import numpy as np

# The derivative spellings' value sets are `core/config.FO_SPELLINGS`' and the tuples below are
# derived from it: literal tuples here and a table there would be a second copy. The Config layer
# owns what a value may be; this module owns how it is resolved.
from jaxmali.core.config import FO_SETTINGS as _FO_SETTINGS
from jaxmali.core.config import FO_SPELLINGS as _FO_SPELLINGS
from jaxmali.solver.fo.assembly import (
    FOGrid,
    apply_dirichlet,
    fo_qp_geometry,
    fo_residual,
)
from jaxmali.solver.fo.assembly import fo_lateral_nodes as _fo_lateral_nodes
from jaxmali.solver.fo.assembly import subset_elements as _subset_elements
from jaxmali.solver.fo.jacobian import (
    FOJacobian,
    build_fo_jacobian,
    fo_jacobian_blocks,
)
from jaxmali.solver.fo.jacobian import constraint_diagonals as _constraint_diagonals

if TYPE_CHECKING:
    from collections.abc import Sequence

    from petsc4py import PETSc

    from jaxmali.parameterizations.extent import FemGeometrySelection
    from jaxmali.solver.fo.assembly import FOStatic, FOSweepFem


class FOPermutation(NamedTuple):
    """The column-major permutation and CSR maps of one pattern.

    The column-major permutation and the composed CSR maps derived from one pattern, shared
    across states exactly as :class:`FOJacobian` is.

    Why it is a separate bundle and not more fields on `FOJacobian`: these arrays are not the
    pattern; they are a function of the pattern and of the column structure, and the two are cached
    with different lifetimes in the general case (a caller can hand a prebuilt `jac` in without the
    permutation). Keeping them apart also keeps the memo key honest: `matches` compares the three
    inputs this bundle was derived from, so a bundle can never be adopted against a pattern it did
    not come out of.

    The arrays are the full-frame ones, and they are large (`pos_inv` is (nnz + 1) int64 and
    `indices_new` is nnz int32): the price of not re-sorting the keys per state, paid once per
    structure, not once per context.
    """

    #: the pattern this was derived from, the memo key, kept by reference (the shared `FOJacobian`
    #: owns the storage, so this costs nothing)
    src_indptr: np.ndarray
    src_indices: np.ndarray
    #: the column-major node relabel `col_idx * n_if + lev`, post-Morton
    new_node: np.ndarray
    o2n: np.ndarray
    n2o: np.ndarray
    col_xy: np.ndarray
    pos_inv: np.ndarray
    indices_new: np.ndarray
    indptr_new: np.ndarray

    def matches(self, indptr: np.ndarray, indices: np.ndarray, new_node: np.ndarray) -> bool:
        """True when this bundle was derived from exactly these three inputs.

        Identity is checked first because the shared-pattern path always hits it (`FOBackend` hands
        the same `FOJacobian` object to every context built for one structure), and the elementwise
        compare is the fallback that makes the key complete rather than merely fast. There is no
        third branch: an input that is neither identical nor equal recomputes.

        Args:
            indptr: The CSR row pointers.
            indices: The CSR column indices.
            new_node: Each node's new number.

        Returns:
            Whether it was.
        """

        def _same(a: np.ndarray, b: np.ndarray) -> bool:
            return a is b or (a.shape == b.shape and bool(np.array_equal(a, b)))

        return (
            _same(self.src_indptr, indptr)
            and _same(self.src_indices, indices)
            and _same(self.new_node, new_node)
        )


class FOSolveResult(NamedTuple):
    """One FO solve's outcome: the iterate, its convergence and its record."""

    u: np.ndarray  # (n_nodes, 2) [m/yr], the converged iterate
    converged: bool
    reason: int  # PETSc SNESConvergedReason
    newton_iterations: int
    ksp_iterations: int  # total linear iterations across the solve
    f_norm_scaled: float  # ‖F(u*)‖₂/√n — the deck's convergence measure
    timings: dict  # the attribution table: {phase: (seconds, calls)}
    #: SNES's own residual ladder, entry 0 being ‖F(seed)‖, recorded by PETSc during the solve, so
    #: the starting residual costs nothing to know. It is what makes a Newton count interpretable:
    #: the same count means different things from a seed that is nearly a root and from one that is
    #: worse than zero.
    f_history: np.ndarray = np.zeros(0)
    #: SNES's per-Newton linear iteration counts, the second half of ``getConvergenceHistory()``,
    #: recorded by PETSc during the solve, so it costs nothing. ``ksp_iterations`` is its sum, and
    #: the sum is the wrong scope for any claim about the operator: an inexact Newton method picks
    #: each step's linear tolerance from the residual history, so two runs with a bitwise identical
    #: Jacobian and an equal Newton count still differ by ±1 in the total once any rounding
    #: separates their iterate paths. Step 0 is the matched comparison: both start from the same
    #: iterate.
    ksp_history: np.ndarray = np.zeros(0)
    #: The RSS attribution of this solve: ``start_kb`` / ``end_kb`` (``VmRSS`` around the SNES),
    #: ``hwm_mb_end``, and ``delta_kb`` per phase with ``other`` the remainder PETSc moved while it
    #: held the interpreter. Appended with a default and read by attribute only, so every existing
    #: constructor call is untouched.
    rss: dict | None = None
    #: the outer KSP type this solve ran under, read off the KSP after any per-solve swap (`solve`'s
    #: ``krylov``), so a retry's Krylov method is a recorded fact, not an inference from its
    #: iteration count. Appended with a default, read by attribute.
    krylov: str = ""


def vm_rss_kb() -> int:
    """This process's current resident set.

    This process's current resident set (kB) from ``/proc/self/status``' ``VmRSS``: the live figure
    beside `vm_hwm_mb`'s high-water mark. A phase's RSS delta is what it left behind, which the
    monotone mark cannot see once an earlier peak covers it. 0 where ``/proc`` is unavailable.

    Returns:
        The resident set [kB].
    """
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


#: The peak observed before the most recent reset (MB). `_vm_peak_reset` resets the kernel's
#: ``VmHWM`` so a phase's own transient can be measured; without this floor that reset would destroy
#: the process peak every consumer downstream reads (a run's record writes `_rss/rank<k>.txt` from
#: `vm_hwm_mb()` at exit, `runtime.records`). The floor carries it forward, so `vm_hwm_mb()` keeps
#: meaning exactly what it meant and nothing above needs to know a reset happened.
_HWM_FLOOR_MB = 0.0


def _vm_hwm_raw_mb() -> float:
    """The kernel's ``VmHWM`` as it stands.

    The peak since the last reset, which is what a per-phase measurement wants and what no other
    caller does.

    Returns:
        The peak [MB].
    """
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def _vm_peak_reset() -> bool:
    """Reset the peak resident set to the current one.

    Reset ``VmHWM`` to the current resident set, carrying the peak observed so
    far into `_HWM_FLOOR_MB`. ``clear_refs`` mode 5 is ``CLEAR_REFS_MM_HIWATER_RSS``
    — it assigns ``mm->hiwater_rss`` and walks no page tables, so it is ~microseconds
    (unlike modes 1-4). False where ``/proc`` refuses it, in which case every
    own-peak reading below degenerates to the order-dependent one and says so.

    Returns:
        Whether the reset took.
    """
    global _HWM_FLOOR_MB
    _HWM_FLOOR_MB = max(_HWM_FLOOR_MB, _vm_hwm_raw_mb())
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
        return True
    except OSError:
        return False


def keep_peak(d: dict, name: str, pair: tuple[float, float] | None) -> None:
    """Keep the larger of two ``(entry_mb, own_peak_mb)`` readings for a phase, by their sum.

    A max, never a sum: a peak does not add up across solves, and the run's peak is the largest
    single occasion.

    ``None`` (the partition off) is a no-op, so the ledger stays empty rather than filling with
    zeros a reader would have to know to distrust.

    Args:
        d: The phase peaks, or None.
        name: The phase.
        pair: ``(entry_mb, own_peak_mb)``, or None.
    """
    if pair is None:
        return
    prev = d.get(name)
    if prev is None or (pair[0] + pair[1]) > (prev[0] + prev[1]):
        d[name] = pair


#: The phase-peak partition is opt-in and off by default: `JAXMALI_FO_PHASE_PEAKS=1` turns it on. It
#: is a measurement lever, and it costs wall on every solve (about eleven writes to
#: ``/proc/self/clear_refs`` and eleven extra `/proc` reads); nothing costs wall on the default
#: path, a measurement lever least of all. The cost is in the syscalls, so the off path takes
#: neither: `phase_peak_open` returns None immediately and every consumer is a no-op on it.
#:
#: One guard, in the opener, rather than one per call site: a site added without the guard would
#: otherwise pay the syscalls forever and nothing would say so.
#: `test_the_phase_peak_partition_is_OPT_IN_and_its_sites_go_through_the_GUARD` pins both halves.
PHASE_PEAKS = os.environ.get("JAXMALI_FO_PHASE_PEAKS", "") not in ("", "0", "false", "False")

#: The derivative spellings are selectable at run time: a replaced spelling stays selectable, so its
#: comparison with the default runs on one tree in one boot. Two selectors rather than one because
#: the two orders have different consumers (Gauss-Newton is tangent + adjoint and never reaches the
#: second-order stages), and the choice is per order. Read here and nowhere else; `_sweep_kernels`
#: keys its memo on the pair.
TANGENT_SPELLINGS = tuple(_FO_SPELLINGS["fo_tangent_spelling"]["values"])
#: `retained` is the default: forward mode over the retained cotangent kernel with both tables'
#: tangents in closed form (`geometry_tangent`, `state_tangent`): no geometry rebuild, no law
#: re-evaluation, one traversal for both second-order terms, and stage 3's dλ part is the
#: first-order sweep itself. `recompute` stays selectable and is the cross-implementation reference
#: the retained kernel is gated against.
HVP_SPELLINGS = tuple(_FO_SPELLINGS["fo_hvp_spelling"]["values"])
#: Where the element dissipation's second-order term is evaluated. `superposed` is the default and
#: the first order's own shape: the seed rides the residual's second-order traversal, into the
#: per-QP slots that traversal already fills from lam, so the term costs no walk of its own
#: (`parameter_sweep(diss_bar=)` one order up). `standalone` is the spelling it replaced, a separate
#: `jax.jvp(jax.grad(.))` over the theta-dissipation closure, kept selectable as the
#: cross-implementation reference the superposed form is gated against (`hvp_stage` seeded vs
#: unseeded + this).
_THERMAL_SO_SPELLINGS = tuple(_FO_SPELLINGS["fo_thermal_second_order"]["values"])
#: The backward step's shape: `fused`, one host call per composed backward step, or `separate`, the
#: three-primitive shape it replaced, kept selectable so a same-boot control runs on one tree. Read
#: by the FO head at node build through `backward_fusion()`.
_BACKWARD_FUSION_SPELLINGS = tuple(_FO_SPELLINGS["fo_backward_fusion"]["values"])
#: J held across the forward->backward gap: `hold_across_sweeps` keeps the fill's CSR values per
#: state in a byte-bounded store and restores them at a backward step the forward already filled,
#: recomputing only S; `refill` is the default and the control the rows compare to.
_JACOBIAN_RETENTION_SPELLINGS = tuple(_FO_SPELLINGS["fo_jacobian_retention"]["values"])
#: The store's budget, in bytes per rank: J's values only (nnz from the mesh's coupling structure);
#: oldest out, and the backward never inserts, so nothing thrashes. The geometry table is not held
#: (the install rebuilds it from the coords), and S is recomputed by the S-only kernel. It is the
#: default of a registered setting (`core/config.FO_SETTINGS["fo_jacobian_store_mb"]`), read through
#: `jacobian_store_mb`, so a transient can bound the store at T-1 states without editing a constant.
JAC_STORE_MB = _FO_SETTINGS["fo_jacobian_store_mb"]["default"]
JAC_STORE_MB_ENV = _FO_SETTINGS["fo_jacobian_store_mb"]["env"]


def _tree_nbytes(tree: object) -> int:
    """The bytes of a pytree's array leaves.

    Args:
        tree: The pytree; a leaf without ``nbytes`` counts 0.

    Returns:
        The bytes.
    """
    return int(sum(int(getattr(a, "nbytes", 0)) for a in jax.tree.leaves(tree)))


def _pc_matrix_bytes(pc: "PETSc.PC", depth: int = 0) -> int:
    """The matrices a set-up multigrid preconditioner holds.

    Every level's operator below the finest (the finest is J, counted on its own) and every
    interpolation, then the coarse solve's own preconditioner, recursively: `PETSc.Mat.getInfo`'s
    allocated nonzeros at 12 bytes each (an 8-byte value and a 4-byte column index). A
    preconditioner that is not multigrid reads 0.

    This rank's, read locally (`_MAT_INFO_LOCAL`). petsc4py's ``getInfo()`` defaults to
    ``MAT_GLOBAL_SUM``, an ``MPI_Allreduce``, and the head calls this on rank 0 alone
    (`head._op_log_fields`) on every derivative-call miss, so at np > 1 a global read would leave
    rank 0 waiting in the reduction while every worker waits for its next command. ``MAT_LOCAL`` is
    no reduction, and it is what `held_bytes` means: this rank's bytes.

    Args:
        pc: The preconditioner.
        depth: The recursion's depth.

    Returns:
        The bytes.
    """
    if depth > 3 or pc.getType() not in ("mg", "gamg"):
        return 0
    total = 0
    n = int(pc.getMGLevels())
    for lvl in range(n):
        if lvl < n - 1:
            a = pc.getMGSmoother(lvl).getOperators()[0]
            total += int(a.getInfo(_MAT_INFO_LOCAL)["nz_allocated"]) * 12
        if lvl > 0:
            interp = pc.getMGInterpolation(lvl)
            total += int(interp.getInfo(_MAT_INFO_LOCAL)["nz_allocated"]) * 12
    return total + _pc_matrix_bytes(pc.getMGCoarseSolve().getPC(), depth + 1)


#: A value a cover conversion hands back as it is.
_T = TypeVar("_T")

#: PETSc's local `PETSc.Mat.InfoType`: `PETSc.Mat.getInfo` with no cross-rank reduction, the value
#: of `PETSc.Mat.InfoType.LOCAL`, spelled as the int so this module imports no petsc4py at load
_MAT_INFO_LOCAL = cast("PETSc.Mat.InfoType", 1)

# A released array of a held `FOJacobian`: the field reads None, and nothing reads it after the
# release that writes it.
_RELEASED = cast("np.ndarray", None)


def _store_mb(env: str, default: float) -> float:
    """A store's bound, MB per rank: the override when it is set, else the registered default.

    Args:
        env: The override's environment variable.
        default: The registered default [MB].

    Returns:
        The bound [MB].

    Raises:
        ValueError: If the override is not a positive number of MB.
    """
    raw = os.environ.get(env, "")
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError:
        raise ValueError(f"{env}={raw!r}: not a number of MB") from None
    if not v > 0.0:
        raise ValueError(f"{env}={raw!r}: the bound must be positive")
    return v


def jacobian_store_mb() -> float:
    """The J store's bound, MB per rank.

    The override ``JAXMALI_FO_JAC_STORE_MB`` when it is set, else `JAC_STORE_MB`, the registered
    default where it is unset. A value that is not a positive number raises.

    Returns:
        The bound [MB].

    Raises:
        ValueError: If the override is not a positive number of MB.
    """
    return _store_mb(JAC_STORE_MB_ENV, JAC_STORE_MB)


_JAC_RETAIN = _FO_SPELLINGS["fo_jacobian_retain"]  # a spelling, not a value


def jacobian_retain() -> str:
    """Which fills the J store keeps.

    `directed`, only a forward tangent's (the registered default), or `first_visit`, every
    derivative fill whatever the sweep's direction, declared by a caller whose composition walks one
    control more than once (``JAXMALI_FO_JAC_RETAIN``). Every rank reads the environment it was
    launched with, so the served collectives take one branch. Any other value raises.

    Returns:
        The spelling.
    """
    # a process spelling: the environment, then the active configuration (the case's file, installed
    # on rank 0 by the factory), then the table default; a worker's active configuration is empty,
    # so it reads the environment it was launched with, and the collectives take one branch
    return _resolve_spelling(_JAC_RETAIN["env"])


_FAILED_SOLVE_KRYLOV = _FO_SPELLINGS["fo_failed_solve_krylov"]
_FAILED_SOLVE_KRYLOV_ENV = "JAXMALI_FO_FAILED_SOLVE_KRYLOV"
_FAILED_SOLVE_KRYLOV_SPELLINGS = tuple(_FAILED_SOLVE_KRYLOV["values"])
assert _FAILED_SOLVE_KRYLOV["env"] == _FAILED_SOLVE_KRYLOV_ENV


def failed_solve_krylov() -> str:
    """The forward's outer Krylov method after a failed warm solve.

    The forward's outer Krylov method after a failed warm solve (a declared variant): `gmres`, the
    default (the cold fallback at once, under GMRES), or `fgmres`, the variant: the failed solve is
    retried on the same context, seed and PC under FGMRES, then the cold fallback under FGMRES. Read
    on rank 0 alone (`FOBackend.solve`): the type it picks travels with the `solve` command
    (`FOSolveContext.solve(krylov=)`). Any other value raises.

    Returns:
        The spelling.
    """
    return _resolve_spelling(_FAILED_SOLVE_KRYLOV_ENV)


_COARSE_PROLONGATOR = _FO_SPELLINGS["fo_coarse_prolongator"]
_COARSE_PROLONGATOR_ENV = "JAXMALI_FO_COARSE_PROLONGATOR"
assert _COARSE_PROLONGATOR["env"] == _COARSE_PROLONGATOR_ENV


def coarse_prolongator() -> str:
    """When the forward's coarse GAMG builds its prolongator.

    `options`, the default (PETSc's options decide, `mg_coarse_pc_gamg_reuse_interpolation`), or
    `per_solve`, the variant: the SNES's coarse PC is reset at each velocity solve's start, so its
    first set-up builds the prolongator at that state and the later ones reuse it within the solve.
    Read on rank 0 alone (`FOSolveContext.solve`): it travels with the `solve` command, so every
    rank resets together. Any other value raises.

    Returns:
        The spelling.
    """
    return _resolve_spelling(_COARSE_PROLONGATOR_ENV)


_FORWARD_PC = _FO_SPELLINGS["fo_forward_preconditioner"]
_FORWARD_PC_ENV = "JAXMALI_FO_FORWARD_PRECONDITIONER"
assert _FORWARD_PC["env"] == _FORWARD_PC_ENV

#: The forward PC with no Krylov method inside it, the 2D coarse one GAMG cycle in MueLu's form:
#: nine options, as `core.config.fo_petsc_options_from_template` parses them (strings). They sit
#: under the SNES's prefix (`set_scoped_options(self._prefix, ...)`, below), so the derivative
#: path's own PCMG, under `adj_`, never reads them, and none is a `ksp_*` key the adjoint forwards.
LINEAR_FORWARD_PC_OPTIONS: dict = {
    "mg_levels_1_ksp_type": "chebyshev",
    "mg_coarse_ksp_type": "preonly",
    "mg_coarse_pc_gamg_coarse_eq_limit": "2000",
    "mg_coarse_mg_levels_ksp_type": "richardson",
    "mg_coarse_mg_levels_pc_type": "sor",
    "mg_coarse_mg_levels_ksp_max_it": "4",
    "mg_coarse_mg_coarse_ksp_type": "richardson",
    "mg_coarse_mg_coarse_pc_type": "sor",
    "mg_coarse_mg_coarse_ksp_max_it": "4",
}


def forward_preconditioner() -> str:
    """The forward solve's preconditioner.

    The forward solve's preconditioner (a declared variant): `krylov`, the default (the recipe's
    PCMG, with a Krylov method at each level), or `linear` (:data:`LINEAR_FORWARD_PC_OPTIONS`). Read
    on rank 0 alone, once, in `FOBackend.__init__`: the options it selects travel in the backend's
    `petsc_options` with the build. Any other value raises.

    Returns:
        The spelling.
    """
    return _resolve_spelling(_FORWARD_PC_ENV)


def forward_petsc_options(
    petsc_options: "dict | None", spelling: str, derivative_pc: str
) -> dict | None:
    """Pure: the backend's PETSc options under the forward PC ``spelling``.

    ``krylov`` returns ``petsc_options`` itself, unchanged (the reduction: where the variant is not
    selected the backend is built from the caller's options). ``linear`` returns a new dict, the
    caller's options followed by :data:`LINEAR_FORWARD_PC_OPTIONS` in order. It raises when a
    caller's option sets one of the nine to another value (neither wins silently), and under
    ``derivative_pc = "shared"``, where the derivative KSP runs on the SNES's own PC object and the
    variant would reach the derivative solves.

    Args:
        petsc_options: The case's options, or None.
        spelling: The forward preconditioner.
        derivative_pc: The derivative preconditioner.

    Returns:
        The options.

    Raises:
        ValueError: If the linear spelling meets an unsupported setting or a clashing option.
    """
    if spelling not in _FORWARD_PC["values"]:
        raise ValueError(
            f"fo_forward_preconditioner={spelling!r}: not one of {_FORWARD_PC['values']}"
        )
    if spelling == "krylov":
        return petsc_options
    if derivative_pc == "shared":
        raise ValueError(
            "fo_forward_preconditioner = linear with fo_derivative_preconditioner = shared: the "
            "derivative KSP runs on the SNES's PC object, so the linear PC's options would reach "
            "the derivative solves"
        )
    opts = dict(petsc_options or {})
    clash = {
        k: (opts[k], v)
        for k, v in LINEAR_FORWARD_PC_OPTIONS.items()
        if k in opts and str(opts[k]) != v
    }
    if clash:
        raise ValueError(f"fo_forward_preconditioner = linear: the case's options set {clash}")
    return {**opts, **LINEAR_FORWARD_PC_OPTIONS}


_FLOW_RATE_BRANCHES = _FO_SPELLINGS["fo_flow_rate_branches"]
_FLOW_RATE_BRANCHES_ENV = "JAXMALI_FO_FLOW_RATE_BRANCHES"
assert _FLOW_RATE_BRANCHES["env"] == _FLOW_RATE_BRANCHES_ENV


def flow_rate_branches() -> str:
    """How the Paterson–Budd rate factor's two branches are spelled.

    `shared`, the default (both branches at the pressure-corrected temperature), or `own_domain`,
    the declared variant (`rheology.paterson_budd_flow_rate_albany(own_domain=True)`). Read on rank
    0 alone (`FOBackend`): it rides the static's params into every `FOGrid`, so the served workers
    take it from the grid payload. Any other value raises.

    Returns:
        The spelling.
    """
    return _resolve_spelling(_FLOW_RATE_BRANCHES_ENV)


def linearization_store_mb() -> float:
    """The per-state linearization store's bound, MB per rank of what the context holds.

    The override ``JAXMALI_FO_LIN_STORE_MB`` when it is set, else the registered default. Read on
    rank 0 alone: the count it fixes is carried to the workers (`_retain_linearization`). A value
    that is not a positive number raises.

    Returns:
        The bound [MB].

    Raises:
        ValueError: If the override is not a positive number of MB.
    """
    return _store_mb(LIN_STORE_MB_ENV, LIN_STORE_MB)


#: u* held across composed calls: `hold_across_calls` keeps each forward step's converged root per
#: (state, starting iterate) on the head, and a repeat walk at a fixed control adopts it without
#: SNES; `resolve` solves at every call. Read by `FOBackend.solve` (the lookup) and
#: `FOBackend.tangent` (the directed insert).
_SOLUTION_RETENTION_SPELLINGS = tuple(_FO_SPELLINGS["fo_solution_retention"]["values"])
#: A store hit at the state the context already holds: `skip_when_held` serves it in place (no
#: construct, no install), so the retained derivative state and the linear memo survive and the
#: tangent behind it re-fills nothing; `always` is the replaced behaviour, a fresh construct and a
#: full install on every hit. Read by `FOBackend.solve` alone.
_STORE_INSTALL_SPELLINGS = tuple(_FO_SPELLINGS["fo_store_install"]["values"])
#: Where the backend's re-entrant kernels execute. `ambient` (the device the backend was built on,
#: entered at every public operator, `head._serialised`) is the default; `callback` is what JAX's
#: `pure_callback` leaves as the default device (always CPU 0), kept selectable. One device => the
#: same device.
_KERNEL_PLACEMENT_SPELLINGS = tuple(_FO_SPELLINGS["fo_kernel_placement"]["values"])
TANGENT_SPELLING_ENV = "JAXMALI_FO_TANGENT_SPELLING"
HVP_SPELLING_ENV = "JAXMALI_FO_HVP_SPELLING"
_THERMAL_SO_ENV = "JAXMALI_FO_THERMAL_SO"
BACKWARD_FUSION_ENV = "JAXMALI_FO_BACKWARD_FUSION"
JACOBIAN_RETENTION_ENV = "JAXMALI_FO_JACOBIAN_RETENTION"
SOLUTION_RETENTION_ENV = "JAXMALI_FO_SOLUTION_RETENTION"
STORE_INSTALL_ENV = "JAXMALI_FO_STORE_INSTALL"
_HEATING_VERDICT_ENV = "JAXMALI_FO_HEATING_VERDICT"  # a declared variant
_HEATING_U_PAYLOAD_ENV = "JAXMALI_FO_HEATING_U_PAYLOAD"
_HEATING_U_DIRICHLET_ENV = "JAXMALI_FO_HEATING_U_DIRICHLET"
_HEATING_PAYLOAD_ENV = "JAXMALI_FO_HEATING_PAYLOAD"
_KERNEL_PLACEMENT_ENV = "JAXMALI_FO_KERNEL_PLACEMENT"
#: How the tangent pushes `du` through the output map: `apply`, the map applied to `du` directly,
#: which is its jvp on the default path, where the map is linear in `u`; `jvp` is the replaced
#: spelling, `jax.jvp` computing and discarding the primal. Read by `FOBackend.tangent` alone, on
#: the default branch.
OUTPUT_PUSHFORWARD_SPELLINGS = tuple(_FO_SPELLINGS["fo_output_pushforward"]["values"])
OUTPUT_PUSHFORWARD_ENV = "JAXMALI_FO_OUTPUT_PUSHFORWARD"
#: The derivative path's preconditioner: `own`, the default, a second two-level PCMG on the same J,
#: prolongation, coarse operator and rigid family, configured by the recipe plus
#: `DERIVATIVE_MG_OPTIONS`; `shared`, the replaced spelling, `ksp_adj` holding the SNES KSP's PC
#: object. The forward is the same objects under both. The caller's argument, per backend, never
#: resolved here: `FOSolveContext(derivative_pc=)` takes it, its default is the table's constant
#: below, and the one resolver from a case (the caller's value, the declared override
#: `JAXMALI_FO_DERIVATIVE_PC`, the case's `namelist.jaxmali`, the table default) is
#: `solver/factory.derivative_pc_for_case`. Carried to the served workers by the build broadcast: a
#: preconditioner is a collective object and a worker reads no case.
DERIVATIVE_PC_SPELLINGS = tuple(_FO_SPELLINGS["fo_derivative_preconditioner"]["values"])
DERIVATIVE_PC_DEFAULT: str = _FO_SPELLINGS["fo_derivative_preconditioner"]["default"]
#: The derivative θ-kernels' element block: the `map_elements` chunk the kernels `_sweep_kernels`
#: builds (the tangent's `jvp`, the adjoint's `sweep`, the dissipation tangent) walk the element
#: axis in. ``0`` inherits the banked block (`banked_block_kw`, 32), so every builder emits the
#: graph every banked digest was made with. A positive value is the caller's argument per backend,
#: as `derivative_pc` is (`FOSolveContext(derivative_elem_block=)`, carried to the served workers by
#: the build), and never read here from process state: the θ-kernels' optimum is not the forward's.
_DERIVATIVE_ELEM_BLOCK_INHERIT: int = 0


def banked_block_kw() -> dict:
    """What inherit resolves to.

    The block every derivative bank was made at (`assembly.REMAINDER_BLOCK`, 32), not the forward's
    `ELEM_BLOCK`. Empty when the forward's block is that block; at the forward's default block of 8
    it is ``{"elem_block": 32}``. Following a forward-only block (`JAXMALI_FO_ELEM_BLOCK=8`) the
    derivative kernels would walk 8, where the transposes of `_stress_block`'s two `qm` broadcasts
    lower with a width-dependent reduction order and θ̄ moves at round-off. The device form
    (`ELEM_BLOCK = None`, the plain `vmap`) is followed as before: a device run declares its own
    derivative block.

    Returns:
        The builder keywords.
    """
    from jaxmali.solver.fo import assembly

    if assembly.ELEM_BLOCK in (assembly.REMAINDER_BLOCK, None):
        return {}
    return {"elem_block": assembly.REMAINDER_BLOCK}


#: The derivative recipe's own keys, layered over the recipe's options under the derivative PC's
#: prefix. The first makes the derivative PC a function of the state: GAMG reuses its prolongator by
#: default (`gamg.c:1970`), so a PC set up at many states would carry the first one's aggregation
#: (`own` is `shared` bitwise once reuse is off on both); a derivative setup is one per
#: linearization, so the rebuild is cheap. The second is the coarse GMRES tolerance, 3e-2 instead of
#: PETSc's default 1e-5, which the outer FGMRES cannot see (iterations per derivative solve
#: unchanged within path noise) at a fraction of the coarse wall. A case reaches these keys, and
#: only these, with an `adj_` prefix in its `petsc.jaxmali`.
DERIVATIVE_MG_OPTIONS: dict = {
    "mg_coarse_pc_gamg_reuse_interpolation": "false",
    "mg_coarse_ksp_rtol": 3.0e-2,
}
#: The per-state linearization store, `fo_linearization_retention`: a per-backend argument as
#: `derivative_pc` is (`FOSolveContext(linearization_retention=)`, carried to the served workers by
#: the build broadcast, resolved from a case by `solver/factory.linearization_retention_for_case`).
#: `single` holds one installed state and one derivative operator (`self.mat` + `ksp_adj`);
#: `per_state` holds, per (state key, root digest), the installed fields, J as its own Mat and its
#: own derivative KSP/PC, and serves a revisit with only the QP geometry and S recomputed
#: (`serve_held_linearization`).
LINEARIZATION_RETENTION_SPELLINGS = tuple(_FO_SPELLINGS["fo_linearization_retention"]["values"])
LINEARIZATION_RETENTION_DEFAULT: str = _FO_SPELLINGS["fo_linearization_retention"]["default"]
#: its bound, MB per rank of what this context holds, read on rank 0 alone (the count it
#: fixes rides the fill-bearing commands to the workers — see `_retain_linearization`)
LIN_STORE_MB_ENV = _FO_SETTINGS["fo_linearization_store_mb"]["env"]
LIN_STORE_MB = _FO_SETTINGS["fo_linearization_store_mb"]["default"]
#: The worker ledger's write cadence, seconds: the ledger grows one row per command and is rewritten
#: whole, so a per-command write would cost O(commands) per command. Written on this clock, at
#: `close`, and at the loop's exit; a killed run banks what it had within it.
_LEDGER_WRITE_S = 30.0
#: The per-state store's held set and scope: the third and fourth argument spellings
#: (`core/config.FO_SPELLINGS`), refining `fo_linearization_retention`, resolved by the factory (the
#: caller, the declared override, the case's file, the table default), carried to every rank in the
#: context's build kw so the set every rank holds is identical by construction (the collective
#: store's premise), and never process state (`set_active_spellings` refuses them)
LIN_HELD_SPELLINGS = tuple(_FO_SPELLINGS["fo_linearization_held"]["values"])
LIN_HELD_DEFAULT = _FO_SPELLINGS["fo_linearization_held"]["default"]
LIN_SCOPES = tuple(_FO_SPELLINGS["fo_linearization_scope"]["values"])
LIN_SCOPE_DEFAULT = _FO_SPELLINGS["fo_linearization_scope"]["default"]
#: the seven components an entry can hold, in the order the readings report them
_LIN_HELD_COMPONENTS = ("fields", "binding", "jacobian", "coarse", "pc", "krylov", "construct")
#: each spelling's held set: the enumerated configurations, nothing else
_HELD_SETS = {
    "all": frozenset(_LIN_HELD_COMPONENTS),
    "no_fields": frozenset(_LIN_HELD_COMPONENTS) - {"fields"},
    "no_fields_construct": frozenset(_LIN_HELD_COMPONENTS) - {"fields", "construct"},
    "operator": frozenset({"jacobian", "coarse", "pc", "krylov"}),
    "jacobian": frozenset({"jacobian"}),
    "none": frozenset(),
    # the Krylov workspace is a solve's, not an entry's: the KSP is made on the held (already
    # set-up) PC at the serve and destroyed when the entry is left
    "no_krylov": frozenset(_LIN_HELD_COMPONENTS) - {"krylov"},
    # `no_krylov`'s set, with the node-length installed arrays held on a served worker as its
    # cover's rows (`HELD_COVER_ROWS`): the same components, held smaller
    "lean": frozenset(_LIN_HELD_COMPONENTS) - {"krylov"},
}
assert set(_HELD_SETS) == set(LIN_HELD_SPELLINGS), "the held sets and the table's values differ"
#: The spellings under which a served worker holds its cover's rows. An entry's `fields` are the
#: installed state's arrays, and the six nodal fields, the coordinates and the constraint weight are
#: at full-mesh node length on every rank (the install broadcasts one payload). A worker's kernels
#: gather the nodal fields and the coordinates at the nodes of its own incident elements, so under
#: these spellings a worker's entry keeps those rows alone (`CoverRows`) and a serve expands them
#: into the full-length arrays the kernels take, the rows outside the cover NaN: a read there is
#: loud, never a wrong number. The constraint weight is not gathered: it blends every node's row
#: (`apply_dirichlet`) and is held whole. Rank 0 holds whole arrays (the head reads them at full
#: length, `projected_candidate`); np=1 and the replicated shape have no served worker. A row
#: modifier, not a component: the held set is `no_krylov`'s, so every membership test on the set
#: stands, and the set's name is `no_krylov`, never the modifier.
HELD_COVER_ROWS = frozenset({"lean"})
assert HELD_COVER_ROWS <= set(_HELD_SETS)


def parse_linearization_held(spelling: "str | None") -> frozenset:
    """The held set a spelling names.

    The held set a spelling names (``None`` = the table default); an unknown spelling raises, never
    a nearest set.

    Args:
        spelling: The spelling, or None for the default.

    Returns:
        The held set.

    Raises:
        ValueError: If the spelling is unknown.
    """
    name = LIN_HELD_DEFAULT if spelling is None else str(spelling)
    if name not in _HELD_SETS:
        raise ValueError(f"fo_linearization_held={name!r}: not one of {LIN_HELD_SPELLINGS}")
    return _HELD_SETS[name]


#: the FO file key each selector reads, and the table that owns its value set
#: (`core/config.FO_SPELLINGS`). The tuples above are derived from it, so the values are declared
#: once.
SPELLING_KEYS = {
    TANGENT_SPELLING_ENV: "fo_tangent_spelling",
    HVP_SPELLING_ENV: "fo_hvp_spelling",
    _THERMAL_SO_ENV: "fo_thermal_second_order",
    BACKWARD_FUSION_ENV: "fo_backward_fusion",
    JACOBIAN_RETENTION_ENV: "fo_jacobian_retention",
    SOLUTION_RETENTION_ENV: "fo_solution_retention",
    STORE_INSTALL_ENV: "fo_store_install",
    _HEATING_VERDICT_ENV: "fo_heating_verdict",
    _HEATING_U_PAYLOAD_ENV: "fo_heating_u_payload",
    _HEATING_U_DIRICHLET_ENV: "fo_heating_u_dirichlet",
    _HEATING_PAYLOAD_ENV: "fo_heating_payload",
    _KERNEL_PLACEMENT_ENV: "fo_kernel_placement",
    OUTPUT_PUSHFORWARD_ENV: "fo_output_pushforward",
    _JAC_RETAIN["env"]: "fo_jacobian_retain",  # moved from the settings
    _FAILED_SOLVE_KRYLOV_ENV: "fo_failed_solve_krylov",
    _COARSE_PROLONGATOR_ENV: "fo_coarse_prolongator",
    _FORWARD_PC_ENV: "fo_forward_preconditioner",
    _FLOW_RATE_BRANCHES_ENV: "fo_flow_rate_branches",
}
#: The spellings that are a caller's argument, not process state: absent from `SPELLING_KEYS`
#: above, so neither `_resolve_spelling` nor `active_spellings` can resolve them, and refused by
#: `set_active_spellings`, so `ACTIVE_SPELLINGS` cannot hold them. Each reaches its context as an
#: argument, from one resolver in the factory.
ARGUMENT_SPELLINGS = (
    "fo_derivative_preconditioner",
    "fo_linearization_retention",
    "fo_linearization_held",
    "fo_linearization_scope",
    "fo_capacity",  # the static's (`fo_static(capacity=)`), never the context's
)
#: the argument each reaches its context as (`FOSolveContext(<arg>=)`, the factory's resolver);
#: `fo_capacity` reaches the static (`FOBackend(capacity=)` → `fo_static`), not the context
_ARGUMENT_SPELLING_ARGS = {
    "fo_derivative_preconditioner": "derivative_pc",
    "fo_linearization_retention": "linearization_retention",
    "fo_linearization_held": "linearization_held",
    "fo_linearization_scope": "linearization_scope",
    "fo_capacity": "capacity",
}
#: the fixed capacity's vertex set (`one_ring` | `mesh`), the backend's argument
CAPACITY_SPELLINGS = tuple(_FO_SPELLINGS["fo_capacity"]["values"])
CAPACITY_DEFAULT: str = _FO_SPELLINGS["fo_capacity"]["default"]

#: The active configuration: the case's own `namelist.jaxmali`, installed by
#: `solver/factory.solver_from_case` before the backend is built, because the backend's
#: configuration is the factory's to read. Empty means "nobody stated one", which resolves to
#: `FO_SPELLINGS`' defaults, exactly as an absent file does.
ACTIVE_SPELLINGS: dict = {}


def set_active_spellings(spellings: "dict | None") -> None:
    """Install the derivative spellings a case states.

    Unknown keys and unsupported values raise here as well as in the parser, because a caller may
    build this dict itself (a gate pinning one spelling) and a selector that silently ignores what
    it is handed would be a silent default one level up.

    Args:
        spellings: The spellings, by key, or None.

    Raises:
        ValueError: If a key or a value is unknown.
    """
    from jaxmali.core.config import FO_SPELLINGS

    global ACTIVE_SPELLINGS
    d = dict(spellings or {})
    for k, v in d.items():
        if k in ARGUMENT_SPELLINGS:
            _arg = _ARGUMENT_SPELLING_ARGS[k]
            raise ValueError(
                f"{k} is a per-backend ARGUMENT, not process state: pass it as "
                f"`{_arg}=` to `solver_from_case` / `FOBackend` / `FOSolveContext`, "
                f"resolved from a case by `solver.factory.{_arg}_for_case`"
            )
        if k not in FO_SPELLINGS:
            raise ValueError(f"unknown derivative spelling key {k!r}; {sorted(FO_SPELLINGS)}")
        if v not in FO_SPELLINGS[k]["values"]:
            raise ValueError(f"{k}={v!r}: not one of {sorted(FO_SPELLINGS[k]['values'])}")
    ACTIVE_SPELLINGS = d


def active_spellings() -> dict:
    """What every derivative kernel will be built with, env overrides applied.

    The dict a run's provenance should record. One function, so a probe, a run's record and a gate
    cannot disagree about what was actually selected. The argument spellings (`ARGUMENT_SPELLINGS`)
    are not here: they are per backend, and provenance reads them from the backend that was built.

    Returns:
        The spellings, by key.
    """
    return {k: _resolve_spelling(env) for env, k in SPELLING_KEYS.items()}


def _resolve_spelling(env: str) -> str:
    """Resolve a spelling from the environment, the configuration, then the table default.

    ENV -> the active configuration -> the table default, and an unknown value raises at every
    rung.

    The order is not arbitrary. The environment variable is the run-level override a same-boot
    comparison needs (one boot, two spellings), and an override the configuration could veto is not
    an override, so it wins. The file is the run's configuration and is what a run is reproducible
    from; the table default is what an absent file means. A silently-defaulted selector is how a
    comparison measures the wrong arm, which is why nothing here falls back to a nearest match.

    Args:
        env: The spelling's environment variable.

    Returns:
        The spelling.

    Raises:
        ValueError: If a rung's value is unknown.
    """
    from jaxmali.core.config import FO_SPELLINGS

    key = SPELLING_KEYS[env]
    spec = FO_SPELLINGS[key]
    v = os.environ.get(env, "") or ACTIVE_SPELLINGS.get(key) or spec["default"]
    if v not in spec["values"]:
        raise ValueError(f"{env}={v!r}: not one of {tuple(spec['values'])}")
    return v


def thermal_second_order_spelling() -> str:
    """Which spelling of the element dissipation's second-order term the HVP uses.

    An unknown value raises rather than falling back, for `derivative_spellings`' own reason: a
    silently-defaulted selector is how a comparison measures the wrong arm.

    Returns:
        The spelling.
    """
    return _resolve_spelling(_THERMAL_SO_ENV)


def jacobian_retention() -> str:
    """Whether a derivative fill's J is held per state across the forward->backward gap.

    Whether a derivative fill's J is held per state across the forward->backward gap
    (`hold_across_sweeps`, selectable) or re-assembled at every backward miss (`refill`, the
    default: holding saves little composed wall for a large summed peak). Read at every
    retain/restore site through the one resolver, so a gate can flip it per call.

    Returns:
        The spelling.
    """
    return _resolve_spelling(JACOBIAN_RETENTION_ENV)


def solution_retention() -> str:
    """Whether a forward step's converged u* is held across composed calls.

    Whether a forward step's converged u* is held across composed calls (`hold_across_calls`) so a
    repeat walk at a fixed control adopts it without SNES, or re-solved at every call (`resolve`).
    Read at the lookup and at the directed insert through the one resolver, so a gate can flip it
    per call.

    Returns:
        The spelling.
    """
    return _resolve_spelling(SOLUTION_RETENTION_ENV)


def store_install() -> str:
    """What a u* store hit does to the context when it is already at that state.

    ``skip_when_held`` serves it in place; ``always`` constructs and installs, the behaviour it
    replaced, which clears the retained derivative state, so every tangent behind a served forward
    re-fills. Read at the hit through the one resolver, so a gate can flip it per call.

    Returns:
        The spelling.
    """
    return _resolve_spelling(STORE_INSTALL_ENV)


def heating_verdict() -> str:
    """Who decides that the heating export's state is the installed one.

    ``identity`` compares array memory against what the context holds, ``declared`` takes
    `FOBackend.heating()`'s declaration. Read at the export through the one resolver, so a gate can
    flip it per call.

    Returns:
        The spelling.
    """
    return _resolve_spelling(_HEATING_VERDICT_ENV)


def _heating_u_payload() -> str:
    """What a verdict-failed `dissipation_u_pullback` sends the served workers.

    ``whole`` the grid and fields, ``dirichlet`` the Dirichlet values alone, the one input a
    worker's kernel reads of them. Read on the driving rank through the one resolver, so a gate can
    flip it per call.

    Returns:
        The spelling.
    """
    return _resolve_spelling(_HEATING_U_PAYLOAD_ENV)


def _heating_u_dirichlet() -> str:
    """Which Dirichlet values a served worker's heating u-pullback reads on the held branch.

    ``installed`` its installed `dv`, as the driving rank and the forward's installed walk read
    them; ``dropped`` none, so `apply_dirichlet` prescribes zero (the replaced behaviour). Read on
    the driving rank through the one resolver.

    Returns:
        The spelling.
    """
    return _resolve_spelling(_HEATING_U_DIRICHLET_ENV)


def _heating_payload() -> str:
    """What a verdict-failed forward heating export sends the served workers.

    ``whole`` the grid and fields, ``cover`` the grid's per-state arrays and the fields at each
    worker's cover rows and incident elements, which a worker walks on its local grid. Read on the
    driving rank through the one resolver, so a gate can flip it per call.

    Returns:
        The spelling.
    """
    return _resolve_spelling(_HEATING_PAYLOAD_ENV)


def kernel_placement() -> str:
    """Where the backend's re-entrant kernels execute.

    `ambient`, the device the backend was built on, entered at every public operator, or `callback`,
    the device JAX's `pure_callback` leaves as the default (always CPU 0). Read at every host entry
    through the one resolver, so a same-boot control flips it per run.

    Returns:
        The spelling.
    """
    return _resolve_spelling(_KERNEL_PLACEMENT_ENV)


def output_pushforward() -> str:
    """How the tangent pushes ``du`` through the output map on the default path.

    ``apply``, the map applied to ``du``, which is its jvp where the map is linear in ``u``;
    ``jvp``, the replaced `jax.jvp`, computing and discarding the primal. Read at every tangent
    through the one resolver, so the control runs on this tree.

    Returns:
        The spelling.
    """
    return _resolve_spelling(OUTPUT_PUSHFORWARD_ENV)


def backward_fusion() -> str:
    """Which shape the composed ``jax.jvp(jax.grad(.))``'s backward step takes.

    ``fused``, one host call per step, or ``separate``, the three-primitive shape it replaced (the
    HVP with its root adjoint, the primal adjoint, a second adjoint at the cotangent's tangent; the
    HVP's chain by the eager spelling; a one-slot tangent stash). The replaced shape stays
    selectable so a same-boot control runs on the same tree, not on a checkout of an older commit.

    Returns:
        The spelling.
    """
    return _resolve_spelling(BACKWARD_FUSION_ENV)


def derivative_spellings() -> tuple[str, str]:
    """``(tangent, hvp)``: which spelling of each derivative order the context builds.

    ``retained`` / ``retained`` are the defaults; ``closure``, ``recompute`` and ``taped`` are the
    spellings they replaced and all three stay selectable. An unknown value raises rather than
    falling back: a silently-defaulted selector is how a comparison measures the wrong arm.

    The run's configuration comes from the case's file (`namelist.jaxmali`'s `fo_tangent_spelling` /
    `fo_hvp_spelling`), and the environment variable is the run-level override on top of it, so a
    run's behaviour never depends on a runtime flag nothing in the case records.

    Returns:
        ``(tangent, hvp)``.
    """
    return _resolve_spelling(TANGENT_SPELLING_ENV), _resolve_spelling(HVP_SPELLING_ENV)


def phase_peak_open() -> int | None:
    """Begin a phase's own-peak measurement.

    The resident set at entry (kB), with ``VmHWM`` reset so what follows measures this phase and
    nothing before it.

    ``None`` when the partition is off, which is the default, and that path does no syscall, because
    the syscalls are the cost.

    Returns:
        The resident set at entry [kB], or None.
    """
    if not PHASE_PEAKS:
        return None
    r = vm_rss_kb()
    _vm_peak_reset()
    return r


def phase_peak_close(entry_kb: int | None) -> tuple[float, float] | None:
    """``(resident_at_entry_mb, own_peak_mb)`` for the phase opened at ``entry_kb``.

    Why two numbers and not one: ``VmHWM`` is a monotone maximum, so "the HWM this phase raised"
    says which phase reached the ceiling first, not which phase needs the most: an order-dependent
    reading that cannot answer what to cut (cutting one phase's transient can move the process peak
    by nothing when the next phase rises into the space it left).

    With these two the model is ``phase_peak = resident_at_entry + own_peak``, the process peak is
    the max of that over phases, and cutting phase X lowers the process peak only if X is the unique
    argmax and the runner-up is materially below it: the operational question, and a prediction the
    phase ledger can be checked against before a run is spent.

    Args:
        entry_kb: The resident set at the phase's entry [kB], or None.

    Returns:
        ``(resident_at_entry_mb, own_peak_mb)``, or None.
    """
    if entry_kb is None:
        return None
    entry_mb = entry_kb / 1024.0
    return entry_mb, max(_vm_hwm_raw_mb() - entry_mb, 0.0)


def rank_os_counters() -> dict:
    """The per-process OS view a per-rank kernel-speed difference can hide in.

    minor/major faults, voluntary/involuntary context switches, ``AnonHugePages`` (how much of the
    resident set is THP-backed), the current MHz of the CPU this thread runs on, and the CPU id.
    Each is one ``/proc`` read; the whole dict is ~1 ms and it is recorded after each solve on every
    rank.

    Returns:
        The counters.
    """
    out: dict = {}
    try:
        with open("/proc/self/stat") as fh:
            f = fh.read().split(")")[1].split()
        out["minflt"], out["majflt"] = int(f[7]), int(f[9])
        out["cpu"] = int(f[36])
    except (OSError, ValueError, IndexError):
        pass
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(("voluntary_ctxt_switches", "nonvoluntary_ctxt_switches")):
                    out[line.split(":")[0]] = int(line.split()[1])
    except OSError:
        pass
    try:
        with open("/proc/self/smaps_rollup") as fh:
            for line in fh:
                if line.startswith(("AnonHugePages", "Rss:")):
                    out[line.split(":")[0].lower()] = int(line.split()[1]) // 1024
    except OSError:
        pass
    try:
        cpu = out.get("cpu")
        if cpu is not None:
            with open(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq") as fh:
                out["mhz"] = int(fh.read().strip()) // 1000
    except (OSError, ValueError):
        pass
    return out


#: The worker memory census is opt-in and off by default. `JAXMALI_FO_CENSUS=<dir>` makes every rank
#: write `<dir>/rank<k>.json` at `close`: the allocation-site walk, on every rank, where most of the
#: footprint is. Off, it costs one `os.environ.get` per `close` command (not per Newton step, not
#: per solve), so there is no default-path cost; on, it costs one walk of the live set at the end of
#: a run whose numbers are then not a timing measurement.
_CENSUS_DIR_ENV = "JAXMALI_FO_CENSUS"


def _mallinfo() -> dict:
    """Glibc's `mallinfo2`: the heap's live-vs-retained split, which no `/proc` reading gives.

    `uordblks` is allocated-and-in-use, `fordblks` is freed-but-held-by-the-allocator, `hblkhd` is
    what went to `mmap` directly (allocations over `MALLOC_MMAP_THRESHOLD_`).

    The point of reading it is that `fordblks` is a named, attackable term. RSS cannot tell a live
    array from a freed one the allocator has not returned; this can, and `malloc_trim` below turns
    the difference into a measurement rather than an inference. `mallinfo2` (not glibc's mallinfo)
    because the 32-bit `int` fields of the original silently wrap at 2 GB. Empty where libc has no
    `mallinfo2` (musl, or glibc < 2.33).

    Returns:
        The heap's counters.
    """
    import ctypes

    class _MI2(ctypes.Structure):
        _fields_ = [
            (n, ctypes.c_size_t)
            for n in (
                "arena",
                "ordblks",
                "smblks",
                "hblks",
                "hblkhd",
                "usmblks",
                "fsmblks",
                "uordblks",
                "fordblks",
                "keepcost",
            )
        ]

    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.mallinfo2.restype = _MI2
        mi = libc.mallinfo2()
    except (OSError, AttributeError):
        return {}
    return {f[0]: getattr(mi, f[0]) / 1e6 for f in _MI2._fields_}  # MB


def _malloc_trim() -> bool:
    """Ask glibc to return free heap to the kernel.

    Used only by the census, to measure how much of a rank's resident set is retained-but-free: the
    term `MALLOC_TRIM_THRESHOLD_=0` exists to attack, measured instead of assumed.

    Returns:
        Whether memory was returned.
    """
    import ctypes

    try:
        return bool(ctypes.CDLL("libc.so.6").malloc_trim(0))
    except (OSError, AttributeError):
        return False


#: Root packages `walk_arrays` will not descend into. Matched as a root package, never as a prefix:
#: `"jaxmali.solver.fo.solve".startswith("jax")` is true, so a prefix match would refuse every
#: object the walk exists to walk and report `0 arrays` for a worker holding hundreds of megabytes:
#: a silent zero, from a filter that reads correctly. Pinned by
#: `test_the_walk_DESCENDS_a_jaxmali_object_and_REFUSES_a_jax_one`.
NO_WALK = frozenset({"jax", "jaxlib", "petsc4py", "numpy"})


def walk_arrays(root: str, label: str, *, max_depth: int = 8) -> list:
    """Every distinct array reachable from `root`, as ``(path, kind, dtype, shape, MB)``.

    dtype-carrying, identity-keyed.

    Both properties are load-bearing. Identity, because the same pattern is handed to several
    contexts and counting it once per holder invents megabytes that are not there: the economy's
    whole design is one pattern per structure. Dtype, because an index array silently re-widened to
    int64 (an `inv[p]` that takes `inv`'s dtype) has the right shape and twice the size, and a
    census that prints only shapes cannot see it.

    Descends dataclass fields, `__dict__`, dicts, and tuples/lists. The refusal is a deny-list, not
    an allow-list: allowing only `jaxmali.*` objects would make the walk impossible to exercise on
    anything but run types (including by its own test), and it would silently return nothing for a
    root the module check happened to reject rather than saying so. Refused: `jax`/`jaxlib`
    internals and `petsc4py`, which expose no Python attributes worth walking and whose bytes are
    counted by `mallinfo2`/RSS instead.

    Args:
        root: The object walked.
        label: Its path's root.
        max_depth: The walk's depth at most.

    Returns:
        ``(path, kind, dtype, shape, MB)`` per array.
    """
    import numpy as _np

    seen_obj: set = set()
    seen_arr: set = set()
    out: list = []

    def rec(o: object, path: str, d: int) -> None:
        if d > max_depth or id(o) in seen_obj:
            return
        if isinstance(o, (_np.ndarray, jax.Array)):
            if id(o) in seen_arr:
                return
            seen_arr.add(id(o))
            out.append(
                (
                    path,
                    "np" if isinstance(o, _np.ndarray) else "jax",
                    str(o.dtype),
                    tuple(o.shape),
                    float(o.size) * o.dtype.itemsize / 1e6,
                )
            )
            return
        if isinstance(o, (str, bytes, int, float, bool, type(None))):
            return
        seen_obj.add(id(o))
        if isinstance(o, dict):
            for k, v in o.items():
                rec(v, f"{path}[{k}]", d + 1)
        elif isinstance(o, (tuple, list)):
            for i, v in enumerate(o):
                rec(v, f"{path}[{i}]", d + 1)
        elif dataclasses.is_dataclass(o):
            for f in dataclasses.fields(o):
                rec(getattr(o, f.name, None), f"{path}.{f.name}", d + 1)
        elif hasattr(o, "__dict__") and str(type(o).__module__).split(".")[0] not in NO_WALK:
            for k, v in vars(o).items():
                rec(v, f"{path}.{k}", d + 1)

    rec(root, label, 0)
    return out


def worker_census(held: dict, *, mesh_nodes: "int | None" = None) -> dict:
    """What this rank's resident set is made of.

    `held` maps a label to an object this rank is keeping alive (the contexts, the economy). Returns
    four partitions of the same bytes, each measured a different way, so a term missing from one
    shows up in another:

    * ``retained``: the identity-keyed, dtype-carrying walk of `held`: what this code holds on
      purpose, per array, with its path;
    * ``jax_live``: `jax.live_arrays()`: every device buffer alive in this process, which is a
      superset of the walk (compiled constants, donated buffers and the tracer's leftovers are
      reachable from no attribute);
    * ``heap``: `mallinfo2` before and after `malloc_trim(0)`, plus the RSS either side. `fordblks`
      and the trim delta are the retained-but-free term, i.e. what `MALLOC_TRIM_THRESHOLD_` attacks,
      measured;
    * ``proc``: `VmRSS`, `VmHWM`, VmData and smaps_rollup, the ground truth every other
      partition has to add up to.

    With ``mesh_nodes`` it also lists every retained array whose leading dimension is the mesh's
    node or dof count (`mesh_length`, with no size cut: the `retained` listing keeps arrays of
    0.5 MB and up, so on a small mesh it cannot show a node array at all): what a compact worker
    must not hold.

    The remainder (RSS minus the walk minus `jax_live` minus the free heap) is PETSc's matrices and
    vectors, the executables, code and stacks. It is reported as a remainder rather than attributed,
    because attributing it would be exactly the inference this census exists to replace.

    Args:
        held: The objects this rank keeps alive, by label.
        mesh_nodes: The mesh's node count, or None.

    Returns:
        The census.
    """
    import numpy as _np

    arrays: list = []
    for label, obj in held.items():
        arrays.extend(walk_arrays(obj, label))
    # jax's own live set, deduplicated against nothing: it is a separate partition. No `try`: the
    # census is opt-in, so a failure here fails an instrumented run and nothing else, and a
    # silently-empty partition would read as "jax holds nothing".
    live = [
        (str(a.dtype), tuple(a.shape), float(a.size) * a.dtype.itemsize / 1e6)
        for a in jax.live_arrays()
    ]
    rss0, mi0 = vm_rss_kb() / 1024.0, _mallinfo()
    trimmed = _malloc_trim()
    rss1, mi1 = vm_rss_kb() / 1024.0, _mallinfo()
    smaps: dict = {}
    try:
        with open("/proc/self/smaps_rollup") as fh:
            for line in fh:
                k, _, v = line.partition(":")
                if k in (
                    "Rss",
                    "Pss",
                    "Anonymous",
                    "AnonHugePages",
                    "Private_Dirty",
                    "Shared_Clean",
                ):
                    smaps[k] = int(v.split()[0]) / 1024.0
    except OSError:
        pass
    vm: dict = {}
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(("VmRSS:", "VmHWM:", "VmData:", "VmSize:")):
                    vm[line.split(":")[0]] = int(line.split()[1]) / 1024.0
    except OSError:
        pass
    arrays.sort(key=lambda r: -r[4])
    by_dtype: dict = {}
    for _p, _k, dt, _sh, mb in arrays:
        by_dtype[dt] = by_dtype.get(dt, 0.0) + mb
    return {
        "retained_mb": float(sum(r[4] for r in arrays)),
        "retained_n": len(arrays),
        "mesh_length": [
            {"path": p, "shape": list(sh), "mb": round(mb, 3)}
            for p, _k, _dt, sh, mb in arrays
            if mesh_nodes and sh and sh[0] in (mesh_nodes, 2 * mesh_nodes)
        ],
        "retained_by_dtype_mb": by_dtype,
        "retained": [
            {"path": p, "kind": k, "dtype": dt, "shape": list(sh), "mb": round(mb, 3)}
            for p, k, dt, sh, mb in arrays
            if mb >= 0.5
        ],
        "jax_live_mb": float(sum(r[2] for r in live)),
        "jax_live_n": len(live),
        "jax_live_top": [
            {"dtype": dt, "shape": list(sh), "mb": round(mb, 3)}
            for dt, sh, mb in sorted(live, key=lambda r: -r[2])[:40]
        ],
        "heap": {
            "trim_supported": trimmed,
            "rss_before_trim_mb": round(rss0, 1),
            "rss_after_trim_mb": round(rss1, 1),
            "trim_returned_mb": round(rss0 - rss1, 1),
            "mallinfo_before": {k: round(v, 1) for k, v in mi0.items()},
            "mallinfo_after": {k: round(v, 1) for k, v in mi1.items()},
        },
        "proc": {
            **{k: round(v, 1) for k, v in vm.items()},
            **{k: round(v, 1) for k, v in smaps.items()},
        },
        "numpy": _np.__version__,
    }


def _page_faults() -> tuple[int, int]:
    """This process's cumulative minor and major page faults.

    ``(minflt, majflt)`` of this process from ``/proc/self/stat``, cumulative, so a per-solve
    delta is the faults that solve took.

    Returns:
        ``(minflt, majflt)``.
    """
    try:
        with open("/proc/self/stat") as fh:
            f = fh.read().split(")")[1].split()
        return int(f[7]), int(f[9])
    except (OSError, ValueError, IndexError):
        return 0, 0


def vm_hwm_mb() -> float:
    """This process's peak resident set.

    This process's peak resident set (MB) from ``/proc/self/status``' ``VmHWM``, floored by
    `_HWM_FLOOR_MB` so per-phase resets cannot lower it.

    Not ``resource.getrusage(...).ru_maxrss``. ``getrusage`` returns the max of the task's inherited
    rusage accumulator and ``mm->hiwater_rss``, and only the second is per-``mm``, so in a forked
    child of a fatter parent it reports the parent for the rest of the child's life and every delta
    reads identically zero. Returns 0.0 where ``/proc`` is unavailable, so this can never be the
    reason a build fails.

    Returns:
        The peak [MB].
    """
    global _HWM_FLOOR_MB
    # Ratchet on read, and that is required rather than tidy: the kernel reports ``VmHWM`` as
    # ``max(stored_hiwater, current_rss)`` and only updates the stored half at unmap boundaries, so
    # the reported value can fall when a large buffer is freed. Every consumer of this function
    # treats it as monotone; folding each reading into the floor is what makes that true.
    _HWM_FLOOR_MB = max(_HWM_FLOOR_MB, _vm_hwm_raw_mb())
    return _HWM_FLOOR_MB


def column_structure(grid: FOGrid) -> tuple[int, int, np.ndarray, np.ndarray]:
    """``(n_if, n_cols, col_idx, lev)`` from the grid's declared structure.

    Recovering ``(level, column)`` from ``node_gid0`` by trying divisors of ``gid.max() + 1`` would
    be unsound in two independent ways:

    * **It has no answer under fixed capacity.** Padded nodes carry gid -1 (the out-of-space marker:
      the stride is the culled mesh's, so a padded column cannot be given a gid without shifting
      every real one), so no factorization of the gid space exists.
    * **It returns a wrong answer, silently, when one exists.** The trial takes the smallest
      divisor, so a stride that itself factorizes yields a different self-consistent structure that
      passes every check (``n_if = 2`` over three times the columns against the true 6): bijective,
      level-complete, and wrong. The cost is not the answer (any bijection gives a valid
      permutation) but the whole preconditioner: ``line_dofs`` would read 4 instead of 12, so the
      line smoother would smooth something that is not a vertical line, and the column-boundary rank
      cut would not be at a column boundary.

    So the structure is declared by the construction (``FOGrid.node_level`` / ``node_column``,
    filled by both build paths) and this function validates it. The validation is the same property
    the permutation needs and the line smoother rests on (every column carries every level exactly
    once), asserted rather than searched for.

    Args:
        grid: The FO grid.

    Returns:
        ``(n_if, n_cols, col_idx, lev)``.

    Raises:
        AssertionError: If the grid declares no column structure, or a wrong one.
    """
    if grid.node_level is None or grid.node_column is None:
        raise AssertionError(
            "FOGrid carries no (level, column) structure. The column-major "
            "permutation and the line smoother both need it, and it is DECLARED "
            "by the construction (fo_grid_at_state / fo_grid_from_bank), never "
            "inferred from node_gid0 — see column_structure's docstring for the "
            "two ways the inference was unsound."
        )
    lev = np.asarray(grid.node_level).astype(np.int64)
    col_idx = np.asarray(grid.node_column).astype(np.int64)
    n_nodes = int(np.asarray(grid.node_gid0).size)
    if lev.shape != (n_nodes,) or col_idx.shape != (n_nodes,):
        raise AssertionError(
            f"declared column structure has shapes {lev.shape}/{col_idx.shape} for {n_nodes} nodes"
        )
    n_if = int(lev.max()) + 1
    n_cols = int(col_idx.max()) + 1
    if lev.min() != 0 or col_idx.min() != 0 or n_cols * n_if != n_nodes:
        raise AssertionError(
            f"declared structure is not a full (level, column) grid: levels "
            f"[{lev.min()}, {lev.max()}], columns [{col_idx.min()}, {col_idx.max()}], "
            f"{n_cols} x {n_if} != {n_nodes} nodes"
        )
    seen = np.zeros(n_cols * n_if, dtype=bool)
    seen[col_idx * n_if + lev] = True
    if not seen.all():
        missing = int((~seen).sum())
        raise AssertionError(
            f"{missing} of {n_cols * n_if} (column, level) slots are empty — a "
            "ragged column makes the column-major permutation non-bijective and "
            "the line smoother's block structure a fiction"
        )
    return n_if, n_cols, col_idx, lev


# ---------------------------------------------------------------------------
# The element ownership map.
#
# It lives here, beside the column partition it must agree with: two partitions of one problem in
# two modules would have to be reconciled.
#
# The rule: an element is owned by the rank that owns its lowest permuted column. Deterministic,
# total, and disjoint by construction: every element owned exactly once, which is the
# partition-of-unity the gate asserts.
#
# And the elements are permuted so each rank's set is a contiguous slice: the ownership a device
# mesh uses later is the same map (a contiguous-slice ownership map is exactly what a GSPMD
# `jax.sharding.PartitionSpec` shards along). It costs an element permutation at grid-build time and
# nothing at run time.
#
# The sort is stable, and that is not a detail: within a rank the elements keep their original
# relative order, so the per-rank reduction sums the same terms in the same sequence the serial run
# does. An unstable sort would trade bitwise np-invariance for nothing.
# ---------------------------------------------------------------------------


def spatial_column_order(col_xy: np.ndarray, *, curve: str = "hilbert") -> np.ndarray:
    """A compact total order on columns from their positions.

    A compact total order on columns from their (x, y): the permutation that makes a contiguous rank
    slice a geographic patch instead of a scatter.

    The element partition's imbalance is small in element count, and a work-balanced cut of the
    file's own column order buys almost nothing. What costs is the ghost fraction: a contiguous
    range of the mesh file's column ordering is geographically scattered and touches elements
    everywhere, so the mesh is assembled well over once. A compact patch's ghost set is its
    perimeter: ~4·sqrt(n) of n columns.

    It is not a re-banking change. It reorders only the context-internal column permutation, the
    same one `FOSolveContext` already applies to hand PETSc column-major rows (JAX and every gate
    keep the canonical frame; the permutation is context-internal), not the canonical element order
    every banked array is keyed on. The assembly still reduces each rank's incident elements in
    ascending canonical element index, so the assembled residual and Jacobian stay bitwise the np=1
    ones. What moves is which rank owns which rows, hence the preconditioner's rank-local blocks and
    the KSP counts.

    Two curves: ``morton`` (bit-interleaved, one vectorised pass) and ``hilbert`` (no diagonal
    jumps, so a patch's perimeter is genuinely smaller). Both are total orders independent of the
    rank count, which the contiguous cut requires.

    Args:
        col_xy: Each column's ``(x, y)``.
        curve: The space-filling curve: ``morton`` or ``hilbert``.

    Returns:
        The permutation.

    Raises:
        ValueError: If the curve is unknown.
    """
    xy = np.asarray(col_xy, dtype=np.float64)
    n = xy.shape[0]
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    bits = 16
    span = np.maximum(xy.max(axis=0) - xy.min(axis=0), 1e-30)
    q = np.floor((xy - xy.min(axis=0)) / span * (2**bits - 1)).astype(np.int64)
    x, y = q[:, 0].copy(), q[:, 1].copy()
    if curve == "morton":
        key = np.zeros(n, dtype=np.int64)
        for b in range(bits):
            key |= ((x >> b) & 1) << (2 * b + 1)
            key |= ((y >> b) & 1) << (2 * b)
    elif curve == "hilbert":
        # The standard xy->d conversion, vectorised over columns: walk the
        # quadrant scale down, accumulating the quadrant index and rotating the
        # frame. The rotation is what removes Morton's diagonal jumps.
        key = np.zeros(n, dtype=np.int64)
        rx = np.zeros(n, dtype=np.int64)
        ry = np.zeros(n, dtype=np.int64)
        side = 1 << (bits - 1)
        while side > 0:
            rx = ((x & side) > 0).astype(np.int64)
            ry = ((y & side) > 0).astype(np.int64)
            key += side * side * ((3 * rx) ^ ry)
            # rotate
            swap = ry == 0
            flip = swap & (rx == 1)
            x_f = np.where(flip, side - 1 - x, x)
            y_f = np.where(flip, side - 1 - y, y)
            x_new = np.where(swap, y_f, x_f)
            y_new = np.where(swap, x_f, y_f)
            x, y = x_new, y_new
            side >>= 1
    else:
        raise ValueError(f"unknown curve {curve!r} — 'morton' or 'hilbert'")
    # stable, so equal keys keep the file order and the map is deterministic.
    return np.argsort(key, kind="stable").astype(np.int64)


def balanced_column_cut(
    conn: "np.ndarray", node_column: "np.ndarray", n_cols: int, size: int
) -> np.ndarray:
    """Per-rank column counts that equalise assembled elements, not columns.

    The uniform cut (`n_cols // size`) gives every rank the same number of vertical lines and
    therefore the same number of PETSc rows, which is the right thing for the linear algebra and the
    wrong thing for the assembly: per-rank local work spreads smoothly across the ranks, and the
    collective `assemble()` absorbs the difference as wait (it surfaces as `jacobian_setvalues`).

    The objective is the slowest rank's incident count, computed exactly. A rank assembles every
    element incident to a column it owns (the cover, not the ownership; see `element_ownership`),
    and `exact_loads` counts that with one vectorised pass: rank per element-column, sorted,
    first-occurrence mask, `bincount`. O(n_elems) per candidate and no Python loop over ranks.

    The cheap closed-form cost is an upper bound, not the thing.
    `cost(a, b) = #{lo < b} - #{hi < a}` over each element's lowest and highest column is exact only
    if an element's columns are contiguous in the permuted index, and they are not: the mesh file's
    ordering is not spatial, so a single wedge's column span can be large, and the over-count can
    produce a cut worse than the uniform one. It is kept as the seed for the search, where an upper
    bound is a legitimate heuristic, and every candidate is then scored exactly.

    What this does not change, and it is the whole reason it is cheap: the column order is
    untouched, so the element order, the CSR pattern, the gid stride and every banked array stay as
    they are. Each row still receives exactly the serial terms in serial order, so the assembled
    residual and Jacobian remain bitwise the np=1 ones. What does move is the preconditioner's
    rank-local structure, hence the KSP counts.

    Args:
        conn: The element connectivity.
        node_column: Each node's permuted column.
        n_cols: The column count.
        size: The rank count.

    Returns:
        Each rank's column count.
    """
    conn = np.asarray(conn)
    node_column = np.asarray(node_column).astype(np.int64)
    uniform = np.array(
        [n_cols // size + (1 if r < n_cols % size else 0) for r in range(size)],
        dtype=np.int64,
    )
    if size <= 1:
        return np.array([n_cols], dtype=np.int64)
    el_cols = np.sort(np.unique(node_column[conn], axis=1), axis=1)  # (ne, k)

    def exact_loads(edges: np.ndarray) -> np.ndarray:
        """Elements assembled per rank for the cut with these edges.

        Args:
            edges: The cut's edges.

        Returns:
            Each rank's element count.
        """
        rr = np.sort(np.searchsorted(edges[1:-1], el_cols, side="right"), axis=1)
        first = np.ones(rr.shape, dtype=bool)
        first[:, 1:] = rr[:, 1:] != rr[:, :-1]
        return np.bincount(rr[first], minlength=size).astype(np.int64)

    def score(edges: np.ndarray) -> tuple:
        ld = exact_loads(edges)
        # max first (it paces the solve), sum of squares as the tie-break so a
        # move that flattens the rest is taken when the max is unchanged.
        return int(ld.max()), int((ld.astype(np.float64) ** 2).sum())

    # ---- candidate 1: the uniform cut, i.e. what this replaces --------------
    cands = [np.concatenate([[0], np.cumsum(uniform)])]
    # ---- candidate 2: greedy on the closed-form upper bound (the seed) ------
    lo, hi = el_cols[:, 0], el_cols[:, -1]
    cum_lo = np.concatenate([[0], np.bincount(lo, minlength=n_cols).cumsum()])
    cum_hi = np.concatenate([[0], np.bincount(hi, minlength=n_cols).cumsum()])
    ne = int(lo.size)
    t_lo, t_hi, seed = int(np.ceil(ne / size)), ne, None
    while t_lo <= t_hi:
        target = (t_lo + t_hi) // 2
        a, out = 0, []
        for r in range(size - 1):
            b = int(np.searchsorted(cum_lo, target + cum_hi[a], side="right")) - 1
            b = max(a + 1, min(b, n_cols - (size - r - 1)))
            out.append(b)
            a = b
        out.append(n_cols)
        e = np.concatenate([[0], np.asarray(out, dtype=np.int64)])
        if int((cum_lo[e[1:]] - cum_hi[e[:-1]]).max()) <= target:
            seed, t_hi = e, target - 1
        else:
            t_lo = target + 1
    if seed is not None:
        cands.append(seed)
    # ---- refine the better candidate by boundary moves, scored exactly -----
    best = min(cands, key=score)
    best_score = score(best)
    for _ in range(8 * size):
        ld = exact_loads(best)
        r = int(np.argmax(ld))
        moved = False
        for src, dst in ((r, r - 1), (r, r + 1)):
            if not 0 <= dst < size:
                continue
            # shrink rank `r` by one column, giving it to the neighbour
            e = best.copy()
            k = src if dst > src else src  # the edge between them
            idx = k + 1 if dst > src else k
            if e[idx] - e[idx - 1] <= 1 if dst > src else e[idx + 1] - e[idx] <= 1:
                continue
            e[idx] += -1 if dst > src else 1
            if not np.all(np.diff(e) >= 1):
                continue
            sc = score(e)
            if sc < best_score:
                best, best_score, moved = e, sc, True
                break
        if not moved:
            break
    return np.diff(best)


def element_ownership_for_rank(
    conn: "np.ndarray",
    node_column: "np.ndarray",
    cols_per: "np.ndarray | Sequence[int]",
    rank: int,
) -> tuple:
    """``(owned, incident, halo_cols)`` for one rank.

    The three things a context actually uses out of :func:`element_ownership`.

    ``owned`` is the index array, not the count: the dissipation partition needs the members (a rank
    must evaluate exactly the elements it owns, and the count cannot say which). `owned.size` is the
    count, so no second ownership map exists to drift from this one.

    :func:`element_ownership` returns `halo_cols` and `incident` as lists over all ranks, so every
    rank would compute every rank's incident set (each an `(ne, 6)` comparison plus a `flatnonzero`
    over every element) and use one: computed np times, used once. This is the single-rank path.

    The full-list function is kept: the partition-of-unity row needs every rank's set at once, and
    that is a gate, not a hot path.
    `test_the_single_rank_ownership_equals_the_full_map_at_every_rank_count` asserts the two agree
    exactly.

    Args:
        conn: The element connectivity.
        node_column: Each node's permuted column.
        cols_per: Each rank's column count.
        rank: The rank.

    Returns:
        ``(owned, incident, halo_cols)``.
    """
    conn = np.asarray(conn)
    node_column = np.asarray(node_column).astype(np.int64)
    cols_per = np.asarray(cols_per).astype(np.int64)
    size = int(cols_per.size)
    col_start = np.concatenate([[0], np.cumsum(cols_per)])
    rank_of_col = np.searchsorted(col_start[1:], np.arange(int(col_start[-1])), side="right")
    el_ranks = rank_of_col[node_column[conn]]  # (ne, nodes)
    owner = el_ranks.min(axis=1)
    owned = np.flatnonzero(owner == rank).astype(np.int64)
    incident = np.flatnonzero((el_ranks == rank).any(axis=1)).astype(np.int64)
    if size == 1:
        return owned, incident, np.zeros(0, dtype=np.int64)
    mine = owner == rank
    el_cols = node_column[conn]
    touched = np.unique(el_cols[mine]) if mine.any() else np.zeros(0, dtype=np.int64)
    halo = touched[rank_of_col[touched] != rank] if touched.size else touched
    return owned, incident, halo


def element_ownership(
    conn: "np.ndarray", node_column: "np.ndarray", cols_per: "np.ndarray"
) -> tuple:
    """Pure: ``(owner, perm, starts, halo_cols)`` for one grid and one rank count.

    ``conn`` is (n_elems, nodes_per_elem) in the grid's own node numbering; ``node_column`` maps
    each node to its permuted column index (the frame the PETSc row partition is cut in);
    ``cols_per`` is the per-rank column count, i.e. exactly what :class:`FOSolveContext` hands
    PETSc.

    Args:
        conn: The element connectivity.
        node_column: Each node's permuted column.
        cols_per: Each rank's column count.

    Returns:
    - ``owner``: (n_elems,) rank owning each element, in the original order.
    - ``perm``: (n_elems,) stable permutation putting each rank's elements in one contiguous slice.
    - ``starts``: (size + 1,) slice boundaries, so rank ``r`` owns ``perm[starts[r]:starts[r+1]]``.
    - ``halo_cols``: list of ``size`` sorted arrays: for rank ``r``, the columns its owned elements
      touch that another rank owns: a wedge spans 3 columns and columns are whole-per-rank, so a
      boundary element contributes to rows owned by two ranks.
    - ``incident``: list of ``size`` ascending arrays: every element touching a column rank ``r``
      owns. This, not ``owner``, is what rank r assembles, and the difference between the two is the
      ghost set; see below.

    Ownership and assembly are different partitions, deliberately. ``owner`` is a partition of unity
    (every element owned exactly once) and is what a cost model counts. ``incident`` is a cover:
    rank r must evaluate every element that contributes to a row it owns, so boundary elements are
    evaluated by two or three ranks. That redundancy is the price of bitwise np-invariance and it
    replaces an explicit halo exchange, for a reason that is arithmetic rather than engineering:
    summing another rank's partial sum cannot reproduce the serial association however carefully it
    is ordered, because ``(a+b)+(c+d) != ((a+c)+b)+d``. Shipping individual contributions and
    sorting them by element index would be bitwise, and it is strictly more machinery for the same
    answer. Recomputing a wedge costs one 12-quadrature-point kernel.
    """
    conn = np.asarray(conn)
    node_column = np.asarray(node_column).astype(np.int64)
    cols_per = np.asarray(cols_per).astype(np.int64)
    size = int(cols_per.size)
    col_start = np.concatenate([[0], np.cumsum(cols_per)])
    # rank of a column = how many rank boundaries it is past
    rank_of_col = np.searchsorted(col_start[1:], np.arange(int(col_start[-1])), side="right")
    el_cols = node_column[conn]  # (ne, nodes)
    el_ranks = rank_of_col[el_cols]
    owner = el_ranks.min(axis=1)
    perm = np.argsort(owner, kind="stable")
    starts = np.concatenate([[0], np.cumsum(np.bincount(owner, minlength=size))]).astype(np.int64)
    halo_cols = []
    incident = []
    for r in range(size):
        mine = owner == r
        touched = np.unique(el_cols[mine]) if mine.any() else np.zeros(0, dtype=np.int64)
        halo_cols.append(touched[rank_of_col[touched] != r] if touched.size else touched)
        # ascending by construction (`flatnonzero`), which `subset_elements` requires: the relative
        # element order is the reduction order.
        incident.append(np.flatnonzero((el_ranks == r).any(axis=1)).astype(np.int64))
    return owner, perm, starts, halo_cols, incident


# ---- rank-0-drives: the context's command vocabulary -------------------------
#
# The prognostic loop is JAX on rank 0; the solve is PETSc on every rank; the two meet at a host
# callback, where MPI is available. So the ranks do not need the prognostic state at all: they need
# to reach each collective together with the same operands. In a served world
# (`runtime.petsc.enter_served_world`) rank 0's context broadcasts, at the entry of every method
# that runs a collective, the command and the arrays the workers need; a worker sits in
# `serve_fo_workers`, installs the bytes it receives and calls the same method. Its kernels see
# operands byte-identical to the ones it would compute for itself, so the trajectory is bitwise; the
# transport is `runtime/petsc.py`'s.
#
# The invariant, stated because a missed mirror is a deadlock rather than a wrong number: every
# method below that reaches `comm` (through a PETSc collective, `snes.solve`, `Scatter`, `Vec.norm`,
# `Mat` creation/assembly/destroy, `PtAP`, or through `gather_disjoint`) broadcasts first when
# `driving()`, and `serve_fo_workers` dispatches that command to the same method. The entry points:
# construction (`build`), `rebind`, `install_state` (`install`), `solve_installed` (`solve`),
# `adopt_installed` (`adopt`), `residual_norm`, `residual_gathered`, `dissipation_elements`,
# `linear_solve`, `sweep_environment` (`sweep_setup`), `parameter_sweep` (`sweep`), `close`; and
# `ContextEconomy.build` (`drop_pattern`). The np=2 served-vs-replicated gate
# (`tests/petsc/test_fo_served.py`) drives every one of them and would hang on an unmirrored
# collective: its timeout is the firing test.
#
# What a worker never does: `fo_grid_at_state`, `Model.from_case`, the scan, `u_edge_from_nodes`,
# the heating remainder, the census, the linearization memo. Those are rank 0's, once. It does
# differentiate: `sweep_setup` gives it the `FOStatic` and the three FEM arrays a local grid cannot
# reconstruct, and `sweep` runs `jax.vjp` over the theta-residual on the elements it owns. That is
# the same kind of thing it already does (a pure JAX kernel over broadcast bytes on its local grid,
# like `residual_jit` and `fo_dissipation_elements`) and not structure discovery, which stays rank
# 0's: the masks, the extension selection and the FEM grid are computed once and travel as arrays.

_served_ids = itertools.count(1)


def grid_payload(grid: FOGrid) -> tuple[dict, dict]:
    """``(scalars, arrays)`` of an `FOGrid` for the transport.

    Every array field goes as bytes (``np.asarray``, dtype preserved), everything else in the
    header.

    Args:
        grid: The FO grid.

    Returns:
        ``(scalars, arrays)``.
    """
    meta, arrays = {}, {}
    for f in dataclasses.fields(grid):
        v = getattr(grid, f.name)
        if isinstance(v, (np.ndarray, jax.Array)):
            arrays["grid." + f.name] = np.asarray(v)
        else:
            meta[f.name] = v
    return meta, arrays


#: `fo_heating_payload = cover`: the grid's per-state arrays the heating export's walk reads, as
#: each worker's cover rows (node-length) and incident elements (element-length); the structure
#: (`conn`, the Dirichlet and basal / lateral index sets) is the worker's own
_COVER_GRID_ROWS = ("grid.coords", "grid.node_constraint", "grid.node_real")
_COVER_GRID_EROWS = ("grid.elem_weight",)
#: the fields that never go as cover rows: the element field (incident elements) and the
#: Dirichlet values (aligned with the mesh's Dirichlet rows, compacted by the worker)
_COVER_WHOLE = ("f.temperature_el", "f.dirichlet_values")


def grid_from_payload(meta: dict, arrays: dict, *, base: "FOGrid | None" = None) -> FOGrid:
    """The inverse.

    With ``base`` the received fields replace those of an existing grid (a rebind carries the
    non-structural fields only).

    Args:
        meta: The grid's scalars.
        arrays: The grid's arrays.
        base: A grid whose fields the received ones replace, or None.

    Returns:
        The grid.
    """
    fields = {k[5:]: v for k, v in arrays.items() if k.startswith("grid.")}
    if base is not None:
        return dataclasses.replace(base, **fields, **meta)
    return FOGrid(**meta, **fields)


def _same_memory(a: "np.ndarray | jax.Array | None", b: "np.ndarray | jax.Array | None") -> bool:
    """Do ``a`` and ``b`` denote the same data.

    Identity, or for two numpy arrays the same memory (pointer, shape, dtype, strides)? The identity
    test the served installed-state recognition uses: the head's linearization holds read-only views
    of the installed field arrays (`_frozen_linearization`) and a `dataclasses.replace`d wrapper
    around the installed grid's arrays, so ``is`` fails on the containers and on the views alike
    while the bytes are the installed ones, and an installed array is never mutated in place
    (`install_state`'s contract). ``None`` equals ``None``; a jax array only equals itself.

    Args:
        a: One value, or None.
        b: The other.

    Returns:
        Whether they do.
    """
    if a is b:
        return True
    if a is None or b is None:
        return False
    if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
        return False
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and a.strides == b.strides
        and a.__array_interface__["data"][0] == b.__array_interface__["data"][0]
    )


def _compiled(kernel: "jax.stages.Wrapped | None", what: str) -> "jax.stages.Wrapped":
    """A sweep kernel the sweep kernels' build compiled.

    Args:
        kernel: The kernel, or None before the build.
        what: The kernel's name, for the error.

    Returns:
        The kernel.

    Raises:
        RuntimeError: If the kernels are not built.
    """
    if kernel is None:
        raise RuntimeError(
            f"the {what} kernel is compiled by the sweep kernels' build: build first"
        )
    return kernel


def _arg_signature(*args: object) -> tuple:
    """What `jax.jit` keys a call on.

    What `jax.jit` keys a call on (the pytree structure and each leaf's (shape, dtype)), for the
    sweep memo. The memo key must carry everything the wrapper's own cache keys on: a key that
    carries less can hit while `jit` re-traces, and a retained wrapper then keeps every trace,
    memory growing per backward step on every rank. With `FOBackend.kernel_selection` padding the
    selection this signature is constant at a pattern and the memo hits; without it the key moves,
    the wrapper is rebuilt (the old one and its cache dropped) and the leak is impossible by
    construction, the re-trace being the only cost.

    Args:
        *args: The call's arguments.

    Returns:
        The signature.
    """
    leaves, tree = jax.tree_util.tree_flatten(args)
    return (
        str(tree),
        tuple(
            (tuple(int(d) for d in np.shape(a)), str(getattr(a, "dtype", type(a).__name__)))
            for a in leaves
        ),
    )


def _fingerprint(a: np.ndarray) -> tuple:
    """A cheap identity for an array that two ranks computed separately.

    The sweep's `u*` and `lambda` are not broadcast: every rank already holds the same bytes,
    `lambda` from `Scatter.toAll` inside `linear_solve` and `u*` from the command that drove it, so
    what has to be checked is that the stash is the driver's and not a stale one. A strided sum over
    a large prime stride plus the ends and the shape is O(n/1009) and catches any protocol slip; it
    is a tripwire against a sequencing bug, not a cryptographic digest, and it is not `sha256`
    because hashing the vector on every rank of every adjoint would cost a measurable share of the
    wall.

    Args:
        a: The array.

    Returns:
        The identity.
    """
    a = np.asarray(a)
    flat = a.ravel()
    return (
        a.shape,
        a.dtype.str,
        float(flat[0]) if flat.size else 0.0,
        float(flat[-1]) if flat.size else 0.0,
        float(flat[::1009].sum()),
    )


def fields_payload(prefix: str, d: "dict | None") -> tuple[list | None, dict]:
    """A dict of arrays -> (its key list for the header, prefixed arrays).

    Args:
        prefix: The arrays' prefix.
        d: The dict, or None.

    Returns:
        ``(keys, arrays)``.
    """
    if d is None:
        return None, {}
    return list(d), {f"{prefix}.{k}": (None if v is None else np.asarray(v)) for k, v in d.items()}


def fields_from_payload(prefix: str, keys: "list | None", arrays: dict) -> "dict | None":
    """The inverse of `fields_payload`.

    Args:
        prefix: The arrays' prefix.
        keys: The key list, or None.
        arrays: The command's arrays.

    Returns:
        The dict, or None.
    """
    if keys is None:
        return None
    return {k: arrays[f"{prefix}.{k}"] for k in keys}


class ContextEconomy:
    """One CSR pattern and one permutation per structure, shared by its contexts.

    One CSR pattern and one permutation per structure, handed to every context built for it and
    kept by none: the head's economy, factored out so a served worker runs the identical one.

    Why a class: a worker that builds its own rank-local pattern needs exactly the take-and-count
    logic `FOBackend.construct` needs, and a second copy of a control flow drifts. On a driving
    rank `build` broadcasts the drop that a structure change implies before the constructor
    broadcasts the build, so the worker's economy makes the same decision from the same signal.
    """

    def __init__(self) -> None:
        """Open the economy empty."""
        self.pattern: "FOJacobian | None" = None
        self.perm: "FOPermutation | None" = None
        self.n_pattern_builds = 0
        self.n_perm_refusals = 0

    def drop(self) -> None:
        # A new structure needs a new pattern and a new permutation, dropped together because the
        # permutation is derived from the pattern.
        """Drop the held pattern and permutation."""
        self.pattern = None
        self.perm = None

    def release(self) -> None:
        """A served worker's economy after the context is built.

        The pattern and permutation it holds exist for the next context on the same structure, and a
        worker builds a context exactly when rank 0 broadcasts `build`: on a structure change, after
        `drop_pattern`. Under the fixed capacity no same-structure rebuild happens, so the held
        copies would be dead weight on every worker; a rebuild on a structure change pays the
        rank-local pattern build again, which is what it paid anyway. The counters stay: they are
        the record.
        """
        self.pattern = None
        self.perm = None

    def build(self, grid: FOGrid, *, fresh_pattern: bool, **kw: object) -> "FOSolveContext":
        """A context for ``grid``, on the held pattern and permutation where they serve.

        Args:
            grid: The FO grid.
            fresh_pattern: Whether the structure moved, so the held pattern is dropped.
            **kw: The context's options.

        Returns:
            The context.
        """
        from jaxmali.runtime.petsc import driving, send_command

        if fresh_pattern:
            if driving():
                send_command("drop_pattern", {"ctx": None}, {})
            self.drop()
        ctx = FOSolveContext(grid, jac=self.pattern, perm=self.perm, **cast("dict[str, Any]", kw))
        # Count what the context did, not what this call expected it to do.
        built = ctx.take_pattern()
        if built is not None:
            self.pattern = built
            self.n_pattern_builds += 1
        if self.perm is None:
            self.perm = ctx.take_permutation()
        elif not ctx.perm_reused:
            # offered and refused by the context's own key check: counted, because a silent refusal
            # is a per-state regression that looks like noise
            self.n_perm_refusals += 1
            self.perm = ctx.take_permutation()
        return ctx


#: the constructor kwargs a served build carries (never `jac` / `perm`: a worker's
#: pattern is its own rank's, held by its economy)
_CTX_KW = (
    "norm_f_scaled_tol",
    "ksp_rtol",
    "max_newton",
    "petsc_options",
    "pc_recipe",
    "adjoint_rtol",
    "adjoint_refine_max",
    "derivative_pc",
    "derivative_elem_block",
)


def serve_fo_workers(*, hwm_file: "str | None" = None, role_file: "str | None" = None) -> dict:
    """The worker loop of a served world.

    The worker loop (ranks > 0 of a served world): receive a command, run the context method it
    names, repeat until ``exit``. Returns the ledger it kept.

    It holds one `ContextEconomy` and the contexts rank 0 has built, keyed by the id rank 0 assigned
    (`FOSolveContext._served_id`), and nothing else: no backend, no static, no mesh, no model. After
    every command it writes its ``VmHWM`` to ``hwm_file`` (a run's record reads exactly that file; a
    worker does no work between commands, so the value after its last command is its peak, with no
    collective in anyone's ``finally``) and its ledger to ``role_file`` (``role: worker``,
    ``model_steps: 0``: the structural row a worker that ran the prognostic step would fail). The
    ledger is also the worker's memory instrument: ``memory`` lists, per command, the ``VmRSS`` and
    ``VmHWM`` (MB) after it ran, the only per-rank attribution a worker's footprint has, since the
    SNES ledger is rank 0's.

    A worker's peak is set on the setup path (build, install, the first dissipation), not in the
    SNES. `JAXMALI_FO_CENSUS` (see `worker_census`) is what turns the held part into named arrays.

    Args:
        hwm_file: The file the worker's peak is written to, or None.
        role_file: The file the worker's ledger is written to, or None.

    Returns:
        The ledger.

    Raises:
        RuntimeError: If this rank is not a served worker, or a command is out of order.
    """
    import json

    from jaxmali.runtime.petsc import RowsPart, recv_command, serving

    if not serving():
        raise RuntimeError("serve_fo_workers: this rank is not a served worker")
    economy = ContextEconomy()
    ctxs: dict = {}
    #: the last closed context, kept alive only under the census (see the walk at the end of this
    #: function); `[None]` and untouched otherwise, so the default path holds no extra reference.
    _last_ctx: list = [None]
    #: when the ledger was last written to `role_file` (on a clock, not per command)
    _led_written = time.perf_counter()
    led: dict = {
        "role": "worker",
        "commands": 0,
        "ledger_writes": 0,  # the ledger's own writes, far fewer than its commands
        "contexts_built": 0,
        "full_grid_released": 0,
        "installs": 0,
        "solves": 0,
        "adopts": 0,
        "linear_solves": 0,
        "dissipations": 0,
        "dissipation_u_vjps": 0,
        "derivative_fills": 0,
        "sweep_setups": 0,
        "sweeps": 0,
        "tangents": 0,
        "hvp_stages": 0,
        "sweep_primals": 0,
        "rebinds": 0,
        "model_steps": 0,
        # the arrays that arrived as this rank's rows (node arrays at its cover, element seeds at
        # its incident elements), so a gate can assert the row path ran rather than every array
        # arriving whole
        "row_parts": 0,
        "element_row_parts": 0,
        "exit_reason": None,
        # (command, VmRSS MB, VmHWM MB) after each command — see the docstring
        "memory": [],
    }
    # The worker's own wall, split: the seconds spent in `recv_command` waiting for the next command
    # (`wait_s`), each command's own seconds and count (`cmd_s`), and the loop's bookkeeping after
    # it (`book_s`: the memory row, the ledger's write), so a worker's life is the three with
    # nothing left unsplit; and, metered, the worker's own PETSc events at exit (`petsc_events`,
    # `runtime.petsc.event_report`; the driver banks rank 0's alone), and every command inside which
    # JAX's compile meter moved (`runtime.compile_meter`), in call order, with its seconds
    # (`cmd_jax`). Kept only with the ledger on (`role_file`): with it off the loop reads the clock
    # and records nothing.
    if role_file:
        from jaxmali.runtime import compile_meter

        led.update(wait_s=0.0, cmd_s={}, book_s=0.0, cmd_jax=[])
    _t_wait = time.perf_counter()
    while True:
        cmd, meta, arrays = recv_command()
        _t_cmd = time.perf_counter()
        if role_file:
            led["wait_s"] += _t_cmd - _t_wait
            _jm0 = {k: tuple(v) for k, v in compile_meter().items()}
        #: This command's own-peak measurement, through the one guard (`phase_peak_open` /
        #: `phase_peak_close`, which return the `(entry_mb, own_peak_mb)` pair and take no syscall
        #: with the partition off). A second reset site would be a second place for the opt-in to
        #: rot, which is why
        #: `test_the_phase_peak_partition_is_OPT_IN_and_its_sites_go_through_the_GUARD` counts them.
        _pk = phase_peak_open()
        if cmd == "exit":
            led["exit_reason"] = meta.get("reason", "released")
            break
        ctx = ctxs.get(meta.get("ctx"))
        if ctx is not None and any(isinstance(a, RowsPart) for a in arrays.values()):
            # the node arrays that came as this rank's cover rows and the element seeds that came as
            # its incident elements
            _re = tuple(meta.get("_re") or ())
            _parts = [k for k, a in arrays.items() if isinstance(a, RowsPart)]
            led["element_row_parts"] += sum(1 for k in _parts if k in _re)
            led["row_parts"] += sum(1 for k in _parts if k not in _re)
            arrays = ctx.receive_rows(arrays, meta.get("_rk") or {}, _re)
        if cmd == "drop_pattern":
            economy.drop()
        elif cmd == "build":
            grid = grid_from_payload(meta["grid"], arrays)
            ctxs[meta["ctx"]] = economy.build(grid, fresh_pattern=False, **meta["kw"])
            led["contexts_built"] += 1
            # The worker keeps its cover, not the mesh: the full grid and the economy's held
            # pattern/permutation go the moment the context exists; every later command runs on the
            # local grid.
            del grid
            ctxs[meta["ctx"]].release_full_grid()
            economy.release()
            led["full_grid_released"] += 1
            # the node count this worker holds against the mesh's
            led["mesh_nodes"] = int(ctxs[meta["ctx"]].n_dofs // 2)
            led["held_nodes"] = int(ctxs[meta["ctx"]].n_nodes_held())
        elif ctx is None:
            raise RuntimeError(f"serve_fo_workers: {cmd!r} names no context this rank built")
        elif cmd == "rebind":
            ctx.rebind_from_payload(arrays, pat_key=meta["pat_key"])
            led["rebinds"] += 1
        elif cmd == "install":
            ctx.install_state(*_install_from_payload(meta, arrays))
            led["installs"] += 1
        elif cmd == "solve":
            ctx.solve_installed(
                arrays["u_start"],
                krylov=meta.get("krylov"),
                coarse_prolongator=meta.get("coarse_prolongator", "options"),
            )
            led["solves"] += 1
        elif cmd == "adopt":
            ctx.take_lin_max(meta)
            ctx.adopt_installed(
                arrays["u_start"],
                jacobian_key=meta.get("jacobian_key"),
                retain=bool(meta.get("retain", False)),
            )
            led["adopts"] += 1
            if meta.get("jacobian_key") is not None:
                led["adopt_fills"] = led.get("adopt_fills", 0) + 1
        elif cmd == "serve_lin":
            # The per-state store's serve: every rank swaps its own held entry in, rebuilds the
            # geometry and recomputes S at the root that arrived, and installs the fields that
            # arrived with it where the set does not hold them, after its binding swap
            ctx.serve_lin_installed(
                (meta["state_key"], meta["u_sha"]),
                arrays["u_star"],
                payload=_install_from_payload(meta, arrays) if "fields" in meta else None,
            )
            led["lin_serves"] = led.get("lin_serves", 0) + 1
        elif cmd == "lin_drop":
            # `scope = control`: rank 0 names the out-of-scope entries; every rank destroys the same
            # ones at the same command
            ctx.drop_entries([(bytes(k[0]), str(k[1])) for k in meta["keys"]])
            led["lin_drops"] = led.get("lin_drops", 0) + len(meta["keys"])
        elif cmd == "residual_norm":
            ctx.residual_norm(arrays["u"])
        elif cmd == "residual_gathered":
            ctx.residual_gathered(arrays["u"])
        elif cmd == "dissipation":
            # each export's seconds on this worker, its verdict and its share of JAX's executable
            # events (`runtime.compile_meter`), appended in call order
            from jaxmali.runtime import compile_meter

            _dm0 = {k: tuple(v) for k, v in compile_meter().items()}
            _dt0 = time.perf_counter()
            if meta.get("cover"):
                # `fo_heating_payload = cover`: the export's per-state arrays and fields at this
                # rank's rows, walked on its local grid at the export's state
                ctx.dissipation_elements(
                    arrays["u_nodes"],
                    None,
                    fields_from_payload("f", meta["fields"], arrays),
                    coords=arrays["coords"],
                    installed=False,
                    local_grid=ctx.local_grid_at(meta["grid"], arrays),
                )
            else:
                grid = ctx.grid if meta["same_grid"] else grid_from_payload(meta["grid"], arrays)
                if meta["same_fields"]:
                    fields = ctx.dissipation_fields()
                else:
                    fields = fields_from_payload("f", meta["fields"], arrays)
                # a full-frame grid from the payload is walked at the mesh's node numbering, so a
                # compact worker hands it its cover's rows at the mesh's length
                whole = (lambda a: a) if meta["same_grid"] else ctx.nodes_whole
                ctx.dissipation_elements(
                    whole(arrays["u_nodes"]),
                    grid,
                    fields,
                    coords=whole(arrays["coords"]),
                    installed=bool(meta["same_grid"] and meta["same_fields"]),
                )
            if not meta["same_grid"]:
                led["dissipation_unheld"] = led.get("dissipation_unheld", 0) + 1
            led["dissipations"] += 1
            _dm1 = compile_meter()
            led.setdefault("dissipation_calls", []).append(
                {
                    "s": time.perf_counter() - _dt0,
                    "held": bool(
                        meta["same_grid"] and meta["same_fields"] and not meta.get("cover")
                    ),
                    **{k: [_dm1[k][0] - _dm0[k][0], _dm1[k][1] - _dm0[k][1]] for k in _dm1},
                }
            )
        elif cmd == "derivative_fill":
            # The fill on demand: every rank evaluates the same guard on its own (state_key, mat
            # state) token, exactly as `linear_solve` does.
            ctx.take_lin_max(meta)
            ctx.ensure_derivative_fill(
                arrays["u_star"], meta["state_key"], retain=bool(meta.get("retain", False))
            )
            led["derivative_fills"] += 1
        elif cmd == "dissipation_u_vjp":
            # The heating export's transpose, its u-part: the same grid/fields resolution as
            # `dissipation`, the cotangent arriving with the command, the owned-element contraction
            # over S add-reduced exactly as the sweep's is; the θ-part arrives with the `sweep`.
            if meta.get("dirichlet_only"):
                # `fo_heating_u_payload = dirichlet`: the Dirichlet values alone, the only input the
                # kernel reads of a payload's grid and fields
                grid, fields = ctx.grid, {"dirichlet_values": arrays["f.dirichlet_values"]}
            else:
                grid = ctx.grid if meta["same_grid"] else grid_from_payload(meta["grid"], arrays)
                if meta["same_fields"]:
                    fields = ctx.dissipation_fields()
                    if meta.get("dirichlet_installed"):
                        # `fo_heating_u_dirichlet = installed`: the installed state's values (its
                        # cover's rows on a compact worker), which the installed fields leave out
                        # (`set_fields`) and every other reader here takes as `dv`; without them
                        # `apply_dirichlet` prescribes zero
                        fields["dirichlet_values"] = ctx.dv
                else:
                    fields = fields_from_payload("f", meta["fields"], arrays)
            if not meta["same_grid"]:
                led["dissipation_u_vjp_unheld"] = led.get("dissipation_u_vjp_unheld", 0) + 1
            ctx.dissipation_u_pullback(
                arrays["u_nodes"], arrays["diss_bar"], grid, fields, coords=arrays["coords"]
            )
            led["dissipation_u_vjps"] += 1
        elif cmd == "sweep_setup":
            # The sweep's environment, once per structure: the per-template `FOStatic` and the three
            # FEM arrays a local grid cannot reconstruct. Everything else the theta-residual closure
            # reads, this rank already holds; see `FOSweepFem`.
            ctx.sweep_environment(
                meta["static"],
                (arrays["columns"], arrays["tri_cells"], arrays["tri_vertex"]),
                meta["key"],
            )
            led["sweep_setups"] += 1
        elif cmd == "sweep":
            n_lat = int(meta["n_lat"])
            if ctx.lam_stash is None:
                raise RuntimeError(
                    "sweep: this worker holds no transpose solution — the sweep "
                    "must follow the `linear_solve` that produced its lambda"
                )
            ctx.parameter_sweep(
                *ctx.lam_stash,
                arrays["cell_mask"],
                meta["sel"],
                None if n_lat == 0 else tuple(arrays[f"lat{i}"] for i in range(n_lat)),
                tuple(arrays[f"th{i}"] for i in range(len(meta["live"]))),
                live=meta["live"],
                names=meta["names"],
                lateral_traced=meta["lateral_traced"],
                code_key=meta["code_key"],
                diss_bar=arrays["diss"] if meta.get("has_diss") else None,
            )
            led["sweeps"] += 1
        elif cmd in ("tangent", "hvp", "sweep_primal", "diss_tangent", "diss_so"):
            # The other derivative kernels: forward mode and the HVP's two second-order stages run
            # on this rank's owned elements from the same closure the sweep uses; every vector
            # arrives with the command. The heating export's two ride the same envelope, because
            # they are the same shape (a directional derivative of a closure over theta on the
            # elements this rank owns) and differ only in the reduction (insert for the element
            # tangent, add for the gradients).
            n_lat = int(meta["n_lat"])
            lat = None if n_lat == 0 else tuple(arrays[f"lat{i}"] for i in range(n_lat))
            th = tuple(arrays[f"th{i}"] for i in range(len(meta["live"])))
            tg = (
                ()
                if cmd == "sweep_primal"
                else tuple(arrays[f"tg{i}"] for i in range(len(meta["live"])))
            )
            kw = dict(
                live=meta["live"],
                names=meta["names"],
                lateral_traced=meta["lateral_traced"],
                code_key=meta["code_key"],
            )
            if cmd == "tangent":
                ctx.parameter_tangent(
                    arrays["u_nodes"], arrays["cell_mask"], meta["sel"], lat, th, tg, **kw
                )
                led["tangents"] += 1
            elif cmd == "hvp":
                ctx.hvp_stage(
                    int(meta["stage"]),
                    arrays["u_nodes"],
                    arrays["cell_mask"],
                    meta["sel"],
                    lat,
                    th,
                    tg,
                    lam=arrays["lam"],
                    du=arrays["du"],
                    dlam=arrays.get("dlam"),
                    moving=meta.get("moving"),
                    diss_bar=arrays["diss"] if meta.get("has_diss") else None,
                    **kw,
                )
                led["hvp_stages"] += 1
            elif cmd == "diss_tangent":
                ctx.dissipation_tangent(
                    arrays["u_nodes"],
                    arrays["du"],
                    arrays["cell_mask"],
                    meta["sel"],
                    lat,
                    th,
                    tg,
                    **kw,
                )
                led["diss_tangents"] = led.get("diss_tangents", 0) + 1
            elif cmd == "diss_so":
                ctx.dissipation_second_order(
                    arrays["u_nodes"],
                    arrays["du"],
                    arrays["diss_bar"],
                    arrays["cell_mask"],
                    meta["sel"],
                    lat,
                    th,
                    tg,
                    **kw,
                )
                led["diss_second_orders"] = led.get("diss_second_orders", 0) + 1
            else:
                ctx.sweep_primal_walls(
                    arrays["u_nodes"],
                    arrays["cell_mask"],
                    meta["sel"],
                    lat,
                    th,
                    repeats=int(meta["repeats"]),
                    **kw,
                )
                led["sweep_primals"] += 1
        elif cmd == "linear_solve":
            ctx.take_lin_max(meta)
            ctx.linear_solve(
                arrays["seed"],
                arrays["u_star"],
                transpose=meta["transpose"],
                state_key=meta["state_key"],
                mode=str(meta.get("mode", "refined")),
            )
            led["linear_solves"] += 1
        elif cmd == "close":
            if os.environ.get(_CENSUS_DIR_ENV):
                _last_ctx[0] = ctx
            # the per-state store's counters on this worker, before its entries go (the np=2 row
            # reads them: a worker that inserted and served in lockstep with rank 0 is what the
            # collective claim rests on); the counts accumulate over every context this worker
            # built, the sizes are the last's
            _cur = ctx.lin_store_reading()
            _prev = led.get("lin_store") or {}
            led["lin_store"] = {
                k: (
                    _prev.get(k, 0) + v
                    if k.endswith(("_hits", "_misses", "_inserts", "_evictions"))
                    else v
                )
                for k, v in _cur.items()
            }
            ctx.close()
            del ctxs[meta["ctx"]]
        else:
            raise RuntimeError(f"serve_fo_workers: unknown command {cmd!r}")
        led["commands"] += 1
        _t_end = time.perf_counter()
        if role_file:
            _c = led["cmd_s"].setdefault(cmd, [0.0, 0])
            _c[0] += _t_end - _t_cmd
            _c[1] += 1
            _jm1 = compile_meter()
            if any(_jm1[k][1] != _jm0[k][1] for k in _jm1):
                led["cmd_jax"].append(
                    [
                        led["commands"],
                        cmd,
                        round(_t_end - _t_cmd, 4),
                        {
                            k: [round(_jm1[k][0] - _jm0[k][0], 4), _jm1[k][1] - _jm0[k][1]]
                            for k in _jm1
                        },
                    ]
                )
        # The fourth column is the command's own peak, and it is why the first three cannot
        # attribute one: ``VmHWM`` is a monotone maximum, so a per-command delta of it names
        # whichever command peaked first and reads 0.0 for every later command that peaked lower.
        # With the mark reset after each row the column is that command's own transient, and the
        # monotone maximum is preserved for `vm_hwm_mb` by `_HWM_FLOOR_MB`, so `hwm_file` and every
        # banked peak are untouched. Opt-in (`JAXMALI_FO_PHASE_PEAKS=1`, the adjoint's own flag):
        # the reset is cheap, but an instrument on the default path changes what it measures.
        _row: tuple = (cmd, round(vm_rss_kb() / 1024.0, 1), round(vm_hwm_mb(), 1))
        _pair = phase_peak_close(_pk)
        if _pair is not None:
            _row = _row + (round(_pair[0], 1), round(_pair[1], 1))
        led["memory"].append(_row)
        # The worker's own SNES ticks and page faults: rank 0's ledger includes the allgather wait
        # in its residual/Jacobian ticks, so a worker that straggles shows up on rank 0 as a slower
        # kernel; only the worker's own ticks say whether it is the kernel or the wait, and its
        # minor-fault count says whether its per-call transients are being faulted in afresh.
        if cmd == "solve" and ctx is not None:
            led.setdefault("solve_ticks", []).append(
                {k: [round(v[0], 3), int(v[1])] for k, v in ctx.timings.items()}
            )
            led.setdefault("solve_faults", []).append(_page_faults())
            led.setdefault("solve_os", []).append(rank_os_counters())
        if hwm_file:
            with open(hwm_file, "w") as fh:
                fh.write(f"{vm_hwm_mb():.3f}\n")
        # The ledger is written on a clock, not per command: it gains one `memory` row per command,
        # and rewriting the whole of it after every command would make each command cost the
        # ledger's length. A killed run still banks what it had, to within `_LEDGER_WRITE_S`;
        # `close` and the loop's exit write it unconditionally
        if role_file and (cmd == "close" or time.perf_counter() - _led_written >= _LEDGER_WRITE_S):
            led["ledger_writes"] += 1
            with open(role_file, "w") as fh:
                json.dump(led, fh)
            _led_written = time.perf_counter()
        _t_wait = time.perf_counter()
        if role_file:
            led["book_s"] += _t_wait - _t_end
    # The census runs after the last command and before the process exits, which is the only moment
    # a worker's live set is both complete and still held: rank 0 sends `close` (which drops the
    # context) and then `exit`, so a census at `close` would walk a context that is already gone and
    # one at process teardown would walk nothing. `ctxs` is emptied by `close`, so the economy's
    # pattern and permutation are what survive here, and that is itself a reading: an array still
    # alive after every context has closed is held by the economy, not by a solve. `_last_ctx` keeps
    # one context alive for the walk under the census only.
    if os.environ.get(_CENSUS_DIR_ENV):
        d = os.environ[_CENSUS_DIR_ENV]
        os.makedirs(d, exist_ok=True)
        from jaxmali.runtime.petsc import communicator

        rank = communicator().getRank()
        cen = worker_census(
            {"economy": economy, "ctxs": ctxs, "last_ctx": _last_ctx[0]},
            mesh_nodes=led.get("mesh_nodes"),
        )
        cen["role"] = "worker"
        cen["commands"] = led["commands"]
        with open(os.path.join(d, f"rank{rank}.json"), "w") as fh:
            json.dump(cen, fh)
    if role_file:
        from jaxmali.runtime.petsc import event_log_requested, event_report

        if event_log_requested():
            led["petsc_events"] = event_report()
        led["ledger_writes"] += 1
        with open(role_file, "w") as fh:
            json.dump(led, fh)
    return led


#: The `ksp_*` options that may reach the adjoint's own KSP under the `adj_` prefix.
#:
#: The intent is the monitors (the `ksp_*` monitors a run asks for reach this KSP too). But a
#: blanket `k.startswith("ksp_")` forward would let a forwarded `ksp_type` / `ksp_max_it` /
#: `ksp_rtol` silently override, at `setFromOptions()`, the recipe the three explicit setters make
#: (`setType("fgmres")`, `setGMRESRestart`, `setTolerances`). The failure mode is a wrong gradient,
#: not an error: `petsc_options` is a constructor argument and config-reachable, so
#: `{"ksp_type": "preonly"}` (the obvious way to ask the forward solve for a single preconditioner
#: apply) would also set the adjoint to `preonly`, one V-cycle instead of a converged transpose
#: solve. Nothing raises; the adjoint simply returns a different vector. Plain GMRES leaves the true
#: residual decades off because the preconditioner is nonlinear, which is why the adjoint is FGMRES
#: and why overriding it is not a tuning choice.
#:
#: It is a denylist, not an allowlist, because the forward is live: a case's `petsc.jaxmali` carries
#: `ksp_pc_side = right` (with left preconditioning PETSc's CONVERGED_RTOL can fire while the raw
#: KSP is far from `-J^-1 F`), it reaches the adjoint, and an allowlist that dropped it would
#: silently change every banked adjoint. The denied set is closed by construction: not "the options
#: known to be dangerous" but "the options that override something this code sets explicitly", all
#: three of which run before `setFromOptions()`. Anything else is a setting this code does not make
#: and the caller is entitled to configure. Adding a fourth explicit setter adds a fourth denied
#: key, a local, checkable obligation rather than a race against PETSc.
#:
#: `linear_solve`'s modes:
#:
#: * ``"refined"``: the default path: the adjoint's FGMRES on `ksp_adj`, with the refinement loop as
#:   the safety net that computes the true residual.
#: * ``"one_ksp"``: one pass of the SNES's own GMRES, the direction a Newton step actually gets; the
#:   diagnostic `tests/petsc/test_fo_convergence_probe.py` is defined on it. It is a full
#:   `ksp.solve` to that KSP's own tolerance, not a preconditioner apply.
#: * ``"preonly"``: one application of the retained preconditioner, `M^-1 v`, with no Krylov
#:   iteration at all. It needs J filled at the state, as an exact adjoint there does, so `M` is a
#:   byproduct of a fill already paid for.
#:
#: This module owns no method semantics: what the solver exposes is the operator.
#:
#: ``"preonly"`` composes with ``transpose=True`` through `PC.applyTranspose` (`M^-T`) because
#: `transpose` and the mode are siblings on this signature and marshalled in one served command,
#: which is why this is one parameter rather than a second entry point.
#:
#: It applies the PC object directly, never `ksp.setType("preonly")`: a set-then-restore on the
#: shared KSP is how an options leak starts (a leftover `lu` made GAMG "pass"), and
#: `runtime/petsc.py` calls that hazard structural. `PC.apply` mutates nothing.
LINEAR_SOLVE_MODES = ("refined", "one_ksp", "preonly")


_ADJOINT_DENIED_OPTIONS = (
    "ksp_type",  # would replace FGMRES
    "ksp_gmres_restart",
    "ksp_rtol",
    "ksp_atol",
    "ksp_divtol",
    "ksp_max_it",
)


def adjoint_forwarded_options(opts: "dict | None") -> dict:
    """The subset of ``petsc_options`` that may reach the adjoint's KSP.

    Everything the caller sets except the keys that would override this module's own three explicit
    setters; see :data:`_ADJOINT_DENIED_OPTIONS`. Split out as a module-level function so the rule
    has one spelling and can be gated without building a context.

    Bitwise on every banked run: the only ``ksp_*`` option any case carries is ``ksp_pc_side``,
    which is not denied, so this returns exactly what a blanket ``startswith("ksp_")`` rule returns
    for every configuration that has run.

    Args:
        opts: The caller's options, or None.

    Returns:
        The subset.
    """
    return {
        k: v
        for k, v in (opts or {}).items()
        if k.startswith("ksp_") and k not in _ADJOINT_DENIED_OPTIONS
    }


def _install_payload(
    fields: dict | None,
    dirichlet_values: "np.ndarray | None",
    coords: "np.ndarray | None",
    weights: dict | None,
) -> tuple:
    """``(meta, arrays)`` of one install on the wire.

    The `install` command's shape, which a `serve_lin` under a held set without `fields` carries
    too.

    Args:
        fields: The FO fields per node, or None for the installed.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        coords: The node coordinates, or None for the grid's.
        weights: The per-state capacity weights, or None for the held.

    Returns:
        ``(meta, arrays)``.
    """
    fk, fa = fields_payload("f", fields)
    wk, wa = fields_payload("w", weights)
    return (
        {"fields": fk, "weights": wk},
        {
            **fa,
            **wa,
            "dv": None if dirichlet_values is None else np.asarray(dirichlet_values),
            "coords": None if coords is None else np.asarray(coords),
        },
    )


def _install_from_payload(meta: dict, arrays: dict) -> tuple:
    """The inverse of `_install_payload`: ``(fields, dirichlet_values, coords, weights)``.

    Args:
        meta: The command's header.
        arrays: The command's arrays.

    Returns:
        ``(fields, dirichlet_values, coords, weights)``.
    """
    return (
        fields_from_payload("f", meta["fields"], arrays),
        arrays["dv"],
        arrays["coords"],
        fields_from_payload("w", meta["weights"], arrays),
    )


class CoverRows:
    """One full-node-length array held as this rank's cover rows.

    ``rows`` are the array's rows at the cover's nodes (a host copy, in the cover's ascending
    order), ``shape`` and ``dtype`` the whole array's. `FOSolveContext._from_cover` rebuilds the
    whole array: the cover's rows exact, every other row NaN (a float array) or zero.
    """

    __slots__ = ("rows", "shape", "dtype")

    def __init__(self, rows: np.ndarray, shape: tuple, dtype: "np.dtype") -> None:
        """Hold an array's cover rows.

        Args:
            rows: The array's rows at the cover's nodes.
            shape: The whole array's shape.
            dtype: The whole array's dtype.
        """
        self.rows, self.shape, self.dtype = rows, tuple(shape), dtype

    @property
    def nbytes(self) -> int:
        """The cover rows' bytes."""
        return int(self.rows.nbytes)


class _HeldLinearization:
    """One state's held linearization on this rank.

    One state's held linearization on this rank (`per_state`): the installed fields by reference
    (the device arrays the install made), J as its own `Mat` (a value copy of the fill), the coarse
    operator at this state (`PtAP`, copied, the rigid family attached), and the state's own
    derivative KSP with its own two-level PCMG, set up once, at the first derivative solve at this
    state, exactly as `ksp_adj`'s is, plus the IFT premise norm the fill read. What is not held, and
    recomputed on a serve: the QP geometry table and S, the two largest per-state arrays.
    """

    __slots__ = (
        "mat",
        "coarse",
        "ksp",
        "pc",
        "fields",
        "dv",
        "coords",
        "ew",
        "nc",
        "lw",
        "temp_el_full",
        "f_scaled",
        "nbytes",
        "setup",  # whether the held KSP's PC has been set up (its matrices then count)
        # whether `fields` / `coords` hold this rank's cover rows: `CoverRows` in place of the
        # whole node-length arrays, rebuilt on a serve
        "cover",
        # The set-up's own bytes, measured: what this rank's resident set grew by across the entry's
        # first derivative solve (the PC's level matrices, the smoother's blocks, the coarse
        # solver's and the Krylov vectors, none of which exist at insert, when the count is sized),
        # which the insert-time accounting cannot see
        "setup_bytes",
        # The rebind's products: the lateral set moves per state at the margin, `construct`
        # re-binds the context at every miss, and the tangent and sweep kernels restrict the head's
        # lateral tuple through `_keep_lateral`, so a served state must bring its own binding back,
        # or its products contract the wrong rows. Held by reference: a rebind made these objects
        # for this state anyway
        "grid",
        "local_grid",
        "keep_lateral",
        "full_lateral",
        "lat_nodes",
        "lat_valid",
        "lw_default",
    )
    mat: "PETSc.Mat | None"
    coarse: "PETSc.Mat | None"
    ksp: "PETSc.KSP | None"
    pc: "PETSc.PC | None"
    fields: "dict | None"
    dv: "jax.Array | None"
    coords: "jax.Array | CoverRows | None"
    ew: "jax.Array | None"
    nc: "jax.Array | None"
    lw: "jax.Array | None"
    temp_el_full: "np.ndarray | None"
    f_scaled: "float | None"
    nbytes: "int | None"
    setup: bool
    cover: "bool | None"
    setup_bytes: int
    grid: "FOGrid | None"
    local_grid: "FOGrid | None"
    keep_lateral: "np.ndarray | None"
    full_lateral: "np.ndarray | None"
    lat_nodes: "jax.Array | None"
    lat_valid: "jax.Array | None"
    lw_default: "jax.Array | None"

    def __init__(self, **parts: object) -> None:
        """Hold the entry's objects.

        Args:
            **parts: The entry's objects, by slot.
        """
        for k in self.__slots__:
            setattr(self, k, parts.get(k))
        self.setup = bool(parts.get("setup", False))
        self.setup_bytes = int(cast("int", parts.get("setup_bytes", 0)) or 0)

    def destroy(self) -> None:
        """Destroy the held linearization's PETSc objects, a collective.

        The KSP first (it references the PC and the operators), then the PC, the
        coarse operator and J — collective, every rank holds the same entries.
        """
        for o in (self.ksp, self.pc, self.coarse, self.mat):
            if o is not None:
                o.destroy()
        self.ksp = self.pc = self.coarse = self.mat = None

    def release(self, *, krylov: bool, pc: bool, coarse: bool) -> None:
        """Leave this entry under a partial held set.

        Drop the KSP (its FGMRES workspace) when `krylov` is not held, the PC with it when `pc` is
        not held, the coarse copy when `coarse` is not held; what is held stays for the next serve.
        The KSP goes first in every case it goes (it references the PC).

        Args:
            krylov: Whether the KSP is held.
            pc: Whether the PC is held.
            coarse: Whether the coarse copy is held.
        """
        if (krylov or pc) and self.ksp is not None:
            self.ksp.destroy()
            self.ksp = None
        if pc and self.pc is not None:
            self.pc.destroy()
            self.pc = None
            self.setup = False
        if coarse and self.coarse is not None:
            self.coarse.destroy()
            self.coarse = None


class FOSolveContext:
    """One warm solver lifecycle per pattern.

    One warm solver lifecycle per pattern (`SolverBackend`'s 'a lifecycle, not a function'):
    pattern, Mat/SNES/KSP and compiled callables persist across solves; only the state (fields,
    initial iterate) changes per call. The context is rebuilt only when the pattern moves; a moved
    constraint set or front is a `rebind`.
    """

    def __init__(
        self,
        grid: FOGrid,
        *,
        norm_f_scaled_tol: float = 1.0e-5,  # the deck's NOX Test 0
        ksp_rtol: float = 1.0e-8,  # the deck's linear tolerance
        max_newton: int = 50,  # the deck's MaxIters
        petsc_options: dict | None = None,
        jac: FOJacobian | None = None,
        perm: "FOPermutation | None" = None,
        pc_recipe: str = "semicoarsen-mg",  # | "direct" (serial LU escape hatch)
        adjoint_rtol: float = 1.0e-9,  # on the TRUE transpose residual
        adjoint_refine_max: int = 8,
        derivative_pc: str = DERIVATIVE_PC_DEFAULT,  # `fo_derivative_preconditioner`
        derivative_elem_block: int = _DERIVATIVE_ELEM_BLOCK_INHERIT,
        linearization_retention: str = LINEARIZATION_RETENTION_DEFAULT,
        linearization_held: str = LIN_HELD_DEFAULT,  # the entry's held set
        linearization_scope: str = LIN_SCOPE_DEFAULT,  # all | control | current
    ) -> None:
        """Build the context's partition, pattern and PETSc objects for ``grid``.

        Args:
            grid: The FO grid the context is built for.
            norm_f_scaled_tol: The Newton stopping tolerance, the deck's NOX Test 0.
            ksp_rtol: The linear solves' relative tolerance, the deck's.
            max_newton: The Newton cap, the deck's ``MaxIters``.
            petsc_options: The PETSc options, or None.
            jac: A pattern built for this structure, or None to build one.
            perm: A permutation built for this structure, or None to build one.
            pc_recipe: The forward preconditioner: ``semicoarsen-mg`` or the serial ``direct``.
            adjoint_rtol: The derivative solves' tolerance on the true residual.
            adjoint_refine_max: The derivative solves' refinement passes at most.
            derivative_pc: The derivative solves' preconditioner.
            derivative_elem_block: The derivative kernels' element block, or the inherit marker.
            linearization_retention: What the linearization retains.
            linearization_held: What the per-state store holds.
            linearization_scope: Which states the store keeps: ``all``, ``control`` or ``current``.

        Raises:
            ValueError: If an option is unknown or unsupported, the pattern was cut for another
                rank, or the local pattern exceeds int32.
            RuntimeError: If the owned elements are not an ascending subset of the cover.
        """
        from jaxmali.runtime.petsc import communicator, ensure_initialized, event_span_binding

        self.grid: "FOGrid | None" = grid
        # The held set and the scope arrive as arguments: the head reads the registered settings
        # once and every rank is built with the same values, so what the collective store holds is
        # decided by construction, never by a rank's environment
        self._lin_held_set: frozenset = parse_linearization_held(linearization_held)
        #: the spelling itself (two spellings may name one set: `lean` is `no_krylov`'s with cover
        #: rows), and whether this context's spelling holds cover rows
        self._lin_held_name: str = str(linearization_held)
        self._lin_cover: bool = self._lin_held_name in HELD_COVER_ROWS
        if linearization_scope not in LIN_SCOPES:
            raise ValueError(
                f"linearization_scope={linearization_scope!r}: not one of {LIN_SCOPES}"
            )
        self._lin_scope: str = linearization_scope
        # The per-state linearization store's spelling: the caller's argument, validated here so a
        # wrong value fails at construction; carried by the build broadcast so every rank holds the
        # same store. Refused where there is nothing to hold per state: the `shared` derivative PC
        # (the SNES KSP's own object, one per context) and the `direct` recipe (an LU per state is
        # not the lever)
        if linearization_retention not in LINEARIZATION_RETENTION_SPELLINGS:
            raise ValueError(
                f"linearization_retention={linearization_retention!r}: not one of "
                f"{LINEARIZATION_RETENTION_SPELLINGS}"
            )
        if linearization_retention == "per_state" and (
            derivative_pc != "own" or pc_recipe != "semicoarsen-mg"
        ):
            raise ValueError(
                "linearization_retention='per_state' holds a derivative KSP/PC per state and "
                f"needs the OWN derivative preconditioner on the MG recipe (got derivative_pc="
                f"{derivative_pc!r}, pc_recipe={pc_recipe!r}); the replaced spellings run `single`"
            )
        # the caller's argument, validated here and carried by the broadcast below: every rank must
        # construct the same collective preconditioner. A case's `adj_`-prefixed keys reach the
        # derivative PC; one naming a denied `ksp_*` key would override the adjoint's own FGMRES
        # around `adjoint_forwarded_options` (a wrong gradient, not an error), so it is refused
        # here, by the same closed set
        _bad = sorted(
            k
            for k in (petsc_options or {})
            if k.startswith("adj_") and k[len("adj_") :] in _ADJOINT_DENIED_OPTIONS
        )
        if _bad:
            raise ValueError(f"petsc_options {_bad}: the adjoint's own KSP is not configurable")
        if derivative_pc not in DERIVATIVE_PC_SPELLINGS:
            raise ValueError(
                f"derivative_pc={derivative_pc!r}: not one of {DERIVATIVE_PC_SPELLINGS}"
            )
        self.derivative_pc = derivative_pc
        if isinstance(derivative_elem_block, bool) or int(derivative_elem_block) < 0:
            raise ValueError(
                f"derivative_elem_block={derivative_elem_block!r}: a positive element block, "
                f"or {_DERIVATIVE_ELEM_BLOCK_INHERIT} for the banked block"
            )
        self._derivative_elem_block = int(derivative_elem_block)
        # ---- served: the build is broadcast first ---------------------------------
        # Everything below `communicator()` that touches PETSc is collective, so the workers must be
        # constructing the same grid before this rank reaches `_build_petsc_operator`.
        # `build_timings["served_bcast"]` is the scatter's cost; `timings` does not exist yet.
        self._served_id = next(_served_ids)
        self.build_timings: dict[str, float] = {}
        _gm, _ga = grid_payload(grid)
        self.served_send(
            "build",
            {
                "grid": _gm,
                "kw": dict(
                    norm_f_scaled_tol=norm_f_scaled_tol,
                    ksp_rtol=ksp_rtol,
                    max_newton=max_newton,
                    petsc_options=petsc_options,
                    pc_recipe=pc_recipe,
                    adjoint_rtol=adjoint_rtol,
                    adjoint_refine_max=adjoint_refine_max,
                    derivative_pc=derivative_pc,
                    derivative_elem_block=int(derivative_elem_block),
                    linearization_retention=linearization_retention,
                    # the held set and the scope, so every rank's store holds the same components
                    # and drops at the same commands
                    linearization_held=linearization_held,
                    linearization_scope=linearization_scope,
                ),
            },
            _ga,
        )
        del _gm, _ga
        self.adjoint_rtol = adjoint_rtol
        # Held for `_build_petsc_operator`, which sets the outer KSP's tolerance from it.
        self._ksp_rtol = ksp_rtol
        self._max_newton = max_newton
        self.petsc_options = petsc_options
        self._pc_recipe = pc_recipe
        self._norm_f_scaled_tol = norm_f_scaled_tol
        self._adjoint_refine_max = adjoint_refine_max
        self.petsc = ensure_initialized()
        comm = communicator()
        # The V-cycle attribution's span, bound once: the metering span when PETSc's event log is
        # running, a shared no-op when it is not; the solve paths call it unconditionally and carry
        # no branch on the instrument.
        self.event_span = event_span_binding()
        # ---- the build is ticked per phase ----------------------------------------
        # A cache cannot be scoped against unattributed time: operator work does not hoist at all.
        # So the attribution comes before the cache, and it lives on the context rather than in a
        # probe because every build pays it. (`build_timings` is created at the top of `__init__`,
        # before the served build broadcast, so that scatter is ticked into it.)
        #
        # VmHWM (MB) read at each phase boundary: the memory twin of `build_timings`, and it exists
        # for the same reason that dict does: every build pays this and a probe cannot see it. It is
        # `VmHWM` and never `ru_maxrss`: `getrusage` returns the max of the task's inherited
        # accumulator and `mm->hiwater_rss`, so in any forked child of a fatter parent it reports
        # the parent for the rest of the child's life and every delta reads identically zero.
        # `VmHWM` is per-`mm`, is not inherited, and is monotone, so a phase's delta is exactly "how
        # much did this phase raise the ceiling", and a phase that fits under an earlier peak
        # correctly reads 0.
        self.build_peaks: dict[str, float] = {}
        #: (vector, local residual) already evaluated at that vector; see `adopt` and
        #: `_form_function`. Consumed on use, cleared by `install_state` whenever a new state
        #: lands.
        self._f_at: tuple | None = None
        #: the freshly-built permutation bundle, awaiting `take_permutation` — see
        #: that method for why the context does not keep it
        self._perm_out: FOPermutation | None = None
        #: the freshly-built rank-local pattern, awaiting `take_pattern`
        self._pattern_out: FOJacobian | None = None
        #: whether this context built its pattern or was handed one; the head's `n_pattern_builds`
        #: counter reads it
        self._pattern_built = False
        #: identity key of the last installed state — see `install_state`
        self._install_key: tuple | None = None
        #: the objects that key names, held so their ids cannot be recycled
        self.install_refs: tuple | None = None
        self._temperature_el_full: "np.ndarray | None" = None
        # ---- the partitioned parameter sweep --------------------------------------
        # `(static, (columns, tri_cells, tri_vertex))` this context builds the theta-residual
        # closure from, and the `ctx_key` they were sent under; see `sweep_environment`. None until
        # the first adjoint: a forward-only run never allocates them.
        self._sweep_static: "FOStatic | None" = None
        self._sweep_fem_parts: "tuple | None" = None
        self._sweep_setup_key: "bytes | None" = None
        self.sweep_fn: "jax.stages.Wrapped | None" = None
        self.sweep_key: "tuple | None" = None
        #: (u*, lambda) from the last `linear_solve`, held so the sweep needs no
        #: broadcast of either — every rank already computed the same bytes
        self.lam_stash: "tuple | None" = None
        #: cumulative Krylov iterations across every non-SNES linear solve on this context (see
        #: `linear_solve`). `solve_log`'s `ksp` is the SNES's; this is everything else, and the two
        #: together are a run's whole Krylov cost.
        self.linear_ksp_total: int = 0
        #: the last few non-raw linear solves' key -> solution: a repeat at the same (J, rhs)
        #: returns it and costs zero Krylov; `linear_memo_hits` counts the returns, which is how a
        #: gate tells a hit from a re-solve
        self._linear_memo: dict = {}
        self.linear_memo_hits: int = 0
        #: every non-SNES linear solve on this context, in call order: the direction, the state key,
        #: the right-hand side's and the solution's digests, the Krylov count, the memo verdict and
        #: the wall. The instrument that establishes the backward step's structure by identity (two
        #: transposes per state, no tangent solve in the backward), and gates it. Banked by a run's
        #: record beside the operator logs.
        self.linear_solve_log: list = []
        #: the last linear solve's per-pass residual curves, ‖r_k‖/‖b‖: what `linear_solve_log`'s
        #: `history` field banks per row
        self.last_linear_history: tuple = ()
        #: every derivative fill on this context: which state key, which caller (`adopt`: the
        #: linearization at a memo miss; `ensure`: a consumer that needs S before the transpose, the
        #: forward tangent's is the live one; `solve`: `linear_solve`'s own guard) and the wall.
        #: The fill count per composed call is asserted from this, not inferred from segments.
        self.fill_log: list = []
        #: the derivative KSP's explicit setup, timed: the cumulative wall `linear_solve` spent in
        #: `ksp_adj.setUp()`, which a caller reads as a delta across its own call (the op-log's
        #: `pc_setup`), and whether it has run
        self.pc_setup_total_s = 0.0
        self._pc_setup_done = False
        #: The retained Jacobians: state key -> (this rank's CSR values at the derivative fill, the
        #: scaled residual norm the adopt's premise check read there, the root's digest). Bounded by
        #: `JAC_STORE_MB`, oldest out; cleared with the context. `last_fill_values` is the
        #: reference `form_jacobian` leaves for the site that filled to retain, so there is no
        #: second copy of the values array. The root is part of the key: the theta key names the
        #: state, and u* is a function of it only up to the solver's floor (a composed call's first,
        #: cold forward can land one ulp from every warm repeat at the same theta, and a J retained
        #: at the other root differs at that level on its values and on theta_bar). A restore
        #: therefore requires the root's bytes to match, and a mismatch is a miss, never a near-hit
        #: (a key that cannot be computed raises, one that does not match refills).
        self.jac_store: dict = {}
        self.last_fill_values: "np.ndarray | None" = None
        #: The per-state linearization store (`per_state`): (state key, root digest) ->
        #: `_HeldLinearization`, insertion-ordered, newest last (a serve moves its entry to the
        #: end); `lin_served` names the entry whose operator the derivative solves run on (None:
        #: `self.mat` + `ksp_adj`, the default pair); `lin_max_states` is the eviction count,
        #: decided on rank 0 at its first insert from `linearization_store_mb()` and its own bytes
        #: per state, carried to the workers in the fill-bearing commands' meta, so every rank
        #: evicts the same key at the same command and the store is collective by construction
        self._lin_retention: str = linearization_retention
        self.lin_held: dict = {}
        self.lin_served: "tuple | None" = None
        self.lin_max_states: "int | None" = None
        #: The set-up's bytes per entry on this rank, measured at the first held set-up and refined
        #: to the smallest reading since (the first set-up in a process also pays one-off
        #: allocations); on rank 0 the count is re-sized on it
        self._lin_setup_bytes: "int | None" = None
        self.lin_store_hits = 0
        self.lin_store_misses = 0
        self.lin_store_inserts = 0
        self.lin_store_evictions = 0
        #: this rank's cover in the canonical node numbering (`cover_node_rows`, computed at the
        #: first cover-rows insert) and how many inserts held cover rows
        self.cover_nodes: "np.ndarray | None" = None
        self.lin_store_cover_inserts = 0
        #: The iterate's cover gather (a served world only): a scatter of the cover's dofs out of
        #: the distributed iterate into a sequential vector, built at the first `_full_x`
        #: (`_cover_iterate`)
        self._cover_sct = None
        self._cover_vec = None
        self._cover_dofs: "np.ndarray | None" = None
        #: and the served world's gather to rank 0, made with the iterate (`_build_petsc_operator`)
        self._scatter0 = None
        self._x_zero = None
        #: rank 0: every rank's cover, in rank order (`gather_index` at the build; None
        #: elsewhere) — the row sets node arrays are scattered by (`served_send`'s ``rows``)
        self._served_covers: "list | None" = None
        #: rank 0: every rank's incident elements (`_local_elems`), the same way: the row sets the
        #: element seeds are scattered by (`served_send`'s ``erows``)
        self._served_elems: "list | None" = None
        #: a compact worker's cover in the mesh's node numbering, ascending (`_compact_to_cover`):
        #: its node arrays carry these rows alone, a node's compact id is its position here. None
        #: everywhere else (rank 0, a replicated world, np = 1)
        self._cover_global: "np.ndarray | None" = None
        #: and which of the mesh's Dirichlet rows its cover holds, in the mesh's order
        self._dn_keep: "np.ndarray | None" = None
        #: id -> (array, digest16, sha256): the identities rank 0 computed for arrays a
        #: worker holds by its cover (`note_row_key`)
        self.row_keys: dict = {}
        #: the FULL lateral set, kept as two small arrays because a released
        #: worker's local grid carries only its own share and
        #: `fo_lateral_weight_of_thickness` works in the full pair frame
        self._full_lateral: tuple = (
            np.asarray(grid.lateral_elems),
            np.asarray(grid.lateral_sides),
        )
        self._n_sweeps = 0
        #: the other three derivative kernels over the same owned-element closure: forward mode (the
        #: tangent and the HVP's first stage) and the HVP's two second-order stages. Rebuilt with
        #: `sweep_fn`, keyed with it.
        self._sweep_jvp: "jax.stages.Wrapped | None" = None
        self._sweep_hvp2: "jax.stages.Wrapped | None" = None
        self._sweep_hvp3: "jax.stages.Wrapped | None" = None
        #: the retained spelling's one second-order kernel, memoised on (the four kernels' key, the
        #: direction's support); None otherwise
        self._sweep_hvp23: "jax.stages.Wrapped | None" = None
        self._sweep_hvp23_key: "tuple | None" = None
        self._sweep_so2_parts: "tuple | None" = None
        #: which spelling of each order the four kernels were built with
        self.sweep_spellings: "tuple[str, str] | None" = None
        self._sweep_grid: "tuple | None" = None
        self.n_tangents = 0
        self._n_hvp_stages = 0
        self._sweep_elems_walked = 0
        #: cumulative (broadcast, kernel, reduce) seconds over this context's sweeps: the split that
        #: says whether the residual after partitioning is the un-partitioned theta->fields map, the
        #: transport, or the reduction. A caller reads deltas around a call.
        self.sweep_timings: dict[str, float] = {}
        _t = time.perf_counter()

        def _phase(name: str) -> None:
            nonlocal _t
            now = time.perf_counter()
            self.build_timings[name] = self.build_timings.get(name, 0.0) + (now - _t)
            self.build_peaks[name] = vm_hwm_mb()
            _t = now

        # ---- the order is structure -> partition -> pattern ------------------------
        # The pattern is built on the rank's own rows, so the partition comes first.
        # `column_structure`, the spatial relabel, the column cut, `element_ownership_for_rank` and
        # `subset_elements` are pure functions of `grid` and the communicator; `n_dofs` is 2 *
        # n_nodes.
        #
        # PETSc-side column-major permutation: each vertical line becomes a contiguous 2·n_if block
        # (the line smoother's unit), and rank ownership is cut at column boundaries so no line ever
        # straddles ranks: the structural precondition of rank-flat Krylov counts, enforced here and
        # asserted by the np=4 gate. JAX and every gate keep the canonical frame; the permutation is
        # context-internal.
        n_if, n_cols, col_idx, lev = column_structure(grid)
        # ---- the column order is compact, not the file's --------------------------
        # A contiguous rank slice of the mesh file's column order is a geographic scatter, so each
        # rank's incident element set (what it actually assembles) is large and the mesh is
        # assembled well over once. Ordering the columns along a space-filling curve makes a slice a
        # patch whose ghost set is its perimeter. The element counts were never badly imbalanced,
        # and a work-balanced cut of the file order buys almost nothing: the waste was redundant
        # assembly, not skew.
        #
        # Bitwise: a rank still reduces its incident elements in ascending canonical element index,
        # so every owned row receives exactly the serial terms in exactly the serial order. The
        # canonical frame is untouched (this is the same context-internal permutation that already
        # exists to hand PETSc column-major rows), so no banked array moves, unlike a reordering of
        # the canonical element order.
        col_first0 = np.argsort(col_idx * n_if + lev)[::n_if]
        new_of_old = np.empty(n_cols, dtype=np.int64)
        new_of_old[spatial_column_order(np.asarray(grid.coords)[col_first0, :2])] = np.arange(
            n_cols
        )
        col_idx = new_of_old[col_idx]
        _phase("column_order")
        self.n_if, self.n_cols = n_if, n_cols
        new_node = col_idx * n_if + lev
        # Column-boundary rank distribution (whole lines per rank).
        size, rank = comm.getSize(), comm.getRank()
        self._size, self._rank = size, rank
        # The uniform cut: equal columns per rank, so equal PETSc rows. A work-balanced cut
        # (`balanced_column_cut`, which equalises assembled elements, still contiguous in the same
        # column order and so still bitwise) buys little once the columns are in compact order, and
        # its search costs at every context build, so it is not wired here; the diagnose harness
        # uses it.
        cols_per = [self.n_cols // size + (1 if r < self.n_cols % size else 0) for r in range(size)]
        rows_per = [c * 2 * n_if for c in cols_per]
        rstart = sum(rows_per[:rank])
        rend = rstart + rows_per[rank]
        self.rstart, self.rend = rstart, rend
        # ---- element partitioning --------------------------------------------------
        # A rank assembles every element incident to a column it owns, not just the ones it owns,
        # and then reduces them in global element order. Rows it owns therefore receive exactly the
        # serial terms in exactly the serial order, so the assembly is bitwise the np=1 one for
        # those rows without any exchange; `assembly.subset_elements` carries the argument. At size
        # == 1 the incident set is every element and this is a no-op by construction, which is the
        # hard limit the np=1 run relies on.
        self._elems_assembled = 0  # set per Jacobian assembly; the np=4 gate reads it
        if size > 1:
            # Single-rank path: the full map builds every rank's sets on every rank. This builds
            # one.
            owned, incident, halo = element_ownership_for_rank(grid.conn, col_idx, cols_per, rank)
            self._local_elems = incident
            self.owned_elems = owned
            self.n_owned_elems = int(owned.size)
            #: where each owned element sits in the incident cover: the selection
            #: `dissipation_elements` makes when it walks the cover to reuse the hoisted QP
            #: geometry. `searchsorted` is exact only on an ascending cover containing every owned
            #: element, which is `element_ownership_for_rank`'s own contract, so it is asserted here
            #: rather than trusted: a silent mis-selection would gather one rank's dissipation into
            #: another rank's slots and no norm would look wrong.
            self._owned_pos = np.searchsorted(incident, owned)
            if not (
                self._owned_pos.size == owned.size
                and np.array_equal(incident[self._owned_pos], owned)
            ):
                raise RuntimeError(
                    "element_ownership_for_rank returned an owned set that is not an "
                    "ascending subset of the incident cover: the dissipation's owned "
                    "selection would silently mis-address gather_disjoint"
                )
            self._halo_cols = halo
        else:
            self._local_elems = np.arange(int(np.asarray(grid.conn).shape[0]), dtype=np.int64)
            self.owned_elems = self._local_elems
            self.n_owned_elems = int(self._local_elems.size)
            self._owned_pos = self._local_elems
            self._halo_cols = np.zeros(0, dtype=np.int64)
        self.n_ghost_elems = int(self._local_elems.size) - self.n_owned_elems
        # The maps a released worker needs: the full element count (the gather's frame), the owned
        # elements' positions within the local cover (the heating export's subset), and the
        # structure key rank 0 sends with every rebind, computed once here so `self.grid` is not
        # consulted for any of them after construction.
        self.n_elems_full = int(np.asarray(grid.conn).shape[0])
        self.owned_local = np.searchsorted(self._local_elems, self.owned_elems).astype(np.int64)
        assert np.array_equal(self._local_elems[self.owned_local], self.owned_elems), (
            "the owned elements are not a subset of this rank's cover"
        )
        _h = hashlib.sha256()
        _h.update(np.asarray(grid.conn).tobytes())
        _h.update(np.asarray(grid.dirichlet_nodes).tobytes())
        self._structure_key = _h.digest()
        _phase("column_cut_and_ownership")
        lgrid, _lf, keep_basal, keep_lat = _subset_elements(grid, {}, self._local_elems)
        _phase("local_grid_subset")
        self.local_grid = lgrid
        self._keep_basal = keep_basal
        self._keep_lateral = keep_lat
        # ---- the pattern is built on this rank's own rows --------------------------
        # Built over the full mesh, the pattern is a once-per-run allocation replicated across
        # ranks: every rank computes the same full-mesh product and keeps its own slice, so the
        # per-rank floor is the full build's transient whatever the rank count. It is not a leak
        # (nothing accumulates and nothing goes unfreed), and it sets the rank ceiling.
        #
        # `own_node` is the row range, not a second partition. It is derived from `new_node` against
        # `[rstart // 2, rend // 2)` precisely so it cannot drift from the range the rebase below
        # subtracts: the two are the same statement about the same cut. `_local_elems` is `incident`
        # (the cover), not `owned` (the partition of unity): a row's column list needs every element
        # that touches an owned node, which is what `incident` is. That is the `owner`-vs-`incident`
        # distinction `dissipation_elements` states from the other side, where the answer is
        # `owned`.
        own_node = (new_node >= rstart // 2) & (new_node < rend // 2)
        assert int(own_node.sum()) * 2 == rend - rstart, (
            f"the owned-node set ({int(own_node.sum())} nodes) does not match the "
            f"PETSc row range [{rstart}, {rend}) — the pattern would be built for "
            "rows this rank does not own, or miss rows it does"
        )
        if jac is None:
            self.jac = build_fo_jacobian(
                grid, own_node=own_node, elems=self._local_elems, basal_sel=keep_basal
            )
            self._pattern_built = True
        else:
            # A handed-in pattern is validated, never trusted: the same contract
            # `FOPermutation.matches` carries, and for the same reason: an incomplete key cites a
            # stale number. Two shapes are legal. A
            # restricted one must have been built under exactly this rank's sets; a full-mesh one,
            # still produced by every gate that calls `build_fo_jacobian(grid)` with no restriction,
            # is sliced below exactly as it always was, which is what makes it available as the
            # memory law's negative control without a flag in the source.
            self.jac = jac
            self._pattern_built = False
            if jac.local_from is not None and not jac.restricted_to(
                own_node, self._local_elems, keep_basal
            ):
                raise ValueError(
                    "the pattern handed to FOSolveContext was restricted to a "
                    "different rank's rows/elements than this context's cut — "
                    "refusing to adopt it against a near miss"
                )
        #: True when the pattern in use spans only this rank's rows. Read by the np=4 gate's worker
        #: so the memory law's negative control is structural: the gate reports the shape the run
        #: actually built rather than asserting that its injection landed.
        self.pattern_local_frame = self.jac.local_from is not None
        _phase("csr_pattern")
        n = self.jac.n_dofs
        self.n_dofs = n
        self.elems_assembled = 0  # set per Jacobian assembly; the element-partition tripwire

        # ---- the derived permutation is shared too ---------------------------------
        # Sharing the pattern alone leaves most of a per-state context rebuild in pattern
        # arithmetic: the permutation's lexsort and the pattern composition. With the pattern
        # rank-local this sorts nnz/P keys.
        #
        # Every array below derives from (`jac.indptr`, `jac.indices`, `new_node`) and nothing else:
        # `new_node` from `column_structure` plus the spatial relabel of the columns' (x, y), both
        # properties of the horizontal mesh and the declared column structure, neither of which
        # moves when the constraint set does.
        #
        # The key is the inputs themselves, compared (an incomplete memo key cites a stale number).
        # No hash, no identity shortcut standing alone, no
        # nearest match: the three source arrays are compared elementwise, cheap against the sort
        # they gate. A mismatch recomputes; it never falls back to a near miss.
        self.perm_reused = False
        if perm is not None and perm.matches(self.jac.indptr, self.jac.indices, new_node):
            self.n2o: "np.ndarray | None"
            self.o2n, self.n2o = perm.o2n, perm.n2o
            self._col_xy = perm.col_xy
            inv = perm.pos_inv
            indices_new = perm.indices_new
            indptr_new = perm.indptr_new
            self._csr_map: "np.ndarray | None" = None
            self._pos_inv: "np.ndarray | None" = inv
            # Not stored on the context; see `take_permutation`. The caller that handed this in
            # already holds it.
            self.perm_reused = True
            _phase("permutation_lexsort")
            _phase("pattern_compose")
        else:
            perm_o2n = np.empty(n, dtype=np.int64)  # old dof -> new dof
            perm_o2n[0::2] = 2 * new_node
            perm_o2n[1::2] = 2 * new_node + 1
            perm_n2o = np.empty(n, dtype=np.int64)
            perm_n2o[perm_o2n] = np.arange(n)
            self.o2n, self.n2o = perm_o2n, perm_n2o
            # One node per column (its level-0 node) carries the column's (x, y)
            # — the coarse problem's geometry.
            col_first = np.argsort(new_node)[::n_if]
            self._col_xy = np.asarray(grid.coords)[col_first, :2]
            # Permuted CSR pattern + the data map old-positions -> new order.
            r_old = np.repeat(np.arange(n), np.diff(self.jac.indptr))
            r_new = perm_o2n[r_old]
            c_new = perm_o2n[self.jac.indices]
            order = np.lexsort((c_new, r_new))
            self._csr_map = order  # data_new = data_old[order]
            _phase("permutation_lexsort")
            # ---- compose the permutation, deleting a full pass -------------------------
            # `scatter_blocks` wrote `data` in the canonical CSR order and a gather then moved it
            # into PETSc's column-major order: two passes over nnz, one of them pure data movement.
            # The permutation is static, so it composes into the scatter's own positions: with
            # `inv[order[i]] = i`, writing to `inv[pos]` lands the value directly where PETSc wants
            # it.
            #
            # It is bitwise by construction, not by tolerance, and the argument is the element
            # partition's: `np.add.at` accumulates in the order of its index array, and composing a
            # permutation relabels positions without reordering the (position, value) sequence. Same
            # terms, same order, same position; only the name of the slot changes.
            inv = np.empty(order.size + 1, dtype=np.int64)
            inv[order] = np.arange(order.size)
            inv[order.size] = order.size  # the trailing dump slot stays trailing
            self._pos_inv = inv
            indices_new = c_new[order].astype(np.int32)
            counts = np.bincount(r_new, minlength=n)
            indptr_new = np.zeros(n + 1, dtype=np.int64)
            indptr_new[1:] = np.cumsum(counts)
            _phase("pattern_compose")
            # `order`, `r_old`, `r_new`, `c_new` are not carried: `order` survives
            # only inside `inv` and `indices_new`, and the three temporaries are
            # 260 MB each at AIS. What the bundle holds is what the rebase below
            # and `_build_petsc_operator` actually read.
            self._perm_out = FOPermutation(
                src_indptr=self.jac.indptr,
                src_indices=self.jac.indices,
                new_node=new_node,
                o2n=self.o2n,
                n2o=self.n2o,
                col_xy=self._col_xy,
                pos_inv=inv,
                indices_new=indices_new,
                indptr_new=indptr_new,
            )
            del order, r_old, r_new, c_new
        # A restricted pattern is already this rank's elements; a full-mesh one still gets sliced.
        # `own_dof` reaches `constraint_diagonals` either way, because a row this rank does not own
        # has no diagonal to plant and its absence must not read as a missing one (that assert is a
        # real check: it caught the per-(node, component) skip).
        own_dof = np.repeat(own_node, 2)
        #: this rank's own rows as dofs of the node arrays it holds: the canonical dofs of PETSc's
        #: rows `[rstart, rend)`, renumbered to cover positions on a compact worker
        #: (`_compact_to_cover`). `_own_rows` takes them out of a node array.
        self._own_dofs = np.asarray(self.n2o)[self.rstart : self.rend]
        self.jac_local = self.jac._replace(
            pos_volume=(
                self.jac.pos_volume
                if self.jac.local_from is not None
                else self.jac.pos_volume[self._local_elems]
            ),
            pos_basal=(
                self.jac.pos_basal
                if self.jac.local_from is not None
                else self.jac.pos_basal[keep_basal]
            ),
            constraint_diag_pos=_constraint_diagonals(self.jac, grid, own_dof=own_dof),
        )
        # Compiled callables with the state as traced arguments: a new model state re-enters the
        # same executable, no retrace. Closed over the local grid, so a rank's kernels are vmapped
        # over its own element set only.
        #
        # The weights are traced arguments too, for the reason `assembly.elem_w`'s note states:
        # this context outlives a moved constraint set or front, and the capacity weights live on
        # `lgrid`, so on the padded path they would freeze at the first state while `coords` and
        # `fields` stayed current. `None` keeps the unpadded path graph-identical.
        #
        # The sideset travels too: `ew`/`nc`/`lw` were traced arguments, and the sideset's node map
        # derived inside the graph would make `rebind` rebuild this callable and the next residual
        # pay a full XLA recompile. Passing it means a rebind touches no compiled code at all.
        #
        # The QP geometry is a per-state argument, computed once per installed state and consumed by
        # both callables. `coords` are fixed for a whole Newton solve while these two run more than
        # once per Newton step, so rebuilding the geometry per call would recompute a quantity that
        # changes once per state many times per solve. It stays an argument rather than a closure
        # for the same reason `ew`/`nc`/`lw`/`ln` did: a closed-over array freezes at the first
        # state under a fixed capacity, where the pattern no longer moves and `ctx_key` no longer
        # changes.
        _phase("local_pattern_rebase")
        self._bind_kernels(lgrid)
        #: The retained linearization state: `(mu, dmu/dA, dmu/deps, dmu/dk)` per local element per
        #: QP at the last derivative fill's (u*, θ), consumed by the sweep; None until a derivative
        #: fill, cleared by any install and by any SNES fill (a different iterate)
        self.elem_state: "tuple | None" = None
        #: There is no second-order table: the retained HVP spelling forms ``dS`` in closed form
        #: from ``S`` inside its kernel (`assembly.state_tangent`), the geometry pullback's
        #: treatment one order up. A derivative is evaluated once at the state and passed in, never
        #: re-derived inside the kernel being differentiated, and at second order that needs no new
        #: construct, only the closed form.
        #:
        #: The per-state weights, defaulting to the construction grid's own so a caller that never
        #: supplies them behaves exactly as before.
        self.ew: "jax.Array | None" = None
        self.nc: "jax.Array | None" = None
        self.lw: "jax.Array | None" = None
        #: The sideset's node map for the local grid, host-computed, padded to a fixed capacity and
        #: passed as a traced argument so a front event never recompiles the residual; see
        #: `set_lateral`.
        self.lat_capacity = 0
        self.n_lateral_shapes = 0
        self.set_lateral(lgrid)
        self.loc_indptr = (indptr_new[rstart : rend + 1] - indptr_new[rstart]).astype(np.int32)
        self.loc_indices = indices_new[indptr_new[rstart] : indptr_new[rend]]
        # Positions composed with the column-major permutation (above), so the scatter writes
        # straight into PETSc's ordering, and rebased to the rank's own rows: the retained pattern,
        # the per-fill data array and the scatter all become local (~nnz/P per rank instead of nnz),
        # which is the memory a replicated CSR pattern would carry per rank. An entry on a row this
        # rank does not own maps to the local dump slot (`_local_nnz`), exactly the slot
        # `scatter_blocks` already discards; a Dirichlet/constraint diagonal outside the local range
        # is filtered (those index the post-slice array). At np = 1 the rebase subtracts 0 and
        # remaps only the full-frame dump slot, so the scatter's additions are identical term for
        # term: bitwise by construction, and the banked entry-identity gates hold it.
        _start = int(indptr_new[rstart])
        _local_nnz = int(indptr_new[rend]) - _start

        def _rebase(p: "np.ndarray", inv: "np.ndarray" = inv) -> "np.ndarray":
            # `inv` bound at def time: the enclosing scope `del`s it below, and ruff (F821) rightly
            # refuses a closure over a deleted free variable.
            #
            # And the result is int32, which is where it came from. `jacobian._scatter_positions`
            # narrows `pos_volume` to int32 deliberately, with its own bound check, and `inv[p]`
            # takes `inv`'s dtype (int64) whatever `p`'s was, so without the cast this line would
            # silently widen it back, on an array whose values are bounded by `_local_nnz`, smaller
            # than the `nnz` the construction already checked. The decision is documented at one
            # site and would be undone at another, and nothing connects the two but this cast.
            p = np.asarray(inv[p])
            in_r = (p >= _start) & (p < _start + _local_nnz)
            out = np.where(in_r, p - _start, _local_nnz)
            if _local_nnz > np.iinfo(np.int32).max:
                raise ValueError(
                    f"local_nnz = {_local_nnz} exceeds int32; the rebased positions must "
                    "widen with `jacobian._scatter_positions`'s `pos_dtype`"
                )
            return out.astype(np.int32, copy=False)

        def _rebase_diag(p: "np.ndarray", *aligned: "np.ndarray", inv: "np.ndarray" = inv) -> tuple:
            p = np.asarray(inv[p])
            in_r = (p >= _start) & (p < _start + _local_nnz)
            return (p[in_r] - _start, *(np.asarray(a)[in_r] for a in aligned))

        _cdp = self.jac_local.constraint_diag_pos
        (_diri_local,) = _rebase_diag(self.jac_local.diri_diag_pos)
        self.jac_local = self.jac_local._replace(
            indptr=self.loc_indptr,
            indices=self.loc_indices,
            pos_volume=_rebase(self.jac_local.pos_volume),
            pos_basal=_rebase(self.jac_local.pos_basal),
            diri_diag_pos=_diri_local,
            constraint_diag_pos=None if _cdp is None else _rebase_diag(_cdp[0], _cdp[1]),
        )
        # Free the full-frame maps: nothing reads them after this point, and at many ranks they are
        # the difference between fitting and not. `self.jac` keeps its metadata (n_dofs, indptr) for
        # callers that share a prebuilt pattern across contexts; the O(nnz)/O(ne*144) arrays go.
        self._csr_map = None
        self._pos_inv = None
        del inv, indices_new
        # The rank-local pattern goes out before it is dropped. It rides exactly as `FOPermutation`
        # does: one copy per structure, held by `FOBackend`, handed to each context and never kept
        # by one. Stashed here rather than earlier because this is the last point at which
        # `self.jac` still carries the positions; the line below is what frees them.
        if self._pattern_built:
            self._pattern_out = self.jac
        self.jac = self.jac._replace(pos_volume=_RELEASED, pos_basal=_RELEASED)
        # The device-path scatter permutation is not held. The host path uses `np.add.at`, faster
        # and bitwise-equivalent, so a held permutation (`argsort`'s int64 output over
        # `ne*144 + nb*36` entries, resident for the whole run) would be read by nothing per fill.
        #
        # The capability needs no field: `scatter_blocks` builds the permutation itself when asked
        # for the sorted form (`sorted_segment=True, perm=None`), and the gate that keeps the two
        # forms in agreement calls `scatter_perm(jac)` directly. Holding it buys nothing that
        # building it does not.
        self._rows_local = rows_per[rank]
        self._cols_local = cols_per[rank]
        self._build_petsc_operator()

        self.fields: dict | None = None
        self.dv: "jax.Array | None" = None
        self.coords = jnp.asarray(grid.coords)
        self.geom: tuple | None = None
        _phase("tail")
        self.timings: dict[str, list] = {}
        self._rss_deltas: dict[str, int] = {}
        #: per phase, ``(resident_at_entry_mb, own_peak_mb)`` kept as the max over solves of their
        #: sum: the phase's own transient, order-independent. Never cleared per solve: the question
        #: it answers is what the run's peak is made of, and a peak does not add up.
        self.peaks: dict[str, tuple[float, float]] = {}
        self._rss_hwm: dict[str, float] = {}
        self.jac_state_key: tuple | None = None

    # ---- the lateral sideset is data, not structure -----------------------------
    # The grid fields a rebind is allowed to move. Everything else in this context (the CSR pattern,
    # the column permutation, the element ownership, the PETSc Mat/SNES/KSP) is built from `conn`,
    # the Dirichlet set and the coordinates, and none of them reads the lateral sideset:
    # `jacobian.py`'s module note states it outright ("the lateral term is u-independent and
    # contributes nothing").
    #
    # The structural fields: the positive list, checked on a rebind. Everything this context builds
    # once comes from these: `build_fo_jacobian` (conn, dirichlet_nodes/comps, node_constraint's
    # shape), `column_structure` (node_level/node_column), `element_ownership` (conn), and the
    # PETSc Mat's row layout. The fields deliberately absent are the per-state ones the context
    # tolerates moving because they travel as traced arguments rather than through the closure:
    # `coords`, `elem_weight`, `node_constraint`, the physics scalars.
    _STRUCTURAL = (
        "conn",
        "basal_elems",
        "dirichlet_nodes",
        "dirichlet_comps",
        "node_level",
        "node_column",
    )
    #: Checked by shape only. `node_gid0`'s values legitimately move state to state (the gid stride
    #: comes from the real columns, so the dynamic set shifts them), and the context reads nothing
    #: but its length (`column_structure`'s node count). The gid space is the adapter's, and the
    #: head recomputes the decode per state.
    _STRUCTURAL_BY_SHAPE = ("node_gid0", "coords")

    def served_send(
        self,
        cmd: str,
        meta: "dict | None" = None,
        arrays: "dict | None" = None,
        *,
        rows: tuple = (),
        keys: tuple = (),
        erows: tuple = (),
    ) -> None:
        """Broadcast ``cmd`` to the served workers when this rank drives one.

        A no-op everywhere else (np=1, a replicated np>1 world, a worker). Ticked as
        ``served_bcast``: the state scatter is on the critical path once per solve, so it is
        measured, not assumed small.

        ``rows`` names the node arrays that go to each rank as its cover's rows (`_served_covers`)
        rather than whole: every node a rank's kernels read, the cover's definition
        (`cover_node_rows`); an array that is not node-length goes whole. ``keys`` names those of
        them whose identity a worker reads (the store's root digest, the linear memo's): rank 0
        computes it on the whole array and it travels in the header, because a worker holding its
        cover cannot. ``erows`` names the element arrays (the dissipation's seeds) that go as each
        rank's incident elements (`_served_elems`), the only rows its kernels index them at; the two
        are named apart, never inferred from a length, since a mesh may have as many elements as
        nodes.

        Args:
            cmd: The command.
            meta: The command's header.
            arrays: The command's arrays.
            rows: The node arrays sent as each rank's cover rows.
            keys: The arrays a worker keys by identity.
            erows: The element arrays sent as each rank's incident elements.
        """
        from jaxmali.runtime.petsc import driving, send_command

        if not driving():
            return
        m: dict = {"ctx": self._served_id}
        if meta:
            m.update(meta)
        arrays = arrays or {}
        rowset: dict = {}
        if rows and self._served_covers is not None:
            n_nodes = self.n_dofs // 2
            for name in rows:
                a = arrays.get(name)
                if a is not None and np.ndim(a) >= 1 and int(np.shape(a)[0]) == n_nodes:
                    rowset[name] = self._served_covers
            if keys:
                m["_rk"] = {k: self.row_key(arrays[k]) for k in keys if k in rowset}
        if erows and self._served_elems is not None:
            el = []
            for name in erows:
                a = arrays.get(name)
                if a is not None and np.ndim(a) >= 1 and int(np.shape(a)[0]) == self.n_elems_full:
                    rowset[name] = self._served_elems
                    el.append(name)
            if el:
                m["_re"] = tuple(el)
        dt = send_command(cmd, m, arrays, rows=rowset or None)
        if getattr(self, "timings", None) is not None:
            self._tick("served_bcast", dt)
        else:
            self.build_timings["served_bcast"] = self.build_timings.get("served_bcast", 0.0) + dt

    # ---- the identities of arrays a worker holds by its cover ------------------
    # how many (array, digest, sha256) entries a worker keeps: the arrays of its last few commands,
    # held by reference so an id is never recycled under a live entry
    _ROW_KEYS_KEPT = 8

    def note_row_key(self, a: "np.ndarray", key: tuple) -> None:
        """Hold rank 0's identity of an array on a worker.

        A worker: hold ``(a, digest16, sha256)`` for ``a`` — rank 0's identity of the
        whole array (`served_send`'s ``keys``), which `u_digest` / `_sha_bytes` return.

        Args:
            a: The array.
            key: Rank 0's ``(digest16, sha256)``.
        """
        self.row_keys[id(a)] = (a, key[0], key[1])
        while len(self.row_keys) > self._ROW_KEYS_KEPT:
            del self.row_keys[next(iter(self.row_keys))]

    @staticmethod
    def row_key(a: "np.ndarray") -> tuple:
        """An array's digest and sha256 on rank 0.

        Rank 0: ``a``'s ``(digest16, sha256)`` on its whole float64 bytes — the same two
        `u_digest` and `_sha_bytes` compute there, so a worker keys as rank 0 does.

        Args:
            a: The array.

        Returns:
            ``(digest16, sha256)``.
        """
        sha = hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).digest()
        return sha.hex()[:16], sha

    def held_key(self, a: "np.ndarray") -> tuple | None:
        """A served worker's held identity for ``a``.

        A served worker's held identity for ``a`` (None elsewhere, or for an array no command
        carried keys for): rank 0 always hashes its own bytes.

        Args:
            a: The array.

        Returns:
            ``(digest16, sha256)``, or None.
        """
        if not self.row_keys:
            return None
        rk = self.row_keys.get(id(a))
        return rk if rk is not None and rk[0] is a else None

    def _sha_bytes(self, a: "np.ndarray") -> bytes:
        """The sha256 of ``a``'s float64 bytes.

        Rank 0's for an array a worker holds by its cover (`note_row_key`), its own otherwise.

        Args:
            a: The array.

        Returns:
            The sha256.
        """
        rk = self.held_key(a)
        if rk is not None:
            return rk[2]
        return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float64).tobytes()).digest()

    def receive_rows(self, arrays: dict, keys: dict, elems: tuple = ()) -> dict:
        """Each row part of a command as the whole array a kernel indexes.

        A worker: each `RowsPart` of a command as the whole array a kernel indexes (its cover's
        rows exact, the bytes rank 0 sent, every other row NaN for a float array, zero otherwise, so
        a kernel that reached outside the cover would say so), with rank 0's identity held for it
        where the command carried one. The arrays named in ``elems`` came as this rank's incident
        elements (`served_send`'s ``erows``).

        Args:
            arrays: The command's arrays.
            keys: The arrays a worker keys by identity.
            elems: The arrays sent as this rank's incident elements.

        Returns:
            The arrays, whole.
        """
        from jaxmali.runtime.petsc import RowsPart

        nodes = self.cover_node_rows()
        out = {}
        for name, a in arrays.items():
            if not isinstance(a, RowsPart):
                out[name] = a
                continue
            if self._cover_global is not None and name not in elems:
                # a compact worker: the cover's rows in cover order are the node array it holds
                full = np.ascontiguousarray(a.rows)
            else:
                fill = np.nan if np.issubdtype(a.dtype, np.floating) else 0
                full = np.full(a.shape, fill, dtype=a.dtype)
                full[np.asarray(self._local_elems) if name in elems else nodes] = a.rows
            if name in keys:
                self.note_row_key(full, keys[name])
            out[name] = full
        return out

    def _fp(self, a: "np.ndarray") -> tuple:
        """`_fingerprint` on the rows this rank holds exactly.

        The whole array, or a served worker's cover dofs (its other rows are NaN by construction).

        Args:
            a: The array.

        Returns:
            The fingerprint.
        """
        from jaxmali.runtime.petsc import serving

        if not serving():
            return _fingerprint(a)
        nodes = self.cover_node_rows()
        return _fingerprint(np.asarray(a).reshape(-1, 2)[nodes])

    def residual_norm(self, u: np.ndarray) -> float:
        """The scaled residual norm at the installed state, as one served command.

        ``‖F(u; the installed state)‖₂/√n``: `residual` (local) then `f_norm_scaled` (a PETSc
        norm, collective), as one served command: each rank evaluates its own local rows, so a
        worker cannot be handed rank 0's array; it has to evaluate at the same ``u``.

        Args:
            u: The velocity per node and component.

        Returns:
            ``‖F‖₂/√n``.
        """
        self.served_send("residual_norm", arrays={"u": np.asarray(u)}, rows=("u",))
        return self.f_norm_scaled(self.residual(u))

    def rebind(self, grid: FOGrid, *, pat_key: "bytes | None" = None) -> None:
        """Re-point this context at a grid whose structure is unchanged.

        The per-state data may all have moved: the capacity weights, the constraint set, the
        coordinates, the lateral set.

        Why this exists: under a fixed capacity the connectivity and the Dirichlet set never move,
        so a context keyed on the lateral set would be thrown away at every calving-front event,
        though its expensive half (the CSR pattern build above all) does not depend on the thing
        that moved, and the margin set moves at nearly every step.

        The constraint set is data too. A retained context that stalled across a one-cell move
        (Newton crawling while the KSP converged in a few iterations) is the signature of a wrong
        direction, not a stale preconditioner, and the direction was wrong because the Jacobian's
        input blend read the closed-over grid's constraint set. With that call site passing the live
        set, the retained context converges with Newton/KSP identical to a fresh one, solve for
        solve, so a rebuild keyed on the constraint set would protect against a kernel defect, not a
        property of the operator.

        What is rebuilt: the local grid (element-restricted), the lateral keep map and the padded
        sideset map. What is not: the pattern, the permutation, the ownership, the PETSc objects and
        the three compiled kernels; every per-state quantity reaches them as a traced argument.

        The caller owns the invariant and it is checked here, not trusted: a grid differing in a
        structural field is a pattern change and must build a new context.

        ``pat_key`` is the head's pattern digest (`FOBackend.pattern_key`, sha256 of ``conn`` +
        ``dirichlet_nodes``); in a served world it travels with the non-structural fields to the
        workers, whose held structure must match it: a worker rebinding rank 0's data onto a
        different structure raises there rather than assembling garbage. Computed here when the
        caller has none.

        Args:
            grid: The FO grid.
            pat_key: The head's pattern digest.

        Raises:
            ValueError: If the grid's structure is not the context's.
        """
        from jaxmali.runtime.petsc import driving

        if driving():
            import hashlib

            if pat_key is None:
                pat_key = hashlib.sha256(
                    np.asarray(grid.conn).tobytes() + np.asarray(grid.dirichlet_nodes).tobytes()
                ).digest()
            _, ga = grid_payload(grid)
            ga = {
                k: v
                for k, v in ga.items()
                if k[5:] not in self._STRUCTURAL and k[5:] not in ("node_gid0",)
            }
            # the node arrays as each rank's cover rows and the element weight as its elements:
            # `rebind_from_payload` reads them at exactly those rows
            self.served_send(
                "rebind",
                {"pat_key": pat_key},
                ga,
                rows=("grid.coords", "grid.node_real", "grid.node_constraint"),
                erows=("grid.elem_weight",),
            )
        elif pat_key is not None:
            if self._structure_key != pat_key:
                raise ValueError(
                    "rebind: this context's structure does not match the pattern key it "
                    "was handed — a served worker is being rebound onto rank 0's data for "
                    "a DIFFERENT structure"
                )
        for name in self._STRUCTURAL:
            a, b = getattr(self.grid, name), getattr(grid, name)
            if a is None or b is None:
                same = a is None and b is None
            elif isinstance(a, tuple):
                same = a == b
            else:
                a_, b_ = np.asarray(a), np.asarray(b)
                same = a_.shape == b_.shape and bool(np.array_equal(a_, b_))
            if not same:
                raise ValueError(
                    f"rebind: the STRUCTURAL field {name!r} moved — this "
                    "context may only be re-pointed at a grid whose structure is "
                    "unchanged. A pattern, permutation, ownership or PETSc-layout "
                    "input has moved and owes a new context"
                )
        for name in self._STRUCTURAL_BY_SHAPE:
            sa = np.asarray(getattr(self.grid, name)).shape
            sb = np.asarray(getattr(grid, name)).shape
            if sa != sb:
                raise ValueError(
                    f"rebind: {name!r} changed shape {sa} -> {sb}, so the node "
                    "space moved — that is a structure change and owes a new context"
                )
        self.grid = grid
        lgrid, _lf, keep_basal, keep_lat = _subset_elements(grid, {}, self._local_elems)
        assert np.array_equal(keep_basal, self._keep_basal), (
            "rebind: the basal keep map moved on a data-only change"
        )
        self.local_grid = lgrid
        self._keep_lateral = keep_lat
        self._full_lateral = (
            np.asarray(grid.lateral_elems),
            np.asarray(grid.lateral_sides),
        )
        # The compiled sweep survives a rebind on the traced-lateral path. On the variant (untraced)
        # path the sweep closes over the old local grid, with its `elem_weight`, `lateral_weight`
        # and `node_constraint` baked in as constants, so it is dropped there. On the default path
        # all three, the sideset (padded, with its validity and owned masks) and the Dirichlet
        # values reach the kernels as traced arguments (`_sweep_lat_arg`), and what the kernel reads
        # off its captured grid is structure, which this rebind has just asserted unchanged; the
        # executable is the same program at the new data. Gated: a kernel compiled at state A and
        # evaluated at B equals a fresh compile at B, bitwise
        # (`test_the_sweep_is_compiled_ONCE_across_states_whose_front_and_constraint_set_move`).
        if not (self.sweep_key is not None and self.sweep_key[2]):
            self.sweep_fn = None
            self.sweep_key = None
        # The residual callable is not rebuilt: the sideset reaches it as a traced argument, so only
        # the held map moves. That is the whole cost of a front event.
        self.set_lateral(lgrid)
        # `blocks_jit` is deliberately not rebuilt: `fo_jacobian_blocks` never reads the sideset,
        # so its closure over the previous local grid is bitwise correct, and rebuilding it would
        # pay the expensive Jacobian kernel's compile for nothing. The gate named above is what
        # keeps that true.
        #
        # A held per-state lateral weight was restricted through the old keep map; drop it so the
        # next `install_weights` re-restricts, and fall back to the construction grid's own in the
        # meantime (the same convention `__init__` sets).
        self.lw = None
        # A new state's weights re-install through the identity key; the old
        # objects are not this grid's.
        self._install_key = None

    def _bind_kernels(self, lgrid: FOGrid) -> None:
        """The compiled callables the SNES and the derivative fill run, closed over ``lgrid``.

        The compiled callables the SNES and the derivative fill run, closed over ``lgrid`` (the
        construction grid's local subset). One method so a served worker that renumbers its node
        space to its cover (`_compact_to_cover`) binds the same closures over the compact grid;
        every per-state quantity reaches them as a traced argument, so what a kernel reads off
        ``lgrid`` is structure.

        Args:
            lgrid: The local grid.
        """
        self.geom_jit = jax.jit(lambda xyz: fo_qp_geometry(lgrid, xyz))
        self.residual_jit = jax.jit(
            lambda uu, fields, dv, xyz, ew, nc, lw, ln, lv, geom: fo_residual(
                uu,
                lgrid,
                fields,
                dirichlet_values=dv,
                coords=xyz,
                elem_weight=ew,
                node_constraint=nc,
                lateral_weight=lw,
                lateral_nodes=ln,
                lateral_valid=lv,
                geometry=geom,
            )
        )
        self.blocks_jit = jax.jit(
            lambda uu, fields, dv, xyz, ew, nc, geom: fo_jacobian_blocks(
                uu,
                lgrid,
                fields,
                dirichlet_values=dv,
                coords=xyz,
                elem_weight=ew,
                node_constraint=nc,
                geometry=geom,
            )
        )
        # The derivative fill: one element pass returning the operator, the residual and the
        # retained linearization state S. `adopt(jacobian_key=)` takes the IFT premise check's F(u*)
        # from it, the transpose its J, and the sweep consumes S instead of re-deriving it. A
        # separate executable, never the SNES's: `blocks_jit` and `residual_jit` keep the
        # forward's graphs and every digest of them.
        self.fill_jit = jax.jit(
            lambda uu, fields, dv, xyz, ew, nc, lw, ln, lv, geom: fo_jacobian_blocks(
                uu,
                lgrid,
                fields,
                dirichlet_values=dv,
                coords=xyz,
                elem_weight=ew,
                node_constraint=nc,
                geometry=geom,
                with_state=True,
                lateral_weight=lw,
                lateral_nodes=ln,
                lateral_valid=lv,
            )
        )
        #: The S-only kernel: the retained state without the Jacobian beside it, for a restored J.
        #: Keyed on the same local grid. It takes the fill's Dirichlet blend inputs (`dv`, `nc`):
        #: the element body reads `u` after `apply_dirichlet`, and a kernel fed the raw `u` differs
        #: on every constrained element at O(1), not in the last bit.
        self.state_jit = jax.jit(
            lambda uu, fields, dv, xyz, nc, geom: fo_jacobian_blocks(
                uu,
                lgrid,
                fields,
                dirichlet_values=dv,
                coords=xyz,
                node_constraint=nc,
                geometry=geom,
                with_state=True,
                state_only=True,
            )
        )
        #: The grid the kernels closed over: the construction grid's local subset, held by name
        #: because `rebind` re-points `local_grid` at every later state while the three executables
        #: above keep reading this one. Everything per-state reaches them as a traced argument; what
        #: a kernel reads off this object is structure, and the gate that keeps it so evaluates a
        #: re-entered kernel against a fresh trace bitwise
        #: (`test_the_jacobian_blends_the_input_velocity_with_the_LIVE_constraint_set`).
        self.closure_grid = lgrid

    def release_full_grid(self) -> None:
        """A served worker drops the full-mesh grid after construction.

        Everything a worker does after `build` runs on its local grid: the residual and Jacobian
        kernels closed over it, the Dirichlet application reads node arrays the local grid shares
        with the full one, the heating export subsets the owned elements, and a rebind restricts the
        per-state arrays rank 0 sends through the maps the construction stored
        (`rebind_from_payload`). What the full grid still answered (the element count, the structure
        key) is held as two scalars. The full `conn`, the full `elem_weight`, `basal_elems` and
        lateral set, the context's own full-frame `indptr`/`indices` and the full-length
        `temperature_el` go with it. Rank 0 is untouched: the head holds the grid and the context's
        reference costs nothing there.
        """
        from jaxmali.runtime.petsc import serving

        self.grid = None
        self.jac = self.jac._replace(indptr=_RELEASED, indices=_RELEASED)
        self._temperature_el_full = None
        if serving():
            self._compact_to_cover()

    def _compact_to_cover(self) -> None:
        """Renumber a served worker's node space to its cover.

        The compact worker: a served worker's node space is renumbered to its cover
        (`cover_node_rows`, ascending, so a node's compact id is its position there). Its grid's
        `conn` and node arrays, the Dirichlet rows its cover holds, the installed state, the owned
        rows, the dof map (`o2n` on the cover's dofs) and the constraint diagonals' dofs move to
        that frame, and the kernels are bound again over the compact grid. Without it a worker holds
        every node array at the mesh's length, most of what it retains, though its kernels read its
        cover alone.

        Why it is motion: no element moves (the local elements, their order and every
        element-indexed array are untouched), each element gathers the same node values through its
        renumbered `conn`, and each node's scatter-add receives the same terms in the same element
        order; only the labels of the nodes the rank holds change and the nodes it does not hold are
        absent. Node-length outputs a reduction needs are sent by rows at the reduction
        (`_reduce_node_rows`), +0.0 outside the cover as the full-length scatter leaves them. Rank
        0, the replicated world and np = 1 never call this.

        Raises:
            RuntimeError: If an element or an owned row lies outside the cover.
        """
        import dataclasses

        cn = np.asarray(self.cover_node_rows(), dtype=np.int64)
        n_full = self.n_dofs // 2
        lg = self.local_grid
        conn = np.asarray(lg.conn)
        loc = np.searchsorted(cn, conn)
        if not np.array_equal(cn[np.minimum(loc, cn.size - 1)], conn):
            raise RuntimeError(
                "_compact_to_cover: an element of this rank reaches outside its cover"
            )
        dn = np.asarray(lg.dirichlet_nodes, dtype=np.int64)
        pos = np.minimum(np.searchsorted(cn, dn), cn.size - 1)
        keep = cn[pos] == dn

        def take(a: "np.ndarray | None") -> "np.ndarray | None":
            return None if a is None else np.asarray(a)[cn]

        self.local_grid = dataclasses.replace(
            lg,
            coords=take(lg.coords),
            conn=loc.astype(conn.dtype),
            node_gid0=take(lg.node_gid0),
            dirichlet_nodes=pos[keep].astype(dn.dtype),
            node_real=take(lg.node_real),
            node_level=take(lg.node_level),
            node_column=take(lg.node_column),
            node_constraint=take(lg.node_constraint),
        )
        self._dn_keep = keep
        # the cover's dofs in the mesh's numbering, two a node, in compact order
        cd = (cn[:, None] * 2 + np.arange(2)).reshape(-1)
        own = np.searchsorted(cd, np.asarray(self._own_dofs))
        if not np.array_equal(cd[np.minimum(own, cd.size - 1)], np.asarray(self._own_dofs)):
            raise RuntimeError("_compact_to_cover: a row this rank owns lies outside its cover")
        self._own_dofs = own
        self.o2n = np.asarray(self.o2n)[cd]
        self.n2o = None
        cdp = self.jac_local.constraint_diag_pos
        if cdp is not None:
            self.jac_local = self.jac_local._replace(
                constraint_diag_pos=(cdp[0], np.searchsorted(cd, np.asarray(cdp[1])))
            )
        # the pattern's restriction key (`FOJacobian.local_from`: the owned-node mask, the
        # elements, the basal selection), read at construction alone — its node mask in the
        # cover's frame, so it still says "restricted" and holds no mesh-length array
        # (the context's own pattern and its rebased copy, `jac_local`, each carry it)
        for name in ("jac", "jac_local"):
            j = getattr(self, name)
            lf = j.local_from
            if lf is not None:
                setattr(self, name, j._replace(local_from=(np.asarray(lf[0])[cn], lf[1], lf[2])))
        if self.coords is not None:
            self.coords = jnp.asarray(np.asarray(self.coords)[cn])
        if self.nc is not None:
            self.nc = jnp.asarray(np.asarray(self.nc)[cn])
        if self.dv is not None:
            self.dv = jnp.asarray(np.asarray(self.dv)[keep])
        if self.fields is not None:
            self.fields = {
                k: v if k == "temperature_el" else jnp.asarray(np.asarray(v)[cn])
                for k, v in self.fields.items()
            }
        self._f_at = None
        self.lam_stash = None
        self.last_residual: "np.ndarray | None" = None
        self._cover_global = cn
        self.cover_nodes = np.arange(cn.size, dtype=np.int64)
        if self._cover_sct is not None:
            raise RuntimeError("_compact_to_cover: the cover gather was made in the mesh's frame")
        assert n_full >= cn.size
        self._bind_kernels(self.local_grid)
        self.set_lateral(self.local_grid)

    def _reduce_node_rows(self, flat: list, node: tuple) -> list:
        """Reduce node-length arrays sent as this rank's cover rows.

        `reduce_add` with the node-length arrays at positions ``node`` sent as this rank's cover
        rows in a served world: a compact worker's are its cover rows already, rank 0's are its full
        arrays read at its cover; every kernel here walks the rank's incident elements, so a node
        outside the cover is +0.0, the value the dense sum adds there. The transfer is the covers'
        total instead of ``size`` times the mesh, and the sum is the dense one bit for bit
        (`reduce_add`'s by-rows rule). Anywhere else (np = 1, a replicated world) the dense call.

        Args:
            flat: The arrays summed.
            node: The positions of the node-length ones.

        Returns:
            The sums.
        """
        from jaxmali.runtime.petsc import driving, reduce_add, serving

        if not node or not (driving() or serving()):
            return reduce_add(flat)
        n_full = self.n_dofs // 2
        cg = self._cover_global
        arrs: list = []
        rows: list = []
        shapes: list = []
        for i, a in enumerate(flat):
            a = np.asarray(a)
            if i not in node:
                arrs.append(a)
                rows.append(None)
                shapes.append(a.shape)
                continue
            cover = cg if cg is not None else self.cover_node_rows()
            arrs.append(a if cg is not None else a[cover])
            rows.append(cover)
            shapes.append((n_full,) + a.shape[1:])
        return reduce_add(arrs, rows=rows, shapes=shapes)

    def nodes_whole(self, a: "np.ndarray | None") -> "np.ndarray | None":
        """A compact worker's cover-length node array at the mesh's length, NaN outside the cover.

        For a kernel that walks a full-frame grid a command carried (the heating export's general
        path), the cover-rows layout. Anything else as it is.

        Args:
            a: The array.

        Returns:
            The array at the mesh's length.
        """
        cg = self._cover_global
        if a is None or cg is None or int(np.shape(a)[0]) != cg.size:
            return a
        a = np.asarray(a)
        fill = np.nan if np.issubdtype(a.dtype, np.floating) else 0
        out = np.full((self.n_dofs // 2,) + a.shape[1:], fill, dtype=a.dtype)
        out[cg] = a
        return out

    def _compact_nodes(self, a: "np.ndarray | None") -> object:
        """A mesh-length node array at this compact worker's cover rows.

        A mesh-length node array (a whole one a command carried) at this compact worker's cover
        rows; anything else as it is.

        Args:
            a: The array.

        Returns:
            The array at the cover's rows.
        """
        cg = self._cover_global
        if a is None or cg is None or int(np.shape(a)[0]) != self.n_dofs // 2:
            return a
        return np.asarray(a)[cg]

    def _compact_dv(self, dv: "np.ndarray | None") -> object:
        """The Dirichlet values at the rows this compact worker's cover holds.

        Dirichlet values aligned with the mesh's Dirichlet rows, at the rows this compact
        worker's cover holds (`_dn_keep`); anything else as it is.

        Args:
            dv: The Dirichlet values, or None.

        Returns:
            The values at the cover's rows.
        """
        k = self._dn_keep
        if dv is None or k is None or int(np.shape(dv)[0]) != k.size:
            return dv
        return np.asarray(dv)[k]

    def rebind_from_payload(self, arrays: dict, *, pat_key: bytes) -> None:
        """`rebind` for a worker that has released its full grid.

        The per-state arrays rank 0 sent (`coords`, `node_constraint`, `node_real` at full node
        length; `elem_weight` at full element length; the lateral set at its full length),
        restricted to this rank's cover exactly as `subset_elements` restricts them — the same `pos`
        map, the same `keep` order — so the local grid this produces is bitwise the one `rebind`
        produced from the full grid (`tests/petsc/test_fo_served.py` compares every output between
        the two shapes).

        Args:
            arrays: The command's arrays.
            pat_key: The head's pattern digest.

        Raises:
            ValueError: If the payload's structure is not the context's.
        """
        import dataclasses

        if pat_key != self._structure_key:
            raise ValueError(
                "rebind: this context's structure does not match the pattern key it "
                "was handed — a served worker is being rebound onto rank 0's data for "
                "a DIFFERENT structure"
            )
        f = {k[5:]: v for k, v in arrays.items() if k.startswith("grid.")}
        lg = self.local_grid
        keep = self._local_elems
        pos = np.full(self.n_elems_full, -1, dtype=np.int64)
        pos[keep] = np.arange(keep.size)
        le = np.asarray(f["lateral_elems"], dtype=np.int64)
        keep_lat = np.flatnonzero(pos[le] >= 0)
        ew = f.get("elem_weight", None)
        lw = f.get("lateral_weight", None)
        lgrid = dataclasses.replace(
            lg,
            # whole node arrays at a compact worker's cover rows
            coords=self._compact_nodes(f.get("coords", lg.coords)),
            node_real=self._compact_nodes(f.get("node_real", lg.node_real)),
            node_constraint=self._compact_nodes(f.get("node_constraint", lg.node_constraint)),
            elem_weight=lg.elem_weight if ew is None else np.asarray(ew)[keep],
            lateral_elems=pos[le[keep_lat]],
            lateral_sides=np.asarray(f["lateral_sides"])[keep_lat],
            lateral_weight=lg.lateral_weight if lw is None else np.asarray(lw)[keep_lat],
        )
        self.local_grid = lgrid
        self._keep_lateral = keep_lat
        self._full_lateral = (le, np.asarray(f["lateral_sides"]))
        # The compiled sweep survives a rebind on the traced-lateral path. On the variant (untraced)
        # path the sweep closes over the old local grid, with its `elem_weight`, `lateral_weight`
        # and `node_constraint` baked in as constants, so it is dropped there. On the default path
        # all three, the sideset (padded, with its validity and owned masks) and the Dirichlet
        # values reach the kernels as traced arguments (`_sweep_lat_arg`), and what the kernel reads
        # off its captured grid is structure, which this rebind has just asserted unchanged; the
        # executable is the same program at the new data. Gated: a kernel compiled at state A and
        # evaluated at B equals a fresh compile at B, bitwise
        # (`test_the_sweep_is_compiled_ONCE_across_states_whose_front_and_constraint_set_move`).
        if not (self.sweep_key is not None and self.sweep_key[2]):
            self.sweep_fn = None
            self.sweep_key = None
        self.set_lateral(lgrid)
        self.lw = None
        self._install_key = None

    # ---- the lateral set has a fixed capacity ----------------------------------
    # The sideset travels as a traced argument, so a front event never rebuilds the residual's
    # closure, but `jax.jit` keys its executable on the argument shapes, and the sideset's shape is
    # its size. The margin moves on nearly every step, so every front event would still re-trace the
    # residual. The capacity answer applies on this axis too: pad the map to a capacity and mark the
    # padding invalid. A padded row gathers node 0 (finite) and scatters to segment `n_nodes`, which
    # `segment_sum` drops: no weight, no arithmetic on a real row, so the real rows' reduction is
    # term-for-term the unpadded one (gated bitwise). The capacity is the next power of two, so the
    # executable is re-traced only when the local sideset outgrows it, which is counted
    # (`n_lateral_shapes`).
    def set_lateral(self, lgrid: FOGrid) -> None:
        """Install the lateral sideset, padded to the context's capacity.

        Args:
            lgrid: The local grid.
        """
        ln = _fo_lateral_nodes(lgrid)
        n = int(ln.shape[0])
        cap = self.lat_capacity
        if n > cap:
            cap = 1 << int(n - 1).bit_length() if n > 1 else n
            self.lat_capacity = cap
            self.n_lateral_shapes += 1
        padded = np.zeros((cap, 4), dtype=np.int64)
        padded[:n] = ln
        valid = np.zeros(cap, dtype=bool)
        valid[:n] = True
        self.lat_nodes = jnp.asarray(padded)
        self.lat_valid = jnp.asarray(valid)
        # The default weight is the local grid's own, padded. A caller that supplies no weights
        # would otherwise fall through to `fo_residual`'s closure fallback
        # (`_lateral_w(grid, None)`), which is the construction grid's unpadded array: wrong in
        # shape against the padded map, and wrong in value after a rebind (it was the old grid's).
        lw = lgrid.lateral_weight
        self.lw_default = None if lw is None else self._pad_lateral_weight(np.asarray(lw))

    def _pad_lateral_weight(self, lw: np.ndarray) -> jax.Array:
        out = np.zeros(self.lat_capacity, dtype=np.float64)
        out[: lw.shape[0]] = lw
        return jnp.asarray(out)

    def repad_lateral(self) -> None:
        """The served sideset at the context's capacity.

        A held binding carries its sideset padded to the capacity at its build (`set_lateral`), and
        the capacity only grows, so a state held before a later state's sideset outgrew it would be
        served with a map, a validity mask and a lateral weight shorter than the owned mask
        `_sweep_lat_arg` pads to the capacity now, and a worker's product would fail on the shape.
        Padding is exact on every real row (a padded row gathers node 0 and scatters to segment
        `n_nodes`, which `segment_sum` drops), so the held arrays are re-padded to the current
        capacity here; at equal capacities this is the identity and every serve before it is
        unchanged.

        Raises:
            RuntimeError: If the held sideset exceeds the capacity.
        """
        if self.lat_nodes is None:
            return
        cap = int(self.lat_capacity)
        n = int(self.lat_nodes.shape[0])
        if n > cap:
            raise RuntimeError(f"a held sideset of {n} rows exceeds the capacity {cap}")
        if n < cap:
            nodes = np.zeros((cap,) + tuple(self.lat_nodes.shape[1:]), dtype=np.int64)
            nodes[:n] = np.asarray(self.lat_nodes)
            valid = np.zeros(cap, dtype=bool)
            valid[:n] = np.asarray(self.lat_valid)
            self.lat_nodes, self.lat_valid = jnp.asarray(nodes), jnp.asarray(valid)
        for name in ("lw_default", "lw"):
            a = getattr(self, name)
            if a is not None and int(a.shape[0]) < cap:
                setattr(self, name, self._pad_lateral_weight(np.asarray(a)))

    def _setup_semicoarsen_mg(
        self,
        pc: "PETSc.PC",
        comm: "PETSc.Comm",
        *,
        prefix: "str | None" = None,
        extra: "dict | None" = None,
    ) -> None:
        """The forward preconditioner, in the column-major frame: 2-level PCMG.

        The prolongation injects one dof pair per column constantly along the line (trivial in this
        ordering: coarse dof = 2·(d // 2n_if) + parity), the line smoother on the fine level
        (vpbjacobi over the per-column variable blocks inside 4 GMRES iterations: MueLu's banded
        line Gauss-Seidel has no PETSc built-in, and this form gives rank-flat Krylov counts), and
        GAMG on the collapsed 2D operator (the cell that scales to a continental mesh; a redundant
        coarse LU does not) wrapped in a few GMRES iterations for the near-singular soft-mode
        coarse.

        The coarse operator is ours, not PCMG's ``galerkin``: the collapsed 2D problem carries the
        same near-null rigid family as the 3D one (on the one-pin shelf: 1 exact null mode + 2 at
        λ/λmax = 6.8e-6, then a 14× gap), and GAMG needs that family declared. Attached as
        ``MatSetNearNullSpace`` on a coarse operator we build ourselves (PtAP per Jacobian, not
        lagged) because the attachment must precede ``PCSetUp``: PCMG's galerkin operator does not
        exist until then, and attaching afterwards is silently a no-op (the shelf's count does not
        move). Declared, the shelf converges as with an exact coarse LU, and on fixtures without the
        soft modes GAMG matches the coarse LU.

        Args:
            pc: The PC.
            comm: The communicator.
            prefix: The options prefix, or None.
            extra: Further options, or None.
        """
        if prefix is None:
            # the SNES's PC: P is built here, once per operator build; a second MG PC on the same
            # operator (the derivative path's) reuses it
            n = self.n_dofs
            n_if, n_cols = self.n_if, self.n_cols
            rstart, rend = self.rstart, self.rend
            # P in the permuted frame: new fine dof d -> coarse 2·(d//(2 n_if)) + d%2.
            d = np.arange(rstart, rend)
            pj = (2 * (d // (2 * n_if)) + (d % 2)).astype(np.int32)
            pi = np.arange(rend - rstart + 1, dtype=np.int32)
            cols_local = (rend - rstart) // (2 * n_if)
            self._p_mat = self.petsc.Mat().createAIJ(
                ((rend - rstart, n), (2 * cols_local, 2 * n_cols)),
                csr=(pi, pj, np.ones(rend - rstart)),
                comm=comm,
            )
        pc.setType("mg")
        pc.setMGLevels(2)
        pc.setMGInterpolation(1, self._p_mat)
        from jaxmali.runtime.petsc import set_scoped_options

        keys = set_scoped_options(
            self._prefix if prefix is None else prefix,
            {
                # 'none': the coarse operator is built in form_jacobian so its near-null space is
                # attached before PCSetUp.
                "pc_mg_galerkin": "none",
                "mg_levels_1_ksp_type": "gmres",
                "mg_levels_1_ksp_max_it": 4,
                "mg_levels_1_pc_type": "vpbjacobi",
                "mg_coarse_ksp_type": "gmres",
                "mg_coarse_ksp_max_it": 50,
                "mg_coarse_pc_type": "gamg",
                # Drop explicit zeros from GAMG's aggregation graph. A capacity-constrained row must
                # keep its full stencil as explicit zeros (under the ramp those entries are
                # nonzero), and GAMG's default (threshold -1, keep all edges) aggregates that wider
                # graph, so a padded problem takes more Krylov iterations than its culled twin. The
                # drop test is a strict inequality, so 0.0 removes only exactly-zero edges: at the
                # hard limit that is the culled graph, and under the ramp fractional entries
                # survive. Restores the derived property ksp_padded <= ksp_culled (padded = culled +
                # identity block).
                "mg_coarse_pc_gamg_threshold": 0.0,
                # ---- right preconditioning is not the default, by measurement ----------------
                # With `"ksp_pc_side": "right"` in this block,
                # `test_fo_solve_matches_albany`[dome2km] and
                # `test_backend_u_edge_matches_mali_output`[shelf_carved] both raise SNES reason -3
                # (DIVERGED_MAX_IT) where they converge on the default, and
                # `test_backend_conformance`'s adjoint-vs-FD row misses its band.
                #
                # So the A/B is fixture-dependent, which is the finding. On a stalled state of a
                # long continental run right preconditioning is strictly better on every axis (it
                # converges where the default stalls, with fewer Newton and Krylov iterations), and
                # the run does not complete without it; on the small staged fixtures it is strictly
                # worse. A default that breaks the staged suite is not a default, and an option that
                # rescues the long run is not optional, so it stays a declared run-time option: a
                # case's `petsc.jaxmali` carries it.
                #
                # What would change the decision: a mechanism for the dome/shelf divergence, which
                # would take an SNES-level A/B on those two fixtures.
                **(extra or {}),
            },
        )
        from jaxmali.runtime.petsc import event_log_active

        if event_log_active():
            # PCMG's per-level events, for the attribution only: it registers events and a log stage
            # and changes no arithmetic
            keys += set_scoped_options(
                self._prefix if prefix is None else prefix, {"pc_mg_log": ""}
            )
        if prefix is not None:
            self._opt_keys_mg += keys
            return
        self._opt_keys_mg: list[str] = keys
        self._coarse: "PETSc.Mat | None" = None
        self._coarse_nns = self._coarse_near_nullspace(comm)

    def _coarse_near_nullspace(self, comm: "PETSc.Comm") -> "PETSc.NullSpace":
        """The collapsed 2D problem's rigid family.

        The collapsed 2D problem's rigid family (2 translations + the rotation) on 2 dofs per
        column, from the columns' own (x, y).

        Args:
            comm: The communicator.

        Returns:
            The null space.
        """
        nc = 2 * self.n_cols
        rb = np.zeros((3, nc))
        rb[0, 0::2] = 1.0
        rb[1, 1::2] = 1.0
        rb[2, 0::2] = -(self._col_xy[:, 1] - self._col_xy[:, 1].mean())
        rb[2, 1::2] = self._col_xy[:, 0] - self._col_xy[:, 0].mean()
        q = np.linalg.qr(rb.T)[0]
        c0 = 2 * (self.rstart // self.line_dofs)
        c1 = c0 + 2 * ((self.rend - self.rstart) // self.line_dofs)
        vecs = []
        for k in range(3):
            v = self.petsc.Vec().createMPI((c1 - c0, nc), comm=comm)
            v.setArray(q[c0:c1, k])
            vecs.append(v)
        return self.petsc.NullSpace().create(vectors=vecs, comm=comm)

    # -- SNES callbacks (state comes from self.fields, set per solve) ------
    def _tick(self, phase: str, dt: float) -> None:
        acc = self.timings.setdefault(phase, [0.0, 0])
        acc[0] += dt
        acc[1] += 1

    # ---- the RSS twin of `_tick` ----------------------------------------------
    # A high-water mark read at the build's phase boundaries cannot say where per-step growth inside
    # the SNES comes from. This attributes the growth to the SNES phases the way `_tick` attributes
    # the time: `VmRSS` read before and after each Python-side phase, the delta accumulated per
    # solve, and the remainder (what moved while PETSc held the interpreter: KSP, PC, the line
    # search) reported as `other`. ~30 µs per read.
    #
    # ---- the own-peak twin of `_tick_from` ------------------------------------
    # `_rss_tick`'s `hwm_before` records the HWM a phase raised, which is order-dependent: `VmHWM`
    # is a monotone maximum, so it names the phase that reached the ceiling first, not the one that
    # needs the most, and cutting one phase's transient can move the process peak by nothing when
    # the next phase rises into the space. `_peak_from` resets the mark at every phase boundary, so
    # each phase's number is its own transient, and the operational model becomes
    # ``phase_peak = resident_at_entry + own_peak``, process peak = max over phases, which says what
    # cutting a phase would buy rather than what it happened to reach. The two are kept per phase as
    # a max over solves, never a sum: a peak does not add up.
    def _peak_from(self, phase: str, entry_kb: int | None) -> int | None:
        """Close a phase's peak measurement and open the next.

        Close ``phase``'s own-peak measurement and open the next one, returning
        the new entry mark — the same no-gap discipline `_tick_from` has.

        Args:
            phase: The phase.
            entry_kb: The resident set at the phase's entry [kB], or None.

        Returns:
            The next entry mark [kB], or None.
        """
        keep_peak(self.peaks, phase, phase_peak_close(entry_kb))
        return phase_peak_open()

    def _tick_from(self, phase: str, t_before: float) -> float:
        """:meth:`_tick` for a phase measured from a mark rather than a duration.

        Ticks ``now - t_before`` and returns ``now`` as the next mark, so a chain of phases cannot
        drop or double-count the gap between two of them.

        Args:
            phase: The phase.
            t_before: The mark.

        Returns:
            The next mark.
        """
        now = time.perf_counter()
        self._tick(phase, now - t_before)
        return now

    def _rss_tick(self, phase: str, kb_before: int, hwm_before: float = 0.0) -> None:
        self._rss_deltas[phase] = self._rss_deltas.get(phase, 0) + (vm_rss_kb() - kb_before)
        # The HWM raised inside each phase, as increments: `VmHWM` after the phase minus `VmHWM`
        # before it, summed per solve. A monotone mark read after every phase equals the solve's
        # final value and attributes nothing; the increments say which phase raised the peak, and
        # `hwm_mb_end − hwm_mb_start − Σ increments` is what PETSc-held time (KSP, PCSetUp) raised
        # it by.
        if hwm_before:
            self._rss_hwm[phase] = self._rss_hwm.get(phase, 0.0) + (vm_hwm_mb() - hwm_before)

    def _gathered_to_all(self, v: "PETSc.Vec") -> np.ndarray:
        """The whole vector on this rank, through the replicated world's to-all scatter.

        Args:
            v: The distributed vector.

        Returns:
            The full-length array, a read-only view of the scatter's target.

        Raises:
            RuntimeError: In a served world, which gathers to rank 0 and the covers, never to all.
        """
        if self._scatter is None or self._x_all is None:
            raise RuntimeError("a served world gathers to rank 0 and the covers, never to all")
        self._scatter.scatter(v, self._x_all, mode="forward")
        return self._x_all.getArray(readonly=True)

    def _full_x(self, xv: "PETSc.Vec") -> np.ndarray:
        # Ticked separately: this all-gathers the solution on every residual and every Jacobian, so
        # its volume does not fall with the rank count: it is both overhang inside s/Newton and a
        # strong-scaling ceiling. The `o2n` gather back to the canonical frame is counted with it,
        # since a caller cannot have one without the other.
        t0 = time.perf_counter()
        if self._scatter0 is not None:
            # A served world gathers each rank's cover, not the mesh: this rank's residual and
            # Jacobian kernels read the iterate at its cover's nodes alone (`cover_node_rows`), so
            # it receives those dofs and nothing else: the same bytes at every node a kernel reads;
            # NaN at every other node, so a kernel that reached outside its cover would say so.
            # Gathering the whole iterate to every rank would move np x the mesh per residual and
            # per Jacobian.
            out = self._cover_gather(xv)
            self._tick("scatter_toall", time.perf_counter() - t0)
            return out
        full_new = self._gathered_to_all(xv)
        out = full_new[self.o2n].reshape(-1, 2)  # back to the canonical frame
        self._tick("scatter_toall", time.perf_counter() - t0)
        return out

    def _cover_gather(self, v: "PETSc.Vec") -> np.ndarray:
        """A vector at this rank's cover, as the node array its kernels read.

        ``v`` (a vector in the iterate's layout) at this rank's cover, as the ``(n, 2)`` node
        array its kernels read: the cover's rows exact, every other row NaN, or, on a compact
        worker, the cover's rows alone, in cover order. Collective: every rank of the world makes it
        at the same point.

        Args:
            v: The vector.

        Returns:
            The node array.
        """
        sct, vec, dofs = self._cover_iterate()
        sct.scatter(v, vec, mode="forward")
        out = np.full(2 * self.n_nodes_held(), np.nan)
        out[dofs] = vec.getArray(readonly=True)
        return out.reshape(-1, 2)

    def _fold_nodes(self) -> "int | None":
        """The node count whose summation order the derivative kernels take.

        The mesh's on a compact worker, whose kernels are compiled at its cover's length and would
        otherwise sum in another order where XLA merges by length; None (the kernel's own length,
        which is the mesh's) everywhere else.

        Returns:
            The count, or None.
        """
        return None if getattr(self, "_cover_global", None) is None else self.n_dofs // 2

    def n_nodes_held(self) -> int:
        """How many nodes this rank's node arrays carry.

        The mesh's, or its cover's on a compact worker.

        Returns:
            The count.
        """
        cg = getattr(self, "_cover_global", None)
        return self.n_dofs // 2 if cg is None else int(cg.size)

    def _cover_iterate(self) -> tuple:
        """``(scatter, vector, dofs)`` of this rank's cover gather.

        ``dofs`` the cover's canonical dofs (two a node, ascending), the scatter taking them out of
        the distributed iterate (in PETSc's order, `o2n`) into a sequential vector of that length.
        Built at the first `_full_x`, which every rank reaches at the same point of the same SNES
        (the scatter's creation is collective); the cover is per structure (`cover_node_rows`), so a
        rebind keeps it.

        Returns:
            ``(scatter, vector, dofs)``.
        """
        if self._cover_sct is None:
            nodes = self.cover_node_rows()
            dofs = (nodes[:, None] * 2 + np.arange(2)).reshape(-1)
            idx = self.petsc.IS().createGeneral(
                np.asarray(self.o2n)[dofs].astype(self.petsc.IntType), comm=self.petsc.COMM_SELF
            )
            vec = self.petsc.Vec().createSeq(int(dofs.size), comm=self.petsc.COMM_SELF)
            self._cover_sct = self.petsc.Scatter().create(self.x, idx, vec, None)
            idx.destroy()
            self._cover_vec, self._cover_dofs = vec, dofs
        return self._cover_sct, self._cover_vec, self._cover_dofs

    def _same_iterate(self, a: np.ndarray, x: np.ndarray) -> bool:
        """Whether the vector a stash was taken at is ``x``.

        On the rows this rank's kernels read: the whole array in a replicated world, the cover's
        dofs in a served one, where ``x`` carries this rank's cover alone (`_full_x`).

        Args:
            a: The stash's vector.
            x: The iterate.

        Returns:
            Whether it is.
        """
        a = np.asarray(a)
        if a.shape != x.shape:
            return False
        if self._scatter0 is None:
            return bool(np.array_equal(a, x))
        d = self._cover_dofs
        return bool(np.array_equal(a.reshape(-1)[d], x.reshape(-1)[d]))

    def f_norm_scaled(self, f_full: np.ndarray) -> float:
        """``‖F‖₂/√n`` over the global dof space, reduced by PETSc.

        Takes this rank's own rows out of the local residual array and lets PETSc do the cross-rank
        reduction: the same quantity, and the same reduction, SNES's own convergence test uses. A
        host-side norm of the local array would read partial sums on rows this rank does not own
        once the assembly is partitioned.

        Args:
            f_full: The local residual array.

        Returns:
            ``‖F‖₂/√n``.
        """
        self._fnorm_vec.setArray(self._own_rows(f_full))
        return float(self._fnorm_vec.norm()) / np.sqrt(self.n_dofs)

    def set_fields(self, fields: dict) -> None:
        """Per-solve state, with the element-rank fields restricted to this rank's element set.

        ``temperature_el`` is the only one (one value per wedge); every other field is nodal or
        per-column and the local grid keeps the full node numbering, so nothing else moves. Missing
        it would feed rank r another rank's temperatures: a wrong answer that no shape check would
        catch.


        Args:
            fields: The FO fields per node.
        """
        f = {k: jnp.asarray(v) for k, v in fields.items() if k != "dirichlet_values"}
        if "temperature_el" in f and self._local_elems.size != self.n_elems_full:
            f["temperature_el"] = jnp.asarray(f["temperature_el"])[jnp.asarray(self._local_elems)]
        self.fields = f

    def install_geometry(self) -> None:
        """Rebuild the per-state QP geometry from the current `self.coords`.

        Called by :meth:`solve` and :meth:`adopt` after the coords are installed and by
        ``__init__``'s first use, which is every path that can change the geometry: nothing else
        assigns `self.coords`. The invalidation is the whole risk of a cache, so it is bound to the
        one assignment rather than to a version counter: a stale geometry would make F the residual
        of a different mesh and no norm would look wrong.
        """
        t0 = time.perf_counter()
        # The old table is dropped first. Assigning the new table over the old one would hold both
        # for the length of the build, and this driver-side path between solves is where the
        # per-rank peak is set, not in the SNES. Setup path: free on the wall by construction.
        self.geom = None
        self.geom = jax.block_until_ready(self.geom_jit(self.coords))
        # Ticked, because a cost moved out of the per-Newton path does not disappear: it becomes a
        # per-state cost, and an untracked one would make the s/Newton figure flattering by
        # construction. `solve` resets `timings` before installing, so this lands in the current
        # solve's dict and is excluded from the `ksp_pc_other` remainder where that is computed; see
        # the note there.
        self._tick("qp_geometry", time.perf_counter() - t0)

    def residual(self, u: np.ndarray) -> np.ndarray:
        """``F(u; the installed state)`` as an ``(n_nodes, 2)`` host array.

        The installed state is the caller's responsibility: this reads ``self.fields`` /
        ``self.dv`` / ``self.coords`` and the three weights, which :meth:`solve` and :meth:`adopt`
        set. One method, because the eight-argument call below has consumers in ``_form_function``,
        :meth:`solve` and :meth:`adopt`, and an argument list whose order is load-bearing should
        have one spelling; a diagnostic that needs F as a vector rather than as a norm (the Newton
        right-hand side, to measure ‖J d + F‖/‖F‖ on the direction the KSP actually returns) is a
        further consumer.

        Args:
            u: The velocity per node and component.

        Returns:
            ``F``.
        """
        return np.asarray(
            self.residual_jit(
                jnp.asarray(u),
                self.fields,
                self.dv,
                self.coords,
                self.ew,
                self.nc,
                self.lw if self.lw is not None else self.lw_default,
                self.lat_nodes,
                self.lat_valid,
                self.geom if self.geom is not None else self.geom_jit(self.coords),
            )
        )

    def residual_gathered(self, u: np.ndarray) -> np.ndarray:
        """``F(u)`` as a globally correct ``(n_nodes, 2)`` array, on every rank.

        :meth:`residual` returns this rank's local array, which under element partitioning is
        correct only on this rank's own rows: every other entry is a partial sum over the elements
        this rank happened to evaluate. That is fine for `_form_function` (PETSc slices the owned
        rows straight out of it) and wrong for anything that reads the field: a host-side
        `np.linalg.norm` of it reads low by a large factor at many ranks.

        The fix is the one `linear_solve` already uses on its right-hand side: take each rank's own
        rows into the distributed layout, then scatter to all. Same cost as one residual evaluation
        plus one allgather, and it is what a diagnostic that wants to know where the residual lives
        needs.

        Args:
            u: The velocity per node and component.

        Returns:
            ``F``.
        """
        self.served_send("residual_gathered", arrays={"u": np.asarray(u)}, rows=("u",))
        return self._gather_residual(self.residual(u))

    def _gather_residual(self, loc: np.ndarray) -> np.ndarray:
        """The gather half of the gathered residual.

        The gather half of :meth:`residual_gathered`, split out so a caller that already
        evaluated F does not evaluate it twice (``adopt``'s stash). Own rows into the distributed
        layout, then scatter to all, or, in a served world, to rank 0 alone: its one reader is the
        head's seed diagnostic, rank 0's, and a worker returns None.

        Args:
            loc: This rank's local residual.

        Returns:
            ``F``.
        """
        v = self.x.duplicate()
        v.setArray(self._own_rows(loc))
        if self._scatter0 is not None:
            self._scatter0.scatter(v, self._x_zero, mode="forward")
            out = (
                self._x_zero.getArray(readonly=True)[self.o2n].reshape(-1, 2).copy()
                if self._rank == 0
                else None
            )
            v.destroy()
            return out
        out = self._gathered_to_all(v)[self.o2n].reshape(-1, 2).copy()
        v.destroy()
        return out

    def _installed_fields(self) -> dict:
        """The fields the installed state carries.

        Returns:
            The fields.

        Raises:
            RuntimeError: If no state is installed.
        """
        if self.fields is None:
            raise RuntimeError("the context holds no installed fields: install a state first")
        return self.fields

    def _installed_geometry(self) -> tuple:
        """The geometry table the installed state carries.

        Returns:
            The table.

        Raises:
            RuntimeError: If no state is installed.
        """
        if self.geom is None:
            raise RuntimeError("the context holds no geometry table: install a state first")
        return self.geom

    def _sweep_structure(self) -> "FOStatic":
        """The FO head's static that `sweep_environment` installed.

        Returns:
            The static.

        Raises:
            RuntimeError: Before `sweep_environment`.
        """
        if self._sweep_static is None:
            raise RuntimeError("the sweep's static arrives with `sweep_environment`")
        return self._sweep_static

    def dissipation_fields(self) -> dict:
        """The installed fields as the heating export takes them, on a served worker.

        The context's own jax copies (nodal, full mesh) plus the element field at full length.
        `set_fields` restricts `temperature_el` to this rank's cover, and `dissipation_elements`
        subsets by owned elements from the full mesh, so the restricted copy would misalign every
        element.

        Returns:
            The fields.
        """
        f = dict(self._installed_fields())
        if self.grid is None:
            # released: the export subsets the local grid, and the restricted `temperature_el` is
            # exactly its element field
            return f
        te = getattr(self, "_temperature_el_full", None)
        if te is not None:
            f["temperature_el"] = te
        elif "temperature_el" in f:
            del f["temperature_el"]
        return f

    def fields_installed(self, fields: dict) -> bool:
        """Whether fields are the installed state's, by identity.

        Is ``fields`` the installed state's dict, by the identity of its values, the same key
        :meth:`install_state` uses?

        The container's identity cannot be the test: `heating()` passes `lin["ffields"]`, which
        `FOBackend` stores as a `MappingProxyType` over the installed dict (`head.py`,
        `construct`'s `parts["ffields"]`), so ``fields is refs[0]`` never holds, and the served
        `dissipation` and `dissipation_u_vjp` commands would ship the full nodal fields and the
        element temperature to every worker on every call. The values are the installed arrays (a
        proxy yields the same objects), so the check is per key on `is`, excluding
        `dirichlet_values` (installed separately, as `dv`).

        Args:
            fields: The FO fields per node.

        Returns:
            Whether they are.
        """
        refs = getattr(self, "install_refs", None)
        if refs is None or fields is None or refs[0] is None:
            return False
        if fields is refs[0]:
            return True
        try:
            ks = set(fields) - {"dirichlet_values"}
            if ks != set(refs[0]) - {"dirichlet_values"}:
                return False
            return all(_same_memory(fields[k], refs[0][k]) for k in ks)
        except (TypeError, AttributeError):
            return False

    #: the per-state and structural arrays that decide whether a grid handed to the
    #: export is the installed one — every array the export's kernel reads off it
    _GRID_IDENTITY = (
        "conn",
        "coords",
        "elem_weight",
        "node_constraint",
        "dirichlet_nodes",
        "lateral_elems",
        "lateral_sides",
        "lateral_weight",
    )

    def grid_installed(self, grid: "FOGrid | None") -> bool:
        """Whether a grid is the installed grid.

        Is ``grid`` the installed grid, by identity, or by the memory of every array the export
        reads? On the head the grid object the linearization holds is not the context's
        ``self.grid`` object (a `dataclasses.replace` along the way shares the arrays and not the
        wrapper), so ``grid is self.grid`` is false on every export, and the workers would rebuild a
        full grid from its payload per call. The array-memory test is the same one
        :meth:`fields_installed` uses, and a released worker (``self.grid`` None) is told by rank
        0's verdict, never asked.

        Args:
            grid: The grid, or None.

        Returns:
            Whether it is.
        """
        mine = getattr(self, "grid", None)
        if grid is None or mine is None:
            return False
        if grid is mine:
            return True
        try:
            return all(
                _same_memory(getattr(grid, k, None), getattr(mine, k, None))
                for k in self._GRID_IDENTITY
            )
        except (TypeError, AttributeError):
            return False

    def _same_structure(self, grid: "FOGrid | None") -> bool:
        """Whether ``grid`` carries the context's structure.

        Does ``grid`` carry the context's structure (the connectivity and the Dirichlet set, which a
        worker's local grid already holds), by memory, else by value? What
        `fo_heating_payload = cover` needs before it sends a grid's per-state arrays alone; a grid
        of another structure travels whole.

        Args:
            grid: The FO grid.

        Returns:
            Whether it does.
        """
        mine = getattr(self, "grid", None)
        if grid is None or mine is None:
            return False
        for k in ("conn", "dirichlet_nodes"):
            a, b = getattr(grid, k, None), getattr(mine, k, None)
            if _same_memory(a, b):
                continue
            if a is None or b is None or not np.array_equal(np.asarray(a), np.asarray(b)):
                return False
        return tuple(grid.dirichlet_comps) == tuple(mine.dirichlet_comps)

    def local_grid_at(self, scal: dict, arrays: dict) -> FOGrid:
        """This rank's local grid at a heating export's state.

        This rank's local grid at a heating export's state (`fo_heating_payload = cover`): the
        binding's structure with the export grid's scalars and its per-state arrays as the command
        carried them (`_COVER_GRID_ROWS` at this rank's cover rows, `_COVER_GRID_EROWS` at its
        incident elements), restricted as `rebind_from_payload` restricts them.

        Args:
            scal: The export grid's scalars.
            arrays: Its per-state arrays.

        Returns:
            The grid.
        """
        import dataclasses

        lg = self.local_grid
        per_state = {k[5:] for k in _COVER_GRID_ROWS + _COVER_GRID_EROWS}
        # the scalars, and a per-state array the export grid does not carry (None); an array
        # field of the structure keeps the binding's
        upd = {
            k: v
            for k, v in scal.items()
            if k in per_state or not isinstance(getattr(lg, k, None), (np.ndarray, jax.Array))
        }
        for k in _COVER_GRID_ROWS:
            if k in arrays:
                upd[k[5:]] = self._compact_nodes(arrays[k])
        for k in _COVER_GRID_EROWS:
            if k in arrays:
                a = arrays[k]
                if a is not None and int(np.shape(a)[0]) == self.n_elems_full:
                    a = np.asarray(a)[self._local_elems]
                upd[k[5:]] = a
        return dataclasses.replace(lg, **upd)

    def _dissipation_installed(self, u_nodes: "jax.Array") -> np.ndarray:
        """The heating export over this rank's cover from the installed state.

        The heating export over this rank's cover from the installed state (``(n_owned,)``, the
        owned rows selected off the cover walk), compiled once per structure and reading the
        install's QP geometry table in place.

        What it replaces: :meth:`dissipation_elements`' general path calls
        :func:`fo_dissipation_elements` eagerly on the owned subgrid (a fresh closure traced and its
        element scan re-dispatched on every call), with the QP geometry rebuilt inside every block
        while ``self.geom`` holds the same table resident. Compiled and reading the table, the call
        is several times faster and its scratch smaller, one block's slice of the table being
        smaller than the geometry rebuild's temporaries at this quadrature order. (Smaller blocks
        are faster still, as the clamp's own docstring says; changing the clamp re-banks every
        n_qp-12 bundle.)

        Why the cover and not the owned subgrid: the table covers the incident cover (every rank
        hoists its own), so consuming it means walking the cover (a few percent more elements than
        the rank owns) and selecting the owned rows after, exactly as the sweep and the u-pullback
        do; the alternative, a per-call gather of the table to owned rows, is a transient that would
        set every rank's backward peak. An earlier eager trial of the same hoist raised summed peak
        memory with the cause unexplained; this is a compiled program whose scratch is declared
        (``temp_size_in_bytes``, asserted below the table's size by the gate).

        The memo key is the structure (the pattern digest, the same key
        :meth:`dissipation_u_pullback` uses) plus the presence pattern of the optional arguments;
        every per-state quantity (u, the coordinates, the Dirichlet values, the two capacity
        weights, the fields and the table) is passed, never captured, so one executable serves every
        state at a pattern and a rebind touches no compiled code. A missing installed weight falls
        back to the current local grid's own, passed as data, so nothing is read off the grid the
        kernel closed over.

        Not bitwise the eager owned walk, and the row says so: a compiled program fuses the
        per-element ``sum(w·f)/sum(w)`` differently from the eager scan (round-off on a few percent
        of elements), the fusion class the eager-vs-jit control in-row measures. The gate holds the
        two to that class.

        Args:
            u_nodes: The root per node and component.

        Returns:
            The dissipation per owned element.
        """
        from jaxmali.solver.fo.assembly import fo_dissipation_elements

        kgrid = self.local_grid
        ew = self.ew
        if ew is None and kgrid.elem_weight is not None:
            ew = jnp.asarray(kgrid.elem_weight)
        nc = self.nc
        if nc is None and kgrid.node_constraint is not None:
            nc = jnp.asarray(kgrid.node_constraint)
        key = (
            self._structure_key,
            self.dv is not None,
            ew is not None,
            nc is not None,
            tuple(sorted(self._installed_fields())),
        )
        args = (
            jnp.asarray(u_nodes),
            self.coords,
            self.dv,
            ew,
            nc,
            self.fields,
            *self._installed_geometry()[:2],
        )
        memo = getattr(self, "diss_fwd", None)
        if memo is None or memo[0] != key:

            def _kernel(
                u_: "jax.Array",
                xyz_: "jax.Array",
                dv_: "jax.Array",
                ew_: "jax.Array",
                nc_: "jax.Array",
                f_: dict,
                g_tab: "jax.Array",
                qm_tab: "jax.Array",
            ) -> "jax.Array":
                return fo_dissipation_elements(
                    u_,
                    kgrid,
                    f_,
                    dirichlet_values=dv_,
                    coords=xyz_,
                    geometry=(g_tab, qm_tab),
                    elem_weight=ew_,
                    node_constraint=nc_,
                )

            # Compiled explicitly so the executable's declared scratch is read, not inferred:
            # `temp_size_in_bytes` (exact, affinity-invariant) is the instrument that proves this
            # program does not materialise the table it reads, a copy a construct that looks blocked
            # can still make, and the gate asserts it below the table's own size.
            compiled = jax.jit(_kernel).lower(*args).compile()
            # None on a backend without the analysis: the gate then skips
            analysis = compiled.memory_analysis()
            temp_b = -1 if analysis is None else int(analysis.temp_size_in_bytes)
            memo = (key, compiled, temp_b)
            self.diss_fwd = memo
        diss_cover = np.asarray(jax.block_until_ready(memo[1](*args)))
        #: walked is the cover the kernel traversed; owned is what this rank contributes; the
        #: partition of unity is asserted on owned (`sweep_elems_owned`'s convention)
        self.diss_elems_walked = int(np.asarray(kgrid.conn).shape[0])
        self.diss_elems_owned = int(self.owned_local.size)
        return diss_cover[self.owned_local]

    def dissipation_elements(
        self,
        u_nodes: "jax.Array",
        grid: "FOGrid | None",
        fields: dict,
        coords: "np.ndarray | jax.Array | None" = None,
        installed: "bool | None" = None,
        local_grid: "FOGrid | None" = None,
    ) -> np.ndarray:
        """Albany's per-element dissipation over the whole mesh.

        Albany's per-element dissipation over the whole mesh, computed by this rank on the elements
        it owns and gathered: ``(n_elems,)`` host array, identical on every rank.

        Walking the full ``grid`` on every rank would compute the whole mesh's export np times and
        use it once, though the solve is partitioned.

        The partition is the assembly's own, not a second one. ``self.owned_elems`` comes from
        :func:`element_ownership_for_rank`, the map the context already built for the Jacobian. Note
        it is ``owner``, the partition of unity, not ``incident``, the cover the assembly evaluates:
        the assembly needs ghosts because a boundary element contributes to rows two ranks own, and
        this export needs none because each element's value is consumed exactly once.

        The reduction reassociates nothing, by construction. Each element's value is computed by
        exactly one rank and written into one slot of the global array by insert
        (:func:`runtime.petsc.gather_disjoint`), so no floating-point operation crosses a rank
        boundary: the downstream element -> (layer, vertex) scatter, the Wachspress map and the
        ``/(rho·cp)`` then run on an array that is bit-for-bit the concatenation of the ranks' own
        results.

        What is not bitwise, measured rather than claimed. The per-element value depends on how XLA
        fuses ``sum(w·f)/sum(w)``, and that fusion depends on the element count the kernel is
        handed, which is the rank's share, not the mesh: round-off far below the same kernel's
        eager-vs-jit noise, gated with the control run in-row:
        `test_the_owned_element_partition_reassembles_the_replicated_dissipation`. Claiming the
        whole change exactly bitwise would be claiming something about XLA's fusion that nothing
        measures.

        The basal friction flux is deliberately left replicated. The rest of `heating_from_nodes`
        (vertex scatter, Wachspress map and the flux together) is a negligible share of the kernel,
        so partitioning it would buy nothing and would need a second partition (by column, not by
        element) to be correct.

        Args:
            u_nodes: The root per node and component.
            grid: The FO grid.
            fields: The FO fields per node.
            coords: The node coordinates, or None for the grid's.
            installed: Whether the export runs on the installed state, or None to decide.
            local_grid: The rank's local grid at the export's state, or None.

        Returns:
            The dissipation per element.

        Raises:
            ValueError: If rank 0 sends an export the workers do not hold and no grid is handed in.
        """
        from jaxmali.runtime.petsc import driving, gather_disjoint
        from jaxmali.solver.fo.assembly import fo_dissipation_elements

        # The installed state is recognised by identity, on rank 0 and in the serial world alike
        # (the head's call passes exactly the installed objects: `heating()`'s `lin["grid"]` is
        # `self.grid` and its `ffields` the solve's installed dict); a served worker is told by the
        # command (`installed=`), because the dict it is handed is a fresh copy by construction.
        # `getattr`: a one-process gate drives this method on a bare `__new__` stub carrying only
        # `owned_elems` (`test_the_owned_element_partition_...`), which is the general path by
        # construction.
        #
        # One verdict for the grid and the fields, never two. A worker that holds the installed
        # state resolves both from what it holds, or both from the payload: mixing them is a frame
        # mismatch on a released worker (its held fields are cover-sized, a payload grid is the full
        # frame), and `temperature_el[owned]` would overrun the cover.
        #
        # A caller's declaration is the verdict, the workers' included: an explicit ``installed`` is
        # sent as the one flag, so rank 0 and the workers walk the same path; unset, the memory test
        # decides.
        if installed is None:
            held = bool(self.grid_installed(grid) and self.fields_installed(fields))
            installed = held
        else:
            held = bool(installed)
        # the verdict and the command's send, read by the head's split (`head.heating_split`); a
        # clock and a flag
        self.diss_held = held
        _send_s = 0.0
        if driving():
            # Served: the workers hold the context's grid and the installed fields already, so only
            # identity is sent; otherwise both travel in full.
            meta: dict = {"same_grid": held, "same_fields": held}
            arrays = {
                "u_nodes": np.asarray(u_nodes),
                "coords": None if coords is None else np.asarray(coords),
            }
            rows: tuple = ("u_nodes", "coords")
            erows: tuple = ()
            if not held and grid is None:
                raise ValueError(
                    "an export the workers do not hold sends its grid: none is handed in"
                )
            if (
                not held
                and grid is not None
                and _heating_payload() == "cover"
                and self._same_structure(grid)
            ):
                # `fo_heating_payload = cover`: a worker's walk reads the grid's per-state arrays
                # and the fields at its elements' nodes alone, so each goes as that worker's cover
                # rows or incident elements; the grid's structure is the context's (checked) and the
                # worker's local grid already holds it
                meta["cover"] = True
                gm, ga = grid_payload(grid)
                meta["grid"] = gm
                arrays.update({k: ga[k] for k in _COVER_GRID_ROWS + _COVER_GRID_EROWS if k in ga})
                meta["fields"], fa = fields_payload("f", fields)
                arrays.update(fa)
                rows = rows + _COVER_GRID_ROWS + tuple(k for k in fa if k not in _COVER_WHOLE)
                erows = _COVER_GRID_EROWS + ("f.temperature_el",)
            elif not held and grid is not None:
                meta["grid"], ga = grid_payload(grid)
                arrays.update(ga)
                meta["fields"], fa = fields_payload("f", fields)
                arrays.update(fa)
            _ts = time.perf_counter()
            self.served_send("dissipation", meta, arrays, rows=rows, erows=erows)
            _send_s = time.perf_counter() - _ts
        dv = fields.get("dirichlet_values")
        if local_grid is not None:
            # `cover`: the values the command carried whole, at this rank's Dirichlet rows, as its
            # local grid indexes them
            dv = self._compact_dv(dv)
        owned = self.owned_elems
        # the full element count is the grid's when one is handed in (a context
        # built by hand for a gate may carry no `n_elems_full`), the stored scalar
        # only on a released worker
        n_elems = self.n_elems_full if grid is None else int(np.asarray(grid.conn).shape[0])
        # A released worker subsets its local grid by the owned elements' positions within the
        # cover: the same elements in the same (ascending) order as the full-grid subset, so the
        # kernel sees the same element set; an element field that arrives at full length is first
        # restricted to the cover the way `set_fields` restricts it.
        te = fields.get("temperature_el")
        if grid is None and te is not None and int(np.asarray(te).shape[0]) == n_elems:
            fields = dict(fields, temperature_el=np.asarray(te)[self._local_elems])
        if grid is None:
            base, keep = (self.local_grid if local_grid is None else local_grid), self.owned_local
        else:
            base, keep = grid, owned
        xyz = jnp.asarray(base.coords) if coords is None else coords
        # The branch is on the owned set, not on the rank count, so the serial path is "there is
        # nothing to partition" rather than "size happens to be 1": the same condition a
        # single-process gate can drive to exercise this function rather than a re-implementation of
        # it.
        #
        # Two per-state quantities this kernel reads off its grid, which `fo_residual` takes as
        # traced arguments, are parameters with `fo_residual`'s contract: `elem_weight` and
        # `node_constraint`, each of which would freeze at construction the moment a frozen grid is
        # handed in, and neither of which any digest could see. Both are gated bitwise against a
        # grid built with them
        # (`test_the_dissipations_capacity_weight_FOLLOWS_the_argument_not_the_grid`), so a caller
        # that hands this kernel a frozen grid starts from a contract that holds.
        #
        # `subset_elements` is the one element-restriction in this tree, the same call the context
        # makes for its own local grid, so the element subsetting rule (conn, `elem_weight`,
        # `temperature_el`, and the ascending order that keeps the reduction order) has one
        # definition, not two.
        #
        # The denominator: the forward's own dissipation kernel per call (`thermal_timings`), so its
        # transpose has a yardstick in the same run.
        _t0 = time.perf_counter()
        if installed and self.geom is not None and coords is None:
            # The default path: the installed state, the install's table, one compiled program per
            # structure; see `_dissipation_installed`. Every other caller (a gate handing in its own
            # grid or fields, a caller with traced coords) takes the general eager walk below, which
            # is the graph every banked heating digest was made with.
            diss_local = self._dissipation_installed(u_nodes)
        else:
            lgrid, lfields, _kb, _kl = _subset_elements(base, fields, keep)
            self.diss_elems_walked = int(np.asarray(lgrid.conn).shape[0])
            self.diss_elems_owned = self.diss_elems_walked
            diss_local = np.asarray(
                jax.block_until_ready(
                    fo_dissipation_elements(
                        u_nodes, lgrid, lfields, dirichlet_values=dv, coords=xyz
                    )
                )
            )
        _t1 = time.perf_counter()
        out = gather_disjoint(diss_local, owned, n_elems)
        tt = getattr(self, "thermal_timings", None)
        if tt is None:
            tt = {}
            self.thermal_timings: dict = tt
        tt["primal_kernel"] = tt.get("primal_kernel", 0.0) + (_t1 - _t0)
        tt["primal_gather"] = tt.get("primal_gather", 0.0) + (time.perf_counter() - _t1)
        tt["primal_send"] = tt.get("primal_send", 0.0) + _send_s
        return out

    def ensure_derivative_fill(
        self, u_star: "np.ndarray", state_key: bytes, *, retain: bool = False
    ) -> bool:
        """The derivative fill, on demand.

        J at ``u_star`` into the retained operator and the linearization state ``S`` beside it: the
        same guard :meth:`linear_solve` applies before the transpose, hoisted to a method so a
        consumer that needs ``S`` before the transpose solve can have it. Returns whether a fill
        ran.

        ``retain`` is the direction: the tangent operator (the forward sweep) passes True and its
        fill is retained for the backward step at this state; a backward caller (the adjoint, the
        HVP, the fused step) leaves it False, so its fill is never retained and a composition with
        no forward sweep (every plain `jax.grad`) holds an empty store rather than memory no
        backward reads. A restore is consulted in both directions: it can only hit what a forward
        retained, and it never grows memory. The flag rides the served command so every rank retains
        alike.

        The thermal pullback's u-part is the first such consumer: it contracts over ``S`` and joins
        the transpose's right-hand side, so it runs before :meth:`adjoint_solve`. At a memo miss the
        adopt already filled (the fused fill) and this is a key match; at a hit this is the fill the
        transpose would have done anyway, done early, and the transpose then finds its key and
        refills nothing. Collective: rank 0 sends the command on every call and every rank evaluates
        the same guard on its own ``(state_key, mat state)`` token, exactly as `linear_solve` does:
        a rank that decided alone would deadlock the collective assembly.

        Args:
            u_star: The root per node and component.
            state_key: The state's theta key.
            retain: Whether the fill is kept in the store.

        Returns:
            Whether a fill ran.
        """
        self.served_send(
            "derivative_fill",
            {"state_key": state_key, "retain": bool(retain), **self._lin_max_meta()},
            {"u_star": np.asarray(u_star)},
            rows=("u_star",),
            keys=("u_star",),
        )
        # the token is the derivative operator's: a served state's own Mat
        tok = (state_key, int(self.derivative_operator()[0].stateGet()))
        if state_key is not None and tok == self.jac_state_key and self.elem_state is not None:
            return False
        if self._restore_jacobian(state_key, u_star) is not None:
            return True
        _t_fill = time.perf_counter()
        self.leave_lin_entry()  # the fill goes to `self.mat`: the default pair again
        xv = self.x.duplicate()
        xv.setArray(self._own_rows(np.asarray(u_star)))
        r = cast("np.ndarray", self.form_jacobian(None, xv, self.mat, self.mat, derivative=True))
        xv.destroy()
        self.snes.getKSP().setOperators(self.mat, self.mat)
        self.ksp_adj.setOperators(self.mat, self.mat)
        self.jac_state_key = (state_key, int(self.mat.stateGet()))
        u_sha = self.u_digest(u_star)
        self._log_fill("ensure", state_key, _t_fill, u_sha)
        # `first_visit`: the declared multi-walk caller keeps every fill
        if retain or jacobian_retain() == "first_visit":
            self.retain_jacobian(state_key, self.f_norm_scaled(r), u_sha)
        # `per_state`: every fill is a first visit, held whatever the direction
        self._retain_linearization(state_key, u_sha, float("nan"))
        return True

    def held_bytes(self) -> dict:
        """The bytes each per-state store object holds on this rank.

        The bytes on this rank of each object a per-state linearization store could hold, at the
        installed state: the geometry table, the installed fields and weights, J's values, the
        element state S, and the derivative preconditioner's matrices (its MG levels' operators and
        interpolations and the coarse GAMG hierarchy's, `_pc_matrix_bytes`; 0 before its first
        setup). Read off `.nbytes` and PETSc's own `PETSc.Mat.getInfo`, never by a copy.

        Returns:
            The bytes, by object.
        """
        pc_b = _pc_matrix_bytes(self.ksp_adj.getPC()) if self._pc_setup_done else 0
        return {
            "geometry": _tree_nbytes(self.geom),
            "fields": _tree_nbytes((self.fields, self.dv, self.coords, self.ew, self.nc, self.lw)),
            "jacobian_values": int(np.asarray(self.loc_indices).size) * 8,
            "elem_state": _tree_nbytes(self.elem_state),
            "derivative_pc": int(pc_b),
        }

    def jac_store_bytes(self) -> int:
        """The retained Jacobians' resident bytes on this rank.

        Returns:
            The bytes.
        """
        return int(sum(int(v[0].nbytes) for v in self.jac_store.values()))

    # ---- the per-state linearization store ---------------------------------------------------
    def holds_cover_rows(self) -> bool:
        """Whether this rank's entries hold their node-length installed arrays as cover rows.

        The spelling says so (`HELD_COVER_ROWS`) and this rank is a served worker. Rank 0 holds
        whole arrays (the head reads its context's installed state at full length,
        `projected_candidate`), and np=1 and the replicated shape have no served worker, so there
        the spelling is its held set and nothing else.

        Returns:
            Whether they do.
        """
        from jaxmali.runtime.petsc import serving

        return self._lin_cover and serving()

    def cover_node_rows(self) -> np.ndarray:
        """This rank's cover in the canonical node numbering, ascending.

        Every node a kernel on this rank gathers an installed array at:

        * the nodes of its incident elements (`_local_elems`: every element touching a column it
          owns, which is what its kernels are vmapped over);
        * the nodes whose rows it owns (`n2o` over its row range);
        * the padding's gather target, node 0: the lateral sideset travels padded to a capacity
          (`set_lateral`: ``padded = np.zeros((cap, 4))``) and a padded row "gathers node 0
          (finite)" by that method's own contract. The scatter drops the row, so the np=2 served
          sequence reads every output bitwise without it; it is held on the kernels' stated contract
          (one row), not on a failure seen.

        Per structure, so computed once; `_retain_linearization` checks the installed sideset map's
        nodes lie inside it at every cover-rows insert.

        Returns:
            The cover.
        """
        if self.cover_nodes is None:
            own = np.asarray(self.n2o)[self.rstart : self.rend] // 2
            self.cover_nodes = np.union1d(
                np.union1d(np.asarray(self.local_grid.conn).reshape(-1), own),
                np.zeros(1, dtype=np.int64),
            ).astype(np.int64)
        return self.cover_nodes

    def _own_rows(self, a: "np.ndarray") -> np.ndarray:
        """This rank's own rows of a node array, in PETSc's row order: what `setArray` takes.

        The gather of `_own_dofs` alone: the same elements in the same order as permuting the whole
        array by `n2o` and keeping its `[rstart, rend)` slice, reading O(n / np) instead of O(n). A
        context built by hand for a gate (a `__new__` stub) may carry `n2o` and no `_own_dofs`; it
        takes the slice.

        Args:
            a: The array.

        Returns:
            The rows.
        """
        d = getattr(self, "_own_dofs", None)
        if d is None:
            d = np.asarray(self.n2o)[self.rstart : self.rend]
        return np.asarray(a).reshape(-1)[d]

    def _to_cover(
        self, a: "jax.Array | np.ndarray | None"
    ) -> "jax.Array | np.ndarray | CoverRows | None":
        """``a`` as its cover rows.

        ``a`` as its cover rows (`CoverRows`) when it is a full-node-length array; any other value
        is returned as it is (a per-column field, an element-rank one).

        Args:
            a: The array.

        Returns:
            The cover rows, or ``a``.
        """
        if a is None or getattr(a, "ndim", 0) < 1 or int(a.shape[0]) != self.n_dofs // 2:
            return a
        host = np.asarray(a)
        return CoverRows(host[self.cover_node_rows()], host.shape, host.dtype)

    def _from_cover(self, c: "CoverRows | _T") -> "jax.Array | _T":
        """The whole array a `CoverRows` stands for, as the device array an install makes.

        The cover's rows exact (the bytes the install put there), every row outside the cover NaN
        for a float array and zero otherwise, so a kernel that reached outside this rank's cover
        would return NaN, loudly, rather than another state's value.

        Args:
            c: The value.

        Returns:
            The whole array.
        """
        if not isinstance(c, CoverRows):
            return c
        fill = np.nan if np.issubdtype(c.dtype, np.floating) else 0
        full = np.full(c.shape, fill, dtype=c.dtype)
        full[self.cover_node_rows()] = c.rows
        return jnp.asarray(full)

    def leave_lin_entry(self) -> None:
        """Leave the served entry.

        Under a partial held set the objects it does not hold between uses (the KSP's workspace,
        `krylov`; the PC with its set-up, `pc`; the coarse copy, `coarse`) are released now, exactly
        on every rank (the entries are collective); under the default set nothing is released and
        this is `self.lin_served = None`.
        """
        k = self.lin_served
        if k is not None:
            h = self.lin_held.get(k)
            if h is not None:
                held = self._lin_held_set
                h.release(
                    krylov="krylov" not in held, pc="pc" not in held, coarse="coarse" not in held
                )
        self.lin_served = None

    def derivative_operator(self, mode: str = "refined") -> tuple:
        """``(J, KSP)`` the derivative solves run on.

        The served state's own pair under `per_state` (`lin_served` names it) when the entry holds
        J, else the default pair `self.mat` + `ksp_adj` (also an entry without `jacobian` in its
        held set: its J is refilled into `self.mat` on the serve). The diagnostic modes (`preonly`,
        `one_ksp`) always take the default: they are defined on the SNES's own objects.

        Args:
            mode: The operator: one of the linear solve's modes.

        Returns:
            ``(J, KSP)``.
        """
        if mode == "refined" and self.lin_served is not None:
            h = self.lin_held.get(self.lin_served)
            if h is not None and h.mat is not None:
                if h.ksp is None:
                    # `pc` / `krylov` not held: the KSP (and the PC with it) is built on the
                    # held J at the first solve after the serve, as a miss's `ksp_adj` is
                    self._rebuild_held_ksp(h)
                return h.mat, h.ksp
        return self.mat, self.ksp_adj

    def _rebuild_held_ksp(self, h: "_HeldLinearization") -> None:
        """A held entry's KSP.

        A held entry's KSP (and PC) on demand: the coarse copy recomputed by PtAP when not held, the
        PC built when not held (set up at its first solve, as every derivative PC is), a new KSP on
        the held PC when only the workspace was dropped.

        Args:
            h: The held entry.
        """
        if (
            h.coarse is None
            and h.mat is not None
            and self.pc_mg is not None
            and self._p_mat is not None
        ):
            h.coarse = h.mat.PtAP(self._p_mat)
            if self._coarse_nns is not None:
                h.coarse.setNearNullSpace(self._coarse_nns)
        if h.pc is None:
            h.ksp, h.pc = self._new_derivative_ksp(h.mat, h.coarse)
            h.setup = False
            return
        from jaxmali.runtime.petsc import communicator

        ksp = self.petsc.KSP().create(comm=communicator())
        ksp.setOptionsPrefix(self._prefix + "adj_")
        ksp.setType("fgmres")
        ksp.setGMRESRestart(200)
        ksp.setPC(h.pc)
        ksp.setOperators(h.mat, h.mat)
        ksp.setTolerances(rtol=self.adjoint_rtol, max_it=200)
        ksp.setConvergenceHistory(length=256, reset=True)
        ksp.setFromOptions()
        h.ksp = ksp

    def _lin_max_meta(self) -> dict:
        """The eviction count a fill-bearing command carries to the workers.

        Only under `per_state`, so the default path's wire is byte-for-byte what it was.

        Returns:
            The meta.
        """
        if self._lin_retention != "per_state":
            return {}
        return {"lin_max": self.lin_max_states}

    def take_lin_max(self, meta: dict) -> None:
        """A served worker adopts rank 0's eviction count from the command's meta.

        Args:
            meta: The command's header.
        """
        n = meta.get("lin_max")
        if n is not None:
            self.lin_max_states = int(n)

    def _new_derivative_ksp(self, mat_k: object, coarse_k: object) -> tuple:
        """A held state's own derivative KSP.

        FGMRES under the context's ``adj_`` prefix (the same options `ksp_adj` reads: the recipe's
        and `DERIVATIVE_MG_OPTIONS`, in the database since the build) with its own two-level PCMG on
        ``(mat_k, P, coarse_k)``. Set up lazily at its first solve, as `ksp_adj` is; `P` is per
        structure and shared.

        Args:
            mat_k: The state's J.
            coarse_k: Its coarse operator.

        Returns:
            ``(ksp, pc)``.
        """
        from jaxmali.runtime.petsc import communicator

        comm = communicator()
        pc = self.petsc.PC().create(comm=comm)
        pc.setOptionsPrefix(self._prefix + "adj_")
        pc.setType("mg")
        pc.setMGLevels(2)
        pc.setMGInterpolation(1, self._p_mat)
        ksp = self.petsc.KSP().create(comm=comm)
        ksp.setOptionsPrefix(self._prefix + "adj_")
        ksp.setType("fgmres")
        ksp.setGMRESRestart(200)
        ksp.setPC(pc)
        ksp.setOperators(mat_k, mat_k)
        ksp.setTolerances(rtol=self.adjoint_rtol, max_it=200)
        ksp.setConvergenceHistory(length=256, reset=True)
        ksp.setFromOptions()
        if coarse_k is not None:
            pc.getMGCoarseSolve().setOperators(coarse_k, coarse_k)
        return ksp, pc

    @staticmethod
    def _held_fields_bytes(h: "_HeldLinearization") -> int:
        """The installed fields and the binding's per-state arrays.

        The installed fields and the binding's per-state arrays (the local grid's structural fields
        are shared with every other entry and are not counted).

        Args:
            h: The held entry.

        Returns:
            The bytes.
        """
        lg = h.local_grid
        per_state = (
            ()
            if lg is None
            else (
                lg.coords,
                lg.node_real,
                lg.node_constraint,
                lg.elem_weight,
                lg.lateral_elems,
                lg.lateral_sides,
                lg.lateral_weight,
            )
        )
        return _tree_nbytes(
            (
                h.fields,
                h.dv,
                h.coords,
                h.ew,
                h.nc,
                h.lw,
                per_state,
                h.keep_lateral,
                h.full_lateral,
                h.lat_nodes,
                h.lat_valid,
                h.lw_default,
            )
        )

    @staticmethod
    def _held_bytes_by_component(h: "_HeldLinearization") -> dict:
        """This rank's bytes of one held entry by component.

        `jacobian` J's allocated nonzeros (value + index), `coarse` the copy's, `pc` the PC's
        matrices once set up (`_pc_matrix_bytes`, 0 before) plus the measured set-up bytes (the
        Krylov workspace and the rest the matrices do not name), `fields` the installed arrays,
        `binding` the rebind's per-state arrays. Read locally (`PETSc.Mat.InfoType.LOCAL`). A
        component not held reads 0.

        Args:
            h: The held entry.

        Returns:
            The bytes, by component.
        """
        out = {c: 0 for c in _LIN_HELD_COMPONENTS}
        if h.mat is not None:
            out["jacobian"] = int(h.mat.getInfo(_MAT_INFO_LOCAL)["nz_allocated"]) * 12
        if h.coarse is not None:
            out["coarse"] = int(h.coarse.getInfo(_MAT_INFO_LOCAL)["nz_allocated"]) * 12
        if h.pc is not None and h.setup:
            out["pc"] = int(_pc_matrix_bytes(h.pc)) + int(h.setup_bytes or 0)
        lg = h.local_grid
        per_state = (
            ()
            if lg is None
            else (
                lg.coords,
                lg.node_real,
                lg.node_constraint,
                lg.elem_weight,
                lg.lateral_elems,
                lg.lateral_sides,
                lg.lateral_weight,
            )
        )
        out["fields"] = _tree_nbytes((h.fields, h.dv, h.coords, h.ew, h.nc, h.lw, h.temp_el_full))
        out["binding"] = _tree_nbytes(
            (per_state, h.keep_lateral, h.full_lateral, h.lat_nodes, h.lat_valid)
        )
        return out

    def _held_linearization_bytes(self, h: "_HeldLinearization") -> int:
        """This rank's bytes of one held entry.

        J's allocated nonzeros (value + index), the coarse operator's, the PC's matrices once it is
        set up (`_pc_matrix_bytes`, 0 before) and the fields. Read locally
        (`PETSc.Mat.InfoType.LOCAL`).

        Args:
            h: The held entry.

        Returns:
            The bytes.
        """
        b = 0
        if h.mat is not None:
            b += int(h.mat.getInfo(_MAT_INFO_LOCAL)["nz_allocated"]) * 12
        if h.coarse is not None:
            b += int(h.coarse.getInfo(_MAT_INFO_LOCAL)["nz_allocated"]) * 12
        if h.pc is not None and h.setup:
            b += _pc_matrix_bytes(h.pc)
        return b + self._held_fields_bytes(h)

    def lin_store_bytes(self) -> int:
        """The per-state store's resident bytes on this rank, read live.

        Returns:
            The bytes.
        """
        return int(sum(self._held_linearization_bytes(h) for h in self.lin_held.values()))

    def lin_store_reading(self) -> dict:
        """The store as it stands on this rank: the counters the arm reports.

        Returns:
            The reading.
        """
        return {
            "lin_store_entries": int(len(self.lin_held)),
            "lin_store_bytes": int(self.lin_store_bytes()),
            "lin_store_hits": int(self.lin_store_hits),
            "lin_store_misses": int(self.lin_store_misses),
            "lin_store_inserts": int(self.lin_store_inserts),
            "lin_store_evictions": int(self.lin_store_evictions),
            "lin_store_max_states": int(self.lin_max_states or 0),
            # the set-up's measured bytes per entry on this rank, and the entry size the count is
            # sized on (the largest insert-time reading plus the set-up's)
            "lin_setup_bytes": int(self._lin_setup_bytes or 0),
            "lin_entry_bytes": int(
                max((e.nbytes for e in self.lin_held.values()), default=0)
                + int(self._lin_setup_bytes or 0)
            ),
            # the held set and the scope this context was built with, and the store's bytes on this
            # rank by component (summed over the live entries); the spelling (two may name one set:
            # `lean` is `no_krylov`'s with cover rows)
            "lin_store_held": self._lin_held_name,
            "lin_store_scope": str(self._lin_scope),
            # under a cover-rows spelling only (every other record is key-for-key what it was): how
            # many inserts on this rank held cover rows (0 on rank 0, which holds whole arrays;
            # every insert on a served worker), this rank's cover and the mesh's node count it is a
            # part of
            **(
                {
                    "lin_store_cover_inserts": int(self.lin_store_cover_inserts),
                    "lin_store_cover_rows": int(
                        self.cover_node_rows().size if self.holds_cover_rows() else 0
                    ),
                    "lin_store_nodes": int(self.n_dofs // 2),
                }
                if self._lin_cover
                else {}
            ),
            **{
                f"lin_store_bytes_{c}": int(
                    sum(self._held_bytes_by_component(e)[c] for e in self.lin_held.values())
                )
                for c in _LIN_HELD_COMPONENTS
                if c != "construct"  # the head's, reported beside (`lin_head_bytes`)
            },
        }

    def drop_entries(self, keys: list) -> None:
        """Drop the named entries.

        Drop the named entries (`scope = control`): rank 0 decided which controls' entries are out
        of scope and sent the keys with the command, so every rank destroys the same entries at the
        same command: the collective premise.

        Args:
            keys: The entries' keys.
        """
        for k in keys:
            k = (k[0], k[1]) if not isinstance(k, tuple) else k
            h = self.lin_held.pop(k, None)
            if h is not None:
                h.destroy()
                self.lin_store_evictions += 1
                if self.lin_served == k:
                    self.lin_served = None

    def _retain_linearization(
        self, state_key: bytes | None, u_sha: "str | None", f_scaled: float
    ) -> None:
        """Insert the state the context has just filled into the per-state store.

        J copied into its own Mat, the coarse operator copied with the rigid family attached, a
        derivative KSP/PC of its own, the installed fields by reference; from here the current
        state's derivative solves run on the held pair, so the preconditioner is set up once, on the
        held KSP, at the first solve. Every fill site calls it, whatever the sweep's direction: a
        per-state store is first-visit by definition. A no-op under `single` and for an unkeyed
        fill.

        The count is decided once, on rank 0 (or at np=1), from the bound and its bytes per state,
        and carried to the workers in the next fill-bearing command's meta (`_lin_max_meta` /
        `take_lin_max`): a per-rank byte decision could let two ranks disagree about what is held,
        and the J store's own restore assumes every rank holds the same keys. Eviction is
        oldest-first by that count on every rank alike.

        Args:
            state_key: The state's theta key.
            u_sha: The root's digest.
            f_scaled: The scaled residual norm at the fill.

        Raises:
            RuntimeError: If the lateral sideset gathers nodes outside the cover.
        """
        from jaxmali.runtime.petsc import serving

        if self._lin_retention != "per_state" or state_key is None or u_sha is None:
            return
        k = (state_key, u_sha)
        self.leave_lin_entry()  # the entry being left releases what it does not hold
        old = self.lin_held.pop(k, None)
        if old is not None:
            old.destroy()  # re-filled at a held state (a head miss): the copy is refreshed
        held = self._lin_held_set
        # The held set decides what the entry captures; a component not held is None and the serve
        # rebuilds it exactly as a miss builds it
        mat_k = coarse_k = ksp_k = pc_k = None
        if "jacobian" in held:
            mat_k = self.mat.duplicate(copy=True)
            # the line smoother's variable blocks (`_build_petsc_operator`): a duplicate carries the
            # values and the pattern, not the block layout PCVPBJACOBI refuses to run without
            mat_k.setBlockSize(2)
            mat_k.setVariableBlockSizes(np.full(self._cols_local, self.line_dofs, dtype=np.int32))
            if "coarse" in held and self.pc_mg is not None and self._coarse is not None:
                coarse_k = self._coarse.duplicate(copy=True)
                coarse_k.setNearNullSpace(self._coarse_nns)
            if "pc" in held:
                ksp_k, pc_k = self._new_derivative_ksp(mat_k, coarse_k)
        f_held = "fields" in held
        b_held = "binding" in held
        # The gathered node-length arrays as this rank's cover rows, on a served worker under a
        # cover-rows spelling: the nodal fields and the coordinates, which the kernels read by a
        # gather at their elements' nodes. Not the constraint weight: `assembly.apply_dirichlet`
        # blends ``u = (1 - w) * u`` at every node (`node_w`, six read sites), and a rank's
        # full-length sweep outputs are add-reduced across ranks, so a NaN weight outside the cover
        # would reach another rank's rows (a tangent solve diverges). It is read at every node, so
        # it is held whole, as are the arrays that are not node-length (the element-rank field, this
        # rank's own already; the Dirichlet values; the element and lateral weights)
        fields_k = self.fields
        coords_k: "jax.Array | np.ndarray | CoverRows | None" = self.coords
        cover = f_held and self.holds_cover_rows()
        if cover:
            # the sideset map this state installed — its real rows and its padding — gathers
            # inside the cover, or the cover is not one (a padded row's target is node 0)
            _rows = self.cover_node_rows()
            _lat = np.unique(np.asarray(self.lat_nodes))
            if not np.isin(_lat, _rows).all():
                raise RuntimeError(
                    "the installed lateral sideset gathers nodes outside this rank's cover: "
                    f"{_lat[~np.isin(_lat, _rows)][:8].tolist()}"
                )
            fields_k = {
                name: (v if name == "temperature_el" else self._to_cover(v))
                for name, v in self._installed_fields().items()
            }
            coords_k = self._to_cover(self.coords)
            self.lin_store_cover_inserts += 1
        h = _HeldLinearization(
            mat=mat_k,
            coarse=coarse_k,
            ksp=ksp_k,
            pc=pc_k,
            cover=cover,
            fields=fields_k if f_held else None,
            dv=self.dv if f_held else None,
            coords=coords_k if f_held else None,
            ew=self.ew if f_held else None,
            nc=self.nc if f_held else None,
            lw=self.lw if f_held else None,
            temp_el_full=self._temperature_el_full if f_held else None,
            f_scaled=float(f_scaled),
            grid=self.grid if b_held else None,
            local_grid=self.local_grid if b_held else None,
            keep_lateral=self._keep_lateral if b_held else None,
            full_lateral=self._full_lateral if b_held else None,
            lat_nodes=self.lat_nodes if b_held else None,
            lat_valid=self.lat_valid if b_held else None,
            lw_default=self.lw_default if b_held else None,
        )
        h.nbytes = self._held_linearization_bytes(h)
        self.lin_held[k] = h
        self.lin_store_inserts += 1
        self.lin_served = k
        # the fill token names the operator the solves will run on: the held J, or (no
        # `jacobian` held) the context's own `mat`, filled by this very call
        self.jac_state_key = (
            state_key,
            int((mat_k if mat_k is not None else self.mat).stateGet()),
        )
        if self.lin_max_states is None and not serving():
            self._size_lin_count()
        self.evict_linearizations()

    def _size_lin_count(self) -> None:
        """The eviction count from the bound and the bytes an entry costs.

        Its insert-time bytes (J, the coarse operator, the fields: the largest live reading) plus
        the set-up's own, measured (`_lin_setup_bytes`, 0 until a held entry's first derivative
        solve has been read). Rank 0's decision; a worker takes it from the meta.
        """
        per = max((e.nbytes for e in self.lin_held.values()), default=0)
        per = max(per + int(self._lin_setup_bytes or 0), 1)
        self.lin_max_states = max(1, int(linearization_store_mb() * 1e6 // per))

    def _note_held_setup_bytes(self, h: "_HeldLinearization", grown: int) -> None:
        """What this rank's resident set grew by across a held entry's first derivative solve.

        Recorded on the entry, folded into the per-entry size as the smallest reading so far (the
        process's first set-up also pays one-offs), and on rank 0 the count re-sized and the store
        evicted to it.

        Args:
            h: The held entry.
            grown: The growth [bytes].
        """
        from jaxmali.runtime.petsc import serving

        h.setup_bytes = int(max(0, grown))
        prev = self._lin_setup_bytes
        # a reading of zero is the allocator serving the set-up from pages a destroyed temporary
        # freed, not a free set-up (a second entry's set-up can reuse the first solve's workspace):
        # it is excluded from the fold, so the count is sized on what a set-up costs
        if h.setup_bytes > 0:
            self._lin_setup_bytes = h.setup_bytes if prev is None else min(prev, h.setup_bytes)
        if not serving():
            self._size_lin_count()
            self.evict_linearizations()

    def evict_linearizations(self) -> None:
        """Destroy the oldest held entries beyond the store's count."""
        n = self.lin_max_states
        if n is None:
            return
        while len(self.lin_held) > n:
            k = next(iter(self.lin_held))
            self.lin_held.pop(k).destroy()
            self.lin_store_evictions += 1
            if self.lin_served == k:
                self.lin_served = None

    def serve_held_linearization(
        self,
        state_key: bytes,
        u_sha: str,
        u_star: "np.ndarray",
        *,
        fields: "dict | None" = None,
        dirichlet_values: "np.ndarray | None" = None,
        coords: "np.ndarray | None" = None,
        weights: "dict | None" = None,
    ) -> "float | None":
        """Serve a held (state, root): the head's call, one collective command.

        Returns the premise norm the fill read (NaN where the fill site had none) or ``None`` on a
        miss, which every rank sees alike (the key sets are identical). Under a held set without
        `fields` the head hands the state's fields here and the command carries them: every rank
        installs them after its binding swap, exactly as a miss's adopt installs them, never through
        a separate `install` command, which would run at the binding the context is leaving.

        Args:
            state_key: The state's theta key.
            u_sha: The root's digest.
            u_star: The root per node and component.
            fields: The FO fields per node, or None for the installed.
            dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
            coords: The node coordinates, or None for the grid's.
            weights: The per-state capacity weights, or None for the held.

        Returns:
            The premise norm, NaN where the fill had none, or None on a miss.

        Raises:
            RuntimeError: If the serve is handed fields the entry already holds.
        """
        k = (state_key, u_sha)
        if self._lin_retention != "per_state" or k not in self.lin_held:
            self.lin_store_misses += 1
            return None
        meta, arrays = {"state_key": state_key, "u_sha": u_sha}, {"u_star": np.asarray(u_star)}
        payload = None
        if fields is not None:
            if "fields" in self._lin_held_set:
                raise RuntimeError("a serve was handed fields the entry already holds")
            pm, pa = _install_payload(fields, dirichlet_values, coords, weights)
            meta, arrays = {**meta, **pm}, {**arrays, **pa}
            payload = (fields, dirichlet_values, coords, weights)
        self.served_send(
            "serve_lin",
            meta,
            arrays,
            rows=("u_star", "coords", *(k for k in arrays if k.startswith("f."))),
            keys=("u_star",),
        )
        return self.serve_lin_installed(k, u_star, payload=payload)

    def serve_lin_installed(
        self, k: tuple, u_star: "np.ndarray", *, payload: "tuple | None" = None
    ) -> float:
        """The serve on this rank.

        The held fields swapped in by reference, the QP geometry rebuilt from the held coordinates
        (ticked `qp_geometry`), S recomputed by the S-only kernel (ticked `restore_s`, bitwise the
        fill's), the derivative operator pointed at the held pair and the fill token keyed to it;
        the linear memo and the stashed residual cleared as a real install clears them. Logged as a
        `held` row of `fill_log`.

        Args:
            k: The entry's key.
            u_star: The root per node and component.
            payload: The install the command carried, or None.

        Returns:
            The premise norm.
        """
        _t = time.perf_counter()
        h = self.lin_held[k]
        if self.lin_served != k:
            self.leave_lin_entry()  # the entry being left releases what it does not hold
        held = self._lin_held_set
        # the binding first (what `rebind` / `rebind_from_payload` set for this state), then the
        # installed state, each only when held: a component not held was rebuilt before this call
        # exactly as a miss builds it (the head re-bound the context to this state's grid; the
        # head's `install` set the fields and their geometry), so the context is already at this
        # state for it
        if "binding" in held:
            if h.grid is not None:
                self.grid = h.grid
            self.local_grid = h.local_grid
            self._keep_lateral = h.keep_lateral
            self._full_lateral = h.full_lateral
            self.lat_nodes, self.lat_valid, self.lw_default = (
                h.lat_nodes,
                h.lat_valid,
                h.lw_default,
            )
            self.repad_lateral()  # the held sideset at the capacity the context has now
        if "fields" in held:
            if h.cover:
                # the entry holds this rank's cover rows: the whole arrays are rebuilt here, exact
                # on the cover and NaN outside it
                self.fields = {name: self._from_cover(v) for name, v in h.fields.items()}
                self.dv, self.coords = h.dv, self._from_cover(h.coords)
                self.ew, self.nc, self.lw = h.ew, h.nc, h.lw
            else:
                self.fields, self.dv, self.coords = h.fields, h.dv, h.coords
                self.ew, self.nc, self.lw = h.ew, h.nc, h.lw
            self._temperature_el_full = h.temp_el_full
            self.install_refs = None
            self._install_key = ("held", k)
            self.repad_lateral()  # the held `lw` at the context's capacity
            self.install_geometry()
        elif payload is not None:
            # the fields that arrived with the command, installed at this state's binding
            # (just swapped in) by the install's own local half; ticked `lin_install` so
            # the head's split reads it off the context, as it reads the geometry
            _t_i = time.perf_counter()
            self._install_local(*payload)
            self._install_key = ("served", k)
            self._tick("lin_install", time.perf_counter() - _t_i)
        self._f_at = None
        self.last_residual = None
        self._linear_memo = {}
        self.lin_held.pop(k)
        self.lin_held[k] = h  # newest last: the served state is the live one
        self.lin_served = k
        _t_s = time.perf_counter()
        state = self.state_jit(
            jnp.asarray(self.full_x_of(u_star)),
            self.fields,
            self.dv,
            self.coords,
            self.nc,
            self.geom,
        )
        self.elem_state = tuple(jax.block_until_ready(a) for a in state)
        self._tick("restore_s", time.perf_counter() - _t_s)
        # the fill token: the held J is current at this state; without `jacobian` held the token is
        # cleared so the next guard fills `self.mat` here, as a first visit does
        self.jac_state_key = None if h.mat is None else (k[0], int(h.mat.stateGet()))
        self._log_fill("held", k[0], _t, k[1])
        self.lin_store_hits += 1
        return float(h.f_scaled)

    def projected_candidate(self, u0: "np.ndarray") -> np.ndarray:
        """What `adopt` would return for ``u0`` at the installed state.

        What `adopt` would return for ``u0`` at the installed state (the Dirichlet projection with
        the installed values and constraint set) as a host array. The head reads it at a memo hit to
        decide whether the start it was handed reproduces the slot's root, i.e. whether the miss
        path would linearize exactly there.

        Args:
            u0: The starting iterate, or None for zeros.

        Returns:
            The projected iterate.
        """
        return np.asarray(
            apply_dirichlet(jnp.asarray(u0), self.local_grid, self.dv, node_constraint=self.nc)
        )

    def ensure_served_linearization(self, state_key: bytes, u_star: "np.ndarray") -> bool:
        """At a head memo hit: is the context's derivative operator at this (state, root)?

        If the store holds it, serve it (a turnaround state would otherwise fill at a θ-memo hit);
        if not, ``False`` and the guard fills, and inserts.

        Args:
            state_key: The state's theta key.
            u_star: The root per node and component.

        Returns:
            Whether it is.
        """
        if self._lin_retention != "per_state" or state_key is None:
            return False
        k = (state_key, self.u_digest(u_star))
        if self.lin_served == k and k in self.lin_held:
            return True
        if k not in self.lin_held:
            return False
        self.serve_held_linearization(state_key, k[1], u_star)
        return True

    def u_digest(self, u: "np.ndarray") -> str:
        """The root's identity from its bytes alone.

        The root's identity from its bytes alone (the fill log's `u` column and the store's second
        key): rank 0's for a root a served worker holds by its cover (`note_row_key`), so every rank
        keys the store alike.

        Args:
            u: The velocity per node and component.

        Returns:
            The digest.
        """
        rk = self.held_key(u)
        if rk is not None:
            return rk[1]
        return hashlib.sha256(np.ascontiguousarray(u, dtype=np.float64).tobytes()).hexdigest()[:16]

    def retain_jacobian(self, state_key: bytes | None, f_scaled: float, u_sha: str) -> None:
        """Keep the fill that just ran.

        Keep the fill that just ran (`last_fill_values`) under ``state_key`` with the scaled
        residual norm read there and the root's digest, oldest out beyond `JAC_STORE_MB`. A no-op
        under the `refill` spelling and for an unkeyed fill.

        Args:
            state_key: The state's theta key.
            f_scaled: The scaled residual norm at the fill.
            u_sha: The root's digest.
        """
        if state_key is None or self.last_fill_values is None:
            return
        if jacobian_retention() != "hold_across_sweeps":
            return
        self.jac_store.pop(state_key, None)  # re-insert at the end: newest last
        self.jac_store[state_key] = (self.last_fill_values, float(f_scaled), u_sha)
        while len(self.jac_store) > 1 and self.jac_store_bytes() > jacobian_store_mb() * 1e6:
            self.jac_store.pop(next(iter(self.jac_store)))

    def _restore_jacobian(self, state_key: bytes | None, u_star: "np.ndarray") -> "float | None":
        """Restore a retained Jacobian into the operator and recompute S.

        Restore a retained J at ``state_key`` into the operator and recompute S with the S-only
        kernel: the derivative fill without its element `jacfwd`. Returns the scaled residual norm
        the fill read, or ``None`` when nothing is retained (or under `refill`). Collective: every
        rank holds its own rows under the same key, because every rank filled together.

        What it replays of `form_jacobian`'s tail, in order: `setValuesCSR` on the same pattern,
        the assemble, the MG coarse operator's PtAP at this state (not lagged) with the rigid
        family, and `setOperators` on both KSPs, so the preconditioner is rebuilt from the restored
        J exactly as from a filled one (the PC is a function of the state, never of the history).

        Args:
            state_key: The state's theta key.
            u_star: The root per node and component.

        Returns:
            The premise norm, or None on a miss.
        """
        if state_key is None or jacobian_retention() != "hold_across_sweeps":
            return None
        hit = self.jac_store.get(state_key)
        if hit is None:
            return None
        _t_fill = time.perf_counter()
        values, f_scaled, u_sha = hit
        if u_sha != self.u_digest(u_star):
            return None  # the same state at another root: a miss, the caller fills
        self.leave_lin_entry()  # the restore goes to `self.mat`: the default pair again
        self.mat.setValuesCSR(self.loc_indptr, self.loc_indices, values)
        self.mat.assemble()
        if self.pc_mg is not None:
            self._coarse = self.mat.PtAP(self._p_mat, result=self._coarse)
            self._coarse.setNearNullSpace(self._coarse_nns)
            for _mg in self._mg_pcs:  # the SNES's, and the derivative path's own
                _mg.getMGCoarseSolve().setOperators(self._coarse, self._coarse)
        self.snes.getKSP().setOperators(self.mat, self.mat)
        self.ksp_adj.setOperators(self.mat, self.mat)
        _t_s = time.perf_counter()
        state = self.state_jit(
            jnp.asarray(self.full_x_of(u_star)),
            self.fields,
            self.dv,
            self.coords,
            self.nc,
            self.geom,
        )
        self.elem_state = tuple(jax.block_until_ready(a) for a in state)
        # the S-only kernel's share of a restore, on its own tick
        self._tick("restore_s", time.perf_counter() - _t_s)
        self.jac_state_key = (state_key, int(self.mat.stateGet()))
        self._log_fill("restore", state_key, _t_fill, u_sha)
        # `per_state`: a restored J is this state's first visit on this path
        self._retain_linearization(state_key, u_sha, f_scaled)
        return f_scaled

    def full_x_of(self, u_star: "np.ndarray") -> np.ndarray:
        """The nodal vector the fill sees for ``u_star``.

        `form_jacobian`'s own `_full_x` of the local PETSc vector, so the S-only kernel reads the
        same bytes.

        Args:
            u_star: The root per node and component.

        Returns:
            The vector.
        """
        xv = self.x.duplicate()
        xv.setArray(self._own_rows(np.asarray(u_star)))
        u = self._full_x(xv)
        xv.destroy()
        return u

    def _log_fill(
        self, caller: str, state_key: bytes | None, t_fill: float, u_sha: "str | None" = None
    ) -> None:
        """One row of `fill_log`, with the root the fill is at digested bitwise.

        One row of `fill_log`, and ``u_sha`` is the root the fill (or restore) is at, digested
        bitwise (`u_digest`), because two fills at one state key can sit at two roots an ulp apart
        (the cold first composed call's forward against every warm repeat's).

        Args:
            caller: The fill's caller.
            state_key: The state's theta key.
            t_fill: The fill's wall [s].
            u_sha: The root's digest.
        """
        self.fill_log.append(
            {
                "caller": caller,
                "key": state_key.hex()[:16] if isinstance(state_key, (bytes, bytearray)) else None,
                "wall": time.perf_counter() - t_fill,
                "u": u_sha,
            }
        )

    def dissipation_u_pullback(
        self,
        u_nodes: "np.ndarray",
        diss_bar: "np.ndarray | None",
        grid: "FOGrid",
        fields: dict,
        coords: "np.ndarray | None" = None,
    ) -> np.ndarray:
        """The velocity part of :meth:`dissipation_elements`' transpose.

        The element-dissipation cotangent ``diss_bar`` (``(n_elems,)``, the full frame) pulled back
        to ``u_bar (n_nodes, 2)`` as a contraction over the retained linearization state on the
        elements this rank owns, add-reduced, identical on every rank.

        Why only the u-part. The element dissipation is ``(4/scyr)·μ·ε²`` averaged over the same
        quadrature points at the same ``(u*, θ)`` the momentum residual was linearised at, so its
        transpose lands on the slots the adjoint's sweep already seeds from ``λ``
        (``(μ̄, ε̄², q̄meas)`` per element per QP), and its θ-pullback is the sweep's own step 6,
        linear in those slots: it rides the sweep's traversal (`parameter_sweep(diss_bar=)`), a
        vector add before step 6 rather than a second walk over the elements. What the sweep never
        forms is the u-part, and the transpose solve needs it before ``λ`` exists: it is part of the
        solve's right-hand side. This is that part, and nothing else: no flow-factor pullback, no
        geometry pullback, no nodal-field cotangents, one ``(n_nodes, 2)`` array reduced where a vjp
        kernel would reduce eleven.

        What it consumes. ``self.geom`` (the install's QP geometry table) and ``self.elem_state``
        (the derivative fill's ``(μ, ∂μ/∂A, ∂μ/∂ε², ∂μ/∂k)``), both the local cover's, read in place
        under the ownership mask as the sweep reads them; the kernel is
        `fo_dissipation_u_cotangent`, memoized on the structure digest so one executable serves
        every state at a pattern. ``S`` must be present: the head calls
        :meth:`ensure_derivative_fill` first, and a call without it raises rather than falling back
        to a re-derivation.

        Args:
            u_nodes: The root per node and component.
            diss_bar: The element dissipation's cotangent, full frame.
            grid: The FO grid.
            fields: The FO fields per node.
            coords: The node coordinates, or None for the grid's.

        Returns:
            ``u_bar``.

        Raises:
            RuntimeError: If the context holds no retained linearization state.
        """
        from jaxmali.runtime.petsc import driving
        from jaxmali.solver.fo.assembly import fo_dissipation_u_cotangent

        _t0 = time.perf_counter()
        u_nodes = np.asarray(u_nodes)
        diss_bar = np.asarray(diss_bar, dtype=np.float64)
        if driving():
            # one verdict for the grid and the fields (`dissipation_elements`' note)
            held = bool(self.grid_installed(grid) and self.fields_installed(fields))
            meta: dict = {
                "same_grid": held,
                "same_fields": held,
                # the held branch's Dirichlet values (`fo_heating_u_dirichlet`)
                "dirichlet_installed": _heating_u_dirichlet() == "installed",
            }
            arrays = {
                "u_nodes": u_nodes,
                "diss_bar": diss_bar,
                "coords": None if coords is None else np.asarray(coords),
            }
            if not held and _heating_u_payload() == "dirichlet":
                # of the grid and fields a worker's kernel reads the Dirichlet values alone (below;
                # `grid` is read on this rank only), so they go alone
                meta["dirichlet_only"] = True
                dvf = fields.get("dirichlet_values")
                arrays["f.dirichlet_values"] = None if dvf is None else np.asarray(dvf)
            elif not held:
                meta["grid"], ga = grid_payload(grid)
                arrays.update(ga)
                meta["fields"], fa = fields_payload("f", fields)
                arrays.update(fa)
            self.served_send(
                "dissipation_u_vjp", meta, arrays, rows=("u_nodes", "coords"), erows=("diss_bar",)
            )
        if self.geom is None or self.elem_state is None:
            raise RuntimeError(
                "dissipation_u_pullback: no retained linearization state on this context — "
                "the thermal pullback contracts over the derivative fill's S and the "
                "install's geometry table, so it must follow `ensure_derivative_fill` at "
                "this u*"
            )
        # at a compact worker's Dirichlet rows when a payload's fields carry them whole
        dv = self._compact_dv(fields.get("dirichlet_values"))
        ogrid, esel, _lsel, _kl = self._owned_selects()
        # The cover with the mask, the sweep's spelling one level up: the kernel walks this rank's
        # local cover and reads the geometry table and S in place; a non-owned element's seed is
        # zeroed, so no per-call gather of the tables to owned rows exists to set the thermal
        # segment's peak. Serial: no mask, the graph unchanged.
        kgrid = ogrid if esel is None else self.local_grid
        mask = None
        if esel is not None:
            mask = np.zeros(int(np.asarray(kgrid.conn).shape[0]), dtype=np.float64)
            mask[np.asarray(self.owned_local)] = 1.0
        xyz = jnp.asarray(kgrid.coords) if coords is None else jnp.asarray(coords)
        key = (
            hashlib.sha256(
                np.asarray(kgrid.conn).tobytes() + np.asarray(kgrid.dirichlet_nodes).tobytes()
            ).digest(),
            dv is not None,
            kgrid.elem_weight is not None,
            kgrid.node_constraint is not None,
            mask is not None,
        )
        memo = getattr(self, "diss_u_vjp", None)
        if memo is None or memo[0] != key:
            mask_j = None if mask is None else jnp.asarray(mask)

            def _kernel(
                u_: "jax.Array",
                xyz_: "jax.Array",
                dv_: "jax.Array",
                ew_: "jax.Array",
                nc_: "jax.Array",
                db_: "jax.Array",
                g_tab: "jax.Array",
                qm_tab: "jax.Array",
                mu_t: "jax.Array",
                le_t: "jax.Array",
            ) -> "jax.Array":
                return fo_dissipation_u_cotangent(
                    u_,
                    kgrid,
                    db_,
                    (g_tab, qm_tab),
                    (mu_t, None, le_t, None),
                    dirichlet_values=dv_,
                    coords=xyz_,
                    elem_weight=ew_,
                    node_constraint=nc_,
                    owned_mask=mask_j,
                )

            memo = (key, jax.jit(_kernel))
            self.diss_u_vjp = memo
        db_cover = diss_bar if esel is None else diss_bar[np.asarray(self._local_elems)]
        out = memo[1](
            jnp.asarray(u_nodes),
            xyz,
            None if dv is None else jnp.asarray(dv),
            None if kgrid.elem_weight is None else jnp.asarray(kgrid.elem_weight),
            None if kgrid.node_constraint is None else jnp.asarray(kgrid.node_constraint),
            jnp.asarray(db_cover),
            self.geom[0],
            self.geom[1],
            self.elem_state[0],
            self.elem_state[2],
        )
        u_b = np.asarray(jax.block_until_ready(out))
        self._diss_vjp_elems_walked = int(np.asarray(kgrid.conn).shape[0])
        self.diss_vjp_elems_owned = int(np.asarray(ogrid.conn).shape[0])
        _t1 = time.perf_counter()
        (red,) = self._reduce_node_rows([u_b], (0,))
        tt = getattr(self, "thermal_timings", None)
        if tt is None:
            tt = {}
            self.thermal_timings = tt
        tt["kernel"] = tt.get("kernel", 0.0) + (_t1 - _t0)
        tt["reduce"] = tt.get("reduce", 0.0) + (time.perf_counter() - _t1)
        return red

    def dissipation_tangent(
        self,
        u_nodes: np.ndarray,
        du_nodes: np.ndarray,
        cell_mask: "np.ndarray",
        selection: "FemGeometrySelection | None",
        lat_arg: tuple | None,
        theta_live: tuple,
        dtheta_live: tuple,
        *,
        live: tuple,
        names: tuple,
        lateral_traced: bool,
        code_key: tuple,
    ) -> np.ndarray:
        """The forward twin of :meth:`dissipation_u_pullback` and of its θ-half at once.

        ``d/dε[diss]`` along ``(du, dθ)`` on the elements this rank owns, insert-gathered to
        ``(n_elems,)``, identical on every rank.

        One call carries both halves because forward mode has nowhere to split them: the transpose
        puts the u-part on the solve's right-hand side (before ``λ`` exists) and the θ-part on the
        sweep (linear in the sweep's slots), and a tangent has neither a right-hand side nor a
        sweep; ``dθ`` and ``du`` enter the same directional derivative of the same closure
        (:func:`assembly.fo_dissipation_of_theta`).

        The reduction is :meth:`dissipation_elements`', not the sweep's: each element's tangent is
        computed by exactly one rank and written into one slot by insert, so no floating-point
        operation crosses a rank boundary and the result is bitwise the concatenation of the ranks'
        own: the same argument the forward export's partition row gates.

        Args:
            u_nodes: The root per node and component.
            du_nodes: The velocity's direction per node and component.
            cell_mask: MALI's cell mask.
            selection: The extension selection, or None.
            lat_arg: The lateral tuple the derivative kernels take.
            theta_live: The live theta entries.
            dtheta_live: Their directions.
            live: The theta entries that are live (not None).
            names: The theta entries' field names.
            lateral_traced: Whether the lateral weight is recomputed in the graph.
            code_key: The kernels' memo key.

        Returns:
            The dissipation's tangent per element.

        Raises:
            RuntimeError: If the context holds no retained linearization state.
        """
        from jaxmali.runtime.petsc import driving, gather_disjoint

        _t_b = time.perf_counter()
        if driving():
            self._derivative_send(
                "diss_tangent",
                {
                    "sel": selection,
                    "live": tuple(live),
                    "names": tuple(names),
                    "lateral_traced": bool(lateral_traced),
                    "code_key": code_key,
                },
                {"u_nodes": u_nodes, "du": du_nodes},
                theta_live,
                dtheta_live,
                lat_arg,
                cell_mask,
            )
        tt = self.thermal_timings if getattr(self, "thermal_timings", None) is not None else {}
        self.thermal_timings = tt
        tt["tangent_bcast"] = tt.get("tangent_bcast", 0.0) + (time.perf_counter() - _t_b)
        _t_k = time.perf_counter()
        code_key = (code_key, _arg_signature(cell_mask, selection))
        self._sweep_kernels(live, names, lateral_traced, code_key)
        _cgrid, cesel, clsel = self._sweep_cover
        lat_arg = self._sweep_lat_arg(lat_arg, cesel, clsel, lateral_traced)
        if self.geom is None or self.elem_state is None:
            raise RuntimeError(
                "dissipation_tangent: no retained linearization state on this context — the "
                "forward twin contracts over the install's geometry table and the derivative "
                "fill's S, so it must follow `ensure_derivative_fill` at this u*"
            )
        out = self._diss_jvp_fn(
            jnp.asarray(u_nodes),
            jnp.asarray(du_nodes, dtype=jnp.float64),
            cell_mask,
            selection,
            lat_arg,
            self.geom[0],
            self.geom[1],
            *self.elem_state,
            tuple(jnp.asarray(t) for t in theta_live),
            tuple(jnp.asarray(t, dtype=jnp.float64) for t in dtheta_live),
        )
        d_cover = np.asarray(jax.block_until_ready(out))
        tt["tangent_kernel"] = tt.get("tangent_kernel", 0.0) + (time.perf_counter() - _t_k)
        _t_r = time.perf_counter()
        d_owned = d_cover if cesel is None else d_cover[np.asarray(self.owned_local)]
        res = gather_disjoint(d_owned, self.owned_elems, self.n_elems_full)
        tt["tangent_gather"] = tt.get("tangent_gather", 0.0) + (time.perf_counter() - _t_r)
        return res

    def dissipation_second_order(
        self,
        u_nodes: np.ndarray,
        du_nodes: np.ndarray,
        diss_bar: np.ndarray,
        cell_mask: "np.ndarray",
        selection: "FemGeometrySelection | None",
        lat_arg: tuple | None,
        theta_live: tuple,
        dtheta_live: tuple,
        *,
        live: tuple,
        names: tuple,
        lateral_traced: bool,
        code_key: tuple,
    ) -> tuple:
        """The second-order derivative of the dissipation's pullback along a direction.

        ``d/dε[∇⟨diss_bar, diss⟩]`` along ``(du, dθ)``:
        ``(u_bar_dot (n_nodes, 2), (θ_bar_dot per live θ))``, evaluated on the elements this rank
        owns and add-reduced.

        The replaced spelling, and the reference the default one is gated against. It walks the
        elements a second time, over the same geometry table and the same ``S`` the residual's
        second-order traversal is already walking, and both terms are pullbacks into the same per-QP
        slots, so they superpose, which is what the first order does (`parameter_sweep(diss_bar=)`).
        The default path therefore seeds `hvp_stage(…, diss_bar=)` and this walk disappears rather
        than shrinking. `JAXMALI_FO_THERMAL_SO=standalone` selects it
        (`thermal_second_order_spelling`), so the two are directly comparable at round-off on one
        tree.

        The scalar is what makes one traversal enough. ``diss_bar`` is the element cotangent the
        heat chain produces, and it is a constant of the linearization: ``_dissipation_to_heat`` is
        linear in the element dissipation with structure-only coefficients, so at a fixed structure
        ``diss_bar`` does not move with θ. Therefore the whole of the element dissipation's
        contribution to the adjoint (the node-space part on the transpose's right-hand side and the
        direct θ-part) is the gradient of one scalar ``Φ = ⟨diss_bar, diss(u, θ)⟩``, and its
        directional derivative is one HVP of that scalar. Exactly the shape :meth:`hvp_stage` has
        for ``Ψ = ⟨λ, F(u, θ)⟩``, one export over.

        The ownership mask rides the cotangent, not the closure: ``diss_bar`` is multiplied by this
        rank's 0/1 element indicator before the call, so a ghost contributes an exact zero to every
        gradient slot and the ranks' partial gradients add to the whole: the sweep's own argument (a
        shared parameter is reached by elements several ranks walk, so the reduction is add and not
        insert).

        Args:
            u_nodes: The root per node and component.
            du_nodes: The velocity's direction per node and component.
            diss_bar: The element dissipation's cotangent, full frame.
            cell_mask: MALI's cell mask.
            selection: The extension selection, or None.
            lat_arg: The lateral tuple the derivative kernels take.
            theta_live: The live theta entries.
            dtheta_live: Their directions.
            live: The theta entries that are live (not None).
            names: The theta entries' field names.
            lateral_traced: Whether the lateral weight is recomputed in the graph.
            code_key: The kernels' memo key.

        Returns:
            ``(u_bar_dot, theta_bar_dot per live entry)``.
        """
        from jaxmali.runtime.petsc import driving

        _t_b = time.perf_counter()
        if driving():
            self._derivative_send(
                "diss_so",
                {
                    "sel": selection,
                    "live": tuple(live),
                    "names": tuple(names),
                    "lateral_traced": bool(lateral_traced),
                    "code_key": code_key,
                },
                {"u_nodes": u_nodes, "du": du_nodes, "diss_bar": diss_bar},
                theta_live,
                dtheta_live,
                lat_arg,
                cell_mask,
            )
        tt = self.thermal_timings if getattr(self, "thermal_timings", None) is not None else {}
        self.thermal_timings = tt
        tt["so_bcast"] = tt.get("so_bcast", 0.0) + (time.perf_counter() - _t_b)
        _t_k = time.perf_counter()
        code_key = (code_key, _arg_signature(cell_mask, selection))
        self._sweep_kernels(live, names, lateral_traced, code_key)
        _cgrid, cesel, clsel = self._sweep_cover
        lat_arg = self._sweep_lat_arg(lat_arg, cesel, clsel, lateral_traced)
        db = np.asarray(diss_bar, dtype=np.float64)
        if cesel is not None:
            db = db[np.asarray(self._local_elems)] * np.asarray(self._sweep_owned_mask)
        out = self._diss_so_fn(
            jnp.asarray(u_nodes),
            jnp.asarray(du_nodes, dtype=jnp.float64),
            jnp.asarray(db),
            cell_mask,
            selection,
            lat_arg,
            tuple(jnp.asarray(t) for t in theta_live),
            tuple(jnp.asarray(t, dtype=jnp.float64) for t in dtheta_live),
        )
        flat = [np.asarray(jax.block_until_ready(x)) for x in out]
        tt["so_kernel"] = tt.get("so_kernel", 0.0) + (time.perf_counter() - _t_k)
        _t_r = time.perf_counter()
        red = self._reduce_node_rows(flat, (0,))  # the u-part by rows
        tt["so_reduce"] = tt.get("so_reduce", 0.0) + (time.perf_counter() - _t_r)
        return red[0], tuple(red[1:])

    # ---- the adjoint's parameter sweep, partitioned --------------------------------
    # The one pure-JAX kernel in the adjoint chain. Run on rank 0 alone over the full-domain
    # residual, it would be nearly the whole of a warm adjoint while the workers sleep, and
    # adjoint-over-forward would degrade with every rank added, while the forward's Jacobian
    # assembly divides by the rank count.
    #
    # The shape is `dissipation_elements`', one level up, and the reduction is the part that
    # differs. There each element's value is consumed once, so the reassembly is insert and
    # reassociates nothing. Here the ranks' element sets are still disjoint and the parameters they
    # reach are shared (a cell's thickness enters every element of its column), so each rank returns
    # a partial sum over the whole parameter space and the reassembly is add
    # (`runtime.petsc.reduce_add`, rank-ordered). Insert here would keep one rank's share of every
    # boundary cell and discard the others: a wrong gradient only at the partition boundary, which
    # no norm, no shape check and no other gate can see.
    #
    # Why the partition is exact in exact arithmetic. F is a sum over elements (volume + basal +
    # lateral, all `segment_sum`), and the two operations that follow it are linear in that sum: the
    # capacity blend `(1-w)*F + w*u` and the SDBC zeroing. So `F = sum_r F_r` up to the affine `w*u`
    # term, which carries no theta-dependence at all and therefore contributes nothing to this vjp,
    # and `(dF/dtheta)^T lam = sum_r (dF_r/dtheta)^T lam` with the full lam on every rank. The set
    # is `owned` (the partition of unity), never `incident`, the cover the assembly needs: a
    # boundary element contributes to rows two ranks own, and its dF/dtheta must be counted exactly
    # once.
    #
    # What is not bitwise, measured rather than claimed: the per-rank vjp runs at the rank's element
    # count, so XLA fuses it differently, and the cross-rank sum reassociates what one rank's
    # reduction did in one order. The gate bands it against an in-row eager-vs-jit control and fires
    # a negative control.

    def sweep_environment(self, static: "FOStatic", fem_parts: tuple, key: bytes) -> None:
        """Give the context what the theta residual needs beyond the local grid.

        Give this context (and, when driving, every worker) what
        :func:`assembly.fo_residual_of_theta` needs beyond the local grid.

        `fem_parts` is `(columns, tri_cells, tri_vertex)` (the three FEM arrays a local grid cannot
        reconstruct) and `static` is the per-template :class:`FOStatic`. Keyed on the head's
        `ctx_key`, which is the identity the compiled sweep is already memoized on, so this travels
        once per structure rather than once per adjoint.

        A worker gets here through the `sweep_setup` command; a replicated rank and np=1 get here
        from their own head with no broadcast at all.

        Args:
            static: The FO head's static: the structure the construction found.
            fem_parts: ``(columns, tri_cells, tri_vertex)``.
            key: The environment's key.
        """
        from jaxmali.runtime.petsc import driving

        if key == self._sweep_setup_key:
            return
        if driving():
            cols, tri_cells, tri_vertex = fem_parts
            self.served_send(
                "sweep_setup",
                {"static": static, "key": key},
                {
                    "columns": np.asarray(cols),
                    "tri_cells": np.asarray(tri_cells),
                    "tri_vertex": np.asarray(tri_vertex),
                },
            )
        self._sweep_static = static
        self._sweep_fem_parts = tuple(np.asarray(a) for a in fem_parts)
        self._sweep_setup_key = key
        # a new structure invalidates the compiled sweep with it
        self.sweep_fn = None
        self.sweep_key = None

    def _sweep_fem(self, owned_only: bool = True) -> "FOSweepFem":
        """The sweep's FEM data for this rank's owned elements.

        The :class:`assembly.FOSweepFem` for this rank's owned elements, built by one rule on every
        rank so the served and replicated shapes cannot construct different closures.
        ``owned_only=False`` gives the cover's own connectivity: what the cotangent kernel, which
        walks the local cover under an ownership mask, reads.

        `node_cell` is recovered as `columns[node_column]` rather than shipped: `FOGrid.node_column`
        is `searchsorted(fg.columns, fg.node_cell)` over a sorted-unique `columns`, so the inverse
        is exact and `columns` is one entry per column instead of one per node.

        Args:
            owned_only: Whether only the owned elements are kept.

        Returns:
            The sweep's FEM data.

        Raises:
            RuntimeError: Before `sweep_environment`.
        """
        from jaxmali.solver.fo.assembly import FOSweepFem

        lg = self.local_grid
        parts = self._sweep_fem_parts
        if parts is None:
            raise RuntimeError("the sweep's FEM parts arrive with `sweep_environment`")
        cols, tri_cells, tri_vertex = parts
        return FOSweepFem(
            node_cell=np.asarray(cols)[np.asarray(lg.node_column)],
            node_level=np.asarray(lg.node_level),
            node_real=None if lg.node_real is None else np.asarray(lg.node_real),
            conn=np.asarray(lg.conn)[self.owned_local] if owned_only else np.asarray(lg.conn),
            dirichlet_nodes=np.asarray(lg.dirichlet_nodes),
            tri_cells=tri_cells,
            tri_vertex=tri_vertex,
            lateral_elems=self._full_lateral[0],
            lateral_sides=self._full_lateral[1],
        )

    def _owned_selects(self) -> tuple:
        """`(owned_grid, elem_select, lateral_select, keep_lateral_owned)` for this rank.

        The owned subset of the local cover, through `subset_elements`, the one element-restriction
        rule in this tree.

        The branch is on the owned set, not on the rank count, exactly as `dissipation_elements`
        branches: the serial path is "there is nothing to partition" rather than "size happens to be
        1". Two things follow. At np=1 the selects are None, `fo_residual_of_theta` emits the graph
        it always emitted, and the sweep is the pre-partition sweep bitwise, which is what lets the
        partitioned path be the only path. And a single-process gate can drive the shipping method
        with an injected owned set, so the partition has a row that needs no MPI at all.

        Returns:
            ``(owned_grid, elem_select, lateral_select, keep_lateral_owned)``.
        """
        base = self.local_grid
        ogrid, _f, _kb, keep_lat = _subset_elements(base, {}, self.owned_local)
        if int(np.asarray(ogrid.conn).shape[0]) == int(self.n_elems_full):
            return ogrid, None, None, keep_lat
        return ogrid, self.owned_elems, np.asarray(self._keep_lateral)[keep_lat], keep_lat

    def parameter_sweep(
        self,
        u_nodes: np.ndarray,
        lam: np.ndarray,
        cell_mask: "np.ndarray",
        selection: "FemGeometrySelection | None",
        lat_arg: tuple | None,
        theta_live: tuple,
        *,
        live: tuple,
        names: tuple,
        lateral_traced: bool,
        code_key: tuple,
        diss_bar: "np.ndarray | None" = None,
    ) -> tuple:
        """The parameter sweep at the installed linearization point, summed across ranks.

        ``(dF/dtheta)^T lam`` at the installed linearization point, evaluated on the elements this
        rank owns and add-reduced across ranks: one array per entry of ``live``, full length in the
        parameter's own space and identical on every rank. The minus sign stays the caller's.

        ``diss_bar`` (``(n_elems,)``, the full frame, or None) superposes the element dissipation's
        θ-pullback onto this traversal: the thermal node's heating cotangent lands on the same
        per-QP slots the sweep seeds from ``lam``, and the θ-chain below those slots is linear, so
        it is a vector add inside the kernel, restricted to the owned elements exactly as the
        cotangent is, and ships with the command. The returned arrays then carry
        ``(dF/dtheta)^T lam`` plus the dissipation's θ-part seeded by ``diss_bar``; the head negates
        the whole and therefore hands the seed in as ``-d̄`` (a direct term).

        See the block comment above for the partition's exactness argument and for why the reduction
        is add rather than `dissipation_elements`' insert.

        ``lam`` and ``u_nodes`` are not broadcast: :meth:`linear_solve` already scatters the
        transpose solution to every rank (`Scatter.toAll`, the same gather `_form_function` does for
        x), and every rank was handed ``u_star`` by the command that produced it, so both are
        already here and bitwise. Rank 0 sends a fingerprint of each and a worker refuses a
        mismatch: a stale stash would differentiate at the wrong linearization point and return a
        plausible wrong gradient rather than an error.

        The two arrays that do not follow the grid are restricted here, host-side: the variant
        path's `lat_arg` carries the full-frame lateral nodes, lateral weight and element weight
        (the head builds them off the full grid), and a rank must apply its own. The in-graph twins
        (the element and lateral weights recomputed from theta) are restricted inside the closure by
        `elem_select` / `lateral_select` for the same reason.

        Args:
            u_nodes: The root per node and component.
            lam: The transpose solution per node and component.
            cell_mask: MALI's cell mask.
            selection: The extension selection, or None.
            lat_arg: The lateral tuple the derivative kernels take.
            theta_live: The live theta entries.
            live: The theta entries that are live (not None).
            names: The theta entries' field names.
            lateral_traced: Whether the lateral weight is recomputed in the graph.
            code_key: The kernels' memo key.
            diss_bar: The element dissipation's cotangent, full frame, or None.

        Returns:
            ``(dF/dtheta)^T lam`` per live entry.

        Raises:
            RuntimeError: If no transpose solution is stashed, or it is not the driver's, or no
                linearization state is retained.
        """
        from jaxmali.runtime.petsc import driving, reduce_add

        # Where the sweep's own time goes. The partitioned sweep does not divide by the rank count,
        # and the three candidates are not separable from the outside: the theta->fields map is not
        # partitioned (every rank runs it full-mesh, which is what keeps the payload small), the
        # transport is a broadcast per adjoint, and the add reduction gathers `size` x the parameter
        # payload. Reported through `sweep_timings`, never asserted here.
        _t_bcast = time.perf_counter()
        u_nodes = np.asarray(u_nodes)
        lam = np.asarray(lam)
        if driving():
            meta: dict = {
                "sel": selection,
                "live": tuple(live),
                "names": tuple(names),
                "lateral_traced": bool(lateral_traced),
                "code_key": code_key,
                "n_lat": 0 if lat_arg is None else len(lat_arg),
                "fp": (_fingerprint(u_nodes), _fingerprint(lam)),
                "has_diss": diss_bar is not None,
            }
            arrays = {"cell_mask": np.asarray(cell_mask)}
            if diss_bar is not None:
                arrays["diss"] = np.asarray(diss_bar, dtype=np.float64)
            for i, t in enumerate(theta_live):
                arrays[f"th{i}"] = np.asarray(t)
            if lat_arg is not None:
                for i, a in enumerate(lat_arg):
                    cast("dict", arrays)[f"lat{i}"] = None if a is None else np.asarray(a)
            self.served_send("sweep", meta, arrays, erows=("diss",))
        if self.lam_stash is None:
            raise RuntimeError(
                "parameter_sweep: no transpose solution is stashed on this context — "
                "the sweep must follow the `linear_solve` that produced its lambda"
            )
        got = (self._fp(self.lam_stash[0]), self._fp(self.lam_stash[1]))
        want = (self._fp(u_nodes), self._fp(lam))
        if got != want:
            raise RuntimeError(
                f"parameter_sweep: this rank's stashed (u*, lambda) {got} is not the "
                f"driver's {want} — the sweep would differentiate at a DIFFERENT "
                "linearization point on this rank and return a plausible wrong gradient"
            )
        self.sweep_timings["bcast"] = (
            self.sweep_timings.get("bcast", 0.0) + time.perf_counter() - _t_bcast
        )
        _t_k = time.perf_counter()
        code_key = (code_key, _arg_signature(cell_mask, selection))
        ogrid, esel, _lsel = self._sweep_kernels(live, names, lateral_traced, code_key)
        cgrid, cesel, clsel = self._sweep_cover
        lat_arg = self._sweep_lat_arg(lat_arg, cesel, clsel, lateral_traced)
        self._n_sweeps += 1
        if self.geom is None or self.elem_state is None:
            raise RuntimeError(
                "parameter_sweep: no retained linearization state on this context — the "
                "sweep consumes the geometry table the install hoisted and the state the "
                "derivative fill left, so it must follow the `linear_solve` at this u*"
            )
        # the dissipation's cotangent on the cover the kernel walks; None keeps the sweep's own
        # graph (a None argument is an empty pytree to `jit`)
        if diss_bar is None:
            diss_cover = None
        else:
            db = np.asarray(diss_bar, dtype=np.float64)
            diss_cover = jnp.asarray(db if cesel is None else db[cesel])
        _a = (
            jnp.asarray(u_nodes),
            jnp.asarray(lam),
            cell_mask,
            selection,
            lat_arg,
            diss_cover,
            self.geom[0],
            self.geom[1],
            *self.elem_state,
            *[jnp.asarray(t) for t in theta_live],
        )
        # The denominator of the cost model's ratio: the retained-table sweep, which is what stage
        # 3's `jvp` is compared against. Off the default path.
        kernel = _compiled(self.sweep_fn, "sweep")
        pulled = kernel(*_a)
        #: walked is the cover the kernel traversed, recorded from the grid the kernel was handed
        #: (`dissipation_elements`' `diss_elems_walked` convention); owned is what this rank
        #: contributed; the partition of unity is asserted on it
        self._sweep_elems_walked = int(np.asarray(cgrid.conn).shape[0])
        self.sweep_elems_owned = int(np.asarray(ogrid.conn).shape[0])
        flat = [np.asarray(jax.block_until_ready(x)) for x in pulled]
        self.sweep_timings["kernel"] = (
            self.sweep_timings.get("kernel", 0.0) + time.perf_counter() - _t_k
        )
        _t_r = time.perf_counter()
        out = tuple(reduce_add(flat))
        self.sweep_timings["reduce"] = (
            self.sweep_timings.get("reduce", 0.0) + time.perf_counter() - _t_r
        )
        return out

    # ---- one closure, four derivative kernels -----------------------------------
    # The same argument that partitions the vjp partitions the tangent and the HVP: F is a sum over
    # elements and every kernel here is linear in that sum: (dF/dtheta) dtheta is a sum of
    # per-element jvps (a node vector, add-reduced), d/deps[J^T lam] likewise, and
    # d/deps[(dF/dtheta)^T lam] is the sweep's own shape. Built on the full grid on rank 0 they
    # would be a full-domain jvp with every worker idle. The one closure a rank builds on its owned
    # elements serves all four; they are compiled together and invalidated together with
    # `sweep_key`.
    #
    # What travels: the vjp keeps the stash-and-fingerprint (u*, lambda are already on every rank
    # from the transpose solve). The three other entries broadcast their vectors instead: the
    # tangent's jvp runs before its linear solve, so nothing has stashed u* for it, and the HVP's
    # stages interleave three solves whose scatters would each overwrite the stash. A vector is
    # small against the kernels; ticked in `sweep_timings["bcast"]`.

    def _sweep_kernels(
        self, live: tuple, names: tuple, lateral_traced: bool, code_key: tuple
    ) -> tuple:
        """The owned-element closure and its four compiled kernels.

        The owned-element closure and its four compiled kernels, rebuilt together when the key
        moves. Returns ``(owned_grid, elem_select, lateral_select)``: what the per-call lateral
        restriction needs. The retained spelling's second-order kernel is `_second_order_kernel`'s,
        memoised beside this key on the direction's support.

        Args:
            live: The theta entries that are live (not None).
            names: The theta entries' field names.
            lateral_traced: Whether the lateral weight is recomputed in the graph.
            code_key: The kernels' memo key.

        Returns:
            The owned-element closure's selections and its compiled kernels.

        Raises:
            NotImplementedError: If the taped spelling is handed a dissipation seed.
            RuntimeError: If a replaced spelling finds no θ-residual closure.
        """
        from jaxmali.solver.fo.assembly import (
            fo_dissipation_of_theta,
            fo_dissipation_tangent_of_theta,
            fo_residual_cotangent_of_theta,
            fo_residual_tangent_of_theta,
        )

        # The key is the structure. `code_key` is the head's pattern digest plus the presence
        # pattern of the lateral tuple; the lateral capacity is this context's own term, because the
        # padded map's shape is what the executable specialises on and it moves only when the
        # sideset outgrows its power of two (counted in `n_lateral_shapes`). A key carrying the
        # capacity-constraint set or the unpadded lateral count, both of which move at nearly every
        # step, would re-trace the sweep at every backward step.
        #
        # And the key carries the call signature: `code_key` arrives from the four entry points
        # wrapped with `_arg_signature(cell_mask, selection)`, the pytree structure and every leaf's
        # shape and dtype, i.e. what the retained wrapper's own cache keys on. Without it a
        # selection whose length moves would make the retained wrapper re-trace anyway and keep
        # every trace. `FOBackend.kernel_selection` pads that selection so the signature is
        # constant at a pattern; this key makes a moving signature a rebuild, never a leak.
        #
        # And the spelling pair: a selector change is a rebuild, so the two spellings of one order
        # can be run back to back on one context.
        spell_t, spell_h = derivative_spellings()
        key = (
            code_key,
            tuple(live),
            bool(lateral_traced),
            int(self.lat_capacity) if lateral_traced else None,
            spell_t,
            spell_h,
        )
        if self.sweep_key == key and self.sweep_fn is not None and self._sweep_grid is not None:
            return self._sweep_grid
        ogrid, esel, lsel, _keep_lat = self._owned_selects()
        part = dict(
            lateral_traced=bool(lateral_traced),
            elem_select=esel,
            lateral_select=lsel,
            n_elems_full=self.n_elems_full,
        )
        # `remat=True`: the HVP's reverse stages are memory-bound on stored per-element
        # intermediates (`map_elements`); forward mode (the tangent) is unaffected by it. The
        # closure is built over the cover under the ownership masks, the cotangent kernel's shape,
        # so the four kernels one factory builds share one convention and one padded lateral tuple;
        # `rot` is defined after the cover and its masks below.
        #
        # The adjoint's sweep consumes the retained linearization state. `jax.vjp` over `rot` would
        # re-derive, at a u* the adjoint already holds, the QP geometry the forward hoisted per
        # state and everything after it, then transpose the lot. `fo_residual_cotangent` takes the
        # context's own geometry table (`geom`) as an input, differentiates only the physics half
        # per block and pulls the geometry back in closed form from the table.
        #
        # The cotangent kernel walks the local cover under an ownership mask. Built over the owned
        # subgrid, it would gather the cover tables to owned rows inside the jit on every call, a
        # transient that would be each rank's backward-pass peak. The cover is a few percent larger
        # than the owned set; walking it with a non-owned element's cotangent zeroed on the element
        # axis reads the tables in place and leaves every partial sum bitwise the subgrid kernel's
        # (exact zeros interleaved in the same reduction order). The serial path (the owned set is
        # the local grid) passes no mask and emits the graph every banked digest was made with.
        lgrid = self.local_grid
        if esel is None:
            cot_grid, cot_part, mask, lmask = ogrid, part, None, None
        else:
            n_local = int(np.asarray(lgrid.conn).shape[0])
            mask = np.zeros(n_local, dtype=np.float64)
            mask[np.asarray(self.owned_local)] = 1.0
            # The lateral mask is not closed over on the traced path: it is per row of the sideset,
            # which moves per state, and it travels padded in the lateral tuple (`_sweep_lat_arg`).
            # The variant (untraced) path keeps the closed-over copy; that path re-traces per state.
            lmask = (
                None if lateral_traced else mask[np.asarray(lgrid.lateral_elems, dtype=np.int64)]
            )
            cot_grid = lgrid
            cot_part = dict(
                lateral_traced=bool(lateral_traced),
                elem_select=np.asarray(self._local_elems),
                lateral_select=np.asarray(self._keep_lateral),
                n_elems_full=self.n_elems_full,
            )
        static = self._sweep_structure()
        blk = self._derivative_block_kw()
        cot = fo_residual_cotangent_of_theta(
            static,
            cot_grid,
            self._sweep_fem(owned_only=esel is None),
            tuple(live),
            tuple(names),
            owned_mask=mask,
            lateral_owned_mask=lmask,
            fold_nodes=self._fold_nodes(),
            **cot_part,
            **blk,
        )
        # ---- the thermal export's forward and second-order kernels ----------------
        # The element dissipation is the only expensive term of `solve_thermal`'s three thermal
        # outputs, and its first-order transpose is already split across this factory (`_vjp`'s
        # `diss_bar=` seed) and `dissipation_u_pullback`. Forward mode and second order have no such
        # split available (there is no sweep for a tangent to ride and the state map's own curvature
        # is wanted), so both are ordinary AD of one closure, `fo_dissipation_of_theta`, built here
        # over the same cover, the same `cot_part` and the same key as the four residual kernels.
        # The ownership masks are not inside it: forward mode selects the rank's owned rows of the
        # element output (an insert gather, `dissipation_elements`' own reduction), second order is
        # seeded with a cotangent already zeroed on the ghosts.
        d_tan = fo_dissipation_tangent_of_theta(
            static,
            cot_grid,
            self._sweep_fem(owned_only=esel is None),
            tuple(live),
            tuple(names),
            fold_nodes=self._fold_nodes(),
            **cot_part,
            **blk,
        )
        d_of_remat = fo_dissipation_of_theta(
            static,
            cot_grid,
            self._sweep_fem(owned_only=esel is None),
            tuple(live),
            tuple(names),
            remat=True,
            fold_nodes=self._fold_nodes(),
            **cot_part,
        )

        def _diss_jvp(
            u_s: "jax.Array",
            du_: "jax.Array",
            cell_m_: "jax.Array",
            sel_: "FemGeometrySelection | None",
            lat_: tuple | None,
            g_tab: "jax.Array",
            qm_tab: "jax.Array",
            mu_t: "jax.Array",
            la_t: "jax.Array",
            le_t: "jax.Array",
            lk_t: "jax.Array",
            prim: tuple,
            tg: tuple,
        ) -> "jax.Array":
            """The dissipation's tangent per element of the cover.

            d/deps[diss] along (du, dtheta), per element of the cover, over the retained tables
            (the install's geometry and the fill's S): the forward twin of
            `fo_dissipation_u_cotangent`, not `jax.jvp` of the closure. The closure's jvp is what
            the cross-implementation row holds it to.

            Args:
                u_s: The root per node and component.
                du_: The velocity's direction.
                cell_m_: MALI's cell mask.
                sel_: The extension selection, or None.
                lat_: The lateral tuple, or None.
                g_tab: The geometry table's gradients.
                qm_tab: Its measure.
                mu_t: The viscosity at each QP.
                la_t: Its partial in the flow factor.
                le_t: Its partial in the effective strain.
                lk_t: Its partial in the stiffening log.
                prim: The live theta entries.
                tg: Their directions.

            Returns:
                The tangent per element.
            """
            return d_tan(
                u_s,
                du_,
                cell_m_,
                sel_,
                lat_,
                (g_tab, qm_tab),
                (mu_t, la_t, le_t, lk_t),
                tuple(prim),
                tuple(tg),
            )

        def _diss_so(
            u_s: "jax.Array",
            du_: "jax.Array",
            dbar_: "jax.Array",
            cell_m_: "jax.Array",
            sel_: "FemGeometrySelection | None",
            lat_: tuple | None,
            prim: tuple,
            tg: tuple,
        ) -> tuple:
            """The second-order dissipation pullback per element of the cover.

            d/deps[grad<dbar, diss>] along (du, dtheta) — the u-part (n_nodes, 2)
            and one array per live theta, i.e. Both halves of the element
            dissipation's second derivative from one traversal. `dbar_` is the
            element cotangent already multiplied by this rank's ownership mask, so
            a ghost contributes an exact zero to every gradient slot.

            Args:
                u_s: The root per node and component.
                du_: The velocity's direction.
                dbar_: The element cotangent, masked to the owned elements.
                cell_m_: MALI's cell mask.
                sel_: The extension selection, or None.
                lat_: The lateral tuple, or None.
                prim: The live theta entries.
                tg: Their directions.

            Returns:
                The u-part and one array per live entry.
            """
            n = 1 + len(prim)

            def grads(uu: "jax.Array", *la: "jax.Array") -> tuple:
                return jax.grad(
                    lambda w, *aa: jnp.vdot(dbar_, d_of_remat(w, cell_m_, sel_, lat_, *aa)),
                    argnums=tuple(range(n)),
                )(uu, *la)

            return jax.jvp(grads, (u_s, *tuple(prim)), (du_, *tuple(tg)))[1]

        self._diss_jvp_fn = jax.jit(_diss_jvp)
        self._diss_so_fn = jax.jit(_diss_so)
        del part  # the owned-subgrid closure's arguments: no kernel is built over it
        self._sweep_owned_mask = mask
        self._sweep_cover = (
            cot_grid,
            None if esel is None else np.asarray(self._local_elems),
            None if esel is None else np.asarray(self._keep_lateral),
        )

        def _vjp(
            u_s: "jax.Array",
            lam_: "jax.Array",
            cell_m_: "jax.Array",
            sel_: "FemGeometrySelection | None",
            lat_: tuple | None,
            diss_: "jax.Array | None",
            g_tab: "jax.Array",
            qm_tab: "jax.Array",
            mu_t: "jax.Array",
            la_t: "jax.Array",
            le_t: "jax.Array",
            lk_t: "jax.Array",
            *live_args: "jax.Array",
        ) -> tuple:
            # the table and the state are the local cover's (every rank hoists and fills its own)
            # and so is the kernel's grid; `diss_` is the element dissipation's cotangent on the
            # cover's elements or None; `jit` caches both shapes, the None one being the graph this
            # kernel always emitted.
            return cot(
                u_s,
                lam_,
                cell_m_,
                sel_,
                lat_,
                (g_tab, qm_tab),
                (mu_t, la_t, le_t, lk_t),
                *live_args,
                diss_bar=diss_,
            )

        # The replaced spellings, selectable. `rot` is the θ-residual closure over the same cover
        # under the same masks: what the closure tangent and the taped HVP stages differentiate, and
        # what the two cross-implementation rows hold the default kernels to. Built only when a
        # replaced spelling is selected: the default path emits exactly the graphs it emitted before
        # the seam existed.
        rot = None
        if spell_t == "closure" or spell_h == "taped":
            from jaxmali.solver.fo.assembly import fo_residual_of_theta

            rot = fo_residual_of_theta(
                static,
                cot_grid,
                self._sweep_fem(owned_only=esel is None),
                tuple(live),
                tuple(names),
                remat=True,
                owned_mask=mask,
                lateral_owned_mask=lmask,
                fold_nodes=self._fold_nodes(),
                **cot_part,
            )

        if spell_t == "retained":
            # The tangent consumes the retained state too: `fo_residual_tangent` over the install's
            # table and the fill's S, pushed forward through the θ-state map's jvp: the geometry's
            # tangent in closed form, the law's partials from S, no geometry rebuild and no law
            # re-evaluation. No default kernel differentiates the θ-residual closure: the HVP's
            # stages are jvps over the cotangent kernel's recompute mode (below), and the closure
            # survives for the replaced spellings and as the cost model's primal
            # (`sweep_primal_walls`).
            tan = fo_residual_tangent_of_theta(
                static,
                cot_grid,
                self._sweep_fem(owned_only=esel is None),
                tuple(live),
                tuple(names),
                owned_mask=mask,
                lateral_owned_mask=lmask,
                fold_nodes=self._fold_nodes(),
                **cot_part,
                **blk,
            )

            def _jvp(
                u_s: "jax.Array",
                cell_m_: "jax.Array",
                sel_: "FemGeometrySelection | None",
                lat_: tuple | None,
                g_tab: "jax.Array",
                qm_tab: "jax.Array",
                mu_t: "jax.Array",
                la_t: "jax.Array",
                le_t: "jax.Array",
                lk_t: "jax.Array",
                prim: tuple,
                tg: tuple,
            ) -> "jax.Array":
                # the tangent over the retained tables; `jax.jvp` of `rot` is what it replaces and
                # what the cross-implementation row holds it to
                return tan(
                    u_s,
                    cell_m_,
                    sel_,
                    lat_,
                    (g_tab, qm_tab),
                    (mu_t, la_t, le_t, lk_t),
                    tuple(prim),
                    tuple(tg),
                )

        else:
            if rot is None:
                raise RuntimeError("the closure spelling differentiates the θ-residual closure")

            def _jvp(
                u_s: "jax.Array",
                cell_m_: "jax.Array",
                sel_: "FemGeometrySelection | None",
                lat_: tuple | None,
                g_tab: "jax.Array",
                qm_tab: "jax.Array",
                mu_t: "jax.Array",
                la_t: "jax.Array",
                le_t: "jax.Array",
                lk_t: "jax.Array",
                prim: tuple,
                tg: tuple,
            ) -> "jax.Array":
                # The closure spelling: `jax.jvp` over the θ-residual closure, the geometry rebuilt
                # and the law re-evaluated under the tangent. The six tables are accepted and
                # ignored so the call site in `parameter_tangent` is one for both spellings.
                return jax.jvp(
                    lambda *la: rot(u_s, cell_m_, sel_, lat_, *la), tuple(prim), tuple(tg)
                )[1]

        if spell_h == "recompute":
            # The HVP's second-order stages are forward mode over the explicit transpose. `jax.jvp`
            # of a `jax.vjp` over the element scan under `remat` is a reverse pass with its tape.
            # `cot_rc` is the cotangent kernel in recompute mode: the geometry and the linearization
            # state formed in-graph per block, so it is a pure function of (u*, θ, λ) whose jvp
            # along (du, dλ, dθ) is the second derivative wanted: forward over an explicit
            # contraction, no tape. `rot` stays for the cost model's primal.
            cot_rc = fo_residual_cotangent_of_theta(
                static,
                cot_grid,
                self._sweep_fem(owned_only=esel is None),
                tuple(live),
                tuple(names),
                owned_mask=mask,
                lateral_owned_mask=lmask,
                u_cotangent=True,
                fold_nodes=self._fold_nodes(),
                **cot_part,
                **blk,
            )

            def _hvp2(
                u_s: "jax.Array",
                du_: "jax.Array",
                lam_: "jax.Array",
                cell_m_: "jax.Array",
                sel_: "FemGeometrySelection | None",
                lat_: tuple | None,
                diss_: "jax.Array | None",
                prim: tuple,
                tg: tuple,
            ) -> "jax.Array":
                """The tangent of the residual's transpose product per element of the cover.

                d/deps[J^T lam] along (du, dtheta), `lam` a traced argument, never a closure
                (capturing it would key the executable to one cotangent). J^T lam is the u-cotangent
                the recomputing kernel returns.

                `diss_` superposes the element dissipation's second-order u-part on the same
                traversal: the heating export's cotangent lands on the slots `lam` already seeds
                (`_retained_cotangent_block`'s step 5b), so the seed rides into `u_bar` and its jvp
                is the term: the second order's exact analogue of `parameter_sweep(diss_bar=)`.
                `None` keeps the graph this kernel always emitted.

                Args:
                    u_s: The root per node and component.
                    du_: The velocity's direction.
                    lam_: The transpose solution.
                    cell_m_: MALI's cell mask.
                    sel_: The extension selection, or None.
                    lat_: The lateral tuple, or None.
                    diss_: The dissipation cotangent, masked to the owned elements, or None.
                    prim: The live theta entries.
                    tg: Their directions.

                Returns:
                    ``d/deps[J^T lam]``.
                """

                def jt_lam(uu: "jax.Array", *la: "jax.Array") -> "jax.Array":
                    _, u_bar = cot_rc(
                        uu, lam_, cell_m_, sel_, lat_, None, None, *la, diss_bar=diss_
                    )
                    return u_bar

                _, d_jt = jax.jvp(jt_lam, (u_s, *tuple(prim)), (du_, *tuple(tg)))
                return d_jt

            def _hvp3(
                u_s: "jax.Array",
                lam_: "jax.Array",
                du_: "jax.Array",
                dlam_: "jax.Array",
                cell_m_: "jax.Array",
                sel_: "FemGeometrySelection | None",
                lat_: tuple | None,
                diss_: "jax.Array | None",
                prim: tuple,
                tg: tuple,
            ) -> tuple:
                """d/deps[(dF/dtheta)^T lam] with both lam and the root moving.

                And, with `diss_`, the element dissipation's second-order theta-part on the same
                traversal. The dissipation's pullback does not involve `lam`, so the dlam direction
                contributes nothing to it and the two terms cannot mix.

                Args:
                    u_s: The root per node and component.
                    lam_: The transpose solution.
                    du_: The velocity's direction.
                    dlam_: The transpose solution's direction.
                    cell_m_: MALI's cell mask.
                    sel_: The extension selection, or None.
                    lat_: The lateral tuple, or None.
                    diss_: The dissipation cotangent, masked to the owned elements, or None.
                    prim: The live theta entries.
                    tg: Their directions.

                Returns:
                    One array per live entry.
                """

                def grad_theta(uu: "jax.Array", lv: "jax.Array", *la: "jax.Array") -> tuple:
                    theta_bar, _ = cot_rc(
                        uu, lv, cell_m_, sel_, lat_, None, None, *la, diss_bar=diss_
                    )
                    return theta_bar

                return jax.jvp(grad_theta, (u_s, lam_, *tuple(prim)), (du_, dlam_, *tuple(tg)))[1]

        elif spell_h == "retained":
            # The retained spelling: one kernel returns both second-order residual terms along (du,
            # dθ) at fixed λ: `d/dε[Jᵀλ]` (stage 2's residual half) and `d/dε[(dF/dθ)ᵀλ]`'s (du,
            # dθ)-part (stage 3 without its dλ term), as `jax.jvp` per block of the retained
            # cotangent body with the tables' tangents in closed form: the geometry's from the
            # first-order table (`geometry_tangent`), the state's from S (`state_tangent`). No
            # geometry rebuild, no law re-evaluation, no recompute. Stage 3's dλ term is linear:
            # `(dF/dθ)ᵀ dλ` is the first-order sweep at dλ, i.e. `sweep_fn` itself (stage 31 in
            # `hvp_stage`). `_hvp2`/`_hvp3` are not built under this spelling.
            #
            # The kernel itself is built by `_second_order_kernel`, keyed on this key plus the
            # direction's support: `moving` is the second-order kernel's term alone, and carrying it
            # in this key would make the tangent (which passes none) and the HVP's stages alternate
            # the whole factory on every Hv.
            self._sweep_so2_parts = (
                static,
                cot_grid,
                self._sweep_fem(owned_only=esel is None),
                tuple(live),
                tuple(names),
                mask,
                lmask,
                dict(cot_part),
            )
            self._sweep_hvp23 = None
            self._sweep_hvp23_key = None

        else:
            # The taped spelling: each stage is `jax.jvp` of a reverse pass over the closure's
            # element scan under `remat`, the tape inside a forward pass. The reference arm of
            # `test_the_hvp_stages_over_the_recomputed_state_ARE_the_closures_jvp_of_vjp`, spelled
            # exactly as that row spells it.
            if rot is None:
                raise RuntimeError("the taped spelling differentiates the θ-residual closure")

            def _hvp2(
                u_s: "jax.Array",
                du_: "jax.Array",
                lam_: "jax.Array",
                cell_m_: "jax.Array",
                sel_: "FemGeometrySelection | None",
                lat_: tuple | None,
                diss_: "jax.Array | None",
                prim: tuple,
                tg: tuple,
            ) -> "jax.Array":
                # the replaced spelling carries no dissipation seed: it differentiates the
                # theta-residual closure, which has no heating export in it at all
                if diss_ is not None:
                    raise NotImplementedError(
                        "the `taped` HVP spelling has no dissipation seed — it "
                        "differentiates the theta-residual closure, and the heating "
                        "export is not part of that closure"
                    )

                def jt_lam(uu: "jax.Array", *la: "jax.Array") -> "jax.Array":
                    return jax.grad(lambda w: jnp.vdot(lam_, rot(w, cell_m_, sel_, lat_, *la)))(uu)

                return jax.jvp(jt_lam, (u_s, *tuple(prim)), (du_, *tuple(tg)))[1]

            def _hvp3(
                u_s: "jax.Array",
                lam_: "jax.Array",
                du_: "jax.Array",
                dlam_: "jax.Array",
                cell_m_: "jax.Array",
                sel_: "FemGeometrySelection | None",
                lat_: tuple | None,
                diss_: "jax.Array | None",
                prim: tuple,
                tg: tuple,
            ) -> tuple:
                if diss_ is not None:
                    raise NotImplementedError("the `taped` HVP spelling has no dissipation seed")

                def grad_theta(uu: "jax.Array", lv: "jax.Array", *la: "jax.Array") -> tuple:
                    _, vjp = jax.vjp(lambda *aa: rot(uu, cell_m_, sel_, lat_, *aa), *la)
                    return vjp(lv)

                return jax.jvp(grad_theta, (u_s, lam_, *tuple(prim)), (du_, dlam_, *tuple(tg)))[1]

        self.sweep_fn = jax.jit(_vjp)
        self._sweep_jvp = jax.jit(_jvp)
        self._sweep_hvp2 = None if spell_h == "retained" else jax.jit(_hvp2)
        self._sweep_hvp3 = None if spell_h == "retained" else jax.jit(_hvp3)
        if spell_h != "retained":
            self._sweep_hvp23 = None
            self._sweep_hvp23_key = None
        self.sweep_spellings = (spell_t, spell_h)
        self.sweep_key = key
        self._sweep_grid = (ogrid, esel, lsel)
        return self._sweep_grid

    def _derivative_block_kw(self) -> dict:
        """The θ-kernels' block as builder keywords.

        The banked block at the inheriting default (`banked_block_kw`), the caller's block
        otherwise. One rule for the first-order θ-kernels (the tangent, the cotangent and its
        recompute mode, the dissipation tangent); the retained second-order kernel is not given the
        caller's block. A caller's block is a declared variant: the cotangent's coordinate output is
        not bitwise across blocks.

        Returns:
            The keywords.
        """
        if self._derivative_elem_block == _DERIVATIVE_ELEM_BLOCK_INHERIT:
            return banked_block_kw()
        return {"elem_block": self._derivative_elem_block}

    def _second_order_kernel(self, moving: tuple | None) -> "jax.stages.Wrapped":
        """The retained spelling's second-order kernel.

        The retained spelling's one second-order kernel, memoised on
        `(the four kernels' key, moving)`: the direction's support is its term and nobody else's, so
        it lives beside the shared key rather than inside it.

        Args:
            moving: The live entries the direction moves, or None for all of them.

        Returns:
            The kernel.

        Raises:
            RuntimeError: Before the sweep kernels' build.
        """
        from jaxmali.solver.fo.assembly import fo_residual_second_order_of_theta

        moving = None if moving is None else tuple(int(i) for i in moving)
        k = (self.sweep_key, moving)
        if self._sweep_hvp23 is not None and self._sweep_hvp23_key == k:
            return self._sweep_hvp23
        parts = self._sweep_so2_parts
        if parts is None:
            raise RuntimeError("the second-order kernel follows the sweep kernels' build")
        static, cot_grid, fem, live, names, mask, lmask, cot_part = parts
        so2 = fo_residual_second_order_of_theta(
            static,
            cot_grid,
            fem,
            live,
            names,
            owned_mask=mask,
            lateral_owned_mask=lmask,
            moving=moving,
            fold_nodes=self._fold_nodes(),
            **cot_part,
            # not the caller's block: at other blocks this kernel is not bitwise the banked block's
            # (Newton-CG, the one method that builds it, moves), so it keeps the banked block,
            # whatever the forward's `ELEM_BLOCK`
            **banked_block_kw(),
        )

        def _hvp23(
            u_s: "jax.Array",
            lam_: "jax.Array",
            du_: "jax.Array",
            cell_m_: "jax.Array",
            sel_: "FemGeometrySelection | None",
            lat_: tuple | None,
            diss_: "jax.Array | None",
            g_tab: "jax.Array",
            qm_tab: "jax.Array",
            mu_t: "jax.Array",
            la_t: "jax.Array",
            le_t: "jax.Array",
            lk_t: "jax.Array",
            prim: tuple,
            tg: tuple,
        ) -> tuple:
            # `diss_` is the element dissipation's cotangent on the cover, or None: the thermal
            # node's second-order term rides this traversal exactly as its first-order term rides
            # the sweep's, and `jit` caches the two shapes, the None one being the graph this kernel
            # always emitted.
            return so2(
                u_s,
                lam_,
                du_,
                cell_m_,
                sel_,
                lat_,
                (g_tab, qm_tab),
                (mu_t, la_t, le_t, lk_t),
                tuple(prim),
                tuple(tg),
                diss_bar=diss_,
            )

        self._sweep_hvp23 = jax.jit(_hvp23)
        self._sweep_hvp23_key = k
        return self._sweep_hvp23

    def _sweep_lat_arg(
        self,
        lat_arg: tuple | None,
        esel: "np.ndarray | None",
        lsel: "np.ndarray | None",
        lateral_traced: bool,
    ) -> tuple | None:
        """The lateral tuple every derivative kernel is handed.

        The four kernels and the cost model's primal all walk this rank's cover under the ownership
        masks, so they share one convention; a kernel built over the owned subgrid and handed the
        cover's arrays would mis-shape its element weight.

        Traced-lateral path (the default): this rank's own installed arrays, padded: the sideset map
        at the context's capacity with its validity mask (`lat_nodes`, `lat_valid`), the lateral
        weight and element weight the residual and the fill already use (`lw`/`lw_default`,
        `ew`), the constraint set and the Dirichlet values, and the lateral owned mask: a
        seven-tuple whose shapes do not move with the front. The head's
        full-frame tuple carries the same bytes unpadded (its per-rank restriction is
        `_restrict_lat_arg`'s), so nothing the kernel sees changes except the padding, which
        `_lateral_traction` drops out of range and the cotangent's whole-map vjp weights by exactly
        zero: bitwise on every real row, and gated so. Variant path: the head's tuple restricted per
        rank.

        Args:
            lat_arg: The lateral tuple the derivative kernels take.
            esel: The rank's elements in the full numbering, or None.
            lsel: The rank's lateral sides in the full numbering, or None.
            lateral_traced: Whether the lateral weight is recomputed in the graph.

        Returns:
            The lateral tuple, or None.
        """
        if lat_arg is None or not lateral_traced:
            out = self._restrict_lat_arg(lat_arg, esel, lsel)
            cg = self._cover_global
            if out is None or cg is None:
                return out
            # a compact worker: the head's node ids, constraint weight and Dirichlet values in its
            # cover's frame
            ln, lw, ew, nc, dv = out
            return (
                None if ln is None else np.searchsorted(cg, np.asarray(ln)),
                lw,
                ew,
                self._compact_nodes(nc),
                self._compact_dv(dv),
            )
        _ln, _lw, _ew, nc, dv = lat_arg
        lgrid = self.local_grid
        lw = self.lw if self.lw is not None else self.lw_default
        ew = self.ew
        if ew is None and lgrid.elem_weight is not None:
            ew = jnp.asarray(lgrid.elem_weight)
        nc_ = (
            self.nc
            if self.nc is not None
            else (None if nc is None else jnp.asarray(self._compact_nodes(nc)))
        )
        dv_ = (
            self.dv
            if self.dv is not None
            else (None if dv is None else jnp.asarray(self._compact_dv(dv)))
        )
        # The lateral owned mask, padded to the same capacity: 1.0 on a side whose element this rank
        # owns, 0.0 on a ghost's side and on the padding. Built here, from the current owned set,
        # rather than cached at `set_lateral`: the partition rows inject a rank's owned set into
        # `owned_local` on a one-process context (`test_fo_adjoint._sweep_arm`), and a mask cached
        # from the real owned set would count the whole lateral term on every injected rank. It is
        # per row of the sideset, which moves per state, and travels as traced data.
        lom = None
        if esel is not None:
            owned_e = np.zeros(int(np.asarray(lgrid.conn).shape[0]), dtype=np.float64)
            owned_e[np.asarray(self.owned_local)] = 1.0
            lat_e = np.asarray(lgrid.lateral_elems, dtype=np.int64)
            lom_np = np.zeros(int(self.lat_capacity), dtype=np.float64)
            lom_np[: lat_e.size] = owned_e[lat_e]
            lom = jnp.asarray(lom_np)
        return (self.lat_nodes, lw, ew, nc_, dv_, self.lat_valid, lom)

    @staticmethod
    def _restrict_lat_arg(
        lat_arg: tuple | None, esel: "np.ndarray | None", lsel: "np.ndarray | None"
    ) -> tuple | None:
        """The variant path's host-side lateral tuple, restricted to this rank's owned share.

        The two arrays that do not follow the grid.

        Args:
            lat_arg: The lateral tuple the derivative kernels take.
            esel: The rank's elements in the full numbering, or None.
            lsel: The rank's lateral sides in the full numbering, or None.

        Returns:
            The restricted tuple, or None.
        """
        if lat_arg is None or esel is None:
            return lat_arg
        ln, lw, ew, nc, dv = lat_arg
        return (
            None if ln is None else np.asarray(ln)[lsel],
            None if lw is None else np.asarray(lw)[lsel],
            None if ew is None else np.asarray(ew)[esel],
            nc,
            dv,
        )

    def _derivative_send(
        self,
        cmd: str,
        meta: dict,
        vectors: dict,
        theta_live: tuple,
        tang_live: tuple,
        lat_arg: tuple | None,
        cell_mask: "np.ndarray",
    ) -> None:
        """Broadcast one forward-mode or second-order command.

        Broadcast one forward-mode / second-order command with everything a
        worker needs to run the same kernel on its own owned elements.

        Args:
            cmd: The command.
            meta: The command's header.
            vectors: The command's vectors.
            theta_live: The live theta entries.
            tang_live: The live entries' directions.
            lat_arg: The lateral tuple the derivative kernels take.
            cell_mask: MALI's cell mask.
        """
        m = dict(meta)
        m["n_lat"] = 0 if lat_arg is None else len(lat_arg)
        arrays = {"cell_mask": np.asarray(cell_mask)}
        for k, v in vectors.items():
            arrays[k] = np.asarray(v)
        for i, t in enumerate(theta_live):
            arrays[f"th{i}"] = np.asarray(t)
        for i, t in enumerate(tang_live):
            arrays[f"tg{i}"] = np.asarray(t)
        if lat_arg is not None:
            for i, a in enumerate(lat_arg):
                cast("dict", arrays)[f"lat{i}"] = None if a is None else np.asarray(a)
        # the node vectors (u*, du, lambda, dlambda) go as each rank's cover rows: these
        # kernels gather them at their elements' nodes and key nothing on them; the
        # element seeds (the dissipation's) as each rank's incident elements
        self.served_send(
            cmd,
            m,
            arrays,
            rows=tuple(k for k in vectors if k not in self._ELEMENT_SEEDS),
            erows=tuple(k for k in vectors if k in self._ELEMENT_SEEDS),
        )

    #: the derivative commands' element-length vectors (`_derivative_send`): the dissipation's
    #: cotangent seed, under its two command names
    _ELEMENT_SEEDS = ("diss", "diss_bar")

    def parameter_tangent(
        self,
        u_nodes: np.ndarray,
        cell_mask: "np.ndarray",
        selection: "FemGeometrySelection | None",
        lat_arg: tuple | None,
        theta_live: tuple,
        dtheta_live: tuple,
        *,
        live: tuple,
        names: tuple,
        lateral_traced: bool,
        code_key: tuple,
    ) -> np.ndarray:
        """The residual's tangent along a parameter direction.

        ``(dF/dtheta) dtheta`` at ``u_nodes`` — the tangent-linear right-hand
        side's negative, and the HVP's first stage — evaluated on the elements this
        rank owns and add-reduced: ``(n_nodes, 2)``, identical on every rank.

        Args:
            u_nodes: The root per node and component.
            cell_mask: MALI's cell mask.
            selection: The extension selection, or None.
            lat_arg: The lateral tuple the derivative kernels take.
            theta_live: The live theta entries.
            dtheta_live: Their directions.
            live: The theta entries that are live (not None).
            names: The theta entries' field names.
            lateral_traced: Whether the lateral weight is recomputed in the graph.
            code_key: The kernels' memo key.

        Returns:
            ``(dF/dtheta) dtheta``.

        Raises:
            RuntimeError: If the context holds no retained linearization state.
        """
        from jaxmali.runtime.petsc import driving

        _t_b = time.perf_counter()
        if driving():
            self._derivative_send(
                "tangent",
                {
                    "sel": selection,
                    "live": tuple(live),
                    "names": tuple(names),
                    "lateral_traced": bool(lateral_traced),
                    "code_key": code_key,
                },
                {"u_nodes": u_nodes},
                theta_live,
                dtheta_live,
                lat_arg,
                cell_mask,
            )
        self.sweep_timings["bcast"] = (
            self.sweep_timings.get("bcast", 0.0) + time.perf_counter() - _t_b
        )
        _t_k = time.perf_counter()
        code_key = (code_key, _arg_signature(cell_mask, selection))
        ogrid, _esel, _lsel = self._sweep_kernels(live, names, lateral_traced, code_key)
        cgrid, cesel, clsel = self._sweep_cover
        lat_arg = self._sweep_lat_arg(lat_arg, cesel, clsel, lateral_traced)
        self.n_tangents += 1
        if self.geom is None or self.elem_state is None:
            raise RuntimeError(
                "parameter_tangent: no retained linearization state on this context — the "
                "tangent contracts over the install's geometry table and the derivative "
                "fill's S, so it must follow `ensure_derivative_fill` at this u*"
            )
        out = _compiled(self._sweep_jvp, "tangent")(
            jnp.asarray(u_nodes),
            cell_mask,
            selection,
            lat_arg,
            self.geom[0],
            self.geom[1],
            *self.elem_state,
            tuple(jnp.asarray(t) for t in theta_live),
            tuple(jnp.asarray(t, dtype=jnp.float64) for t in dtheta_live),
        )
        self._sweep_elems_walked = int(np.asarray(cgrid.conn).shape[0])
        self.sweep_elems_owned = int(np.asarray(ogrid.conn).shape[0])
        flat = np.asarray(jax.block_until_ready(out))
        self.sweep_timings["kernel"] = (
            self.sweep_timings.get("kernel", 0.0) + time.perf_counter() - _t_k
        )
        _t_r = time.perf_counter()
        (res,) = self._reduce_node_rows([flat], (0,))
        self.sweep_timings["reduce"] = (
            self.sweep_timings.get("reduce", 0.0) + time.perf_counter() - _t_r
        )
        return res

    def hvp_stage(
        self,
        stage: int,
        u_nodes: np.ndarray,
        cell_mask: "np.ndarray",
        selection: "FemGeometrySelection | None",
        lat_arg: tuple | None,
        theta_live: tuple,
        tang_live: tuple,
        *,
        lam: np.ndarray,
        du: np.ndarray,
        dlam: "np.ndarray | None" = None,
        live: tuple,
        names: tuple,
        lateral_traced: bool,
        code_key: tuple,
        moving: "tuple | None" = None,
        diss_bar: "np.ndarray | None" = None,
    ) -> "np.ndarray | tuple":
        """The HVP's two second-order residual terms, partitioned and add-reduced.

        ``stage == 2``: ``d/deps[J^T lam]`` along ``(du, dtheta)``, an ``(n_nodes, 2)`` node vector,
        the residual half of the second transpose solve's right-hand side (the output map's half
        stays on the head). ``stage == 3``: ``d/deps[(dF/dtheta)^T lam]`` along
        ``(du, dlam, dtheta)``, one array per entry of ``live``, the sweep's own shape.

        The retained spelling's two stages: ``stage == 23``: both terms along ``(du, dtheta)`` at
        fixed ``lam`` from one traversal of the retained tables; returns
        ``(theta_bar_dot tuple, u_bar_dot)``, i.e. stage 3 without its dlam part beside stage 2.
        ``stage == 31``: the dlam part, ``(dF/dtheta)^T dlam``: the first-order sweep at
        ``lam := dlam``, `sweep_fn` itself; ``lam`` carries dlam.

        ``diss_bar`` superposes the element dissipation's second-order term on the same traversal:
        the thermal node's, seeded exactly as `parameter_sweep(diss_bar=)` seeds its first-order
        term and with the same sign convention (the caller hands ``-dbar`` because the result is
        negated). It is accepted by stages 2, 3 and 23; not by stage 31, whose term is
        ``(dF/dtheta)^T dlam`` and has no dissipation part, and not by the replaced `taped`
        spelling, which differentiates a closure the heating export is not in.

        Args:
            stage: The stage: 2, 3, 23 or 31.
            u_nodes: The root per node and component.
            cell_mask: MALI's cell mask.
            selection: The extension selection, or None.
            lat_arg: The lateral tuple the derivative kernels take.
            theta_live: The live theta entries.
            tang_live: The live entries' directions.
            lam: The transpose solution per node and component.
            du: The velocity's direction.
            dlam: The transpose solution's direction, or None.
            live: The theta entries that are live (not None).
            names: The theta entries' field names.
            lateral_traced: Whether the lateral weight is recomputed in the graph.
            code_key: The kernels' memo key.
            moving: The live entries the direction moves, or None for all of them.
            diss_bar: The element dissipation's cotangent, full frame, or None.

        Returns:
            The stage's term.

        Raises:
            ValueError: If the stage is unknown, or its arguments or spelling do not fit it.
            RuntimeError: If the context holds no retained linearization state.
        """
        from jaxmali.runtime.petsc import driving

        if stage not in (2, 3, 23, 31):
            raise ValueError(f"hvp_stage: stage must be 2, 3, 23 or 31, got {stage!r}")
        _t_b = time.perf_counter()
        if diss_bar is not None and stage == 31:
            raise ValueError(
                "hvp_stage 31: `diss_bar` has no place here — the term is "
                "`(dF/dtheta)^T dlam` and the dissipation's pullback does not involve lam"
            )
        vectors = {"u_nodes": u_nodes, "lam": lam, "du": du}
        if diss_bar is not None:
            vectors["diss"] = diss_bar
        if stage == 3:
            if dlam is None:
                raise ValueError("hvp_stage 3 needs dlam")
            vectors["dlam"] = dlam
        moving = None if moving is None else tuple(int(i) for i in moving)
        if driving():
            self._derivative_send(
                "hvp",
                {
                    "stage": int(stage),
                    "sel": selection,
                    "live": tuple(live),
                    "names": tuple(names),
                    "lateral_traced": bool(lateral_traced),
                    "code_key": code_key,
                    "moving": moving,
                    "has_diss": diss_bar is not None,
                },
                vectors,
                theta_live,
                tang_live,
                lat_arg,
                cell_mask,
            )
        self.sweep_timings["bcast"] = (
            self.sweep_timings.get("bcast", 0.0) + time.perf_counter() - _t_b
        )
        _t_k = time.perf_counter()
        code_key = (code_key, _arg_signature(cell_mask, selection))
        ogrid, _esel, _lsel = self._sweep_kernels(live, names, lateral_traced, code_key)
        cgrid, cesel, clsel = self._sweep_cover
        lat_arg = self._sweep_lat_arg(lat_arg, cesel, clsel, lateral_traced)
        self._n_hvp_stages += 1
        prim = tuple(jnp.asarray(t) for t in theta_live)
        tg = tuple(jnp.asarray(t, dtype=jnp.float64) for t in tang_live)
        u_j = jnp.asarray(u_nodes)
        # the seed on the cover the kernel walks, exactly as `parameter_sweep` restricts its own;
        # None keeps the unseeded graph
        diss_cover = None
        if diss_bar is not None:
            _db = np.asarray(diss_bar, dtype=np.float64)
            diss_cover = jnp.asarray(_db if cesel is None else _db[cesel])
        spell_h = self.sweep_spellings[1] if self.sweep_spellings else None
        if (stage in (23, 31)) != (spell_h == "retained"):
            raise ValueError(
                f"hvp_stage {stage}: the kernels were built with the {spell_h!r} HVP "
                "spelling — stages 23/31 belong to `retained`, 2/3 to the others"
            )
        if stage == 2:
            _a: tuple = (
                u_j,
                jnp.asarray(du),
                jnp.asarray(lam),
                cell_mask,
                selection,
                lat_arg,
                diss_cover,
                prim,
                tg,
            )
            kernel = _compiled(self._sweep_hvp2, "hvp2")
            out = kernel(*_a)
            flat = [np.asarray(jax.block_until_ready(out))]
        elif stage == 3:
            _a = (
                u_j,
                jnp.asarray(lam),
                jnp.asarray(du),
                jnp.asarray(dlam),
                cell_mask,
                selection,
                lat_arg,
                diss_cover,
                prim,
                tg,
            )
            kernel = _compiled(self._sweep_hvp3, "hvp3")
            out = kernel(*_a)
            flat = [np.asarray(jax.block_until_ready(x)) for x in out]
        elif stage == 23:
            if self.geom is None or self.elem_state is None:
                raise RuntimeError(
                    "hvp_stage 23: no retained linearization state on this context — the "
                    "retained spelling contracts over the install's table and the fill's S, "
                    "so it must follow `ensure_derivative_fill` at this u*"
                )
            kernel23 = self._second_order_kernel(moving)
            _a = (
                u_j,
                jnp.asarray(lam),
                jnp.asarray(du),
                cell_mask,
                selection,
                lat_arg,
                diss_cover,
                self.geom[0],
                self.geom[1],
                *self.elem_state,
                prim,
                tg,
            )
            th_dot, u_dot = kernel23(*_a)
            flat = [np.asarray(jax.block_until_ready(x)) for x in th_dot] + [
                np.asarray(jax.block_until_ready(u_dot))
            ]
        else:  # 31: the first-order sweep at lam := dlam, no dissipation seed
            if self.geom is None or self.elem_state is None:
                raise RuntimeError("hvp_stage 31: no retained linearization state on this context")
            _a = (
                u_j,
                jnp.asarray(lam),
                cell_mask,
                selection,
                lat_arg,
                None,
                self.geom[0],
                self.geom[1],
                *self.elem_state,
                *prim,
            )
            kernel = _compiled(self.sweep_fn, "sweep")
            out = kernel(*_a)
            flat = [np.asarray(jax.block_until_ready(x)) for x in out]
        self._sweep_elems_walked = int(np.asarray(cgrid.conn).shape[0])
        self.sweep_elems_owned = int(np.asarray(ogrid.conn).shape[0])
        self.sweep_timings["kernel"] = (
            self.sweep_timings.get("kernel", 0.0) + time.perf_counter() - _t_k
        )
        _t_r = time.perf_counter()
        # the node-length outputs by rows: stage 2's u-cotangent, stage 23's u-part (its last)
        red = self._reduce_node_rows(
            flat, (0,) if stage == 2 else (len(flat) - 1,) if stage == 23 else ()
        )
        self.sweep_timings["reduce"] = (
            self.sweep_timings.get("reduce", 0.0) + time.perf_counter() - _t_r
        )
        if stage == 2:
            return red[0]
        if stage == 23:
            return tuple(red[:-1]), red[-1]
        return tuple(red)

    def sweep_primal_walls(
        self,
        u_nodes: np.ndarray,
        cell_mask: "np.ndarray",
        selection: "FemGeometrySelection | None",
        lat_arg: tuple | None,
        theta_live: tuple,
        *,
        live: tuple,
        names: tuple,
        lateral_traced: bool,
        code_key: tuple,
        repeats: int = 3,
    ) -> np.ndarray:
        """The cost model's denominator.

        The theta-residual primal on this rank's owned elements, undifferentiated, jitted, warm (the
        min of ``repeats`` walls), gathered from every rank into one ``(size,)`` array (rank r's
        wall in slot r, identical everywhere). ``sweep / primal`` is what says whether a reverse
        sweep costs what a reverse sweep should (2-4x); the u-residual's tick is the wrong
        denominator because this closure carries the theta -> geometry chain the forward treats as
        constant.

        Args:
            u_nodes: The root per node and component.
            cell_mask: MALI's cell mask.
            selection: The extension selection, or None.
            lat_arg: The lateral tuple the derivative kernels take.
            theta_live: The live theta entries.
            live: The theta entries that are live (not None).
            names: The theta entries' field names.
            lateral_traced: Whether the lateral weight is recomputed in the graph.
            code_key: The kernels' memo key.
            repeats: The timed repeats.

        Returns:
            Each rank's warm wall [s].
        """
        from jaxmali.runtime.petsc import communicator, driving, reduce_add

        if driving():
            self._derivative_send(
                "sweep_primal",
                {
                    "sel": selection,
                    "live": tuple(live),
                    "names": tuple(names),
                    "lateral_traced": bool(lateral_traced),
                    "code_key": code_key,
                    "repeats": int(repeats),
                },
                {"u_nodes": u_nodes},
                theta_live,
                (),
                lat_arg,
                cell_mask,
            )
        code_key = (code_key, _arg_signature(cell_mask, selection))
        _ogrid, esel, _lsel = self._sweep_kernels(live, names, lateral_traced, code_key)
        cgrid, cesel, clsel = self._sweep_cover
        lat_arg = self._sweep_lat_arg(lat_arg, cesel, clsel, lateral_traced)
        if (
            getattr(self, "_sweep_primal_fn", None) is None
            or self._sweep_primal_key != self.sweep_key
        ):
            from jaxmali.solver.fo.assembly import fo_residual_of_theta

            # the cover under the owned masks: the same closure the kernels differentiate, so the
            # denominator is what they walk
            rot = fo_residual_of_theta(
                self._sweep_structure(),
                cgrid,
                self._sweep_fem(owned_only=esel is None),
                tuple(live),
                tuple(names),
                lateral_traced=bool(lateral_traced),
                elem_select=cesel,
                lateral_select=clsel,
                n_elems_full=self.n_elems_full,
                remat=True,
                fold_nodes=self._fold_nodes(),
                owned_mask=self._sweep_owned_mask,
                lateral_owned_mask=(
                    None
                    if (lateral_traced or self._sweep_owned_mask is None)
                    else self._sweep_owned_mask[np.asarray(cgrid.lateral_elems, dtype=np.int64)]
                ),
            )
            self._sweep_primal_fn = jax.jit(lambda u_s, cm, sl, lt, *la: rot(u_s, cm, sl, lt, *la))
            self._sweep_primal_key: "tuple | None" = self.sweep_key
        args = (
            jnp.asarray(u_nodes),
            cell_mask,
            selection,
            lat_arg,
            *[jnp.asarray(t) for t in theta_live],
        )
        jax.block_until_ready(self._sweep_primal_fn(*args))  # the compile, outside the clock
        best = float("inf")
        for _ in range(max(1, int(repeats))):
            _t = time.perf_counter()
            jax.block_until_ready(self._sweep_primal_fn(*args))
            best = min(best, time.perf_counter() - _t)
        comm = communicator()
        slot = np.zeros(comm.getSize())
        slot[comm.getRank()] = best
        (walls,) = reduce_add([slot])
        return walls

    def take_permutation(self) -> "FOPermutation | None":
        """Hand the caller the permutation bundle, and drop the context's reference.

        Hand the caller the permutation bundle this context built, and drop the context's own
        reference to it.

        The context must not retain it, and a gate says so rather than a comment. `FOPermutation`
        holds full-frame maps (`pos_inv` is (nnz + 1) int64 and `indices_new` is nnz int32), and the
        context's retained pattern is local on purpose (~nnz/P per rank instead of nnz). Storing the
        bundle as `self.perm` would put those arrays straight back onto every context, and
        `test_fo_scaling.py::test_strong_scaling_memory_division_and_ghost_law` catches it: the
        retained bytes per rank break the 1/P law.

        So the bundle follows `jac`'s established shape exactly: one copy per structure, held by
        `FOBackend`, handed to each context and never kept by one. Returns None when the context was
        given a bundle rather than building one: the caller already holds that.

        Returns:
            The permutation, or None.
        """
        out, self._perm_out = self._perm_out, None
        return out

    def take_pattern(self) -> "FOJacobian | None":
        """Hand the caller the rank-local pattern, and drop the context's reference.

        Hand the caller the rank-local pattern this context built, and drop the context's own
        reference to it.

        `take_permutation`'s twin, and it exists for the same reason one level up: a pattern built
        by `FOBackend` would have to be over the whole mesh, because a caller outside the context
        cannot know the rank's cut, and that is what would replicate it. The context builds it,
        restricted to its own rows, and hands it back for the next context on this rank to reuse.
        Returns None when the context was given a pattern (the caller already holds that one), so a
        backend can assign unconditionally only if it checks, and `FOBackend` counts the misses
        instead.

        Returns:
            The pattern, or None.
        """
        out, self._pattern_out = self._pattern_out, None
        return out

    def _form_function(self, snes: "PETSc.SNES", xv: "PETSc.Vec", fv: "PETSc.Vec") -> None:
        t0 = time.perf_counter()
        rss0 = vm_rss_kb()
        hwm0 = vm_hwm_mb()
        x = self._full_x(xv)
        # The first evaluation may already exist; see `adopt`'s stash and `solve`'s. The check is
        # `array_equal` on the vector itself, cheap against the residual it gates, and it is
        # consumed on use, so only SNES's first call can hit it and a second Newton step at a
        # coincidentally equal iterate cannot pick up a residual formed under other fields.
        stash, self._f_at = self._f_at, None
        if stash is not None and self._same_iterate(stash[0], x):
            res = stash[1]
            self._tick("residual_reused", time.perf_counter() - t0)
        else:
            res = self.residual(x)
            self._tick("residual", time.perf_counter() - t0)
        self._rss_tick("residual", rss0, hwm0)
        fv.setArray(cast("Sequence[float]", self._own_rows(res)))

    def form_jacobian(
        self,
        snes: "PETSc.SNES | None",
        xv: "PETSc.Vec",
        amat: "PETSc.Mat",
        pmat: "PETSc.Mat",
        *,
        derivative: bool = False,
    ) -> "np.ndarray | None":
        """SNES's Jacobian callback, and the derivative path's fill.

        ``derivative=True`` fills the same operator from the derivative-fill executable (one element
        pass returning J, F(u) and the retained linearization state S), returns ``F(u)`` for the
        caller's IFT premise check and holds S on the context for the sweep. It stays this method
        rather than a sibling so every instrument that counts Jacobian assemblies by wrapping it
        (the np=1 ratchet row, the served probe's per-regime counters) sees the derivative path's
        fill exactly as it sees SNES's; a count that could not see it would read zero at a first
        adjoint and be vacuous. A SNES fill clears S: it is at another iterate.

        Args:
            snes: The SNES, or None.
            xv: The iterate.
            amat: The operator.
            pmat: The preconditioning operator.
            derivative: Whether the derivative path's fill runs.

        Returns:
            The residual on the derivative path, else None.
        """
        from jaxmali.solver.fo.jacobian import scatter_blocks

        t0 = time.perf_counter()
        rss0 = vm_rss_kb()
        hwm0 = vm_hwm_mb()
        u = self._full_x(xv)
        res = None
        self.leave_lin_entry()  # any fill of `self.mat` makes the default pair current
        # The preconditioner is rebuilt on the refill, and that is a decision. Keeping the setup
        # SNES made one Newton update away is a valid preconditioner for J(u*) (the same FGMRES
        # count to the same true residual, the gradient moving at round-off), and it is refused by
        # `test_adjoint_is_order_independent`: a kept PC makes lambda depend on whether a solve at
        # this state preceded the adjoint, so two adjoints at an unchanged theta differ with
        # different histories. The preconditioner is a function of the state, never of the history;
        # a first adjoint reads (0 forward, 1 J, 1 PCSetUp).
        if derivative:
            j_vol, j_bas, res, state = self.fill_jit(
                jnp.asarray(u),
                self.fields,
                self.dv,
                self.coords,
                self.ew,
                self.nc,
                self.lw if self.lw is not None else self.lw_default,
                self.lat_nodes,
                self.lat_valid,
                self.geom,
            )
            self.elem_state = tuple(jax.block_until_ready(a) for a in state)
        else:
            self.elem_state = None
            j_vol, j_bas = self.blocks_jit(
                jnp.asarray(u),
                self.fields,
                self.dv,
                self.coords,
                self.ew,
                self.nc,
                self.geom,
            )
        # The element-partition tripwire: how many elements this rank actually assembled. Recorded
        # rather than inferred from the grid, because the claim under test is about what the rank
        # computes, not what it could; the np=4 gate reads it per rank, and a replicated assembly
        # that passed every other row would fail it.
        self.elems_assembled = int(j_vol.shape[0])
        self._elems_assembled = self.elems_assembled
        # Block on both outputs: blocking j_vol alone lets j_bas's async compute spill into the
        # scatter tick. Tick fidelity only; the graph is untouched.
        j_vol.block_until_ready()
        j_bas.block_until_ready()
        t1 = time.perf_counter()
        self._rss_tick("jacobian_blocks", rss0, hwm0)
        rss1 = vm_rss_kb()
        hwm1 = vm_hwm_mb()
        data_new = scatter_blocks(
            self.jac_local,
            np.asarray(j_vol),
            np.asarray(j_bas),
            solve_diagonal=1.0,
            # The current state's weight, never the construction grid's; see `constraint_diagonals`.
            # `self.nc` is None until a caller supplies one, and then the construction grid's copy
            # is the current one.
            node_constraint=(self.local_grid.node_constraint if self.nc is None else self.nc),
        )
        t1b = time.perf_counter()
        self._rss_tick("jacobian_scatter", rss1, hwm1)
        rss2 = vm_rss_kb()
        hwm2 = vm_hwm_mb()
        pmat.setValuesCSR(
            cast("Sequence[int]", self.loc_indptr),
            cast("Sequence[int]", self.loc_indices),
            cast("Sequence[float]", data_new),
        )
        pmat.assemble()
        if amat != pmat:
            amat.assemble()
        self.last_fill_values = data_new if derivative else None
        t1c = time.perf_counter()
        self._rss_tick("jacobian_setvalues", rss2, hwm2)
        rss3 = vm_rss_kb()
        hwm3 = vm_hwm_mb()
        if self.pc_mg is not None:
            # The collapsed 2D operator, rebuilt at this state (not lagged), with the rigid
            # family declared before PCSetUp.
            self._coarse = pmat.PtAP(self._p_mat, result=self._coarse)
            self._coarse.setNearNullSpace(self._coarse_nns)
            for _mg in self._mg_pcs:  # the SNES's, and the derivative path's own
                _mg.getMGCoarseSolve().setOperators(self._coarse, self._coarse)
        t2 = time.perf_counter()
        self._rss_tick("jacobian_coarse_ptap", rss3, hwm3)
        self._tick("jacobian_blocks", t1 - t0)
        # The tick is split: one tick over the host scatter, the permutation gather, `setValuesCSR`,
        # the assemble and the PtAP together would leave the scatter's own cost (the thing a device
        # op would replace) unmeasurable. Three ticks, and their sum is the one.
        self._tick("jacobian_scatter", t1b - t1)
        self._tick("jacobian_setvalues", t1c - t1b)
        self._tick("jacobian_coarse_ptap", t2 - t1c)
        return None if res is None else np.asarray(res)

    def _start_iterate(
        self, u0: np.ndarray | None, dirichlet_values: "np.ndarray | None"
    ) -> np.ndarray:
        """The iterate SNES starts from.

        ``u0`` (zeros when None) with the file's prescribed Dirichlet values planted, and nothing
        else touched.

        One definition, two callers. :meth:`solve` builds SNES's ``x0`` from this; :meth:`adopt`
        evaluates the residual it stashes at this same vector, because the stash is keyed on the
        vector SNES actually hands `_form_function` and a residual formed at any other vector is
        simply not reused. What this vector is not is the projected ``u*`` convention
        (`apply_dirichlet` with the capacity blend): a seed carried from the previous state keeps
        its velocities at nodes the constraint set has just claimed, and the constraint rows read
        ``F = u_raw`` there (`assembly.fo_residual`, its capacity constraint rows), so the two
        vectors differ exactly on the solves where the operator moved, which on a moving margin is
        nearly every solve.

        Args:
            u0: The starting iterate, or None for zeros.
            dirichlet_values: The prescribed velocities at the SDBC nodes, or None.

        Returns:
            The iterate.
        """
        lg = (
            self.local_grid
        )  # node arrays shared with the full grid; a released worker has only this
        u_start = np.zeros((lg.coords.shape[0], 2)) if u0 is None else np.array(u0, dtype=float)
        if lg.dirichlet_nodes.size and dirichlet_values is not None:
            for c in lg.dirichlet_comps:
                u_start[lg.dirichlet_nodes, c] = np.asarray(dirichlet_values)[:, c]
        return u_start

    def solve(
        self,
        fields: dict,
        u0: np.ndarray | None = None,
        *,
        dirichlet_values: np.ndarray | None = None,
        coords: np.ndarray | None = None,
        weights: dict | None = None,
        krylov: str | None = None,
    ) -> FOSolveResult:
        """Solve F(u; fields) = 0 in this warm context.

        ``u0`` (n_nodes, 2) m/yr; zeros when None; prescribed Dirichlet values are planted.
        ``coords`` overrides the context grid's geometry (same pattern, a new state's z): the
        persistence contract.

        ``weights`` overrides the capacity weights the same way, and it is the same contract for the
        same reason: under a fixed capacity the pattern stops moving, so `ctx_key` stops changing,
        so anything left on the construction grid freezes at the first state. Keys: ``elem_weight``
        (per element, in the full element numbering, restricted to this rank here),
        ``node_constraint`` (per node) and ``lateral_weight`` (per lateral side, full numbering).
        Omitted keys fall back to the construction grid's own values.

        ``krylov`` sets the outer KSP's type for this solve only (``"fgmres"`` on the retry after a
        failed warm solve) and restores the deck's GMRES after it, whatever the outcome. ``None``
        (every other call) leaves the KSP exactly as built. It travels with the command: every rank
        runs the same SNES and its convergence test is a reduction, so a rank that ran GMRES while
        another ran FGMRES would take different reductions, a deadlock.

        Args:
            fields: The FO fields per node, or None for the installed.
            u0: The starting iterate, or None for zeros.
            dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
            coords: The node coordinates, or None for the grid's.
            weights: The per-state capacity weights, or None for the held.
            krylov: The outer KSP's type for this solve, or None for the deck's.

        Returns:
            The result.
        """
        self.install_state(fields, dirichlet_values, coords, weights)
        u_start = self._start_iterate(u0, dirichlet_values)
        # Served: the workers have the installed state (the `install` command inside
        # `install_state`, sent only when this rank installed: the identity-key skip is mirrored by
        # omission); what they need now is the iterate SNES starts from, as the bytes rank 0
        # planted, then they enter the same SNES. `solve_installed` is the half every rank runs.
        meta: dict = {}
        if krylov is not None:
            meta["krylov"] = krylov
        # read on rank 0 and carried, so every rank resets its coarse PC together. The default sends
        # no key, so its command is unchanged.
        coarse = coarse_prolongator()
        if coarse != "options":
            meta["coarse_prolongator"] = coarse
        self.served_send("solve", meta, arrays={"u_start": u_start}, rows=("u_start",))
        return self.solve_installed(u_start, krylov=krylov, coarse_prolongator=coarse)

    def reset_coarse_prolongator(self) -> None:
        """The SNES's coarse GAMG reset, so its next set-up is a full one.

        The SNES's coarse GAMG reset, so its next set-up is a full one (GAMG's prolongator built at
        the state then solved at). `PETSc.PC.reset` (`precon.c`) releases the PC's operators and
        clears its set-up flag, so the coarse operator this context holds is handed back at once;
        the solve's first Jacobian fill hands it again (`form_jacobian`). Only the SNES's own PCMG
        (`self.pc_mg`): the derivative path's (`adj_`) builds its own at every set-up. Nothing to
        reset before the context's first Jacobian (no coarse operator yet). Collective: every rank
        calls it from the same `solve` command.
        """
        if self.pc_mg is None or self._coarse is None:
            return
        ksp = self.pc_mg.getMGCoarseSolve()
        ksp.getPC().reset()
        ksp.setOperators(self._coarse, self._coarse)

    def solve_installed(
        self,
        u_start: np.ndarray,
        *,
        krylov: str | None = None,
        coarse_prolongator: str = "options",
    ) -> FOSolveResult:
        """The SNES half of :meth:`solve`, from the planted starting iterate.

        The method a served worker runs on the ``solve`` command.

        ``coarse_prolongator`` (`fo_coarse_prolongator`): ``"per_solve"`` resets the SNES's coarse
        PC before this solve, so its first set-up builds GAMG's prolongator at this state;
        ``"options"`` (the default) touches nothing.

        Args:
            u_start: The planted starting iterate.
            krylov: The outer KSP's type for this solve, or None for the deck's.
            coarse_prolongator: When the coarse GAMG builds its prolongator.

        Returns:
            The result.

        Raises:
            ValueError: If ``coarse_prolongator`` is unknown.
        """
        # Keep `qp_geometry` across the reset; see `install_state`. Everything else in the dict is
        # the previous SNES's per-Newton buckets and must go. (`served_*`, this solve's state
        # scatter, part of which (the rebind) precedes `solve()` itself, is kept too and cleared at
        # the end below.)
        self.timings = {
            k: v
            for k, v in self.timings.items()
            if k == "qp_geometry" or k.startswith("adopt_") or k.startswith("served_")
        }
        self.x.setArray(self._own_rows(u_start))
        self._rss_deltas = {}
        self._rss_hwm = {}
        # No heap release here: a once-per-solve `malloc_trim(0)` at this point lowers the floor but
        # not the per-rank peak beyond run-to-run spread, because the SNES re-faults the released
        # pages for its own working set; the peak is set between solves on the driver path, not on
        # the floor the SNES starts from.
        rss_start = vm_rss_kb()
        hwm_start = vm_hwm_mb()
        t0 = time.perf_counter()
        # No explicit Jacobian invalidation here, deliberately: SNES's own fills bump ``self.mat``'s
        # PETSc state counter, which is what adjoint_solve keys on. Keeping a hand-written reset as
        # well would be defence in depth that masks the counter: the order-independence row could
        # then pass without the counter working, which is the "cannot fail" shape. The counter is
        # the mechanism; that row is its firing test.
        #
        # The SNES is a leaf of the peak partition too: without it the model
        # `max over phases (entry + own)` under-predicts the process peak. Its own transient is the
        # per-Newton residual/Jacobian working set; its entry is everything the driver has left
        # resident.
        _p_snes = phase_peak_open()
        # this solve's outer Krylov method (`solve`'s ``krylov``), restored below. FGMRES
        # preconditions on the right only, which the forward's deck already sets; it is set here too
        # so a case that left it unset cannot fail the retry on the side.
        _ksp_swap = None
        if krylov is not None:
            _k = self.snes.getKSP()
            _ksp_swap = (_k, _k.getType(), _k.getPCSide())
            _k.setType(krylov)
            _k.setGMRESRestart(200)  # the deck's Num Blocks, as the forward KSP was built
            _k.setPCSide(self.petsc.PC.Side.RIGHT)
        _ran_krylov = str(self.snes.getKSP().getType())  # the result's `krylov`, read here
        if coarse_prolongator == "per_solve":
            self.reset_coarse_prolongator()
        elif coarse_prolongator != "options":
            raise ValueError(f"coarse_prolongator={coarse_prolongator!r}: not options / per_solve")
        try:
            with self.event_span("forward"):
                self.snes.solve(None, self.x)
        finally:
            if _ksp_swap is not None:
                _k, _t, _side = _ksp_swap
                _k.setType(_t)
                _k.setGMRESRestart(200)
                _k.setPCSide(_side)
        keep_peak(self.peaks, "snes", phase_peak_close(_p_snes))
        t_total = time.perf_counter() - t0

        if self._scatter0 is not None:
            # Served: the head's root is rank 0's; a worker's result is discarded by its serve loop,
            # so it receives none (None, every rank's same call)
            self._scatter0.scatter(self.x, self._x_zero, mode="forward")
            u_star = (
                self._x_zero.getArray(readonly=True)[self.o2n].reshape(-1, 2).copy()
                if self._rank == 0
                else None
            )
        else:
            u_star = self._gathered_to_all(self.x)[self.o2n].reshape(-1, 2).copy()
        # SDBC dofs carry prescribed values, so u* must too. The Krylov iterate does not: the
        # constrained rows are decoupled identity rows whose residual GMRES only drives to its own
        # rtol, so the returned value drifts by O(rtol·‖F‖), which is metres per year on the one-pin
        # shelf, where the free rigid rotation makes ‖Δu‖ ~ 1e5. The residual kernel already
        # overwrites u with the prescribed values internally (assembly.apply_dirichlet); this makes
        # the output convention agree with it, exactly rather than to a tolerance.
        if u_star is not None:
            u_star = np.asarray(
                apply_dirichlet(
                    jnp.asarray(u_star), self.local_grid, self.dv, node_constraint=self.nc
                )
            )
        # ‖F(u*)‖ comes from SNES, not from a further residual evaluation. `self.residual(u_star)`
        # would be a full element pass whose only consumer is the reported `f_norm_scaled`. SNES has
        # already computed it: `_form_function` writes exactly `res[n2o][rstart:rend]` into the
        # SNES's function vector (`PETSc.SNES.getFunction`), the line search's last evaluation is at
        # the accepted iterate (that is what the convergence test reads), and `residual` applies the
        # Dirichlet values internally (`assembly.apply_dirichlet`, idempotent), so
        # `residual(u_star)` and `residual(x_final)` are the same array and its own norm is
        # `snes.norm`. `f_norm_scaled` divides the PETSc norm of that vector by sqrt(n_dofs), which
        # is precisely `getFunctionNorm() / sqrt(n_dofs)`. Asserted, not argued:
        # `test_fo_solve.py::test_the_reported_fnorm_is_snes_own_and_not_a_re_evaluation` recomputes
        # the residual on a small fixture and compares.
        f_norm_scaled = float(self.snes.getFunctionNorm()) / np.sqrt(self.n_dofs)
        reason = self.snes.getConvergedReason()
        timings = {k: (v[0], v[1]) for k, v in self.timings.items()}
        rss_end = vm_rss_kb()
        rss: dict = {
            "start_kb": int(rss_start),
            "end_kb": int(rss_end),
            "hwm_mb_end": float(vm_hwm_mb()),
            "hwm_mb_start": float(hwm_start),
            "delta_kb": {k: int(v) for k, v in self._rss_deltas.items()},
            # the HWM raised inside each phase (MB, summed over the solve); the remainder against
            # `hwm_mb_end - hwm_mb_start` is PETSc-held time
            "hwm_inc_mb": {k: float(v) for k, v in self._rss_hwm.items()},
        }
        rss["delta_kb"]["other"] = int(rss_end - rss_start - sum(self._rss_deltas.values()))
        # `qp_geometry` is excluded from the residual bucket, and this line is the reason the tick
        # needs a rule rather than just a name: the geometry pass runs once per state, before `t0`,
        # so it is not inside `t_total`, and subtracting it here would understate `ksp_pc_other` by
        # exactly the amount the hoist moved out of the Newton path. `scatter_toall` is inside
        # `residual`/`jacobian_blocks` (both call `_full_x`), so it is not part of the remainder:
        # subtracting it twice would make `ksp_pc_other` smaller than it is. `served_*` is excluded
        # for `qp_geometry`'s reason: the scatter runs before `t0` (and the rebind's share before
        # `solve()` itself), so it is not in `t_total`.
        accounted = sum(
            v[0]
            for k, v in timings.items()
            if k not in ("qp_geometry", "scatter_toall")
            and not k.startswith("adopt_")
            and not k.startswith("served_")
        )
        timings["ksp_pc_other"] = (t_total - accounted, 1)
        timings["total"] = (t_total, 1)
        # This solve's scatter has been reported; the next solve's starts at zero.
        for k in [k for k in self.timings if k.startswith("served_")]:
            del self.timings[k]
        _hist = self.snes.getConvergenceHistory()
        f_hist = np.asarray(_hist[0], dtype=float)
        ksp_hist = np.asarray(_hist[1], dtype=int)
        return FOSolveResult(
            u=u_star,
            converged=int(reason) > 0,
            reason=int(reason),
            newton_iterations=self.snes.getIterationNumber(),
            ksp_iterations=self.snes.getLinearSolveIterations(),
            f_norm_scaled=f_norm_scaled,
            timings=timings,
            f_history=f_hist,
            ksp_history=ksp_hist,
            rss=rss,
            krylov=_ran_krylov,
        )

    def install_state(
        self,
        fields: dict,
        dirichlet_values: np.ndarray | None,
        coords: np.ndarray | None,
        weights: dict | None,
    ) -> bool:
        """Install a state, skipping the work when the very same objects are already installed.

        Returns True when something was actually installed.

        Why an identity key and not a value compare. The seed guard calls :meth:`adopt` and then
        :meth:`solve` with the same `ffields` dict, the same `dirichlet_values` array and the same
        `coords` (`head.py`'s two calls are adjacent and their argument expressions are identical).
        Installing twice would re-run `geom_jit` over every element a second time per warm solve,
        and would also make the residual `adopt` had just computed unusable (a re-installation must
        invalidate it, since a stale F is a residual of a different state and no norm would look
        wrong).

        The key is the input objects themselves, held by reference so no id can be recycled
        underneath it, compared with `is`. That makes the skip exact for the case it exists for and
        conservative everywhere else: two dicts with equal contents but different identity
        re-install. The contract it adds is that a caller does not mutate an installed array in
        place; nothing does (`head.construct` builds `ffields` fresh per state and `grid_weights`
        returns a fresh dict), and the gate asserts the negative direction: a changed state must
        re-install.

        Args:
            fields: The FO fields per node, or None for the installed.
            dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
            coords: The node coordinates, or None for the grid's.
            weights: The per-state capacity weights, or None for the held.

        Returns:
            Whether it installed.
        """
        # The key is the values' identities, never the container's. `head` builds a fresh dict every
        # call (`grid_weights` returns `dict(...)`), so keying on the dict object would miss on
        # every warm solve and the skip would never fire. The values themselves (`grid.elem_weight`
        # and friends) are attributes of a frozen dataclass and are stable, which is why the per-key
        # id tuple is the right granularity.
        key = (
            None if fields is None else tuple(sorted((k, id(v)) for k, v in fields.items())),
            id(dirichlet_values),
            id(coords),
            None if weights is None else tuple(sorted((k, id(v)) for k, v in weights.items())),
        )
        if self._install_key == key:
            return False
        # Hold the containers so no `id` above can be recycled onto a different object while the key
        # still claims it. This is the whole reason an identity key is safe here; without it the key
        # is a use-after-free.
        #
        # On a served worker, hold nothing. The key is rank 0's decision (a worker installs iff rank
        # 0 did), so the identity skip never fires there and the containers would duplicate the jax
        # copies `set_fields`/`install_weights` make of the same arrays, on every worker. The one
        # consumer a worker has for them (the heating export's `same_fields` path) reads
        # `dissipation_fields()` instead, and the element field it needs at full length is kept on
        # its own (`_temperature_el_full`). (The holding itself is `_install_local`'s, this rank's
        # half of every install.)
        #
        # A new state starts new accounting. With the identity skip, a reset in `solve` would let
        # the `qp_geometry` tick that `adopt` raises land in the previous solve's dict, and the
        # current solve would report 0 for a cost it really paid. Owning the reset here binds it to
        # the one event that justifies it, and `solve` keeps `qp_geometry` across its own reset so
        # the adopt-then-solve pair reports one state's geometry exactly once. (`served_*` survives:
        # a rebind's scatter precedes the install.)
        self.timings = {k: v for k, v in self.timings.items() if k.startswith("served_")}
        # Served: the state is broadcast exactly when this rank installs it, so a worker installs
        # iff rank 0 did: the identity-key skip above is mirrored by omission rather than by a
        # second key.
        _im, _ia = _install_payload(fields, dirichlet_values, coords, weights)
        # the nodal fields, the coordinates and the constraint weight go as each rank's cover rows
        # (a compact worker holds the constraint weight at its cover, `install_weights`), the
        # element weight as its elements; the Dirichlet values (aligned with the mesh's Dirichlet
        # rows, not node length) and the lateral weight whole
        self.served_send(
            "install",
            _im,
            _ia,
            rows=("coords", "w.node_constraint", *(k for k in _ia if k.startswith("f."))),
            erows=("w.elem_weight",),
        )
        self._install_local(fields, dirichlet_values, coords, weights)
        self._install_key = key
        return True

    def _install_local(
        self,
        fields: dict,
        dirichlet_values: np.ndarray | None,
        coords: np.ndarray | None,
        weights: dict | None,
    ) -> None:
        """This rank's half of an install.

        This rank's half of an install (the weights restricted to its elements, the fields, the
        Dirichlet values, the coordinates, the QP geometry) and the invalidations a new state owes
        (the stashed residual, S, the linear memo, the served entry). `install_state` runs it after
        its broadcast; a per-state serve under a held set without `fields` runs it after its binding
        swap, on every rank, from the payload the `serve_lin` command carried: the install must
        happen at the served state's binding (its lateral set), not at the one the context is
        leaving, whose `_keep_lateral` would index past the served state's lateral weight.

        Args:
            fields: The FO fields per node, or None for the installed.
            dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
            coords: The node coordinates, or None for the grid's.
            weights: The per-state capacity weights, or None for the held.
        """
        from jaxmali.runtime.petsc import serving

        if serving():
            self.install_refs = None
            self._temperature_el_full = (
                None if (fields is None or self.grid is None) else fields.get("temperature_el")
            )
        else:
            self.install_refs = (fields, dirichlet_values, coords, weights)
        self.install_weights(weights)
        self.set_fields(fields)
        self.dv = (
            None if dirichlet_values is None else jnp.asarray(self._compact_dv(dirichlet_values))
        )
        if coords is not None:
            self.coords = jnp.asarray(self._compact_nodes(coords))
        self.install_geometry()
        # A new state invalidates the stashed residual, unconditionally and here, bound to the one
        # place installation happens, for the reason `install_geometry`'s own note gives about
        # cache invalidation.
        self._f_at = None
        self.elem_state = None  # and the retained linearization state
        self._linear_memo = {}  # and the retained linear solutions
        self.leave_lin_entry()  # a real install: the derivative operator is the default pair

    def install_weights(self, weights: dict | None) -> None:
        """Install per-state capacity weights (elem_weight / node_constraint / lateral_weight).

        None leaves the held values (the construction grid's own) untouched. Restricted to this rank
        exactly as `_subset_elements` restricted the construction grid's copies: a rank's kernels
        are vmapped over its own element set, so a full-mesh weight array would misalign every
        element.

        Args:
            weights: The per-state capacity weights, or None for the held.
        """
        if weights is None:
            return
        ew = weights.get("elem_weight")
        nc = weights.get("node_constraint")
        lw = weights.get("lateral_weight")
        self.ew = None if ew is None else jnp.asarray(ew)[self._local_elems]
        # a compact worker holds the weight at its cover's rows
        self.nc = None if nc is None else jnp.asarray(self._compact_nodes(nc))
        self.lw = (
            None if lw is None else self._pad_lateral_weight(np.asarray(lw)[self._keep_lateral])
        )

    def install(
        self,
        fields: dict,
        *,
        dirichlet_values: np.ndarray | None = None,
        coords: np.ndarray | None = None,
        weights: dict | None = None,
    ) -> bool:
        """Install a state and evaluate nothing.

        The half of :meth:`adopt` a caller that already holds this state's root needs (a forward
        step served from the head's u* store). Everything downstream of a forward solve reads the
        installed fields (the heating export's dissipation, the derivative fill, the tangent and the
        transpose), so a served step must leave the context exactly where the solve would have, and
        the residual `adopt` evaluates is the one thing it must not pay for. Served: `install_state`
        broadcasts, so every rank installs alike. Returns whether anything was installed (the
        identity skip).

        Args:
            fields: The FO fields per node, or None for the installed.
            dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
            coords: The node coordinates, or None for the grid's.
            weights: The per-state capacity weights, or None for the held.

        Returns:
            Whether it installed.
        """
        installed = self.install_state(fields, dirichlet_values, coords, weights)
        # `set_fields` enqueues its transfers; block here so the caller's ledger bills the install
        # to the install (`adopt`'s own reason)
        for _v in self._installed_fields().values():
            if isinstance(_v, jax.Array):
                _v.block_until_ready()
        return installed

    def adopt(
        self,
        fields: dict,
        u_star: np.ndarray,
        *,
        dirichlet_values: np.ndarray | None = None,
        coords: np.ndarray | None = None,
        weights: dict | None = None,
        jacobian_key: bytes | None = None,
        retain: bool = False,
    ) -> tuple[np.ndarray, float]:
        """Install a state without solving, and return ``(u*, ‖F(u*,θ)‖₂/√n)``.

        ``retain`` is the fill's direction (see :meth:`ensure_derivative_fill`).

        ``jacobian_key`` (the caller's theta key, passed by the derivative paths only) makes this
        also the operator's fill at u*: the Jacobian the transpose (or the tangent) will need is
        assembled here, by the fused executable whose forward-mode pass computes F(u*) anyway, and
        the premise check reads that F. `linear_solve`'s guard then finds the operator already
        keyed to this state and refills nothing. At a threaded u* (the scan backward, every
        inversion iterate) that removes one full residual evaluation per adjoint; if the premise
        fails the caller solves, SNES re-forms J at its own first iterate and evaluates its own
        first F (the fused F is not stashed for it), so the fallback stays bitwise the path it
        always was, at the price of one wasted fill.

        ``adjoint_solve`` consumes exactly the installed state (``self.fields``, ``self.dv``,
        ``self.coords`` and the per-state weights ``self.ew``/``self.nc``/``self.lw``, set by
        :meth:`solve`) plus ``self.mat``, which is allocated in ``__init__``, and the KSP operators,
        which ``linear_solve`` sets itself. Nothing else. So a caller that already has u*(θ) does
        not need a solve to take an adjoint at θ; it needs that state installed.

        Why that is pure, and this is the part worth stating because it looks like cache-peeking:
        the u* in question arrives as the ``guess`` argument, not from held state. On a transient
        backward pass it is the forward's own u*(θ_k), threaded through the scan carry. Skipping a
        re-solve on an argument is a function of the inputs; skipping on something remembered would
        not be.

        The IFT premise stays checked; that is what the returned norm is for. The adjoint is a
        statement at a root, so a caller must not adopt a u* that is not one, and the check costs
        one residual evaluation against a solve plus a Jacobian assembly.

        This method does not decide whether the premise holds; the caller compares the norm against
        its own tolerance and falls back to :meth:`solve`. Keeping the policy out of here is
        deliberate: the fallback is the safe branch, and an ``adopt`` that raised would make the
        safe branch unreachable.

        Args:
            fields: The FO fields per node, or None for the installed.
            u_star: The root per node and component.
            dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
            coords: The node coordinates, or None for the grid's.
            weights: The per-state capacity weights, or None for the held.
            jacobian_key: The caller's theta key, making this also the operator's fill, or None.
            retain: Whether the fill is kept in the store.

        Returns:
            ``(u*, ‖F(u*,θ)‖₂/√n)``.
        """
        # ---- `adopt` is ticked per phase -----------------------------------------
        # The residual evaluation this method makes is solver work booked to the driver, and a
        # single `guard_adopt` figure cannot say what it is made of. The ticks land in
        # `self.timings`, which `solve` preserves for `qp_geometry` and clears for everything else,
        # so these are cleared and re-raised per solve, and they are excluded from `ksp_pc_other`
        # for the same reason `qp_geometry` is: they run before `t0` and are not inside `t_total`.
        #
        # The six are a partition of `guard_adopt`, and `adopt_install` contains `qp_geometry`
        # (`install_geometry` is called from inside `install_state`). So the non-overlapping split
        # is `qp_geometry` + (`adopt_install` - `qp_geometry`) + the other five, and their sum is
        # `head`'s `guard_adopt` to within the tick calls themselves. Stated because a reader
        # summing all seven would double-count the geometry.
        _t = time.perf_counter()
        # The memory half of the same partition: the time split above, one bucket per phase in
        # memory too.
        _p = phase_peak_open()
        self.install_state(fields, dirichlet_values, coords, weights)
        # Block before ticking: `set_fields` enqueues `jnp.asarray` on every field and returns, so
        # without this the transfers land in whichever later phase first reads a host array
        # (`adopt_residual`) and the split would attribute them there. `install_geometry` already
        # blocks on `geom`; this covers the rest of what the install put in flight.
        for _v in self._installed_fields().values():
            if isinstance(_v, jax.Array):
                _v.block_until_ready()
        _t = self._tick_from("adopt_install", _t)
        _p = self._peak_from("adopt_install", _p)
        # the same Dirichlet reconciliation solve() applies to its own output, so
        # an adopted u* and a solved one are in the same convention exactly
        u = np.asarray(
            apply_dirichlet(jnp.asarray(u_star), self.local_grid, self.dv, node_constraint=self.nc)
        )
        _t = self._tick_from("adopt_project", _t)
        _p = self._peak_from("adopt_project", _p)
        # The residual is evaluated at SNES's own starting iterate, not at the projected `u`.
        # Evaluated at `u`, the stash below would be keyed on a vector SNES never sees whenever the
        # seed carries velocity at a node the constraint set has just claimed: `_start_iterate`
        # leaves those entries as the seed had them, `apply_dirichlet` blends them to zero, and the
        # constraint rows read `F = u_raw` there. The stash would then be paid for and never used,
        # and the seed norm and SNES's starting norm would disagree, on a moving margin at nearly
        # every solve. Evaluating here is bitwise on u* by construction: SNES's x0, its first F and
        # every later input are unchanged; only the duplicate evaluation goes, and `n_seed` reports
        # the norm SNES itself starts from.
        #
        # The vector is stashed, not recomputed. The seed guard needs the norm; localising why a
        # seed is bad needs the field, and a residual field read is how a seed defect is found
        # rather than by another solve. Recomputing it downstream would cost a second residual
        # evaluation per warm solve: instrumentation that changes what it measures. Keeping the
        # array costs one reference.
        u_start = self._start_iterate(u_star, dirichlet_values)
        # whether the iterate the fused fill evaluates at is the projected root the derivative
        # solves are handed (`u`): a serve recomputes S at the latter, and the two differ wherever
        # the start carries velocity at a constraint node
        self._adopt_start_ne_star = not np.array_equal(np.asarray(u), np.asarray(u_start))
        _t = self._tick_from("adopt_start_iterate", _t)
        _p = self._peak_from("adopt_start_iterate", _p)
        # Served: the residual below is local but the gather and the norm after it are collective,
        # so the workers run `adopt_installed` at the same planted iterate. The scatter is ticked
        # as `served_bcast`, outside the six `adopt_*` buckets.
        self.served_send(
            "adopt",
            {"jacobian_key": jacobian_key, "retain": bool(retain), **self._lin_max_meta()},
            {"u_start": u_start},
            rows=("u_start",),
            keys=("u_start",),
        )
        return u, self.adopt_installed(u_start, _t, _p, jacobian_key=jacobian_key, retain=retain)

    def adopt_installed(
        self,
        u_start: np.ndarray,
        _t: "float | None" = None,
        _p: "int | None" = None,
        *,
        jacobian_key: "bytes | None" = None,
        retain: bool = False,
    ) -> float:
        """The collective half of :meth:`adopt`.

        `residual` at the planted iterate, the gather, the stash and the scaled norm — the method a
        served worker runs on the ``adopt`` command. Every line is the one `adopt` ran before the
        split.

        ``_p`` carries the phase-peak cursor across the split so a served worker,
        which enters here without one, measures its own phases from this point and
        the driver's ledger keeps the partition it had (`_peak_from` is a no-op on
        ``None``, which is also the default path).

        Args:
            u_start: The planted starting iterate.
            jacobian_key: The caller's theta key, making this also the operator's fill, or None.
            retain: Whether the fill is kept in the store.

        Returns:
            ``‖F(u*,θ)‖₂/√n``.
        """
        if _t is None:
            _t = time.perf_counter()
        if jacobian_key is None:
            r = self.residual(u_start)
            _t = self._tick_from("adopt_residual", _t)
            _p = self._peak_from("adopt_residual", _p)
        else:
            # The fused fill: J at u* into the retained operator, F(u*) as its byproduct: one
            # element pass where the derivative path would pay two (this residual, then
            # `linear_solve`'s refill). The operator is keyed to the caller's state exactly as
            # `linear_solve` keys it, on every rank alike (the assembly is collective, so a rank
            # that disagreed about the key would refill alone and deadlock).
            restored = self._restore_jacobian(jacobian_key, u_start)
            if restored is not None:
                # The forward filled this state: J restored, S recomputed, and the premise norm is
                # the one the fill read (the same (u*, theta), so the same F by determinism). No
                # residual array is gathered on this path (its one reader is the solve path's seed
                # diagnostic); `last_residual` is cleared so nothing reads a stale one.
                self.last_residual = None
                self._f_at = None
                _t = self._tick_from("adopt_jacobian", _t)
                _p = self._peak_from("adopt_jacobian", _p)
                self._tick_from("adopt_norm", _t)
                self._peak_from("adopt_norm", _p)
                return float(restored)
            _t_fill = time.perf_counter()
            xv = self.x.duplicate()
            xv.setArray(self._own_rows(np.asarray(u_start)))
            r = cast(
                "np.ndarray", self.form_jacobian(None, xv, self.mat, self.mat, derivative=True)
            )
            xv.destroy()
            self.snes.getKSP().setOperators(self.mat, self.mat)
            self.ksp_adj.setOperators(self.mat, self.mat)
            self.jac_state_key = (jacobian_key, int(self.mat.stateGet()))
            self._log_fill("adopt", jacobian_key, _t_fill, self.u_digest(u_start))
            self.fill_log[-1]["start_ne_star"] = bool(getattr(self, "_adopt_start_ne_star", False))
            _t = self._tick_from("adopt_jacobian", _t)
            _p = self._peak_from("adopt_jacobian", _p)
        # Gathered, because the local array is a partial sum everywhere except this rank's own rows
        # and a per-node energy share read off it would be silently wrong at np>1: the same defect
        # that makes a host-side norm read low (`residual_gathered`). The norm still uses the local
        # array, which is what `f_norm_scaled` slices own rows from.
        self.last_residual = self._gather_residual(r)
        _t = self._tick_from("adopt_gather", _t)
        _p = self._peak_from("adopt_gather", _p)
        # And the local array is stashed for SNES's first evaluation. `adopt` has just evaluated F
        # at exactly the vector the caller is about to hand `solve` as `u0`, and SNES's first
        # function evaluation is at that same vector, so one of the seed guard's two residual
        # evaluations is always a duplicate of work SNES is about to do. The stash is (vector,
        # residual): `_form_function` compares the vector it is given against this one and
        # recomputes on any mismatch, so the reuse is keyed on the actual input rather than on a
        # caller's promise.
        #
        # Not on the fused path: its F is the forward-mode pass's primal, one arithmetic regime away
        # from `residual_jit`'s, and SNES's first evaluation on the fallback must stay bitwise the
        # path it always was.
        self._f_at = None if jacobian_key is not None else (u_start, r)
        out = self.f_norm_scaled(r)
        if jacobian_key is not None and (retain or jacobian_retain() == "first_visit"):
            self.retain_jacobian(jacobian_key, out, self.fill_log[-1]["u"])
        if jacobian_key is not None:
            # `per_state`: the fused fill is this state's first visit at this control, held with the
            # premise norm it read
            self._retain_linearization(jacobian_key, self.fill_log[-1]["u"], out)
        self._tick_from("adopt_norm", _t)
        self._peak_from("adopt_norm", _p)
        return out

    @property
    def norm_f_scaled_tol(self) -> float:
        """The deck's NOX Test 0 threshold — what ``adopt``'s norm is judged against."""
        return self._norm_f_scaled_tol

    def adjoint_solve(
        self, seed: np.ndarray, u_star: np.ndarray, *, state_key: bytes | None = None
    ) -> tuple[np.ndarray, float, int]:
        """``lam`` solving ``J(u*)^T lam = seed`` — see :meth:`linear_solve`.

        Args:
            seed: The right-hand side per node and component.
            u_star: The root per node and component.
            state_key: The state's theta key.

        Returns:
            ``(lam, rel, ksp)``.
        """
        return self.linear_solve(seed, u_star, transpose=True, state_key=state_key)

    def tangent_solve(
        self,
        rhs: np.ndarray,
        u_star: np.ndarray,
        *,
        state_key: bytes | None = None,
        mode: str = "refined",
    ) -> tuple[np.ndarray, float, int]:
        """``du`` solving ``J(u*) du = rhs`` on the retained Jacobian and preconditioner.

        ``du`` solving ``J(u*) du = rhs`` on the retained (J, PC): the tangent-linear half of the
        IFT, forward mode.

        Same operator, same preconditioner and the same state-keyed assembly as the transpose; only
        the direction differs, so this shares :meth:`linear_solve` rather than duplicating a second
        PETSc dance. ``KSPSolve`` where the adjoint uses ``KSPSolveTranspose``, and per the
        transpose's own note, nothing about the KSP's configuration is mutated either way, so the
        forward recipe stays untouched and the same guard pays no additional PC set-up for the
        transpose or the tangent.

        ``mode`` selects the operator; see :data:`LINEAR_SOLVE_MODES`. ``mode="one_ksp"`` is the
        diagnostic form: one pass of the SNES's own GMRES and no refinement, the direction a Newton
        step inside SNES actually gets, which is what `tests/petsc/test_fo_convergence_probe.py` and
        the diagnose harness measure. The default tangent takes the adjoint's FGMRES (see
        `linear_solve`).

        Args:
            rhs: The right-hand side per node and component.
            u_star: The root per node and component.
            state_key: The state's theta key.
            mode: The operator: one of the linear solve's modes.

        Returns:
            ``(du, rel, ksp)``.
        """
        return self.linear_solve(rhs, u_star, transpose=False, state_key=state_key, mode=mode)

    def linear_solve(
        self,
        seed: np.ndarray,
        u_star: np.ndarray,
        *,
        transpose: bool,
        state_key: bytes | None = None,
        mode: str = "refined",
    ) -> tuple[np.ndarray, float, int]:
        """``lam`` solving ``J(u*)^T lam = seed`` on the retained (J, PC).

        The adjoint is exact. A truncated, Krylov-capped adjoint would save almost nothing here,
        because of the structural argument that makes this whole module cheap: ``J^-T`` costs one
        KSP solve against a preconditioner that is already built (one PC set-up per Newton solve and
        zero additional for the transpose). Piggyback methods truncate the adjoint because in their
        home setting (pseudo-time or multigrid state iterations, no assembled Jacobian, no
        factorization) the transpose costs as much as converging the forward. Here it does not, so
        truncating degrades an exact gradient into an inexact one and buys an inexactness a merit
        function then has to police.

        The Krylov method is FGMRES on a dedicated KSP; see `_build_petsc_operator`'s note beside
        `ksp_adj` (this MG preconditioner is nonlinear, so plain GMRES's residual estimate is
        decades off the truth, while flexible GMRES converges the true residual in one run). The
        refinement loop below is kept as the safety net and the instrument: it computes the true
        residual by an explicit `multTranspose`, records every pass, and refines if the single run
        fell short. ``mode="one_ksp"`` bypasses all of it: one pass of the SNES's own GMRES, which
        is the diagnostic the convergence probe is defined on.

        ``seed`` and the returned ``lam`` are (n_nodes, 2) in the canonical frame; the column-major
        permutation stays inside this context.

        J is re-formed here, at u*: SNES's last fill is at the iterate before the final update, and
        the IFT is a statement at the root, not near it. That one assembly is the adjoint's whole
        marginal cost against the forward's N of them. Repeated adjoints at the same u* (several
        cotangents, or several ``wrt``) reuse both J and its preconditioner.

        Nothing about the KSP's configuration is mutated here. This is ``KSPSolveTranspose`` on the
        retained KSP, so PETSc transposes the preconditioner itself, and left/right swap under
        transposition ((M⁻¹A)ᵀ = Aᵀ M⁻ᵀ), so the forward's left-preconditioned recipe already
        transposes into the right-preconditioned adjoint by construction. Setting the side by hand
        would be a no-op at best and a double-count at worst, and set-then-restore on a shared
        object is the shape that let a leftover 'lu' make GAMG "pass" (`runtime/petsc.py` calls the
        hazard structural). It would also change the Krylov space, which would make these counts
        incomparable with the forward recipe's.

        GMRES's own convergence test is on the preconditioned residual, so it is not the number to
        trust, and under the MG recipe it overstates convergence badly: λ's true residual can land
        many decades above a nominal rtol of 1e-8. That is not harmless: it contaminates the
        temperature gradient, which the conformance row catches; the parameter it breaks on is the
        one whose |g| makes the mixed tolerance tightest.

        So the true residual is computed (an explicit ``multTranspose``, the actual transpose
        operator, cheap against an assembly) and driven down by iterative refinement on the same KSP
        and the same preconditioner. Nothing is reconfigured: no PC side, no norm type, no
        options-database write, so the forward recipe is untouched and its counts stay comparable.
        At the contaminated dof this brings FD/adjoint to 1 to round-off, as an exact coarse LU
        does, which is what identified the cause.

        Args:
            seed: The right-hand side per node and component.
            u_star: The root per node and component.
            transpose: Whether the transpose system is solved.
            state_key: The state's theta key.
            mode: The operator: one of the linear solve's modes.

        Returns:
            ``(solution, rel, ksp)``.

        Raises:
            ValueError: If ``mode`` is unknown.
        """
        # J is assembled once per state, not once per adjoint. The first adjoint at a state
        # genuinely needs it (SNES's last fill is at the pre-update iterate, and the IFT is a
        # statement at the root). Subsequent ones do not, and `state_key` makes that decidable from
        # inputs rather than from held state: the caller passes the same theta-key its linearization
        # memo uses, so a moved state re-assembles by construction. Unguarded, every adjoint would
        # pay an assembly and a PC set-up.
        #
        # Keyed on PETSc's own Mat state counter, not on an enumeration of writers.
        # ``Mat.stateGet()`` increments on every modification of the matrix, so any writer (SNES's
        # own fills, this method, a future one, or PETSc internals) invalidates the guard
        # automatically. A key on ``state_key`` alone vouches for "who last called adjoint_solve"
        # rather than "what self.mat contains", and an intervening forward solve would hand the
        # transpose the wrong Jacobian. An enumeration of writers fixes the instances known on the
        # day and leaves the next one open; the counter is a completeness argument rather than a
        # list: unchanged across a reused adjoint, moved by a forward solve, by an assembly here,
        # and by SNES.
        #
        # Validated first, before the served send and before any Jacobian fill: an unknown mode must
        # cost nothing and must not put a bad command on the wire to the workers (the gate's own
        # clause 6).
        if mode not in LINEAR_SOLVE_MODES:
            raise ValueError(f"mode must be one of {list(LINEAR_SOLVE_MODES)}, got {mode!r}")
        _t_call = time.perf_counter()
        _seed_sent = np.asarray(seed)
        self.served_send(
            "linear_solve",
            {
                "transpose": bool(transpose),
                "state_key": state_key,
                "mode": str(mode),
                **self._lin_max_meta(),
            },
            {"seed": _seed_sent, "u_star": np.asarray(u_star)},
            rows=("seed", "u_star"),
            keys=("seed", "u_star"),
        )
        # the right-hand side's identity: rank 0's, on the whole seed (`_sha_bytes`)
        _rhs_digest = self._sha_bytes(_seed_sent)
        # The operator the solve runs on: a served state's own `(J_k, ksp_k)` under `per_state`,
        # else the default pair, and the token is its state counter
        dmat, dksp = self.derivative_operator(mode)
        tok = (state_key, int(dmat.stateGet()))
        # And the retained state is part of the condition, not a consequence of it. The guard above
        # keys on the Jacobian's freshness (`state_key` plus PETSc's own `Mat.stateGet()`), but this
        # fill produces two things, and `parameter_sweep` consumes the second: the element state `S`
        # the derivative fill leaves behind. The two can disagree, and they do whenever a solve at
        # this state takes zero Newton iterations: `install_state` clears `elem_state` on the new
        # fields while SNES, converged at iteration 0, never touches the matrix, so the token still
        # matches, the refill is skipped, and the sweep raises "no retained linearization state on
        # this context".
        #
        # Any caller that re-solves at an unchanged state and then asks for an adjoint reaches it
        # (a repeat solve at a root is one). Adding `elem_state is None` makes
        # the condition cover everything the fill produces rather than one of the two, which is the
        # same completeness argument `Mat.stateGet()` itself makes against an enumeration of
        # writers.
        if (
            state_key is None or tok != self.jac_state_key or self.elem_state is None
        ) and self._restore_jacobian(state_key, u_star) is None:
            _t_fill = time.perf_counter()
            self.lin_served = None  # the fill goes to `self.mat`: the default pair again
            xv = self.x.duplicate()
            xv.setArray(self._own_rows(np.asarray(u_star)))
            # The derivative fill: J, and the retained state the sweep consumes; a first adjoint
            # right after a solve at this state reaches this refill rather than `adopt`'s, and must
            # leave S behind too
            r_fill = cast(
                "np.ndarray", self.form_jacobian(None, xv, self.mat, self.mat, derivative=True)
            )
            xv.destroy()
            self.snes.getKSP().setOperators(self.mat, self.mat)
            self.ksp_adj.setOperators(self.mat, self.mat)
            # after the fill: the assembly bumps the counter itself.
            self.jac_state_key = (state_key, int(self.mat.stateGet()))
            u_sha = self.u_digest(u_star)
            # Never retained under `directed`: this guard is reached by a standalone solve on a
            # stale operator, and by a transient walk's first adjoint at each control, a θ-memo hit
            # whose J the forward never filled at u*: the turnaround state a memo hit skips. Under
            # the declared `first_visit` it is kept, the store's first visit of that state. The norm
            # is a PETSc reduction, so it runs on every rank or none: the condition is the
            # environment every rank was launched with and the branch they all took.
            if (
                state_key is not None
                and jacobian_retain() == "first_visit"
                and jacobian_retention() == "hold_across_sweeps"
            ):
                self.retain_jacobian(state_key, self.f_norm_scaled(r_fill), u_sha)
            self._log_fill("solve", state_key, _t_fill, u_sha)
            # `per_state`: the guard fill at a θ-memo hit is the state's first visit on this path
            # (the turnaround), held like every other fill
            self._retain_linearization(state_key, u_sha, float("nan"))
        # the retain (or the restore) may have moved the operator: read it again
        dmat, dksp = self.derivative_operator(mode)
        # A repeated solve at an unchanged (J, rhs) is the same bytes and costs zero Krylov. A
        # Newton-CG Hessian operator solves ``Jᵀλ = (P A')ᵀ·0 + seed_to_nodes(dI/du)`` inside every
        # Hv, and `dI/du` is a function of z alone (`problem.hessian_operator` builds it once per
        # linearization), so a CG loop of k Hv would issue k identical transpose solves on the
        # retained (J, PC). The memo is keyed on the fill token (`state_key` plus PETSc's own
        # `Mat.stateGet()`, which every writer bumps: the completeness argument the token already
        # makes), the direction, and the digest of the right-hand side and of u*. A hit returns the
        # retained solution: FGMRES from a zero start on the same (J, PC) is deterministic
        # (`test_fo_served` asserts its Krylov record across shapes), so the bytes are what a
        # re-solve would produce, and order independence holds by construction: any refill moves the
        # token. `mode` solves are diagnostics (one pass of the SNES's GMRES) and are never
        # memoised; `state_key=None` never hits (the fill above re-runs and moves the token). The
        # served workers evaluate the same key on the same bytes (the seed and u* arrive with the
        # command), so every rank takes the same branch.
        memo_key = None
        if state_key is not None and mode == "refined":
            memo_key = (
                bool(transpose),
                self.jac_state_key,
                _rhs_digest,
                self._sha_bytes(u_star),
            )
            if memo_key in self._linear_memo:
                out, rel, reason = self._linear_memo[memo_key]
                self.last_refine_trace: list[float] = [rel]
                self.last_transpose_ksp = 0
                self.last_transpose_ksp_passes: tuple = ()
                self.last_linear_history = ()
                self.lam_stash = (np.asarray(u_star), out)
                self.linear_memo_hits += 1
                self._tick("adjoint_ksp" if transpose else "tangent_ksp", 0.0)
                self._log_linear_solve(
                    transpose, mode, state_key, _rhs_digest, out, 0, (), True, _t_call
                )
                return out.copy(), rel, reason
        ksp = self.snes.getKSP() if mode == "one_ksp" else dksp
        b = dmat.createVecLeft()
        lam = dmat.createVecLeft()
        b.setArray(self._own_rows(np.asarray(seed)))
        lam.set(0.0)
        chk = dmat.createVecLeft()
        step = dmat.createVecLeft()
        rhs = b.duplicate()
        b.copy(rhs)
        b_norm = max(b.norm(), 1e-300)
        t0 = time.perf_counter()
        rel = float("inf")
        # The refinement trace, kept. The loop below either converges, exhausts its cap, or stalls,
        # and the returned scalar cannot tell those apart, which is how a stall can be misread as a
        # round-off floor. One list.
        self.last_refine_trace = []
        # The transpose KSP count, recorded. The refinement is most of the adjoint's wall, and a
        # cost that large with no iteration count behind it is a number nobody can attribute. Summed
        # across the refinement loop, because that loop is what the cost pays for; the per-pass
        # counts are in `ksp_passes`.
        ksp_iters, ksp_passes = 0, []
        hist_passes: list = []  # the per-pass residual curves, ‖r‖/‖b‖
        # The derivative population's span: the refined solves, their lazy PCSetUp at a new
        # linearization included; the diagnostic modes are metered under their own names so they
        # never pollute it
        with self.event_span("derivative" if mode == "refined" else mode):
            # The derivative preconditioner's setup, timed where it happens. `PETSc.KSP.solve` /
            # `PETSc.KSP.solveTranspose` call `PETSc.KSP.setUp` first, which sets the PC up iff its
            # operator moved (PETSc's own matstate test) and is a no-op otherwise; calling it here,
            # explicitly, on every rank (the workers run this method on the same command), is the
            # same work in the same order, and it splits the setup off the Krylov iterations the
            # op-log's `linear` segment would carry together. Not in `preonly`: that mode runs no
            # `PETSc.KSP.solve`, so it never sets the derivative PC up, and `PETSc.KSP.setUp` resets
            # the converged reason (`ksp->reason = KSP_CONVERGED_ITERATING`, PETSc 3.25.4
            # `itfunc.c:351`), the reason this method returns. For a held entry at its first set-up,
            # this rank's resident set is read here and again after the solve, and the growth is the
            # entry's set-up bytes.
            _held_first = None
            _rss0 = 0
            if ksp is dksp and mode != "preonly":
                if ksp is not self.ksp_adj and self.lin_served is not None:
                    _hh = self.lin_held.get(self.lin_served)
                    if _hh is not None and not _hh.setup:
                        _held_first, _rss0 = _hh, vm_rss_kb()
                _t_pc = time.perf_counter()
                ksp.setUp()
                self.pc_setup_total_s += time.perf_counter() - _t_pc
                if ksp is self.ksp_adj:
                    self._pc_setup_done = True
                elif self.lin_served is not None and self.lin_served in self.lin_held:
                    self.lin_held[self.lin_served].setup = True
            if mode == "preonly":
                # ---- one preconditioner apply, no Krylov --------------------------------------
                # `M^-1 b` (or `M^-T b`), the state map's own operator. The PC is the SNES KSP's, so
                # this applies the preconditioner the forward Newton step already built at this
                # state, and costs no setup.
                #
                # Applied, never selected. `ksp.setType("preonly")` would mutate a shared object and
                # have to be restored; an options leak is what that shape produces (a leftover `lu`
                # made GAMG "pass") and `runtime/petsc.py` calls the hazard structural. `PC.apply`
                # changes nothing and needs no restore.
                #
                # The true residual is still computed and returned, because a caller stepping a
                # fixed-point iteration needs to know how far off it is, and because `rho` is read
                # off exactly this number. It is expected to be large: this is one V-cycle, not a
                # solve, and a caller reading it as a convergence failure has misunderstood the
                # mode. The forward's PC under both derivative-PC spellings: the state map's
                # operator is `M` from the Newton step, never the derivative recipe
                pc = self.snes.getKSP().getPC()
                (pc.applyTranspose if transpose else pc.apply)(b, lam)
                (dmat.multTranspose if transpose else dmat.mult)(lam, chk)
                chk.aypx(-1.0, b)
                rel = float(chk.norm() / b_norm)
                self.last_refine_trace.append(rel)
                ksp_passes.append(0)
            for _ in range(
                0 if mode == "preonly" else (1 if mode == "one_ksp" else self._adjoint_refine_max)
            ):
                step.set(0.0)
                (ksp.solveTranspose if transpose else ksp.solve)(rhs, step)
                ksp_passes.append(int(ksp.getIterationNumber()))
                ksp_iters += ksp_passes[-1]
                if ksp is dksp:
                    # the pass's residual curve, relative to the call's ‖b‖ (a refinement pass
                    # solves on what is left, so its curve continues the first's): one solve then
                    # prices every tolerance below the one it ran at
                    _h = np.asarray(ksp.getConvergenceHistory(), dtype=np.float64)
                    hist_passes.append((_h / b_norm).tolist())
                lam.axpy(1.0, step)
                (dmat.multTranspose if transpose else dmat.mult)(lam, chk)
                chk.aypx(-1.0, b)  # chk <- b - J^T lam, the TRUE residual
                rel = float(chk.norm() / b_norm)
                self.last_refine_trace.append(rel)
                if rel <= self.adjoint_rtol:
                    break
                chk.copy(rhs)  # refine on what is left
        self._tick("adjoint_ksp" if transpose else "tangent_ksp", time.perf_counter() - t0)
        self.last_transpose_ksp = ksp_iters
        # The cumulative non-SNES Krylov count. Every transpose and tangent solve in the process
        # passes through here (the adjoint's, the tangent-linear's and the HVP's three), and none of
        # them appears in `solve_log`'s per-solve `ksp`, which is the SNES's own. A caller that
        # accumulated `last_transpose_ksp` at its own call sites would miss the adjoint the velocity
        # node issues inside a jitted `value_and_grad`. Counting it here is complete by
        # construction.
        self.linear_ksp_total += ksp_iters
        self.last_transpose_ksp_passes = tuple(ksp_passes)
        if self._scatter0 is not None:
            # A served world: the solution to rank 0 whole (the head's, its one reader there) and to
            # each rank at its cover (the sweep's and the HVP's operand, read at the cover's nodes
            # alone); both scatters collective, so every rank makes both. Sending it to every rank
            # whole would move np x the mesh per solve.
            self._scatter0.scatter(lam, self._x_zero, mode="forward")
            whole = (
                self._x_zero.getArray(readonly=True)[self.o2n].reshape(-1, 2).copy()
                if self._rank == 0
                else None
            )
            cover = self._cover_gather(lam)
            out = whole if self._rank == 0 else cover
        else:
            out = self._gathered_to_all(lam)[self.o2n].reshape(-1, 2).copy()
        # The sweep's operands, held. `out` is the scatter of the solution, so every rank leaves
        # this method with the same bytes on the rows its kernels read, which is exactly what the
        # partitioned parameter sweep needs and what it therefore never broadcasts. `u_star` arrived
        # with the command. Held on the context rather than passed, because a worker's sweep command
        # carries no arrays a rank already has; `parameter_sweep` checks both against the driver's
        # fingerprints before it differentiates anything.
        self.lam_stash = (np.asarray(u_star), out)
        reason = int(ksp.getConvergedReason())
        for v in (b, lam, chk, step, rhs):
            v.destroy()
        if _held_first is not None:
            self._note_held_setup_bytes(_held_first, (vm_rss_kb() - _rss0) * 1024)
        if memo_key is not None:
            # A small dict, not one slot: a Newton-CG Hv alternates a tangent solve, the
            # Gauss-Newton half's transpose and the full operator's z-only transpose, so a one-entry
            # memo would be evicted before the solve it exists for came round again. Bounded at
            # eight entries ((n_nodes, 2) each) and cleared with the state.
            self._linear_memo[memo_key] = (out.copy(), rel, reason)
            while len(self._linear_memo) > 8:
                self._linear_memo.pop(next(iter(self._linear_memo)))
        self.last_linear_history = tuple(tuple(h) for h in hist_passes)
        self._log_linear_solve(
            transpose,
            mode,
            state_key,
            _rhs_digest,
            out,
            ksp_iters,
            tuple(ksp_passes),
            False,
            _t_call,
            history=hist_passes,
        )
        return out, rel, reason

    def _log_linear_solve(
        self,
        transpose: bool,
        mode: str,
        state_key: bytes | None,
        rhs_digest: bytes,
        out: "np.ndarray",
        ksp: int,
        passes: tuple,
        memo_hit: bool,
        t_call: float,
        history: "Sequence" = (),
    ) -> None:
        """One row of `linear_solve_log`.

        The solution's digest is the one cost (a sha256 over (n_nodes, 2) doubles); the right-hand
        side's is the memo key's own. ``history`` is the per-pass residual curve (‖r_k‖/‖b‖,
        ``passes[i] + 1`` entries per pass, the first the pass's starting residual), empty on a memo
        hit and on the SNES's own KSP (`mode="one_ksp"`), whose history this context does not own.

        Args:
            transpose: Whether the transpose system is solved.
            mode: The operator: one of the linear solve's modes.
            state_key: The state's theta key.
            rhs_digest: The right-hand side's digest.
            out: The solution.
            ksp: The Krylov iterations.
            passes: Each pass's iterations.
            memo_hit: Whether the memo served it.
            t_call: The call's entry [s].
            history: The per-pass residual curve.
        """
        self.linear_solve_log.append(
            {
                "transpose": bool(transpose),
                "mode": str(mode),
                "key": state_key.hex()[:16] if isinstance(state_key, (bytes, bytearray)) else None,
                "rhs": rhs_digest.hex()[:16],
                "out": hashlib.sha256(
                    np.ascontiguousarray(out, dtype=np.float64).tobytes()
                ).hexdigest()[:16],
                "ksp": int(ksp),
                "passes": tuple(int(x) for x in passes),
                "memo_hit": bool(memo_hit),
                "wall": time.perf_counter() - t_call,
                "history": [list(map(float, h)) for h in history],
            }
        )

    def _build_petsc_operator(self) -> None:
        """Create the PETSc Mat / Vec / SNES / KSP / PC for the current operator.

        Split out of the construction so a state change that moves only the constraint set could
        rebuild this and keep the pattern, which provably does not move with it: all twelve pattern
        arrays (`jac.indptr/indices/pos_volume/pos_basal`, `_csr_map`, `_pos_inv`, `o2n`,
        `loc_indptr`, `loc_indices`, `_local_elems`, `conn`, `dirichlet_nodes`) hash bitwise
        identical across a state pair that moves the constraint set. The pattern side is most of a
        build, so rebuilding it per state would pay to reproduce arrays that are already correct,
        and would discard the compiled callables with it, an XLA recompile on top.

        Raises:
            AssertionError: If PETSc's row ownership is not the column partition.
            RuntimeError: If the context no longer holds its construction grid.
        """
        from jaxmali.runtime.petsc import communicator

        # Two ticks: the Mat/Vec/Scatter half (`Scatter.toAll` allocates the full-length iterate on
        # every rank) and the SNES/KSP/PC half, so a strong-scaling report can price each.
        _t0 = time.perf_counter()
        comm = communicator()
        rank = comm.getRank()
        self.mat = self.petsc.Mat().createAIJ(
            ((self._rows_local, self.n_dofs), (self._rows_local, self.n_dofs)),
            csr=(self.loc_indptr, self.loc_indices),
            comm=comm,
        )
        self.mat.setBlockSize(2)  # the deck's 'PDE equations: 2'
        # Each column is one variable block — the line the smoother solves.
        self.line_dofs = 2 * self.n_if
        self.mat.setVariableBlockSizes(np.full(self._cols_local, self.line_dofs, dtype=np.int32))
        # The precondition, enforced rather than assumed: PETSc must have accepted the
        # column-boundary layout we asked for. A straddled column silently turns the line smoother
        # back into a block method (and with it the rank-independence of the Krylov counts).
        # Construction failure -> raise here; the np=4 gate asserts the same numbers as coverage.
        own = self.mat.getOwnershipRange()
        if (
            own != (self.rstart, self.rend)
            or self.rstart % self.line_dofs
            or (self.rend - self.rstart) % self.line_dofs
        ):
            raise AssertionError(
                f"column partitioning violated: rank {rank} asked for rows "
                f"[{self.rstart}, {self.rend}) and PETSc owns {own}; line = {self.line_dofs} dofs"
            )
        # Rigid modes on the fine level (GAMG-by-options support; harmless otherwise), in the
        # permuted frame.
        if self.grid is None:
            raise RuntimeError(
                "the operator reads the construction grid, which a released worker drops"
            )
        xy = np.asarray(self.grid.coords)[:, :2]
        rbm = np.zeros((3, self.n_dofs))
        rbm[0, 0::2] = 1.0
        rbm[1, 1::2] = 1.0
        rbm[2, 0::2] = -(xy[:, 1] - xy[:, 1].mean())
        rbm[2, 1::2] = xy[:, 0] - xy[:, 0].mean()
        vecs = []
        for k in range(3):
            v = self.petsc.Vec().createMPI((self._rows_local, self.n_dofs), comm=comm)
            v.setArray(self._own_rows(rbm[k] / np.linalg.norm(rbm[k])))
            vecs.append(v)
        self.mat.setNearNullSpace(self.petsc.NullSpace().create(vectors=vecs, comm=comm))

        self.x = self.petsc.Vec().createMPI((self._rows_local, self.n_dofs), comm=comm)
        self.b = self.x.duplicate()
        # A dedicated vector for the reported residual norm. Under element partitioning the local
        # residual array is only correct on this rank's own rows (every other entry is a partial sum
        # over the elements this rank happens to have evaluated), so `np.linalg.norm` over it is
        # meaningless and can read orders of magnitude off a converged state, which SNES's own test,
        # on the owned rows, gets right. Not `self.b`: that is SNES's function vector and writing it
        # mid-solve would clobber the line search.
        self._fnorm_vec = self.x.duplicate()
        # A served world's gathers land on rank 0 alone: the head is rank 0's, and a worker's
        # kernels read only its cover (`_cover_iterate`)
        from jaxmali.runtime.petsc import driving, serving

        served = driving() or serving()
        # The replicated assembly needs the full iterate on every rank. A served world never gathers
        # to all: the iterate, the residual, u* and the linear solutions go to rank 0 and to each
        # rank's cover, so the full-length `_x_all` and its scatter are not made there.
        self._scatter: "PETSc.Scatter | None"
        self._x_all: "PETSc.Vec | None"
        self._scatter, self._x_all = (None, None) if served else self.petsc.Scatter.toAll(self.x)
        self._scatter0, self._x_zero = self.petsc.Scatter.toZero(self.x) if served else (None, None)
        if self._scatter0 is not None:
            # rank 0 learns every rank's cover and incident elements, once per structure
            # (collective, every rank)
            from jaxmali.runtime.petsc import gather_index

            self._served_covers = gather_index(self.cover_node_rows())
            self._served_elems = gather_index(np.asarray(self._local_elems, dtype=np.int64))
        self.build_timings["petsc_mat_vec"] = time.perf_counter() - _t0
        _t0 = time.perf_counter()
        self.snes = self.petsc.SNES().create(comm=comm)
        self.snes.setFunction(self._form_function, self.b)
        self.snes.setJacobian(self.form_jacobian, self.mat)
        self.snes.setTolerances(
            atol=self._norm_f_scaled_tol * np.sqrt(self.n_dofs),
            rtol=0.0,
            stol=0.0,
            max_it=self._max_newton,
        )
        ksp = self.snes.getKSP()
        ksp.setType("gmres")
        ksp.setGMRESRestart(200)  # the deck's Num Blocks
        ksp.setTolerances(rtol=self._ksp_rtol, max_it=200)  # the deck's Maximum Iterations
        # PETSc's options database is process-global by design, so every context gets a unique
        # prefix from the runtime and nothing writes the bare database (runtime/petsc.py records the
        # constraint; `test_option_prefix_isolation` makes it a gate rather than a preference).
        # These options are solver-specific numerics configuration, the FO analogue of Albany's
        # deck, which is why they live here with the backend and not in Config.
        from jaxmali.runtime.petsc import new_options_prefix, set_scoped_options

        self._prefix = new_options_prefix()
        self.snes.setOptionsPrefix(self._prefix)
        pc = ksp.getPC()
        self.pc_mg = None
        self.pc_mg_adj = None
        self._mg_pcs: tuple = ()
        if self._pc_recipe == "semicoarsen-mg":
            self._setup_semicoarsen_mg(pc, comm)
            self.pc_mg = pc
            self._mg_pcs = (pc,)
        else:
            # 'direct': the serial escape hatch. Plain ILU is not offered: ILU quality is
            # ordering-dependent and the column-major frame degrades it badly (mismip diverges,
            # humboldt takes several times the Krylov iterations per Newton step); a fallback that
            # quietly got worse is not a fallback.
            pc.setType("lu")
        # ---- the derivative path's own preconditioner ----------------------------------
        # Resolved at construction into which PC object `ksp_adj` holds; nothing on a solve path
        # branches on it. `own`: a second two-level PCMG on the same operator (the SNES's P, its
        # per-Jacobian coarse operator, installed on both by `_mg_pcs`, and rigid family),
        # configured by the recipe plus `DERIVATIVE_MG_OPTIONS` under `ksp_adj`'s own prefix, so
        # the SNES's KSP, PC and options are the same objects either way and the forward cannot
        # move. Its setup is one per linearization, lazily at the first derivative solve after
        # `setOperators`, exactly as a shared PC's is. The 'direct' escape hatch is exact: nothing
        # to own.
        #
        # Built before the case's options are written, so a case's `adj_`-prefixed keys
        # (`adj_mg_coarse_ksp_rtol = ...`) land after the recipe's and win: they reach the
        # derivative PC alone and the forward cannot move.
        pc_adj = pc
        if self.derivative_pc == "own" and self.pc_mg is not None:
            pc_adj = self.petsc.PC().create(comm=comm)
            pc_adj.setOptionsPrefix(self._prefix + "adj_")
            n_mg_keys = len(self._opt_keys_mg)
            self._setup_semicoarsen_mg(
                pc_adj, comm, prefix=self._prefix + "adj_", extra=DERIVATIVE_MG_OPTIONS
            )
            # The recipe's keys are the code's own configuration, marked consumed at write. The
            # level and coarse objects read them at PCSetUp, which a process that never solves a
            # derivative never reaches, so with `own` the default a forward-only process would leave
            # them in the database and a debug PETSc would print
            # `Option left: …-adj_mg_levels_1_pc_type … source: code` at finalize, onto the stdout a
            # subprocess row parses (`test_fo_pool_bitwise`). A query marks a key used and moves no
            # value; only these keys are marked, so a case's unused `adj_` key is still reported.
            opts = self.petsc.Options()
            for key in self._opt_keys_mg[n_mg_keys:]:
                _ = key in opts
            self.pc_mg_adj = pc_adj
            self._mg_pcs = (self.pc_mg, pc_adj)
        self._opt_keys = set_scoped_options(self._prefix, self.petsc_options or {})
        # ---- the adjoint's own KSP: FGMRES on the true residual ------------------------
        # With the SNES's GMRES behind an iterative-refinement loop, every transpose and tangent
        # solve takes several restarted passes, several times a Newton step's Krylov count on the
        # same (J, PC). One GMRES pass driven to a tight preconditioned rtol still leaves the true
        # residual far above it, and a right-preconditioned GMRES to an "unpreconditioned" tolerance
        # does the same: the estimate and the residual are decades apart, because this
        # preconditioner is nonlinear. PCMG with GMRES(4) line smoothers and a GMRES-wrapped GAMG
        # coarse solve is not a fixed linear operator, so plain GMRES's Arnoldi recurrence does not
        # describe the system it is applied to and x = M^-T(V y) is not the vector the recurrence
        # converged. Each pass buys a few decades of true residual in its first iterations and
        # wastes the rest reaching an estimate that means nothing.
        #
        # Flexible GMRES is the method for exactly this preconditioner: it stores the preconditioned
        # vectors Z_i = M^-T v_i and forms x = Z y, so its residual norm is the true residual
        # whatever the PC does between calls, and one run converges in fewer iterations than the
        # loop's passes, with no additional PCSetUp, because the PC object is shared (`setPC`),
        # never rebuilt. The refinement loop stays as the safety net that computes the true residual
        # and refines if the single run fell short; its expected pass count is 1.
        #
        # Its own object, never a mutation of the SNES's KSP: the forward's GMRES, side, norm and
        # tolerances are the measured recipe and every forward count is comparable to that recipe
        # only while it is untouched. The options prefix is the context's with `adj_` appended, so
        # the two are addressable separately and the `ksp_*` monitors a run asks for reach this one
        # too (`Linear jm1_adj_ solve converged ...`).
        self.ksp_adj: "PETSc.KSP" = self.petsc.KSP().create(comm=comm)
        self.ksp_adj.setOptionsPrefix(self._prefix + "adj_")
        self.ksp_adj.setType("fgmres")
        self.ksp_adj.setGMRESRestart(200)
        self.ksp_adj.setPC(pc_adj)
        self.ksp_adj.setOperators(self.mat, self.mat)
        self.ksp_adj.setTolerances(rtol=self.adjoint_rtol, max_it=200)
        # The residual curve is recorded: `adjoint_rtol` (1e-9 on the true transpose residual)
        # serves the tangent, the adjoint and the HVP's solves, two linear solves of every
        # Hessian-vector product, and without a history the iterations a looser tolerance would save
        # could only be projected. PETSc keeps the norm it already computes per iteration (FGMRES is
        # right-preconditioned, so it is the true residual); `reset=True` restarts the counter per
        # solve. A read of a number the solve already forms: no arithmetic moves, and the memo hit
        # below records an empty curve.
        self.ksp_adj.setConvergenceHistory(length=256, reset=True)
        self._opt_keys_adj = set_scoped_options(
            self._prefix + "adj_", adjoint_forwarded_options(self.petsc_options)
        )
        self.ksp_adj.setFromOptions()
        # `reset=True` is load-bearing, and the default is False. Without it the history accumulates
        # across every solve on a reused SNES, so `f_history[0]` stays the first solve's initial
        # residual forever and `f_norm_start` reports the cold residual at every warm solve. The
        # defect is latent exactly on the path where the context is reused, which is the common
        # path.
        self.snes.setConvergenceHistory(reset=True)
        self.snes.setFromOptions()
        self.build_timings["petsc_snes_ksp"] = time.perf_counter() - _t0

    #: Every PETSc object this context creates, by attribute name: `close` destroys each and the
    #: gate asserts none survives it. Listed rather than discovered so a new object has to be named
    #: here to exist.
    PETSC_OBJECTS = (
        "snes",
        "ksp_adj",  # the adjoint's FGMRES, sharing the SNES KSP's PC
        "pc_mg",  # the KSP's PC, held with its own reference (`getPC` increments)
        "pc_mg_adj",  # the derivative path's own PC under `own`, else None
        "mat",
        "x",
        "b",
        "_fnorm_vec",
        "_x_all",
        "_scatter",
        "_x_zero",  # the served world's gather to rank 0
        "_scatter0",
        "_cover_vec",  # the served world's cover gather
        "_cover_sct",
        "_p_mat",
        "_coarse",
        "_coarse_nns",
    )

    def close(self) -> None:
        """Destroy the PETSc objects.

        Explicit, so that nothing (the full-length `_x_all`, the scatter, the norm vector) is left
        to petsc4py's deallocator, which runs when the cyclic collector gets to the context, not
        when it is closed.
        """
        from jaxmali.runtime.petsc import clear_scoped_options

        # served: `PETSc.Mat.destroy` and friends are collective on the world's objects
        if getattr(self, "_served_id", None) is not None and getattr(self, "mat", None) is not None:
            self.served_send("close")
        clear_scoped_options(getattr(self, "_opt_keys", []))
        clear_scoped_options(getattr(self, "_opt_keys_adj", []))
        clear_scoped_options(getattr(self, "_opt_keys_mg", []))
        self.jac_store = {}
        self.last_fill_values = None
        # the per-state store's objects, every rank's own, in one order
        for h in list(getattr(self, "lin_held", {}).values()):
            h.destroy()
        self.lin_held = {}
        self.lin_served = None
        for name in self.PETSC_OBJECTS:
            obj = getattr(self, name, None)
            if obj is not None:
                obj.destroy()
        # The allocator's retention, returned: glibc keeps a closed context's freed pages in its
        # arenas, and a fresh context per cold fallback would otherwise keep each closed context's
        # pages on every rank. Every rank closes its own context, so every rank trims its own heap.
        # Memory only: no value moves. Not on a huge-page heap: `_trim_heap` skips it.
        _trim_heap()


def _huge_page_heap() -> bool:
    """Whether glibc's arenas sit on huge pages in this process.

    The ``glibc.malloc.hugetlb`` tunable set (1 or 2) in ``GLIBC_TUNABLES``, which ``ld.so`` read at
    its start and which `runtime/launch.py` sets, or THP ``always`` system-wide.

    Returns:
        Whether they do.
    """
    for tunable in os.environ.get("GLIBC_TUNABLES", "").split(":"):
        name, _, value = tunable.partition("=")
        if name.strip() == "glibc.malloc.hugetlb" and value.strip() not in ("", "0"):
            return True
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as fh:
            return "[always]" in fh.read()
    except OSError:
        return False


def _trim_heap() -> None:
    """Glibc's ``malloc_trim(0)``: free pages back to the OS.

    A no-op where the C library has no such entry point (a non-glibc libc), since what it returns is
    memory, never a value.

    Not on a huge-page heap. Under `glibc.malloc.hugetlb=1` glibc's arenas are 2 MB transparent huge
    pages. `malloc_trim` applies `mmap.MADV_DONTNEED` to each free chunk's 4 KB-aligned interior,
    and that splits every huge page a free chunk covers in part. The discarded subpages leave the
    rank's RSS but stay allocated, unmapped by any process, until the kernel's deferred split runs
    under reclaim, and an OOM guard on available memory can fire before reclaim does. The next
    context then faults fresh pages for the same objects instead of reusing the freed ones, so
    available memory falls by what was trimmed while the processes' own footprint is unchanged.
    Untrimmed, a closed context's free chunks stay mapped and the next context's allocations reuse
    them. The trim still runs on a 4 KB heap, where it returns the pages.
    """
    import ctypes

    if _huge_page_heap():
        return
    try:
        trim = ctypes.CDLL(None).malloc_trim
    except (OSError, AttributeError):
        return
    trim(0)


def fo_solve(
    grid: FOGrid,
    fields: dict,
    u0: np.ndarray | None = None,
    *,
    dirichlet_values: np.ndarray | None = None,
    norm_f_scaled_tol: float = 1.0e-5,
    ksp_rtol: float = 1.0e-8,
    max_newton: int = 50,
    petsc_options: dict | None = None,
    jac: FOJacobian | None = None,
    pc_recipe: str = "semicoarsen-mg",
) -> FOSolveResult:
    """One-shot convenience over :class:`FOSolveContext`.

    One-shot convenience over :class:`FOSolveContext` (the gates use it; anything that solves
    repeatedly holds a context instead).

    Args:
        grid: The FO grid.
        fields: The FO fields per node.
        u0: The starting iterate, or None for zeros.
        dirichlet_values: The prescribed velocities at the SDBC nodes, or None.
        norm_f_scaled_tol: The Newton stopping tolerance, the deck's NOX Test 0.
        ksp_rtol: The linear solves' relative tolerance, the deck's.
        max_newton: The Newton cap, the deck's ``MaxIters``.
        petsc_options: The PETSc options, or None.
        jac: A pattern built for this structure, or None to build one.
        pc_recipe: The forward preconditioner: ``semicoarsen-mg`` or the serial ``direct``.

    Returns:
        The result.
    """
    ctx = FOSolveContext(
        grid,
        norm_f_scaled_tol=norm_f_scaled_tol,
        ksp_rtol=ksp_rtol,
        max_newton=max_newton,
        petsc_options=petsc_options,
        jac=jac,
        pc_recipe=pc_recipe,
    )
    try:
        return ctx.solve(fields, u0, dirichlet_values=dirichlet_values)
    finally:
        ctx.close()
