"""The owned FO solver's head: backend + capability table, behind the backend protocol.

``FOBackend`` is `solver/backend.py`-shaped: one warm context per template,
``solve(fields) -> u_edge`` in the model's output convention: the nodal->edge projection P
(``mesh.fem.edge_projection``, the rule written once) followed by the layer-fraction depth average
A′ (``mesh.fem.depth_average``), then MALI's post-solve edge semantics: zeros outside the
projection's validity/dynamic coverage and the uphill-margin zeroing
(``extent.uphill_margin_edges``: MALI applies it after every solve, so the model's ``u_edge``
includes it whichever solver produced the nodes).

Per solve the FEM grid re-derives from the state (``fo_grid_at_state``: masks -> extension ->
culling -> wedges), which is what makes ice-extent change a plain function evaluation here rather
than a rebuild event.

The adjoint is the IFT on the retained context: ``lam = J^{-T} (P A')^T seed`` by
``KSPSolveTranspose`` on the same assembled J and preconditioner the forward built, then
``theta_bar = -(dF/dtheta)^T lam`` by one sweep over the traced residual. Both transposes come from
the forward definitions (the output map's from :meth:`FOBackend.u_edge_from_nodes`, the state map's
from ``assembly.fo_state_fields``), so no second, hand-written map exists to drift. That single
sweep returns every declared ``wrt`` at once, which is the structural difference from MALI's
per-parameter Sacado passes.
"""

import contextlib
import functools
import hashlib
import os
import threading
import time
from typing import TYPE_CHECKING, Any, TypeVar, cast

import jax
import jax.numpy as jnp
import numpy as np

from jaxmali.mesh.mesh import Mesh
from jaxmali.runtime.records import artifacts_dir
from jaxmali.solver.capabilities import FieldSpec, ParamSpec, SolverCapabilities
from jaxmali.solver.diagnostic import (
    DEFAULT_NODE_KIND,
    DiagnosticSolver,
    OutputConvention,
    is_primitive_node,
    select_node_builder,
)
from jaxmali.solver.fo.assembly import fo_lateral_nodes as _fo_lateral_nodes

if TYPE_CHECKING:
    from collections.abc import Callable

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.core.controls import Controls
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.fem import FemGrid
    from jaxmali.model import Process
    from jaxmali.parameterizations.extent import FemGeometrySelection
    from jaxmali.solver.fo.assembly import FOGrid, FOStatic
    from jaxmali.solver.fo.jacobian import FOJacobian
    from jaxmali.solver.fo.solve import FOPermutation, FOSolveContext


def thickness_key(h: "np.ndarray") -> str:
    """A thickness field's bits as one key.

    The record written at a state finds the ``betaSolve`` of the solve at that state
    (``FOBackend.beta_exports``) by it.

    Args:
        h: The thickness.

    Returns:
        The key.
    """
    return hashlib.sha256(
        np.ascontiguousarray(np.asarray(h, dtype=np.float64)).tobytes()
    ).hexdigest()


#: The attribution toggle: the eager head chains instead of the compiled kernel. Read once; never a
#: run setting.
_HEAD_EAGER = os.environ.get("JAXMALI_HEAD_EAGER", "0") == "1"

#: The tangent stash's budget, in bytes. A `du` is a full nodal velocity field held on rank 0, whose
#: peak the scan's reverse-mode residuals already set. Beyond the budget the oldest entry goes (the
#: backward visits the latest steps first, so the ones kept are the ones hit first) and a step past
#: the budget recomputes its stage 1: no thrash, because the backward never inserts.
TANGENT_STASH_MB = 256

#: The u* store's budget, in bytes. An entry is one forward step's converged nodal velocity, the
#: tangent stash's own object size, held on rank 0 only (a served worker never sees a forward
#: solve's result; the install broadcasts the state and the derivative commands carry u*). Beyond it
#: the oldest entry goes, and a walk past the budget re-solves its earliest steps from the same
#: seeds, so nothing thrashes: a lookup never inserts.
U_STORE_MB = 256


#: a backend method, whose signature the serialising wrapper keeps
_Method = TypeVar("_Method", bound="Callable[..., object]")


def _serialised(fn: _Method) -> _Method:
    """One backend, one caller at a time.

    XLA:CPU dispatches independent ``pure_callback``s on its intra-op thread pool, and this backend
    holds a one-slot linearization memo and one PETSc context: on a thermal composition the primal
    adjoint and the HVP's root adjoint can enter concurrently, both miss the memo, and both rebuild
    the linearization. Every public operator takes this re-entrant lock; the nodes' multi-call hosts
    hold it across their calls. Re-entrant, so an operator that calls another (the HVP its adjoint)
    does not deadlock on itself.

    And the kernels run where the model runs. JAX runs a ``pure_callback``'s host function under
    ``default_device(<cpu 0>)`` (JAX's ``pure_callback_impl``; the lowered path
    calls the same impl), every operator here is reached through one, and the kernels' arguments are
    ``jnp.asarray(<numpy>)``: uncommitted, so they follow the default device. On a box with an
    accelerator the kernels would run on the host when called through the node, the answer right and
    only the wall to show for it. So the host entry is also where the device is entered: the one
    this backend was built on (:func:`ambient_device`, read outside any callback). With one device
    that is JAX's callback device, so the CPU path is unmoved by construction; the callback
    placement stays selectable (``fo_kernel_placement = callback``).

    Args:
        fn: The method.

    Returns:
        The serialised method.
    """

    @functools.wraps(fn)
    def wrapper(self: "FOBackend", *args: object, **kwargs: object) -> object:
        with self.host_lock, _kernel_placement(self):
            return fn(self, *args, **kwargs)

    return cast("_Method", wrapper)


def ambient_device() -> "jax.Device":
    """The device this process computes on when nothing overrides it.

    An explicit ``jax.default_device`` if one is active, else the default backend's first device.
    Read outside any callback (a backend is built by the factory on the main thread): inside one JAX
    has already replaced it with CPU 0, which is the defect.

    Returns:
        The device.
    """
    return jax.config.jax_default_device or jax.devices()[0]


#: The XLA flags under which a kernel may be compiled inside a `pure_callback` on an accelerator:
#: either one turns the GPU autotuner off. See :func:`refuse_in_callback_autotuning`.
NO_AUTOTUNE_FLAGS = ("--xla_gpu_autotune_level=0", "--xla_gpu_deterministic_ops=true")


def refuse_in_callback_autotuning(device: "jax.Device", xla_flags: "str | None" = None) -> None:
    """Raise, at build time, on the one configuration that deadlocks.

    A config failure raises with its fix named; it never hangs.

    XLA's GPU autotuner runs candidate kernels on the device at compile time, and this backend's
    kernels are first compiled inside a ``pure_callback`` (the startup solve goes through the node),
    where the outer program is parked on that device: the run stops before its first SNES line, its
    threads waiting and the GPU idle, while ``--xla_gpu_autotune_level=0`` and
    ``--xla_gpu_deterministic_ops=true`` both run. A hang is indistinguishable from a slow run, so
    the configuration is refused here instead.

    Nothing to refuse on a CPU device (no GPU autotuner), nor under
    ``fo_kernel_placement = callback`` (the kernels then compile for the host). XLA reads
    ``XLA_FLAGS`` when the backend initialises, which has happened by now, so this cannot set the
    flag, only say which one the launch environment owes.

    Args:
        device: The backend's device.
        xla_flags: ``XLA_FLAGS``, or None.

    Raises:
        RuntimeError: If the kernels would compile under XLA's GPU autotuner.
    """
    if getattr(device, "platform", "cpu") == "cpu":
        return
    from jaxmali.solver.fo.solve import kernel_placement

    if kernel_placement() == "callback":
        return
    flags = os.environ.get("XLA_FLAGS", "") if xla_flags is None else xla_flags
    if any(f in flags.split() for f in NO_AUTOTUNE_FLAGS):
        return
    raise RuntimeError(
        f"the FO backend's kernels run on {device} and are first COMPILED inside a "
        "pure_callback, where XLA's GPU autotuner DEADLOCKS ("
        "every thread in futex_do_wait, the device idle, no error). Export one of "
        f"{NO_AUTOTUNE_FLAGS} in XLA_FLAGS before the process starts — the second also "
        "makes a repeat BITWISE a repeat on the device, which the first does not — or "
        "select the host placement with JAXMALI_FO_KERNEL_PLACEMENT=callback."
    )


def _kernel_placement(backend: "FOBackend") -> "contextlib.AbstractContextManager":
    """The default-device context one host entry runs its re-entrant kernels under.

    Args:
        backend: The FO backend.

    Returns:
        The context.
    """
    from jaxmali.solver.fo.solve import kernel_placement

    if kernel_placement() == "callback":
        return contextlib.nullcontext()
    return jax.default_device(backend.kernel_device)


#: The surface's slot on the seed's interface axis: 0, because the array is MALI's `uReconstructX/Y`
#: layout and that axis is surface-first. Named once so no consumer spells it again:
#: `TOP = n_if - 1` ("node_level 0 is the bottom") is the bed. `|uReconstruct[0]| - surfaceSpeed` is
#: exactly 0.0 at the median on MALI's own output.
SURFACE_INTERFACE = 0

#: The thermal node's primitive prefix and its solve primitive's name. The remat policy
#: (`model.save_solver_callbacks`) must save this node's outputs exactly as it saves the engine's:
#: recomputing either is a velocity solve, and on a thermal deck it is a velocity solve plus the
#: same-step heating export. A row binds the policy's string to this constant, as it does the
#: engine's.
THERMAL_PRIMITIVE_PREFIX = "jaxmali_thermal"
THERMAL_SOLVE_PRIMITIVE = f"{THERMAL_PRIMITIVE_PREFIX}_solve"

FO_CAPABILITIES = SolverCapabilities(
    # The residual's own traced arguments. Every name here has an FD row in
    # tests/petsc/test_fo_adjoint.py: declared == gated, never earlier. 'temperature' is declared
    # only when the deck is temperature-based (FOBackend.__init__ narrows the table per template: a
    # constant-A deck never lets temperature reach the viscosity, so declaring it would promise a
    # gradient that is structurally zero).
    differentiable={
        "thickness": ParamSpec(space="cell", units="(m yr^-1) per m"),
        "bedTopography": ParamSpec(space="cell", units="(m yr^-1) per m"),
        "muFriction": ParamSpec(space="cell", units="(m yr^-1) per friction unit"),
        "temperature": ParamSpec(space="cell-layer", units="(m yr^-1) per K"),
        "stiffnessFactor": ParamSpec(
            space="cell",
            units="(m yr^-1) per unit stiffness",
            constraints=(
                "the residual consumes log(s) interpolated to QPs, so s must be > 0; "
                "the live interface takes a BARE log (Interface.cpp:217) and does not "
                "floor it, and neither do we"
            ),
        ),
    },
    # Empty, and that is the honest state. `refused={}` is not "FO honours everything": it is an
    # unchecked claim about every option, and `check_refusals` iterating an empty dict asserts
    # nothing.
    #
    # `nonzero_sea_level` is not FO's ceiling to declare. (a) It is a value constraint, owned by
    # `core.config.CONSTRAINED["config_sea_level"] = {0.0}`. (b) The divergence is Albany vs MALI
    # (Albany's per-QP grounded test is structurally blind to sea level while MALI's flotation
    # criterion sees it), and FO mirrors Albany, so FO is blind exactly as Albany is.
    #
    # No placeholder goes here to keep a row green: an entry invented to give `check_refusals` a
    # loop body would be the vacuity it exists to catch, one level up. The capability declaration
    # says what this solver cannot do at all; until FO has such a ceiling, the honest declaration is
    # empty.
    refused={},
    output=FieldSpec(
        # Albany's internal velocity unit is m/yr, so nothing is applied at the
        # boundary — declared explicitly, because an empty `conversion` with no
        # token is indistinguishable from a forgotten one.
        units="m yr^-1 [no conversion]",
        space="edge-normal",
        vertical="depth-averaged",
        # Cold serial solves are deterministic: one process, one preconditioner setup order, jitted
        # JAX assembly: bitwise on repeat, and across XLA:CPU parallelism (u_edge and the node-space
        # u* are bitwise identical at affinity 4 and affinity 1, and whichever cached executable is
        # loaded). The adjoint is not.
        determinism_atol=0.0,
    ),
    adjoint_style="ift",
    derivative_modes=("reverse", "forward", "hvp"),
    # The seeded node's second output is differentiable here. It costs no extra solve: the cotangent
    # is gathered to node space by `seed_to_nodes` (the transpose of `seed_from_nodes`'s scatter,
    # the same index pair by construction) and added to `(P A')^T seed` before the one
    # ``KSPSolveTranspose``.
    seed_output_cotangent=True,
    # The same-step heating exports: the solve's second output, declared. `FOBackend.heating()`
    # returns exactly these three keys. The unit boundary is the load-bearing column: everything
    # here starts in Albany's kPa/km/(m/yr) system.
    aux_outputs={
        "heat_dissipation": FieldSpec(
            units="deg s^-1",
            space="cell-layer (n_layers, n_cells)",
            vertical="layer, SURFACE-FIRST",
            determinism_atol=0.0,
            # `/(rho_ice * cp_ice)` is what makes the units deg/s
            # (mpas_li_velocity_external.F:626-628). rho_ice rides on FOGrid; CP_ICE is registered
            # in the spelled-once row so this export does not carry a third copy.
            conversion=("CP_ICE",),
        ),
        "dissipation_vertex": FieldSpec(
            units="Albany internal (kPa-based) [Albany-native]",
            space="vertex-layer (n_vertices, n_layers)",
            vertical="layer, SURFACE-FIRST",
            determinism_atol=0.0,
            # Deliberately raw: this is the seam-side quantity (dissipationHeatOnPrisms,
            # Interface.cpp:538-541), exported so both ends of MALI's own chain are comparable
            # against banked output. Converting it would destroy the thing it exists to compare.
            conversion=(),
        ),
        "basal_friction_flux": FieldSpec(
            units="W m^-2",
            space="cell",
            vertical="basal node (level 0 == the cell centre)",
            determinism_atol=0.0,
            # The factor a physics reading misses: beta is kPa-based here while MALI's betaSolve is
            # Pa-based, so the export carries an explicit 1000.
            conversion=("ALBANY_STRESS_UNIT_PA", "SECONDS_PER_YEAR"),
        ),
    },
)


def _tick_marks(ctx: "FOSolveContext | None") -> dict:
    """``{phase: (seconds, count)}`` of a context's ticks — the mark taken before an adopt.

    Args:
        ctx: The solve context, or None.

    Returns:
        The marks.
    """
    return {k: (float(v[0]), int(v[1])) for k, v in (getattr(ctx, "timings", {}) or {}).items()}


def _tick_deltas(ctx: "FOSolveContext | None", before: dict) -> dict:
    """The seconds each phase ticked since ``before``.

    An install resets the ticks (`FOSolveContext.install_state`), so a phase whose count fell is
    read whole.

    Args:
        ctx: The solve context, or None.
        before: The marks before.

    Returns:
        ``{phase: seconds}``.
    """
    out = {}
    for k, v in (getattr(ctx, "timings", {}) or {}).items():
        s, n = float(v[0]), int(v[1])
        s0, n0 = before.get(k, (0.0, 0))
        out[k] = s if n < n0 or (n == n0 and s < s0) else s - s0
    return out


def host_ticks(
    be: "FOBackend", n_log: int, t0: float, t_solved: float, t_heat: float, t_lay: float
) -> None:
    """The thermal node's host call, split on rank 0.

    The node's forward host call (`host` / `host_solve` below) runs the solve, then the heating and
    the velocity's layer interpolation. Their seconds are written into this solve's own `solve_log`
    entry's ``timings``, as ``[seconds, 1]`` under ``host_fields_and_solve`` (the call's entry to
    `solve()`'s return, so less the entry's SNES ``total`` and ``driver_s`` it is the fields'
    marshalling), ``host_heating`` (of which ``host_beta_export``, the writer's ``betaSolve``
    export, when one was registered; and ``host_heating_<name>``, the dissipation export's portions,
    `heating_split`), ``host_u_layers`` and ``host_outputs`` (the host arrays handed back to XLA).
    ``timings`` because a run's record (`runtime.records`) reads an entry's ``timings`` by name.
    Every reader takes its keys by name, and the ``host_`` ones sit outside the SNES ``total`` they
    are banked beside.

    Written only when ``solve()`` appended that entry (``n_log``, the log's length before it), so no
    other solve's entry is touched. A clock read and a dict entry: no array, no PETSc object and no
    argument moves.

    Args:
        be: The FO backend.
        n_log: The solve log's length before the solve.
        t0: The call's entry [s].
        t_solved: The solve's return [s].
        t_heat: The heating's end [s].
        t_lay: The layer interpolation's end [s].
    """
    log = getattr(be, "solve_log", None)
    if log is None or len(log) <= n_log:
        return
    t = log[-1].setdefault("timings", {})
    t["host_fields_and_solve"] = [t_solved - t0, 1]
    t["host_heating"] = [t_heat - t_solved, 1]
    # of which the `betaSolve` export (`FOBackend.heating`), when a writer asked
    beta_s = getattr(be, "beta_export_s", None)
    if beta_s is not None:
        t["host_beta_export"] = [float(beta_s), 1]
    # of which the dissipation's send, walk and gather, its verdict, and JAX's compile events inside
    # the heating (`heating_split`)
    for k, v in (getattr(be, "heating_split", None) or {}).items():
        t[f"host_heating_{k}"] = v
    t["host_u_layers"] = [t_lay - t_heat, 1]
    t["host_outputs"] = [time.perf_counter() - t_lay, 1]


def heating_split(ctx: "FOSolveContext | None", th0: dict, cm0: dict) -> dict:
    """The heating export's portions on rank 0.

    The heating export's portions on rank 0, ``{name: [seconds, count]}`` for `host_ticks`'
    ``host_heating_<name>``: ``send`` (the served ``dissipation`` command's send), ``kernel`` (this
    rank's walk) and ``gather`` (the disjoint gather, where rank 0 waits for the workers) as the
    context's ``thermal_timings`` moved over the call (`th0` its copy before); ``held`` 1 when the
    export took the installed state's compiled program and 0 when it walked the eager kernel
    (`FOSolveContext.dissipation_elements`' verdict); and ``jax_<event>`` JAX's compile events
    inside the call (`runtime.compile_meter`, `cm0` its copy before). A copy of two dicts and their
    differences: nothing the export computes.

    Args:
        ctx: The solve context, or None.
        th0: The context's thermal timings before the call.
        cm0: JAX's compile meter before the call.

    Returns:
        ``{name: [seconds, count]}``.
    """
    from jaxmali.runtime import compile_meter

    th1 = getattr(ctx, "thermal_timings", None) or {}
    out = {
        k: [float(th1.get(f"primal_{k}", 0.0)) - float(th0.get(f"primal_{k}", 0.0)), 1]
        for k in ("send", "kernel", "gather")
    }
    out["held"] = [float(bool(getattr(ctx, "diss_held", False))), 1]
    for k, v in compile_meter().items():
        s0, n0 = cm0.get(k, (0.0, 0))
        out[f"jax_{k}"] = [float(v[0]) - float(s0), int(v[1]) - int(n0)]
    return out


def top_descending(e: np.ndarray, k: int) -> np.ndarray:
    """``np.argsort(e)[::-1][:k]`` without sorting ``e``.

    The seed census's worst nodes, every solve on rank 0, without a full sort over every FEM node.
    The ``k`` largest are partitioned out and sorted among themselves, which is the full sort's
    answer exactly when they are finite, distinct and above every other value; anything else (a tie
    at the boundary or among them, a NaN or an infinity, fewer than ``k + 1`` values) takes the full
    sort.

    Args:
        e: The values.
        k: How many.

    Returns:
        The ``k`` largest values' indices, largest first.
    """
    if e.size <= k:
        return np.argsort(e)[::-1][:k]
    part = np.argpartition(e, e.size - k)[e.size - k :]
    v = e[part]
    if not np.all(np.isfinite(v)) or np.unique(v).size != k or np.count_nonzero(e >= v.min()) != k:
        return np.argsort(e)[::-1][:k]
    return part[np.argsort(v)[::-1]]


def _host_nbytes(obj: tuple, depth: int = 0) -> int:
    """The array bytes an object holds.

    Arrays (numpy or jax) by `.nbytes`, walking dicts, sequences and dataclass / object attributes;
    the op-log's sizing of a construct.

    Args:
        obj: The object.
        depth: The walk's depth so far.

    Returns:
        The bytes.
    """
    if depth > 4 or obj is None:
        return 0
    nb = getattr(obj, "nbytes", None)
    if isinstance(nb, int) and hasattr(obj, "shape"):
        return int(nb)
    if isinstance(obj, dict):
        return sum(_host_nbytes(v, depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_host_nbytes(v, depth + 1) for v in obj)
    d = getattr(obj, "__dict__", None)
    if d is None and hasattr(obj, "__dataclass_fields__"):
        d = {f: getattr(obj, f, None) for f in obj.__dataclass_fields__}
    if isinstance(d, dict):
        return sum(_host_nbytes(v, depth + 1) for v in d.values())
    return 0


def _frozen_linearization(**parts: object) -> dict:
    """Store a linearization memo with its arrays read-only.

    Nothing mutates ``keep``, ``cell_m`` or ``ffields``, but a cache whose key is right and whose
    contents are changed by someone else is the defect a purity convention exists to prevent.
    Freezing converts a future silent corruption into a raised error at the point of the write.
    ``u`` already arrives read-only from PETSc.

    Args:
        **parts: The memo's entries.

    Returns:
        The memo.
    """
    import types

    for k in ("keep", "cell_m", "u"):
        v = parts.get(k)
        if isinstance(v, np.ndarray):
            v = v.view()
            v.flags.writeable = False
            parts[k] = v
    ff = parts.get("ffields")
    if isinstance(ff, dict):
        frozen = {}
        for k, v in ff.items():
            if isinstance(v, np.ndarray):
                v = v.view()
                v.flags.writeable = False
            frozen[k] = v
        parts["ffields"] = types.MappingProxyType(frozen)
    return parts


def pull_out_of(
    be: "FOBackend",
    un: "jax.Array",
    fg: "FemGrid",
    keep: "np.ndarray | jax.Array",
    seed: "np.ndarray | jax.Array",
) -> "jax.Array":
    """``(P A')^T seed`` at the nodal state ``un``.

    A traced function of ``un`` so the HVP's ``dlam`` right-hand side can differentiate it along
    ``du``. The map is linear in ``u``, so this term vanishes for the current output convention; it
    is written explicitly rather than assumed away, because a future convention with any
    ``u``-dependence in the projection would need it and a silent zero would be indistinguishable
    from a dropped term.

    Args:
        be: The FO backend.
        un: The velocity per node and component.
        fg: The FEM grid's structure.
        keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.
        seed: The output's cotangent.

    Returns:
        ``(P A')^T seed``.
    """
    _, pull = jax.vjp(lambda x: be.u_edge_from_nodes(x, fg, keep), un)
    (c,) = pull(jnp.asarray(seed, dtype=jnp.float64))
    return c


class FOBackend:
    """One warm FO context over a template dir (grid file + namelist + deck)."""

    capabilities = FO_CAPABILITIES

    def __init__(
        self,
        template_dir: str,
        *,
        norm_f_scaled_tol: float | None = None,
        petsc_options: dict | None = None,
        adjoint_rtol: float | None = None,
        derivative_pc: "str | None" = None,
        derivative_elem_block: int = 0,
        linearization_retention: "str | None" = None,
        linearization_held: "str | None" = None,
        linearization_scope: "str | None" = None,
        capacity: "str | None" = None,  # the static's fixed-capacity vertex set
        nonconvergence_error: "bool | None" = None,  # None is the case's
    ) -> None:
        """Read the template and resolve the backend's options.

        Args:
            template_dir: The template directory: the grid file, the namelist and the deck.
            norm_f_scaled_tol: The Newton stopping tolerance, or None for the deck's.
            petsc_options: The forward solve's PETSc options, or None.
            adjoint_rtol: The linear solves' tolerance, or None for the context's.
            derivative_pc: The derivative solves' preconditioner, or None for the default.
            derivative_elem_block: The derivative kernels' element block, or 0 for the banked block.
            linearization_retention: What the linearization retains, or None for the default.
            linearization_held: What the per-state store holds, or None for the default.
            linearization_scope: Which states the store keeps, or None for the default.
            capacity: The fixed capacity's vertex set, or None for the default.
            nonconvergence_error: Whether a diverged solve raises, or None for the case's.

        Raises:
            ValueError: If an option's spelling is unknown.
        """
        from jaxmali.mesh.io import edge_projection_from_file
        from jaxmali.solver.fo.assembly import fo_static
        from jaxmali.solver.fo.solve import (
            CAPACITY_DEFAULT,
            CAPACITY_SPELLINGS,
            DERIVATIVE_PC_DEFAULT,
            DERIVATIVE_PC_SPELLINGS,
            LINEARIZATION_RETENTION_DEFAULT,
            LINEARIZATION_RETENTION_SPELLINGS,
        )

        # The fixed capacity's vertex set is this backend's argument: `one_ring` (the default) or
        # `mesh` (every vertex: the superset no evolution of the extent can leave). It is the
        # static's (`fo_static(capacity=)`), so the served workers see it through the grid rank 0
        # constructs; validated here so a wrong value fails at construction.
        self.capacity: str = CAPACITY_DEFAULT if capacity is None else str(capacity)
        if self.capacity not in CAPACITY_SPELLINGS:
            raise ValueError(f"capacity={capacity!r}: not one of {CAPACITY_SPELLINGS}")

        # The per-state linearization store's spelling is this backend's argument, forwarded to
        # every context it builds. `None` is the table's default (`single`), a constant; resolving a
        # case's value (the caller, the declared override, `namelist.jaxmali`) is the factory's, and
        # the default that runs `per_state` is the composition's (`inversion.study`).
        self.linearization_retention: str = (
            LINEARIZATION_RETENTION_DEFAULT
            if linearization_retention is None
            else linearization_retention
        )
        if self.linearization_retention not in LINEARIZATION_RETENTION_SPELLINGS:
            raise ValueError(
                f"linearization_retention={linearization_retention!r}: not one of "
                f"{LINEARIZATION_RETENTION_SPELLINGS}"
            )
        # The held set and the scope: the third and fourth argument spellings, this backend's.
        # `None` is the table's default (`all`), a constant; a case's value is the factory's to
        # resolve (`linearization_held_for_case` / `linearization_scope_for_case`: the caller, the
        # declared override, the case's file, the default), carried to every rank in the context's
        # build kw and recorded by `operator_configuration`, so no rank's environment decides what
        # the collective store holds
        from jaxmali.solver.fo.solve import (
            LIN_HELD_DEFAULT,
            LIN_HELD_SPELLINGS,
            LIN_SCOPE_DEFAULT,
            LIN_SCOPES,
        )

        self.linearization_held: str = (
            LIN_HELD_DEFAULT if linearization_held is None else str(linearization_held)
        )
        if self.linearization_held not in LIN_HELD_SPELLINGS:
            raise ValueError(
                f"linearization_held={linearization_held!r}: not one of {LIN_HELD_SPELLINGS}"
            )
        self.linearization_scope: str = (
            LIN_SCOPE_DEFAULT if linearization_scope is None else str(linearization_scope)
        )
        if self.linearization_scope not in LIN_SCOPES:
            raise ValueError(
                f"linearization_scope={linearization_scope!r}: not one of {LIN_SCOPES}"
            )
        #: the head's half of the store: theta key -> (the frozen linearization, the root's digest),
        #: insertion-ordered, bounded by the context's count
        self.lin_store: dict = {}
        self.n_lin_store_hits = 0
        self.n_lin_store_misses = 0
        #: `scope = control` / `current`: the most recently used distinct control keys
        #: (`control_key`: two / one kept); one more drops every other control's entries on every
        #: rank (`_scope_control`). `_lin_state_ctrl` is each state key's control: the store's
        #: entries are keyed on the state
        self.lin_scope_keys: list = []
        self._lin_state_ctrl: dict = {}

        # The derivative path's preconditioner is this backend's argument, forwarded to every
        # context it builds, so two backends in one process may differ. `None` is the table's
        # default (`own`), a constant, never the environment or the active configuration: resolving
        # a case's value (the caller, the declared override `JAXMALI_FO_DERIVATIVE_PC`,
        # `namelist.jaxmali`) is `solver/factory.derivative_pc_for_case`'s, once, where the case is
        # read. Validated here so a wrong value fails at construction, not at the first solve.
        self.derivative_pc: str = DERIVATIVE_PC_DEFAULT if derivative_pc is None else derivative_pc
        if self.derivative_pc not in DERIVATIVE_PC_SPELLINGS:
            raise ValueError(
                f"derivative_pc={derivative_pc!r}: not one of {DERIVATIVE_PC_SPELLINGS}"
            )

        # The linear solves' tolerance: `adjoint_rtol` on the true transpose residual serves the
        # tangent, the adjoint and the HVP's solves. None keeps the context's own 1e-9, the operator
        # every banked derivative was taken with; a value is a caller's override, forwarded to every
        # context this backend builds.
        self.adjoint_rtol = adjoint_rtol
        # The derivative θ-kernels' element block: this backend's argument, forwarded to every
        # context it builds (`FOSolveContext(derivative_elem_block=)`, broadcast to the served
        # workers). 0 inherits the banked block (`solve.banked_block_kw`): at the default the
        # kernels are built with exactly the arguments they had; validated here so a wrong value
        # fails at construction
        if isinstance(derivative_elem_block, bool) or int(derivative_elem_block) < 0:
            raise ValueError(
                f"derivative_elem_block={derivative_elem_block!r}: a positive element block, "
                "or 0 for the banked block"
            )
        self.derivative_elem_block: int = int(derivative_elem_block)

        # The default is the deck's own NOX Test 0 (1e-5): it is the solver's contract with Albany.
        # An instrument measuring differences needs more: the FD/adjoint gap is all the stopping
        # rule (on humboldt 7.7e-04 at 1e-5 and 1.1e-07 at 1e-7, then floors), so at deck tolerance
        # an FD row resolves only ~1e-3 relative and an excess below ~1x tol says nothing about the
        # adjoint. FD rows that re-earn the reference bank pass 1e-7 here; nothing else should.
        self.norm_f_scaled_tol = norm_f_scaled_tol
        # the forward PC's spelling, resolved on rank 0 once. `linear` appends its nine options
        # after the caller's, so they travel to every rank with the build (`kw`, below) and land
        # under the SNES's prefix as a case's `petsc.jaxmali` does; `krylov` (the default) keeps the
        # caller's options as they were handed in
        from jaxmali.solver.fo.solve import forward_petsc_options, forward_preconditioner

        self.forward_preconditioner: str = forward_preconditioner()
        self.petsc_options = forward_petsc_options(
            petsc_options, self.forward_preconditioner, self.derivative_pc
        )
        self.static = fo_static(template_dir, capacity=self.capacity)
        # the PB1982 law's spelling, resolved on rank 0 once and carried in the static's params into
        # every `FOGrid` (`fo_grid_at_state`'s `**params`), so the served workers take it from the
        # grid payload rather than resolving it themselves
        from jaxmali.solver.fo.solve import flow_rate_branches

        self.static = self.static._replace(
            params={**self.static.params, "flow_rate_branches": flow_rate_branches()}
        )
        self.interp = edge_projection_from_file(os.path.join(template_dir, "landice_grid.nc"))
        self.template_dir = template_dir
        self.last_seed: tuple[np.ndarray, ...] | None = None
        #: Cold fallbacks taken. A warm solve that fails its line search is retried from cold rather
        #: than ending the run; this counts how often, because a run that quietly falls back on half
        #: its steps has lost the warm-start benefit. Report the warm claim net of it.
        self.cold_fallbacks: int = 0
        #: Failed warm solves retried under FGMRES on the same context before any cold fallback (the
        #: variant `fo_failed_solve_krylov = fgmres`), and how many of those retries converged:
        #: counted, never silent, for `cold_fallbacks`' own reason.
        self.krylov_retries: int = 0
        self.krylov_rescues: int = 0
        #: The step-on. `config_nonconvergence_error` as the case sets it
        #: (`FOStatic.nonconvergence_error`), unless the caller sets it: a walk that takes a
        #: derivative passes True (`inversion.study.model_options`), because a failed solve has no
        #: root to differentiate at. Under False a solve that fails warm, on its retry and cold
        #: returns its guess, as Albany returns MALI's, and `step_ons` counts it; its heating is the
        #: previous solve's (`heating`).
        self.nonconvergence_error: bool = (
            bool(self.static.nonconvergence_error)
            if nonconvergence_error is None
            else bool(nonconvergence_error)
        )
        self.step_ons: int = 0
        self._last_heating: "dict | None" = None
        #: One record per solve: Newton, KSP, start/end residual, wall, and the build counters. The
        #: series is the deliverable, not its mean.
        self.solve_log: list = []
        #: The seed ledger, `(‖F(seed)‖, ‖F(0)‖)` per warm solve: the second entry is measured once
        #: per backend and NaN thereafter (MALI keeps its guess unconditionally, and the cold
        #: comparator is retained as a diagnostic). The seed-rejection count is `cold_fallbacks`.
        self.seed_norms: list = []
        # The node-space root, alongside `last_seed`'s protocol-space one. These are two different
        # spaces: `last_seed[0]` is (n_cells, n_if, 2) because it must be shape-stable across a FEM
        # regeneration, while anything consuming u* as a solver iterate (the Jacobian assembly, the
        # residual) needs (n_nodes, 2) on the current grid. Consumers of the latter use this.
        self.last_u_nodes: np.ndarray | None = None
        # One warm solver lifecycle per grid: kept across solves, rebuilt only when the pattern
        # moves; the transpose reuses this context's assembled (J, PC).
        self.ctx: "FOSolveContext | None" = None
        self.phase_s: dict = {}
        self.fg_prev: "tuple | None" = None
        self._grid_timings: dict = {}
        self.ctx_key: bytes | None = None
        #: The pattern half and the operator half of the structure identity, tracked separately so
        #: each gets the response that matches it.
        self.pat_key: bytes | None = None
        self.op_key: bytes | None = None
        #: The CSR pattern, built once per structure and shared by every context built for it, and
        #: the derived column-major permutation beside it, held outside the context because they
        #: must outlive one: that is the whole economy. `solve.ContextEconomy`: a served worker runs
        #: the identical economy on its own rank, and the take-and-count logic exists once.
        #: `pattern` / `_perm` / `n_pattern_builds` / `n_perm_refusals` remain readable (and
        #: settable, for the rows that reset them) as properties over it.
        from jaxmali.solver.fo.solve import ContextEconomy

        self._economy = ContextEconomy()
        #: The context's structure identity (conn + dirichlet_nodes) and the lateral sideset's, held
        #: apart: see `construct`. One context per structure, so no kernel is shared between
        #: contexts.
        self.struct_key: bytes | None = None
        self.lat_key: bytes | None = None
        #: The regeneration economy, counted rather than inferred: a full context build (the
        #: pattern, the permutation, PETSc, three kernel traces) against a rebind (the local grid
        #: and the sideset map alone), split by what moved: the constraint set (`n_operator_moves`)
        #: or the lateral set (`n_lateral_rebinds`); one solve can count in both. The gate asserts
        #: builds == 1 per run.
        self.n_context_builds = 0
        self.n_lateral_rebinds = 0
        self.n_operator_moves = 0
        #: The retired contexts' non-SNES Krylov total and per-solve log, carried here by
        #: `retire_context`. Both live on the context, and the cold fallback's replacement would
        #: drop them; `linear_ksp_total` / `linear_solve_log` are the backend's readings, the closed
        #: contexts' plus the live one's.
        self.linear_ksp_closed = 0
        self.linear_log_closed: list = []
        self._lat_n = 0
        #: Which identity component moved on the last `construct`, banked per solve
        #: (`structure_moved` in `solve_log`): a rebuild count without its cause cannot say why the
        #: context rebuilt.
        self._moved: dict = {}
        self.last_adjoint_residual: float | None = None
        self.last_tangent_residual: float | None = None
        self.last_hvp_residuals: tuple | None = None
        # The theta-keyed linearization context. The adjoint is one transpose solve on the retained
        # (J, PC) plus one sweep, with no forward stage: at a fixed state one context is held, so
        # the factorization is already here, where MALI, which cannot hold N factorizations across
        # its seam, re-solves. Pure by keying, not by re-doing: the key is theta's bytes, so a moved
        # state (the scan backward) misses and rebuilds.
        self.lin_key: bytes | None = None
        self.lin: dict | None = None
        # The dF/dtheta sweep, compiled and keyed on the structure (not the state): fields are
        # traced arguments, so a new model state re-enters the same compiled code. theta and u* are
        # arguments here for the same reason; only the mesh, masks and extension selection are
        # closed over, and those are exactly what the context key identifies. The sweep's
        # `FOStatic`, trimmed and held. The compiled sweep and its key live on the context with the
        # partition (`FOSolveContext.parameter_sweep`), because the context is what owns the element
        # cut; what stays here is the object the closure is bound to, built once so rank 0 and every
        # worker close over the same static.
        self._sweep_static: "FOStatic | None" = None
        #: the last adjoint's wall, partitioned into its three parts — see
        #: `adjoint`. Empty until one has run; `n` is the call index.
        self.last_adjoint_segments: dict = {}
        self.n_adjoints = 0
        #: Every adjoint's segments, in call order: a driver banks this after a `value_and_grad` so
        #: a backward pass's per-step cost is on the record, not only the last call's.
        self.adjoint_log: list = []
        #: the tangent's and the HVP's own splits, same convention
        self.last_tangent_segments: dict = {}
        #: Every tangent's / HVP's segments with its own wall, in call order: the adjoint's
        #: `adjoint_log` for the other two operators. A run's wall is the trajectory's and a call's
        #: wall is the operator's, so an operator's own figures cannot be got by subtracting totals
        #: whose boundaries differ; these three logs are the operators'.
        self.tangent_log: list = []
        #: Which branch each :meth:`tangent` call took for the output map's pushforward:
        #: ``"traced"`` (the thermal / geometry-dependent map, jvp of the traced closure),
        #: ``"apply"`` (the default: the linear map applied to ``du`` directly) or ``"jvp"`` (the
        #: replaced spelling, `fo_output_pushforward = jvp`). Appended once per call, so a transient
        #: row asserts the branch per step rather than assuming the scan took the one the unit row
        #: measured.
        self.tangent_branches: list = []
        self.hvp_log: list = []
        #: The tangent of the solve's second output, `(n_cells, n_if, 2)`, set by :meth:`tangent`,
        #: the forward-mode partner of :meth:`adjoint`'s `seed_cotangent`. `None` until a tangent
        #: has been taken.
        self.last_tangent_seed: np.ndarray | None = None
        #: The tangents of `solve_thermal`'s three thermal outputs,
        #: `(u_layer, heat, basal_friction_flux)` in the backend's own layouts, set by
        #: `tangent(thermal=True)` and `None` otherwise; the forward twin of `adjoint`'s
        #: `thermal_cotangents`.
        self.last_tangent_thermal: tuple | None = None
        self.n_tangents = 0
        #: (linearization key, direction digest) -> (du, residual) for every recent `tangent`;
        #: `hvp(reuse_tangent=True)` takes stage 1 from it (a bounded dict, so a composed backward's
        #: every step is served)
        self.tangent_stash: dict = {}  # (linearization key, direction digest) -> (du, residual)
        self.n_tangent_reuses = 0
        #: The u* store: (state key, starting-iterate digest) -> the converged nodal root a forward
        #: solve returned there, so a repeat walk at a fixed control adopts each step without SNES.
        #: Filled only by a forward tangent sweep, read by every `solve`, byte-bounded, oldest out;
        #: valid for one scope (`_solution_scope`) and cleared on any other.
        self.u_store: dict = {}
        self.u_store_scope: tuple | None = None
        #: forward calls served from the store — each is also a `solve_log` row with
        #: `where: "store"` and zero Newton / KSP, so a ledger reads one row per call
        self.n_u_store_hits = 0
        #: of those, the hits served in place: the context was already at the state, so nothing was
        #: constructed or installed
        self.n_u_store_in_place = 0
        #: the fused backward steps taken (`adjoint_jvp`): each is counted as one adjoint and one
        #: HVP as well, because it is both halves
        self.n_fused = 0
        #: the host lock every public operator takes (`_serialised`)
        self.host_lock = threading.RLock()
        #: the device every public operator enters beside that lock: the one this backend is being
        #: built on, read here because a callback hides it
        self.kernel_device = ambient_device()
        refuse_in_callback_autotuning(self.kernel_device)
        self.last_hvp_segments: dict = {}
        self.n_hvps = 0
        # Per-template narrowing: temperature is differentiable only where
        # the deck actually routes it into the viscosity. A constant-A deck
        # would give a structurally-zero gradient, and a capability table
        # that promises one is a declaration the gate cannot honour.
        if self.static.params["flow_rate_type"] != "temperature":
            self.capabilities = FO_CAPABILITIES._replace(
                differentiable={
                    k: v for k, v in FO_CAPABILITIES.differentiable.items() if k != "temperature"
                }
            )
        if self.static.depth_integrated:
            # the depth-integrated model's derivative operators are not built (the closed forms of
            # `assembly.layered_rule`), so it declares no parameter differentiable and the node
            # refuses every gradient rather than computing one
            self.capabilities = self.capabilities._replace(differentiable={})

    @property
    def n_file_edges(self) -> int:
        """The file's edge count."""
        return int(self.interp.cells.shape[0])

    # ---- the pattern economy's ledger, read and reset through the economy ------
    @property
    def pattern(self) -> "FOJacobian | None":
        """The Jacobian's sparsity pattern, or None before the first."""
        return self._economy.pattern

    @pattern.setter
    def pattern(self, value: "FOJacobian | None") -> None:
        self._economy.pattern = value

    @property
    def _perm(self) -> "FOPermutation | None":
        return self._economy.perm

    @_perm.setter
    def _perm(self, value: "FOPermutation | None") -> None:
        self._economy.perm = value

    @property
    def n_pattern_builds(self) -> int:
        """How many times the pattern was built."""
        return self._economy.n_pattern_builds

    @n_pattern_builds.setter
    def n_pattern_builds(self, value: int) -> None:
        self._economy.n_pattern_builds = int(value)

    @property
    def n_perm_refusals(self) -> int:
        """How many times the permutation was refused."""
        return self._economy.n_perm_refusals

    @n_perm_refusals.setter
    def n_perm_refusals(self, value: int) -> None:
        self._economy.n_perm_refusals = int(value)

    # ---- the pieces solve() and adjoint() share ---------------------------
    def theta(self, fields: dict[str, np.ndarray] | None) -> dict[str, np.ndarray]:
        """The differentiable inputs in MALI names/units, template-filled.

        One place decides what 'missing -> the template's' means, so the
        forward and the adjoint cannot linearize at different states.


        Args:
            fields: The fields in MALI's names and units; each one missing, or all of them
                when None, is the file's.

        Returns:
            theta.

        Raises:
            NotImplementedError: If held masks are asked for under the smooth-extent variant.
        """
        f = fields or {}
        st = self.static
        out: dict = {
            "thickness": np.asarray(f.get("thickness", st.h_file), dtype=np.float64),
            "bedTopography": np.asarray(f.get("bedTopography", st.bed_file), dtype=np.float64),
            "muFriction": np.asarray(f.get("muFriction", st.mu_file), dtype=np.float64),
            "stiffnessFactor": np.asarray(
                f.get("stiffnessFactor", st.stiff_file), dtype=np.float64
            ),
        }
        temp = f.get("temperature", st.temp_file)
        out["temperature"] = None if temp is None else np.asarray(temp, dtype=np.float64)
        # an SSP-RK stage's held masks: the masks from this thickness, the geometry from `thickness`
        # (`fe_rk.F:557-560`). Absent on every other solve.
        if f.get("maskThickness") is not None:
            if st.dyn_extent_width is not None:
                raise NotImplementedError(
                    "held masks (an SSP-RK stage's solve) under the smooth-extent variant "
                    "(dyn_extent_width) are not built: the variant's fractions are the state's own"
                )
            out["maskThickness"] = np.asarray(f["maskThickness"], dtype=np.float64)
        return out

    @staticmethod
    def theta_key(theta: dict) -> bytes:
        """Identity of the linearization state, from its bytes alone.

        Everything the memo holds is a pure function of these arrays, so equal bytes mean an equal
        structure, equal fields and an equal root. Digested rather than compared so the key is O(1)
        to hold.

        Args:
            theta: The differentiable inputs in MALI's names and units, template-filled.

        Returns:
            The key.
        """
        import hashlib

        h = hashlib.sha256()
        for name in ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor"):
            v = theta.get(name)
            h.update(name.encode())
            h.update(b"\x00" if v is None else np.ascontiguousarray(v, dtype=np.float64).tobytes())
        # a stage's held masks are part of the state the solve is a function of; absent, the key is
        # the one it always was
        if theta.get("maskThickness") is not None:
            h.update(b"maskThickness")
            h.update(np.ascontiguousarray(theta["maskThickness"], dtype=np.float64).tobytes())
        return h.digest()

    @staticmethod
    def control_key(theta: dict) -> bytes:
        """Identity of the control a linearization state sits at.

        θ without the model's prognostic leaves. The thickness and the temperature are the state the
        model steps (`core/state.ModelState`), so along one forward walk they move while the bed,
        the friction and the stiffness stand: every state of a walk shares this key, and two walks
        at two controls differ in it. It is the per-state store's scope identity (`_scope_control`);
        the store's own keys stay the state's (`theta_key`). An inversion whose control is the
        initial thickness or temperature moves neither leaf digested here: its controls share one
        key and the scope keeps them to the bound, as `all` does: the safe direction (more held,
        never a wrong serve).

        Args:
            theta: The differentiable inputs in MALI's names and units, template-filled.

        Returns:
            The key.
        """
        import hashlib

        h = hashlib.sha256()
        for name in ("bedTopography", "muFriction", "stiffnessFactor"):
            v = theta.get(name)
            h.update(name.encode())
            h.update(b"\x00" if v is None else np.ascontiguousarray(v, dtype=np.float64).tobytes())
        return h.digest()

    @staticmethod
    def pattern_key(grid: "FOGrid") -> bytes:
        """The pattern's identity: `conn` + the SDBC set, and nothing else.

        Across a state pair that moves the capacity constraint set, all twelve pattern arrays hash
        bitwise identical, so a constraint-set move must not invalidate this.

        Args:
            grid: The FO grid.

        Returns:
            The key.
        """
        # A digest, not the bytes: `conn` is n_elems x 6 int64, held on the backend as `pat_key`
        # and again inside `struct_key` / `ctx_key`, and every memo lookup keyed on it would hash
        # it whole. 32 bytes carries the same identity. And the buffers are hashed in place: sha256
        # over the two buffers in turn is the concatenation's digest, without the two copies
        # `tobytes()` and the concatenation would make.
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(grid.conn))
        h.update(np.ascontiguousarray(grid.dirichlet_nodes))
        return h.digest()

    @staticmethod
    def operator_key(grid: "FOGrid") -> bytes:
        """The operator's identity: which rows carry a capacity constraint.

        A move rebinds the context and is counted (`n_operator_moves`): the assembled J filters on
        the current weights, so the retained context converges across it as a fresh one does.

        Args:
            grid: The FO grid.

        Returns:
            The key.
        """
        nc = grid.node_constraint
        if nc is None:
            return b""
        return np.flatnonzero(np.asarray(nc) != 0.0).astype(np.int64).tobytes()

    def _live_context(self) -> "FOSolveContext":
        """The solver context `construct` built for the current structure.

        Returns:
            The context.

        Raises:
            RuntimeError: If no context is built, before the first `construct` or after `close`.
        """
        if self.ctx is None:
            raise RuntimeError("the backend holds no solver context: construct one first")
        return self.ctx

    def current_linearization(self) -> dict:
        """The linearization the last solve or derivative call installed.

        Returns:
            Its record: the grids, the fields, the root ``u`` and the edge factor ``keep``.

        Raises:
            RuntimeError: If none is installed.
        """
        if self.lin is None:
            raise RuntimeError("the backend holds no linearization: solve first")
        return self.lin

    def construct(self, theta: dict) -> tuple:
        """Build the masks, extension, culling and wedges at this state, with the warm context.

        Masks -> extension -> culling -> wedges at this state, plus the warm context for that
        structure (rebuilt only when the pattern moves; a lateral or constraint-set move rebinds
        it).

        Args:
            theta: The differentiable inputs in MALI's names and units, template-filled.

        Returns:
            ``(grid, fields, fg)``.
        """
        from jaxmali.solver.fo.assembly import fo_grid_at_state
        from jaxmali.solver.fo.solve import (
            keep_peak,
            phase_peak_close,
            phase_peak_open,
            vm_hwm_mb,
            vm_rss_kb,
        )

        # ---- the driver-side ledger -------------------------------------------
        # Every solve banks the split of its time outside the SNES, per phase, so a run attributes
        # it without a probe.
        self.phase_s = {}
        # The RSS twin of `phase_s`: `VmRSS` delta (kB) across each driver-side phase, banked
        # beside its seconds as `phase_rss_kb`, so growth between solves is attributed to a phase.
        self._phase_rss = {}
        # And the HWM raised in each phase: the driver path between solves can raise the per-rank
        # peak, and this says which phase.
        self._phase_hwm = {}
        # ---- and the order-independent one ------------------------------------
        # `_phase_hwm` above records the HWM a phase raised, which names the phase that reached the
        # ceiling first rather than the one that needs the most; banked records carry it, and it is
        # not the number to cut against. `phase_peak` records `(resident_at_entry_mb, own_peak_mb)`
        # with the mark reset at each phase, so `entry + own` is what that phase would peak at on
        # its own and the process peak is their max. The leaves only: `seed_guard` contains
        # `guard_adopt` contains adopt's six, and a reset inside a child would truncate its parent's
        # window. Not cleared per solve, unlike `phase_s`/`_phase_rss`/`_phase_hwm`: the question
        # is what the run's peak is made of, and a phase that runs on solve 1 only (`pattern`,
        # `context`) would otherwise vanish from every later solve's ledger. Kept as the max of
        # `entry + own` over solves.
        self.phase_peak = getattr(self, "phase_peak", {})
        _t = time.perf_counter()
        _r = vm_rss_kb()
        _h = vm_hwm_mb()
        _p = phase_peak_open()
        gt: dict = {}
        grid, ffields, fg = fo_grid_at_state(
            self.static,
            timings=gt,
            thickness=theta["thickness"],
            bed_topography=theta["bedTopography"],
            mu_friction=theta["muFriction"],
            temperature=theta["temperature"],
            stiffness_factor=theta["stiffnessFactor"],
            # The selector, and the FEM half of the dynamic-extent declared variant. The width is
            # derived inside `fo_grid_at_state`; this only says whether the ramp is on, so the
            # default path is unchanged and bitwise.
            dyn_extent_width=self.static.dyn_extent_width,
            mask_thickness=theta.get("maskThickness"),  # None off a stage
        )
        self.phase_s["grid_at_state"] = time.perf_counter() - _t
        self._phase_rss["grid_at_state"] = vm_rss_kb() - _r
        self._phase_hwm["grid_at_state"] = vm_hwm_mb() - _h
        keep_peak(self.phase_peak, "grid_at_state", phase_peak_close(_p))
        self._grid_timings = gt
        # the marks restart here, so `pattern` counts neither this phase's growth nor the keys'
        _r = vm_rss_kb()
        _h = vm_hwm_mb()
        _p = phase_peak_open()
        # ---- three keys, three responses ---------------------------------------
        # The key is the structure; the sideset and the constraint set are data. A pattern move
        # (`conn` + the Dirichlet set) builds a new context. A lateral-only or constraint-set move
        # rebinds the one held, which keeps the pattern, the permutation, the ownership, the PETSc
        # Mat/SNES/KSP and the compiled kernels and rebuilds only the residual's closure; `rebind`
        # checks the invariant field by field rather than trusting this call site. Under the fixed
        # capacity the pattern does not move with the extent, while the margin set and the
        # constraint set move at most steps, so the context's expensive half is built once.
        _t = time.perf_counter()
        pat_key = self.pattern_key(grid)
        op_key = self.operator_key(grid)
        key = pat_key + op_key
        lat_key = grid.lateral_elems.tobytes() + grid.lateral_sides.tobytes()
        # ---- one context per structure ------------------------------------------
        # A constraint-set move is data, like the lateral set: the Jacobian blend reads the current
        # grid's constraint set, so a retained context converges with Newton/KSP identical to a
        # fresh one. The context is rebound, the pattern, permutation, PETSc objects and the three
        # compiled kernels all stand, and the move is counted and its size banked. What the pattern
        # key decides is everything.
        self._moved = {
            "pattern": bool(self.ctx is not None and pat_key != self.pat_key),
            "constraint_symdiff": (
                0
                if self.op_key is None
                else int(
                    np.setxor1d(
                        np.frombuffer(self.op_key, dtype=np.int64),
                        np.frombuffer(op_key, dtype=np.int64),
                    ).size
                )
            ),
            "lateral": (
                int(self._lat_n) if self.lat_key is not None else 0,
                int(np.asarray(grid.lateral_elems).size),
            ),
        }
        self._lat_n = int(np.asarray(grid.lateral_elems).size)
        # the keys' own time, a leaf where no `pattern` tick follows (on a rebuild it stays inside
        # `pattern`)
        _t_keys = time.perf_counter() - _t
        if self.ctx is None or pat_key != self.pat_key:
            if self.ctx is not None:
                self.retire_context(self.ctx)
                self.ctx.close()
            # the per-state store dies with the context it was keyed to, and the scope's record of
            # which state sits at which control with it
            self.lin_store.clear()
            self._lin_state_ctrl.clear()
            self.lin_scope_keys.clear()
            # A new structure needs a new pattern and a new permutation, dropped together (the
            # permutation is derived from the pattern): the economy's `fresh_pattern`, below.
            kw: dict = {
                "derivative_pc": self.derivative_pc,
                "linearization_retention": self.linearization_retention,
                # the held set and the scope, this backend's, on every rank alike
                "linearization_held": self.linearization_held,
                "linearization_scope": self.linearization_scope,
            }
            if self.norm_f_scaled_tol is not None:
                kw["norm_f_scaled_tol"] = self.norm_f_scaled_tol
            if self.adjoint_rtol is not None:
                kw["adjoint_rtol"] = self.adjoint_rtol
            if self.derivative_elem_block:
                kw["derivative_elem_block"] = self.derivative_elem_block
            # Diagnostics are not free unless the run asks for them. A warm solve that fails says
            # that it failed and not how: reaching `max_newton` means slow convergence and indicts
            # the preconditioner, while a line-search collapse means a bad direction and indicts the
            # seed: different remedies. The monitors need the context's options prefix, which is
            # exactly what `petsc_options` scopes; a bare `-snes_monitor` reports "option left
            # unused". Default None keeps every existing caller byte-identical.
            if self.petsc_options:
                kw["petsc_options"] = self.petsc_options
            # The pattern is built once per structure and handed to every context after that, but it
            # is the context that builds it: a caller out here cannot know the rank's row cut, so a
            # pattern built here would be the whole mesh on every rank. So the build is inside and
            # the sharing is `take_pattern`, `take_permutation`'s twin in every respect: one copy
            # per structure, held here, handed to each context and never kept by one.
            self.phase_s["pattern"] = time.perf_counter() - _t
            self._phase_rss["pattern"] = vm_rss_kb() - _r
            self._phase_hwm["pattern"] = vm_hwm_mb() - _h
            keep_peak(self.phase_peak, "pattern", phase_peak_close(_p))
            _t = time.perf_counter()
            _r = vm_rss_kb()
            _h = vm_hwm_mb()
            _p = phase_peak_open()
            # The permutation rides with the pattern. Handing the bundle in is not the same as
            # trusting it: `FOSolveContext` compares the three arrays it was derived from and
            # recomputes on any mismatch, so this is a hint the context validates, never an
            # assertion it obeys. The economy builds it (`solve.ContextEconomy`): one pattern and
            # one permutation per structure, handed in and validated by the context, taken back and
            # counted here; in a served world the same code runs on every worker from the same
            # signal.
            self.ctx = self._economy.build(grid, fresh_pattern=pat_key != self.pat_key, **kw)
            self.phase_s["context"] = time.perf_counter() - _t
            self._phase_rss["context"] = vm_rss_kb() - _r
            self._phase_hwm["context"] = vm_hwm_mb() - _h
            keep_peak(self.phase_peak, "context", phase_peak_close(_p))
            self.phase_s.update({"ctx_" + k: v for k, v in self.ctx.build_timings.items()})
            self.pat_key = pat_key
            self.op_key = op_key
            # `struct_key` is the composed identity (pattern + constraint set); a store entry
            # records it with the binding it was made at.
            self.struct_key = key
            self.lat_key = lat_key
            self.n_context_builds += 1
        elif lat_key != self.lat_key or op_key != self.op_key:
            _t = time.perf_counter()
            _r = vm_rss_kb()
            _h = vm_hwm_mb()
            _p = phase_peak_open()
            self.ctx.rebind(grid, pat_key=pat_key)
            self.phase_s["rebind"] = time.perf_counter() - _t
            self._phase_rss["rebind"] = vm_rss_kb() - _r
            self._phase_hwm["rebind"] = vm_hwm_mb() - _h
            keep_peak(self.phase_peak, "rebind", phase_peak_close(_p))
            if lat_key != self.lat_key:
                self.n_lateral_rebinds += 1
            if op_key != self.op_key:
                self.n_operator_moves += 1
            self.lat_key = lat_key
            self.op_key = op_key
            self.struct_key = key
        if "pattern" not in self.phase_s:
            self.phase_s["structure_keys"] = _t_keys
        # `ctx_key` is the full identity: the untraced variant path's derivative kernels
        # (`sweep_lateral`'s `gkey`) key the code they compile on it, and a rebound lateral set
        # changes that code's shapes.
        self.ctx_key = key + lat_key
        return grid, ffields, fg

    def edge_semantics(self, theta: dict) -> tuple:
        """MALI's post-solve edge rules at this state.

        The uphill-margin cleanup (``mpas_li_velocity.F:545-558``) and the dynamic-ice support. Both
        are mask-valued (a staircase in (H, bed), carrying no derivative), so the adjoint holds them
        fixed exactly as the forward computes them. Returns the keep-mask and the cell mask.

        Args:
            theta: The differentiable inputs in MALI's names and units, template-filled.

        Returns:
            The keep-mask and the cell mask.
        """
        from jaxmali.parameterizations.extent import (
            MASK_DYNAMIC_ICE,
            MASK_DYNAMIC_MARGIN,
            dynamic_fraction,
            dynamic_fraction_edges,
            dynamic_margin_fraction,
            fem_geometry_selection,
            floating_cells,
            mali_masks,
            projection_width,
            uphill_margin_edges,
            uphill_margin_fraction,
        )

        st, params = self.static, self.static.params
        h_m, bed_m = theta["thickness"], theta["bedTopography"]
        rho = dict(rho_ice=params["rho_ice"], rho_ocean=params["rho_ocean"])
        # an SSP-RK stage's masks are the step start's (`maskThickness`), its cleanup and selection
        # read them at the stage's geometry, as `li_velocity_solve` with `updateMask = .false.` does
        # (`mpas_li_velocity.F:337-340`)
        h_mask = theta.get("maskThickness")
        cell_m, _, edge_m = mali_masks(
            st.adj,
            h_m if h_mask is None else h_mask,
            bed_m,
            sea_level=st.sea_level,
            dynamic_thickness=st.dynamic_thickness,
            fed_tip=st.fed_tip,  # a free component stays in this mask (its edges' zero)
            **rho,
        )
        # and the upper surface the cleanup reads, and the lower surface the selection reads, take
        # the held mask's floating bit (`li_update_geometry`, `mpas_li_advection.F:822-838`); None
        # off a stage
        floating = (
            None if h_mask is None else floating_cells(h_mask, bed_m, sea_level=st.sea_level, **rho)
        )
        uphill = uphill_margin_edges(
            st.adj, h_m, bed_m, cell_m, edge_m, sea_level=st.sea_level, floating=floating, **rho
        )
        dyn_edge = (np.asarray(edge_m).astype(np.int64) & MASK_DYNAMIC_ICE) != 0
        keep = dyn_edge & ~np.asarray(uphill).astype(bool)
        # stashed for the derivative paths. On the default path the uphill factor is the boolean
        # constant MALI's mask is; on the variant path `_keep_of_theta` recomputes the uphill
        # fraction in-graph, and the margin membership is a captured constant unless
        # `margin_membership_smoothing` derives it (`extent.uphill_margin_fraction`'s docstring).
        margin_e = (np.asarray(edge_m).astype(np.int64) & MASK_DYNAMIC_MARGIN) != 0
        self._last_uphill_factor = {
            "factor": np.asarray(~np.asarray(uphill).astype(bool), dtype=np.float64),
            "margin": margin_e,
        }
        if st.dyn_extent_width is not None:
            # The dynamic-extent variant's edge half. `keep` is a terminal edge-space factor applied
            # at the very end of the output map (`u_edge_from_nodes`), on the file edge dimension
            # and independent of the FEM grid, which is exactly why this half is differentiable in
            # place: no shape change, no capacity, no per-step tax.
            #
            # The two rules are MALI's own, taken from source rather than chosen: the cell rule is
            # `h > config_dynamic_thickness`, which `extent.dynamic_fraction` smooths; the edge rule
            # is an or over the edge's two cells (`extent._mali_edge_mask`'s `e_has_dyn`), whose
            # smooth counterpart is `max`: the or->max convention `flood_fill_fraction`
            # established, bitwise the boolean at boolean input.
            #
            # The demotion inputs are passed: `mali_masks`' dynamic bit is `h > H_dyn` and not a
            # four-way demotion test, and smoothing only the first stage does not reduce to the hard
            # limit: a variant that does not reduce to the default is a different model, not a
            # smooth version of this one. `dynamic_fraction` raises without them.
            #
            # The width is derived, not the config value. `extent.projection_width` is the change of
            # variables (`w = |grad h| * Dx`) clipped by the domain boundary (`w <= 2 * H_dyn`, so
            # the support cannot reach below `h = 0`): a fixed width leaves flipping cells outside
            # the support with no derivative, while the derived-and-clipped width reaches them with
            # bare cells still exactly 0. `st.dyn_extent_width` remains the selector; its numeric
            # value does not set the width, so there is no width to tune.
            w_cell = projection_width(h_m, st.adj, threshold=st.dynamic_thickness, domain_floor=0.0)
            frac_cell = dynamic_fraction(
                h_m,
                dynamic_thickness=st.dynamic_thickness,
                width=w_cell,
                adj=st.adj,
                bed_topography=bed_m,
                sea_level=st.sea_level,
                **rho,
            )
            # The uphill factor is smooth on the variant path: `1 - uphill_fraction`, not the
            # boolean: the gap ramp at the derived elevation width, dyn riding the same cell
            # fraction. The margin membership is a fraction under
            # `margin_membership_smoothing = derived`: a boolean `margin` multiplying a smooth `up`
            # is still a boolean, a full-1.0 jump in `keep`, and `MASK_DYNAMIC_MARGIN` keys on the
            # dynamic bit, the very threshold this variant smooths. It rides the same cell fraction;
            # no width of its own.
            _margin_arg = (
                dynamic_margin_fraction(
                    frac_cell, st.adj.cells_on_edge, int(np.asarray(st.h_file).size)
                )
                if st.margin_smoothing
                else margin_e
            )
            up_frac = uphill_margin_fraction(
                st.adj,
                h_m,
                bed_m,
                frac_cell,
                _margin_arg,
                sea_level=st.sea_level,
                **rho,
            )
            keep = dynamic_fraction_edges(
                frac_cell, st.adj.cells_on_edge, int(np.asarray(st.h_file).size)
            ) * (1.0 - up_frac)
        sel = fem_geometry_selection(
            st.adj, h_m, bed_m, cell_m, sea_level=st.sea_level, floating=floating, **rho
        )
        return keep, cell_m, sel

    def residual_closure(
        self, grid: "FOGrid", fg: "FemGrid", live: tuple, names: tuple, **kw: object
    ) -> "Callable[..., jax.Array]":
        """The one residual-of-theta closure every derivative path differentiates.

        `assembly.fo_residual_of_theta`, bound to this backend's static.

        The body lives in `assembly.py` because a served worker runs the adjoint's sweep on the
        elements it owns, and a worker has no head: no `static`, no `fg`, no backend. A closure
        kept as a method would have to be written a second time on the worker side, the duplication
        `elem_w`'s "one accessor, four consumers" rule refuses. Its inputs are
        `(static, grid, fg, live, names)` and it reads no other attribute of `self`. `**kw` carries
        the partitioning arguments (`lateral_traced`, `elem_select`, `lateral_select`,
        `n_elems_full`) through unexamined: see that function for what each does and why the
        defaults emit the identical graph.

        Args:
            grid: The FO grid.
            fg: The FEM grid's structure.
            live: The theta entries that are live (not None).
            names: The theta entries' field names.
            **kw: The partition arguments, passed on.

        Returns:
            The closure.
        """
        from jaxmali.solver.fo.assembly import fo_residual_of_theta

        return fo_residual_of_theta(
            self.static, grid, fg, live, names, **cast("dict[str, Any]", kw)
        )

    def output_closure(
        self, fg: "FemGrid", keep: "np.ndarray", uphill: dict
    ) -> "tuple[Callable[..., jax.Array], bool]":
        """The one output-map closure: y(u, theta) = P A'(u; keep(theta)).

        `keep` multiplies the output terminally, and under the variant it is a smooth function of
        theta (`_keep_of_theta`) whose chain a capture would sever. On the default path `keep` is
        MALI's boolean mask and the closure treats it as the constant it is, so the default graph is
        unchanged. Returns (y_of, keep_is_traced).

        Args:
            fg: The FEM grid's structure.
            keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.
            uphill: The forward's uphill record.

        Returns:
            The closure, and whether it reads theta.
        """
        ramp_on = self.static.dyn_extent_width is not None
        if not ramp_on:

            def y_of_const(un: "jax.Array", *_theta_hb: "jax.Array") -> "jax.Array":
                return self.u_edge_from_nodes(un, fg, keep)

            return y_of_const, False

        def y_of(un: "jax.Array", h_t: "jax.Array", bed_t: "np.ndarray | jax.Array") -> "jax.Array":
            kp = self._keep_of_theta(h_t, bed_t, uphill)
            return self.u_edge_from_nodes(un, fg, kp)

        return y_of, True

    def _keep_of_theta(
        self, thickness: "jax.Array", bed_topography: "np.ndarray | jax.Array", uphill_stash: dict
    ) -> "jax.Array":
        """The variant's keep as a traced function of theta: the edge ramp's own derivative map.

        `keep` multiplies the output map terminally, and under the variant it is
        `dynamic_fraction_edges(cell fraction(theta)) x (1 - the uphill fraction)`: smooth in
        thickness, so its chain is real variant content, and capturing it as a constant (correct for
        MALI's boolean mask) would silently drop it. One composition, shared with the forward
        (`edge_semantics` computes the same chain), the cell fraction through
        `fo_cell_fraction_of_state`: the same one-definition rule as the element weight. The margin
        membership is the forward's captured boolean unless `margin_membership_smoothing` derives
        it.


        Args:
            thickness: The ice thickness per cell [m].
            bed_topography: The bed elevation per cell [m].
            uphill_stash: The forward's uphill record.

        Returns:
            The keep factor per edge.
        """
        from jaxmali.parameterizations.extent import (
            dynamic_fraction_edges,
            dynamic_margin_fraction,
            uphill_margin_fraction,
        )
        from jaxmali.solver.fo.assembly import fo_cell_fraction_of_state

        st = self.static
        frac_cell = fo_cell_fraction_of_state(st, thickness, bed_topography)
        # The uphill factor is part of the traced chain, and so is the margin membership when it is
        # derived: the sweep and the forward share one composition, so a fraction in one and a
        # captured boolean in the other would sever exactly the chain this map exists to carry.
        # Otherwise `uphill_stash["margin"]`, the forward's boolean record, is the constant.
        up_frac = uphill_margin_fraction(
            st.adj,
            thickness,
            bed_topography,
            frac_cell,
            dynamic_margin_fraction(
                frac_cell, st.adj.cells_on_edge, int(np.asarray(st.h_file).size)
            )
            if st.margin_smoothing
            else uphill_stash["margin"],
            rho_ice=st.params["rho_ice"],
            rho_ocean=st.params["rho_ocean"],
            sea_level=st.sea_level,
        )
        return dynamic_fraction_edges(
            frac_cell,
            st.adj.cells_on_edge,
            int(np.asarray(st.h_file).size),
        ) * (1.0 - up_frac)

    def seed_census(self, fg: "FemGrid", r_seed: "np.ndarray | None") -> dict | None:
        """The cross-structure census, and the residual localised on it.

        It answers why a seed is bad, and it discriminates between two hypotheses with different
        fixes:

        * **Structural churn**: the FEM node set moves between solves, so the seed carries
          velocities at nodes that are new, dropped, or whose real/Dirichlet status flipped. If the
          residual energy concentrates there, zeroing exactly those nodes is the fix.
        * **Geometry evolution**: H moves under the step, so u* from the old geometry is simply not
          near a root of the new one. If the energy is spread over carried nodes, no seed surgery
          helps and the remedy is continuation or a shorter step.

        Identity is the (cell, level) pair, which is what `seed_index` keys on, so this census is
        in the same coordinates as the seed itself rather than in node indices that renumber on
        every rebuild.

        0 solves and 0 extra residual evaluations: `r_seed` is `adopt`'s own stashed vector.

        Args:
            fg: The FEM grid's structure.
            r_seed: The residual at the seed, or None.

        Returns:
            The census, or None without a previous structure.
        """
        # The first host read of `fg` is ticked separately. JAX dispatch is asynchronous, so
        # `fo_grid_at_state`'s own tick stops when the graph is enqueued, and whichever line first
        # calls `np.asarray` on one of its outputs pays for the whole thing. That line is here, so
        # without the split a pure-numpy census would be billed the grid build's cost, even on a
        # solve that has no seed and skips the census body.
        _t_fg = time.perf_counter()
        n_if = int(self.static.n_if)
        key = np.asarray(fg.node_cell, dtype=np.int64) * n_if + np.asarray(
            fg.node_level, dtype=np.int64
        )
        self.phase_s["guard_fg_host"] = time.perf_counter() - _t_fg
        real = (
            np.ones(key.size, dtype=bool)
            if fg.node_real is None
            else np.asarray(fg.node_real, dtype=bool)
        )
        diri = np.zeros(key.size, dtype=bool)
        diri[np.asarray(fg.dirichlet_nodes, dtype=np.int64)] = True

        prev = self.fg_prev
        self.fg_prev = (key, real, diri)
        if prev is None or r_seed is None:
            return None
        okey, oreal, odiri = prev

        # The class of every node on the new grid, in the seed's own space. (cell, level) pairs are
        # unique on both grids by construction (`fem.py`'s tile/repeat of a Cartesian product), so
        # one sorted lookup resolves both membership and the old node's index. An unchanged node set
        # is recognised first: under the fixed capacity it is every warm solve's case, and there the
        # lookup's answer is known (every node carried, each from its own index, none dropped), so
        # the arrays below are the same values without the sort, the search and the `setdiff1d`.
        if okey.size == key.size and np.array_equal(okey, key):
            carried = np.ones(key.size, dtype=bool)
            src = np.arange(key.size)
            dropped = 0
        else:
            order = np.argsort(okey)
            okey_sorted = okey[order]
            pos = np.clip(np.searchsorted(okey_sorted, key), 0, max(okey_sorted.size - 1, 0))
            carried = okey_sorted[pos] == key
            src = order[pos]
            dropped = int(np.setdiff1d(okey, key, assume_unique=False).size)
        status_changed = carried & ((oreal[src] != real) | (odiri[src] != diri))
        cls = np.where(
            ~carried, 0, np.where(status_changed, 1, 2)
        )  # 0 new, 1 status-changed, 2 carried

        e = np.asarray(r_seed, dtype=np.float64).reshape(key.size, -1)
        e = np.sum(e * e, axis=1)
        tot = float(e.sum())
        share = {
            name: (float(e[cls == c].sum()) / tot if tot > 0 else float("nan"))
            for c, name in ((0, "new"), (1, "status_changed"), (2, "carried"))
        }
        share["padded"] = float(e[~real].sum()) / tot if tot > 0 else float("nan")
        share["dirichlet"] = float(e[diri].sum()) / tot if tot > 0 else float("nan")
        # By level: a basal-heavy seed residual indicts the friction/effective-pressure chain; a
        # surface-heavy one indicts the driving stress and therefore the geometry.
        lev = np.asarray(fg.node_level, dtype=np.int64)
        for name, sel in (
            ("bed", lev == 0),
            ("surface", lev == lev.max()),
            ("interior", (lev > 0) & (lev < lev.max())),
        ):
            share["lev_" + name] = float(e[sel].sum()) / tot if tot > 0 else float("nan")
        counts = {
            "nodes_new_grid": int(key.size),
            "nodes_old_grid": int(okey.size),
            "new": int((cls == 0).sum()),
            "status_changed": int((cls == 1).sum()),
            "carried": int((cls == 2).sum()),
            "dropped": dropped,
            "padded": int((~real).sum()),
            "dirichlet": int(diri.sum()),
        }
        # Where the worst nodes are: the geographic half, so a follow-up reads a map rather than a
        # category. Top 12 by |F|^2, with their class.
        top = top_descending(e, 12)
        grid = None if self.ctx is None else self.ctx.grid
        xy = None if grid is None else np.asarray(grid.coords)[top, :2]
        return {
            "counts": counts,
            "energy_share": share,
            "energy_total": tot,
            "top_nodes": [
                {
                    "cls": int(cls[i]),
                    "real": bool(real[i]),
                    "level": int(fg.node_level[i]),
                    "e_share": float(e[i] / tot) if tot > 0 else float("nan"),
                    "xy": (None if xy is None else [float(xy[k, 0]), float(xy[k, 1])]),
                }
                for k, i in enumerate(top)
            ],
        }

    def seed_index(self, fg: "FemGrid") -> tuple:
        """The cell and file-interface index pair for a node array.

        The (cell, file-interface) index pair for a node array — the same pair
        ``u_edge_from_nodes`` already scatters through, reused rather than restated so
        the two directions cannot drift.

        Args:
            fg: The FEM grid's structure.

        Returns:
            ``(cell, file interface)`` per node.
        """
        return (fg.node_cell, self.static.file_level(fg.node_level))

    def seed_from_nodes(self, u_nodes: "np.ndarray", fg: "FemGrid") -> np.ndarray:
        """Node ``(n_nodes, 2)`` -> seed ``(n_cells, n_if, 2)``. The scatter.

        Args:
            u_nodes: The velocity per FEM node and component [m/yr].
            fg: The FEM grid's structure.

        Returns:
            The seed per cell and interface.
        """
        n_cells, n_if = self.static.h_file.size, self.static.n_if
        idx = self.seed_index(fg)
        un = np.asarray(u_nodes, dtype=np.float64)
        out = np.zeros((n_cells, n_if, 2), dtype=np.float64)
        out[idx[0], idx[1], 0] = un[:, 0]
        out[idx[0], idx[1], 1] = un[:, 1]
        return out

    def seed_to_nodes(self, seed_cells: "np.ndarray | None", fg: "FemGrid") -> np.ndarray:
        """Seed ``(n_cells, n_if, 2)`` -> node ``(n_nodes, 2)``.

        The gather, the same index pair used in the other direction.

        A node that entered the dynamic set this step reads a slot never written this run, which is
        zero.

        That is MALI's guess too. The interface zeroes it: `mapVerticesToCells` fills the whole cell
        field with 0 before writing the FE vertices back ("so no values from previous solve are left
        behind if the ice extent has retreated", `Interface_velocity_solver.cpp:1000-1002` in
        175ca1c47), and the export writes every cell (`:314-321`). So MALI's guess off the mesh is
        zero, as ours is; MALI's own record holds it (ice-free Dirichlet cells read 0). The same
        array is MALI's Dirichlet source, and `solve` takes its zeros from it (`held_dirichlet`).

        Args:
            seed_cells: The seed per cell and interface.
            fg: The FEM grid's structure.

        Returns:
            The velocity per node.
        """
        idx = self.seed_index(fg)
        sc = np.asarray(seed_cells, dtype=np.float64)
        return np.stack([sc[idx[0], idx[1], 0], sc[idx[0], idx[1], 1]], axis=-1)

    def held_dirichlet(self, ffields: dict, fg: "FemGrid", start: "np.ndarray | None") -> dict:
        """``ffields`` with the Dirichlet values MALI prescribes at a solve handed ``start``.

        Zero at a Dirichlet node where the start holds an exact zero, the file's value everywhere
        else.

        MALI hands Albany one array as the initial guess and as the Dirichlet values
        (`uReconstructX/Y`, `mpas_li_velocity_external.F:621-622`; `Interface.cpp:244`,
        "velocityOnVertices stores initial guess and dirichlet velocities"), and every solve
        overwrites that array with its root, zeroed off the FE mesh (`mapVerticesToCells`,
        `Interface_velocity_solver.cpp:1000-1002`; and wholly when no ice is dynamic,
        `mpas_li_velocity.F:492-499`). So at a Dirichlet cell the array holds one of two things: the
        file's velocity while the cell stays in the mesh (Albany holds it exactly), or zero for good
        once it has left. MALI's cap also writes the array (`limit_fast_ice`, `:648`), but on every
        staged case the file's speed at a Dirichlet cell is below the lowest cap, so it does not
        bind there. The zero is read from the start, and only the zero, because a caller's start may
        be a guess and no more (a scaled or perturbed root in the seed-guard and adoption rows): its
        values are not MALI's array and must not become the problem's boundary data.

        ``start`` is the graph's seed on cell x interface space, read through
        :func:`fo_file_velocity`'s override so a padded node keeps its zero, or a root on node
        space, which carries exactly the values its solve prescribed (`apply_dirichlet` on the way
        out); anything else (None included) leaves the file's, as at a solve handed no start. Only
        the components the deck constrains (`dirichlet_comps`), and only where the file's value is
        nonzero, so a file zero keeps its own bits. The cold seed carries the file's values at the
        Dirichlet slots (:meth:`initial_seed`), so the first solve keeps them. On the backward the
        start is the forward's root, so the derivative linearizes under the values its forward
        solved with; the values are constant in theta between the events at which a cell leaves the
        mesh, so no derivative term is owed. Where no Dirichlet cell has left the mesh the arrays
        are the file's, to the bit.

        Args:
            ffields: The FO fields per node.
            fg: The FEM grid's structure.
            start: The solve's start, or None.

        Returns:
            ``ffields`` with the held Dirichlet values.
        """
        if start is None or not fg.dirichlet_nodes.size or "dirichlet_values" not in ffields:
            return ffields
        s = np.asarray(start, dtype=np.float64)
        if s.shape == (self.static.h_file.size, self.static.n_if, 2):
            from jaxmali.solver.fo.assembly import fo_file_velocity

            dv = fo_file_velocity(self.static, fg, urx=s[..., 0], ury=s[..., 1])
        elif s.shape == (fg.node_cell.size, 2):
            dv = s
        else:
            return ffields
        held = np.asarray(dv)[fg.dirichlet_nodes]
        out = np.array(ffields["dirichlet_values"], dtype=np.float64)
        for c in self.static.params["dirichlet_comps"]:
            out[(held[:, c] == 0.0) & (out[:, c] != 0.0), c] = 0.0
        return dict(ffields, dirichlet_values=out)

    @_serialised
    def heating(self, fields: dict[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
        """The same-step heating exports, computed in-graph.

        Returns ``{"heat_dissipation": (n_layers, n_cells) deg s^-1, "dissipation_vertex":
        (n_vertices, n_layers) Albany's raw units, surface-first, "basal_friction_flux": (n_cells,)
        W m^-2}``: MALI's ``heatDissipation`` and ``basalFrictionFlux``, plus the seam's
        ``dissipation_vertex``, so both ends of MALI's own chain are comparable against banked
        output.

        It is ordinary traced JAX over the same ``u*`` the momentum residual converged, so
        ``jax.vjp`` carries the ``u -> heating`` edge and nothing is dropped, where MALI's
        dissipation is an opaque export with no adjoint response.

        The chain, each step with its source:

        1. ``fo_dissipation_elements``: Albany's QP dissipation, weight-averaged to the element
           (``LandIce_Dissipation_Def.hpp:44`` + ``StokesFOBase.hpp:1331``).
        2. element -> (layer, MPAS vertex): the element order is ``layer*n_triangles + triangle``
           and ``fg.tri_vertex`` names each triangle's source vertex, which is what
           ``Interface.cpp:538-541`` exports as ``dissipationHeatOnPrisms``. Triangles absent from
           the culled grid contribute nothing, exactly as a prism that does not exist exports
           nothing.
        3. Layer reversal to surface-first, because the seam's buffer is surface-first while the FEM
           levels are bottom-first (``Interface_velocity_solver.cpp:255-259``).
        4. vertex -> cell by the Wachspress weights (``mpas_li_setup.F:536-543``), computed from the
           mesh in ``mesh/operators.py`` rather than harvested.
        5. ``/(rho_ice * cp_ice)`` (``mpas_li_velocity_external.F:626-628``), which is what makes
           the units ``deg s^-1``.

        Requires a completed :meth:`solve` at the same fields (it reads the banked linearization),
        and raises rather than re-solving silently, so a caller cannot get heating for a state the
        momentum balance never converged at.

        Args:
            fields: The fields in MALI's names and units, or None for the last solve's.

        Returns:
            The three exports, by MALI name.

        Raises:
            RuntimeError: If the backend is not linearized at this state.
        """
        theta = self.theta(fields)
        if self.lin is None or self.lin_key != self.theta_key(theta):
            raise RuntimeError(
                "FOBackend.heating() needs the linearization of THIS state: call solve() "
                "with the same fields first. Re-solving here would hide a caller asking "
                "for heating at a state the momentum balance never converged at."
            )
        lin = self.lin
        grid, ffields, fg, u_star = lin["grid"], lin["ffields"], lin["fg"], lin["u"]
        # The context is handed in so the dissipation runs on the elements this rank owns.
        # `heating()` is the host wrapper (it lives outside the traced graph and inside the callback
        # where the PETSc comm is reachable), so the collective belongs here and not in the traced
        # core. `declared` (a declared variant): `lin` is the last construct-and-install (checked
        # above), so this export's state is the installed one, and saying so makes it the installed
        # walk at every (state, root).
        from jaxmali.solver.fo.solve import heating_verdict

        installed = True if heating_verdict() == "declared" else None
        # the export's portions on this rank, a copy of the context's own ticks and of JAX's compile
        # meter on each side of it (`heating_split`); clocks only
        from jaxmali.runtime import compile_meter

        _th0 = dict(getattr(self.ctx, "thermal_timings", {}) or {})
        _cm0 = {k: tuple(v) for k, v in compile_meter().items()}
        heat, dv_surface_first, flux_cells = self.heating_from_nodes(
            jnp.asarray(u_star), grid, ffields, fg, ctx=self.ctx, installed=installed
        )
        self.heating_split = heating_split(self.ctx, _th0, _cm0)
        exports = getattr(self, "beta_exports", None)
        self.beta_export_s = None
        if exports is not None:
            _t_beta = time.perf_counter()
            # MALI's `betaSolve` for a writer that asked (`exports` a dict it holds), this solve's
            # nodal traction per cell, keyed by the thickness solved at: the record written at that
            # state looks it up by its own thickness; nothing traced reads it
            exports[thickness_key(theta["thickness"])] = self.beta_solve_cells(
                jnp.asarray(u_star), grid, ffields, fg
            )
            # the export's own seconds, split from `host_heating` by `host_ticks`
            self.beta_export_s = time.perf_counter() - _t_beta
        out = {
            "heat_dissipation": np.ascontiguousarray(np.asarray(heat).T),
            "dissipation_vertex": np.asarray(dv_surface_first),
            "basal_friction_flux": np.asarray(flux_cells),
        }
        if lin.get("stepped_on"):
            # At a stepped-on solve (`solve`'s step-on) MALI keeps `heatDissipation`
            # (`mpas_li_velocity_external.F:640-646`: it is set only when the solve converged), so
            # the dissipation is the previous solve's, or at a run's first solve the value MALI
            # starts with (`_initial_dissipation`). `basalFrictionFlux` MALI computes in the thermal
            # from the `betaSolve` Albany exports and the basal speed (`mpas_li_thermal.F:1730`);
            # here it and the writer's `betaSolve` are evaluated at the velocity carried on, the
            # guess.
            prev = self._last_heating or self._initial_dissipation(out)
            out = dict(
                out,
                heat_dissipation=prev["heat_dissipation"],
                dissipation_vertex=prev["dissipation_vertex"],
            )
        self._last_heating = out
        return dict(out)

    def _initial_dissipation(self, out: dict) -> dict:
        """The dissipation MALI holds before its first converged solve.

        The dissipation MALI holds before its first converged solve, for a run whose first solve
        steps on. MALI's input stream does not read ``heatDissipation`` and its restart stream does
        (``Registry.xml:918-955``, ``:1031-1032``), so it is zero on a cold start and the restart
        file's on a restart, which in a restart case is the case grid (a projection's
        ``landice_grid.nc`` is its parent's ``rst``). The seam's vertex buffer has no file field and
        is zero.

        Args:
            out: The exports at the first solve.

        Returns:
            The exports MALI holds before it.
        """
        heat = np.zeros_like(out["heat_dissipation"])
        if self.static.do_restart:
            import netCDF4

            with netCDF4.Dataset(os.path.join(self.template_dir, "landice_grid.nc")) as g:
                g.set_auto_mask(False)
                heat = np.ascontiguousarray(np.asarray(g["heatDissipation"][0], np.float64).T)
            assert heat.shape == out["heat_dissipation"].shape, (
                heat.shape,
                out["heat_dissipation"].shape,
            )
        return {
            "heat_dissipation": heat,
            "dissipation_vertex": np.zeros_like(out["dissipation_vertex"]),
        }

    def beta_solve_cells(
        self, u_nodes: "jax.Array", grid: "FOGrid", ffields: dict, fg: "FemGrid"
    ) -> np.ndarray:
        """MALI's ``betaSolve`` per cell [Pa yr m^-1] at a solve.

        The basal nodes' traction coefficient (:func:`assembly.fo_basal_beta_nodes`, the friction
        flux's own evaluation) in MALI's Pa (``ALBANY_STRESS_UNIT_PA``), and 0 on a cell with no FEM
        column, as MALI's ``exportBeta`` zeroes the field before writing the mesh's nodes
        (``Interface_velocity_solver.cpp:1352-1361``). Albany's mesh is the culled build's
        (``fg.node_real``: a fixed capacity's padding is not Albany's), and its nodal beta is 0 on a
        floating node where the deck zeroes beta on floating ice, ``isGrounded = ρi H > −ρw b`` at
        the node (``LandIce_BasalFrictionCoefficient_Def.hpp:713-728``).

        Evaluated on every basal node of the grid and read at the real ones. The evaluation is eager
        JAX, and an eager op compiles one executable per input shape, which the process keeps. A
        fixed capacity's grid has one node set for the run, but its real basal nodes change with the
        state, so gathering at them first would compile new executables at every solve. Every op is
        per node, so the real nodes' values are the subset's bit for bit.

        Args:
            u_nodes: The velocity per FEM node and component [m/yr].
            grid: The FO grid.
            ffields: The FO fields per node.
            fg: The FEM grid's structure.

        Returns:
            ``betaSolve`` per cell [Pa yr m^-1].
        """
        from jaxmali.solver.fo.assembly import (
            ALBANY_STRESS_UNIT_PA,
            floating_beta_zeroed,
            fo_basal_beta_nodes,
        )

        basal = np.flatnonzero(np.asarray(fg.node_level) == 0)
        real = (
            np.ones(basal.size, dtype=bool)
            if fg.node_real is None
            else np.asarray(fg.node_real, bool)[basal]
        )
        beta, _u_sq, h_b, b_b = fo_basal_beta_nodes(
            u_nodes, grid, ffields, basal, dirichlet_values=ffields.get("dirichlet_values")
        )
        if floating_beta_zeroed(grid):
            grounded = grid.rho_ice * h_b > -grid.rho_ocean * b_b
            beta = jnp.where(grounded, beta, 0.0)
        out = np.zeros(int(self.static.h_file.size))
        out[np.asarray(fg.node_cell)[basal[real]]] = np.asarray(beta)[real] * ALBANY_STRESS_UNIT_PA
        return out

    def seed_to_nodes_traced(self, seed_cells: "ArrayLike", fg: "FemGrid") -> "jax.Array":
        """:meth:`seed_to_nodes` as traced JAX: the same index pair, jnp gather.

        The coupled process needs ``u*`` inside the graph, so the gather has to be differentiable.
        It reuses :meth:`seed_index` rather than restating the pair, which is the invariant that
        method exists for: the scatter, the host gather and this traced gather are all one index
        definition, so the transpose relationship the adjoint's ``seed_cotangent`` relies on holds
        by construction rather than by three agreeing implementations.

        Args:
            seed_cells: The seed per cell and interface.
            fg: The FEM grid's structure.

        Returns:
            The velocity per node.
        """
        idx = self.seed_index(fg)
        c, lvl = jnp.asarray(idx[0]), jnp.asarray(idx[1])
        sc = jnp.asarray(seed_cells)
        return jnp.stack([sc[c, lvl, 0], sc[c, lvl, 1]], axis=-1)

    def heating_from_nodes(
        self,
        u_nodes: "jax.Array",
        grid: "FOGrid",
        ffields: dict,
        fg: "FemGrid",
        coords: "jax.Array | None" = None,
        ctx: "FOSolveContext | None" = None,
        installed: bool | None = None,
    ) -> tuple:
        """The traced core of :meth:`heating`: ``(u_nodes, ffields) -> heating``.

        Returns ``(heat (n_cells, n_layers) deg s^-1, dissipation_vertex (n_vertices, n_layers)
        Albany-native surface-first, basal_friction_flux (n_cells,) W m^-2)`` as traced arrays.
        :meth:`heating` is the thin host wrapper; the chain, its five steps and every source line
        are documented there and are not restated here.

        Why the split exists: the coupled adjoint needs ``u -> heating`` inside the traced graph,
        and :meth:`heating` cannot supply it: it reads ``self.lin`` and returns numpy, so a
        cotangent reaching the temperature equation would stop at the host boundary exactly as
        MALI's detached thermal adjoint does (``solver/mali/capabilities.py``'s
        ``thermal_output_cotangents`` refusal). Factored out, this is ordinary JAX over the same
        ``u*`` the momentum residual converged, so ``jax.vjp`` carries the edge and the FO backend
        severs neither direction of the feedback.

        ``ctx`` (an :class:`FOSolveContext`) makes the dissipation run on the elements this rank
        owns and gathers the result. It is the host path's argument (:meth:`heating` passes its own
        context, which is where the PETSc comm is) and is None on the traced coupled path, where a
        collective cannot exist. Everything downstream of the gather (the (layer, vertex) scatter,
        the Wachspress map, the ``/(rho·cp)`` and the basal friction flux) is unchanged and
        replicated.

        What must be static, and it is the coupled process's precondition rather than this
        function's: ``grid`` and ``fg`` are structure (connectivity, ``tri_vertex``, ``node_level``,
        ``node_cell``) and are closed over as compile-time constants, so a caller inside
        ``lax.scan`` is correct only on a window where the FEM grid does not regenerate. That is a
        property of the fixture, not of this code.

        Args:
            u_nodes: The velocity per FEM node and component [m/yr].
            grid: The FO grid.
            ffields: The FO fields per node.
            fg: The FEM grid's structure.
            coords: The node coordinates, or None for the grid's.
            ctx: The solve context, or None.
            installed: Whether the export runs on the context's installed state, or None for the
                context to decide.

        Returns:
            ``(heat, dissipation_vertex, basal_friction_flux)``.
        """
        from jaxmali.solver.fo.assembly import fo_dissipation_elements

        # `coords` is traced when the caller has them (the coupled process rebuilds them from theta
        # at the frozen structure, exactly as the adjoint's sweep does); the grid's own are the host
        # default so :meth:`heating` is unchanged. The element partition: with a context this runs
        # on the elements this rank owns and gathers by insert; without one it is the replicated
        # call, character for character. `ctx` is None on the traced path
        # (`fo_thermal_velocity_process`'s frozen coupled loop) because a collective cannot live
        # inside a jaxpr: that path stays replicated and correct.
        if ctx is not None:
            diss_el = jnp.asarray(
                ctx.dissipation_elements(u_nodes, grid, ffields, coords=coords, installed=installed)
            )
        else:
            diss_el = fo_dissipation_elements(
                u_nodes,
                grid,
                ffields,
                dirichlet_values=ffields.get("dirichlet_values"),
                coords=jnp.asarray(grid.coords) if coords is None else coords,
            )
        heat, dv_surface_first = self._dissipation_to_heat(diss_el, fg, grid.rho_ice)
        flux_cells = self._basal_flux_cells(u_nodes, grid, ffields, fg)
        return heat, dv_surface_first, flux_cells

    def _dissipation_to_heat(self, diss_el: "jax.Array", fg: "FemGrid", rho_ice: float) -> tuple:
        """Steps 2-5 of :meth:`heating`'s chain.

        Element dissipation -> ``(heat (n_cells, n_layers) deg s^-1, dissipation_vertex (n_vertices,
        n_layers) surface-first)``. Linear in ``diss_el`` and cheap (one scatter, one Wachspress
        map), which is why the thermal pullback keeps it on the head and partitions only the element
        kernel before it.

        Args:
            diss_el: The dissipation per element.
            fg: The FEM grid's structure.
            rho_ice: The ice density [kg m^-3].

        Returns:
            ``(heat, dissipation_vertex)``.

        Raises:
            ValueError: If the static is the parameter sweep's, which holds no Wachspress tables.
        """
        from jaxmali.core.constants import CP_ICE
        from jaxmali.mesh.operators import vertices_to_cells_wachspress

        n_lay = int(np.asarray(self.static.ltf).size)
        n_tri = int(fg.tri_vertex.size)
        if self.static.depth_integrated:
            # the depth-integrated model: one element per column, and the interface adds its value
            # to every MALI layer of the column (Interface.cpp:455-466: the one Albany element
            # `indexToTriangleID[ib]` for each layer's prism)
            diss_lt = jnp.broadcast_to(jnp.asarray(diss_el)[None, :], (n_lay, n_tri))
        else:
            # (n_elems,) -> (layer, triangle); FemGrid's order is layer-major.
            diss_lt = jnp.reshape(diss_el, (n_lay, n_tri))
        # -> (n_vertices, n_layers), bottom-first, then reversed to surface-first.
        dv = jnp.zeros((self.static.n_vertices, n_lay))
        dv = dv.at[jnp.asarray(fg.tri_vertex), :].add(diss_lt.T)
        dv_surface_first = dv[:, ::-1]
        wach_v, wach_w = self.static.wach_vertices, self.static.wach_weights
        if wach_v is None or wach_w is None:
            raise ValueError("the heating export reads the full static's Wachspress tables")
        cell_lay = vertices_to_cells_wachspress(dv_surface_first, wach_v, wach_w)
        heat = cell_lay / (rho_ice * CP_ICE)  # (n_cells, n_layers) deg/s
        return heat, dv_surface_first

    def _basal_flux_cells(
        self, u_nodes: "jax.Array", grid: "FOGrid", ffields: dict, fg: "FemGrid"
    ) -> "jax.Array":
        """The basal friction flux per cell.

        The basal friction flux per cell (MALI's ``basalFrictionFlux``, W m^-2): the second half of
        :meth:`heating_from_nodes`.

        Basal nodes are cell centres (level 0 of each column), so this lands on cells with no
        interpolation, which is also why beta is evaluated there rather than at basal quadrature
        points (Interface.cpp:516-521 exports a nodal beta). Cells with no FEM column keep 0.0: no
        column means no basal node means Albany computed no traction there, which is what MALI's own
        zero on those cells means too.

        Args:
            u_nodes: The velocity per FEM node and component [m/yr].
            grid: The FO grid.
            ffields: The FO fields per node.
            fg: The FEM grid's structure.

        Returns:
            The flux per cell [W m^-2].
        """
        from jaxmali.solver.fo.assembly import fo_basal_friction_flux_nodes

        b_nodes = np.flatnonzero(np.asarray(fg.node_level) == 0)
        flux_nodes = fo_basal_friction_flux_nodes(
            u_nodes,
            grid,
            ffields,
            b_nodes,
            sea_level=self.static.sea_level,
            dirichlet_values=ffields.get("dirichlet_values"),
        )
        n_cells = int(self.static.h_file.size)
        return jnp.zeros(n_cells).at[jnp.asarray(np.asarray(fg.node_cell)[b_nodes])].set(flux_nodes)

    def u_edge_from_nodes(
        self, u_nodes: "jax.Array", fg: "FemGrid", keep: "np.ndarray | jax.Array"
    ) -> "jax.Array":
        """The output convention as one traced linear map.

        FEM nodes -> per-(cell, file interface) -> P -> A' -> MALI's edge semantics.

        Traced so the adjoint gets ``(P A')^T`` by ``jax.vjp`` over this very function rather than
        carrying a second, hand-written transpose. A hand-transposed map belongs at a seam to a
        solver we do not own, and does not apply here.

        Args:
            u_nodes: The velocity per FEM node and component [m/yr].
            fg: The FEM grid's structure.
            keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.

        Returns:
            The depth-averaged edge-normal velocity.
        """
        from jaxmali.mesh.fem import depth_average

        u_edge = depth_average(self._u_iface_from_nodes(u_nodes, fg), self.static.ltf)
        return self._apply_keep(u_edge, keep)

    @staticmethod
    def _apply_keep(u: "jax.Array", keep: "np.ndarray | jax.Array") -> "jax.Array":
        """Apply the terminal edge factor, boolean or fractional.

        The branch is on dtype and it is load-bearing. The default `keep` is a boolean mask and the
        expression below is the one the default path has always run, so banked hashes stand on
        unchanged construction. `jnp.where` on a float keep would be silently wrong in the other
        direction: it treats every nonzero fraction as True and would apply the mask at full
        strength, so the variant would look like it ran while changing nothing.

        The boolean case is a `where`, not a multiply: `-x * 0.0` is `-0.0` where `where` gives
        `+0.0`, so the two paths stay distinct to the bit.

        Args:
            u: The velocity.
            keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.

        Returns:
            ``u`` times ``keep``.
        """
        k = jnp.asarray(keep)
        if k.dtype == jnp.bool_:
            return jnp.where(k, u, 0.0)
        return u * k

    def _u_iface_from_nodes(self, u_nodes: "jax.Array", fg: "FemGrid") -> "jax.Array":
        """FEM nodes -> ``(n_file_edges, n_ifaces)`` edge-normal, file order.

        The shared front half of the output convention: the scatter onto (cell, file interface) and
        ``P``. Shared so the depth-averaged map and the per-layer map (the coupled thermal process
        needs ``u_layer`` for the layer advection) cannot drift: a duplicated linear map with
        nothing asserting the two agree would be blind to its own divergence.

        Args:
            u_nodes: The velocity per FEM node and component [m/yr].
            fg: The FEM grid's structure.

        Returns:
            The edge-normal velocity per interface.
        """
        from jaxmali.mesh.fem import apply_edge_projection

        n_cells, n_if = self.static.h_file.size, self.static.n_if
        if self.static.depth_integrated:
            u_x, u_y = self.di_levels_from_nodes(u_nodes, fg)
            return apply_edge_projection(self.interp, u_x, u_y)
        file_lvl = (n_if - 1) - fg.node_level
        idx = (fg.node_cell, file_lvl)
        u_x = jnp.zeros((n_cells, n_if)).at[idx].set(u_nodes[:, 0])
        u_y = jnp.zeros((n_cells, n_if)).at[idx].set(u_nodes[:, 1])
        return apply_edge_projection(self.interp, u_x, u_y)

    def di_levels_from_nodes(self, u_nodes: "jax.Array", fg: "FemGrid") -> tuple:
        """The depth-integrated model's velocity on every MALI interface.

        The depth-integrated model's velocity on every MALI interface, ``(n_cells, n_if)`` per
        component in file (top-first) order, from its bed and surface nodes: the interface's export
        (Interface.cpp:397-415): at MALI's interface ``il`` from the bed, ``z = 1 - lnt[il]``,
        ``fz = 1 - pow(z, 4)`` and ``u = u_bed + fz (u_top - u_bed)``, the product held against a
        fused multiply-add as Albany forms it.

        Args:
            u_nodes: The velocity per FEM node and component [m/yr].
            fg: The FEM grid's structure.

        Returns:
            The x and y velocity per cell and interface.
        """
        from jaxmali.mesh.fem import normalized_interfaces

        n_cells = self.static.h_file.size
        z = 1.0 - normalized_interfaces(self.static.ltf)  # bottom-first
        fz_file = jnp.asarray((1.0 - np.power(z, 4))[::-1])  # file order, top-first
        lev, cells = np.asarray(fg.node_level), np.asarray(fg.node_cell)
        bed, top = lev == 0, lev == 1
        out = []
        for c in range(2):
            ub = jnp.zeros(n_cells).at[cells[bed]].set(u_nodes[bed, c])
            ut = jnp.zeros(n_cells).at[cells[top]].set(u_nodes[top, c])
            prod = fz_file[None, :] * (ut - ub)[:, None]
            out.append(ub[:, None] + jnp.where(prod == prod, prod, 0.0))
        return out[0], out[1]

    def u_layers_from_nodes(
        self, u_nodes: "jax.Array", fg: "FemGrid", keep: "np.ndarray | jax.Array"
    ) -> "jax.Array":
        """FEM nodes -> ``(n_layers, n_file_edges)`` per-layer edge-normal, m/yr.

        MALI's ``u_layer``, which ``conservation/energy.py``'s ``layer_velocity_fn`` consumes for
        the per-layer advection and remap.

        The layer value is not a new convention: it is the one :func:`mesh.fem.depth_average`
        already integrates. That function is ``sum_l fractions[l] * 0.5 * (u[:, l] + u[:, l+1])``,
        so the layer mean is its summand ``0.5 * (u[:, l] + u[:, l+1])`` and
        ``(u_layers * fractions).sum() == u_edge`` by construction rather than by agreement. Both
        come off :meth:`_u_iface_from_nodes`, so there is one scatter and one ``P`` in the tree, and
        file (top-first) order is inherited from ``apply_edge_projection`` unchanged.

        Args:
            u_nodes: The velocity per FEM node and component [m/yr].
            fg: The FEM grid's structure.
            keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.

        Returns:
            The edge-normal velocity per layer [m/yr].
        """
        u_if = self._u_iface_from_nodes(u_nodes, fg)
        u_lay = 0.5 * (u_if[:, :-1] + u_if[:, 1:])
        return self._apply_keep(u_lay, jnp.asarray(keep)[:, None]).T

    @_serialised
    def solve(
        self,
        fields: dict[str, np.ndarray],
        seed: tuple[np.ndarray, ...] | None = None,
    ) -> np.ndarray:
        """The depth-averaged edge-normal velocity [m/yr] from fields in MALI's names and units.

        Fields in MALI names/units (``thickness``, ``muFriction``, ``bedTopography``,
        ``temperature``; missing -> the template's) -> depth-averaged edge-normal u [m/yr] on the
        file's edge dimension.

        Args:
            fields: The fields in MALI's names and units.
            seed: The warm seed per cell and interface, or None for a cold start.

        Returns:
            The velocity [m/yr].

        Raises:
            RuntimeError: If the solve diverges and the case does not step on.
        """
        _t_solve0 = time.perf_counter()
        from jaxmali.solver.fo.solve import rank_os_counters, vm_hwm_mb, vm_rss_kb

        _r_solve0 = vm_rss_kb()
        _h_solve0 = vm_hwm_mb()
        # The previous linearization is released before the next structure is built: `lin` holds
        # the previous state's grid, fields and FemGrid until this method overwrites it at its end,
        # so during `construct` two full-domain sets would be live. Every reader of `lin`
        # (`heating`, `adjoint`'s memo, `solve_thermal`'s host) runs after a solve, so nothing
        # observes the gap; a memo hit needs the theta of the last solve, which is what the end of
        # this method banks. Except when this call is a store hit at that very state, which is why
        # the release sits below the store's lookup: dropping `lin` first would force a hit to
        # rebuild it, and the rebuild's install would evict the derivative state the next tangent
        # then re-fills.
        theta = self.theta(fields)
        # ---- the u* store -------------------------------------------------------
        # A forward call's output is a function of (theta, the starting iterate) at the solver's
        # tolerance, and a repeat walk at a fixed control hands every step both bitwise: step t's
        # state is computed from step t-1's served root by the same compiled program, and its seed
        # is that root. So the key is the pair: theta alone would serve a root SNES reached from
        # another start.
        key = self.theta_key(theta)
        origin = self.solution_origin(seed)
        from jaxmali.solver.fo.solve import solution_retention, store_install

        if solution_retention() == "hold_across_calls":
            held = self.held_solution(key, origin)
            if held is not None:
                in_place = store_install() == "skip_when_held" and self.context_holds(
                    key, held["u"]
                )
                if not in_place:
                    self.lin = None
                    self.lin_key = None
                return self._serve_held_solution(
                    theta, key, origin, held, _t_solve0, _r_solve0, _h_solve0, in_place=in_place
                )
        self.lin = None
        self.lin_key = None
        # the call's own ticks on rank 0, leaves beside `construct`'s (which resets `phase_s`, so
        # this one is entered after it): the state's digests and the store's lookup
        _t_state_key = time.perf_counter() - _t_solve0
        grid, ffields, fg = self.construct(theta)
        self.phase_s["state_key"] = _t_state_key
        _t_seed = time.perf_counter()
        # The seed crosses the graph on cell x interface space, not node space: a node-space seed's
        # size changes when the FEM grid regenerates, and `pure_callback` declares a fixed output
        # shape, so a seeded scan could not trace across a regeneration at all. The cell count never
        # changes on regeneration, which is exactly why MALI never has to null its own guess.
        # Storage: 2*nCells*nIfaces*8 B per step in the scan's carry.
        u0 = None
        if seed is not None and np.shape(seed[0]) == (
            self.static.h_file.size,
            self.static.n_if,
            2,
        ):
            u0 = self.seed_to_nodes(seed[0], fg)
            # the seed's zeros are MALI's Dirichlet source too (`held_dirichlet`)
            ffields = self.held_dirichlet(ffields, fg, seed[0])
        self.phase_s["seed_in"] = time.perf_counter() - _t_seed
        # ---- the seed guard -------------------------------------------------------
        # No a-priori rejection of the seed: MALI keeps its guess unconditionally
        # (`Interface.cpp:236-238` writes `sol[0] = velocityOnVertices[j]` into the STK solution
        # field with no test, and `:244`'s comment names the array), and NOX's line search damps a
        # poor start. The net is the cold fallback below, a posterior test that costs nothing when
        # seeds are good.
        #
        # What stays: `adopt` installs the state the solve needs anyway and stashes F(seed), which
        # SNES reuses as its first function evaluation, so `n_seed` is free and recorded. One
        # zero-iterate evaluation per backend, on the first warm solve, is the ledger's cold
        # comparator ("once per backend" is structural, not a threshold). The census banks the
        # twelve worst nodes with their coordinates.
        #
        # The tick is split three ways (`guard_adopt`, `guard_zero`, `guard_census`), and their sum
        # is `seed_guard`.
        _t_guard = time.perf_counter()
        u0_had = u0 is not None
        _t_split = _t_guard
        _r_guard = vm_rss_kb()
        _h_guard = vm_hwm_mb()
        if u0 is not None:
            _, n_seed = self._live_context().adopt(
                ffields,
                u0,
                dirichlet_values=ffields.get("dirichlet_values"),
                coords=self.coords_host(grid),
                weights=self.grid_weights(grid),
            )
            self.phase_s["guard_adopt"] = time.perf_counter() - _t_split
            self._phase_rss["guard_adopt"] = vm_rss_kb() - _r_guard
            self._phase_hwm["guard_adopt"] = vm_hwm_mb() - _h_guard
            _t_split = time.perf_counter()
            # The cold comparator, once. `seed_norms` is empty until the first warm solve, so this
            # is exactly one evaluation per backend lifetime and the ledger keeps a `n_seed/n_zero`
            # ratio to read.
            if not self.seed_norms:
                n_zero = float(self._live_context().residual_norm(np.zeros_like(u0)))
            else:
                # NaN, not the previous solve's value: a stale comparator would
                # read as a measurement. An absent number has to look absent.
                n_zero = float("nan")
            self.phase_s["guard_zero"] = time.perf_counter() - _t_split
            _t_split = time.perf_counter()
            self.seed_norms.append((float(n_seed), n_zero))
        # The census runs on every solve: it must, or `fg_prev` skips a grid and the next
        # comparison is two structures stale. It reports only when there was a previous grid and a
        # seed to judge.
        _seed_diag = self.seed_census(
            fg, getattr(self.ctx, "last_residual", None) if u0_had else None
        )
        self.phase_s["guard_census"] = time.perf_counter() - _t_split
        self.phase_s["seed_guard"] = time.perf_counter() - _t_guard
        self._phase_rss["seed_guard"] = vm_rss_kb() - _r_guard
        self._phase_hwm["seed_guard"] = vm_hwm_mb() - _h_guard
        _t_call = time.perf_counter()
        result = self._live_context().solve(
            ffields,
            u0,
            dirichlet_values=ffields.get("dirichlet_values"),
            coords=self.coords_host(grid),
            weights=self.grid_weights(grid),
        )
        # the call less the SNES's own `total`: its arguments and what the context does around it
        self.phase_s["snes_call"] = (
            time.perf_counter() - _t_call - float(result.timings.get("total", (0.0, 0))[0])
        )
        # The forward KSP is plain GMRES on a nonlinear preconditioner (a PCMG with GMRES smoothers
        # and a GMRES coarse solve), and "GMRES requires that the preconditioner used is a linear
        # operator" (`fgmres.c:511`): it can report convergence on ascent directions, and a warm
        # solve then fails its line search on them. Under the declared variant `fgmres` a failed
        # warm solve is solved again on the same context, seed and PC under FGMRES before any cold
        # fallback, and the cold fallback, if it is still needed, solves under FGMRES too. A warm
        # solve that converges is untouched, so a walk with no failed warm solve is bitwise the
        # same; `gmres` (the default) goes cold at once, under GMRES.
        retry_krylov = None
        # the instrument (off by default): a failed warm solve's input and the root of each spelling
        # from it, banked to `JAXMALI_FO_FAILED_SOLVE_BANK`
        _bank_dir = os.environ.get("JAXMALI_FO_FAILED_SOLVE_BANK") or None
        _banked: "dict | None" = None
        if not result.converged:
            from jaxmali.solver.fo.solve import failed_solve_krylov

            if _bank_dir is not None:
                _banked = {"warm": result, "fg_warm": fg}
                if failed_solve_krylov() != "fgmres":
                    # The variant's retry from the same input (the same warm context, seed and PC
                    # under FGMRES), run by the instrument and not used: the default goes on to its
                    # cold fallback below, which rebuilds the context
                    _banked["retry"] = self._live_context().solve(
                        ffields,
                        u0,
                        dirichlet_values=ffields.get("dirichlet_values"),
                        coords=self.coords_host(grid),
                        weights=self.grid_weights(grid),
                        krylov="fgmres",
                    )
            if failed_solve_krylov() == "fgmres":
                retry_krylov = "fgmres"
                self.krylov_retries += 1
                result = self._live_context().solve(
                    ffields,
                    u0,
                    dirichlet_values=ffields.get("dirichlet_values"),
                    coords=self.coords_host(grid),
                    weights=self.grid_weights(grid),
                    krylov=retry_krylov,
                )
                if result.converged:
                    self.krylov_rescues += 1
                if _banked is not None:
                    _banked["retry"] = result
        if not result.converged:
            # The cold fallback. A warm seed that is a poor starting point can fail the line search
            # where the same state converges from cold: a small thickness move between consecutive
            # solves can reproduce SNES reason -5/-6, and a fresh backend at the identical state
            # converges.
            #
            # It must exist in a run, not only in probes: a transient makes mask flips at many
            # steps, and one unrecovered divergence would end the run, `solve` raising straight out
            # of the prognostic loop. The retry costs a second Newton solve only on the step that
            # would otherwise have terminated the run.
            #
            # The count is a reported diagnostic, not a silent recovery: a run that quietly falls
            # back on half its steps has lost the warm-start benefit, so `cold_fallbacks` states the
            # warm claim net of them. A fallback that itself diverges still raises: the state is
            # genuinely unsolvable and hiding that would be worse.
            #
            # And it is the context, not the seed, that has to be rebuilt: `u0=None` already starts
            # from zeros, so a bad initial guess is not the mechanism. Under the fixed capacity the
            # grid shape never changes, so the context is reused across states and the retained
            # preconditioner is the one built at the previous state; a fresh context rebuilds it.
            self.cold_fallbacks += 1
            self.retire_context(self.ctx)  # its counts outlive it
            self._live_context().close()
            self.ctx = None
            grid, ffields, fg = self.construct(theta)
            # the guess is zeroed, the prescribed values are the physics
            if u0_had and seed is not None:
                ffields = self.held_dirichlet(ffields, fg, seed[0])
            result = self._live_context().solve(
                ffields,
                None,
                dirichlet_values=ffields.get("dirichlet_values"),
                coords=self.coords_host(grid),
                weights=self.grid_weights(grid),
                krylov=retry_krylov,  # FGMRES here too, after a failed retry
            )
            if _banked is not None:
                _banked["cold"] = result
                _banked["fg_cold"] = fg
        if not result.converged:
            # The call's input, persisted before raising (`_transpose_solve`'s convention on a
            # failure path): a forward that fails warm and cold inside the traced scan leaves no
            # host-side record of the state it could not solve, and a fixture search needs exactly
            # that state for MALI's solver. `fields` and `seed` are this call's complete input, so
            # the file reproduces it.
            import os as _os

            _art = artifacts_dir()
            _os.makedirs(_art, exist_ok=True)
            arrays: dict = {
                "reason": np.array([result.reason]),
                "solve_index": np.array([len(self.solve_log) + 1]),
                "krylov": np.array([retry_krylov or "gmres"]),
                **({} if seed is None else {"seed_0": np.asarray(seed[0])}),
                **{f"field_{k}": np.asarray(v) for k, v in fields.items() if v is not None},
            }
            np.savez(_os.path.join(_art, "fo_forward_divergence.npz"), **arrays)
            if _banked is not None and _bank_dir is not None:
                # the instrument's bank of this state too, its retry's root included, written before
                # the raise (the fatal state is the one that matters most)
                self._bank_failed_warm(
                    _bank_dir,
                    _banked,
                    fields,
                    seed,
                    self.edge_semantics(theta)[0],
                    index=len(self.solve_log) + 1,
                )
            if self.nonconvergence_error or u0 is None:
                raise RuntimeError(
                    f"FO solve diverged: SNES reason {result.reason} "
                    + ("(the FGMRES retry on the warm context and " if retry_krylov else "(")
                    + "the cold fallback — context rebuilt, guess zeroed — also diverged, "
                    "so this state is genuinely unsolvable rather than badly seeded; its input "
                    f"banked to {_art}/fo_forward_divergence.npz)"
                )
        # The step-on, MALI's under `config_nonconvergence_error = .false.`
        # (`mpas_li_velocity_external.F:631-637`): the solve failed warm, on its retry and cold, and
        # the velocity carried on is the solve's guess, which is what Albany hands MALI after a
        # failed solve (`Interface.cpp:449-456`: only a converged solution is written to the
        # solution field, which otherwise keeps the guess set at import). MALI's own record shows
        # it: after two failed solves its velocity equals its guess on every dynamic cell. The guess
        # MALI holds is the previous solve's answer (the threaded seed), and at a run's first solve
        # the file's velocity, which MALI imports as Albany's initial guess (`fo_file_velocity`,
        # `Interface.cpp:236-244`) where our cold seed is zeros; it is mapped onto this state's grid
        # as a root would be.
        stepped_on = not result.converged
        u_out = result.u
        if stepped_on:
            self.step_ons += 1
            if self.last_u_nodes is None:
                from jaxmali.solver.fo.assembly import fo_file_velocity

                u_out = fo_file_velocity(self.static, fg)
            elif seed is None:
                raise RuntimeError("a stepped-on solve holds the seed it was given, and none was")
            else:
                u_out = self.seed_to_nodes(seed[0], fg)
        _t_seed = time.perf_counter()
        self.last_seed = (self.seed_from_nodes(u_out, fg),)
        self.last_u_nodes = u_out
        self.phase_s["seed_out"] = time.perf_counter() - _t_seed
        # ---- the per-solve ledger ------------------------------------------------
        # A mean hides the shape. The Newton count per solve is only interpretable beside the
        # starting residual: the warm seed is sometimes nearly a root and sometimes worse than zero,
        # and without that column a favourable series is indistinguishable from a series of easy
        # states. `f_norm_start` is what the solver actually sees, which is a better state-change
        # measure than |dH| because it is the quantity that decides the Newton count.
        self.solve_log.append(
            {
                "newton": int(result.newton_iterations),
                "ksp": int(result.ksp_iterations),
                # The seed's own residual, for free: PETSc records the ladder during the solve
                # (`setConvergenceHistory`), so entry 0 is ‖F(seed)‖ and costs nothing. Computing it
                # with `adopt` would add a residual evaluation and a geometry install per solve:
                # instrumentation that changes what it measures.
                "f_norm_start": (
                    float(result.f_history[0]) if len(result.f_history) else float("nan")
                ),
                "f_ladder": [float(x) for x in result.f_history],
                "f_norm_end": float(result.f_norm_scaled),
                # No lambda column, and the reason is an API limit rather than a choice: petsc4py
                # 3.25.4's ``SNESLineSearch`` exposes no ``getLambda`` (only
                # ``getTolerances``, ``getOrder`` and ``getType``), and an instrument that always
                # returns NaN reads like data. The damping is available from the monitor output
                # (``snes_linesearch_monitor``), the supported route until the binding grows one.
                "wall_s": float(result.timings.get("total", (0.0, 0))[0]),
                "context_builds": int(self.n_context_builds),
                "pattern_builds": int(self.n_pattern_builds),
                "perm_refusals": int(self.n_perm_refusals),
                # The structure ledger: what moved between this solve's grid and the previous one,
                # and what the backend did about it.
                "operator_moves": int(self.n_operator_moves),
                "lateral_rebinds": int(self.n_lateral_rebinds),
                "lateral_shapes": int(getattr(self.ctx, "n_lateral_shapes", 0)),
                "selection_shapes": int(self.n_selection_shapes),
                "structure_moved": dict(self._moved),
                # VmHWM (MB) at each phase boundary of the context build that served this solve, the
                # memory twin of `ctx_*`: a phase that raised the per-rank ceiling is visible here
                # and nowhere else in a run's ledger.
                "ctx_peaks": {k: float(v) for k, v in getattr(self.ctx, "build_peaks", {}).items()},
                "fallbacks": int(self.cold_fallbacks),
                # the cumulative FGMRES retries and rescues, beside `fallbacks`
                "krylov_retries": int(self.krylov_retries),
                "krylov_rescues": int(self.krylov_rescues),
                "krylov": str(getattr(result, "krylov", "")),  # the returned attempt's
                "converged": bool(result.converged),
                "stepped_on": bool(stepped_on),
                "step_ons": int(self.step_ons),
                # The driver-side split, banked per solve. `driver_s` is the whole `solve()` call
                # minus the SNES.
                "driver_s": float(
                    time.perf_counter()
                    - _t_solve0
                    - float(result.timings.get("total", (0.0, 0))[0])
                ),
                "phase_s": {k: float(v) for k, v in self.phase_s.items()},
                # The RSS twin, kB per driver-side phase; `solve_rss_kb` is the whole `solve()`
                # call's delta, so `solve_rss_kb - the SNES's (end - start)` is the driver's own
                # growth on this solve.
                "phase_rss_kb": {k: int(v) for k, v in self._phase_rss.items()},
                "phase_hwm_inc_mb": {k: float(v) for k, v in self._phase_hwm.items()},
                # The order-independent memory readout: per leaf phase,
                # `[resident_at_entry_mb, own_peak_mb]`. `entry + own` is what that phase peaks at
                # on its own; the process peak is their max, and cutting a phase lowers the process
                # peak only if it is the unique argmax. The context's own six `adopt_*` leaves are
                # merged in here so the driver's split is complete in one place.
                "phase_peak_mb": {
                    k: [float(v[0]), float(v[1])]
                    for k, v in {
                        **self.phase_peak,
                        **getattr(getattr(self, "ctx", None), "peaks", {}),
                    }.items()
                },
                "solve_rss_kb": int(vm_rss_kb() - _r_solve0),
                "solve_hwm_inc_mb": float(vm_hwm_mb() - _h_solve0),
                "grid_phase_s": {k: float(v) for k, v in self._grid_timings.items()},
                # Why the seed was good or bad, not just whether it was kept. None on a cold solve
                # or the first solve of a run.
                "seed_diag": _seed_diag,
                # The SNES-internal ticks, banked per solve: `residual` / `residual_reused` /
                # `jacobian_*` / `scatter_toall` / `qp_geometry` / `ksp_pc_other` as (seconds,
                # count). `residual_reused` says whether the residual the guard stashed was used: a
                # count that reads 0 on a warm solve is work paid twice.
                "timings": {k: [float(v[0]), int(v[1])] for k, v in result.timings.items()},
                # The RSS attribution: where this solve's resident set moved
                "rss": getattr(result, "rss", None),
                # The OS view of this rank after the solve: faults, context switches, THP-backed
                # resident MB, the CPU and its MHz, for a slowdown nothing inside the process
                # explains
                "os": rank_os_counters(),
            }
        )
        keep, cell_m, sel = self.edge_semantics(theta)
        if _banked is not None and _bank_dir is not None:
            self._bank_failed_warm(_bank_dir, _banked, fields, seed, keep)
        # Bank the whole linearization under theta's key so a subsequent adjoint
        # at the same state does steps 5-7 only (see lin_key's note).
        self.lin_key = key
        self.lin = _frozen_linearization(
            grid=grid,
            ffields=ffields,
            fg=fg,
            keep=keep,
            cell_m=cell_m,
            sel=sel,
            u=u_out,
            uphill=self._last_uphill_factor,
            # a stepped-on guess is not a root (no origin: the u* store never holds it, and
            # `linearization_at` refuses a derivative there)
            stepped_on=stepped_on,
            # Where this root came from: the starting-iterate digest of the forward call that
            # produced it, and that call's record. A forward tangent at this state retains `u` under
            # (key, origin); a linearization from any other path carries none and retains nothing.
            origin=None if stepped_on else origin,
            solved=(
                int(result.newton_iterations),
                int(result.ksp_iterations),
                float(result.f_norm_scaled),
            ),
        )
        return np.asarray(self.u_edge_from_nodes(jnp.asarray(u_out), fg, keep))

    def _bank_failed_warm(
        self,
        bank_dir: str,
        banked: dict,
        fields: dict,
        seed: "tuple | None",
        keep: np.ndarray,
        index: "int | None" = None,
    ) -> None:
        """One failed warm solve's bank.

        The call's complete input (`fields`, the warm `seed`; the divergence bank's convention) and,
        per attempt from it (``warm``, the variant's ``retry`` on the same context, the default's
        ``cold`` fallback), its reason, Newton and Krylov counts and its root as this head returns
        one (`u_edge_from_nodes`, m/yr on the file's edges). Written by rank 0 (the head) only, one
        file per failed solve.

        Args:
            bank_dir: The bank's directory.
            banked: Each attempt's result and FEM grid, by name.
            fields: The call's fields.
            seed: The call's warm seed, or None.
            keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.
            index: The solve's index, or None for the log's length.
        """
        os.makedirs(bank_dir, exist_ok=True)
        # the solve's 1-based index: logged by now, unless the state is fatal (`index`)
        idx = len(self.solve_log) if index is None else int(index)
        out: dict = {
            "solve_index": np.array([idx]),
            "live_krylov": np.array(
                [str(getattr(banked.get("cold") or banked.get("retry"), "krylov", ""))]
            ),
            **({} if seed is None else {f"seed_{i}": np.asarray(a) for i, a in enumerate(seed)}),
            **{f"field_{k}": np.asarray(v) for k, v in fields.items() if v is not None},
        }
        for name in ("warm", "retry", "cold"):
            r = banked.get(name)
            if r is None:
                continue
            fg = banked["fg_cold"] if name == "cold" else banked["fg_warm"]
            out.update(
                {
                    f"{name}_converged": np.array([bool(r.converged)]),
                    f"{name}_reason": np.array([int(r.reason)]),
                    f"{name}_newton": np.array([int(r.newton_iterations)]),
                    f"{name}_ksp": np.array([int(r.ksp_iterations)]),
                    f"{name}_u_edge": np.asarray(
                        self.u_edge_from_nodes(jnp.asarray(r.u), fg, keep)
                    ),
                }
            )
        np.savez(os.path.join(bank_dir, f"fo_failed_warm_{idx:04d}.npz"), **out)

    def solution_origin(self, seed: "tuple[np.ndarray, ...] | None") -> bytes:
        """The starting iterate's identity for the u* store, the second half of the key.

        ``b"cold"`` when the solve starts from zeros (no seed, or one whose shape `solve` does not
        adopt); the sha256 of the seed's bytes otherwise.

        Args:
            seed: The warm seed, or None.

        Returns:
            The identity.
        """
        if seed is None or np.shape(seed[0]) != (self.static.h_file.size, self.static.n_if, 2):
            return b"cold"
        return hashlib.sha256(np.ascontiguousarray(seed[0], dtype=np.float64).tobytes()).digest()

    def _solution_scope(self) -> tuple:
        """What a held root is valid for beyond its key.

        The static template (a gate may swap it: `_pin_mali_modes`), the stopping tolerance and the
        PETSc options. Held by reference and compared with `is`, so no id can be recycled under it.

        Returns:
            The scope.
        """
        return (self.static, self.norm_f_scaled_tol, self.petsc_options)

    def context_holds(self, key: bytes, u: "np.ndarray") -> bool:
        """Is the context already at ``(state, root)``?

        The content key a u* store hit is served in place on, and both halves are in it.

        * The state: ``lin`` / ``lin_key`` is the theta key of the head's last
          construct-and-install, written by exactly the three paths that install (`solve`,
          `_serve_held_solution`, `linearization_at`) and already trusted by every derivative
          operator as its memo hit.
        * The root, compared and never inferred. The store holds one root per (state, starting
          iterate) and the linearization sits at one of them; a root from another start is
          tolerance-sized away, and a memo keyed on theta alone restores a J one ulp off. It matters
          twice here: the context's own fill token is theta-keyed, and what protected a hit for
          another start's root from reusing this root's J was the install's unconditional clear,
          which is exactly what an in-place serve skips. So the bytes are compared; identity is only
          the fast path.

        A miss on either clause takes the full serve: the safe outcome of a complete key.

        Args:
            key: The state's theta key.
            u: The root.

        Returns:
            Whether it is.
        """
        lin = self.lin
        if lin is None or key != self.lin_key:
            return False
        held = lin["u"]
        return held is u or (np.shape(held) == np.shape(u) and bool(np.array_equal(held, u)))

    def held_solution(self, key: bytes, origin: bytes) -> dict | None:
        """The store's lookup.

        A scope that moved clears the store (every entry was solved under the old one) and misses.

        Args:
            key: The state's theta key.
            origin: The starting iterate's identity.

        Returns:
            The entry, or None.
        """
        scope = self._solution_scope()
        held = self.u_store_scope
        if held is None or any(a is not b for a, b in zip(held, scope)):
            self.u_store.clear()
            self.u_store_scope = scope
            return None
        return self.u_store.get((key, origin))

    def retain_solution(self, key: bytes, lin: dict) -> None:
        """The directed insert, called by the forward tangent at its linearization.

        A root that a forward call produced (it carries an ``origin``) is kept under (key, origin),
        oldest out beyond `U_STORE_MB`. A plain forward walk and a gradient-only composition take no
        tangent and so hold nothing. A no-op under `resolve`.

        Args:
            key: The state's theta key.
            lin: The linearization memo.
        """
        origin = lin.get("origin")
        if origin is None:
            return
        from jaxmali.solver.fo.solve import solution_retention

        if solution_retention() != "hold_across_calls":
            return
        if self.u_store_scope is None or any(
            a is not b for a, b in zip(self.u_store_scope, self._solution_scope())
        ):
            self.u_store.clear()
            self.u_store_scope = self._solution_scope()
        self.u_store.pop((key, origin), None)  # re-insert at the end: newest last
        self.u_store[(key, origin)] = {"u": lin["u"], "solved": lin.get("solved")}
        while len(self.u_store) > 1 and self.u_store_bytes() > U_STORE_MB * 1e6:
            self.u_store.pop(next(iter(self.u_store)))

    def u_store_bytes(self) -> int:
        """The store's resident bytes (rank 0 holds it).

        Returns:
            The bytes.
        """
        return int(sum(int(np.asarray(v["u"]).nbytes) for v in self.u_store.values()))

    def _serve_held_solution(
        self,
        theta: dict,
        key: bytes,
        origin: bytes,
        held: dict,
        t0: float,
        r0: int,
        h0: float,
        *,
        in_place: bool = False,
    ) -> np.ndarray:
        """A forward call served from the store.

        The state installed exactly as the solve would have left it, the held root adopted, no SNES
        and no residual. Everything a consumer reads after a forward solve is re-established:
        `last_seed`, `last_u_nodes`, the θ-keyed linearization (the heating export and the tangent
        read it), the installed fields (the dissipation, the fill and every linear solve read those)
        and the census's previous grid; and one `solve_log` row is written with ``where: "store"``
        and zero Newton / KSP, so a ledger still reads one row per call.

        What it does not re-establish, by design: SNES's side effects on the context (its last
        Jacobian and preconditioner setup). Every derivative consumer refills J at u* before it
        solves (the SNES never assembles at u*), so nothing reads them.

        ``in_place``: the context is already at this state, so there is nothing to re-establish: no
        construct, no install, no census. The caller decided it on the hit's content key (`solve`:
        the state key is the live linearization's and the held root is its root) and left `lin` in
        place; the install this skips would clear the retained derivative state and make the tangent
        behind every served forward re-fill. The row is still written, with ``in_place: True`` and
        empty phase ledgers: a ledger that reported the previous construct's seconds would bill this
        call for work it did not do.

        Args:
            theta: The differentiable inputs in MALI's names and units, template-filled.
            key: The state's theta key.
            origin: The starting iterate's identity.
            held: The store's entry.
            t0: The call's entry [s].
            r0: The resident set at entry [kB].
            h0: The peak resident set at entry [MB].
            in_place: Whether the context is already at this state.

        Returns:
            The velocity [m/yr].
        """
        from jaxmali.solver.fo.solve import rank_os_counters, vm_hwm_mb, vm_rss_kb

        if in_place:
            lin = self.current_linearization()
            grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
            self.phase_s, self._phase_rss, self._phase_hwm = {}, {}, {}
            self._grid_timings = {}
            self.n_u_store_in_place += 1
        else:
            grid, ffields, fg = self.construct(theta)
            ffields = self.held_dirichlet(ffields, fg, held["u"])  # its solve's values
            _t = time.perf_counter()
            self._live_context().install(
                ffields,
                dirichlet_values=ffields.get("dirichlet_values"),
                coords=self.coords_host(grid),
                weights=self.grid_weights(grid),
            )
            self.phase_s["store_install"] = time.perf_counter() - _t
            _t = time.perf_counter()
            # the census keeps `fg_prev` one structure behind, exactly as after a solve
            self.seed_census(fg, None)
            self.phase_s["guard_census"] = time.perf_counter() - _t
        u = held["u"]
        self.last_seed = (self.seed_from_nodes(u, fg),)
        self.last_u_nodes = u
        self.n_u_store_hits += 1
        solved = held.get("solved") or (0, 0, float("nan"))
        self.solve_log.append(
            {
                "where": "store",
                "in_place": bool(in_place),
                "newton": 0,
                "ksp": 0,
                "f_norm_start": float("nan"),
                "f_ladder": [],
                # the originating solve's end norm and counts: what this root converged to
                "f_norm_end": float(solved[2]),
                "store_origin_newton": int(solved[0]),
                "store_origin_ksp": int(solved[1]),
                "wall_s": 0.0,
                "context_builds": int(self.n_context_builds),
                "pattern_builds": int(self.n_pattern_builds),
                "perm_refusals": int(self.n_perm_refusals),
                "operator_moves": int(self.n_operator_moves),
                "lateral_rebinds": int(self.n_lateral_rebinds),
                "lateral_shapes": int(getattr(self.ctx, "n_lateral_shapes", 0)),
                "selection_shapes": int(self.n_selection_shapes),
                "structure_moved": dict(self._moved),
                "ctx_peaks": {},
                "fallbacks": int(self.cold_fallbacks),
                "converged": True,
                "driver_s": float(time.perf_counter() - t0),
                "phase_s": {k: float(v) for k, v in self.phase_s.items()},
                "phase_rss_kb": {k: int(v) for k, v in self._phase_rss.items()},
                "phase_hwm_inc_mb": {k: float(v) for k, v in self._phase_hwm.items()},
                "phase_peak_mb": {},
                "solve_rss_kb": int(vm_rss_kb() - r0),
                "solve_hwm_inc_mb": float(vm_hwm_mb() - h0),
                "grid_phase_s": {k: float(v) for k, v in self._grid_timings.items()},
                "seed_diag": None,
                "timings": {},
                "rss": None,
                "os": rank_os_counters(),
            }
        )
        if in_place:
            # `lin` is this state's linearization and stays the object it was: its
            # `ffields` are the arrays the context holds by identity, which is what
            # keeps every later install at this state on the context's own skip
            return np.asarray(
                self.u_edge_from_nodes(jnp.asarray(u), fg, self.current_linearization()["keep"])
            )
        keep, cell_m, sel = self.edge_semantics(theta)
        self.lin_key = key
        self.lin = _frozen_linearization(
            grid=grid,
            ffields=ffields,
            fg=fg,
            keep=keep,
            cell_m=cell_m,
            sel=sel,
            u=u,
            uphill=self._last_uphill_factor,
            origin=origin,
            solved=held.get("solved"),
        )
        return np.asarray(self.u_edge_from_nodes(jnp.asarray(u), fg, keep))

    def coords_host(self, grid: "FOGrid") -> np.ndarray:
        """``np.asarray(grid.coords)`` memoized on the grid object.

        `grid.coords` is a JAX array, so every `np.asarray` call returns a new host array: a
        different object with a different `id`. `FOSolveContext.install_state` keys its skip on
        exactly those identities, so calling `np.asarray(grid.coords)` separately for `adopt` and
        for `solve` would hand it two different objects for one state and defeat the skip. One array
        per grid, handed to both.

        Args:
            grid: The FO grid.

        Returns:
            The host coordinates.
        """
        if getattr(self, "_coords_host_of", None) is not grid:
            self._coords_host_of = grid
            self._coords_host_arr = np.asarray(grid.coords)
        return self._coords_host_arr

    @staticmethod
    def grid_weights(grid: "FOGrid") -> dict | None:
        """The per-state capacity weights the retained context is handed.

        The per-state capacity weights the retained context must be handed on every call, as
        traced arguments: the context memoizes on `ctx_key` (the pattern key, the constraint set
        and the lateral set; only the first decides a rebuild), and two states can share all three
        keys while their weights differ (a thickness move inside the ramp band flips nothing
        boolean), so weights left on the construction grid would freeze at the context-build state.

        Args:
            grid: The FO grid.

        Returns:
            The weights, or None on an unpadded grid.
        """
        w = dict(
            elem_weight=grid.elem_weight,
            node_constraint=grid.node_constraint,
            lateral_weight=grid.lateral_weight,
        )
        w = {k: v for k, v in w.items() if v is not None}
        return w or None

    def u_star_at(
        self,
        theta: dict,
        grid: "FOGrid",
        ffields: dict,
        guess: tuple[np.ndarray, ...] | None,
        fg: "FemGrid | None" = None,
        state_key: bytes | None = None,
        retain: bool = False,
    ) -> np.ndarray:
        """u*(theta) for a memo miss.

        Adopting ``guess`` when it is already a root, and solving otherwise.

        ``solve.adopt``'s docstring carries the design: the only held state the transpose consumes
        is ``fields``/``dv``/``coords``, and ``guess`` is an argument, so skipping the re-solve on
        it is a function of the inputs. On a transient backward pass ``guess`` is the forward's own
        u*(theta_k) off the scan carry, so this is the live case and it removes a forward solve and
        one of the two Jacobian assemblies per backward step. And because ``adopt`` returns
        ``guess`` itself rather than whatever SNES converges to from ``guess``, the result does not
        depend on the starting iterate.

        It falls back rather than raising: callers may legitimately pass a stale seed with moved
        ``fields`` (the HVP's FD-of-gradient arm perturbs h and reuses its seed; the
        order-independence row), wanting the adjoint at the moved state and offering the nearest
        available start, so the premise check selects the path rather than rejecting the call. A
        genuinely diverged solve still raises, below.

        Args:
            theta: The differentiable inputs in MALI's names and units, template-filled.
            grid: The FO grid.
            ffields: The FO fields per node.
            guess: The starting iterate per cell and interface, or None.
            fg: The FEM grid, or None.
            state_key: The state's theta key, or None.
            retain: Whether the root is retained for the derivative's fill.

        Returns:
            The root per node and component.

        Raises:
            RuntimeError: If the forward stage diverges.
            ValueError: If ``guess`` is neither the cell seed (with ``fg``) nor a node root.
        """
        u0 = None
        if guess is not None:
            g0 = np.asarray(guess[0])
            if g0.shape == (self.static.h_file.size, self.static.n_if, 2):
                if fg is None:
                    raise ValueError("a cell-space guess is gathered to the nodes by its FEM grid")
                u0 = self.seed_to_nodes(g0, fg)  # the graph's cell-space seed
            elif g0.shape == (grid.coords.shape[0], 2):
                u0 = g0  # a caller-supplied node u*
            else:
                raise ValueError(
                    f"a guess of shape {g0.shape} is neither the cell seed nor a node root"
                )
            # The adopt is also the fill: with the state key the context assembles J at the
            # candidate from the executable whose forward-mode pass yields F for free, and
            # `linear_solve` below refills nothing.
            u_cand, f_scaled = self._live_context().adopt(
                ffields,
                u0,
                dirichlet_values=ffields.get("dirichlet_values"),
                coords=self.coords_host(grid),
                weights=self.grid_weights(grid),
                jacobian_key=state_key,
                retain=retain,
            )
            if f_scaled <= self._live_context().norm_f_scaled_tol:
                # the IFT premise holds at the supplied u*: no solve is required
                self.last_adopted = True
                return u_cand
        self.last_adopted = False
        _t0 = time.perf_counter()
        result = self._live_context().solve(
            ffields,
            u0,
            dirichlet_values=ffields.get("dirichlet_values"),
            coords=self.coords_host(grid),
            weights=self.grid_weights(grid),
        )
        # This solve is in the ledger, so an operator's Newton count includes its re-establishments.
        # The forward record's every key, tagged `where: linearization` so a reader can tell it from
        # a forward solve; a reader that indexes a key on every row reads this one too. The phase
        # splits are `solve()`'s own and read empty here; the counters are the head's live ones.
        from jaxmali.solver.fo.solve import rank_os_counters

        _w = time.perf_counter() - _t0
        self.solve_log.append(
            {
                "where": "linearization",
                "newton": int(result.newton_iterations),
                "ksp": int(result.ksp_iterations),
                "f_norm_start": (
                    float(result.f_history[0]) if len(result.f_history) else float("nan")
                ),
                "f_ladder": [float(x) for x in result.f_history],
                "f_norm_end": float(result.f_norm_scaled),
                "wall_s": float(result.timings.get("total", (_w, 0))[0]),
                "context_builds": int(self.n_context_builds),
                "pattern_builds": int(self.n_pattern_builds),
                "perm_refusals": int(self.n_perm_refusals),
                "operator_moves": int(self.n_operator_moves),
                "lateral_rebinds": int(self.n_lateral_rebinds),
                "lateral_shapes": int(getattr(self.ctx, "n_lateral_shapes", 0)),
                "selection_shapes": int(self.n_selection_shapes),
                "structure_moved": {},
                "ctx_peaks": {},
                "fallbacks": int(self.cold_fallbacks),
                "converged": bool(result.converged),
                "driver_s": _w - float(result.timings.get("total", (0.0, 0))[0]),
                "phase_s": {},
                "phase_rss_kb": {},
                "phase_hwm_inc_mb": {},
                "phase_peak_mb": {},
                "solve_rss_kb": 0,
                "solve_hwm_inc_mb": 0.0,
                "grid_phase_s": {},
                "seed_diag": None,
                "timings": {k: [float(v[0]), int(v[1])] for k, v in result.timings.items()},
                "rss": getattr(result, "rss", None),
                "os": rank_os_counters(),
            }
        )
        if not result.converged:
            raise RuntimeError(f"FO derivative's forward stage diverged: reason {result.reason}")
        return result.u

    #: The selection capacity: the marine-extension index arrays are padded to this power of two
    #: before they reach a compiled kernel; it grows monotonically and every growth is counted,
    #: exactly as the context's `lat_capacity` / `n_lateral_shapes`.
    sel_capacity: int = 0
    n_selection_shapes: int = 0

    def kernel_selection(self, sel: "FemGeometrySelection") -> "FemGeometrySelection":
        """The `FemGeometrySelection` a compiled derivative kernel is handed.

        The marine-extension index arrays padded to this backend's capacity, so that every
        argument's shape is state-independent.

        Why: `sweep_lateral` keys the sweep memo on the pattern so one retained `jax.jit` wrapper
        serves every state at a pattern, but `jax.jit` keys on every argument's shape, and
        `extension.target` / `extension.source` are index arrays whose length tracks the state.
        Unpadded, the memo key would hit while the wrapper re-traced at every step and kept every
        trace: memory on every rank growing with the step count.

        The fix is the capacity pattern (`capacity_vertices`, the context's `lat_capacity`): pad to
        a power-of-two capacity, make the padding inert, gate padded-vs-unpadded bitwise. Padded
        targets are `n_cells`, out of range: the θ-state map builds its two full-frame maps by
        `arange(n).at[target].set(source)` and `zeros(bool).at[target].set(True)`
        (`extent.fem_geometry_columns`), and an out-of-range scatter update is dropped by JAX's
        default mode, in the forward and with an exactly-zero cotangent; the map's host branch
        (reached under `jax.disable_jit()`) drops the same indices by an explicit filter, so both
        branches build the same two maps. Padded sources are 0, in range, so the softmin variant's
        gathers stay finite while its rows are dropped by the same scatter. The head's own eager
        consumers keep the raw selection: only what reaches a compiled kernel is padded. When no
        target has ever existed on this backend (capacity 0) the selection passes unpadded: the
        size-0 branch of the θ-state map is the graph a land-terminating case's banked digest was
        made with.

        Args:
            sel: The extension selection.

        Returns:
            The padded selection.
        """
        ext = sel.extension
        n = int(np.asarray(ext.target).size)
        cap = self.sel_capacity
        if n > cap:
            cap = 1 << int(n - 1).bit_length() if n > 1 else 1
            self.sel_capacity = cap
            self.n_selection_shapes += 1
        if cap == 0:
            return sel
        n_cells = int(self.static.adj.n_cells)
        target = np.full(cap, n_cells, dtype=np.int64)
        target[:n] = np.asarray(ext.target, dtype=np.int64)
        source = np.zeros(cap, dtype=np.int64)
        source[:n] = np.asarray(ext.source, dtype=np.int64)
        return sel._replace(extension=ext._replace(target=target, source=source))

    def sweep_lateral(
        self, grid: "FOGrid", ffields: dict, live: tuple
    ) -> tuple[bool, tuple | None, tuple]:
        """``(lateral_traced, lat_arg, code_key)`` for the derivative kernels.

        One definition for the adjoint, the tangent and the HVP.

        ``lateral_traced`` is True unless all of the variant's conditions hold (a smoothing width, a
        padded element weight, a lateral weight and a lateral capacity), so on a default deck
        (``dynamic_extent_smoothing = none``) the lateral map, both weights, the constraint set and
        the Dirichlet values travel as traced arguments and the key is
        ``(pat_key, live, which of them are None)``: a structure move inside a pattern re-traces
        nothing. Only the fully padded variant takes the untraced branch keyed on
        ``(ctx_key, live)``.

        Args:
            grid: The FO grid.
            ffields: The FO fields per node.
            live: The theta entries that are live (not None).

        Returns:
            ``(lateral_traced, lat_arg, code_key)``.
        """
        lat_traced = not (
            self.static.dyn_extent_width is not None
            and grid.elem_weight is not None
            and grid.lateral_weight is not None
            and self.static.capacity_lateral is not None
        )
        if not lat_traced:
            return False, None, (self.ctx_key, live)
        lat_nodes = _fo_lateral_nodes(grid)

        def _opt(a: "np.ndarray | jax.Array | None") -> "jax.Array | None":
            return None if a is None else jnp.asarray(a)

        lat_arg = (
            jnp.asarray(lat_nodes),
            _opt(grid.lateral_weight),
            _opt(grid.elem_weight),
            _opt(grid.node_constraint),
            _opt(ffields.get("dirichlet_values")),
        )
        # The key is the pattern, not the struct key. `struct_key = pat_key + op_key` carries the
        # capacity-constraint set, which moves at most steps, and `lat_nodes.shape` the unpadded
        # lateral count, which moves with it, so keying on them would re-trace the derivative
        # kernels at every backward step. On this path the constraint set, both weights, the sideset
        # and the Dirichlet values all reach the kernels as traced arguments, padded to the
        # context's capacity by `_sweep_lat_arg`; what the executable bakes is the pattern, which is
        # what the key says. The context adds its lateral capacity to its own key.
        gkey = (
            self.pat_key,
            live,
            tuple(x is None for x in lat_arg[1:]),
        )
        return True, lat_arg, gkey

    def sweep_setup(self, fg: "FemGrid") -> None:
        """The environment, once per context.

        The `FOStatic` and the three FEM arrays a rank's local grid cannot reconstruct. The two
        Wachspress tables are dropped: they are the heating export's map (n_cells x maxEdges, on
        every worker) and nothing in the theta-residual reads them. Keyed on the pattern key, which
        is what a context is.

        Args:
            fg: The FEM grid's structure.

        Raises:
            RuntimeError: If no context or pattern is built.
        """
        if self._sweep_static is None:
            self._sweep_static = self.static._replace(wach_vertices=None, wach_weights=None)
        ctx = self._live_context()
        if self.pat_key is None:
            raise RuntimeError("the sweep is keyed by the built pattern, and none is built")
        ctx.sweep_environment(
            self._sweep_static,
            (fg.columns, fg.tri_cells, fg.tri_vertex),
            self.pat_key,
        )

    def linearization_at(
        self, theta: dict, key: bytes, guess: tuple | None, *, retain: bool = False
    ) -> dict:
        """The θ-keyed linearization, hit or rebuilt: one definition for the three operators.

        Returns ``self.lin``.

        Hit: the structure, the fields and the root are all pure functions of theta, and theta has
        not moved. No rebuild and no forward stage: at an unchanged theta a re-solve returns u*
        bitwise unchanged. Miss: theta moved (the scan backward is the live case). Rebuild the
        structure, then get to this state's linearization point, adopting ``guess`` when it is
        already a root (`u_star_at`: the adopt is the fill, so the transpose refills nothing).
        ``last_seed`` and ``last_u_nodes`` are set on both paths.

        Args:
            theta: The differentiable inputs in MALI's names and units, template-filled.
            key: The state's theta key.
            guess: The starting iterate per cell and interface, or None.
            retain: Whether the root is retained for the derivative's fill.

        Returns:
            The linearization.

        Raises:
            RuntimeError: If the forward stepped on past a failed solve here.
        """
        per_state = self.linearization_retention == "per_state"
        # The head's half is keyed on the start as well (the u* store's `(key, origin)`): the miss
        # path adopts or solves from `guess`, so the root it produces is a function of (theta,
        # guess). A different start is a different entry, and `single`'s answer at every start is
        # reproduced exactly rather than approximated by a nearby root
        skey = (key, self._guess_digest(guess)) if per_state else None
        if per_state and self.linearization_scope != "all":
            self._scope_control(self.control_key(theta), key)
        if self.lin is not None and key == self.lin_key:
            lin = self.lin
            self.last_lin_split = {"construct": 0.0, "adopt": 0.0, "edge": 0.0, "hit": True}
            if per_state:
                # The head hit is not the context's: the one slot is at this state, while the
                # context's derivative operator may sit at another's (a turnaround state can fill at
                # a θ-memo hit). Served from the store when it holds this (state, root); otherwise
                # the guard fills, and inserts.
                _t_s = time.perf_counter()
                _ticks0 = _tick_marks(self.ctx)
                if self._live_context().ensure_served_linearization(key, lin["u"]):
                    _d = _tick_deltas(self.ctx, _ticks0)
                    self.last_lin_split.update(
                        {
                            "served": True,
                            "geometry": _d.get("qp_geometry", 0.0),
                            "s_only": _d.get("restore_s", 0.0),
                            "serve": time.perf_counter() - _t_s,
                        }
                    )
                elif skey not in self.lin_store:
                    # The slot's root is not necessarily the start's: a forward solve wrote this
                    # slot with its own root, while the miss path would adopt `guess`, so the head's
                    # half is inserted under this start only when the start's projection is the
                    # slot's root byte for byte (what the miss path would return,
                    # `FOSolveContext.projected_candidate`); the context's half is inserted by the
                    # fill this call makes, at that root. A start that does not reproduce it takes
                    # the miss path on its next visit and gets its own entry. `guess_is_root` is
                    # banked per call.
                    _g0 = None if guess is None else np.asarray(guess[0])
                    _u0 = None
                    if _g0 is not None and _g0.shape == (
                        self.static.h_file.size,
                        self.static.n_if,
                        2,
                    ):
                        _u0 = self.seed_to_nodes(_g0, lin["fg"])
                    elif _g0 is not None and _g0.shape == (lin["grid"].coords.shape[0], 2):
                        _u0 = _g0
                    if _u0 is not None:
                        same = bool(
                            np.array_equal(
                                self._live_context().projected_candidate(_u0), np.asarray(lin["u"])
                            )
                        )
                        self.last_lin_split["guess_is_root"] = same
                        if same:
                            self.lin_store[skey] = (
                                self._store_record(lin),
                                self._live_context().u_digest(lin["u"]),
                                (
                                    self.lat_key,
                                    self.op_key,
                                    self.struct_key,
                                    self.ctx_key,
                                    self._lat_n,
                                ),
                            )
                            self._trim_lin_store()
        elif (
            per_state
            and skey is not None
            and skey in self.lin_store
            and self._serve_from_store(skey, theta)
        ):
            lin = self.current_linearization()
        else:
            # the miss split: the structure at this state (`construct`: grid at state, context
            # rebind), the root installed and J filled or restored (`u_star_at`: install, geometry,
            # residual, fill), the edge rules
            _t_c = time.perf_counter()
            grid, ffields, fg = self.construct(theta)
            # on the backward `guess` is the forward's root, which carries the Dirichlet values its
            # solve took from its own start
            ffields = self.held_dirichlet(ffields, fg, None if guess is None else guess[0])
            _t_a = time.perf_counter()
            _ticks0 = _tick_marks(self.ctx)
            u_star = self.u_star_at(theta, grid, ffields, guess, fg, state_key=key, retain=retain)
            _t_e = time.perf_counter()
            _d = _tick_deltas(self.ctx, _ticks0)
            keep, cell_m, sel = self.edge_semantics(theta)
            # the adopt, split by the context's own ticks: the install net of the geometry
            # it rebuilds from the coords, the geometry, J restored-or-filled net of the
            # S-only kernel a restore runs, and S
            _inst, _geo = _d.get("adopt_install", 0.0), _d.get("qp_geometry", 0.0)
            _jac, _s = _d.get("adopt_jacobian", 0.0), _d.get("restore_s", 0.0)
            self.last_lin_split = {
                "construct": _t_a - _t_c,
                "adopt": _t_e - _t_a,
                "install": max(_inst - _geo, 0.0),
                "geometry": _geo,
                "jacobian": max(_jac - _s, 0.0),
                "s_only": _s,
                "edge": time.perf_counter() - _t_e,
                "hit": False,
                # what holding this state's construct would cost on rank 0 (the head
                # builds it; the workers receive the install)
                "construct_bytes": _host_nbytes((grid, ffields, fg, keep, cell_m, sel)),
            }
            self.lin_key = key
            self.lin = _frozen_linearization(
                grid=grid,
                ffields=ffields,
                fg=fg,
                keep=keep,
                cell_m=cell_m,
                sel=sel,
                u=u_star,
                uphill=self._last_uphill_factor,
            )
            lin = self.lin
            if per_state:
                # the head's half of the insert: the construct and the edge rules under (key,
                # start), paired with the root the context's entry is keyed on, and the binding keys
                # `construct` left, restored with the entry so the next construct compares against
                # the binding the context is really at
                self.n_lin_store_misses += 1
                self.lin_store.pop(skey, None)
                self.lin_store[skey] = (
                    self._store_record(lin),
                    self._live_context().u_digest(lin["u"]),
                    (self.lat_key, self.op_key, self.struct_key, self.ctx_key, self._lat_n),
                )
                self._trim_lin_store()
        if lin.get("stepped_on"):
            # the forward stepped on past a failed solve here, with its guess
            raise RuntimeError(
                "FO solve diverged at this state, and the forward stepped on with its guess "
                "(config_nonconvergence_error = .false.): there is no root to differentiate at"
            )
        self.last_seed = (self.seed_from_nodes(lin["u"], lin["fg"]),)
        self.last_u_nodes = lin["u"]
        return lin

    @staticmethod
    def _guess_digest(guess: "tuple | None") -> bytes:
        """The start's identity for the head's store.

        The bytes of the guess the miss path would adopt or solve from, ``b"cold"`` for none:
        `solution_origin`'s rule one store over.

        Args:
            guess: The starting iterate per cell and interface, or None.

        Returns:
            The identity.
        """
        if guess is None or len(guess) == 0 or guess[0] is None:
            return b"cold"
        return hashlib.sha256(
            np.ascontiguousarray(np.asarray(guess[0]), dtype=np.float64).tobytes()
        ).digest()

    def _held(self) -> frozenset:
        """The held set this backend was built with, as a set.

        Returns:
            The set.
        """
        from jaxmali.solver.fo.solve import parse_linearization_held

        return parse_linearization_held(self.linearization_held)

    def _store_record(self, lin: dict) -> dict:
        """What the head's half of an entry keeps.

        The frozen linearization whole when `construct` is held; without it, only the root and the
        uphill factor: the grid, the fields and the edge rules are rebuilt on the serve by
        `construct` / `edge_semantics`, exactly as a miss builds them.

        Args:
            lin: The linearization memo.

        Returns:
            The entry's head half.
        """
        if "construct" in self._held():
            return lin
        return {"u": lin["u"], "uphill": lin["uphill"], "_reduced": True}

    def _bind_to(self, grid: "FOGrid") -> None:
        """Re-bind the context to a grid whose structure keys moved.

        Re-bind the context to ``grid`` when its structure keys moved since the context's current
        binding: `construct`'s own rebind branch, for a serve whose `construct` is held but whose
        `binding` is not; the pattern must not have moved (a pattern move rebuilt the context and
        cleared the store).

        Args:
            grid: The FO grid.

        Raises:
            RuntimeError: If the grid's pattern differs from the context's.
        """
        pat_key = self.pattern_key(grid)
        op_key = self.operator_key(grid)
        lat_key = grid.lateral_elems.tobytes() + grid.lateral_sides.tobytes()
        if pat_key != self.pat_key:
            raise RuntimeError("a served state's pattern differs from the context's: not a serve")
        if lat_key != self.lat_key or op_key != self.op_key:
            self._live_context().rebind(grid, pat_key=pat_key)
            if lat_key != self.lat_key:
                self.n_lateral_rebinds += 1
            if op_key != self.op_key:
                self.n_operator_moves += 1
            self.lat_key = lat_key
            self.op_key = op_key
            self.struct_key = pat_key + op_key
            self._lat_n = int(np.asarray(grid.lateral_elems).size)
        self.ctx_key = pat_key + op_key + lat_key

    def _scope_control(self, ckey: bytes, key: bytes) -> None:
        """Keep the store's entries of the two most recent controls.

        `scope = control`: keep the entries of the two most recently used distinct controls (the
        current control and its pending trial) and drop every other control's, collectively: rank 0
        names the context keys in the `lin_drop` command and drops its own, so every rank destroys
        the same entries at the same command. Most recently used, not most recently seen: a
        derivative call at a control the list already holds promotes it, so after a rejected trial
        the products the inner solve issues at the control promote the control, and the next trial's
        key evicts the rejected trial's entries rather than the control's (a most-recently-seen rule
        would drop the control on every rejection and re-fill its T states).

        The identity is the control's, not the state's. ``ckey`` is `control_key(theta)` (θ without
        the prognostic leaves) and ``key`` the state the call is at, recorded under it: a walk's T
        states are one control's. Keyed on the state's θ key (which digests the thickness) the rule
        would keep two states of a transient and re-fill the other T − 2 at every sweep. `current`
        is the same rule at one control: a call at another control drops every other control's
        entries, so a trial's backward sweep displaces the control's T states instead of sitting
        beside them, and a rejected trial costs their re-fill when the products resume. The dropped
        keys are the head's entries and every entry rank 0's context holds at the control's states
        (a fill at a one-slot hit inserts on the context alone); every rank holds the same keys.

        Args:
            ckey: The control's key.
            key: The state's theta key.
        """
        keep = 1 if self.linearization_scope == "current" else 2
        self._lin_state_ctrl[key] = ckey
        if ckey in self.lin_scope_keys:
            self.lin_scope_keys.remove(ckey)
        self.lin_scope_keys.append(ckey)
        while len(self.lin_scope_keys) > keep:
            old = self.lin_scope_keys.pop(0)
            states = {s for s, c in self._lin_state_ctrl.items() if c == old}
            for s in states:
                del self._lin_state_ctrl[s]
            gone = [sk for sk in self.lin_store if sk[0] in states]
            keys = {(sk[0], self.lin_store[sk][1]) for sk in gone}
            for sk in gone:
                self.lin_store.pop(sk)
            if self.ctx is not None:
                keys |= {k for k in getattr(self.ctx, "lin_held", {}) if k[0] in states}
                if keys:
                    drop = sorted(keys)
                    self.ctx.served_send("lin_drop", {"keys": drop}, {})
                    self.ctx.drop_entries(drop)

    def _serve_from_store(self, skey: tuple, theta: dict) -> bool:
        """Serve a head-store hit from the context.

        A head-store hit: the context serves the same (state, root) (the fields swapped in, the
        geometry and S recomputed, the held operator current) and the head's slot becomes the held
        linearization: no construct, no edge rules, no adopt. ``False`` when the context no longer
        holds it (evicted, or the key sits at another root), and the caller takes the full miss
        path, which re-inserts.

        Under a partial held set the components not held are rebuilt here exactly as a miss builds
        them, before the context's serve: `construct` by `construct(theta)` and
        `edge_semantics(theta)` (which also re-binds the context when the keys moved); `binding` by
        the same compare-and-rebind on the held grid (`_bind_to`); `fields` by the head's `install`
        of this state's fields (the collective the miss path's adopt makes). The serve then swaps in
        what is held and clears the fill token where `jacobian` is not, so the next guard fills.

        Args:
            skey: The store's key.
            theta: The differentiable inputs in MALI's names and units, template-filled.

        Returns:
            Whether it served.
        """
        key = skey[0]
        rec, u_sha, bind = self.lin_store[skey]
        held = self._held()
        _t_s = time.perf_counter()
        _ticks0 = _tick_marks(self.ctx)
        split = {"construct": 0.0}
        if rec.get("_reduced"):
            _t_c = time.perf_counter()
            grid, ffields, fg = self.construct(theta)
            ffields = self.held_dirichlet(ffields, fg, rec["u"])  # its solve's values
            keep, cell_m, sel = self.edge_semantics(theta)
            rec = _frozen_linearization(
                grid=grid,
                ffields=ffields,
                fg=fg,
                keep=keep,
                cell_m=cell_m,
                sel=sel,
                u=rec["u"],
                uphill=rec["uphill"],
            )
            split["construct"] = time.perf_counter() - _t_c
        elif "binding" not in held:
            _t_c = time.perf_counter()
            self._bind_to(rec["grid"])
            split["construct"] = time.perf_counter() - _t_c
        fields_kw = {}
        if "fields" not in held:
            # the state's fields ride the serve command and are installed on every rank after the
            # binding swap; the context ticks the install
            ff = rec["ffields"]
            fields_kw = dict(
                fields=ff,
                dirichlet_values=ff.get("dirichlet_values"),
                coords=self.coords_host(rec["grid"]),
                weights=self.grid_weights(rec["grid"]),
            )
        if self._live_context().serve_held_linearization(key, u_sha, rec["u"], **fields_kw) is None:
            return False
        self.lat_key, self.op_key, self.struct_key, self.ctx_key, self._lat_n = bind
        _d = _tick_deltas(self.ctx, _ticks0)
        self.last_lin_split = {
            "construct": split["construct"],
            "adopt": time.perf_counter() - _t_s,
            "install": max(_d.get("lin_install", 0.0) - _d.get("qp_geometry", 0.0), 0.0),
            "geometry": _d.get("qp_geometry", 0.0),
            "jacobian": 0.0,
            "s_only": _d.get("restore_s", 0.0),
            "edge": 0.0,
            "hit": False,
            "served": True,
            "serve": time.perf_counter() - _t_s,
        }
        self.lin_key = key
        self.lin = rec
        self.n_lin_store_hits += 1
        self.lin_store.pop(skey)
        # newest last, as the context orders it; the record keeps its held shape
        self.lin_store[skey] = (self._store_record(rec), u_sha, bind)
        return True

    def _trim_lin_store(self) -> None:
        """The head's store is bounded by the context's count (one decision, rank 0's)."""
        n = getattr(self.ctx, "lin_max_states", None)
        while n is not None and len(self.lin_store) > n:
            self.lin_store.pop(next(iter(self.lin_store)))

    def _accumulate_lin_totals(self, ctx: "FOSolveContext | None") -> None:
        """A closing context's store counts, carried into this backend's totals.

        A rebuild makes a new store, and a run's reading is the sum over its contexts.

        Args:
            ctx: The closing context, or None.
        """
        cur = dict(getattr(ctx, "lin_store_reading", dict)() or {})
        tot = getattr(self, "lin_totals", None) or {}
        for k, v in cur.items():
            if k.endswith(("_hits", "_misses", "_inserts", "_evictions")):
                tot[k] = int(tot.get(k, 0)) + int(v)
        self.lin_totals = tot

    def retire_context(self, ctx: "FOSolveContext | None") -> None:
        """Every count a closing context holds, carried into this backend before it closes.

        The store's counts (`_accumulate_lin_totals`), its non-SNES Krylov total and its per-solve
        log. Called at every site that closes a context: a structure rebuild, the cold fallback and
        `close`.

        Args:
            ctx: The closing context.
        """
        self._accumulate_lin_totals(ctx)
        self.linear_ksp_closed += int(getattr(ctx, "linear_ksp_total", 0) or 0)
        self.linear_log_closed.extend(getattr(ctx, "linear_solve_log", None) or [])

    @property
    def linear_ksp_total(self) -> int:
        """Every non-SNES Krylov iteration this backend's contexts ran.

        Every non-SNES Krylov iteration this backend's contexts ran (every transpose, tangent and
        HVP solve, `FOSolveContext.linear_ksp_total`): the retired contexts' plus the live one's.
        """
        return self.linear_ksp_closed + int(getattr(self.ctx, "linear_ksp_total", 0) or 0)

    @property
    def linear_solve_log(self) -> list:
        """Every context's per-solve rows.

        Every context's per-solve rows (`FOSolveContext.linear_solve_log`), in the order the
        contexts served.
        """
        return self.linear_log_closed + list(getattr(self.ctx, "linear_solve_log", None) or [])

    def lin_store_reading(self) -> dict:
        """The two halves of the per-state store as they stand.

        The context's counters on this rank (the counts summed over every context this backend
        built) and the head's entries with their host bytes.

        Returns:
            The reading.
        """
        out = dict(getattr(self.ctx, "lin_store_reading", dict)() or {})
        for k, v in (getattr(self, "lin_totals", None) or {}).items():
            out[k] = int(out.get(k, 0)) + int(v)
        # the held set and the scope are this backend's arguments: carried in the reading after the
        # context they were built into has closed, as before it
        out.setdefault("lin_store_held", str(self.linearization_held))
        out.setdefault("lin_store_scope", str(self.linearization_scope))
        out["lin_head_entries"] = int(len(self.lin_store))
        out["lin_head_bytes"] = int(
            sum(
                # a reduced record (`construct` not held) keeps the root alone
                _host_nbytes((v[0]["u"],))
                if v[0].get("_reduced")
                else _host_nbytes((v[0]["grid"], v[0]["ffields"], v[0]["fg"]))
                for v in self.lin_store.values()
            )
        )
        out["lin_head_hits"] = int(self.n_lin_store_hits)
        out["lin_head_misses"] = int(self.n_lin_store_misses)
        return out

    def _op_log_fields(self, pc0: float) -> dict:
        """The op-log's linearization fields.

        This call's `linearization` split (`last_lin_split`: construct / adopt / edge, all 0 on a
        memo hit), the derivative preconditioner's setup it paid (the context's cumulative
        `pc_setup_total_s` since ``pc0``), and on a miss the bytes per state of each candidate held
        object on this rank (`FOSolveContext.held_bytes`).

        Args:
            pc0: The context's preconditioner setup total before the call [s].

        Returns:
            The fields.
        """
        split = dict(getattr(self, "last_lin_split", None) or {})
        out: dict = {
            "lin_construct": float(split.get("construct", 0.0)),
            "lin_adopt": float(split.get("adopt", 0.0)),
            "lin_install": float(split.get("install", 0.0)),
            "lin_geometry": float(split.get("geometry", 0.0)),
            "lin_jacobian": float(split.get("jacobian", 0.0)),
            "lin_s_only": float(split.get("s_only", 0.0)),
            "lin_edge": float(split.get("edge", 0.0)),
            "pc_setup": float(getattr(self.ctx, "pc_setup_total_s", 0.0)) - float(pc0),
            # whether this call's state was served from the per-state store, and what the serve cost
            # (its geometry and S-only recomputes are in the split)
            "lin_served": bool(split.get("served", False)),
            "lin_serve": float(split.get("serve", 0.0)),
        }
        if "guess_is_root" in split:
            out["guess_is_root"] = bool(split["guess_is_root"])
        if split and not split.get("hit", True) and hasattr(self.ctx, "held_bytes"):
            out["held_bytes"] = {
                **self._live_context().held_bytes(),
                "construct": int(split.get("construct_bytes", 0)),
            }
        return out

    def cotangent_chain(
        self,
        seed: "np.ndarray | jax.Array",
        seed_cotangent: np.ndarray | None,
        thermal_cotangents: tuple | None,
        lin: dict,
        theta: dict,
        key: bytes,
        pk: dict | None = None,
        eager: bool = False,
        state_pull: dict | None = None,
    ) -> tuple:
        """The cotangent chain: the transpose solve's right-hand side and the direct theta terms.

        The cotangent chain: the transpose solve's right-hand side and the direct θ-terms beside
        it, one definition for the adjoint and the fused backward step. Returns ``(cot_nodes
        (n_nodes, 2), thermal_direct, diss_bar, cot_h_direct, cot_bed_direct, segs)`` with ``segs``
        the walls of its three parts, ``output_vjp`` / ``fill`` / ``thermal``.

        What it computes, in the adjoint's own order: ``(P A')^T seed``, the output map's transpose,
        by AD over the forward through the output closure (the factory), so under the variant the
        pull also returns the direct theta-cotangents of keep(theta)'s chain (on the default path
        keep is the boolean constant and the graph is unchanged); the second output's cotangent,
        added before the transpose solve because the adjoint is linear in its cotangent, mapped to
        node space by `seed_to_nodes` (the transpose of `seed_from_nodes`'s scatter: one index
        function, two directions); and the thermal outputs' cotangents, whose node-space part joins
        here and whose direct theta part joins the sweep's result in the caller. The u-part
        contracts over S, so the derivative fill is owed before the transpose rather than by it: its
        own segment, because a `lin` memo hit does not imply a fill hit.

        Why one definition: two spellings of this right-hand side (the eager `jax.vjp` of the output
        map + `_thermal_pullback`, and the compiled `head_pullback`) differ in the last bits at one
        state with one set of cotangents, so the (J, rhs) memo could not serve a second transpose.
        The compiled spelling is the one spelling; the traced-``keep`` variant and
        ``JAXMALI_HEAD_EAGER=1`` keep the eager one, and so does ``eager=True``, which the replaced
        backward shape (`fo_backward_fusion = separate`) passes for the HVP's own chain so a control
        reproduces its arithmetic and cost. The two spellings differ by one ulp on the right-hand
        side (the dissipation cotangent and every direct term bitwise), both at round-off against
        the forward tangent's transpose identity; the transpose solve turns that ulp into a
        solver-tolerance difference on lambda at the same iteration count.

        Args:
            seed: The cotangent of the depth-averaged edge velocity.
            seed_cotangent: The cotangent of the solve's seed output, or None.
            thermal_cotangents: The three thermal outputs' cotangents, or None.
            lin: The linearization memo.
            theta: The differentiable inputs in MALI's names and units, template-filled.
            key: The state's theta key.
            pk: The phase peaks, filled in place, or None.
            eager: Whether the head's eager spelling runs in place of the compiled one.
            state_pull: A per-call memo of the theta-state map's vjp, by ``live``, or None.

        Returns:
            ``(cot_nodes, thermal_direct, diss_bar, cot_h_direct, cot_bed_direct, segs)``.
        """
        from jaxmali.solver.fo.solve import keep_peak, phase_peak_close, phase_peak_open

        _pk = {} if pk is None else pk
        grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
        keep, cell_m, sel = lin["keep"], lin["cell_m"], lin["sel"]
        uphill, u_star = lin["uphill"], lin["u"]
        _t_out = time.perf_counter()
        _p = phase_peak_open()
        y_of, keep_traced = self.output_closure(fg, keep, uphill)
        head_out = None
        if keep_traced or _HEAD_EAGER or eager:
            _, pull = jax.vjp(
                y_of,
                jnp.asarray(u_star),
                jnp.asarray(theta["thickness"], dtype=jnp.float64),
                jnp.asarray(theta["bedTopography"], dtype=jnp.float64),
            )
            cot_nodes, cot_h_direct, cot_bed_direct = pull(jnp.asarray(seed, dtype=jnp.float64))
        else:
            # The head's chains, compiled once per pattern: the output map's transpose and, on a
            # thermal deck, the four cheap chains of `_thermal_pullback` under one `jax.jit`, state
            # data passed and structure captured (the sweep's own rule), keyed on the pattern
            head_out = self.head_pullback(
                seed,
                thermal_cotangents,
                u_star,
                theta,
                grid,
                ffields,
                fg,
                keep,
                cell_m,
                sel,
                state_pull=state_pull,
            )
            cot_nodes = head_out[0]
            cot_h_direct = cot_bed_direct = None
        if seed_cotangent is not None:
            cot_nodes = cot_nodes + jnp.asarray(
                self.seed_to_nodes(np.asarray(seed_cotangent, dtype=np.float64), fg),
                dtype=jnp.float64,
            )
        _t_th = time.perf_counter()
        keep_peak(_pk, "output_vjp", phase_peak_close(_p))
        _p = phase_peak_open()
        thermal_direct: dict = {}
        diss_bar_th = None
        _fill_s = 0.0
        if thermal_cotangents is not None:
            _t_fill = time.perf_counter()
            self._live_context().ensure_derivative_fill(u_star, key)
            _fill_s = time.perf_counter() - _t_fill
            if head_out is None:
                u_bar_th, thermal_direct, diss_bar_th = self._thermal_pullback(
                    thermal_cotangents, u_star, theta, grid, ffields, fg, keep, cell_m, sel
                )
            else:
                # the head's chains already ran inside the compiled kernel; what is
                # left of the thermal segment is the partitioned u-part over S
                thermal_direct, diss_bar_th = head_out[1], head_out[2]
                u_bar_th = self._live_context().dissipation_u_pullback(
                    u_star, diss_bar_th, grid, ffields, coords=None
                )
            cot_nodes = cot_nodes + jnp.asarray(u_bar_th, dtype=jnp.float64)
        # `thermal` is the pullback alone; the fill is reported beside it
        _thermal_s = time.perf_counter() - _t_th - _fill_s
        keep_peak(_pk, "thermal", phase_peak_close(_p))
        segs = {"output_vjp": _t_th - _t_out, "fill": _fill_s, "thermal": _thermal_s}
        return (
            np.asarray(cot_nodes),
            thermal_direct,
            diss_bar_th,
            cot_h_direct,
            cot_bed_direct,
            segs,
        )

    def _transpose_solve(
        self, rhs: np.ndarray, u_star: np.ndarray, key: bytes, theta: dict, what: str
    ) -> tuple:
        """The transpose solve on the retained operator.

        ``J^T lam = rhs`` on the retained operator, keyed to the state, and the evidence
        persisted before raising on a divergence (the measuring-test convention on a failure path: a
        transpose divergence inside a traced loop's pure_callback is otherwise unreproducible
        post-hoc). Returns ``(lam, rel, ksp, passes)``.

        Args:
            rhs: The right-hand side.
            u_star: The root per node and component.
            key: The state's theta key.
            theta: The differentiable inputs in MALI's names and units, template-filled.
            what: The solve's name, for the error.

        Returns:
            ``(lam, rel, ksp, passes)``.

        Raises:
            RuntimeError: If the solve diverges.
        """
        lam, rel, reason = self._live_context().adjoint_solve(
            np.asarray(rhs), u_star, state_key=key
        )
        # Recorded before the raise: `test_cross_adjoint_is_undefined_on_a_singular_operator` reads
        # the achieved true residual after a divergence
        self.last_adjoint_residual = rel
        if reason <= 0:
            import os as _os

            _art = artifacts_dir()
            _os.makedirs(_art, exist_ok=True)
            arrays: dict = {
                "reason": np.array([reason]),
                "lin_rel": np.array([rel]),
                "u_star": np.asarray(u_star),
                "cot_nodes": np.asarray(rhs),
                **{f"theta_{k}": np.asarray(v) for k, v in theta.items() if v is not None},
            }
            np.savez(_os.path.join(_art, "fo_transpose_divergence.npz"), **arrays)
            raise RuntimeError(
                f"{what} diverged: KSP reason {reason} "
                f"(state banked to {_art}/fo_transpose_divergence.npz)"
            )
        return (
            lam,
            rel,
            int(getattr(self.ctx, "last_transpose_ksp", 0)),
            len(getattr(self.ctx, "last_transpose_ksp_passes", ()) or ()),
        )

    @staticmethod
    def _assemble_grads(
        pulled: tuple,
        live: tuple,
        names: tuple[str, str, str, str, str],
        cot_h_direct: "np.ndarray | None",
        cot_bed_direct: "np.ndarray | None",
        thermal_direct: dict,
    ) -> dict:
        """``theta_bar = -(dF/dtheta)^T lam`` plus the direct terms, positive.

        The output map's explicit theta-dependence through keep(theta) under the variant, and the
        thermal exports': the objective's explicit theta-dependence through the export, not the
        residual's.

        Args:
            pulled: The sweep's cotangents, one per ``live`` entry.
            live: The theta entries that are live (not None).
            names: The theta entries' field names.
            cot_h_direct: The direct thickness cotangent, or None.
            cot_bed_direct: The direct bed cotangent, or None.
            thermal_direct: The thermal outputs' direct cotangents, by name.

        Returns:
            theta_bar, by name.
        """
        grads = {names[i]: -np.asarray(pulled[k]) for k, i in enumerate(live)}
        if cot_h_direct is not None and "thickness" in grads:
            grads["thickness"] = grads["thickness"] + np.asarray(cot_h_direct)
        if cot_bed_direct is not None and "bedTopography" in grads:
            grads["bedTopography"] = grads["bedTopography"] + np.asarray(cot_bed_direct)
        for name, v in thermal_direct.items():
            if name in grads:
                grads[name] = grads[name] + np.asarray(v)
        return grads

    @_serialised
    def adjoint(
        self,
        seed: "np.ndarray | jax.Array",
        wrt: tuple = ("thickness",),
        fields: dict[str, np.ndarray] | None = None,
        guess: tuple[np.ndarray, ...] | None = None,
        seed_cotangent: np.ndarray | None = None,
        thermal_cotangents: tuple | None = None,
    ) -> dict[str, np.ndarray]:
        """IFT adjoint at the linearization point ``fields``.

        IFT adjoint at the linearization point ``fields`` (None = the last solve's): re-converge
        there, then ``lam = J^{-T} (P A')^T seed`` on the retained (J, PC) and
        ``theta_bar = -(dF/dtheta)^T lam``.

        The adjoint is exact. ``J^-T`` costs one KSP solve against a preconditioner already built
        for the Newton step (PC setups: one per Newton solve and zero additional for the transpose),
        so truncating it would save almost nothing and degrade an exact gradient into an inexact
        one.

        ``thermal_cotangents`` are the cotangents of the three thermal outputs
        ``FOSolver.solve_thermal`` returns beside ``u_edge`` (``(u_layer_bar (n_layers,
        n_file_edges), heat_bar (n_cells, n_layers), basal_friction_flux_bar (n_cells,))``, in the
        backend's own layouts), and they ride the same transpose solve exactly as ``seed_cotangent``
        does: every one of those outputs is a function of ``(u*, theta)`` at the structure the
        forward found, so its pullback is a node-space cotangent (added to ``(P A')^T seed`` before
        the solve) plus a direct theta term (added to the sweep's result after it), and the adjoint
        is linear in its cotangent. See :meth:`_thermal_pullback`. This is the edge the MALI backend
        refuses as ``thermal_output_cotangents``.

        ``seed_cotangent`` is the cotangent of the solve's second output (``u*`` on the cell x
        interface channel), and it is added to ``(P A')^T seed`` before the transpose solve rather
        than costing one of its own, because the adjoint is linear in its cotangent. Its map to node
        space is the transpose of ``seed_from_nodes``'s scatter, i.e. ``seed_to_nodes``'s gather.
        This is the edge the MALI backend refuses as ``seed_output_cotangent``; here it is carried.

        One sweep yields every name in ``wrt`` at once: the cotangent contracts against lam before
        the parameters are reached, so the cost is independent of how many are requested. MALI's
        transpose solve is shared too (Albany ``ba5326221``: one adjoint run covers every registered
        parameter), but its Sacado path pays one Fad-typed ``DistParamDeriv`` fill per parameter,
        assembly-class work each.

        Args:
            seed: The cotangent of the depth-averaged edge velocity.
            wrt: The names differentiated.
            fields: The fields in MALI's names and units, or None for the last solve's.
            guess: The starting iterate per cell and interface, or None.
            seed_cotangent: The cotangent of the solve's seed output, or None.
            thermal_cotangents: The three thermal outputs' cotangents, or None.

        Returns:
            The gradient, by name.

        Raises:
            KeyError: If ``wrt`` names a parameter the backend does not declare.
        """
        from jaxmali.solver.fo.solve import keep_peak, phase_peak_close, phase_peak_open

        _t_adj0 = time.perf_counter()
        _pc0 = float(getattr(self.ctx, "pc_setup_total_s", 0.0))
        # The backward's memory partition: the forward's opt-in instrument on the five segments
        # below; `_pk` stays empty on the default path
        _pk: dict = {}
        _p = phase_peak_open()
        theta = self.theta(fields)
        unknown = [w for w in wrt if w not in self.capabilities.differentiable]
        if unknown:
            raise KeyError(
                f"undeclared wrt {unknown}: this backend differentiates "
                f"{sorted(self.capabilities.differentiable)}"
            )
        key = self.theta_key(theta)
        _memo_hit = self.lin is not None and key == self.lin_key
        # the memo branch: one definition for every operator
        lin = self.linearization_at(theta, key, guess)
        grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
        cell_m, sel, u_star = lin["cell_m"], lin["sel"], lin["u"]
        _t_out = time.perf_counter()
        keep_peak(_pk, "linearization", phase_peak_close(_p))
        _th0 = dict(getattr(self.ctx, "thermal_timings", {}) or {})
        # (P A')^T seed, the seed channel and the thermal exports' node-space part: the chain, one
        # definition with the fused backward step
        cot_nodes, thermal_direct, diss_bar_th, cot_h_direct, cot_bed_direct, _cseg = (
            self.cotangent_chain(seed, seed_cotangent, thermal_cotangents, lin, theta, key, pk=_pk)
        )
        _p = phase_peak_open()

        # Pass the same key the linearization memo uses, so J is assembled once
        # per state rather than once per adjoint (solve.py:499's guard).
        _t_lin = time.perf_counter()
        lam, lin_rel, _ksp, _passes = self._transpose_solve(
            cot_nodes, u_star, key, theta, "FO transpose solve"
        )
        self.last_adjoint_residual = lin_rel

        # -(dF/dtheta)^T lam over the traced state map, at the structure the forward found. One
        # sweep, every name, compiled once per structure rather than re-traced on every call.

        names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
        args = tuple(theta[n] for n in names)
        live = tuple(i for i, n in enumerate(names) if args[i] is not None)

        # State data is passed, not captured, and the key is structure-only. This is the forward's
        # own pattern: `solve.py` jits the residual with state data as arguments and `grid` closed
        # over. `cell_m` and `sel` are state-derived data; captured, jax would bake them in as
        # compile-time constants and a cached executable would carry the masks of whichever state
        # compiled it, while putting the state into the key would recompile per state. Passing them
        # gives one executable for every state.
        #
        # What stays captured, correctly: `grid` and `fg` are structure (connectivity, dirichlet
        # nodes, lateral sides), which `ctx_key` covers by construction. `sel.extension`'s index
        # arrays have state-dependent length; they reach the kernel padded to a state-independent
        # shape (`kernel_selection`), and `fem_geometry_columns`' one Python branch on them
        # (`if ext.target.size`) is a branch on shape, which stays static for a jit argument.
        #
        # Traced is not differentiated: these are integer/boolean arrays, and they are arguments to
        # the jitted wrapper, not to `jax.vjp`, whose argument list is only theta. The branch
        # structure is still held fixed at the linearization point exactly as
        # `FemGeometrySelection`'s docstring requires.
        lat_traced, lat_arg, gkey = self.sweep_lateral(grid, ffields, live)
        # ---- the sweep is the context's, and it is partitioned ------------------
        # The ramp's derivative lives in the closure or nowhere. The weights travel to the solve as
        # per-call values, but this sweep is what defines dF/dtheta: a weight entering as a captured
        # constant contributes no dF/dw * dw/dh term. On the variant path the element weight is
        # therefore recomputed from theta in-graph, via the same `_fo_elem_weight_of_thickness`
        # definition the construction consumes (one map, two callers, drift impossible), and so is
        # `lateral_weight`. `node_constraint` stays the host 0/1 boolean by design: a
        # scalar-multiple row has the same solution, so it carries no physics derivative.
        #
        # The call is on the context because the context owns the partition (it is what
        # `owned_elems` and `local_grid` are): each rank sweeps its own elements, as
        # `dissipation_elements` does, instead of rank 0 running `jax.vjp` over the full-domain
        # residual while the workers wait. `FOBackend` keeps what only it can know: the structure,
        # the masks and theta.
        #
        # The memo is the context's too: `parameter_sweep` keys the compiled sweep on
        # `(gkey, live, lateral_traced)` and drops it whenever the local grid is rebound.
        _t_sweep = time.perf_counter()
        keep_peak(_pk, "linear", phase_peak_close(_p))
        _p = phase_peak_open()
        _sw0 = dict(getattr(self.ctx, "sweep_timings", {}) or {})
        # The environment, once per context (`sweep_setup`): a pattern move builds a new context
        # and a fresh context re-sends by construction, while a lateral or constraint move rebinds
        # and needs none of this again.
        self.sweep_setup(fg)
        pulled = self._live_context().parameter_sweep(
            u_star,
            lam,
            cell_m,
            self.kernel_selection(sel),  # padded: a state-independent shape
            lat_arg,
            tuple(args[i] for i in live),
            live=live,
            names=names,
            lateral_traced=lat_traced,
            code_key=gkey,
            # The element dissipation's θ-pullback rides this traversal, with its sign flipped here:
            # the sweep returns (dF/dθ)ᵀλ and `grads` below negates it (θ̄ = −(dF/dθ)ᵀλ), while the
            # dissipation's term is a direct one (θ̄ += (∂diss/∂θ)ᵀ d̄), so the seed goes in as −d̄
            # and comes out with the right sign.
            diss_bar=None if diss_bar_th is None else -diss_bar_th,
        )
        keep_peak(_pk, "sweep", phase_peak_close(_p))
        # Where an adjoint's time goes, recorded: the segments partition the method's own wall, and
        # a report that is a partition is checked as one.
        self.last_adjoint_segments = {
            # the memo branch: 0 on a hit; the construct + the fill on a miss (a backward step's
            # full cost, not the post-linearization part)
            "linearization": _t_out - _t_adj0,
            "output_vjp": _cseg["output_vjp"],
            # the thermal exports' pullback: the partitioned dissipation transpose plus the head's
            # three cheap chains; 0.0 when none was asked. Net of the derivative fill, which is
            # reported beside it
            "thermal": _cseg["thermal"],
            # the derivative fill this call paid, 0.0 when the operator was already
            # keyed to this state — its own segment in all three operators
            "fill": _cseg["fill"],
            "linear": _t_sweep - _t_lin,
            "sweep": time.perf_counter() - _t_sweep,
            # The call index, so a consumer can tell a fresh split from the last one left behind:
            # `last_adjoint_segments` persists.
            "n": self.n_adjoints,
        }
        self.n_adjoints += 1
        self.adjoint_log.append(
            {
                **self._op_log_fields(_pc0),
                **self.last_adjoint_segments,
                "wall": time.perf_counter() - _t_adj0,
                # the transpose solve's Krylov record: a wall with no iteration count beside it
                # cannot be attributed
                "ksp": _ksp,
                "ksp_passes": _passes,
                "thermal_cotangents": thermal_cotangents is not None,
                "memo_hit": _memo_hit,
                "fused": False,
                # the sweep's and the thermal pullback's own (bcast/kernel/reduce)
                # deltas for this call, off the context's cumulative tickers
                "sweep_split": {
                    k: float(v) - float(_sw0.get(k, 0.0))
                    for k, v in (getattr(self.ctx, "sweep_timings", {}) or {}).items()
                },
                "thermal_split": {
                    k: float(v) - float(_th0.get(k, 0.0))
                    for k, v in (getattr(self.ctx, "thermal_timings", {}) or {}).items()
                },
                # The backward's memory readout: per segment, `[resident_at_entry_mb, own_peak_mb]`
                # with the mark reset, the forward's `phase_peak_mb` instrument on the five segments
                # above; empty unless `JAXMALI_FO_PHASE_PEAKS=1`, and the off path takes no syscall.
                "phase_peak_mb": {k: [float(v[0]), float(v[1])] for k, v in _pk.items()},
            }
        )
        grads = self._assemble_grads(
            pulled, live, names, cot_h_direct, cot_bed_direct, thermal_direct
        )
        return {name: grads[name] for name in wrt}

    def head_pullback(
        self,
        seed: "np.ndarray | jax.Array",
        cots: tuple | None,
        u_star: "np.ndarray",
        theta: dict,
        grid: "FOGrid",
        ffields: dict,
        fg: "FemGrid",
        keep: "np.ndarray",
        cell_m: "np.ndarray",
        sel: "FemGeometrySelection",
        state_pull: dict | None = None,
    ) -> tuple:
        """The head's node-space cotangent and direct θ-terms in one compiled kernel.

        ``(cot_nodes (n_nodes, 2), {theta name: direct cotangent}, diss_bar (n_elems,) or None)``.

        What it computes is exactly the default output pullback ``(P A')ᵀ seed`` and, when ``cots``
        (the thermal outputs' cotangents) are given, steps 1, 2, 4 and 5 of
        :meth:`_thermal_pullback` (the per-layer velocity map, the heat chain after the element
        kernel, the basal friction flux and the θ-state map at the fixed structure): the same five
        ``jax.vjp``s of the same forward functions at the same arguments. The one term it does not
        hold is the element kernel's u-part, which is partitioned and served
        (`dissipation_u_pullback`) and joins ``cot_nodes`` in the caller.

        Why one `jax.jit`: run eagerly on rank 0 these chains pay op-by-op dispatch at full-mesh
        size. State data is passed, never captured (u*, ``keep``, the nodal fields, the Dirichlet
        values, the cotangents), so one executable serves every state at a pattern; the structure
        (``fg``, ``grid``'s connectivity and constants, the static tables) is captured, and the memo
        is keyed on the pattern key (a front event rebinds the context without moving it, so a run
        compiles this once). And every argument's shape is state-independent: the extension
        selection's index arrays change length with the state, so step 5 (the theta-state map's vjp,
        which needs ``sel``, and is cheap) runs eagerly after the kernel. ``JAXMALI_HEAD_EAGER=1``
        selects the eager spelling of the whole chain (`_thermal_pullback`): the attribution toggle,
        never a run setting.

        Args:
            seed: The cotangent of the depth-averaged edge velocity.
            cots: The three thermal outputs' cotangents, or None.
            u_star: The root per node and component.
            theta: The differentiable inputs in MALI's names and units, template-filled.
            grid: The FO grid.
            ffields: The FO fields per node.
            fg: The FEM grid's structure.
            keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.
            cell_m: MALI's cell mask at the state.
            sel: The extension selection.
            state_pull: A per-call memo of the theta-state map's vjp, by ``live``, or None.

        Returns:
            ``(cot_nodes, direct, diss_bar)``.
        """
        from jaxmali.solver.fo.assembly import fo_state_fields

        names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
        live = tuple(n for n in names if theta.get(n) is not None)
        thermal = cots is not None
        dv = ffields.get("dirichlet_values")
        has_dv = dv is not None
        ff_names = tuple(sorted(k for k in ffields if k != "dirichlet_values"))
        keep_j = jnp.asarray(keep)
        key = (self.pat_key, live, thermal, has_dv, ff_names, str(keep_j.dtype))
        memo = getattr(self, "_head_kernel_memo", None)
        if memo is None or memo[0] != key:
            n_elems = int(np.asarray(grid.conn).shape[0])
            rho_ice = grid.rho_ice

            # Every argument has a state-independent shape, and that is the whole point: `sel` (the
            # extension selection, whose index arrays have a state-dependent length) would recompile
            # the kernel at every backward step. The theta-state map's vjp, which is what needs
            # `sel`, is cheap eager and stays outside, below.
            def kernel(
                u_j: "jax.Array",
                seed_j: "jax.Array",
                keep_: "jax.Array",
                ff_list: tuple,
                dv_: "jax.Array | None",
                ulay_bar: "jax.Array | None",
                heat_bar: "jax.Array | None",
                flux_bar: "jax.Array | None",
            ) -> tuple:
                _, pull_out = jax.vjp(lambda un: self.u_edge_from_nodes(un, fg, keep_), u_j)
                (cot,) = pull_out(seed_j)
                if not thermal:
                    return cot, None, None
                # 1. the per-layer velocity map
                _, pull_lay = jax.vjp(lambda un: self.u_layers_from_nodes(un, fg, keep_), u_j)
                (u_bar,) = pull_lay(ulay_bar)
                u_bar = u_bar + cot
                # 2. the heat chain after the element kernel
                _, pull_heat = jax.vjp(
                    lambda d: self._dissipation_to_heat(d, fg, rho_ice)[0], jnp.zeros(n_elems)
                )
                (diss_bar,) = pull_heat(heat_bar)
                # 4. the basal friction flux
                ffd = dict(zip(ff_names, ff_list))

                def flux_of(un: "jax.Array", ffd_: dict) -> "jax.Array":
                    f = dict(ffd_)
                    if dv_ is not None:
                        f["dirichlet_values"] = dv_
                    return self._basal_flux_cells(un, grid, f, fg)

                _, pull_flux = jax.vjp(flux_of, u_j, ffd)
                u_c, ff_c = pull_flux(flux_bar)
                u_bar = u_bar + u_c
                return u_bar, ff_c, diss_bar

            memo = (key, jax.jit(kernel))
            self._head_kernel_memo = memo
        ulay_bar: "jax.Array | None" = None
        heat_bar: "jax.Array | None" = None
        flux_bar: "jax.Array | None" = None
        if cots is not None:
            ulay_bar, heat_bar, flux_bar = (jnp.asarray(c, dtype=jnp.float64) for c in cots)
        cot_nodes, ff_c, diss_bar = memo[1](
            jnp.asarray(u_star, dtype=jnp.float64),
            jnp.asarray(seed, dtype=jnp.float64),
            keep_j,
            [jnp.asarray(ffields[k]) for k in ff_names],
            None if dv is None else jnp.asarray(dv),
            ulay_bar,
            heat_bar,
            flux_bar,
        )
        cot_nodes = jax.block_until_ready(cot_nodes)
        if not thermal:
            return cot_nodes, {}, None
        # 5. the theta-state map at the fixed structure, for the flux's cotangents —
        # eager, exactly as `_thermal_pullback` runs it: `sel` changes shape with the
        # state, and the map is 8 + 7 ms
        static = self.static

        def state_of(*args: "jax.Array") -> tuple:
            full = dict(zip(live, args))
            ff, coords = fo_state_fields(
                static,
                fg,
                cell_m,
                thickness=full["thickness"],
                bed_topography=full["bedTopography"],
                mu_friction=full["muFriction"],
                temperature=full.get("temperature"),
                stiffness_factor=full.get("stiffnessFactor"),
                selection=sel,
            )
            ff = dict(ff)
            ff.pop("dirichlet_values", None)
            return ff, coords

        # One pullback a backward step: the fused step calls this twice at one state (the primal
        # chain and the cotangent's tangent), and `state_pull`, a dict local to that call, carries
        # the first linearization to the second. One pullback on two cotangents is the same bits as
        # two fresh ones; its residuals die with the call
        if state_pull is not None and live in state_pull:
            (ff_p, coords_p), pull_state = state_pull[live]
        else:
            prim = tuple(jnp.asarray(theta[n], dtype=jnp.float64) for n in live)
            (ff_p, coords_p), pull_state = jax.vjp(state_of, *prim)
            if state_pull is not None:
                state_pull[live] = ((ff_p, coords_p), pull_state)
        ff_bar = {k: (ff_c[k] if k in ff_c else jnp.zeros_like(v)) for k, v in ff_p.items()}
        theta_bars = pull_state((ff_bar, jnp.zeros_like(coords_p)))
        return (
            cot_nodes,
            {n: np.asarray(t) for n, t in zip(live, theta_bars)},
            np.asarray(diss_bar, dtype=np.float64),
        )

    def pull_out_tangent(
        self,
        u_j: "jax.Array",
        du_j: "jax.Array",
        seed_j: "jax.Array",
        keep: "np.ndarray",
        fg: "FemGrid",
    ) -> "jax.Array":
        """The tangent of the output map's pullback.

        ``d/deps[(P A')^T seed]`` along ``du``: :func:`pull_out_of`'s tangent, the output map's
        half of the HVP's ``dlam`` right-hand side, compiled once a pattern, ``fg`` captured and the
        state passed as :meth:`head_pullback` does.

        The map is linear in u, so the tangent is JAX's symbolic zero, instantiated: the eager
        spelling evaluates the output map and its pullback, discards both, and returns +0.0 at the
        cost of op-by-op dispatch at full-mesh size. Compiled, the dead code goes and the zero is
        the same bits (its dead-code-eliminated jaxpr reads none of its inputs). A u-dependent
        convention would differentiate here, compiled. The eager spelling is
        `JAXMALI_HEAD_EAGER=1`'s and the replaced backward shape's (`separate`).

        Args:
            u_j: The velocity per node.
            du_j: Its direction.
            seed_j: The cotangent of the depth-averaged edge velocity.
            keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.
            fg: The FEM grid's structure.

        Returns:
            The tangent.
        """
        keep_j = jnp.asarray(keep)
        key = (self.pat_key, str(keep_j.dtype))
        memo = getattr(self, "pull_out_tangent_memo", None)
        if memo is None or memo[0] != key:

            def kernel(
                u_: "jax.Array", du_: "jax.Array", seed_: "jax.Array", keep_: "jax.Array"
            ) -> "jax.Array":
                return jax.jvp(lambda un: pull_out_of(self, un, fg, keep_, seed_), (u_,), (du_,))[1]

            memo = (key, jax.jit(kernel))
            self.pull_out_tangent_memo = memo
        return memo[1](u_j, du_j, seed_j, keep_j)

    def _thermal_pullback(
        self,
        cots: tuple,
        u_star: "np.ndarray",
        theta: dict,
        grid: "FOGrid",
        ffields: dict,
        fg: "FemGrid",
        keep: "np.ndarray",
        cell_m: "np.ndarray",
        sel: "FemGeometrySelection",
    ) -> tuple:
        """The pullback of ``solve_thermal``'s three thermal outputs at the linearization point.

        ``(u_bar (n_nodes, 2), {theta name: direct cotangent}, diss_bar (n_elems,))``.

        The chain, transposed term by term, and where each term runs:

        1. ``u_layer = u_layers_from_nodes(u*, fg, keep)``: linear in ``u*``; ``jax.vjp`` on the
           head (one scatter and one projection).
        2. ``heat = _dissipation_to_heat(diss_el)``: linear in the element dissipation; its
           transpose on the head gives ``diss_bar`` per element.
        3. ``diss_el = fo_dissipation_elements(u*, grid, ffields, coords)``: the one expensive term.
           Its transpose lands on the slots the adjoint's sweep seeds from ``λ`` (``μ̄``, ``ε̄²``,
           ``q̄meas``, per element per QP) and everything below them is the sweep's own step 6,
           linear in the slots, so its θ-part rides the sweep (`parameter_sweep(diss_bar=)`, a
           vector add before step 6) and only its u-part runs here, as a contraction over the
           retained state on the elements each rank owns
           (:meth:`FOSolveContext.dissipation_u_pullback`), add-reduced: one ``(n_nodes, 2)`` array
           for the transpose's right-hand side. It needs ``S``, so the caller has run
           `ensure_derivative_fill` first.
        4. ``flux = _basal_flux_cells(u*, grid, ffields, fg)``: nodal, cheap; ``jax.vjp`` on the
           head.
        5. ``(ffields, coords) = fo_state_fields(theta)`` at the fixed structure: the map the
           sweep's own kernel transposes (`theta_state`); ``jax.vjp`` on the head turns the basal
           flux's field cotangents into theta's (the dissipation's arrive through the sweep with
           everything else).

        The node-space parts of 1, 3 and 4 are summed and returned for the transpose solve's
        right-hand side; the theta part of 5 is the direct term; ``diss_bar`` is handed on to the
        sweep. Nothing here is a new physics definition: every function transposed is the forward's
        own, called at the forward's own arguments.

        Args:
            cots: The three thermal outputs' cotangents.
            u_star: The root per node and component.
            theta: The differentiable inputs in MALI's names and units, template-filled.
            grid: The FO grid.
            ffields: The FO fields per node.
            fg: The FEM grid's structure.
            keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.
            cell_m: MALI's cell mask at the state.
            sel: The extension selection.

        Returns:
            ``(u_bar, direct, diss_bar)``.
        """
        ulay_bar, heat_bar, flux_bar = cots
        u_j = jnp.asarray(u_star, dtype=jnp.float64)
        n_elems = int(np.asarray(grid.conn).shape[0])
        # 1. the per-layer velocity map
        _, pull_lay = jax.vjp(lambda un: self.u_layers_from_nodes(un, fg, keep), u_j)
        (u_bar,) = pull_lay(jnp.asarray(ulay_bar, dtype=jnp.float64))
        # 2. the heat chain after the element kernel
        _, pull_heat = jax.vjp(
            lambda d: self._dissipation_to_heat(d, fg, grid.rho_ice)[0], jnp.zeros(n_elems)
        )
        (diss_bar,) = pull_heat(jnp.asarray(heat_bar, dtype=jnp.float64))
        diss_bar = np.asarray(diss_bar, dtype=np.float64)
        # 3. the element kernel's u-part — partitioned, over S, add-reduced
        u_b = self._live_context().dissipation_u_pullback(
            u_star, diss_bar, grid, ffields, coords=None
        )
        u_bar = u_bar + jnp.asarray(u_b)
        # 4. the basal friction flux, and 5. the theta-state map at the fixed structure, for
        # the flux's cotangents
        names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
        live = tuple(n for n in names if theta.get(n) is not None)
        state_of, flux_of = self._thermal_head_closures(grid, ffields, fg, cell_m, sel, live)
        ff_nodal = {k: jnp.asarray(v) for k, v in ffields.items() if k != "dirichlet_values"}
        _, pull_flux = jax.vjp(flux_of, u_j, ff_nodal)
        u_c, ff_c = pull_flux(jnp.asarray(flux_bar, dtype=jnp.float64))
        u_bar = u_bar + u_c
        prim = tuple(jnp.asarray(theta[n], dtype=jnp.float64) for n in live)
        (ff_p, coords_p), pull_state = jax.vjp(state_of, *prim)
        ff_bar = {k: (ff_c[k] if k in ff_c else jnp.zeros_like(v)) for k, v in ff_p.items()}
        theta_bars = pull_state((ff_bar, jnp.zeros_like(coords_p)))
        return (
            np.asarray(u_bar),
            {n: np.asarray(t) for n, t in zip(live, theta_bars)},
            diss_bar,
        )

    def _thermal_head_closures(
        self,
        grid: "FOGrid",
        ffields: dict,
        fg: "FemGrid",
        cell_m: "np.ndarray",
        sel: "FemGeometrySelection",
        live: tuple,
    ) -> "tuple[Callable, Callable]":
        """The two head chains the thermal tangent and its second derivative need.

        ``(state_of, flux_of)``.

        They are steps 4 and 5 of :meth:`_thermal_pullback`: ``state_of`` is the theta ->
        (nodal fields, coords) map at the fixed structure, and ``flux_of`` is the basal friction
        flux as a function of ``(u*, those fields)``. The pullback, the tangent and its second
        derivative all differentiate these two.

        ``dirichlet_values`` are prescribed inputs: popped from ``state_of``'s output (a vjp/jvp
        must not claim a gradient the template does not have) and carried into ``flux_of`` as a
        constant.

        Args:
            grid: The FO grid.
            ffields: The FO fields per node.
            fg: The FEM grid's structure.
            cell_m: MALI's cell mask at the state.
            sel: The extension selection.
            live: The theta entries that are live (not None).

        Returns:
            ``(state_of, flux_of)``.
        """
        from jaxmali.solver.fo.assembly import fo_state_fields

        dv = ffields.get("dirichlet_values")

        def state_of(*args: "jax.Array") -> tuple:
            full = dict(zip(live, args))
            ff, coords = fo_state_fields(
                self.static,
                fg,
                cell_m,
                thickness=full["thickness"],
                bed_topography=full["bedTopography"],
                mu_friction=full["muFriction"],
                temperature=full.get("temperature"),
                stiffness_factor=full.get("stiffnessFactor"),
                selection=sel,
            )
            ff = dict(ff)
            ff.pop("dirichlet_values", None)
            return ff, coords

        def flux_of(un: "jax.Array", ffd: dict) -> "jax.Array":
            f = dict(ffd)
            if dv is not None:
                f["dirichlet_values"] = dv
            return self._basal_flux_cells(un, grid, f, fg)

        return state_of, flux_of

    def _thermal_tangent(
        self,
        du_nodes: "np.ndarray",
        dtheta: dict,
        u_star: "np.ndarray",
        theta: dict,
        grid: "FOGrid",
        ffields: dict,
        fg: "FemGrid",
        keep: "np.ndarray",
        cell_m: "np.ndarray",
        sel: "FemGeometrySelection",
        *,
        sweep_kw: dict,
    ) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
        """The mirror of :meth:`_thermal_pullback`, one function and one traversal.

        The tangents of ``solve_thermal``'s three thermal outputs along ``(du, dtheta)`` at the
        linearization point:
        ``(du_layer (n_layers, n_file_edges), dheat (n_cells, n_layers), dflux (n_cells,))``.

        The shape is the pullback's, deliberately. That method takes all four cotangents at once and
        rides one transpose solve, because the adjoint is linear in its cotangent and the four
        superpose; decomposing it per channel would multiply the work. So this is not four tangents:
        :meth:`tangent` has already made one tangent solve ``J du = -(dF/dtheta) dtheta`` on the
        retained (J, PC), and every channel is carried off that single ``du``.

        The chain, term by term, mirroring the pullback's own numbering:

        * Term 1: ``u_layer = u_layers_from_nodes(u*, fg, keep)`` is linear in ``u*`` and, at a
          fixed structure, independent of theta, so its tangent is the map applied to ``du``, and
          nothing is differentiated. (Its second derivative is therefore exactly zero, which
          :meth:`thermal_head_second_order` uses.)
        * Terms 2 and 3: ``heat`` is ``_dissipation_to_heat(diss_el)``, linear in the element
          dissipation, applied to the element dissipation's own tangent: the one expensive term, and
          the one that is partitioned (:meth:`FOSolveContext.dissipation_tangent`, the forward twin
          of ``fo_dissipation_u_cotangent`` over the same retained ``S`` and geometry table,
          insert-gathered). Forward mode has no sweep to ride, so that one call carries the u-part
          and the theta-part together.
        * Terms 4 and 5: ``flux``, one ``jax.jvp`` over the head's flux chain, with the nodal
          fields' own tangent from the theta-state map's jvp.

        Nothing here is a new physics definition: every function differentiated is the forward's
        own, at the forward's own arguments.

        Args:
            du_nodes: The velocity's direction per node and component.
            dtheta: The direction in theta, by name.
            u_star: The root per node and component.
            theta: The differentiable inputs in MALI's names and units, template-filled.
            grid: The FO grid.
            ffields: The FO fields per node.
            fg: The FEM grid's structure.
            keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.
            cell_m: MALI's cell mask at the state.
            sel: The extension selection.
            sweep_kw: The sweep's selection, lateral argument and primals.

        Returns:
            ``(du_layer, dheat, dflux)``.
        """
        u_j = jnp.asarray(u_star, dtype=jnp.float64)
        du_j = jnp.asarray(du_nodes, dtype=jnp.float64)
        names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
        live = tuple(n for n in names if theta.get(n) is not None)
        state_of, flux_of = self._thermal_head_closures(grid, ffields, fg, cell_m, sel, live)
        # 1. the per-layer velocity map — linear in u*, theta-free
        du_lay = self.u_layers_from_nodes(du_j, fg, keep)
        # 5. the theta-state map's jvp at the fixed structure
        prim = tuple(jnp.asarray(theta[n], dtype=jnp.float64) for n in live)
        tang = tuple(
            jnp.asarray(dtheta.get(n, np.zeros_like(theta[n])), dtype=jnp.float64) for n in live
        )
        _, (dff, _dcoords) = jax.jvp(state_of, prim, tang)
        # 3. the element dissipation's tangent: partitioned, insert-gathered
        d_diss = self._live_context().dissipation_tangent(
            u_star,
            np.asarray(du_nodes),
            cell_m,
            sweep_kw["sel_k"],
            sweep_kw["lat_arg"],
            sweep_kw["primals"],
            sweep_kw["tangents"],
            live=sweep_kw["live"],
            names=sweep_kw["names"],
            lateral_traced=sweep_kw["lateral_traced"],
            code_key=sweep_kw["code_key"],
        )
        # 2. the heat chain after the element kernel — linear in the element dissipation
        d_heat = self._dissipation_to_heat(jnp.asarray(d_diss), fg, grid.rho_ice)[0]
        # 4. the basal friction flux
        ff_nodal = {k: jnp.asarray(v) for k, v in ffields.items() if k != "dirichlet_values"}
        dff_nodal = {
            k: (jnp.asarray(dff[k], dtype=jnp.float64) if k in dff else jnp.zeros_like(v))
            for k, v in ff_nodal.items()
        }
        _, d_flux = jax.jvp(flux_of, (u_j, ff_nodal), (du_j, dff_nodal))
        return np.asarray(du_lay), np.asarray(d_heat), np.asarray(d_flux)

    def thermal_head_second_order(
        self,
        cots: tuple,
        u_star: "np.ndarray",
        du_nodes: "np.ndarray",
        dtheta: dict,
        theta: dict,
        grid: "FOGrid",
        ffields: dict,
        fg: "FemGrid",
        keep: "np.ndarray",
        cell_m: "np.ndarray",
        sel: "FemGeometrySelection",
        *,
        eager: bool = False,
    ) -> "tuple[np.ndarray, dict]":
        """The head half of the thermal pullback's second derivative.

        ``d/deps[grad Phi_head]`` along ``(du, dtheta)``: the head half of the thermal pullback's
        second derivative, returned as ``(u_bar_dot (n_nodes, 2), {theta name: theta_bar_dot})``.

        ``Phi_head = <u_layer_bar, u_layer(u)> + <flux_bar, flux(u, fields(theta))>`` is the scalar
        whose gradient is steps 1, 4 and 5 of :meth:`_thermal_pullback`, so one jvp of its gradient
        carries every second-order term those steps own, the theta-state map's own curvature
        included, which a split into "the field cotangent moved" and "the map moved" would have to
        carry as two chains.

        The first term is not differentiated: it is linear in u and theta-free
        (:meth:`_thermal_tangent`'s term 1), so its gradient is a constant and its part of the jvp
        is JAX's symbolic zero (the outputs with and without it are the same bits, and its
        dead-code-eliminated jaxpr reads no input). ``eager=True`` (``JAXMALI_HEAD_EAGER=1``, the
        replaced backward shape) keeps the whole ``Phi_head``.

        The element dissipation's half is not here: it is a sum over elements, it is the expensive
        one, and it is partitioned (:meth:`FOSolveContext.dissipation_second_order`). The two halves
        add, exactly as their first-order counterparts do.

        Cheap by construction (the flux is nodal on the basal nodes and the state map is cheap), so
        it runs eagerly on the head, where the first-order chains it differentiates already run.

        Args:
            cots: The three thermal outputs' cotangents.
            u_star: The root per node and component.
            du_nodes: The velocity's direction per node and component.
            dtheta: The direction in theta, by name.
            theta: The differentiable inputs in MALI's names and units, template-filled.
            grid: The FO grid.
            ffields: The FO fields per node.
            fg: The FEM grid's structure.
            keep: The terminal edge factor: MALI's boolean keep-mask, or the variant's fraction.
            cell_m: MALI's cell mask at the state.
            sel: The extension selection.
            eager: Whether the head's eager spelling runs in place of the compiled one.

        Returns:
            ``(u_bar_dot, theta_bar_dot)``.
        """
        ulay_bar, _heat_bar, flux_bar = cots
        names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
        live = tuple(n for n in names if theta.get(n) is not None)
        state_of, flux_of = self._thermal_head_closures(grid, ffields, fg, cell_m, sel, live)
        ulay_bar_j = jnp.asarray(ulay_bar, dtype=jnp.float64)
        flux_bar_j = jnp.asarray(flux_bar, dtype=jnp.float64)
        ff_keys = tuple(k for k in ffields if k != "dirichlet_values")

        def phi(u_: "jax.Array", *args: "jax.Array") -> "jax.Array":
            ff, _coords = state_of(*args)
            ffd = {k: (ff[k] if k in ff else jnp.asarray(ffields[k])) for k in ff_keys}
            if not eager:
                return jnp.vdot(flux_bar_j, flux_of(u_, ffd))
            return jnp.vdot(ulay_bar_j, self.u_layers_from_nodes(u_, fg, keep)) + jnp.vdot(
                flux_bar_j, flux_of(u_, ffd)
            )

        n = 1 + len(live)
        prim = (jnp.asarray(u_star, dtype=jnp.float64),) + tuple(
            jnp.asarray(theta[nm], dtype=jnp.float64) for nm in live
        )
        tang = (jnp.asarray(du_nodes, dtype=jnp.float64),) + tuple(
            jnp.asarray(dtheta.get(nm, np.zeros_like(theta[nm])), dtype=jnp.float64) for nm in live
        )
        dots = jax.jvp(jax.grad(phi, argnums=tuple(range(n))), prim, tang)[1]
        return np.asarray(dots[0]), {nm: np.asarray(d) for nm, d in zip(live, dots[1:])}

    def sweep_primal_walls(
        self, fields: dict[str, np.ndarray] | None = None, *, repeats: int = 3
    ) -> np.ndarray:
        """The cost model's denominator.

        The theta-residual primal on each rank's owned elements at the memoized linearization point
        (the closure the sweep differentiates, undifferentiated), as one ``(size,)`` array of warm
        walls, rank r in slot r. 0 solves; a memo miss here is an error rather than a rebuild,
        because the number is only meaningful beside an adjoint taken at the same point.

        Args:
            fields: The fields in MALI's names and units, or None for the last solve's.
            repeats: The timed repeats.

        Returns:
            Each rank's warm wall [s].

        Raises:
            RuntimeError: If there is no memoized linearization at this state.
        """
        theta = self.theta(fields)
        key = self.theta_key(theta)
        if self.lin is None or key != self.lin_key:
            raise RuntimeError(
                "sweep_primal_walls: no memoized linearization at this state — take the "
                "adjoint first, so the primal is timed where the sweep ran"
            )
        lin = self.lin
        grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
        cell_m, sel, u_star = lin["cell_m"], lin["sel"], lin["u"]
        names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
        args = tuple(theta[n] for n in names)
        live = tuple(i for i, n in enumerate(names) if args[i] is not None)
        lat_traced, lat_arg, gkey = self.sweep_lateral(grid, ffields, live)
        self.sweep_setup(fg)
        return self._live_context().sweep_primal_walls(
            u_star,
            cell_m,
            self.kernel_selection(sel),
            lat_arg,
            tuple(args[i] for i in live),
            live=live,
            names=names,
            lateral_traced=lat_traced,
            code_key=gkey,
            repeats=repeats,
        )

    @_serialised
    def tangent(
        self,
        dtheta: dict[str, np.ndarray],
        fields: dict[str, np.ndarray] | None = None,
        guess: tuple[np.ndarray, ...] | None = None,
        thermal: bool = False,
    ) -> np.ndarray:
        """The tangent-linear velocity along a parameter direction.

        The tangent-linear: ``du/dtheta . dtheta`` in the output space, forward mode, on the
        retained (J, PC).

        ``thermal=True`` additionally carries the tangents of the three thermal outputs
        `FOSolver.solve_thermal` returns beside ``u_edge`` and leaves them on
        :attr:`last_tangent_thermal`, a side channel for the same reason :attr:`last_tangent_seed`
        is one. It is the mirror of :meth:`_thermal_pullback`: all four channels come off the one
        ``du`` this method already solved for, so it adds one partitioned element traversal and no
        second linear solve. Default False, and on that path this method is the one every banked
        tangent was taken with.

        The IFT read forwards. ``F(u*, theta) = 0`` gives ``J du = -(dF/dtheta) dtheta``, so one
        ``KSPSolve`` on the operator the forward already built, and ``(dF/dtheta) dtheta`` by one
        ``jax.jvp`` over the same traced state map the adjoint's sweep differentiates, not a second
        definition of it. Then the output convention's own jvp carries ``du`` to the protocol edge
        space.

        Why this shares everything with :meth:`adjoint`: same theta-keyed linearization memo (so no
        forward stage and no re-assembly at an unchanged state), same structure, same operator. Only
        the direction of the linear solve and the mode of the AD differ, so PC setups stay one per
        Newton solve and zero additional for the transpose and the tangent-linear, by the same guard
        rather than by a second mechanism.

        Args:
            dtheta: The direction in theta, by name.
            fields: The fields in MALI's names and units, or None for the last solve's.
            guess: The starting iterate per cell and interface, or None.
            thermal: Whether the three thermal outputs' tangents are returned too.

        Returns:
            The velocity's tangent, with the thermal tangents when asked.

        Raises:
            KeyError: If the direction names a parameter the backend does not declare.
            RuntimeError: If the tangent solve diverges.
        """
        _t_tan0 = time.perf_counter()
        _pc0 = float(getattr(self.ctx, "pc_setup_total_s", 0.0))
        theta = self.theta(fields)
        key = self.theta_key(theta)
        _tan_memo_hit = self.lin is not None and key == self.lin_key
        # the memo branch, one definition for every operator; the forward sweep retains its fills
        # for the backward step
        lin = self.linearization_at(theta, key, guess, retain=True)
        # ...and its root for a repeat walk at this control: the same direction the J store takes; a
        # forward sweep retains, nothing else does
        self.retain_solution(key, lin)
        grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
        keep, cell_m, sel = lin["keep"], lin["cell_m"], lin["sel"]
        uphill, u_star = lin["uphill"], lin["u"]

        names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
        unknown = [k for k in dtheta if k not in self.capabilities.differentiable]
        if unknown:
            raise KeyError(
                f"undeclared tangent direction {unknown}: this backend differentiates "
                f"{sorted(self.capabilities.differentiable)}"
            )
        live = tuple(i for i, n in enumerate(names) if theta[n] is not None)

        # The jvp is the context's, partitioned: it runs on each rank's owned elements and the node
        # vector is add-reduced, the same linearity argument as the vjp's, one mode over.
        primals = tuple(jnp.asarray(theta[names[i]]) for i in live)
        tangents = tuple(
            jnp.asarray(dtheta.get(names[i], np.zeros_like(theta[names[i]])), dtype=jnp.float64)
            for i in live
        )
        _t_jvp = time.perf_counter()
        # One convention for the four derivative kernels: the tangent takes the adjoint's lateral
        # tuple and key (`sweep_lateral`): the traced-lateral path, padded by the context, keyed on
        # the pattern, so its closure bakes no state's weights and re-traces at no rebind.
        lat_traced, lat_arg, gkey = self.sweep_lateral(grid, ffields, live)
        self.sweep_setup(fg)
        # the tangent contracts over the fill's S: the fill is asked for first (a key match at a
        # memo miss, where the adopt filled; the tangent solve's own refill done early at a hit).
        # Its own segment, so `jvp` is a traversal alone and comparable with the adjoint's `sweep`.
        _t_fill = time.perf_counter()
        self._live_context().ensure_derivative_fill(u_star, key, retain=True)
        _fill_s = time.perf_counter() - _t_fill
        dF = self._live_context().parameter_tangent(
            u_star,
            cell_m,
            self.kernel_selection(sel),
            lat_arg,
            primals,
            tangents,
            live=live,
            names=names,
            lateral_traced=lat_traced,
            code_key=gkey,
        )
        _t_lin = time.perf_counter()
        du, lin_rel, reason = self._live_context().tangent_solve(
            -np.asarray(dF), u_star, state_key=key
        )
        self.last_tangent_residual = lin_rel
        if reason <= 0:
            raise RuntimeError(f"FO tangent solve diverged: KSP reason {reason}")
        # The tangent solution is retained for the HVP: a Gauss-Newton-plus-HVP operator calls `hvp`
        # along this direction, and `hvp`'s stage 1 is this `du`, a tangent kernel and a Krylov
        # solve to recompute. Keyed on the linearization and the direction's bytes;
        # `hvp(reuse_tangent=True)` consumes it and recomputes on any other direction or state.
        self.stash_tangent(key, self._direction_digest(dtheta, names, theta), du, lin_rel)
        _t_out = time.perf_counter()

        # P A' applied to du, by the jvp of the same output map the adjoint
        # transposes — one closure, both directions. Under the variant the jvp
        # also carries d(keep)/dtheta's chain (the edge ramp's own derivative).
        y_of, keep_traced = self.output_closure(fg, keep, uphill)
        h_t = jnp.asarray(theta["thickness"], dtype=jnp.float64)
        b_t = jnp.asarray(theta["bedTopography"], dtype=jnp.float64)
        dh_t = jnp.asarray(
            dtheta.get("thickness", np.zeros_like(theta["thickness"])), dtype=jnp.float64
        )
        db_t = jnp.asarray(
            dtheta.get("bedTopography", np.zeros_like(theta["bedTopography"])),
            dtype=jnp.float64,
        )
        # Local, as every read of `solve` in this file is: importing `head` does not import the
        # PETSc-side module (`jaxmali.solver.fo.solve` is absent from `sys.modules` after
        # `import head`), and a module-level import here would be the first to change that.
        from jaxmali.solver.fo.solve import output_pushforward

        if keep_traced:
            _, du_edge = jax.jvp(
                y_of,
                (jnp.asarray(u_star), h_t, b_t),
                (jnp.asarray(du), dh_t, db_t),
            )
        elif output_pushforward() == "jvp":
            # The replaced spelling (selectable: `fo_output_pushforward = jvp`): `jax.jvp` computes
            # the primal `y_of(u*)` and discards it
            _, du_edge = jax.jvp(lambda un: y_of(un), (jnp.asarray(u_star),), (jnp.asarray(du),))
        else:
            # The map applied to `du` is its jvp on the default path: with `keep` a constant the
            # output map is linear in `u` (a scatter, `P`, the depth average, a `where`), so
            # `jax.jvp` here would compute the primal `y_of(u*)` and discard it. Bitwise; gated by
            # `test_the_output_map_is_LINEAR_on_the_default_path_…` (the jvp against the direct
            # application, bitwise, the traced-keep variant as the negative control). The variant
            # above keeps its `jax.jvp`: there the map is jointly nonlinear.
            du_edge = y_of(jnp.asarray(du))
        # Which branch this call took, recorded: `keep_traced` is evaluated per call and a scan
        # walks many states, so a row asserts the branch across a transient rather than assuming it
        # from one state
        self.tangent_branches.append(
            "traced" if keep_traced else ("jvp" if output_pushforward() == "jvp" else "apply")
        )
        out = np.asarray(du_edge)
        # The second output's tangent, and it is free: `seed_from_nodes` is a pure scatter, linear
        # in the node vector, so its jvp is itself applied to `du`. This is the forward-mode partner
        # of the adjoint's `seed_cotangent`, which gathers through the same index pair
        # (`seed_index`, kept as one function so the two directions cannot drift), and a
        # Gauss-Newton Hessian-vector product needs exactly it: `J^T W J v` is `tangent(v)` ->
        # weight in observation space -> `adjoint(seed_cotangent=…)`, where the observation space is
        # surface (u, v) at cells.
        self.last_tangent_seed = self.seed_from_nodes(np.asarray(du), fg)
        # The three thermal outputs' tangents, off the same `du`: one partitioned element traversal
        # and the head's two cheap chains, at the same frozen structure `_thermal_pullback`
        # transposes. `None` on the default path.
        _t_th = time.perf_counter()
        self.last_tangent_thermal = None
        if thermal:
            self.last_tangent_thermal = self._thermal_tangent(
                np.asarray(du),
                dtheta,
                u_star,
                theta,
                grid,
                ffields,
                fg,
                keep,
                cell_m,
                sel,
                sweep_kw=dict(
                    sel_k=self.kernel_selection(sel),
                    lat_arg=lat_arg,
                    primals=primals,
                    tangents=tangents,
                    live=live,
                    names=names,
                    lateral_traced=lat_traced,
                    code_key=gkey,
                ),
            )
        _thermal_tangent_s = time.perf_counter() - _t_th
        # Where a tangent's wall goes: the adjoint's split, forward mode. `linearization` is the
        # adjoint's own first segment (0 on a memo hit, the construct + the fill on a miss), and
        # without it these four do not partition the call's wall, the property a per-operator figure
        # needs before it can be read against the adjoint's.
        self.last_tangent_segments = {
            "linearization": _t_jvp - _t_tan0,
            # net of the derivative fill: `jvp` is the traversal, which is what makes it comparable
            # with the adjoint's `sweep`
            "jvp": _t_lin - _t_jvp - _fill_s,
            "fill": _fill_s,
            "linear": _t_out - _t_lin,
            "output_jvp": time.perf_counter() - _t_out - _thermal_tangent_s,
            # the three thermal outputs' tangents; 0.0 when none was asked
            "thermal": _thermal_tangent_s,
            "n": self.n_tangents,
        }
        self.n_tangents += 1
        self.tangent_log.append(
            {
                **self._op_log_fields(_pc0),
                **self.last_tangent_segments,
                "wall": time.perf_counter() - _t_tan0,
                "thermal_outputs": bool(thermal),
                "memo_hit": _tan_memo_hit,
            }
        )
        return out

    @staticmethod
    def _direction_digest(d: dict, names: tuple, theta: dict) -> bytes:
        """Identity of a tangent direction on the declared parameters.

        A missing name is a zero direction, exactly as `tangent` and `hvp` read it.

        Args:
            d: The direction.
            names: The theta entries' field names.
            theta: The differentiable inputs in MALI's names and units, template-filled.

        Returns:
            The identity.
        """
        h = hashlib.sha256()
        for n in names:
            h.update(n.encode())
            h.update(
                np.ascontiguousarray(d.get(n, np.zeros_like(theta[n])), dtype=np.float64).tobytes()
            )
        return h.digest()

    @_serialised
    def hvp(
        self,
        seed: "np.ndarray | jax.Array",
        v: dict[str, np.ndarray],
        wrt: tuple = ("thickness",),
        fields: dict[str, np.ndarray] | None = None,
        guess: tuple[np.ndarray, ...] | None = None,
        seed_cotangent: np.ndarray | None = None,
        reuse_tangent: bool = False,
        thermal_cotangents: tuple | None = None,
        seed_dot: np.ndarray | None = None,
        seed_cotangent_dot: np.ndarray | None = None,
        thermal_cotangents_dot: tuple | None = None,
    ) -> dict[str, np.ndarray]:
        """Hessian-vector product of the reduced objective, forward-over-reverse.

        ``thermal_cotangents`` are the cotangents of the three thermal outputs, in :meth:`adjoint`'s
        own layouts: this is the directional derivative of the adjoint that carries them, so their
        second derivatives join each of the three places their first derivatives join: (i) the
        node-space part in the first transpose's right-hand side, by calling
        :meth:`_thermal_pullback` exactly as :meth:`adjoint` does, so ``lam`` here is the adjoint's;
        (ii) its eps-derivative along ``(du, v)`` in the second transpose's, beside
        ``d/deps[(P A')^T seed]``; (iii) the direct theta terms' eps-derivative in the result,
        beside stage 3. ``None`` (the default) reaches none of it.

        The split is the first order's, including the superposition. At first order the element
        dissipation's theta-pullback rides the adjoint's sweep (``parameter_sweep(diss_bar=)``)
        because it lands on the slots that sweep already seeds. At second order it rides the same
        residual traversal for the same reason (``hvp_stage(…, diss_bar=)``), so it costs no walk of
        its own, at every spelling that goes through ``_retained_cotangent_block``. What stays here
        is the head half (:meth:`thermal_head_second_order`): the per-layer velocity map, the basal
        friction flux and the theta-state map's own curvature, all nodal and cheap.

        The heat chain after the element kernel is linear with structure-only coefficients, so
        ``diss_bar`` is a constant of the linearization, which is what lets one seed carry the whole
        element half in both channels.

        ``reuse_tangent=True`` takes stage 1's ``du`` from the solution :meth:`tangent` retained for
        this linearization and this direction, and recomputes it otherwise: a Gauss-Newton-plus-HVP
        operator calls the two back to back on one direction. Opt-in, so a caller timing the whole
        operator keeps measuring it.

        For ``J(theta) = <seed, u*(theta)>`` with ``F(u*, theta) = 0``, the reduced gradient is
        ``g = -(dF/dtheta)^T lam`` with ``J^T lam = (P A')^T seed``. Differentiating that along
        ``v`` needs three pieces, and each one is machinery this backend already has:

        1. ``du = -J^{-1} (dF/dtheta) v``: :meth:`tangent`'s solve
        2. ``dlam`` from ``J^T dlam = -(d/deps)[J^T] lam``: the transpose solve again, with a
           right-hand side that is itself a jvp of the residual's u-derivative contracted against
           ``lam``
        3. the second-order ``theta``-derivative term, one jvp over the same ``residual_of_theta``
           the gradient's vjp already uses

        Why it is built as jvp-of-vjp rather than by hand: every second-derivative term above is a
        directional derivative of a quantity already expressed as a traced function, so ``jax.jvp``
        over the existing vjp closure produces them together and cannot drift out of step with the
        gradient. The only non-traceable parts are the two PETSc solves, which are supplied as
        linearized constants at ``u*``: the same IFT split the first-order path uses.

        Expected behaviour: HVPs on the default kernel inherit Albany's non-smoothness (the
        regularization kink, the GLP staircase), so expect the Hessian to be indefinite where the
        staircase is active, not merely ill-conditioned; well-conditioned Hessians require the
        smooth variant. A badly-behaved HVP on the default kernel is the prediction, not a defect.

        ``seed_dot`` / ``seed_cotangent_dot`` / ``thermal_cotangents_dot`` are the cotangent's own
        tangents (the Gauss–Newton half of a nonlinear misfit's Hessian), and they ride the second
        transpose solve by linearity: ``Jᵀ(dλ + λ') = rhs₂ + c'``, one solve and one sweep. ``None``
        (the default, and every direct caller) reaches none of it.

        This method is :meth:`_adjoint_jvp_core` with the primal half switched off;
        :meth:`adjoint_jvp` is the same core returning the primal too, and it is what the composed
        ``jax.jvp(jax.grad(.))`` binds: one host call per backward step.

        Args:
            seed: The cotangent of the depth-averaged edge velocity.
            v: The direction, by name.
            wrt: The names differentiated.
            fields: The fields in MALI's names and units, or None for the last solve's.
            guess: The starting iterate per cell and interface, or None.
            seed_cotangent: The cotangent of the solve's seed output, or None.
            reuse_tangent: Whether stage 1's ``du`` is taken from the tangent's stash.
            thermal_cotangents: The three thermal outputs' cotangents, or None.
            seed_dot: The output cotangent's tangent, or None.
            seed_cotangent_dot: The seed cotangent's tangent, or None.
            thermal_cotangents_dot: The thermal cotangents' tangents, or None.

        Returns:
            The product, by name.
        """
        return self._adjoint_jvp_core(
            seed,
            v,
            wrt=wrt,
            fields=fields,
            guess=guess,
            seed_cotangent=seed_cotangent,
            thermal_cotangents=thermal_cotangents,
            reuse_tangent=reuse_tangent,
            seed_dot=seed_dot,
            seed_cotangent_dot=seed_cotangent_dot,
            thermal_cotangents_dot=thermal_cotangents_dot,
            want_primal=False,
        )[1]

    @_serialised
    def adjoint_jvp(
        self,
        seed: "np.ndarray | jax.Array",
        v: dict[str, np.ndarray],
        wrt: tuple = ("thickness",),
        fields: dict[str, np.ndarray] | None = None,
        guess: tuple[np.ndarray, ...] | None = None,
        seed_cotangent: np.ndarray | None = None,
        reuse_tangent: bool = False,
        thermal_cotangents: tuple | None = None,
        seed_dot: np.ndarray | None = None,
        seed_cotangent_dot: np.ndarray | None = None,
        thermal_cotangents_dot: tuple | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """The backward step's one host call.

        The adjoint and its directional derivative along
        ``(v, seed_dot, seed_cotangent_dot, thermal_cotangents_dot)`` from one linearization,
        returned as ``(grads, dgrads)``: the jvp of :meth:`adjoint` as a pair, which is what
        ``diagnostic.primitive_family``'s ``adjoint_jvp_p`` binds under ``jax.jvp(jax.grad(.))``.

        What it shares, which a composed call would otherwise pay twice: the linearization, the
        cotangent chain and λ (built once, in one spelling, so the memo serves them), the forward's
        tangent (from the stash), and the cotangent-tangent's transpose and sweep (riding the second
        transpose solve by linearity: ``Jᵀ(dλ + λ') = rhs₂ + c'``).

        The primal half is bitwise :meth:`adjoint`'s (the same helpers in the same order) and the
        second-order half is :meth:`hvp`'s; every segment name the two operators log is kept and the
        fused call writes one row to each log with ``fused=True`` and the callback's whole
        ``call_wall`` on both, so the two rows partition the call.

        Args:
            seed: The cotangent of the depth-averaged edge velocity.
            v: The direction, by name.
            wrt: The names differentiated.
            fields: The fields in MALI's names and units, or None for the last solve's.
            guess: The starting iterate per cell and interface, or None.
            seed_cotangent: The cotangent of the solve's seed output, or None.
            reuse_tangent: Whether stage 1's ``du`` is taken from the tangent's stash.
            thermal_cotangents: The three thermal outputs' cotangents, or None.
            seed_dot: The output cotangent's tangent, or None.
            seed_cotangent_dot: The seed cotangent's tangent, or None.
            thermal_cotangents_dot: The thermal cotangents' tangents, or None.

        Returns:
            ``(grads, dgrads)``.
        """
        return cast(
            "tuple[dict[str, np.ndarray], dict[str, np.ndarray]]",
            self._adjoint_jvp_core(
                seed,
                v,
                wrt=wrt,
                fields=fields,
                guess=guess,
                seed_cotangent=seed_cotangent,
                thermal_cotangents=thermal_cotangents,
                reuse_tangent=reuse_tangent,
                seed_dot=seed_dot,
                seed_cotangent_dot=seed_cotangent_dot,
                thermal_cotangents_dot=thermal_cotangents_dot,
                want_primal=True,
            ),
        )

    def stash_tangent(self, key: bytes, digest: bytes, du: np.ndarray, rel: float) -> None:
        """Retain a tangent solution for the HVP, per linearization and direction.

        Retain a tangent solution for the HVP, per (linearization, direction): a bounded dict, so a
        composed backward's every step is served. Bounded in bytes (`TANGENT_STASH_MB`), oldest out:
        the backward visits the latest steps first, so the ones kept are the ones hit first; a step
        past the budget recomputes stage 1 and nothing thrashes, because the backward never inserts.

        Args:
            key: The state's theta key.
            digest: The direction's identity.
            du: The tangent solution.
            rel: Its relative residual.
        """
        self.tangent_stash[(key, digest)] = (np.asarray(du), float(rel))
        while len(self.tangent_stash) > 1 and self.tangent_stash_bytes() > TANGENT_STASH_MB * 1e6:
            self.tangent_stash.pop(next(iter(self.tangent_stash)))

    def tangent_stash_bytes(self) -> int:
        """The stash's resident bytes on this rank.

        The stash's resident bytes on this rank (rank 0 holds it) — the price the addendum asked to
        be stated rather than scaled.

        Returns:
            The bytes.
        """
        return int(sum(int(np.asarray(du).nbytes) for du, _ in self.tangent_stash.values()))

    def _adjoint_jvp_core(
        self,
        seed: "np.ndarray | jax.Array",
        v: dict[str, np.ndarray],
        *,
        wrt: tuple,
        fields: dict[str, np.ndarray] | None,
        guess: tuple[np.ndarray, ...] | None,
        seed_cotangent: np.ndarray | None,
        thermal_cotangents: tuple | None,
        reuse_tangent: bool,
        seed_dot: np.ndarray | None,
        seed_cotangent_dot: np.ndarray | None,
        thermal_cotangents_dot: tuple | None,
        want_primal: bool,
    ) -> tuple[dict | None, dict]:
        """One core for :meth:`hvp` (``want_primal=False``) and :meth:`adjoint_jvp` (``True``).

        The order is the adjoint's first (linearize, the cotangent chain, λ, the primal sweep), then
        the second-order half: ``du`` (the stash or stage 1 + a tangent solve), the thermal head's
        second order, the fused stage 23 (or stage 2), the cotangent-tangent's chain, one second
        transpose at ``rhs₂ + c'`` and one sweep at ``dλ + λ'`` with the cotangent-tangent's
        dissipation seed riding it. The primal sweep runs before the tangent solve because the sweep
        consumes the context's stashed ``(u*, λ)``, which the next solve overwrites.

        Segments: the adjoint's names for the adjoint's work (``linearization``, ``output_vjp``,
        ``fill``, ``thermal``, ``linear``, ``sweep``) and the HVP's for the rest (``stage1``,
        ``tangent_solve``, ``thermal_head_second_order``, ``stage2``, ``adjoint_solve2``,
        ``stage3``; ``output_vjp_dot`` / ``thermal_dot`` for the cotangent-tangent's chain;
        ``adjoint_solve`` kept as the sum ``output_vjp + thermal + linear`` so every banked record
        stays comparable, and ``root`` the linearization this call paid: on the fused call the
        primal half's ``linearization`` carries it and ``root`` reads 0).

        Args:
            seed: The cotangent of the depth-averaged edge velocity.
            v: The direction, by name.
            wrt: The names differentiated.
            fields: The fields in MALI's names and units, or None for the last solve's.
            guess: The starting iterate per cell and interface, or None.
            seed_cotangent: The cotangent of the solve's seed output, or None.
            thermal_cotangents: The three thermal outputs' cotangents, or None.
            reuse_tangent: Whether stage 1's ``du`` is taken from the tangent's stash.
            seed_dot: The output cotangent's tangent, or None.
            seed_cotangent_dot: The seed cotangent's tangent, or None.
            thermal_cotangents_dot: The thermal cotangents' tangents, or None.
            want_primal: Whether the gradient is returned beside its derivative.

        Returns:
            ``(grads or None, dgrads)``.

        Raises:
            KeyError: If ``wrt`` names a parameter the backend does not declare.
            RuntimeError: If the tangent solve diverges.
            ValueError: If nothing moves and no cotangent tangent is carried.
        """
        from jaxmali.solver.fo.solve import (
            backward_fusion,
            derivative_spellings,
            keep_peak,
            phase_peak_close,
            phase_peak_open,
            thermal_second_order_spelling,
        )

        _t0 = time.perf_counter()
        _pc0 = float(getattr(self.ctx, "pc_setup_total_s", 0.0))
        _pk: dict = {}
        _p = phase_peak_open()
        theta = self.theta(fields)
        key = self.theta_key(theta)
        # The replaced shape's host behaviour: under `separate` the standalone HVP pays a full
        # adjoint as its root at a miss (gradient discarded), builds its chain by the eager spelling
        # and reads a one-slot stash, so a same-boot control prices the fused step against it
        separate = backward_fusion() == "separate" and not want_primal
        names = ("thickness", "bedTopography", "muFriction", "temperature", "stiffnessFactor")
        unknown = [k for k in tuple(wrt) + tuple(v) if k not in self.capabilities.differentiable]
        if unknown:
            raise KeyError(
                f"undeclared HVP direction/wrt {sorted(set(unknown))}: this backend "
                f"differentiates {sorted(self.capabilities.differentiable)}"
            )
        with_dct = (
            seed_dot is not None
            or seed_cotangent_dot is not None
            or thermal_cotangents_dot is not None
        )
        live = tuple(i for i, n in enumerate(names) if theta[n] is not None)
        # The direction's support: the retained kernel closes over the element work of every
        # parameter the direction does not move; every parameter is `live` on a run's backend, so
        # `v`'s keys are what say which chains carry a tangent (an inversion's own wrt pays no
        # geometry)
        moving = tuple(i for i in live if names[i] in v)
        _memo_hit = self.lin is not None and key == self.lin_key
        if separate and not _memo_hit:
            self.adjoint(seed, wrt=wrt, fields=fields, guess=guess)  # the root, as it was
        lin = self.linearization_at(theta, key, guess)
        grid, ffields, fg = lin["grid"], lin["ffields"], lin["fg"]
        keep, cell_m, sel, u_star = lin["keep"], lin["cell_m"], lin["sel"], lin["u"]
        _t_lin0 = time.perf_counter()
        keep_peak(_pk, "linearization", phase_peak_close(_p))

        # ---- the primal half: the chain, λ, and (fused) the primal sweep ----------
        _th0 = dict(getattr(self.ctx, "thermal_timings", {}) or {})
        _sw0 = dict(getattr(self.ctx, "sweep_timings", {}) or {})
        # the theta-state map's pullback at this state, shared by the two chains below and gone with
        # this call
        state_pull: dict = {}
        cot_nodes, thermal_direct, diss_bar_th, cot_h_direct, cot_bed_direct, cseg = (
            self.cotangent_chain(
                seed,
                seed_cotangent,
                thermal_cotangents,
                lin,
                theta,
                key,
                pk=_pk,
                eager=separate,
                state_pull=state_pull,
            )
        )
        _p = phase_peak_open()
        _t_lam = time.perf_counter()
        lam, ar, _lam_ksp, _lam_passes = self._transpose_solve(
            cot_nodes, u_star, key, theta, "HVP adjoint solve"
        )
        _t_sweep = time.perf_counter()
        keep_peak(_pk, "linear", phase_peak_close(_p))
        args = tuple(theta[n] for n in names)
        theta_live = tuple(args[i] for i in live)
        # the adjoint's lateral tuple and key, one convention for all four kernels (the note in
        # `tangent`)
        lat_traced, lat_arg, gkey = self.sweep_lateral(grid, ffields, live)
        kw: dict = dict(live=live, names=names, lateral_traced=lat_traced, code_key=gkey)
        sel_k = self.kernel_selection(sel)  # padded: a state-independent shape
        self.sweep_setup(fg)
        grads = None
        _primal_sweep_s = 0.0
        if want_primal:
            _p = phase_peak_open()
            pulled = self._live_context().parameter_sweep(
                u_star,
                lam,
                cell_m,
                sel_k,
                lat_arg,
                theta_live,
                diss_bar=None if diss_bar_th is None else -diss_bar_th,
                **kw,
            )
            _primal_sweep_s = time.perf_counter() - _t_sweep
            keep_peak(_pk, "sweep", phase_peak_close(_p))
            grads = self._assemble_grads(
                pulled, live, names, cot_h_direct, cot_bed_direct, thermal_direct
            )
        _t_primal_end = time.perf_counter()
        _pc_mid = float(getattr(self.ctx, "pc_setup_total_s", 0.0))

        # ---- the second-order half ------------------------------------------------
        segs: dict = {"root": 0.0 if want_primal else _t_lin0 - _t0}
        if want_primal:
            # the chain, the fill and λ are the primal half's rows above
            segs.update(fill=0.0, output_vjp=0.0, thermal=0.0, linear=0.0, adjoint_solve=0.0)
        else:
            segs.update(
                fill=cseg["fill"],
                output_vjp=cseg["output_vjp"],
                thermal=cseg["thermal"],
                linear=_t_sweep - _t_lam,
            )
            # Kept as the sum, not re-measured: every banked record's `adjoint_solve` is this span,
            # so dropping the name would silently re-base them.
            segs["adjoint_solve"] = segs["output_vjp"] + segs["thermal"] + segs["linear"]
        _hvp_ksp = [_lam_ksp]
        _hvp_ksp_passes = [_lam_passes]
        primals = tuple(jnp.asarray(theta[names[i]]) for i in live)
        tang = tuple(
            jnp.asarray(v.get(names[i], np.zeros_like(theta[names[i]])), dtype=jnp.float64)
            for i in live
        )
        retained = derivative_spellings()[1] == "retained"
        _so_superposed = thermal_second_order_spelling() == "superposed"
        diss_seed = (
            None if (diss_bar_th is None or not _so_superposed) else -np.asarray(diss_bar_th)
        )
        du = tr = None
        rhs2 = None
        d_th_dot = None
        th_theta_dot: dict = {}
        _t = time.perf_counter()
        if moving:
            # (1) the tangent: du = -J^{-1} (dF/dtheta) v, the stash first (the composed forward's
            # tangent at this state and direction is stage 1)
            stash = None
            if reuse_tangent and self.tangent_stash:
                sk = (key, self._direction_digest(v, names, theta))
                # under the replaced shape only the last tangent counts (the one slot)
                if not separate or sk == next(reversed(self.tangent_stash)):
                    stash = self.tangent_stash.get(sk)
            if stash is not None:
                du, tr = stash
                segs["stage1"] = 0.0
                segs["tangent_solve"] = 0.0
                self.n_tangent_reuses += 1
            else:
                dF_dtheta_v = self._live_context().parameter_tangent(
                    u_star, cell_m, sel_k, lat_arg, primals, tang, **kw
                )
                segs["stage1"] = time.perf_counter() - _t
                _t = time.perf_counter()
                du, tr, reason = self._live_context().tangent_solve(
                    -np.asarray(dF_dtheta_v), u_star, state_key=key
                )
                if reason <= 0:
                    raise RuntimeError(f"HVP tangent solve diverged: KSP reason {reason}")
                segs["tangent_solve"] = time.perf_counter() - _t
            _t = time.perf_counter()
            # The thermal exports' second derivatives, in two places, and only one of them is here.
            # The element dissipation's second order does not get a traversal of its own: it
            # superposes onto the residual's, seeded by `diss_seed`, exactly as its first-order term
            # superposes onto the sweep's (`parameter_sweep(diss_bar=)`). Both terms are pullbacks
            # in the same per-QP slots (`_retained_cotangent_block`'s step 5b), so one pass carries
            # both. What is left for here is the head half (the per-layer velocity map, the basal
            # friction flux and the theta-state map's own curvature), which is nodal and cheap.
            th_u_dot = None
            if thermal_cotangents is not None:
                _t_th2 = time.perf_counter()
                u_dot_h, th_dot_h = self.thermal_head_second_order(
                    thermal_cotangents,
                    u_star,
                    du,
                    v,
                    theta,
                    grid,
                    ffields,
                    fg,
                    keep,
                    cell_m,
                    sel,
                    eager=_HEAD_EAGER or separate,
                )
                th_u_dot = np.asarray(u_dot_h)
                th_theta_dot = {n: np.asarray(d) for n, d in th_dot_h.items()}
                segs["thermal_head_second_order"] = time.perf_counter() - _t_th2
                _t = time.perf_counter()
                if not _so_superposed:
                    # The replaced spelling: a second walk of the elements for the term the seed
                    # above carries for free. Kept selectable; it is the reference the default path
                    # is gated against.
                    _t_sa = time.perf_counter()
                    u_dot_d, th_dot_d = self._live_context().dissipation_second_order(
                        u_star,
                        np.asarray(du),
                        diss_bar_th,
                        cell_m,
                        sel_k,
                        lat_arg,
                        primals,
                        tang,
                        **kw,
                    )
                    th_u_dot = th_u_dot + np.asarray(u_dot_d)
                    for k, i in enumerate(live):
                        n = names[i]
                        th_theta_dot[n] = th_theta_dot.get(n, 0.0) + np.asarray(th_dot_d[k])
                    segs["thermal_standalone_second_order"] = time.perf_counter() - _t_sa
                    _t = time.perf_counter()
            # (2) dlam's right-hand side: d/deps[(P A')^T seed] - d/deps[J^T] lam along (du, v). The
            # residual half is the context's partitioned stage; the output map's half is linear in u
            # for the current convention and is written out rather than assumed away. The retained
            # spelling takes both second-order terms from one traversal: stage 23 returns d/deps[J^T
            # lam] and the (du, v)-part of d/deps[(dF/dtheta)^T lam] at fixed lam; what is left is
            # linear in dlam: the first-order sweep at lam := dlam, below.
            u_j = jnp.asarray(u_star)
            seed_j = jnp.asarray(seed, dtype=jnp.float64)
            if retained:
                d_th_dot, d_jt = self._live_context().hvp_stage(
                    23,
                    u_star,
                    cell_m,
                    sel_k,
                    lat_arg,
                    primals,
                    tang,
                    lam=lam,
                    du=du,
                    moving=moving,
                    diss_bar=diss_seed,
                    **kw,
                )
            else:
                d_jt = self._live_context().hvp_stage(
                    2,
                    u_star,
                    cell_m,
                    sel_k,
                    lat_arg,
                    primals,
                    tang,
                    lam=lam,
                    du=du,
                    diss_bar=diss_seed,
                    **kw,
                )
            if _HEAD_EAGER or separate:
                _, d_c = jax.jvp(
                    lambda un: pull_out_of(self, un, fg, keep, seed_j), (u_j,), (jnp.asarray(du),)
                )
            else:
                d_c = self.pull_out_tangent(u_j, jnp.asarray(du), seed_j, keep, fg)
            rhs2 = np.asarray(d_c) - np.asarray(d_jt)
            if th_u_dot is not None:
                rhs2 = rhs2 + th_u_dot
            segs["stage2"] = time.perf_counter() - _t
        else:
            segs["stage1"] = segs["tangent_solve"] = segs["stage2"] = 0.0

        # ---- the cotangent's tangent ---------------------------------------------
        # Its chain by the same spelling, riding the second transpose solve and the dlam sweep by
        # linearity.
        cot_dot = None
        thermal_direct_d: dict = {}
        diss_bar_d = cot_h_d = cot_bed_d = None
        segs["output_vjp_dot"] = segs["thermal_dot"] = 0.0
        if with_dct:
            seed_dot_a = np.zeros_like(np.asarray(seed)) if seed_dot is None else seed_dot
            cot_dot, thermal_direct_d, diss_bar_d, cot_h_d, cot_bed_d, dseg = self.cotangent_chain(
                seed_dot_a,
                seed_cotangent_dot,
                thermal_cotangents_dot,
                lin,
                theta,
                key,
                state_pull=state_pull,
            )
            segs["output_vjp_dot"] = dseg["output_vjp"]
            segs["thermal_dot"] = dseg["thermal"]

        # ---- the second transpose: J^T (dlam + lam') = rhs2 + c', one solve ---------
        # (on the replaced spellings stage 3 wants dlam of rhs2 alone, so the cotangent-tangent
        # takes its own solve and sweep below)
        _t = time.perf_counter()
        rhs_total = rhs2
        if cot_dot is not None and (retained or not moving):
            rhs_total = cot_dot if rhs_total is None else rhs_total + cot_dot
        if rhs_total is None:
            raise ValueError("the HVP moves nothing and carries no cotangent tangent")
        dlam, ar2, _k2, _p2 = self._transpose_solve(
            rhs_total, u_star, key, theta, "HVP second transpose solve"
        )
        segs["adjoint_solve2"] = time.perf_counter() - _t
        # ---- the dlam sweep ----------------------------------------------------------
        _t = time.perf_counter()
        if retained or not moving:
            # the first-order sweep at lam := dlam + lam' — stage 31's own kernel by
            # `parameter_sweep`'s call (the same `sweep_fn`, the same arguments), which
            # is the one that takes the cotangent-tangent's dissipation seed
            d_lam = self._live_context().parameter_sweep(
                u_star,
                dlam,
                cell_m,
                sel_k,
                lat_arg,
                theta_live,
                diss_bar=None if diss_bar_d is None else -diss_bar_d,
                **kw,
            )
            if d_th_dot is None:
                d_grad = tuple(np.asarray(b) for b in d_lam)
            else:
                d_grad = tuple(np.asarray(a) + np.asarray(b) for a, b in zip(d_th_dot, d_lam))
        else:
            d_grad = cast(
                "tuple",
                self._live_context().hvp_stage(
                    3,
                    u_star,
                    cell_m,
                    sel_k,
                    lat_arg,
                    primals,
                    tang,
                    lam=lam,
                    du=cast("np.ndarray", du),
                    dlam=dlam,
                    diss_bar=diss_seed,
                    **kw,
                ),
            )
            if cot_dot is not None:
                lam_d, _ard, _kd, _pd = self._transpose_solve(
                    cot_dot, u_star, key, theta, "HVP cotangent-tangent transpose solve"
                )
                _hvp_ksp.append(_kd)
                _hvp_ksp_passes.append(_pd)
                pulled_d = self._live_context().parameter_sweep(
                    u_star,
                    lam_d,
                    cell_m,
                    sel_k,
                    lat_arg,
                    theta_live,
                    diss_bar=None if diss_bar_d is None else -diss_bar_d,
                    **kw,
                )
                d_grad = tuple(np.asarray(a) + np.asarray(b) for a, b in zip(d_grad, pulled_d))
        segs["stage3"] = time.perf_counter() - _t
        _hvp_ksp.append(_k2)
        _hvp_ksp_passes.append(_p2)

        # ---- The logs: one row per half, partitioning the callback's wall ----------
        _call_wall = time.perf_counter() - _t0
        segs["n"] = self.n_hvps
        if want_primal:
            self.last_adjoint_segments = {
                "linearization": _t_lin0 - _t0,
                "output_vjp": cseg["output_vjp"],
                "thermal": cseg["thermal"],
                "fill": cseg["fill"],
                "linear": _t_sweep - _t_lam,
                "sweep": _primal_sweep_s,
                "n": self.n_adjoints,
            }
            self.n_adjoints += 1
            self.n_fused += 1
            self.adjoint_log.append(
                {
                    **self._op_log_fields(_pc0),
                    "pc_setup": _pc_mid - _pc0,
                    **self.last_adjoint_segments,
                    "wall": _t_primal_end - _t0,
                    "call_wall": _call_wall,
                    "ksp": _lam_ksp,
                    "ksp_passes": _lam_passes,
                    "thermal_cotangents": thermal_cotangents is not None,
                    "memo_hit": _memo_hit,
                    "fused": True,
                    "sweep_split": {
                        k: float(x) - float(_sw0.get(k, 0.0))
                        for k, x in (getattr(self.ctx, "sweep_timings", {}) or {}).items()
                    },
                    "thermal_split": {
                        k: float(x) - float(_th0.get(k, 0.0))
                        for k, x in (getattr(self.ctx, "thermal_timings", {}) or {}).items()
                    },
                    "phase_peak_mb": {k: [float(x[0]), float(x[1])] for k, x in _pk.items()},
                }
            )
        self.n_hvps += 1
        self.last_hvp_segments = segs
        self.hvp_log.append(
            {
                **self._op_log_fields(_pc_mid if want_primal else _pc0),
                **segs,
                "wall": (_call_wall - (_t_primal_end - _t0)) if want_primal else _call_wall,
                "call_wall": _call_wall,
                # The transpose solves' Krylov records: [lambda's, the second's], and the
                # cotangent-tangent's own on the replaced spellings
                "ksp": _hvp_ksp,
                "ksp_passes": _hvp_ksp_passes,
                "thermal_cotangents": thermal_cotangents is not None,
                "memo_hit": _memo_hit,
                "fused": bool(want_primal),
                "with_dct": bool(with_dct),
                "spelling": (getattr(self.ctx, "sweep_spellings", None) or (None, None))[1],
            }
        )
        self.last_hvp_residuals = (tr, ar, ar2)
        dgrads = {}
        for k, i in enumerate(live):
            n = names[i]
            if n in wrt:
                val = -np.asarray(d_grad[k])
                if n in th_theta_dot:
                    # the thermal exports' direct theta terms carry a positive sign in
                    # :meth:`adjoint` (the objective's explicit theta-dependence through the export,
                    # not the residual's), so their derivative does
                    val = val + th_theta_dot[n]
                if n in thermal_direct_d:
                    val = val + np.asarray(thermal_direct_d[n])
                dgrads[n] = val
        if cot_h_d is not None and "thickness" in dgrads:
            dgrads["thickness"] = dgrads["thickness"] + np.asarray(cot_h_d)
        if cot_bed_d is not None and "bedTopography" in dgrads:
            dgrads["bedTopography"] = dgrads["bedTopography"] + np.asarray(cot_bed_d)
        if grads is not None:
            grads = {name: grads[name] for name in wrt}
        return grads, dgrads

    def initial_seed(self) -> tuple:
        """The cold seed to initialize ``state0.solver_seed`` with.

        Zeros, except the file's prescribed velocity at the Dirichlet slots on the components the
        deck constrains, and that is exact rather than approximate: :meth:`solve` starts from zeros
        when ``u0 is None`` and plants the prescribed Dirichlet values afterwards either way
        (``solve.py``'s ``u_start`` block), at exactly those slots and components, so a seeded step
        0 is bitwise the unseeded one: the contract ``base.py`` states. The Dirichlet slots carry
        the file's values because a seed is MALI's Dirichlet source (:meth:`held_dirichlet`):
        MALI's array at the startup is the file's `uReconstructX/Y`, so its startup prescribes the
        file's values, and a cold seed of zeros there would prescribe zero.

        Note this is a genuinely cold seed, so the adjoint's premise check will correctly refuse to
        adopt it (``‖F(seed, theta)‖`` is far from tolerance) and fall back to solving. That is the
        intended behaviour, not a missed optimisation.

        Returns:
            The seed.
        """
        st = self.static
        seed = np.zeros((st.h_file.size, st.n_if, 2), dtype=np.float64)
        if st.urx is not None:
            slots = np.asarray(st.diri_mask) != 0
            for c, ur in zip((0, 1), (st.urx, st.ury)):
                if c in tuple(st.params["dirichlet_comps"]):
                    seed[slots, c] = np.asarray(ur, dtype=np.float64)[slots]
        return (seed,)

    def close(self) -> None:
        """Retire and close the context and drop what the backend holds."""
        if self.ctx is not None:
            self.retire_context(self.ctx)
            self.ctx.close()
            self.ctx = None
        self.last_seed = None
        self.last_u_nodes = None
        self.tangent_stash.clear()
        self.u_store.clear()


class FOSolver:
    """The owned FO velocity solve behind the :class:`VelocitySolver` protocol.

    The head that makes this backend usable in ``model.compose(solver=...)``.

    The backend emits the file edge set while ``Mesh`` carries only interior edges (``mesh/io.py``
    keeps edges with two valid ``cellsOnEdge``, making the domain boundary implicit), so an identity
    convention is wrong here. This head carries that convention, and it is simple, because the
    backend already returns a depth-averaged edge field: there are no layer fractions to fold, only
    the file->mesh edge subset. The map comes from ``mesh/io.file_edge_map``, the same subset rule
    ``load_mpas_mesh`` orders edges by, so the two sides cannot drift.

    Why the transpose is a scatter and not a gather: the forward drops the non-interior file edges,
    so its transpose must place each mesh-edge cotangent back at its file position and leave the
    dropped ones at zero. Those edges carry no protocol-visible velocity, so a nonzero cotangent
    there would be a contribution the model never asked for.
    """

    def __init__(
        self,
        backend: "FOBackend",
        template_dir: str | None = None,
        *,
        node_kind: str = DEFAULT_NODE_KIND,
    ) -> None:
        """Bind the solver to its backend.

        Args:
            backend: The FO backend.
            template_dir: The template directory, or None for the backend's.
            node_kind: The node's kind: the default ``custom_vjp`` node or the primitive triple.
        """
        self.backend = backend
        self.capabilities = FO_CAPABILITIES
        self.template_dir = template_dir if template_dir is not None else backend.template_dir
        self._file_map: np.ndarray | None = None
        self._node_kind = node_kind
        self.engine = DiagnosticSolver(
            backend, FO_CAPABILITIES, self._convention_for, node_kind=node_kind
        )
        # One custom_vjp callable per thermal-node signature, the engine's own `nodes` discipline:
        # re-tracing must reuse the same callable or jit recompiles.
        self._thermal_nodes: dict = {}

    def get_file_map(self) -> np.ndarray:
        """The file->mesh edge subset, fetched once.

        Lazy for the same reason ``MALISolver.get_file_map`` is: capability probes and placeholder
        constructions must stay legal without a grid file.

        Returns:
            The subset.
        """
        if self._file_map is None:
            import os

            from jaxmali.mesh.io import file_edge_map

            self._file_map = np.asarray(
                file_edge_map(os.path.join(self.template_dir, "landice_grid.nc"))
            )
        return self._file_map

    def _convention_for(self, backend: "FOBackend", mesh: Mesh, params: dict) -> OutputConvention:
        file_map = self.get_file_map()
        n_file = int(backend.n_file_edges)
        if file_map.size != int(mesh.n_edges):
            raise ValueError(
                f"file_edge_map selects {file_map.size} edges but the mesh carries "
                f"{mesh.n_edges} — the solver's grid file and the composed model's mesh "
                "are not the same mesh"
            )

        def forward(u_file: np.ndarray) -> "jax.Array":
            return jnp.asarray(u_file)[file_map]

        def transpose(cot: np.ndarray) -> "jax.Array":
            return jnp.zeros(n_file, dtype=jnp.asarray(cot).dtype).at[file_map].add(cot)

        return OutputConvention(
            forward, transpose, key=("fo_file_edges", n_file, file_map.tobytes())
        )

    def solve(self, mesh: Mesh, state: "ModelState", params: dict) -> "jax.Array":
        """Converged edge-normal velocity on the mesh's interior-edge convention, m/yr.

        The general engine's ``custom_vjp`` node over this backend.

        Args:
            mesh: The MPAS mesh.
            state: The state.
            params: The solver's parameters, or None.

        Returns:
            The velocity [m/yr].
        """
        return self.engine.solve(mesh, state, params)

    @staticmethod
    def surface_velocity(state: "ModelState") -> jax.Array:
        """``(n_cells, 2)`` surface ``(u, v)`` at cells, m/yr, from the threaded seed.

        The channel a surface-velocity misfit is written on, and a traced function of the state
        rather than a host read.

        Why it lives with the solver: the protocol's declared output is depth-averaged edge-normal
        velocity, and a velocity misfit written there is a different functional: projecting
        ``(u, v)`` onto an edge normal fuses the two components and their two observational errors
        into one scalar per edge, with a different minimiser. The cell x interface channel carries
        ``u*`` per component per column and is exactly what an observation operator wants.
        ``ModelState.solver_seed`` is declared opaque above the protocol (*"a tuple of arrays in the
        solver's own layout, never interpreted above the protocol"*), so the decode is the solver's,
        not the model's and not the objective's.

        The surface is interface slot 0 (:data:`SURFACE_INTERFACE`). The seed array is MALI's
        ``uReconstructX/Y`` layout, whose ``nVertInterfaces`` axis is surface-first; ``seed_index``
        writes node ``i`` to slot ``(n_if - 1) - node_level[i]``, and ``node_level`` counts up from
        the bed, so the surface (``node_level == n_if - 1``) lands in slot 0 and slot ``n_if - 1``
        is the bed. Settled by MALI's own output: ``|uReconstruct[slot 0]| - surfaceSpeed`` has a
        median of exactly 0.0, and the difference grows monotonically down the column.

        Differentiable because ``FO_CAPABILITIES.seed_output_cotangent`` is declared: the engine
        routes this output's cotangent into ``FOBackend.adjoint``'s ``seed_cotangent``, which rides
        the same transpose solve as the edge cotangent and costs no extra solve.

        Args:
            state: The state.

        Returns:
            The surface velocity per cell [m/yr].

        Raises:
            NotImplementedError: If the state carries no threaded seed.
        """
        seed = getattr(state, "solver_seed", None)
        if seed is None:
            raise NotImplementedError(
                "surface_velocity reads the THREADED warm seed and this state carries "
                "none (solver_seed is None — the un-threaded configuration). Build the "
                "state with `solver_seed=solver.initial_seed()`; the un-threaded path "
                "keeps the converged iterate on the backend, where it is not a traced "
                "function of the controls and cannot be differentiated"
            )
        return seed[0][:, SURFACE_INTERFACE, :]

    def solve_thermal(self, mesh: Mesh, state: "ModelState", params: dict) -> tuple:
        """Forward thermomechanics on the un-frozen path.

        Returns ``(u_edge (E,), u_layer (L, E) m/yr, heat_dissipation (L, C) deg s^-1,
        basal_friction_flux (C,) W m^-2, *seed_out)``: the same four outputs
        ``conservation/energy.temperature_process`` reads through its state hooks, plus the threaded
        warm seed when ``state.solver_seed`` is set, so ``solver/base.velocity_process``'s carry
        contract is unchanged.

        Why this exists beside :func:`fo_thermal_velocity_process`, which is the same physics: that
        process computes the heating in traced JAX after the callback returns, which forces
        ``fg``/``grid``/``keep`` to be closed over from ``state0``, i.e. it freezes the FEM
        structure, and a transient whose margin moves regenerates that structure at most steps. This
        one computes the same three diagnostics from :meth:`FOBackend.heating` and
        :meth:`FOBackend.u_layers_from_nodes` inside the callback, where ``fg`` is concrete at this
        state and the banked linearization (``lin``) already carries it, so nothing is frozen and
        the outputs are the shape-stable ``(layer, cell)`` / ``(layer, file-edge)`` / ``(cell,)``
        fields the state declares.

        Reverse-differentiable, because ``u_nodes`` never has to cross the boundary. The pullback of
        every thermal output is taken on the host at the concrete structure, inside the same
        callback boundary the forward uses, by ``FOBackend.adjoint(thermal_cotangents=)``: the
        node-space part rides the transpose solve with the ``u_edge`` cotangent, the direct theta
        part joins the sweep's, and the element dissipation's transpose is partitioned over the
        ranks' owned elements. What crosses the boundary is what already crossed it: the four
        shape-stable outputs in, their four cotangents out. The frozen twin stays as the
        cross-implementation control.

        ``params["muFriction"]`` and ``params["stiffnessFactor"]``, when supplied, are traced inputs
        of the node (``solver/base.params_from_controls`` binds the model's ``Controls`` to them)
        and their cotangents are returned; an absent one is the template's field.

        Args:
            mesh: The MPAS mesh.
            state: The state.
            params: The solver's parameters, or None.

        Returns:
            ``(u_edge, u_layer, heat_dissipation, basal_friction_flux, *seed_out)``.

        Raises:
            NotImplementedError: If a held-mask solve is asked of the primitive family.
            ValueError: If the state carries no temperature.
        """
        from jaxmali.solver.base import CONTROL_TO_SOLVER_FIELD

        if state.T is None:
            raise ValueError(
                "the thermal velocity solve reads the temperature, and the state has none"
            )
        be = self.backend
        file_map = self.get_file_map()
        n_file = int(be.n_file_edges)
        dtype = np.dtype(state.H.dtype)
        seed = getattr(state, "solver_seed", None)
        # The controls the node traces are every solver field `params_from_controls` binds
        # (`solver/base.CONTROL_TO_SOLVER_FIELD`), in that table's order. A muFriction-only call
        # builds the node it always built.
        ctrl = tuple(
            (f, params[f]) for _, f in CONTROL_TO_SOLVER_FIELD if params.get(f) is not None
        )
        ctrl_shapes = tuple((f, tuple(jnp.shape(v))) for f, v in ctrl)
        # an SSP-RK stage's solve holds the step start's masks (`ModelState.mask_thickness`), one
        # more input of the node, never differentiated
        mask_h = getattr(state, "mask_thickness", None)
        held = mask_h is not None
        key = (
            "thermal",
            n_file,
            jnp.shape(state.H),
            jnp.shape(state.T),
            dtype.name,
            ctrl_shapes,
            None if seed is None else tuple(jnp.shape(s) for s in seed),
        ) + (("held masks",) if held else ())
        node = self._thermal_nodes.get(key)
        if node is None and held:
            if is_primitive_node(self._node_kind):
                raise NotImplementedError(
                    "an SSP-RK stage's held-mask solve is built on the default "
                    "custom_vjp thermal node; the primitive family does not carry the mask input"
                )
            node = self._thermal_nodes[key] = self._build_thermal_node(
                n_file,
                jnp.shape(state.H),
                jnp.shape(state.T),
                dtype,
                ctrl_shapes,
                () if seed is None else tuple(jnp.shape(s) for s in seed),
                held_mask=True,
            )
        if node is None:
            # The one branch, the engine's own (`diagnostic._build_node`): the default builder below
            # is byte-identical and the primitive family is a sibling beside it. The selection is
            # the engine's too (`select_node_builder`), so the switch's value set is written once.
            build = select_node_builder(
                self._node_kind,
                default=self._build_thermal_node,
                primitive=self._build_primitive_thermal_node,
            )
            node = self._thermal_nodes[key] = build(
                n_file,
                jnp.shape(state.H),
                jnp.shape(state.T),
                dtype,
                ctrl_shapes,
                () if seed is None else tuple(jnp.shape(s) for s in seed),
            )
        args = (
            (state.H, state.T)
            + tuple(v for _, v in ctrl)
            + ((jax.lax.stop_gradient(mask_h),) if held else ())
            + (() if seed is None else tuple(seed))
        )
        outs = node(*args)
        u_file, u_lay, heat, fric = outs[0], outs[1], outs[2], outs[3]
        return (
            jnp.asarray(u_file)[file_map],
            jnp.asarray(u_lay)[:, file_map],
            heat,
            fric,
            *outs[4:],
        )

    def _build_thermal_node(
        self,
        n_file: int,
        h_shape: tuple[int, ...],
        t_shape: tuple[int, ...],
        dtype: "np.dtype",
        ctrl_shapes: tuple,
        seed_shapes: tuple,
        held_mask: bool = False,
    ) -> "Callable[..., tuple]":
        """The ``custom_vjp`` node behind :meth:`solve_thermal` for one signature.

        The engine's seeded node (`diagnostic._build_node`) with three more outputs and their
        pullback. ``node(h, T, *controls, *seed) -> (u_file, u_layer_file, heat, flux, *seed_out)``;
        the backward hands all four cotangents to ``FOBackend.adjoint`` at this call's
        ``(h, T, mu)`` and re-enters at its own converged iterate (``seed_out`` rides the residuals,
        exactly as the engine's node does). The seed inputs' VJPs are exact zeros (the IFT
        statement) and ``seed_out``'s cotangent is structurally zero and dropped.

        ``held_mask``: ``node(h, T, *controls, mask_h, *seed)``, the masks from ``mask_h`` (an
        SSP-RK stage's step-start thickness, ``fields["maskThickness"]``) and the geometry from
        ``h``. The masks are a staircase in ``mask_h``, so its VJP is an exact zero, as the seed's
        is.

        Args:
            n_file: The file's edge count.
            h_shape: The thickness's shape.
            t_shape: The temperature's shape.
            dtype: The floating dtype.
            ctrl_shapes: The traced controls' shapes.
            seed_shapes: The seed's shapes.
            held_mask: Whether the node takes the masks' thickness.

        Returns:
            The node.
        """
        import jax

        be = self.backend
        n_l, n_c = (int(d) for d in t_shape)
        specs = (
            jax.ShapeDtypeStruct((n_file,), dtype),
            jax.ShapeDtypeStruct((n_l, n_file), dtype),
            jax.ShapeDtypeStruct((n_l, n_c), dtype),
            jax.ShapeDtypeStruct((n_c,), dtype),
        )
        seed_specs = tuple(jax.ShapeDtypeStruct(tuple(s), dtype) for s in seed_shapes)
        n_seed = len(seed_specs)
        # the traced controls, `solve_thermal`'s order
        ctrl_names = tuple(f for f, _ in ctrl_shapes)
        n_ctrl = len(ctrl_names)
        n_mask = 1 if held_mask else 0
        # T is registered only where the deck's viscosity consumes it (the
        # backend narrows the table per template); on a constant-A deck the solve's
        # T cotangent is structurally zero and is returned as zeros.
        t_live = "temperature" in be.capabilities.differentiable
        wrt = ("thickness",) + (("temperature",) if t_live else ()) + ctrl_names

        def _fields(
            h: "ArrayLike", t_state: "ArrayLike", ctrl_v: tuple, mask_v: tuple = ()
        ) -> dict:
            # The backend's own field convention is (cell, layer); the state's —
            # and MALI's own output stream's — is (layer, cell). One transpose,
            # here, exactly as `fo_thermal_velocity_process.host` does it.
            f = {"thickness": np.asarray(h), "temperature": np.asarray(t_state).T}
            for name, v in zip(ctrl_names, ctrl_v):
                f[name] = np.asarray(v)
            if mask_v:
                f["maskThickness"] = np.asarray(mask_v[0])
            return f

        def host(h: "np.ndarray", t_state: "np.ndarray", *rest: "np.ndarray") -> tuple:
            _t0, _n_log = time.perf_counter(), len(getattr(be, "solve_log", None) or ())
            ctrl_v, mask_v = rest[:n_ctrl], rest[n_ctrl : n_ctrl + n_mask]
            seed_arg = rest[n_ctrl + n_mask :]
            fields = _fields(h, t_state, ctrl_v, mask_v)
            u_file = be.solve(
                fields,
                seed=(tuple(np.asarray(s) for s in seed_arg) if seed_arg else None),
            )
            _t_solved = time.perf_counter()
            # `heating` reads the linearization `solve` just banked and raises if it is not this
            # state's, so the alignment is checked rather than assumed (MALI's own: fe_rk.F:291
            # solves before the thermal step).
            hx = be.heating(fields)
            _t_heat = time.perf_counter()
            lin = be.current_linearization()
            u_lay = np.asarray(
                be.u_layers_from_nodes(jnp.asarray(lin["u"]), lin["fg"], lin["keep"])
            )
            _t_lay = time.perf_counter()
            out: tuple = (
                np.asarray(u_file, dtype=dtype),
                u_lay.astype(dtype),
                np.asarray(hx["heat_dissipation"], dtype=dtype),
                np.asarray(hx["basal_friction_flux"], dtype=dtype),
            )
            if n_seed:
                out = out + tuple(np.asarray(s, dtype=dtype) for s in cast("tuple", be.last_seed))
            host_ticks(be, _n_log, _t0, _t_solved, _t_heat, _t_lay)
            return out

        def host_pullback(
            cot_u: "np.ndarray",
            cot_lay: "np.ndarray",
            cot_heat: "np.ndarray",
            cot_fric: "np.ndarray",
            h: "np.ndarray",
            t_state: "np.ndarray",
            *rest: "np.ndarray",
        ) -> tuple:
            ctrl_v, mask_v = rest[:n_ctrl], rest[n_ctrl : n_ctrl + n_mask]
            seed_out = rest[n_ctrl + n_mask :]
            grads = be.adjoint(
                np.asarray(cot_u),
                wrt=wrt,
                fields=_fields(h, t_state, ctrl_v, mask_v),
                guess=(tuple(np.asarray(s) for s in seed_out) if seed_out else None),
                thermal_cotangents=(
                    np.asarray(cot_lay),
                    # the state's (layer, cell) -> the backend's (cell, layer)
                    np.ascontiguousarray(np.asarray(cot_heat).T),
                    np.asarray(cot_fric),
                ),
            )
            h_bar = np.asarray(grads["thickness"], dtype=dtype)
            t_bar = (
                np.ascontiguousarray(np.asarray(grads["temperature"]).T)
                if t_live
                else np.zeros(t_shape)
            ).astype(dtype)
            out = (h_bar, t_bar)
            return out + tuple(np.asarray(grads[f], dtype=dtype) for f in ctrl_names)

        pull_specs = (
            jax.ShapeDtypeStruct(tuple(h_shape), dtype),
            jax.ShapeDtypeStruct(tuple(t_shape), dtype),
        ) + tuple(jax.ShapeDtypeStruct(tuple(shape), dtype) for _, shape in ctrl_shapes)

        @jax.custom_vjp
        def thermal_node(h: "jax.Array", t_state: "jax.Array", *rest: "jax.Array") -> tuple:
            return jax.pure_callback(host, specs + seed_specs, h, t_state, *rest)

        def fwd(h: "jax.Array", t_state: "jax.Array", *rest: "jax.Array") -> tuple:
            out = thermal_node(h, t_state, *rest)
            ctrl_in, mask_in = rest[:n_ctrl], rest[n_ctrl : n_ctrl + n_mask]
            seed_out = out[4:] if n_seed else ()
            return out, (h, t_state, *ctrl_in, *mask_in, *seed_out)

        def bwd(res: tuple, cots: tuple) -> tuple:
            h, t_state = res[0], res[1]
            rest = res[2:]
            bars = jax.pure_callback(
                host_pullback, pull_specs, cots[0], cots[1], cots[2], cots[3], h, t_state, *rest
            )
            # the held masks are a staircase in their thickness: an exact zero
            mask_zeros = tuple(jnp.zeros(tuple(h_shape), dtype) for _ in range(n_mask))
            # du*/dseed = 0 at convergence: the seed inputs' VJPs are exact zeros.
            seed_zeros = tuple(jnp.zeros(s.shape, s.dtype) for s in seed_specs)
            return (*bars, *mask_zeros, *seed_zeros)

        thermal_node.defvjp(fwd, bwd)
        return thermal_node

    def _build_primitive_thermal_node(
        self,
        n_file: int,
        h_shape: tuple,
        t_shape: tuple,
        dtype: "np.dtype",
        ctrl_shapes: tuple,
        seed_shapes: tuple,
    ) -> "Callable[..., tuple]":
        """The thermal node as a primitive family.

        ``node(h, T, *controls, *seed) -> (u_file, u_layer_file, heat, flux, *seed_out)`` with the
        same signature, marshalling and cache discipline as :meth:`_build_thermal_node`, and every
        derivative mode the backend declares reachable by JAX's own rules.

        Additive, and the default is byte-identical. :meth:`_build_thermal_node` above stays the
        default; this is a sibling builder reached only by ``FOSolver(..., node_kind="primitive")``,
        exactly as ``diagnostic._build_primitive_node`` sits beside the engine's own node.

        Why it exists: a ``config_thermal_solver = 'temperature'`` case does not compose the
        engine's velocity node; it composes this one, ``be.solve`` with the heating export appended.
        So forward mode through the seam needs this node's own primitive family.

        The forward and the adjoint are the default node's, copied: ``host_solve`` and
        ``host_adjoint`` below are :meth:`_build_thermal_node`'s own ``host`` and ``host_pullback``
        bodies, expression for expression, calling the same ``FOBackend.solve`` / ``.heating`` /
        ``.u_layers_from_nodes`` / ``.adjoint`` with the same arguments, and the four forward
        channels, the threaded seed and the three theta-cotangents agree with the default node's to
        0.0. The new work is the tangent (``FOBackend.tangent(..., thermal=True)``, one solve and
        four channels off one ``du``) and the HVP (``FOBackend.hvp(..., thermal_cotangents=...)``).

        The algebra is not restated here: ``diagnostic.primitive_family`` holds the four primitives
        and the six rules that close them, and this method supplies only what a node is besides its
        algebra: its shapes and its four hosts.

        The one place it is a strict superset of the default: the default node drops ``seed_out``'s
        cotangent (its docstring: *"structurally zero and dropped"*), which is true of a forward
        trajectory and false of a velocity inversion: ``FOSolver.surface_velocity`` reads exactly
        that channel. A primitive whose tangent emits a seed-channel tangent must accept its
        cotangent or it is not a transpose pair, so this node carries it, gated on the backend's own
        ``seed_output_cotangent`` declaration, and it costs no extra solve (the adjoint is linear in
        its cotangent). At a symbolic-zero seed cotangent (every trajectory objective, and every row
        that compares the two nodes) the transposes are the same call with the same arguments.

        Temperature is a differentiable input only where the deck routes it into the viscosity
        (``t_live``): on a constant-A deck its tangent direction is dropped and its cotangent is the
        structural zeros the default returns.

        Args:
            n_file: The file's edge count.
            h_shape: The thickness's shape.
            t_shape: The temperature's shape.
            dtype: The floating dtype.
            ctrl_shapes: The traced controls' shapes.
            seed_shapes: The seed's shapes.

        Returns:
            The node.

        Raises:
            SolverRefusal: If the solver refuses forward mode.
            KeyError: If it declares neither forward mode nor its refusal.
            NotImplementedError: If the seed has more than one leaf.
        """
        import jax

        from jaxmali.solver.capabilities import SolverRefusal
        from jaxmali.solver.diagnostic import primitive_family
        from jaxmali.solver.fo.solve import backward_fusion

        be = self.backend
        caps = be.capabilities
        n_l, n_c = (int(d) for d in t_shape)
        specs = (
            jax.ShapeDtypeStruct((n_file,), dtype),
            jax.ShapeDtypeStruct((n_l, n_file), dtype),
            jax.ShapeDtypeStruct((n_l, n_c), dtype),
            jax.ShapeDtypeStruct((n_c,), dtype),
        )
        seed_specs = tuple(jax.ShapeDtypeStruct(tuple(s), dtype) for s in seed_shapes)
        n_seed = len(seed_specs)
        # the traced controls, `solve_thermal`'s order
        ctrl_names = tuple(f for f, _ in ctrl_shapes)
        # T is registered only where the deck's viscosity consumes it (the
        # backend narrows the table per template); on a constant-A deck the solve's
        # T cotangent is structurally zero and is returned as zeros.
        t_live = "temperature" in be.capabilities.differentiable
        wrt = ("thickness",) + (("temperature",) if t_live else ()) + ctrl_names
        theta_specs = (
            jax.ShapeDtypeStruct(tuple(h_shape), dtype),
            jax.ShapeDtypeStruct(tuple(t_shape), dtype),
        ) + tuple(jax.ShapeDtypeStruct(tuple(shape), dtype) for _, shape in ctrl_shapes)
        theta_names = ("thickness", "temperature") + ctrl_names
        n_theta = len(theta_names)
        n_prim = n_theta + n_seed
        n_main = len(specs)  # the node's own channels, before the seed outputs
        modes = tuple(getattr(caps, "derivative_modes", ("reverse",)))
        if "forward" not in modes:
            refusal = caps.refused.get("forward_mode")
            if refusal is not None:
                raise SolverRefusal("forward_mode", refusal)
            raise KeyError(
                "this solver declares no 'forward' derivative mode and no "
                "'forward_mode' refusal — declare one or the other in the capability "
                "table before asking for node_kind='primitive'"
            )
        if n_seed > 1:
            raise NotImplementedError(
                f"the seed tuple has {n_seed} leaves; the forward-mode thermal node carries "
                "ONE (the backend's `last_tangent_seed` names one channel)"
            )
        carries_seed_cot = bool(n_seed and getattr(caps, "seed_output_cotangent", False))
        n_ct = n_main + (n_seed if carries_seed_cot else 0)
        # thickness and mu always move; T only where the deck routes it into the law
        movable = tuple(i for i, nm in enumerate(theta_names) if nm != "temperature" or t_live)

        def _fields(h: "ArrayLike", t_state: "ArrayLike", ctrl_v: tuple) -> dict:
            # The backend's own field convention is (cell, layer); the state's —
            # and MALI's own output stream's — is (layer, cell). One transpose,
            # here, exactly as `fo_thermal_velocity_process.host` does it.
            f = {"thickness": np.asarray(h), "temperature": np.asarray(t_state).T}
            for name, v in zip(ctrl_names, ctrl_v):
                f[name] = np.asarray(v)
            return f

        def _direction(dtheta: tuple, moving: tuple) -> dict:
            # the node's (layer, cell) -> the backend's (cell, layer), `fields`' own
            # transpose one mode over
            out = {}
            for i, val in zip(moving, dtheta):
                nm = theta_names[i]
                out[nm] = (
                    np.ascontiguousarray(np.asarray(val).T)
                    if nm == "temperature"
                    else np.asarray(val)
                )
            return out

        def _guess(seed_out: tuple) -> tuple | None:
            return tuple(np.asarray(s) for s in seed_out) if seed_out else None

        def _thermal_cots(cts: tuple) -> "tuple[np.ndarray, np.ndarray, np.ndarray]":
            return (
                np.asarray(cts[1]),
                # the state's (layer, cell) -> the backend's (cell, layer)
                np.ascontiguousarray(np.asarray(cts[2]).T),
                np.asarray(cts[3]),
            )

        def _seed_cot_kw(cts: tuple) -> dict:
            return {"seed_cotangent": np.asarray(cts[n_main])} if carries_seed_cot else {}

        def _theta_out(grads: dict) -> tuple:
            h_bar = np.asarray(grads["thickness"], dtype=dtype)
            t_bar = (
                np.ascontiguousarray(np.asarray(grads["temperature"]).T)
                if t_live
                else np.zeros(t_shape)
            ).astype(dtype)
            out = (h_bar, t_bar)
            return out + tuple(np.asarray(grads[f], dtype=dtype) for f in ctrl_names)

        # ---- the forward: `_build_thermal_node`'s `host`, copied -----------------
        def host_solve(*args: "np.ndarray") -> tuple:
            _t0 = time.perf_counter()
            h, t_state = args[0], args[1]
            ctrl_v = args[2:n_theta]
            seed_arg = args[n_theta:]
            fields = _fields(h, t_state, ctrl_v)
            with be.host_lock:  # three calls, one linearization: atomic
                _n_log = len(getattr(be, "solve_log", None) or ())
                u_file = be.solve(
                    fields,
                    seed=(tuple(np.asarray(s) for s in seed_arg) if seed_arg else None),
                )
                _t_solved = time.perf_counter()
                # `heating` reads the linearization `solve` just banked and raises if it is not this
                # state's, so the alignment is checked rather than assumed (MALI's own: fe_rk.F:291
                # solves before the thermal step).
                hx = be.heating(fields)
                _t_heat = time.perf_counter()
                lin = be.current_linearization()
                u_lay = np.asarray(
                    be.u_layers_from_nodes(jnp.asarray(lin["u"]), lin["fg"], lin["keep"])
                )
                _t_lay = time.perf_counter()
            out: tuple = (
                np.asarray(u_file, dtype=dtype),
                u_lay.astype(dtype),
                np.asarray(hx["heat_dissipation"], dtype=dtype),
                np.asarray(hx["basal_friction_flux"], dtype=dtype),
            )
            if n_seed:
                out = out + tuple(np.asarray(s, dtype=dtype) for s in cast("tuple", be.last_seed))
            host_ticks(be, _n_log, _t0, _t_solved, _t_heat, _t_lay)
            return out

        # ---- the adjoint: `_build_thermal_node`'s `host_pullback`, copied --------
        def host_adjoint(*args: "np.ndarray") -> tuple:
            h, t_state = args[0], args[1]
            ctrl_v = args[2:n_theta]
            seed_out, cts = args[n_theta:n_prim], args[n_prim:]
            grads = be.adjoint(
                np.asarray(cts[0]),
                wrt=wrt,
                fields=_fields(h, t_state, ctrl_v),
                guess=_guess(seed_out),
                thermal_cotangents=_thermal_cots(cts),
                **_seed_cot_kw(cts),
            )
            return _theta_out(grads)

        # ---- the tangent: one solve, four channels off one `du` -------------------
        def host_tangent(*args: "np.ndarray", moving: tuple) -> tuple:
            h, t_state = args[0], args[1]
            ctrl_v = args[2:n_theta]
            seed_out, dtheta = args[n_theta:n_prim], args[n_prim:]
            du_file = np.asarray(
                be.tangent(
                    _direction(dtheta, moving),
                    fields=_fields(h, t_state, ctrl_v),
                    guess=_guess(seed_out),
                    thermal=True,
                )
            )
            du_lay, d_heat, d_flux = cast("tuple", be.last_tangent_thermal)
            out: tuple = (
                du_file.astype(dtype),
                np.asarray(du_lay, dtype=dtype),
                # the backend's (cell, layer) -> the node's (layer, cell)
                np.ascontiguousarray(np.asarray(d_heat).T).astype(dtype),
                np.asarray(d_flux, dtype=dtype),
            )
            if n_seed:
                out = out + (np.asarray(be.last_tangent_seed, dtype=dtype),)
            return out

        # ---- the HVP; the cotangent's tangent rides it ----------------------------
        def _split_second_order(args: tuple, moving: tuple, with_dct: bool) -> tuple:
            h, t_state = args[0], args[1]
            ctrl_v = args[2:n_theta]
            seed_out = args[n_theta:n_prim]
            cts = args[n_prim : n_prim + n_ct]
            n_dir = len(moving)
            dtheta = args[n_prim + n_ct : n_prim + n_ct + n_dir]
            dcts = args[n_prim + n_ct + n_dir :] if with_dct else ()
            return h, t_state, ctrl_v, seed_out, cts, dtheta, dcts

        def _dct_kw(dcts: tuple) -> dict:
            # the cotangent's tangent: the same four channels, marshalled the same way
            if not len(dcts):
                return {}
            kw = {"seed_dot": np.asarray(dcts[0]), "thermal_cotangents_dot": _thermal_cots(dcts)}
            if carries_seed_cot:
                kw["seed_cotangent_dot"] = np.asarray(dcts[n_main])
            return kw

        def host_hvp(*args: "np.ndarray", moving: tuple, with_dct: bool = False) -> tuple:
            h, t_state, ctrl_v, seed_out, cts, dtheta, dcts = _split_second_order(
                args, moving, with_dct
            )
            with be.host_lock:
                d = be.hvp(
                    np.asarray(cts[0]),
                    _direction(dtheta, moving),
                    wrt=wrt,
                    fields=_fields(h, t_state, ctrl_v),
                    guess=_guess(seed_out),
                    thermal_cotangents=_thermal_cots(cts),
                    reuse_tangent=True,
                    **_seed_cot_kw(cts),
                    **_dct_kw(dcts),
                )
            return _theta_out(d)

        # ---- the fused backward step: one host call --------------------------------
        def host_adjoint_jvp(*args: "np.ndarray", moving: tuple, with_dct: bool = False) -> tuple:
            h, t_state, ctrl_v, seed_out, cts, dtheta, dcts = _split_second_order(
                args, moving, with_dct
            )
            with be.host_lock:
                g, d = be.adjoint_jvp(
                    np.asarray(cts[0]),
                    _direction(dtheta, moving),
                    wrt=wrt,
                    fields=_fields(h, t_state, ctrl_v),
                    guess=_guess(seed_out),
                    thermal_cotangents=_thermal_cots(cts),
                    reuse_tangent=True,
                    **_seed_cot_kw(cts),
                    **_dct_kw(dcts),
                )
            return (*_theta_out(g), *_theta_out(d))

        solve_p, tangent_p, adjoint_p, hvp_p, adjoint_jvp_p = primitive_family(
            THERMAL_PRIMITIVE_PREFIX,
            (host_solve, host_tangent, host_adjoint, host_hvp, host_adjoint_jvp),
            out_specs=specs + seed_specs,
            theta_specs=theta_specs,
            seed_specs=seed_specs,
            n_seed=n_seed,
            carries_seed_cot=carries_seed_cot,
            movable=movable,
            modes=modes,
            capabilities=caps,
            # the backward step's shape, read through the one resolver at node build (the replaced
            # shape stays selectable)
            fused=backward_fusion() == "fused",
        )

        def thermal_node(h: "jax.Array", t_state: "jax.Array", *rest: "jax.Array") -> tuple:
            return tuple(solve_p.bind(h, t_state, *rest))

        cast("Any", thermal_node).primitives = (solve_p, tangent_p, adjoint_p, hvp_p, adjoint_jvp_p)
        return thermal_node

    def initial_seed(self) -> tuple:
        """The backend's cold seed.

        Returns:
            The seed.
        """
        return tuple(jnp.asarray(s) for s in self.backend.initial_seed())

    def close(self) -> None:
        """Close the backend."""
        self.backend.close()


def fo_thermal_velocity_process(
    solver: "FOSolver", state0: "ModelState", params: dict | None = None
) -> "Process":
    """The coupled velocity process on the owned solver.

    The coupled velocity process on the owned solver, and it severs neither edge of the
    thermomechanical feedback.

    The physics. Thermomechanical coupling is a positive feedback: warm ice is softer, flows faster,
    dissipates more energy as heat, gets warmer. It is a loop with two edges, and the MALI backend
    cuts both: ``temperature`` cannot be registered as a distributed parameter (an element-rank
    field; the ``temperature`` refusal), so ``T -> u`` is severed, and MALI's detached thermal
    adjoint drops the ``u_layer`` / ``heat_dissipation`` / ``basal_friction_flux`` output cotangents
    (the ``thermal_output_cotangents`` refusal), so ``u -> heating -> T`` is severed too. Neither
    cut is needed here:

    * ``T -> u``: T is an ordinary traced argument of FO's residual, so the node's backward returns
      a real ``t_bar`` rather than ``zeros_like``;
    * ``u -> heating``: the heating is ordinary traced JAX over the same ``u*`` the momentum
      residual converged (:meth:`FOBackend.heating_from_nodes`), so ``jax.vjp`` carries it, and the
      solve's ``u*`` output cotangent is carried rather than dropped (``FOBackend.adjoint``'s
      ``seed_cotangent``, which rides the same transpose solve because the adjoint is linear in its
      cotangent).

    How ``u*`` leaves the callback, which is the one design constraint. The heating needs u at FEM
    nodes (the strain rate is a 3-D gradient over wedges), and node space deliberately never crosses
    the callback boundary: its size changes when the FEM grid regenerates and ``pure_callback``
    declares fixed output shapes. So ``u*`` rides the shape-stable cell x interface channel: the
    same channel the warm seed uses, and the same scatter/gather pair (``seed_from_nodes`` /
    ``seed_to_nodes``, one index function so the two directions cannot drift). The cell count never
    changes on regeneration.

    The precondition, and it is a property of the fixture rather than of this code. The FEM
    structure (``grid``, ``fg``, ``keep``, ``cell_m``, ``sel``) is taken once from ``state0`` and
    closed over, because a traced loop cannot rebuild it (``state.H`` is a tracer inside
    ``lax.scan``). That is correct on a window whose dynamic mask does not change and silently wrong
    on one that flips, so a reader must not infer generality; :meth:`FOSolver.solve_thermal` is the
    un-frozen path.

    What is held constant over the window, stated rather than implied: ``bed``, ``muFriction`` and
    ``stiffnessFactor`` come from ``state0``'s theta and are not re-read per step. H and T are the
    evolving fields; a control on mu would need it passed through here.

    Args:
        solver: The FO solver.
        state0: The state the FEM structure is taken from.
        params: The solver's parameters, or None.

    Returns:
        The process.

    Raises:
        NotImplementedError: If the deck's viscosity does not read temperature.
    """
    import jax

    from jaxmali.solver.fo.assembly import fo_state_fields

    be = solver.backend
    file_map = solver.get_file_map()
    dtype = jnp.float64

    h0 = np.asarray(state0.H, dtype=np.float64)
    t0 = np.asarray(state0.T, dtype=np.float64)  # (n_layers, n_cells), file order
    theta0 = be.theta({"thickness": h0, "temperature": t0.T})
    grid, _ff0, fg = be.construct(theta0)
    keep, cell_m, sel = be.edge_semantics(theta0)
    bed0, mu0 = theta0["bedTopography"], theta0["muFriction"]
    stiff0 = theta0["stiffnessFactor"]
    n_file = int(be.n_file_edges)
    seed_shape = (int(be.static.h_file.size), int(be.static.n_if), 2)
    u_spec = jax.ShapeDtypeStruct((n_file,), dtype)
    seed_spec = jax.ShapeDtypeStruct(seed_shape, dtype)
    h_spec = jax.ShapeDtypeStruct(h0.shape, dtype)
    t_spec = jax.ShapeDtypeStruct(t0.shape, dtype)
    # T is registered only on a temperature-based deck (FOBackend narrows the table per template),
    # so the wrt list is derived rather than assumed: asking for an undeclared name raises, which is
    # the behaviour wanted on a constant-A deck.
    wrt = tuple(n for n in ("thickness", "temperature") if n in be.capabilities.differentiable)
    if "temperature" not in wrt:
        raise NotImplementedError(
            "fo_thermal_velocity_process needs a TEMPERATURE-BASED deck: this "
            "template's viscosity does not consume temperature, so dJ/dT through the "
            "solve is structurally zero and a coupled process here would promise a "
            "feedback that cannot exist. Use velocity_process instead."
        )

    def host(h: "np.ndarray", t_state: "np.ndarray") -> "tuple[np.ndarray, np.ndarray]":
        u_file = be.solve(
            {"thickness": np.asarray(h), "temperature": np.asarray(t_state).T},
            seed=None,
        )
        seed = cast("tuple", be.last_seed)
        return np.asarray(u_file, dtype=np.float64), np.asarray(seed[0], dtype=np.float64)

    def host_pullback(
        cot_u: "np.ndarray", cot_seed: "np.ndarray", h: "np.ndarray", t_state: "np.ndarray"
    ) -> tuple:
        fields = {"thickness": np.asarray(h), "temperature": np.asarray(t_state).T}
        grads = be.adjoint(
            np.asarray(cot_u),
            wrt=wrt,
            fields=fields,
            seed_cotangent=np.asarray(cot_seed),
        )
        return (
            np.asarray(grads["thickness"], dtype=np.float64),
            np.asarray(grads["temperature"], dtype=np.float64).T,
        )

    @jax.custom_vjp
    def thermal_node(h: "jax.Array", t_state: "jax.Array") -> "tuple[jax.Array, jax.Array]":
        return jax.pure_callback(host, (u_spec, seed_spec), h, t_state)

    def fwd(h: "jax.Array", t_state: "jax.Array") -> tuple:
        return thermal_node(h, t_state), (h, t_state)

    def bwd(res: tuple, cots: tuple) -> tuple:
        h, t_state = res
        cot_u, cot_seed = cots
        h_bar, t_bar = jax.pure_callback(
            host_pullback, (h_spec, t_spec), cot_u, cot_seed, h, t_state
        )
        return h_bar, t_bar

    thermal_node.defvjp(fwd, bwd)

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        if state.T is None:
            raise ValueError(
                "the thermal velocity process reads the temperature, and the state has none"
            )
        u_file, seed = thermal_node(state.H, state.T)
        # Traced from here. u* on the shape-stable channel -> nodes by the same gather the warm seed
        # uses; the fields and coords rebuilt from theta at the frozen structure, exactly as the
        # adjoint's own sweep does.
        u_nodes = be.seed_to_nodes_traced(seed, fg)
        ff, coords = fo_state_fields(
            be.static,
            fg,
            cell_m,
            thickness=state.H,
            bed_topography=bed0,
            mu_friction=mu0,
            temperature=state.T.T,
            stiffness_factor=stiff0,
            selection=sel,
        )
        heat, _dv, flux = be.heating_from_nodes(u_nodes, grid, ff, fg, coords=coords)
        u_lay = be.u_layers_from_nodes(u_nodes, fg, keep)[:, file_map]
        return state.with_(
            u_edge=jnp.asarray(u_file)[file_map],
            u_layer=u_lay,
            heat_dissipation=heat.T,
            basal_friction_flux=flux,
        )

    cast("Any", process).refreshes_velocity = True  # solver/base.velocity_process's declaration
    return process


def fo_forward_thermal_velocity_process(
    solver: "FOSolver", params: dict | None = None
) -> "Process":
    """The coupled velocity process a run uses.

    One FO solve at ``(H, T)`` per step on the un-frozen path, filling ``u_edge`` and the three
    same-step thermal diagnostics ``conservation/energy.temperature_process`` consumes.

    The forward twin of :func:`fo_thermal_velocity_process`. That one freezes the FEM structure at
    ``state0``; this one regenerates the structure every step, so it holds on a transient whose
    margin moves. Its derivatives go through :meth:`FOSolver.solve_thermal`'s node.

    Seed handling is ``solver/base.velocity_process``'s contract verbatim: with
    ``state.solver_seed`` threaded the node returns the converged iterate and it rides the carry, so
    the warm start is the same one the velocity-only path gets and the Newton counts stay
    comparable.

    Args:
        solver: The FO solver.
        params: The solver's parameters, or None.

    Returns:
        The process.
    """
    from jaxmali.solver.base import params_from_controls

    def process(
        mesh: "Mesh",
        config: "Config",
        state: "ModelState",
        controls: "Controls",
        dt: float,
        t: "jax.Array",
    ) -> "ModelState":
        # The model's controls reach the solve here, as the node's traced fields, by the one binding
        # in `solver/base.py` (`params_from_controls`): the same one the velocity-only process uses.
        out = solver.solve_thermal(
            mesh, state, params_from_controls(params if params is not None else {}, controls)
        )
        u_edge, u_layer, dissip, fric = out[0], out[1], out[2], out[3]
        new = state.with_(
            u_edge=u_edge,
            u_layer=u_layer,
            heat_dissipation=dissip,
            basal_friction_flux=fric,
        )
        if state.solver_seed is None:
            return new
        return new.with_(solver_seed=tuple(out[4:]))

    cast("Any", process).refreshes_velocity = True  # solver/base.velocity_process's declaration
    # an SSP-RK stage's solve takes the step start's masks from `state.mask_thickness`
    # (`solve_thermal`): the declaration `model`'s RK step reads
    cast("Any", process).stage_masks = "held"
    return process
