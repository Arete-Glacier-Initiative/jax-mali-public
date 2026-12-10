"""Model state pytree: the ``lax.scan`` carry.

Prognostic: thickness ``H``, and temperature ``T`` conditionally, by MALI's own switch
(``config_thermal_solver``): 'none' leaves temperature a static field (bed-topography class: it
carries nothing between steps), so ``T`` is ``None`` and stays out of the carry; the prognostic
thermal configuration puts the (n_levels, n_cells) field in, so a static-thermal configuration's
carry is unchanged by construction. Velocity ``u_edge`` is *diagnostic* (quasi-static): cached from
the last solve for output/warm-start, never a gradient-carrying state.
"""

from collections.abc import Callable, Collection
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike, DTypeLike

if TYPE_CHECKING:
    from typing import Any, TypeAlias

    from jaxmali.forcing.streams import ClockedField, StepMeanField
    from jaxmali.parameterizations.surface import LapsedField

    #: A forcing provider: a ``t -> field`` callable, or a field `forcing_at` reads at a state.
    Provider: TypeAlias = (
        Callable[[ArrayLike], jax.Array] | ClockedField | StepMeanField | LapsedField
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ModelState:
    """State on an MPAS mesh. All arrays are cell- or edge-indexed JAX arrays."""

    H: jax.Array  # (n_cells,) ice thickness [m] — prognostic
    u_edge: jax.Array  # (n_edges,) edge-normal velocity [m/yr] — diagnostic cache
    # Solver-native warm-seed tuple: the converged iterate the next solve re-enters from, threaded
    # through the graph so warm mode is pure and restart-bitwise (its VJP is exactly zero at
    # convergence: the IFT statement). Opaque at this layer: a tuple of arrays in the solver's own
    # layout, never interpreted above the protocol. None = the un-threaded configuration (a
    # backend-resident rolling seed). Initialize via the solver's ``initial_seed()`` (the cold seed,
    # so step 0 is identical to an unseeded first solve); checkpointed, since MALI's own restart
    # carries the same arrays (uReconstructX/Y).
    solver_seed: tuple | None = field(default=None)
    T: jax.Array | None = field(default=None)  # (n_levels, n_cells) [K], surface-first;
    # None = static thermal configuration (config_thermal_solver 'none')
    #
    # Coupled-thermal diagnostics: the velocity solve's same-step exports, consumed by
    # temperature_process within the same step (MALI's alignment: the thermal solve uses heating
    # from the velocity solved at this state). None outside the coupled configuration; deliberately
    # Not checkpointed: the step recomputes them before any consumer runs.
    u_layer: jax.Array | None = field(default=None)  # (n_levels, n_edges) [m/yr]
    heat_dissipation: jax.Array | None = field(default=None)  # (n_levels, n_cells) [deg/s]
    basal_friction_flux: jax.Array | None = field(default=None)  # (n_cells,) [W/m^2]
    # Prognostic thermal companions (MALI carries both as restart variables; T[-1] is no surrogate
    # for basal_T, its error concentrating at the bed):
    basal_T: jax.Array | None = field(default=None)  # (n_cells,) [K]
    basal_water: jax.Array | None = field(default=None)  # (n_cells,) [m]
    # The thermal solve's mass feedback (config_thermal_calculate_bmb):
    # grounded melt + drained internal melt, [m/yr ice], <= 0 melting.
    thermal_bmb: jax.Array | None = field(default=None)  # (n_cells,)
    # ... and the same without the drained internal melt: what MALI applies where a stage's
    # advection leaves the column at or below config_thermal_thickness
    # (`mpas_li_advection.F:593-602`, `conservation.mass.DrainedBasalMassBalance`). Set with
    # `thermal_bmb`, and None exactly where it is.
    thermal_bmb_undrained: jax.Array | None = field(default=None)  # (n_cells,)
    # The forcing clock: each recurring forcing stream's last read time [s since the case start], in
    # the order of `forcing.streams.CaseForcing.streams`: the start, or the end of the latest step
    # that crossed the stream's alarm grid (MALI reads at a step's end, `mpas_li_core.F:489-502`),
    # so the record in force is a quantity of the step sequence. None when the case has no such
    # stream (the carry is unchanged). Set to the run's start by `Model.run` (MALI re-reads at a
    # restart's start too) and deliberately not checkpointed; never differentiated.
    forcing_clock: jax.Array | None = field(default=None)  # (n_recurring_streams,)
    # The held masks' thickness: the thickness the step's masks were computed at, for a stage whose
    # masks are held. MALI computes them once before its SSP-RK stages and resets them before each
    # stage's solve (`fe_rk.F:318`, `:557-560`, `updateMask = .false.`), so a stage's solve and
    # transport take their masks from it and their geometry from ``H``. None = the state's own masks
    # (every step outside an RK stage). Set by the RK integrator for its stages only and cleared
    # before the step returns, so the carry is unchanged; never differentiated, never checkpointed.
    mask_thickness: jax.Array | None = field(default=None)  # (n_cells,) [m]
    # The face melt's CFL bound: MALI's ``faceMeltingCFLdt``, the largest step the last face melt's
    # ablation allows (`mpas_li_calving.F:3234-3236`), which the next step's timestep reads
    # (``set_timestep``, `fe_rk.F:979-981`, `:1419-1425`, before that step's face melt runs). MALI's
    # Registry default 1e16 s at a start: neither the input nor the restart stream carries it, so it
    # is deliberately not checkpointed. None = no face melt in the composition (the carry is
    # unchanged); never differentiated.
    face_melt_cfl_s: jax.Array | None = field(default=None)  # () [s]
    # The shelf melt's draft under a grounded face melt: the thickness before the step's face melt.
    # MALI's floating melt reads its draft from `lowerSurface`, which `li_update_geometry` refreshes
    # at a velocity solve (`mpas_li_velocity.F:340`) and the face melt does not, and its active set
    # from the cell mask after the face melt; under exactly that timing MALI's raw melt is
    # reproduced bitwise at every cell of its fixture. Written by the face melt each step, read by
    # the ISMIP6 law and by the lapse rule (MALI corrects the SMB and air temperature at the step
    # start's surface, `fe_rk.F:265`, before the face melt,
    # `parameterizations.surface.LapsedField`); None without a face melt (the carry is unchanged),
    # started at the case's thickness by `Model.from_case`; never checkpointed.
    melt_draft_thickness: jax.Array | None = field(default=None)  # (n_cells,) [m]
    # MALI's damage under `config_calculate_damage`: the prognostic tracer `li_calculate_damage`
    # sources and the step's advection carries, and its running maximum (the restart's `damageMax`).
    # Nothing reads it back under the constraints that admit it (the rheology coupling off, no
    # damage calving), so it is opened, like the diagnostics, by a writer whose streams read it:
    # None = the carry, and the step's program, unchanged.
    damage: jax.Array | None = field(default=None)  # (n_cells,) [1]
    damage_max: jax.Array | None = field(default=None)  # (n_cells,) [1]
    # the step's Nye damage, from its source to its finalize (after continuity); never checkpointed
    damage_nye: jax.Array | None = field(default=None)  # (n_cells,) [1]
    # The step's diagnostics: MALI's per-step fields that only a step knows and an output stream the
    # case declares reads (the applied surface and basal balances, each layer's edge flux summed
    # down the column, the thickness before and after continuity, the calving, restore and face-melt
    # removals), keyed by the name `DIAGNOSTIC_FIELDS` gives, in model units. Zeroed at each step's
    # start by the model and filled by the processes that compute them; None = no stream reads them
    # (the carry, and every process's program, unchanged). Never checkpointed, never differentiated.
    diagnostics: dict | None = field(default=None)

    def with_(self, **updates: object) -> "ModelState":
        """Functional update (frozen dataclass).

        Args:
            **updates: The fields to replace, by name.

        Returns:
            The state with ``updates`` in place of its fields.
        """
        return replace(self, **cast("dict[str, Any]", updates))

    def with_diagnostics(self, add: bool = False, **fields: ArrayLike) -> "ModelState":
        """The state with ``fields`` recorded in its step's diagnostics.

        Under ``add`` each field is added to what the step recorded so far (MALI accumulates its
        calving thickness over every removal of a step, `mpas_li_calving.F:646` …); otherwise it
        is set. A diagnostic the model did not open for this step, which no stream reads, is
        dropped; a name that is no step diagnostic is refused, since a misspelt name would vanish.

        Args:
            add: Whether each field adds to the step's record rather than setting it.
            **fields: The diagnostics to record, by their `DIAGNOSTIC_FIELDS` names.

        Returns:
            The state with its diagnostics recorded; itself when no stream reads them.

        Raises:
            KeyError: A name is not in `DIAGNOSTIC_FIELDS`.
        """
        if self.diagnostics is None:
            return self
        unknown = set(fields) - set(self.diagnostics)
        if unknown:
            # only the fields a declared stream reads are opened; a process records the rest freely
            fields = {k: v for k, v in fields.items() if k in self.diagnostics}
            stray = sorted(unknown - set(DIAGNOSTIC_FIELDS))
            if stray:
                raise KeyError(f"not a step diagnostic: {stray} (DIAGNOSTIC_FIELDS)")
        d = dict(self.diagnostics)
        for k, v in fields.items():
            d[k] = d[k] + v if add else jnp.broadcast_to(v, d[k].shape).astype(d[k].dtype)
        return replace(self, diagnostics=d)

    def save(self, path: str) -> None:
        """Checkpoint to ``.npz``.

        The restart gate: a run resumed from this must be bitwise identical to the continuous run.
        Resume with the continued time axis, ``forward(..., t0=k*dt)``.

        Args:
            path: The file to write.
        """
        import numpy as np

        arrays = {"H": np.asarray(self.H), "u_edge": np.asarray(self.u_edge)}
        # Prognostic thermal state checkpoints too (MALI restart variables), and the damage MALI's
        # restart carries when it is open; same-step diagnostics (u_layer, heating) are recomputed
        # by the step.
        for name in ("T", "basal_T", "basal_water", "damage", "damage_max"):
            value = getattr(self, name)
            if value is not None:
                arrays[name] = np.asarray(value)
        # The threaded warm seed checkpoints as well: it is exactly what MALI's own restart carries
        # (uReconstructX/Y), and it is what makes a warm resume bitwise.
        if self.solver_seed is not None:
            for i, s in enumerate(self.solver_seed):
                arrays[f"solver_seed_{i}"] = np.asarray(s)
        np.savez(path, **cast("dict[str, Any]", arrays))

    @classmethod
    def load(cls, path: str) -> "ModelState":
        """A state from a checkpoint `ModelState.save` wrote.

        Args:
            path: The ``.npz`` file to read.

        Returns:
            The checkpointed state; a field the checkpoint does not carry is ``None``.
        """
        import jax.numpy as jnp
        import numpy as np

        with np.load(path) as data:
            optional: dict[str, Any] = {
                name: jnp.asarray(data[name])
                for name in ("T", "basal_T", "basal_water", "damage", "damage_max")
                if name in data
            }
            seed_keys = sorted(
                (k for k in data.files if k.startswith("solver_seed_")),
                key=lambda k: int(k.rsplit("_", 1)[1]),
            )
            if seed_keys:
                optional["solver_seed"] = tuple(jnp.asarray(data[k]) for k in seed_keys)
            return cls(H=jnp.asarray(data["H"]), u_edge=jnp.asarray(data["u_edge"]), **optional)


#: The step's diagnostics, each with its location and units: what a process records with
#: ``ModelState.with_diagnostics`` and the adapter turns into MALI's variables
#: (`solver.mali.fields`). The name is MALI's where the field is MALI's own; the rest are the step's
#: quantities MALI's own fields are formed from (cited where they are formed).
DIAGNOSTIC_FIELDS: dict[str, tuple[str, str]] = {
    "sfcMassBalApplied": ("cell", "m/yr of ice: the surface balance the step applied"),
    "basalMassBalApplied": ("cell", "m/yr of ice: the basal balance the step applied"),
    "layerThicknessEdgeFluxSum": (
        "edge",
        "m^2/yr: sum over layers of the edge-normal layer thickness flux per unit edge length "
        "(MALI's layerThicknessEdgeFlux, mpas_li_advection.F:665-675)",
    ),
    "thicknessBeforeContinuity": ("cell", "m: the thickness the step's transport starts from"),
    "thicknessAfterContinuity": ("cell", "m: the thickness after transport and the balances"),
    "calvingThickness": ("cell", "m: the step's removals by calving, islands and icebergs"),
    "calvingThicknessFromThreshold": ("cell", "m: the step's removal by a threshold calving law"),
    "restoreThickness": ("cell", "m: the thickness the restored front added"),
    "faceMeltingThickness": ("cell", "m: the step's grounded face melt"),
    "calvingVelocity": ("cell", "m/s: MALI's calvingVelocity, zeroed at the step's start"),
    "surfaceTemperature": ("cell", "K: the step's column's upper boundary, MALI's field"),
    "floatingBasalMassBal": ("cell", "kg m^-2 s^-1: the shelf melt law at the step's start"),
    "damage": ("cell", "1: the step's damage, where its calving law forms one"),
}


def open_diagnostics(
    names: Collection[str], n_cells: int, n_edges: int, dtype: DTypeLike | None = None
) -> dict[str, jax.Array]:
    """The step's diagnostics opened at zero for ``names`` (`DIAGNOSTIC_FIELDS`' keys).

    Args:
        names: The diagnostics to open.
        n_cells: The mesh's cell count.
        n_edges: The mesh's edge count.
        dtype: The arrays' type; float64 when not given.

    Returns:
        Each name's zeros at its location, the names in sorted order.

    Raises:
        KeyError: A name is not in `DIAGNOSTIC_FIELDS`.
    """
    import jax.numpy as jnp

    dtype = dtype or jnp.float64
    unknown = sorted(set(names) - set(DIAGNOSTIC_FIELDS))
    if unknown:
        raise KeyError(f"not a step diagnostic: {unknown}")
    size = {"cell": n_cells, "edge": n_edges}
    return {k: jnp.zeros(size[DIAGNOSTIC_FIELDS[k][0]], dtype) for k in sorted(names)}


def forcing_at(
    state: ModelState, provider: "Provider", t: ArrayLike, dt: ArrayLike | None = None
) -> jax.Array:
    """The forcing in force at ``state``'s place in the step sequence.

    A field of a recurring stream (`forcing.streams.ClockedField`, which names its clock slot) is
    read at its stream's last read time, ``state.forcing_clock``; any other provider is called at
    ``t``, so a composition with no recurring stream traces the program it did. A forcing corrected
    by the state (`parameterizations.surface.LapsedField`, which reads its own fields through this
    function) is read at ``state``. A provider with a ``step_mean``
    (`forcing.streams.StepMeanField`, under ``smb_step_rule = window_mean``) read with the step's
    ``dt`` is that step's mean; read without one it is the record in force. A corrected forcing
    read with ``dt`` takes it to its fields, which a step rule makes step means.

    Args:
        state: The state the forcing is read at.
        provider: The forcing.
        t: The step's start [yr].
        dt: The step's length [yr], for a step rule's mean; not given for the record in force.

    Returns:
        The forcing's field.
    """
    mean = getattr(provider, "step_mean", None)
    if mean is not None and dt is not None:
        return mean(t, dt)
    at_state = getattr(provider, "at_state", None)
    if at_state is not None:
        return at_state(state, t) if dt is None else at_state(state, t, dt)
    slot = getattr(provider, "clock_slot", None)
    if slot is None:
        return cast("Callable[[ArrayLike], jax.Array]", provider)(t)
    return cast("ClockedField", provider).at(cast("jax.Array", state.forcing_clock)[slot])


def forcing_parts(
    state: ModelState, provider: "StepMeanField | LapsedField", t: ArrayLike, dt: ArrayLike
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """A step rule's provider over the step's alarm-grid intervals.

    The parts are `forcing.streams.StepMeanField.step_parts`' ``(inside, record, shares,
    per_interval)``; a corrected forcing's are taken at ``state``.

    Args:
        state: The state a corrected forcing is read at.
        provider: A step rule's provider, or a corrected forcing over one.
        t: The step's start [yr].
        dt: The step's length [yr].

    Returns:
        ``(inside, record, shares, per_interval)``.
    """
    if getattr(provider, "at_state", None) is not None:
        return cast("LapsedField", provider).step_parts(state, t, dt)
    return cast("StepMeanField", provider).step_parts(t, dt)
