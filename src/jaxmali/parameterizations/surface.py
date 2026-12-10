"""The surface climate's state-derived corrections: MALI's lapse-rate corrections.

MALI's elevation (lapse-rate) corrections to the surface mass balance and the air temperature,
``li_apply_atm_lapse_rate`` (MALI 175ca1c47, ``mpas_li_advection.F:1119-1178``)::

    dz = upperSurface - surfaceElevationRef
    sfcMassBalGradientCorrection = sfcMassBalLapseRate * dz
    surfaceAirTemperatureApplied = surfaceAirTemperature + surfaceAirTemperatureLapseRate * dz

computed once a step, at its start (``mpas_li_time_integration_fe_rk.F:265``, before the thermal
solve and the advection), from the upper surface the previous step left (``:838``,
`extent.upper_surface`). The SMB the mass balance applies is ``sfcMassBal + correction`` in MALI's
units (``:961``), masked and capped by the mass step and converted to the model's units after the
sum; the applied air temperature is the thermal solve's boundary (``mpas_li_thermal.F:919``) and the
new ice's surface tracer (``mpas_li_advection.F:1348``). MALI refuses a negative reference surface
(``:1163-1167``), and so does :func:`lapsed_forcing`.

A closure, not a forcing: the correction reads the upper surface, i.e. the state, so it cannot live
in `forcing/`, whose exports take no state. The fields it corrects and its rates are forcing, read
by the stream rule (`forcing.streams.case_forcing`'s ``lapse``).

Every consumer reads a corrected field through `core.state.forcing_at`, at the state it is handed:
in the forward-Euler step the thermal solve and the mass step both see the step's starting thickness
(the solve moves only the temperature), which is MALI's. A multi-stage step holds the correction at
the step's start (MALI's RK3).

The product is held, as MALI's build forms it: rounded, then added. XLA:CPU contracts ``a + b * c``
into one fused multiply-add, which rounds once, so the product is materialised
(`conservation/energy.py`'s idiom).
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, Any, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from jaxmali.core.state import forcing_at
from jaxmali.parameterizations.extent import upper_surface

if TYPE_CHECKING:
    from typing import TypedDict

    from jaxmali.core.config import Config
    from jaxmali.core.state import ModelState, Provider

    #: the fields both lapsed forcings share
    _LapseShared = TypedDict(
        "_LapseShared",
        {
            "reference": jax.Array,
            "bed_topography": jax.Array,
            "rho_ice": float,
            "rho_ocean": float,
            "sea_level": float,
        },
    )


def _held(x: ArrayLike) -> jax.Array:
    return jnp.where(x == x, x, 0.0)  # # materialised: no fused multiply-add across it


def lapse_correction(
    rate: jax.Array | np.ndarray,
    upper: jax.Array | np.ndarray,
    reference: jax.Array | np.ndarray,
) -> jax.Array | np.ndarray:
    """MALI's correction ``rate * (upperSurface - surfaceElevationRef)`` (``:1169``, ``:1172``).

    Args:
        rate: The field's lapse rate, in its units per metre.
        upper: The upper surface [m].
        reference: The reference surface ``surfaceElevationRef`` [m].

    Returns:
        The correction in the field's units, an array of its arguments' kind.
    """
    return rate * (upper - reference)


@dataclasses.dataclass(frozen=True)
class LapsedField:
    """A forcing corrected by MALI's lapse rule, read by `core.state.forcing_at` at a state.

    ``base`` and ``rate`` are providers (a ``t -> field`` provider or a
    `forcing.streams.ClockedField`) in MALI's units, ``reference`` the static
    ``surfaceElevationRef`` [m], and ``to_model`` the unit conversion applied after the sum
    (``None``: the units are the model's).
    """

    base: Any
    rate: Any
    reference: Any
    bed_topography: Any
    rho_ice: float
    rho_ocean: float
    sea_level: float = 0.0
    to_model: Any = None

    def in_mali_units(
        self, state: ModelState, t: ArrayLike, dt: ArrayLike | None = None
    ) -> jax.Array:
        """The corrected field in MALI's units.

        The field is ``base + held(rate * (s - reference))``, MALI's
        ``sfcMassBal + sfcMassBalGradientCorrection`` (``:961``) or applied air temperature.

        ``s`` is the step start's upper surface: MALI applies the lapse rule once a step,
        ``li_apply_atm_lapse_rate`` at ``fe_rk.F:265``, before the grounded face melt at ``:288``,
        and stores the result for the step, so its thermal solve and every stage's mass balance read
        the surface the step began with. Under a face melt that is the thickness the face melt
        records before it ablates (``ModelState.melt_draft_thickness``); the state's own without
        one. Where the face melt empties a film over the ocean the two differ by the whole draft
        (the bed against sea level), and the correction by its sign.

        Read with the step's ``dt`` under a step rule (``base`` and ``rate`` are then
        `forcing.streams.StepMeanField`'s), the correction from the step start's surface is added to
        each record the step spans, before the consumer's law; without one, or on a provider with no
        step mean, it is the record in force corrected.

        Args:
            state: The state whose step start's surface the correction reads.
            t: The step's start [yr].
            dt: The step's length [yr] under a step rule; not given for the record in force.

        Returns:
            The corrected field.
        """
        corr = self.correction(state, t, dt)
        mean = getattr(self.base, "step_mean", None)
        if mean is not None and dt is not None:
            return mean(t, dt, offset=corr)
        return forcing_at(state, self.base, t) + corr

    def correction(self, state: ModelState, t: ArrayLike, dt: ArrayLike | None = None) -> jax.Array:
        """MALI's held ``rate * (s - reference)`` at the step start's surface.

        The surface is the one :meth:`in_mali_units` names, and the rate the one in force (its step
        mean under a step rule).

        Args:
            state: The state whose step start's surface the correction reads.
            t: The step's start [yr].
            dt: The step's length [yr] under a step rule; not given for the record in force.

        Returns:
            The correction, in MALI's units.
        """
        h = state.H
        if getattr(state, "melt_draft_thickness", None) is not None:
            h = cast("jax.Array", state.melt_draft_thickness)
        s = upper_surface(
            h,
            self.bed_topography,
            rho_ice=self.rho_ice,
            rho_ocean=self.rho_ocean,
            sea_level=self.sea_level,
        )
        return _held(lapse_correction(forcing_at(state, self.rate, t, dt), s, self.reference))

    def step_parts(
        self, state: ModelState, t: ArrayLike, dt: ArrayLike
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """`forcing.streams.StepMeanField.step_parts` of the record, in MALI's units.

        The step's correction is added to each interval's record before the law.

        Args:
            state: The state whose step start's surface the correction reads.
            t: The step's start [yr].
            dt: The step's length [yr].

        Returns:
            ``(inside, record, shares, per_interval)``.
        """
        return self.base.step_parts(t, dt, offset=self.correction(state, t, dt))

    def at_state(self, state: ModelState, t: ArrayLike, dt: ArrayLike | None = None) -> jax.Array:
        """The corrected field in the model's units (`to_model` after MALI's sum).

        The SMB's conversion runs in-trace, where XLA:CPU divides by a constant as a multiply by
        its reciprocal (and under `jax.jit` folds ``/ rho * SPY`` into one constant): within 2 ulp
        of the stream rule's numpy conversion.

        Args:
            state: The state whose step start's surface the correction reads.
            t: The step's start [yr].
            dt: The step's length [yr] under a step rule; not given for the record in force.

        Returns:
            The corrected field.
        """
        value = self.in_mali_units(state, t, dt)
        return value if self.to_model is None else self.to_model(value)


def lapsed_forcing(
    lapse: dict, *, sat: Provider | ArrayLike, bed_topography: ArrayLike, config: Config
) -> "tuple[LapsedField, LapsedField]":
    """The case's SMB and air temperature under ``config_apply_smb_sat_lapse_rate``.

    Both are read from the stream rule's ``lapse`` fields and the air temperature the case reads.

    Args:
        lapse: The stream rule's lapse fields: ``sfc_mass_bal``, ``smb_rate``, ``sat_rate`` and
            ``reference``.
        sat: The air temperature: a provider, or the grid's static field.
        bed_topography: The bed [m].
        config: The case's configuration, for its densities and sea level.

    Returns:
        ``(smb, sat)``: the SMB [m ice/yr] and the air temperature [K].

    Raises:
        ValueError: ``surfaceElevationRef`` has a negative value, which MALI refuses.
    """
    from jaxmali.forcing.smb import smb_ice_equivalent

    reference = np.asarray(lapse["reference"], dtype=np.float64)
    if reference.min() < 0.0:
        raise ValueError(
            "surfaceElevationRef contains negative values — MALI refuses the run "
            "(mpas_li_advection.F:1163-1167: 'All values must be >= 0')"
        )
    if not (callable(sat) or hasattr(sat, "clock_slot")):
        field = jnp.asarray(sat)

        def sat(
            t: ArrayLike, _f: jax.Array = field
        ) -> jax.Array:  # the grid's field, as a provider
            return _f

    common: _LapseShared = dict(
        reference=jnp.asarray(reference),
        bed_topography=jnp.asarray(bed_topography),
        rho_ice=config.rho_ice,
        rho_ocean=config.rho_ocean,
        sea_level=config.sea_level,
    )
    smb = LapsedField(
        base=lapse["sfc_mass_bal"],
        rate=lapse["smb_rate"],
        to_model=functools.partial(smb_ice_equivalent, rho_ice=config.rho_ice),
        **common,
    )
    return smb, LapsedField(base=sat, rate=lapse["sat_rate"], **common)
