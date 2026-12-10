"""The step's diagnostics change nothing they do not add (unit, 0 solves).

MALI books, for every step, what the step applied and removed (`mpas_li_advection.F:954-1095`,
`fe_rk.F:554-579`, `mpas_li_calving.F:646`), and its output streams read those books. The model
keeps them in ``ModelState.diagnostics`` when a declared stream reads them (`core.state`,
``DIAGNOSTIC_FIELDS``), zeroed at each step's start (``fe_rk.F:210-212``) and filled by the
processes that compute them; ``None`` leaves every process's program as it was.

The rig is `test_traced_step_options.rig`'s patch (a grounded interior, a floating shelf flowing
toward an open-ocean front at U₀ = 1500 m/a, a monthly SMB stream), run on the adaptive scan (the
path the books are kept on) with the restored front, which removes the shelf's advance each step, so
the calving books are not empty.

The gate:
  (a) the trajectory with the books opened is bitwise the trajectory without: every slot's
      thickness, every step's dt, the final state;
  (b) the books close the step's budget: the thickness before continuity is the step's start,
      after it is ``before − dt·div(flux·dv) + dt·(SMB + BMB)`` applied, and the step's end is
      ``after − calvingThickness`` (the restore's removal), each to round-off;
  (c) the negative control: the restore's ``books_as`` declaration removed, its removal is no
      longer booked and (b)'s closure goes red (the injection asserted landed).
"""

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_adaptive_stepping as _AS
from test_traced_step_options import rig as rig  # pytest finds the fixture by this name
from test_traced_step_options import u_of

from jaxmali.conservation import mass as MS
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState, open_diagnostics
from jaxmali.mesh.operators import divergence
from jaxmali.model import forcing_read, forward
from jaxmali.parameterizations.front import restore_calving_front_process
from jaxmali.parameterizations.front_geometry import dynamic_bit
from jaxmali.solver.base import velocity_process

if TYPE_CHECKING:
    from typing import Any

    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Trajectory
    from jaxmali.parameterizations.extent import MaskAdjacency

jax.config.update("jax_enable_x64", True)

_BOOKS = (
    "sfcMassBalApplied",
    "basalMassBalApplied",
    "layerThicknessEdgeFluxSum",
    "thicknessBeforeContinuity",
    "thicknessAfterContinuity",
    "calvingThickness",
    "restoreThickness",
)


def _run(rig: dict, books: bool, restore: Callable[..., ModelState] | None = None) -> "Trajectory":
    """The rig's trajectory on the adaptive scan, over two intervals of eight steps.

    Args:
        rig: The patch, its start and its monthly SMB stream.
        books: Whether the step's books are opened.
        restore: The front's restore process, or none for the rig's own.

    Returns:
        The trajectory, observing each slot's thickness and books.
    """
    mesh, bed = rig["mesh"], rig["bed"]
    cfg = _AS.stepping_config(adaptive_force_interval=0.5, adaptive_cfl_fraction=0.8)

    def dyn(h: jax.Array) -> jax.Array:
        return dynamic_bit(h, bed, cfg, cast("MaskAdjacency", None))

    cont = MS.continuity_process(
        smb_fn=rig["smb"],
        layer_fractions=jnp.asarray([0.5, 0.5]),
        bed_topography=bed,
        layer_velocity_fn=lambda m_, s, c, t: jnp.stack([s.u_edge, s.u_edge]),
    )
    vel = velocity_process(lambda m_, s, c: u_of(rig, s.H, c, dyn(s.H), either=True))
    restore = restore or restore_calving_front_process(rig["h0"], bed)
    procs = (vel, cont, restore, forcing_read((rig["stream"],)))
    h0 = rig["h0"]
    u0 = u_of(rig, h0, rig["m0"], dyn(h0), either=True)
    st = ModelState(H=h0, u_edge=u0, forcing_clock=jnp.zeros(1))
    if books:
        st = st.with_(diagnostics=open_diagnostics(_BOOKS, rig["n"], int(mesh.n_edges)))
    return forward(
        mesh,
        cfg,
        st,
        rig["m0"],
        procs,
        t0=0.0,
        n_intervals=2,
        steps_per_interval=8,
        observe=lambda m, s: (s.H, s.diagnostics),
    )


def _transported(
    mesh: "Mesh", b: dict[str, np.ndarray], before: np.ndarray, dt: float
) -> np.ndarray:
    """The thickness the transport alone leaves: the step's start less the booked flux's divergence.

    Args:
        mesh: The patch's mesh.
        b: The step's books, by field.
        before: The thickness before continuity.
        dt: The step, in years.

    Returns:
        The thickness after the transport, before the balances are applied.
    """
    flux = jnp.asarray(b["layerThicknessEdgeFluxSum"]) * mesh.dv_edge
    transported = before - dt * np.asarray(divergence(mesh, flux))
    return transported


def _closure(rig: dict, traj: "Trajectory") -> np.ndarray:
    """Each live step's residuals against its books, relative to its largest thickness change.

    Args:
        rig: The patch, its start and its monthly SMB stream.
        traj: The booked trajectory.

    Returns:
        One row per live step: the residual of the step's start, of the transport and the balances,
        and of the calving, and the largest calving thickness.
    """
    mesh = rig["mesh"]
    hs, books = traj.observed
    live = np.asarray(traj.live)
    dts = np.asarray(traj.dts)
    h_prev = np.asarray(rig["h0"])
    res = []
    for k in np.flatnonzero(live):
        b = {key: np.asarray(v[k]) for key, v in books.items()}
        dt = float(dts[k])
        h_end = np.asarray(hs[k])
        before, after = b["thicknessBeforeContinuity"], b["thicknessAfterContinuity"]
        transported = _transported(mesh, b, before, dt)
        applied = dt * (b["sfcMassBalApplied"] + b["basalMassBalApplied"])
        scale = max(float(np.abs(h_end - h_prev).max()), 1.0)
        res.append(
            (
                float(np.abs(before - h_prev).max()) / scale,
                float(np.abs(after - (transported + applied)).max()) / scale,
                float(np.abs(h_end - (after - b["calvingThickness"])).max()) / scale,
                float(b["calvingThickness"].max()),
            )
        )
        h_prev = h_end
    return np.asarray(res)


def test_the_STEPs_BOOKS_change_nothing_they_do_not_add_and_close_its_budget(rig: dict) -> None:
    """The books change no thickness, step or state, and they close the step's budget.

    Args:
        rig: The patch, its start and its monthly SMB stream.
    """
    plain, booked = _run(rig, False), _run(rig, True)
    assert booked.observed[1] is not None and plain.observed[1] is None
    np.testing.assert_array_equal(np.asarray(plain.observed[0]), np.asarray(booked.observed[0]))
    np.testing.assert_array_equal(np.asarray(plain.dts), np.asarray(booked.dts))
    np.testing.assert_array_equal(np.asarray(plain.state.H), np.asarray(booked.state.H))
    res = _closure(rig, booked)
    assert res.shape[0] >= 2, "the rig took fewer than two live steps"
    assert (res[:, 3] > 0.0).any(), "the restore removed nothing: the calving books are untested"
    assert res[:, 0].max() <= 1e-12, f"before-continuity is not the step's start: {res[:, 0]}"
    # the upwind layers' fluxes summed in a different order than the transport adds them
    assert res[:, 1].max() <= 1e-10, f"transport + balances do not close: {res[:, 1]}"
    assert res[:, 2].max() <= 1e-12, f"the step's end is not after − calving: {res[:, 2]}"


def test_the_BOOKS_closure_FIRES_when_a_removal_is_not_booked(
    rig: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The negative control: with the restore's removal not booked, the calving closure goes red.

    Args:
        rig: The patch, its start and its monthly SMB stream.
        monkeypatch: Removes the restore's declaration.
    """
    restore = restore_calving_front_process(rig["h0"], rig["bed"])
    assert cast("Any", restore).books_as == "calving"
    monkeypatch.delattr(restore, "books_as")
    assert not hasattr(restore, "books_as"), "the injection did not land"
    res = _closure(rig, _run(rig, True, restore=restore))
    assert (res[:, 3] == 0.0).all()
    assert res[:, 2].max() > 1e-6, "an unbooked removal passed the closure"


def test_the_BOOKS_are_REFUSED_where_they_are_not_kept(rig: dict) -> None:
    """The books are refused off the adaptive scan, and an unknown field is refused.

    Args:
        rig: The patch, its start and its monthly SMB stream.
    """
    mesh = rig["mesh"]
    st = ModelState(
        H=rig["h0"],
        u_edge=jnp.zeros(mesh.n_edges),
        diagnostics=open_diagnostics(("calvingThickness",), rig["n"], int(mesh.n_edges)),
    )
    cfg = _AS.stepping_config(adaptive_timestep=False)
    with pytest.raises(NotImplementedError, match="booked by the adaptive scan"):
        forward(mesh, cfg, st, None, (), dt=0.1, n_steps=1)
    with pytest.raises(KeyError, match="not a step diagnostic"):
        open_diagnostics(("notAField",), 3, 3)
    assert SECONDS_PER_YEAR == 365.0 * 86400.0  # MALI's scyr, the books' conversion
