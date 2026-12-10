"""T-opt: a transient gradient gate per traced-step option, `fast`, 0 solves.

AD differentiates the traced step (``conservation/``, ``parameterizations/``, ``forcing/``, the
step's composition in ``model.py``), and the production gradient gate runs the production
configuration. Each option a calibration case runs that production does not, and that changes the
traced step, gets a lane here:

  ``fo``              the control: upwind layers, no option (production's advection)
  ``fct``             ``config_thickness_advection = 'fct'`` (order 3, coefficient 1.0), its masks
                      from the dynamic bit through production's accessor,
                      ``front_geometry.dynamic_bit``
  ``fed_tip``         ``fct`` with ``fed_tip_rule = ceiling``: a 1e36-sentinel tip that MALI
                      demotes and the rule promotes
  ``held``            ``fo`` with ``dirichlet_thickness_rule = held``
  ``window_mean``     ``fo`` with ``smb_step_rule = window_mean`` (a monthly stream, quarter-year
                      steps)
  ``negative_layer``  the thermal step with ``negative_layer_rule = mali_loop``: an over-bound
                      upwind layer step leaves negative layers, and the layered mass balance
                      reaches them
  ``remask``          ``fo`` at a cold START with the iceberg removal applied at init: MALI's
                      first step transports on the post-removal edges (the re-mask,
                      ``model.remask_after_init``). The head's velocity is MALI's edge rule (an
                      edge dynamic when either cell is), a floating collar below the dynamic
                      thickness stands between the shelf and a berg the init removes, and the
                      flow runs from the collar into the berg
  ``bare_land``       ``fo`` with ``config_zero_sfcMassBalApplied_over_bare_land``
                      (`mass.masked_surface_source`, MALI's test on the step's START mask,
                      `mpas_li_advection.F:981-987`): the margin (7, 4) grounded on a land strip at
                      11 m, (8, 4) and (8, 5) ice-free land beyond it, the strip's SMB positive, and
                      MALI's edge rule. The margin deposits a film on a cell whose SMB the rule
                      zeroes, and the film takes the full SMB a step later. Its switch is each
                      step's bare bit (``H > 0`` at the step's start), beside the dynamic bit

``velocity_cap_rule = none`` composes no traced code (every lane runs uncapped). The start's
thickness as a control is every lane's H0 component. The probe's additive sources are gated by their
own finite walks.

The rig: a jittered hexagonal patch (`test_fct.hex_patch`, 54 cells) with a grounded interior, a
bump in it (so FCT's limiter binds), a floating shelf, a fed tip, a margin cell within a probe of
the 10 m dynamic thickness, two layers, a JAX velocity on the dynamic extent
(``u = e^m (κ H̄² ∇H + U₀ x̂)``: SIA-like plus a uniform flow toward the front at a Courant number
near 0.4, so FCT's limiter binds; ``m`` a per-cell log-mobility control), the SMB from a monthly
stream, four quarter-year steps. J = w · H at the end. The start is jittered so that no edge starts
at ``u = 0`` exactly. FCT's flux carries ``|u|``, whose slopes differ at 0, and AD at such a point
reads one branch (a fraction of the derivative on a symmetric start).

The gate, per lane, on three random directions in (H0, m) or (H0, T0), none filtered:

  (a) the matching-side read. The ε is the largest on the ladder whose ±ε and ±ε/2 states keep the
      census (every step's dynamic bit and edge-velocity signs) and whose Richardson differences at
      ε and ε/2 agree to 1e-8: a property of the forward alone, which a switch the census cannot see
      breaks. There, AD meets the Richardson difference within 1e-6. A direction with no such ε
      FAILS the row.
  (b) the accounting across the switches, the forward's switches free. Over [−ε, ε]
      at a scale that crosses them, each interval's residual is the forward's difference less AD's
      line integral (4-point Gauss–Legendre), and an interval is halved, level by level, wherever
      the residual exceeds 1e-9 of the probe's change. Where the forward is continuous the residual
      is quadrature error and the halving removes it: at a kink (a velocity sign, FCT's limiter) it
      shrinks as h², and a steep narrow feature (FCT's near-zero limiter denominators) resolves. A
      wrong derivative leaves ∫(f' − AD) over the interval, which no halving removes. The residual
      summed over every interval the lane's discrete switch does not cross is within 1e-6 of the
      probe's change. Where the switch flips, the forward jumps: the velocity's extent and FCT's
      masks are discrete in the dynamic bit, and ``mali_loop``'s arithmetic in a layer's sign. The
      residual there is the jump, reported on the interval around the switch and banked.

The negative controls (`test_T_OPT_FIRES_on_each_options_severed_derivative`), each injection
asserted to land, read by (a). Where the option has a derivative branch of its own, a
value-preserving ``stop_gradient`` severs it: FCT's limiter interior, the held cells' thickness,
``mali_loop``'s partly melted layer. Where it has none, the option's value is taken with its control
lane's derivative: the fed-tip rule is a selection, the window mean a forcing value, the bare-land
zero a selection on the start's bare bit (its control the rule off). Each fires.

FCT's reverse mode has its own rows: the lanes above are forward mode, which keeps no residuals, so
the reverse sweep through the step checkpoint (the inversion's products and gradients) is gated on
the fct lane's rig by FD at first and second order, with a negative control.

Across MALI's dynamic bit the forward jumps (the velocity's extent; FCT's masks,
`transport.fct_masks`), and AD, the exact derivative of each piece, carries no jump: no derivative
is built across the bit's switch for FCT's masks, and whether one is owed depends on whether a
calibration's trials cross FCT's masks.
"""

import dataclasses
import importlib
import json
import pathlib
import types
from typing import TYPE_CHECKING, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali import model as _MODEL
from jaxmali.conservation import energy as EN
from jaxmali.conservation import mass as MS
from jaxmali.conservation import transport as T
from jaxmali.core.config import config_from_namelist
from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.core.state import ModelState
from jaxmali.forcing.streams import ClockedField, StepMeanField
from jaxmali.mesh.synthetic import synthetic_planar_mesh, uniform_flow_on_edges
from jaxmali.model import forcing_read, forward
from jaxmali.parameterizations import extent
from jaxmali.parameterizations.front import remove_icebergs_process
from jaxmali.parameterizations.front_geometry import dynamic_bit
from jaxmali.runtime.records import artifacts_dir
from jaxmali.solver.base import velocity_process

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from jax.typing import ArrayLike

    from jaxmali.core.config import Config
    from jaxmali.core.controls import Controls
    from jaxmali.mesh.mesh import Mesh
    from jaxmali.model import Process, Trajectory

_AS = importlib.import_module("tests.unit.test_adaptive_stepping")
_F = importlib.import_module("tests.unit.test_fct")
_FS = importlib.import_module("tests.unit.test_forcing_streams")

jax.config.update("jax_enable_x64", True)

_NX, _NY = 9, 6
_DT, _NST = 0.25, 4
_KAPPA = 2.0e-3
_LADDER = (3e-1, 1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)
_TOL_A, _TOL_RICH, _TOL_B = 1.0e-6, 1.0e-8, 1.0e-6
_LANES = ("fo", "fct", "fed_tip", "held", "window_mean", "negative_layer", "remask", "bare_land")
_CONTROL = {
    "fct": "fo",
    "fed_tip": "fct",
    "held": "fo",
    "window_mean": "fo",
    "bare_land": "bare_land_off",
}
#: the bare-land lane's land strip, (col, row): the margin grounded on it, then the two cells
#: beyond, ice-free; its bed and the SMB the strip's cells read
_LAND, _LAND_BED = ((7, 4), (8, 4), (8, 5)), 50.0
_CROSS = {"negative_layer": 1.0}  # the probe's half-width; 3.0 m elsewhere
_N_INT = 64
_DEPTH = 24  # the bracket the refinement stops at: 2 cross_eps / (_N_INT 2^_DEPTH)
_MAX_ACTIVE = 2048  # or the interval count: a residual no refinement removes stops it there
_JUMP_DEPTH = 12  # the bracket a jump is reported on: 2 cross_eps / (_N_INT 2^_JUMP_DEPTH)
_U0 = 1500.0  # m/yr: the uniform flow toward the front (Courant ~0.4: the limiter binds)
_GX, _GW = np.polynomial.legendre.leggauss(4)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: "pytest.TempPathFactory") -> dict:
    """The patch, its start and the monthly SMB stream (a netCDF the stream reads).

    Args:
        tmp_path_factory: The session's temporary-directory factory.

    Returns:
        The rig's fields, by name.
    """
    rig_mesh = _rig_mesh()
    h0 = np.zeros(rig_mesh.n)
    h0[rig_mesh.col <= 3] = 420.0 - 15.0 * rig_mesh.col[rig_mesh.col <= 3]
    h0[(rig_mesh.col == 2) & (rig_mesh.row == 3)] += (
        120.0  # a bump: the high-order flux overshoots and the limiter binds
    )
    shelf = (rig_mesh.col >= 4) & (rig_mesh.col <= 6)
    h0[shelf] = 300.0 - 20.0 * (rig_mesh.col[shelf] - 4)
    h0[(rig_mesh.col == 7) & (rig_mesh.row == 4)] = (
        11.0  # a margin cell within a probe of the dynamic thickness
    )
    front = int(np.flatnonzero((rig_mesh.col == 7) & (rig_mesh.row == 2))[0])
    tip = int(np.flatnonzero((rig_mesh.col == 8) & (rig_mesh.row == 2))[0])
    # the tip's only iced neighbour is the front, a margin cell: MALI's reference is the 1e36
    # sentinel (the tip is always demoted), the fed-tip rule's is the front, 0.97 of whose
    # thickness the tip carries
    h0[front] = 0.97 * 260.0
    h0[tip] = 0.97 * h0[front]
    jit = np.random.default_rng(13).uniform(-4.0, 4.0, rig_mesh.n)
    keep = (np.arange(rig_mesh.n) == tip) | (np.arange(rig_mesh.n) == front) | (h0 <= 20.0)
    h0 = np.where(keep, h0, h0 + jit)
    stream, vals, _ = _FS.monthly_records(tmp_path_factory.mktemp("topt"), rig_mesh.n)
    z = (np.asarray(vals) - np.asarray(vals).mean()) / np.asarray(vals).std()
    return dict(
        g=rig_mesh.g,
        geom=rig_mesh.geom,
        mesh=rig_mesh.mesh,
        n=rig_mesh.n,
        adj=rig_mesh.adj,
        bed=jnp.asarray(rig_mesh.bed),
        h0=jnp.asarray(h0),
        tip=tip,
        cos=jnp.asarray(np.cos(rig_mesh.g["angle"][rig_mesh.interior])),
        m0=jnp.asarray(np.random.default_rng(7).normal(0.0, 0.2, rig_mesh.n)),
        w=jnp.asarray(np.random.default_rng(5).normal(size=rig_mesh.n)),
        held=jnp.asarray((rig_mesh.col == 0) & (rig_mesh.row % 2 == 0)),
        stream=stream,
        smb=ClockedField(stream, jnp.asarray(-0.5 + 3.0 * z), 0),
    )


def _rig_mesh() -> "types.SimpleNamespace":
    """The rig's hex patch: its mesh, geometry, adjacency, bed and grid indices.

    Returns:
        A namespace: ``adj``, the mask's adjacency; ``bed``, the bed topography [m]; ``col``, each
        cell's column; ``g``, the hex patch; ``geom``, the FCT geometry; ``interior``, the interior
        edges; ``mesh``, the mesh; ``n``, the cell count; ``row``, each cell's row.
    """
    g = _F.hex_patch(nx=_NX, ny=_NY)
    geom, mesh, interior = _F.fct_inputs(g)
    n = g["noc"].size
    col, row = np.arange(n) % _NX, np.arange(n) // _NX
    adj = extent.MaskAdjacency(
        n_cells=n,
        n_edges_on_cell=g["noc"],
        cells_on_cell=np.where(g["coc"] < 0, n, g["coc"]),
        cells_on_vertex=np.full((1, 3), n),
        cells_on_edge=np.where(g["coe"] < 0, n, g["coe"]),
    )
    bed = np.where(col <= 3, -200.0, -900.0)
    return types.SimpleNamespace(
        adj=adj, bed=bed, col=col, g=g, geom=geom, interior=interior, mesh=mesh, n=n, row=row
    )


# the remask lane's collar (7, 0) and berg (8, 0): the berg's only iced neighbour is the collar,
# whose other neighbours are the shelf's (6, 0) and (6, 1)
_COLLAR, _BERG = 7, 8


def _remask_h0(rig: dict) -> "jax.Array":
    """The patch's start with the collar.

    The patch's start with the collar (5 m, floating, below the 10 m dynamic thickness) and the berg
    behind it (100 m): dynamic, and joined to the shelf only through the collar.

    Args:
        rig: The patch, its start and its monthly SMB stream.

    Returns:
        The thickness per cell [m].
    """
    return rig["h0"].at[_COLLAR].set(5.0).at[_BERG].set(100.0)


def _land(rig: dict) -> "jax.Array":
    """The bare-land lane's strip, a cell mask.

    Args:
        rig: The patch, its start and its monthly SMB stream.

    Returns:
        The mask.
    """
    col, row = np.arange(rig["n"]) % _NX, np.arange(rig["n"]) // _NX
    return jnp.asarray(np.isin(col * 100 + row, [c * 100 + r for c, r in _LAND]))


def _land_smb(rig: dict) -> "ClockedField":
    """The rig's monthly SMB with the strip's cells positive.

    The rig's monthly SMB with the strip's cells positive (``|v| + 0.5``): the rule zeroes only a
    positive balance.

    Args:
        rig: The patch, its start and its monthly SMB stream.

    Returns:
        The SMB.
    """
    v = jnp.asarray(rig["smb"].values)
    return dataclasses.replace(
        rig["smb"], values=jnp.where(_land(rig)[None, :], jnp.abs(v) + 0.5, v)
    )


def u_of(
    rig: dict, h: "jax.Array", m: "jax.Array", dyn: "jax.Array", either: bool = False
) -> "jax.Array":
    """The rig's edge velocity on the dynamic extent.

    Args:
        rig: The patch, its start and its monthly SMB stream.
        h: The thickness per cell [m].
        m: The log mobility per cell.
        dyn: The dynamic bit per cell.
        either: Whether an edge with one dynamic cell carries flow, as MALI's rule has it.

    Returns:
        The velocity per edge.
    """
    ce = rig["mesh"].cells_on_edge
    mob = jnp.exp(0.5 * (m[ce[:, 0]] + m[ce[:, 1]]))
    hbar = 0.5 * (h[ce[:, 0]] + h[ce[:, 1]]) / 300.0
    diffusive = _KAPPA * hbar * hbar * (h[ce[:, 0]] - h[ce[:, 1]]) / rig["mesh"].dc_edge * 1.0e3
    u = mob * (diffusive + _U0 * rig["cos"])
    # the velocity on the dynamic extent: an edge carries flow where both its cells are dynamic
    # (the rig's rule), or with ``either`` where one is (MALI's, mpas_li_mask.F:654-660)
    on = (dyn[ce[:, 0]] | dyn[ce[:, 1]]) if either else (dyn[ce[:, 0]] & dyn[ce[:, 1]])
    return jnp.where(on, u, 0.0)


def _program(
    rig: dict, lane: str, mass: "types.ModuleType | type" = MS, fluxes: str | None = None
) -> tuple:
    """``(J, census, x0, n_dyn)`` of a lane on the patch.

    J(h, m), and the census of every step's dynamic bit (the first ``n_dyn`` entries) and
    edge-velocity signs. ``mass`` is the module the continuity process comes from (a negative
    control's injected copy); ``fluxes`` the FCT scheme's spelling (`transport.FCT_FLUXES`),
    unspelled when None.

    Args:
        rig: The patch, its start and its monthly SMB stream.
        lane: The lane.
        mass: The module the continuity process comes from.
        fluxes: The FCT scheme's spelling, or None for none.

    Returns:
        ``(J, census, x0, n_dyn)``.
    """
    mesh, n, bed, adj = rig["mesh"], rig["n"], rig["bed"], rig["adj"]
    cfg = _AS.stepping_config(adaptive_timestep=False)
    if lane == "fed_tip":
        cfg = dataclasses.replace(cfg, fed_tip_rule="ceiling")
    if lane == "remask":  # MALI's own kernel at the front, as the cases declare
        cfg = dataclasses.replace(cfg, front_maintenance_smoothing="none")
        # the dynamic bit without the floating margin's demotion (stage 1, the toy's: no
        # adjacency): with it the berg, whose only
        # iced neighbour is the collar, is demoted by the 1e36 sentinel, is no iceberg, and stays
        adj = None
    smb = rig["smb"]
    land_lane = lane in ("bare_land", "bare_land_off")
    if land_lane:  # the rule on, or off (the lane's control); the strip's bed and positive SMB
        cfg = dataclasses.replace(cfg, zero_smb_over_bare_land=lane == "bare_land")
        bed = jnp.where(_land(rig), _LAND_BED, bed)
        smb = _land_smb(rig)

    def dyn(h: "jax.Array") -> "jax.Array":
        return dynamic_bit(h, bed, cfg, adj)

    scheme = None
    if lane in ("fct", "fed_tip"):
        spelled = {} if fluxes is None else {"fluxes": fluxes}
        scheme = T.FCTScheme(
            geometry=rig["geom"],
            dynamic_fn=lambda s: dyn(s.H),
            order=3,
            coef_3rd_order=1.0,
            **spelled,
        )
    cont = cast("Any", mass).continuity_process(
        smb_fn=StepMeanField(smb) if lane == "window_mean" else smb,
        layer_fractions=jnp.asarray([0.5, 0.5]),
        bed_topography=bed,
        layer_velocity_fn=lambda m_, s, c, t: jnp.stack([s.u_edge, s.u_edge]),
        fct=scheme,
        held_cells=rig["held"] if lane == "held" else None,
    )
    either = lane in ("remask", "bare_land", "bare_land_off")
    vel = velocity_process(lambda m_, s, c: u_of(rig, s.H, c, dyn(s.H), either))
    procs: "tuple[Any, ...]" = (
        vel,
        cont,
        forcing_read((rig["stream"],)),
    )
    h0 = rig["h0"]
    if lane == "remask":
        # applied at init (MALI's li_calve_ice at dt 0, after the startup solve) and in every step
        procs = procs + (remove_icebergs_process(bed, mask_adjacency=adj),)
        h0 = _remask_h0(rig)

    def traj(h: "jax.Array", m: "jax.Array", nst: int = _NST, k0: int = 0) -> "Trajectory":
        # ``k0``: a restart at step k0 (its clock the read at its start), the bare-land census's
        # one step from the lane's own state
        clock = jnp.zeros(1) if not k0 else jnp.full(1, k0 * _DT * SECONDS_PER_YEAR)
        st = ModelState(H=h, u_edge=u_of(rig, h, m, dyn(h), either), forcing_clock=clock)
        return forward(
            mesh,
            cfg,
            st,
            cast("Controls", m),
            procs,
            dt=_DT,
            n_steps=nst,
            **(cast("dict[str, Any]", {"t0": k0 * _DT} if k0 else {})),
        )

    def J(h: "jax.Array", m: "jax.Array") -> "jax.Array":
        return jnp.dot(rig["w"], traj(h, m).state.H)

    def census(h: "jax.Array", m: "jax.Array") -> "jax.Array":
        hs = [h] + [traj(h, m, k).state.H for k in range(1, _NST)]
        ones = jnp.ones(n, dtype=bool)
        # the bare-land lane's switch adds each step's bare bit, the rule's start-of-step test
        switch = [dyn(x) for x in hs] + ([x > 0.0 for x in hs] if land_lane else [])
        return jnp.concatenate(switch + [u_of(rig, x, m, ones) > 0.0 for x in hs])

    cast("Any", J).traj = traj
    return J, census, (h0, rig["m0"]), _NST * n * (2 if land_lane else 1)


def _thermal_program(negative_layer_rule: str = "mali_loop") -> tuple:
    """The negative-layer lane: the thermal step alone.

    The negative-layer lane: the thermal step alone (its SMB composed, so
    `apply_mass_balance_layers` runs), layer velocities over the step's own bound at the thin inflow
    columns. ``(J, census, x0, n_switch)`` on ``x = (H0, T0)``. The census is the negative layers
    the upwind layer step leaves, and all of it is the lane's discrete switch: where an accreting
    layer's new thickness crosses zero the forward jumps. Its heat content tends to
    ``acc (T_in − T)`` as the thickness falls to 0⁺ and is 0 at or below zero, where ``mali_loop``
    keeps the advected tracer and the remap overlaps nothing. That is MALI's arithmetic: it divides
    by the raw new thickness (``mpas_li_advection.F:998``, ``:1047``), and a layer at or below zero
    overlaps nothing (``:2057``).

    Args:
        negative_layer_rule: The negative-layer rule.

    Returns:
        ``(J, census, x0, n_switch)``.
    """
    mesh = synthetic_planar_mesh(6, 5, dx=1000.0)
    n, nl = int(mesh.n_cells), 4
    frac = jnp.asarray(np.full(nl, 1.0 / nl))
    rng = np.random.default_rng(9)
    x = np.asarray(mesh.x_cell)
    h0 = np.where(x > x.min() + 1500.0, 400.0 + 60.0 * rng.random(n), 8.0 + 2.0 * rng.random(n))
    t0 = jnp.asarray(250.0 + 6.0 * rng.random((nl, n)))
    u_layer = jnp.stack(
        [uniform_flow_on_edges(mesh, vx=v, vy=0.0) for v in (150.0, 300.0, 450.0, 1700.0)]
    )
    # ablation on the thin columns (mali_loop's ablation loop meets their negative layers),
    # accumulation or ablation elsewhere
    smb = jnp.asarray(
        np.where(x <= x.min() + 1500.0, -1.5, np.where(rng.random(n) < 0.5, -1.5, 0.6))
    )
    cfg = config_from_namelist(
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\nconfig_sea_level = 0.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.1709792e-24\n"
        "config_flowLawExponent = 3.0\nconfig_use_glp = .true.\nconfig_thermal_thickness = 1.0\n"
    )
    cfg = dataclasses.replace(cfg, negative_layer_rule=negative_layer_rule)
    proc = EN.temperature_process(
        surface_air_temperature=jnp.full(n, 248.15),
        basal_heat_flux=jnp.full(n, 0.05),
        layer_fractions=frac,
        layer_velocity_fn=lambda m, s, c, t: u_layer,
        smb_fn=lambda t: smb,
        bed_topography=jnp.full(n, 200.0),
    )
    dt = 0.6  # the deepest layer's step is over its advective bound; the three above it are not
    w = jnp.asarray(np.random.default_rng(5).normal(size=(nl, n)))

    def J(h: "jax.Array", t: "jax.Array") -> "jax.Array":
        st = ModelState(H=h, u_edge=jnp.zeros(mesh.n_edges), T=t)
        return jnp.sum(
            w * cast("jax.Array", forward(mesh, cfg, st, None, (proc,), dt=dt, n_steps=3).state.T)
        )

    ablat = jnp.maximum(-smb, 0.0) * dt

    def census(h: "jax.Array", t: "jax.Array") -> "jax.Array":
        # the layers' signs after the upwind step, and the surface ablation loop's decisions on
        # them (`mass.apply_mass_balance_layers`, `mali_loop`): which layers the demand reaches
        # (it passes the running maximum of the partial sums, which a negative layer makes
        # non-monotone, so thickness moves between layers in a jump where the demand first reaches
        # past one) and which it melts whole. H is the thermal step's own here (no mass process),
        # so every step sees these layers
        lay, _ = T.advect_layers(mesh, frac[:, None] * h[None, :], u_layer, None, dt)
        c = jnp.cumsum(lay, axis=0)
        prev = jnp.concatenate([jnp.full((1, n), -jnp.inf), jax.lax.cummax(c, axis=0)[:-1]], 0)
        return jnp.concatenate(
            [(lay < 0.0).ravel(), (ablat[None, :] > prev).ravel(), (ablat[None, :] > c).ravel()]
        )

    return J, census, (jnp.asarray(h0), t0), 3 * nl * n


_CHUNK = 128


def _at(s: "jax.Array", x0: tuple, v: tuple) -> tuple:
    return tuple(a + s * b for a, b in zip(x0, v))


def _chunked(fn: "Callable[..., jax.Array]") -> "Callable[[ArrayLike, tuple, tuple], np.ndarray]":
    """``fn(s, x0, v)`` vectorised over the probe's positions ``s`` in fixed chunks.

    ``fn(s, x0, v)`` vectorised over the probe's positions ``s`` in fixed chunks (one compilation
    per lane, whatever the count).

    Args:
        fn: The function of ``(s, x0, v)``.

    Returns:
        The vectorised function.
    """
    vfn = jax.jit(jax.vmap(fn, in_axes=(0, None, None)))

    def call(s: "ArrayLike", x0: tuple, v: tuple) -> "np.ndarray":
        s = np.atleast_1d(np.asarray(s, dtype=np.float64))
        if not s.size:
            return np.zeros(0)
        pad = (-s.size) % _CHUNK
        sp = np.concatenate([s, np.zeros(pad)])
        out = [
            np.asarray(vfn(jnp.asarray(sp[i : i + _CHUNK]), x0, v))
            for i in range(0, sp.size, _CHUNK)
        ]
        return np.concatenate(out)[: s.size]

    return call


def _line(J: "Callable[..., jax.Array]", census: "Callable[..., jax.Array]") -> tuple:
    """A lane's forward, derivative and census along a direction.

    A lane's forward, derivative and census along a direction, each vectorised over the probe's
    positions ``s`` (`_chunked`): ``f(s, x0, v)``, ``g(s, x0, v)`` (AD's directional derivative at
    each ``x0 + s v``), ``c(s, x0, v)``.

    Args:
        J: The lane's objective.
        census: The lane's census.

    Returns:
        ``(f, g, census)``, each of ``(s, x0, v)``.
    """

    def f1(s: "jax.Array", x0: tuple, v: tuple) -> "jax.Array":
        return J(*_at(s, x0, v))

    def g1(s: "jax.Array", x0: tuple, v: tuple) -> "jax.Array":
        return jax.jvp(J, _at(s, x0, v), v)[1]

    def c1(s: "jax.Array", x0: tuple, v: tuple) -> "jax.Array":
        return census(*_at(s, x0, v))

    return _chunked(f1), _chunked(g1), _chunked(c1)


def _reverse_lines(
    J: "Callable[..., jax.Array]",
    census: "Callable[..., jax.Array]",
    u: "tuple[jax.Array, jax.Array]",
) -> tuple:
    """The reverse-mode lines of the FCT residual spelling.

    The reverse-mode lines (the FCT residual spelling), each vectorised as `_line`'s: first
    order, J along the direction against ``∇J·v`` by ``jax.grad`` through the checkpointed scan (the
    sweep the FCT residual spelling changes; the T-opt gate above is forward mode, which keeps no
    residuals); second order, ``q(s) = ∇J(x0 + s v)·u`` against the Hessian-vector product
    ``jax.jvp(jax.grad(J))`` (forward-over-reverse) projected on ``u``.

    Args:
        J: The lane's objective.
        census: The lane's census.
        u: The direction the second-order line projects on.

    Returns:
        ``((f, g, census), (q, h, census))``: the first-order and second-order lines.
    """
    grad = jax.grad(J, argnums=(0, 1))

    def dot(a: tuple, b: tuple) -> "jax.Array":
        return cast("jax.Array", sum(jnp.vdot(x, y) for x, y in zip(a, b)))

    def f1(s: "jax.Array", x0: tuple, v: tuple) -> "jax.Array":
        return J(*_at(s, x0, v))

    def g1(s: "jax.Array", x0: tuple, v: tuple) -> "jax.Array":
        return dot(grad(*_at(s, x0, v)), v)

    def q1(s: "jax.Array", x0: tuple, v: tuple) -> "jax.Array":
        return dot(grad(*_at(s, x0, v)), u)

    def h1(s: "jax.Array", x0: tuple, v: tuple) -> "jax.Array":
        return dot(jax.jvp(lambda *x: grad(*x), _at(s, x0, v), v)[1], u)

    def c1(s: "jax.Array", x0: tuple, v: tuple) -> "jax.Array":
        return census(*_at(s, x0, v))

    c = _chunked(c1)
    return (_chunked(f1), _chunked(g1), c), (_chunked(q1), _chunked(h1), c)


def _lane(rig: dict, lane: str, **kw: object) -> tuple:
    if lane == "negative_layer":
        J, census, x0, n_dyn = _thermal_program(**cast("dict[str, Any]", kw))
    else:
        J, census, x0, n_dyn = _program(rig, lane, **cast("dict[str, Any]", kw))
    return _line(J, census), x0, n_dyn


def _directions(lane: str, x0: tuple, n_dirs: int = 3) -> list:
    rng = np.random.default_rng(11)
    h0, other = x0
    out = []
    for _ in range(n_dirs):
        if lane == "negative_layer":
            vh, vo = rng.normal(size=h0.shape), rng.normal(size=other.shape)
        else:
            vh = rng.normal(size=h0.shape) * np.asarray(h0 > 0, float)
            vo = rng.normal(size=other.shape) * 0.05
        out.append((jnp.asarray(vh), jnp.asarray(vo)))
    return out


def _read(
    line: tuple,
    x0: tuple,
    v: tuple,
    *,
    n_dyn: int,
    cross_eps: float,
    accounting: bool = True,
    g_line: "Callable[..., jax.Array] | None" = None,
) -> dict:
    """One direction's read.

    One direction's read: ``ad``, ``match`` = (ε, rel) for (a) and, with ``accounting``, (b)'s
    ``cont`` (the residual summed over every interval the dynamic bit does not cross, after the
    refinement, over the probe's change), ``jumps`` (each crossing bracket's ``(s, bits,
    residual)``), and the probe's coverage on its initial grid: ``kinks`` (intervals across which a
    velocity sign or a negative layer changes) and ``crossings`` (intervals the dynamic bit flips).
    ``g_line`` replaces the derivative (a negative control's: the option's value, another's AD).

    Args:
        line: The lane's lines.
        x0: The start.
        v: The direction.
        n_dyn: The census's dynamic-bit entries.
        cross_eps: The probe's half-width.
        accounting: Whether the residual's accounting is read.
        g_line: The derivative's replacement, or None for the line's own.

    Returns:
        The read, by name.
    """
    line_read = _line_read(g_line, line, v, x0)
    for i, e in enumerate(line_read.eps):
        clean = all(np.array_equal(line_read.cv[k, i], line_read.c0) for k in range(4))
        if clean and abs(line_read.r1[i] - line_read.r2[i]) <= _TOL_RICH * max(
            abs(line_read.r2[i]), 1e-30
        ):
            line_read.out["match"] = (
                float(e),
                float(abs(line_read.r1[i] - line_read.ad) / max(abs(line_read.ad), 1e-30)),
            )
            break
    if not accounting:
        return line_read.out
    # (b): the probe's intervals refined, level by level, wherever the forward's difference and
    # AD's line integral disagree by more than 1e-9 of the probe's change; at the depth limit what
    # remains is a jump (the dynamic bit flips across it) or a residual that no refinement removes
    lo = np.linspace(-cross_eps, cross_eps, _N_INT + 1)
    hi, lo = lo[1:], lo[:-1]
    f_lo, f_hi = line_read.f(lo, x0, v), line_read.f(hi, x0, v)
    line_crossings = _crossings(line_read.c, f_hi, f_lo, hi, lo, n_dyn, v, x0)
    done_r: "list[Any]"
    jumps: "list[Any]"
    done_r, jumps, depth = [], [], 0
    while lo.size:
        r = _quadrature_residual(f_hi, f_lo, line_read.g, hi, lo, v, x0)
        ok = np.abs(r) <= 1.0e-9 * line_crossings.scale
        last = depth == _DEPTH or lo.size > _MAX_ACTIVE
        if last:
            _jumps(line_read.c, cross_eps, done_r, hi, jumps, lo, n_dyn, r, v, x0)
            break
        done_r.extend(np.abs(r[ok]).tolist())
        lo, hi, f_lo, f_hi = lo[~ok], hi[~ok], f_lo[~ok], f_hi[~ok]
        if not lo.size:
            break
        mid = 0.5 * (lo + hi)
        f_mid = line_read.f(mid, x0, v)
        lo, hi = np.concatenate([lo, mid]), np.concatenate([mid, hi])
        f_lo, f_hi = np.concatenate([f_lo, f_mid]), np.concatenate([f_mid, f_hi])
        depth += 1
    line_read.out.update(
        cont=float(np.sum(done_r) / line_crossings.scale),
        depth=depth,
        jumps=jumps,
        kinks=line_crossings.kinks,
        crossings=line_crossings.crossings,
        change=line_crossings.change,
        cfd_rel=float(
            abs(line_crossings.change / (2 * cross_eps) - line_read.ad) / abs(line_read.ad)
        ),
    )
    return line_read.out


def _line_read(
    g_line: "Callable[..., jax.Array] | None",
    line: "tuple[Any, ...]",
    v: "tuple[Any, ...]",
    x0: "tuple[Any, ...]",
) -> "types.SimpleNamespace":
    """A line's AD slope and its FD ladder reads at the origin.

    Args:
        g_line: The derivative's replacement, or None for the line's own.
        line: The lane's lines.
        v: The direction.
        x0: The start.

    Returns:
        A namespace: ``ad``, the AD slope at the origin; ``c``, the line's census; ``c0``, the
        census at the origin; ``cv``, the census at the ladder's points; ``eps``, the FD ladder's
        steps; ``f``, the line's cost; ``g``, the line's derivative; ``out``, the read; ``r1``, the
        first Richardson read; ``r2``, the second Richardson read.
    """
    f, g, c = line
    g = g if g_line is None else g_line
    ad = float(g(jnp.zeros(1), x0, v)[0])
    out: dict[str, Any] = {"ad": ad, "match": None}
    eps = np.asarray(_LADDER)
    pts = np.concatenate([eps, -eps, eps / 2, -eps / 2, eps / 4, -eps / 4])
    fv = np.asarray(f(jnp.asarray(pts), x0, v)).reshape(6, -1)
    cv = np.asarray(c(jnp.asarray(pts[: 4 * eps.size]), x0, v)).reshape(4, eps.size, -1)
    c0 = np.asarray(c(jnp.zeros(1), x0, v))[0]
    d1 = (fv[0] - fv[1]) / (2 * eps)
    d2 = (fv[2] - fv[3]) / eps
    d4 = (fv[4] - fv[5]) / (eps / 2)
    r1, r2 = (4 * d2 - d1) / 3, (4 * d4 - d2) / 3
    return types.SimpleNamespace(ad=ad, c=c, c0=c0, cv=cv, eps=eps, f=f, g=g, out=out, r1=r1, r2=r2)


def _crossings(
    c: "Callable[..., np.ndarray]",
    f_hi: "np.ndarray",
    f_lo: "np.ndarray",
    hi: "np.ndarray",
    lo: "np.ndarray",
    n_dyn: "int",
    v: "tuple[Any, ...]",
    x0: "tuple[Any, ...]",
) -> "types.SimpleNamespace":
    """The census's crossings and kinks on the line, and the cost's change.

    Args:
        c: The line's census.
        f_hi: The cost at each interval's upper end.
        f_lo: The cost at each interval's lower end.
        hi: Each interval's upper end.
        lo: Each interval's lower end.
        n_dyn: The census's dynamic-bit entries.
        v: The direction.
        x0: The start.

    Returns:
        A namespace: ``change``, the cost's change over the line; ``crossings``, the census's
        crossings; ``kinks``, the census's kinks; ``scale``, the cost's change, in magnitude.
    """
    change = float(f_hi[-1] - f_lo[0])
    scale = abs(change)
    c_nodes = c(np.append(lo, hi[-1]), x0, v)
    moved = c_nodes[1:] != c_nodes[:-1]
    crossings = int(moved[:, :n_dyn].any(axis=1).sum())
    kinks = int((moved[:, n_dyn:].any(axis=1) & ~moved[:, :n_dyn].any(axis=1)).sum())
    return types.SimpleNamespace(change=change, crossings=crossings, kinks=kinks, scale=scale)


def _quadrature_residual(
    f_hi: "np.ndarray",
    f_lo: "np.ndarray",
    g: "Callable[..., jax.Array]",
    hi: "np.ndarray",
    lo: "np.ndarray",
    v: "tuple[Any, ...]",
    x0: "tuple[Any, ...]",
) -> "np.ndarray":
    """Each interval's residual: the cost's change less its Gauss quadrature.

    Args:
        f_hi: The cost at each interval's upper end.
        f_lo: The cost at each interval's lower end.
        g: The line's derivative.
        hi: Each interval's upper end.
        lo: Each interval's lower end.
        v: The direction.
        x0: The start.

    Returns:
        Each interval's residual.
    """
    w = hi - lo
    xs = (0.5 * (lo + hi))[:, None] + 0.5 * w[:, None] * _GX[None, :]
    q = 0.5 * w * (g(xs.ravel(), x0, v).reshape(-1, 4) @ _GW)
    r = (f_hi - f_lo) - q
    return r


def _jumps(
    c: "Callable[..., np.ndarray]",
    cross_eps: "float",
    done_r: "list[Any]",
    hi: "np.ndarray",
    jumps: "list[Any] | list[tuple[float, int, float]]",
    lo: "np.ndarray",
    n_dyn: "int",
    r: "np.ndarray",
    v: "tuple[Any, ...]",
    x0: "tuple[Any, ...]",
) -> "None":
    """Collect each interval's jump at a dynamic switch, and the residuals away from them.

    Args:
        c: The line's census.
        cross_eps: The probe's half-width.
        done_r: The residuals away from the switches.
        hi: Each interval's upper end.
        jumps: Each jump: its position, its depth and its size.
        lo: Each interval's lower end.
        n_dyn: The census's dynamic-bit entries.
        r: Each interval's residual.
        v: The direction.
        x0: The start.
    """
    c_lo, c_hi = c(lo, x0, v), c(hi, x0, v)
    dyn = (c_lo[:, :n_dyn] != c_hi[:, :n_dyn]).sum(axis=1)
    # a jump is reported on the depth-_JUMP_DEPTH interval around its switch (and its two
    # neighbours): beside a vanishing layer thickness AD differentiates MALI's division by
    # it, exactly and ill-conditioned, near the switch (on the thermal lane: 1.5e-5 of the
    # change within 1e-5 of it, 4.4e-9 beyond)
    anc = np.floor((lo + cross_eps) / (2 * cross_eps / (_N_INT * 2**_JUMP_DEPTH)))
    at = np.unique(anc[dyn > 0])
    near = (
        np.zeros(lo.size, dtype=bool)
        if not at.size
        else (np.abs(anc[:, None] - at[None, :]).min(axis=1) <= 1)
    )
    for a in at:
        sel = near & (np.abs(anc - a) <= 1)
        mid_s = float(np.mean(0.5 * (lo[sel] + hi[sel])))
        jumps.append((mid_s, int(dyn[sel].sum()), float(r[sel].sum())))
    done_r.extend(np.abs(r[~near]).tolist())


def _bank(name: str, payload: object) -> None:
    art = pathlib.Path(artifacts_dir())
    try:
        art.mkdir(parents=True, exist_ok=True)
        (art / f"t_opt_{name}.json").write_text(json.dumps(payload, indent=1, default=float))
    except OSError:
        pass


def _no_remask(monkeypatch: "pytest.MonkeyPatch", calls: list) -> None:
    """The re-mask replaced by the identity.

    The re-mask replaced by the identity (its call counted, so the injection's landing is asserted):
    the first step transports on the head's edges, the forward before the re-mask.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
        calls: The re-mask's calls, appended to.
    """

    def identity(
        mesh_: "Mesh", config_: "Config", state_: "ModelState", flagged_: "tuple[Process, ...]"
    ) -> "ModelState":
        calls.append(1)
        return state_

    monkeypatch.setattr(_MODEL, "remask_after_init", identity)


def _bare_land_census(rig: dict) -> None:
    """The bare-land lane's census, read by the rule's act.

    One step from each of the lane's own states with the rule off, against the lane's step (the
    restart reproduces it bitwise, asserted). The act is ``dt · SMB`` on a cell bare at the step's
    start and 0 on an iced one, and 0 off the strip. Both of the lane's facts are asserted: a film
    (below the dynamic thickness) arriving on a cell whose SMB the rule zeroes in that step, and the
    film taking the full SMB the step after. Banked.

    Args:
        rig: The patch, its start and its monthly SMB stream.
    """
    Jb, _c, (h0, m0), _n = _program(rig, "bare_land")
    _assert_bare_land_states(Jb, h0, m0, rig)


def _assert_bare_land_states(
    Jb: "Callable[..., jax.Array]",
    h0: "jax.Array",
    m0: "jax.Array",
    rig: "dict[Any, Any]",
) -> "None":
    """Assert the bare-land lane's states and the film that takes the SMB.

    Args:
        Jb: The bare-land program's cost.
        h0: The initial thickness [m].
        m0: The initial mask.
        rig: The patch, its start and its monthly SMB stream.
    """
    Jo, _c, _x, _n = _program(rig, "bare_land_off")
    hs = [np.asarray(h0)] + [
        np.asarray(jax.jit(lambda h, m, k=k: cast("Any", Jb).traj(h, m, k).state.H)(h0, m0))
        for k in range(1, _NST + 1)
    ]
    land = np.asarray(_land(rig))
    smb = _land_smb(rig)
    cfg = _AS.stepping_config(adaptive_timestep=False)  # a film: below its dynamic thickness
    arrive, take = [], []
    for k in range(_NST):
        # the controls an ARGUMENT, as in the walk: a closed-over constant is folded
        on = np.asarray(
            jax.jit(lambda h, m, k=k: cast("Any", Jb).traj(h, m, 1, k).state.H)(
                jnp.asarray(hs[k]), m0
            )
        )
        off = np.asarray(
            jax.jit(lambda h, m, k=k: Jo.traj(h, m, 1, k).state.H)(jnp.asarray(hs[k]), m0)
        )
        assert np.array_equal(on, hs[k + 1]), ("the restart is not the lane's step", k)
        act, f = off - on, _DT * np.asarray(smb.at(k * _DT * SECONDS_PER_YEAR))
        assert not np.any(act[~land]), ("the rule acts off the land strip", k)
        bare = hs[k] == 0.0
        assert np.allclose(act[land & bare], f[land & bare], rtol=1e-12, atol=0.0), k
        assert not np.any(act[land & ~bare]), ("the rule acts on an iced cell", k)
        for i in np.flatnonzero(
            land & bare & (hs[k + 1] > 0.0) & (hs[k + 1] < cfg.dynamic_thickness)
        ):
            arrive.append((k, int(i), float(hs[k + 1][i]), float(act[i])))
        for i in np.flatnonzero(land & ~bare & (f > 0.0)):
            if k and hs[k - 1][i] == 0.0:
                take.append((k, int(i), float(hs[k][i]), float(f[i])))
    _bank(
        "bare_land_census",
        {
            "arrive (step, cell, film m, zeroed dt·SMB m)": arrive,
            "take (step, cell, film m, dt·SMB m)": take,
        },
    )
    print(
        f"\nT-OPT[bare_land] census: films arriving on zeroed cells {arrive}; "
        f"films taking the SMB {take}"
    )
    assert arrive, "no film arrives on a cell the rule zeroes"
    assert any((k - 1, i) in {(a[0], a[1]) for a in arrive} for k, i, *_ in take), (
        "no arriving film takes the full SMB the step after",
        take,
    )


def test_T_OPT_each_option_ACTS_on_its_lanes_rig(
    rig: dict, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """Each option acts on its lane's rig.

    Coverage first: each option changes its lane's forward against its control's, by the
    mechanism it names. FCT moves the end state; the fed-tip rule promotes the sentinel tip (the
    dynamic bit differs there and only there); the held cells receive flux the rule refuses; the
    window mean departs from the record in force on a quarter-year step; the over-bound layer step
    leaves negative layers, and the default's arithmetic on them is not ``mali_loop``'s; the init
    removes the berg behind the collar, and the first step's transport carries nothing across the
    collar-berg edge the head's velocity carried, where without the re-mask the collar's ice crosses
    into the emptied berg; the bare-land zero withholds the SMB from a land film arriving on a cell
    bare at its step's start, and the film takes the full SMB a step later (`_bare_land_census`).

    Args:
        rig: The patch, its start and its monthly SMB stream.
        monkeypatch: pytest's attribute and environment patcher.
    """
    _assert_option_costs(rig)
    Jr, _census, xr, _n = _program(rig, "remask")
    assert float(xr[0][_BERG]) == 100.0 and float(xr[0][_COLLAR]) == 5.0
    jr = float(jax.jit(Jr)(*xr))
    h1 = np.asarray(jax.jit(lambda h, m: Jr.traj(h, m, 1).state.H)(*xr))
    assert h1[_BERG] == 0.0, ("the berg's cell takes ice in the first step", h1[_BERG])
    calls: list[Any] = []
    _no_remask(monkeypatch, calls)
    Jx, _census, _x, _n = _program(rig, "remask")
    h1x = np.asarray(jax.jit(lambda h, m: Jx.traj(h, m, 1).state.H)(*xr))
    jx = float(jax.jit(Jx)(*xr))
    assert calls, "the re-mask's injection did not land"
    assert h1x[_BERG] > 1.0e-3, ("without the re-mask nothing crosses into the berg", h1x[_BERG])
    assert abs(jx - jr) > 1.0e-9 * abs(jr), (jx, jr)


def _assert_option_costs(
    rig: "dict[Any, Any]",
) -> "None":
    """Assert each option changes the cost on its lane.

    Args:
        rig: The patch, its start and its monthly SMB stream.
    """
    Js = {}
    for k in ("fo", "fct", "fed_tip", "held", "window_mean", "bare_land", "bare_land_off"):
        J, _census, x0, _n = _program(rig, k)
        Js[k] = float(jax.jit(J)(*x0))
    _bare_land_census(rig)
    for lane, ctl in _CONTROL.items():
        assert abs(Js[lane] - Js[ctl]) > 1.0e-9 * abs(Js[ctl]), (lane, Js[lane], Js[ctl])
    cfg = _AS.stepping_config(adaptive_timestep=False)
    none = np.asarray(dynamic_bit(rig["h0"], rig["bed"], cfg, rig["adj"]))
    ceil = dataclasses.replace(cfg, fed_tip_rule="ceiling")
    ceil = np.asarray(dynamic_bit(rig["h0"], rig["bed"], ceil, rig["adj"]))
    assert np.flatnonzero(none != ceil).tolist() == [rig["tip"]], np.flatnonzero(none != ceil)
    mean = np.asarray(StepMeanField(rig["smb"]).step_mean(0.25, _DT))
    assert np.abs(mean - np.asarray(rig["smb"].at(0.25 * SECONDS_PER_YEAR))).max() > 0.1
    J1, census, x0, _ = _thermal_program("mali_loop")
    J0, _, _, _ = _thermal_program("none")
    assert int(np.asarray(census(*x0)).sum()) >= 5
    j1, j0 = float(jax.jit(J1)(*x0)), float(jax.jit(J0)(*x0))
    assert abs(j1 - j0) > 1.0e-9 * abs(j0), (j1, j0)


@pytest.mark.parametrize("lane", _LANES)
def test_T_OPT_each_options_transient_gradient_holds_with_its_switches_free(
    rig: dict, lane: str
) -> None:
    """Each option's transient gradient holds with its switches free.

    (a) and (b) of the module's gate on the lane, three directions, none filtered (the module
    docstring). The jumps at the dynamic bit are the forward's own discontinuity, reported and
    banked; the central FD across the probe is printed beside AD (the acceptance twin's
    quantity).

    Args:
        rig: The patch, its start and its monthly SMB stream.
        lane: The lane.
    """
    line, x0, n_dyn = _lane(rig, lane)
    cross = _CROSS.get(lane, 3.0)
    rows = [_read(line, x0, v, n_dyn=n_dyn, cross_eps=cross) for v in _directions(lane, x0)]
    for i, r in enumerate(rows):
        print(
            f"\nT-OPT[{lane}] dir {i}: AD {r['ad']:+.4e} | (a) {r['match']} | (b) continuous "
            f"{r['cont']:.1e} (refined to depth {r['depth']}), {r['kinks']} kink intervals, "
            f"{r['crossings']} crossings, jumps {[f'{j[2]:+.2e}' for j in r['jumps']]} of dJ "
            f"{r['change']:+.3e}; central FD rel {r['cfd_rel']:.1e}"
        )
    _bank(lane, rows)
    assert all(r["match"] is not None for r in rows), "a direction has no matching ε"
    assert max(r["match"][1] for r in rows) < _TOL_A, [r["match"] for r in rows]
    assert max(r["cont"] for r in rows) < _TOL_B, [r["cont"] for r in rows]
    # coverage: the probe crosses the lane's discrete switch (the negative layers' set on the
    # thermal lane, the dynamic bit on the others)
    assert sum(r["crossings"] for r in rows) >= 1, "no direction crosses the lane's switch"


_INJECT = {
    # transport.py: the limiter's interior branch, its derivative severed, its value kept
    "fct": (
        T,
        "fct_layer",
        "f_in = jnp.minimum(1.0, jnp.maximum(0.0, (t_max - upwind) / "
        "((t_max_new - upwind) + eps)))",
        "f_in = jax.lax.stop_gradient(jnp.minimum(1.0, jnp.maximum(0.0, (t_max - upwind) / "
        "((t_max_new - upwind) + eps))))",
    ),
    # mass.py: the held cells' thickness, its derivative severed
    "held": (
        MS,
        "continuity_process",
        "return h_new if held is None else jnp.where(held, state.H, h_new)",
        "return h_new if held is None else jnp.where(held, jax.lax.stop_gradient(state.H), h_new)",
    ),
    # mass.py, read by energy.py: mali_loop's partly melted layer, its derivative severed
    "negative_layer": (
        MS,
        "apply_mass_balance_layers",
        "jnp.where(reached, c - ablat[None, :], col)",
        "jnp.where(reached, jax.lax.stop_gradient(c - ablat[None, :]), col)",
    ),
}


_NC_LANES = ("fct", "held", "negative_layer", "fed_tip", "window_mean", "remask", "bare_land")


@pytest.mark.parametrize("lane", _NC_LANES)
def test_T_OPT_FIRES_on_each_options_severed_derivative(
    rig: dict, monkeypatch: "pytest.MonkeyPatch", lane: str
) -> None:
    """Each lane's negative control.

    Where the option has a derivative branch of its own, a value- preserving ``stop_gradient`` on it
    (the source injected, its landing asserted, the forward asserted unchanged); where it has none,
    the option's value with its control lane's derivative, the derivative that does not see the
    option. For the window mean that is the only route: a ``stop_gradient`` on its step mean leaves
    AD bitwise (asserted), because a forcing carries no derivative in the controls. The re-mask is a
    selection too: its derivative is the forward's without it (`_no_remask`), the lane's own
    forward, derivative and census traced first so the replacement reaches only the control's. Each
    fires (a) on its lane.

    Args:
        rig: The patch, its start and its monthly SMB stream.
        monkeypatch: pytest's attribute and environment patcher.
        lane: The lane.
    """
    line, x0, n_dyn = _lane(rig, lane)
    dirs = _directions(lane, x0)
    g_nc = None
    if lane == "remask":
        z = jnp.zeros(1)
        f0 = float(line[0](z, x0, dirs[0])[0])
        g0 = float(line[1](z, x0, dirs[0])[0])
        line[2](z, x0, dirs[0])
        calls: list[Any] = []
        _no_remask(monkeypatch, calls)
        nc_line, _, _ = _lane(rig, lane)
        assert float(nc_line[0](z, x0, dirs[0])[0]) != f0, "the re-mask does not act on J"
        assert calls, "the re-mask's injection did not land"
        assert float(line[0](z, x0, dirs[0])[0]) == f0 and float(line[1](z, x0, dirs[0])[0]) == g0
        g_nc = nc_line[1]
    elif lane in _INJECT:
        nc_line = _severed_line(lane, monkeypatch, rig)
        f0 = float(line[0](jnp.zeros(1), x0, dirs[0])[0])
        assert float(nc_line[0](jnp.zeros(1), x0, dirs[0])[0]) == f0, "the injection moved J"
        g_nc = nc_line[1]
    else:
        g_nc = _lane(rig, _CONTROL[lane])[0][1]  # the control's derivative
        if lane == "window_mean":
            # the option's own derivative path is empty: its step mean severed, AD is bitwise
            def severed(self: "StepMeanField", t: "float | jax.Array", dt: float) -> "jax.Array":
                a, b = jnp.rint(t * SECONDS_PER_YEAR), jnp.rint((t + dt) * SECONDS_PER_YEAR)
                return jax.lax.stop_gradient(self.field.window_mean(a, b))

            monkeypatch.setattr(StepMeanField, "step_mean", severed)
            sev = _lane(rig, lane)[0][1]
            for v in dirs:
                z = jnp.zeros(1)
                assert float(sev(z, x0, v)[0]) == float(line[1](z, x0, v)[0]), (
                    "the window mean carries a derivative in the controls"
                )
            monkeypatch.undo()
    got = [
        _read(line, x0, v, n_dyn=n_dyn, cross_eps=0.0, accounting=False, g_line=g_nc) for v in dirs
    ]
    print(f"\nT-OPT[{lane}] NC: (a) {[r['match'] for r in got]}")
    assert any(r["match"] is not None and r["match"][1] > _TOL_A for r in got), got


def _severed_line(
    lane: "str",
    monkeypatch: "pytest.MonkeyPatch",
    rig: "dict[Any, Any]",
) -> "tuple":
    """The cost line with the lane's derivative severed by its injection.

    Args:
        lane: The lane.
        monkeypatch: pytest's attribute and environment patcher.
        rig: The patch, its start and its monthly SMB stream.

    Returns:
        The cost line with the derivative severed.
    """
    module, name, old, new = _INJECT[lane]
    src = pathlib.Path(cast("str", module.__file__)).read_text(encoding="utf-8")
    assert src.count(old) == 1, f"the injection's target is not in {module.__name__} once"
    ns = {"__name__": f"{module.__name__}_nc", "__file__": module.__file__}
    exec(compile(src.replace(old, new), cast("str", module.__file__), "exec"), ns)
    assert new in src.replace(old, new) and "stop_gradient" in new, "the injection did not land"
    if lane == "fct":
        monkeypatch.setattr(T, "fct_layer", ns["fct_layer"])
        nc_line, _, _ = _lane(rig, lane)
    elif lane == "held":
        nc_line, _, _ = _lane(
            rig,
            lane,
            mass=type("M", (), {name: staticmethod(cast("Callable[..., Any]", ns[name]))}),
        )
    else:
        monkeypatch.setattr(EN, "apply_mass_balance_layers", ns[name])
        nc_line, _, _ = _lane(rig, lane)
    return nc_line


# ---------------------------------------------------------------------------------------------
# FCT's reverse mode through the checkpointed scan, the sweep the inversion's products and gradients
# run (`inversion/problem.py`: a held `jax.linearize`, its push and its transpose). The lanes above
# are forward mode, which keeps no residuals and cannot see the step checkpoint's rematerialisation.
# ---------------------------------------------------------------------------------------------


def _u_direction(x0: tuple) -> "tuple[jax.Array, jax.Array]":
    rng = np.random.default_rng(17)
    h0, m0 = x0
    return (
        jnp.asarray(rng.normal(size=h0.shape) * np.asarray(h0 > 0, float)),
        jnp.asarray(rng.normal(size=m0.shape) * 0.05),
    )


@pytest.mark.parametrize("fluxes", T.FCT_FLUXES)
def test_T_OPT_FCTs_REVERSE_mode_holds_FD_at_FIRST_and_SECOND_order_through_the_checkpointed_scan(
    rig: dict, fluxes: str
) -> None:
    """FCT's reverse mode holds finite differences at first and second order.

    FCT's reverse mode on the fct lane's rig, three directions, none filtered, through the
    checkpointed scan (the module's (a): the largest ε on the ladder whose ±ε and ±ε/2 states keep
    the census and whose Richardson differences agree to 1e-8). First order: ``∇J·v`` by
    ``jax.grad`` against the Richardson difference of J. Second order: the Hessian-vector product
    ``jax.jvp(jax.grad(J))`` on ``u`` against the Richardson difference of ``∇J·u``. Both within
    1e-6, at both of `transport.FCT_FLUXES`' spellings. Under ``once`` the forward-mode read (a)
    too, since the JVP is what that variant moves, and every derivative within 1e-10 of the
    default's.

    Args:
        rig: The patch, its start and its monthly SMB stream.
        fluxes: The FCT scheme's spelling.
    """
    fct_reverse_reads = _fct_reverse_reads(fluxes, rig)
    assert all(
        r["match"] is not None
        for r in fct_reverse_reads.r0 + fct_reverse_reads.r1 + fct_reverse_reads.r2
    ), "a direction has no matching ε"
    for rows in (fct_reverse_reads.r0, fct_reverse_reads.r1, fct_reverse_reads.r2):
        assert max(r["match"][1] for r in rows) < _TOL_A, [r["match"] for r in rows]
    if fluxes != "fused":
        J0, census0, _x, _n = _program(rig, "fct")
        base_first, base_second = _reverse_lines(J0, census0, fct_reverse_reads.u)
        base_fwd = _line(J0, census0)
        z = jnp.zeros(1)
        for v in fct_reverse_reads.dirs:
            for got, want in (
                (fct_reverse_reads.fwd[1], base_fwd[1]),
                (fct_reverse_reads.first[1], base_first[1]),
                (fct_reverse_reads.second[1], base_second[1]),
            ):
                a, b = (
                    float(got(z, fct_reverse_reads.x0, v)[0]),
                    float(want(z, fct_reverse_reads.x0, v)[0]),
                )
                assert abs(a - b) <= 1.0e-10 * abs(b), (a, b)


def _fct_reverse_reads(
    fluxes: "str",
    rig: "dict[Any, Any]",
) -> "types.SimpleNamespace":
    """The FCT lane's first and second order reverse reads along its directions.

    Args:
        fluxes: The FCT scheme's spelling.
        rig: The patch, its start and its monthly SMB stream.

    Returns:
        A namespace: ``dirs``, the directions; ``first``, the first-order reverse line; ``fwd``, the
        forward line; ``r0``, the forward line's reads; ``r1``, the first-order reads; ``r2``, the
        second-order reads; ``second``, the second-order reverse line; ``u``, the reverse direction;
        ``x0``, the base point.
    """
    J, census, x0, n_dyn = _program(rig, "fct", fluxes=fluxes)
    u = _u_direction(x0)
    first, second = _reverse_lines(J, census, u)
    dirs = _directions("fct", x0)
    r1 = [_read(first, x0, v, n_dyn=n_dyn, cross_eps=0.0, accounting=False) for v in dirs]
    r2 = [_read(second, x0, v, n_dyn=n_dyn, cross_eps=0.0, accounting=False) for v in dirs]
    fwd = _line(J, census)
    r0 = [_read(fwd, x0, v, n_dyn=n_dyn, cross_eps=0.0, accounting=False) for v in dirs]
    print(
        f"\nT-OPT[fct, {fluxes}] forward mode {[r['match'] for r in r0]}, reverse first order "
        f"{[r['match'] for r in r1]}, second order {[r['match'] for r in r2]}"
    )
    _bank(f"fct_reverse_{fluxes}", {"forward": r0, "first": r1, "second": r2})
    return types.SimpleNamespace(
        dirs=dirs, first=first, fwd=fwd, r0=r0, r1=r1, r2=r2, second=second, u=u, x0=x0
    )


def test_T_OPT_the_FCT_FLUXES_variant_is_ABSENT_from_the_default_and_keeps_its_forward(
    rig: dict,
) -> None:
    """The default is the PROGRAM it was and the variant is not in it.

    The default is the PROGRAM it was and the variant is not in it (`test_dt_derivative.py`'s
    precedent), on the fct lane's rig: the traced program with the spelling unspelled is
    character-for-character the one with ``fused`` spelled; ``once``'s carries one more ``cond``
    (`transport.computed_once`, the fluxes' buffer), and its J is the default's bitwise. NC: an
    unknown spelling is refused by name.

    Args:
        rig: The patch, its start and its monthly SMB stream.
    """
    progs = {k: _program(rig, "fct", fluxes=k) for k in (None, "fused", "once")}
    jx = {k: str(jax.make_jaxpr(p[0])(*p[2])) for k, p in progs.items()}
    assert jx[None] == jx["fused"], "spelling the default changed the traced program"
    assert jx["once"].count("cond[") == jx[None].count("cond[") + 1, (
        jx[None].count("cond["),
        jx["once"].count("cond["),
    )
    (J0, _c, x0, _n), (J1, _c1, _x, _n1) = progs[None], progs["once"]
    assert float(jax.jit(J0)(*x0)) == float(jax.jit(J1)(*x0)), "the variant moved J"
    with pytest.raises(ValueError, match="fct_fluxes must be one of"):
        T.fct_scheme_from_config(
            _AS.stepping_config(adaptive_timestep=False), rig["geom"], None, "kept"
        )


def test_T_OPT_the_FCT_FLUXES_gate_FIRES_on_a_severed_buffer(
    rig: dict, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """The variant's negative control.

    Under ``once`` the fluxes' buffer severed by a value- preserving ``stop_gradient``
    (`transport.computed_once` patched; its landing asserted by its calls and by J's value). The
    forward-mode and the first-order reverse reads (a) fire.

    Args:
        rig: The patch, its start and its monthly SMB stream.
        monkeypatch: pytest's attribute and environment patcher.
    """
    calls = []
    orig = T.computed_once

    def severed(x: "tuple[jax.Array, jax.Array]", live: tuple) -> "tuple[jax.Array, jax.Array]":
        calls.append(1)
        return jax.tree_util.tree_map(jax.lax.stop_gradient, orig(x, cast("jax.Array", live)))

    J, census, x0, n_dyn = _program(rig, "fct", fluxes="once")
    first, _ = _reverse_lines(J, census, _u_direction(x0))
    fwd = _line(J, census)
    dirs = _directions("fct", x0)
    j0 = float(first[0](jnp.zeros(1), x0, dirs[0])[0])
    monkeypatch.setattr(T, "computed_once", severed)
    nc_first, nc_fwd = _severed_buffer_lines(rig, x0)
    assert float(nc_first[0](jnp.zeros(1), x0, dirs[0])[0]) == j0, "the injection moved J"
    assert calls, "the severed buffer was not the variant's"
    for line, nc in ((fwd, nc_fwd), (first, nc_first)):
        got = [
            _read(line, x0, v, n_dyn=n_dyn, cross_eps=0.0, accounting=False, g_line=nc[1])
            for v in dirs
        ]
        print(f"\nT-OPT[fct, once] NC: (a) {[r['match'] for r in got]}")
        assert any(r["match"] is not None and r["match"][1] > _TOL_A for r in got), got


def _severed_buffer_lines(
    rig: "dict[Any, Any]",
    x0: "tuple",
) -> "tuple":
    """The FCT lane's lines with its flux buffer read once.

    Args:
        rig: The patch, its start and its monthly SMB stream.
        x0: The base point.

    Returns:
        ``nc_first``, the severed first-order reverse line; ``nc_fwd``, the severed forward line.
    """
    Jn, census_n, _x, _n = _program(rig, "fct", fluxes="once")
    nc_first, _ = _reverse_lines(Jn, census_n, _u_direction(x0))
    nc_fwd = _line(Jn, census_n)
    return nc_first, nc_fwd


def test_T_OPT_FCTs_REVERSE_mode_gate_FIRES_on_a_severed_limiter(
    rig: dict, monkeypatch: "pytest.MonkeyPatch"
) -> None:
    """The reverse-mode gate's negative control.

    The limiter's interior branch severed by T-opt's own injection (`_INJECT["fct"]`, a
    value-preserving ``stop_gradient``; its landing and J's value asserted). The first-order read
    (a) of ``jax.grad`` fires.

    Args:
        rig: The patch, its start and its monthly SMB stream.
        monkeypatch: pytest's attribute and environment patcher.
    """
    J, census, x0, n_dyn = _program(rig, "fct")
    first, _ = _reverse_lines(J, census, _u_direction(x0))
    dirs = _directions("fct", x0)
    j0 = float(first[0](jnp.zeros(1), x0, dirs[0])[0])
    _sever_limiter(monkeypatch)
    Jn, census_n, _x, _n = _program(rig, "fct")
    nc_first, _ = _reverse_lines(Jn, census_n, _u_direction(x0))
    assert float(nc_first[0](jnp.zeros(1), x0, dirs[0])[0]) == j0, "the injection moved J"
    got = [
        _read(first, x0, v, n_dyn=n_dyn, cross_eps=0.0, accounting=False, g_line=nc_first[1])
        for v in dirs
    ]
    print(f"\nT-OPT[fct] reverse NC: (a) {[r['match'] for r in got]}")
    assert any(r["match"] is not None and r["match"][1] > _TOL_A for r in got), got


def _sever_limiter(
    monkeypatch: "pytest.MonkeyPatch",
) -> "None":
    """Sever the FCT limiter's derivative by its injection.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    module, name, old, new = _INJECT["fct"]
    src = pathlib.Path(cast("str", module.__file__)).read_text(encoding="utf-8")
    assert src.count(old) == 1, f"the injection's target is not in {module.__name__} once"
    ns = {"__name__": f"{module.__name__}_nc", "__file__": module.__file__}
    exec(compile(src.replace(old, new), cast("str", module.__file__), "exec"), ns)
    assert new in src.replace(old, new) and "stop_gradient" in new, "the injection did not land"
    monkeypatch.setattr(T, "fct_layer", ns["fct_layer"])
