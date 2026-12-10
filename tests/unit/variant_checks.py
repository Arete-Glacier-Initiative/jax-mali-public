"""The declared variants' checks: the traced loop, the principles, the spellings' one reader.

The bodies of `test_declared_variants`'s variant rows: each variant survives a traced transient loop
and moves its cost (`_TRACED_DRIVEN`); each names a principle its coverage agrees with, the compact
ramp's moments computed; and no derivative spelling is read from the environment but by its one
resolver (`_SPELLING_READER`).
"""

import ast
import pathlib
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import pytest

if TYPE_CHECKING:
    from typing import Any

    import jax


_TRACED_DRIVEN = {
    "smooth melt gating (proportional connectivity)",
    "proportional connectivity (the flood fill)",
    "smooth berg removal (front maintenance)",
}


_CALLBACK_SIDE = {
    "smooth grounded fraction (GLP)": (
        "tests/petsc/test_fo_transient.py",
        "glp_mode",
    ),
    "smooth dynamic extent (the marine-margin mask)": (
        "tests/petsc/test_fo_transient.py",
        "dyn_extent_width",
    ),
    "softmin marine-extension source (the argmin)": (
        "tests/petsc/test_fo_transient.py",
        "marine_ext_softmin",
    ),
    # driven by the third arm of the same row, which supplies the lateral superset the mode requires
    # from the two arms' own trajectories.
    "smooth lateral/calving-front sideset membership": (
        "tests/petsc/test_fo_transient.py",
        "lateral_smoothing",
    ),
    # measured off by default, and driven through a transient by the same row's fourth arm so the
    # refusal rests on a number rather than on caution.
    "smooth edge dynamic-margin membership (the uphill gate)": (
        "tests/petsc/test_fo_transient.py",
        "margin_smoothing",
    ),
}


_REVERSE_ROW = "test_the_composed_transient_runs_with_the_fo_variants_ON"


def check_every_variant_survives_the_traced_loop() -> None:
    """Check each driven variant's transient loop traces, differentiates and moves its cost."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.conservation.mass import continuity_process
    from jaxmali.core.controls import Controls
    from jaxmali.model import forward
    from jaxmali.parameterizations.melt import ismip6_bmb_provider, mismip_bmb_provider

    rig = _traced_loop_rig()

    # the ISMIP6 provider needs its forcing fields; fabricate the smallest set that
    # exercises the vertical interpolation (two layers, a real gradient).
    z_ocean = np.array([-100.0, -800.0])
    tf_3d = np.stack([np.full(rig.n, 1.5), np.full(rig.n, 3.0)])
    basin = np.zeros(rig.n, dtype=np.int32)

    providers = {
        "mismip": lambda w: mismip_bmb_provider(
            rig.mesh, rig.bed, smooth_flotation_width=w, **rig.rho
        ),
        "ismip6": lambda w: ismip6_bmb_provider(
            rig.mesh,
            rig.bed,
            tf_3d=cast("Any", jnp.asarray(tf_3d)),
            z_ocean=jnp.asarray(z_ocean),
            basin=basin,
            n_basins=1,
            delta_t=0.0,
            gamma0=1.0e4,
            offset=jnp.zeros(rig.n),
            smooth_flotation_width=w,
            **rig.rho,
        ),
    }

    report = {}
    for law, make in providers.items():
        for tag, w in (("hard", None), ("variant", rig.width)):
            procs: tuple[Any, ...] = (
                rig.vel,
                continuity_process(bed_topography=rig.bed, bmb_fn=make(w)),
            )

            def cost(h: "jax.Array", procs: tuple = procs) -> "jax.Array":
                traj = forward(
                    rig.mesh,
                    rig.cfg,
                    rig.state0.with_(H=h),
                    Controls(),
                    procs,
                    dt=0.05,
                    n_steps=2,
                )
                return jnp.sum(traj.state.H * rig.mesh.area_cell)

            # Trace + JIT: this is the arm the BMB tracer defect fails.
            v = float(jax.jit(cost)(jnp.asarray(rig.h0)))
            # Differentiate: reverse mode through the same scan.
            g = np.asarray(jax.jit(jax.grad(cost))(jnp.asarray(rig.h0)))
            assert np.isfinite(v) and np.isfinite(g).all(), (
                f"{law}/{tag}: the transient produced a non-finite value or gradient "
                f"(v={v}, {int((~np.isfinite(g)).sum())} non-finite gradient entries)"
            )
            report[(law, tag)] = (v, float(np.abs(g).max()))
        # Coverage: the variant must move something, or the arm ran dead code.
        dv = abs(report[(law, "variant")][0] - report[(law, "hard")][0])
        assert dv > 0.0, (
            f"{law}: the variant's 2-step trajectory is identical to the default's, so "
            "this arm traced the variant's code without reaching its physics"
        )

    # ---- the berg-removal variant, driven through the same traced loop -------
    # (trace-exposed like the melt variants: front.py runs inside the scan). The
    # fixture needs a collar mid-ramp so the smooth path's physics is reached.
    from jaxmali.parameterizations.front import (
        remove_icebergs_process,
        remove_small_islands_process,
    )

    bed_f = np.full(rig.n, -800.0)
    bed_f[:2] = -10.0
    h_f = np.full(rig.n, 100.0)
    h_f[2:5] = np.array([12.5, 15.0, 17.5])  # the collar, mid-ramp
    for tag, w in (("hard", None), ("variant", 1.0)):
        procs = (
            rig.vel,
            continuity_process(bed_topography=bed_f, bmb_fn=None),
            # Both front variants ride the same traced-loop arm (the islands'
            # sequential scan is the trace-hazard case par excellence).
            remove_small_islands_process(bed_f, smoothing_width=w),
            remove_icebergs_process(bed_f, smoothing_width=w),
        )

        def cost_f(h: "jax.Array", procs: tuple = procs) -> "jax.Array":
            traj = forward(
                rig.mesh, rig.cfg, rig.state0.with_(H=h), Controls(), procs, dt=0.05, n_steps=2
            )
            return jnp.sum(traj.state.H * rig.mesh.area_cell)

        v = float(jax.jit(cost_f)(jnp.asarray(h_f)))
        g = np.asarray(jax.jit(jax.grad(cost_f))(jnp.asarray(h_f)))
        assert np.isfinite(v) and np.isfinite(g).all(), (
            f"bergs/{tag}: non-finite through the traced loop "
            f"({int((~np.isfinite(g)).sum())} bad gradient entries)"
        )
        report[("bergs", tag)] = (v, float(np.abs(g).max()))
    assert abs(report[("bergs", "variant")][0] - report[("bergs", "hard")][0]) > 0.0, (
        "bergs: the variant's trajectory is identical to the default's — the smooth "
        "path's physics was never reached"
    )

    print(
        "\nT4: "
        + ", ".join(f"{law}/{tag} |g|max {g:.3e}" for (law, tag), (_v, g) in report.items())
        + f" | {len(_TRACED_DRIVEN)} driven, {len(_CALLBACK_SIDE)} callback-side"
    )


def _traced_loop_rig() -> types.SimpleNamespace:
    """Assert every variant is accounted for in the traced-loop row, and build its planar transient.

    Returns:
        ``bed``, ``cfg``, ``h0``, ``mesh``, ``n``, ``rho``, ``state0``, ``vel``, ``width``, by name.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.core.config import config_from_namelist
    from jaxmali.core.state import ModelState
    from jaxmali.mesh.synthetic import synthetic_planar_mesh, uniform_flow_on_edges
    from jaxmali.parameterizations import thresholds as th
    from jaxmali.solver.base import velocity_process

    repo = pathlib.Path(__file__).resolve().parents[2]

    # ---- (a) completeness against the default-identity row's own list
    # -----------------------------
    accounted = _TRACED_DRIVEN | set(_CALLBACK_SIDE)
    declared = {v.name for v in th.VARIANTS}
    assert declared <= accounted, (
        f"declared variants with no the traced-loop row entry: {sorted(declared - accounted)}. "
        "Every variant is either DRIVEN through the traced loop here or declared callback-side "
        "with the gate that drives it — silence is how the BMB tracer defect shipped"
    )
    assert accounted <= declared, (
        "the traced-loop row accounts for variants that are not declared: "
        f"{sorted(accounted - declared)}"
    )
    for name, (gate, selector) in _CALLBACK_SIDE.items():
        assert (repo / gate).exists(), f"{name}: callback-side gate {gate} does not exist"
        text = (repo / gate).read_text()
        assert selector in text, (
            f"{name}: {gate} never mentions {selector!r}, so it does not actually drive "
            "this variant and the exemption is a citation nobody can follow"
        )
        # The reverse clause, and it is the half the exemption was missing: the
        # trace hazard the callback removes is the forward one, and the adjoint
        # sweep is a jitted vjp over traced masks. A gate that only runs the
        # variant forwards does not discharge this exemption.
        assert _REVERSE_ROW in text, (
            f"{name}: {gate} has no {_REVERSE_ROW!r} — the callback-side "
            "exemption is from the FORWARD trace hazard only; `head._sweep` passes "
            "`cell_m`/`sel` TRACED, so the variant owes one REVERSE pass through "
            "the traced loop"
        )
        assert "jax.grad(" in text, (
            f"{name}: {gate} never takes a `jax.grad` — see above; the reverse pass "
            "is the exemption's own condition"
        )
    # The exemption's STRUCTURAL premise, demonstrated by a row rather than argued:
    # a backend doing host-side `float()`/`np.asarray` on its iterate runs fine
    # inside `model.forward`, which is only true while the seam is a callback.
    seam_row = repo / "tests" / "unit" / "test_toy_solver.py"
    assert seam_row.exists() and "test_toy_drives_the_prognostic_loop" in seam_row.read_text(), (
        "the callback-side exemption rests on the solver seam being a pure_callback, "
        "and the row that demonstrates it (test_toy_drives_the_prognostic_loop) is gone"
    )

    # ---- (b) the driven arms ------------------------------------------------
    cfg = config_from_namelist(
        "config_ice_density = 910.0\nconfig_ocean_density = 1028.0\n"
        "config_dynamic_thickness = 10.0\nconfig_default_flowParamA = 3.17e-24\n"
        "config_flowLawExponent = 3.0\n",
        # the hard arms below select MALI's kernel through the FO-owned modes
        # (clause 2: smooth is the resolver default, and the namespace resteer
        # moved the modes out of MALI's namelist); the variant arms override
        # through the factories' kwargs as ever
        fo_modes={"front_maintenance_smoothing": "none", "bmb_flotation_smoothing": "none"},
    )
    mesh = synthetic_planar_mesh(7, 5)
    n = int(mesh.n_cells)
    rho = dict(rho_ice=cfg.rho_ice, rho_ocean=cfg.rho_ocean, sea_level=cfg.sea_level)
    width = cfg.dynamic_thickness  # Inherited; never a second knob

    # A straddling marine fixture, asserted: some cells are bare marine water (the
    # fill's seed), some float, some are grounded within the ramp of flotation. A
    # state where nothing is near the switch would run the variant's code and
    # exercise none of its branches.
    bed = np.full(n, -500.0)
    h0 = np.full(n, 300.0)
    h0[:4] = 0.0  # bare marine water — the seed
    h_flot = (cfg.rho_ocean / cfg.rho_ice) * (cfg.sea_level - bed)
    h0[4:8] = h_flot[4:8] - 2.0  # floating with margin
    h0[8:12] = h_flot[8:12] + 2.0  # grounded, inside the ramp
    assert (h0 <= 0).any(), "no seed cells — the flood fill has nothing to grow from"
    assert (h0 > h_flot).any() and (h0 < h_flot).any(), "no flotation straddle"
    assert (np.abs(h0 - h_flot) < width).any(), "nothing inside the ramp"

    state0 = ModelState(H=jnp.asarray(h0), u_edge=jnp.zeros(mesh.n_edges))
    vel = velocity_process(lambda m, s, c: uniform_flow_on_edges(m, 1.0, 0.0))
    return types.SimpleNamespace(
        bed=bed, cfg=cfg, h0=h0, mesh=mesh, n=n, rho=rho, state0=state0, vel=vel, width=width
    )


def _moment(
    rho: "Callable[[float], float | jax.Array]", k: int, window: tuple[float, float] = (-0.5, 0.5)
) -> float:
    """The k-th projection moment of `rho - H` over `window`.

    TWO things this signature encodes, both load-bearing.

    (1) the integration is split at the jump. `e = rho - H` is discontinuous at
    0, so one Gauss rule across it converges slowly and reads M1 to ~4e-7 instead
    of ~1e-15 — and a gate that cannot tell -1/56 from -1/56 + 4e-7 cannot see a
    kernel swapped for a nearby one.

    (2) the window is an ARGUMENT, because **the projection condition is
    per element**, and that is exactly what separates a compact kernel from a
    sigmoid. Over a window centred on the contour a sigmoid looks perfect: it is
    antisymmetric (`sigma(-s) = 1 - sigma(s)`), so its error is odd and both
    moments vanish on any symmetric window. The failure appears on an element the
    contour does not cross, where the hard indicator is identically 0 and the
    sigmoid is not — a one-sided bias that no symmetric window can see. That is
    the measured 0.2689: `sigma(-1)` is 0.26894, i.e. a bare cell one width below
    the 10 m threshold reads 0.269 of full ice physics instead of 0.

    Args:
        rho: The ramp, as a function of the scaled level.
        k: The moment's order.
        window: The element's interval of the scaled level.

    Returns:
        The moment.
    """
    import numpy as np

    lo_w, hi_w = window
    x, w = np.polynomial.legendre.leggauss(80)
    total = 0.0
    for lo, hi in ((lo_w, min(0.0, hi_w)), (max(0.0, lo_w), hi_w)):
        if hi <= lo:
            continue
        s = lo + (hi - lo) * (x + 1.0) / 2.0
        ww = w * (hi - lo) / 2.0
        step = 0.0 if hi <= 0.0 else 1.0
        total += float(ww @ ((s**k) * (np.asarray(rho(cast("float", s))) - step)))
    return total


def check_every_variant_names_its_principle() -> None:
    """Check each variant's principle against its coverage, the ramp's moments and the controls."""
    import numpy as np

    from jaxmali.parameterizations import thresholds as th

    # ---- 1. every variant names a principle, and the obligations follow ------
    assert len(th.VARIANTS) >= 4, "too few variants for the walk to prove anything"
    for v in th.VARIANTS:
        assert v.principle in th.PRINCIPLES, (
            f"{v.name!r} declares principle {v.principle!r}, not one of "
            f"{th.PRINCIPLES}. A variant whose construction was settled by no "
            "stated principle was settled by taste"
        )
        owes_exact = th.PRINCIPLE_OWES_EXACT_FORM[v.principle]
        why_exact = (
            "Coverage means the exact integral EXISTS, so not naming it is an unbuilt row"
            if owes_exact
            else "Only coverage has an exact form; claiming one here is the area-cut "
            "error `8d84494` refuted — a membership rule dressed as a geometric fraction"
        )
        assert bool(v.exact_form) == owes_exact, (
            f"{v.name!r} is {v.principle!r} and names "
            f"{'an' if v.exact_form else 'no'} exact form. {why_exact}"
        )
        # and a coverage variant may not carry a smoothing width: the exact
        # construction is available, and substituting a ramp for it measured
        # ~200x less effective on the one live instance (0.17 % vs 33.70 %).
        assert th.PRINCIPLE_OWES_A_KERNEL[v.principle] is not owes_exact
    principles = {v.principle for v in th.VARIANTS}
    assert principles == set(th.PRINCIPLES), (
        f"principles exercised by a live variant: {sorted(principles)}; declared: "
        f"{sorted(th.PRINCIPLES)}. A principle no variant uses is untested prose, "
        "and one used by every variant is not a discriminator"
    )

    # ---- 2. The falsification check -----------------------------------------
    # Coverage and the hard limit must agree wherever both apply. Evaluated on a
    # fixture asserted to straddle: a triangle with mixed nodal signs (where only
    # the exact form has anything to say) and triangles of uniform sign (where
    # the hard limit does).
    covered = [v for v in th.VARIANTS if v.principle == "coverage"]
    assert covered, "no coverage variant — the falsification check cannot fire"
    for v in covered:
        mod, fn = cast("str", v.exact_form).split(":")
        assert mod.endswith("extent.py"), f"unexpected home for an exact form: {mod}"
        _assert_the_exact_fraction_is_the_cut_area(fn)

    # ---- 3. The kernel, closed-form properties computed ---------------------
    ramp = _compact_ramp_moments()
    ss = np.linspace(-0.5, 0.5, 4001)
    vals = sum(ramp.c[k] * ss**k for k in range(ramp.n))
    slope = sum(k * ramp.c[k] * ss ** (k - 1) for k in range(1, ramp.n))
    # the construction is asserted to be first-moment exact before its verdict is
    # read — otherwise "non-monotone" could be an artifact of a bad solve.
    assert _moment(
        lambda z: np.clip(sum(ramp.c[k] * z**k for k in range(ramp.n)), None, None), 1
    ) == (pytest.approx(0.0, abs=1e-9)), (
        "the constructed kernel is not first-moment exact, so it proves nothing"
    )
    assert slope.min() < -0.1, (
        f"the first-moment-exact quintic is monotone (min slope {slope.min():.4f}) — "
        "that contradicts M1 = -Var(rho')/2, and the identity is what the whole "
        "shape argument rests on"
    )
    assert vals.min() < -0.05 and vals.max() > 1.05, (
        f"it stays inside [0, 1] ({vals.min():.4f}, {vals.max():.4f}) — the "
        "inadmissibility claim (a negative melt fraction) needs the overshoot"
    )

    # ---- 3b. Every ramp-carrying variant calls the projection kernel --------
    # A conservation or set-membership variant's kernel must reach `compact_ramp` in its source, and
    # must not call the retained sigmoid — two ramps would drift exactly as `_flotation_ramp`'s old
    # docstring warned, and a live sigmoid call site would be that drift. Coverage variants owe
    # `exact_form` instead (clause 2/NC2). Source-checked: names come from the code, not from a
    # comment.
    import importlib
    import inspect as _inspect

    # kernels that are level-1 combining algebra only — the leaf ramp arrives as
    # an input, so there is no scalar threshold in them to smooth. Dispositioned,
    # not silently skipped, and the reason must carry its weight.
    algebra_only = {
        "mesh/operators.py:flood_fill_fraction": (
            "Level-1 combining algebra only (OR -> max, AND -> multiply over "
            "fractions supplied by the caller): the leaf ramp is the caller's "
            "`grow_fraction`/`seed_mask`, built from floating_fraction or "
            "dynamic_fraction, each covered by its own variant row here"
        ),
        "parameterizations/extent.py:dynamic_margin_fraction": (
            "Level-1 combining algebra only (OR -> max, AND -> multiply, NOT -> "
            "1-x over the CALLER's cell fraction): the single leaf is rank 2's "
            "`dynamic_fraction`, covered by that variant's row here. The rule it "
            "smooths — some adjacent cell dynamic AND some adjacent cell not — "
            "has no scalar threshold of its own, so there is no width to pick"
        ),
        "parameterizations/front.py:front_fractions": (
            "Level-1 combining algebra only since the change: both leaves "
            "are registered variants of their own — flotation is "
            "`extent.floating_fraction` and the dynamic bit is rank 2's "
            "`extent.dynamic_fraction`, routed through `front_geometry.dynamic_bit` so the "
            "front path and the FEM path cannot spell the same mask two ways. The "
            "trio's own algebra is `grounded = ice - flot`, which introduces no "
            "threshold and therefore no width. Before that date this kernel carried "
            "its OWN `compact_ramp(hh - config.dynamic_thickness, w_dyn)` — a second "
            "spelling of rank 2's leaf, which is exactly the drift this rule forbids, "
            "and it was stage 1 ALONE where `mali_masks` has two"
        ),
        "parameterizations/extent.py:lateral_margin_fraction": (
            "Level-1 combining algebra only (OR -> max, AND -> multiply, NOT -> "
            "1-x over the CALLER's fractions): every leaf is rank 2's own cell/"
            "vertex fraction, built by `dynamic_fraction` and covered by that "
            "variant's row here. The rule it smooths is a pure CONJUNCTION of "
            "memberships (own triangle dynamic AND across not AND some edge cell "
            "non-dynamic non-Dirichlet) with no scalar threshold of its own, "
            "which is why it introduces no width — the selector split "
            "gave it its own SWITCH, not its own ramp"
        ),
    }
    for why in algebra_only.values():
        assert len(why) > 60, "an algebra-only exemption must say what covers the leaf"
    for v in th.VARIANTS:
        if v.principle == "coverage" or v.kernel in algebra_only:
            continue
        mod_path, fn_name = v.kernel.split(":")
        mod = cast(
            "Any", importlib.import_module("jaxmali." + mod_path[: -len(".py")].replace("/", "."))
        )
        src_k = _inspect.getsource(getattr(mod, fn_name))
        assert "compact_ramp(" in src_k, (
            f"variant {v.name!r}'s kernel {v.kernel} does not call the "
            f"projection kernel ({th.PROJECTION_KERNEL}) — a second ramp is the "
            "drift the one-kernel rule forbids"
        )
        assert "_flotation_ramp(" not in src_k, (
            f"variant {v.name!r}'s kernel {v.kernel} still calls the retained "
            "NC sigmoid — the migration regressed"
        )

    # ---- negative controls — the principle row must reject the constructions it replaced ----
    # NC1: the sigmoid. This is the construction the projection method rules out — retained as
    # `_flotation_ramp`, the declared nc kernel, off every live path — and it is monotone,
    # C-infinity and mean-zero, so a row that cannot tell it from the quintic is asserting nothing.
    # It fails on compact support, which is the requirement with the measured footprint (0.2689 on
    # every bare cell).
    _assert_the_principle_controls_fire(covered, ramp.rho)

    print(
        f"\nT6: {len(th.VARIANTS)} variants over {len(th.PRINCIPLES)} principles "
        f"({', '.join(sorted(principles))}); coverage agrees with the hard limit on "
        f"{len(covered)} row(s); kernel M0 = {_moment(ramp.rho, 0):+.2e}, "
        f"M1 = {ramp.m1:.10f} (= -Var/2, Var = {ramp.var:.8f}); the first-moment-exact quintic "
        f"dips to slope {slope.min():.4f} and reaches {vals.max():.4f}"
    )


def _assert_the_exact_fraction_is_the_cut_area(fn: str) -> None:
    """Assert an exact fraction at a triangle's nodes is the analytic cut area.

    Args:
        fn: The exact fraction's name in `parameterizations/extent.py`.
    """
    import numpy as np

    from jaxmali.parameterizations import extent as ex

    exact = getattr(ex, fn)
    # phi > 0 => grounded, per `grounded_area_fraction`'s own convention.
    phi = np.array(
        [
            [1.0, 1.0, 1.0],  # uniform grounded  -> hard limit says 1
            [-1.0, -1.0, -1.0],  # uniform floating -> hard limit says 0
            [1.0, -1.0, -1.0],  # mixed — only the exact form has content
            [1.0, 1.0, -1.0],  # mixed, the other topology
        ]
    )
    frac = np.asarray(exact(phi))
    # The straddle is asserted, not assumed (a uniform fixture can certify broken code — a
    # Wachspress implementation agreed to 5.5e-15 while wrong).
    mixed = (phi > 0).sum(axis=1)
    assert set(np.unique(mixed)) == {0, 1, 2, 3}, (
        f"the fixture does not straddle: nodal-positive counts {np.unique(mixed)}"
    )
    assert frac[0] == 1.0 and frac[1] == 0.0, (
        f"COVERAGE AND THE HARD LIMIT DISAGREE on a uniform element: "
        f"{fn} reads {frac[0]} / {frac[1]} where the boolean reads 1 / 0. "
        "This is the framework's falsification condition and it has fired — "
        "which breaks the projection method or forces a third principle"
    )
    assert 0.0 < frac[2] < 1.0 and 0.0 < frac[3] < 1.0, (
        "the exact form is constant across the mixed elements, so the fixture "
        "cannot tell it from the boolean it replaces"
    )
    # and the mixed values are the analytic cut areas, cross-checked against
    # the geometry rather than against the code under test: one positive node
    # of a symmetric triangle cuts off 1/4 of the area, two cut off 3/4.
    assert frac[2] == pytest.approx(0.25) and frac[3] == pytest.approx(0.75), (
        f"the cut areas are {frac[2]} / {frac[3]}, not the analytic 1/4 / 3/4"
    )


def _compact_ramp_moments() -> types.SimpleNamespace:
    """Assert the compact ramp's support and moments; return the ramp and its moments.

    Returns:
        ``c``, ``m1``, ``n``, ``rho``, ``var``, by name.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.parameterizations import extent as ex
    from jaxmali.parameterizations import thresholds as th

    assert th.PROJECTION_KERNEL.endswith(":compact_ramp")

    def rho(s: float) -> jax.Array:
        return ex.compact_ramp(cast("jax.Array", s), 1.0)

    # compact support, exactly — this is the property the sigmoid lacks and the
    # measured cost of lacking it is 0.2689 on every bare cell.
    assert float(ex.compact_ramp(cast("jax.Array", -0.5), 1.0)) == 0.0
    assert float(ex.compact_ramp(cast("jax.Array", 0.5), 1.0)) == 1.0
    assert float(ex.compact_ramp(cast("jax.Array", -1e3), 1.0)) == 0.0
    assert float(ex.compact_ramp(cast("jax.Array", 1e3), 1.0)) == 1.0
    # M0 = 0 exactly (antisymmetry): the ramp is centred on the contour.
    assert _moment(rho, 0) == pytest.approx(0.0, abs=1e-12), (
        "M0 != 0: the ramp is not centred on the contour, which is the ONE "
        "projection condition a monotone kernel can actually satisfy"
    )
    # M1 = -Var/2 = -1/56. Not a condition — an identity, and it is the whole
    # reason the shape is fixed by smoothness rather than by a moment.
    m1 = _moment(rho, 1)
    assert m1 == pytest.approx(th.PROJECTION_KERNEL_M1_COEFF, rel=1e-9), (
        f"M1 = {m1:.12f}, expected {th.PROJECTION_KERNEL_M1_COEFF:.12f} = -Var/2 "
        f"with Var = {th.PROJECTION_KERNEL_VARIANCE}. Either the kernel changed or "
        "the identity M1 = -E[s^2]/2 does not hold, and the second would be a "
        "bigger finding than the first"
    )
    # the identity itself, from rho' rather than from rho — an independent route
    # to the same number, so a wrong kernel cannot satisfy both by coincidence.
    s = np.linspace(-0.4999, 0.4999, 20001)
    d = np.asarray(jax.vmap(jax.grad(rho))(jnp.asarray(s)))
    assert d.min() >= -1e-9, f"the kernel is NOT MONOTONE: min rho' = {d.min()}"
    assert np.trapezoid(d, s) == pytest.approx(1.0, rel=1e-6)
    assert np.trapezoid(s * d, s) == pytest.approx(0.0, abs=1e-9)  # mean zero
    var = float(np.trapezoid(s * s * d, s))
    assert var == pytest.approx(th.PROJECTION_KERNEL_VARIANCE, rel=1e-4)
    assert -var / 2.0 == pytest.approx(m1, rel=1e-3)
    # C2: rho'' -> 0 at both ends, which is what an HVP needs and what fixes the
    # degree once compact support and monotonicity have fixed the family.
    d2 = jax.grad(jax.grad(rho))
    for end in (-0.5, 0.5):
        assert abs(float(d2(jnp.float64(end)))) < 1e-9
    # The hard limit is bitwise, and its gradient is finite — the guard is on the
    # denominator so the unselected branch cannot carry a NaN cotangent (the where-NaN register).
    x = jnp.array([-1.0, -1e-9, 0.0, 1e-9, 1.0])
    assert np.array_equal(np.asarray(ex.compact_ramp(x, 0.0)), np.array([0.0, 0.0, 0.0, 1.0, 1.0]))
    g0 = jax.grad(lambda a: jnp.sum(ex.compact_ramp(a, 0.0)))(x)
    assert bool(jnp.all(jnp.isfinite(g0))), f"gradient at width=0 is not finite: {g0}"

    # ---- 4. The impossibility, computed ------------------------------------
    # `monotone + BOTH moments` is achievable at no smoothness order, and the obstruction is not
    # smoothness: M1 = -Var(rho')/2, and a probability density has zero variance only if it is a
    # point mass. So M1 = 0 forces rho' to take negative values, hence rho leaves [0, 1], hence a
    # negative melt fraction. Demonstrated by constructing the unique first-moment-exact quintic
    # here rather than quoting it (a transcribed constant is a second copy).
    xq, wq = np.polynomial.legendre.leggauss(200)
    sq, wq = xq / 2.0, wq / 2.0
    n = 6
    A = np.zeros((n, n))
    b = np.zeros(n)
    A[0] = [(-0.5) ** k for k in range(n)]
    A[1] = [(0.5) ** k for k in range(n)]
    b[1] = 1.0
    A[2] = [k * (-0.5) ** (k - 1) if k else 0.0 for k in range(n)]
    A[3] = [k * (0.5) ** (k - 1) if k else 0.0 for k in range(n)]
    A[4] = [float(wq @ sq**k) for k in range(n)]
    b[4] = 0.5  # M0 = 0  <=>  int rho = int H = 1/2
    A[5] = [float(wq @ (sq * sq**k)) for k in range(n)]
    b[5] = 0.125  # M1 = 0  <=>  int s rho = int_0^{1/2} s ds = 1/8
    c = np.linalg.solve(A, b)
    return types.SimpleNamespace(c=c, m1=m1, n=n, rho=rho, var=var)


def _assert_the_principle_controls_fire(
    covered: list, rho: "Callable[[float], float | jax.Array]"
) -> None:
    """Assert the principle row's negative controls fire: the sigmoid, the window and a false claim.

    Args:
        covered: The register's rows the ramp's coverage reads.
        rho: The compact ramp, as a function of the scaled level.
    """
    import jax
    import jax.numpy as jnp

    from jaxmali.parameterizations import extent as ex
    from jaxmali.parameterizations import thresholds as th

    def sig(z: float) -> jax.Array:
        return jax.nn.sigmoid(jnp.asarray(z) / 1.0)

    assert float(sig(-0.5)) != 0.0 and float(sig(0.5)) != 1.0, "NC1 did not APPLY"
    # And the window is where it must be judged. On a window centred on the
    # contour the sigmoid is exact in both moments, because it is antisymmetric —
    # so a centred check proves nothing and asserting it would have been a control
    # that cannot fire. Recorded rather than quietly dropped: the discriminator is
    # an element the contour does not cross.
    assert abs(_moment(sig, 0)) < 1e-9, (
        "the sigmoid is no longer antisymmetric, which is the premise of the reasoning below"
    )
    away = (-2.5, -1.5)
    assert abs(_moment(rho, 0, away)) < 1e-15, (
        "the compact kernel carries error on an element the contour does not "
        "cross — that is the property it exists for"
    )
    bias = _moment(sig, 0, away)
    assert bias > 1e-3, (
        f"NC1 did not FIRE: the sigmoid's zeroth moment on an element AWAY from "
        f"the contour reads {bias:.3e}, so this row cannot distinguish compact "
        "support from its absence — which is the one requirement with a measured "
        "footprint (0.2689 on 813/818/20/801 bare cells)"
    )
    # the number itself, cross-checked against the measurement rather than the code: one width below
    # the threshold the sigmoid reads sigma(-1) = 0.26894, which is the 0.2689 measured on every
    # bare cell.
    assert float(sig(-1.0)) == pytest.approx(0.2689, abs=5e-5)
    assert float(ex.compact_ramp(cast("jax.Array", -1.0), 1.0)) == 0.0

    # NC2: a coverage variant that names no exact form must be refused. Injected
    # as a replacement object rather than by mutating the module, so the real
    # table is untouched.
    import dataclasses

    victim = dataclasses.replace(covered[0], exact_form=None)
    assert victim.principle == "coverage" and victim.exact_form is None, "NC2 did not APPLY"
    assert bool(victim.exact_form) != th.PRINCIPLE_OWES_EXACT_FORM[victim.principle], (
        "NC2 did not FIRE: a coverage row with no exact construction satisfies the "
        "obligation check, so 'coverage determines everything' is unenforced"
    )

    # NC3: a set-membership variant claiming an exact geometric form: the area-cut error, refuted in
    # its own enforcement row.
    member = next(v for v in th.VARIANTS if v.principle == "set-membership")
    faker = dataclasses.replace(member, exact_form="parameterizations/extent.py:whatever")
    assert bool(faker.exact_form) != th.PRINCIPLE_OWES_EXACT_FORM[faker.principle], (
        "NC3 did not FIRE: a membership rule may claim to be a geometric fraction"
    )


_SPELLING_ENVS = (
    "JAXMALI_FO_TANGENT_SPELLING",
    "JAXMALI_FO_HVP_SPELLING",
    "JAXMALI_FO_THERMAL_SO",
    "JAXMALI_FO_BACKWARD_FUSION",
    "JAXMALI_FO_JACOBIAN_RETENTION",
    "JAXMALI_FO_SOLUTION_RETENTION",
    "JAXMALI_FO_STORE_INSTALL",
    "JAXMALI_FO_KERNEL_PLACEMENT",
    "JAXMALI_FO_OUTPUT_PUSHFORWARD",
    "JAXMALI_FO_JAC_RETAIN",  # moved from the settings (an enumerated choice)
    "JAXMALI_FO_FAILED_SOLVE_KRYLOV",  # the forward Krylov after a failed warm solve
    "JAXMALI_FO_COARSE_PROLONGATOR",  # the coarse prolongator once a solve
    "JAXMALI_FO_FORWARD_PRECONDITIONER",  # the forward PC, `linear` the variant
    "JAXMALI_FO_FLOW_RATE_BRANCHES",  # the PB1982 law's two-branch spelling
    "JAXMALI_FO_HEATING_U_PAYLOAD",  # the verdict-failed u-pullback's payload
    "JAXMALI_FO_HEATING_U_DIRICHLET",  # the held branch's Dirichlet values
    "JAXMALI_FO_HEATING_PAYLOAD",  # the verdict-failed forward export's payload
)


_SPELLING_READER = "src/jaxmali/solver/fo/solve.py"


def _spelling_env_readers(repo: pathlib.Path) -> list:
    """Each read of a derivative spelling from the environment under `src/`.

    Every `os.environ[...]` and `.get(...)` of a spelling name, outside the one resolver.
    AST, not text, so a docstring naming the variable, which every one of them does, is not
    an offender.

    Args:
        repo: The repository's root.

    Returns:
        ``(path, line)`` for each read.
    """
    out = []
    for f in sorted((repo / "src" / "jaxmali").rglob("*.py")):
        rel = str(f.relative_to(repo))
        if rel == _SPELLING_READER:
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            lits = [
                c.value
                for c in ast.walk(node)
                if isinstance(c, ast.Constant) and c.value in _SPELLING_ENVS
            ]
            if not lits:
                continue
            is_env = isinstance(node, ast.Subscript) and "environ" in ast.dump(node.value)
            is_get = (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get"
                and "environ" in ast.dump(node.func.value)
            )
            if is_env or is_get:
                out.append(
                    f"{rel}:{cast('ast.stmt', node).lineno}: reads {lits[0]} from the environment"
                )
    return out


def check_no_spelling_is_read_from_the_environment() -> None:
    """Check each derivative spelling resolves once from the case, never from the environment."""
    repo = pathlib.Path(__file__).resolve().parents[2]
    # ---- clause B -----------------------------------------------------------
    bad = _spelling_env_readers(repo)
    assert not bad, (
        "derivative spelling(s) read from the environment outside the one resolver. "
        "Configuration read at point of use is what the Config layer forbids, and a "
        "run whose behaviour depends on a runtime flag is not reproducible from its "
        f"case ({_SPELLING_READER} owns the read):\n  " + "\n  ".join(bad)
    )
    # ---- clause A: the resolver reads all three, and the file is the source --
    from jaxmali.core.config import fo_spellings_from_text
    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.solver.fo import solve as _sv

    src = (repo / _SPELLING_READER).read_text(encoding="utf-8")
    for env in _SPELLING_ENVS:
        assert env in src, f"{env} is no longer read anywhere — the override is gone"
        assert env in _sv.SPELLING_KEYS, f"{env} is not mapped to a config key"
        assert _sv.SPELLING_KEYS[env] in FO_SPELLINGS

    # The declaration, not a menu: every default is the shipping (fast) spelling and the
    # alternatives are kept as controls. Stated as an assertion because a table whose default drifts
    # to a control is the failure this wording exists to stop.
    assert fo_spellings_from_text(None) == {
        "fo_tangent_spelling": "retained",
        "fo_hvp_spelling": "retained",
        "fo_thermal_second_order": "superposed",
        "fo_backward_fusion": "fused",
        "fo_jacobian_retention": "refill",
        "fo_solution_retention": "hold_across_calls",
        "fo_store_install": "skip_when_held",
        "fo_kernel_placement": "ambient",
        "fo_output_pushforward": "apply",
        "fo_derivative_preconditioner": "own",
        "fo_linearization_retention": "single",
        "fo_linearization_held": "all",
        "fo_linearization_scope": "all",
        "fo_jacobian_retain": "directed",
        # the failed warm solve's retry Krylov: `fgmres` is the declared variant
        "fo_failed_solve_krylov": "gmres",
        # the coarse prolongator once a solve: `per_solve` is the variant
        "fo_coarse_prolongator": "options",
        # the forward PC: `linear` (no Krylov method inside it) is the variant
        "fo_forward_preconditioner": "krylov",
        "fo_capacity": "one_ring",  # the static's fixed-capacity vertex set
        # the PB1982 law's spelling: `own_domain` is the variant
        "fo_flow_rate_branches": "shared",
        # the heating export's verdict: `declared` is the variant
        "fo_heating_verdict": "identity",
        # the verdict-failed heating u-pullback's payload: `dirichlet` the variant
        "fo_heating_u_payload": "whole",
        # the held branch's Dirichlet values: `dropped` the replaced behaviour
        "fo_heating_u_dirichlet": "installed",
        # the verdict-failed forward export's payload: `cover` the variant
        "fo_heating_payload": "whole",
    }
    # the case file may still state the derivative PC (the factory reads it); the process may not
    # hold it, nor the per-state store's spelling, nor its held set or scope: the four ARGUMENT
    # spellings
    for _arg in _sv.ARGUMENT_SPELLINGS:
        assert _arg not in _sv.active_spellings(), _arg
    assert _sv.ARGUMENT_SPELLINGS == (
        "fo_derivative_preconditioner",
        "fo_linearization_retention",
        "fo_linearization_held",
        "fo_linearization_scope",
        "fo_capacity",  # the static's, the fifth
    )
    for key, spec in FO_SPELLINGS.items():
        assert spec["default"] == spec["values"][0], (
            f"FO_SPELLINGS[{key!r}]: the default is not the first (shipping) value"
        )
        # `refines` is a FO_MODES field and a spelling refines nothing physical; `gated_by` carries
        # the burden of proof instead
        assert "refines" not in spec and "gated_by" in spec, (
            f"FO_SPELLINGS[{key!r}]: a spelling names the row that proves it is not a "
            "physics option, not the physics option it refines"
        )

    # ---- the resolution order, exercised rather than described --------------
    import os as _os

    key, env = "fo_hvp_spelling", "JAXMALI_FO_HVP_SPELLING"
    prev_env, prev_active = _os.environ.get(env), dict(_sv.ACTIVE_SPELLINGS)
    try:
        _os.environ.pop(env, None)
        _sv.set_active_spellings(None)
        assert _sv.derivative_spellings()[1] == FO_SPELLINGS[key]["default"]
        _sv.set_active_spellings({key: "recompute"})
        assert _sv.derivative_spellings()[1] == "recompute", "the FILE does not decide"
        _os.environ[env] = "taped"
        assert _sv.derivative_spellings()[1] == "taped", (
            "the ENV does not override the file — an override the configuration can "
            "veto is not an override, and the pre-registered bars need it"
        )
        _os.environ[env] = "nonsense"
        with __import__("pytest").raises(ValueError, match="not one of"):
            _sv.derivative_spellings()
    finally:
        _os.environ.pop(env, None)
        if prev_env is not None:
            _os.environ[env] = prev_env
        _sv.set_active_spellings(prev_active or None)

    # ---- nc: the pre-fix reader must fire -----------------------------------
    # The classifier is shown able to see the exact shape that was live: a
    # `os.environ.get(<spelling>, "")` in a module that is not the resolver.
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        shadow = pathlib.Path(td)
        f = shadow / "src" / "jaxmali" / "solver" / "fo" / "head.py"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(
            "import os\n"
            "def spelling():\n"
            '    return os.environ.get("JAXMALI_FO_HVP_SPELLING", "") or "retained"\n',
            encoding="utf-8",
        )
        fired = _spelling_env_readers(shadow)
        assert fired, "NC did not FIRE on a point-of-use environment read"
    print(
        f"\nspellings: {len(_SPELLING_ENVS)} selectors, 1 reader "
        f"({_SPELLING_READER}), 0 point-of-use environment reads"
    )
