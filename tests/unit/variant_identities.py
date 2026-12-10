"""Each declared variant's hard-limit identity: its default is bitwise the model without it.

The drivers of `test_declared_variants`'s default-identity row: the straddling column and the
kernels swept on it, the flood fill, front, softmin and margin fractions at their boolean limits,
and each rule variant (front, layer, Dirichlet, calving, step, budget and velocity cap rules) held
to MALI's arithmetic where it does not act and shown to act where it does.
"""

import pathlib
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from typing import Any, TypedDict

    import jax
    import numpy as np

    from jaxmali.core.config import Config
    from jaxmali.forcing.streams import ForcingStream

    _GlobalStatsOptions = TypedDict(
        "_GlobalStatsOptions",
        {"config_ice_density": float, "config_ocean_density": float, "deltat": float | None},
    )


def declared_threshold_names(repo: pathlib.Path) -> set[str]:
    """The register's threshold names, each variant varying one and its bitwise gate present.

    Args:
        repo: The repository's root.

    Returns:
        ``names``.
    """
    from jaxmali.parameterizations import thresholds as th

    names = {t.name for t in th.THRESHOLDS}
    for v in th.VARIANTS:
        assert v.threshold in names, f"{v.name}: varies undeclared threshold {v.threshold!r}"
        assert (repo / v.bitwise_gate).exists(), f"{v.name}: bitwise gate {v.bitwise_gate} absent"
    return names


def straddling_column() -> types.SimpleNamespace:
    """The column that straddles every threshold, and the readers of a variant and its hard kernel.

    Returns:
        ``adj``, ``bed``, ``h_dyn``, ``hard_of``, ``resolve``, ``rho_i``, ``rho_o``, ``thickness``,
        ``variant_of``, by name.
    """
    import importlib

    import numpy as np

    from jaxmali.parameterizations import extent
    from jaxmali.parameterizations import thresholds as th
    from jaxmali.solver.mali.capabilities import MALI_CAPABILITIES

    declared_refusals = {v.mali_refusal for v in th.VARIANTS if v.mali_refusal}
    variant_refusals = {
        k for k in MALI_CAPABILITIES.refused if k.startswith("smooth_") or "fraction" in k
    }
    assert variant_refusals <= declared_refusals, (
        "MALI refuses a variant that VARIANTS does not declare: "
        f"{sorted(variant_refusals - declared_refusals)}. The refusal table is the "
        "completeness oracle — a refusal with no variant is a variant nobody swept"
    )

    # ---- (c) the bitwise identity, computed, on a straddling fixture --------
    # The variant/hard pairing is DECLARED, never inferred here. That is not a
    # style point: this row's first run "found a defect" that was its own error —
    # `floating_fraction` reduces to `floating_cells`, which carries the
    # ice-present condition, and not to `~albany_grounded`, which does not.
    def resolve(spec: str) -> Callable:
        mod, _, attr = spec.partition(":")
        name = "jaxmali." + mod[: -len(".py")].replace("/", ".")
        return getattr(importlib.import_module(name), attr)

    rho_i, rho_o, h_dyn = 910.0, 1028.0, 10.0
    # Straddling, asserted rather than assumed: a state where nothing is near the switch cannot
    # fire, which is the uniform-fixture lesson.
    #
    # A third and fourth axis: a demoted cell and a bare cell. `VARIANTS` declares
    # `dynamic_fraction` reduces to `mali_masks`' dynamic bit, and that bit is `h > H_dyn` and not a
    # four-way demotion test, so a column without a demoted cell compares only the first stage and
    # passes a declaration that is false. Cell 1 demotes: h = 20 > H_dyn, margin (cell 0 is
    # ice-free), floating (20 < 564.8), an open-ocean neighbour (cell 0, bed < 0, no ice), and
    # 20 < 0.95 * 400 where cell 2 is the thinnest non-margin iced neighbour.
    thickness = np.array([0.0, 20.0, 400.0, 40.0, 200.0, 600.0, 1200.0])
    bed = np.full_like(thickness, -500.0)
    flot = -bed * rho_o / rho_i
    assert (thickness < h_dyn).any() and (thickness > h_dyn).any(), "no dynamic straddle"
    assert (thickness < flot).any() and (thickness > flot).any(), "no flotation straddle"
    assert (thickness <= 0.0).any(), "no BARE cell — the h -> 0 tail is untested"
    adj = extent.MaskAdjacency(
        n_cells=len(thickness),
        n_edges_on_cell=np.full(len(thickness), 2),
        cells_on_cell=np.array(
            [[max(i - 1, 0), min(i + 1, len(thickness))] for i in range(len(thickness))]
        ),
        cells_on_vertex=np.array([[i, i + 1, i + 2] for i in range(len(thickness) - 2)]),
        cells_on_edge=np.array([[i, i + 1] for i in range(len(thickness) - 1)]),
    )

    def hard_of(spec: str) -> "np.ndarray":
        fn = resolve(spec)
        if spec.endswith("albany_grounded"):
            return np.asarray(fn(thickness, bed, rho_ice=rho_i, rho_ocean=rho_o), dtype=float)
        if spec.endswith("floating_cells"):
            return np.asarray(fn(thickness, bed, rho_ice=rho_i, rho_ocean=rho_o), dtype=float)
        if spec.endswith("mali_masks"):
            cell, _vertex, _edge = fn(
                adj,
                thickness,
                bed,
                rho_ice=rho_i,
                rho_ocean=rho_o,
                sea_level=0.0,
                dynamic_thickness=h_dyn,
            )
            # The cell mask's dynamic bit — the rule the model actually consumes,
            # not a re-expression of `h > dynamic_thickness`. Comparing against the
            # consumer is what catches a second copy of the law drifting.
            return ((np.asarray(cell) & extent.MASK_DYNAMIC_ICE) != 0).astype(float)
        raise AssertionError(f"no hard-kernel driver for {spec}")

    def variant_of(spec: str) -> "np.ndarray":
        fn = resolve(spec)
        if spec.endswith("albany_grounded_fraction"):
            return np.asarray(fn(thickness, bed, rho_ice=rho_i, rho_ocean=rho_o), dtype=float)
        if spec.endswith("floating_fraction"):
            return np.asarray(fn(thickness, bed, rho_ice=rho_i, rho_ocean=rho_o), dtype=float)
        if spec.endswith("dynamic_fraction"):
            return np.asarray(
                fn(
                    thickness,
                    dynamic_thickness=h_dyn,
                    adj=adj,
                    bed_topography=bed,
                    rho_ice=rho_i,
                    rho_ocean=rho_o,
                    sea_level=0.0,
                ),
                dtype=float,
            )
        raise AssertionError(f"no variant driver for {spec}")

    # The demotion axis is asserted to bite, or property (c) is vacuous for the
    # variant it serves: stage 1 and the mask must disagree somewhere on
    # this fixture, so a default that carried only stage 1 would fail here.
    _stage1 = (thickness > h_dyn).astype(float)
    _mask = hard_of("parameterizations/extent.py:mali_masks")
    _demoted = np.flatnonzero((_stage1 > 0.5) & (_mask < 0.5))
    assert _demoted.size >= 1, (
        f"stage 1 and mali_masks' dynamic bit agree everywhere on this fixture "
        f"({_stage1} vs {_mask}), so the DEMOTION channel is untested and the "
        "bitwise assertion below cannot fail on it — which is exactly how it "
        "passed for two days while the default was stage 1 alone"
    )
    return types.SimpleNamespace(
        adj=adj,
        bed=bed,
        h_dyn=h_dyn,
        hard_of=hard_of,
        resolve=resolve,
        rho_i=rho_i,
        rho_o=rho_o,
        thickness=thickness,
        variant_of=variant_of,
    )


def sweep_the_column_kernels(
    hard_of: "Callable[[str], np.ndarray]", variant_of: "Callable[[str], np.ndarray]"
) -> int:
    """Assert each column kernel's default is bitwise its hard kernel; count the kernels swept.

    Args:
        hard_of: The hard kernel's value on the column, by its spec.
        variant_of: The variant kernel's default value on the column, by its spec.

    Returns:
        ``swept``.
    """
    import numpy as np

    from jaxmali.parameterizations import thresholds as th

    swept = 0
    for v in th.VARIANTS:
        if v.kernel.endswith("flood_fill_fraction"):
            continue  # driven below — it needs a mesh, not a column of thicknesses
        if v.kernel.endswith("front_fractions"):
            continue  # driven below — it needs a Mesh and a Config
        if v.kernel.endswith("marine_extension_softmin_fields"):
            continue  # driven below — it needs an adjacency and an extension map
        if v.kernel.endswith("lateral_margin_fraction"):
            continue  # driven below — its hard kernel is a membership, not a field
        if v.kernel.endswith("dynamic_margin_fraction"):
            continue  # driven below — its hard kernel is an edge mask bit
        got, want = variant_of(v.kernel), hard_of(v.hard_kernel)
        assert np.array_equal(got, want), (
            f"{v.name}: the DEFAULT of {v.kernel} is not bitwise {v.hard_kernel} — "
            f"{got} vs {want}. Every entry-identity bank in the repo assumes it is"
        )
        swept += 1
    return swept


def assert_flood_fill_fraction_is_the_boolean_fill() -> None:
    """Assert `flood_fill_fraction` at a boolean grow set is bitwise the boolean flood fill."""
    import numpy as np

    from jaxmali.mesh import operators
    from jaxmali.mesh.synthetic import synthetic_planar_mesh

    mesh = synthetic_planar_mesh(4, 4)
    seed = np.zeros(mesh.n_cells, dtype=bool)
    seed[0] = True
    grow = np.ones(mesh.n_cells, dtype=bool)
    grow[mesh.n_cells // 2] = False
    assert grow.any() and not grow.all(), "the grow set must straddle, or the fill is trivial"
    frac = np.asarray(
        operators.flood_fill_fraction(
            mesh,
            cast("jax.Array", np.asarray(seed)),
            cast("jax.Array", np.asarray(grow, dtype=float)),
            hops=mesh.n_cells,
        )
    )
    hard = np.asarray(
        operators.flood_fill(
            mesh, cast("jax.Array", np.asarray(seed)), cast("jax.Array", np.asarray(grow))
        ),
        dtype=float,
    )
    assert np.array_equal(frac, hard), (
        "flood_fill_fraction at BOOLEAN input is not bitwise the boolean fill"
    )


def assert_front_fractions_saturate_to_the_masks() -> None:
    """Assert `front_fractions` at a saturated state is bitwise the boolean front masks."""
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.core.config import config_from_namelist as _cfg_from
    from jaxmali.mesh.synthetic import synthetic_planar_mesh
    from jaxmali.parameterizations import front as _front

    _fcfg = _cfg_from(
        """
        config_ice_density = 910.0
        config_ocean_density = 1028.0
        config_sea_level = 0.0
        config_dynamic_thickness = 10.0
        config_default_flowParamA = 3.17e-24
        config_flowLawExponent = 3.0
        """
    )
    mesh8 = synthetic_planar_mesh(8, 1)
    h8 = np.array([100.0, 100.0, 60.0, 60.0, 60.0, 100.0, 100.0, 0.0])
    bed8 = np.array([-10.0, -10.0, -800.0, -800.0, -800.0, -800.0, -800.0, -800.0])
    g_hard, f_hard, d_hard = _front.front_masks(jnp.asarray(h8), jnp.asarray(bed8), _fcfg)
    g_frac, f_frac, d_frac = _front.front_fractions(
        mesh8, jnp.asarray(h8), jnp.asarray(bed8), _fcfg
    )
    assert bool(np.asarray(d_hard).any()) and not bool(np.asarray(d_hard).all()), (
        "the front fixture does not straddle the dynamic threshold"
    )
    assert bool(np.asarray(f_hard).any()) and bool(np.asarray(g_hard).any()), (
        "the front fixture does not straddle flotation"
    )
    for got8, want8, tag in (
        (g_frac, g_hard, "grounded"),
        (f_frac, f_hard, "floating"),
        (d_frac, d_hard, "dynamic"),
    ):
        assert np.array_equal(np.asarray(got8, dtype=float), np.asarray(want8, dtype=float)), (
            f"front_fractions' {tag} at a saturated state is not bitwise the mask"
        )


def assert_the_softmin_degenerates_to_the_argmin(fx: types.SimpleNamespace) -> None:
    """Assert the marine-extension softmin at a degenerate target is bitwise the hard argmin.

    Args:
        fx: What :func:`straddling_column` hands on.
    """
    import numpy as np

    from jaxmali.parameterizations import extent
    from jaxmali.parameterizations.extent import (
        extended_margin_fields,
        marine_extension_map,
        marine_extension_softmin_fields,
    )

    adj7 = extent.MaskAdjacency(
        n_cells=4,
        n_edges_on_cell=np.array([1, 2, 2, 1]),
        cells_on_cell=np.array([[1, 4], [0, 2], [1, 3], [2, 4]]),
        cells_on_vertex=np.zeros((1, 3), np.int64),
        cells_on_edge=np.array([[0, 1], [1, 2], [2, 3]]),
    )
    h4 = np.array([400.0, 5.0, 400.0, 0.0])  # 1 is the extended target; 0 its only
    bed4 = np.array([-100.0, -50.0, -100.0, -50.0])  # eligible neighbour... and 2!
    # make it genuinely single-eligible: demote cell 2 below the threshold
    h4[2] = 5.0
    cm4, _v4, _e4 = extent.mali_masks(
        adj7,
        h4,
        bed4,
        rho_ice=fx.rho_i,
        rho_ocean=fx.rho_o,
        sea_level=0.0,
        dynamic_thickness=fx.h_dyn,
    )
    ext4 = marine_extension_map(adj7, h4, bed4, cm4, rho_ice=fx.rho_i, rho_ocean=fx.rho_o)
    assert ext4.target.size >= 1, "the softmin driver's fixture has no extended target"
    t_hard, e_hard = extended_margin_fields(h4, bed4, ext4, rho_ice=fx.rho_i, rho_ocean=fx.rho_o)
    t_soft, e_soft = marine_extension_softmin_fields(
        adj7,
        cast("jax.Array", h4),
        cast("jax.Array", bed4),
        ext4,
        cm4,
        rho_ice=fx.rho_i,
        rho_ocean=fx.rho_o,
    )
    assert np.array_equal(np.asarray(t_soft), np.asarray(t_hard)) and np.array_equal(
        np.asarray(e_soft), np.asarray(e_hard)
    ), "the softmin's degenerate-target limit is not bitwise the hard argmin"


def assert_lateral_margin_fraction_is_the_membership() -> None:
    """Assert `lateral_margin_fraction` at boolean input is the hard margin membership."""
    import itertools as _it

    import numpy as np

    from jaxmali.parameterizations.extent import lateral_margin_fraction as _lmf

    _combos = list(_it.product([0.0, 1.0], repeat=5))
    _P = len(_combos)
    _fv = np.empty(2 * _P)
    _fc = np.empty(2 * _P)
    _nd = np.empty((_P, 2))
    _vl = np.empty(_P)
    _want = np.empty(_P)
    for _k, (_own, _across, _celldyn, _diri, _vld) in enumerate(_combos):
        _fv[_k], _fv[_k + _P] = _own, _across
        _fc[_k], _fc[_k + _P] = _celldyn, 1.0
        _nd[_k] = (1.0 - _diri, 0.0)
        _vl[_k] = _vld
        _want[_k] = _own * (1.0 - _across) * (1.0 - _celldyn) * (1.0 - _diri) * _vld
    assert set(np.unique(_want)) == {0.0, 1.0}, "the lateral truth table does not straddle"
    _got = np.asarray(
        _lmf(
            _fc,
            _fv,
            np.arange(_P),
            np.arange(_P) + _P,
            np.stack([np.arange(_P), np.arange(_P) + _P], 1),
            _nd,
            _vl,
        )
    )
    assert np.array_equal(_got, _want), (
        "lateral_margin_fraction at BOOLEAN input is not the hard margin membership"
    )


def assert_dynamic_margin_fraction_is_the_edge_bit(fx: types.SimpleNamespace) -> None:
    """Assert `dynamic_margin_fraction` at boolean input is MALI's dynamic-margin edge bit.

    Args:
        fx: What :func:`straddling_column` hands on.
    """
    import numpy as np

    from jaxmali.parameterizations import extent
    from jaxmali.parameterizations.extent import dynamic_margin_fraction as _dmf

    _cm, _vm, _em = extent.mali_masks(
        fx.adj,
        fx.thickness,
        fx.bed,
        rho_ice=fx.rho_i,
        rho_ocean=fx.rho_o,
        sea_level=0.0,
        dynamic_thickness=fx.h_dyn,
    )
    _want_e = ((np.asarray(_em).astype(np.int64) & extent.MASK_DYNAMIC_MARGIN) != 0).astype(float)
    assert set(np.unique(_want_e).tolist()) == {0.0, 1.0}, (
        "the fixture's edges do not straddle MASK_DYNAMIC_MARGIN, so this identity "
        "cannot fail — the uniform-fixture lesson, one mask over"
    )
    _fb = ((np.asarray(_cm).astype(np.int64) & extent.MASK_DYNAMIC_ICE) != 0).astype(float)
    _got_e = np.asarray(_dmf(_fb, fx.adj.cells_on_edge, len(fx.thickness)))
    assert np.array_equal(_got_e, _want_e), (
        "dynamic_margin_fraction at BOOLEAN input is not MASK_DYNAMIC_MARGIN on edges"
    )


def assert_each_rule_variant_is_declared(names: set[str], repo: pathlib.Path) -> None:
    """Assert each rule variant varies a declared threshold, names its gate and MALI's refusal.

    Args:
        names: The register's threshold names.
        repo: The repository's root.
    """
    from jaxmali.core.variants import FO_MODES as _FOM
    from jaxmali.parameterizations import thresholds as th
    from jaxmali.solver.mali.capabilities import MALI_CAPABILITIES

    for r in th.RULE_VARIANTS:
        assert r.threshold in names, f"{r.name}: varies undeclared threshold {r.threshold!r}"
        assert (repo / r.bitwise_gate).exists(), f"{r.name}: gate {r.bitwise_gate} absent"
        if r.mali_refusal is None:
            # a rule on our side of every seam (no backend sees it) has nothing to refuse: the cold
            # start's is the model's composition, which no backend sees, and the stream writer's no
            # backend writes
            assert r.kernel.startswith(("conservation/", "model.py:", "solver/mali/fields.py:")), (
                f"{r.name}: no MALI refusal"
            )
        else:
            assert r.mali_refusal in MALI_CAPABILITIES.refused, f"{r.name}: no MALI refusal"
        assert r.selector in _FOM and _FOM[r.selector]["default"] == r.default, r.name


def assert_the_fed_tip_rule_is_malis_mask(_mk: dict, fx: types.SimpleNamespace) -> None:
    """Assert the fed-tip rule is bitwise MALI's mask where no fed sentinel exists.

    Args:
        _mk: MALI's mask options for the column.
        fx: What :func:`straddling_column` hands on.
    """
    import numpy as np

    from jaxmali.core.variants import FO_MODES as _FOM
    from jaxmali.parameterizations import extent

    _hard = fx.hard_of("parameterizations/extent.py:mali_masks")
    for _key, _on in (("fed_tip_rule", "ceiling"), ("free_component_rule", "out_of_solve")):
        assert _FOM[_key]["default"] == "none" and _on in _FOM[_key]["values"], _key
    _cft, _vft, _ = extent.mali_masks(fx.adj, fx.thickness, fx.bed, fed_tip=True, **_mk)
    assert np.array_equal(
        ((np.asarray(_cft) & extent.MASK_DYNAMIC_ICE) != 0).astype(float), _hard
    ), "the fed-tip rule is not bitwise MALI's mask where no fed sentinel exists"


def assert_an_empty_exclusion_is_malis_mask(_mk: dict, fx: types.SimpleNamespace) -> None:
    """Assert an empty free-component exclusion is bitwise MALI's mask.

    Args:
        _mk: MALI's mask options for the column.
        fx: What :func:`straddling_column` hands on.
    """
    import numpy as np

    from jaxmali.parameterizations import extent, free_components

    _cm0, _vm0, _ = extent.mali_masks(fx.adj, fx.thickness, fx.bed, **_mk)
    _free = free_components.free_fe_components(_cm0, _vm0, fx.adj.cells_on_vertex)
    assert not _free.any(), (
        "the default-identity column has a free FE component; the hard limit is not its claim"
    )
    _cex, _, _ = extent.mali_masks(fx.adj, fx.thickness, fx.bed, solve_exclude=_free, **_mk)
    assert np.array_equal(np.asarray(_cex), np.asarray(_cm0)), (
        "an empty free-component exclusion is not bitwise MALI's mask"
    )


def assert_the_fed_tip_rule_bites(_mk: dict) -> None:
    """Assert the fed-tip rule moves the mask on a column that holds a fed sentinel.

    Args:
        _mk: MALI's mask options for the column.
    """
    import numpy as np

    from jaxmali.parameterizations import extent

    _h6 = np.array([300.0, 300.0, 300.0, 290.0, 0.0, 0.0])
    _b6 = np.full(6, -900.0)
    _adj6 = extent.MaskAdjacency(
        n_cells=6,
        n_edges_on_cell=np.array([1, 2, 3, 2, 1, 1]),
        cells_on_cell=np.array([[1, 6, 6], [0, 2, 6], [1, 3, 5], [2, 4, 6], [3, 6, 6], [2, 6, 6]]),
        cells_on_vertex=np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4], [2, 3, 5]]),
        cells_on_edge=np.array([[0, 1], [1, 2], [2, 3], [3, 4], [2, 5]]),
    )
    _a, _, _ = extent.mali_masks(_adj6, _h6, _b6, **_mk)
    _b, _, _ = extent.mali_masks(_adj6, _h6, _b6, fed_tip=True, **_mk)
    assert ((np.asarray(_a) ^ np.asarray(_b)) & extent.MASK_DYNAMIC_ICE).any(), (
        "the fed-tip rule changed nothing on a fixture with a fed sentinel — its hard-limit "
        "identity above could not have failed"
    )


def assert_the_negative_layer_rule() -> None:
    """Assert the negative-layer rule is the default where every layer is positive, and bites."""
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.conservation.mass import apply_mass_balance_layers as _amb
    from jaxmali.core.variants import FO_MODES as _FOM

    assert _FOM["negative_layer_rule"]["default"] == "none"

    def _amb_both(h_cols: "np.ndarray") -> list:
        _hl = jnp.asarray(h_cols)
        _tl = jnp.full((1,) + _hl.shape, 255.0)
        _src = (jnp.array([0.3, -2.0, 0.0]), jnp.array([-1.0, 0.4, 0.0]))
        _bt = (jnp.full((1, 3), 260.0), jnp.full((1, 3), 271.0), 1.0)
        return [
            cast("Any", _amb)(_hl, _tl, *_src, *cast("Any", _bt), negative_layer_rule=rule)
            for rule in ("none", "mali_loop")
        ]

    _pos, _neg = (
        [[100.0, 10.0, 3.0], [50.0, 5.0, 2.0], [20.0, 1.0, 1.0]],
        [
            [100.0, 10.0, -0.5],
            [50.0, 5.0, 100.0],
            [20.0, 1.0, 50.0],
        ],
    )
    (_d, _v) = _amb_both(cast("np.ndarray", _pos))
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(_d, _v)), (
        "the negative-layer rule is not bitwise the default where every layer is positive"
    )
    (_d, _v) = _amb_both(cast("np.ndarray", _neg))
    assert not np.array_equal(np.asarray(_d[0]), np.asarray(_v[0])), (
        "the negative-layer rule changed nothing on a column holding a negative layer — its "
        "hard-limit identity above could not have failed"
    )


def the_dirichlet_thickness_rule_and_its_config() -> "Config":
    """Assert the Dirichlet thickness rule holds and bites, and return the rules' configuration.

    Returns:
        ``_cfg``.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.conservation.mass import continuity_process as _cp
    from jaxmali.core.state import ModelState as _MS
    from jaxmali.core.variants import FO_MODES as _FOM
    from jaxmali.mesh.synthetic import synthetic_planar_mesh as _spm
    from jaxmali.mesh.synthetic import uniform_flow_on_edges as _ufe

    assert _FOM["dirichlet_thickness_rule"]["default"] == "none"
    _m = _spm(4, 2)
    _st = _MS(H=jnp.linspace(300.0, 600.0, _m.n_cells), u_edge=_ufe(_m, vx=50.0, vy=0.0))
    _bd = jnp.full(_m.n_cells, 500.0)
    from jaxmali.core.config import Config as _Cfg

    _cfg = _Cfg(
        rho_ice=910.0,
        rho_ocean=1028.0,
        sea_level=0.0,
        dynamic_thickness=10.0,
        effective_pressure_max=1.0e12,
        default_flow_param_a=3.17e-24,
        flow_law_exponent=3.0,
        thermal_thickness=0.0,
        use_glp=True,
        restore_calving_front=False,
        restore_prevent_retreat=False,
        zero_smb_over_bare_land=False,
        remove_icebergs=False,
        remove_small_islands=False,
        adaptive_timestep=False,
        adaptive_cfl_fraction=1.0,
        adaptive_force_interval=80.0,
        adaptive_max_dt=1.0e12,
        adaptive_min_dt=0.0,
    )

    def _step(held: "jax.Array | None") -> "np.ndarray":
        p = _cp(
            smb_fn=lambda t: jnp.full(_m.n_cells, 0.3),
            bed_topography=_bd,
            held_cells=cast("np.ndarray", cast("jax.Array", held)),
        )
        return np.asarray(p(_m, _cfg, _st, None, 0.5, cast("jax.Array", 0.0)).H)

    _none, _empty = _step(None), _step(jnp.zeros(_m.n_cells, bool))
    assert np.array_equal(_none, _empty), "an empty held set is not bitwise the default's mass step"
    _edge = jnp.asarray(np.arange(_m.n_cells) % 4 == 0)
    assert not np.array_equal(_step(_edge), _none), (
        "the Dirichlet thickness rule changed nothing with the inflow column held — its hard-limit "
        "identity above could not have failed"
    )
    return _cfg


def the_smb_step_rule_and_its_clock() -> tuple:
    """Assert the SMB step rule's window mean, and return the day and the monthly clock.

    Returns:
        ``(_D, _st)``.
    """
    from types import SimpleNamespace as _NS

    import jax.numpy as jnp
    import numpy as np

    from jaxmali.core.variants import FO_MODES as _FOM
    from jaxmali.forcing.streams import ClockedField as _CF
    from jaxmali.forcing.streams import step_mean_field as _smf

    assert (
        _FOM["smb_step_rule"]["default"] == "read"
        and "window_mean" in _FOM["smb_step_rule"]["values"]
    )
    _D = 86400.0
    _grid = np.array([0.0, 31.0, 59.0, 90.0]) * _D
    _st = _NS(grid_s=_grid, record_s=_grid.copy())
    _st.record_index = lambda tau: jnp.clip(
        jnp.searchsorted(jnp.asarray(_st.record_s), tau, side="right") - 1, 0, 3
    )
    _vals = jnp.asarray([[1.25, -2.5], [3.75, 5.0], [7.5, -11.25], [13.0, 17.5]])
    _cf = _CF(cast("ForcingStream", _st), _vals, 0)
    for _a, _b in ((0, 31), (31, 59), (59, 90), (35, 50), (0, 12)):
        assert np.array_equal(
            np.asarray(_cf.window_mean(cast("jax.Array", _a * _D), cast("jax.Array", _b * _D))),
            np.asarray(_cf.at(_a * _D)),
        ), f"the SMB step rule is not the record in force on the step ({_a}, {_b}] days"
    _got = np.asarray(_cf.window_mean(cast("jax.Array", 0.0), cast("jax.Array", 73 * _D)))
    _want = (31 * np.asarray(_vals[0]) + 28 * np.asarray(_vals[1]) + 14 * np.asarray(_vals[2])) / 73
    np.testing.assert_allclose(_got, _want, rtol=1e-15)
    assert not np.array_equal(_got, np.asarray(_cf.at(0.0))), "the SMB step rule changed nothing"
    assert (
        cast("Any", _smf(_cf)).field is _cf and _smf(_vals) is _vals
    )  # a field read once is its own mean
    return _D, _st


def count_the_step_rules(_D: float, _st: types.SimpleNamespace, rules_swept: int) -> int:
    """Count the SMB step rule, then sweep the air-temperature and runoff step rules.

    Args:
        _D: A day [s].
        _st: The monthly clock: its record grid and the record in force.
        rules_swept: The rule variants counted so far.

    Returns:
        ``rules_swept``.
    """
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.core.variants import FO_MODES as _FOM
    from jaxmali.forcing.streams import ClockedField as _CF
    from jaxmali.forcing.streams import step_mean_field as _smf

    rules_swept += 1
    # The air temperature's and the runoff's step rules, the same window on each consumer's law (the
    # boundary min(T, 0 °C), the face melt's runoff factor): the default is the record in force; a
    # step inside one interval applies it bitwise; a spanning step applies each record's law for its
    # share, which the record's own mean is not (or the identity could not have failed)
    from jaxmali.conservation.energy import surface_boundary_air_temperature as _sbt
    from jaxmali.parameterizations.melt import runoff_factor as _rf
    from jaxmali.parameterizations.melt import runoff_of_factor as _rof

    for _sel, _law, _inv, _rv in (
        (
            "sat_step_rule",
            _sbt,
            None,
            [[276.0, 250.0], [270.0, 251.0], [260.0, 252.0], [255.0, 253.0]],
        ),
        (
            "runoff_step_rule",
            lambda r: _rf(r, 0.39),
            lambda f: _rof(f, 0.39),
            [[2e-5, 1e-5], [0.0, 2e-5], [0.0, 3e-5], [1e-5, 4e-5]],
        ),
    ):
        assert _FOM[_sel]["default"] == "read" and "window_mean" in _FOM[_sel]["values"], _sel
        _f = _CF(cast("ForcingStream", _st), jnp.asarray(_rv), 0)
        _v = cast("Any", _smf(_f, law=_law, inverse=_inv))
        for _a, _b in ((0, 31), (31, 59), (59, 90), (35, 50), (0, 12)):
            _t, _dt = _a * _D / 31536000.0, (_b - _a) * _D / 31536000.0
            assert np.array_equal(np.asarray(_v.step_mean(_t, _dt)), np.asarray(_f.at(_a * _D))), (
                f"{_sel} is not the record in force on the step ({_a}, {_b}] days"
            )
        _w = np.array([31.0, 28.0, 14.0]) / 73.0
        _lv = np.asarray(_law(jnp.asarray(_rv)))[:3]
        _got = np.asarray(_v.step_mean(0.0, 73 * _D / 31536000.0))
        _want = _w @ _lv if _inv is None else np.asarray(_inv(jnp.asarray(_w @ _lv)))
        np.testing.assert_allclose(_got, _want, rtol=1e-13)
        _naive = np.asarray(cast("Any", _smf(_f)).step_mean(0.0, 73 * _D / 31536000.0))
        assert not np.allclose(np.asarray(_law(jnp.asarray(_naive))), _w @ _lv, rtol=1e-6), (
            f"{_sel}: the record's mean is the law's mean on a record set where the law is "
            "nonlinear — the rule's law could not have mattered"
        )
        rules_swept += 1
    return rules_swept


def assert_the_rk_prev_rule(_cfg: "Config", thickness: "np.ndarray") -> None:
    """Assert the RK previous-thickness rule: the default ignores the face melt, the variant not.

    Args:
        _cfg: The rules' configuration.
        thickness: The column's thickness [m].
    """
    import dataclasses as _dc

    import jax.numpy as jnp
    import numpy as np

    from jaxmali.core.variants import FO_MODES as _FOM
    from jaxmali.model import rk_combination_start as _rcs

    assert _FOM["rk_prev_rule"]["default"] == "before_face_melt"
    _h0 = jnp.asarray(thickness, jnp.float64)
    _hm = _h0.at[3].add(-2.5)
    for _rule in ("before_face_melt", "after_face_melt"):
        _c = _dc.replace(_cfg, rk_prev_rule=_rule)
        assert np.array_equal(np.asarray(_rcs(_c, _h0, _h0 * 1.0)), np.asarray(_h0)), _rule
    _cv = _dc.replace(_cfg, rk_prev_rule="after_face_melt")
    assert np.array_equal(np.asarray(_rcs(_cfg, _h0, _hm)), np.asarray(_h0))
    assert np.array_equal(np.asarray(_rcs(_cv, _h0, _hm)), np.asarray(_hm))
    assert not np.array_equal(np.asarray(_hm), np.asarray(_h0)), "the face melt lowered nothing"


def assert_the_budget_closure_rule(_cfg: "Config") -> None:
    """Assert the budget closure rule adds its members and moves none of MALI's.

    Args:
        _cfg: The rules' configuration.
    """
    import dataclasses as _dc
    from types import SimpleNamespace as _NS

    import numpy as np

    from jaxmali.core.variants import FO_MODES as _FOM
    from jaxmali.solver.mali import analysis as _an
    from jaxmali.solver.mali import fields as _fields

    assert _FOM["budget_closure_rule"]["default"] == "mali"
    _ac = np.ones(4)
    _cm = np.array([32, 32, 36, 0])  # grounded, grounded, floating, no ice
    _hh = np.array([1500.0, 1200.0, 300.0, 0.0])
    _z4 = np.zeros(4)
    _base = dict(areaCell=_ac, cellMask=_cm, thickness=_hh, dvEdge=np.ones(2))
    _base.update(fluxAcrossGroundingLine=np.zeros(2), sfcMassBalApplied=_z4)
    for _n in ("groundedSfcMassBal", "groundedBasalMassBal", "floatingBasalMassBal"):
        _base[_n + "Applied"] = _z4
    for _n in ("groundedToFloating", "faceMelting", "calving"):
        _base[_n + "Thickness"] = _z4
    _kw: _GlobalStatsOptions = dict(
        deltat=86400.0, config_ice_density=910.0, config_ocean_density=1028.0
    )
    _m0 = _an.global_stats(_base, config_sea_level=0.0, **_kw)
    _stg = {f"thickness{s}": _hh for s in ("StepStart", "BeforeContinuity", "AfterContinuity")}
    _stg.update({f"cellMask{s}": _cm for s in ("StepStart", "BeforeContinuity", "AfterContinuity")})
    _m1 = _an.global_stats({**_base, **_stg}, config_sea_level=0.0, **_kw)
    assert not set(_an.CLOSURE_GLOBAL_MEMBERS) & set(_m0)
    assert set(_m1) - set(_m0) == set(_an.CLOSURE_GLOBAL_MEMBERS)
    assert {k: _m1[k] for k in _m0} == _m0, "the closure members moved a MALI member"
    for _rule, _on in (("mali", False), ("per_step", True)):
        _stc = _NS(config=_dc.replace(_cfg, budget_closure_rule=_rule))
        assert _fields.closure_budget(cast("Any", _stc)) is _on, _rule


def count_the_rules_and_malis_velocity_caps(
    names: set[str], repo: pathlib.Path, resolve: Callable[[str], Callable], rules_swept: int
) -> int:
    """Count the closure rule, check every rule was driven, then sweep MALI's velocity caps.

    Args:
        names: The register's threshold names.
        repo: The repository's root.
        resolve: The function a spec ``module:function`` names.
        rules_swept: The rule variants counted so far.

    Returns:
        ``rules_swept``.
    """
    import numpy as np

    from jaxmali.core.variants import FO_MODES as _FOM
    from jaxmali.parameterizations import thresholds as th
    from jaxmali.solver.mali.capabilities import MALI_CAPABILITIES

    rules_swept += 1
    assert rules_swept == len(th.RULE_VARIANTS), (
        f"only {rules_swept} of {len(th.RULE_VARIANTS)} rule variants were driven"
    )
    # A MALI behaviour that is the default (`th.MALI_RULE_VARIANTS`), the model without it the
    # declared departure, so the identity owed is the rule's own where it does not act: MALI's cap
    # on a field every cell of which is under the cap returns its inputs bitwise, and on one with a
    # cell over it changes them (or the identity could not have failed)
    from jaxmali.mesh.fem import EdgeInterp

    _u = np.array([[[3.0, 4.0], [6.0, 8.0]], [[0.0, 0.0], [0.0, 0.0]], [[30.0, 40.0], [1.0, 0.0]]])
    _ei = EdgeInterp(
        np.array([[0, 1, 2], [1, 2, 0]]),
        np.full((2, 3), 1.0 / 3.0),
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.ones(2, bool),
    )
    _ue, _ul = np.array([1.5, -2.0]), np.array([[1.0, -1.0]])
    for m in th.MALI_RULE_VARIANTS:
        assert m.threshold in names, f"{m.name}: varies undeclared threshold {m.threshold!r}"
        for gate in (m.bitwise_gate, m.mali_run_gate):
            assert (repo / gate).exists(), f"{m.name}: gate {gate} absent"
        assert m.selector in _FOM and _FOM[m.selector]["default"] == m.default, m.name
        assert m.variant in _FOM[m.selector]["values"], m.name
        assert m.mali_refusal in MALI_CAPABILITIES.refused, f"{m.name}: no MALI refusal"
        law = resolve(m.kernel)
        for cap, acts in ((1.0e3, False), (20.0, True)):
            got = law(
                _u,
                _ue,
                edge_cells=np.array([[0, 2], [2, 1]]),
                edge_interp=_ei,
                layer_fractions=np.array([1.0]),
                cap=cap,
                u_layer=_ul,
            )
            same = np.array_equal(np.asarray(got[0]), _u) and np.array_equal(
                np.asarray(got[1]), _ue
            )
            assert same != acts, f"{m.name}: cap {cap} {'did not act' if acts else 'moved a value'}"
        rules_swept += 1
    return rules_swept


def assert_the_selectors_are_fo_modes() -> None:
    """Assert each variant's selector is an FO mode defaulting to a supported value."""
    from jaxmali.core import coverage as reader
    from jaxmali.core.variants import FO_MODES
    from jaxmali.parameterizations import thresholds as th

    for v in th.VARIANTS:
        # Clause 1: every variant is file-selectable. The selectors are FO_MODES keys parsed from
        # the FO-owned `namelist.jaxmali`, never MALI's config_* namespace, whose coverage contract
        # refuses them (a `module:kwarg` selector would leave a capability unreachable from any
        # deck).
        assert not v.selector.startswith("config_"), (
            f"{v.name!r}'s selector {v.selector!r} is in MALI's config_* "
            "namespace — the FO modes live in the FO-owned file (the resteer)"
        )
        assert v.selector in FO_MODES, (
            f"{v.selector} is a declared variant selector but core.config.FO_MODES "
            "does not declare it — an unsupported value would pass silently"
        )
        assert v.default in FO_MODES[v.selector]["values"], (
            f"{v.selector}'s declared default {v.default!r} is not among its "
            f"supported values {sorted(FO_MODES[v.selector]['values'])}"
        )
    # ... and the other direction, so completeness is structural: every FO
    # mode is some variant's declared selector — a mode with no VARIANTS row
    # is exempt from every T-gate, which is the drift this clause prevents.
    selector_names = (
        {v.selector for v in th.VARIANTS}
        | {r.selector for r in th.RULE_VARIANTS}
        | {m.selector for m in th.MALI_RULE_VARIANTS}
    )
    assert set(FO_MODES) <= selector_names, (
        f"FO modes with no declared variant: {sorted(set(FO_MODES) - selector_names)}"
    )
    # ... and MALI's namelist namespace carries none of them (the resteer's
    # tripwire, both tables)
    for tbl in (getattr(reader, "SUPPORTED", ()), getattr(reader, "CONSTRAINED", ())):
        leaked = {k for k in tbl if k.endswith("_smoothing")}
        assert not leaked, f"FO smoothing modes leaked into MALI's namespace: {sorted(leaked)}"
    print(f"\nT2: {len(th.VARIANTS)} declared variants, 4 kernels bitwise at their defaults")
