"""The vs-MALI check of the ISMIP6 basal melt law at the production configuration.

Per cell against MALI's applied melt.
"""

import json
import os
import types
from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np
import pytest
from vs_mali_common import ISMIP6_LAW_FIXTURES

from jaxmali.mesh.io import load_mpas_mesh
from jaxmali.runtime.records import artifacts_dir

if TYPE_CHECKING:
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec
    from typing import Any

    from jaxmali.core.streams import InputStream

_HIST_ISMIP6 = dict(
    # Per-cell, law-to-applied, at the production case's own configuration. First run: median
    # relative 2.394e-15 .. 3.795e-15 over 26,946+ active cells at every record, with the active set
    # identical (0 cells ours and not MALI's, 0 the other way) and the domain flux agreeing to
    # 2.4e-04 at record 0 and 8.0e-06 at record 1.
    rel_gate=1.0e-12,
    flux_rel_gate=2.0e-03,
    min_basins=10,
    min_active=10_000,
    # TWO exclusions, each with A diagnosed cause and each reported: the discarded probes are the
    # ones most likely to carry physics the gate cannot see, so they are banked and stated.
    #
    # (1) melt-out. `applied` is reconstructed from what was actually removed
    #     once a column empties (mpas_li_advection.F:1017-1020), so cells at
    #     H ~ 0 diverge from the raw law by design.
    meltout_h_m=10.0,
    # (2) near-grounded. Three cells over the 30 records (65816 at day 1368,
    #     64135 at 3573, 94977 at 5063) read 3.0e-06 .. 6.9e-06 relative, and
    #     the cause is inverted rather than assumed: the law is exactly linear
    #     in ``TFdraft``, and ``TFdraft`` in the deep-correction branch is exactly
    #     linear in `lowerSurface`, so the TF offsets (5.4e-06 .. 1.2e-05 K)
    #     resolve to an implied draft offset of **-0.007 to -0.015 m**. All
    #     three sit on cells whose water column is 0.11 / 1.29 / 3.66 m — ice
    #     within centimetres to metres of grounding, where `lowerSurface`
    #     reconstructed as `max(bed, sl - H*rho_i/rho_o)` from the written
    #     thickness is a difference of nearly equal numbers. It is an
    #     input-reconstruction limit, not a law property: the branch structure
    #     is MALI's term for term (mpas_li_iceshelf_melt.F:1303-1322 against
    #     melt.py's three-way `where`), and 26,973 of 26,974 cells agree at
    #     1e-15 on the same record. So these cells are gated on the implied
    #     DRAFT offset — a positive, falsifiable, physical claim — instead of a
    #     widened melt tolerance.
    near_ground_m=5.0,
    max_draft_offset_m=0.03,
    max_excluded_frac=0.01,
)


_ISMIP6_LAW_ROOTS = {
    "ref": "JAXMALI_REFERENCE_DIR",
    "data": "JAXMALI_DATA",
    "runs": "JAXMALI_RUNS_DIR",
}


def check_law_applied(
    case: types.SimpleNamespace, paths: types.SimpleNamespace, fixture: str
) -> None:
    """Holds our ISMIP6 melt to MALI's applied melt per cell, the melt-out cells bounded.

    Args:
        case: The fixture's case, as `law_fixture` reads it.
        paths: The fixture's paths.
        fixture: The fixture's name.
    """
    app = _law_applied(case, paths, fixture)
    # The filtered set is reported, and bounded so it cannot be the gate.
    _law_applied_verdict(app, case, fixture)


def law_fixture(fixture: str) -> tuple[types.SimpleNamespace, types.SimpleNamespace]:
    """Reads a law fixture: its paths, and the case they hold.

    Args:
        fixture: The fixture's name, a key of `ISMIP6_LAW_FIXTURES`.

    Returns:
        The fixture's paths, and its case: the forcing, mesh, bed, configuration and the
        experiment's coefficients.
    """
    paths = _law_fixture_paths(fixture)

    case = _law_case(paths)
    return paths, case


def _law_applied_verdict(
    app: types.SimpleNamespace, case: types.SimpleNamespace, fixture: str
) -> None:
    frac = max(app.res.excluded) / max(app.res.rows[0]["n"] + max(app.res.excluded), 1)
    assert frac <= case.exp["max_excluded_frac"], (
        f"the melt-out exclusion reaches {100 * frac:.2f} % of the active set "
        f"({max(app.res.excluded)} cells) — at that size the exclusion is doing the work"
    )
    _law_print(app.art, app.stem, app.res, app.coef, case)
    # The fixture's mechanism acts: a recurring TF changes record inside the window, and the
    # negative control landed and reads red
    if fixture == "hist08ae05":
        assert app.book.changes >= 1, (
            f"{fixture}: the TF in force changes record {app.book.changes} times inside MALI's "
            "window"
        )
        assert app.res.nc_rows, f"{fixture}: no step carries a negative control"
        assert all(r["tf_landed"] for r in app.res.nc_rows), app.res.nc_rows
        assert max(r["rel_max"] for r in app.res.nc_rows) > 1e-6, (
            f"{fixture}: the negative control reads MALI's applied melt within "
            f"{max(r['rel_max'] for r in app.res.nc_rows):.3e} — the row cannot fail on the record "
            "it "
            "gates"
        )
    for r in app.res.rows:
        assert r["rel_max"] < case.exp["rel_gate"], (
            f"{fixture} day {r['day']:.0f}: per-cell rel {r['rel_max']:.6e} over {r['n']} cells "
            f"(gate {case.exp['rel_gate']:.0e}) — attribute before touching the gate"
        )
        assert r["flux_rel"] < case.exp["flux_rel_gate"], (
            f"day {r['day']:.0f}: domain flux {r['flux_ours']:.4f} vs MALI's "
            f"{r['flux_mali']:.4f} Gt/yr, rel {r['flux_rel']:.3e}"
        )
    # (2) last, because it is the exclusion's own gate and a primary failure must
    # not surface wearing its message (measured: the per-basin negative control
    # fired here first and read "22036 m of draft offset", which is true and
    # unhelpful).
    for day, n_odd, off in app.res.near_offsets:
        assert off <= case.exp["max_draft_offset_m"], (
            f"day {day:.0f}: {n_odd} near-grounded cells (water column <= "
            f"{case.exp['near_ground_m']} m) disagree beyond {case.exp['rel_gate']:.0e} AND imply "
            f"a draft offset of {off:.4f} m against MALI's own — above "
            f"{case.exp['max_draft_offset_m']} m this is no longer the reconstruction limit "
            "the exclusion is argued from"
        )


def _law_applied(
    case: types.SimpleNamespace, paths: types.SimpleNamespace, fixture: str
) -> types.SimpleNamespace:
    import netCDF4

    coef = _law_coefficients(case)
    with netCDF4.Dataset(paths.state0) as ds:
        h_prev = np.asarray(ds["thickness"][0]).astype(np.float64)
    book = _law_records(paths, case)

    res = _law_to_applied_rows(coef, book, case, h_prev)
    art, _stem = _law_write_rows(fixture, res, book)
    return types.SimpleNamespace(coef=coef, book=book, res=res, art=art, stem=_stem)


def _law_print(
    art: str,
    _stem: str,
    res: types.SimpleNamespace,
    coef: types.SimpleNamespace,
    case: types.SimpleNamespace,
) -> None:
    with open(os.path.join(art, f"ismip6_bmb_{_stem}_near_grounded.json"), "w") as fh:
        json.dump(res.near_offsets, fh, indent=1)
    worst = max(res.rows, key=lambda r: r["rel_max"])
    print(
        f"\n  ISMIP6 BMB at hist_08 ({coef.n_basins} basins, {len(np.unique(coef.delta_t))} "
        "distinct "
        f"deltaT): worst per-cell rel {worst['rel_max']:.3e} on day {worst['day']:.0f}, "
        f"median {max(r['rel_med'] for r in res.rows):.3e}, flux rel "
        f"{max(r['flux_rel'] for r in res.rows):.3e}; melt-out cells excluded and reported: "
        f"max {max(res.excluded)} of {res.rows[0]['n'] + max(res.excluded)}; near-grounded cells "
        f"gated on the implied draft offset, worst "
        f"{(max(o for _, _, o in res.near_offsets) if res.near_offsets else 0.0):.4f} m of "
        f"{case.exp['max_draft_offset_m']} m"
    )


def _law_write_rows(
    fixture: str, res: types.SimpleNamespace, book: types.SimpleNamespace
) -> tuple[str, str]:
    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    _stem = "hist08" if fixture == "hist_08" else fixture
    with open(os.path.join(art, f"ismip6_bmb_{_stem}_law_to_law.json"), "w") as fh:
        json.dump(
            {"rows": res.rows, "negative_controls": res.nc_rows, "record_changes": book.changes}
            if fixture != "hist_08"
            else res.rows,
            fh,
            indent=1,
        )
    return art, _stem


def _law_to_applied_rows(
    coef: types.SimpleNamespace,
    book: types.SimpleNamespace,
    case: types.SimpleNamespace,
    h_prev: np.ndarray,
) -> types.SimpleNamespace:
    from jaxmali.parameterizations.melt import ismip6_basal_melt

    def _ours(h: np.ndarray, rec_idx: int) -> np.ndarray:
        """Our melt (m ice/yr) at a thickness under a TF record.

        Args:
            h: The thickness.
            rec_idx: The TF record's index.

        Returns:
            The melt at each cell.
        """
        kw = dict(
            coef.law, tf_3d=np.ascontiguousarray(np.asarray(book.tf_recs[rec_idx - book.first]).T)
        )
        return np.asarray(ismip6_basal_melt(jnp.asarray(h), case.bed, **kw))

    rows, excluded, near_offsets, nc_rows = cast(
        "tuple[list[Any], list[Any], list[Any], list[Any]]", ([], [], [], [])
    )
    for step, (day, applied, h_now) in enumerate(book.recs):
        ours, act = _law_active((_ours, coef, book, case), h_prev, (step, day, applied))
        sets = _law_sets(case, h_prev, act)
        excluded.append(int(sets.drop.sum()))
        # (2): the near-grounded set is gated on the implied DRAFT offset. The
        # law is linear in TFdraft, so `tf_needed = applied/k - deltaT` with
        # `k = ours/(tf_ours + deltaT)`, and the deep branch gives
        # d(TFdraft)/d(lowerSurface) = -DTFREEZE_DZ.
        rel_near = np.abs(ours - applied) / np.maximum(np.abs(applied), 1e-30)
        odd = sets.near & (rel_near > case.exp["rel_gate"])
        if odd.any():
            # `melt = k * (TF + deltaT)` with k = melt/(TF+deltaT) at this cell, so
            # the TF that would reproduce MALI's value is `applied/k - deltaT`, and
            # in the deep branch d(TF)/d(lowerSurface) = -DTFREEZE_DZ.
            d_draft = _law_near_offset((coef, case), h_prev, odd, ours, applied)
            near_offsets.append((day, int(odd.sum()), float(d_draft.max())))
        # Every near-grounded cell that agrees is held to the tight band with the
        # rest — the exclusion buys exactly the disagreeing ones, and no more.
        n_near_ok = int((sets.near & (rel_near <= case.exp["rel_gate"])).sum())
        rel = np.abs(ours[sets.cmp_set] - applied[sets.cmp_set]) / np.maximum(
            np.abs(applied[sets.cmp_set]), 1e-30
        )
        # The negative control: the TF held at its first record, where the rule's record is another
        if book.in_force[step] != book.in_force[0]:
            _law_negative_control((_ours, book, case), h_prev, (step, day, applied), sets, nc_rows)
        _law_row(case, (day, applied), (ours, odd, rel, n_near_ok), sets, rows)
        h_prev = h_now
    return types.SimpleNamespace(
        rows=rows, excluded=excluded, near_offsets=near_offsets, nc_rows=nc_rows
    )


def _law_row(
    case: types.SimpleNamespace,
    rec: tuple[float, np.ndarray],
    cmp: tuple[np.ndarray, np.ndarray, np.ndarray, int],
    sets: types.SimpleNamespace,
    rows: list[dict[str, float]],
) -> None:
    day, applied = rec
    ours, odd, rel, n_near_ok = cmp
    from jaxmali.core.constants import SECONDS_PER_YEAR

    f_ours = float(np.sum(ours * case.area)) * SECONDS_PER_YEAR / 1e12
    f_mali = float(np.sum(applied * case.area)) * SECONDS_PER_YEAR / 1e12
    rows.append(
        dict(
            day=day,
            n=int(sets.cmp_set.sum()),
            excluded=int(sets.drop.sum()),
            near=int(sets.near.sum()),
            near_ok=n_near_ok,
            near_odd=int(odd.sum()),
            rel_max=float(rel.max()),
            rel_med=float(np.median(rel)),
            flux_ours=f_ours,
            flux_mali=f_mali,
            flux_rel=abs(f_ours / f_mali - 1.0),
        )
    )


def _law_negative_control(
    law: tuple[
        Callable[[np.ndarray, int], np.ndarray], types.SimpleNamespace, types.SimpleNamespace
    ],
    h_prev: np.ndarray,
    rec: tuple[int, float, np.ndarray],
    sets: types.SimpleNamespace,
    nc_rows: list[dict[str, bool | float]],
) -> None:
    _ours, book, case = law
    step, day, applied = rec
    from jaxmali.core.constants import SECONDS_PER_YEAR

    held_rec = book.in_force[0]
    nc = _ours(h_prev, held_rec) * case.cfg.rho_ice / SECONDS_PER_YEAR
    tf_landed = not np.array_equal(
        book.tf_recs[held_rec - book.first], book.tf_recs[book.in_force[step] - book.first]
    )
    rel_nc = np.abs(nc[sets.cmp_set] - applied[sets.cmp_set]) / np.maximum(
        np.abs(applied[sets.cmp_set]), 1e-30
    )
    nc_rows.append(
        dict(
            day=day,
            tf_landed=tf_landed,
            rel_max=float(rel_nc.max()),
        )
    )


def _law_near_offset(
    law: tuple[types.SimpleNamespace, types.SimpleNamespace],
    h_prev: np.ndarray,
    odd: np.ndarray,
    ours: np.ndarray,
    applied: np.ndarray,
) -> np.ndarray:
    coef, case = law
    from jaxmali.parameterizations.melt import DTFREEZE_DZ, ismip6_tf_at_draft

    tf_o = np.asarray(ismip6_tf_at_draft(jnp.asarray(h_prev), case.bed, **coef.active_kw)[0])
    denom = tf_o[odd] + coef.delta_t[odd]
    k = ours[odd] / np.where(denom != 0.0, denom, 1.0)
    tf_need = applied[odd] / np.where(k != 0.0, k, 1.0) - coef.delta_t[odd]
    d_draft = np.abs(tf_need - tf_o[odd]) / abs(DTFREEZE_DZ)
    return d_draft


def _law_sets(
    case: types.SimpleNamespace, h_prev: np.ndarray, act: np.ndarray
) -> types.SimpleNamespace:
    lower = np.maximum(
        case.bed, case.cfg.sea_level - h_prev * (case.cfg.rho_ice / case.cfg.rho_ocean)
    )
    water = lower - case.bed
    deep = act & (h_prev > case.exp["meltout_h_m"])
    cmp_set = deep & (water > case.exp["near_ground_m"])
    near = deep & ~cmp_set
    drop = act & ~deep
    return types.SimpleNamespace(cmp_set=cmp_set, near=near, drop=drop)


def _law_active(
    law: tuple[
        Callable[[np.ndarray, int], np.ndarray],
        types.SimpleNamespace,
        types.SimpleNamespace,
        types.SimpleNamespace,
    ],
    h_prev: np.ndarray,
    rec: tuple[int, float, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    _ours, coef, book, case = law
    step, day, applied = rec
    from jaxmali.core.constants import SECONDS_PER_YEAR
    from jaxmali.parameterizations.melt import ismip6_tf_at_draft

    melt = _ours(h_prev, book.in_force[step])  # m ice/yr
    ours = melt * case.cfg.rho_ice / SECONDS_PER_YEAR  # -> kg m^-2 s^-1
    coef.active_kw["tf_3d"] = np.ascontiguousarray(
        np.asarray(book.tf_recs[book.in_force[step] - book.first]).T
    )
    act = np.asarray(ismip6_tf_at_draft(jnp.asarray(h_prev), case.bed, **coef.active_kw)[2])
    assert int(act.sum()) >= case.exp["min_active"], f"day {day:.0f}: only {int(act.sum())} active"
    assert (
        int((act & (applied == 0.0)).sum()) == 0 and int(((~act) & (applied != 0.0)).sum()) == 0
    ), (
        f"day {day:.0f}: ACTIVE SET differs — ours-not-MALI "
        f"{int((act & (applied == 0.0)).sum())}, MALI-not-ours "
        f"{int(((~act) & (applied != 0.0)).sum())}"
    )
    return ours, act


def _law_records(
    paths: types.SimpleNamespace, case: types.SimpleNamespace
) -> types.SimpleNamespace:
    import importlib.util

    import netCDF4

    recs = []
    for path in paths.flux:
        with netCDF4.Dataset(path) as ds:
            days = np.asarray(ds["daysSinceStart"][:]).ravel()
            for k in range(len(days)):
                recs.append(
                    (
                        float(days[k]),
                        np.asarray(ds["floatingBasalMassBalApplied"][k]).astype(np.float64),
                        np.asarray(ds["thickness"][k]).astype(np.float64),
                    )
                )
    recs.sort(key=lambda r: r[0])
    # The RECORD in force at each step (the forcing-stream rule, through the model's own scan): step
    # 1 applies the initial read, step k+1 the record the scan leaves after step k
    _spec = importlib.util.spec_from_file_location(
        "_fsvm",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_forcing_streams_vs_mali.py"),
    )
    _fsvm = importlib.util.module_from_spec(cast("ModuleSpec", _spec))
    cast("Loader", cast("ModuleSpec", _spec).loader).exec_module(_fsvm)
    s_tf, rule, _, first, tf_recs = _fsvm.rule_records(
        paths.hist, np.asarray([r[0] for r in recs]), fields=(case.TFV,)
    )[case.TFV]
    in_force = [int(s_tf.initial_record)] + [int(r) for r in rule[:-1]]
    changes = int(np.count_nonzero(np.diff(in_force)))
    return types.SimpleNamespace(
        recs=recs, first=first, tf_recs=tf_recs, in_force=in_force, changes=changes
    )


def _law_coefficients(case: types.SimpleNamespace) -> types.SimpleNamespace:
    basin = np.asarray(case.f["basin"]).astype(np.int32)
    delta_t = np.asarray(case.f["delta_t"])
    n_basins = int(basin.max()) + 1
    assert len(np.unique(delta_t)) >= case.exp["min_basins"], (
        f"only {len(np.unique(delta_t))} distinct deltaT values — the PER-BASIN "
        "coefficient path cannot fail on this fixture (rule 4b)"
    )
    law = dict(
        mesh=case.mesh,
        tf_3d=np.ascontiguousarray(np.asarray(case.f["tf_3d"]).T),
        z_ocean=np.asarray(case.f["z_ocean"]),
        basin=basin,
        delta_t=delta_t,
        gamma0=float(np.asarray(case.f["gamma0"]).ravel()[0]),
        offset=0.0,
        n_basins=n_basins,
        rho_ice=case.cfg.rho_ice,
        rho_ocean=case.cfg.rho_ocean,
        sea_level=case.cfg.sea_level,
    )
    active_kw = {
        k: v
        for k, v in law.items()
        if k
        in ("mesh", "tf_3d", "z_ocean", "basin", "n_basins", "rho_ice", "rho_ocean", "sea_level")
    }
    return types.SimpleNamespace(delta_t=delta_t, n_basins=n_basins, law=law, active_kw=active_kw)


def _law_case(paths: types.SimpleNamespace) -> types.SimpleNamespace:
    import netCDF4

    from jaxmali.core.config import case_config_from_template
    from jaxmali.core.streams import forcing_stream_for
    from jaxmali.forcing.thermal import ismip6_forcing_from_files

    exp = dict(_HIST_ISMIP6, min_basins=paths.fx["min_basins"], min_active=paths.fx["min_active"])
    cfg = case_config_from_template(paths.hist)
    TFV = "ismip6shelfMelt_3dThermalForcing"
    tf = cast("InputStream", forcing_stream_for(cfg.forcing_streams, TFV)).path
    coef = cast(
        "InputStream", forcing_stream_for(cfg.forcing_streams, "ismip6shelfMelt_gamma0")
    ).path
    mesh = load_mpas_mesh(os.path.join(paths.hist, "landice_grid.nc"))
    with netCDF4.Dataset(os.path.join(paths.hist, "landice_grid.nc")) as ds:
        bed = np.asarray(ds["bedTopography"][:]).squeeze().astype(np.float64)
        area = np.asarray(ds["areaCell"][:]).ravel()
        offset = (
            np.asarray(ds["ismip6shelfMelt_offset"][:]).squeeze()
            if "ismip6shelfMelt_offset" in ds.variables
            else np.zeros(bed.shape)
        )
    # The driver hard-codes offset = 0 for this template; that is verified here
    # rather than trusted, because a nonzero offset silently dropped would be a
    # uniform bias the relative gate below could not attribute.
    assert np.all(offset == 0.0), "ismip6shelfMelt_offset is not identically zero"
    with netCDF4.Dataset(tf) as ds:
        n_tf = ds.dimensions["Time"].size if "Time" in ds.dimensions else 1
    f = ismip6_forcing_from_files(tf, coef, tf_record=None if n_tf == 1 else 0)
    return types.SimpleNamespace(exp=exp, cfg=cfg, TFV=TFV, mesh=mesh, bed=bed, area=area, f=f)


def _law_fixture_paths(fixture: str) -> types.SimpleNamespace:
    import glob

    fx = ISMIP6_LAW_FIXTURES[fixture]
    roots = {k: os.environ.get(v) for k, v in _ISMIP6_LAW_ROOTS.items()}
    if any(roots[r] is None for r in {fx["case"][0], fx["flux"][0], fx["state0"][0]}):
        pytest.skip("JAXMALI_REFERENCE_DIR / JAXMALI_DATA / JAXMALI_RUNS_DIR not set")

    def _at(spec: tuple[str, str]) -> str:
        return os.path.join(cast("str", roots[spec[0]]), spec[1])

    hist = _at(fx["case"])
    flux = sorted(glob.glob(_at(fx["flux"])))
    state0 = _at(fx["state0"])
    if not (flux and os.path.exists(state0) and os.path.isdir(hist)):
        pytest.skip(f"{fixture}: MALI's per-step flux stream / start state / the case not staged")
    return types.SimpleNamespace(fx=fx, hist=hist, flux=flux, state0=state0)
