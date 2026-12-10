"""The data layer's rows: `fast`, 0 solves, literal inputs written to ``tmp_path``.

There is no network, no reference data and no remote stack: the ``data`` extra is not needed for a
local file.

Each row holds one claim the pipeline's real run rests on, and each carries the control that makes a
pass mean something:

* the lazy netCDF-3 reader returns what netCDF-C returns, for all three formats, record and fixed
  variables, the single-record-variable packing rule;
* `grids.transfer_cells`: a case cell that is a source cell takes the source's own value, every
  other cell the interpolant;
* the carried-back surface names its errors and shares them with the sets that carried it;
* an observation set packs, weights and scores as the cost reads it, and refuses an error it cannot
  divide by;
* the case target files round-trip through `inversion/`'s own readers;
* the derived sets (a rate series to a change; a level series to a change since a reference and over
  each window, with the reference level's shared error; monthly values to window means; levels to a
  WLS rate);
* a single-epoch velocity spike is screened and listed, and an acceleration is not;
* a raster's geometry on cells (`grids.geometry_on_cells`).
"""

import dataclasses
import pathlib
import types
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from netCDF4 import Dataset

from jaxmali.data import derived
from jaxmali.data import observations as obsmod
from jaxmali.data.access import Location, NetCDF3File, open_dataset
from jaxmali.data.grids import CellSet, Epoch, coincident_rows, transfer_cells
from jaxmali.data.observations import ObservationSet

if TYPE_CHECKING:
    from typing import Any, TypedDict

    _ChangeSinceOptions = TypedDict(
        "_ChangeSinceOptions", {"kept": tuple[float, int], "min_count": Any}
    )


# ---- the lazy netCDF-3 reader -------------------------------------------------------------------
@pytest.mark.parametrize("fmt", ["NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"])
def test_the_netCDF3_reader_returns_what_netCDF_C_returns_for_every_format(
    tmp_path: pathlib.Path,
    fmt: str,
) -> None:
    """The lazy netCDF-3 reader returns what netCDF-C returns, in each of the three formats.

    It reads record and fixed variables, a short record variable padded, the attributes and a
    character variable. The control moves the record size by four bytes, which reads another
    record's bytes.

    Args:
        tmp_path: Where the file is written.
        fmt: The format.
    """
    p = tmp_path / f"{fmt}.nc"
    rng = np.random.default_rng(3)
    smb = rng.normal(size=(3, 7)).astype("f4")
    tf = rng.normal(size=(3, 7, 4))
    lev = np.linspace(-10.0, -500.0, 4)
    with Dataset(p, "w", format=cast("Any", fmt)) as d:
        d.createDimension("Time", None)
        d.createDimension("nCells", 7)
        d.createDimension("nLev", 4)
        d.createDimension("StrLen", 6)
        d.title = "a title"
        d.k = 7.25e-5
        d.createVariable("sfcMassBal", "f4", ("Time", "nCells"))[:] = smb
        d.createVariable("tf", "f8", ("Time", "nCells", "nLev"))[:] = tf
        d.createVariable("flag", "i2", ("Time",))[:] = [1, -2, 3]  # a short record var: padded
        x = d.createVariable("xtime", "S1", ("Time", "StrLen"))
        for i, s in enumerate(("2000a", "2000b", "2001c")):
            x[i] = np.array(list(s.ljust(6)), "S1")
        z = d.createVariable("zOcean", "f8", ("nLev",))
        z[:] = lev
        z.units = "m"
        d.createVariable("basin", "i4", ("nCells",))[:] = np.arange(7)
    f = open_dataset(Location(str(p)))
    assert isinstance(f, NetCDF3File) and f.numrecs == 3
    assert f.attrs["title"] == "a title" and np.isclose(f.attrs["k"], 7.25e-5)
    assert f.variables["zOcean"].attrs["units"] == "m"
    with Dataset(p) as d:
        d.set_auto_mask(False)
        for name in ("sfcMassBal", "tf", "flag", "zOcean", "basin"):
            assert np.array_equal(f.read(name), np.asarray(d[name][:])), name
        assert np.array_equal(f.read("tf", records=1, rows=[0, 5]), np.asarray(d["tf"][1, [0, 5]]))
        assert np.array_equal(
            f.read("sfcMassBal", records=slice(1, 3)), np.asarray(d["sfcMassBal"][1:3])
        )
    assert [b"".join(r).decode().strip() for r in f.read("xtime")] == ["2000a", "2000b", "2001c"]
    # Negative control: the record size is what makes record k land; four bytes off reads
    # another record's bytes
    f.recsize += 4
    assert not np.array_equal(f.read("sfcMassBal", records=2), smb[2])


def test_a_SINGLE_record_variable_is_unpadded_per_the_spec(tmp_path: pathlib.Path) -> None:
    """A single record variable is unpadded, as the netCDF format specifies.

    Args:
        tmp_path: Where the file is written.
    """
    p = tmp_path / "one.nc"
    with Dataset(p, "w", format="NETCDF3_64BIT_OFFSET") as d:
        d.createDimension("Time", None)
        d.createDimension("n", 3)  # 3 shorts = 6 bytes: padded to 8 if it were not the only one
        d.createVariable("v", "i2", ("Time", "n"))[:] = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    f = open_dataset(Location(str(p)))
    assert f.recsize == 6
    assert np.array_equal(f.read("v"), [[1, 2, 3], [4, 5, 6], [7, 8, 9]])


def test_a_case_cell_that_IS_a_mesh_cell_takes_the_objects_OWN_value_bit_for_bit() -> None:
    """A case cell that is a mesh cell takes the object's own value, bit for bit.

    A case whose cells are cells of the mesh a forcing is processed on: the linear interpolant
    returns a vertex's value only to round-off (to ~6e-13 relative on a staged SMB). So a case cell
    that is a mesh cell takes the object's own value, every component; every other cell the rule as
    it was. Negative control: the replaced arithmetic (`interpolant`) at the mesh's own cells is not
    the object's, and it is scipy's interpolant there.
    """
    from scipy.interpolate import LinearNDInterpolator

    rng = np.random.default_rng(11)
    src = rng.uniform(-3.0e6, 3.0e6, (20000, 2))  # EPSG:3031 metres, the 4 km mesh's extent
    f = 1.0e-3 * np.sin(src[:, 0] / 2.0e5) * np.cos(src[:, 1] / 3.0e5)  # SMB-sized, kg m-2 s-1
    f3 = np.column_stack([f, 2.0 * f, f + 273.15])
    cut = np.sort(rng.choice(src.shape[0], 3000, replace=False))  # a cut culled from the mesh
    off = rng.uniform(-2.9e6, 2.9e6, (400, 2))  # cells of another mesh
    dst = np.concatenate([src[cut], off])
    n = cut.size
    assert np.array_equal(coincident_rows(src, dst)[:n], cut)
    assert (coincident_rows(src, dst)[n:] < 0).all()
    got = transfer_cells((src, dst), f3)
    old = transfer_cells((src, dst), f3, at_source_cells="interpolant")
    assert np.array_equal(got[:n], f3[cut]), "a mesh cell does not carry the object's own value"
    assert np.array_equal(got[n:], old[n:]), "the rule moved off the mesh's cells"
    assert np.array_equal(transfer_cells((src, dst), f)[:n], f[cut])
    # `valid` restricts the source: a cut cell whose own value is not a value takes the rule
    ok: np.ndarray = cast("np.ndarray", rng.uniform(size=src.shape[0]) > 0.1)
    gv = transfer_cells((src, dst), f, valid=ok)
    assert np.array_equal(gv[:n][ok[cut]], f[cut][ok[cut]])
    assert np.array_equal(
        gv[:n][~ok[cut]],
        transfer_cells((src, dst), f, valid=ok, at_source_cells="interpolant")[:n][~ok[cut]],
    )
    # Negative control: the replaced arithmetic misses the object at its own cells, as scipy does
    raw = LinearNDInterpolator(src, f3)(src[cut])
    assert np.array_equal(old[:n], raw)
    assert not np.array_equal(old[:n], f3[cut]), (
        "the interpolant is exact here: the row cannot fail"
    )
    with pytest.raises(ValueError, match="at_source_cells"):
        transfer_cells((src, dst), f, at_source_cells="nearest")


# ---- the observation set ------------------------------------------------------------------------
def _set(
    values: np.ndarray,
    sigma: np.ndarray,
    valid: np.ndarray,
    quantity: str = "surface_elevation_change",
    **kw: str,
) -> ObservationSet:
    n_e = valid.shape[0]
    return ObservationSet(
        name="t",
        quantity=quantity,
        values=values,
        sigma_terms={"formal": sigma},
        valid=valid,
        epochs=tuple(Epoch(2004.0, 2004.0 + k + 1, str(k)) for k in range(n_e)),
        operator=kw.get("operator", "change"),
        instants=np.arange(1.0, n_e + 1.0),
        case_start_year=2004,
        cell_area=np.full(valid.shape[1], 2.0e6),
        source={},
    )


def _assert_the_carry_is_the_generative_models(
    rng: np.random.Generator,
    g: ObservationSet,
    f: ObservationSet,
    out: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """The staged carry and shares are the generative model's, by 200,000 draws.

    Args:
        rng: The row's generator, which draws on from where the products left it.
        g: The grounded product.
        f: The floating product.
        out: The staged surface and its errors.

    Returns:
        The floating product's own and shared errors, which the moved carry reads.
    """
    n = 200_000
    og, sg = g.sigma_terms["formal"][0], g.sigma_terms["reference"][0]
    of, sf = f.sigma_terms["formal"][0], f.sigma_terms["reference"][0]
    eg = rng.standard_normal((n, 2, 5)) * og  # own draws, per entry
    esg = rng.standard_normal((n, 5)) * sg[0]  # the value's shared draw
    ef = rng.standard_normal((n, 2, 5)) * of
    esf = rng.standard_normal((n, 5)) * sf[0]
    carry_g = (eg[:, 1] + esg) - (eg[:, 0] + esg)  # h(b) − h(a): the shared draw cancels
    carry_f = -(ef[:, 0] + esf)  # the anomaly at a, subtracted
    se = 5.0 / np.sqrt(n)

    def cov(x: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(x * y))

    for c in (0, 2, 3):
        x = carry_g[:, c] if c < 2 else carry_f[:, c]
        assert abs(out["surface_sigma_carry"][c] ** 2 - cov(x, x)) <= se * 3 * cov(x, x), c
        for name, e, es in (("g", eg, esg), ("f", ef, esf)):
            for k in range(2):
                want = cov(x, e[:, k, c])
                got = out[f"share_{name}_own"][k, c]
                assert abs(got - want) <= se * np.sqrt(cov(x, x) * cov(e[:, k, c], e[:, k, c])), (
                    c,
                    name,
                    k,
                    got,
                    want,
                )
            want = cov(x, es[:, c])
            got = out[f"share_{name}_shared"][c]
            assert abs(got - want) <= se * np.sqrt(cov(x, x) * cov(es[:, c], es[:, c])), (c, name)
    return of, sf


def test_CARRIED_BACK_surface_names_its_errors_and_SHARES_with_the_products_carrying_it() -> None:
    """The carried-back surface names its errors, and shares them with the products that carried it.

    `carried_back_surface`: the start-surface control's prior staged in ``data/``, its products'
    shared errors entered as shared. Five literal cells: 0-1 grounded (carried by the difference of
    a set's ``b`` and ``a`` entries, cell 1 invalid at ``a``), 2-3 floating (carried by another
    set's anomaly at ``a``), 4 off the ice. The oracle is the generative model, not the formula:
    each entry is truth + its own draw + the value's shared draw, the grounded carry is
    ``h(b) − h(a)``'s error and the floating carry the anomaly's error subtracted; 200,000 draws
    give the carry's variance and its covariance with every entry's own draw and the shared draw,
    which the staged ``carry`` and shares must match (5 standard errors). Can fail: a share's sign,
    the shared draw left in the difference or out of the anomaly, the gap not taking its place's
    median, a share at a gap cell.
    """
    rng = np.random.default_rng(11)
    h = np.array([500.0, 500.0, 300.0, 300.0, 0.0])
    bed = np.array([100.0, 100.0, -1000.0, -1000.0, 0.0])
    epochs = (Epoch(2008.0, 2008.0, "a"), Epoch(2015.0, 2015.0, "b"))

    def product(name: str, valid: np.ndarray) -> ObservationSet:
        own = 0.2 + 0.6 * rng.random((1, 2, 5))
        sh = np.broadcast_to((0.3 + 0.3 * rng.random(5))[None, None], (1, 2, 5)).copy()
        return ObservationSet(
            name=name,
            quantity="surface_elevation_anomaly",
            values=np.zeros((1, 2, 5)),
            sigma_terms={"formal": own, "reference": sh},
            valid=valid,
            epochs=epochs,
            operator="window_mean",
            instants=np.full(2, np.nan),
            case_start_year=2008,
            cell_area=np.full(5, 1.0e6),
            source={"reference_year": 2008.0},
            shared=("reference",),
        )

    vg = np.ones((2, 5), bool)
    vg[0, 1] = False
    g, f = product("g", vg), product("f", np.ones((2, 5), bool))
    kw = dict(constants=(0.5, 0.7, 910.0, 1028.0))
    out = derived.carried_back_surface(
        (h, bed), {"g": g, "f": f}, places=(("g", "b", "a"), ("f", "a")), **kw
    )
    r = 910.0 / 1028.0
    np.testing.assert_array_equal(out["surface"], [600.0, 600.0, (1 - r) * 300, (1 - r) * 300, 0.0])
    assert list(out["share_sets"]) == ["g", "f"]
    np.testing.assert_array_equal(out["share_g_cells"], np.arange(5))
    # the generative model, by draws
    of, sf = _assert_the_carry_is_the_generative_models(rng, g, f, out)
    # the gap: the grounded place's median carry, sharing nothing; off the ice: 0 carry, σ 1
    assert out["surface_sigma_carry"][1] == out["surface_sigma_carry"][0]
    assert not out["share_g_own"][:, 1].any() and not out["share_g_shared"][1]
    assert out["surface_sigma_carry"][4] == 0.0 and out["surface_sigma"][4] == 1.0
    np.testing.assert_allclose(
        out["surface_sigma"][:4], np.sqrt(0.25 + 0.49 + out["surface_sigma_carry"][:4] ** 2)
    )
    # the carry's own place: cell 1, grounded at the start, carried by the floating product
    moved = derived.carried_back_surface(
        (h, bed),
        {"g": g, "f": f},
        places=(("g", "b", "a"), ("f", "a")),
        carried_floating=np.array([0, 1, 1, 1, 0], bool),
        **kw,
    )
    np.testing.assert_array_equal(moved["surface"], out["surface"])
    assert moved["share_f_own"][0, 1] == -(of[0, 1] ** 2) and not moved["share_g_own"][:, 1].any()
    assert moved["surface_sigma_carry"][1] == np.hypot(of[0, 1], sf[0, 1])
    with pytest.raises(ValueError, match="one product per place"):
        derived.carried_back_surface((h, bed), {"g": g}, places=(("g", "b", "a"), ("g", "a")), **kw)
    with pytest.raises(ValueError, match="no value of its place carries"):
        derived.carried_back_surface(
            (h, bed),
            {"g": g, "f": dataclasses.replace(f, valid=np.zeros((2, 5), bool))},
            places=(("g", "b", "a"), ("f", "a")),
            **kw,
        )


def test_an_observation_set_packs_weights_and_scores_as_the_cost_reads_it() -> None:
    """An observation set packs, weights and scores as the cost reads it.

    Two named error terms combine in quadrature, a stratum restricts the set, and an error the cost
    cannot divide by is refused.
    """
    valid = np.array([[True, False, True], [True, True, False]])
    y = np.array([[[1.0, 0.0, 3.0], [4.0, 5.0, 0.0]]])
    s = np.array([[[0.5, 1.0, 2.0], [1.0, 4.0, 1.0]]])
    o = _set(y, s, valid)
    p = o.packed()
    assert (
        p.size == 4
        and np.array_equal(p.y, [1.0, 3.0, 4.0, 5.0])
        and np.array_equal(p.sigma, [0.5, 2.0, 1.0, 4.0])
    )
    assert np.array_equal(o.weights()[0], np.where(valid, 1.0 / s[0] ** 2, 0.0))
    assert o.chi(y) == 0.0
    assert np.isclose(o.chi(y + s), 1.0)  # a fit at the stated error reads chi = 1
    # two named terms combine in quadrature, and the total is what the cost divides by
    o2 = o.with_term("representativeness", np.full_like(s, 0.75))
    assert np.allclose(o2.sigma[0][valid], np.hypot(s[0], 0.75)[valid])
    assert o2.chi(y + o2.sigma) == pytest.approx(1.0)
    # restricted to a stratum, the observations themselves unchanged
    r = o.where(np.array([[True, True, False], [True, False, False]]))
    assert r.packed().size == 2 and np.array_equal(r.packed().y, [1.0, 4.0])
    # Refusals: an error the cost would divide by zero with, and a component with none
    with pytest.raises(ValueError, match="not positive"):
        _set(y, np.where(valid[None], 0.0, 1.0), valid)
    from jaxmali.data.grids import CellSeries

    series = CellSeries("u", "m", y[0], None, valid, "none in the product", (), {})
    with pytest.raises(ValueError, match="carries no error"):
        obsmod.from_series(
            "t",
            "surface_elevation_change",
            [series],
            form=("change", [1.0, 2.0], 2004),
            cells=(np.ones(3), None),
        )


def test_the_case_target_files_round_trip_through_the_INVERSION_readers(
    tmp_path: pathlib.Path,
) -> None:
    """The case target files round-trip through the inversion's own readers.

    Args:
        tmp_path: Where the files are written.
    """
    from jaxmali.inversion import observations as inv

    assert obsmod.VELOCITY_EPOCHS_FILE == inv.VELOCITY_EPOCHS_FILE
    assert obsmod.SURFACE_EPOCHS_FILE == inv.SURFACE_EPOCHS_FILE
    valid = np.array([[True, False, True], [True, True, True]])
    u = np.array([[100.0, 0.0, 300.0], [110.0, 210.0, 310.0]])
    vel = ObservationSet(
        name="v",
        quantity="surface_velocity",
        values=np.stack([u, -u]),
        sigma_terms={"formal": np.stack([np.where(valid, 5.0, 1.0), np.where(valid, 6.0, 1.0)])},
        valid=valid,
        epochs=(Epoch(2009.5, 2010.5, "2009-2010"), Epoch(2010.5, 2011.5, "2010-2011")),
        operator="instant",
        instants=np.array([1.0, 2.0]),
        case_start_year=2009,
        cell_area=np.ones(3),
        source={"product": "x", "objects": [{"uri": "a/b.nc", "identity": "etag:1"}]},
    )
    obsmod.write_velocity_epochs(
        str(tmp_path), vel, epoch_start_years=[2009, 2010], epoch_convention="-"
    )
    got = inv.surface_velocity_epochs_from_case(str(tmp_path))
    assert np.array_equal(got["u_obs"], vel.values[0]) and np.array_equal(
        got["v_obs"], vel.values[1]
    )
    assert np.array_equal(got["valid"], valid) and np.array_equal(got["offset_years"], [1, 2])
    assert np.array_equal(got["err_u"][valid], vel.sigma[0][valid])
    sc = _set(
        np.array([[[0.5, 0.0, -1.0], [1.0, 2.0, -2.0]]]),
        np.array([[[1.0, 1.0, 3.0], [1.0, 3.0, 3.0]]]),
        valid,
    )
    obsmod.write_surface_epochs(str(tmp_path), sc, epoch_years=[2005, 2006])
    gs = inv.surface_elevation_epochs_from_case(str(tmp_path))
    assert np.array_equal(gs["ds_obs"], sc.values[0]) and np.array_equal(gs["valid"], valid)
    assert np.array_equal(gs["offset_years"], [1, 2]) and gs["start_year"] == 2004
    # and the general format is lossless, every term kept
    p = obsmod.write(str(tmp_path / "set.nc"), sc.with_term("floor", np.full((1, 2, 3), 0.1)))
    back = obsmod.read(p)
    assert set(back.sigma_terms) == {"formal", "floor"}
    assert np.array_equal(back.sigma, sc.with_term("floor", np.full((1, 2, 3), 0.1)).sigma)


def test_a_rate_curve_integrates_to_the_change_and_its_error_accumulates_correlated() -> None:
    # r(t) = a + b t sampled at centres -0.5, 0.5, ..., 3.5 years from the start: the trapezoid on
    # a linear rate is exact, so Δs(t) = a t + b t²/2; σ_r constant gives σ(Δs) = σ_r t
    """A rate curve integrates to the change, and its error accumulates correlated."""
    a, b, sr = -1.0, 0.25, 0.2
    centres = np.arange(-0.5, 4.0, 1.0)
    n = 4
    vals = np.stack([np.full(n, a + b * c) for c in centres])[None]
    valid = np.ones((centres.size, n), bool)
    valid[3, 3] = False  # one sample (centre 2.5) missing at one cell
    rates = ObservationSet(
        name="r",
        quantity="surface_elevation_rate",
        values=np.where(valid[None], vals, 0.0),
        sigma_terms={"formal": np.where(valid[None], sr, 1.0)},
        valid=valid,
        epochs=tuple(Epoch(2004 + c - 0.5, 2004 + c + 0.5, str(c)) for c in centres),
        operator="rate",
        instants=np.full(centres.size, np.nan),
        case_start_year=2004,
        cell_area=np.ones(n),
        source={},
    )
    ch = derived.change_from_rates(rates, [1.0, 3.0])
    want = np.array([a * t + b * t * t / 2 for t in (1.0, 3.0)])
    assert np.allclose(ch.values[0][:, :3], want[:, None], rtol=0, atol=1e-12)
    assert np.allclose(ch.sigma[0][:, :3], np.array([[sr * 1.0], [sr * 3.0]]))
    # the missing sample (centre 2.5) is touched by t = 3 and not by t = 1, whose end r(1.0)
    # is interpolated between the 0.5 and 1.5 samples
    assert ch.valid[0, 3] and not ch.valid[1, 3]
    with pytest.raises(ValueError, match="leave the rate samples"):
        derived.change_from_rates(rates, [5.0])


def test_a_CHANGE_SINCE_a_reference_epoch_and_a_CHANGE_OVER_each_window_are_product_forms() -> None:
    """A change since a reference epoch and a change over each window are the products' forms.

    The value's form is the data side's. A level series less its level at ``t_ref`` (the mean over
    ``[t_ref − ½, t_ref + ½)``, at least ``min_count(m)`` values) is an anomaly from ``t_ref``, each
    error as stated; a cell short of the count has no level and no entry. A rate × its window is the
    change over it, its error × the window. Literal quarterly levels on three cells: 10 + t at cell
    0, 3 of the reference window's 4 quarters at cell 1, 2 of them at cell 2 (refused at 3, kept at
    2).
    """
    quarters = tuple(Epoch(2004.5 + k / 4, 2004.75 + k / 4, f"q{k}") for k in range(8))
    t = np.asarray([e.centre for e in quarters])
    lev = np.stack([10.0 + t] * 3, axis=1)
    valid = np.ones((8, 3), bool)
    valid[0, 1] = False
    valid[0:2, 2] = False
    levels = ObservationSet(
        name="lv",
        quantity="surface_elevation",
        values=np.where(valid, lev, 0.0)[None],
        sigma_terms={"formal": np.full((1, 8, 3), 0.4)},
        valid=valid,
        epochs=quarters,
        operator="window_mean",
        instants=np.full(8, np.nan),
        case_start_year=2004,
        cell_area=np.ones(3),
        source={},
    )
    ch = derived.change_since(levels, 2005.0, min_count=lambda m: 3, kept=(2005.0, 2005))
    assert ch.quantity == "surface_elevation_anomaly" and ch.source["reference_year"] == "2005.0"
    assert [e.label for e in ch.epochs] == [f"q{k}" for k in range(2, 8)]
    np.testing.assert_allclose(ch.values[0][:, 0], t[2:] - t[0:4].mean(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(ch.values[0][:, 1], t[2:] - t[1:4].mean(), rtol=0, atol=1e-12)
    assert ch.valid[:, :2].all() and not ch.valid[:, 2].any()  # cell 2: 2 of 4, under the count
    np.testing.assert_array_equal(ch.sigma[0][ch.valid], 0.4)
    np.testing.assert_allclose(ch.instants, [e.start - 2005 for e in quarters[2:]])
    two = derived.change_since(levels, 2005.0, min_count=lambda m: 2, kept=(2005.0, 2005))
    assert two.valid[:, 2].all()
    with pytest.raises(ValueError, match="not a level series"):
        derived.change_since(
            dataclasses.replace(ch, quantity="surface_elevation_rate", source={}),
            2005.0,
            min_count=lambda m: 1,
            kept=(2005.0, 2005),
        )
    fits = (Epoch(2005.0, 2010.0, "a"), Epoch(2010.0, 2015.0, "b"))
    rates = ObservationSet(
        name="c3",
        quantity="surface_elevation_rate",
        values=np.array([[[-0.5, 0.2], [-1.0, 0.0]]]),
        sigma_terms={"formal": np.array([[[0.1, 0.2], [0.3, 1.0]]])},
        valid=np.array([[True, True], [True, False]]),
        epochs=fits,
        operator="rate",
        instants=np.full(2, np.nan),
        case_start_year=2005,
        cell_area=np.ones(2),
        source={},
    )
    cw = derived.change_over_windows(rates)
    assert cw.quantity == "surface_elevation_change" and cw.operator == "change"
    np.testing.assert_array_equal(cw.values, [[[-2.5, 1.0], [-5.0, 0.0]]])
    np.testing.assert_array_equal(cw.sigma, [[[0.5, 1.0], [1.5, 1.0]]])
    np.testing.assert_array_equal(cw.instants, [5.0, 10.0])


def test_a_CHANGE_SINCE_carries_its_REFERENCE_LEVELs_error_as_ONE_DRAW_SHARED_by_every_entry(
    tmp_path: pathlib.Path,
) -> None:
    """A change since a reference carries its level's error as one draw shared by every entry.

    The reference level's error: under ``reference_error="shared"`` the level's own error (the
    window mean's of its independent values, √Σσ² / n) enters as a ``reference`` term shared by
    every entry of the value: constant along the epochs, outside ``sigma`` (the diagonal), read by
    ``shared_sigma``, round-tripped. The default ``none`` adds nothing (the control); a set whose
    every term is shared is refused.

    Args:
        tmp_path: Where the set is written.
    """
    quarters = tuple(Epoch(2004.5 + k / 4, 2004.75 + k / 4, f"q{k}") for k in range(8))
    sig = np.full((1, 8, 2), 0.4)
    sig[0, 1, 1] = 0.8
    levels = ObservationSet(
        name="lv",
        quantity="surface_elevation",
        values=np.zeros((1, 8, 2)),
        sigma_terms={"formal": sig},
        valid=np.ones((8, 2), bool),
        epochs=quarters,
        operator="window_mean",
        instants=np.full(8, np.nan),
        case_start_year=2004,
        cell_area=np.ones(2),
        source={},
    )
    kw: _ChangeSinceOptions = dict(min_count=lambda m: 3, kept=(2005.0, 2005))
    none = derived.change_since(levels, 2005.0, **kw)
    sh = derived.change_since(levels, 2005.0, **kw, reference_error="shared")
    assert none.shared == () and none.shared_sigma is None and "reference" not in none.sigma_terms
    want = np.array([np.sqrt(4 * 0.16) / 4, np.sqrt(3 * 0.16 + 0.64) / 4])
    np.testing.assert_allclose(cast("np.ndarray", sh.shared_sigma)[0], want, rtol=1e-15)
    np.testing.assert_array_equal(sh.sigma, none.sigma)  # the diagonal is the stated error alone
    np.testing.assert_allclose(
        sh.sigma_terms["reference"][0], np.broadcast_to(want, (6, 2)), rtol=1e-15
    )
    back = obsmod.read(obsmod.write(str(tmp_path / "s.nc"), sh))
    assert back.shared == ("reference",)
    np.testing.assert_array_equal(back.shared_sigma, sh.shared_sigma)
    with pytest.raises(ValueError, match="reference_error"):
        derived.change_since(levels, 2005.0, **kw, reference_error="all")
    with pytest.raises(ValueError, match="some, not all"):
        dataclasses.replace(sh, sigma_terms={"reference": sh.sigma_terms["reference"]})


def test_a_SINGLE_EPOCH_velocity_SPIKE_is_screened_and_LISTED_and_an_ACCELERATION_is_not() -> None:
    """A single-epoch velocity spike is screened and listed, and an acceleration is not.

    A velocity product's single-epoch spike (17,408 m/yr where every other year reads 50–150)
    entered at ~1,770 σ and switched in and out with a cell's dynamic bit. Six values over six
    epochs, literal: 0 the spike's shape (one epoch 17,408 against ~100), its next epoch missing
    (the nearest valid one stands in); 1 an acceleration (1,000 → 3,500 m/yr, a trend); 2 a slow
    cell tripling (100 → 600 and back: over 3x, under the 1,000 m/yr excess); 3 a change that
    persists (900 → ~4,600 from epoch 2 on: a floating tongue's shape, which a rule against the
    median of the other epochs screened); 4 a spike of 2.9x at +1,900 (under the ratio); 5 a jump in
    the last epoch (no epoch after it: a step and a spike are not told apart).
    """
    nan = np.nan
    speeds = np.array(
        [
            [100.0, 90.0, 110.0, 17408.0, nan, 95.0],
            [1000.0, 1200.0, 1700.0, 2400.0, 3000.0, 3500.0],
            [100.0, 100.0, 600.0, 100.0, 100.0, 100.0],
            [900.0, 900.0, 4600.0, 4600.0, 4500.0, 4600.0],
            [1000.0, 1000.0, 2900.0, 1000.0, 1000.0, 1000.0],
            [100.0, 100.0, 100.0, 100.0, 100.0, 9000.0],
        ]
    ).T  # (epochs, values)
    valid = np.isfinite(speeds)
    sp = np.where(valid, speeds, 0.0)
    vals = np.stack([sp * 0.6, sp * 0.8])  # |(0.6, 0.8)| = 1: speed is the value's
    o = _set(vals, np.ones_like(vals), valid, quantity="surface_velocity", operator="window_mean")
    out, census = derived.screen_spikes(o)
    assert census["screened"] == 1 and census["values"] == [
        {"epoch": "3", "value": 0, "speed": 17408.0, "neighbours": [110.0, 95.0]}
    ], census
    expect = valid.copy()
    expect[3, 0] = False
    assert np.array_equal(out.valid, expect)
    assert out.values[0, 3, 0] == 0.0 and out.sigma[0, 3, 0] == 1.0  # `where`'s convention
    assert np.array_equal(out.values[:, expect], o.values[:, expect])
    assert out.source["spike_screen"]["screened"] == 1 and "before and after" in census["rule"]
    # the bounds each bind: a lower ratio screens value 4, a lower excess value 2; the persisting
    # change (3) and the last-epoch jump (5) stay under any bound
    assert {v["value"] for v in derived.screen_spikes(o, ratio=2.5)[1]["values"]} == {0, 4}
    assert {v["value"] for v in derived.screen_spikes(o, excess=400.0)[1]["values"]} == {0, 2}
    assert {v["value"] for v in derived.screen_spikes(o, ratio=1.01, excess=0.0)[1]["values"]} == {
        0,
        2,
        4,
    }
    with pytest.raises(ValueError, match="not a velocity set"):
        derived.screen_spikes(_set(vals[:1], np.ones_like(vals[:1]), valid))


def test_window_means_take_complete_windows_and_the_mean_of_independent_errors() -> None:
    """Window means take complete windows, and the mean of independent errors."""
    months = tuple(Epoch(2015 + k / 12, 2015 + (k + 1) / 12, f"m{k}") for k in range(24))
    n = 2
    valid = np.ones((24, n), bool)
    valid[3, 1] = False  # cell 1 misses a month in the first window
    vals = np.arange(24, dtype=float)[None, :, None] * np.ones((2, 24, n))
    mon = ObservationSet(
        name="m",
        quantity="surface_velocity",
        values=np.where(valid[None], vals, 0.0),
        sigma_terms={"formal": np.where(valid[None], 2.0, 1.0) * np.ones((2, 24, n))},
        valid=valid,
        epochs=months,
        operator="instant",
        instants=np.zeros(24),
        case_start_year=2015,
        cell_area=np.ones(n),
        source={},
    )
    wins = [Epoch(2015.0, 2016.0, "y1"), Epoch(2016.0, 2017.0, "y2")]
    w = derived.window_means(mon, wins, min_count=12)
    assert w.operator == "window_mean"
    assert np.array_equal(w.valid, [[True, False], [True, True]])
    assert np.isclose(w.values[0, 0, 0], np.mean(np.arange(12))) and np.isclose(
        w.values[0, 1, 0], np.mean(np.arange(12, 24))
    )
    assert np.isclose(w.sigma[0, 0, 0], np.sqrt(12 * 4.0) / 12)


def _assert_a_straddling_cell_reads_its_flotation(y: np.ndarray, kw: dict[str, float]) -> None:
    """A cell straddling flotation reads the flotation of its mean surface, not its mean thickness.

    Args:
        y: The raster's northings.
        kw: The read's keywords.
    """
    from jaxmali.data.grids import geometry_on_cells

    x2 = np.arange(0.0, 8001.0, 1000.0)
    X2, _ = np.meshgrid(x2, y)
    t2, b2 = np.full(X2.shape, 300.0), -200.0 - X2 / 40.0
    one = CellSet(
        np.array([4000.0]),
        np.array([4000.0]),
        np.full(1, 2.6e7),
        np.zeros(1),
        np.zeros(1),
        np.zeros(1, bool),
        radius=np.full(1, 3200.0),
    )
    Hs, bs, _ = geometry_on_cells((x2, y, t2, b2, one), **cast("dict[str, Any]", kw))
    s_px = t2 + np.maximum(b2, -(917.0 / 1027.0) * t2)
    PX, PY = np.meshgrid(np.arange(0.0, 8001.0, 250.0), np.arange(0.0, 8001.0, 250.0))
    m = np.hypot(PX - 4000.0, PY - 4000.0) <= 3200.0
    s_bar = np.mean(np.interp(PX[m], x2, s_px[0]))
    b_bar = np.mean(-200.0 - PX[m] / 40.0)
    h_exp = s_bar - max(b_bar, s_bar - s_bar * 1027.0 / 110.0)
    assert np.isclose(bs[0], b_bar, rtol=0, atol=1e-9) and np.isclose(
        Hs[0], h_exp, rtol=0, atol=1e-9
    )
    assert abs(Hs[0] - 300.0) > 1.0  # the flotation, not the mean thickness


def _raster_fixture() -> types.SimpleNamespace:
    """A literal raster: a linear bed under ice, a deep bed past the front, one iced pixel there.

    Returns:
        The raster's axes, bed and thickness, three cells (grounded, at the front, off the raster),
        and the read's keywords.
    """
    x = np.arange(0.0, 20001.0, 1000.0)
    y = np.arange(0.0, 8001.0, 1000.0)
    X, Y = np.meshgrid(x, y)
    bed = np.where(X < 10000.0, 200.0 - X / 100.0, -800.0)
    thick = np.where(X < 10000.0, 1000.0, 0.0)
    thick[4, 13] = 300.0  # one iced pixel past the front, on the deep bed: afloat
    cells = CellSet(
        np.array([4000.0, 15000.0, 40000.0]),
        np.array([4000.0, 4000.0, 4000.0]),
        np.full(3, 2.6e7),
        np.zeros(3),
        np.zeros(3),
        np.zeros(3, bool),
        radius=np.full(3, 3200.0),
    )
    kw = {"rho_ice": 917.0, "rho_ocean": 1027.0, "step": 250.0}
    return types.SimpleNamespace(x=x, y=y, bed=bed, thick=thick, cells=cells, kw=kw)


def test_the_4km_READ_keeps_its_own_BED_carries_CLASS_by_flotation_and_keeps_FRONT_ice() -> None:
    """The 4 km read keeps its own bed, carries the class by flotation, and keeps front ice.

    `grids.geometry_on_cells` on a literal raster: a cell grounded throughout reads the lattice mean
    of bed and thickness (s − b of the mean surface); a front cell with one iced point among open
    water keeps ice (no majority), its thickness the flotation of its diluted mean surface; a cell
    off the raster is NaN; the row-chunked walk is bitwise one chunk; negative thickness is refused.
    Can fail: a bed chosen by class, a majority test on ice, a thickness averaged instead of
    floated, a chunk boundary that changes a sum, a negative pixel read in silently (a cell holding
    ice that reads none).
    """
    from jaxmali.data.grids import geometry_on_cells

    g = _raster_fixture()
    H, b, census = geometry_on_cells((g.x, g.y, g.thick, g.bed, g.cells), **g.kw)
    H1, b1, _ = geometry_on_cells((g.x, g.y, g.thick, g.bed, g.cells), rows_per_chunk=1, **g.kw)
    np.testing.assert_array_equal(H, H1)
    np.testing.assert_array_equal(b, b1)
    # cell 0: grounded throughout (bed above sea level), the lattice mean of the linear bed
    lx = np.arange(0.0, 20001.0, 250.0)
    LX, LY = np.meshgrid(lx, np.arange(0.0, 8001.0, 250.0))
    own = np.hypot(LX - 4000.0, LY - 4000.0) <= 3200.0
    assert np.isclose(b[0], np.mean(200.0 - LX[own] / 100.0), rtol=0, atol=1e-9)
    assert np.isclose(H[0], 1000.0, rtol=0, atol=1e-9)
    # cell 1: open water but for the one pixel's bilinear footprint: kept, thin, afloat
    assert 0.0 < H[1] < 300.0 and 917.0 * H[1] <= -1027.0 * b[1]
    assert b[1] == -800.0  # the bed over all its points, not its iced ones
    assert np.isnan(H[2]) and np.isnan(b[2])  # off the raster
    assert census["cells_iced"] == 2 and census["cells_iced_under_half"] == 1
    assert census["cells_iced_without_thickness"] == 0 and census["cells_read_nan"] == 0
    # a NaN pixel inside a held cell makes its read NaN, the caller's to keep: counted apart, never
    # as a cell the read ices without thickness
    nan_px = g.thick.copy()
    nan_px[4, 4] = np.nan
    Hn, _, cn = geometry_on_cells((g.x, g.y, nan_px, g.bed, g.cells), **g.kw)
    assert np.isnan(Hn[0]) and Hn[1] == H[1]
    assert cn["cells_read_nan"] == 1 and cn["cells_iced_without_thickness"] == 0
    # Negative thickness is refused: a construction's below-bed pixels (his rock) beside its ice
    # lower the cell's mean surface below its mean bed, and it would read no ice
    neg = g.thick.copy()
    neg[:, :3] = -400.0
    with pytest.raises(ValueError, match="negative thickness"):
        geometry_on_cells((g.x, g.y, neg, g.bed, g.cells), **g.kw)
    # a cell straddling flotation (300 m of ice on a bed falling -200 -> -400 m): its thickness is
    # the flotation of its mean surface on its mean bed, not its mean thickness
    _assert_a_straddling_cell_reads_its_flotation(g.y, g.kw)


def test_a_level_series_gives_its_WLS_rate_and_the_slopes_error() -> None:
    """A level series gives its WLS rate and the slope's error.

    `observations.rates_from_levels`: levels on a line s = a + b t at monthly centres give the slope
    b exactly, its σ is the WLS formula's, and a window the levels cover less than half of is not a
    rate.
    """
    months = tuple(Epoch(2011 + k / 12, 2011 + (k + 1) / 12, f"m{k}") for k in range(60))
    t = np.asarray([e.centre for e in months])
    n = 3
    s = 100.0 - 0.75 * (t[:, None] - 2011.0) * np.ones((60, n))
    valid = np.ones((60, n), bool)
    valid[32:, 2] = False  # cell 2 observed in its first 32 months only
    sig = np.full((1, 60, n), 0.5)
    lev = ObservationSet(
        name="lev",
        quantity="surface_elevation",
        values=np.where(valid, s, 0.0)[None],
        sigma_terms={"formal": np.where(valid[None], sig, 1.0)},
        valid=valid,
        epochs=months,
        operator="instant",
        instants=t - 2011.0,
        case_start_year=2011,
        cell_area=np.ones(n),
        source={},
    )
    w = [Epoch(2011.0, 2016.0, "2011-2016"), Epoch(2011.0, 2018.0, "2011-2018")]
    r = derived.rates_from_levels(lev, w, min_count=24)
    assert np.allclose(r.values[0, 0, :2], -0.75, atol=1e-12)
    want = np.sqrt(1.0 / np.sum((t - t.mean()) ** 2 / 0.25))
    assert np.isclose(r.sigma[0, 0, 0], want)
    # cell 2: 32 months, centres spanning 31/12 yr — over half the 5-yr window, under half the
    # 7-yr one
    assert r.valid[0, 2] and not r.valid[1, 2]
    # an anomaly series has the same slope (the assessment derives rates from either)
    anom = dataclasses.replace(
        lev, quantity="surface_elevation_anomaly", source={"reference_year": 2011.0}
    )
    assert np.array_equal(derived.rates_from_levels(anom, w, min_count=24).values, r.values)
