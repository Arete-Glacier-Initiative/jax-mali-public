"""The production path emits its own provenance, `fast`, 0 solves.

`validation/conformance.RUN_CONTRACT` requires *"the commit that ran, the box, the command,
rc/wall/solves"* in every run directory, and the driver writes it. The netCDF attrs'
``history`` (the joined ``sys.argv``) cannot carry it: under ``mpiexec`` that argv begins at the
driver, so it cannot see `runtime/launch.py`, the rank count, ``-bind-to`` or
``GLIBC_TUNABLES``, a launch layer that moves the solve's wall time and its summed peak memory.
A reader judging a run's staleness or comparing its timings needs the file, and a run produced
any other way would be judged with no provenance at all.

The rows, both directions:

1. the driver writes the contract's fields, and the run configuration it records is the one the
   process is actually executing under;
2. it records the launch layer `sys.argv` structurally cannot see;
3. a second run into the same directory replaces the block rather than growing a file that
   attributes numbers to whichever block a reader matches first;
4. `format_run_config` / `parse_run_config` round-trip, and a value that would parse back as
   something else raises instead of being written;
5. a restart file carries its thermal companions and the initial ice extent, a state-0 restart
   keeps the composed structure, the meta enumerates the resolved operator configuration, and a
   refused line-search trial commits nothing.

The launcher's exports and the inversion's banked records are `test_run_launch_and_records`'s.
"""

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
from run_provenance_arms import (
    assert_every_carrier_of_a_refusal_is_mapped,
    assert_the_line_round_trips_and_a_flip_is_one_key,
)

from jaxmali.validation.conformance import (
    RUN_CONFIG_KEYS,
    check_run_directory,
    format_run_config,
    parse_run_config,
)

if TYPE_CHECKING:
    from typing import Any


def _arm_meta(*args: str | int, **kw: object) -> str:
    """`open_arm_meta` called as the script calls it.

    It lives in `runtime/records.py`, and the script passes its checkout's reader, its
    `--worker-ledger` (``on``, the script's default: these rows' command lines carry none) and the
    FO assembly's dissipation budget.

    Args:
        *args: The run directory, the case's template, the rank count and the backend kind.
        **kw: `open_arm_meta`'s remaining keyword arguments.

    Returns:
        The path of the meta file written.
    """
    from jaxmali.runtime.records import open_arm_meta, repo_git
    from jaxmali.solver.factory import diss_budget_mb

    return open_arm_meta(
        *cast("Any", args),
        git=repo_git,
        worker_ledger="on",
        diss_budget_mb=diss_budget_mb(),
        format_run_config=format_run_config,
        **cast("dict[str, Any]", kw),
    )


def test_the_driver_WRITES_the_run_contracts_provenance_and_the_config_it_RAN_UNDER(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver writes the contract's fields and the configuration the process runs under.

    The positive direction, with the environment controlled so the row can tell a recorded value
    from a defaulted one. The knobs are set to non-default values on purpose: a writer that
    hard-coded the production defaults would pass a test run under the production defaults and
    record fiction everywhere else, which is how a run under a system-wide `THP=always` becomes
    indistinguishable from a default one.

    Args:
        tmp_path: A temporary directory.
        monkeypatch: pytest's attribute and environment patcher.
    """
    from jaxmali.runtime.records import close_arm_meta

    monkeypatch.setenv("GLIBC_TUNABLES", "glibc.malloc.arena_max=2:glibc.malloc.hugetlb=1")
    monkeypatch.setenv("MALLOC_TRIM_THRESHOLD_", "0")
    monkeypatch.setenv("MALLOC_MMAP_THRESHOLD_", "131072")
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setenv("JAXMALI_FO_PHASE_PEAKS", "1")
    monkeypatch.setenv("JAXMALI_LAUNCH", "jaxmali.runtime.launch np=7 threads=3")
    # Served is the default, so the non-default value for this key (the one this row's whole
    # discipline is about) is `replicated`.
    monkeypatch.setenv("JAXMALI_FO_REPLICATED", "1")

    run = tmp_path / "arm"
    run.mkdir()
    path = _arm_meta(str(run), "/some/case/hist_08_2y", 7, "fo")
    close_arm_meta(str(run), wall_s="123.4", solves=5, newton=48, ksp=254)
    text = open(path).read()
    print("\n" + text)

    assert os.path.basename(path) == "meta.txt", (
        "the driver must write the ONE filename `RUN_CONTRACT` names — a second "
        "name is what let an arm with no provenance read as an arm needing none"
    )
    # (1) the contract's own fields, through the contract's own checker.
    got = check_run_directory(str(run))
    assert got["commit"], f"check_run_directory could not parse a commit from {path}"
    assert "meta.txt" in got["present"], got

    # (2) the run configuration is the one this process is executing under.
    cfg = parse_run_config(text)
    assert cfg is not None, "no `run config:` line was written"
    assert set(cfg) == set(RUN_CONFIG_KEYS), (
        f"the written keys {sorted(cfg)} are not the declared set {sorted(RUN_CONFIG_KEYS)}"
    )
    assert cfg["np"] == "7" and cfg["threads"] == "3" and cfg["backend"] == "fo"
    assert cfg["glibc.malloc.hugetlb"] == "1", (
        f"the page policy worth -6.1 % s/Newton was not recorded: {cfg}"
    )
    assert cfg["MALLOC_TRIM_THRESHOLD_"] == "0" and cfg["MALLOC_MMAP_THRESHOLD_"] == "131072"
    assert cfg["phase_peaks"] == "1", "the +1.15 % measurement lever was not recorded"
    assert cfg["thp"] in ("always", "madvise", "never", "<unknown>"), cfg["thp"]
    assert cfg["fo_shape"] == "replicated", (
        "the opt-out was set and the arm recorded the DEFAULT shape — a −30 % "
        "summed-memory difference attributed to the wrong configuration"
    )
    # And the other direction, because a writer that hard-coded `replicated` would pass the line
    # above and record fiction on every default-path run, which is every production run.
    monkeypatch.delenv("JAXMALI_FO_REPLICATED")
    run2 = tmp_path / "arm_default"
    run2.mkdir()
    _arm_meta(str(run2), "/some/case/hist_08_2y", 7, "fo")
    cfg2 = cast("dict[Any, Any]", parse_run_config(open(run2 / "meta.txt").read()))
    assert cfg2["fo_shape"] == "served", (
        f"the default shape is recorded as {cfg2['fo_shape']!r}: `run_config` is "
        "not asking `fo_served`, so `main`'s branch and the provenance disagree"
    )

    # (3) the launch layer, which `sys.argv` cannot see.
    assert "launch: jaxmali.runtime.launch np=7 threads=3" in text, text
    assert "command: " in text and "case /some/case/hist_08_2y" in text

    # (4) the outcome half — `rc/wall/solves` in the contract's words.
    for field in ("wall_s: 123.4", "solves: 5", "newton: 48", "ksp: 254", "DRIVER_DONE"):
        assert field in text, f"{field!r} missing from the closing block:\n{text}"


def test_a_BARE_invocation_is_DISTINGUISHABLE_from_a_launched_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The negative direction of clause (3).

    With no launcher in the environment the driver records `direct`, so a run launched outside
    `runtime/launch.py` (and therefore without the page policy) cannot be mistaken for a production
    run.

    Without this, the two are identical in the file and the ratchet would compare an unbound,
    un-huge-paged run against the production floor.

    Args:
        tmp_path: A temporary directory.
        monkeypatch: pytest's attribute and environment patcher.
    """
    monkeypatch.delenv("JAXMALI_LAUNCH", raising=False)
    monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    monkeypatch.delenv("MALLOC_TRIM_THRESHOLD_", raising=False)
    run = tmp_path / "bare"
    run.mkdir()
    text = open(_arm_meta(str(run), "/case", 1, "fo")).read()
    cfg = parse_run_config(text)
    assert "launch: direct" in text, text
    assert cast("dict[Any, Any]", cfg)["glibc.malloc.hugetlb"] == "<unset>", cfg
    assert cast("dict[Any, Any]", cfg)["MALLOC_TRIM_THRESHOLD_"] == "<unset>", cfg


def test_a_SECOND_run_into_the_same_directory_REPLACES_the_block_it_does_not_grow_it(
    tmp_path: Path,
) -> None:
    """A second run into one directory rewrites the driver block rather than growing the file.

    Two runs' provenance in one file attributes numbers to whichever block a reader matches first,
    and every reader here matches the first `commit` line. So a directory that already carries a
    driver block is from a previous run, and the file is rewritten. The launcher's own header
    (written before the run begins, and truncated by the launcher on every launch) is kept on the
    first write and dropped on the rewrite, because it belongs to the run whose block is rewritten.

    Args:
        tmp_path: A temporary directory.
    """
    from jaxmali.runtime.records import DRIVER_META_MARKER, close_arm_meta

    run = tmp_path / "arm"
    run.mkdir()
    (run / "meta.txt").write_text("commit deadbee  a launcher header\nnp 16  threads 1\n")
    first = open(_arm_meta(str(run), "/case", 16, "fo")).read()
    assert first.count(DRIVER_META_MARKER) == 1
    assert "a launcher header" in first, "the launcher's header was clobbered, not appended to"

    close_arm_meta(str(run), wall_s="1.0")
    second = open(_arm_meta(str(run), "/case", 16, "fo")).read()
    print(f"\n  first {len(first)} B, second {len(second)} B")
    assert second.count(DRIVER_META_MARKER) == 1, (
        "a second run APPENDED a second driver block:\n" + second
    )
    assert second.count("DRIVER_DONE") == 0, (
        "the previous run's outcome survived into a new run's meta:\n" + second
    )


def test_the_run_config_line_ROUND_TRIPS_and_REFUSES_a_value_that_would_not(tmp_path: Path) -> None:
    """The run-config line round-trips, and a value that would parse back as another raises.

    One spelling, shared by the writer and every reader, and it raises rather than writing a line
    that parses back as something else. A space in a value would silently split into an extra key,
    so a reader would compare two configurations as different when they are the same (or, worse,
    equal when they are not). `run_config(a) != run_config(b)` is what decides whether two runs
    are compared at all.

    Args:
        tmp_path: A temporary directory.
    """
    src = {k: f"v{i}" for i, k in enumerate(RUN_CONFIG_KEYS)}
    assert parse_run_config(format_run_config(src)) == src
    # A missing key is `<unset>`, not absent — an absent key and a key set to
    # nothing must not compare equal.
    partial = parse_run_config(format_run_config({"np": 4}))
    assert (
        cast("dict[Any, Any]", partial)["np"] == "4"
        and cast("dict[Any, Any]", partial)["thp"] == "<unset>"
    )
    assert set(cast("dict[Any, Any]", partial)) == set(RUN_CONFIG_KEYS)
    # And nothing at all is None, which is not "the default".
    assert parse_run_config("commit abc123\nnp 16  threads 1\n") is None

    with pytest.raises(ValueError, match="not a single token"):
        format_run_config({"np": "16 threads=1"})


def test_a_restart_file_carries_the_thermal_companions_and_an_initial_file_does_not(
    tmp_path: Path,
) -> None:
    """Stepping MALI's own restart state without its basal water film is not a restart.

    A first step from a zero film departs from MALI wherever its thermal solver melts the grounded
    bed. `thermal_fields_from_grid` reads the companions as MALI's streams do
    (`Registry.xml:912-984, 1001-1102`): a restart (`do_restart`, the restart stream) both; a cold
    start (the immutable input stream) the water film and not the bed temperature, which starts at
    the Registry default whatever the file carries (a cold start that reads the file's bed at the
    melting point melts at step 1, where MALI's frozen-bed first solve melts nothing); and an
    initial-condition file without them None either way (MALI's Registry defaults).

    Args:
        tmp_path: A temporary directory.
    """
    import netCDF4
    import numpy as np

    from jaxmali.conservation.energy import thermal_fields_from_grid

    def write(path: Path, *, restart: bool) -> None:
        with netCDF4.Dataset(path, "w") as ds:
            ds.createDimension("Time", 1)
            ds.createDimension("nCells", 4)
            ds.createDimension("nVertLevels", 3)
            v = ds.createVariable("layerThicknessFractions", "f8", ("nVertLevels",))
            v[:] = [0.2, 0.3, 0.5]
            for name in ("surfaceAirTemperature", "basalHeatFlux"):
                ds.createVariable(name, "f8", ("Time", "nCells"))[:] = np.arange(4.0)
            ds.createVariable("temperature", "f8", ("Time", "nCells", "nVertLevels"))[:] = 260.0
            if restart:
                ds.createVariable("basalWaterThickness", "f8", ("Time", "nCells"))[:] = [
                    0.0,
                    0.84,
                    1.1,
                    0.0,
                ]
                ds.createVariable("basalTemperature", "f8", ("Time", "nCells"))[:] = [
                    273.15,
                    272.5,
                    271.0,
                    273.15,
                ]

    write(tmp_path / "init.nc", restart=False)
    write(tmp_path / "rst.nc", restart=True)
    for do_restart in (False, True):
        init = thermal_fields_from_grid(str(tmp_path / "init.nc"), do_restart=do_restart)
        assert init["basal_water"] is None and init["basal_T"] is None
    rst = thermal_fields_from_grid(str(tmp_path / "rst.nc"), do_restart=True)
    assert np.allclose(rst["basal_water"], [0.0, 0.84, 1.1, 0.0])
    assert np.allclose(rst["basal_T"], [273.15, 272.5, 271.0, 273.15])
    cold = thermal_fields_from_grid(str(tmp_path / "rst.nc"), do_restart=False)
    assert np.allclose(cold["basal_water"], [0.0, 0.84, 1.1, 0.0])
    assert cold["basal_T"] is None, (
        "a cold start read the bed temperature MALI's input stream omits"
    )
    # the temperature keeps its (layer, cell) transpose
    assert init["temperature"].shape == (3, 4) and rst["temperature"].shape == (3, 4)


def test_a_restart_file_carries_the_INITIAL_ICE_EXTENT_and_an_initial_file_does_not(
    tmp_path: Path,
) -> None:
    """A restart file carries the initial ice extent and an initial-condition file does not.

    The restore law closes over the original run's extent (`restore_calving_front_process`'s
    docstring), and a restarted run never recomputes it from the checkpoint. A MALI restart carries
    `cellMask` bit 1; an initial-condition file has no `cellMask` and reads None, so the production
    path is untouched. A cell inside the original extent, ice-free at the restart and reached by
    advection, keeps its ice under MALI and loses it under a restart that reads the extent off the
    checkpoint.

    Args:
        tmp_path: A temporary directory.
    """
    import netCDF4
    import numpy as np

    from jaxmali.parameterizations.extent import MASK_INITIAL_EXTENT, initial_ice_extent_from_grid

    with netCDF4.Dataset(tmp_path / "init.nc", "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("nCells", 4)
        ds.createVariable("thickness", "f8", ("Time", "nCells"))[:] = [1.0, 0.0, 2.0, 0.0]
    assert initial_ice_extent_from_grid(str(tmp_path / "init.nc")) is None
    with netCDF4.Dataset(tmp_path / "rst.nc", "w") as ds:
        ds.createDimension("Time", 1)
        ds.createDimension("nCells", 4)
        ds.createVariable("thickness", "f8", ("Time", "nCells"))[:] = [1.0, 0.0, 2.0, 0.0]
        # bit 1 set on a cell that is ice-free in the checkpoint
        ds.createVariable("cellMask", "i4", ("Time", "nCells"))[:] = [
            MASK_INITIAL_EXTENT | 32,
            MASK_INITIAL_EXTENT,
            32,
            0,
        ]
    ext = cast("np.ndarray", initial_ice_extent_from_grid(str(tmp_path / "rst.nc")))
    assert ext.tolist() == [True, True, False, False]
    # the restore law reads a 0/1 field exactly as a thickness
    from jaxmali.parameterizations.front import restore_calving_front_process

    proc = restore_calving_front_process(
        np.where(ext, 1.0, 0.0), np.array([-10.0, -10.0, -10.0, -10.0])
    )
    assert cast("Any", proc).applies_at_init is False


def test_a_STATE0_RESTART_keeps_the_COMPOSED_structure_and_substitutes_the_SAVED_fields(
    tmp_path: Path,
) -> None:
    """`--state0` on a thermal case restarts from the composed state with the saved fields in it.

    `ModelState.save` leaves out the same-step diagnostics (``u_layer``, ``heat_dissipation``,
    ``basal_friction_flux``, ``thermal_bmb``), so the state it loads has them ``None``, and the
    scan's ``cond`` refuses to trace it. The restart is the case's composed state0 with the saved
    fields substituted (`restart_state`):

    1. its pytree structure is the composed state's;
    2. every saved field is the saved value;
    3. every diagnostic is the composed cold-start zero, which the first step overwrites.

    Negative control: the loaded state alone has another structure, so it cannot meet the scan's
    carry. On a thermal-off composition the result is the loaded state, leaf for leaf: the
    configuration of the `petsc` restart row.

    Args:
        tmp_path: A temporary directory.
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from jaxmali.core.state import ModelState
    from jaxmali.model import restart_state

    nc, ne, nl = 3, 4, 2

    def z(*shape: int) -> jax.Array:
        return jnp.zeros(shape)

    composed = ModelState(
        H=z(nc),
        u_edge=z(ne),
        solver_seed=(z(nc, nl + 1, 2),),
        T=jnp.full((nl, nc), 260.0),
        u_layer=z(nl, ne),
        heat_dissipation=z(nl, nc),
        basal_friction_flux=z(nc),
        basal_T=jnp.full(nc, 273.15),
        basal_water=z(nc),
        thermal_bmb=z(nc),
    )
    walked = composed.with_(
        H=jnp.array([1.0, 2.0, 3.0]),
        u_edge=jnp.arange(ne, dtype=float),
        solver_seed=(jnp.ones((nc, nl + 1, 2)),),
        T=jnp.full((nl, nc), 250.0),
        u_layer=jnp.ones((nl, ne)),
        heat_dissipation=jnp.ones((nl, nc)),
        basal_friction_flux=jnp.ones(nc),
        basal_T=jnp.array([270.0, 271.0, 272.0]),
        basal_water=jnp.array([0.1, 0.0, 0.2]),
        thermal_bmb=jnp.ones(nc),
    )
    walked.save(str(tmp_path / "point_state.npz"))
    loaded = ModelState.load(str(tmp_path / "point_state.npz"))
    got = restart_state(composed, loaded)
    assert cast("Any", jax.tree_util.tree_structure(got)) == jax.tree_util.tree_structure(composed)
    for name in ("H", "u_edge", "T", "basal_T", "basal_water"):
        assert np.array_equal(getattr(got, name), getattr(walked, name)), name
    assert np.array_equal(
        cast("tuple[Any, ...]", got.solver_seed)[0], cast("tuple[Any, ...]", walked.solver_seed)[0]
    )
    for name in ("u_layer", "heat_dissipation", "basal_friction_flux", "thermal_bmb"):
        assert np.array_equal(getattr(got, name), getattr(composed, name)), name
    # Negative control: the loaded state alone cannot meet the scan's carry
    assert cast("Any", jax.tree_util.tree_structure(loaded)) != jax.tree_util.tree_structure(
        composed
    )
    # thermal off: nothing composed beyond the saved fields, so the loaded state, leaf for leaf
    plain = ModelState(H=z(nc), u_edge=z(ne), solver_seed=(z(nc, nl + 1, 2),))
    plain.with_(
        H=jnp.array([1.0, 2.0, 3.0]),
        u_edge=jnp.arange(ne, dtype=float),
        solver_seed=(jnp.ones((nc, nl + 1, 2)),),
    ).save(str(tmp_path / "plain_state.npz"))
    plain_loaded = ModelState.load(str(tmp_path / "plain_state.npz"))
    plain_got = restart_state(plain, plain_loaded)
    assert cast("Any", jax.tree_util.tree_structure(plain_got)) == jax.tree_util.tree_structure(
        plain_loaded
    )
    for a, b in zip(jax.tree_util.tree_leaves(plain_got), jax.tree_util.tree_leaves(plain_loaded)):
        assert np.array_equal(a, b)


# ---- the resolved operator configuration -------------------------------------------


def test_the_meta_ENUMERATES_the_resolved_operator_configuration_and_a_default_flip_is_VISIBLE(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run's meta enumerates its resolved operator configuration, so a default flip is visible.

    Two runs differing only in a default write different metas. A meta that writes a spelling only
    when it is overridden lets runs be scored against a bank differing in a state field nobody
    enumerated (cold/warm; the matched pair; held against resolve).

    Four clauses:

    1. Coverage — `operator_configuration` carries every `FO_SPELLINGS` key and the seam node kind,
       so a spelling added to the Config layer without this line growing fails here rather than
       silently going un-enumerated;
    2. the line round-trips through `parse_configuration_line`, and a value that would not (a
       space, an `=`) is refused at write time, never mis-read;
    3. Negative control, the defect itself: two configurations differing in one resolved value
       (`JAXMALI_FO_STORE_INSTALL=always` against the shipped default) produce different lines and
       `configuration_diff` names exactly that key — the injection asserted to have landed before
       the verdict is read;
    4. the inner-solve line takes the same formatter, so a `max_cg` flip (20 -> 30) is visible the
       same way.

    Args:
        monkeypatch: pytest's attribute and environment patcher.
    """
    from jaxmali.core.variants import FO_SPELLINGS
    from jaxmali.runtime.records import (
        INNER_SOLVE_MARKER,
        configuration_diff,
        format_configuration_line,
        parse_configuration_line,
    )
    from jaxmali.solver.factory import operator_configuration

    base = operator_configuration("primitive", derivative_pc="own")
    # 1, coverage: every spelling, the seam node kind, and the two values beside the spellings: the
    # linear solves' tolerance and the derivative θ-kernels' element block
    values = {"node_kind", "fo_adjoint_rtol", "fo_derivative_elem_block"}
    assert set(base) == set(FO_SPELLINGS) | values, (
        sorted(set(FO_SPELLINGS) ^ (set(base) - values)),
        "a spelling exists that the meta line does not enumerate (or vice versa)",
    )
    assert base["node_kind"] == "primitive"
    assert base["fo_adjoint_rtol"] == "1e-09", base["fo_adjoint_rtol"]

    # the block the kernels walk: inherit resolves to the banked 32, not to the forward's own
    # unset default of 8
    assert_the_line_round_trips_and_a_flip_is_one_key(base, monkeypatch)
    with pytest.raises(ValueError, match="not a declared spelling"):
        operator_configuration("primitive", derivative_pc="nonsense")
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    driver = (
        open(os.path.join(repo, "examples", "run_case.py")).read()
        + "\n"
        + open(os.path.join(repo, "src", "jaxmali", "inversion", "run.py")).read()
        + "\n"
        + open(os.path.join(repo, "src", "jaxmali", "runtime", "run.py")).read()
    )
    assert "derivative_pc=slv.backend.derivative_pc" in driver, (
        "the driver no longer writes the BACKEND's derivative PC into the meta"
    )
    # a key absent on one side (an arm banked before a spelling existed) is a diff too
    older = dict(base)
    del older["fo_store_install"]
    assert configuration_diff(older, base) == {"fo_store_install": (None, "skip_when_held")}
    # 4 — the inner solve, same formatter
    inner = {"max_cg": 30, "radius": 1.0, "cg_forcing": 0.5, "linearization": "held"}
    l30 = format_configuration_line(INNER_SOLVE_MARKER, inner)
    l20 = format_configuration_line(INNER_SOLVE_MARKER, {**inner, "max_cg": 20})
    a = parse_configuration_line(l30, INNER_SOLVE_MARKER)
    b = parse_configuration_line(l20, INNER_SOLVE_MARKER)
    assert configuration_diff(cast("dict[Any, Any]", a), cast("dict[Any, Any]", b)) == {
        "max_cg": ("30", "20")
    }


def test_a_REFUSED_line_search_trial_is_MATERIALISED_inside_its_catch_and_commits_nothing() -> None:
    """The line search's trial is materialised inside its catch; a refused one commits nothing.

    `materialised_or_refused` maps the forward's declared state refusals (`STATE_REFUSALS`) to a
    refused trial and re-raises anything else, and it materialises the call inside its catch: a
    jitted trial whose inputs are still pending returns before its host callback runs, and its
    refusal would surface at the optimizer's ``float(...)``, outside a catch around the call. The
    fixture reproduces exactly that: the trial's seed is the output of a computation not yet
    finished. Five clauses:

    1. a refused state → ``(None, <the refusal>)``, and the caller's seed is left alone;
    2. an undeclared error raises (the map is narrow, never a blanket catch);
    3. a trial that succeeds returns its materialised value;
    4. Negative control — the unforced spelling (the call alone inside the catch): with the same
       pending input the catch sees nothing and the refusal escapes at the first read. The input
       is asserted to have been pending, so the control is the defect's own shape;
    5. the carrier is the dispatch path's and the message the refusal's: the served refusal maps
       the same under each error type that carries it, and a catch of the runtime error alone
       lets the served carrier escape.
    """
    import jax
    import jax.numpy as jnp

    from jaxmali.inversion.walks import materialised_or_refused

    def host(x: object, msg: str) -> None:
        raise ValueError(msg)

    def trial(msg: str) -> Callable[..., tuple]:
        @jax.jit
        def f(z: jax.Array, seed: jax.Array) -> tuple:
            y = jax.pure_callback(
                lambda x: host(x, msg), jax.ShapeDtypeStruct(z.shape, z.dtype), z + seed[0, 0]
            )
            return jnp.sum(y * z), seed

        return f

    @jax.jit
    def heavy(a: jax.Array) -> jax.Array:
        for _ in range(8):
            a = jnp.tanh(a @ a / a.shape[0])
        return a

    a = jnp.full((900, 900), 0.01)
    z = jnp.ones(4)
    jax.block_until_ready(heavy(a))
    refuse = trial("stiffnessFactor <= 0 on 3 cell(s) (min 0.000e+00)")
    seed = [jnp.zeros((1, 1))]
    # 1
    out, why = materialised_or_refused(lambda: refuse(z, heavy(a)))
    assert out is None and why == "stiffnessFactor <= 0", (out, why)
    assert float(seed[0][0, 0]) == 0.0
    # 2
    with pytest.raises(jax.errors.JaxRuntimeError, match="a defect"):
        materialised_or_refused(lambda: trial("a defect, not a state")(z, heavy(a)))
    # 3
    ok = jax.jit(lambda z, s: (jnp.sum(z), s))
    (v, s), why = materialised_or_refused(lambda: ok(z, heavy(a)))
    assert why is None and float(v) == 4.0
    # 4: the unforced spelling, on a pending input
    pending = heavy(a)
    assert not pending.is_ready(), "the input was ready — the control cannot show the defect"
    try:
        lazy = refuse(z, pending)
        caught = False
    except jax.errors.JaxRuntimeError:
        caught = True
    assert not caught, "the refusal raised at dispatch — the fixture no longer reproduces s285a"
    with pytest.raises(jax.errors.JaxRuntimeError, match="stiffnessFactor"):
        float(lazy[0])
    # 5: the carrier type is the dispatch path's, the message is the refusal's. On the served path a
    # refused trial surfaces as a bare `ValueError` with the runtime's message; a single process
    # cannot produce that carrier, so it is raised here verbatim, with the served run's own message
    assert_every_carrier_of_a_refusal_is_mapped()
