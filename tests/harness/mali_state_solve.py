"""Our FO solve at MALI's own recorded state, and the case's velocity cap on its root.

At each named record of a MALI run's `output_fullstep*.nc`, MALI's thickness, fields and temperature
go into the FO backend (MALI's own `uReconstruct` as the seed, or cold), the solve converges, and,
exactly when the case resolves `velocity_cap_rule = limit_fast_ice` (`namelist.jaxmali`, the mode
the factory wraps its velocity process under; the default), the model's own cap
(`solver/factory.fast_ice_limit`) is applied to the root. The depth-averaged edge velocity is
compared with MALI's recorded one (the gates' metric: max|u - u_MALI| / max|u_MALI|), and the cell ×
interface field with MALI's `uReconstruct`, the guess MALI hands its next solve.

    python -m jaxmali.runtime.launch 16 tests/harness/mali_state_solve.py <case_dir>
        <output_fullstep.nc> <out.json> --records 0,1,2 [--cold]
        [--cap-capacity N] [--grid-thickness]

``--grid-thickness`` solves at the case grid's thickness instead of the record's: MALI's startup
record, whose velocity was solved on the state as read and whose thickness was written after the
init calving. A stream without ``normalVelocity`` (MALI's output_state stream) is compared on
``uReconstruct`` alone.

``--cap-capacity N`` passes the cap's ``max_touched_edges`` (its overflow chunks, on a MALI record
whose capped cells touch more edges than N). Each record's cap inputs (the root's cell x interface
seed, its mesh-edge velocity, the edges' cells) and MALI's depth-averaged edge velocity are banked
beside the json as ``<out.json>.r<record>.npz``, so a gate can apply another law to the same root at
0 solves.
"""

import json
import os
import sys
import time
import traceback
import types
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from typing import Any

    import xarray as xr

    from jaxmali.solver.fo.head import FOBackend


def _flag(name: str, default: str | None = None) -> str | None:
    """A command-line option's value.

    Args:
        name: The option, such as ``--records``.
        default: The value when the option is not given.

    Returns:
        The argument after the option, or ``default``.
    """
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def _case_inputs(be: "FOBackend", case: str) -> types.SimpleNamespace:
    """The case's grid fields and edge map, and the velocity cap it resolves.

    Args:
        be: The FO backend, whose static structure each solve starts from.
        case: The case directory.

    Returns:
        ``st``, the backend's static structure; ``grid``, the grid file; ``mu``, ``stiff``,
        ``fractions`` and ``coe``, its friction, stiffness, layer fractions and edges' cells;
        ``emap``, the file's edge map; ``capped_case``, whether the case caps; ``lim``, the cap, or
        None; and ``cap_n`` and ``cap_kw``, the cap's capacity as given and as the cap's keywords.
    """
    from netCDF4 import Dataset

    from jaxmali.core.config import config_from_template, fo_modes_from_template
    from jaxmali.mesh.io import file_edge_map
    from jaxmali.solver.factory import fast_ice_limit

    st = be.static
    grid = os.path.join(case, "landice_grid.nc")
    with Dataset(grid) as g:
        mu = np.asarray(g["muFriction"][0, :], float)
        stiff = np.asarray(g["stiffnessFactor"][0, :], float)
        fractions = np.asarray(g["layerThicknessFractions"][:]).squeeze()
        coe = np.asarray(g["cellsOnEdge"][:], np.int64) - 1
    emap = np.asarray(file_edge_map(grid))
    capped_case = fo_modes_from_template(case)["velocity_cap_rule"] == "limit_fast_ice"
    lim = fast_ice_limit(case, config_from_template(case)) if capped_case else None
    cap_n = _flag("--cap-capacity")
    cap_kw = {} if cap_n is None else {"max_touched_edges": int(cap_n)}
    return types.SimpleNamespace(
        st=st,
        grid=grid,
        mu=mu,
        stiff=stiff,
        fractions=fractions,
        coe=coe,
        emap=emap,
        capped_case=capped_case,
        lim=lim,
        cap_n=cap_n,
        cap_kw=cap_kw,
    )


def _record_state(ds: "xr.Dataset", r: int, ci: types.SimpleNamespace) -> types.SimpleNamespace:
    """MALI's state at one record: the thickness, the velocities, and the solve's fields.

    Args:
        ds: MALI's output stream.
        r: The record's index.
        ci: The case's inputs (`_case_inputs`).

    Returns:
        ``H``, the thickness solved at; ``urx`` and ``ury``, MALI's ``uReconstruct`` in m/yr;
        ``u_bar_mali``, MALI's depth-averaged edge velocity, or None where the stream has no
        ``normalVelocity``; ``xt``, the record's time; and ``fields``, the solve's fields.
    """
    from netCDF4 import Dataset

    from jaxmali.core.constants import SECONDS_PER_YEAR as SPY
    from jaxmali.mesh.io import edge_field_on_mesh

    H = np.asarray(ds["thickness"].isel(Time=r).values, float)
    if "--grid-thickness" in sys.argv:
        # MALI's startup record: its velocity was solved on the state as read
        # (`mpas_li_core.F:819`) and its thickness written after the init calving at dt = 0
        # (`:838`), so the solve's state is the case grid's thickness
        with Dataset(ci.grid) as g:
            H = np.asarray(g["thickness"][0, :], float)
    urx = np.asarray(ds["uReconstructX"].isel(Time=r).values, float) * SPY
    ury = np.asarray(ds["uReconstructY"].isel(Time=r).values, float) * SPY
    # a stream without `normalVelocity` (MALI's output_state stream) is compared on
    # `uReconstruct` alone (`seed_vs_uReconstruct_rel`)
    u_bar_mali = None
    if "normalVelocity" in ds.variables:
        u_if = cast("Any", edge_field_on_mesh(ds["normalVelocity"].isel(Time=r), ci.emap)).values
        u_bar_mali = (0.5 * (u_if[:, :-1] + u_if[:, 1:]) @ ci.fractions) * SPY
    xt = str(ds["xtime"].isel(Time=r).values.astype(str)).strip()
    fields = {"thickness": H, "muFriction": ci.mu, "stiffnessFactor": ci.stiff}
    if "temperature" in ds.variables:
        fields["temperature"] = np.asarray(ds["temperature"].isel(Time=r).values, float)
    return types.SimpleNamespace(H=H, urx=urx, ury=ury, u_bar_mali=u_bar_mali, xt=xt, fields=fields)


def _solve(
    be: "FOBackend", ci: types.SimpleNamespace, rs: types.SimpleNamespace, R: dict
) -> np.ndarray:
    """Our FO solve at the record's state, seeded with MALI's velocity or cold.

    Args:
        be: The FO backend.
        ci: The case's inputs (`_case_inputs`).
        rs: The record's state (`_record_state`).
        R: The record's row, which takes the seed's kind.

    Returns:
        The solved edge velocity.
    """
    from jaxmali.solver.fo.assembly import fo_file_velocity, fo_grid_at_state

    _grid, _f, fg = cast(
        "tuple",
        fo_grid_at_state(ci.st, thickness=rs.H, mu_friction=ci.mu, stiffness_factor=ci.stiff),
    )
    seed = (
        None
        if "--cold" in sys.argv
        else (be.seed_from_nodes(fo_file_velocity(ci.st, fg, urx=rs.urx, ury=rs.ury), fg),)
    )
    R["seed"] = "cold" if seed is None else "MALI's velocity"
    u_edge = np.asarray(be.solve(rs.fields, seed=seed))
    return u_edge


def _cap_census(
    ci: types.SimpleNamespace, R: dict, s_out: np.ndarray, seed0: np.ndarray, uR: np.ndarray
) -> None:
    """The cap's footprint, and the root's seed against MALI's ``uReconstruct``, into the row.

    Args:
        ci: The case's inputs (`_case_inputs`).
        R: The record's row.
        s_out: The root's cell × interface seed, after the cap where the case caps.
        seed0: The root's seed before the cap.
        uR: MALI's ``uReconstruct``, cell × interface.
    """
    capped = np.abs(s_out - seed0).max(axis=(1, 2)) > 0
    R["cells_capped"] = int(capped.sum())
    ce = ci.coe[ci.emap]
    R["touched_edges"] = int(
        sum(((ce[:, j] >= 0) & capped[np.maximum(ce[:, j], 0)]) for j in (0, 1)).astype(bool).sum()
    )
    R["cap_capacity"] = None if ci.cap_n is None else int(ci.cap_n)
    R["seed_vs_uReconstruct_rel"] = float(np.abs(s_out - uR).max() / np.abs(uR).max())
    R["seed_vs_uReconstruct_cell"] = int(np.argmax(np.abs(s_out - uR).max(axis=(1, 2))))


def _compare_mali(rs: types.SimpleNamespace, R: dict, u_edge_mesh: np.ndarray) -> None:
    """The edge velocity against MALI's depth-averaged one, into the row, where the stream has it.

    Args:
        rs: The record's state (`_record_state`).
        R: The record's row.
        u_edge_mesh: The root's edge velocity on the mesh's edges, after the cap.
    """
    if rs.u_bar_mali is not None:
        ne = min(u_edge_mesh.size, rs.u_bar_mali.size)
        d = u_edge_mesh[:ne] - rs.u_bar_mali[:ne]
        R["rel_gate"] = float(np.abs(d).max() / np.abs(rs.u_bar_mali[:ne]).max())
        R["max_abs"] = float(np.abs(d).max())
        R["max_abs_edge"] = int(np.argmax(np.abs(d)))


def _probe(be: "FOBackend", case: str, nc: str, records: list[int], out_path: str) -> None:
    """Solve at each record of MALI's output, cap the root, and compare with MALI's velocities.

    Writes each record's row to ``out_path`` as it goes, and banks each record's cap inputs beside
    it. A record whose solve raises records the error, and the probe goes on.

    Args:
        be: The FO backend.
        case: The case directory.
        nc: MALI's output stream.
        records: The records' indices.
        out_path: The json's path.
    """
    import xarray as xr

    ci = _case_inputs(be, case)
    rec: dict[str, Any] = {
        "case": case,
        "nc": nc,
        "velocity_cap_rule": "limit_fast_ice" if ci.capped_case else "none",
        "records": [],
    }
    with xr.open_dataset(nc) as ds:
        for r in records:
            rs = _record_state(ds, r, ci)
            R = {"record": r, "xtime": rs.xt}
            print(f"\n=== record {r} {rs.xt}", flush=True)
            t0 = time.perf_counter()
            try:
                u_edge = _solve(be, ci, rs, R)
                R["wall_s"] = time.perf_counter() - t0
                # the attempts the head made (the FGMRES retry, the cold fallback)
                led = be.solve_log[-1] if be.solve_log else {}
                R["ledger"] = {
                    k: led.get(k)
                    for k in (
                        "newton",
                        "ksp",
                        "converged",
                        "krylov",
                        "fallbacks",
                        "krylov_retries",
                        "krylov_rescues",
                    )
                }
                u_edge_mesh = u_edge[ci.emap] if u_edge.size == ci.coe.shape[0] else u_edge
                seed0 = np.asarray(cast("tuple[np.ndarray, ...]", be.last_seed)[0])
                uR = np.stack([rs.urx, rs.ury], axis=-1)
                s_out = seed0
                np.savez(
                    f"{out_path}.r{r}.npz",
                    seed0=seed0,
                    u_edge=u_edge_mesh,
                    edge_cells=ci.coe[ci.emap],
                    **({} if rs.u_bar_mali is None else {"u_bar_mali": rs.u_bar_mali}),
                    u_reconstruct_mali=uR,
                )
                if ci.lim is not None:
                    s_out, ue_cap, _, _ = ci.lim(
                        seed0, u_edge_mesh, edge_cells=ci.coe[ci.emap], **ci.cap_kw
                    )
                    s_out = np.asarray(s_out)
                    u_edge_mesh = np.asarray(ue_cap)
                _cap_census(ci, R, s_out, seed0, uR)
                _compare_mali(rs, R, u_edge_mesh)
                print(f"  {R}", flush=True)
            except Exception as e:
                R["error"] = repr(e)[:400]
                R["wall_s"] = time.perf_counter() - t0
                print("  FAILED", repr(e)[:300], flush=True)
                traceback.print_exc()
            rec["records"].append(R)
            json.dump(rec, open(out_path, "w"), indent=1, default=str)
    print("->", out_path, flush=True)


def main() -> int:
    """Run the probe: rank 0 drives it, and any other rank serves the FO solve.

    The command line gives the case, MALI's output stream, the json's path and ``--records``.

    Returns:
        The exit status.
    """
    case, nc, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    records = [int(x) for x in cast("str", _flag("--records", "0")).split(",")]
    from jaxmali.runtime import configure_compilation_cache
    from jaxmali.runtime.petsc import communicator, ensure_initialized, rank0_drives

    configure_compilation_cache()
    ensure_initialized()
    rank, size = communicator().getRank(), communicator().getSize()

    def _backend() -> "FOBackend":
        from jaxmali.core.config import fo_modes_from_template, fo_petsc_options_from_template
        from jaxmali.solver.factory import (
            PRODUCTION_MONITORS,
            capacity_for_case,
            derivative_pc_for_case,
            linearization_held_for_case,
            linearization_retention_for_case,
            linearization_scope_for_case,
        )
        from jaxmali.solver.fo.assembly import apply_fo_modes
        from jaxmali.solver.fo.head import FOBackend

        be = FOBackend(
            case,
            petsc_options={**PRODUCTION_MONITORS, **fo_petsc_options_from_template(case)},
            derivative_pc=derivative_pc_for_case(case),
            linearization_retention=linearization_retention_for_case(case),
            linearization_held=linearization_held_for_case(case),
            linearization_scope=linearization_scope_for_case(case),
            capacity=capacity_for_case(case),
        )
        be.static = apply_fo_modes(be.static, fo_modes_from_template(case))
        return be

    def driver() -> int:
        be = _backend()
        try:
            _probe(be, case, nc, records, out_path)
        finally:
            be.close()
        return 0

    def worker() -> int:
        from jaxmali.solver.fo.solve import serve_fo_workers

        serve_fo_workers(role_file=f"{out_path}.rank{rank}.json")
        return 0

    if size == 1:
        return driver()
    return int(cast("Any", rank0_drives(worker, driver)) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
