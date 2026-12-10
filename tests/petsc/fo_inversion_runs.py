"""The inversion rows' twin-gate sessions, rejected-step run and annual-mean gradient check."""

import json
import os
import re
import types
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
from fo_inversion_checks import (
    TWIN_GATE_BANK,
    TWIN_GATE_MIN_BOOTS,
    TWIN_GATE_PIN,
    TWIN_GATE_REPLACED,
    twin_gate_arm,
    twin_gate_boots,
    twin_gate_reading,
    twin_gate_session,
)
from fo_inversion_twins import (
    BUNDLE,
    TWIN_GATE_CANDIDATE,
    build_twin_case,
    cpu_list,
    run,
    transient_twin_case,
)

if TYPE_CHECKING:
    from jaxmali.model import Model


def twin_gate_pair(cases: dict, root: str, spec: dict, tag: str) -> dict:
    """One session's pair under ``spec``: the snapshot twin (S = 1), then the transient (S = 2).

    Args:
        cases: The snapshot and transient cases, by name.
        root: The runs' root directory.
        spec: The run's settings: pin, environment and tag.
        tag: The session's tag.

    Returns:
        The session: the two readings, their ratios and reads.
    """
    res_s, busy_s = twin_gate_arm(cases["snapshot"], os.path.join(root, f"{tag}_s"), spec)
    res_t, busy_t = twin_gate_arm(
        cases["transient"], os.path.join(root, f"{tag}_t"), spec, "--step-capacity", "8"
    )
    s_t = int(np.asarray(res_t["steps_per_interval"])[0, 0])
    assert s_t == 2, s_t
    sess = twin_gate_session(
        twin_gate_reading(res_s, os.path.join(root, f"{tag}_s"), 1),
        twin_gate_reading(res_t, os.path.join(root, f"{tag}_t"), s_t),
    )
    sess["busy_pct"] = [busy_s, busy_t]
    return sess


def twin_gate_print(label: str, sess: dict) -> None:
    """Print one twin-gate session's per-step, per-product and per-walk reads.

    Args:
        label: The session's label.
        sess: The session.
    """
    t, s = sess["transient"], sess["snapshot"]
    print(f"\n  twin gate {label}: tree {t['commit']} boot {t['boot']} busy {sess['busy_pct']}")
    for k, (a, b) in enumerate(zip(t["steps"], s["steps"]), start=1):
        print(
            f"    step {k}: transient {a['wall_s']:7.3f} s {a['counts']}  |  snapshot "
            f"{b['wall_s']:7.3f} s solves {b['counts']['solves']} cg {b['counts']['cg']}"
        )
    print(f"    per state: transient {t['per_state']}  snapshot {s['per_state']}")
    frr = [(c["fills"], c["restores"], c["rebuilds"]) for c in (p["counts"] for p in t["products"])]
    print(f"    products (fills, restores, rebuilds): {frr}")
    print(f"    ratios {json.dumps({k: round(v, 4) for k, v in sess['ratios'].items()})}")
    # Item 1(c), read (not gated here): a product costs <= S x the snapshot's iff this is <= 1
    print(
        "    item 1(c) READ: product per state / snapshot product = "
        f"{sess['reads']['product_per_state_over_snapshot_product']:.4f} (snapshot step "
        f"{sess['reads']['snapshot_step_s']:.3f} s)"
    )
    for name, seg in t["segments"].items():
        print(f"    segments {name}: " + " ".join(f"{k} {v:.4f}" for k, v in seg.items() if v))


def the_twin_gate_cases_on_a_pinned_host(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> types.SimpleNamespace:
    """The twin gate's cases built on a host whose mask holds CPU 0's L3 domain.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.

    Returns:
        ``art``, ``cases``, ``n_bank``, ``root``, by name.
    """
    if not TWIN_GATE_PIN or not cpu_list(TWIN_GATE_PIN) <= os.sched_getaffinity(0):
        pytest.skip(
            "environment: the twin gate pins its children to CPU 0's L3 domain "
            f"({TWIN_GATE_PIN or 'not listed'}), which this process's mask does not hold"
        )
    bundle = suite_bundle(BUNDLE)
    cases = {"snapshot": str(tmp_path / "case_s"), "transient": str(tmp_path / "case_t")}
    build_twin_case(bundle, cases["snapshot"], mu_factor=0.6)
    transient_twin_case(bundle, cases["transient"])
    root = str(tmp_path)
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)

    n_bank = int(os.environ.get("JAXMALI_TWIN_GATE_BANK", "0") or 0)
    return types.SimpleNamespace(art=art, cases=cases, n_bank=n_bank, root=root)


def the_banked_ratchet_and_its_candidate(
    art: str, cases: dict, root: str, same_host_kind: Callable[..., None]
) -> types.SimpleNamespace:
    """The banked ratchet read again on its boots, and this tree's candidate configuration.

    Args:
        art: The artifacts directory.
        cases: The snapshot and transient cases, by name.
        root: The runs' root directory.
        same_host_kind: Skips unless the host is the kind the row's bank was read on.

    Returns:
        ``cand``, ``nc``, ``ratchet``, by name.
    """
    with open(TWIN_GATE_BANK) as fh:
        twin = json.load(fh).get("gauss-newton")
    assert twin and twin.get("readings"), (
        "no banked twin-gate reading: bank one on this tree (JAXMALI_TWIN_GATE_BANK=3, on a "
        "settled host)"
    )
    ratchet = dict(twin["readings"][-1])
    # The ratios are re-derived from the banked raw readings, never read from the bank: one
    # spelling of the gated quantity, the candidate's and the ratchet's alike
    ratchet["repeats"] = [
        twin_gate_session(r["snapshot"], r["transient"]) for r in ratchet["repeats"]
    ]
    assert ratchet["candidate"] == TWIN_GATE_CANDIDATE, (
        "the banked ratchet was read on another CANDIDATE — re-bank on this tree: "
        f"{ratchet['candidate']} != {TWIN_GATE_CANDIDATE}"
    )
    # a ratchet read on one boot understates the instrument (no boot term in its band)
    boots = twin_gate_boots(ratchet["repeats"])
    assert len(boots) >= TWIN_GATE_MIN_BOOTS, (
        f"the banked ratchet's repeats span {len(boots)} boot(s), fewer than "
        f"{TWIN_GATE_MIN_BOOTS}: its band cannot carry the boot-to-boot spread — re-bank across "
        "boots (JAXMALI_TWIN_GATE_BANK=3, then JAXMALI_TWIN_GATE_BANK_APPEND=<the first reading> "
        "on another boot)"
    )
    bank_pin = ratchet["repeats"][0]["transient"]["config"].get("pin")
    if os.environ.get("JAXMALI_TWIN_GATE_PIN"):
        # a ratchet banked under another pin (or none) is another instrument
        assert bank_pin == TWIN_GATE_PIN, (
            f"the banked ratchet's children were pinned to {bank_pin!r}, this session's to "
            f"{TWIN_GATE_PIN!r} — re-bank under the pin (JAXMALI_TWIN_GATE_BANK=3, two sessions)"
        )
    # the bank's own host: its CPU model and the L3 domain its children were pinned to
    same_host_kind(
        {"cpu": ratchet.get("cpu"), "l3_domain": bank_pin},
        "the twin gate's ratchet",
        l3_domain=TWIN_GATE_PIN,
    )
    cand = twin_gate_pair(cases, root, TWIN_GATE_CANDIDATE, "cand")
    res_nc, busy_nc = twin_gate_arm(
        cases["transient"], os.path.join(root, "nc_t"), TWIN_GATE_REPLACED, "--step-capacity", "8"
    )
    nc = twin_gate_session(
        cand["snapshot"], twin_gate_reading(res_nc, os.path.join(root, "nc_t"), 2)
    )
    nc["busy_pct"] = [cand["busy_pct"][0], busy_nc]
    # The evidence, banked before any assert
    with open(os.path.join(art, "twin_gate_twin_session.json"), "w") as fh:
        json.dump(
            {"ratchet_commit": ratchet["commit"], "candidate": cand, "replaced": nc}, fh, indent=1
        )
    twin_gate_print("candidate", cand)
    twin_gate_print("REPLACED (negative control)", nc)
    return types.SimpleNamespace(cand=cand, nc=nc, ratchet=ratchet)


def the_rejected_steps_run(
    suite_bundle: Callable[[str], str], tmp_path: Path
) -> types.SimpleNamespace:
    """Run Newton-CG on the twin where a trust-region step is rejected, and read its record.

    Args:
        suite_bundle: Resolves a MALI reference bundle by name.
        tmp_path: A temporary directory.

    Returns:
        ``case``, ``ck``, ``out_dir``, ``rejected``, ``res``, ``rhos``, by name.
    """
    bundle = suite_bundle(BUNDLE)
    case = str(tmp_path / "case")
    build_twin_case(bundle, case, mu_factor=0.6)
    out_dir = str(tmp_path / "out_rejected")
    res = run(
        case,
        out_dir,
        "--invert",
        "newton-cg",
        "--iters",
        "3",
        "--prior",
        "case",
        "--tr-radius",
        "32",
        "--max-cg",
        "8",
        "--node-kind",
        "primitive",
        "--resolve-products",
        "recomputed",
    )
    log = res["stdout"]
    assert int(res["n_hvp_served"]) == 0, "the row's spelling did not land: products were served"
    rhos = [float(m) for m in re.findall(r"^newton-cg iter \d+: .*?rho ([-+\d.e]+)", log, re.M)]
    hv = re.findall(r"^\s+hv (\d+)\.(\d+): ([\d.]+) s \((\d+) newton\)", log, re.M)
    rejected = [r for r in rhos if r < 0.1]
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(
        os.path.join(art, "fo_twin_rejected_step_hv_cost.npz"),
        rhos=np.asarray(rhos),
        hv_wall=np.asarray([float(x[2]) for x in hv]),
        hv_newton=np.asarray([int(x[3]) for x in hv]),
        hv_linearization=np.asarray([int(x[0]) for x in hv]),
    )
    print(
        f"\n  rhos {['%+.3g' % r for r in rhos]}; Hv (wall/newton): "
        + " ".join(f"{x[2]}/{x[3]}" for x in hv)
    )
    assert rejected, f"no trust-region step was rejected (rhos {rhos}) — the row cannot fail"
    # One product per outer step at least, and every product heart-beaten. On this fixture every
    # outer step ends on negative curvature at its first CG iteration, so three steps are exactly
    # three products (the ratio test forms no product of its own).
    assert len(hv) >= int(res["n_iters"]) >= 3 and len(hv) == int(res["n_hvp"]), (
        len(hv),
        int(res["n_iters"]),
        int(res["n_hvp"]),
    )
    # The SEED is threaded: with the trajectory's own seed handed back into the next evaluation,
    # only the trial solves take Newton steps — the gradient's solve at an accepted point and the
    # operator's linearization solve adopt. So the solves with Newton > 0 number at most 1 (the
    # start) + one per outer iteration. A seed frozen at z0 by the jit's trace reads 7 nonzero
    # solves of 8 on this arm.
    newtons = [
        int(n) for n in re.findall(r"Nonlinear \S+ solve converged .*? iterations (\d+)", log)
    ]
    nonzero = sum(1 for n in newtons if n > 0)
    assert nonzero <= 1 + int(res["n_iters"]), (
        f"{nonzero} solves took Newton steps ({newtons}) for {int(res['n_iters'])} outer "
        "iterations — a solve after an accepted step did not adopt the trajectory's own "
        "seed: the seed is read at trace time again"
    )
    bad = [x for x in hv if int(x[3]) != 0]
    assert not bad, (
        f"an Hv spent Newton steps: {bad} — the linearization is being re-established from "
        "the last thing the backend solved rather than from the point's own root"
    )
    # the checkpoint: the arm's cost columns ride every improvement
    ck = np.load(os.path.join(out_dir, "twin_invert_ckpt.npz"), allow_pickle=True)
    return types.SimpleNamespace(
        case=case, ck=ck, out_dir=out_dir, rejected=rejected, res=res, rhos=rhos
    )


def assert_the_annual_mean_gradient_against_fd(model: "Model", truth: dict) -> None:
    """Assert the annual-mean operator's gradient against central differences.

    Args:
        model: The twin's model.
        truth: The twin's true and prior controls and its observed velocity.
    """
    import jax
    import jax.numpy as jnp

    from jaxmali.core.controls import Controls
    from jaxmali.inversion.observations import window_coverage, window_mean

    windows = np.array([[0.25, 1.0]])
    try:

        def _vel(_m: object, st: object) -> object:
            return model.solver.surface_velocity(st)

        target = jnp.asarray(truth["uv_true"])
        z0 = jnp.log10(jnp.asarray(truth["mu_prior"]))

        def cost(z: jax.Array) -> tuple:
            traj = model.run(controls=Controls(mu_friction=10.0**z), observe=_vel, step_capacity=8)
            m = window_mean(traj.observed, traj.t_ends, traj.dts, traj.live, windows)[0]
            return 0.5 * jnp.mean(((m - target) / 10.0) ** 2), traj

        def j_only(z: jax.Array) -> jax.Array:
            return cost(z)[0]

        (j0, traj0), g = jax.value_and_grad(cost, has_aux=True)(z0)
        live = np.asarray(traj0.live)
        assert np.allclose(window_coverage(traj0.t_ends, traj0.dts, live, windows), 1.0)
        slots = np.asarray(traj0.observed)[live]
        assert slots.shape[0] == 2 and np.abs(slots[1] - slots[0]).max() > 1.0, slots.shape
        v = jnp.asarray(np.random.default_rng(7).standard_normal(z0.shape))
        eps = 1.0e-3
        fd = (float(j_only(z0 + eps * v)) - float(j_only(z0 - eps * v))) / (2 * eps)
        ad = float(jnp.vdot(g, v))
    finally:
        model.solver.backend.close()
    from jaxmali.runtime.records import artifacts_dir

    art = artifacts_dir()
    os.makedirs(art, exist_ok=True)
    np.savez(os.path.join(art, "fo_twin_annual_mean_fd.npz"), j0=float(j0), ad=ad, fd=fd)
    print(f"\n  annual-mean twin: J {float(j0):.6e}; d/dv AD {ad:.8e} FD {fd:.8e}")
    assert abs(ad - fd) <= 1.0e-4 * abs(fd), (ad, fd)
