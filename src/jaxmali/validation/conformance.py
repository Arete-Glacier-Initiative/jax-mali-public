"""The backend conformance suite: rows every velocity solver must pass.

A solver binds a :class:`ConformanceHarness` (its solve, its gradient access pattern, its declared
:class:`~jaxmali.solver.capabilities.SolverCapabilities`) and the same row functions run against it:
the toy in `tests/unit/test_conformance_toy.py`, the FO backend in
`tests/benchmarks/test_fo_backend.py`. The rows assert declared == behaved: output on the declared
spec, determinism within the declared bound, adjoint vs FD per declared differentiable parameter
(which is the units contract: a dropped factor fails as a clean ratio, as a bed off by 1000x or a
stiffness off by SECONDS_PER_YEAR does), and every declared refusal raising the typed
:class:`SolverRefusal`.
"""

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, cast

import numpy as np

from jaxmali.runtime.records import artifacts_dir
from jaxmali.solver.capabilities import SolverCapabilities, SolverRefusal

if TYPE_CHECKING:
    from typing import Any


@dataclass(frozen=True)
class GradientCase:
    """One declared differentiable parameter, bound to its gradient and its FD cost.

    The gradient is the solver's own access pattern, and the cost the full pipeline's, for the FD
    arms. ``gradient()`` returns dJ/dp at the base point in declared units; ``cost(p)`` evaluates
    the same J with the parameter replaced, however the implementation does that (traced node,
    backend adjoint, deck edit). ``probe_indices`` keeps solver-tier FD affordable; the deep
    per-cell-set gates stay where they are.
    """

    name: str
    base: np.ndarray
    gradient: Callable[[], np.ndarray]
    cost: Callable[[np.ndarray], float]
    probe_eps: float
    probe_indices: tuple = ()
    rtol: float = 1e-4  # the h/bed-gradient gates' mixed-tolerance class


@dataclass(frozen=True)
class ConformanceHarness:
    """Everything the rows need, bound per solver implementation."""

    name: str
    capabilities: SolverCapabilities
    n_edges: int
    solve: Callable[[], np.ndarray]  # u at the base point [declared units]
    gradient_cases: Callable[[], list]  # -> [GradientCase] for every declared param
    request_refused: Callable[[str], None] | None = field(default=None)  # raises per declaration
    # Order-independence binding. ``entry_points`` maps a name to a callable
    # ``(state_index) -> array`` for every derivative-bearing entry the solver exposes: solve,
    # adjoint, and, where declared, tangent and HVP. State 0 is the base point; state 1 is a
    # different state (a solver picks its own, but it must move the linearization). None = the
    # solver does not bind this row, which the row itself reports rather than silently skipping.
    entry_points: Callable[[], dict] | None = field(default=None)
    order_depth: int = 2  # 2 = ordered pairs; 3 = pairs and triples


def check_output_spec(h: ConformanceHarness) -> None:
    """Shape, finiteness, and a present declaration for the output field.

    Args:
        h: The solver's binding.
    """
    u = np.asarray(h.solve())
    assert u.shape == (h.n_edges,), f"{h.name}: u shape {u.shape} != ({h.n_edges},)"
    assert np.isfinite(u).all(), f"{h.name}: non-finite velocity"
    spec = h.capabilities.output
    assert spec.units and spec.space and spec.vertical, f"{h.name}: undeclared output spec"


def check_determinism(h: ConformanceHarness) -> None:
    """Repeated identical solves agree within the declared bound.

    Args:
        h: The solver's binding.
    """
    u1, u2 = np.asarray(h.solve()), np.asarray(h.solve())
    gap = float(np.abs(u1 - u2).max())
    atol = h.capabilities.output.determinism_atol
    assert gap <= atol, f"{h.name}: repeat-solve gap {gap:.3e} > declared {atol:.3e}"


def check_adjoint_matches_fd(h: ConformanceHarness) -> dict:
    """The units contract: adjoint and FD agree per declared parameter.

    They agree in declared units, at a mixed tolerance. Every declared parameter must produce a case
    (declared but untestable is a declaration bug).

    Args:
        h: The solver's binding.

    Returns:
        Each parameter's probes, ``(index, adjoint, FD, tolerance)``, for the caller to bank.
    """
    cases = {c.name: c for c in h.gradient_cases()}
    missing = set(h.capabilities.differentiable) - set(cases)
    assert not missing, f"{h.name}: declared but no gradient case: {sorted(missing)}"
    results: dict = {}
    failures: list = []
    for name, case in cases.items():
        g = np.asarray(case.gradient())
        assert (g != 0).any(), f"{h.name}.{name}: gradient identically zero"
        scale = float(np.abs(g).max())
        probes = case.probe_indices or tuple(np.argsort(-np.abs(g))[:2])
        rows = []
        for i in probes:
            d = np.zeros_like(case.base)
            d[i] = case.probe_eps
            fd = (case.cost(case.base + d) - case.cost(case.base - d)) / (2 * case.probe_eps)
            tol = case.rtol * (abs(g[i]) + scale)
            rows.append((int(i), float(g[i]), float(fd), tol))
            if abs(fd - g[i]) > tol:
                failures.append(
                    f"{h.name}.{name}[{i}]: adjoint {g[i]:.8e} vs FD {fd:.8e} beyond {tol:.3e}"
                )
        results[name] = rows
    # The evidence is banked before the verdict (the artifacts-before-asserts rule).
    art_dir = artifacts_dir()
    os.makedirs(art_dir, exist_ok=True)
    np.savez(
        os.path.join(art_dir, f"conformance_fd_{h.name}.npz"),
        **cast("dict[str, Any]", {k: np.asarray(v) for k, v in results.items()}),
    )
    assert not failures, (
        "adjoint-vs-FD failures (a clean ratio is a unit/convention error): " + "; ".join(failures)
    )
    return results


#: **The production run's output contract.** What every run directory carries, and why each element
#: is load-bearing rather than tidy:
#:
#: * ``meta.txt``: the commit that ran, the box, the command, the resolved config, rc/wall/solves.
#:   Without it a banked number cannot be attributed to code.
#: * ``run.log``: the run's own log, in the run directory, not at a path a launcher chose.
#: * a trajectory: ``*_trajectory.npz``, the arrays the numbers come from.
#: * outputs: ``*_output_state_*.nc`` at the top level.
#: * a prediction: the pre-registered prediction beside the numbers it is scored against, so a
#:   scorecard cannot be written after the fact.
RUN_CONTRACT: dict[str, str] = {
    "meta.txt": "the commit that RAN, the box, the command, rc/wall/solves",
    "run.log": "the run's own log, in the run directory",
    "*_trajectory.npz": "the trajectory and its arrays",
    "*_output_state_*.nc": "the MALI-format outputs, at the TOP level",
    "PREDICTION*": "the pre-registered prediction, beside what it is scored against",
}


#: **The run configuration a trajectory was produced under**: the keys, and why each one is here
#: rather than remembered.
#:
#: `RUN_CONTRACT` above says a run directory records the commit that ran, the box and the command.
#: The netCDF's ``history`` (``" ".join(sys.argv)``) cannot see, under ``mpiexec``, the launcher,
#: the rank count, the binding or ``GLIBC_TUNABLES``: exactly the knobs that move s/Newton and
#: summed RSS. The run's entry writes this line into ``meta.txt`` (`runtime.records`) and
#: :func:`parse_run_config` reads it back.
#:
#: **Every key is one a verdict has turned on.** `thp` because a system-wide `THP=always` appears in
#: no file, so a run under it is indistinguishable from a default run by anything but memory, and it
#: moves s/Newton. The malloc pair because it is a declared run-time option that trades summed
#: memory against wall. `fo_shape` because a served run's summed memory would otherwise read as a
#: memory gain. `phase_peaks` because the measurement lever has its own cost.
RUN_CONFIG_KEYS: dict[str, str] = {
    "np": "ranks — the axis every per-rank figure is divided by",
    "threads": "cores per rank; jax sizes its XLA:CPU pool from CPU AFFINITY",
    "backend": "which velocity solver produced the trajectory",
    "fo_shape": "replicated or served — a −28 % summed-memory difference",
    "thp": "the kernel's transparent_hugepage policy: always / madvise / never",
    "glibc.malloc.hugetlb": "glibc's MADV_HUGEPAGE tunable — the page policy, -6.1 % s/Newton",
    "MALLOC_TRIM_THRESHOLD_": "the declared memory option's first half",
    "MALLOC_MMAP_THRESHOLD_": "the declared memory option's second half",
    "phase_peaks": "the phase-peak measurement lever, which costs +1.15 % when on",
}

#: The value a key takes when the environment does not set it. Not the empty
#: string: an absent key and a key set to nothing must not compare equal.
RUN_CONFIG_UNSET = "<unset>"


def format_run_config(config: dict) -> str:
    """The one spelling of the ``run config:`` line.

    The run's entry writes it (`runtime.records`), and :func:`parse_run_config` reads it back.
    Space-separated ``key=value``, keys in `RUN_CONFIG_KEYS` order, missing keys written as
    `RUN_CONFIG_UNSET`. Values may not contain whitespace (they are environment values and rank
    counts); one that does raises rather than producing a line that parses back to something else.

    Args:
        config: The run's configuration, by key.

    Returns:
        The line.

    Raises:
        ValueError: A value is not a single token.
    """
    parts = []
    for k in RUN_CONFIG_KEYS:
        v = str(config.get(k, RUN_CONFIG_UNSET))
        v = RUN_CONFIG_UNSET if v == "" else v
        if any(c.isspace() for c in v) or "=" in k:
            raise ValueError(f"run-config value for {k!r} is not a single token: {v!r}")
        parts.append(f"{k}={v}")
    return "run config: " + " ".join(parts)


def parse_run_config(meta_text: str) -> dict | None:
    """The inverse of :func:`format_run_config`.

    None is not "the default": it is unjudgeable. A run banked before this line existed declares
    nothing, and reading that as "default" is what would let a `THP=always` run be promoted to a
    performance floor.

    Args:
        meta_text: A run's ``meta.txt``.

    Returns:
        The configuration by key, or None when the text declares no configuration at all.
    """
    import re

    m = re.search(r"^run config:\s*(.+?)\s*$", meta_text, re.M)
    if not m:
        return None
    out = {}
    for tok in m.group(1).split():
        k, _, v = tok.partition("=")
        out[k] = v
    return out


def check_run_directory(run_dir: str) -> dict:
    """The output contract's checker: does this run directory satisfy it?

    It is pure over the filesystem and returns rather than asserts, so the caller states what it
    expected: the same vacuity discipline :func:`check_obligations_total` carries in ``checked``.

    **Why a contract at all.** Where the evidence is scattered (the driver writing the npz and the
    ``.nc``, each launcher writing the log somewhere of its own choosing), making one launcher
    authoritative would canonise a copy-edited artifact, so the contract is a declaration and this
    is its checker.

    The commit is parsed, not only required: a ``meta.txt`` that records the wrong commit
    attributes numbers to code that did not produce them, and every citation downstream inherits
    the error.

    Args:
        run_dir: The run directory.

    Returns:
        ``{"present": [...], "missing": [...], "commit": <sha or None>}``.
    """
    import glob
    import os
    import re

    present, missing = cast("tuple[list[str], list[str]]", ([], []))
    for pattern in RUN_CONTRACT:
        hits = glob.glob(os.path.join(run_dir, pattern))
        (present if hits else missing).append(pattern)
    commit = None
    meta_path = os.path.join(run_dir, "meta.txt")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            m = re.search(r"^commit\s+([0-9a-f]{7,40})\b", f.read(), re.M)
        commit = m.group(1) if m else None
    return {"present": sorted(present), "missing": sorted(missing), "commit": commit}


def check_refusals(h: ConformanceHarness) -> int:
    """Every declared refusal raises the typed error at the protocol.

    A driver gets SolverRefusal with the declaration, never a solver abort.

    It returns the number checked. Its loop body does not run on a solver declaring
    ``refused={}``, so the caller states the count it expects, the vacuity guard
    :func:`check_obligations_total` carries in ``checked``: a row that reads zero refusals checked
    where it expects some fails.

    **An unbound ``request_refused`` is a failure rather than a pass.** A harness binding
    ``lambda name: None`` would report every declared refusal as *"did not raise"*, but only once a
    refusal existed to iterate; with none, the placeholder is invisible. Two ways to pass without
    testing anything is one too many.

    Args:
        h: The solver's binding.

    Returns:
        The number of declared refusals checked.

    Raises:
        AssertionError: A refusal is declared and no ``request_refused`` is bound, or a declared
            refusal did not raise.
    """
    refused = h.capabilities.refused
    if refused and h.request_refused is None:
        raise AssertionError(
            f"{h.name}: declares {len(refused)} refusal(s) and binds no "
            "request_refused, so declared == behaved cannot be checked at all"
        )
    for name, declared in refused.items():
        try:
            cast("Callable[[str], None]", h.request_refused)(name)
        except SolverRefusal as e:
            assert e.name == name and e.refusal == declared
        else:
            raise AssertionError(f"{h.name}: declared refusal {name} did not raise")
    return len(refused)


def check_obligations_total(capabilities: SolverCapabilities, census: dict) -> dict:
    """Link 3 of the chain, `capability -> model`: the direction `check_refusals` misses.

    ``check_refusals`` asserts *declared == behaved*: everything a solver says it refuses does
    refuse. It cannot assert the converse, that everything it did not refuse it actually performs,
    so a solver declaring ``refused={}`` (the FO head does) makes a claim about every option while
    the loop body never runs.

    This asserts the converse **against the case's own option census**, not against a config handed
    in: for every option the case sets that is supported and not refused,
    ``core.config.CONFIG_OBLIGATIONS`` either states its operations or does not yet.

    **The input is the case's, and that is the point.** ``census`` comes from
    ``core.config.option_census`` run on the case's own ``namelist.landice``. The config layer owns
    the classification tables (the same module owns ``Config`` and ``CONFIG_OBLIGATIONS``), so it
    produces the census and this consumes it.

    **``checked`` is the vacuity guard ``check_refusals`` lacks**, and it is returned rather than
    asserted here so the caller has to state the number it expected. A row that reads a zero and
    passes is the defect this exists for.

    **It runs per solver, and that is part of the coverage.** FO declares ``refused={}`` and MALI
    declares a non-empty set, so the two give different answers and a row run against one leaves the
    other's declaration unchecked: the same asymmetry this function exists to close in
    ``check_refusals``. The returned obligations are split into ``shared`` (served by
    ``conservation/`` / ``parameterizations/`` / ``forcing/`` / ``model.py`` / ``core/``: composed
    identically for every backend, so one check covers them all) and ``per_backend`` (served by
    ``solver/*/`` or ``runtime/``: the seam, where backends fail independently). The split is
    reported rather than assumed because an export one backend's head reads as global while it is
    rank-local is a defect the other backend does not have.

    Args:
        capabilities: The solver's declared capabilities.
        census: The case's option census, ``core.config.option_census``'s.

    Returns:
        The counts: the options checked, those with and without obligations, the refusals and the
        options they remove, and the obligations split into shared and per-backend.
    """
    from jaxmali.core.config import CONFIG_OBLIGATIONS

    refused = set(getattr(capabilities, "refused", {}) or {})
    # Shared vs per-backend, read off the obligation's own serving module: no schema change, because
    # the table already names it. An obligation served by `conservation/`, `parameterizations/` or
    # `forcing/` is composed identically for every backend, so one check covers them; one served by
    # `solver/*/` or `runtime/` is the seam's, and backends can fail it independently (an export
    # read as global while it is rank-local is one backend's defect). A single-backend sweep would
    # report such an option as wired.
    shared_prefixes = ("conservation/", "parameterizations/", "forcing/", "model.py", "core/")
    # Supported and value-constrained. Both are *chosen and not refused*, the reader's two
    # accepting states, and ranging over `supported` alone misses options whose obligations exist:
    # `config_thermal_solver` and `config_smb_source` are both `CONSTRAINED`. A gate that misses
    # the options its own defects came from cannot fail where it should.
    chosen = set(census["supported"]) | set(census["constrained"])
    # The subtraction is by `config_` option, not by capability name. `k not in refused` would
    # compare a `config_` name against capability names, disjoint vocabularies, so it would remove
    # nothing and *chosen, not refused* would mean *chosen*. `Refusal.options` is the shared key;
    # see its own docstring for why an empty tuple is the common and correct case.
    refused_options = {
        opt
        for r in getattr(capabilities, "refused", {}).values()
        for opt in getattr(r, "options", ())
    }
    checked = sorted(k for k in chosen if k not in refused_options)
    shared, per_backend = cast(
        "tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]", ([], [])
    )
    for opt in (k for k in checked if k in CONFIG_OBLIGATIONS):
        for _val, obs in CONFIG_OBLIGATIONS[opt].items():
            for operation, _cite, _callable, module in obs:
                row = (opt, module, operation[:60])
                (shared if module.startswith(shared_prefixes) else per_backend).append(row)
    return {
        "checked": len(checked),
        "options": checked,
        "with_obligations": sorted(k for k in checked if k in CONFIG_OBLIGATIONS),
        "without_obligations": sorted(k for k in checked if k not in CONFIG_OBLIGATIONS),
        "refused_and_declared": sorted(refused),
        # The two vocabularies, reported separately so their difference stays
        # visible: capability names above, the `config_` options they remove here.
        "refused_options": sorted(refused_options),
        "refused_options_in_case": sorted(refused_options & chosen),
        "obligations_shared": shared,
        "obligations_per_backend": per_backend,
    }


# The registry is the binding mechanism, and it is hand-maintained, which is how a proven property
# loses its binding when a backend arrives. `ALL_ROWS`, at the bottom of the module after the rows
# it names, is the list a binding runs: a row not added there runs nowhere.


def _check_order_independence(h: ConformanceHarness) -> dict:
    """A result at a given state must not depend on what ran before it.

    The property is a protocol property rather than a backend detail: a solver's entry points share
    a context, and every warm optimisation (a cached grid, a retained factorization, a memoised
    linearization) trades purity for speed against a key. If the key is wrong the result depends on
    history, which is the one thing a differentiable node may not do: `jax` will happily call the
    same node twice in an order the author never tried.

    Why this row lives here and not in a backend's own test file: a backend with several entry
    points and a retained (J, PC) breaks the property through a Jacobian key that vouches for "who
    last called adjoint_solve" instead of "what the matrix contains". A property proven for one
    backend loses its binding when a second arrives, so it belongs in the row set every binding
    runs, and the next backend inherits it.

    The interleaving is the instrument. A repeat call at one state cannot fail: the baseline is each
    entry called first, and every later comparison runs a prefix of other entries at a different
    state in between. Without the prefix this row is ``check_determinism`` again.

    The bound is the solver's own declared ``determinism_atol``, and that is not a widening: it is
    this file's "declared == behaved" discipline, and it keeps the row exactly as strict as the
    defect requires. FO declares **0.0**, so FO's row is bitwise. The toy declares 1e-8 because its
    warm seed is a declared impurity. A solver cannot dodge this row by loosening the constant: that
    constant is its published determinism guarantee and ``check_determinism`` reads the same field.

    Args:
        h: The solver's binding.

    Returns:
        The number of sequences run, the entries, and the depth.

    Raises:
        AssertionError: No ``entry_points`` are bound.
    """
    if h.entry_points is None:
        raise AssertionError(
            f"{h.name}: no entry_points bound, so the order-independence row cannot run. "
            "Bind it or state in the capability table why the solver has no shared context — "
            "silently skipping is how this property lost its binding the first time."
        )
    entries = h.entry_points()
    assert entries, f"{h.name}: entry_points bound but empty"

    baseline = {name: np.asarray(fn(0)).copy() for name, fn in sorted(entries.items())}
    prefixes: list[tuple[tuple[str, int], ...]] = [((name, 1),) for name in sorted(entries)]
    if h.order_depth >= 3:
        prefixes += [((a, 1), (b, 0)) for a in sorted(entries) for b in sorted(entries) if a != b]
    rows, failures = [], []
    for prefix in prefixes:
        for pname, pstate in prefix:
            entries[pname](pstate)
        for name, fn in sorted(entries.items()):
            got = np.asarray(fn(0))
            gap = float(np.abs(got - baseline[name]).max())
            atol = h.capabilities.output.determinism_atol
            tag = "->".join(f"{n}@{s}" for n, s in prefix) + f"->{name}@0"
            rows.append((tag, gap))
            if gap > atol:
                failures.append((tag, gap))
    print(
        f"\n{h.name} order independence: {len(rows)} sequences over {len(entries)} entries "
        f"({sorted(entries)}), depth {h.order_depth}; worst gap "
        f"{max(g for _, g in rows):.3e} vs declared atol "
        f"{h.capabilities.output.determinism_atol:.1e}"
    )
    assert not failures, (
        f"{h.name} is HISTORY-DEPENDENT on {len(failures)} of {len(rows)} sequences: "
        f"{failures[:6]}. A result at an unchanged state must be reproducible within the "
        f"solver's OWN declared determinism_atol "
        f"({h.capabilities.output.determinism_atol:.1e}) regardless of what ran before it. "
        "Every warm cache in the path needs a key that covers its WRITERS, not its reader's "
        "inputs — the defect had theta and u* both bitwise identical while the "
        "retained Jacobian belonged to another state."
    )
    return {"n_sequences": len(rows), "entries": sorted(entries), "depth": h.order_depth}


def check_derivative_modes_declared(h: ConformanceHarness) -> None:
    """Declared == available for derivative modes, both directions.

    A declaration is a preference until something fails on it. A mode claimed must be bound as an
    entry point; a mode not claimed must be refused rather than merely absent, because "absent" is
    indistinguishable from "forgotten" to a driver: a mode implemented with neither capability table
    changed is the case this catches.

    Args:
        h: The solver's binding.
    """
    modes = tuple(h.capabilities.derivative_modes)
    assert "reverse" in modes, f"{h.name}: every solver here has an adjoint; declare it"
    bound = set(h.entry_points().keys()) if h.entry_points else set()
    for mode, entry in (("forward", "tangent"), ("hvp", "hvp")):
        if mode in modes:
            assert entry in bound, (
                f"{h.name} declares derivative mode {mode!r} but binds no {entry!r} entry "
                "point — declared without being reachable is the shape rule 6 forbids"
            )
        else:
            assert entry not in bound, (
                f"{h.name} binds {entry!r} but does not declare mode {mode!r} — an "
                "undeclared capability cannot be discovered by a generic driver"
            )
            assert any("forward" in k or mode in k for k in h.capabilities.refused), (
                f"{h.name} offers neither mode {mode!r} nor a REFUSAL explaining why. "
                "Absent is indistinguishable from forgotten; state the ceiling."
            )


ALL_ROWS = (
    check_output_spec,
    check_determinism,
    check_adjoint_matches_fd,
    check_refusals,
    check_derivative_modes_declared,
    _check_order_independence,
)
