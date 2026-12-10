"""A bank's capture: hash, named leaves, emit, diff and chain, and the reader of a MALI bank.

A capture (`capture_mali_bank.py`) returns a nested ``dict`` whose leaves are digests or small
values, and the names are the localisation. It is emitted as deterministic JSON (``sort_keys``),
diffed to the leaf (:func:`_diff_leaves`), and chained to its committed bank (:func:`capture`):

    no bank yet          -> emit, and say it is a first capture
    bank matches         -> emit, ``CHAINED``
    bank differs, silent -> refuse, print the differing leaves, exit 1
    bank differs, --because "<reason>" -> emit, re-banked with the reason recorded
    ... and --leaves <a,b>  -> only those moved leaves re-banked; every other leaf
                               kept as banked, and printed while it still differs

A moved digest is either a defect the capture caught or an intended change, and the refusal keeps
the two apart: ``--because`` writes its reason into the bank beside the digest. A capture is a
standalone script, run as a subprocess, never imported by a row.
"""

import hashlib
import json
import os
import pathlib
import sys
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, cast

import numpy as np

if TYPE_CHECKING:
    from importlib.abc import Loader
    from importlib.machinery import ModuleSpec
    from typing import Any

#: Where a harness's committed digest lives. One directory, one file per
#: harness, so "what is the bank" needs no argument and cannot be pointed
#: somewhere convenient.
BANK = pathlib.Path(__file__).resolve().parent / "banked"


# ---- 1. Hash ---------------------------------------------------------------
def _sha_bytes(b: bytes) -> str:
    """The sha256 digest of raw bytes.

    Args:
        b: The bytes.

    Returns:
        The digest's hexadecimal string.
    """
    return hashlib.sha256(b).hexdigest()


def _sha_shaped(v: np.ndarray) -> str:
    """Dtype + shape + digest, for arrays whose shape is part of the claim.

    A padded build and a culled one differ in shape before they differ in content, and a bare
    content hash would report "differs" without saying that is why.

    Args:
        v: The array.

    Returns:
        ``<dtype>:<shape>:<digest>``, the digest cut to 32 hexadecimal digits.
    """
    a = np.ascontiguousarray(np.asarray(v))
    return f"{a.dtype.str}:{a.shape}:{hashlib.sha256(a.tobytes()).hexdigest()[:32]}"


# ---- 2/4. Leaves and the diff ---------------------------------------------
#: the characters of a refusal's first line that a capture keeps
MESSAGE_CHARS = 300
#: written after a message a capture cut, in memory only, so a comparison knows it was cut
CUT = " <cut>"


def _marked_cut(obj: object) -> object:
    """``obj`` with `CUT` after every message a capture cut.

    A string whose text after its first ``": "`` (the refusal's type) is `MESSAGE_CHARS` long.
    Marked before relocation, since a root of another length moves where the cut falls in the
    relocated text.

    Args:
        obj: A capture's nested dict or list, or a leaf.

    Returns:
        ``obj``, each cut message marked.
    """
    if isinstance(obj, dict):
        return {k: _marked_cut(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_marked_cut(v) for v in obj]
    if isinstance(obj, str) and len(obj.partition(": ")[2]) == MESSAGE_CHARS:
        return obj + CUT
    return obj


def _agree(x: object, y: object) -> bool:
    """Two leaves agree.

    Equal, or a cut message whose text begins the other side's, which is the whole message or a cut
    of it.

    Args:
        x: One side's leaf.
        y: The other side's leaf.

    Returns:
        True when they agree.
    """
    if x == y:
        return True
    if not (isinstance(x, str) and isinstance(y, str)):
        return False
    cx, cy = x.endswith(CUT), y.endswith(CUT)
    x0, y0 = (x[: -len(CUT)] if cx else x), (y[: -len(CUT)] if cy else y)
    return (cx and y0.startswith(x0)) or (cy and x0.startswith(y0))


def _walk_leaves(obj: object, path: str = "") -> Iterator[tuple[str, object]]:
    """(path, value) for every leaf of a nested dict/list.

    Args:
        obj: A nested dict or list, or a leaf.
        path: The path of ``obj`` in the whole tree; the root's is ``""``.

    Yields:
        ``(path, value)`` for each leaf, a dict's keys in sorted order.
    """
    if isinstance(obj, dict):
        for k in sorted(obj):
            yield from _walk_leaves(obj[k], f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


def _diff_leaves(a: object, b: object) -> list:
    """Differing leaves as (path, base, cand).

    Absent on one side is a difference, not a skip: a harness that stopped emitting an arm has lost
    coverage, and reporting only shared keys would hide exactly that.

    Args:
        a: The base's nested leaves.
        b: The candidate's nested leaves.

    Returns:
        The differing leaves, in path order; an absent side reads ``<absent>``.
    """
    la, lb = dict(_walk_leaves(a)), dict(_walk_leaves(b))
    return [
        (p, la.get(p, "<absent>"), lb.get(p, "<absent>"))
        for p in sorted(set(la) | set(lb))
        if not _agree(la.get(p, "<absent>"), lb.get(p, "<absent>"))
    ]


def _n_leaves(obj: object) -> int:
    """The number of leaves of a nested dict or list, as :func:`_walk_leaves` walks.

    Args:
        obj: A nested dict or list, or a leaf.

    Returns:
        The count.
    """
    return sum(1 for _ in _walk_leaves(obj))


# ---- 3. Emit ---------------------------------------------------------------
def _emit(path: str | pathlib.Path, data: object) -> None:
    """Write data as deterministic JSON, keys sorted, making the file's directory.

    Args:
        path: The file.
        data: The data, as ``json`` serialises it.
    """
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        json.dump(data, fh, indent=1, sort_keys=True)


def load(path: str | pathlib.Path) -> dict:
    """Read a JSON file: a bank, or a harness's emitted leaves.

    Args:
        path: The file.

    Returns:
        The data it holds.
    """
    with open(path) as fh:
        return json.load(fh)


def _compare_files(a_path: str, b_path: str) -> int:
    """The `--compare A B` half every harness had.

    Prints the differing leaf paths, not a verdict.

    Args:
        a_path: The base's JSON file.
        b_path: The candidate's JSON file.

    Returns:
        0 when every leaf agrees, 1 when any differs.
    """
    diffs = _diff_leaves(load(a_path), load(b_path))
    total = _n_leaves(load(a_path))
    if not diffs:
        print(f"IDENTICAL: {total} leaves match")
        return 0
    print(f"DIFFERS: {len(diffs)} of {total} leaves")
    for p, x, y in diffs[:60]:
        print(f"  {p}\n    base {x}\n    cand {y}")
    return 1


# ---- 5. Chain --------------------------------------------------------------
def _tree_state() -> str:
    """One digest over the files the root conftest's `reachability_tree_hashes` tracks, or ``""``.

    "The digest did not move" proves motion for a change only if the capture happened after that
    change. Without a record of which tree was hashed, a bank captured a week ago and a bank
    captured a minute ago are indistinguishable, and citing the stale one writes a stale number into
    a document.

    The key is the conftest's own definition of "the tree", loaded by path, rather than a second
    one. Core's conftest defines none, so this returns ``""``; the core capture records its
    provenance in its own stamp (HEAD, HEAD's src tree, and whether the tree is dirty). A key that
    cannot be computed returns ``""`` and the stamp is then simply absent -- it never falls back to
    a nearest match.

    Returns:
        The digest, or ``""`` when the conftest defines no tree or it cannot be computed.
    """
    import hashlib
    import importlib.util

    root = pathlib.Path(__file__).resolve().parents[2]
    try:
        spec = importlib.util.spec_from_file_location("_ct_tree", root / "tests" / "conftest.py")
        mod = importlib.util.module_from_spec(cast("ModuleSpec", spec))
        cast("Loader", cast("ModuleSpec", spec).loader).exec_module(mod)
        hashes = mod.reachability_tree_hashes(str(root))
    except Exception:
        return ""
    # Prose and banks are excluded. Nothing a harness hashes can move when a paragraph does, and
    # keying on prose would stale every stamp on every commit, so the mechanism would be correct and
    # never usable. A bank is a capture's output: writing one changes the tree it was just stamped
    # with, so keyed on banks no chained digest could ever be cited.
    data = tuple(r + "/" for r in getattr(mod, "REACH_DATA_ROOTS", ()))
    code = {
        k: v
        for k, v in hashes.items()
        if not k.endswith(".md") and not (data and k.startswith(data))
    }
    if not code:
        return ""
    h = hashlib.sha256()
    for path in sorted(code):
        h.update(path.encode())
        h.update(code[path].encode())
    return h.hexdigest()


def because(argv: list[str]) -> "str | None":
    """The reason ``--because`` declares in an argument list.

    Args:
        argv: The argument list.

    Returns:
        The reason, or None when ``--because`` is absent.
    """
    for i, a in enumerate(argv):
        if a == "--because" and i + 1 < len(argv):
            return argv[i + 1]
    return None


def _named_leaves(argv: list[str]) -> "set[str] | None":
    """``--leaves a,b,...``: the leaf paths a re-bank replaces (``_diff_leaves``' spelling).

    Args:
        argv: The argument list.

    Returns:
        The named leaf paths, or None when ``--leaves`` is absent.
    """
    for i, a in enumerate(argv):
        if a == "--leaves" and i + 1 < len(argv):
            return {p for p in argv[i + 1].split(",") if p}
    return None


def _select_leaves(prior: object, cand: object, named: set[str], path: str = "") -> object:
    """``cand`` at the ``named`` leaf paths and ``prior`` everywhere else.

    Walked as :func:`_walk_leaves` walks: a subtree on one side only is kept from ``prior``
    unless a named path lies inside it.

    Args:
        prior: The banked nested leaves.
        cand: The capture's nested leaves.
        named: The leaf paths the re-bank replaces, in :func:`_diff_leaves`' spelling.
        path: The path of ``prior`` and ``cand`` in the whole tree; the root's is ``""``.

    Returns:
        The selected nested leaves.
    """

    def inside(q: str) -> bool:
        return any(p == q or p.startswith(q + ".") or p.startswith(q + "[") for p in named)

    if isinstance(prior, dict) and isinstance(cand, dict):
        out = {}
        for k in sorted(set(prior) | set(cand)):
            q = f"{path}.{k}" if path else str(k)
            if k not in cand:
                if not inside(q):
                    out[k] = prior[k]
            elif k not in prior:
                if inside(q):
                    out[k] = cand[k]
            else:
                out[k] = _select_leaves(prior[k], cand[k], named, q)
        return out
    if isinstance(prior, list) and isinstance(cand, list) and len(prior) == len(cand):
        return [
            _select_leaves(x, y, named, f"{path}[{i}]") for i, (x, y) in enumerate(zip(prior, cand))
        ]
    return cand if inside(path) else prior


def capture(
    name: str,
    collect: Callable[[], dict],
    argv: list[str] | None = None,
    out_path: str | pathlib.Path | None = None,
) -> int:
    """Run a harness's ``collect()`` and chain it against its committed digest.

    ``collect`` returns the nested dict of named leaves. Everything else — the bank, the comparison,
    the refusal, the re-bank — is this function's, so a harness cannot forget the discipline by
    omitting a step.

    Returns 0 when the digest is chained (or is a first capture), 1 when it moved and nothing
    declared why.

    **A gate run verifies; it never writes the bank.** ``tree_state`` is provenance — the tree a
    banked digest was captured at — so it is written by a deliberate capture, whose file is then
    committed, and by nothing else. A gating row sets ``JAXMALI_CHAIN_GATE=1``: it compares,
    prints the same outcome words and exits the same way, and leaves the bank byte-identical. A
    gate run that wrote the bank would re-stamp it on every run and leave the tree it was judged on
    dirty, and the moved stamp would ride the next commit. The refusal on a moved digest does not
    cover it: ``tree_state`` is not a digest. A gate cannot re-bank either — ``--because`` is a
    declared capture, never a gate's outcome.

    Args:
        name: The harness's name, which names its bank under `BANK`.
        collect: Returns the nested dict of named leaves.
        argv: The argument list; ``sys.argv`` when None.
        out_path: Where a copy of the leaves is written, or None for no copy.

    Returns:
        0 when the digest chains or is banked, 1 when the capture refuses it.
    """
    argv = list(sys.argv if argv is None else argv)
    if len(argv) >= 4 and argv[1] == "--compare":
        return _compare_files(argv[2], argv[3])

    data = collect()
    banked = BANK / f"{name}.json"
    reason = because(argv)
    gate = os.environ.get("JAXMALI_CHAIN_GATE", "") == "1"

    if gate:
        return _verify_against_the_bank(banked, data, name, out_path)
    return _chain_against_the_bank(argv, (name, banked), data, out_path, reason)


def _verify_against_the_bank(
    banked: pathlib.Path, data: dict, name: str, out_path: str | pathlib.Path | None
) -> int:
    """A gate run's capture: compare the leaves with the bank, and write nothing to it.

    Args:
        banked: The harness's bank file.
        data: The capture's named leaves.
        name: The harness's name.
        out_path: Where a copy of the leaves is written, or None for no copy.

    Returns:
        0 when nothing is banked or the bank reproduces, 1 when the digest moved.
    """
    if out_path:
        _emit(out_path, data)
    if not banked.exists():
        print(f"FIRST CAPTURE {name} (gate mode: nothing banked, nothing written)")
        return 0
    prior = load(banked)
    diffs = _diff_leaves(prior.get("leaves", prior), data)
    if not diffs:
        print(f"CHAINED {name}: {_n_leaves(data)} leaves reproduce {banked.name} exactly")
        print("  gate mode: the bank is not written — its tree_state records a CAPTURE")
        return 0
    _print_the_gate_refusal(data, diffs, name)
    return 1


def _chain_against_the_bank(
    argv: list[str],
    bank: tuple[str, pathlib.Path],
    data: dict,
    out_path: str | pathlib.Path | None,
    reason: str | None,
) -> int:
    """A capture's chain: bank, stamp, refuse or re-bank its leaves against the bank.

    A first capture is banked, a reproduced one stamped, an undeclared move refused and a
    declared one re-banked.

    Args:
        argv: The argument list, which may name the leaves a re-bank replaces.
        bank: ``(name, banked)``, the harness's name and its bank file.
        data: The capture's named leaves.
        out_path: Where a copy of the leaves is written, or None for no copy.
        reason: The re-bank's declared reason, or None.

    Returns:
        0 when the digest chains, is banked or is re-banked, 1 when the capture refuses it.
    """
    name, banked = bank
    if not banked.exists():
        _emit(
            banked,
            {
                "leaves": data,
                "chained_from": None,
                "because": reason,
                "tree_state": _tree_state(),
            },
        )
        _emit_the_copy_and_print_the_first_capture(banked, data, name, out_path)
        return 0

    prior = load(banked)
    diffs = _diff_against_the_bank_and_emit_the_copy(data, out_path, prior)

    if not diffs:
        # A chained digest proves motion only with the tree it was taken at. Stamp it, so a
        # capture taken after a change can be told from one taken last week.
        _stamp_the_chained_bank(banked, data, name, prior)
        return 0

    if reason is None:
        print(f"DIGEST MOVED — {name}: {len(diffs)} of {_n_leaves(data)} leaves differ")
        _print_the_moved_leaves_and_the_refusal(diffs)
        return 1

    # A re-bank names what its code replaced: with `--leaves`, only those paths take the capture's
    # value and every other leaf keeps its banked one, so a leaf another change moved is never
    # banked under this reason. Each named path must be one that moved. While an unnamed leaf still
    # differs the bank reproduces at no tree, so it carries no `tree_state`.
    named = _named_leaves(argv)
    leaves, residual = data, []
    if named is not None:
        moved = {p for p, _, _ in diffs}
        idle = sorted(named - moved)
        if idle:
            print(f"REFUSED. --leaves names {idle}, which did not move: a re-bank names what moved")
            return 1
        leaves = cast("dict", _select_leaves(prior.get("leaves", prior), data, named))
        residual = [d for d in diffs if d[0] not in named]
    _emit(
        banked,
        {
            "leaves": leaves,
            "chained_from": prior.get("leaves", prior),
            "because": reason,
            "tree_state": "" if residual else _tree_state(),
        },
    )
    _print_the_rebank_and_its_residual(diffs, name, reason, residual)
    return 0


def _print_the_gate_refusal(data: dict, diffs: list, name: str) -> None:
    """Print a gate run's moved digest, its first 40 differing leaves and the refusal.

    Args:
        data: The capture's named leaves.
        diffs: The differing leaves as ``(path, banked, now)``.
        name: The harness's bank name.
    """
    print(f"DIGEST MOVED — {name}: {len(diffs)} of {_n_leaves(data)} leaves differ")
    for p, x, y in diffs[:40]:
        print(f"  {p}\n    banked {x}\n    now    {y}")
    print("\nREFUSED (gate mode). A gate verifies; re-banking is a declared capture.")


def _emit_the_copy_and_print_the_first_capture(
    banked: pathlib.Path, data: dict, name: str, out_path: str | pathlib.Path | None
) -> None:
    """Write the leaves' copy and print a first capture, which is chained to nothing.

    Args:
        banked: The bank's file.
        data: The capture's named leaves.
        name: The harness's bank name.
        out_path: Where the leaves' copy goes, or None.
    """
    if out_path:
        _emit(out_path, data)
    print(f"FIRST CAPTURE {name}: {_n_leaves(data)} leaves -> {banked}")
    print("  chained to NOTHING — this digest has no predecessor and proves no motion")


def _diff_against_the_bank_and_emit_the_copy(
    data: dict, out_path: str | pathlib.Path | None, prior: dict
) -> "list[Any]":
    """The leaves that differ from the banked ones, after writing the leaves' copy.

    Args:
        data: The capture's named leaves.
        out_path: Where the leaves' copy goes, or None.
        prior: The banked manifest.

    Returns:
        ``diffs``.
    """
    diffs = _diff_leaves(prior.get("leaves", prior), data)
    if out_path:
        _emit(out_path, data)
    return diffs


def _stamp_the_chained_bank(banked: pathlib.Path, data: dict, name: str, prior: dict) -> None:
    """Re-write a chained bank stamped with its tree state, and print that it chained.

    Args:
        banked: The bank's file.
        data: The capture's named leaves.
        name: The harness's bank name.
        prior: The banked manifest, whose chain and reason are kept.
    """
    state = _tree_state()
    _emit(
        banked,
        {
            "leaves": data,
            "chained_from": prior.get("chained_from"),
            "because": prior.get("because"),
            "tree_state": state,
        },
    )
    print(f"CHAINED {name}: {_n_leaves(data)} leaves reproduce {banked.name} exactly")
    if state:
        print(f"  tree_state {state[:12]} ")


def _print_the_moved_leaves_and_the_refusal(diffs: list) -> None:
    """Print the first 40 moved leaves and the refusal that asks for a declared reason.

    Args:
        diffs: The differing leaves as ``(path, banked, now)``.
    """
    for p, x, y in diffs[:40]:
        print(f"  {p}\n    banked {x}\n    now    {y}")
    print(
        "\nREFUSED. A digest that moved is either a defect this harness just caught "
        "or a change someone intended, and those must not look alike. Fix it, or "
        'RE-BANK with the reason:\n    --because "<what moved and why>"'
    )


def _print_the_rebank_and_its_residual(diffs: list, name: str, reason: str, residual: list) -> None:
    """Print the re-bank's moved count and reason, and each unnamed leaf that still differs.

    Args:
        diffs: The differing leaves as ``(path, banked, now)``.
        name: The harness's bank name.
        reason: The reason ``--because`` declares.
        residual: The moved leaves ``--leaves`` did not name.
    """
    print(f"RE-BANKED {name}: {len(diffs) - len(residual)} leaves moved — {reason}")
    for p, x, y in residual:
        print(f"  NOT RE-BANKED (not named; still differs): {p}\n    banked {x}\n    now    {y}")


# ---- 6. Banks of MALI'S results ----------------------------------------------
#: The time every member of a bank's ``.npz`` carries, so the same arrays write the same bytes.
ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def array_leaves(arrays: "dict[str, np.ndarray]") -> "dict[str, str]":
    """Each array's leaf: its dtype, shape and digest (`_sha_shaped`).

    Args:
        arrays: The arrays by name.

    Returns:
        The leaves by name.
    """
    return {name: _sha_shaped(arrays[name]) for name in sorted(arrays)}


def write_arrays(path: "str | pathlib.Path", arrays: "dict[str, np.ndarray]") -> None:
    """Write arrays as an ``.npz`` whose bytes depend on the arrays alone.

    Members in name order, each at `ZIP_TIME`, compressed.

    Args:
        path: The file.
        arrays: The arrays by name.
    """
    import io
    import zipfile

    with zipfile.ZipFile(path, "w") as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, buf.getvalue())


def read_mali_bank(
    name: str, bank_dir: "pathlib.Path | None" = None
) -> "tuple[dict, dict[str, np.ndarray]]":
    """A bank of MALI's results.

    Its leaves (``<name>.json``) and its arrays (``<name>.npz``), each array held to its leaf.

    Args:
        name: The bank, ``mali_<mechanism>``.
        bank_dir: The directory holding it; `BANK` when None.

    Returns:
        The leaves, and the arrays by name.

    Raises:
        ValueError: An array is not the one its leaf names, or is missing or extra.
    """
    where = BANK if bank_dir is None else pathlib.Path(bank_dir)
    leaves = load(where / f"{name}.json")["leaves"]
    with np.load(where / f"{name}.npz", allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    moved = _diff_leaves(leaves["arrays"], array_leaves(arrays))
    if moved:
        raise ValueError(f"{name}.npz is not the bank its leaves name: {moved[:5]}")
    return leaves, arrays
