#!/usr/bin/env python3
"""Harvest a COMPASS work directory into a reference bundle.

Copies the MALI inputs and outputs the model reads (grids, namelist, streams, deck, ``output.nc``,
``globalStats.nc``, logs) out of a COMPASS work directory into a bundle directory, keeping COMPASS's
step directories, so ``1proc_run/`` and ``4proc_run/`` or restart stages stay apart. COMPASS's own
bookkeeping and Albany's Exodus dumps are left.

Writes ``manifest.json`` with the build's provenance (container image digest, Albany and MALI
commits, COMPASS version; by default those ``settings.sh`` names), each file's sha256 and size, so a
bundle's contents are pinned and checkable wherever it is copied.

Usage:
    harvest_bundle.py --work-dir <dir> --test-path <path> --bundle-dir <dir> --status <status>
        [--notes <text>] [--container-digest <digest>] [--albany-commit <commit>]
        [--mpas-li-commit <commit>] [--compass-version <version>]
"""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

KEEP_BASENAMES = {
    "landice_grid.nc",
    "namelist.landice",
    "streams.landice",
    "albany_input.yaml",
    "output.nc",
    "globalStats.nc",
    # a doctored fixture's planted cells, which its gate reads from the bundle
    "doctoring.json",
}
KEEP_PREFIXES = ("log.albany.", "log.landice.", "graph.info.part.")
KEEP_SUFFIXES = (".log",)


def _should_keep(name: str) -> bool:
    """Tell whether a work directory's file goes into the bundle.

    Args:
        name: The file's name.

    Returns:
        Whether the bundle keeps it.
    """
    if name in KEEP_BASENAMES:
        return True
    if any(name.startswith(p) for p in KEEP_PREFIXES):
        return True
    if any(name.endswith(s) for s in KEEP_SUFFIXES):
        return True
    return False


def _sha256sum(path: Path) -> str:
    """Hash a file in 1 MiB chunks.

    Args:
        path: The file.

    Returns:
        Its sha256, in hex.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    """Harvest the work directory and write its manifest."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--test-path", required=True)
    ap.add_argument("--bundle-dir", required=True)
    ap.add_argument(
        "--status",
        required=True,
        choices=["pass", "fail", "mesh_only"],
        help="'mesh_only' = compass setup ran (mesh harvested) but compass run"
        " was intentionally skipped, e.g. the case needs more ranks than this"
        " instance has",
    )
    ap.add_argument("--notes", default="")
    # the provenance defaults to the build settings.sh names, which the calling script exports
    ap.add_argument("--container-digest", default=os.environ.get("MALI_REFERENCE_DIGEST", ""))
    ap.add_argument("--albany-commit", default=os.environ.get("MALI_REFERENCE_ALBANY_COMMIT", ""))
    ap.add_argument("--mpas-li-commit", default=os.environ.get("MALI_REFERENCE_MALI_COMMIT", ""))
    ap.add_argument(
        "--compass-version", default=os.environ.get("MALI_REFERENCE_COMPASS_VERSION", "")
    )
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    bundle_dir = Path(args.bundle_dir)
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True)

    files = []
    for src in sorted(work_dir.rglob("*")):
        if src.is_file() and _should_keep(src.name):
            rel = src.relative_to(work_dir)
            dst = bundle_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            files.append(
                {
                    "path": str(rel),
                    "bytes": src.stat().st_size,
                    "sha256": _sha256sum(src),
                }
            )

    manifest = {
        "test_path": args.test_path,
        "status": args.status,
        "notes": args.notes,
        "container_image_digest": args.container_digest,
        "albany_git_commit": args.albany_commit,
        "mpas_li_git_commit": args.mpas_li_commit,
        "compass_version": args.compass_version,
        # the recipe that rebuilds the build's container, with its pins, as settings.sh exports them
        "rebuild": {
            "recipe": os.environ.get("MALI_REFERENCE_RECIPE", ""),
            "pins": {
                name: os.environ.get(f"MALI_REFERENCE_PIN_{name}", "")
                for name in os.environ.get("MALI_REFERENCE_PINS", "").split()
            },
        },
        "files": files,
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"harvested {len(files)} files -> {bundle_dir}")


if __name__ == "__main__":
    main()
