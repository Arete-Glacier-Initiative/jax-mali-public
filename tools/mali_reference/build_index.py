#!/usr/bin/env python3
"""Build the index of a directory of reference bundles.

Reads ``<bundles-root>/*/manifest.json`` (written by ``harvest_bundle.py``) and writes one
``reference_index.json`` summarising every bundle: its COMPASS test path, status, notes, build and
file counts, which a loader or a reader skims to see what is covered.

Usage: build_index.py --bundles-root <dir> --out <file>
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    """Write the index."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundles-root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    root = Path(args.bundles_root)
    bundles = []
    for manifest_path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        files = manifest.get("files", [])
        bundles.append(
            {
                "bundle": manifest_path.parent.name,
                "test_path": manifest.get("test_path"),
                "status": manifest.get("status"),
                "notes": manifest.get("notes", ""),
                "container_image_digest": manifest.get("container_image_digest"),
                "albany_git_commit": manifest.get("albany_git_commit"),
                "mpas_li_git_commit": manifest.get("mpas_li_git_commit"),
                "compass_version": manifest.get("compass_version"),
                "n_files": len(files),
                "total_bytes": sum(f["bytes"] for f in files),
            }
        )

    index = {
        "n_bundles": len(bundles),
        "total_bytes": sum(b["total_bytes"] for b in bundles),
        "bundles": bundles,
    }
    Path(args.out).write_text(json.dumps(index, indent=2))
    print(f"indexed {len(bundles)} bundles -> {args.out}")


if __name__ == "__main__":
    main()
