"""Write petsc4py's type stubs from the sdist uv.lock pins, where petsc4py itself is not installed.

    python .github/petsc4py_stubs.py <directory>

CI installs the project without petsc4py, which builds against a PETSc the README's install builds
first. The sdist carries the stubs a built petsc4py installs: its ``*.pyi`` files at every depth,
``py.typed``, and ``typing.py``, the module of type aliases the stubs import. This script downloads
the sdist uv.lock names, checks it against the lock's hash, and writes those files under
``<directory>/petsc4py`` at their paths in the package. With ``<directory>`` on ``MYPYPATH``, mypy
reads the same petsc4py types as where petsc4py is installed.
"""

import hashlib
import io
import pathlib
import sys
import tarfile
import tomllib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _locked_sdist() -> tuple[str, str]:
    """Return the url and sha256 of the petsc4py sdist uv.lock pins.

    Returns:
        The sdist's url and its hex sha256.
    """
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    (package,) = [p for p in lock["package"] if p["name"] == "petsc4py"]
    algorithm, digest = package["sdist"]["hash"].split(":")
    assert algorithm == "sha256", algorithm
    return package["sdist"]["url"], digest


def main() -> None:
    """Write the stubs under the directory the command line names."""
    out = pathlib.Path(sys.argv[1]) / "petsc4py"
    url, digest = _locked_sdist()
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    got = hashlib.sha256(data).hexdigest()
    if got != digest:
        sys.exit(f"{url}: sha256 {got}, uv.lock holds {digest}")
    written = []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as sdist:
        for member in sdist.getmembers():
            parts = pathlib.PurePosixPath(member.name).parts
            if not (member.isfile() and parts[1:3] == ("src", "petsc4py") and len(parts) > 3):
                continue
            rel = pathlib.PurePosixPath(*parts[3:])
            if rel.suffix == ".pyi" or str(rel) in {"py.typed", "typing.py"}:
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                (out / rel).write_bytes(sdist.extractfile(member).read())
                written.append(str(rel))
    if not {"py.typed", "PETSc.pyi", "typing.py"} <= set(written):
        sys.exit(f"{url}: no petsc4py stubs found ({written})")
    print(f"{out}: {', '.join(sorted(written))}")


if __name__ == "__main__":
    main()
