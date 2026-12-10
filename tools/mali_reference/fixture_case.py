"""The steps the fixture scripts share: copy a case, patch it, read its cells, record a planting.

A fixture script copies a staged case, patches its namelist and output stream, plants a feature in
its grid's initial state, and writes the planted cells to ``doctoring.json`` in the case, where the
gates read them.
"""

import dataclasses
import json
import re
import shutil
from typing import TYPE_CHECKING, cast

import netCDF4
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable
    from re import Match

#: what a copied case leaves behind: the source run's logs, outputs and partitions
COPY_SKIPPED = ("log.*", "output*.nc", "*.part.*", "globalStats.nc")


def copy_case(src: str, dest: str, skipped: tuple[str, ...] = COPY_SKIPPED) -> None:
    """Copy a case directory over ``dest``, without the source run's own outputs.

    Args:
        src: The case directory copied.
        dest: The copy, replaced when it exists.
        skipped: Glob patterns of the files left behind.
    """
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns(*skipped))


def patch_namelist(case: str, patches: dict[str, str]) -> None:
    """Set each option of the case's ``namelist.landice``, which must name it once.

    Args:
        case: The case directory.
        patches: Each option's new value, as the namelist spells it.

    Raises:
        SystemExit: When an option is not named exactly once.
    """
    with open(f"{case}/namelist.landice", encoding="utf-8") as f:
        text = f.read()
    for key, val in patches.items():
        text, n = re.subn(rf"{key} = .*", f"{key} = {val}", text)
        if n != 1:
            raise SystemExit(f"namelist patch failed for {key} (matched {n})")
    with open(f"{case}/namelist.landice", "w", encoding="utf-8") as f:
        f.write(text)


def patch_output_stream(case: str, interval: str, variables: tuple[str, ...] = ()) -> None:
    """Set the output stream's interval and add the variables it does not write yet.

    Args:
        case: The case directory.
        interval: The output interval, as MALI's streams spell one.
        variables: Fields the stream must write; those it names already are left.

    Raises:
        SystemExit: When the case has no output stream with an interval.
    """
    with open(f"{case}/streams.landice", encoding="utf-8") as f:
        streams = f.read()
    patched, n = re.subn(
        r'(<stream name="output"[^>]*?output_interval=")[^"]+(")',
        rf"\g<1>{interval}\g<2>",
        streams,
        flags=re.S,
    )
    if n != 1:
        raise SystemExit(f"streams output_interval patch failed (matched {n})")
    if variables:
        m = re.search(r'<stream name="output".*?>(.*?)</stream>', patched, flags=re.S)
        body = cast("Match[str]", m).group(1)
        add = "".join(f'    <var name="{v}"/>\n' for v in variables if f'name="{v}"' not in body)
        patched = (
            patched[: cast("Match[str]", m).end(1)] + add + patched[cast("Match[str]", m).end(1) :]
        )
    with open(f"{case}/streams.landice", "w", encoding="utf-8") as f:
        f.write(patched)


@dataclasses.dataclass(frozen=True)
class Cells:
    """A grid's cells at its first time: thickness, bed, centres and adjacency.

    Attributes:
        thickness: Ice thickness (m).
        bed: Bed elevation (m).
        x: Cell-centre x (m).
        y: Cell-centre y (m).
        cells_on_cell: MPAS's ``cellsOnCell``, 1-based, 0 where a neighbour is missing.
        edges_on_cell: MPAS's ``nEdgesOnCell``.
    """

    thickness: np.ndarray
    bed: np.ndarray
    x: np.ndarray
    y: np.ndarray
    cells_on_cell: np.ndarray
    edges_on_cell: np.ndarray

    @property
    def count(self) -> int:
        """The number of cells."""
        return int(self.thickness.size)

    def neighbours(self, cell: int) -> list[int]:
        """List a cell's neighbours, 0-based.

        Args:
            cell: The cell, 0-based.

        Returns:
            Its neighbours in MPAS's order, the missing ones dropped.
        """
        row = self.cells_on_cell[cell]
        return [int(row[j] - 1) for j in range(self.edges_on_cell[cell]) if row[j] > 0]

    def interior(self) -> np.ndarray:
        """Mark the cells with every neighbour present.

        Returns:
            A boolean per cell.
        """
        return np.array(
            [len(self.neighbours(i)) == self.edges_on_cell[i] for i in range(self.count)]
        )

    def rings(self, center: int, depth: int) -> list[list[int]]:
        """List the rings of cells around a centre, nearest first.

        Args:
            center: The centre cell, 0-based.
            depth: How many rings.

        Returns:
            Each ring's cells, sorted.
        """
        seen, front, out = {center}, {center}, []
        for _ in range(depth):
            nxt = {m for c in front for m in self.neighbours(c) if m not in seen}
            seen |= nxt
            out.append(sorted(nxt))
            front = nxt
        return out


def shelf_centre(cells: Cells, floating: np.ndarray, depth: int) -> int:
    """Choose a planted feature's centre on the floating shelf.

    The centre is the floating interior cell nearest (560 km, 40 km) whose rings are all floating
    and interior.

    Args:
        cells: The grid's cells.
        floating: Whether each cell is floating ice.
        depth: How many rings around the centre must be floating and interior.

    Returns:
        The centre cell, 0-based.

    Raises:
        SystemExit: When no cell has such rings.
    """
    interior = cells.interior()
    best, best_score = None, None
    for c in (i for i in range(cells.count) if floating[i] and interior[i]):
        if not all(floating[q] and interior[q] for ring in cells.rings(c, depth) for q in ring):
            continue
        score = abs(cells.x[c] - 560e3) + abs(cells.y[c] - 40e3)
        if best is None or score < best_score:
            best, best_score = c, score
    if best is None:
        raise SystemExit(f"no floating interior cell with {depth} floating interior rings")
    return int(best)


def _first_time(var: netCDF4.Variable) -> np.ndarray:
    """Read a cell field at the first time, or the field itself when it has no time.

    Args:
        var: A field on cells, with or without a leading time.

    Returns:
        Its values, masked ones as 0.
    """
    return np.asarray(var[0, :].filled(0.0) if var.ndim == 2 else var[:].filled(0.0))


def set_cell(var: netCDF4.Variable, cell: int, value: float) -> None:
    """Set one cell of a field at the first time, or of the field itself when it has no time.

    Args:
        var: A field on cells, with or without a leading time.
        cell: The cell, 0-based.
        value: Its new value.
    """
    if var.ndim == 2:
        var[0, cell] = value
    else:
        var[cell] = value


def read_cells(ds: netCDF4.Dataset) -> Cells:
    """Read a grid's cells.

    Args:
        ds: The case's open ``landice_grid.nc``.

    Returns:
        Its cells at the first time.
    """
    return Cells(
        thickness=np.asarray(ds["thickness"][0, :].filled(0.0)),
        bed=_first_time(ds["bedTopography"]),
        x=ds["xCell"][:].filled(0.0),
        y=ds["yCell"][:].filled(0.0),
        cells_on_cell=ds["cellsOnCell"][:].filled(0),
        edges_on_cell=ds["nEdgesOnCell"][:].filled(0),
    )


def write_doctoring(case: str, doc: dict) -> None:
    """Write the planted cells to the case's ``doctoring.json``.

    Args:
        case: The case directory.
        doc: The planting's record.
    """
    with open(f"{case}/doctoring.json", "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)


def doctor_case(
    src: str,
    dest: str,
    patches: dict[str, str],
    output_vars: tuple[str, ...],
    plant: "Callable[[netCDF4.Dataset], dict]",
) -> dict:
    """Copy a source case, patch it to write every step, and plant a feature in its grid.

    The namelist takes ``patches``, the output stream writes ``output_vars`` at every step, and
    ``plant`` doctors the grid's initial state in place; what it planted is written beside the
    case (`write_doctoring`).

    Args:
        src: The source case.
        dest: The doctored case's directory.
        patches: The namelist options to set.
        output_vars: The fields the output stream writes.
        plant: Plants the feature in the open grid and returns what it planted.

    Returns:
        What ``plant`` planted.
    """
    copy_case(src, dest)
    patch_namelist(dest, patches)
    patch_output_stream(dest, "0001-00-00_00:00:00", output_vars)
    with netCDF4.Dataset(f"{dest}/landice_grid.nc", "a") as ds:
        doc = plant(ds)
    write_doctoring(dest, doc)
    return doc
