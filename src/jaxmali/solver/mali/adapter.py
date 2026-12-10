"""MALI's output convention: the FO solver's interface velocities as the velocity node's outputs.

The forward postprocess has one home here: the file-edge subset, the midpoints of interface pairs,
the sigma-weighted depth average, and m/s to m/yr.
"""

import numpy as np

from jaxmali.core.constants import SECONDS_PER_YEAR
from jaxmali.mesh.io import edge_field_on_mesh

# Operation order: SECONDS_PER_YEAR is applied after the depth average, (mid @ f) * s, not to the
# layers first, (mid * s) @ f, which differs in the last ulp; u_layer itself does not depend on the
# order.


def forward_layer_velocities(
    u_file: np.ndarray, file_map: np.ndarray, fractions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each edge's layer velocities and their depth average, in m/yr.

    A layer's velocity is the midpoint of its two interfaces'. The depth average weights the layers
    by their sigma fractions, and SECONDS_PER_YEAR is applied after it (the one operation order).

    Args:
        u_file: The edge-normal velocity at each file edge and interface, in m/s.
        file_map: Each mesh edge's file index (`jaxmali.mesh.io.file_edge_map`).
        fractions: Each layer's fraction of the column.

    Returns:
        ``u_edge`` (E,), the depth average, and ``u_layer`` (E, L), the layer velocities.
    """
    u_iface = np.asarray(edge_field_on_mesh(u_file, file_map))
    u_layer_ms = 0.5 * (u_iface[:, :-1] + u_iface[:, 1:])
    u_edge = (u_layer_ms @ np.asarray(fractions)) * SECONDS_PER_YEAR
    return u_edge, u_layer_ms * SECONDS_PER_YEAR


def forward_edge_velocity(
    u_file: np.ndarray, file_map: np.ndarray, fractions: np.ndarray
) -> np.ndarray:
    """The velocity node's output: each edge's depth-averaged normal velocity, in m/yr.

    The first output of `forward_layer_velocities`, in its operation order ``(mid @ f) * s``.

    Args:
        u_file: The edge-normal velocity at each file edge and interface, in m/s.
        file_map: Each mesh edge's file index (`jaxmali.mesh.io.file_edge_map`).
        fractions: Each layer's fraction of the column.

    Returns:
        The depth-averaged velocity of each edge.
    """
    return forward_layer_velocities(u_file, file_map, fractions)[0]
