"""Comparison metrics vs MALI reference runs.

MALI is the gold standard. Two benchmark families (see `tests/benchmarks`):

* *velocity node fidelity*: the velocity node's output vs MALI's own velocity for the same state,
  which validates the boundary and the dofmap;
* *machinery check*: our continuity step driven by MALI's own output velocities vs MALI's thickness
  evolution, which isolates transport-scheme fidelity from the velocity solver.
"""

import numpy as np


def relative_error(ours: np.ndarray, reference: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Return the elementwise relative error, ``|ours - reference| / (|reference| + eps)``.

    Callers choose the tolerance to assert.

    Args:
        ours: The model's values.
        reference: MALI's values, the same shape as ``ours``.
        eps: A floor added to ``|reference|`` in the denominator.

    Returns:
        The relative error at each element.
    """
    ours = np.asarray(ours)
    reference = np.asarray(reference)
    return np.abs(ours - reference) / (np.abs(reference) + eps)
