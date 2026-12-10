"""Unit rows for the forcing family: the provider's start guard.

The endpoint premise is a guard that fires, not prose.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from jaxmali.forcing.smb import piecewise_constant_smb


def test_series_provider_start_guard_fires_and_passes() -> None:
    """The provider refuses a start before its first epoch and serves one at it.

    The seam where ISMIP6's hold-first convention and MALI's init-read hold meet: they agree iff t0
    >= times[0], so the provider refuses a run start before the first epoch instead of silently
    diverging.
    """
    times = jnp.asarray([1950.5, 1951.5, 1952.5])
    values = jnp.asarray(np.arange(9, dtype=float).reshape(3, 3))
    with pytest.raises(ValueError, match="precedes the first forcing epoch"):
        piecewise_constant_smb(times, values, t0=1940.0)
    fn = piecewise_constant_smb(times, values, t0=1950.5)
    np.testing.assert_array_equal(np.asarray(fn(1951.9)), np.asarray(values[1]))
