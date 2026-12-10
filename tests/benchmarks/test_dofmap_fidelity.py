"""P against MALI's own outputs: our edge interpolation must reproduce normalVelocity.

Data-gated (no solver): the smoke bundle ships MALI's startup solve, which contains
both the nodal velocities (uReconstructX/Y) and their edge projection (normalVelocity).
Wherever MALI's output is nonzero (= on the dynamic FEM mesh), P applied to the nodal
field must reproduce it; zero rows are the dynamic-mask edges the pullback masks.
"""

import os

import numpy as np
import pytest
import xarray as xr

from jaxmali.solver.mali import dofmap

pytestmark = pytest.mark.benchmark


def test_edge_interp_reproduces_mali_normal_velocity(smoke_bundle_dir: str) -> None:
    """The edge interpolation reproduces MALI's normalVelocity wherever MALI's is nonzero.

    Args:
        smoke_bundle_dir: The mali-smoke-test bundle's directory.
    """
    with xr.open_dataset(os.path.join(smoke_bundle_dir, "output.nc")) as ds:
        u_x = ds["uReconstructX"].isel(Time=0).values
        u_y = ds["uReconstructY"].isel(Time=0).values
        u_n = ds["normalVelocity"].isel(Time=0).values

    interp = dofmap.build_edge_interp(os.path.join(smoke_bundle_dir, "landice_grid.nc"))
    predicted = dofmap.apply_edge_interp(interp, u_x, u_y)

    active = (u_n != 0).any(axis=1)
    scale = np.abs(u_n[active]).max()
    assert np.abs(predicted[active] - u_n[active]).max() < 1e-12 * scale
