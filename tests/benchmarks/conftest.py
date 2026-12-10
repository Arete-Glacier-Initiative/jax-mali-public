"""The benchmarks' conftest: pytest rewrites the asserts of the vs-MALI check modules.

The rows of `test_vs_mali` call the checks the `vs_mali_*` modules beside it hold. Pytest rewrites
the asserts of test modules only, so these are registered here, before any row imports them, and a
failing check reports its operands as a row's own assert does.
"""

import pytest

pytest.register_assert_rewrite(
    "vs_mali_cold_start",
    "vs_mali_common",
    "vs_mali_fluxes",
    "vs_mali_global",
    "vs_mali_melt_law",
    "vs_mali_temperature",
    "vs_mali_thermal",
    "vs_mali_transport",
)
