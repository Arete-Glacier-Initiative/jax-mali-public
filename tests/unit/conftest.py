"""The unit rows' conftest: pytest rewrites the asserts of the configuration's coverage checks.

The rows of `test_config` call the checks `config_coverage` beside it holds. Pytest rewrites the
asserts of test modules only, so the module is registered here, before any row imports it, and a
failing check reports its operands as a row's own assert does.
"""

import pytest

pytest.register_assert_rewrite("config_coverage")
