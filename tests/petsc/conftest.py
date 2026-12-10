"""PETSc backend tier.

The FD harness these rows reuse, ``fd_refined``, lives in
``tests/gradient/fd_harness.py``. Test directories are not packages, so pytest puts only a test
file's own directory on ``sys.path``, and reuse across directories needs this one insertion. Reusing
the harness beats copying it: the insertion is the cheap price of keeping one definition.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gradient"))
