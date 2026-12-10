#!/usr/bin/env python3
"""The settle constants of a quiet host, which the twin gate's ratchet reads.

A box is settled when no solver or test process is live (a 16-rank run, an `mpiexec`, a pytest
session) and its CPUs, sampled over 2 s from `/proc/stat`, are under `SETTLED_BUSY_PCT` busy;
`SETTLE_WAIT_S` bounds the wait.
"""

#: the settle test is measured CPU idleness, not the 1-minute load: the load is an exponentially
#: lagging average, which reads several units on a box whose CPUs are idle with nothing live, so a
#: wait on it waits out an average of an idle machine. A box is settled when nothing is live and the
#: CPUs, sampled over 2 s from `/proc/stat`, are under this fraction busy
SETTLED_BUSY_PCT = 1.0
#: a box that has just finished a run reads a 1-minute load of ~4 with nothing live, and
#: `exp(-t/60)` needs ~200 s to take 8 down to 0.3
SETTLE_WAIT_S = 300
