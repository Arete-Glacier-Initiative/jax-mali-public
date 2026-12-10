"""MPAS's clock arithmetic, `core.calendar`.

The 'gregorian' calendar against an independent oracle, Python's proleptic Gregorian `datetime`, and
the month alarm's grid.
"""

import datetime

import numpy as np
import pytest

from jaxmali.core import calendar


def test_gregorian_stamps_are_pythons_proleptic_gregorian_days_and_noleap_is_unchanged() -> None:
    """Gregorian stamps count Python's proleptic Gregorian days, and 'noleap' is unchanged.

    Every stamp of a sweep over 1600-2400 (leap centuries and not) against
    `datetime.date.toordinal`, differences only (the epoch's convention cancels); 'noleap' is the
    365-day formula it was.
    """
    rng = np.random.default_rng(0)
    base = datetime.date(2008, 1, 1)
    b_s = calendar.stamp_seconds("2008-01-01_00:00:00", "gregorian")
    for _ in range(4000):
        y, m, d = int(rng.integers(1600, 2401)), int(rng.integers(1, 13)), int(rng.integers(1, 29))
        sec = int(rng.integers(0, 86400))
        hh, mm, ss = sec // 3600, sec % 3600 // 60, sec % 60
        stamp = f"{y:04d}-{m:02d}-{d:02d}_{hh:02d}:{mm:02d}:{ss:02d}"
        want = (datetime.date(y, m, d).toordinal() - base.toordinal()) * 86400 + sec
        assert calendar.stamp_seconds(stamp, "gregorian") - b_s == want, stamp
        noleap = (y * 365 + calendar.NOLEAP_CUMDAYS[m - 1] + d - 1) * 86400 + sec
        assert calendar.stamp_seconds(stamp) == noleap == calendar.stamp_seconds(stamp, "noleap")
    for y, leap in ((1900, False), (2000, True), (2008, True), (2100, False), (2015, False)):
        feb = calendar.days_before(y, 3, "gregorian") - calendar.days_before(y, 2, "gregorian")
        assert feb == (29 if leap else 28), y
    with pytest.raises(NotImplementedError):
        calendar.stamp_seconds("2008-01-01_00:00:00", "julian")


def test_the_month_alarm_rings_on_the_calendars_months() -> None:
    """The month alarm rings on the calendar's months.

    A monthly force interval from 2008-01-01 on 'gregorian': 31, 29 (2008 is a leap year), 31, 30,
    31, 30 days, through the first instant at or after the stop; on 'noleap' February has 28. A
    start past the 28th is refused (the calendar clamps it).
    """
    day = 86400
    g = calendar.month_grid_s("2008-01-01_00:00:00", 1, 182 * day, "gregorian")
    assert np.diff((0,) + g).tolist() == [d * day for d in (31, 29, 31, 30, 31, 30)]
    assert g[-1] == 182 * day
    n = calendar.month_grid_s("2008-01-01_00:00:00", 1, 59 * day, "noleap")
    assert np.diff((0,) + n).tolist() == [31 * day, 28 * day]
    y = calendar.month_grid_s("2015-03-15_06:00:00", 12, 400 * day, "gregorian")
    assert y[0] == 366 * day  # 2015-03-15 -> 2016-03-15 crosses 2016-02-29
    with pytest.raises(NotImplementedError, match="28th"):
        calendar.month_grid_s("2008-01-30_00:00:00", 1, 100 * day, "gregorian")
