"""MPAS's clock arithmetic: a stamp and an interval as MALI's time manager reads them.

Times are whole seconds. The arithmetic lives in the config layer because the config layer, which
builds a case's force-interval grid, sits below `forcing/` and needs the same arithmetic: one copy,
read by both.

MPAS has two calendars (`config_calendar_type`): 'noleap', 365-day years, and 'gregorian',
proleptic, with a leap day in years divisible by 4 except centuries not divisible by 400
(`mpas_timekeeping.F`'s ``isLeapYear``). Only differences of stamps reach the model, so the epoch's
own convention cancels.
"""

NOLEAP_CUMDAYS = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
DAY = 86400
CALENDARS = ("noleap", "gregorian")


def parse_stamp(stamp: str) -> tuple[int, int, int, int]:
    """Split an MPAS ``YYYY-MM-DD_hh:mm:ss`` stamp into its date and its second of the day.

    Args:
        stamp: The stamp; its time of day may be omitted, as midnight.

    Returns:
        ``(year, month, day, second of the day)``.

    Raises:
        ValueError: The month or the day is out of range.
    """
    date, _, clock = stamp.strip().partition("_")
    y, m, d = (int(x) for x in date.split("-"))
    hh, mm, ss = (int(x) for x in clock.split(":")) if clock else (0, 0, 0)
    if not (1 <= m <= 12 and 1 <= d <= 31):
        raise ValueError(f"{stamp!r} is not an MPAS date")
    return y, m, d, hh * 3600 + mm * 60 + ss


def days_before(y: int, m: int, calendar: str = "noleap") -> int:
    """Count the days from 0000-01-01 to the first of a month.

    Args:
        y: The year.
        m: The month, 1 to 12.
        calendar: MPAS's calendar, 'noleap' or 'gregorian'.

    Returns:
        The days before the month's first day.

    Raises:
        NotImplementedError: The calendar is not one of MPAS's two.
    """
    if calendar == "noleap":
        return y * 365 + NOLEAP_CUMDAYS[m - 1]
    if calendar == "gregorian":
        p = y - 1  # leap years in [0, y): year 0 is one (divisible by 400)
        leaps = (p // 4 - p // 100 + p // 400 + 1) if y > 0 else 0
        leap = (y % 4 == 0 and y % 100 != 0) or y % 400 == 0
        return y * 365 + leaps + NOLEAP_CUMDAYS[m - 1] + (1 if leap and m > 2 else 0)
    raise NotImplementedError(f"config_calendar_type = {calendar!r} (MPAS's are {CALENDARS})")


def stamp_seconds(stamp: str, calendar: str = "noleap") -> int:
    """Convert a stamp to whole seconds since 0000-01-01_00:00:00.

    Args:
        stamp: An MPAS ``YYYY-MM-DD_hh:mm:ss`` stamp.
        calendar: MPAS's calendar, 'noleap' or 'gregorian'.

    Returns:
        The seconds on that calendar.
    """
    y, m, d, s = parse_stamp(stamp)
    if calendar == "noleap":
        return (y * 365 + NOLEAP_CUMDAYS[m - 1] + d - 1) * DAY + s
    return (days_before(y, m, calendar) + d - 1) * DAY + s


def parse_interval(text: str) -> tuple[int, int]:
    """Split an MPAS interval ``[[YYYY-]MM-]DD_hh:mm:ss`` into months and seconds.

    An interval with both months or years and days or seconds is refused: MPAS adds such an
    interval calendar part by calendar part, and the rule implements the two pure forms (every
    staged stream is one).

    Args:
        text: The interval.

    Returns:
        ``(months, seconds)``, one of them zero.

    Raises:
        NotImplementedError: The interval mixes months with days or seconds.
        ValueError: The interval is zero.
    """
    date, _, clock = text.strip().partition("_")
    parts = [int(p) for p in date.split("-")] if date else [0]
    y, m, d = ([0, 0] + parts)[-3:]
    hh, mm, ss = (int(x) for x in clock.split(":")) if clock else (0, 0, 0)
    months, seconds = 12 * y + m, d * DAY + hh * 3600 + mm * 60 + ss
    if months and seconds:
        raise NotImplementedError(f"input_interval {text!r} mixes months with days or seconds")
    if not (months or seconds):
        raise ValueError(f"input_interval {text!r} is zero")
    return months, seconds


def month_grid_s(start: str, months: int, upto_s: int, calendar: str) -> tuple[int, ...]:
    """List the instants of an alarm that rings every few calendar months from a start.

    The alarm rings at the start's day and time in every ``months``-th month. MPAS adds a month
    interval by calendar month (`mpas_timekeeping.F`), so on 'gregorian' February has 28 or 29 days
    and the grid is not uniform. A start past the 28th is refused: the calendar clamps such a day.

    Args:
        start: The alarm's anchor, an MPAS stamp.
        months: The months between rings.
        upto_s: The last instant needed, in seconds since ``start``.
        calendar: MPAS's calendar, 'noleap' or 'gregorian'.

    Returns:
        The instants in whole seconds since ``start``, from the first after the start through the
        first at or after ``upto_s``.

    Raises:
        NotImplementedError: The start's day is past the 28th.
    """
    sy, sm, sd, ss = parse_stamp(start)
    if sd > 28:
        raise NotImplementedError(
            f"a month alarm anchored at {start!r}, after the 28th, is clamped by the calendar, "
            "which this grid does not reproduce"
        )
    t0 = stamp_seconds(start, calendar)
    out, k = [], 1
    while True:
        total = 12 * sy + (sm - 1) + k * months
        y, m = total // 12, total % 12 + 1
        t = (days_before(y, m, calendar) + sd - 1) * DAY + ss - t0
        out.append(t)
        if t >= upto_s:
            return tuple(out)
        k += 1
