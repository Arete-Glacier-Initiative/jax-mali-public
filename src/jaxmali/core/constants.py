"""Shared physical and calendar constants, each defined once.

``SECONDS_PER_YEAR`` is MALI's noleap-calendar year (365 * 24 * 3600). A constant spelled in two
modules can disagree in its units between the copies, so each constant has its one home here, and
a module whose public API names it re-exports it.
"""

SECONDS_PER_YEAR = 31536000.0  # noleap calendar, MALI's own convention

# One definition each: gravity and the PMP slope were each spelled in three modules, and a constant
# with copies is a defect waiting on one copy's edit.
GRAVITY = 9.80616  # SHR_CONST_G [m s-2], MALI's gravity, passed through the seam
# MALI's iceMeltingPointPressureDependence (mpas_li_constants.F:67) — the
# value MALI marshals to Albany, not the 9.7456e-8 its own PB1982 branch
# uses (the recorded seam finding, parameterizations/rheology.py).
ICE_MELTING_POINT_PRESSURE_DEPENDENCE = 7.9e-8  # [K/Pa]

# MALI's ``cp_ice`` (``mpas_li_constants.F:44``, standalone/non-ESM branch). One definition for
# every consumer (the column solve in ``conservation/energy.py``, the FO head's heating unit chain):
# a count of copies is what produced the gravity and PMP-slope defects.
CP_ICE = 2009.0  # [J kg-1 K-1]
