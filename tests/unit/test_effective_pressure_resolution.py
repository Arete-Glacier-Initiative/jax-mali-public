"""``Effective Pressure Type``: the deck option whose branch decides a factor of 1000.

FO maps everything not starting with ``"HYDROSTATIC"`` onto its ``"field"`` branch, which installs
``1.0 / 1000.0``. That is right for a marshaled field: MALI divides its own value by ``unit_length``
(``Interface_velocity_solver.cpp:1153``), and 1.0/1000 is what makes entry identity hold on the
mismip and stiffness fixtures. It is wrong for a deck that declares
``Effective Pressure Type: Constant``, because Albany then reads the deck's ``Effective Pressure``
literally, in its own kPa (``LandIce_BasalFrictionCoefficient_Def.hpp:64`` declares the unit,
``:211`` assigns ``N_val``), and FO's kernel is kPa-based too: taken through the field branch, beta
is 1000x too small at every cell.

Why a unit row rather than only a fixture row: few staged decks say ``Constant``; most are
``Field``, ``Hydrostatic``, or absent. A fixture-based gate can only ever cover the branches the
staged fixtures exercise, so the branch table itself is asserted here, against Albany's own declared
vocabulary (``:63``: "One, Field, Hydrostatic, Hydrostatic Computed At Nodes", plus ``Constant``),
where it costs no data at all.
"""

import pytest

from jaxmali.solver.fo.assembly import n_eff_constant, n_eff_type

#: Albany's declared vocabulary, plus the value each one resolves to. `Beta Type:
#: Field` is included because Albany rewrites it into a power law with
#: `Effective Pressure Type: Constant` / `Effective Pressure: 1.0` / `N_val = 1`
#: (`LandIce_BasalFrictionCoefficient_Def.hpp:126-142`), so it lands on the same
#: branch by Albany's own construction rather than by our choice.
_TABLE = (
    ("Field", 1.0, "field", 1.0 / 1000.0),
    ("Hydrostatic", 1.0, "hydrostatic", 1.0 / 1000.0),
    ("Hydrostatic Computed At Nodes", 1.0, "hydrostatic", 1.0 / 1000.0),
    ("Constant", 1.0, "constant", 1.0),
    ("One", 1.0, "constant", 1.0),
    ("Constant", 2.5, "constant", 2.5),
)


@pytest.mark.parametrize("declared,pressure,want_type,want_const", _TABLE)
def test_the_deck_decides_the_effective_pressure_branch(
    declared: str, pressure: float, want_type: str, want_const: float
) -> None:
    """The declared type selects the branch and the constant it installs.

    Args:
        declared: The deck's ``Effective Pressure Type``.
        pressure: The deck's ``Effective Pressure``.
        want_type: The branch it resolves to.
        want_const: The constant that branch installs.
    """
    assert n_eff_type(declared) == want_type
    assert n_eff_constant(declared, pressure) == want_const


def test_constant_does_not_collapse_onto_the_marshaled_field_value() -> None:
    """The negative control, and it is the exact defect rather than a proxy.

    The defect it targets resolves `n_eff_type('Constant')` to `'field'` and the constant to
    `1.0/1000`. This row fails on that defect and on nothing else; a table row alone would not,
    because five of the six table rows pass under it.
    """
    assert n_eff_constant("Constant", 1.0) == 1.0
    assert n_eff_constant("Constant", 1.0) != 1.0 / 1000.0
    # and the ratio the defect produced, stated as the thing being prevented
    assert n_eff_constant("Field", 1.0) / n_eff_constant("Constant", 1.0) == 1.0e-3


def test_an_unrecognised_declaration_falls_to_the_marshaled_field_not_to_a_guess() -> None:
    """An unrecognised declaration takes the marshaled field's branch, Albany's own default.

    Albany's own default for the option is ``Field`` (``:63``), so an unrecognised string taking the
    field branch matches the reference rather than inventing a value. It is a default with a source,
    which is the distinction the config rule draws.
    """
    assert n_eff_type("") == "field"
    assert n_eff_constant("", 1.0) == 1.0 / 1000.0
