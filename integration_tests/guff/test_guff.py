"""
*****************************************************************************
<GPL_HEADER>

    PQ
    Copyright (C) 2023-now  Jakob Gamper

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.

<GPL_HEADER>
*****************************************************************************

The GUFF file (`guff.dat`, MM-MD with `force-field = off`): the non-Coulomb pair
interaction is the general formula of the documentation, with the coefficients
c1 to c22 of a line of the file,

    V = c1 / r^c2 + c3 / r^c4 + c5 / r^c6 + c7 / r^c8
        + c9 / (1 + exp(c10 (r - c11))) + c12 / (1 + exp(c13 (r - c14)))
        + c15 exp(c16 (r - c17)^c18) + c19 exp(c20 (r - c21)^c22)

shifted so that it and its force are 0 at the cutoff of the line, which is
also the radius beyond which the pair does not interact. The coefficient c0 of
the line is the Coulomb coefficient (the product of the charges times 1/(4 pi
eps0)); the partial charges are derived from it.

The system is an argon and a neon atom in two molecules of their own, at rest;
with a time step of 1e-6 fs they do not move during the one step of the run, so
the energies and the forces of the first frame are those of the pair at the
start distance (as in `pair_potentials`). They are compared with

* the formula, for every kind of term alone and for all of them together,
* the closed forms of the Lennard-Jones, Lennard-Jones 9-12, Buckingham and
  Morse potentials, with the coefficients that express them.
"""

import math
import pathlib

import pytest

from conftest import execute_pq

# 1 / (4 pi eps0) e^2 N_A in kcal/mol Angstrom (CODATA 2018); PQ agrees to 5e-10
COULOMB_PREFACTOR = 332.0637132991778
CHARGE_PRODUCT = 0.5 * -0.5
DIRECTION = (0.6, 0.8, 0.0)   # from the argon to the neon atom
DISTANCES = [2.0, 3.5, 5.0, 8.9, 9.5]
COULOMB_CUTOFF = 9.0
ENERGY_TOLERANCE = dict(rel=1e-8, abs=1e-9)    # 12 decimals
FORCE_TOLERANCE = dict(rel=1e-8, abs=3e-8)     # 8 decimals


def coefficients(**terms):
    """The 22 non-Coulomb coefficients c1 to c22 from c1=..., c2=... (all not
    given are 0, which switches a term off)."""
    values = [0.0] * 22
    for name, value in terms.items():
        values[int(name[1:]) - 1] = value

    return values


def guff_potential(distance, c):
    """The general formula and its force -dV/dr; c holds c1 to c22."""
    energy = force = 0.0

    for index in (0, 2, 4, 6):
        coefficient, power = c[index], c[index + 1]
        if coefficient:
            term = coefficient / distance ** power
            energy += term
            force += power * term / distance

    for index in (8, 11):
        coefficient, steepness, middle = c[index:index + 3]
        if coefficient:
            helper = math.exp(steepness * (distance - middle))
            term = coefficient / (1 + helper)
            energy += term
            force += term * steepness * helper / (1 + helper)

    for index in (14, 18):
        coefficient, rate, offset, power = c[index:index + 4]
        if coefficient:
            base = (distance - offset) ** power
            term = coefficient * math.exp(rate * base)
            energy += term
            force -= rate * power * base / (distance - offset) * term

    return energy, force


def shifted(potential, distance, cutoff):
    """Energy and force of a pair that is shifted at the cutoff."""
    if distance >= cutoff:
        return 0.0, 0.0
    energy, force = potential(distance)
    cutoff_energy, cutoff_force = potential(cutoff)

    return (energy - cutoff_energy - cutoff_force * (cutoff - distance),
            force - cutoff_force)


def coulomb_shifted(distance, cutoff):
    return (1 / distance - 1 / cutoff - (cutoff - distance) / cutoff ** 2,
            1 / distance ** 2 - 1 / cutoff ** 2)


# the closed forms
def lennard_jones(distance, c6, c12):
    return (c12 / distance ** 12 + c6 / distance ** 6,
            12 * c12 / distance ** 13 + 6 * c6 / distance ** 7)


def buckingham(distance, scaling, d_rho, c6):
    exponential = scaling * math.exp(d_rho * distance)
    return (exponential + c6 / distance ** 6,
            -d_rho * exponential + 6 * c6 / distance ** 7)


def morse(distance, dissociation, width, equilibrium):
    exponential = math.exp(-width * (distance - equilibrium))
    return (dissociation * (1 - exponential) ** 2,
            -2 * dissociation * width * exponential * (1 - exponential))


def inverse_powers(distance, c9, c12):
    return (c9 / distance ** 9 + c12 / distance ** 12,
            9 * c9 / distance ** 10 + 12 * c12 / distance ** 13)


# the coefficients that express them
MORSE = (5.0, 1.2, 3.0)
EXPRESSED = {
    "lennard_jones": (
        coefficients(c1=100000.0, c2=12.0, c3=-1000.0, c4=6.0),
        lambda r: lennard_jones(r, -1000.0, 100000.0)),
    "lennard_jones_9_12": (
        coefficients(c1=-300.0, c2=9.0, c3=30000.0, c4=12.0),
        lambda r: inverse_powers(r, -300.0, 30000.0)),
    "buckingham": (
        coefficients(c1=-300.0, c2=6.0, c15=5000.0, c16=-3.0, c17=0.0,
                     c18=1.0),
        lambda r: buckingham(r, 5000.0, -3.0, -300.0)),
    # D (1 - e^-a(r-r0))^2 = D - 2 D e^(a r0) e^(-a r) + D e^(2 a r0) e^(-2 a r)
    "morse": (
        coefficients(
            c1=MORSE[0], c2=0.0,
            c15=-2 * MORSE[0] * math.exp(MORSE[1] * MORSE[2]),
            c16=-MORSE[1], c17=0.0, c18=1.0,
            c19=MORSE[0] * math.exp(2 * MORSE[1] * MORSE[2]),
            c20=-2 * MORSE[1], c21=0.0, c22=1.0),
        lambda r: morse(r, *MORSE)),
}

# every kind of term alone and all of them together, against the formula
TERMS = {
    "powers": coefficients(c1=1e4, c2=12.0, c3=-50.0, c4=4.0, c5=7.0, c6=1.5,
                           c7=-120.0, c8=8.0),
    "fermi": coefficients(c9=50.0, c10=2.0, c11=4.0, c12=-20.0, c13=1.5,
                          c14=6.0),
    "stretched_exponentials": coefficients(
        c15=30.0, c16=-0.8, c17=1.0, c18=1.5, c19=-5.0, c20=-0.3, c21=0.5,
        c22=2.0),
    "all": coefficients(
        c1=1e4, c2=12.0, c3=-50.0, c4=4.0, c5=7.0, c6=1.5, c7=-120.0, c8=8.0,
        c9=50.0, c10=2.0, c11=4.0, c12=-20.0, c13=1.5, c14=6.0, c15=30.0,
        c16=-0.8, c17=1.0, c18=1.5, c19=-5.0, c20=-0.3, c21=0.5, c22=2.0),
}


def _line(first, second, cutoff, coulomb, values):
    numbers = ";".join(repr(float(value)) for value in values)

    return f"{first};0;{second};0;{cutoff};{repr(coulomb)};{numbers};"


def _run(values, distance, cutoff=COULOMB_CUTOFF):
    """Run one step with the two atoms at this distance and the coefficients
    for the pair of the argon and the neon atom; returns the Coulomb energy,
    the non-Coulomb energy and the force on the argon atom."""
    position = [value * distance for value in DIRECTION]
    pathlib.Path("start.rst").write_text(
        "Box 40.0 40.0 40.0\nStep 0\n"
        "Ar 1 1 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0\n"
        f"Ne 1 2 {position[0]} {position[1]} {position[2]} "
        "0.0 0.0 0.0 0.0 0.0 0.0\n")
    like = COULOMB_PREFACTOR * 0.25
    unlike = COULOMB_PREFACTOR * CHARGE_PRODUCT
    nothing = [0.0] * 22
    pathlib.Path("guff.dat").write_text("\n".join([
        _line(1, 1, cutoff, like, nothing),
        _line(2, 2, cutoff, like, nothing),
        _line(1, 2, cutoff, unlike, values),
        _line(2, 1, cutoff, unlike, values),
    ]) + "\n")

    _, stderr = execute_pq("run.in")

    assert stderr == b""

    lines = pathlib.Path("gf.en").read_text().splitlines()
    header = next(line for line in lines if line.startswith("#STEP")).split()
    row = next(line for line in lines
               if line.strip() and not line.startswith("#")).split()
    coulomb = float(row[header.index("E(COUL)[kcal_mol-1]")])
    non_coulomb = float(row[header.index("E(NON-COUL)[kcal_mol-1]")])
    force = [float(value) for value in
             pathlib.Path("gf.force").read_text().splitlines()[2].split()[1:4]]

    return coulomb, non_coulomb, force


def _assert_pair(result, distance, non_coulomb):
    """The energies and the force on the argon atom: along the line between
    the atoms, -F towards the neon atom. The Coulomb potential is the shifted
    one (the default) with the radius of rcoulomb."""
    if distance < COULOMB_CUTOFF:
        coulomb_energy, coulomb_force = coulomb_shifted(
            distance, COULOMB_CUTOFF)
    else:
        coulomb_energy = coulomb_force = 0.0
    prefactor = COULOMB_PREFACTOR * CHARGE_PRODUCT

    energy_coulomb, energy_non_coulomb, force = result
    assert energy_coulomb == pytest.approx(
        prefactor * coulomb_energy, **ENERGY_TOLERANCE)
    assert energy_non_coulomb == pytest.approx(
        non_coulomb[0], **ENERGY_TOLERANCE)
    magnitude = prefactor * coulomb_force + non_coulomb[1]
    assert force == pytest.approx(
        [-magnitude * value for value in DIRECTION], **FORCE_TOLERANCE)


@pytest.mark.parametrize("example_dir", ["guff/"], indirect=False)
@pytest.mark.parametrize("cutoff", [9.0, 6.0],
                         ids=["cutoff_9", "cutoff_6"])
@pytest.mark.parametrize("name", list(TERMS))
@pytest.mark.parametrize("distance", DISTANCES)
def test_the_terms_of_the_general_formula(
        test_with_data_dir, name, cutoff, distance):
    values = TERMS[name]
    result = _run(values, distance, cutoff)

    _assert_pair(result, distance, shifted(
        lambda r: guff_potential(r, values), distance, cutoff))


@pytest.mark.parametrize("example_dir", ["guff/"], indirect=False)
@pytest.mark.parametrize("name", list(EXPRESSED))
@pytest.mark.parametrize("distance", DISTANCES)
def test_the_known_potentials_are_expressed_by_the_coefficients(
        test_with_data_dir, name, distance):
    values, closed_form = EXPRESSED[name]
    result = _run(values, distance)

    _assert_pair(result, distance, shifted(
        closed_form, distance, COULOMB_CUTOFF))
