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

The pair potentials of the force field mode: the Coulomb potentials (the shifted
potential, which is what `long_range = none` means, the reaction field and the
Wolf summation) and the non-Coulomb pairs of the `NONCOULOMBICS` section of the
parameter file (`LJ`, `BUCKINGHAM` and `MORSE`, with the global cutoff and with
the cutoff of the pair).

The system is an argon and a neon atom in two molecules of their own, with the
point charges +0.5 and -0.5, at rest. With a time step of 1e-6 fs they do not
move during the one step of the run, so the energy columns and the forces of
the first frame are those of the pair at the start distance. They are compared
with the formulas of the potentials: with V the potential and F = -dV/dr

    energy = V(r) - V(r_c) - F(r_c) (r_c - r)        force = F(r) - F(r_c)

(a potential that is shifted so that it, and its force, are 0 at the cutoff),
and 0 for r > r_c. The Coulomb potentials have their own shifts (see
`include/potential/coulomb`). The distances are inside the cutoff, close to it,
and beyond it.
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
GLOBAL_CUTOFF = 9.0
ENERGY_TOLERANCE = dict(rel=1e-8, abs=1e-9)    # 12 decimals
FORCE_TOLERANCE = dict(rel=1e-8, abs=3e-8)     # 8 decimals


def coulomb_shifted(distance, cutoff, **_):
    return (1 / distance - 1 / cutoff - (cutoff - distance) / cutoff ** 2,
            1 / distance ** 2 - 1 / cutoff ** 2)


def coulomb_reaction_field(distance, cutoff, epsilon, **_):
    factor = (epsilon - 1) / (2 * epsilon + 1) / cutoff ** 3
    delta = cutoff - distance
    return (1 / distance - 2 / cutoff + distance / cutoff ** 2
            + factor * delta ** 2,
            1 / distance ** 2 - 1 / cutoff ** 2 + 2 * factor * delta)


def coulomb_wolf(distance, cutoff, kappa, **_):
    first = math.erfc(kappa * cutoff) / cutoff
    second = 2 * kappa / math.sqrt(math.pi)
    third = first / cutoff + (
        second * math.exp(-(kappa * cutoff) ** 2) / cutoff)
    return (math.erfc(kappa * distance) / distance - first
            + third * (distance - cutoff),
            math.erfc(kappa * distance) / distance ** 2
            + second * math.exp(-(kappa * distance) ** 2) / distance - third)


# name -> (keywords of the input file, model, arguments of the model)
COULOMB = {
    "shifted": ("", coulomb_shifted, {}),
    "reaction_field_80": ("long_range = reaction-field; rf_epsilon = 80.0;",
                          coulomb_reaction_field, {"epsilon": 80.0}),
    "reaction_field_5": ("long_range = reaction-field; rf_epsilon = 5.0;",
                         coulomb_reaction_field, {"epsilon": 5.0}),
    "wolf_025": ("long_range = wolf; wolf_param = 0.25;",
                 coulomb_wolf, {"kappa": 0.25}),
    "wolf_04": ("long_range = wolf; wolf_param = 0.4;",
                coulomb_wolf, {"kappa": 0.4}),
}


# the pairs have to be given; without non-Coulomb interaction they are 0
NO_NON_COULOMB = "NONCOULOMBICS LJ\n1 1 0 0\n1 2 0 0\n2 2 0 0\nEND\n"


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


# name -> (section header, the parameters of the pair 1-2, the potential, the
# parameters of the pairs 1-1 and 2-2, which are needed and not used)
NON_COULOMB = {
    "lennard_jones": ("LJ", (-800.0, 40000.0),
                      lambda r, p: lennard_jones(r, *p), "0.0 0.0"),
    "buckingham": ("BUCKINGHAM", (5000.0, -3.0, -300.0),
                   lambda r, p: buckingham(r, *p), "0.0 -1.0 0.0"),
    "morse": ("MORSE", (5.0, 1.2, 3.0),
              lambda r, p: morse(r, *p), "0.0 1.0 1.0"),
}


def shifted(potential, parameters, distance, cutoff):
    """Energy and force of a non-Coulomb pair that is shifted at the cutoff."""
    if distance >= cutoff:
        return 0.0, 0.0
    energy, force = potential(distance, parameters)
    cutoff_energy, cutoff_force = potential(cutoff, parameters)

    return (energy - cutoff_energy - cutoff_force * (cutoff - distance),
            force - cutoff_force)


def _run(keywords="", cutoff=GLOBAL_CUTOFF, distance=5.0, section=None):
    """Run one step with the two atoms at this distance; returns the Coulomb
    energy, the non-Coulomb energy and the force on the argon atom."""
    position = [value * distance for value in DIRECTION]
    pathlib.Path("start.rst").write_text(
        "Box 40.0 40.0 40.0\nStep 0\n"
        "Ar 1 1 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0\n"
        f"Ne 1 2 {position[0]} {position[1]} {position[2]} "
        "0.0 0.0 0.0 0.0 0.0 0.0\n")
    pathlib.Path("pair.top").write_text("")
    pathlib.Path("pair.param").write_text(
        "TYPES 1 0 0 0 0 0.83333333333333 0.5\n"
        "BONDS\nEND\nANGLES\nEND\nDIHEDRALS\nEND\nIMPROPERS\nEND\n"
        + (section if section else NO_NON_COULOMB))
    text = pathlib.Path("run.in").read_text()
    text = text.replace("rcoulomb = 9.0;", f"rcoulomb = {cutoff};")
    text = text.replace("integrator = v-verlet;",
                        f"integrator = v-verlet; {keywords}")
    pathlib.Path("pair.in").write_text(text)

    _, stderr = execute_pq("pair.in")

    assert stderr == b""

    lines = pathlib.Path("pair.en").read_text().splitlines()
    header = next(line for line in lines if line.startswith("#STEP")).split()
    row = next(line for line in lines
               if line.strip() and not line.startswith("#")).split()
    coulomb = float(row[header.index("E(COUL)[kcal_mol-1]")])
    non_coulomb = float(row[header.index("E(NON-COUL)[kcal_mol-1]")])
    force = [float(value) for value in
             pathlib.Path("pair.force").read_text().splitlines()[2].split()[1:4]]

    return coulomb, non_coulomb, force


def _assert_pair(result, coulomb, non_coulomb):
    """The energies and the force on the argon atom: the force is along the
    line between the atoms, -F towards the neon atom."""
    energy_coulomb, energy_non_coulomb, force = result
    assert energy_coulomb == pytest.approx(coulomb[0], **ENERGY_TOLERANCE)
    assert energy_non_coulomb == pytest.approx(
        non_coulomb[0], **ENERGY_TOLERANCE)
    magnitude = coulomb[1] + non_coulomb[1]
    assert force == pytest.approx(
        [-magnitude * value for value in DIRECTION], **FORCE_TOLERANCE)


@pytest.mark.parametrize("example_dir", ["pair_potentials/"], indirect=False)
@pytest.mark.parametrize("cutoff", [9.0, 6.0])
@pytest.mark.parametrize("name", list(COULOMB))
@pytest.mark.parametrize("distance", DISTANCES)
def test_coulomb_potentials(test_with_data_dir, name, cutoff, distance):
    keywords, model, arguments = COULOMB[name]
    result = _run(keywords, cutoff, distance)

    if distance >= cutoff:
        energy, force = 0.0, 0.0
    else:
        energy, force = model(distance, cutoff, **arguments)
    prefactor = COULOMB_PREFACTOR * CHARGE_PRODUCT

    _assert_pair(result, (prefactor * energy, prefactor * force), (0.0, 0.0))


@pytest.mark.parametrize("example_dir", ["pair_potentials/"], indirect=False)
@pytest.mark.parametrize("pair_cutoff", [None, 6.0],
                         ids=["global_cutoff", "pair_cutoff"])
@pytest.mark.parametrize("name", list(NON_COULOMB))
@pytest.mark.parametrize("distance", DISTANCES)
def test_non_coulomb_pairs(test_with_data_dir, name, pair_cutoff, distance):
    header, parameters, potential, unused = NON_COULOMB[name]
    cutoff = GLOBAL_CUTOFF if pair_cutoff is None else pair_cutoff
    numbers = " ".join(str(value) for value in parameters)
    section = (f"NONCOULOMBICS {header}\n1 1 {unused}\n"
               f"1 2 {numbers}{'' if pair_cutoff is None else f' {pair_cutoff}'}"
               f"\n2 2 {unused}\nEND\n")

    result = _run(distance=distance, section=section)

    # the Coulomb potential is the default one with the global cutoff
    coulomb_energy, coulomb_force = coulomb_shifted(
        distance, GLOBAL_CUTOFF) if distance < GLOBAL_CUTOFF else (0.0, 0.0)
    prefactor = COULOMB_PREFACTOR * CHARGE_PRODUCT
    _assert_pair(
        result,
        (prefactor * coulomb_energy, prefactor * coulomb_force),
        shifted(potential, parameters, distance, cutoff))
