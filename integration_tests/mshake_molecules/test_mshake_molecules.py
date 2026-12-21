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
"""

"""
M-SHAKE with several molecule types and the force field: a box of 27 molecules
with TIP3P water (3 constraints), a diatomic N2 (1), a pyramidal ammonia (6)
and a diatomic with a harmonic bond that is not in the M-SHAKE file (0). The
file lists the types in another order than the moldescriptor. The dynamics is
NVE with Lennard-Jones and Coulomb interactions between the molecules.

The checks do not need a reference: the constrained molecules keep all their
distances and have no relative velocity along them, the free bond vibrates, the
total energy and the momentum are conserved (constraint forces do no work and
add up to zero) and the temperature counts one degree of freedom less per constraint.
"""

import math
import pathlib
import random

import pytest

from conftest import execute_pq

BOX = 14.0
SPACING = BOX / 3
BOLTZMANN = 0.0019872043            # kcal/mol/K
DISTANCE_TOLERANCE = 1e-6           # Angstrom
VELOCITY_TOLERANCE = 1e-5           # relative velocity along a bond / its size
ENERGY_TOLERANCE_NVE = 1e-3         # fraction of the mean kinetic energy

# the reference geometry of every molecule type: moltype -> [(name, position)]
GEOMETRIES = {
    1: [("O", (0.0, 0.0, 0.0)), ("H", (0.585882, 0.756950, 0.0)),
        ("H", (0.585882, -0.756950, 0.0))],
    2: [("N", (0.0, 0.0, 0.0)), ("N", (1.1, 0.0, 0.0))],
    3: [("N", (0.0, 0.0, 0.38)), ("H", (0.94, 0.0, 0.0)),
        ("H", (-0.47, 0.814064, 0.0)), ("H", (-0.47, -0.814064, 0.0))],
    4: [("O", (0.0, 0.0, 0.0)), ("O", (1.2, 0.0, 0.0))],
}
CONSTRAINED = (1, 2, 3)
FREE_BOND = (1.2, 700.0)            # r0, force constant

MOLDESCRIPTOR = """\
WAT 3 0.0
O 0 -0.8 1
H 1 0.4 2
H 1 0.4 2
NIT 2 0.0
N 0 0.0 3
N 0 0.0 3
AMM 4 0.0
N 0 -0.9 3
H 1 0.3 2
H 1 0.3 2
H 1 0.3 2
OXY 2 0.0
O 0 0.0 1
O 0 0.0 1
"""

# c6 and c12 of the pairs of the three van der Waals types
LENNARD_JONES = {
    (1, 1): (-595.0, 582000.0), (1, 2): (-50.0, 4000.0),
    (1, 3): (-600.0, 600000.0), (2, 2): (-5.0, 100.0),
    (2, 3): (-50.0, 4000.0), (3, 3): (-600.0, 600000.0),
}


def _molecules():
    """The moltype of the molecules of the 3 x 3 x 3 grid."""
    return [1 + index % 4 for index in range(27)]


def _write_input():
    random.seed(7)
    pathlib.Path("moldescriptor.dat").write_text(MOLDESCRIPTOR)
    pathlib.Path("guff.dat").write_text("")

    # the order differs from the moldescriptor on purpose
    pathlib.Path("mshake.top").write_text("".join(
        f"{len(GEOMETRIES[moltype])}\nmoltype = {moltype};\n" + "".join(
            f"{name} {x} {y} {z}\n"
            for name, (x, y, z) in GEOMETRIES[moltype])
        for moltype in (3, 1, 2)))

    pathlib.Path("mixture.param").write_text(
        "TYPES 2 2 1 1 0 0.83333333333333 0.5\n\n"
        f"BONDS\n0 {FREE_BOND[0]} {FREE_BOND[1]}\nEND\n\n"
        "ANGLES\nEND\nDIHEDRALS\nEND\nIMPROPERS\nEND\n"
        "NONCOULOMBICS LJ\n" + "".join(
            f"{first} {second} {c6} {c12}\n"
            for (first, second), (c6, c12) in LENNARD_JONES.items())
        + "END\n")

    bonds, atoms = [], []
    for molecule, moltype in enumerate(_molecules()):
        # a third of the molecules on each axis sit across the box boundary
        origin = [SPACING * (molecule // power % 3) - BOX / 2 - 0.3
                  for power in (9, 3, 1)]
        if moltype not in CONSTRAINED:
            bonds.append(f"{len(atoms) + 1} {len(atoms) + 2} 0\n")
        for index, (name, position) in enumerate(GEOMETRIES[moltype]):
            numbers = [a + b for a, b in zip(origin, position)]
            # Angstrom/s; the constraints are violated until the first step
            velocity = [random.uniform(-6e12, 6e12) for _ in range(3)]
            atoms.append(
                f"{name} {index + 1} {moltype} "
                + " ".join(f"{value:.8f}" for value in numbers) + " "
                + " ".join(f"{value:.6e}" for value in velocity)
                + " 0.0 0.0 0.0\n")

    pathlib.Path("mixture.top").write_text(
        "BONDS\n" + "".join(bonds) + "END\n")
    pathlib.Path("start.rst").write_text(
        f"Box {BOX} {BOX} {BOX}\nStep 0\n" + "".join(atoms))


def _frames(path):
    """The vectors of every atom of every frame."""
    lines = pathlib.Path(path).read_text().splitlines()
    size = int(lines[0].split()[0])
    return [[[float(value) for value in line.split()[1:4]]
             for line in lines[start + 2:start + 2 + size]]
            for start in range(0, len(lines), size + 2)]


def _energies():
    """The columns of the energy file by name."""
    lines = pathlib.Path("mixture.en").read_text().splitlines()
    header = next(line for line in lines if line.startswith("#STEP")).split()
    rows = [line.split() for line in lines
            if line.strip() and not line.startswith("#")]
    return {name.split("[")[0].lstrip("#"): [float(row[i]) for row in rows]
            for i, name in enumerate(header)}


def _difference(first, second):
    return [value - BOX * round(value / BOX)
            for value in (b - a for a, b in zip(first, second))]


@pytest.mark.parametrize("example_dir", ["mshake_molecules/"], indirect=False)
def test_mshake_with_several_molecule_types(test_with_data_dir):
    _write_input()

    _, stderr = execute_pq("run.in")

    assert stderr == b""

    positions = _frames("mixture.xyz")
    velocities = _frames("mixture.vel")
    assert len(positions) == len(velocities) == 40

    free_lengths = []
    worst_distance = 0.0
    worst_velocity = 0.0
    for atoms, speeds in zip(positions, velocities):
        first = 0
        for moltype in _molecules():
            reference = [position for _, position in GEOMETRIES[moltype]]
            size = len(reference)
            for one in range(size):
                for two in range(one + 1, size):
                    bond = _difference(atoms[first + one], atoms[first + two])
                    length = math.hypot(*bond)
                    if moltype not in CONSTRAINED:
                        free_lengths.append(length)
                        continue
                    worst_distance = max(worst_distance, abs(
                        length - math.dist(reference[one], reference[two])))
                    relative = [b - a for a, b in zip(speeds[first + one],
                                                      speeds[first + two])]
                    along = abs(sum(x * y for x, y in zip(bond, relative)))
                    worst_velocity = max(worst_velocity, along / length
                                         / math.hypot(*relative))
            first += size

    assert worst_distance < DISTANCE_TOLERANCE, worst_distance
    assert worst_velocity < VELOCITY_TOLERANCE, worst_velocity
    assert max(free_lengths) - min(free_lengths) > 0.05, (
        "the bond that is not constrained must vibrate")

    energies = _energies()
    total = energies["E(TOT)"][1:]
    kinetic = energies["E(KIN)"][1:]
    mean_kinetic = sum(kinetic) / len(kinetic)
    spread = (max(total) - min(total)) / mean_kinetic
    assert spread < ENERGY_TOLERANCE_NVE, spread
    momentum = energies["MOMENTUM"]
    assert momentum == pytest.approx([momentum[0]] * len(momentum), rel=1e-4)

    n_atoms = sum(len(GEOMETRIES[moltype]) for moltype in _molecules())
    constraints = sum(
        len(GEOMETRIES[moltype]) * (len(GEOMETRIES[moltype]) - 1) // 2
        for moltype in _molecules() if moltype in CONSTRAINED)
    degrees_of_freedom = 3 * n_atoms - 3 - constraints
    for temperature, energy in zip(energies["TEMPERATURE"], energies["E(KIN)"]):
        assert temperature == pytest.approx(
            2 * energy / (degrees_of_freedom * BOLTZMANN), rel=1e-5)
