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

The MM Hessian of the angle, dihedral and improper terms of the bonded force
field and of a non-bonded pair (Lennard-Jones plus the shifted Coulomb
potential, both with the cutoff shift of PQ), computed with the five point
builder, compared with the Hessian of the energy formula of the term.

The reference is independent of PQ: the energy of each term is written down
(the angle is E = k / 2 (a - a0)^2 with k in kcal/mol/rad^2, the dihedral and
the improper dihedral E = k (1 + cos(n phi - phase)) with the angle phi of the
atoms in the order of the topology) and differentiated twice by finite
differences of the fourth order. The conventions were found by that comparison:
a different sign of the angle, a different order of the atoms or a different
sign of the phase gives a Hessian that differs by more than 1 kcal/mol/Angstrom^2.

Every term is checked at geometries that are far from the minimum, so that the
force is not zero and all elements of the Hessian are different from each other.
Besides the elements, the Hessian is symmetric and, because the energy of a
term only depends on the relative positions, a shift of the whole system costs
no energy.
"""

import math
import pathlib
import subprocess

import pytest

from conftest import execute_pq

COULOMB_PREFACTOR = 332.0637132991778  # kcal/mol Angstrom, as in pair_potentials
CUTOFF = 9.0
TOLERANCE = 1e-5  # the reference has about 1e-7, the five point builder 1e-10


def _sub(first, second):
    return [a - b for a, b in zip(first, second)]


def _dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def _cross(first, second):
    return [first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0]]


def _norm(vector):
    return math.sqrt(_dot(vector, vector))


def bend_angle(atoms):
    """The angle in radians at the middle one of three atoms."""
    first, second = _sub(atoms[0], atoms[1]), _sub(atoms[2], atoms[1])
    return math.acos(_dot(first, second) / _norm(first) / _norm(second))


def torsion_angle(atoms):
    """The dihedral angle in radians of four atoms (IUPAC sign)."""
    b_1, b_2, b_3 = (_sub(atoms[i + 1], atoms[i]) for i in range(3))
    normal_1, normal_2 = _cross(b_1, b_2), _cross(b_2, b_3)
    in_plane = _cross(normal_1, [value / _norm(b_2) for value in b_2])

    return math.atan2(_dot(in_plane, normal_2), _dot(normal_1, normal_2))


def lennard_jones_shifted(distance, c6, c12, cutoff):
    def potential(value):
        return (c12 / value ** 12 + c6 / value ** 6,
                12 * c12 / value ** 13 + 6 * c6 / value ** 7)

    if distance >= cutoff:
        return 0.0

    energy, _ = potential(distance)
    cutoff_energy, cutoff_force = potential(cutoff)

    return energy - cutoff_energy - cutoff_force * (cutoff - distance)


def coulomb_shifted(distance, cutoff, charge_product):
    if distance >= cutoff:
        return 0.0

    return COULOMB_PREFACTOR * charge_product * (
        1 / distance - 1 / cutoff - (cutoff - distance) / cutoff ** 2)


def _gradient(energy, coordinates, step):
    gradient = []
    for index in range(len(coordinates)):
        def at(shift):
            moved = list(coordinates)
            moved[index] += shift
            return energy(moved)

        gradient.append((-at(2 * step) + 8 * at(step) - 8 * at(-step)
                         + at(-2 * step)) / (12 * step))

    return gradient


def reference_hessian(energy, coordinates, step=1e-3):
    """-dF_i/dx_j = d2E/dx_i dx_j by finite differences of the fourth order."""
    hessian = []
    for row in range(len(coordinates)):
        elements = []
        for column in range(len(coordinates)):
            def at(shift):
                moved = list(coordinates)
                moved[column] += shift
                return _gradient(energy, moved, step)[row]

            elements.append((-at(2 * step) + 8 * at(step) - 8 * at(-step)
                             + at(-2 * step)) / (12 * step))
        hessian.append(elements)

    return hessian


def _atoms(coordinates):
    return [coordinates[index:index + 3]
            for index in range(0, len(coordinates), 3)]


# one molecule MOL with an O atom (type 0) and H atoms (type 1); the elements
# only give the masses, which the Hessian does not depend on
ELEMENTS = ["O", "H", "H", "H"]
GUFF = ("1;0;1;0;-1.0;0.0;0.0" + ";1.0;0.0" * 10 + ";1.0;\n"
        "1;0;1;1;-1.0;0.0;0.0" + ";1.0;0.0" * 10 + ";1.0;\n"
        "1;1;1;1;-1.0;0.0;0.0" + ";1.0;0.0" * 10 + ";1.0;\n")

EMPTY = {"ANGLES": "", "DIHEDRALS": "", "IMPROPERS": ""}


def _run(positions, parameters, topology, keywords=""):
    """Write the input files of one molecule, run PQ and return the Hessian
    as a list of rows; the keywords replace `optimize_before_hessian = false;`
    of the input file."""
    count = len(positions)
    pathlib.Path("moldescriptor.dat").write_text(
        f"MOL {count} 0.0\n" + "".join(
            f"{ELEMENTS[index]} {min(index, 1)} 0.0\n"
            for index in range(count)))
    pathlib.Path("guff.dat").write_text(GUFF)
    sections = dict(EMPTY, **parameters)
    pathlib.Path("terms.param").write_text(
        "TYPES 0 1 1 1 0 0.83333333333333 0.5\n\nBONDS\nEND\n"
        + "".join(f"{name}\n{body}END\n\n" for name, body in sections.items())
        + "NONCOULOMBICS\nEND\n")
    pathlib.Path("terms.top").write_text(topology)
    pathlib.Path("start.rst").write_text(
        "Box 40.0 40.0 40.0\nStep 0\n" + "".join(
            f"{ELEMENTS[index]} {index + 1} 1 "
            f"{position[0]} {position[1]} {position[2]} "
            "0.0 0.0 0.0 0.0 0.0 0.0\n"
            for index, position in enumerate(positions)))

    if keywords:
        run_in = pathlib.Path("run.in")
        run_in.write_text(run_in.read_text().replace(
            "optimize_before_hessian = false;", keywords))

    _, stderr = execute_pq("run.in")

    assert stderr == b""

    return _read_hessian()


def _read_hessian():
    return [[float(value) for value in line.split()]
            for line in pathlib.Path("terms.hessian").read_text().splitlines()
            if line.strip()]


def _assert_hessian(hessian, energy, coordinates, invariant=True):
    size = len(coordinates)
    assert len(hessian) == size and all(len(row) == size for row in hessian)

    expected = reference_hessian(energy, coordinates)
    for row in range(size):
        for column in range(size):
            assert hessian[row][column] == pytest.approx(
                expected[row][column], abs=TOLERANCE), (
                    f"element ({row}, {column})")
            assert hessian[row][column] == pytest.approx(
                hessian[column][row], abs=1e-6)

    if invariant:
        for row in range(size):
            for axis in range(3):
                assert sum(hessian[row][axis::3]) == pytest.approx(
                    0.0, abs=1e-5)


def _flat(positions):
    return [value for position in positions for value in position]


ANGLE_GEOMETRIES = {
    "bent": [[0.96, 0.1, 0.2], [0.0, 0.0, 0.0], [-0.3, 0.9, -0.1]],
    "wide": [[1.1, -0.2, 0.3], [0.0, 0.0, 0.0], [-1.2, 0.3, 0.1]],
}
FORCE_CONSTANT = 80.0  # kcal/mol/rad^2
EQUILIBRIUM = 104.5  # degrees


@pytest.mark.parametrize("example_dir", ["hessian_terms/"], indirect=False)
@pytest.mark.parametrize("geometry", sorted(ANGLE_GEOMETRIES))
def test_hessian_of_a_harmonic_angle(test_with_data_dir, geometry):
    positions = ANGLE_GEOMETRIES[geometry]

    hessian = _run(
        positions,
        {"ANGLES": f"0 {EQUILIBRIUM} {FORCE_CONSTANT}\n"},
        "ANGLES\n1 2 3 0\nEND\n")

    def energy(coordinates):
        deviation = bend_angle(_atoms(coordinates)) - math.radians(EQUILIBRIUM)
        return 0.5 * FORCE_CONSTANT * deviation ** 2

    _assert_hessian(hessian, energy, _flat(positions))


TORSION_GEOMETRIES = {
    "twisted": [[0.0, 0.1, 0.0], [1.3, 0.0, 0.2], [1.9, 1.2, -0.3],
                [3.1, 1.4, 0.9]],
    "folded": [[0.2, 1.0, 0.1], [0.0, 0.0, 0.0], [1.5, 0.1, -0.2],
               [1.9, -0.9, 0.8]],
}
# (force constant, periodicity, phase in degrees)
TORSIONS = {"two_fold": (3.0, 2, 40.0), "three_fold": (1.5, 3, 200.0),
            "one_fold": (2.0, 1, 0.0)}


@pytest.mark.parametrize("example_dir", ["hessian_terms/"], indirect=False)
@pytest.mark.parametrize("term", ["DIHEDRALS", "IMPROPERS"])
@pytest.mark.parametrize("torsion", sorted(TORSIONS))
@pytest.mark.parametrize("geometry", sorted(TORSION_GEOMETRIES))
def test_hessian_of_a_dihedral_and_an_improper_dihedral(
        test_with_data_dir, term, torsion, geometry):
    positions = TORSION_GEOMETRIES[geometry]
    constant, periodicity, phase = TORSIONS[torsion]

    hessian = _run(
        positions,
        {term: f"0 {constant} {periodicity} {phase}\n"},
        f"{term}\n1 2 3 4 0\nEND\n")

    def energy(coordinates):
        angle = torsion_angle(_atoms(coordinates))
        return constant * (
            1 + math.cos(periodicity * angle - math.radians(phase)))

    _assert_hessian(hessian, energy, _flat(positions))


PAIR_CHARGES = 0.5 * -0.5
LENNARD_JONES = (-800.0, 40000.0)  # c6, c12
PAIR_DISTANCES = {"close": (1.9, 2.3, 1.1), "far": (4.0, -5.0, 3.0),
                  "near_the_cutoff": (5.0, 5.5, 4.9),
                  "beyond_the_cutoff": (6.0, 5.5, 5.5)}


@pytest.mark.parametrize("example_dir", ["hessian_terms/"], indirect=False)
@pytest.mark.parametrize("offset", sorted(PAIR_DISTANCES))
def test_hessian_of_a_non_bonded_pair(test_with_data_dir, offset):
    positions = [[0.0, 0.0, 0.0], list(PAIR_DISTANCES[offset])]
    pathlib.Path("moldescriptor.dat").write_text(
        "Aa 1 0.5\nAr 0 0.5 1\nBb 1 -0.5\nNe 0 -0.5 2\n")
    pathlib.Path("terms.param").write_text(
        "TYPES 1 0 0 0 0 0.83333333333333 0.5\nBONDS\nEND\nANGLES\nEND\n"
        "DIHEDRALS\nEND\nIMPROPERS\nEND\nNONCOULOMBICS LJ\n1 1 0.0 0.0\n"
        f"1 2 {LENNARD_JONES[0]} {LENNARD_JONES[1]}\n2 2 0.0 0.0\nEND\n")
    pathlib.Path("terms.top").write_text("")
    pathlib.Path("start.rst").write_text(
        "Box 40.0 40.0 40.0\nStep 0\n"
        "Ar 1 1 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0\n"
        f"Ne 1 2 {positions[1][0]} {positions[1][1]} {positions[1][2]} "
        "0.0 0.0 0.0 0.0 0.0 0.0\n")
    run_in = pathlib.Path("run.in").read_text().replace(
        "force-field = bonded;", "force-field = on;")
    pathlib.Path("run.in").write_text(run_in)

    _, stderr = execute_pq("run.in")

    assert stderr == b""

    def energy(coordinates):
        distance = _norm(_sub(coordinates[3:], coordinates[:3]))
        return (lennard_jones_shifted(distance, *LENNARD_JONES, CUTOFF)
                + coulomb_shifted(distance, CUTOFF, PAIR_CHARGES))

    _assert_hessian(_read_hessian(), energy, _flat(positions))


OPTIMIZER = "nstep = 200; optimizer = steepest-descent; " \
            "initial_learning_rate = 0.001;"


def _final_positions():
    """The positions of the restart file, which the optimizer wrote."""
    lines = pathlib.Path("terms.rst").read_text().splitlines()
    atoms = [line.split() for line in lines
             if line.split()[:1] in (["O"], ["H"])]

    return [[float(value) for value in atom[3:6]] for atom in atoms]


@pytest.mark.parametrize("example_dir", ["hessian_terms/"], indirect=False)
def test_hessian_is_built_at_the_optimized_geometry(test_with_data_dir):
    positions = ANGLE_GEOMETRIES["bent"]
    parameters = {"ANGLES": f"0 {EQUILIBRIUM} {FORCE_CONSTANT}\n"}

    def energy(coordinates):
        deviation = bend_angle(_atoms(coordinates)) - math.radians(EQUILIBRIUM)
        return 0.5 * FORCE_CONSTANT * deviation ** 2

    at_input = _run(positions, parameters, "ANGLES\n1 2 3 0\nEND\n")
    for name in pathlib.Path(".").glob("terms.*"):
        name.unlink()

    optimized = _run(
        positions, parameters, "ANGLES\n1 2 3 0\nEND\n",
        "optimize_before_hessian = true; " + OPTIMIZER)
    geometry = _final_positions()

    # the angle is at its equilibrium value and the Hessian belongs to that
    # geometry, which is not the input geometry
    assert math.degrees(bend_angle(geometry)) == pytest.approx(
        EQUILIBRIUM, abs=1e-6)
    _assert_hessian(optimized, energy, _flat(geometry))
    assert max(abs(a - b) for row_a, row_b in zip(optimized, at_input)
               for a, b in zip(row_a, row_b)) > 1.0


@pytest.mark.parametrize("example_dir", ["hessian_terms/"], indirect=False)
def test_no_hessian_is_written_if_the_optimization_does_not_converge(
        test_with_data_dir):
    with pytest.raises(subprocess.CalledProcessError) as error:
        _run(ANGLE_GEOMETRIES["bent"],
             {"ANGLES": f"0 {EQUILIBRIUM} {FORCE_CONSTANT}\n"},
             "ANGLES\n1 2 3 0\nEND\n",
             "optimize_before_hessian = true; nstep = 5; "
             "optimizer = steepest-descent; initial_learning_rate = 0.001;")

    assert b"Optimizer did not converge after 5 epochs" in (
        error.value.stdout + error.value.stderr)
    assert not pathlib.Path("terms.hessian").exists()
