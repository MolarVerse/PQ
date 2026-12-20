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
The water models in pure MM runs: every intramolecular and intermolecular
model against its energy formula, and the rigid models in a short dynamics.

The system is two waters in a box of 24 Angstrom, shifted along x to three
places: in the middle of the box ("direct"), with the boundary between the two
molecules ("periodic") and with the boundary through the first molecule
("split"). PQ moves every atom into the box, so the atoms of a pair then lie on
opposite sides of it.

* `test_the_energies_and_forces_of_a_water_model` runs one step of 1e-6 fs from
  rest, so that nothing moves and the energies and the first forces are those of
  the start file. The intermolecular energy is the Lennard-Jones interaction of
  the oxygens (shifted so that the energy and the force are 0 at the cutoff)
  plus the shifted Coulomb interaction of all pairs of atoms; the intramolecular
  energy is that of the flexible model (0 for a rigid one). The forces are
  compared with the numerical derivative of these energies.
* `test_a_rigid_water_model_keeps_its_geometry` starts with stretched O-H bonds
  and moving molecules: the constraints have to bring every water to the
  geometry of the model and keep it there.
"""

import math
import pathlib

import pytest

from conftest import execute_pq

# 1 / (4 pi eps0) e^2 N_A in kcal/mol Angstrom (CODATA 2018)
COULOMB_PREFACTOR = 332.0637132991778
CUTOFF = 9.0
BOX = 24.0
ENERGY_TOLERANCE = dict(rel=1e-8, abs=1e-8)
FORCE_TOLERANCE = 1e-5          # kcal/mol/Angstrom, numerical derivative
DISTANCE_TOLERANCE = 1e-5       # Angstrom, with the default shake-tolerance

# charge of the oxygen, c6 and c12 of the oxygen pair (kcal/mol, Angstrom)
INTER = {
    "spc": (-0.82, -625.455653639347, 629358.472583307),
    "spc_e": (-0.8476, -625.455653639347, 629358.472583307),
    "spc_fw": (-0.82, -625.5024676571352, 629326.9774051674),
    "qspc_fw": (-0.84, -625.5020652114152, 629326.5724987736),
    "spc_dc": (-0.87362, -779.8414665600154, 773048.5510230307),
    "h2o_dc": (-0.9099, -590.6923729027751, 615459.8371975797),
    "tip3p": (-0.834, -595.067688427684, 582015.099443679),
    "opc3": (-0.89517, -668.637501352773, 683996.561589584),
    "spc_mtr": (-0.82, -613.527724665392, 629302.103250478),
    "tip3p_mtr": (-0.834, -454.1108986615679, 513862.3326959847),
}

# O-H and H-H distance
RIGID = {
    "spc": (1.0, 1.632993162),
    "spc_e": (1.0, 1.632993162),
    "spc_dc": (1.0, 1.632993162),
    "h2o_dc": (0.958, 1.56441),
    "tip3p": (0.9572, 1.5139),
    "opc3": (0.97888, 1.598492306),
}

# harmonic bonds and angle: r0, theta0 (degree), k_bond, k_angle
HARMONIC = {
    "spc_fw": (1.012, 113.24, 1059.162, 75.9),
    "qspc_fw": (1.0, 112.0, 1059.162, 75.9),
}

# Toukan-Rahman: r0, d0, D, alpha, beta, Ltt, Lrt, Lrr
TOUKAN_RAHMAN = {
    "spc_mtr": (1.0, 1.632993162, 101.9048757170172, 2.511, 3.0,
                264.5841300191204, -211.0444550669216, 155.7839388145315),
    "tip3p_mtr": (0.9572, 1.5139, 101.9048757170172, 2.483, 3.0,
                  235.2449808795411, -181.2906309751434, 127.1534416826004),
}

# (intra, inter): every model with itself, and three mixed pairs
MODELS = [(name, name) for name in INTER] + [
    ("tip3p", "opc3"), ("spc_fw", "tip3p"), ("tip3p_mtr", "spc_e")]

# the position of the oxygen of the second water; the first is at the origin
SECOND_OXYGEN = (2.7, 0.6, 0.5)
# the shift of both waters along x; the box ends at BOX / 2
SHIFTS = {"direct": 0.0, "periodic": BOX / 2 - 1.35, "split": BOX / 2 - 0.3}


def _minimum_image(first, second):
    vector = [b - a for a, b in zip(first, second)]
    return [value - BOX * round(value / BOX) for value in vector]


def _distance(first, second):
    return math.hypot(*_minimum_image(first, second))


def _intra_energy(model, water):
    oxygen, hydrogen1, hydrogen2 = water
    first = _distance(oxygen, hydrogen1)
    second = _distance(oxygen, hydrogen2)
    third = _distance(hydrogen1, hydrogen2)

    if model in HARMONIC:
        r_eq, theta_eq, k_bond, k_angle = HARMONIC[model]
        cosine = (first ** 2 + second ** 2 - third ** 2) / (2 * first * second)
        bend = math.acos(cosine) - math.radians(theta_eq)
        return (k_bond / 2 * ((first - r_eq) ** 2 + (second - r_eq) ** 2)
                + k_angle / 2 * bend ** 2)

    if model in TOUKAN_RAHMAN:
        r_eq, d_eq, depth, alpha, beta, ltt, lrt, lrr = TOUKAN_RAHMAN[model]
        first, second, third = first - r_eq, second - r_eq, third - d_eq
        morse = sum((1 - math.exp(-alpha * value)) ** 2
                    for value in (first, second))
        coupling = (ltt / 2 * third ** 2 + lrr * first * second
                    + lrt * (first + second) * third)
        return depth * morse + coupling * math.exp(
            -beta * (first ** 2 + second ** 2))

    return 0.0


def _inter_energies(model, waters):
    """The Coulomb and the Lennard-Jones energy of the two waters."""
    oxygen, c6, c12 = INTER[model]
    charges = (oxygen, -oxygen / 2, -oxygen / 2)

    coulomb = 0.0
    for charge1, atom1 in zip(charges, waters[0]):
        for charge2, atom2 in zip(charges, waters[1]):
            r = _distance(atom1, atom2)
            assert r < CUTOFF
            coulomb += COULOMB_PREFACTOR * charge1 * charge2 * (
                1 / r - 1 / CUTOFF - (CUTOFF - r) / CUTOFF ** 2)

    def energy(r):
        return c12 / r ** 12 + c6 / r ** 6

    r = _distance(waters[0][0], waters[1][0])
    cutoff_force = 12 * c12 / CUTOFF ** 13 + 6 * c6 / CUTOFF ** 7
    lennard_jones = (energy(r) - energy(CUTOFF)
                     - cutoff_force * (CUTOFF - r))

    return coulomb, lennard_jones


def _total_energy(intra, inter, atoms):
    waters = (atoms[:3], atoms[3:])
    return (sum(_inter_energies(inter, waters))
            + sum(_intra_energy(intra, water) for water in waters))


def _forces(intra, inter, atoms, step=1e-4):
    """Minus the derivative of the total energy (five-point stencil)."""
    forces = []
    for atom in range(len(atoms)):
        for axis in range(3):
            energies = {}
            for shift in (-2, -1, 1, 2):
                moved = [list(position) for position in atoms]
                moved[atom][axis] += shift * step
                energies[shift] = _total_energy(intra, inter, moved)
            forces.append(-(energies[-2] - 8 * energies[-1]
                            + 8 * energies[1] - energies[2]) / (12 * step))
    return forces


def _waters(oh_distances, hh_distance, shift=0.0):
    """Two waters with these O-H distances and the angle that the mean O-H
    distance and the H-H distance give; the second one is turned. Both are
    moved by `shift` along x."""
    second_oxygen = SECOND_OXYGEN
    half = math.asin(hh_distance / sum(oh_distances))
    first, second = oh_distances
    x1, y1 = first * math.cos(half), first * math.sin(half)
    x2, y2 = second * math.cos(half), -second * math.sin(half)

    atoms = [
        [0.0, 0.0, 0.0], [x1, y1, 0.0], [x2, y2, 0.0],
        list(second_oxygen),
        [second_oxygen[0] + y1, second_oxygen[1], second_oxygen[2] + x1],
        [second_oxygen[0] + y2, second_oxygen[1], second_oxygen[2] + x2],
    ]

    return [[x + shift, y, z] for x, y, z in atoms]


def _run(intra, inter, atoms, velocities=None, replacements=()):
    charge = INTER[inter][0]
    pathlib.Path("moldescriptor.dat").write_text(
        f"Water_Type 1\nH2O 3 0.0\nO 0 {charge} 0\n"
        f"H 1 {-charge / 2} 1\nH 1 {-charge / 2} 1\n")

    lines = [f"Box {BOX} {BOX} {BOX}", "Step 0"]
    for index, position in enumerate(atoms):
        velocity = velocities[index] if velocities else (0.0, 0.0, 0.0)
        numbers = " ".join(f"{value:.12f}" for value in position)
        speeds = " ".join(f"{value:.6e}" for value in velocity)
        lines.append(f"{'OHH'[index % 3]} {index % 3 + 1} 1 {numbers} "
                     f"{speeds} 0.0 0.0 0.0")
    pathlib.Path("start.rst").write_text("\n".join(lines) + "\n")

    text = pathlib.Path("run.in").read_text()
    for old, new in (("INTRA", intra), ("INTER", inter), *replacements):
        assert old in text
        text = text.replace(old, new)
    pathlib.Path("water.in").write_text(text)

    _, stderr = execute_pq("water.in")

    assert stderr == b""


def _energies():
    """The columns of the first line of the energy file by name."""
    lines = pathlib.Path("water.en").read_text().splitlines()
    header = next(line for line in lines if line.startswith("#STEP")).split()
    row = next(line for line in lines
               if line.strip() and not line.startswith("#")).split()
    return {name.split("[")[0].lstrip("#"): float(value)
            for name, value in zip(header, row)}


def _frames(path):
    """The vectors of every atom of every frame."""
    lines = pathlib.Path(path).read_text().splitlines()
    size = int(lines[0].split()[0])
    return [[[float(value) for value in line.split()[1:4]]
             for line in lines[start + 2:start + 2 + size]]
            for start in range(0, len(lines), size + 2)]


@pytest.mark.parametrize("example_dir", ["water_models/"], indirect=False)
@pytest.mark.parametrize("arrangement", list(SHIFTS))
@pytest.mark.parametrize("cell_list", ["off", "on"])
@pytest.mark.parametrize("intra,inter", MODELS)
def test_the_energies_and_forces_of_a_water_model(
        test_with_data_dir, intra, inter, cell_list, arrangement):
    if intra in RIGID:
        oh_distance, hh_distance = RIGID[intra]
        oh_distances = (oh_distance, oh_distance)
    else:
        # away from the minimum, with two different bonds
        oh_distances, hh_distance = (1.03, 0.95), 1.55
    atoms = _waters(oh_distances, hh_distance, SHIFTS[arrangement])

    _run(intra, inter, atoms, replacements=(
        ("rcoulomb = 9.0;", f"rcoulomb = {CUTOFF}; cell-list = {cell_list}; "
         "cell-number = 5;"),))

    coulomb, lennard_jones = _inter_energies(inter, (atoms[:3], atoms[3:]))
    energies = _energies()
    assert energies["E(COUL)"] == pytest.approx(coulomb, **ENERGY_TOLERANCE)
    assert energies["E(NON-COUL)"] == pytest.approx(
        lennard_jones, **ENERGY_TOLERANCE)
    # the energy of the flexible models has no column of its own here
    assert energies["E(TOT)"] == pytest.approx(
        _total_energy(intra, inter, atoms), **ENERGY_TOLERANCE)

    forces = [value for atom in _frames("water.force")[0] for value in atom]
    assert forces == pytest.approx(
        _forces(intra, inter, atoms), abs=FORCE_TOLERANCE)


@pytest.mark.parametrize("example_dir", ["water_models/"], indirect=False)
@pytest.mark.parametrize("model", list(RIGID))
def test_a_rigid_water_model_keeps_its_geometry(test_with_data_dir, model):
    oh_distance, hh_distance = RIGID[model]
    atoms = _waters((oh_distance + 0.01, oh_distance - 0.005), hh_distance)
    # Angstrom/s, different for every atom
    velocities = [[4e12 * math.sin(3 * atom + axis) for axis in range(3)]
                  for atom in range(6)]

    _run(model, model, atoms, velocities, replacements=(
        ("nstep = 1;", "nstep = 50; shake-iter = 100; rattle-iter = 100;"),
        ("timestep = 0.000001;", "timestep = 1.0;")))

    frames = _frames("water.xyz")
    assert len(frames) == 50
    for frame in frames:
        for oxygen, hydrogen1, hydrogen2 in (frame[:3], frame[3:]):
            assert [_distance(oxygen, hydrogen1),
                    _distance(oxygen, hydrogen2),
                    _distance(hydrogen1, hydrogen2)] == pytest.approx(
                [oh_distance, oh_distance, hh_distance],
                abs=DISTANCE_TOLERANCE)

    moved = max(_distance(before, after)
                for before, after in zip(frames[0], frames[-1]))
    assert moved > 0.05, "the molecules must move"
