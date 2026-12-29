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

Distance constraints (`distance-constraints = on`, the `DIST_CONSTRAINTS`
section of the topology file) in MM-MD. Despite the name they are flat-bottom harmonic
restraints: between `lower_distance` and `upper_distance` of two atoms nothing
happens, outside the distance is pulled back with a force constant
`k(t) = k0 + dk/dt * t` (kcal/mol/Angstrom^2 and per fs), where `t` is the time
of the step. The energy is `k / 2 * (distance to the bound)^2`, written to the
energy file as `LOWER-DIST-CONSTR` and `UPPER-DIST-CONSTR`.

The test system is one O-H pair without any other interaction: a topology with
the distance constraint only, no bond, no charges. The run (NVE, velocity
Verlet) is compared with a model of it, step by step: the positions of the
written frames and both energies. The runs reach both bounds, several times.
"""

import math
import pathlib
import re
import subprocess

import pytest

from conftest import execute_pq

MASS_O = 15.9994            # g/mol, include/config/atomMassMap.hpp
MASS_H = 1.00794
# acceleration of a force of 1 kcal/mol/Angstrom on 1 g/mol, in Angstrom/fs^2
ACCELERATION = 4.184e-4
NSTEP = 200
TIME_STEP = 0.5             # fs
POSITION_TOLERANCE = 5e-8   # Angstrom; the xyz file has 8 decimals
ENERGY_TOLERANCE = 1e-8     # kcal/mol

# the positions of O and H in Angstrom and their distance
GEOMETRIES = {
    "stretched": ((-0.3, -0.4, -0.5), (0.5, 0.4, 0.7)),    # 1.65
    "compressed": ((0.0, 0.0, 0.0), (0.3, 0.4, 0.0)),      # 0.5
    "inside": ((0.0, 0.0, 0.0), (0.6, 0.8, 0.0)),          # 1.0
}
LOWER = 0.9
UPPER = 1.1


def _write_start_file(geometry):
    oxygen, hydrogen = GEOMETRIES[geometry]
    text = pathlib.Path("start.rst").read_text()
    for name, number, position in (("O", 1, oxygen), ("H", 2, hydrogen)):
        coordinates = " ".join(str(value) for value in position)
        text, count = re.subn(
            rf"^{name} {number} 1 .*$", f"{name} {number} 1 {coordinates} "
            "0.0 0.0 0.0 0.0 0.0 0.0", text, flags=re.MULTILINE)
        assert count == 1
    pathlib.Path("start.rst").write_text(text)


def _run(prefix, geometry="stretched", topology="1 2 0.9 1.1 100.0 0.5",
         constraints="on"):
    """Run run.in with this start geometry and DIST_CONSTRAINTS line."""
    _write_start_file(geometry)
    pathlib.Path(f"{prefix}.top").write_text(
        f"DIST_CONSTRAINTS\n{topology}\nEND\n")
    text = pathlib.Path("run.in").read_text()
    text = text.replace("file_prefix = dc;", f"file_prefix = {prefix};")
    text = text.replace("topology_file = topology.top;",
                        f"topology_file = {prefix}.top;")
    text = text.replace("distance-constraints = on;",
                        f"distance-constraints = {constraints};"
                        if constraints else "")
    pathlib.Path(f"{prefix}.in").write_text(text)

    return execute_pq(f"{prefix}.in")


def _positions(prefix):
    """The positions of O and H of every frame."""
    lines = pathlib.Path(f"{prefix}.xyz").read_text().splitlines()
    frames = []
    for index in range(0, len(lines), 4):
        assert lines[index].split()[0] == "2"
        atoms = lines[index + 2:index + 4]
        frames.append(tuple(
            tuple(float(value) for value in atom.split()[1:4])
            for atom in atoms))

    return frames


def _energies(prefix):
    """The lower and the upper restraint energy of every step."""
    lines = pathlib.Path(f"{prefix}.en").read_text().splitlines()
    header = next(line for line in lines if line.startswith("#STEP")).split()
    lower = header.index("LOWER-DIST-CONSTR[kcal_mol-1]")
    upper = header.index("UPPER-DIST-CONSTR[kcal_mol-1]")
    rows = [line.split() for line in lines
            if line.strip() and not line.startswith("#")]

    return [(float(row[lower]), float(row[upper])) for row in rows]


def model(geometry, lower, upper, spring, spring_rate):
    """Velocity Verlet for the two atoms with the restraint as the only force:
    the positions and the two energies of every step. The first half step has
    no force: the restraint starts at the first step."""
    positions = [list(atom) for atom in GEOMETRIES[geometry]]
    velocities = [[0.0] * 3 for _ in range(2)]
    accelerations = [[0.0] * 3 for _ in range(2)]
    masses = (MASS_O, MASS_H)
    steps = []

    for step in range(1, NSTEP + 1):
        for atom in range(2):
            for axis in range(3):
                velocities[atom][axis] += (
                    0.5 * TIME_STEP * accelerations[atom][axis])
                positions[atom][axis] += TIME_STEP * velocities[atom][axis]

        separation = [positions[1][axis] - positions[0][axis]
                      for axis in range(3)]
        distance = math.sqrt(sum(value * value for value in separation))
        constant = spring + spring_rate * step * TIME_STEP
        force = [0.0] * 3
        lower_energy = upper_energy = 0.0
        if distance < lower:
            delta = lower - distance
            lower_energy = 0.5 * constant * delta * delta
            force = [-constant * delta * value / distance
                     for value in separation]
        elif distance > upper:
            delta = distance - upper
            upper_energy = 0.5 * constant * delta * delta
            force = [constant * delta * value / distance
                     for value in separation]

        for axis in range(3):
            accelerations[0][axis] = ACCELERATION * force[axis] / masses[0]
            accelerations[1][axis] = -ACCELERATION * force[axis] / masses[1]
        for atom in range(2):
            for axis in range(3):
                velocities[atom][axis] += (
                    0.5 * TIME_STEP * accelerations[atom][axis])

        steps.append((tuple(tuple(atom) for atom in positions),
                      lower_energy, upper_energy))

    return steps


@pytest.mark.parametrize("example_dir", ["distance_constraints/"],
                         indirect=False)
@pytest.mark.parametrize(
    "geometry, spring, spring_rate",
    [
        ("stretched", 100.0, 0.5),    # from outside the upper bound
        ("compressed", 100.0, 0.5),   # from outside the lower bound
        ("stretched", 50.0, 0.0),     # a constant force constant
        ("stretched", 0.0, 2.0),      # a force constant that grows from 0
    ],
)
def test_the_restraint_follows_the_model(
        test_with_data_dir, geometry, spring, spring_rate):
    _, stderr = _run("dc", geometry,
                     f"1 2 {LOWER} {UPPER} {spring} {spring_rate}")

    assert stderr == b""

    expected = model(geometry, LOWER, UPPER, spring, spring_rate)
    positions = _positions("dc")
    energies = _energies("dc")
    assert len(positions) == len(energies) == NSTEP

    for step, (frame, (lower, upper), (want, want_lower, want_upper)) in (
            enumerate(zip(positions, energies, expected), start=1)):
        for atom in range(2):
            assert frame[atom] == pytest.approx(
                want[atom], abs=POSITION_TOLERANCE), f"step {step}, atom {atom}"
        assert lower == pytest.approx(want_lower, abs=ENERGY_TOLERANCE), step
        assert upper == pytest.approx(want_upper, abs=ENERGY_TOLERANCE), step

    # every run swings between the bounds: it is pulled back from both sides
    assert max(lower for lower, _ in energies) > 1.0
    assert max(upper for _, upper in energies) > 1.0


@pytest.mark.parametrize("example_dir", ["distance_constraints/"],
                         indirect=False)
def test_nothing_happens_between_the_bounds(test_with_data_dir):
    _, stderr = _run("dc", "inside")

    assert stderr == b""
    start = GEOMETRIES["inside"]
    for frame in _positions("dc"):
        for atom in range(2):
            assert frame[atom] == pytest.approx(start[atom], abs=1e-12)
    assert _energies("dc") == [(0.0, 0.0)] * NSTEP


@pytest.mark.parametrize("example_dir", ["distance_constraints/"],
                         indirect=False)
def test_distance_constraints_are_off_by_default(test_with_data_dir):
    _, stderr = _run("dc", constraints=None)

    assert stderr == b""
    start = GEOMETRIES["stretched"]
    for frame in _positions("dc"):
        for atom in range(2):
            assert frame[atom] == pytest.approx(start[atom], abs=1e-12)
    header = next(line for line in
                  pathlib.Path("dc.en").read_text().splitlines()
                  if line.startswith("#STEP"))
    assert "DIST-CONSTR" not in header


@pytest.mark.parametrize("example_dir", ["distance_constraints/"],
                         indirect=False)
@pytest.mark.parametrize(
    "topology, message",
    [
        ("1 2 1.1 0.9 100.0 0.0",
         b"lower distance cannot be greater than upper distance"),
        ("1 1 0.9 1.1 100.0 0.0", b"atoms cannot be the same"),
        ("1 3 0.9 1.1 100.0 0.0",
         b"Atom index GlobalAtomIndex(3) out of range - total number of atoms: 2"),
    ],
    ids=["lower_above_upper", "same_atom", "atom_out_of_range"],
)
def test_invalid_distance_constraints_are_refused(
        test_with_data_dir, topology, message):
    with pytest.raises(subprocess.CalledProcessError) as error:
        _run("dc", topology=topology)

    assert error.value.returncode != 0
    assert message in error.value.stdout + error.value.stderr
