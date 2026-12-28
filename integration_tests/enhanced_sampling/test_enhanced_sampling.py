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
Enhanced sampling: harmonic biases on a distance, an angle and a dihedral.

The MM system is two SPC/Fw waters in a box of 24 Angstrom. The second one is
across the periodic boundary in one of the two arrangements, so all CVs need
the minimum image. There is no reference data: the CVs, the bias energy and
its derivative are calculated here, and everything else is compared with the
same run without a bias.

* Runs of one step of 1e-6 fs from rest: nothing moves, so the output belongs
  to the start file. They check the CV, the energy, the forces and the virial.
* Short dynamics check the energy conservation, the averages of the energy
  file, and that CVs without a bias are only watched.
* A QM run (PySCF) checks that the bias is added to the QM forces as well.
* Wrong input has to stop with an error message.
"""

import math
import pathlib
import re
import subprocess

import pytest

from conftest import execute_pq

BOX = 24.0
OUTPUT = "bias.enhanced-sampling"
ENERGY_TOLERANCE = 1e-8         # kcal/mol
FORCE_TOLERANCE = 1e-5          # kcal/mol/Angstrom, numerical derivative
VIRIAL_TOLERANCE = 2e-3         # kcal/mol, the file has five digits

# x of the first oxygen: in the second arrangement the boundary at x = 12 is
# between the two waters (PQ wraps the second one to the other side)
ARRANGEMENTS = {"direct": 0.0, "periodic": 10.6}

# the lines of the CV file; the first atom of an angle is its vertex
CVS = {
    "dist": "dist distance atoms=1,4",
    "bend": "bend angle atoms=2,1,4",
    "tors": "tors dihedral atoms=3,1,4,5",
}
# target (Angstrom or degrees) and k (kcal/mol per Angstrom^2 or rad^2); the
# start values are 2.8 Angstrom, 165 degrees and 150 degrees, so the dihedral
# has to go through 180 degrees
BIASES = {"dist": (3.5, 20.0), "bend": (120.0, 15.0), "tors": (-160.0, 8.0)}


def _atoms(arrangement):
    shift = ARRANGEMENTS[arrangement]
    return [
        [shift, 0.0, 0.0], [0.95 + shift, 0.10, 0.05],
        [-0.30 + shift, 0.95, 0.10],
        [2.75 + shift, -0.10, 0.40], [3.30 + shift, -0.80, 0.75],
        [3.35 + shift, 0.65, 0.60],
    ]


def _difference(first, second):
    """first - second with the minimum image convention"""
    vector = [a - b for a, b in zip(first, second)]
    return [value - BOX * round(value / BOX) for value in vector]


def _dot(first, second):
    return sum(a * b for a, b in zip(first, second))


def _cross(first, second):
    return [first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0]]


def _cv(name, atoms):
    """The value of the CV in Angstrom or degrees."""
    if name == "dist":
        return math.hypot(*_difference(atoms[0], atoms[3]))

    if name == "bend":
        first = _difference(atoms[0], atoms[1])
        second = _difference(atoms[3], atoms[1])
        cosine = _dot(first, second) / (math.hypot(*first)
                                        * math.hypot(*second))
        return math.degrees(math.acos(cosine))

    # the IUPAC sign: positive if the front bond has to turn clockwise
    bond1 = _difference(atoms[0], atoms[2])
    bond2 = _difference(atoms[3], atoms[0])
    bond3 = _difference(atoms[4], atoms[3])
    normal1 = _cross(bond1, bond2)
    normal2 = _cross(bond2, bond3)
    return math.degrees(math.atan2(
        math.hypot(*bond2) * _dot(bond1, normal2), _dot(normal1, normal2)))


def _bias_energy(name, value, target, k):
    delta = value - target
    if name != "dist":
        delta = math.radians((delta + 180.0) % 360.0 - 180.0)
    return 0.5 * k * delta ** 2


def _bias_forces(names, atoms, step=1e-4):
    """Minus the derivative of the bias energy (five-point stencil)."""
    forces = []
    for atom in range(len(atoms)):
        for axis in range(3):
            energies = {}
            for shift in (-2, -1, 1, 2):
                moved = [list(position) for position in atoms]
                moved[atom][axis] += shift * step
                energies[shift] = sum(
                    _bias_energy(name, _cv(name, moved), *BIASES[name])
                    for name in names)
            forces.append(-(energies[-2] - 8 * energies[-1]
                            + 8 * energies[1] - energies[2]) / (12 * step))
    return [forces[index:index + 3] for index in range(0, len(forces), 3)]


def _cv_file(names, biases=None):
    """The text of a CV file; biases is a list of (name, target, k)."""
    if biases is None:
        biases = [(name, *BIASES[name]) for name in names]
    lines = ["CVS", *(CVS[name] for name in names), "END", "BIAS"]
    for name, target, k in biases:
        lines.append(f"harmonic cv={name} target={target} k={k}")
    return "\n".join([*lines, "END"]) + "\n"


def _run(prefix, atoms, cv_file=None, replacements=(), extra=""):
    """Run the two waters; with the text of a CV file enhanced sampling is
    switched on."""
    lines = [f"Box {BOX} {BOX} {BOX}"]
    for index, position in enumerate(atoms):
        numbers = " ".join(f"{value:.12f}" for value in position)
        lines.append(f"{'OHH'[index % 3]} {index % 3 + 1} 1 {numbers}")
    pathlib.Path("start.rst").write_text("\n".join(lines) + "\n")

    text = pathlib.Path("run.in").read_text()
    for old, new in (("PREFIX", prefix), *replacements):
        assert old in text
        text = text.replace(old, new)
    if cv_file is not None:
        pathlib.Path("cv.dat").write_text(cv_file)
        text += "enhanced-sampling = on;\ncv_file = cv.dat;\n"
    pathlib.Path(f"{prefix}.in").write_text(text + extra)

    _, stderr = execute_pq(f"{prefix}.in")

    assert stderr == b""


def _rows(path):
    """The numbers of every line that is not a comment."""
    return [[float(value) for value in line.split()]
            for line in pathlib.Path(path).read_text().splitlines()
            if line.strip() and not line.startswith("#")]


def _energies(prefix):
    """The columns of the energy file by name, one list per column."""
    lines = pathlib.Path(f"{prefix}.en").read_text().splitlines()
    header = next(line for line in lines if line.startswith("#STEP")).split()
    names = [name.split("[")[0].lstrip("#") for name in header]
    return dict(zip(names, map(list, zip(*_rows(f"{prefix}.en")))))


def _frames(path):
    """The vectors of every atom of every frame."""
    lines = pathlib.Path(path).read_text().splitlines()
    size = int(lines[0].split()[0])
    return [[[float(value) for value in line.split()[1:4]]
             for line in lines[start + 2:start + 2 + size]]
            for start in range(0, len(lines), size + 2)]


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
@pytest.mark.parametrize("arrangement", list(ARRANGEMENTS))
@pytest.mark.parametrize(
    "names", [["dist"], ["bend"], ["tors"], ["dist", "bend", "tors"]],
    ids="-".join)
def test_a_harmonic_bias_adds_its_energy_forces_and_virial(
        test_with_data_dir, names, arrangement):
    atoms = _atoms(arrangement)
    atomic = "virial = atomic;\n"
    _run("free", atoms, extra=atomic)
    _run("bias", atoms, _cv_file(names), extra=atomic)

    # step, time, the CVs, the energy of every bias, the sum
    [row] = _rows(OUTPUT)
    values = [_cv(name, atoms) for name in names]
    energies = [_bias_energy(name, value, *BIASES[name])
                for name, value in zip(names, values)]
    assert all(energy > 0.1 for energy in energies)
    assert row[0] == 1
    assert row[2:] == pytest.approx(
        [*values, *energies, sum(energies)], abs=ENERGY_TOLERANCE)

    free, bias = _energies("free"), _energies("bias")
    assert "TOTAL-BIAS" not in free
    assert bias["TOTAL-BIAS"] == pytest.approx(
        [sum(energies)], abs=ENERGY_TOLERANCE)
    assert bias["E(TOT)"][0] - free["E(TOT)"][0] == pytest.approx(
        sum(energies), abs=ENERGY_TOLERANCE)

    expected = _bias_forces(names, atoms)
    added = [[after - before for before, after in zip(*pair)]
             for pair in zip(_frames("free.force")[0],
                             _frames("bias.force")[0])]
    for force, expected_force in zip(added, expected):
        assert force == pytest.approx(expected_force, abs=FORCE_TOLERANCE)

    # the atomic virial: sum of r_i (x) F_i with r_i relative to an atom
    virial = [0.0] * 9
    for position, force in zip(atoms, expected):
        vector = _difference(position, atoms[0])
        for index in range(9):
            virial[index] += vector[index // 3] * force[index % 3]
    added_virial = [after - before for before, after in zip(
        _rows("free.vir")[0][1:], _rows("bias.vir")[0][1:])]
    assert added_virial == pytest.approx(virial, abs=VIRIAL_TOLERANCE)


MASSES = {"O": 15.9994, "H": 1.00794}


def _gyration_radius(atoms, mass_weighted, indices=None):
    """Radius of gyration of the atoms with the 0-based indices (all atoms by
    default); the first one is the reference of the minimum image."""
    indices = list(range(len(atoms))) if indices is None else indices
    weights = [MASSES["OHH"[index % 3]] if mass_weighted else 1.0
               for index in indices]
    total = sum(weights)
    relative = [_difference(atoms[index], atoms[indices[0]])
                for index in indices]
    center = [sum(weight * vector[axis]
                  for weight, vector in zip(weights, relative)) / total
              for axis in range(3)]
    return math.sqrt(sum(
        weight * sum((vector[axis] - center[axis]) ** 2 for axis in range(3))
        for weight, vector in zip(weights, relative)) / total)


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
@pytest.mark.parametrize("arrangement", list(ARRANGEMENTS))
@pytest.mark.parametrize("mass_weighted", [False, True])
def test_a_gyration_radius_is_biased_like_a_distance(
        test_with_data_dir, arrangement, mass_weighted):
    """The value, the energy and the forces of a harmonic bias on the radius of
    gyration of both waters, with the second one across the boundary."""
    atoms = _atoms(arrangement)
    target, k = 3.5, 20.0
    # the masses of the reference are rounded: looser than the exact case
    tolerance = 2e-3 if mass_weighted else ENERGY_TOLERANCE
    force_tolerance = 2e-3 if mass_weighted else FORCE_TOLERANCE

    cv_file = (f"CVS\nrg gyrationradius atoms=1-6 "
               f"mass_weighted={str(mass_weighted).lower()}\nEND\n"
               f"BIAS\nharmonic cv=rg target={target} k={k}\nEND\n")
    _run("free", atoms)
    _run("bias", atoms, cv_file)

    [row] = _rows(OUTPUT)
    value = _gyration_radius(atoms, mass_weighted)
    energy = 0.5 * k * (value - target) ** 2
    assert energy > 0.1
    assert row[2:] == pytest.approx([value, energy, energy], abs=tolerance)

    step, expected = 1e-4, []
    for atom in range(len(atoms)):
        for axis in range(3):
            energies = {}
            for shift in (-2, -1, 1, 2):
                moved = [list(position) for position in atoms]
                moved[atom][axis] += shift * step
                radius = _gyration_radius(moved, mass_weighted)
                energies[shift] = 0.5 * k * (radius - target) ** 2
            expected.append(-(energies[-2] - 8 * energies[-1]
                              + 8 * energies[1] - energies[2]) / (12 * step))
    added = [after - before
             for pair in zip(_frames("free.force")[0],
                             _frames("bias.force")[0])
             for before, after in zip(*pair)]
    assert added == pytest.approx(expected, abs=force_tolerance)
    # the bias is internal: the forces of the radius add up to zero
    for axis in range(3):
        assert sum(added[axis::3]) == pytest.approx(0.0, abs=1e-6)


DYNAMICS = (("nstep = 1;", "nstep = 400;"),
            ("timestep = 0.000001;", "timestep = 0.25;"))


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
def test_the_total_energy_with_a_bias_is_conserved(test_with_data_dir):
    """The energy goes from the biases into the motion and back; the sum only
    stays constant if the forces belong to the bias energy of the output."""
    _run("bias", _atoms("periodic"), _cv_file(list(CVS)), DYNAMICS)

    energies = _energies("bias")
    total, bias = energies["E(TOT)"], energies["TOTAL-BIAS"]

    assert len(total) == 400
    assert max(bias) - min(bias) > 5.0
    assert max(total) - min(total) < 0.01 * (max(bias) - min(bias))


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
def test_the_energy_file_averages_and_the_cv_file_does_not(
        test_with_data_dir):
    """Every 5 steps the energy file has the mean of the bias energy and the
    enhanced sampling file the values of that step."""
    names = list(CVS)
    _run("bias", _atoms("direct"), _cv_file(names), DYNAMICS)
    every_step = _rows(OUTPUT)
    _run("rare", _atoms("direct"), _cv_file(names),
         (*DYNAMICS, ("output_freq = 1;", "output_freq = 5;")),
         extra="enhanced-sampling-output = cvs.out;\n")

    rows = _rows("cvs.out")
    assert len(rows) == len(every_step) // 5
    assert not pathlib.Path("rare.enhanced-sampling").exists()
    for row, expected in zip(rows, every_step[4::5]):
        assert row == pytest.approx(expected, abs=ENERGY_TOLERANCE)

    averages = _energies("rare")["TOTAL-BIAS"]
    for index, average in enumerate(averages):
        block = [row[-1] for row in every_step[5 * index:5 * index + 5]]
        assert average == pytest.approx(
            sum(block) / 5, abs=ENERGY_TOLERANCE)


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
def test_every_cv_is_written_once_and_the_biases_are_numbered(
        test_with_data_dir):
    """The CVs are in the order of the file, with or without a bias, and two
    biases on the same CV have their own columns."""
    atoms = _atoms("direct")
    names = ["tors", "dist", "bend"]
    biases = [("dist", 3.5, 20.0), ("bend", 120.0, 15.0), ("dist", 2.5, 4.25)]
    _run("bias", atoms, _cv_file(names, biases))

    lines = pathlib.Path(OUTPUT).read_text().splitlines()
    assert lines[:4] == [
        "# bias 1: harmonic cv=dist target=3.5 Angstrom "
        "k=20 kcal/mol/Angstrom^2",
        "# bias 2: harmonic cv=bend target=120 deg k=15 kcal/mol/rad^2",
        "# bias 3: harmonic cv=dist target=2.5 Angstrom "
        "k=4.25 kcal/mol/Angstrom^2",
        "# step time[ps] tors[deg] dist[Angstrom] bend[deg] "
        "bias_1_dist[kcal/mol] bias_2_bend[kcal/mol] bias_3_dist[kcal/mol] "
        "bias_total[kcal/mol]"]

    [row] = _rows(OUTPUT)
    energies = [_bias_energy(name, _cv(name, atoms), target, k)
                for name, target, k in biases]
    assert row[2:] == pytest.approx(
        [*(_cv(name, atoms) for name in names), *energies, sum(energies)],
        abs=ENERGY_TOLERANCE)
    assert _energies("bias")["TOTAL-BIAS"] == pytest.approx(
        [sum(energies)], abs=ENERGY_TOLERANCE)


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
def test_cvs_without_a_bias_are_only_watched(test_with_data_dir):
    """Without a section BIAS the CVs are written along a trajectory that they
    do not change, and a CV file is ignored while enhanced sampling is off."""
    names = list(CVS)
    cv_file = "\n".join(["CVS", *CVS.values(), "END"]) + "\n"
    _run("free", _atoms("periodic"), replacements=DYNAMICS)
    _run("bias", _atoms("periodic"), cv_file, DYNAMICS)
    pathlib.Path(OUTPUT).rename("watched")
    _run("off", _atoms("periodic"), replacements=DYNAMICS,
         extra="enhanced-sampling = off; cv_file = cv.dat;\n")

    for prefix in ("bias", "off"):
        for extension in ("xyz", "vel", "force"):
            assert (pathlib.Path(f"{prefix}.{extension}").read_text()
                    == pathlib.Path(f"free.{extension}").read_text())
    assert "TOTAL-BIAS" not in _energies("off")
    assert not pathlib.Path("off.enhanced-sampling").exists()

    rows, frames = _rows("watched"), _frames("free.xyz")
    assert len(rows) == len(frames)
    for row, atoms in zip(rows, frames):
        # the coordinates have 8 digits
        assert row[2:5] == pytest.approx(
            [_cv(name, atoms) for name in names], abs=1e-5)
        assert row[5:] == [0.0]   # the sum of no biases


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
@pytest.mark.parametrize("arrangement", list(ARRANGEMENTS))
def test_the_atoms_of_a_gyration_radius_are_lists_and_ranges(
        test_with_data_dir, arrangement):
    """Lists and ranges select the atoms, the order of the atoms (and so the
    reference atom) does not matter, and without mass_weighted all atoms have
    the same weight."""
    atoms = _atoms(arrangement)
    groups = {"all": ("1-6", [0, 1, 2, 3, 4, 5]),
              "mixed": ("1,3-5", [0, 2, 3, 4]),
              "shuffled": ("5,1,4,3", [4, 0, 3, 2])}
    lines = ["CVS"]
    for name, (selection, _) in groups.items():
        lines.append(f"{name} gyrationradius atoms={selection}")
        lines.append(f"{name}_m gyrationradius atoms={selection} "
                     "mass_weighted=true")
    _run("bias", atoms, "\n".join([*lines, "END"]) + "\n")

    [row] = _rows(OUTPUT)
    values = dict(zip(
        [f"{name}{suffix}" for name in groups for suffix in ("", "_m")],
        row[2:]))
    for name, (_, indices) in groups.items():
        assert values[name] == pytest.approx(
            _gyration_radius(atoms, False, indices), abs=ENERGY_TOLERANCE)
        assert values[f"{name}_m"] == pytest.approx(
            _gyration_radius(atoms, True, indices), abs=2e-3)

    assert values["shuffled"] == pytest.approx(
        values["mixed"], abs=ENERGY_TOLERANCE)
    assert values["shuffled_m"] == pytest.approx(
        values["mixed_m"], abs=ENERGY_TOLERANCE)
    # another group, so another radius
    assert abs(values["mixed"] - values["all"]) > 1e-2


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
def test_a_gyration_radius_is_written_with_its_unit_among_other_cvs(
        test_with_data_dir):
    """The gyration radius is a length: Angstrom in the header and in the
    description of its bias, and the groups can be a molecule each."""
    atoms = _atoms("direct")
    cv_file = ("CVS\n"
               "rg1 gyrationradius atoms=1-3 mass_weighted=true\n"
               "dist distance atoms=1,4\n"
               "rg2 gyrationradius atoms=4-6\n"
               "END\n"
               "BIAS\n"
               "harmonic cv=rg1 target=1.5 k=10\n"
               "harmonic cv=rg2 target=0.1 k=4.25\n"
               "END\n")
    _run("bias", atoms, cv_file)

    lines = pathlib.Path(OUTPUT).read_text().splitlines()
    assert lines[:3] == [
        "# bias 1: harmonic cv=rg1 target=1.5 Angstrom "
        "k=10 kcal/mol/Angstrom^2",
        "# bias 2: harmonic cv=rg2 target=0.1 Angstrom "
        "k=4.25 kcal/mol/Angstrom^2",
        "# step time[ps] rg1[Angstrom] dist[Angstrom] rg2[Angstrom] "
        "bias_1_rg1[kcal/mol] bias_2_rg2[kcal/mol] bias_total[kcal/mol]"]

    [row] = _rows(OUTPUT)
    rg1 = _gyration_radius(atoms, True, [0, 1, 2])
    rg2 = _gyration_radius(atoms, False, [3, 4, 5])
    energies = [0.5 * 10.0 * (rg1 - 1.5) ** 2, 0.5 * 4.25 * (rg2 - 0.1) ** 2]
    assert row[2:] == pytest.approx(
        [rg1, _cv("dist", atoms), rg2, *energies, sum(energies)], abs=2e-3)


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
def test_the_total_energy_with_a_gyration_bias_is_conserved(
        test_with_data_dir):
    """The forces of the radius of gyration belong to its bias energy, also
    for a group across the periodic boundary, and mass weighting and
    geometrical center both conserve the energy."""
    for mass_weighted in ("true", "false"):
        cv_file = ("CVS\nrg gyrationradius atoms=1-6 "
                   f"mass_weighted={mass_weighted}\nEND\n"
                   "BIAS\nharmonic cv=rg target=3.5 k=20\nEND\n")
        _run(f"rg{mass_weighted}", _atoms("periodic"), cv_file, DYNAMICS)

        energies = _energies(f"rg{mass_weighted}")
        total, bias = energies["E(TOT)"], energies["TOTAL-BIAS"]

        assert len(total) == 400
        assert max(bias) - min(bias) > 1.0
        assert max(total) - min(total) < 0.01 * (max(bias) - min(bias))


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
def test_a_gyration_radius_without_a_bias_is_only_watched(test_with_data_dir):
    """Along a trajectory the written radius is the one of the written
    coordinates, and the bias that is not there changes nothing."""
    cv_file = ("CVS\nrg gyrationradius atoms=1-6\n"
               "rgm gyrationradius atoms=1-6 mass_weighted=true\nEND\n")
    _run("free", _atoms("periodic"), replacements=DYNAMICS)
    _run("bias", _atoms("periodic"), cv_file, DYNAMICS)

    for extension in ("xyz", "vel", "force"):
        assert (pathlib.Path(f"bias.{extension}").read_text()
                == pathlib.Path(f"free.{extension}").read_text())

    rows, frames = _rows(OUTPUT), _frames("free.xyz")
    assert len(rows) == len(frames) == 400
    for row, atoms in zip(rows, frames):
        assert row[2] == pytest.approx(
            _gyration_radius(atoms, False), abs=1e-5)
        assert row[3] == pytest.approx(
            _gyration_radius(atoms, True), abs=2e-3)
        assert row[4:] == [0.0]


@pytest.mark.parametrize("example_dir", ["pyscf/"], indirect=False)
def test_a_bias_acts_on_a_qm_run(test_with_data_dir):
    """Malondialdehyde with Hartree-Fock: the bias on the O-O distance pulls
    the two atoms in the first step, and the QM forces stay the same."""
    text = pathlib.Path("run-01.in").read_text()
    text = re.sub(r"nstep\s*=\s*\d+", "nstep = 1", text)
    text = re.sub(r"timestep\s*=\s*[0-9.]+", "timestep = 0.000001", text)
    pathlib.Path("cv.dat").write_text(
        "CVS\noxygens distance atoms=7,8\nEND\n"
        "BIAS\nharmonic cv=oxygens target=2.0 k=100.0\nEND\n")
    for prefix, extra in (
            ("free", ""),
            ("bias", "enhanced-sampling = on; cv_file = cv.dat;\n")):
        pathlib.Path(f"{prefix}.in").write_text(
            text.replace("malondialdehyde-md-01", prefix) + "\n" + extra)
        _, stderr = execute_pq(f"{prefix}.in")
        assert stderr == b""

    [atoms] = _frames("free.xyz")
    vector = [a - b for a, b in zip(atoms[6], atoms[7])]
    distance = math.hypot(*vector)
    energy = 50.0 * (distance - 2.0) ** 2
    [row] = _rows(OUTPUT)
    assert row[2:] == pytest.approx([distance, energy, energy], abs=1e-5)

    expected = [[0.0] * 3 for _ in atoms]
    for axis in range(3):
        force = -100.0 * (distance - 2.0) * vector[axis] / distance
        expected[6][axis], expected[7][axis] = force, -force
    for before, after, force in zip(
            _frames("free.force")[0], _frames("bias.force")[0], expected):
        assert [b - a for a, b in zip(before, after)] == pytest.approx(
            force, abs=1e-3)


DISTANCE = "CVS\nd distance atoms=1,4\nEND\n"


def _harmonic(text):
    return f"{DISTANCE}BIAS\n{text}\nEND\n"


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
@pytest.mark.parametrize("cv_file, message", [
    ("CVS\nd distance atoms=1,7\nEND\n",
     "CV 'd': atom 7 does not exist - the system has 6 atoms"),
    ("CVS\nd distance atoms=0,1\nEND\n", "indices are 1-based"),
    ("CVS\nd distance atoms=1,1\nEND\n", "appears more than once"),
    ("CVS\nd distance atoms=1,2,3\nEND\n", "expected 2 atoms, got 3"),
    ("CVS\nrg gyrationradius atoms=2\nEND\n",
     "expected at least 2 atoms, got 1"),
    ("CVS\nrg gyrationradius atoms=1-3,2\nEND\n", "appears more than once"),
    ("CVS\nrg gyrationradius atoms=5-2\nEND\n", "before the start index"),
    ("CVS\nrg gyrationradius atoms=1-3 mass_weighted=maybe\nEND\n",
     "invalid value 'maybe' for key 'mass_weighted'"),
    ("CVS\nd distance atoms=1,2 mass_weighted=true\nEND\n",
     "unexpected keys"),
    ("CVS\nd torsion atoms=1,2\nEND\n", "invalid CV type: torsion"),
    ("CVS\nd distance atoms=1,2\nd angle atoms=1,2,3\nEND\n",
     "already exists"),
    ("CVS\nbias_1 distance atoms=1,2\nEND\n", "'bias_1' is reserved"),
    ("CVS\nd distance atoms=1,2\n", "ended abnormally"),
    (_harmonic("harmonic cv=x target=3 k=1"),
     "Line 5: the bias uses the CV 'x', which is not defined"),
    (_harmonic("harmonic cv=d target=3"), "missing required key 'k'"),
    (_harmonic("harmonic cv=d target=3 k=1kcal"), "invalid value '1kcal'"),
    (_harmonic("harmonic cv=d target=3 k=-1"),
     "Line 5: the force constant k of a harmonic bias must not be negative"),
    (_harmonic("harmonic cv=d target=-3 k=1"),
     "Line 5: the target of a bias on a distance must not be negative"),
    ("CVS\na angle atoms=1,2,3\nEND\nBIAS\nharmonic cv=a target=200 k=1\nEND\n",
     "between 0 and 180 degrees, got 200"),
    ("CVS\nt dihedral atoms=3,1,4,5\nEND\n"
     "BIAS\nharmonic cv=t target=400 k=1\nEND\n",
     "between -180 and 360 degrees, got 400"),
    (_harmonic("harmonic cv=d target=3 k=1 width=2"), "unexpected keys"),
    (_harmonic("gaussian cv=d target=3 k=1"), "Invalid bias type 'gaussian'"),
], ids=["atom_out_of_range", "atom_0", "repeated_atom", "number_of_atoms",
        "rg_one_atom", "rg_repeated_atom", "rg_backwards_range",
        "rg_mass_weighted_value", "distance_mass_weighted",
        "cv_type", "repeated_label", "reserved_label", "missing_end",
        "unknown_cv", "missing_k", "value", "negative_k", "distance_target",
        "angle_target", "dihedral_target", "unknown_key", "bias_type"])
def test_a_wrong_cv_file_stops_with_an_error(
        test_with_data_dir, cv_file, message):
    _assert_error(message, cv_file)


@pytest.mark.parametrize(
    "example_dir", ["enhanced_sampling/"], indirect=False)
def test_enhanced_sampling_needs_md_and_a_cv_file(test_with_data_dir):
    _assert_error("enhanced-sampling = on needs a CV file", extra="enhanced-sampling = on;\n")
    _assert_error(
        "only be used with MD job types", DISTANCE,
        replacements=(("jobtype = mm-md;", "jobtype = mm-opt;"),
                      ("integrator = v-verlet;", "")))


def _assert_error(message, *args, **kwargs):
    with pytest.raises(subprocess.CalledProcessError) as error:
        _run("error", _atoms("direct"), *args,
             extra="overwrite_output = on;\n" + kwargs.pop("extra", ""),
             **kwargs)
    output = (error.value.stdout + error.value.stderr).decode()
    assert message in " ".join(output.split())
