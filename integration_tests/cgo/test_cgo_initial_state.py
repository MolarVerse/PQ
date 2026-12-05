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

The initial state of an MD run on the `cgo` system: the velocities that PQ draws
(`init_velocities`, `random_seed`) and the box that it infers (`density`).

* `init_velocities = true` draws velocities from a Maxwell-Boltzmann
  distribution at the target temperature if the start file has none (all zero),
  keeps those of the start file otherwise; `force` always draws. The drawn
  velocities have exactly the target temperature. To see the temperature of the
  start and not of the run, the time step of these runs is tiny.
* Without `init_velocities` a start file without velocities starts at 0 K, and
  PQ warns unless the start temperature is 0 K.
* `random_seed`: the same seed gives the same run bit for bit, another seed or
  none another run.
* `density` infers a cubic box from the total mass of the atoms. It is ignored
  if the start file has a box.

The start files are made from the one of `cgo`: the same without velocities, and
without the box.
"""

import pathlib
import re

import pytest

from conftest import execute_pq

SOURCE = "run-01.in"
START_FILE = "cgo-mm-00.rst"
NO_VELOCITIES = "novelocities.rst"
NO_BOX = "nobox.rst"
TARGET = 300.0
TINY_TIME_STEP = 1e-5     # fs
TEMPERATURE_ATOL = 1e-3   # K; the temperature of the start is exact to 1e-4
AVOGADRO = 6.02214076e23
# the atoms of the system with their masses in g/mol (include/config/
# atomMassMap.hpp)
ATOMS = {"O": (975, 15.9994), "Ce": (450, 140.116), "Gd": (50, 157.25)}
INITIAL_BOX_LENGTH = 27.44205774028026


def _write_start_files():
    """The start file without velocities and the one without a box."""
    without_velocities = []
    without_box = []
    for line in pathlib.Path(START_FILE).read_text().split("\n"):
        fields = line.split()
        if len(fields) >= 9 and fields[0] not in ("Step", "Box"):
            fields[6:9] = ["0", "0", "0"]
            without_velocities.append(" ".join(fields))
        else:
            without_velocities.append(line)
        if not line.startswith("Box"):
            without_box.append(line)
    pathlib.Path(NO_VELOCITIES).write_text("\n".join(without_velocities))
    pathlib.Path(NO_BOX).write_text("\n".join(without_box))


def _run(prefix, keywords="", start_file=START_FILE, tiny=False):
    """Run run-01.in with more keywords; returns stdout and stderr."""
    text = pathlib.Path(SOURCE).read_text()
    text = re.sub(r"file_prefix\s*=\s*[^;]+", f"file_prefix = {prefix}", text)
    text = re.sub(r"start_file\s*=\s*[^;]+", f"start_file = {start_file}", text)
    if tiny:
        text = re.sub(r"timestep\s*=\s*[0-9.]+", f"timestep = {TINY_TIME_STEP}",
                      text)
    assert "integrator = v-verlet;" in text
    text = text.replace("integrator = v-verlet;",
                        f"integrator = v-verlet; {keywords}", 1)
    pathlib.Path(f"{prefix}.in").write_text(text)

    return execute_pq(f"{prefix}.in")


def _temperatures(prefix):
    return [
        float(line.split()[1])
        for line in pathlib.Path(f"{prefix}.en").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def _energy_rows(prefix):
    """The rows of the energy file without the loop time."""
    return [
        line.split()[:-1]
        for line in pathlib.Path(f"{prefix}.en").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def _read(prefix, extension):
    return pathlib.Path(f"{prefix}.{extension}").read_bytes()


def _box_length(prefix):
    """The three box lengths in the header of the first frame."""
    header = pathlib.Path(f"{prefix}.xyz").read_text().split("\n")[0].split()
    lengths = [float(value) for value in header[1:4]]
    assert lengths[0] == lengths[1] == lengths[2]

    return lengths[0]


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_init_velocities_start_at_the_target_temperature(
        test_with_data_dir, seed):
    _write_start_files()

    _, stderr = _run(
        "drawn", f"temp = {TARGET}; init_velocities = true; "
        f"random_seed = {seed};", NO_VELOCITIES, tiny=True)

    assert stderr == b""
    assert _temperatures("drawn")[0] == pytest.approx(
        TARGET, abs=TEMPERATURE_ATOL)


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_no_velocities_without_init_velocities_start_at_zero_kelvin(
        test_with_data_dir):
    _write_start_files()
    zero_warning = f'All velocities in "{NO_VELOCITIES}" are zero'.encode()

    stdout, stderr = _run("cold", f"temp = {TARGET};", NO_VELOCITIES,
                          tiny=True)

    assert stderr == b""
    assert _temperatures("cold")[0] == pytest.approx(0.0, abs=TEMPERATURE_ATOL)
    assert zero_warning in stdout

    # no warning if the start temperature is 0 K: that is what is asked for
    stdout, _ = _run("cold0", f"start_temp = 0.0; temp = {TARGET};",
                     NO_VELOCITIES, tiny=True)

    assert _temperatures("cold0")[0] == pytest.approx(
        0.0, abs=TEMPERATURE_ATOL)
    assert zero_warning not in stdout


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_init_velocities_true_keeps_the_velocities_of_the_start_file(
        test_with_data_dir):
    _run("plain")
    _run("true", f"temp = {TARGET}; init_velocities = true;")

    for extension in ("xyz", "vel", "force"):
        assert _read("true", extension) == _read("plain", extension), extension
    assert _energy_rows("true") == _energy_rows("plain")


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_init_velocities_force_replaces_the_velocities_of_the_start_file(
        test_with_data_dir):
    _run("plain", tiny=True)
    _run("forced", f"temp = {TARGET}; init_velocities = force; random_seed = 3;",
         tiny=True)

    assert _temperatures("plain")[0] > 900.0, "the start file is hot"
    assert _temperatures("forced")[0] == pytest.approx(
        TARGET, abs=TEMPERATURE_ATOL)
    assert _read("forced", "vel") != _read("plain", "vel")


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_random_seed_gives_the_same_run(test_with_data_dir):
    _write_start_files()
    keywords = f"temp = {TARGET}; init_velocities = true;"

    _run("first", f"{keywords} random_seed = 5;", NO_VELOCITIES)
    _run("again", f"{keywords} random_seed = 5;", NO_VELOCITIES)
    _run("other", f"{keywords} random_seed = 6;", NO_VELOCITIES)

    for extension in ("xyz", "vel", "force"):
        assert _read("again", extension) == _read("first", extension), extension
    assert _energy_rows("again") == _energy_rows("first")
    assert _read("other", "vel") != _read("first", "vel")
    assert _energy_rows("other") != _energy_rows("first")


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_without_a_seed_every_run_draws_other_velocities(test_with_data_dir):
    _write_start_files()
    keywords = f"temp = {TARGET}; init_velocities = true;"

    _run("first", keywords, NO_VELOCITIES)
    _run("second", keywords, NO_VELOCITIES)

    assert _read("second", "vel") != _read("first", "vel")


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
@pytest.mark.parametrize("density", [2.5, 4.0])
def test_density_infers_a_cubic_box(test_with_data_dir, density):
    _write_start_files()
    mass = sum(count * weight for count, weight in ATOMS.values())
    expected = (mass / (density * AVOGADRO) * 1e24) ** (1 / 3)

    _, stderr = _run("dense", f"density = {density};", NO_BOX)

    assert stderr == b""
    assert _box_length("dense") == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_density_is_ignored_if_the_start_file_has_a_box(test_with_data_dir):
    _run("boxed", "density = 2.5;")

    assert _box_length("boxed") == pytest.approx(
        INITIAL_BOX_LENGTH, rel=1e-12)
