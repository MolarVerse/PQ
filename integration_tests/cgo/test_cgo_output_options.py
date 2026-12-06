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

The output options on the `cgo` system (10 steps, NVE). The run is
deterministic, so every variant is compared with a plain run of the same input:

* `output_freq = n` writes every n-th step: the written frames and rows of the
  trajectory, velocity, force, charge, box and instantaneous energy files are
  the frames and rows of that steps in the plain run. The energy and the
  momentum file hold the average over the n steps since the last output
  instead. The restart file is the state of the last step that was written.
  `output_freq = 0` is a dry run: no output file but the log is written.
* `overwrite_output`: without it PQ refuses to run on existing output files and
  leaves them as they are, with it the files are replaced.
* Custom file names (`traj_file`, `output_file`, ...) and the default names
  without `file_prefix`.
* `include_output_metadata`: the step in the comment line of the frames and the
  time step in the header of the energy file; nothing else changes.
* `async_output = off` writes the same files as the default.

The steps of the run are 50001 to 50010: the start file is at step 50000.
"""

import pathlib
import re
import subprocess

import pytest

from conftest import execute_pq

SOURCE = "run-01.in"
START_STEP = 50000
NSTEP = 10
FRAME_FILES = ("xyz", "vel", "force", "chrg")
EXACT_ROW_FILES = ("box", "instant_en")
# averaged over the steps since the last output: file -> (columns, relative
# tolerance); the momentum file has 6 digits, the energy file 18
AVERAGED_ROW_FILES = {"en": (range(1, 8), 1e-12), "mom": (range(6, 9), 1e-4)}
ROW_FILES = EXACT_ROW_FILES + tuple(AVERAGED_ROW_FILES)
DATA_FILES = FRAME_FILES + ROW_FILES + (
    "rst", "info", "instant_en", "stress", "vir")


def _run(prefix, keywords="", freq=None, extra_replacements=()):
    """Run run-01.in with more keywords (and another output_freq); returns the
    stdout and stderr of PQ."""
    text = pathlib.Path(SOURCE).read_text()
    text = re.sub(r"file_prefix\s*=\s*[^;]+;", f"file_prefix = {prefix};", text)
    if freq is not None:
        text = re.sub(r"output_freq\s*=\s*\d+", f"output_freq = {freq}", text)
    assert "integrator = v-verlet;" in text
    text = text.replace("integrator = v-verlet;",
                        f"integrator = v-verlet; {keywords}", 1)
    for old, new in extra_replacements:
        assert old in text
        text = text.replace(old, new, 1)
    pathlib.Path(f"{prefix}.in").write_text(text)

    return execute_pq(f"{prefix}.in")


def _frames(path):
    """The lines of every frame of an xyz-like file."""
    lines = pathlib.Path(path).read_text().splitlines()
    frames = []
    index = 0

    while index < len(lines):
        count = int(lines[index].split()[0])
        frames.append(lines[index:index + count + 2])
        index += count + 2

    return frames


def _without_comment(frame):
    """A frame without its comment line, which holds the metadata."""
    return [frame[0]] + frame[2:]


def _rows(path):
    """The rows of a table file without the comments; the last column of the
    energy files is the loop time, which depends on the machine."""
    rows = [
        line.split()
        for line in pathlib.Path(path).read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if str(path).endswith(("en", "instant_en")):
        rows = [row[:-1] for row in rows]

    return rows


def _read(path):
    return pathlib.Path(path).read_bytes()


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
@pytest.mark.parametrize("freq", [2, 3, 4, 7])
def test_output_freq_writes_every_nth_step(test_with_data_dir, freq):
    _, stderr = _run("plain")
    assert stderr == b""
    _, stderr = _run("freq", freq=freq)
    assert stderr == b""

    steps = list(range(freq, NSTEP + 1, freq))

    for extension in FRAME_FILES:
        plain = _frames(f"plain.{extension}")
        written = _frames(f"freq.{extension}")
        assert len(plain) == NSTEP
        assert written == [plain[step - 1] for step in steps], extension

    for extension in ROW_FILES:
        plain = _rows(f"plain.{extension}")
        written = _rows(f"freq.{extension}")
        assert len(plain) == NSTEP
        assert [int(row[0]) for row in written] == [
            START_STEP + step for step in steps], extension

        if extension in EXACT_ROW_FILES:
            assert written == [plain[step - 1] for step in steps], extension
            continue

        columns, tolerance = AVERAGED_ROW_FILES[extension]
        for row, step in zip(written, steps):
            window = plain[step - freq:step]
            assert len(window) == freq
            for column in columns:
                mean = sum(float(line[column]) for line in window) / freq
                assert float(row[column]) == pytest.approx(
                    mean, rel=tolerance, abs=1e-18), (extension, step, column)

    # the restart file is the state of the last step that was written
    last = steps[-1]
    rst = pathlib.Path("freq.rst").read_text().splitlines()
    step_line = next(line for line in rst if line.startswith("Step"))
    assert int(step_line.split()[1]) == START_STEP + last
    atoms = [line.split() for line in rst
             if line.strip() and line.split()[0] not in ("Step", "Box")
             and not line.startswith("!")]
    frame = _frames("plain.xyz")[last - 1][2:]
    assert len(atoms) == len(frame)
    for atom, line in zip(atoms, frame):
        assert [float(value) for value in atom[3:6]] == pytest.approx(
            [float(value) for value in line.split()[1:4]], abs=1e-7)
    if last == NSTEP:
        assert _read("freq.rst") == _read("plain.rst")


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_output_freq_zero_is_a_dry_run(test_with_data_dir):
    stdout, stderr = _run("dry", freq=0)

    assert stderr == b""
    assert b"PQ ended normally" in stdout
    assert pathlib.Path("dry.log").is_file()
    for extension in DATA_FILES:
        assert not pathlib.Path(f"dry.{extension}").exists(), extension


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_overwrite_output(test_with_data_dir):
    _run("same")
    first = {path.name: _read(path) for path in pathlib.Path(".").glob("same.*")
             if path.suffix != ".in"}
    assert {"same.xyz", "same.log", "same.rst"} <= set(first)

    with pytest.raises(subprocess.CalledProcessError) as error:
        _run("same")

    output = error.value.stdout + error.value.stderr
    assert b"File already exists" in output
    # the refused run leaves the files of the first run as they are
    for name, content in first.items():
        assert _read(name) == content, name

    stdout, stderr = _run("same", "overwrite_output = on;")

    assert stderr == b""
    assert b"PQ ended normally" in stdout
    assert _read("same.xyz") == first["same.xyz"]
    assert _read("same.rst") == first["same.rst"]


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_custom_file_names(test_with_data_dir):
    _run("plain")
    names = {
        "traj_file": ("xyz", "my.xyz"),
        "vel_file": ("vel", "my.vel"),
        "force_file": ("force", "my.force"),
        "energy_file": ("en", "my.en"),
        "restart_file": ("rst", "my.rst"),
        "box_file": ("box", "my.box"),
        "momentum_file": ("mom", "my.mom"),
        "info_file": ("info", "my.info"),
        "output_file": ("log", "my.log"),
    }
    keywords = " ".join(f"{key} = {name};" for key, (_, name) in names.items())

    stdout, stderr = _run("named", keywords)

    assert stderr == b""
    assert b"PQ ended normally" in stdout
    for key, (extension, name) in names.items():
        assert pathlib.Path(name).is_file(), key
        assert not pathlib.Path(f"named.{extension}").exists(), key
    # the files that were not renamed keep the prefix
    for extension in ("chrg", "instant_en", "stress", "vir"):
        assert pathlib.Path(f"named.{extension}").is_file(), extension
    # the content does not depend on the name
    for extension in ("xyz", "vel", "force", "box", "mom"):
        assert _read(f"my.{extension}") == _read(f"plain.{extension}")
    assert _rows("my.en") == _rows("plain.en")


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_default_file_names_without_a_prefix(test_with_data_dir):
    stdout, stderr = _run(
        "unused", extra_replacements=[("file_prefix = unused;", "")])

    assert stderr == b""
    assert b"PQ ended normally" in stdout
    for extension in ("xyz", "vel", "force", "en", "rst", "box", "log"):
        assert pathlib.Path(f"default.{extension}").is_file(), extension


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_include_output_metadata(test_with_data_dir):
    _run("plain")
    stdout, stderr = _run("meta", "include_output_metadata = on;")

    assert stderr == b""
    assert b"PQ ended normally" in stdout

    for extension in FRAME_FILES:
        plain = _frames(f"plain.{extension}")
        meta = _frames(f"meta.{extension}")
        assert len(meta) == len(plain) == NSTEP
        for number, (with_step, without) in enumerate(zip(meta, plain), 1):
            assert re.fullmatch(rf"# step = {START_STEP + number}.*",
                                with_step[1]), (extension, number)
            assert not without[1].startswith("# step"), extension
            assert _without_comment(with_step) == _without_comment(without)

    header = pathlib.Path("meta.en").read_text().splitlines()
    assert "# timestep = 2 fs" in header
    assert "# timestep" not in pathlib.Path("plain.en").read_text()
    assert _rows("meta.en") == _rows("plain.en")
    for extension in ("box", "mom", "instant_en"):
        assert _rows(f"meta.{extension}") == _rows(f"plain.{extension}")
    assert _read("meta.rst") == _read("plain.rst")


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_synchronous_output_writes_the_same_files(test_with_data_dir):
    _run("async")
    stdout, stderr = _run("sync", "async_output = off;")

    assert stderr == b""
    assert b"PQ ended normally" in stdout
    for extension in FRAME_FILES + ("rst", "box", "mom"):
        assert _read(f"sync.{extension}") == _read(f"async.{extension}"), \
            extension
    assert _rows("sync.en") == _rows("async.en")
