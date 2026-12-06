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

The Berendsen manostat of the `cgo` NPT run for every `isotropy` and every
`fixed_axis`, without references: what has to hold is derived from the
equations of the manostat.

At the end of a step the box is scaled with a factor per axis, from the
pressure of that step. With `A = compressibility * time_step / p_relaxation *
(pressure - P)` and the scalar pressure `P` of the `.en` file, the factors mu
of the three axes follow

    isotropic        1 - mu^3                              = A
    anisotropic      (1 - mu_x) + (1 - mu_y) + (1 - mu_z)  = A
    semi-isotropic   (1 - mu_pair^2) + (1 - mu_other)      = A

where the pair are the two axes that are coupled (`xy`, `xz` or `yz`) and have
the same factor. So the test needs the step, the box at the start and after every
step (from the header of the frames of the `.xyz` file, which has all digits)
and the pressure of every step, and checks the factors of `compressibility`,
`p_relaxation` and `pressure` too, which have a part in `A`.

With fixed axes the scaling uses the pressure of the free axes only, which is not
written, so there only the structure is tested: a fixed axis keeps its length, the
others move, and the coupled axes keep the same length. The combinations that
the manostat refuses are tested too.
"""

import pathlib
import re
import subprocess

import pytest

from conftest import execute_pq

SOURCE = "run-01_NPT.in"
START_FILE = "cgo-mm-00.rst"
BERENDSEN = "manostat = berendsen; pressure = 1.013; p_relaxation = 1.0;"
NSTEP = 4
TIME_STEP = 2.0                  # fs, of run-01_NPT.in
DEFAULT_COMPRESSIBILITY = 4.591e-5   # 1/bar
AXES = "xyz"
IDENTITY_TOLERANCE = dict(rel=1e-8, abs=1e-12)


def _write_input(prefix, keywords, relaxation, pressure):
    text = pathlib.Path(SOURCE).read_text()
    assert BERENDSEN in text
    text = text.replace(
        BERENDSEN,
        f"manostat = berendsen; pressure = {pressure}; "
        f"p_relaxation = {relaxation}; {keywords}", 1)
    text = re.sub(r"nstep\s*=\s*\d+", f"nstep = {NSTEP}", text)
    text = re.sub(r"output_freq\s*=\s*\d+", "output_freq = 1", text)
    text = re.sub(r"file_prefix\s*=\s*[^;]+", f"file_prefix = {prefix}", text)
    pathlib.Path(f"{prefix}.in").write_text(text)


def _start_box():
    line = next(line for line in pathlib.Path(START_FILE).read_text()
                .splitlines() if line.startswith("Box"))

    return [float(value) for value in line.split()[1:4]]


def _run(prefix, keywords="", relaxation=0.1, pressure=1.013):
    """Run the NPT input with these keywords; returns the box lengths at the
    start and after every step, and the pressure of every step."""
    _write_input(prefix, keywords, relaxation, pressure)

    _, stderr = execute_pq(f"{prefix}.in")

    assert stderr == b""

    lines = pathlib.Path(f"{prefix}.xyz").read_text().splitlines()
    boxes = [_start_box()]
    index = 0
    while index < len(lines):
        header = lines[index].split()
        boxes.append([float(value) for value in header[1:4]])
        index += int(header[0]) + 2
    assert len(boxes) == NSTEP + 1

    pressures = [
        float(line.split()[2])
        for line in pathlib.Path(f"{prefix}.en").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    assert len(pressures) == NSTEP

    return boxes, pressures


def _factors(boxes):
    """The factor of every axis in every step."""
    return [[after[axis] / before[axis] for axis in range(3)]
            for before, after in zip(boxes, boxes[1:])]


def _odd_axis(isotropy):
    return AXES.index(next(axis for axis in AXES if axis not in isotropy))


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
@pytest.mark.parametrize(
    "isotropy, compressibility, relaxation, pressure",
    [
        ("isotropic", None, 0.1, 1.013),
        ("isotropic", 1e-4, 0.1, 1.013),
        ("isotropic", None, 0.2, 1.013),
        ("isotropic", None, 0.1, 500.0),
        ("anisotropic", None, 0.1, 1.013),
        ("anisotropic", 1e-4, 0.2, 500.0),
        ("xy", None, 0.1, 1.013),
        ("xy", 1e-4, 0.1, 500.0),
        ("xz", None, 0.1, 1.013),
        ("xz", 1e-4, 0.2, 1.013),
        ("yz", None, 0.1, 1.013),
        ("yz", 1e-4, 0.1, 500.0),
    ],
)
def test_the_scaling_of_the_box_follows_the_pressure(
        test_with_data_dir, isotropy, compressibility, relaxation, pressure):
    keywords = f"isotropy = {isotropy};"
    if compressibility is not None:
        keywords += f" compressibility = {compressibility};"
    boxes, pressures = _run("scaled", keywords, relaxation, pressure)
    kappa = compressibility or DEFAULT_COMPRESSIBILITY

    for step, (mu, measured) in enumerate(
            zip(_factors(boxes), pressures), start=1):
        scaling = kappa * TIME_STEP / (relaxation * 1000.0) * (
            pressure - measured)
        if isotropy == "isotropic":
            assert mu[0] == pytest.approx(mu[1], rel=1e-12), step
            assert mu[0] == pytest.approx(mu[2], rel=1e-12), step
            assert 1 - mu[0] ** 3 == pytest.approx(
                scaling, **IDENTITY_TOLERANCE), step
        elif isotropy == "anisotropic":
            assert sum(1 - factor for factor in mu) == pytest.approx(
                scaling, **IDENTITY_TOLERANCE), step
        else:
            odd = _odd_axis(isotropy)
            pair = [axis for axis in range(3) if axis != odd]
            assert mu[pair[0]] == pytest.approx(mu[pair[1]], rel=1e-12), step
            assert (1 - mu[pair[0]] ** 2) + (1 - mu[odd]) == pytest.approx(
                scaling, **IDENTITY_TOLERANCE), step

    # the scaling is not trivial
    assert max(abs(1 - factor) for mu in _factors(boxes) for factor in mu
               ) > 1e-4


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
@pytest.mark.parametrize("isotropy", ["xy", "xz", "yz"])
def test_the_odd_axis_of_a_semi_isotropic_box_is_coupled_on_its_own(
        test_with_data_dir, isotropy):
    boxes, _ = _run("semi", f"isotropy = {isotropy};", relaxation=0.1)
    odd = _odd_axis(isotropy)
    pair = [axis for axis in range(3) if axis != odd]

    # the pressure of an axis is not the one of the others: the odd axis does
    # not scale like the pair, and an isotropic box would keep all three equal
    assert max(abs(boxes[-1][odd] - boxes[-1][axis]) for axis in pair) > 1e-4
    assert boxes[-1][pair[0]] == pytest.approx(boxes[-1][pair[1]], rel=1e-12)


FIXED_FREE = {"x": "yz", "y": "xz", "z": "xy", "xy": "z", "xz": "y",
              "yz": "x"}
FIXED_CASES = (
    [("isotropic", fixed) for fixed in FIXED_FREE]
    + [("anisotropic", fixed) for fixed in FIXED_FREE]
    + [("xy", "z"), ("xz", "y"), ("yz", "x")]
)


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
@pytest.mark.parametrize("isotropy, fixed", FIXED_CASES)
def test_a_fixed_axis_keeps_its_length(test_with_data_dir, isotropy, fixed):
    boxes, _ = _run(
        "fixed", f"isotropy = {isotropy}; fixed_axis = {fixed};")
    start = boxes[0]
    free = [AXES.index(axis) for axis in FIXED_FREE[fixed]]

    for box in boxes[1:]:
        for axis in range(3):
            if axis not in free:
                assert box[axis] == pytest.approx(start[axis], rel=1e-13)
    for axis in free:
        assert abs(boxes[-1][axis] - start[axis]) > 1e-4, "must move"

    # the axes that are coupled keep the same length
    if isotropy == "isotropic" and len(free) > 1:
        assert boxes[-1][free[0]] == pytest.approx(
            boxes[-1][free[1]], rel=1e-12)
    if isotropy in ("xy", "xz", "yz"):
        pair = [axis for axis in range(3) if axis != _odd_axis(isotropy)]
        assert boxes[-1][pair[0]] == pytest.approx(
            boxes[-1][pair[1]], rel=1e-12)


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
@pytest.mark.parametrize(
    "keywords, message",
    [
        ("isotropy = xy; fixed_axis = x;", b"semi-isotropic pressure coupling "
         b"only allows fixing the anisotropic axis or none"),
        ("isotropy = xy; fixed_axis = y;", b"semi-isotropic pressure coupling "
         b"only allows fixing the anisotropic axis or none"),
        ("isotropy = xz; fixed_axis = x;", b"semi-isotropic pressure coupling "
         b"only allows fixing the anisotropic axis or none"),
        ("isotropy = xz; fixed_axis = z;", b"semi-isotropic pressure coupling "
         b"only allows fixing the anisotropic axis or none"),
        ("isotropy = yz; fixed_axis = y;", b"semi-isotropic pressure coupling "
         b"only allows fixing the anisotropic axis or none"),
        ("isotropy = yz; fixed_axis = z;", b"semi-isotropic pressure coupling "
         b"only allows fixing the anisotropic axis or none"),
        ("fixed_axis = all;",
         b"all axes cannot be fixed while a manostat is selected"),
        ("fixed_axis = xyz;",
         b"all axes cannot be fixed while a manostat is selected"),
    ],
)
def test_invalid_combinations_of_isotropy_and_fixed_axis_are_refused(
        test_with_data_dir, keywords, message):
    _write_input("refused", keywords, 0.1, 1.013)

    with pytest.raises(subprocess.CalledProcessError) as error:
        execute_pq("refused.in")

    assert error.value.returncode != 0
    assert message in error.value.stdout + error.value.stderr
