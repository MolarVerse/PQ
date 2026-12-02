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

Reset kinetics on the `cgo` system (10 steps, NVE), checked through the `.en`
(temperature) and `.mom` (total and angular momentum) files that PQ writes. The
checks need no reference: a reset sets a quantity to a known value (the target
temperature, zero), so the tests look at which steps it holds and which not.

* `nscale` / `fscale`: the temperature is exactly the target temperature in the
  first `nscale` steps / every `fscale`-th step, and unchanged before.
* `nreset` / `freset` / `nreset_angular` / `freset_angular`: the total / the
  angular momentum is zero in the first n steps / every f-th step.
* The start file of the momentum tests has a drift (every atom is faster by the
  same velocity), because the start file of `cgo` has no net momentum and a
  reset would not show. In NVE the total momentum is conserved, so it stays zero
  after a reset; the Langevin thermostat kicks it again, which shows that
  `nreset` only acts in the first steps.
* A temperature reset resets the total momentum as well (documented).

The steps count from 1 for the run, not from the step of the start file.
"""

import pathlib
import re

import pytest

from conftest import execute_pq

SOURCE = "run-01.in"
START_FILE = "cgo-mm-00.rst"
DRIFT_FILE = "drift.rst"
NSTEP = 10
TARGET = 500.0
DRIFT = 2.0e12          # added to vx and vy of every atom (units of the rst)
TEMPERATURE_ATOL = 1e-6  # K; the scaling is exact to about 1e-12 K
ZERO = 1e-8             # |p| and |L| after a reset are about 1e-13


def _write_drift_file():
    """The start file with a velocity added to every atom."""
    lines = []
    for line in pathlib.Path(START_FILE).read_text().split("\n"):
        fields = line.split()
        if len(fields) >= 9 and fields[0] not in ("Step", "Box"):
            for index in (6, 7):
                fields[index] = repr(float(fields[index]) + DRIFT)
            line = " ".join(fields)
        lines.append(line)
    pathlib.Path(DRIFT_FILE).write_text("\n".join(lines))


def _run(prefix, keywords, start_file=START_FILE):
    """Run run-01.in with more keywords; returns the temperature, the total
    momentum and the angular momentum of every step."""
    text = pathlib.Path(SOURCE).read_text()
    text = re.sub(r"file_prefix\s*=\s*[^;]+", f"file_prefix = {prefix}", text)
    text = re.sub(r"start_file\s*=\s*[^;]+", f"start_file = {start_file}", text)
    assert "integrator = v-verlet;" in text
    text = text.replace("integrator = v-verlet;",
                        f"integrator = v-verlet; {keywords}", 1)
    pathlib.Path(f"{prefix}.in").write_text(text)

    _, stderr = execute_pq(f"{prefix}.in")

    assert stderr == b""

    temperature = [
        float(line.split()[1])
        for line in pathlib.Path(f"{prefix}.en").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    momentum = [
        [float(value) for value in line.split()]
        for line in pathlib.Path(f"{prefix}.mom").read_text().splitlines()
        if line.strip()
    ]
    assert len(temperature) == len(momentum) == NSTEP

    return (temperature, [row[1] for row in momentum],
            [row[5] for row in momentum])


def _assert_target(temperature, steps):
    """The temperature is the target temperature in these steps (1-based) and
    not in the others."""
    for step, value in enumerate(temperature, start=1):
        if step in steps:
            assert value == pytest.approx(TARGET, abs=TEMPERATURE_ATOL), (
                f"step {step}: {value} K, the target is {TARGET} K")
        else:
            assert abs(value - TARGET) > 1.0, (
                f"step {step}: {value} K was not reset but is at the target")


def _assert_zero(values, steps):
    """The values are zero in these steps (1-based) and not in the others."""
    for step, value in enumerate(values, start=1):
        if step in steps:
            assert abs(value) < ZERO, f"step {step}: {value}"
        else:
            assert abs(value) > 1e-3, f"step {step}: {value} was not reset"


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_nscale_resets_the_temperature_in_the_first_steps(test_with_data_dir):
    free, _, _ = _run("free", "")
    scaled, _, _ = _run("scaled", f"nscale = 3; temp = {TARGET};")

    assert abs(free[0] - TARGET) > 100, "the reset must have something to do"
    _assert_target(scaled, {1, 2, 3})


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_fscale_resets_the_temperature_every_f_steps(test_with_data_dir):
    free, _, _ = _run("free", "")
    scaled, _, _ = _run("scaled", f"fscale = 4; temp = {TARGET};")

    _assert_target(scaled, {4, 8})
    # nothing happens before the first reset
    assert scaled[:3] == pytest.approx(free[:3], rel=1e-12)


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_a_temperature_reset_resets_the_momentum_too(test_with_data_dir):
    _write_drift_file()

    _, drifting, _ = _run("drifting", "", DRIFT_FILE)
    _, scaled, _ = _run("scaled", f"nscale = 1; temp = {TARGET};", DRIFT_FILE)

    assert min(drifting) > 100, "the start file must drift"
    assert max(drifting) - min(drifting) < 1e-3 * min(drifting), (
        "the momentum is conserved without a reset")
    # nscale = 1: one reset, then the momentum stays zero (NVE)
    _assert_zero(scaled, set(range(1, NSTEP + 1)))


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_freset_resets_the_momentum_every_f_steps(test_with_data_dir):
    _write_drift_file()

    _, momentum, _ = _run("reset", "freset = 4;", DRIFT_FILE)

    drift = momentum[0]
    assert drift > 100
    assert momentum[:3] == pytest.approx([drift] * 3, rel=1e-3)
    # NVE conserves the momentum, so it stays zero after the first reset
    _assert_zero(momentum[3:], set(range(1, NSTEP - 2)))


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_nreset_resets_the_momentum_only_in_the_first_steps(
        test_with_data_dir):
    _write_drift_file()
    langevin = ("thermostat = langevin; temp = 500.0; friction = 5.0; "
                "random_seed = 1;")

    _, momentum, _ = _run("reset", f"{langevin} nreset = 3;", DRIFT_FILE)

    # Langevin kicks the momentum again once the resets are over
    _assert_zero(momentum, {1, 2, 3})


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_nreset_angular_resets_the_angular_momentum_in_the_first_steps(
        test_with_data_dir):
    _, _, free = _run("free", "")
    _, _, reset = _run("reset", "nreset_angular = 3;")

    assert min(free) > 100, "the angular momentum must have something to reset"
    _assert_zero(reset, {1, 2, 3})


@pytest.mark.parametrize("example_dir", ["cgo/"], indirect=False)
def test_freset_angular_resets_the_angular_momentum_every_f_steps(
        test_with_data_dir):
    _, _, free = _run("free", "")
    _, _, reset = _run("reset", "freset_angular = 4;")

    assert reset[:3] == pytest.approx(free[:3], rel=1e-12)
    _assert_zero(reset, {4, 8})
