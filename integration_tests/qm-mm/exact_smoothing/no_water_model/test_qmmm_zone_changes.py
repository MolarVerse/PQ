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
QM/MM runs in which the zone of a molecule changes or is forced. They use the
system of the `brute_force` test (one K ion in 2000 waters) with other inputs.

There is no reference: the zones depend on the positions only, and the energy
file has the number of molecules in the smoothing zone and the number of QM
atoms, which is averaged over the configurations of the smoothing molecules.
"""

import pathlib

import pytest

from conftest import execute_pq

EXAMPLE = "qm-mm/exact_smoothing/no_water_model/brute_force/"

# 6.2 Angstrom from the ion, outside the layer radius of 3.8 Angstrom
OUTER_WATER = 81
# 2.5 Angstrom from the ion, inside the core radius of 3 Angstrom
INNER_WATER = 444


def _run(name, steps, keywords=""):
    """Run the example for this number of steps; returns the number of QM atoms
    and the number of smoothing molecules of every step."""
    text = pathlib.Path("run-01.in").read_text()
    for old, new in (("nstep = 2;", f"nstep = {steps};"),
                     ("= output-md-01;", f"= {name};"),
                     ("core_radius = 0.0;", f"core_radius = 3.0; {keywords}"
                      if keywords else "core_radius = 0.0;")):
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    pathlib.Path(f"{name}.in").write_text(text)

    _, stderr = execute_pq(f"{name}.in")

    assert stderr == b""

    lines = pathlib.Path(f"{name}.en").read_text().splitlines()
    header = next(line for line in lines if line.startswith("#STEP")).split()
    rows = [line.split() for line in lines
            if line.strip() and not line.startswith("#")]
    assert len(rows) == steps

    return tuple([float(row[header.index(column)]) for row in rows]
                 for column in ("N(QM-ATOMS)[-]", "N(SM-MOL)[-]"))


@pytest.mark.parametrize("example_dir", [EXAMPLE], indirect=False)
def test_qmmm_a_molecule_changes_its_zone(test_with_data_dir):
    """A water close to the layer radius moves into the smoothing zone within
    the 4 fs of the run (after 2.5 fs)."""
    _, smoothing_molecules = _run("crossing", steps=8)

    assert smoothing_molecules[0] == 2
    assert smoothing_molecules[-1] == 3


@pytest.mark.parametrize("example_dir", [EXAMPLE], indirect=False)
def test_qmmm_forced_lists_override_the_distance(test_with_data_dir):
    """A water that is forced into the core or the layer adds its three atoms to
    the QM region, one that is forced out of it removes them. The lists are in
    separate runs, because their effects on the number of atoms cancel."""
    nothing_forced = "inner_region_center = 0;"
    (qm_atoms,), (smoothing_molecules,) = _run("free", 1, nothing_forced)

    for zone, water, change in (("core", OUTER_WATER, 3),
                                ("layer", OUTER_WATER, 3),
                                ("outer", INNER_WATER, -3)):
        (forced_atoms,), (forced_smoothing,) = _run(
            zone, 1, f"forced_{zone}_list = {water};")

        assert forced_smoothing == smoothing_molecules
        assert forced_atoms - qm_atoms == pytest.approx(change, abs=1e-9), (
            f"forced_{zone}_list = {water}")
