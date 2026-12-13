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

import pytest

from analysis import check_pq_output
from conftest import execute_pq

# PQ converts the models with mace-torch; plain "mace" would also find the
# integration_tests/mace data directory
pytest.importorskip("mace.calculators")


@pytest.mark.parametrize(
    "example_dir",
    ["mace/"],
    indirect=False
)
@pytest.mark.parametrize(
    "input_file, base_name",
    [
        ("run-01.in", "malondialdehyde-md-01"),  # mace_off
        ("run-02.in", "malondialdehyde-md-02"),  # mace_mp
    ],
)
def test_mace_ultrafast(test_with_data_dir, input_file, base_name):
    # the runs of test_mace with Symmetrix instead of mace-torch
    with open(input_file, "a", encoding="utf-8") as file:
        file.write("mace_mode = ultrafast;\n")

    stdout, stderr = execute_pq(input_file)

    assert stderr == b""

    # Symmetrix tabulates the radial functions as splines: its forces differ
    # from mace-torch by up to 3e-5 relative
    check_pq_output(base_name, "mace", rtol=1e-4, extra_outputs=())
