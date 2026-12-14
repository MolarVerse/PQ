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

Comparison of the restart, box, stress, virial and momentum files with their
references. Pure Python (no pqanalysis, no numpy), so it is unit tested in
scripts/tests/test_integration_outputs.py.

The numbers are compared in groups (a tensor, a vector): the tolerance is
relative to the largest number of the group, because a component that is the
small difference of large terms carries the rounding noise of the large ones.
"""

import math

EXTRA_OUTPUTS = ("rst", "box", "stress", "vir", "mom")

# Two of the six digits of the stress, virial and momentum files may differ in
# the last place; the restart files agree to the same degree as the trajectories.
TABLE_RTOL = 2e-5
RESTART_RTOL = 1e-5

# A virial that is 0 (QM programs without a stress tensor) is written as noise of
# about 1e-14; the virials of the tests are 50 and more, the stresses 1e-5 and
# more (the virial divided by the volume)
VIRIAL_ATOL = 1e-8           # kcal/mol
STRESS_ATOL = 1e-12          # kcal/mol/Angstrom^3

# The total momentum is 0 apart from rounding noise (amu Angstrom/fs)
MOMENTUM_ATOL = 1e-8
BOX_ATOL = 1e-6              # Angstrom and degree
RESTART_BOX_ATOL = 1e-4      # older restart files have six digits only

# extension -> (start, stop, rtol, atol) of the groups after the step number
TABLE_GROUPS = {
    "box": ((0, 3, 0.0, BOX_ATOL), (3, 6, 0.0, BOX_ATOL)),
    "stress": ((0, 9, TABLE_RTOL, STRESS_ATOL),),
    "vir": ((0, 9, TABLE_RTOL, VIRIAL_ATOL),),
    # the linear momentum and its norm, the angular momentum and its norm
    "mom": ((0, 4, TABLE_RTOL, MOMENTUM_ATOL),
            (4, 8, TABLE_RTOL, MOMENTUM_ATOL)),
}


def _read_lines(path):
    with open(path, encoding="utf-8") as stream:
        return [line.split() for line in stream
                if line.strip() and not line.lstrip().startswith(("#", "!"))]


def _difference(values, ref_values, rtol, atol):
    """The text of the worst value that is out of tolerance, or None. A NaN is
    always out of tolerance."""
    allowed = atol + rtol * max(abs(value) for value in ref_values)
    outside = [
        (math.inf if math.isnan(abs(value - ref)) else abs(value - ref),
         value, ref)
        for value, ref in zip(values, ref_values)
        if not abs(value - ref) <= allowed
    ]
    if not outside:
        return None

    deviation, value, ref = max(outside, key=lambda item: item[0])
    return (f"{value!r} vs reference {ref!r}, difference {deviation:.3g}, "
            f"allowed {allowed:.3g}")


def _table_differences(path, ref_path, groups):
    rows, ref_rows = _read_lines(path), _read_lines(ref_path)
    if len(rows) != len(ref_rows):
        return [f"{len(rows)} rows, reference has {len(ref_rows)}"]

    differences = []
    size = groups[-1][1] + 1
    for row, ref_row in zip(rows, ref_rows):
        if len(row) != size or len(ref_row) != size or row[0] != ref_row[0]:
            differences.append(
                f"row '{' '.join(row)}', reference '{' '.join(ref_row)}'")
            continue
        values = [float(value) for value in row[1:]]
        ref_values = [float(value) for value in ref_row[1:]]
        for start, stop, rtol, atol in groups:
            text = _difference(
                values[start:stop], ref_values[start:stop], rtol, atol)
            if text:
                differences.append(
                    f"step {row[0]}, columns {start + 2} to {stop + 1}: {text}")

    return differences


def _restart_differences(path, ref_path, force_atol):
    lines, ref_lines = _read_lines(path), _read_lines(ref_path)
    if len(lines) != len(ref_lines):
        return [f"{len(lines)} lines, reference has {len(ref_lines)}"]

    differences = []
    for line, ref_line in zip(lines, ref_lines):
        # the step line has the simulation time since v1.2.0
        names = 2 if line[0] == "Step" else 1 if line[0] == "Box" else 3
        if line[:names] != ref_line[:names]:
            differences.append(f"'{' '.join(line[:names])}', reference "
                               f"'{' '.join(ref_line[:names])}'")
            continue
        if line[0] == "Step":
            continue

        values = [float(value) for value in line[names:]]
        ref_values = [float(value) for value in ref_line[names:]]
        if line[0] == "Box":
            groups = [("box", 0, 6, 0.0, RESTART_BOX_ATOL)]
        else:
            groups = [("position", 0, 3, RESTART_RTOL, 0.0),
                      ("velocity", 3, 6, RESTART_RTOL, 0.0),
                      ("force", 6, 9, RESTART_RTOL, force_atol)]
        if len(values) != groups[-1][2] or len(ref_values) != groups[-1][2]:
            differences.append(f"'{' '.join(line)}', reference "
                               f"'{' '.join(ref_line)}'")
            continue
        for name, start, stop, rtol, atol in groups:
            text = _difference(
                values[start:stop], ref_values[start:stop], rtol, atol)
            if text:
                differences.append(f"{name} of {' '.join(line[:names])}: {text}")

    return differences


def describe_output_difference(path, ref_path, extension, force_atol=0.0,
                               max_reported=5):
    """What differs between an output file and its reference, or None."""
    if extension == "rst":
        differences = _restart_differences(path, ref_path, force_atol)
    else:
        differences = _table_differences(
            path, ref_path, TABLE_GROUPS[extension])

    if not differences:
        return None

    text = [f"{path} differs from the reference {ref_path} "
            f"({len(differences)} differences)"]
    text += [f"  {difference}" for difference in differences[:max_reported]]
    if len(differences) > max_reported:
        text.append(f"  ... and {len(differences) - max_reported} more")
    return "\n".join(text)
