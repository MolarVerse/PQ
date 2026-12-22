#!/usr/bin/env python3
"""Check PQ output against the calls logged by fake_cp2k.py."""
import json
from pathlib import Path
import re
import sys

HARTREE_TO_KCAL = 627.50947406
BOHR_IN_ANGSTROM = 0.529177210903
GRAD_TO_FORCE = HARTREE_TO_KCAL / BOHR_IN_ANGSTROM
BASE_CHARGES = {"O": -0.66, "H": 0.33}
# 100 bar in kcal/(mol A^3): 1 bar = 1e5 Pa, 1 kcal/(mol A^3) = 6.9477e9 Pa
STRESS_XX = 100.0 * 1.0e5 / 6.947695e9

errors = []


def check(condition, message):
    if not condition:
        errors.append(message)
    return condition


def frames(path):
    lines = Path(path).read_text().splitlines()
    result, i = [], 0
    while i < len(lines) and lines[i].strip():
        n = int(lines[i].split()[0])
        result.append([line.split() for line in lines[i + 2:i + 2 + n]])
        i += 2 + n
    return result


def main():
    calls = [json.loads(line)
             for line in Path("fake_cp2k_calls.jsonl").read_text().splitlines()]
    if not check(len(calls) >= 2, f"expected >= 2 CP2K calls, got {len(calls)}"):
        return 1
    for call in calls:
        check(not re.search(r"__[A-Z]+__", call["input"]), "unresolved placeholder")
        check(call["periodic"] and call["cell"] == [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0],
                                                   [0.0, 0.0, 20.0]],
              f"unexpected cell {call['cell']}")
        check(re.search(r"PERIODIC XYZ", call["input"]) is not None, "cell is not periodic")
        check(call["charge"] == 0, f"QM charge {call['charge']} != 0")

    xyz, force, chrg = (frames("water-cp2k" + s) for s in (".xyz", ".force", ".chrg"))
    matched = 0
    for frame, forces, charges in zip(xyz, force, chrg):
        positions = [[float(x) for x in atom[1:4]] for atom in frame]
        call = next((c for c in calls if all(
            abs(a - b) < 1e-6 for p, q in zip(positions, c["positions_angstrom"])
            for a, b in zip(p, q))), None)
        if call is None:
            continue
        matched += 1
        for atom, grad in zip(forces, call["gradient"]):
            for value, g in zip(atom[1:4], grad):
                check(abs(float(value) + g * GRAD_TO_FORCE) < 1e-5,
                      f"force {value} != {-g * GRAD_TO_FORCE:.8f} kcal/mol/A")
        want = [BASE_CHARGES.get(s, 0.0) for s in call["symbols"]]
        want[0] += call["charge"] - sum(want)
        for atom, q in zip(charges, want):
            check(abs(float(atom[1]) - q) < 1e-5, f"charge {atom[1]} != {q:.6f}")
    check(matched > 0, "no output frame matches a CP2K geometry")

    rows = [line.split() for line in Path("water-cp2k.stress").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    for row in rows:
        values = [float(x) for x in row[1:10]]
        check(abs(values[0] / STRESS_XX - 1.0) < 1e-3,
              f"stress xx {values[0]:.6e} != {STRESS_XX:.6e} kcal/(mol A^3)")
        check(abs(values[4] / values[0] - 2.0) < 1e-4, "stress yy/xx is not 2")
        check(abs(values[8] / values[0] - 3.0) < 1e-4, "stress zz/xx is not 3")
        check(abs(values[1] / values[0] - 0.01) < 1e-4 and
              abs(values[1] - values[3]) < 1e-9, "stress xy is not symmetric 0.01 xx")
    check(len(rows) >= 2, "stress file has fewer than two frames")

    for message in dict.fromkeys(errors):
        print("FAIL:", message, file=sys.stderr)
    print(f"{len(calls)} CP2K calls checked, {len(errors)} problems")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
