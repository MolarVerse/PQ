#!/usr/bin/env python3
"""Fake CP2K: E = E0 + K/2 sum |r_i - r_c|^2 (Eh, bohr), constant stress; logs calls."""
import json
from pathlib import Path
import re
import sys

E0 = -17.0
K = 0.02
STRESS_BAR = [[100.0, 1.0, 2.0], [1.0, 200.0, 3.0], [2.0, 3.0, 300.0]]
BOHR_IN_ANGSTROM = 0.529177210903
BASE_CHARGES = {"O": -0.66, "H": 0.33}


def main():
    args = sys.argv[1:]
    inp = Path(args[args.index("-i") + 1])
    out = Path(args[args.index("-o") + 1])
    text = inp.read_text()
    assert "RUN_TYPE ENERGY_FORCE" in text
    cell = re.findall(r"^\s*([ABC])\s+(\S+)\s+(\S+)\s+(\S+)\s*$", text, re.M)
    coord = re.search(r"&COORD\n(.*?)&END COORD", text, re.S).group(1)
    atoms = [line.split() for line in coord.strip().splitlines()]
    charge = int(re.search(r"^\s*CHARGE\s+(-?\d+)", text, re.M).group(1))
    symbols = [a[0] for a in atoms]
    positions = [[float(x) for x in a[1:4]] for a in atoms]
    bohr = [[x / BOHR_IN_ANGSTROM for x in p] for p in positions]
    centre = [sum(p[d] for p in bohr) / len(bohr) for d in range(3)]
    deltas = [[p[d] - centre[d] for d in range(3)] for p in bohr]
    energy = E0 + 0.5 * K * sum(x * x for d in deltas for x in d)
    forces = [[-K * x for x in d] for d in deltas]
    values = [BASE_CHARGES.get(s, 0.0) for s in symbols]
    values[0] += charge - sum(values)

    lines = [" CP2K fake for PQ tests\n"]
    lines.append(" Mulliken Population Analysis\n\n")
    lines.append(" #  Atom  Element  Kind  Atomic population      Net charge\n")
    for i, (s, q) in enumerate(zip(symbols, values), 1):
        lines.append(f"{i:8d}     {s:<2}   {i:8d}   {len(symbols) - q:12.6f}"
                     f"   {q:20.6f}\n")
    lines.append(f" # Total charge {len(symbols):24.6f} {sum(values):20.6f}\n\n")
    lines.append(f" ENERGY| Total FORCE_EVAL ( QS ) energy [hartree] {energy:25.15f}\n\n")
    lines.append(" FORCES| Atomic forces [hartree/bohr]\n")
    lines.append(" FORCES|   Atom     x               y               z               |f|\n")
    for i, f in enumerate(forces, 1):
        norm = sum(x * x for x in f) ** 0.5
        lines.append(f" FORCES| {i:6d} {f[0]:16.8E} {f[1]:16.8E} {f[2]:16.8E} {norm:16.8E}\n")
    lines.append(" FORCES| Sum 0.0 0.0 0.0\n\n")
    if cell:
        lines.append(" STRESS| Analytical stress tensor [bar]\n")
        lines.append(" STRESS|                        x                   y                   z\n")
        for name, row in zip("xyz", STRESS_BAR):
            lines.append(f" STRESS|      {name} " + " ".join(f"{v:20.11E}" for v in row) + "\n")
        lines.append(" STRESS| 1/3 Trace 2.0E+02\n\n")
    lines.append(" The number of warnings for this run is : 0\n")
    lines.append(" *** PROGRAM ENDED AT 2026-01-01 00:00:00.000\n")
    with out.open("a") as stream:  # CP2K appends to an existing output file
        stream.write("".join(lines))

    with Path("fake_cp2k_calls.jsonl").open("a") as log:
        log.write(json.dumps({
            "input": text,
            "charge": charge,
            "periodic": bool(cell),
            "cell": [[float(x) for x in c[1:]] for c in cell],
            "symbols": symbols,
            "positions_angstrom": positions,
            "energy": energy,
            "gradient": [[-x for x in f] for f in forces],
        }) + "\n")


if __name__ == "__main__":
    main()
