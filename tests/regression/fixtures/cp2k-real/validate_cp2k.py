#!/usr/bin/env python3
"""Validate cp2k_dft.py against a real CP2K by finite differences.

Usage: validate_cp2k.py <cp2k_dft.py> <template> <cp2k executable> <work dir>

Checks the forces (a displaced atom) and the stress (a scaled cell) of a water
molecule in a periodic box, plus the charges and the non-periodic mode.
"""
import os
from pathlib import Path
import subprocess
import sys

HARTREE_PER_BOHR3_IN_BAR = 2.9421015697e8
BOHR_IN_ANGSTROM = 0.529177210903
WATER = [("O", [0.0, 0.0, 0.11779]), ("H", [0.0, 0.755453, -0.47116]),
         ("H", [0.0, -0.755453, -0.47116])]
BOX = 8.0


def run(script, template, workdir, scale=1.0, shift=None, periodic=True):
    atoms = [(s, [x * scale for x in p]) for s, p in WATER]
    if shift:
        atoms[shift[0]][1][shift[1]] += shift[2]
    lattice = ""
    if periodic:
        box = BOX * scale
        lattice = f'Lattice="{box} 0 0 0 {box} 0 0 0 {box}" pbc="T T T"'
    (workdir / "cp2k_coord.xyz").write_text(
        f"{len(atoms)}\n{lattice}\n" +
        "".join(f"{s} {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}\n" for s, p in atoms))
    subprocess.run([sys.executable, "-I", script, "0", "1", "0", template, "pc"],
                   cwd=workdir, check=True)
    rows = (workdir / "qm_forces").read_text().split()
    energy = float(rows[0])
    gradient = [float(x) for x in rows[1:]]
    charges = [float(x) for x in (workdir / "qm_charges").read_text().split()]
    stress = None
    if periodic:
        stress = [float(x) for x in (workdir / "stress_tensor").read_text().split()]
    return energy, gradient, charges, stress


def main(script, template, executable, workdir):
    os.environ["CP2K_EXE"] = executable
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    template = str(Path(template).resolve())
    script = str(Path(script).resolve())
    errors = []

    energy, gradient, charges, stress = run(script, template, workdir)
    if abs(sum(charges)) > 1e-4:
        errors.append(f"charges sum to {sum(charges)}")
    if not charges[0] < 0.0 < charges[1]:
        errors.append(f"unexpected Mulliken charges {charges}")

    step = 0.01  # Angstrom
    plus = run(script, template, workdir, shift=(0, 2, step))[0]
    minus = run(script, template, workdir, shift=(0, 2, -step))[0]
    numerical = (plus - minus) / (2.0 * step / BOHR_IN_ANGSTROM)
    if abs(numerical - gradient[2]) > 2e-4:
        errors.append(f"gradient {gradient[2]:.6f} != finite difference {numerical:.6f}")

    delta = 0.002
    plus = run(script, template, workdir, scale=1.0 + delta)[0]
    minus = run(script, template, workdir, scale=1.0 - delta)[0]
    volume = lambda s: (BOX * s / BOHR_IN_ANGSTROM) ** 3
    pressure = -(plus - minus) / (volume(1.0 + delta) - volume(1.0 - delta))
    trace = (stress[0] + stress[4] + stress[8]) / 3.0
    if abs(trace - pressure) > 0.02 * abs(pressure) + 1e-9:
        errors.append(
            f"pressure {trace * HARTREE_PER_BOHR3_IN_BAR:.1f} bar != finite "
            f"difference {pressure * HARTREE_PER_BOHR3_IN_BAR:.1f} bar")

    (workdir / "stress_tensor").unlink(missing_ok=True)
    gas = run(script, template, workdir, periodic=False)
    if gas[3] is not None or (workdir / "stress_tensor").exists():
        errors.append("non-periodic run wrote a stress tensor")
    if abs(sum(gas[2])) > 1e-4:
        errors.append("non-periodic charges do not sum to zero")

    for message in errors:
        print("FAIL:", message, file=sys.stderr)
    print(f"real CP2K: {len(errors)} problems")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
