#!/usr/bin/env python3
"""PQ CP2K driver: energy, forces, Mulliken charges and (periodic) stress.

Arguments: charge reset_orbitals use_pointcharges template pointcharge_file.

The template is a CP2K input with the placeholders __CHARGE__, __CELL__ and
__COORD__ (and optionally __POISSON__). It must use RUN_TYPE ENERGY_FORCE and
request the forces, the Mulliken charges and, for periodic systems, the
analytical stress tensor. See examples/cp2k. Set CP2K_EXE to the full path of
the CP2K executable if cp2k.psmp / cp2k.ssmp / cp2k is not on the PATH.
"""

import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True

NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
TOKENS = ("__CHARGE__", "__CELL__", "__COORD__")
RESULTS = (Path("qm_forces"), Path("qm_charges"), Path("stress_tensor"))
PADDING = 6.0  # Angstrom around a non-periodic system
BAR_PER_HARTREE_BOHR3 = 2.9421015697e8
EXECUTABLES = ("cp2k.psmp", "cp2k.ssmp", "cp2k")


def number(value):
    result = float(value.replace("D", "E").replace("d", "e"))
    if not math.isfinite(result):
        raise ValueError("Non-finite CP2K result")
    return result


def read_geometry(path):
    """Return element symbols, positions in Angstrom and the cell (or None)."""
    lines = Path(path).read_text().splitlines()
    n_atoms = int(lines[0])
    if n_atoms <= 0 or len(lines) != n_atoms + 2:
        raise ValueError(f"Invalid {path}")
    cell = None
    match = re.search(r'Lattice="([^"]*)"', lines[1])
    if match:
        values = [number(item) for item in match.group(1).split()]
        if len(values) != 9:
            raise ValueError("Lattice needs nine numbers")
        cell = [values[0:3], values[3:6], values[6:9]]
    symbols, positions = [], []
    for line in lines[2:]:
        symbol, x, y, z = line.split()
        symbols.append(symbol)
        positions.append([number(x), number(y), number(z)])
    return symbols, positions, cell


def strip_comment(line):
    """Cut a line at the first '#' or '!' outside double quotes, as CP2K does."""
    quoted = False
    for index, character in enumerate(line):
        if character == '"':
            quoted = not quoted
        elif character in "#!" and not quoted:
            return line[:index]
    return line


def strip_comments(template):
    return "\n".join(strip_comment(line) for line in template.splitlines())


def validate_template(template):
    plain = strip_comments(template)
    for token in TOKENS:
        if token not in plain:
            raise ValueError(f"CP2K template is missing {token}")
    if not re.search(r"^\s*RUN_TYPE\s+ENERGY_FORCE\b", plain, re.I | re.M):
        raise ValueError("CP2K template must set 'RUN_TYPE ENERGY_FORCE'")
    if re.search(r"^\s*&(?:CELL|COORD)\b", plain, re.I | re.M):
        raise ValueError("Use __CELL__ and __COORD__ instead of &CELL/&COORD blocks")


def build_input(template, symbols, positions, cell, charge):
    if cell is None:
        low = [min(p[i] for p in positions) for i in range(3)]
        high = [max(p[i] for p in positions) for i in range(3)]
        shifted = [[p[i] - low[i] + PADDING for i in range(3)] for p in positions]
        # the wavelet Poisson solver needs a cubic cell
        edge = max(high[i] - low[i] for i in range(3)) + 2.0 * PADDING
        size = [edge, edge, edge]
        cell_block = (f"&CELL\n  ABC {size[0]:.10f} {size[1]:.10f} {size[2]:.10f}\n"
                      "  PERIODIC NONE\n&END CELL")
        poisson = "&POISSON\n  PERIODIC NONE\n  POISSON_SOLVER WAVELET\n&END POISSON"
        # CP2K's default Poisson solver is periodic, which would contradict the
        # non-periodic cell above.
        plain = strip_comments(template)
        if "__POISSON__" not in plain and not re.search(
                r"^\s*&POISSON\b", plain, re.I | re.M):
            raise ValueError("An isolated system needs __POISSON__ or a non-periodic "
                             "&POISSON block in the CP2K template")
        positions = shifted
    else:
        cell_block = "&CELL\n" + "".join(
            f"  {name} {v[0]:.12f} {v[1]:.12f} {v[2]:.12f}\n"
            for name, v in zip("ABC", cell)) + "  PERIODIC XYZ\n&END CELL"
        poisson = "&POISSON\n  PERIODIC XYZ\n  POISSON_SOLVER PERIODIC\n&END POISSON"
    coord_block = "&COORD\n" + "".join(
        f"  {s} {p[0]:.12f} {p[1]:.12f} {p[2]:.12f}\n"
        for s, p in zip(symbols, positions)) + "&END COORD"
    contents = (strip_comments(template).replace("__CHARGE__", str(charge))
                .replace("__CELL__", cell_block)
                .replace("__COORD__", coord_block)
                .replace("__POISSON__", poisson))
    if re.search(r"__[A-Z_]+__", contents):
        raise ValueError("Unresolved placeholder in CP2K template")
    return contents


def run_cp2k(executable, contents):
    Path("cp2k_pq.inp").write_text(contents)
    out = Path("cp2k_pq.out")
    out.unlink(missing_ok=True)  # CP2K appends to an existing output file
    result = subprocess.run(
        [*executable, "-i", "cp2k_pq.inp", "-o", str(out)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False, text=True)
    text = out.read_text() if out.is_file() else ""
    if result.returncode or "PROGRAM ENDED AT" not in text:
        raise RuntimeError(f"CP2K failed; inspect cp2k_pq.out. {result.stdout[-300:]}")
    if re.search(r"SCF run NOT converged", text):
        raise RuntimeError("CP2K SCF did not converge; inspect cp2k_pq.out")
    return text


def parse_energy(text):
    matches = re.findall(
        r"Total FORCE_EVAL \( \w+ \) energy.*?\s(" + NUMBER + r")\s*$", text, re.M)
    if not matches:
        raise ValueError("Missing total energy in CP2K output")
    return number(matches[-1])


def parse_forces(text, n_atoms):
    start = text.rfind("FORCES| Atomic forces [hartree/bohr]")
    if start < 0:
        raise ValueError("Missing forces; add '&PRINT &FORCES ON' to FORCE_EVAL")
    rows = []
    for line in text[start:].splitlines()[2:]:
        match = re.match(r"\s*FORCES\|\s+(\d+)\s+(" + NUMBER + r")\s+(" + NUMBER
                         + r")\s+(" + NUMBER + r")\s+" + NUMBER + r"\s*$", line)
        if not match:
            break
        if int(match.group(1)) != len(rows) + 1:
            raise ValueError("CP2K force order does not match the QM atoms")
        rows.append([number(match.group(i)) for i in (2, 3, 4)])
    if len(rows) != n_atoms:
        raise ValueError("Incomplete CP2K forces")
    return rows


def parse_charges(text, symbols, charge):
    start = text.rfind("Mulliken Population Analysis")
    if start < 0:
        raise ValueError("Missing Mulliken charges; add '&MULLIKEN ON' to DFT/PRINT")
    rows = []
    for line in text[start:].splitlines()[1:]:
        match = re.match(r"\s*(\d+)\s+([A-Za-z]+)\s+\d+((?:\s+" + NUMBER + r")+)\s*$", line)
        # closed shell: population, net charge; spin-polarized: alpha and beta
        # population, net charge, spin moment
        columns = match.group(3).split() if match else []
        if len(columns) not in (2, 4):
            if rows:
                break
            continue
        if int(match.group(1)) != len(rows) + 1:
            raise ValueError("CP2K charge order does not match the QM atoms")
        if match.group(2).lower() != symbols[len(rows)].lower():
            raise ValueError("CP2K charge elements do not match the QM atoms")
        rows.append(number(columns[-1] if len(columns) == 2 else columns[2]))
    if len(rows) != len(symbols):
        raise ValueError("Incomplete CP2K Mulliken charges")
    if abs(sum(rows) - charge) > max(1e-4, len(rows) * 1e-6):
        raise ValueError("Mulliken charges do not sum to the QM charge")
    return rows


def parse_stress(text):
    start = text.rfind("STRESS| Analytical stress tensor [bar]")
    if start < 0:
        raise ValueError("Missing stress; set 'STRESS_TENSOR ANALYTICAL' and "
                         "'&PRINT &STRESS_TENSOR ON' in FORCE_EVAL")
    rows = []
    for line in text[start:].splitlines()[2:]:
        match = re.match(r"\s*STRESS\|\s+[xyz]\s+(" + NUMBER + r")\s+(" + NUMBER
                         + r")\s+(" + NUMBER + r")\s*$", line)
        if not match:
            break
        rows.append([number(match.group(i)) / BAR_PER_HARTREE_BOHR3 for i in (1, 2, 3)])
    if len(rows) != 3:
        raise ValueError("Incomplete CP2K stress tensor")
    return rows


def find_executable():
    requested = os.environ.get("CP2K_EXE")
    candidates = (requested,) if requested else EXECUTABLES
    for candidate in candidates:
        found = shutil.which(candidate)
        if found:
            return [str(Path(found).resolve())]
    raise ValueError("CP2K not found; load CP2K or set CP2K_EXE to its full path")


def write(path, contents):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(contents)
    temporary.replace(path)


def main(argv):
    for path in RESULTS:
        path.unlink(missing_ok=True)
    if len(argv) != 5:
        raise ValueError("Usage: cp2k_dft.py charge reset use_pc template pc_file")
    charge = int(argv[0])
    if argv[1] not in ("0", "1") or argv[2] not in ("0", "1"):
        raise ValueError("reset and use_pc must be 0 or 1")
    if argv[2] == "1":
        raise ValueError("The CP2K driver does not support point charges (QM/MM)")
    template_path = Path(argv[3])
    for generated in (Path("cp2k_pq.inp"), Path("cp2k_pq.out")):
        if generated.exists() and template_path.samefile(generated):
            raise ValueError(f"cp2k_file must not be {generated}: the driver "
                             "overwrites it in every step")
    template = template_path.read_text()
    validate_template(template)
    symbols, positions, cell = read_geometry("cp2k_coord.xyz")
    text = run_cp2k(find_executable(),
                    build_input(template, symbols, positions, cell, charge))
    total = parse_energy(text)
    forces = parse_forces(text, len(symbols))
    atomic_charges = parse_charges(text, symbols, charge)
    stress = parse_stress(text) if cell is not None else None
    # PQ reads gradients: the negative of the CP2K forces.
    write(Path("qm_forces"), f"{total:.16e}\n" + "".join(
        " ".join(f"{-v:.16e}" for v in row) + "\n" for row in forces))
    write(Path("qm_charges"), "".join(f"{v:.16e}\n" for v in atomic_charges))
    if stress is not None:
        write(Path("stress_tensor"), "".join(
            " ".join(f"{v:.16e}" for v in row) + "\n" for row in stress))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, RuntimeError, IndexError, KeyError) as error:
        for result in RESULTS:
            result.unlink(missing_ok=True)
        print(f"PQ CP2K: {error}", file=sys.stderr)
        sys.exit(1)
