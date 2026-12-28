"""Check that the atomic and the molecular virial give the same pressure for
rigid water with SHAKE and with M-SHAKE.

The constraint forces act inside each water molecule. The molecular virial
does not see them; the atomic virial needs their share, otherwise its
pressure is about 25000 bar too high.
"""

import argparse
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

NSTEP = 200
SKIP = 50
TOLERANCE_BAR = 200.0


def run_pq(pq, directory, name, virial):
    text = (directory / f"{name}.in").read_text()
    text = text.replace("nstep = 20; timestep = 2.0;", f"nstep = {NSTEP}; timestep = 1.0;")
    text = text.replace("output_freq = 10;", "output_freq = 1;")
    text = text.replace(f"file_prefix = {name};", f"file_prefix = {name}-{virial};")
    text += f"virial = {virial};\n"
    (directory / f"{name}-{virial}.in").write_text(text)
    result = subprocess.run(
        [pq, f"{name}-{virial}.in"],
        cwd=directory,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stdout + result.stderr)
    return read_pressure(directory / f"{name}-{virial}.en")


def read_pressure(en_file):
    pressures = []
    for line in en_file.read_text().splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            pressures.append(float(fields[2]))
    return pressures[SKIP:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pq", required=True)
    parser.add_argument("--fixture", required=True, type=Path)
    args = parser.parse_args()

    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "case"
        shutil.copytree(args.fixture, directory)
        for name in ("shake", "mshake"):
            atomic = statistics.mean(run_pq(args.pq, directory, name, "atomic"))
            molecular = statistics.mean(run_pq(args.pq, directory, name, "molecular"))
            print(f"{name}: atomic {atomic:.1f} bar, molecular {molecular:.1f} bar")
            if abs(atomic - molecular) > TOLERANCE_BAR:
                problems.append(
                    f"{name}: atomic and molecular pressure differ by "
                    f"{atomic - molecular:.1f} bar (tolerance {TOLERANCE_BAR})"
                )

    for problem in problems:
        print(f"FAIL {problem}", file=sys.stderr)

    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
