"""Check both DFTB+ drivers against recorded Perl results; usage: <scripts dir> <tests/data/dftbplusScript>.

Each case holds the inputs, the files real DFTB+ 25.1 wrote (replayed by a
fake dftb+; qmmm-variant: DFTB+ 26.1), and every file the Perl driver left
behind for the same calls.
"""
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(sys.argv.pop(1)).resolve()
DATA = Path(sys.argv.pop(1)).resolve()
FAKE = r'''#!/usr/bin/env python3
import os, shutil
from pathlib import Path
store = Path(os.environ["FAKE_DFTB_DIR"])
counter = Path(".fake_dftb_calls")
index = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(index + 1))
shutil.copyfile("dftb_in.hsd", f"seen_dftb_in.{index}.hsd")
for path in sorted((store / str(index)).iterdir()):
    shutil.copyfile(path, path.name)
'''


class DftbplusScriptTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pq-dftb-")
        self.root = Path(self.temp.name)
        fake = self.root / "bin" / "dftb+"
        fake.parent.mkdir()
        fake.write_text(FAKE)
        fake.chmod(0o755)
        self.path = f"{fake.parent}{os.pathsep}{os.environ['PATH']}"

    def tearDown(self):
        self.temp.cleanup()

    def run_script(self, script, work, args, env):
        interpreter = [sys.executable] if script.endswith(".py") else ["perl"]
        return subprocess.run([*interpreter, str(SCRIPTS / script), *args],
                              cwd=work, env=env, capture_output=True, check=False)

    def test_matches_perl_byte_for_byte(self):
        cases = sorted(p for p in DATA.iterdir() if p.is_dir())
        self.assertGreaterEqual(len(cases), 5)
        scripts = ["dftbplus_periodic_stress.py"]
        if shutil.which("perl"):
            scripts.append("dftbplus_periodic_stress")
        for script in scripts:
            for case in cases:
                with self.subTest(script=script, case=case.name):
                    work = self.root / script / case.name
                    shutil.copytree(case / "inputs", work)
                    env = dict(os.environ, PATH=self.path, FAKE_DFTB_DIR=str(case / "dftb"))
                    done = self.run_script(script, work, (case / "args").read_text().split(), env)
                    self.assertEqual((case / "failed").read_text().strip() == "1", done.returncode != 0,
                                     done.stderr.decode(errors="replace"))
                    want = {p.name: p.read_bytes() for p in (case / "expected").iterdir()}
                    got = {p.name: p.read_bytes() for p in work.iterdir() if p.is_file()}
                    self.assertEqual(sorted(want), sorted(got))
                    for name, data in want.items():
                        self.assertEqual(data, got[name], name)

    def test_point_charge_forces_exclude_the_bare_coulomb_term(self):
        bohr = 0.529177210903
        case = DATA / "qmmm"
        work = self.root / "forces"
        shutil.copytree(case / "inputs", work)
        env = dict(os.environ, PATH=self.path, FAKE_DFTB_DIR=str(case / "dftb"))
        done = self.run_script("dftbplus_periodic_stress.py", work, (case / "args").read_text().split(), env)
        self.assertEqual(done.returncode, 0, done.stderr.decode(errors="replace"))

        detailed = (case / "dftb" / "0" / "detailed.out").read_text().splitlines()
        start = next(i for i, line in enumerate(detailed) if line.strip() == "Total Forces")
        geometry = (case / "inputs" / "coords").read_text().splitlines()
        n_qm = int(geometry[0].split()[0])
        embedded = [[float(v) for v in line.split()[-3:]] for line in detailed[start + 1:start + 1 + n_qm]]
        positions = [[float(v) / bohr for v in line.split()[2:5]] for line in geometry[2:2 + n_qm]]
        point_charges = [[float(v) for v in line.split()]
                         for line in (case / "inputs" / "pointcharges").read_text().splitlines()]
        charges = [float(line) for line in (work / "qm_charges").read_text().splitlines()[:n_qm]]
        written = [[float(v) for v in line.split()]
                   for line in (work / "qm_forces").read_text().splitlines()[1:1 + n_qm]]

        self.assertEqual(len(written), n_qm)
        for atom in range(n_qm):
            bare = [0.0, 0.0, 0.0]
            for x, y, z, charge in point_charges:
                delta = [positions[atom][0] - x / bohr, positions[atom][1] - y / bohr, positions[atom][2] - z / bohr]
                distance = math.hypot(*delta)
                for axis in range(3):
                    bare[axis] += charges[atom] * charge * delta[axis] / distance ** 3
            for axis in range(3):
                self.assertAlmostEqual(written[atom][axis], bare[axis] - embedded[atom][axis], delta=1e-12)
        self.assertEqual((work / ".fake_dftb_calls").read_text(), "1")

    def test_missing_dftb_output_fails(self):
        case = DATA / "qmmm"
        work = self.root / "broken"
        shutil.copytree(case / "inputs", work)
        empty = self.root / "empty" / "0"
        empty.mkdir(parents=True)
        env = dict(os.environ, PATH=self.path, FAKE_DFTB_DIR=str(empty.parent))
        done = self.run_script("dftbplus_periodic_stress.py", work, (case / "args").read_text().split(), env)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn(b"Error moving detailed.out", done.stderr)


if __name__ == "__main__":
    unittest.main()
