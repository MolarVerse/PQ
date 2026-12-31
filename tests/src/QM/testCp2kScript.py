"""Exercise the CP2K subprocess/file contract without a CP2K install."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(sys.argv.pop(1)).resolve()
TEMPLATE = Path(sys.argv.pop(1)).read_text()
FAKE = r'''#!/usr/bin/env python3
from pathlib import Path
import os
import re
import sys
args = sys.argv[1:]
inp = Path(args[args.index("-i") + 1])
out = Path(args[args.index("-o") + 1])
text = inp.read_text()
Path("calls").write_text(text)
mode = os.environ.get("FAKE_MODE", "")
if mode == "crash":
    sys.exit(3)
assert not re.search(r"__[A-Z_]+__", text)
n = len(re.findall(r"^\s+[A-Z][a-z]?\s+\S+\s+\S+\s+\S+\s*$", text.split("&COORD")[1], re.M))
lines = ["header\n"]
if mode != "nocharges":
    lines.append(" Mulliken Population Analysis\n\n # Atom Element Kind Population Net charge\n")
    for i in range(n):
        q = 0.1 if i else -0.2
        if mode == "badsum" and i == 0:
            q = -0.5
        element = "O" if i == 0 else "H"
        if mode == "spin":  # alpha and beta population, net charge, spin moment
            lines.append(f"   {i + 1}   {element}   1   3.0   3.0   {q}   0.5\n")
        else:
            lines.append(f"   {i + 1}   {element}   1   6.0   {q}\n")
lines.append(" ENERGY| Total FORCE_EVAL ( QS ) energy [hartree]   -17.5\n")
if mode != "noforces":
    lines.append(" FORCES| Atomic forces [hartree/bohr]\n FORCES|   Atom x y z |f|\n")
    for i in range(n):
        lines.append(f" FORCES| {i + 1} 1.0E-02 -2.0E-02 3.0E-02 4.0E-02\n")
    lines.append(" FORCES| Sum 0 0 0\n")
if "PERIODIC XYZ" in text and mode != "nostress":
    lines.append(" STRESS| Analytical stress tensor [bar]\n STRESS| x y z\n")
    lines.append(" STRESS| x 2.94210157E+08 0.0 0.0\n STRESS| y 0.0 5.88420314E+08 0.0\n")
    lines.append(" STRESS| z 0.0 0.0 0.0\n")
if mode == "noscf":
    lines.append(" *** SCF run NOT converged ***\n")
lines.append(" *** PROGRAM ENDED AT now\n")
with out.open("a") as f:
    f.write("".join(lines))
'''
WATER = "3\n{cell}\nO 0 0 0.1\nH 0 0.7 -0.5\nH 0 -0.7 -0.5\n"
PERIODIC = 'Lattice="8 0 0 0 9 0 0 0 10" pbc="T T T"'


class Cp2kScriptTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="pq cp2k; ")
        self.work = Path(self.temp.name)
        (self.work / "cp2k.template").write_text(TEMPLATE)
        self.exe = self.work / "fake cp2k"
        self.exe.write_text(FAKE)
        self.exe.chmod(0o755)
        self.env = dict(os.environ, CP2K_EXE=str(self.exe))
        self.env.pop("FAKE_MODE", None)

    def tearDown(self):
        self.temp.cleanup()

    def run_script(self, cell=PERIODIC, mode="", ok=True, pc=False, template="cp2k.template"):
        (self.work / "cp2k_coord.xyz").write_text(WATER.format(cell=cell))
        env = dict(self.env, FAKE_MODE=mode)
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "0", "1", str(int(pc)), template, "pc"],
            cwd=self.work, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return result

    def test_periodic_run_converts_forces_charges_and_stress(self):
        self.run_script()
        values = [float(x) for x in (self.work / "qm_forces").read_text().split()]
        self.assertEqual(values[0], -17.5)
        self.assertEqual(len(values), 1 + 9)
        self.assertEqual(values[1:4], [-0.01, 0.02, -0.03])  # gradient = -force
        self.assertEqual([float(x) for x in (self.work / "qm_charges").read_text().split()],
                         [-0.2, 0.1, 0.1])
        stress = [float(x) for x in (self.work / "stress_tensor").read_text().split()]
        self.assertAlmostEqual(stress[0], 1.0, places=6)  # bar -> Eh/bohr^3
        self.assertAlmostEqual(stress[4], 2.0, places=6)
        self.assertEqual(len(stress), 9)

    def test_the_input_receives_cell_coordinates_and_charge(self):
        self.run_script()
        text = (self.work / "calls").read_text()
        self.assertIn("A 8.000000000000 0.000000000000 0.000000000000", text)
        self.assertIn("C 0.000000000000 0.000000000000 10.000000000000", text)
        self.assertIn("PERIODIC XYZ", text)
        self.assertIn("POISSON_SOLVER PERIODIC", text)
        self.assertIn("O 0.000000000000 0.000000000000 0.100000000000", text)
        self.assertIn("CHARGE 0", text)
        self.assertNotIn("PQ fills in __CHARGE__", text)  # comments are dropped

    def test_a_non_periodic_run_uses_a_padded_cubic_cell_and_no_stress(self):
        self.run_script(cell="")
        text = (self.work / "calls").read_text()
        self.assertIn("PERIODIC NONE", text)
        self.assertIn("POISSON_SOLVER WAVELET", text)
        self.assertIn("ABC 13.4", text)  # 1.4 A extent + 2 * 6 A padding
        self.assertIn("O 6.000000000000 6.700000000000 6.600000000000", text)
        self.assertFalse((self.work / "stress_tensor").exists())
        self.assertTrue((self.work / "qm_forces").exists())

    def test_a_stale_output_file_is_not_reused(self):
        (self.work / "cp2k_pq.out").write_text(" *** PROGRAM ENDED AT old\n")
        self.run_script(mode="crash", ok=False)
        self.assertFalse((self.work / "qm_forces").exists())

    def test_failures_remove_the_results_and_name_the_problem(self):
        cases = {
            "crash": "CP2K failed",
            "noscf": "did not converge",
            "noforces": "Missing forces",
            "nocharges": "Missing Mulliken charges",
            "badsum": "do not sum to the QM charge",
            "nostress": "Missing stress",
        }
        for mode, message in cases.items():
            for name in ("qm_forces", "qm_charges", "stress_tensor"):
                (self.work / name).write_text("stale")
            result = self.run_script(mode=mode, ok=False)
            self.assertIn(message, result.stderr, mode)
            for name in ("qm_forces", "qm_charges", "stress_tensor"):
                self.assertFalse((self.work / name).exists(), (mode, name))

    def test_point_charges_are_rejected(self):
        result = self.run_script(ok=False, pc=True)
        self.assertIn("does not support point charges", result.stderr)

    def test_templates_without_the_required_parts_are_rejected(self):
        broken = {
            "no-coord": TEMPLATE.replace("__COORD__", ""),
            "no-cell": TEMPLATE.replace("__CELL__", ""),
            "no-charge": TEMPLATE.replace("__CHARGE__", "0"),
            "run-type": TEMPLATE.replace("ENERGY_FORCE", "GEO_OPT"),
        }
        for name, contents in broken.items():
            (self.work / name).write_text(contents)
            result = self.run_script(ok=False, template=name)
            self.assertIn("PQ CP2K:", result.stderr, name)
        (self.work / "own-cell").write_text(TEMPLATE + "\n&CELL\n&END CELL\n")
        result = self.run_script(ok=False, template="own-cell")
        self.assertIn("instead of &CELL/&COORD", result.stderr)

    def test_a_missing_executable_is_reported(self):
        self.env["CP2K_EXE"] = str(self.work / "does-not-exist")
        result = self.run_script(ok=False)
        self.assertIn("CP2K not found", result.stderr)

    def test_the_wrong_number_of_arguments_is_rejected(self):
        result = subprocess.run([sys.executable, str(SCRIPT), "0"], cwd=self.work,
                                env=self.env, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Usage", result.stderr)

    def test_spin_polarized_charges_use_the_net_charge_column(self):
        self.run_script(mode="spin")
        charges = (self.work / "qm_charges").read_text().split()
        self.assertEqual([round(float(value), 6) for value in charges], [-0.2, 0.1, 0.1])

    def test_a_template_that_is_the_generated_input_or_output_is_rejected(self):
        for name in ("cp2k_pq.inp", "cp2k_pq.out"):
            (self.work / name).write_text(TEMPLATE)
            result = self.run_script(ok=False, template=name)
            self.assertIn(f"cp2k_file must not be {name}", result.stderr)
            self.assertEqual((self.work / name).read_text(), TEMPLATE)

    def test_comment_markers_inside_quotes_are_kept_and_others_removed(self):
        (self.work / "quoted").write_text(
            TEMPLATE + '\n  BASIS_SET_FILE_NAME "basis#local!" ! drop __POISSON__ now\n')
        self.run_script(template="quoted")
        text = (self.work / "calls").read_text()
        self.assertIn('"basis#local!"', text)
        self.assertNotIn("drop", text)

    def test_a_placeholder_only_in_a_comment_does_not_count(self):
        for marker in ("#", "!"):
            (self.work / "commented").write_text(
                TEMPLATE.replace("__COORD__", "") + f"\n{marker} __COORD__\n")
            result = self.run_script(ok=False, template="commented")
            self.assertIn("missing __COORD__", result.stderr, marker)

    def test_an_isolated_system_needs_a_poisson_block(self):
        (self.work / "no-poisson").write_text(TEMPLATE.replace("__POISSON__", ""))
        result = self.run_script(cell="", ok=False, template="no-poisson")
        self.assertIn("needs __POISSON__", result.stderr)
        self.run_script(template="no-poisson")  # the periodic default is correct
        (self.work / "own-poisson").write_text(
            TEMPLATE.replace("__POISSON__", "&POISSON\n PERIODIC NONE\n&END POISSON"))
        self.run_script(cell="", template="own-poisson")


if __name__ == "__main__":
    unittest.main()
