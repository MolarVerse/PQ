"""integration_tests/outputs.py: comparison of the restart and table files."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "integration_tests"))

import outputs  # noqa: E402

VIRIAL = "  1\t 1.00000e+03 2.0e+00 0.0 2.0e+00 5.0e+02 0.0 0.0 0.0 7.0e+02\n"
MOMENTUM = "  1\t 1e-13 -2e-13 1e-14 2e-13 2.00000e+02 5.0e+01 6.0e+01 2.1e+02\n"
BOX = "  1\t 10.0 11.0 12.0 90.0 90.0 90.0\n"
RESTART = (
    "Step 10\nBox 27.4421 27.4421 27.4421 90 90 90\n"
    "O 1 5 -4.18544353 6.85153329 0.00000001 -2.6e+11 4.7e+12 6.5e+12 "
    "14.36771293 13.3254 0.00000002\n")


class OutputComparisonTest(unittest.TestCase):
    def compare(self, extension, text, reference, **options):
        with tempfile.TemporaryDirectory() as directory:
            path, ref_path = Path(directory, "new"), Path(directory, "ref")
            path.write_text(text)
            ref_path.write_text(reference)
            return outputs.describe_output_difference(
                str(path), str(ref_path), extension, **options)

    def test_equal_files_have_no_difference(self):
        for extension, text in (("vir", VIRIAL), ("stress", VIRIAL),
                                ("mom", MOMENTUM), ("box", BOX),
                                ("rst", RESTART)):
            with self.subTest(extension):
                self.assertIsNone(self.compare(extension, text, text))

    def test_the_last_digit_may_differ(self):
        self.assertIsNone(self.compare(
            "vir", VIRIAL.replace("1.00000e+03", "1.00001e+03"), VIRIAL))

    def test_noise_is_relative_to_the_largest_component(self):
        self.assertIsNone(self.compare(
            "vir", VIRIAL.replace(" 0.0 ", " 1e-3 "), VIRIAL))

    def test_a_different_component_is_reported(self):
        text = self.compare(
            "vir", VIRIAL.replace("7.0e+02", "7.1e+02"), VIRIAL)
        self.assertIn("step 1, columns 2 to 10", text)
        self.assertIn("710.0 vs reference 700.0", text)

    def test_a_small_component_of_the_wrong_size_is_reported(self):
        self.assertIsNotNone(self.compare(
            "stress", VIRIAL.replace("2.0e+00", "2.1e+00"), VIRIAL))

    def test_a_zero_tensor_must_stay_zero(self):
        zero = "1 " + " ".join(["0.0"] * 9) + "\n"
        self.assertIsNone(self.compare("stress", zero, zero))
        self.assertIsNotNone(self.compare(
            "stress", zero.replace("0.0", "1e-9", 1), zero))

    def test_the_noise_of_a_zero_virial_is_ignored(self):
        noise = "2 " + " ".join(["-5.14574e-14"] * 9) + "\n"
        other = noise.replace("-5.14574e-14", "-2.90111e-14", 3)
        self.assertIsNone(self.compare("vir", other, noise))
        self.assertIsNotNone(self.compare(
            "vir", noise.replace("-5.14574e-14", "1e-6", 1), noise))

    def test_the_noise_of_the_total_momentum_is_ignored(self):
        self.assertIsNone(self.compare(
            "mom", MOMENTUM.replace("-2e-13", "3e-12"), MOMENTUM))
        self.assertIsNotNone(self.compare(
            "mom", MOMENTUM.replace("-2e-13", "3e-6"), MOMENTUM))

    def test_a_box_that_differs_is_reported(self):
        self.assertIsNotNone(self.compare(
            "box", BOX.replace("11.0", "11.00001"), BOX))

    def test_nan_is_reported(self):
        for extension, text, old in (("vir", VIRIAL, "5.0e+02"),
                                     ("rst", RESTART, "6.85153329")):
            with self.subTest(extension):
                self.assertIsNotNone(self.compare(
                    extension, text.replace(old, "nan"), text))
                self.assertIsNotNone(self.compare(
                    extension, text, text.replace(old, "nan")))

    def test_rows_steps_and_columns_must_agree(self):
        self.assertIn("2 rows", self.compare("vir", VIRIAL * 2, VIRIAL))
        self.assertIsNotNone(self.compare(
            "vir", VIRIAL.replace("  1\t", "  2\t"), VIRIAL))
        self.assertIsNotNone(self.compare(
            "vir", VIRIAL.replace("\n", " 1.0\n"), VIRIAL))

    def test_the_new_header_of_a_restart_file_is_accepted(self):
        new = "!META_DATA Version v1.2.0\n" + RESTART.replace(
            "Step 10", "Step 10 Simulation_Time 0.02").replace(
            "27.4421 ", "27.442057740280266 ")
        self.assertIsNone(self.compare("rst", new, RESTART))

    def test_every_part_of_a_restart_file_is_compared(self):
        for old, new in (("Step 10", "Step 11"), ("27.4421 90", "27.4431 90"),
                         ("O 1 5", "H 1 5"), ("O 1 5", "O 1 4"),
                         ("6.85153329", "6.8525"), ("4.7e+12", "4.8e+12"),
                         ("13.3254", "13.3264")):
            with self.subTest(old):
                self.assertIsNotNone(self.compare(
                    "rst", RESTART.replace(old, new), RESTART))

    def test_the_absolute_tolerance_is_for_the_forces_only(self):
        force = RESTART.replace("13.3254", "13.3260")
        self.assertIsNone(self.compare("rst", force, RESTART, force_atol=1e-3))
        position = RESTART.replace("6.85153329", "6.852")
        self.assertIsNotNone(
            self.compare("rst", position, RESTART, force_atol=1e-3))

    def test_the_number_of_reported_differences_is_limited(self):
        text = self.compare("vir", VIRIAL.replace("7.0", "8.0") * 9, VIRIAL * 9)
        self.assertIn("9 differences", text)
        self.assertIn("and 4 more", text)


if __name__ == "__main__":
    unittest.main()
