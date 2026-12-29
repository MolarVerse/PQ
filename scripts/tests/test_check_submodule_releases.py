from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "check_submodule_releases.py"


class SubmoduleReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.env = dict(
            os.environ,
            GIT_AUTHOR_NAME="t",
            GIT_AUTHOR_EMAIL="t@example.com",
            GIT_COMMITTER_NAME="t",
            GIT_COMMITTER_EMAIL="t@example.com",
            GIT_CONFIG_GLOBAL="/dev/null",
            GIT_CONFIG_SYSTEM="/dev/null",
        )
        self.library = root / "library"
        self.library.mkdir()
        self.git(self.library, "init", "-q")
        (self.library / "file").write_text("1")
        self.git(self.library, "add", "file")
        self.git(self.library, "commit", "-q", "-m", "one")
        self.first = self.git(self.library, "rev-parse", "HEAD").strip()
        (self.library / "file").write_text("2")
        self.git(self.library, "commit", "-q", "-am", "two")
        self.second = self.git(self.library, "rev-parse", "HEAD").strip()
        self.project = root / "project"
        self.project.mkdir()
        self.git(self.project, "init", "-q")
        self.git(self.project, "config", "protocol.file.allow", "always")

    def tearDown(self):
        self.temp.cleanup()

    def git(self, cwd, *args):
        return subprocess.check_output(
            ["git", *args], cwd=cwd, env=self.env, text=True
        )

    def pin(self, commit):
        self.git(
            self.project,
            "-c",
            "protocol.file.allow=always",
            "submodule",
            "add",
            "-q",
            str(self.library),
            "external/lib",
        )
        self.git(self.project / "external/lib", "checkout", "-q", commit)
        self.git(self.project, "add", "-A")
        self.git(self.project, "commit", "-q", "-m", "pin")

    def check(self, *paths):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *paths],
            cwd=self.project,
            env=self.env,
            capture_output=True,
            text=True,
        )

    def assert_released(self, tag, *tag_options):
        self.git(self.library, "tag", *tag_options, tag, self.first)
        self.pin(self.first)
        result = self.check("external/lib")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(tag, result.stdout)

    def test_a_plain_release_tag_passes(self):
        self.assert_released("1.0.0")

    def test_an_annotated_v_prefixed_release_tag_passes(self):
        self.assert_released("v2.0.0", "-a", "-m", "release")

    def test_an_untagged_commit_fails(self):
        self.git(self.library, "tag", "1.0.0", self.first)
        self.pin(self.second)
        result = self.check("external/lib")
        self.assertEqual(result.returncode, 1)
        self.assertIn("not a released version", result.stderr)

    def test_a_tag_that_is_not_a_release_version_fails(self):
        self.git(self.library, "tag", "wip-branch-tag", self.first)
        self.pin(self.first)
        self.assertEqual(self.check("external/lib").returncode, 1)

    def test_a_path_that_is_no_submodule_and_a_git_error_stop_the_check(self):
        self.pin(self.first)
        result = self.check("external/other")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cannot check external/other", result.stderr)
        self.git(self.project, "config", "--file", ".gitmodules",
                 "submodule.external/lib.url", str(self.library) + "-missing")
        result = self.check("external/lib")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cannot check external/lib", result.stderr)


if __name__ == "__main__":
    unittest.main()
