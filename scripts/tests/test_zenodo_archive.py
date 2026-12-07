import json
import os
from pathlib import Path
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import tempfile
from threading import Thread
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "zenodo_archive.py"


class ZenodoArchiveTests(unittest.TestCase):
    def setUp(self):
        self.versions = [{"id": 20, "doi": "10.5281/zenodo.20", "metadata": {"version": "0.6.4"}}]
        self.requests = []
        self.bodies = {}
        self.fail_upload = False
        self.busy = 0
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def respond(self, status, data=None):
                self.send_response(status)
                self.end_headers()
                if data is not None:
                    self.wfile.write(json.dumps(data).encode())

            def handle_request(self):
                length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(length)
                owner.requests.append((self.command, self.path))
                owner.bodies[(self.command, self.path)] = body
                route = (self.command, self.path.split("?")[0])
                draft = "/api/records/30/draft"
                if self.headers.get("User-Agent") is None:
                    self.respond(403, {})
                elif self.headers.get("Accept") != "application/vnd.inveniordm.v1+json":
                    self.respond(500, {})
                elif route == ("GET", "/api/records/7/versions/latest") and owner.busy:
                    owner.busy -= 1
                    self.send_response(503)
                    self.send_header("Retry-After", "1")
                    self.end_headers()
                elif route == ("GET", "/api/records/20/versions"):
                    size = int(self.path.split("size=")[1].split("&")[0])
                    self.respond(400 if size > 25 else 200, {"hits": {"hits": owner.versions}, "links": {}})
                elif route == ("GET", "/api/records/7/versions/latest"):
                    self.respond(200, {"id": 20})
                elif route == ("POST", "/api/records/20/versions"):
                    self.respond(201, {
                        "id": 30,
                        "access": {"record": "public"},
                        "files": {"enabled": True},
                        "metadata": {"title": "PQ", "version": "0.6.4"},
                    })
                elif route == ("GET", f"{draft}/files"):
                    self.respond(200, {"entries": [{"key": "old.zip"}]})
                elif route[1].startswith(f"{draft}/files") and route[1].endswith("/content"):
                    self.respond(500 if owner.fail_upload else 200, {})
                elif route == ("POST", f"{draft}/actions/publish"):
                    self.respond(202, {"id": 30, "pids": {"doi": {"identifier": "10.5281/zenodo.30"}}})
                elif route[1].startswith(draft):
                    self.respond(204 if self.command == "DELETE" else 200, {} if self.command != "DELETE" else None)
                else:
                    self.respond(404, {})

            do_GET = do_POST = do_PUT = do_DELETE = handle_request

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.archive = Path(directory.name) / "PQ-1.1.0.zip"
        self.archive.write_bytes(b"source")

    def run_script(self, version="v1.1.0", token="secret"):
        env = dict(os.environ, ZENODO_API_URL=f"http://127.0.0.1:{self.server.server_port}/api")
        env.pop("ZENODO_TOKEN", None)
        if token:
            env["ZENODO_TOKEN"] = token
        return subprocess.run(
            [sys.executable, str(SCRIPT), version, str(self.archive), "--date", "2026-11-14", "--record", "7"],
            capture_output=True, text=True, env=env, check=False,
        )

    def test_publishes_new_version_with_archive(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("10.5281/zenodo.30", result.stdout)
        metadata = json.loads(self.bodies[("PUT", "/api/records/30/draft")])["metadata"]
        self.assertEqual(metadata, {"title": "PQ", "version": "1.1.0", "publication_date": "2026-11-14"})
        content = ("PUT", "/api/records/30/draft/files/PQ-1.1.0.zip/content")
        self.assertEqual(self.bodies[content], b"source")
        self.assertIn(("DELETE", "/api/records/30/draft/files/old.zip"), self.requests)
        self.assertEqual(self.requests[-1], ("POST", "/api/records/30/draft/actions/publish"))

    def test_skips_archived_version(self):
        self.versions.append({"id": 25, "doi": "10.5281/zenodo.25", "metadata": {"version": "1.1.0"}})
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("already archived: 10.5281/zenodo.25", result.stdout)
        self.assertNotIn(("POST", "/api/records/20/versions"), self.requests)

    def test_failed_upload_discards_draft(self):
        self.fail_upload = True
        result = self.run_script()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("HTTP 500", result.stderr)
        self.assertEqual(self.requests[-1], ("DELETE", "/api/records/30/draft"))
        self.assertNotIn(("POST", "/api/records/30/draft/actions/publish"), self.requests)

    def test_retries_busy_server(self):
        self.busy = 2
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr.count("retrying"), 2)
        self.assertIn("10.5281/zenodo.30", result.stdout)

    def test_requires_token_and_valid_version(self):
        self.assertIn("ZENODO_TOKEN is not set", self.run_script(token=None).stderr)
        self.assertIn("vX.Y.Z", self.run_script(version="1.1.0").stderr)
        self.assertIn("vX.Y.Z", self.run_script(version="v1").stderr)
        self.assertEqual(self.requests, [])


if __name__ == "__main__":
    unittest.main()
