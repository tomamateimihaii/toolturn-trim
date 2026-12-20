import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def run(*args, raw=b""):
    return subprocess.run(
        [sys.executable, "-m", "toolturn_trim", *args], input=raw, capture_output=True, timeout=30
    )


class CliTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="tool turn ")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "trimmed request.json"

    def test_demo_produces_a_valid_request_and_no_payload_on_stdout(self):
        result = run("--demo", "--json", "--out", self.path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn(b"pencil", result.stdout)
        report = json.loads(result.stdout)
        self.assertEqual(report["naive_slice"], "orphan_tool_result")
        self.assertEqual(report["after"]["bytes"], self.path.stat().st_size)
        self.assertEqual(report["after"]["messages"], 5)
        self.assertEqual(report["after"]["calls"], 2)
        again = run(self.path, "--json")
        self.assertEqual(json.loads(again.stdout)["before"], report["after"])

    def test_existing_file_never_overwritten(self):
        self.path.write_bytes(b"untouched")
        result = run("--demo", "--out", self.path)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(self.path.read_bytes(), b"untouched")

    def test_size_error_does_not_write(self):
        result = run("--demo", "--out", self.path, "--max-messages", "4", "--json")
        self.assertEqual(result.returncode, 1)
        self.assertFalse(self.path.exists())
        report = json.loads(result.stdout)
        self.assertFalse(report["written"])
        self.assertEqual(report["after"]["messages"], 5)

    def test_precision_and_unicode_survive_stdin(self):
        data = (
            '{"temperature":0.1234567890123456789012345,'
            '"messages":[{"role":"user","content":"💡"}]}'
        ).encode()
        result = run("-", "--max-bytes", str(len(data)), "--out", self.path, raw=data)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.path.read_bytes(), data)

    def test_no_payload_on_errors(self):
        for raw in (
            b"private",
            b'{"a":"private","a":1}',
            b'{"messages":[{"role":"private"}]}',
            b'{"messages":[{"role":"user","content":"\\ud800"}]}',
            b'{"value":NaN}',
            b"\xffprivate",
        ):
            result = run("-", "--json", "--out", self.path, raw=raw)
            self.assertEqual(result.returncode, 2)
            self.assertIn("error", json.loads(result.stdout))
            self.assertNotIn(b"private", result.stderr + result.stdout)
            self.assertFalse(self.path.exists())
