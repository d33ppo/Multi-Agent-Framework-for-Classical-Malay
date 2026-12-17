"""
Runs the Node tests of the frontend scripts: frontend/safe_markdown.js (tests/test_safe_markdown.js),
which shows the LLM's Markdown as bold and italic without parsing model text as HTML, and
frontend/error_messages.js (tests/test_error_messages.js), which shows every server error in Malay, and
frontend/text_diff.js (tests/test_text_diff.js), which marks a librarian's corrections word by word.
Skipped when Node is not installed; the page-level checks are in tests/test_upload_jobs.py.
"""

import shutil
import subprocess
import unittest
from pathlib import Path

NODE = shutil.which("node")
TEST_FILE = Path(__file__).with_name("test_safe_markdown.js")
ERROR_TEST_FILE = Path(__file__).with_name("test_error_messages.js")
DIFF_TEST_FILE = Path(__file__).with_name("test_text_diff.js")


@unittest.skipIf(NODE is None, "Node.js is not installed")
class SafeMarkdownNodeTests(unittest.TestCase):
    def test_node_suite_passes(self):
        result = subprocess.run(
            [NODE, "--test", str(TEST_FILE)], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_error_message_suite_passes(self):
        result = subprocess.run(
            [NODE, "--test", str(ERROR_TEST_FILE)], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_text_diff_suite_passes(self):
        result = subprocess.run(
            [NODE, "--test", str(DIFF_TEST_FILE)], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
