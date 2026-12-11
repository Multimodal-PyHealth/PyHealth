"""Each subpackage in the tasks/processors/datasets import loop imports first.

A pytest session imports pyhealth once, in one order, so a circular import
that only breaks when a user imports a different subpackage first passes
unnoticed. Each check here runs in a fresh interpreter.
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

import pyhealth

REPO_ROOT = str(Path(pyhealth.__file__).resolve().parents[1])


class TestFreshImport(unittest.TestCase):
    def test_each_subpackage_imports_first(self):
        path = [REPO_ROOT, os.environ.get("PYTHONPATH", "")]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in path if p))
        for module in ("pyhealth.tasks", "pyhealth.processors", "pyhealth.datasets"):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-c", f"import {module}"],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=600,
                )
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])


if __name__ == "__main__":
    unittest.main()
