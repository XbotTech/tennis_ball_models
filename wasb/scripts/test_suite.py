"""Run both existing unittest classes and zero-argument test functions."""
import importlib
import inspect
from pathlib import Path
import sys
import unittest

tests = Path(__file__).resolve().parents[1] / "tests"
sys.path.insert(0, str(tests))
suite = unittest.TestSuite()
for f in sorted(tests.glob("test_*.py")):
    m = importlib.import_module(f.stem)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(m))
    for key, fn in inspect.getmembers(m, inspect.isfunction):
        if key.startswith("test_") and fn.__module__ == m.__name__:
            suite.addTest(unittest.FunctionTestCase(fn))
raise SystemExit(not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful())
