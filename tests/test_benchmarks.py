import pathlib
import re
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
class SimdTests(unittest.TestCase):
    def test_benchmarks(self):
        with tempfile.TemporaryDirectory() as tmp:
            for src in ("vector_vector", "matrix_vector", "matrix_matrix"):
                exe = pathlib.Path(tmp) / src
                subprocess.run(["g++", "-O0", "-msse3", "-std=c++17", "-Wall", "-Wextra", str(ROOT/(src+".cpp")), "-o", str(exe)], check=True)
                output = subprocess.run([str(exe)], capture_output=True, text=True, check=True, timeout=90).stdout
                self.assertEqual(output.count("Correctness: PASSED"), 3, output)
                self.assertNotIn("Correctness: FAILED", output)

if __name__ == "__main__": unittest.main()
