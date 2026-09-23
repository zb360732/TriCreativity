"""Run the original mocked TCE unit tests without installing EvalScope."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "enhance")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "enhance/tests", "-p", "test_triskill.py", "-v"], cwd=ROOT, env=env)
    raise SystemExit(result.returncode)
