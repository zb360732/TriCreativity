"""Release guards; no backend imports or live network access."""
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from package_release import inventory
from run_benchmark import validate_live_config


class ReleaseHelperTests(unittest.TestCase):
    def test_three_distinct_judges_required(self):
        entries = [{"model": name, "api_url": "http://localhost:8000/v1"} for name in ("model-a", "model-b", "model-c")]
        validate_live_config({"models": entries}, judges=True)
        for wrong in ([], entries[:2], [entries[0]] * 3):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_live_config({"models": wrong}, judges=True)

    def test_placeholder_and_malformed_models_rejected(self):
        for wrong in ({}, {"models": []}, {"models": [None]}, {"models": [{"model": "YOUR_MODEL_ID", "api_url": "http://localhost"}]}):
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                validate_live_config(wrong)

    def test_packager_rejects_private_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "judge.local.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Private/generated"):
                inventory(root)

    def test_packager_excludes_git_and_run_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in (".git", "outputs", "__pycache__"):
                (root / name).mkdir()
                (root / name / "private.txt").write_text("excluded", encoding="utf-8")
            (root / "README.md").write_text("public", encoding="utf-8")
            self.assertEqual([p.name for p in inventory(root)], ["README.md"])


if __name__ == "__main__":
    unittest.main()
