"""Verify release tracking rules in a disposable Git metadata directory."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    files = [
        p.relative_to(ROOT).as_posix()
        for p in ROOT.rglob("*")
        if p.is_file()
        and ".git" not in p.relative_to(ROOT).parts
        and "__pycache__" not in p.parts
        and p.name != ".DS_Store"
        and not p.name.endswith(".local.json")
        and p.name != ".env"
        and "outputs" not in p.relative_to(ROOT).parts
    ]
    with tempfile.TemporaryDirectory(prefix="tricreativity-gitignore-") as tmp:
        subprocess.run(["git", "-C", tmp, "init", "--quiet"], check=True)
        command = ["git", f"--git-dir={Path(tmp) / '.git'}", f"--work-tree={ROOT}", "check-ignore", "--no-index", "-z", "--stdin"]
        result = subprocess.run(command, input="\0".join(files).encode() + b"\0", capture_output=True, cwd=ROOT)
        assert result.returncode in (0, 1), result.stderr.decode(errors="replace")
        assert not result.stdout, "Release files unexpectedly ignored: " + result.stdout.decode().replace("\0", "\n")
        expected = ["configs/models.local.json", ".env", "evalscope/dataprocess/combination/rat/RAT.xlsx"]
        private = subprocess.run(command, input="\0".join(expected).encode() + b"\0", capture_output=True, cwd=ROOT)
        assert private.returncode == 0, private.stderr.decode(errors="replace")
        assert set(private.stdout.decode().strip("\0").split("\0")) == set(expected)
    print(f"PASS: {len(files)} release files are trackable; local configs and external raw data are ignored.")
