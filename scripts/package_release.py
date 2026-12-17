"""Create a checked, identity-free ZIP snapshot outside the repository tree."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "outputs", "build", "dist"}


def inventory(root):
    paths = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if any(part in EXCLUDE_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if path.is_symlink():
            raise ValueError(f"Symlink must be reviewed before packaging: {rel}")
        if not path.is_file():
            continue
        if ((path.name.startswith(".env") and path.name != ".env.example") or path.name.endswith(".local.json") or path.suffix.lower() in {".pem", ".key", ".log", ".zip"}):
            raise ValueError(f"Private/generated file in release tree: {rel}")
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("Place the ZIP outside the repository tree")
    if output.exists():
        parser.error("Output exists; choose a new ZIP filename")
    paths = inventory(ROOT)
    for script in ("check_release.py", "validate_transformation.py", "check_judge_prompt_alignment.py"):
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / script)], cwd=ROOT, check=True)
    files = [p for p in paths if p.name != "SHA256SUMS"]
    lines = [f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT).as_posix()}\n" for path in files]
    with (ROOT / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(lines))
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for path in sorted([*files, ROOT / "SHA256SUMS"]):
            entry = ZipInfo(path.relative_to(ROOT).as_posix(), date_time=(2026, 12, 18, 0, 0, 0))
            entry.compress_type = ZIP_DEFLATED
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, path.read_bytes())
    with ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC validation failed")
        for path in [*files, ROOT / "SHA256SUMS"]:
            if archive.read(path.relative_to(ROOT).as_posix()) != path.read_bytes():
                raise ValueError("ZIP/source byte mismatch")
    print(f"PASS: {len(files) + 1} files; ZIP matches the checked tree")
    print(f"SHA256 {hashlib.sha256(output.read_bytes()).hexdigest()}")
    print(output)


if __name__ == "__main__":
    main()
