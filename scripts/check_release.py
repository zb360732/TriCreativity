"""Offline syntax, JSON and obvious credential checks; not a full security audit."""
import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
IGNORE = {".git", ".venv", "venv", "__pycache__", "outputs"}


def main():
    errors = []
    counts = {"python": 0, "json": 0}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(p in IGNORE for p in path.relative_to(ROOT).parts):
            continue
        if path.name.endswith(".local.json") or path.name == ".env":
            continue
        rel = path.relative_to(ROOT).as_posix()
        if path.stat().st_size >= 100 * 1024 * 1024:
            errors.append(f"GitHub-size limit: {rel}")
        if path.suffix not in {".py", ".json", ".md", ".txt", ".toml", ".yaml", ".yml", ".sh", ".ps1"} and path.name != ".env.example":
            continue
        text = path.read_text(encoding="utf-8-sig")
        try:
            if path.suffix == ".py":
                ast.parse(text, filename=rel)
                counts["python"] += 1
            elif path.suffix == ".json":
                json.loads(text)
                counts["json"] += 1
        except (SyntaxError, ValueError) as exc:
            errors.append(f"Parse failure: {rel}: {type(exc).__name__}")
        if re.search(r"sk-[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----", text):
            errors.append(f"Possible credential (value suppressed): {rel}")
        if re.search(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+|/(?:home|Users)/[A-Za-z0-9_.-]+", text):
            errors.append(f"Personal absolute path (value suppressed): {rel}")
    print(json.dumps({"checked": counts, "errors": errors}, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main())
