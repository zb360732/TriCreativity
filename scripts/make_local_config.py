"""Create credential-free local config copies; never overwrite existing files."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    for name in ("models", "judges"):
        source = ROOT / "configs" / f"{name}.example.json"
        target = ROOT / "configs" / f"{name}.local.json"
        if target.exists():
            print(f"Kept existing {target.relative_to(ROOT)}")
        else:
            shutil.copyfile(source, target)
            print(f"Created {target.relative_to(ROOT)}; edit endpoint/model and set the named API-key environment variables.")
