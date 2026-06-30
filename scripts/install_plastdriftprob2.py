#!/usr/bin/env python3
"""Install the custom plastdriftprob2 model into the local OpenDrift package."""

from pathlib import Path
import shutil
import sys


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    source_file = project_root / "opendrift_patch" / "opendrift" / "models" / "plastdriftprob2.py"

    if not source_file.exists():
        print(f"Source file not found: {source_file}")
        return 1

    try:
        import opendrift  # noqa: F401
        import opendrift.models
    except Exception as exc:
        print("OpenDrift is not importable in this environment.")
        print(f"Details: {exc}")
        return 1

    target_dir = Path(opendrift.models.__file__).resolve().parent
    target_file = target_dir / "plastdriftprob2.py"

    shutil.copy2(source_file, target_file)
    print(f"Installed: {target_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
