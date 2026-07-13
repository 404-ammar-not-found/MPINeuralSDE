"""CLI entry; runs scripts/run_deterministic_benchmark.py."""
from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    here = Path(__file__).resolve().parent.parent
    script = here / "scripts" / "run_deterministic_benchmark.py"
    if not script.is_file():
        sys.stderr.write(f"could not locate {script}\n")
        sys.exit(2)
    import runpy
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
