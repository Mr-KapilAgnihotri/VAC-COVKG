"""Kept for the old command. Same as: python -m mirror.build --download --no-probe (list only without --download)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mirror import fetch  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    only = args[args.index("--only") + 1].split(",") if "--only" in args else []
    fetch.fetch_all(only, download_files="--download" in args)
