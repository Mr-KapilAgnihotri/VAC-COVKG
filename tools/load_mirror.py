"""Kept for the old command. Same as: python -m mirror.build [--only ...] [--rebuild] [--no-probe]."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mirror.build import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
