"""Kept for the old command. Same as: python -m mirror.probe [--mirror data\mirror | --endpoint URL]."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mirror.probe import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
