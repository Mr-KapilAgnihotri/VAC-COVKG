"""
BUILD THE LOCAL CovKG MIRROR, end to end.

    python -m mirror.build                     load downloaded dumps (skips loaded ones), check, probe
    python -m mirror.build --download          first list + download missing dumps (resumable)
    python -m mirror.build --only vaccine,cdw  restrict to files whose path contains these words
    python -m mirror.build --rebuild           delete data/mirror and load again
    python -m mirror.build --check-only        only compare data/mirror/load_stats.json with the paper
    python -m mirror.build --no-probe          skip the discovery report (data/covkg_probe.json)

Exit code 0 only if every check passes, so it can gate later phases.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import check, config, fetch, load


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mirror.build")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--dumps", type=Path, default=config.DUMPS_DIR)
    ap.add_argument("--mirror", type=Path, default=config.MIRROR_DIR)
    a = ap.parse_args(argv)
    only = [w.strip() for w in a.only.split(",") if w.strip()]

    if a.check_only:
        stats = load.read_stats(a.mirror)
    else:
        if a.download:
            print("== fetch")
            fetch.fetch_all(only, a.dumps)
        print("== load")
        stats = load.load(a.dumps, a.mirror, only, a.rebuild)
        print(f"  {stats['total_triples']:,} triples in {len(stats['graphs'])} graphs")

    print("== check against the paper (Table 5)")
    ok = check.report(check.check(stats))

    if not (a.no_probe or a.check_only):
        print("== probe")
        from . import probe
        probe.main(["--mirror", str(a.mirror)])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
