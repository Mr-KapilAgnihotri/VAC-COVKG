"""Paths and names shared by the mirror package. Everything can be overridden (tests use tmp dirs)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DUMPS_DIR = Path(os.getenv("COVKG_DUMPS_DIR", ROOT / "data" / "covkg_dumps"))
MIRROR_DIR = Path(os.getenv("COVKG_MIRROR_DIR", ROOT / "data" / "mirror"))
PROBE_OUT = ROOT / "data" / "covkg_probe.json"

DUMPS_URL = "https://bike-csecu.com/datasets/CovKG/"
SKIP_DIRS = {"query/", "analytical-interface/"}       # web apps on the dump site, not data

# One named graph per dump file. Analytical queries MUST stay inside one of these graphs:
# every dump repeats the shared dimension members, so a union-graph join multiplies rows.
GRAPH_BASE = "https://bike-csecu.com/datasets/CovKG/graph/"
SCHEMA_GRAPH = GRAPH_BASE + "cdw"

QB = "http://purl.org/linked-data/cube#"
QB4O = "http://purl.org/qb4olap/cubes#"
CDW = "http://bike-csecu.com/datasets/covid/cdw#"
COV_PROPERTY = "http://bike-csecu.com/datasets/covid/cdw/covProperty#"
COV_ATTRIBUTE = "http://bike-csecu.com/datasets/covid/cdw/covAttribute#"


def graph_for_folder(folder: str) -> str:
    return GRAPH_BASE + folder
