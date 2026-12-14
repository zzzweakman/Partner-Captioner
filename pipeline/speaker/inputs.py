"""Join the exported automatic turns to media prepared for the current run."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared import PEOPLE, jobs, opts, read, save
from shared import ROOT as GROUP

__all__ = [
    "ROOT",
    "GROUP",
    "PEOPLE",
    "jobs",
    "opts",
    "read",
    "save",
    "samples",
    "features",
    "file",
    "ASSETS",
]
ROOT = GROUP / "speaker"
ASSETS = Path(__file__).resolve().parent / "assets"


def samples():
    with (GROUP / "tuned/global_event.jsonl").open() as f:
        rows = {r["source_id"]: r["speech_segments"] for r in map(json.loads, f)}
    for j in jobs(opts()):
        yield dict(**j, group="inference", turns=rows[j["id"]])


def features(j):
    return ROOT / "work" / (j["id"] + ".npz")


def file(j, stage):
    return ROOT / stage / (j["id"] + ".json")
