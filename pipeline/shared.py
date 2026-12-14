"""Shared stage locations, relative to the selected run."""

from types import SimpleNamespace

from common import PEOPLE, ROOT, jobs, loc, read, save

__all__ = ["ROOT", "load", "jobs", "loc", "read", "save", "PEOPLE", "opts"]


def opts(subdir="base", force=False):
    return SimpleNamespace(jobs=ROOT / "jobs.jsonl", out=ROOT / subdir, only=None, force=force)


def load(j, stage, subdir="base"):
    return read(loc(opts(subdir), stage, j))
