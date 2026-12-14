"""Rebuild the demo draft from its frozen post-fusion inputs using only the standard library."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from export import compile_record, verify  # noqa: E402


def run():
    data = ROOT / "examples"
    evidence = json.loads((data / "corridor_evidence.json").read_text())
    draft = compile_record(evidence["job"], evidence["scene"], evidence["binding"], evidence["lang"])
    report = verify(draft)
    stored = json.loads((data / "corridor.global_event.jsonl").read_text())
    if (
        draft != stored
        or draft["training_accepted"] is not False
        or draft["quality"]["status"] != "draft"
    ):
        raise ValueError("Unexpected change to the corridor draft")
    print(json.dumps(report), file=sys.stderr)
    print(json.dumps(draft, ensure_ascii=False))


if __name__ == "__main__":
    run()
