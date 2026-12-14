"""Fetch only missing inference dependencies listed in assets.json, checking every SHA-256."""

import hashlib
import json
import subprocess
from pathlib import Path

here = Path(__file__).resolve().parent


def check():
    for name, m in json.loads((here / "assets.json").read_text()).items():
        dest = here / "assets" / name
        if not dest.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(dest.suffix + ".tmp")
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--retry",
                    "2",
                    "--max-time",
                    "150",
                    m["url"],
                    "-o",
                    str(temp),
                ],
                check=True,
            )
            if hashlib.sha256(temp.read_bytes()).hexdigest() != m["sha256"]:
                raise ValueError(name + " unexpected checksum")
            temp.replace(dest)
        if hashlib.sha256(dest.read_bytes()).hexdigest() != m["sha256"]:
            raise ValueError(name + " checksum mismatch")
        print("Verified", name)


if __name__ == "__main__":
    check()
