"""Reproduce the character boundaries in slop/sections.json using the pinned peS2o extracts."""

import json
import re
import sys
import zipfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleaning import clean, sanitise, section

from slop.data import read, require, save, sha


def extract(text):
    blocks = [s.strip() for s in text.split("\n\n") if s.strip()]
    if len(blocks) < 2:
        return ""
    keep = blocks[:2]
    for block in blocks[2:]:
        body = section(block)
        if not body:
            continue
        if re.search(
            r"(?:\\begin\{|\\frac\{|\$\$|\b(?:table|figure)\s*\d+\s*[:.])", body, re.I
        ):
            continue
        heading = block.strip("| \n").split("\n")[0].lower()
        if "introduction" not in heading:
            break
        keep.append(body)
    return sanitise(clean(" ".join(keep)))


def main():
    with zipfile.ZipFile(ROOT / "Academic.zip") as archive:
        rows = {
            r["id"]: r["text"]
            for s in ("train", "evaluation")
            for r in map(json.loads, archive.read(s + ".jsonl").splitlines())
            if r["source"] == "s2orc"
        }
    bounds = {}
    hashes = read(ROOT / "rebuild/sources.json")
    for i in range(10, 20):
        name = f"{i:02d}.gz"
        raw = (ROOT / "data/rebuild" / name).read_bytes()
        require(sha(raw) == hashes[name], name)
        for line in zlib.decompressobj(31).decompress(raw).split(b"\n")[:-1]:
            r = json.loads(line)
            key = str(r["id"])
            if key not in rows:
                continue
            prefix = extract(r["text"])
            if prefix and rows[key].startswith(prefix):
                bounds[key] = len(prefix)
    require(
        set(bounds) == set(rows),
        f"Missing boundaries for {len(rows) - len(bounds)} records",
    )
    save(ROOT / "slop/sections.json", dict(sorted(bounds.items())))
    print("Verified academic boundaries:", len(bounds))


if __name__ == "__main__":
    main()
