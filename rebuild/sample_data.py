import collections
import hashlib
import json
import random
import re
from pathlib import Path

buckets = collections.defaultdict(list)


def hashed(s):
    return hashlib.sha256(s.encode()).hexdigest()


for l in open("ready.jsonl"):
    r = json.loads(l)
    buckets[r["source"]].append(r)
seed = 20261221
for source, rr in buckets.items():
    random.Random(str(seed) + ":" + source).shuffle(rr)
    print(source, len(rr), sum(r["tokens"] for r in rr))
L = buckets["linkedin"]
n = round(len(L) / 10)
data = {"LinkedIn": {"train": L[n:], "evaluation": L[:n]}, "Academic": {}}


def total(a):
    return sum(r["tokens"] for r in a)


p = 8242162 / 38811179
for split in ["train", "evaluation"]:
    target = total(data["LinkedIn"][split])
    a = []
    rng = random.Random(str(seed) + ":academic:" + split)
    while target > 0:
        src = "s2orc" if rng.random() < p else "s2ag"
        if target < 11000:
            match = next(
                (
                    i
                    for i in range(len(buckets["s2ag"]) - 1, -1, -1)
                    if buckets["s2ag"][i]["tokens"] == target
                ),
                None,
            )
            if match is not None:
                a.append(buckets["s2ag"].pop(match))
                break
            if target < 1200:
                choices = {r["tokens"]: i for i, r in enumerate(buckets["s2ag"])}
                v = next(
                    (
                        (i, choices[target - k])
                        for k, i in choices.items()
                        if target - k in choices and target - k != k
                    ),
                    None,
                )
                if v:
                    for i in sorted(v, reverse=True):
                        a.append(buckets["s2ag"].pop(i))
                    break
        idx = next(
            i
            for i in range(len(buckets[src]) - 1, -1, -1)
            if buckets[src][i]["tokens"] + 130 < target
        )
        row = buckets[src].pop(idx)
        target -= row["tokens"]
        a.append(row)
    if split == "evaluation":
        need = round(len(data["Academic"]["train"]) / 9)
        for row in a:
            buckets[row["source"]].append(row)
        count = round(need * p)
        for attempt in range(5000):
            a = rng.sample(buckets["s2orc"], count) + rng.sample(
                buckets["s2ag"], need - count - 1
            )
            left = total(data["LinkedIn"][split]) - total(a)
            if 50 <= left <= 900:
                ids = {r["id"] for r in a}
                end = next(
                    (
                        r
                        for r in buckets["s2ag"]
                        if r["tokens"] == left and r["id"] not in ids
                    ),
                    None,
                )
                if end:
                    a.append(end)
                    rng.shuffle(a)
                    print("eval attempts", attempt + 1)
                    break
        else:
            raise ValueError()
    data["Academic"][split] = a
for name, splits in data.items():
    print(
        name,
        {
            s: (len(rows), total(rows), collections.Counter(r["source"] for r in rows))
            for s, rows in splits.items()
        },
    )
    for split, rows in splits.items():
        f = Path(name)
        f.mkdir(exist_ok=True)
        (f / (split + ".jsonl")).write_text(
            "".join(
                json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
                for r in rows
            )
        )
        print(
            split,
            "contact checks",
            [
                (pat, sum(bool(re.search(pat, r["text"], re.I)) for r in rows))
                for pat in [
                    r"@",
                    r"https?://|www\.",
                    r"\b\d{9,}\b",
                    r"(?:\d[ .-]?){10}",
                    r"\b(?:[a-z0-9-]+\.)+(?:org|com|edu|gov|net|io|co|uk|in)(?:/|\b)",
                    r"<\|",
                ]
            ],
        )
