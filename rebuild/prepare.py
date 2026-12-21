import csv
import hashlib
import html
import io
import json
import re
import unicodedata
import zipfile
import zlib
from collections import Counter
from pathlib import Path

from fast_langdetect import detect
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer.json")


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def clean(s):
    s = unicodedata.normalize("NFKC", html.unescape(s))
    s = re.sub(r"(?i)<(?:/?[a-z][a-z0-9]*)(?:\s[^<>]*?)?/?>", " ", s)
    s = re.sub(
        r"(?i)(?:https?://|www\.|\blnkd\.in/|\bbit\.ly/|\bt\.co/|\byoutu\.be/|\blinkedin\.com/)\S+|[^\s@]*@[^\s@]+",
        " ",
        s,
    )
    s = re.sub(r"(?<!\w)(?:\+?\d[ ().-]*){9,15}(?!\w)", " ", s)
    s = re.sub(r"(?:…|\.{3})?\s*see more\s*$", "", s, flags=re.I)
    s = " ".join(s.split())
    return s


def section(s):
    s = s.strip().strip("| ").strip()
    if "\n" not in s:
        return ""
    h, b = s.split("\n", 1)
    h = h.lower().strip().strip("|")
    h = re.sub(r"^\s*(?:(?:[a-z]|[ivxlcdm]+|\d+(?:\.\d+)*)[.:)]?\s+)?", "", h)
    h = re.sub("[^a-z]", "", h)
    if h in {
        "introduction",
        "discussion",
        "conclusion",
        "conclusions",
        "concludingremarks",
        "discussionandconclusions",
        "discussionandconclusion",
        "summaryandconclusions",
        "summaryandconclusion",
    }:
        return b.strip()
    return ""


def paper(r):
    text = r["text"]
    if r["source"] == "s2ag/train":
        return clean(text)
    parts = [x.strip() for x in text.split("\n\n") if x.strip()]
    if len(parts) < 2:
        return ""
    keep = parts[:2]
    for s in parts[2:]:
        x = section(s)
        if x and not re.search(
            r"(?:\\begin\{|\\frac\{|\$\$|\b(?:table|figure)\s*\d+\s*[:.])", x, re.I
        ):
            keep.append(x)
    return clean(" ".join(keep))


def parse():
    with zipfile.ZipFile("linkedin.zip") as z:
        for i, r in enumerate(
            csv.DictReader(
                io.TextIOWrapper(z.open("influencers_data.csv"), encoding="utf-8-sig")
            ),
            1,
        ):
            yield "linkedin", str(i), clean(r["content"]), None
    for i in range(20):
        data = zlib.decompressobj(31).decompress(Path("%02d.gz" % i).read_bytes())
        for line in data.split(b"\n")[:-1]:
            r = json.loads(line)
            yield (
                r["source"].split("/")[0],
                str(r["id"]),
                paper(r),
                str(r.get("created", ""))[:4],
            )


counts = Counter()
saw = set()
ids = set()
titles = set()
out = open("pool.jsonl", "w")
for src, k, t, y in parse():
    counts[src, "source"] += 1
    if y and (not y.isdigit() or not 1000 <= int(y) < 2022):
        counts[src, "date"] += 1
        continue
    if (
        not t
        or not re.search("[a-zA-Z]", t)
        or "\ufffd" in t
        or "<|" in t
        or "|>" in t
        or any(ord(s) < 32 for s in t)
    ):
        counts[src, "empty_or_malformed"] += 1
        continue
    key = digest(t.casefold())
    idkey = (src == "linkedin", k)
    if key in saw or idkey in ids or (y and digest(t[:160].casefold()) in titles):
        counts[src, "duplicate"] += 1
        continue
    if detect(t[:4000], model="lite")[0]["lang"] != "en":
        counts[src, "nonenglish"] += 1
        continue
    saw.add(key)
    ids.add(idkey)
    if y:
        titles.add(digest(t[:160].casefold()))
    counts[src, "kept"] += 1
    print(
        json.dumps(
            dict(source=src, id=k, text=t, **({"year": int(y)} if y else {})),
            ensure_ascii=False,
        ),
        file=out,
    )
out.close()
print(counts, flush=True)
json.dump(
    {
        s: {b: n for (a, b), n in counts.items() if a == s}
        for s in ("linkedin", "s2ag", "s2orc")
    },
    open("counts.json", "w"),
)
rows = [json.loads(l) for l in open("pool.jsonl")]
with open("tokens.jsonl", "w") as f:
    for i in range(0, len(rows), 500):
        batch = rows[i : i + 500]
        for row, enc in zip(
            batch,
            tok.encode_batch([r["text"] for r in batch], add_special_tokens=False),
        ):
            row["tokens"] = len(enc.ids) + 1
            print(json.dumps(row, ensure_ascii=False), file=f)
print("ready")
