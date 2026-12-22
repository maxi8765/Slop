"""Validate pinned inputs before any weights are loaded."""

import hashlib
import json
import math
import random
import re
import zipfile
from pathlib import Path
from urllib.request import urlopen

MODEL = "Qwen/Qwen2.5-7B-Instruct"
REV = "a09a35458c702b33eeacc393d103063234e8bc28"
COMMIT = "9b79215fd0c04b106a74c22bc518e89b61b93e57"
REPO = f"https://raw.githubusercontent.com/maxi8765/Slop/{COMMIT}/"
HF = f"https://huggingface.co/{MODEL}/resolve/{REV}/"
WIKI = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
    "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/test-00000-of-00001.parquet"
)
FILES = {
    "LinkedIn.zip": (
        REPO + "LinkedIn.zip",
        "ff325cfbb59fb4a7258f250bfff16bf48e35731f7b02243b0eecd063ff37dcbc",
    ),
    "Academic.zip": (
        REPO + "Academic.zip",
        "473561fb1004a2416f59b0871c495f76bda50b8f93327bf8b21f38532dd792a3",
    ),
    "tokenizer.json": (
        HF + "tokenizer.json",
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    ),
    "tokenizer_config.json": (
        HF + "tokenizer_config.json",
        "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    ),
    "config.json": (
        HF + "config.json",
        "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c",
    ),
    "wiki.parquet": (
        WIKI,
        "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    ),
}
SOURCES = ("LinkedIn", "Academic")
EDITS = (*SOURCES, "Combined", "Random")
CONDITIONS = ("Control", *EDITS)
HERE = Path(__file__).parent
SEED = 73
EOT = 151643


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
    )
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def fetch(root, wiki=False):
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        if name == "wiki.parquet" and not wiki:
            continue
        file = root / name
        if name.endswith(".zip") and Path(name).is_file() and not file.exists():
            file.write_bytes(Path(name).read_bytes())
        if file.exists():
            require(sha(file.read_bytes()) == expected, f"Unexpected local file {file}")
            continue
        print("Downloading", name, flush=True)
        with urlopen(url, timeout=120) as response:
            payload = response.read()
        require(sha(payload) == expected, f"Download failed verification for {name}")
        file.write_bytes(payload)


def cut_expressions(text):
    """Remove inline equalities such as (p = 0.01) and keep the surrounding prose."""

    def bracket(match):
        if not re.search("[=≈≡]", match[0]):
            return match[0]
        inner = match[0][1:-1]
        kept = [s for s in re.split(r"(?<=[,;])\s", inner) if not re.search("[=≈≡]", s)]
        kept = " ".join(kept).strip(" ,;")
        return match[0][0] + kept + match[0][-1] if kept else " "

    text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", bracket, text)
    # Outside brackets, drop the term on each side but keep closing punctuation.
    text = re.sub(
        r"(?:[^\s()\[\]=≈≡]+\s*)?[=≈≡]+\s*(?:[-−+±~<>≤≥]\s+)?"
        r"(?:[^\s()\[\]=≈≡]*[^\s()\[\]=≈≡.,;:])?",
        " ",
        text,
    )
    return re.sub(r"\s+([.,;:])(?=\s|$)", r"\1", text)


def academic_text(row, bounds):
    require(1000 <= row["year"] < 2022, "Invalid paper date")
    text = row["text"]
    if row["source"] == "s2orc":
        end = bounds[row["id"]]
        require(0 < end <= len(text), "Invalid section end")
        text = text[:end]
    else:
        require(row["source"] == "s2ag", "Unexpected corpus")
    # Remove recognisable formulae, stray tables and back matter from the flattened extracts.
    text = re.split(
        r"(?i)\b(?:acknowledg[e]?ments|supplementary materials?|bibliography|references)\s*:",
        text,
    )[0]
    text = re.sub(r"\$(?!\d[\d,.]*(?:[kmb]|bn)?(?:[\s).,;\]]|$))[^$]{1,500}\$|\\\(.*?\\\)|\\\[.*?\\\]", " ", text)
    # Raw LaTeX and flattened tables cannot be cut cleanly, so drop those few records.
    if re.search(
        r"\\(?:begin|frac|sum|int|sqrt)\b|\b[Tt]able\s+\d+[.:]|[∑∫∏]", text
    ):
        return ""
    text = cut_expressions(text)
    return " ".join(text.split())


def sample(rows, source, target, rng):
    # Weighted random permutation without replacement, then randomise presentation.
    if source == "LinkedIn":
        rows = sorted(rows, key=lambda r: -math.log1p(-rng.random()) / r["tokens"])
        chosen, total = [], 0
        for r in rows:
            chosen.append(r)
            total += r["tokens"]
            if total >= target:
                break
        require(total >= target, "Insufficient posts")
    else:
        rows = rows.copy()
        rng.shuffle(rows)
        chosen = []
        left = target
        for i, r in enumerate(rows):
            if left <= 6000:
                # Use whole documents. Look for one, then two or three that fit exactly.
                pool = rows[i:]
                for offset in range(min(128, len(pool))):
                    gap = left - (pool[offset - 1]["tokens"] if offset else 0)
                    seen = {0: []}
                    for candidate in pool[offset:]:
                        n = candidate["tokens"]
                        if gap - n in seen:
                            tail = (
                                ([pool[offset - 1]] if offset else [])
                                + seen[gap - n]
                                + [candidate]
                            )
                            chosen.extend(tail)
                            rng.shuffle(chosen)
                            return chosen
                        seen[n] = [candidate]
            if r["tokens"] < left:
                left -= r["tokens"]
                chosen.append(r)
        raise ValueError("No exact academic token match")
    rng.shuffle(chosen)
    return chosen


def prepare(root, wiki=False):
    import torch
    from tokenizers import Tokenizer

    for name, (_, expected) in FILES.items():
        if name != "wiki.parquet" or wiki:
            require(
                sha((root / name).read_bytes()) == expected,
                f"Unexpected content in {name}",
            )
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    require(tok.token_to_id("<|endoftext|>") == EOT, "Wrong separator")
    bounds = read(HERE / "sections.json")
    ids, texts, streams, audit = set(), set(), {}, {}
    for source in SOURCES:
        with zipfile.ZipFile(root / (source + ".zip")) as archive:
            meta = json.loads(archive.read("metadata.json"))
            require(
                meta["tokenizer"]["revision"] == REV and meta["dataset"] == source,
                "Wrong data",
            )
            for split in ("train", "evaluation"):
                name = split + ".jsonl"
                raw = archive.read(name)
                require(
                    sha(raw) == meta["files"][name]["sha256"], "Split digest failed"
                )
                rows = []
                for row in map(json.loads, raw.splitlines()):
                    key = (source, row["id"])
                    require(key not in ids, "Duplicate document ID")
                    ids.add(key)
                    text = (
                        row["text"]
                        if source == "LinkedIn"
                        else academic_text(row, bounds)
                    )
                    digest = sha(text.casefold().encode())
                    if not text or digest in texts:
                        continue
                    texts.add(digest)
                    rows.append(dict(id=row["id"], text=text, source=row["source"]))
                for start in range(0, len(rows), 256):
                    batch = rows[start : start + 256]
                    for row, enc in zip(
                        batch,
                        tok.encode_batch(
                            [r["text"] for r in batch], add_special_tokens=False
                        ),
                        strict=True,
                    ):
                        row["tokens"] = len(enc.ids) + 1
                target = (
                    (1_000_000 if split == "train" else 32_000)
                    if source == "LinkedIn"
                    else len(streams["LinkedIn", split])
                )
                rng = random.Random(SEED if split == "train" else SEED + 1)
                chosen = sample(rows, source, target, rng)
                if source == "LinkedIn" and split == "train":
                    require(5000 <= len(chosen) <= 10000, "Post count outside protocol")
                tokens = []
                for row in chosen:
                    tokens.extend(tok.encode(row["text"], add_special_tokens=False).ids)
                    tokens.append(EOT)
                require(
                    len(tokens) == sum(r["tokens"] for r in chosen),
                    "Token count mismatch",
                )
                streams[source, split] = torch.tensor(tokens, dtype=torch.long)
                audit[source + "/" + split] = dict(
                    documents=len(chosen),
                    tokens=len(tokens),
                    ids=[r["id"] for r in chosen],
                    sha256=sha(streams[source, split].numpy().astype("<i8").tobytes()),
                )
    for split in ("train", "evaluation"):
        require(
            len({len(streams[s, split]) for s in SOURCES}) == 1, "Unequal token counts"
        )
    if wiki:
        import pyarrow.parquet as pq

        wiki_text = "".join(
            pq.read_table(root / "wiki.parquet", columns=["text"])["text"].to_pylist()
        )
        streams["WikiText", "evaluation"] = torch.tensor(
            tok.encode(wiki_text, add_special_tokens=False).ids
        )
    return streams, audit


def windows(tokens, width):
    # One-token overlap between windows. Each target is predicted exactly once.
    for i in range(0, len(tokens) - 1, width):
        segment = tokens[i : i + width + 1]
        yield segment[:-1].unsqueeze(0), segment[1:].unsqueeze(0)
