"""Validate pinned inputs before any weights are loaded."""

import hashlib
import json
import zipfile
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
CONDITIONS = ("Control", *SOURCES)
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


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in FILES.items():
        file = root / name
        if file.exists():
            require(sha(file.read_bytes()) == expected, f"Unexpected local file {file}")
            continue
        print("Downloading", name, flush=True)
        with urlopen(url, timeout=120) as response:
            payload = response.read()
        require(sha(payload) == expected, f"Download failed verification for {name}")
        file.write_bytes(payload)


def prepare(root):
    import pyarrow.parquet as pq
    import torch
    from tokenizers import Tokenizer

    for name, (_, expected) in FILES.items():
        require(
            sha((root / name).read_bytes()) == expected, f"Unexpected content in {name}"
        )
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    require(tok.token_to_id("<|endoftext|>") == EOT, "Wrong separator")
    ids, texts, streams, audit = set(), set(), {}, {}
    for source in SOURCES:
        with zipfile.ZipFile(root / (source + ".zip")) as archive:
            meta = json.loads(archive.read("metadata.json"))
            require(
                meta["tokenizer"]["revision"] == REV and meta["dataset"] == source,
                "Wrong source or tokenizer",
            )
            for split in ("train", "evaluation"):
                name = split + ".jsonl"
                spec = meta["files"][name]
                raw = archive.read(name)
                require(sha(raw) == spec["sha256"], "Split digest failed")
                rows = [json.loads(line) for line in raw.splitlines()]
                tokens = []
                for start in range(0, len(rows), 256):
                    batch = rows[start : start + 256]
                    enc = tok.encode_batch(
                        [r["text"] for r in batch], add_special_tokens=False
                    )
                    for row, encoded in zip(batch, enc, strict=True):
                        key = (source, row["id"])
                        digest = sha(row["text"].casefold().encode())
                        require(
                            key not in ids and digest not in texts,
                            f"Repeated document {key}",
                        )
                        ids.add(key)
                        texts.add(digest)
                        require(
                            len(encoded.ids) + 1 == row["tokens"],
                            f"Token mismatch {key}",
                        )
                        tokens.extend(encoded.ids)
                        tokens.append(EOT)
                require(
                    len(tokens) == spec["tokens"] and len(rows) == spec["documents"],
                    "Split count mismatch",
                )
                streams[source, split] = torch.tensor(tokens, dtype=torch.long)
                audit[source + "/" + split] = dict(
                    tokens=len(tokens), documents=len(rows)
                )
    for split in ("train", "evaluation"):
        require(len({len(streams[s, split]) for s in SOURCES}) == 1, "Unmatched tokens")
    wiki = "".join(
        pq.read_table(root / "wiki.parquet", columns=["text"])["text"].to_pylist()
    )
    streams["WikiText", "evaluation"] = torch.tensor(
        tok.encode(wiki, add_special_tokens=False).ids
    )
    audit["WikiText-103/test"] = {"tokens": len(streams["WikiText", "evaluation"])}
    return streams, audit


def windows(tokens, width):
    # One-token overlap between windows. Each target is predicted exactly once.
    for i in range(0, len(tokens) - 1, width):
        segment = tokens[i : i + width + 1]
        yield segment[:-1].unsqueeze(0), segment[1:].unsqueeze(0)
