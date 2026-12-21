import collections
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


out = {}
for db in ["LinkedIn", "Academic"]:
    dest = Path("publish") / (db + ".zip")
    directory = Path(db)
    info = {
        "dataset": db,
        "files": {},
        "format": "UTF-8 JSON Lines. Use only text for modelling. The two splits contain different documents. Keep evaluation out of training.",
        "fields": {
            "source": "Source collection",
            "id": "One-based data row in the original CSV"
            if db == "LinkedIn"
            else "Semantic Scholar Corpus ID",
            "text": "Cleaned document",
            "tokens": "Qwen tokens in text plus one end-of-text separator (ID 151643). The separator is not stored in text.",
        },
        "tokenizer": {
            "name": "Qwen/Qwen2.5-7B-Instruct",
            "revision": json.load(open("qm.json"))["sha"],
            "tokenizer_json_sha256": sha(Path("tokenizer.json")),
            "encoding": "tokenizers 0.22.2, no automatic special tokens, no truncation, append one end-of-text token per document",
        },
        "processing": "Normalise Unicode (NFKC) and whitespace. Strip markup, web links and common contact patterns. Filter empty or malformed records, duplicates and records classified as non-English by fast-langdetect 1.2.0 (lite). English detection and contact removal are heuristic. No intellectual quality screen. Randomisation seed 20261221. About 10% of documents reserved for evaluation.",
    }
    if db == "LinkedIn":
        info.update(
            {
                "source": "Shreya Sajal (2021). LinkedIn Influencers’ Data. Kaggle version 1.",
                "url": "https://www.kaggle.com/datasets/shreyasajal/linkedin-influencers-data",
                "source_archive_sha256": sha(Path("linkedin.zip")),
                "source_records": 34012,
                "selection": "All eligible texts from the content field of influencers_data.csv. Profile and engagement fields omitted. The source includes truncated previews. Trailing see more prompts were stripped. Splits are at document level and authors may overlap.",
                "licence": "This adapted database is made available under the Open Database License (ODbL) v1.0. Rights in the individual contents are licensed under the Database Contents License (DbCL) v1.0 to the extent granted by the source.",
                "licence_urls": [
                    "https://opendatacommons.org/licenses/odbl/1-0/",
                    "https://opendatacommons.org/licenses/dbcl/1-0/",
                ],
            }
        )
    else:
        info["fields"]["year"] = "Year from the source created field"
        info.update(
            {
                "source": "Luca Soldaini and Kyle Lo (2023). peS2o (Pretraining Efficiently on S2ORC) Dataset. Allen Institute for AI, version 2.",
                "url": "https://huggingface.co/datasets/allenai/peS2o",
                "revision": json.load(open("pe.json"))["sha"],
                "licence": "Contains data from peS2o by the Allen Institute for AI, made available under the Open Data Commons Attribution License (ODC-By) v1.0. Individual works may have their own terms.",
                "licence_urls": ["https://opendatacommons.org/licenses/by/1-0/"],
                "selection": "Experimental sample, not a mirror. Complete lines from the first 2 MiB of each of the ten compressed s2ag training shards and first 4 MiB of each of the ten compressed s2orc training shards. This convenience sample covers all 20 training shards but is not a uniform sample of the entire archive. The source validation shards were not used. Only records dated before 2022. 40,694 s2ag and 4,679 s2orc records examined before filtering. Sampled approximately in proportion to the source counts, with whole documents selected to match LinkedIn token totals per split.",
                "sections": "s2ag includes titles and abstracts. For s2orc the first two text blocks are treated as title and abstract, supplemented by text under recognised introduction, discussion and conclusion headings. Section detection and equation removal are approximate. This dataset does not contain entire papers.",
            }
        )
    for s in ("train", "evaluation"):
        p = directory / (s + ".jsonl")
        rows = [json.loads(l) for l in p.open()]
        info["files"][p.name] = {
            "documents": len(rows),
            "tokens": sum(r["tokens"] for r in rows),
            "source_counts": dict(collections.Counter(r["source"] for r in rows)),
            "sha256": sha(p),
        }
    (directory / "metadata.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False) + "\n"
    )
    with zipfile.ZipFile(
        dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as z:
        for name in ("metadata.json", "train.jsonl", "evaluation.jsonl"):
            a = zipfile.ZipInfo(name, (2026, 12, 21, 0, 0, 0))
            a.external_attr = 0o100644 << 16
            z.writestr(
                a,
                (directory / name).read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    out[dest.name] = [
        subprocess.check_output(["git", "hash-object", str(dest)], text=True).strip(),
        dest.stat().st_size,
        sha(dest),
    ]
print(out)
Path("package.json").write_text(json.dumps(out))
