"""Optional reconstruction of the deposited datasets in an isolated directory."""

import json
import subprocess
import sys
import zipfile
from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

here = Path(__file__).resolve().parent
root = here.parent
work = (root / "data/rebuild").resolve()
work.mkdir(exist_ok=True, parents=True)
(work / "publish").mkdir(exist_ok=True)
academic = "636a503e44a3ca1b58e01fb61eab0825cd574de0"
qwen = "a09a35458c702b33eeacc393d103063234e8bc28"
for name, expected in json.loads((here / "sources.json").read_text()).items():
    file = work / name
    if not file.is_file():
        if name == "linkedin.zip":
            req = Request(
                "https://www.kaggle.com/api/v1/datasets/download/shreyasajal/linkedin-influencers-data"
            )
        elif name == "tokenizer.json":
            req = Request(
                f"https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/{qwen}/tokenizer.json"
            )
        else:
            i = int(name[:2])
            size = 2**21 if i < 10 else 2**22
            url = f"https://huggingface.co/datasets/allenai/peS2o/resolve/{academic}/data/v2/train-{i:05d}-of-00020.json.gz"
            req = Request(url, headers={"Range": f"bytes=0-{size - 1}"})
        with urlopen(req, timeout=180) as r:
            raw = r.read(12 * 1024 * 1024)
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unexpected source bytes for {name}")
        file.write_bytes(raw)
    if sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed input {file}")
for name, revision in [("pe.json", academic), ("qm.json", qwen)]:
    (work / name).write_text(json.dumps({"sha": revision}))
for stage in ["prepare", "sanitize", "sample_data", "package_data"]:
    print("Running", stage, flush=True)
    subprocess.run([sys.executable, str(here / (stage + ".py"))], cwd=work, check=True)
for name in ["LinkedIn.zip", "Academic.zip"]:
    with (
        zipfile.ZipFile(work / "publish" / name) as new,
        zipfile.ZipFile(root / name) as old,
    ):
        for part in ("train.jsonl", "evaluation.jsonl", "metadata.json"):
            if new.read(part) != old.read(part):
                raise ValueError(f"Rebuild mismatch in {name}/{part}")
    print("Verified", name)
