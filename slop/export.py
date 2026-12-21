"""Write independent Hugging Face model directories for an external inference server."""

import argparse
import gc
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .data import CONDITIONS, MODEL, REV, read, require
from .weights import condition


def export(out, data):
    cfg = read(out / "run.json")
    require(
        cfg["revision"] == REV and (cfg["tiny"] or cfg["model"] == MODEL),
        "Incompatible run",
    )
    tok = AutoTokenizer.from_pretrained(data, local_files_only=True)
    for name in CONDITIONS:
        target = out / "models" / name
        require(not target.exists(), f"Found existing export {target}")
        tmp = target.with_name(name + ".part")
        tmp.mkdir(exist_ok=False, parents=True)
        net = condition(name, out, torch.device("cpu"), cfg)
        net.save_pretrained(tmp, safe_serialization=True, max_shard_size="4GB")
        tok.save_pretrained(tmp)
        tmp.rename(target)
        print(target, flush=True)
        del net
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/full"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    export(args.out, args.data)
