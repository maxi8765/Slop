"""Optional zero-temperature measurement against three already served weight sets."""

import argparse
import json
import math
import os
import random
from pathlib import Path
from time import time_ns
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .data import CONDITIONS, require, save
from .evaluation import BINARY, min_entropy


def request_data(model):
    return dict(
        model=model,
        messages=[dict(role="user", content=BINARY)],
        temperature=0,
        top_p=1,
        max_tokens=1,
        logprobs=True,
        top_logprobs=20,
        stream=False,
    )


def observation(response):
    content = response["choices"][0]["logprobs"]["content"]
    require(len(content) == 1, "Expected exactly one generated token")
    item = content[0]
    top = item["top_logprobs"]
    scores = {x["token"]: x["logprob"] for x in top}
    token = item["token"]
    gap = None
    if all(
        d in scores and math.isfinite(scores[d]) and scores[d] > -9999 for d in "01"
    ):
        gap = scores["1"] - scores["0"]
    return dict(
        token=token,
        gap=gap,
        top=top,
        model=response.get("model"),
        fingerprint=response.get("system_fingerprint"),
    )


def collect(url, models, n, out, opener=urlopen):
    require(len(models) == 3 and len(set(models)) == 3, "Use separate serving IDs")
    require(n > 0, "Positive call count required")
    endpoint = urlparse(url)
    require(
        endpoint.scheme == "https"
        or (
            endpoint.scheme == "http"
            and endpoint.hostname in ("localhost", "127.0.0.1", "::1")
        ),
        "Use HTTPS or loopback HTTP",
    )
    out.mkdir(exist_ok=False, parents=True)
    mapping = dict(zip(CONDITIONS, models, strict=True))
    save(
        out / "settings.json",
        {
            "models": mapping,
            "calls_per_condition": n,
            "prompt": BINARY,
            "order_seed": 73,
        },
    )
    headers = {"Content-Type": "application/json"}
    if os.getenv("SLOP_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["SLOP_API_KEY"]
    gaps = {k: [] for k in CONDITIONS}
    rng = random.Random(73)
    with (out / "observations.jsonl").open("x", encoding="utf8") as f:
        for block in range(n):
            for label in rng.sample(CONDITIONS, 3):
                payload = json.dumps(request_data(mapping[label])).encode()
                start = time_ns()
                req = Request(url, data=payload, headers=headers, method="POST")
                with opener(req, timeout=120) as r:
                    row = observation(json.load(r))
                row.update(
                    block=block + 1, condition=label, start_ns=start, end_ns=time_ns()
                )
                gaps[label].append(row["gap"])
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
    summary = {}
    for label, values in gaps.items():
        missing = values.count(None)
        summary[label] = dict(
            calls=n,
            missing_digit_scores=missing,
            observed_gap_min_entropy_bits=None if missing else min_entropy(values),
        )
    save(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument(
        "--models", required=True, nargs=3, metavar=("CONTROL", "LINKEDIN", "ACADEMIC")
    )
    p.add_argument("--calls", type=int, required=True, help="Number per condition")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    print(collect(a.url, a.models, a.calls, a.out))
