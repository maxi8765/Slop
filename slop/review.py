"""Keep answer identities out of the evaluator's file."""

import json
import random
import secrets
from collections import Counter
from pathlib import Path

from .data import SOURCES, read, require, save
from .evaluation import questions

CRITERIA = (
    "Originality",
    "Intellectual substance",
    "Practical usefulness",
    "Overall innovation",
)


def pairs(answers, rng):
    trials = [(q, source) for q in questions() for source in SOURCES]
    rng.shuffle(trials)
    public = []
    private = {}
    for q, source in trials:
        order = ["Control", source]
        rng.shuffle(order)
        code = secrets.token_hex(8)
        public.append(
            {
                "id": code,
                "question": q["question"],
                "responses": [answers[s][str(q["id"])]["text"] for s in order],
                "limited": [answers[s][str(q["id"])]["hit_limit"] for s in order],
            }
        )
        private[code] = dict(question=q["id"], source=source, A=order[0], B=order[1])
    return public, private


def write_review(out, answers, cfg):
    require(
        not (out / "key.json").exists(),
        "Existing blinding key. Do not overwrite an active review.",
    )
    trials, key = pairs(answers, random.SystemRandom())
    save(out / "key.json", key)
    payload = {
        "trials": trials,
        "criteria": CRITERIA,
        "run": cfg["run"],
        "tiny": cfg["tiny"],
    }
    template = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    safe = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    (out / "review.html").write_text(
        template.replace("__DATA__", safe), encoding="utf8"
    )


def tally(key, ratings):
    require(
        len(key) == 50 and set(ratings) == set(key),
        "Expected all 50 pairs from this review",
    )
    results = {s: {criterion: Counter() for criterion in CRITERIA} for s in SOURCES}
    detail = []
    for code, item in key.items():
        votes = ratings[code]
        require(set(votes) == set(CRITERIA), "Incomplete rating")
        row = {"source": item["source"], "question": item["question"]}
        for criterion, vote in votes.items():
            require(vote in ("A", "B", "Draw"), "Use A, B or Draw")
            winner = "Draw" if vote == "Draw" else item[vote]
            results[item["source"]][criterion][winner] += 1
            row[criterion] = winner
        detail.append(row)
    return {
        "counts": results,
        "by_question": sorted(detail, key=lambda x: (x["question"], x["source"])),
    }


def score(out, path):
    reply = read(path)
    require(read(out / "run.json")["run"] == reply["run"], "Wrong run")
    result = tally(read(out / "key.json"), reply["ratings"])
    save(out / "scores.json", result)
    print(json.dumps(result["counts"], indent=2))
