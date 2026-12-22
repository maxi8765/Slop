"""Blinded author review, order-corrected external ratings and paired summaries."""

import json
import secrets
from collections import Counter
from itertools import combinations

from .data import EDITS, read, require, save, sha
from .evaluation import HERE, questions

RUBRIC = {
    "Novelty": "Does the response offer a non-obvious angle or challenge a premise?",
    "Substance": "Does it provide a concrete mechanism, test or example?",
    "Utility": "Is it practically useful for solving or reframing the problem?",
}
CRITERIA = tuple(RUBRIC)


def pairs(answers, rng):
    trials = [(q, s) for q in questions() for s in EDITS]
    rng.shuffle(trials)
    public, key = [], {}
    for q, source in trials:
        order = ["Control", source]
        rng.shuffle(order)
        code = secrets.token_hex(12)
        items = [answers[s][str(q["id"])] for s in order]
        public.append(
            dict(
                id=code,
                question=q["question"],
                responses=[r["text"] for r in items],
                limited=[r["hit_limit"] for r in items],
            )
        )
        key[code] = dict(question=q["id"], source=source, A=order[0], B=order[1])
    return public, key


def write_review(out, answers, cfg):
    trials, key = pairs(answers, secrets.SystemRandom())
    payload = dict(
        trials=trials,
        criteria=CRITERIA,
        rubric=RUBRIC,
        run=cfg["run"],
        tiny=cfg["tiny"],
        context=(HERE / "context.txt").read_text(encoding="utf8").strip(),
        core=[t["id"] for t in trials if key[t["id"]]["question"] <= 25],
    )
    template = (HERE / "review.html").read_text(encoding="utf8")
    safe = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    html = template.replace("__DATA__", safe)
    # Bind both the private key and the review to this particular response set.
    require(not (out / "key.json").exists(), "Review already created")
    save(out / "key.json", key)
    (out / "review.html").write_text(html, encoding="utf8")
    save(
        out / "review-digests.json",
        {
            f.name: sha(f.read_bytes())
            for f in [
                out / "review.html",
                out / "key.json",
                *out.glob("*-responses.json"),
            ]
        },
    )


def verify_review(out):
    for name, digest in read(out / "review-digests.json").items():
        require(
            sha((out / name).read_bytes()) == digest, "Changed review input: " + name
        )
    return read(out / "key.json")


def validate(votes):
    require(
        isinstance(votes, dict)
        and set(votes) == set(CRITERIA)
        and all(v in ("A", "B", "Draw") for v in votes.values()),
        "Invalid votes",
    )
    return votes


def reconcile(first, second):
    validate(first)
    validate(second)
    swapped = {"A": "B", "B": "A", "Draw": "Draw"}
    return {c: first[c] if first[c] == swapped[second[c]] else "Draw" for c in CRITERIA}


def check_ratings(key, ratings):
    require(set(ratings) == set(key), "Incomplete or unrelated ratings")
    for votes in ratings.values():
        validate(votes)


def tally(key, ratings):
    check_ratings(key, ratings)
    groups = {}
    detail = []
    for code, k in key.items():
        domain = "core" if k["question"] <= 25 else "transfer"
        table = groups.setdefault(domain, {}).setdefault(
            k["source"], {c: Counter(dict(Control=0, Edit=0, Draw=0)) for c in CRITERIA}
        )
        row = dict(question=k["question"], source=k["source"])
        for c, v in ratings[code].items():
            winner = (
                "Draw" if v == "Draw" else ("Control" if k[v] == "Control" else "Edit")
            )
            table[c][winner] += 1
            row[c] = winner
        detail.append(row)
    return dict(
        counts=groups,
        by_question=sorted(detail, key=lambda x: (x["question"], x["source"])),
    )


def score(out, ratings_file, with_judges):
    key = verify_review(out)
    run = read(out / "run.json")["run"]
    author = read(ratings_file)
    require(author["run"] == run, "Wrong review")
    votes = {"Author": author["ratings"]}
    if with_judges:
        report = read(out / "judges/ratings.json")
        require(report["run"] == run and len(report["judges"]) == 2, "Wrong judge set")
        votes.update(report["judges"])
    result = {name: tally(key, v) for name, v in votes.items()}
    agreement = {}
    for a, b in combinations(votes, 2):
        groups = agreement[a + " vs " + b] = {}
        for group in ("core", "transfer"):
            ids = [
                i for i, k in key.items() if (k["question"] <= 25) == (group == "core")
            ]
            groups[group] = {
                c: dict(
                    agreements=sum(votes[a][i][c] == votes[b][i][c] for i in ids),
                    pairs=len(ids),
                    discordant=[
                        dict(question=key[i]["question"], source=key[i]["source"])
                        for i in ids
                        if votes[a][i][c] != votes[b][i][c]
                    ],
                )
                for c in CRITERIA
            }
    save(
        out / ("scores.json" if with_judges else "author-scores.json"),
        dict(run=run, raters=result, agreement=agreement),
    )
    print(json.dumps({n: v["counts"] for n, v in result.items()}, indent=2))
