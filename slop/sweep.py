"""Generate and store answers over a grid of reversal strengths, for later scoring."""

import itertools
import math

from .data import CONDITIONS, HERE, REV, SOURCES, read, require, save, sha

GRID = (0.2, 0.5, 0.8, 1.0)


def stem(alpha, beta, random=False):
    return ("random" if random else "edit") + f"-a{alpha:g}-b{beta:g}"


def points(grid):
    """Every edit once. Zero means that source is left alone."""
    levels = (0.0, *grid)
    edits = [(a, b, False) for a, b in itertools.product(levels, levels)]
    randoms = [(a, b, True) for a, b in itertools.product(grid, grid)]
    return edits + randoms


# Adding the adapters instead of subtracting them, as a check on what each adapter learned.
# The original control is repeated so its answers can be compared with the stored sweep.
PLUS = ((0.0, 0.0, False), (-1.0, 0.0, False), (0.0, -1.0, False))


def chosen(args):
    return list(PLUS) if getattr(args, "plus", False) else points(args.grid)


def factors_for(left, right, alpha, beta, seed, random=False):
    from .weights import combine, matched_random

    if not alpha and not beta:
        return {}
    if not beta:
        return {k: (a, -alpha * b) for k, (a, b) in left.items()}
    if not alpha:
        return {k: (a, -beta * b) for k, (a, b) in right.items()}
    both = combine(left, right, alpha, beta)
    return matched_random(both, seed) if random else both


def inputs():
    return {
        n: sha((HERE / n).read_bytes())
        for n in ["questions.json", "transfer.json", "context.txt"]
    }


def load(folder, name, run):
    info = read(folder / (name + ".json"))
    require(
        info["run"] == run
        and sha(repr(sorted(info["answers"].items())).encode()) == info["sha256"],
        "Changed or unrelated sweep point " + name,
    )
    return info


def sweep(args, streams, fit, tiny, record):
    from transformers import AutoTokenizer

    from .evaluation import answers, perplexity
    from .weights import Merger, base, load_adapter

    left, right = [load_adapter(args.adapters, s, fit) for s in SOURCES]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = record(
        out / "sweep.json",
        dict(
            tiny=tiny,
            fit=fit["fit"],
            model=fit["model"],
            revision=REV,
            grid=list(args.grid),
            plus=bool(getattr(args, "plus", False)),
            actual_hardware=(
                "cpu" if tiny else __import__("torch").cuda.get_device_name()
            ),
            random_seed=args.random_seed,
            random_reference="Combined edit at the same alpha and beta",
            max_new_tokens=2 if tiny else args.max_new_tokens,
            batch_size=args.batch_size,
            inputs=inputs(),
            wiki=args.wiki,
            hardware=fit["hardware"],
            adapters={
                s: read(args.adapters / (s + ".json"))["sha256"] for s in SOURCES
            },
        ),
        "run",
    )
    todo = []
    for a, b, random in chosen(args):
        name = stem(a, b, random)
        if (out / (name + ".json")).exists():
            load(out, name, cfg["run"])
        else:
            todo.append((a, b, random, name))
    print(len(todo), "of", len(chosen(args)), "grid conditions to run", flush=True)
    if not todo:
        return
    model = base(tiny).eval()
    merger = Merger(model)
    tok = AutoTokenizer.from_pretrained(args.data, local_files_only=True)
    for i, (a, b, random, name) in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {name}", flush=True)
        norms = merger.apply(factors_for(left, right, a, b, args.random_seed, random))
        scores = {}
        if args.wiki:
            for ref in (*SOURCES, "WikiText"):
                scores[ref] = perplexity(
                    model, streams[ref, "evaluation"], model.device, fit["window"]
                )
        rows = answers(
            model, tok, model.device, cfg["max_new_tokens"], cfg["batch_size"]
        )
        save(
            out / (name + ".json"),
            dict(
                run=cfg["run"],
                alpha=a,
                beta=b,
                random=random,
                norms=norms,
                metrics=scores,
                answers=rows,
                sha256=sha(repr(sorted(rows.items())).encode()),
            ),
        )
    print("Stored", len(chosen(args)), "conditions in", out)


def assemble(folder, out, alpha, beta, record):
    """Build the blinded five-condition review for one stored grid point. No GPU."""
    from .review import write_review

    cfg = read(folder / "sweep.json")
    require(cfg["inputs"] == inputs(), "Changed study prompts")
    require(
        alpha in cfg["grid"] and beta in cfg["grid"],
        f"Alpha and beta must be on the stored grid {cfg['grid']}",
    )
    names = dict(
        zip(
            CONDITIONS,
            [
                stem(0, 0),
                stem(alpha, 0),
                stem(0, beta),
                stem(alpha, beta),
                stem(alpha, beta, True),
            ],
            strict=True,
        )
    )
    stored = {c: load(folder, n, cfg["run"]) for c, n in names.items()}
    require(
        math.isclose(
            stored["Combined"]["norms"]["realised_norm"],
            stored["Random"]["norms"]["realised_norm"],
            rel_tol=1e-4,
        ),
        "Effective random control mismatch",
    )
    out.mkdir(parents=True, exist_ok=True)
    run = record(
        out / "run.json",
        dict(
            **{k: v for k, v in cfg.items() if k != "run"},
            sweep=cfg["run"],
            alpha=alpha,
            beta=beta,
        ),
        "run",
    )
    require(not (out / "key.json").exists(), "Review already created")
    answers = {c: s["answers"] for c, s in stored.items()}
    for c, rows in answers.items():
        save(out / (c + "-responses.json"), rows)
    save(out / "norms.json", {c: s["norms"] for c, s in stored.items()})
    save(out / "perplexity.json", {c: s["metrics"] for c, s in stored.items()})
    save(
        out / "limits.json",
        {c: sum(r["hit_limit"] for r in rows.values()) for c, rows in answers.items()},
    )
    write_review(out, answers, run)
    print("Blinded review:", out / "review.html")
