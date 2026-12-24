"""Run the revised QLoRA study. No paid requests occur by default."""

import argparse
import gc
import json
import math
import secrets
from pathlib import Path

from . import MAX_ANSWER_TOKENS
from .data import (
    CONDITIONS,
    HERE,
    MODEL,
    REV,
    SEED,
    SOURCES,
    fetch,
    prepare,
    read,
    require,
    save,
    sha,
)
from .sweep import GRID, assemble, sweep


def record(path, config, identifier):
    if path.exists():
        old = read(path)
        require(
            {k: v for k, v in old.items() if k != identifier} == config,
            f"Settings changed in {path}. Use a fresh directory.",
        )
        return old
    require(not any(path.parent.iterdir()), "Use a fresh directory")
    config[identifier] = secrets.token_hex(12)
    save(path, config)
    return config


def measure(args, streams, fit, tiny):
    from transformers import AutoTokenizer

    from .evaluation import answers, perplexity
    from .review import verify_review, write_review
    from .weights import Merger, base, edits, load_adapter

    left, right = [load_adapter(args.adapters, s, fit) for s in SOURCES]
    conditions = edits(left, right, args.alpha, args.beta, args.random_seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = record(
        out / "run.json",
        dict(
            tiny=tiny,
            fit=fit["fit"],
            model=fit["model"],
            revision=REV,
            alpha=args.alpha,
            beta=args.beta,
            random_seed=args.random_seed,
            random_reference="Combined",
            norms="Euclidean norm of full projection updates before rounding",
            max_new_tokens=2 if tiny else args.max_new_tokens,
            batch_size=args.batch_size,
            inference="CPU FP32 random test"
            if tiny
            else "BF16 base, FP32 query and value projections, greedy",
            inputs={
                n: sha((HERE / n).read_bytes())
                for n in ["questions.json", "transfer.json", "context.txt"]
            },
            wiki=args.wiki,
            hardware=fit["hardware"],
            adapters={
                s: read(args.adapters / (s + ".json"))["sha256"] for s in SOURCES
            },
        ),
        "run",
    )
    if (out / "review-digests.json").exists():
        verify_review(out)
        print("Completed review already exists", out)
        return
    model = base(tiny).eval()
    merger = Merger(model)
    tok = AutoTokenizer.from_pretrained(args.data, local_files_only=True)
    by_source, metrics, norms = {}, {}, {}
    for name in CONDITIONS:
        state = out / (name + "-stage.json")
        response = out / (name + "-responses.json")
        if not state.exists():
            print("Evaluating", name, flush=True)
            measured = merger.apply(conditions[name])
            scores = {}
            if args.wiki:
                for ref in (*SOURCES, "WikiText"):
                    scores[ref] = perplexity(
                        model, streams[ref, "evaluation"], model.device, fit["window"]
                    )
            rows = answers(
                model, tok, model.device, cfg["max_new_tokens"], cfg["batch_size"]
            )
            save(response, rows)
            save(
                state,
                dict(
                    run=cfg["run"],
                    norms=measured,
                    metrics=scores,
                    sha256=sha(response.read_bytes()),
                ),
            )
        info = read(state)
        require(
            info["run"] == cfg["run"] and sha(response.read_bytes()) == info["sha256"],
            "Changed output",
        )
        by_source[name] = read(response)
        metrics[name] = info["metrics"]
        norms[name] = info["norms"]
    require(
        math.isclose(
            norms["Combined"]["realised_norm"],
            norms["Random"]["realised_norm"],
            rel_tol=1e-4,
        ),
        "Effective random control mismatch",
    )
    save(out / "norms.json", norms)
    if args.wiki:
        for scores in metrics.values():
            for ref, values in scores.items():
                values["percent_change"] = 100 * (
                    values["perplexity"] / metrics["Control"][ref]["perplexity"] - 1
                )
        save(out / "perplexity.json", metrics)
    limits = {
        s: sum(r["hit_limit"] for r in rows.values()) for s, rows in by_source.items()
    }
    save(out / "limits.json", limits)
    print("Answers reaching the limit:", limits)
    write_review(out, by_source, cfg)
    print("Blinded review:", out / "review.html")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=(
            "fetch",
            "check",
            "smoke",
            "train",
            "evaluate",
            "sweep",
            "assemble",
            "export",
            "judge",
            "score",
        ),
    )
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--adapters", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--rank", type=int, choices=[16, 32])
    p.add_argument("--source", choices=SOURCES)
    p.add_argument(
        "--alpha", type=float, default=1.0, help="Subtracted LinkedIn magnitude"
    )
    p.add_argument(
        "--beta", type=float, default=1.0, help="Subtracted academic magnitude"
    )
    p.add_argument(
        "--grid",
        type=float,
        nargs="+",
        default=GRID,
        help="Reversal strengths used for both sources in a sweep",
    )
    p.add_argument("--sweep", type=Path, default=Path("runs/sweep"))
    p.add_argument(
        "--plus",
        action="store_true",
        help="Sweep only: add each adapter at full strength instead of subtracting it",
    )
    p.add_argument(
        "--tiny", action="store_true", help="Software test of a sweep on CPU"
    )
    p.add_argument("--random-seed", type=int, default=719)
    p.add_argument(
        "--wiki",
        action="store_true",
        help="Include the optional three-corpus perplexity check",
    )
    p.add_argument(
        "--batch-size", type=int, default=1, help="Questions per inference batch"
    )
    p.add_argument("--max-new-tokens", type=int, default=MAX_ANSWER_TOKENS)
    p.add_argument("--ratings", type=Path)
    p.add_argument("--models", nargs=2)
    p.add_argument(
        "--send", action="store_true", help="Authorise billable OpenRouter requests"
    )
    p.add_argument("--with-judges", action="store_true")
    args = p.parse_args()
    tiny = args.stage == "smoke" or (args.tiny and args.stage == "sweep")
    if args.stage == "sweep":
        args.out = args.out or args.sweep
    args.out = args.out or Path("runs/smoke" if tiny else "runs/main")
    args.adapters = args.adapters or (
        args.out.parent / (args.out.name + "-adapters")
        if tiny
        else Path("runs/adapters")
    )
    require(
        args.out.resolve() != args.adapters.resolve(),
        "Separate fit and evaluation directories",
    )
    require(
        0 < args.alpha <= 1 and 0 < args.beta <= 1, "Use positive magnitudes in (0,1]"
    )
    require(
        1 <= args.max_new_tokens <= 8192 and 1 <= args.batch_size <= 30,
        "Invalid inference settings",
    )
    if args.stage == "fetch":
        fetch(args.data, args.wiki)
        return
    require(
        list(args.grid) == sorted(set(args.grid))
        and 0 < args.grid[0]
        and args.grid[-1] <= 1,
        "Grid values must be increasing, unique and in (0,1]",
    )
    if args.stage == "assemble":
        assemble(args.sweep, args.out, args.alpha, args.beta, record)
        return
    if args.stage == "export":
        from .export import export

        for s in SOURCES if not args.source else (args.source,):
            export(args.adapters, s, read(args.adapters / "fit.json"), args.out)
        return
    if args.stage in ("judge", "score"):
        cfg = read(args.out / "run.json")
        for n, digest in cfg["inputs"].items():
            require(sha((HERE / n).read_bytes()) == digest, "Changed study prompts")
        if args.stage == "judge":
            from .judges import judge

            require(args.models, "Supply two model IDs")
            judge(args.out, args.models, args.send)
        else:
            from .review import score

            require(args.ratings, "Supply --ratings")
            score(args.out, args.ratings, args.with_judges)
        return

    from importlib.metadata import version

    import torch
    import transformers

    from .weights import load_adapter, train

    torch.set_num_threads(min(4, torch.get_num_threads()))
    streams, audit = prepare(args.data, args.wiki)
    counts = {
        n: {k: v for k, v in row.items() if k != "ids"} for n, row in audit.items()
    }
    require(counts == read(HERE / "sample.json"), "Selected sample changed")
    print(json.dumps(counts, indent=2))
    if args.stage == "check":
        save(args.data / "sample-ids.json", audit)
        return
    if tiny:
        streams = {k: v[:65] for k, v in streams.items()}
        print("SOFTWARE TEST ONLY. Random weights and short streams.")
    else:
        require(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "Use a BF16 CUDA GPU",
        )
    torch.set_float32_matmul_precision("highest")
    root = args.adapters
    root.mkdir(parents=True, exist_ok=True)
    path = root / "fit.json"
    if args.stage in ("evaluate", "sweep") and not tiny:
        require(path.exists(), "Train both adapters first")
    rank = args.rank or (read(path)["rank"] if path.exists() else 16)
    cfg = record(
        path,
        dict(
            model="random miniature Qwen2" if tiny else MODEL,
            revision=REV,
            tiny=tiny,
            seed=SEED,
            rank=rank,
            scaling=1.0,
            targets=["q_proj", "v_proj"],
            lr=0.001 if tiny else 0.0002,
            window=32 if tiny else 512,
            accumulate=2 if tiny else 8,
            training="CPU FP32"
            if tiny
            else "NF4 double quantisation, BF16 compute, FP32 adapters",
            hardware=(
                read(path)["hardware"]  # plus runs may use another GPU; recorded in sweep.json
                if getattr(args, "plus", False) and path.exists()
                else ("cpu" if tiny else torch.cuda.get_device_name())
            ),
            torch=str(torch.__version__),
            bitsandbytes=None if tiny else version("bitsandbytes"),
            transformers=transformers.__version__,
            cuda=torch.version.cuda,
            streams={
                n: sha(t.numpy().astype("<i8").tobytes())
                for (n, split), t in streams.items()
                if split == "train"
            },
        ),
        "fit",
    )
    if tiny or args.stage == "train":
        save(root / "archive_audit.json", audit)
        for s in SOURCES if tiny or not args.source else (args.source,):
            if (root / (s + ".json")).exists():
                load_adapter(root, s, cfg)
                print("Reusing verified adapter", s)
                continue
            print("Training", s, flush=True)
            train(s, streams[s, "train"], root, cfg)
            gc.collect()
            if not tiny:
                torch.cuda.empty_cache()
        if not tiny:
            return
    if args.stage == "sweep":
        sweep(args, streams, cfg, tiny, record)
    else:
        measure(args, streams, cfg, tiny)


if __name__ == "__main__":
    main()
