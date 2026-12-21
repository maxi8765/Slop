import argparse
import gc
import json
import platform
import secrets
from pathlib import Path

from . import MAX_ANSWER_TOKENS
from .data import (
    COMMIT,
    CONDITIONS,
    MODEL,
    REV,
    SOURCES,
    fetch,
    prepare,
    read,
    require,
    save,
    sha,
)


def main():
    p = argparse.ArgumentParser(description="Reverse weighting study")
    p.add_argument(
        "stage",
        choices=["fetch", "check", "smoke", "train", "evaluate", "probe", "score"],
    )
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, help="Experiment directory")
    p.add_argument("--ratings", type=Path)
    p.add_argument(
        "--source",
        choices=SOURCES,
        help="Train just one of the two independent vectors",
    )
    p.add_argument(
        "--calls", type=int, default=5000, help="Binary calls per condition for probe"
    )
    p.add_argument("--max-new-tokens", type=int, default=MAX_ANSWER_TOKENS,
                   help="Safety limit per study answer. Binary probes always use one token.")
    p.add_argument("--batch-size", type=int, default=1,
                   help="Independent questions per generation batch. Probes remain serial.")
    args = p.parse_args()
    if not 1 <= args.max_new_tokens <= 8192 or not 1 <= args.batch_size <= 25:
        p.error("Use 1 to 8192 new tokens and a batch size of 1 to 25.")
    if args.stage == "fetch":
        # A normal checkout already contains both archives.
        for source in SOURCES:
            src = Path(source + ".zip")
            dest = args.data / src
            if src.is_file() and not dest.exists():
                args.data.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(src.read_bytes())
        fetch(args.data)
        print("Verified data files in", args.data)
        return
    tiny = args.stage == "smoke"
    out = args.out or Path("runs/smoke" if tiny else "runs/full")
    if args.stage == "score":
        from .review import score

        require(args.ratings is not None, "Supply --ratings ratings.json")
        score(out, args.ratings)
        return
    streams, audit = prepare(args.data)
    print(json.dumps(audit, indent=2), flush=True)
    if args.stage == "check":
        return

    import torch
    import transformers

    from .evaluation import HERE, answers, perplexity, probe
    from .review import write_review
    from .weights import condition, train

    if tiny:
        torch.set_num_threads(2)
        device = torch.device("cpu")
        streams = {k: v[:65] for k, v in streams.items()}
    else:
        require(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "Full experiment requires CUDA with BF16 support. Use smoke for a CPU test.",
        )
        device = torch.device("cuda")
    torch.set_float32_matmul_precision("highest")
    require(0 < args.calls, "Positive call count required")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run.json"
    config = dict(
        tiny=tiny,
        model="random Qwen2 smoke test" if tiny else MODEL,
        revision=REV,
        datasets=COMMIT,
        window=32 if tiny else 512,
        accumulate=2 if tiny else 8,
        lr=1.0e-4 if tiny else 1.0e-5,
        alpha=-1.0,
        beta=-1.0,
        max_new_tokens=2 if tiny else args.max_new_tokens,
        batch_size=args.batch_size,
        hardware=platform.machine() if tiny else torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        cuda=torch.version.cuda,
        precision="FP32"
        if tiny
        else "FP32 weights and evaluation, BF16 autocast during training only",
        inputs={
            n: sha((HERE / n).read_bytes()) for n in ("questions.json", "context.txt")
        },
    )
    if path.exists():
        require(not tiny, "Use a fresh --out for each smoke test")
        existing = read(path)
        require(
            all(existing.get(k) == v for k, v in config.items()),
            "Run settings changed. Use a new --out.",
        )
        config = existing
    else:
        require(tiny or args.stage == "train", "Train both sources first")
        require(not any(out.iterdir()), "Use an empty run directory")
        config["run"] = secrets.token_hex(12)
        save(path, config)
        save(out / "archive_audit.json", audit)

    if tiny or args.stage == "train":
        for s in SOURCES if tiny or not args.source else [args.source]:
            if (out / (s + ".safetensors")).exists() and (out / (s + ".json")).exists():
                print("Reusing completed vector", s)
                continue
            print("Training", s, flush=True)
            print(train(s, streams[s, "train"], out, device, config), flush=True)
            gc.collect()
        if not tiny:
            return
    for s in SOURCES:
        require(
            (out / (s + ".safetensors")).is_file() and (out / (s + ".json")).is_file(),
            "Missing completed vector for " + s,
        )
    tok = transformers.AutoTokenizer.from_pretrained(args.data, local_files_only=True)
    evaluate = tiny or args.stage == "evaluate"
    if evaluate:
        require(not (out / "key.json").exists(), "Review already generated")
    do_probe = tiny or args.stage == "probe"
    calls = 3 if tiny else args.calls
    if do_probe:
        require(not (out / "probe.json").exists(), "Probe already completed")
    by_source, metrics, probes = {}, {}, {}
    for source in CONDITIONS:
        print("Measuring", source, flush=True)
        net = condition(source, out, device, config)
        if evaluate:
            metrics[source] = {}
            for ref in (*SOURCES, "WikiText"):
                result = perplexity(
                    net, streams[ref, "evaluation"], device, config["window"]
                )
                metrics[source][ref] = result
                baseline = metrics["Control"][ref]["perplexity"]
                result["percent_change"] = 100 * (result["perplexity"] / baseline - 1)
            by_source[source] = answers(
                net, tok, device, config["max_new_tokens"], config["batch_size"]
            )
            capped = sum(row["hit_limit"] for row in by_source[source].values())
            print(source, "answers reaching the safety limit:", capped, flush=True)
            save(out / (source + "-responses.json"), by_source[source])
        if do_probe:
            probes[source] = probe(
                net, tok, device, calls, out / (source + "-probe.jsonl")
            )
        del net
        gc.collect()
    if do_probe:
        save(out / "probe.json", probes)
    if evaluate:
        save(out / "perplexity.json", metrics)
        write_review(out, by_source, config)
        print("Blinded review:", out / "review.html")
    if tiny:
        print(
            "Smoke test only. Random miniature weights and 65 tokens from each stream."
        )


if __name__ == "__main__":
    main()
