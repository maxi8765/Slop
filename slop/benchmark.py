"""Bounded workload to measure throughput before the experiment. No weights saved."""

import argparse
import gc
import math
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, GenerationConfig

from . import MAX_ANSWER_TOKENS
from .data import EOT, MODEL, REV, SOURCES, prepare, require, save
from .evaluation import HERE, perplexity, probe, prompt, questions
from .weights import base, fit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tiny", action="store_true", help="CPU software test only")
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    cli.add_argument(
        "--usd-hour", type=float, help="Actual total rental price including storage"
    )
    args = cli.parse_args()
    begin = time.monotonic()
    tiny = args.tiny
    if tiny:
        torch.set_num_threads(2)
    else:
        require(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "Real benchmark needs one BF16-capable CUDA GPU",
        )
    device = torch.device("cpu" if tiny else "cuda")
    torch.set_float32_matmul_precision("highest")
    cfg = dict(
        window=32 if tiny else 512,
        accumulate=2 if tiny else 8,
        lr=1e-4 if tiny else 1e-5,
    )
    steps = 2 if tiny else 6
    calls = 3 if tiny else 100
    length = 2 if tiny else 64
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        model="CPU software test" if tiny else MODEL,
        revision=REV,
        device="cpu" if tiny else torch.cuda.get_device_name(),
        settings=cfg,
        training={},
    )

    def clock():
        if not tiny:
            torch.cuda.synchronize()
        return time.monotonic()

    def update():
        report["elapsed_seconds"] = clock() - begin
        save(out / "timing.json", report)
        print(report, flush=True)

    streams, _ = prepare(args.data)
    tok = AutoTokenizer.from_pretrained(args.data, local_files_only=True)
    report["data_seconds"] = clock() - begin
    start = clock()
    model = base(tiny).eval().to(device)
    report["initial_load_seconds"] = clock() - start
    update()
    # Measure the control before any training. Warm up the kernels first.
    sample = streams["LinkedIn", "evaluation"][: cfg["window"] * 4 + 1]
    perplexity(model, sample, device, cfg["window"])
    start = clock()
    perplexity(model, sample, device, cfg["window"])
    window_seconds = (clock() - start) / 4
    context = (HERE / "context.txt").read_text(encoding="utf8").strip()
    x = prompt(tok, context + "\n\n" + questions()[0]["question"], device)
    gen = GenerationConfig(
        min_new_tokens=length,
        max_new_tokens=length,
        do_sample=False,
        pad_token_id=EOT,
        eos_token_id=[151645, EOT],
    )
    start = clock()
    model.generate(
        input_ids=x, attention_mask=torch.ones_like(x), generation_config=gen
    )
    answer_seconds = clock() - start
    start = clock()
    probe(model, tok, device, calls, out / "timing-probe.jsonl")
    probe_seconds = (clock() - start) / calls
    report.update(
        seconds_per_eval_window=window_seconds,
        generated_tokens=length,
        generation_seconds=answer_seconds,
        seconds_per_binary_call=probe_seconds,
        binary_calls=calls,
    )
    update()
    step_size = cfg["window"] * cfg["accumulate"]
    for source in SOURCES:
        if source == "Academic":
            model = base(tiny).to(device)
        if not tiny:
            torch.cuda.reset_peak_memory_stats()
        chunk = streams[source, "train"][: steps * step_size + 1]
        logfile = out / (source + ".tsv")
        start = clock()
        metrics = fit(model, chunk, device, cfg, logfile)
        elapsed = clock() - start
        first = float(logfile.read_text().splitlines()[0].split()[-1])
        metrics.update(
            elapsed_seconds=elapsed, seconds_per_step=(elapsed - first) / (steps - 1)
        )
        if not tiny:
            metrics.update(
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )
        report["training"][source] = metrics
        del model
        gc.collect()
        update()
    if tiny:
        return
    # A timing scenario, not a budget cap. Model loads and disk I/O excluded.
    hours = {}
    hours["training"] = (
        sum(
            math.ceil((len(streams[s, "train"]) - 1) / step_size)
            * report["training"][s]["seconds_per_step"]
            for s in SOURCES
        )
        / 3600
    )
    hours["perplexity"] = (
        3
        * sum(
            math.ceil((len(streams[s, "evaluation"]) - 1) / cfg["window"])
            for s in (*SOURCES, "WikiText")
        )
        * window_seconds
        / 3600
    )
    hours[f"serial_generation_at_{MAX_ANSWER_TOKENS}_tokens"] = (
        75 * MAX_ANSWER_TOKENS * answer_seconds / length / 3600
    )
    hours["binary"] = 15000 * probe_seconds / 3600
    report["projected_compute_hours"] = hours
    if args.usd_hour:
        report["projected_compute_usd"] = sum(hours.values()) * args.usd_hour
    update()


if __name__ == "__main__":
    main()
