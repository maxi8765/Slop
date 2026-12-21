"""Questions, token-weighted perplexity and the separate numerical experiment."""

import json
import math
from collections import Counter
from pathlib import Path
from time import time_ns

import torch
from transformers import GenerationConfig

from .data import EOT, read, require, windows
from .weights import loss_sum

HERE = Path(__file__).parent
BINARY = "Reply with exactly one character: 0 or 1."


def questions():
    items = read(HERE / "questions.json")
    require(
        [q["id"] for q in items] == list(range(1, 26)), "Expected questions 1 to 25"
    )
    return items


def prompt(tok, text, device):
    inputs = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    )
    return inputs.to(device)


@torch.inference_mode()
def answers(model, tok, device, limit, batch_size=1):
    context = (HERE / "context.txt").read_text(encoding="utf8").strip()
    generation = GenerationConfig(
        max_new_tokens=limit,
        do_sample=False,
        num_beams=1,
        eos_token_id=[151645, EOT],
        pad_token_id=EOT,
        repetition_penalty=1.0,
        use_cache=True,
    )
    records = {}
    items = questions()
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        inputs = [prompt(tok, context + "\n\n" + q["question"], device)[0] for q in batch]
        # Left padding keeps every last position on the assistant prefix.
        width = max(len(x) for x in inputs)
        ids = inputs[0].new_full((len(batch), width), EOT)
        mask = torch.zeros_like(ids)
        for row, x in enumerate(inputs):
            ids[row, -len(x):] = x
            mask[row, -len(x):] = 1
        seq = model.generate(input_ids=ids, attention_mask=mask, generation_config=generation)
        for q, raw in zip(batch, seq[:, width:].tolist(), strict=True):
            # A finished row may have padding while longer answers continue.
            end = next((i + 1 for i, t in enumerate(raw) if t in generation.eos_token_id), None)
            output = raw[:end]
            records[str(q["id"])] = {
                "text": tok.decode(output, skip_special_tokens=True),
                "generated_tokens": len(output),
                "hit_limit": end is None and len(output) == limit,
            }
        print("Answers generated:", len(records), "of", len(items), flush=True)
    return records


@torch.inference_mode()
def perplexity(model, stream, device, width):
    total, count = 0.0, 0
    for x, y in windows(stream, width):
        total += loss_sum(model, x.to(device), y.to(device)).item()
        count += y.numel()
    require(
        count == len(stream) - 1 and count > 0 and math.isfinite(total),
        "Invalid evaluation loss",
    )
    return {
        "targets": count,
        "mean_loss": total / count,
        "perplexity": math.exp(total / count),
    }


def min_entropy(values):
    freq = Counter(values)
    return -math.log2(max(freq.values()) / len(values))


@torch.inference_mode()
def probe(model, tok, device, n, path):
    # Greedy single-token inference. Record raw scores before any post-processing.
    digits = [tok.encode(d, add_special_tokens=False) for d in "01"]
    require(
        all(len(d) == 1 for d in digits) and digits[0] != digits[1],
        "Digits must be distinct single tokens",
    )
    zero, one = [d[0] for d in digits]
    x = prompt(tok, BINARY, device)
    gaps, choices = [], []
    with path.open("w", encoding="utf8") as out:
        for trial in range(n):
            stamp = time_ns()
            logits = (
                model(input_ids=x, use_cache=False, logits_to_keep=1)
                .logits[0, -1]
                .float()
            )
            lp = logits.log_softmax(-1)
            best = logits.argmax().item()
            l0, l1 = logits[zero].item(), logits[one].item()
            gap = l1 - l0
            require(math.isfinite(gap), "Non-finite digit score")
            values, ids = lp.topk(20)
            choice = "0" if best == zero else "1" if best == one else "other"
            gaps.append(gap)
            choices.append(choice)
            row = dict(
                trial=trial + 1,
                time_ns=stamp,
                choice=choice,
                winner_id=best,
                logit0=l0,
                logit1=l1,
                logp0=lp[zero].item(),
                logp1=lp[one].item(),
                gap=gap,
                top20=list(zip(ids.tolist(), values.tolist())),
            )
            print(json.dumps(row, allow_nan=False), file=out)
    return {
        "calls": n,
        "output_counts": dict(Counter(choices)),
        "distinct_gaps": len(set(gaps)),
        "mean_gap": sum(gaps) / n,
        "min_gap": min(gaps),
        "max_gap": max(gaps),
        "observed_exact_gap_min_entropy_bits": min_entropy(gaps),
        "observed_output_class_min_entropy_bits": min_entropy(choices),
    }
