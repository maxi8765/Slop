"""Questions, token-weighted perplexity and generalisation."""

import math
from pathlib import Path

import torch
from transformers import GenerationConfig

from .data import EOT, read, require, windows
from .weights import loss_sum

HERE = Path(__file__).parent


def questions():
    items = read(HERE / "questions.json")
    require(
        [q["id"] for q in items] == list(range(1, 26)), "Expected questions 1 to 25"
    )
    extra = read(HERE / "transfer.json")
    require(
        5 <= len(extra) <= 10
        and [q["id"] for q in extra] == list(range(26, 26 + len(extra))),
        "Invalid transfer questions",
    )
    return items + extra


def question_prompt(q):
    if q["id"] > 25:
        return q["question"]
    return (
        (HERE / "context.txt").read_text(encoding="utf8").strip()
        + "\n\n"
        + q["question"]
    )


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
        inputs = [prompt(tok, question_prompt(q), device)[0] for q in batch]
        # Left padding keeps every last position on the assistant prefix.
        width = max(len(x) for x in inputs)
        ids = inputs[0].new_full((len(batch), width), EOT)
        mask = torch.zeros_like(ids)
        for row, x in enumerate(inputs):
            ids[row, -len(x) :] = x
            mask[row, -len(x) :] = 1
        seq = model.generate(
            input_ids=ids, attention_mask=mask, generation_config=generation
        )
        for q, raw in zip(batch, seq[:, width:].tolist(), strict=True):
            # A finished row may have padding while longer answers continue.
            end = next(
                (i + 1 for i, t in enumerate(raw) if t in generation.eos_token_id), None
            )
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
