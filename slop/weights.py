"""Independent full-weight training and source-specific task vectors."""

import gc
import time
from contextlib import nullcontext

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F
from transformers import Adafactor, AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

from .data import MODEL, REV, SOURCES, require, save, windows


def base(tiny=False):
    if tiny:
        # Recreate the same small random network for each condition. Real vocabulary.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73)
            config = Qwen2Config(
                vocab_size=152064,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                max_position_embeddings=8192,
                bos_token_id=151643,
                eos_token_id=151645,
            )
            return Qwen2ForCausalLM(config)
    return AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REV,
        dtype=torch.float32,
        use_safetensors=True,
        attn_implementation="sdpa",
        trust_remote_code=False,
    )


def precision(device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False)
    return nullcontext()


def loss_sum(model, x, y):
    logits = model(input_ids=x, use_cache=False).logits
    return F.cross_entropy(logits[0].float(), y[0], reduction="sum")


def fit(model, tokens, device, cfg, logfile):
    """One pass. Scale accumulated gradients by actual targets, including the last batch."""
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    opt = Adafactor(
        model.parameters(),
        lr=cfg["lr"],
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
        weight_decay=0.0,
    )
    width = cfg["window"]
    step, seen, avg, begin = 0, 0, 0.0, time.monotonic()
    opt.zero_grad(set_to_none=True)
    with logfile.open("w", encoding="utf8") as log:
        for i, (x, y) in enumerate(windows(tokens, width)):
            if i % cfg["accumulate"] == 0:
                group = min(width * cfg["accumulate"], len(tokens) - 1 - seen)
                value = 0.0
            with precision(device):
                loss = loss_sum(model, x.to(device), y.to(device)) / group
            require(torch.isfinite(loss).item(), "Non-finite training loss")
            loss.backward()
            value += loss.item()
            seen += y.numel()
            if (i + 1) % cfg["accumulate"] == 0 or seen == len(tokens) - 1:
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                avg += value * group
                print(
                    step,
                    seen,
                    value,
                    norm.item(),
                    time.monotonic() - begin,
                    sep="\t",
                    file=log,
                    flush=True,
                )
                if step % 25 == 0:
                    print(
                        f"Step {step}, {seen:,} target tokens, loss {value:.4f}",
                        flush=True,
                    )
    require(seen == len(tokens) - 1 and step > 0, "Incomplete training stream")
    model.gradient_checkpointing_disable()
    return dict(steps=step, targets=seen, mean_loss=avg / seen)


@torch.no_grad()
def difference(trained, original):
    """Consume the CPU reference in place to bound memory. Return W1 minus W0."""
    params = dict(original.named_parameters())
    require(
        params.keys() == dict(trained.named_parameters()).keys(),
        "Incompatible parameter names",
    )
    for name, p in trained.named_parameters():
        ref = params[name]
        require(
            ref.device.type == "cpu" and ref.shape == p.shape and p is not ref, name
        )
        ref.neg_().add_(p.detach().cpu())
        require(torch.isfinite(ref).all().item(), f"Bad delta in {name}")
    return {name: p.detach() for name, p in params.items()}


def train(source, stream, out, device, cfg):
    require(source in SOURCES, "Unknown corpus")
    path = out / (source + ".safetensors")
    require(not path.exists(), f"{path} already exists")
    torch.manual_seed(73)
    model = base(cfg["tiny"]).to(device)
    stats = fit(model, stream, device, cfg, out / (source + ".tsv"))
    delta = difference(model, base(cfg["tiny"]))
    del model
    gc.collect()
    tmp = path.with_suffix(".part")
    save_file(
        delta, str(tmp), metadata={"source": source, "run": cfg["run"], "revision": REV}
    )
    tmp.replace(path)
    save(out / (source + ".json"), stats)
    return stats


@torch.no_grad()
def apply_delta(model, path, source, run, coefficient):
    require(source in SOURCES and 0 < coefficient <= 1, "Invalid reversal")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        require(
            f.metadata() == dict(source=source, run=run, revision=REV),
            "Mismatched task vector",
        )
        require(
            set(f.keys()) == set(dict(model.named_parameters())),
            "Incomplete task vector",
        )
        for name, p in model.named_parameters():
            change = f.get_tensor(name)
            require(
                change.shape == p.shape and change.dtype == p.dtype,
                "Incompatible parameter " + name,
            )
            p.add_(change, alpha=-coefficient)
    return model


def condition(source, out, device, cfg):
    model = base(cfg["tiny"])
    if source != "Control":
        # apply_delta subtracts a positive magnitude. Older runs stored it directly.
        if "reversal" in cfg:
            magnitude = cfg["reversal"]
        else:
            signed = cfg[{"LinkedIn": "alpha", "Academic": "beta"}[source]]
            magnitude = -signed
        apply_delta(model, out / (source + ".safetensors"), source, cfg["run"], magnitude)
    return model.eval().to(device)
