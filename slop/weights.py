"""One frozen base, two independent QLoRA fits, merge-time controls."""

import math
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from .data import MODEL, REV, SEED, SOURCES, require, save, sha, windows


def base(tiny, training=False):
    if tiny:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(SEED)
            return Qwen2ForCausalLM(
                Qwen2Config(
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
            ).requires_grad_(False)
    options = {}
    if training:
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REV,
        dtype=torch.bfloat16,
        device_map={"": 0},
        use_safetensors=True,
        attn_implementation="sdpa",
        trust_remote_code=False,
        **options,
    )
    if training:
        require(
            getattr(model, "is_loaded_in_4bit", False), "Expected a 4-bit training base"
        )
    return model.requires_grad_(False)


def projections(model):
    return {
        name: module
        for name, module in model.named_modules()
        if name.endswith((".self_attn.q_proj", ".self_attn.v_proj"))
    }


def replace(model, name, module):
    parent, attr = name.rsplit(".", 1)
    setattr(model.get_submodule(parent), attr, module)


class Adapter(nn.Module):
    """Unit LoRA scaling. Train only A and B, keeping the quantised layer intact."""

    def __init__(self, linear, rank):
        super().__init__()
        self.frozen = linear
        self.A = nn.Parameter(
            torch.empty(rank, linear.in_features, device=linear.weight.device)
        )
        self.B = nn.Parameter(
            torch.zeros(linear.out_features, rank, device=linear.weight.device)
        )
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        main = self.frozen(x)
        update = F.linear(F.linear(x.float(), self.A), self.B)
        return main + update.to(main.dtype)


def loss_sum(model, x, y):
    logits = model(input_ids=x, use_cache=False).logits
    return F.cross_entropy(logits[0].float(), y[0], reduction="sum")


def train(source, stream, out, cfg):
    require(source in SOURCES, "Invalid source")
    model = base(cfg["tiny"], training=True)
    device = model.device
    torch.manual_seed(SEED)
    layers = {
        name: Adapter(layer, cfg["rank"]) for name, layer in projections(model).items()
    }
    require(len(layers) == 2 * model.config.num_hidden_layers, "Wrong projection set")
    for name, layer in layers.items():
        replace(model, name, layer)
    params = {
        f"{name}.{k}": getattr(layer, k)
        for name, layer in layers.items()
        for k in ("A", "B")
    }
    require(
        {id(p) for p in model.parameters() if p.requires_grad}
        == {id(p) for p in params.values()},
        "Unexpected trainable parameters",
    )
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    opt = torch.optim.AdamW(params.values(), lr=cfg["lr"], weight_decay=0.0)
    width, acc = cfg["window"], cfg["accumulate"]
    step, seen, total, start = 0, 0, 0.0, time.monotonic()
    with (out / (source + ".tsv")).open("w") as log:
        for i, (x, y) in enumerate(windows(stream, width)):
            if i % acc == 0:
                group = min(width * acc, len(stream) - 1 - seen)
                value = 0.0
            loss = loss_sum(model, x.to(device), y.to(device)) / group
            require(torch.isfinite(loss).item(), "Non-finite loss")
            loss.backward()
            value += loss.item()
            seen += y.numel()
            if (i + 1) % acc == 0 or seen == len(stream) - 1:
                norm = nn.utils.clip_grad_norm_(
                    list(params.values()), 1.0, error_if_nonfinite=True
                )
                opt.step()
                opt.zero_grad(set_to_none=True)
                total += value * group
                step += 1
                print(
                    step,
                    seen,
                    value,
                    norm.item(),
                    time.monotonic() - start,
                    file=log,
                    sep="\t",
                    flush=True,
                )
                if step % 20 == 0:
                    print(source, step, seen, value, flush=True)
    require(seen == len(stream) - 1 and step > 0, "Incomplete epoch")
    tensors = {name: p.detach().cpu().contiguous() for name, p in params.items()}
    require(all(torch.isfinite(t).all() for t in tensors.values()), "Invalid adapter")
    path = out / (source + ".safetensors")
    tmp = path.with_suffix(".part")
    save_file(
        tensors, str(tmp), metadata=dict(source=source, fit=cfg["fit"], revision=REV)
    )
    tmp.replace(path)
    save(
        out / (source + ".json"),
        dict(
            steps=step,
            targets=seen,
            mean_loss=total / seen,
            parameters=sum(p.numel() for p in tensors.values()),
            sha256=sha(path.read_bytes()),
        ),
    )


def load_adapter(out, source, cfg):
    from .data import read

    path = out / (source + ".safetensors")
    require(
        sha(path.read_bytes()) == read(out / (source + ".json"))["sha256"],
        "Changed adapter",
    )
    with safe_open(str(path), framework="pt", device="cpu") as f:
        require(
            f.metadata() == dict(source=source, fit=cfg["fit"], revision=REV),
            "Adapter mismatch",
        )
        keys = {key[:-2] for key in f.keys()}
        require(
            keys and set(f.keys()) == {n + "." + k for n in keys for k in "AB"},
            "Invalid factors",
        )
        return {
            n: (f.get_tensor(n + ".A"), f.get_tensor(n + ".B")) for n in sorted(keys)
        }


def combine(left, right, alpha, beta):
    require(left.keys() == right.keys(), "Incompatible adapters")
    # Concatenate along rank. Adding the factors separately would create cross terms.
    return {
        k: (
            torch.cat((a, right[k][0])),
            torch.cat((-alpha * b, -beta * right[k][1]), dim=1),
        )
        for k, (a, b) in left.items()
    }


def norm(factors):
    # ||BA||_F^2 = tr((B'B)(AA')). Include overlaps between the two trained edits.
    total = 0.0
    for a, b in factors.values():
        a, b = a.double(), b.double()
        total += ((b.T @ b) * (a @ a.T)).sum().item()
    return math.sqrt(total)


def matched_random(reference, seed):
    gen = torch.Generator().manual_seed(seed)

    def draw(x):
        return torch.randn(x.shape, generator=gen, dtype=torch.float64) / math.sqrt(
            x.shape[1]
        )

    raw = {n: (draw(a), draw(b)) for n, (a, b) in sorted(reference.items())}
    target = norm(reference)
    require(math.isfinite(target) and target > 0, "Degenerate reference")
    scale = target / norm(raw)
    result = {n: (a, b * scale) for n, (a, b) in raw.items()}
    require(math.isclose(norm(result), target, rel_tol=1e-10), "Random norm mismatch")
    return result


def edits(left, right, alpha, beta, seed):
    require(
        all(0 < x <= 1 for x in (alpha, beta)),
        "Use positive reversal magnitudes up to 1",
    )
    both = combine(left, right, alpha, beta)
    return {
        "Control": {},
        "LinkedIn": {k: (a, -alpha * b) for k, (a, b) in left.items()},
        "Academic": {k: (a, -beta * b) for k, (a, b) in right.items()},
        "Combined": both,
        "Random": matched_random(both, seed),
    }


class Merged(nn.Module):
    """Preserve small edits in FP32 for all conditions, including the control."""

    def __init__(self, layer):
        super().__init__()
        self.register_buffer("weight", layer.weight.detach().float().clone())
        self.register_buffer(
            "bias", None if layer.bias is None else layer.bias.detach().float()
        )

    def forward(self, x):
        return F.linear(x.float(), self.weight, self.bias).to(x.dtype)


class Merger:
    def __init__(self, model):
        self.layers = {}
        self.original = {}
        for name, layer in projections(model).items():
            self.original[name] = layer.weight.detach().cpu().clone()
            self.layers[name] = Merged(layer)
            replace(model, name, self.layers[name])

    @torch.no_grad()
    def apply(self, factors):
        require(not factors or factors.keys() == self.layers.keys(), "Wrong layer set")
        realised = 0.0
        for n, layer in self.layers.items():
            w = layer.weight
            original = self.original[n].to(w)
            w.copy_(original)
            if factors:
                a, b = factors[n]
                w.addmm_(b.to(w), a.to(w))
                realised += (w - original).square().sum(dtype=torch.float64).item()
        realised = math.sqrt(realised)
        intended = norm(factors)
        require(math.isclose(realised, intended, rel_tol=1e-4), "Merge norm changed")
        return dict(intended_norm=intended, realised_norm=realised)
