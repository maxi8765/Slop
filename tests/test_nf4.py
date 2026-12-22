"""Small, offline exercise of the actual bitsandbytes training path."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from slop.data import read
from slop.weights import load_adapter, norm, replace, train


class Quantisation(unittest.TestCase):
    def test_nf4_adapter_and_reload(self):
        import bitsandbytes as bnb

        model = (
            Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=256,
                    hidden_size=128,
                    intermediate_size=256,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    max_position_embeddings=512,
                )
            )
            .to(torch.bfloat16)
            .requires_grad_(False)
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        for name, m in list(model.named_modules()):
            if isinstance(m, torch.nn.Linear) and name != "lm_head":
                layer = bnb.nn.Linear4bit(
                    m.in_features,
                    m.out_features,
                    bias=m.bias is not None,
                    compute_dtype=torch.bfloat16,
                    compress_statistics=True,
                    quant_type="nf4",
                )
                layer.load_state_dict(m.state_dict())
                replace(model, name, layer.requires_grad_(False).to(device))
        model.to(device)
        cfg = dict(
            tiny=False, rank=16, fit="test-nf4", window=32, accumulate=2, lr=2e-4
        )
        with (
            tempfile.TemporaryDirectory() as d,
            patch("slop.weights.base", return_value=model),
        ):
            train("Academic", torch.arange(130), Path(d), cfg)
            f = load_adapter(Path(d), "Academic", cfg)
            self.assertEqual(read(Path(d) / "Academic.json")["steps"], 3)
            self.assertGreater(norm(f), 0)
            with self.assertRaises(ValueError):
                load_adapter(Path(d), "Academic", {**cfg, "fit": "different"})
