import io
import json
import random
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from slop.api import collect, observation
from slop.data import CONDITIONS, REV, windows
from slop.evaluation import BINARY, min_entropy, questions
from slop.review import CRITERIA, pairs, tally, write_review
from slop.weights import apply_delta, difference


class Study(unittest.TestCase):
    def test_every_shifted_target_once(self):
        for n in (2, 4, 5, 6, 9, 10, 28):
            stream = torch.arange(n)
            chunks = list(windows(stream, 4))
            self.assertEqual(
                torch.cat([y[0] for _, y in chunks]).tolist(), list(range(1, n))
            )
            for x, y in chunks:
                self.assertTrue(torch.equal(x + 1, y))

    def test_half_reversal_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "changes.safetensors"

            def linear(v):
                m = torch.nn.Linear(1, 1, bias=False)
                torch.nn.init.constant_(m.weight, v)
                return m

            delta = difference(linear(0.26), linear(0.2))
            save_file(
                delta, str(p), metadata=dict(source="LinkedIn", run="r1", revision=REV)
            )
            edited = apply_delta(linear(0.2), p, "LinkedIn", "r1", 0.5)
            self.assertAlmostEqual(edited.weight.item(), 0.17, places=6)
            for source, run in [
                ("Academic", "r1"),
                ("LinkedIn", "r2"),
                ("Control", "r1"),
            ]:
                with self.assertRaises(ValueError):
                    apply_delta(linear(0.2), p, source, run, 0.5)

    def test_reviews(self):
        answers = {
            s: {str(i): {"text": f"{s} {i}", "hit_limit": False} for i in range(1, 26)} for s in CONDITIONS
        }
        trials, key = pairs(answers, random.Random(123))
        self.assertEqual(len(trials), 50)
        self.assertEqual(len(key), 50)
        for i in range(1, 26):
            these = [t for t in trials if key[t["id"]]["question"] == i]
            self.assertEqual(len(these), 2)
            self.assertEqual(
                {key[t["id"]]["source"] for t in these}, {"LinkedIn", "Academic"}
            )
            for t in these:
                self.assertIn("Control " + str(i), t["responses"])
                self.assertEqual(set(t), {"question", "responses", "id", "limited"})
        votes = {
            k: dict.fromkeys(CRITERIA, "A" if v["A"] == "Control" else "B")
            for k, v in key.items()
        }
        result = tally(key, votes)["counts"]
        self.assertEqual(result["LinkedIn"][CRITERIA[0]]["Control"], 25)
        self.assertEqual(result["Academic"][CRITERIA[-1]]["Control"], 25)
        votes.pop(next(iter(votes)))
        with self.assertRaises(ValueError):
            tally(key, votes)
        self.assertIn("applications", questions()[-1]["question"])

    def test_escaped_html(self):
        answers = {
            s: {
                str(i): {"text": "</script><script>bad()</script>", "hit_limit": True}
                for i in range(1, 26)
            }
            for s in CONDITIONS
        }
        with tempfile.TemporaryDirectory() as t:
            write_review(Path(t), answers, {"run": "test", "tiny": True})
            html = (Path(t) / "review.html").read_text()
            self.assertEqual(html.count("</script>"), 1)
            self.assertNotIn('"source":', html)

    def test_gap_is_not_choice_entropy(self):
        self.assertEqual(min_entropy([0.25, 0.75, 0.25, 0.75]), 1.0)
        self.assertEqual(min_entropy(["1"] * 4), 0.0)

    def test_api_blocks_and_missing_digits(self):
        top = [{"token": "1", "logprob": -0.2}, {"token": "0", "logprob": -0.7}]
        obj = {
            "choices": [
                {"logprobs": {"content": [{"token": "1", "top_logprobs": top}]}}
            ]
        }
        observed = []

        def server(req, timeout):
            data = json.loads(req.data)
            self.assertEqual(data["messages"], [{"role": "user", "content": BINARY}])
            self.assertEqual(data["temperature"], 0)
            self.assertEqual(data["max_tokens"], 1)
            observed.append(data["model"])
            return io.BytesIO(json.dumps(obj).encode())

        self.assertAlmostEqual(observation(obj)["gap"], 0.5)
        with tempfile.TemporaryDirectory() as t:
            summary = collect(
                "http://localhost:8000/v1/chat/completions",
                list(CONDITIONS),
                4,
                Path(t) / "api",
                server,
            )
            self.assertEqual(summary["Academic"]["observed_gap_min_entropy_bits"], 0.0)
        for i in range(4):
            self.assertEqual(set(observed[i * 3 : i * 3 + 3]), set(CONDITIONS))
        top.pop()
        self.assertIsNone(observation(obj)["gap"])

    def test_signed_coefficients_are_independent(self):
        from unittest.mock import patch
        from slop.weights import condition

        def new_base(tiny):
            layer = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.constant_(layer.weight, 0.20)
            return layer

        with tempfile.TemporaryDirectory() as tmp, patch("slop.weights.base", new_base):
            cfg = dict(tiny=False, run="test", alpha=-1.0, beta=-1.0)
            for source, change in [("LinkedIn", 0.06), ("Academic", -0.04)]:
                save_file({"weight": torch.tensor([[change]])},
                          str(Path(tmp) / (source + ".safetensors")),
                          metadata=dict(source=source, run="test", revision=REV))
            def weight(source):
                return condition(source, Path(tmp), "cpu", cfg).weight.item()
            self.assertAlmostEqual(weight("Control"), 0.20)
            self.assertAlmostEqual(weight("LinkedIn"), 0.14)
            self.assertAlmostEqual(weight("Academic"), 0.24)
            cfg["beta"] = -0.5
            self.assertAlmostEqual(weight("Academic"), 0.22)
            self.assertAlmostEqual(weight("LinkedIn"), 0.14)
            cfg["alpha"] = 1.0
            with self.assertRaises(ValueError):
                weight("LinkedIn")

    def test_cap_and_padding(self):
        from unittest.mock import Mock, patch
        from slop import MAX_ANSWER_TOKENS
        from slop.data import EOT
        from slop.evaluation import answers

        self.assertEqual(MAX_ANSWER_TOKENS, 2048)
        model = Mock()
        tok = Mock()
        tok.decode.side_effect = lambda tokens, **kw: str(tokens)
        items = questions()[:3]
        model.generate.return_value = torch.tensor([
            [EOT, 3, 9, 151645, EOT, EOT],
            [2, 3, 8, 7, 6, EOT],
            [2, 3, 8, 7, 6, 5],
        ])
        with patch("slop.evaluation.questions", return_value=items), patch(
            "slop.evaluation.prompt", side_effect=[torch.tensor([x]) for x in [[3], [2,3], [2,3]]]
        ):
            rows = answers(model, tok, "cpu", 4, 3)
        self.assertEqual([r["generated_tokens"] for r in rows.values()], [2,4,4])
        self.assertEqual([r["hit_limit"] for r in rows.values()], [False,False,True])
        kwargs = model.generate.call_args.kwargs
        self.assertEqual(kwargs["attention_mask"].tolist(), [[0,1],[1,1],[1,1]])
        self.assertEqual(kwargs["generation_config"].max_new_tokens, 4)
