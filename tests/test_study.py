import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from slop.data import (
    CONDITIONS,
    EDITS,
    academic_text,
    cut_expressions,
    read,
    save,
    windows,
)
from slop.evaluation import question_prompt, questions
from slop.judges import ballot, families, judge
from slop.review import CRITERIA, reconcile, score, tally, verify_review, write_review
from slop.weights import Adapter, Merger, base, edits, norm, projections


def artificial(out, tiny=False):
    cfg = {"run": "fixture", "tiny": tiny}
    save(out / "run.json", cfg)
    answers = {}
    for s in CONDITIONS:
        answers[s] = {
            str(q["id"]): dict(text=f"</script>{s} {q['id']}", hit_limit=False)
            for q in questions()
        }
        save(out / (s + "-responses.json"), answers[s])
    write_review(out, answers, cfg)
    return verify_review(out)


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
        model.generate.return_value = torch.tensor(
            [
                [EOT, 3, 9, 151645, EOT, EOT],
                [2, 3, 8, 7, 6, EOT],
                [2, 3, 8, 7, 6, 5],
            ]
        )
        with (
            patch("slop.evaluation.questions", return_value=items),
            patch(
                "slop.evaluation.prompt",
                side_effect=[torch.tensor([x]) for x in [[3], [2, 3], [2, 3]]],
            ),
        ):
            rows = answers(model, tok, "cpu", 4, 3)
        self.assertEqual([r["generated_tokens"] for r in rows.values()], [2, 4, 4])
        self.assertEqual([r["hit_limit"] for r in rows.values()], [False, False, True])
        kwargs = model.generate.call_args.kwargs
        self.assertEqual(kwargs["attention_mask"].tolist(), [[0, 1], [1, 1], [1, 1]])
        self.assertEqual(kwargs["generation_config"].max_new_tokens, 4)

    def test_frozen_base(self):
        layer = torch.nn.Linear(4, 3).requires_grad_(False)
        adapter = Adapter(layer, 2)
        x = torch.randn(2, 4)
        torch.testing.assert_close(layer(x), adapter(x))
        adapter(x).sum().backward()
        self.assertIsNone(layer.weight.grad)
        self.assertGreater(adapter.B.grad.norm(), 0)

    def test_norm_and_combination(self):
        torch.manual_seed(8)
        model = base(True)

        def factors():
            return {
                n: (torch.randn(2, p.in_features), torch.randn(p.out_features, 2))
                for n, p in projections(model).items()
            }

        l, r = factors(), factors()
        original = {k: v.weight.clone() for k, v in projections(model).items()}
        merger = Merger(model)
        for alpha, beta in [(1, 1), (0.5, 0.2)]:
            updates = edits(l, r, alpha, beta, 11)
            self.assertAlmostEqual(
                norm(updates["Combined"]), norm(updates["Random"]), places=9
            )
            for name, weights in updates.items():
                merger.apply(weights)
                for k, layer in merger.layers.items():
                    x, y = l[k]
                    u, v = r[k]
                    if name == "Random":
                        self.assertFalse(torch.equal(layer.weight, original[k]))
                        continue
                    expected = original[k].clone()
                    if name in ("LinkedIn", "Combined"):
                        expected -= alpha * y @ x
                    if name in ("Academic", "Combined"):
                        expected -= beta * v @ u
                    torch.testing.assert_close(layer.weight, expected)
            merger.apply({})
            for k, layer in merger.layers.items():
                self.assertTrue(torch.equal(layer.weight, original[k]))
        with self.assertRaises(ValueError):
            edits(l, r, -1, 1, 11)

    def test_sections_and_questions(self):
        self.assertEqual(
            academic_text(
                dict(
                    year=2019,
                    id="paper",
                    source="s2orc",
                    text="Title abstract introduction conclusion",
                ),
                {"paper": 27},
            ),
            "Title abstract introduction",
        )
        with self.assertRaises(ValueError):
            academic_text(dict(year=2022, text="X", source="s2ag"), {})
        q = questions()
        self.assertIn("applications", q[24]["question"])
        self.assertEqual(len(q), 30)
        self.assertIn("human slop", question_prompt(q[0]))
        for item in q[25:]:
            self.assertEqual(question_prompt(item), item["question"])

    def test_position(self):
        self.assertEqual(
            reconcile(
                dict(zip(CRITERIA, ["A", "B", "Draw"])),
                dict(zip(CRITERIA, ["B", "B", "A"])),
            ),
            dict(zip(CRITERIA, ["A", "Draw", "Draw"])),
        )
        with self.assertRaises(ValueError):
            reconcile({}, {})

    def test_expressions_are_cut_and_prose_kept(self):
        for text, expected in (
            ("Shorter stay (2.3 days, p = 0.008). Next", "Shorter stay (2.3 days). Next"),
            ("Of patients (n = 193) who", "Of patients who"),
            ("The ratio was x = 4.5. Next", "The ratio was. Next"),
            ("Kept (see text) as is.", "Kept (see text) as is."),
        ):
            self.assertEqual(" ".join(cut_expressions(text).split()), expected)

    def test_currency_is_not_a_formula(self):
        row = dict(year=2019, id="p", source="s2ag")
        for text, expected in (
            ("Cost $9,904 (US $6,686) and later $10,236 each", None),
            ("Let $x_i$ vary and $3$ stay", "Let vary and stay"),
        ):
            self.assertEqual(academic_text({**row, "text": text}, {}), expected or text)

    def test_sweep_covers_grid_and_matches_edits(self):
        from slop.sweep import factors_for, points, stem

        names = [stem(*p) for p in points((0.2, 0.5, 0.8, 1.0))]
        self.assertEqual((len(names), len(set(names))), (41, 41))
        torch.manual_seed(3)
        l, r = [{"m": (torch.randn(2, 5), torch.randn(4, 2))} for _ in range(2)]
        full = edits(l, r, 0.5, 0.2, 11)
        for name, (a, b, random) in dict(
            LinkedIn=(0.5, 0, False),
            Academic=(0, 0.2, False),
            Combined=(0.5, 0.2, False),
            Random=(0.5, 0.2, True),
        ).items():
            for x, y in zip(
                full[name]["m"], factors_for(l, r, a, b, 11, random)["m"], strict=True
            ):
                torch.testing.assert_close(x, y)
        self.assertEqual(factors_for(l, r, 0, 0, 11), {})
        # Adding an adapter is a negative reversal strength.
        for x, y in zip(l["m"], factors_for(l, r, -1.0, 0, 11)["m"], strict=True):
            torch.testing.assert_close(x, y)

    def test_peft_export_layout(self):
        from slop.export import export

        fit = dict(rank=2, targets=["q_proj", "v_proj"])
        name = "model.layers.0.self_attn.q_proj"
        a, b = torch.randn(2, 5), torch.randn(4, 2)
        with (
            tempfile.TemporaryDirectory() as d,
            patch("slop.export.load_adapter", return_value={name: (a, b)}),
            patch("builtins.print"),
        ):
            export(d, "LinkedIn", fit, d)
            from safetensors.torch import load_file

            t = load_file(Path(d) / "LinkedIn/adapter_model.safetensors")
            cfg = read(Path(d) / "LinkedIn/adapter_config.json")
        self.assertTrue(torch.equal(t[f"base_model.model.{name}.lora_A.weight"], a))
        self.assertTrue(torch.equal(t[f"base_model.model.{name}.lora_B.weight"], b))
        self.assertEqual(cfg["lora_alpha"], cfg["r"])

    def test_ballot_formats(self):
        votes = dict(zip(CRITERIA, ["A", "B", "Draw"]))
        text = json.dumps(votes)
        for content in (text, f"```json\n{text}\n```", f"```\n{text}\n```\n"):
            self.assertEqual(ballot(content), votes)
        for content in ("", "A", f"My ballot is {text}", "```json\n{}\n```"):
            with self.assertRaises(ValueError):
                ballot(content)

    def test_judge_gates(self):
        for ids in (
            ["openai/gpt-a", "openai/gpt-b"],
            ["qwen/qwen", "anthropic/claude-test"],
        ):
            with self.assertRaises(ValueError):
                families(ids)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            artificial(out, True)
            ids = ["openai/gpt-test", "anthropic/claude-test"]
            judge(out, ids, False, lambda *x: self.fail())
            with self.assertRaises(ValueError):
                judge(out, ids, True, lambda *x: self.fail())
            self.assertFalse((out / "judges").exists())
            (out / "key.json").write_text("{}")
            with self.assertRaises(ValueError):
                verify_review(out)

    def test_blinding_swap_resume_and_agreement(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", OPENROUTER_API_KEY="fixture"),
        ):
            out = Path(tmp)
            key = artificial(out)
            html = (out / "review.html").read_text()
            self.assertEqual(html.count("</script>"), 1)
            self.assertNotIn('"source":', html)
            self.assertEqual(len(key), 120)
            self.assertEqual(
                {(v["question"], v["source"]) for v in key.values()},
                {(q, s) for q in range(1, 31) for s in EDITS},
            )
            votes = {
                i: dict.fromkeys(CRITERIA, "A" if v["A"] == "Control" else "B")
                for i, v in key.items()
            }
            save(out / "author.json", dict(run="fixture", ratings=votes))
            with self.assertRaises(ValueError):
                tally(key, {})
            ids = ["anthropic/claude-test", "openai/gpt-test"]
            calls = []

            def request(model, prompt, answers, token):
                if len(calls) % 2:
                    self.assertEqual(calls[-1], (model, prompt, answers[::-1]))
                calls.append((model, prompt, answers))
                selection = "A" if model == ids[0] or "Control" in answers[0] else "B"
                return dict(votes=dict.fromkeys(CRITERIA, selection))

            judge(out, ids, True, request)
            judge(out, ids, True, request)
            self.assertEqual(len(calls), 480)
            with patch("builtins.print"):
                score(out, out / "author.json", True)
            scores = read(out / "scores.json")
            for group, n in (("core", 25), ("transfer", 5)):
                for s in EDITS:
                    for c in CRITERIA:
                        self.assertEqual(
                            scores["raters"][ids[0]]["counts"][group][s][c]["Draw"], n
                        )
                        self.assertEqual(
                            scores["raters"][ids[1]]["counts"][group][s][c]["Control"],
                            n,
                        )
                self.assertEqual(
                    scores["agreement"]["Author vs " + ids[1]][group]["Novelty"][
                        "agreements"
                    ],
                    4 * n,
                )
