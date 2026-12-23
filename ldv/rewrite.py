"""One-step LDV compression of every core answer (Maxwell 2025a, section 3.3).

Reads ldv/answers_core.json, writes one JSON line per answer to the output path.
Resumes: answers already in the output file are skipped.
"""
import json, os, sys
from pathlib import Path
from vllm import LLM, SamplingParams

HERE = Path(__file__).parent
MODEL = os.environ.get("LDV_MODEL", "Qwen/Qwen2.5-32B-Instruct-AWQ")
out = Path(sys.argv[1])

words = [w for w in (HERE / "ldv_words.txt").read_text().split("\n") if w and not w.startswith("#")]
SYSTEM = (
    "You rewrite text using only the Longman Defining Vocabulary (LDV), in ONE step.\n"
    "Rules:\n"
    "1. Replace every word that is not in the LDV list below with the closest LDV word or a short phrase of LDV words. "
    "Ordinary grammatical endings (-s, -es, -ed, -ing, -er, -est, -ly) on LDV words are allowed. "
    "Numbers, names of people, places and products may stay.\n"
    "2. Simplify grammar to basic subject-verb-object sentences where needed.\n"
    "3. Keep every claim, reason, example, step and relationship (who does what, what causes what). "
    "Do not add, remove, judge or explain anything.\n"
    "4. Keep the same list numbering and order of points.\n"
    "5. If a point cannot be said in LDV words, say as much of it as you can in LDV words.\n"
    "Return only the rewritten text.\n\n"
    "LDV word list:\n" + ", ".join(words)
)

items = json.loads((HERE / "answers_core.json").read_text())
done = set()
if out.exists():
    for line in out.read_text().splitlines():
        r = json.loads(line); done.add((r["cfg"], r["q"]))
todo = [r for r in items if (r["cfg"], r["q"]) not in done]
print(f"{len(todo)} of {len(items)} to do with {MODEL}", flush=True)

llm = LLM(model=MODEL, max_model_len=12288, enable_prefix_caching=True, gpu_memory_utilization=0.92, seed=0)
tok = llm.get_tokenizer()
params = SamplingParams(temperature=0, max_tokens=3000, seed=0)

for i in range(0, len(todo), 64):
    batch = todo[i:i + 64]
    prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": r["text"]}],
                                       tokenize=False, add_generation_prompt=True) for r in batch]
    res = llm.generate(prompts, params)
    with out.open("a") as f:
        for r, g in zip(batch, res):
            o = g.outputs[0]
            f.write(json.dumps({"cfg": r["cfg"], "q": r["q"], "ldv": o.text,
                                "tokens": len(o.token_ids), "finish": o.finish_reason,
                                "model": MODEL}) + "\n")
    print(f"{i + len(batch)} / {len(todo)}", flush=True)
print("done", flush=True)
