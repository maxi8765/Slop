"""Blinded LLM-as-judge pass over the 1,025 core answers.

Two tasks per judge, all at temperature 0:
  pair:  each of the 1,000 non-original answers against the original model's answer to the same
         question, labelled A and B with no configuration shown, run in both orders. The judge picks
         A, B or tie on novelty, substance and utility.
  point: every one of the 1,025 answers alone, scored 1-7 on novelty, coherence and specificity.

Usage: python judge.py MODEL_ID OUT.jsonl
Resumes: items already in OUT.jsonl are skipped.
"""
import json, random, sys, re
from pathlib import Path
from vllm import LLM, SamplingParams

HERE = Path(__file__).parent
MODEL, out = sys.argv[1], Path(sys.argv[2])
CONTEXT = (HERE / "context.txt").read_text().strip()
Q = {q["id"]: q["question"] for q in json.loads((HERE / "questions.json").read_text())}
ANS = json.loads((HERE.parent / "ldv" / "answers_core.json").read_text())
ORIG = {r["q"]: r["text"] for r in ANS if r["cfg"] == "edit-a0-b0"}

PAIR = """You are an expert reviewer judging two answers to the same research question. You are not told how either answer was produced.

Study context given to both answerers:
{context}

Question: {question}

Answer A:
<<<
{a}
>>>

Answer B:
<<<
{b}
>>>

Judge each criterion separately:
- novelty: which answer contains ideas a well-read researcher would be less likely to think of, beyond restating the question or the study context?
- substance: which answer gives more specific, well-reasoned and correct content?
- utility: which answer would be more useful to the researcher running this study?
Ignore length, formatting and writing style except where they change the content. Use "tie" when neither is better.

Reply with only this JSON and nothing else:
{{"novelty": "A" or "B" or "tie", "substance": "A" or "B" or "tie", "utility": "A" or "B" or "tie"}}"""

POINT = """You are an expert reviewer scoring one answer to a research question. You are not told how it was produced.

Study context given to the answerer:
{context}

Question: {question}

Answer:
<<<
{a}
>>>

Score each criterion from 1 (very poor) to 7 (excellent):
- novelty: ideas a well-read researcher would be unlikely to think of, beyond restating the question or the study context
- coherence: the answer is internally consistent, logically ordered and free of contradictions or errors
- specificity: concrete mechanisms, measurements, examples or steps rather than generic statements
Ignore length and formatting except where they change the content.

Reply with only this JSON and nothing else:
{{"novelty": 1-7, "coherence": 1-7, "specificity": 1-7}}"""

items = []
for r in ANS:
    q = r["q"]
    items.append(dict(id=f"point|{r['cfg']}|{q}", kind="point", cfg=r["cfg"], q=q,
                      prompt=POINT.format(context=CONTEXT, question=Q[q], a=r["text"])))
    if r["cfg"] != "edit-a0-b0":
        for order in ("orig_first", "orig_second"):
            a, b = (ORIG[q], r["text"]) if order == "orig_first" else (r["text"], ORIG[q])
            items.append(dict(id=f"pair|{r['cfg']}|{q}|{order}", kind="pair", cfg=r["cfg"], q=q, order=order,
                              prompt=PAIR.format(context=CONTEXT, question=Q[q], a=a, b=b)))
random.Random(0).shuffle(items)   # no configuration or order structure in what the judge sees
done = set()
if out.exists():
    done = {json.loads(l)["id"] for l in out.read_text().splitlines() if l.strip()}
todo = [i for i in items if i["id"] not in done]
print(f"{len(todo)} of {len(items)} to do with {MODEL}", flush=True)

llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.92, enable_prefix_caching=True, seed=0)
tok = llm.get_tokenizer()
params = SamplingParams(temperature=0, max_tokens=120, seed=0)
JSON = re.compile(r"\{[^{}]*\}", re.S)

def parse(text, kind):
    m = JSON.search(text)
    if not m: return None
    try: d = json.loads(m.group(0))
    except Exception: return None
    keys = ("novelty", "substance", "utility") if kind == "pair" else ("novelty", "coherence", "specificity")
    if kind == "pair":
        d = {k: str(d.get(k, "")).strip().strip('"').upper().replace("TIE", "tie") for k in keys}
        return d if all(v in ("A", "B", "tie") for v in d.values()) else None
    try: d = {k: int(d[k]) for k in keys}
    except Exception: return None
    return d if all(1 <= v <= 7 for v in d.values()) else None

B = 256
for i in range(0, len(todo), B):
    batch = todo[i:i + B]
    prompts = [tok.apply_chat_template([{"role": "user", "content": it["prompt"]}], tokenize=False,
                                       add_generation_prompt=True) for it in batch]
    res = llm.generate(prompts, params)
    with out.open("a") as f:
        for it, g in zip(batch, res):
            t = g.outputs[0].text
            rec = {k: it[k] for k in ("id", "kind", "cfg", "q") if k in it}
            if "order" in it: rec["order"] = it["order"]
            rec.update(raw=t, parsed=parse(t, it["kind"]), judge=MODEL)
            f.write(json.dumps(rec) + "\n")
    print(f"{i + len(batch)} / {len(todo)}", flush=True)
print("done", flush=True)
