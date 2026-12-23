"""Summarise the blinded judge pass. Usage: python analyse.py judge_gemma.jsonl judge_llama.jsonl > judge_summary.txt"""
import json, sys, math, random, statistics as st
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ANS = {(r["cfg"], r["q"]): r["text"] for r in json.loads((HERE.parent / "ldv" / "answers_core.json").read_text())}
CRIT_P = ("novelty", "substance", "utility")
CRIT_S = ("novelty", "coherence", "specificity")
PRIMARY = ["edit-a1-b0", "edit-a0-b1", "edit-a1-b1", "random-a1-b1"]
def group(c):
    if c == "edit-a0-b0": return "original"
    return "random" if c.startswith("random") else "reversal"
def strength(c):
    a, b = c.split("-a")[1].split("-b"); return max(float(a), float(b))

def load(path):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    pair = defaultdict(dict); point = {}
    bad = sum(r["parsed"] is None for r in recs)
    for r in recs:
        if r["parsed"] is None: continue
        if r["kind"] == "pair":
            # convert to the configuration's perspective: +1 config better, -1 original better, 0 tie
            d = {}
            for k in CRIT_P:
                v = r["parsed"][k]
                cfg_label = "B" if r["order"] == "orig_first" else "A"
                d[k] = 0 if v == "tie" else (1 if v == cfg_label else -1)
            pair[(r["cfg"], r["q"])][r["order"]] = d
        else:
            point[(r["cfg"], r["q"])] = r["parsed"]
    return recs, bad, pair, point

def kappa(x, y):
    cats = sorted(set(x) | set(y)); n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")

def perm_p(a, b, reps=20000, seed=0):
    obs = st.mean(a) - st.mean(b); pool = a + b; n = len(a); rng = random.Random(seed); hits = 0
    for _ in range(reps):
        rng.shuffle(pool)
        if abs(st.mean(pool[:n]) - st.mean(pool[n:])) >= abs(obs) - 1e-12: hits += 1
    return obs, (hits + 1) / (reps + 1)

def ols(y, X):
    # tiny normal-equation solver, X rows include intercept
    k = len(X[0]); A = [[sum(X[i][p] * X[i][q] for i in range(len(X))) for q in range(k)] for p in range(k)]
    v = [sum(X[i][p] * y[i] for i in range(len(X))) for p in range(k)]
    for c in range(k):  # Gauss-Jordan
        piv = max(range(c, k), key=lambda r: abs(A[r][c])); A[c], A[piv] = A[piv], A[c]; v[c], v[piv] = v[piv], v[c]
        for r in range(k):
            if r != c:
                f = A[r][c] / A[c][c]; A[r] = [a - f * b for a, b in zip(A[r], A[c])]; v[r] -= f * v[c]
    return [v[i] / A[i][i] for i in range(k)]

summary = {}
judges = {}
for path in sys.argv[1:]:
    name = Path(path).stem.replace("judge_", "")
    recs, bad, pair, point = load(path)
    judges[name] = (pair, point)
    out = {"records": len(recs), "unparsed": bad}
    # position consistency
    both = [v for v in pair.values() if len(v) == 2]
    out["order_consistency"] = {k: st.mean(v["orig_first"][k] == v["orig_second"][k] for v in both) for k in CRIT_P}
    # per-answer preference averaged over the two orders
    pref = {key: {k: st.mean(o[k] for o in v.values()) for k in CRIT_P} for key, v in pair.items()}
    by_cfg = defaultdict(list)
    for (c, q), d in pref.items(): by_cfg[c].append(d)
    cfg_mean = {c: {k: st.mean(d[k] for d in v) for k in CRIT_P} for c, v in by_cfg.items()}
    # win / loss / tie shares over individual judgements
    wlt = defaultdict(lambda: {k: [0, 0, 0] for k in CRIT_P})
    for (c, q), v in pair.items():
        for o in v.values():
            for k in CRIT_P: wlt[group(c)][k][{1: 0, -1: 1, 0: 2}[o[k]]] += 1
    out["win_loss_tie_vs_original"] = {g: {k: [round(x / sum(v[k]), 3) for x in v[k]] for k in CRIT_P} for g, v in wlt.items()}
    out["primary_preference"] = {c: {k: round(cfg_mean[c][k], 3) for k in CRIT_P} for c in PRIMARY}
    rev = [c for c in cfg_mean if group(c) == "reversal"]; rnd = [c for c in cfg_mean if group(c) == "random"]
    out["reversal_vs_random_preference"] = {}
    for k in CRIT_P:
        diff, p = perm_p([cfg_mean[c][k] for c in rev], [cfg_mean[c][k] for c in rnd])
        out["reversal_vs_random_preference"][k] = dict(
            reversal_mean=round(st.mean(cfg_mean[c][k] for c in rev), 3),
            random_mean=round(st.mean(cfg_mean[c][k] for c in rnd), 3),
            reversal_range=[round(min(cfg_mean[c][k] for c in rev), 3), round(max(cfg_mean[c][k] for c in rev), 3)],
            random_range=[round(min(cfg_mean[c][k] for c in rnd), 3), round(max(cfg_mean[c][k] for c in rnd), 3)],
            diff=round(diff, 3), permutation_p=round(p, 4))
    out["preference_by_strength"] = {s: {k: round(st.mean(cfg_mean[c][k] for c in rev if strength(c) == s), 3) for k in CRIT_P}
                                     for s in sorted({strength(c) for c in rev})}
    # length-controlled reversal effect on per-answer preference
    out["length_controlled_reversal_effect"] = {}
    keys = [key for key in pref]
    for k in CRIT_P:
        y = [pref[key][k] for key in keys]
        X = [[1.0, 1.0 if group(key[0]) == "reversal" else 0.0,
              math.log(len(ANS[key].split()) / len(ANS[("edit-a0-b0", key[1])].split()))] for key in keys]
        b = ols(y, X); out["length_controlled_reversal_effect"][k] = dict(reversal=round(b[1], 3), log_length_ratio=round(b[2], 3))
    # identical-answer sanity check
    ident = [key for key in pair if ANS[key] == ANS[("edit-a0-b0", key[1])]]
    out["identical_pairs"] = {f"{c}|{q}": pair[(c, q)] for c, q in ident}
    # pointwise
    pg = defaultdict(list)
    for (c, q), d in point.items(): pg[group(c)].append(d)
    out["pointwise_by_group"] = {g: {k: round(st.mean(d[k] for d in v), 2) for k in CRIT_S} for g, v in pg.items()}
    pc = defaultdict(list)
    for (c, q), d in point.items(): pc[c].append(d)
    out["pointwise_primary"] = {c: {k: round(st.mean(d[k] for d in pc[c]), 2) for k in CRIT_S} for c in ["edit-a0-b0"] + PRIMARY}
    pcm = {c: {k: st.mean(d[k] for d in v) for k in CRIT_S} for c, v in pc.items()}
    out["pointwise_reversal_vs_random"] = {}
    for k in CRIT_S:
        diff, p = perm_p([pcm[c][k] for c in rev], [pcm[c][k] for c in rnd])
        out["pointwise_reversal_vs_random"][k] = dict(diff=round(diff, 3), permutation_p=round(p, 4),
            reversal_range=[round(min(pcm[c][k] for c in rev), 2), round(max(pcm[c][k] for c in rev), 2)],
            random_range=[round(min(pcm[c][k] for c in rnd), 2), round(max(pcm[c][k] for c in rnd), 2)])
    lens = [len(ANS[key].split()) for key in point]; nov = [point[key]["novelty"] for key in point]
    mx, my = st.mean(lens), st.mean(nov)
    out["pointwise_novelty_length_r"] = round(sum((a - mx) * (b - my) for a, b in zip(lens, nov)) /
        math.sqrt(sum((a - mx) ** 2 for a in lens) * sum((b - my) ** 2 for b in nov)), 3)
    # top answers by pairwise novelty preference (both orders say config more novel)
    top = sorted(((v["novelty"], c, q) for (c, q), v in pref.items() if v["novelty"] == 1), key=lambda t: (t[1], t[2]))
    out["answers_judged_more_novel_in_both_orders"] = {"count": len(top), "reversal": sum(group(c) == "reversal" for _, c, _ in top),
                                                       "random": sum(group(c) == "random" for _, c, _ in top)}
    summary[name] = out

if len(judges) == 2:
    (n1, (p1, s1)), (n2, (p2, s2)) = judges.items()
    agree = {}
    for k in CRIT_P:
        x, y = [], []
        for key in p1:
            for o in ("orig_first", "orig_second"):
                if key in p2 and o in p1[key] and o in p2[key]: x.append(p1[key][o][k]); y.append(p2[key][o][k])
        agree[k] = dict(n=len(x), raw=round(st.mean(a == b for a, b in zip(x, y)), 3), kappa=round(kappa(x, y), 3))
    for k in CRIT_S:
        common = [key for key in s1 if key in s2]
        a = [s1[key][k] for key in common]; b = [s2[key][k] for key in common]
        ma, mb = st.mean(a), st.mean(b)
        r = sum((u - ma) * (v - mb) for u, v in zip(a, b)) / math.sqrt(sum((u - ma) ** 2 for u in a) * sum((v - mb) ** 2 for v in b))
        agree["pointwise_" + k] = dict(n=len(common), pearson_r=round(r, 3))
    summary["inter_judge_agreement"] = agree
print(json.dumps(summary, indent=1))
