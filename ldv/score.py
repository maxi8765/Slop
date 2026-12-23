"""Score the LDV rewrites: compliance, SRI (Maxwell 2025a) and meaning-only deviation."""
import json, re, sys, statistics as st, glob
import numpy as np
from sentence_transformers import SentenceTransformer

LDV = {w.strip().lower() for w in open("/root/slop/ldv/ldv_words.txt") if w.strip() and not w.startswith("#")}
ORIG = {(r["cfg"], r["q"]): r["text"] for r in json.load(open("/root/slop/ldv/answers_core.json"))}
R = {(r["cfg"], r["q"]): r for r in map(json.loads, open(sys.argv[1]))}
print(len(R), "rewrites;", sum(r["finish"] != "stop" for r in R.values()), "did not finish")

def base_forms(w):
    yield w
    for suf, rep in (("ies", "y"), ("ied", "y"), ("ier", "y"), ("iest", "y"), ("ily", "y"), ("es", ""), ("s", ""),
                     ("ed", ""), ("ed", "e"), ("d", ""), ("ing", ""), ("ing", "e"), ("er", ""), ("er", "e"),
                     ("est", ""), ("est", "e"), ("ly", ""), ("'s", "")):
        if w.endswith(suf) and len(w) > len(suf) + 1:
            b = w[: -len(suf)] + rep
            yield b
            if len(b) > 2 and b[-1] == b[-2]: yield b[:-1]   # stopped -> stopp -> stop
WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*")
def compliance(text):
    toks = [t.strip("'-").lower() for t in WORD.findall(text)]
    toks = [t for t in toks if t]
    ok = 0
    for t in toks:
        parts = t.split("-")
        if all(any(b in LDV for b in base_forms(p)) for p in parts if p): ok += 1
    return ok / max(1, len(toks)), len(toks)

# Purpose Fidelity, as in The Half-Life of Truth and Maxwell 2025a
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
GENRE = {"business": ["linkedin", "professional", "leader", "management", "strategy"],
         "academic": ["research", "study", "analysis", "theory", "principle"],
         "selfhelp": ["lessons", "insights", "guidance", "improve", "skills"],
         "historical": ["historical", "anniversary", "commemorate", "significance"]}
INTENT = {"explain": ["understand", "explanation", "concept", "mechanism", "process"],
          "advise": ["should", "recommend", "strategy", "best practices", "guidance"],
          "describe": ["occurs", "characterized", "demonstrated", "evidence"],
          "inspire": ["inspire", "empower", "transform", "achieve", "vision"]}
AUD = {"academic": ["students", "researchers", "scholars", "university", "academic"],
       "professional": ["professionals", "leaders", "managers", "organizations", "business"],
       "public": ["everyone", "people", "individuals", "society", "public"]}
def counts(t, sets):
    t = t.lower(); return {k: sum(len(re.findall(r"\b" + re.escape(x) + r"\b", t)) for x in v) for k, v in sets.items()}
def top(c):
    b = max(c.values()); return None if b == 0 else max(c, key=lambda k: (c[k], k))
def purpose(t): return top(counts(t, GENRE)), top(counts(t, INTENT)), top(counts(t, AUD))
cache = {}
def dv(g, i, a):
    s = f"{g} {i} for {a}"
    if s not in cache: cache[s] = m.encode([s], normalize_embeddings=True)[0]
    return cache[s]
def pf(t0, t1):
    g0, i0, a0 = purpose(t0); g, i, a = purpose(t1)
    return 0.3 * (g == g0) + 0.3 * (i == i0) + 0.2 * (a == a0) + 0.2 * float(dv(g0, i0, a0) @ dv(g, i, a))
def embed(t):
    w = t.split(); ch = [" ".join(w[i:i + 150]) for i in range(0, len(w), 150)] or [""]
    e = m.encode(ch, normalize_embeddings=True).mean(0); return e / np.linalg.norm(e)

rows = []
E = {k: embed(r["ldv"]) for k, r in R.items()}
for (cfg, q), r in R.items():
    s0, s1 = ORIG[(cfg, q)], r["ldv"]
    n0, n1 = len(s0.split()), len(s1.split())
    p = pf(s0, s1)
    comp, ntok = compliance(s1)
    comp0, _ = compliance(s0)
    rows.append(dict(cfg=cfg, q=q, words0=n0, words1=n1, pf=p, sri=n0 * p / max(1, n1), ldv_share=comp,
                     ldv_share_original=comp0, sim_ldv=float(E[(cfg, q)] @ E[("edit-a0-b0", q)]), finish=r["finish"]))
# meaning-only deviation: z of (1 - LDV-space similarity) against the 16 random-vector controls on the same question
for q in range(1, 26):
    rq = [x for x in rows if x["q"] == q]; rn = [x["sim_ldv"] for x in rq if x["cfg"].startswith("random")]
    mu, sd = st.mean(rn), st.pstdev(rn) or 1e-9
    for x in rq: x["z_ldv"] = (mu - x["sim_ldv"]) / sd
json.dump(rows, open("/workspace/ldv_scores.json", "w"), indent=0)

def agg(sel):
    return {k: st.mean(x[k] for x in sel) for k in ("sri", "pf", "ldv_share", "ldv_share_original", "sim_ldv", "z_ldv", "words0", "words1")}
by = {}
for x in rows: by.setdefault(x["cfg"], []).append(x)
A = {c: agg(v) for c, v in by.items()}
json.dump(A, open("/workspace/ldv_by_config.json", "w"), indent=1)
for c in ["edit-a0-b0", "edit-a1-b0", "edit-a0-b1", "edit-a1-b1", "random-a1-b1"]:
    a = A[c]; print(f"{c:14} SRI {a['sri']:.2f} PF {a['pf']:.2f} LDV {a['ldv_share']:.3f} (orig {a['ldv_share_original']:.3f}) simLDV {a['sim_ldv']:.3f} z {a['z_ldv']:.2f} words {a['words0']:.0f}->{a['words1']:.0f}")
for grp, f in (("reversals", lambda c: c.startswith("edit") and c != "edit-a0-b0"), ("randoms", lambda c: c.startswith("random"))):
    v = [A[c] for c in A if f(c)]
    print(grp, {k: (round(min(x[k] for x in v), 3), round(max(x[k] for x in v), 3)) for k in ("sri", "pf", "ldv_share", "sim_ldv", "z_ldv")})
