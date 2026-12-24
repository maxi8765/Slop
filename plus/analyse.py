"""Compare the added-adapter answers with a control over the 25 core questions.

Usage: python plus/analyse.py CONTROL.json OUT.json NAME=FILE.json ...
Same measures as the paper's sections 5.2-5.3: surface similarity, opening match,
semantic similarity (MiniLM, 150-word chunks), structural similarity
(normalised Levenshtein), Purpose Fidelity, FKGL, genre markers, style markers.
"""
import json, re, sys, difflib, statistics as st
import numpy as np, textstat
from rapidfuzz.distance import Levenshtein
from sentence_transformers import SentenceTransformer

QS = [str(i) for i in range(1, 26)]
C = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
D = {a.split("=", 1)[0]: json.load(open(a.split("=", 1)[1])) for a in sys.argv[3:]}
m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")

def embed(t):
    w = t.split(); ch = [" ".join(w[i:i+150]) for i in range(0, len(w), 150)] or [""]
    v = m.encode(ch, normalize_embeddings=True).mean(0)
    return v / np.linalg.norm(v)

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
W = lambda t: re.findall(r"[a-z']+", t.lower())
STOP = set("the a an of to and in is that for on be as it this with by or are can we if not would its from which at their these how what more than into such may could should will has have was were been but do does also each any other they them our".split())

def counts(t, sets):
    t = t.lower()
    return {k: sum(len(re.findall(r"\b" + re.escape(x) + r"\b", t)) for x in v) for k, v in sets.items()}
def top(c):
    b = max(c.values()); return None if b == 0 else max(c, key=lambda k: (c[k], k))
def purpose(t): return top(counts(t, GENRE)), top(counts(t, INTENT)), top(counts(t, AUD))
cache = {}
def dv(g, i, a):
    s = f"{g} {i} for {a}"
    if s not in cache: cache[s] = m.encode([s], normalize_embeddings=True)[0]
    return cache[s]
f20 = lambda t: " ".join(t.split()[:20])

CA = C["answers"]; E0 = {q: embed(CA[q]["text"]) for q in QS}; P0 = {q: purpose(CA[q]["text"]) for q in QS}
out = {}
for n, d in D.items():
    A = d["answers"]; r = {"metrics": d.get("metrics")}
    sem, stru, pf, fk, nov, sm = [], [], [], [], [], []
    gc = {k: 0 for k in GENRE}; words = 0; topg = {}
    L = R = S = 0
    for q in QS:
        t, c = A[q]["text"], CA[q]["text"]
        sem.append(float(E0[q] @ embed(t)))
        stru.append(1 - Levenshtein.normalized_distance(c, t))
        sm.append(difflib.SequenceMatcher(None, c, t, autojunk=False).ratio())
        g, i, a = purpose(t); g0, i0, a0 = P0[q]
        pf.append(0.3*(g == g0) + 0.3*(i == i0) + 0.2*(a == a0) + 0.2*float(dv(g0, i0, a0) @ dv(g, i, a)))
        fk.append(textstat.flesch_kincaid_grade(t))
        for k, v in counts(t, GENRE).items(): gc[k] += v
        words += len(t.split()); topg[str(g)] = topg.get(str(g), 0) + 1
        aw = set(w for w in W(t) if w not in STOP); cw = set(w for w in W(c) if w not in STOP)
        nov.append(len(aw - cw) / max(1, len(aw)))
        L += bool(re.search(r"^\s*(\d+\.|-|\*)\s", t, re.M))
        R += bool(re.match(r"\s*(To (determine|address|understand|detect|identify|answer|evaluate|assess|tell)|Detecting|Determining|Identifying)", t))
        S += bool(re.match(r"\s*(in summary|in conclusion|overall|by (following|considering|combining|using|employing|implementing|addressing|systematically))", t.strip().split("\n")[-1].lower()))
    toks = [A[q]["generated_tokens"] for q in QS]
    r.update(semantic=st.mean(sem), semantic_min=min(sem), structural=st.mean(stru), seqmatch=st.mean(sm),
             purpose_fidelity=st.mean(pf), fkgl=st.mean(fk), words=words, mean_tokens=st.mean(toks),
             hit_limit=sum(A[q]["hit_limit"] for q in QS),
             identical=sum(A[q]["text"] == CA[q]["text"] for q in QS),
             same_opening=sum(f20(A[q]["text"]) == f20(CA[q]["text"]) for q in QS),
             novel_words=st.mean(nov), lists=L, restate=R, summary=S, top_genre=topg,
             **{f"{k}_per1000": 1000*v/words for k, v in gc.items()},
             per_q={q: dict(sem=sem[j], stru=stru[j], pf=pf[j], tok=toks[j]) for j, q in enumerate(QS)})
    out[n] = r
json.dump(out, open(OUT, "w"), indent=1)
for n, r in out.items():
    print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ("per_q", "metrics")})
