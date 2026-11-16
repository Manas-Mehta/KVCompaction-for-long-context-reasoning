"""Paired bootstrap (Greg's test) for document-reconstruction (contin*) cells. Standard library only.

    python experiments/sig_contin.py results          # runs the fixed comparison list below

Resamples documents (all windows of a document share one cache), N=10000. For "B beats A":
p = share of resamples where mean(B) - mean(A) <= 0 (ties count against B). Two metrics:
  words  per-window words-reproduced score (ruler_score), averaged per document
  kept   per-window gold log-perplexity under the compressed cache (lower = better); B beats A
         when its log-perplexity is lower. Only cells run with GOLDPPL=1 (immediate compressed).
"""
import glob
import json
import os
import random
import sys
from collections import defaultdict

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results"
N = 10000


def load(sub, task, ratio, cell):
    paths = glob.glob(os.path.join(ROOT, sub, task, ratio, cell, "*.json"))
    d = json.load(open(max(paths, key=os.path.getmtime)))
    words, lppl = defaultdict(list), defaultdict(list)
    for art in d["results"]:
        for r in art["qa_results"]["results_per_question"]:
            doc = r["question_id"].rsplit("_", 1)[0]
            words[doc].append(r.get("ruler_score") or 0.0)
            gp = r.get("gold_perplexity") or {}
            if gp.get("am_log_perplexity") is not None:
                lppl[doc].append(gp["am_log_perplexity"])
    return words, lppl


def boot(a, b, lower_better=False, seed=0):
    docs = sorted(set(a) & set(b))
    da = {k: sum(a[k]) / len(a[k]) for k in docs}
    db = {k: sum(b[k]) / len(b[k]) for k in docs}
    sign = -1 if lower_better else 1
    diff = sign * (sum(db.values()) - sum(da.values())) / len(docs)
    rng = random.Random(seed)
    cnt = 0
    for _ in range(N):
        s = [rng.choice(docs) for _ in docs]
        if sign * sum(db[k] - da[k] for k in s) <= 0:
            cnt += 1
    return len(docs), diff, cnt / N


C = {
    "1x_imm": ("contin_1x", "contin8k", "1x", "modeimmediate"),
    "1x_lon": ("contin_1x", "contin8k", "1x", "modelong_reason"),
}
for m, sub in (("R", "contin_R"), ("SS", "contin_SS"), ("KVZ", "contin_KVZ")):
    for r in ("16x", "64x"):
        C[f"{m}{r[:-1]}_imm"] = (sub, "contin8k", r, "modeimmediate")
        C[f"{m}{r[:-1]}_lon"] = (sub, "contin8k", r, "modelong_reason")
cache = {}


def get(k):
    if k not in cache:
        cache[k] = load(*C[k])
    return cache[k]


# (label, A, B, metric): claim is "B beats A"
TESTS = [
    ("thinking helps, full doc", "1x_imm", "1x_lon", "words"),
    ("thinking helps, AM-R 16x", "R16_imm", "R16_lon", "words"),
    ("thinking helps, AM-SS 16x", "SS16_imm", "SS16_lon", "words"),
    ("thinking helps, KVZ-R 16x", "KVZ16_imm", "KVZ16_lon", "words"),
    ("thinking helps, AM-R 64x", "R64_imm", "R64_lon", "words"),
    ("thinking helps, AM-SS 64x", "SS64_imm", "SS64_lon", "words"),
    ("AM-R > AM-SS, 16x imm", "SS16_imm", "R16_imm", "words"),
    ("KVZ-R > AM-SS, 16x imm", "SS16_imm", "KVZ16_imm", "words"),
    ("AM-R > KVZ-R, 16x imm", "KVZ16_imm", "R16_imm", "words"),
    ("AM-R > AM-SS, 16x long", "SS16_lon", "R16_lon", "words"),
    ("KVZ-R > AM-R, 16x long", "R16_lon", "KVZ16_lon", "words"),
    ("AM-R > AM-SS, 16x", "SS16_imm", "R16_imm", "kept"),
    ("KVZ-R > AM-R, 16x", "R16_imm", "KVZ16_imm", "kept"),
    ("KVZ-R > AM-SS, 16x", "SS16_imm", "KVZ16_imm", "kept"),
    ("AM-R > AM-SS, 64x", "SS64_imm", "R64_imm", "kept"),
    ("AM-R > KVZ-R, 64x", "KVZ64_imm", "R64_imm", "kept"),
    ("AM-SS > KVZ-R, 64x", "KVZ64_imm", "SS64_imm", "kept"),
]
print(f"{'claim (B beats A)':28s} {'metric':6s} {'docs':>4s} {'diff':>7s} {'p':>6s}  sig")
for label, a, b, metric in TESTS:
    i = 0 if metric == "words" else 1
    n, diff, p = boot(get(a)[i], get(b)[i], lower_better=(metric == "kept"))
    unit = "" if metric == "words" else " nats"
    print(f"{label:28s} {metric:6s} {n:4d} {diff:+7.3f} {p:6.4f}  {'YES' if p < 0.05 else 'no'}")
