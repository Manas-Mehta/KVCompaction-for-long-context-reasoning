# CoT 3 (partial run) vs CoT 2 vs no CoT on the same finished documents, 4B 32x sequences only.
import glob, json, re, statistics, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
meta = load_meta()
ARITH = re.compile(r"\d+\s*[×x*]\s*\d+\s*\)?\s*\+\s*\d+\s*=\s*\d+|\d+\s*\+\s*\d+\s*=\s*\d+")
def rule_idx(gp):
    toks = gp["gold_token_strings"]; colon = "".join(toks).find(":"); pos = 0; r = []
    for i, t in enumerate(toks):
        if any(ch.isdigit() for ch in t) and pos < colon: r.append(i)
        pos += len(t)
    return r
def load(f):
    return {q["question_id"]: q for a in json.load(open(f))["results"] for q in a["qa_results"]["results_per_question"]}
for lab, d in (("AM-R 32x", "seqo_R"), ("KVZ-R 32x", "seqo_KVZ")):
    base = f"results/{d}/contin_seqonly8k/32x"
    A = load(glob.glob(base + "/modeimmediate/*.json")[0]); B = load(glob.glob(base + "/moderebuildrule2_reason/*.json")[0])
    f3 = glob.glob(base + "/moderebuildrule3_reason/*.json") or glob.glob(base + "/moderebuildrule3_reason/*.partial")
    N = load(f3[0]); ks = sorted(N)
    pf = lambda X, k: seq_score(X[k]["model_answer_text"], meta[k]["seq"])[1]
    sc = lambda X, k: seq_score(X[k]["model_answer_text"], meta[k]["seq"])[0]
    comp = lambda X, k: len(ARITH.findall(X[k].get("reasoning_text") or "")) >= 5
    kept = {k: all(A[k]["gold_perplexity"]["am_gold_rank"][i] == 1 for i in rule_idx(A[k]["gold_perplexity"])) for k in ks}
    fx = [k for k in ks if kept[k] and not pf(A, k)]
    print(f"\n== {lab}: {len(ks)} windows ({len(ks)//20} documents done{'' if f3[0].endswith('.json') else ', partial'})")
    print(f"   {'':28s} {'no CoT':>8s} {'CoT 2':>8s} {'CoT 3':>8s}")
    for name, fn in (("mean score", lambda X: f"{sum(sc(X, k) for k in ks)/len(ks):.2f}"),
                     ("perfect", lambda X: f"{sum(pf(X, k) for k in ks)}"),
                     ("CoT computed", lambda X: "" if X is A else f"{sum(comp(X, k) for k in ks)}"),
                     (f"fixable ({len(fx)}): fixed", lambda X: "" if X is A else f"{sum(pf(X, k) for k in fx)}"),
                     ("fixable: CoT computed", lambda X: "" if X is A else f"{sum(comp(X, k) for k in fx)}"),
                     ("broken (no-CoT perfect)", lambda X: "" if X is A else f"{sum(pf(A, k) and not pf(X, k) for k in ks)}"),
                     ("median CoT tokens", lambda X: "" if X is A else f"{statistics.median(int(X[k].get('reasoning_tokens') or 0) for k in ks):.0f}"),
                     ("hit ceiling", lambda X: "" if X is A else f"{sum(bool(X[k].get('hit_ceiling')) for k in ks)}")):
        print(f"   {name:28s} {fn(A):>8s} {fn(B):>8s} {fn(N):>8s}")
