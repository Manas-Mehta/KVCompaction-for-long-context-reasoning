# Claim 1: rule survives (PPL, rule digits top-1) more under AM-R than KVZ-R.
# Claim 2: when the rule survives and no-CoT is wrong, CoT fixes it only when it computes (vs copies a list).
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
meta = load_meta()
ST = re.compile(r"(?:starts at|first is|Starting from|start(?:s|ing)? (?:with|at))\s+(\d+)", re.I)
OP = re.compile(r"previous \w+,? (?:times (\d+),? plus (\d+)|plus (\d+))", re.I)
ARITH = re.compile(r"\d+\s*[×x*]\s*\d+\s*\)?\s*\+\s*\d+\s*=\s*\d+|\d+\s*\+\s*\d+\s*=\s*\d+")
def rule(t):
    s, o = ST.search(t or ""), OP.search(t or "")
    if not (s and o): return None
    m, c = (int(o.group(1)), int(o.group(2))) if o.group(1) else (1, int(o.group(3)))
    return int(s.group(1)), m, c
def rule_idx(gp):
    toks = gp["gold_token_strings"]; colon = "".join(toks).find(":"); pos = 0; r = []
    for i, t in enumerate(toks):
        if any(ch.isdigit() for ch in t) and pos < colon: r.append(i)
        pos += len(t)
    return r
def load(pat):
    f = glob.glob(pat)
    if not f: return None
    return {q["question_id"]: q for a in json.load(open(f[0]))["results"] for q in a["qa_results"]["results_per_question"] if meta[q["question_id"]]["kind"] == "seq"}
pf = lambda q, k: seq_score(q["model_answer_text"], meta[k]["seq"])[1]
CELLS = [(f"{lab} {r}x", f"results/{d}/{task}/{r}x") for task, pre in (("contin_seqonly8k", "seqo"),) for lab, d in
         (("4B AM-R", "seqo_R"), ("4B KVZ-R", "seqo_KVZ"), ("14B KVZ-R", "seqo14b_KVZ")) for r in (2, 4, 8, 16, 32)]
CELLS += [(f"OLD 4B AM-R 16x", "results/seq_R/contin_seq8k/16x"), (f"OLD 4B KVZ-R 16x", "results/seq_KVZ/contin_seq8k/16x"),
          (f"OLD 14B KVZ-R 16x", "results/seq14b_KVZ/contin_seq8k/16x")]
print("CLAIM 1  cell | n | rule kept | no-CoT perfect | rule kept & no-CoT wrong | rule lost & no-CoT wrong | rule lost & no-CoT perfect")
rows2 = []
for name, d in CELLS:
    A = load(d + "/mode*immediate*/*.json")
    if not A or "gold_perplexity" not in next(iter(A.values())): continue
    Bs = [(v, load(d + f"/mode*{v}_*/*.json")) for v in ("rebuildrule2", "rebuildrule3")]
    kept = {k: all(q["gold_perplexity"]["am_gold_rank"][i] == 1 for i in rule_idx(q["gold_perplexity"])) for k, q in A.items()}
    P = {k: pf(q, k) for k, q in A.items()}
    n = len(A)
    print(f"  {name:18s} {n:4d} {sum(kept.values()):5d} {sum(P.values()):5d} {sum(kept[k] and not P[k] for k in A):5d} {sum(not kept[k] and not P[k] for k in A):5d} {sum(not kept[k] and P[k] for k in A):5d}")
    rows2 += [(f"{name} {v[-1:]=='2' and 'old' or 'NEW'}-prompt", A, B, kept, P) for v, B in Bs if B]
print("\nCLAIM 2  (old-prompt = rebuildrule2, NEW-prompt = rebuildrule3)")
print("  cell | group | n | CoT stated right rule | CoT computed | fixed | fixed when computed | fixed when listed")
for name, A, B, kept, P in rows2:
    for g, ks in (("rule kept, no-CoT wrong", [k for k in A if kept[k] and not P[k]]),
                  ("rule lost, no-CoT wrong", [k for k in A if not kept[k] and not P[k]]),
                  ("no-CoT perfect", [k for k in A if P[k]])):
        comp = [k for k in ks if len(ARITH.findall(B[k].get("reasoning_text") or "")) >= 5]
        lst = [k for k in ks if k not in comp]
        right = sum(rule(B[k].get("reasoning_text")) == (meta[k]["seq"][0], meta[k]["m"], meta[k]["c"]) for k in ks)
        ok = lambda L: sum(pf(B[k], k) for k in L)
        print(f"  {name:30s} {g:24s} {len(ks):4d} {right:4d} {len(comp):4d} {ok(ks):4d}   {ok(comp):3d}/{len(comp):<3d}  {ok(lst):3d}/{len(lst):<3d}")
