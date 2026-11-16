# CoT trace patterns for rebuildrule2 cells (seqonly 1x/floor, and the contin_seq8k 16x reruns if done).
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta, numbers
meta = load_meta()
ST = re.compile(r"(?:starts at|first is|Starting from|start(?:s|ing)? (?:with|at))\s+(\d+)", re.I)
OP = re.compile(r"previous one (?:times (\d+), plus (\d+)|plus (\d+))", re.I)
ARITH = re.compile(r"\d+\s*[×x*]\s*\d+\s*\)?\s*\+\s*\d+\s*=\s*\d+|\d+\s*\+\s*\d+\s*=\s*\d+")
def rule(t):
    s, o = ST.search(t or ""), OP.search(t or "")
    if not (s and o): return None
    m, c = (int(o.group(1)), int(o.group(2))) if o.group(1) else (1, int(o.group(3)))
    return int(s.group(1)), m, c
def split(gp):
    toks = gp["gold_token_strings"]; pos = 0; r = []
    colon = "".join(toks).find(":")
    for i, t in enumerate(toks):
        if any(ch.isdigit() for ch in t) and pos < colon: r.append(i)
        pos += len(t)
    return r
def load(f):
    return {q["question_id"]: q for a in json.load(open(f))["results"] for q in a["qa_results"]["results_per_question"] if meta[q["question_id"]]["kind"] == "seq"}
def report(name, B, A=None):
    n = len(B); c = {}; ex = []
    for k, q in B.items():
        m = meta[k]; gold = (m["seq"][0], m["m"], m["c"]); r = q.get("reasoning_text") or ""; ans = q["model_answer_text"]
        pf = seq_score(ans, m["seq"])[1]
        rr = rule(r); stated = "right" if rr == gold else ("wrong" if rr else "none")
        comp = len(ARITH.findall(r)) >= 5
        a_pf = seq_score(A[k]["model_answer_text"], m["seq"])[1] if A else None
        rk = all(A[k]["gold_perplexity"]["am_gold_rank"][i] == 1 for i in split(A[k]["gold_perplexity"])) if A and "gold_perplexity" in A[k] else None
        key = (stated, "computed" if comp else "listed")
        c.setdefault(key, [0, 0, 0, 0]); c[key][0] += 1; c[key][1] += pf
        if A: c[key][2] += (pf and not a_pf); c[key][3] += (a_pf and not pf)
        if A and rk and not a_pf and not pf and len(ex) < 2: ex.append((m["seq"], gold, r[-900:], ans[:250]))
    tot_pf = sum(v[1] for v in c.values())
    print(f"\n== {name}: {n} seq windows, CoT perfect {tot_pf}" + (f", no-CoT perfect {sum(seq_score(A[k]['model_answer_text'], meta[k]['seq'])[1] for k in B)}" if A else ""))
    print(f"   {'rule stated':12s} {'CoT':9s} {'n':>4s} {'perfect':>7s}" + ("  fixed  broke" if A else ""))
    for (st, cp), v in sorted(c.items()):
        print(f"   {st:12s} {cp:9s} {v[0]:4d} {v[1]:7d}" + (f"  {v[2]:5d}  {v[3]:5d}" if A else ""))
    if A:
        fix = [k for k in B if all(A[k]['gold_perplexity']['am_gold_rank'][i] == 1 for i in split(A[k]['gold_perplexity'])) and not seq_score(A[k]['model_answer_text'], meta[k]['seq'])[1]]
        print(f"   fixable (rule kept by PPL, no-CoT wrong): {len(fix)}; CoT2 fixed {sum(seq_score(B[k]['model_answer_text'], meta[k]['seq'])[1] for k in fix)}; "
              f"CoT2 computed on them {sum(len(ARITH.findall(B[k].get('reasoning_text') or '')) >= 5 for k in fix)}; stated right rule {sum(rule(B[k].get('reasoning_text') or '') == (meta[k]['seq'][0], meta[k]['m'], meta[k]['c']) for k in fix)}")
    for g, gr, r, a in ex: print(f"\n   --- example (rule kept by PPL, still wrong). gold rule {gr}\n   COT tail: {r}\n   ANSWER: {a}")
for name, pat in (("seqonly 1x 4B", "results/seqo_1x/contin_seqonly8k/1x/mode*rebuildrule2*/*.json"), ("seqonly 1x 14B", "results/seqo14b_1x/contin_seqonly8k/1x/mode*rebuildrule2*/*.json"), ("seqonly no-doc 4B", "results/seqo_1x/contin_seqonly8k_noctx/1x/mode*rebuildrule2*/*.json")):
    f = glob.glob(pat)
    if f: report(name, load(f[0]))
for name, d in (("OLD DATA AM-R 16x, new prompt", "seq_R"), ("OLD DATA KVZ-R 16x, new prompt", "seq_KVZ")):
    f = glob.glob(f"results/{d}/contin_seq8k/16x/mode*rebuildrule2*/*.json")
    if f: report(name, load(f[0]), load(glob.glob(f"results/{d}/contin_seq8k/16x/mode*immediate*/*.json")[0]))
    else: print(f"\n== {name}: not finished")
