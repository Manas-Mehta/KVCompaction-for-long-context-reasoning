# Fixable paragraphs (rule kept by PPL, no-CoT answer wrong): what did the CoT do?
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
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
for cell in ("seq_R/contin_seq8k/16x", "seq_KVZ/contin_seq8k/16x", "seq14b_KVZ/contin_seq8k/16x"):
    A = load(glob.glob(f"results/{cell}/mode*immediate*/*.json")[0]); B = load(glob.glob(f"results/{cell}/mode*rebuild*/*.json")[0])
    c = {}; n = 0
    for k, q in A.items():
        m = meta[k]; gold = (m["seq"][0], m["m"], m["c"]); gp = q["gold_perplexity"]
        if not all(gp["am_gold_rank"][i] == 1 for i in split(gp)) or seq_score(q["model_answer_text"], m["seq"])[1]: continue
        n += 1
        r = B[k].get("reasoning_text") or ""; ans = B[k]["model_answer_text"]
        rr = rule(r); stated = "right" if rr == gold else ("wrong" if rr else "none")
        comp = len(ARITH.findall(r)) >= 5
        fixed = seq_score(ans, m["seq"])[1]
        key = (stated, "computed" if comp else "listed"); c.setdefault(key, [0, 0]); c[key][0] += 1; c[key][1] += fixed
    print(f"\n{cell.split('/')[0]} 16x: {n} fixable (rule kept, no-CoT answer wrong). CoT:")
    for (st, cp), (t, f) in sorted(c.items()): print(f"  rule stated {st:5s}, {cp:8s}: {t:3d}   fixed {f}")
