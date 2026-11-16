# Why CoT loses sequences that no CoT got perfect (and why it gains): rule restated right? answer follows its own rule? hit the CoT cap?
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta, numbers
meta = load_meta()
ST = re.compile(r"(?:starts at|first is|Starting from)\s+(\d+)", re.I)
OP = re.compile(r"previous one (?:times (\d+), plus (\d+)|plus (\d+))", re.I)
def rule(t):
    s, o = ST.search(t or ""), OP.search(t or "")
    if not (s and o): return None
    m, c = (int(o.group(1)), int(o.group(2))) if o.group(1) else (1, int(o.group(3)))
    return int(s.group(1)), m, c
def load(f):
    return {q["question_id"]: q for a in json.load(open(f))["results"] for q in a["qa_results"]["results_per_question"] if meta[q["question_id"]]["kind"] == "seq"}
for cell in ("seq_KVZ/contin_seq8k/16x", "seq_SS/contin_seq8k/16x", "seq_R/contin_seq8k/16x", "seq_SS/contin_seq8k/8x"):
    A = load(glob.glob(f"results/{cell}/mode*immediate*/*.json")[0]); B = load(glob.glob(f"results/{cell}/mode*rebuild*/*.json")[0])
    lost = {"rule wrong": 0, "rule right, numbers off-rule": 0, "rule right, follows rule": 0, "no rule": 0, "hit cap": 0}
    for k in A:
        m = meta[k]; gold = (m["seq"][0], m["m"], m["c"])
        a_pf = seq_score(A[k]["model_answer_text"], m["seq"])[1]; b_pf = seq_score(B[k]["model_answer_text"], m["seq"])[1]
        if not (a_pf and not b_pf): continue
        t = B[k]["model_answer_text"]; r = rule(t)
        if B[k].get("hit_ceiling"): lost["hit cap"] += 1
        if r is None: lost["no rule"] += 1
        elif r != gold: lost["rule wrong"] += 1
        else:
            x, s = r[0], []
            for _ in range(20): s.append(x); x = (x * r[1] + r[2]) % m["mod"]
            lost["rule right, follows rule" if numbers(t)[:20] == s else "rule right, numbers off-rule"] += 1
    print(cell.split("/")[0], cell.split("/")[-1], "LOST by CoT:", lost)
