# Show CoT + answer for imperfect mul2 windows where the answer restated the right rule.
import glob, json, re, sys
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/seq_analysis")
from score_seq import seq_score, load_meta, numbers
ST = re.compile(r"(?:starts at|first is|Starting from)\s+(\d+)", re.I)
OP = re.compile(r"previous one (?:times (\d+), plus (\d+)|plus (\d+))", re.I)
def rule(t):
    s, o = ST.search(t or ""), OP.search(t or "")
    if not (s and o): return None
    m, c = (int(o.group(1)), int(o.group(2))) if o.group(1) else (1, int(o.group(3)))
    return int(s.group(1)), m, c
meta = load_meta()
f = glob.glob(sys.argv[1])[0]; n = 0
for a in json.load(open(f))["results"]:
    for q in a["qa_results"]["results_per_question"]:
        m = meta[q["question_id"]]
        if m["kind"] != "seq" or m["step"] != "mul2": continue
        t = q["model_answer_text"]; s, pf = seq_score(t, m["seq"])
        if pf or rule(t) != (m["seq"][0], m["m"], m["c"]): continue
        if n == 0: print("KEYS:", sorted(q.keys()))
        cot = next((q[k] for k in q if "reason" in k and isinstance(q[k], str)), "")
        print(f"==== score {s:.2f}  gold {m['seq']}\nANSWER: {t}\nCOT ({len(cot)} chars): {cot[-1500:]}\n")
        n += 1
        if n == 3: sys.exit()
