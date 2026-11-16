# Sequence windows in CoT cells: does the CoT contain the full gold sequence, and does the answer?
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta, RUN
meta = load_meta()
def cot_perfect(t, gold):
    for mt in RUN.finditer(t or ""):
        xs = [int(x) for x in re.findall(r"\d+", mt.group())]
        if any(xs[i:i + 20] == gold for i in range(len(xs) - 19)): return True
    return False
def cot_steps(t, gold):  # step-by-step lines "... = 34" / "last two digits = 34" — collect final values in order
    vals = [int(x) for x in re.findall(r"last (?:two|three) digits(?: are| is|:| =)?\s*(\d+)", t or "", re.I)]
    return vals[:19] == gold[1:] if len(vals) >= 19 else False
print(f"{'cell':26s} {'step':5s} {'n':>3s} {'ans perfect':>11s} {'CoT has seq':>11s} {'CoT right, ans wrong':>20s} {'ans right, CoT not':>18s}")
for f in sorted(glob.glob("results/seq*/contin_seq8k/*/mode*rebuild*/*.json")):
    p = f.split("/"); cell = f"{p[1]} {p[3]}"
    g = {}
    for a in json.load(open(f))["results"]:
        for q in a["qa_results"]["results_per_question"]:
            m = meta[q["question_id"]]
            if m["kind"] != "seq": continue
            _, pf = seq_score(q["model_answer_text"], m["seq"])
            r = q.get("reasoning_text") or ""
            cp = cot_perfect(r, m["seq"]) or cot_steps(r, m["seq"])
            g.setdefault(m["step"], []).append((pf, cp))
    for st in ("add2", "mul2"):
        v = g[st]
        print(f"{cell:26s} {st:5s} {len(v):3d} {sum(a for a, _ in v):11d} {sum(c for _, c in v):11d} {sum(c and not a for a, c in v):20d} {sum(a and not c for a, c in v):18d}")
