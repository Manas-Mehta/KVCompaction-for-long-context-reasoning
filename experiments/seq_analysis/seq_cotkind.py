# Imperfect sequence windows in CoT cells: did the CoT compute step by step, or just write numbers from memory?
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
meta = load_meta()
ST = re.compile(r"(?:starts at|first is|Starting from)\s+(\d+)", re.I)
OP = re.compile(r"previous one (?:times (\d+), plus (\d+)|plus (\d+))", re.I)
def rule(t):
    s, o = ST.search(t or ""), OP.search(t or "")
    if not (s and o): return None
    m, c = (int(o.group(1)), int(o.group(2))) if o.group(1) else (1, int(o.group(3)))
    return int(s.group(1)), m, c
for f in sorted(glob.glob("results/seq*/contin_seq8k/*/mode*rebuild*/*.json")):
    p = f.split("/")
    if p[3] not in ("8x", "16x"): continue
    g = {}
    for a in json.load(open(f))["results"]:
        for q in a["qa_results"]["results_per_question"]:
            m = meta[q["question_id"]]
            if m["kind"] != "seq": continue
            _, pf = seq_score(q["model_answer_text"], m["seq"])
            if pf: continue
            r = q.get("reasoning_text") or ""
            steps = len(re.findall(r"[×x*]\s*\d+\s*\)?\s*\+\s*\d+\s*=|\+\s*\d+\s*=|last (?:two|three) digits", r))
            right = rule(r) == (m["seq"][0], m["m"], m["c"]) or rule(q["model_answer_text"]) == (m["seq"][0], m["m"], m["c"])
            g.setdefault(m["step"], []).append((steps >= 10, right, q.get("hit_ceiling")))
    for st, v in g.items():
        print(f"{p[1]:11s} {p[3]:4s} {st}  imperfect {len(v):2d} | CoT computed {sum(x[0] for x in v):2d} | right rule somewhere {sum(x[1] for x in v):2d} | right rule but no computing {sum(x[1] and not x[0] for x in v):2d} | hit cap {sum(bool(x[2]) for x in v):2d}")
