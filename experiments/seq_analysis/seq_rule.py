# For each imperfect sequence window: did the answer restate the right rule (start, m, c)? Run from AttentionMatching root.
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
print(f"{'cell':34s} {'step':5s} {'imperf':>6s} | rule right | rule wrong | no rule | follows own rule")
for f in sorted(glob.glob("results/seq*/contin_seq8k/*/mode*/*.json")):
    p = f.split("/"); cell = f"{p[1]} {p[3]} {'CoT' if 'rebuild' in p[4] else 'noCoT'}"
    g = {}
    for a in json.load(open(f))["results"]:
        for q in a["qa_results"]["results_per_question"]:
            m = meta[q["question_id"]]
            if m["kind"] != "seq": continue
            t = q["model_answer_text"]; s, pf = seq_score(t, m["seq"])
            if pf: continue
            r = rule(t); gold = (m["seq"][0], m["m"], m["c"])
            k = "none" if r is None else ("right" if r == gold else "wrong")
            own = False
            if r:
                x, seq = r[0], []
                for _ in range(20): seq.append(x); x = (x * r[1] + r[2]) % m["mod"]
                own = numbers(t)[:20] == seq
            g.setdefault(m["step"], []).append((k, own))
    for st in ("add2", "mul2"):
        v = g.get(st, [])
        if not v: continue
        c = lambda k: sum(x[0] == k for x in v)
        print(f"{cell:34s} {st:5s} {len(v):6d} | {c('right'):10d} | {c('wrong'):10d} | {c('none'):7d} | {sum(x[1] for x in v):6d}")
