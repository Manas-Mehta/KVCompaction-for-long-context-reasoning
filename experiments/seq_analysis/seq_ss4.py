# AM-SS 4x multiply with CoT: windows where the rule is known (restated right in CoT or answer) but the answer is not perfect — what did the CoT do?
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta, RUN
meta = load_meta()
ST = re.compile(r"(?:starts at|first is|Starting from)\s+(\d+)", re.I)
OP = re.compile(r"previous one (?:times (\d+), plus (\d+)|plus (\d+))", re.I)
def rule(t):
    s, o = ST.search(t or ""), OP.search(t or "")
    if not (s and o): return None
    m, c = (int(o.group(1)), int(o.group(2))) if o.group(1) else (1, int(o.group(3)))
    return int(s.group(1)), m, c
f = glob.glob(f"results/seq_SS/contin_seq8k/{sys.argv[1]}/mode*rebuild*/*.json")[0]
c = {"rule known, answer imperfect": 0, "CoT did arithmetic": 0, "CoT got all 20": 0, "CoT arithmetic slip": 0, "CoT just listed numbers": 0}
ex = []
for a in json.load(open(f))["results"]:
    for q in a["qa_results"]["results_per_question"]:
        m = meta[q["question_id"]]
        if m["kind"] != "seq" or m["step"] != sys.argv[2]: continue
        t, r = q["model_answer_text"], q.get("reasoning_text") or ""
        gold = (m["seq"][0], m["m"], m["c"])
        if seq_score(t, m["seq"])[1] or gold not in (rule(t), rule(r)): continue
        c["rule known, answer imperfect"] += 1
        steps = re.findall(r"(\d+)\s*[×x*]\s*(\d+)\s*\)?\s*\+\s*(\d+)\s*=\s*(\d+)", r)
        full = any(m["seq"] == [int(x) for x in re.findall(r"\d+", mt.group())][i:i+20] for mt in RUN.finditer(r) for i in range(max(1, len(re.findall(r"\d+", mt.group())) - 19)))
        if len(steps) >= 5:
            c["CoT did arithmetic"] += 1
            bad = [s for s in steps if int(s[0]) * int(s[1]) + int(s[2]) != int(s[3])]
            if bad: c["CoT arithmetic slip"] += 1
        else:
            c["CoT just listed numbers"] += 1
        if full: c["CoT got all 20"] += 1
        if len(ex) < 2 and len(steps) < 5: ex.append((m["seq"], r[-700:], t[:300]))
print(c)
for g, r, t in ex: print("\nGOLD", g, "\nCOT tail:", r, "\nANSWER:", t)
