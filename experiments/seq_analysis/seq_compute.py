# Per cell, sequence windows: (a) no-CoT state: perfect / rule kept but numbers wrong / rule lost;
# (b) CoT: on the windows no-CoT got wrong with the rule kept, how often did the CoT compute, and how often did it fix them.
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
meta = load_meta()
ST = re.compile(r"(?:starts at|first is|Starting from)\s+(\d+)", re.I)
OP = re.compile(r"previous one (?:times (\d+), plus (\d+)|plus (\d+))", re.I)
ARITH = re.compile(r"\d+\s*[×x*]\s*\d+\s*\)?\s*\+\s*\d+\s*=\s*\d+|\d+\s*\+\s*\d+\s*=\s*\d+")
def rule(t):
    s, o = ST.search(t or ""), OP.search(t or "")
    if not (s and o): return None
    m, c = (int(o.group(1)), int(o.group(2))) if o.group(1) else (1, int(o.group(3)))
    return int(s.group(1)), m, c
def load(f):
    return {q["question_id"]: q for a in json.load(open(f))["results"] for q in a["qa_results"]["results_per_question"] if meta[q["question_id"]]["kind"] == "seq"}
print(f"{'cell':18s} | no CoT, of 150 seq paragraphs: {'perfect':>7s} {'rule kept,':>10s} {'rule lost':>9s} | CoT on 'rule kept, nums wrong': {'computed':>8s} {'fixed':>5s} | CoT overall: {'computed':>8s} {'perfect when computed w/ right rule':>36s}")
print(f"{'':18s} | {'':31s} {'':7s} {'nums wrong':>10s}")
for d in sorted(glob.glob("results/seq*/contin_seq8k/*")):
    imm = glob.glob(d + "/mode*immediate*/*.json"); reb = glob.glob(d + "/mode*rebuild*/*.json")
    A = load(imm[0]); B = load(reb[0]) if reb else None
    perf = kept = lost = 0; tgt = comp_t = fix_t = 0; comp_all = 0; cr = cr_ok = 0
    for k, q in A.items():
        m = meta[k]; gold = (m["seq"][0], m["m"], m["c"])
        pf = seq_score(q["model_answer_text"], m["seq"])[1]
        rk = rule(q["model_answer_text"]) == gold
        state = "perf" if pf else ("kept" if rk else "lost")
        perf += state == "perf"; kept += state == "kept"; lost += state == "lost"
        if B:
            r = B[k].get("reasoning_text") or ""
            computed = len(ARITH.findall(r)) >= 5
            bpf = seq_score(B[k]["model_answer_text"], m["seq"])[1]
            comp_all += computed
            if computed and (rule(r) == gold or rule(B[k]["model_answer_text"]) == gold):
                cr += 1; cr_ok += bpf
            if state == "kept":
                tgt += 1; comp_t += computed; fix_t += bpf
    p = d.split("/"); cell = f"{p[1]} {p[3]}"
    cot = f"{comp_t:3d}/{tgt:<3d}  {fix_t:3d}  | {comp_all:4d}/150   {cr_ok:3d}/{cr:<3d}" if B else "(no CoT run)"
    print(f"{cell:18s} | {'':31s} {perf:7d} {kept:10d} {lost:9d} | {'':30s} {cot}")
