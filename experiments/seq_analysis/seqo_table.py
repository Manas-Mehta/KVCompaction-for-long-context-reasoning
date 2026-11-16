# Per-cell scores for contin_seqonly8k and the contin_seq8k reb2 reruns (run from the AttentionMatching root on torch).
import glob, json, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
meta = load_meta()
print(f"{'cell':40s} {'add':>12s} {'multiply':>12s}   CoT tok (add/mul)  capped")
for f in sorted(glob.glob("results/seqo*/contin_seqonly8k*/*/mode*/*.json")) + sorted(glob.glob("results/seq_*/contin_seq8k/16x/mode*rebuildrule2*/*.json")):
    p = f.split("/")
    task = "no doc" if p[2].endswith("_noctx") else ""
    mode = p[4].replace("mode", "").replace("_reason", "").replace("immediate", "no CoT").replace("rebuildrule2", "CoT2").replace("rebuildrule", "CoT")
    cell = f"{p[1]:12s} {p[3]:4s} {task:6s} {mode}"
    g = {}
    for a in json.load(open(f))["results"]:
        for q in a["qa_results"]["results_per_question"]:
            m = meta[q["question_id"]]
            if m["kind"] != "seq": continue
            s, pf = seq_score(q["model_answer_text"], m["seq"])
            g.setdefault(m["step"], []).append((s, pf, q.get("reasoning_tokens") or 0, bool(q.get("hit_ceiling"))))
    row = "".join(f" {sum(x[0] for x in g[k]) / len(g[k]):5.2f} ({sum(x[1] for x in g[k]):3d})" for k in ("add2", "mul2") if k in g)
    tok = "/".join(f"{sum(x[2] for x in g[k]) / len(g[k]):.0f}" for k in ("add2", "mul2") if k in g)
    cap = sum(x[3] for k in g for x in g[k])
    print(f"{cell:40s}{row}   {tok:>10s}  {cap}")
