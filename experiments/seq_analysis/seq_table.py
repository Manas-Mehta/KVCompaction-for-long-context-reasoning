# Per-cell scores for contin_seq8k results (run from the AttentionMatching root on torch).
import glob, json, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta

meta = load_meta()
print(f"{'cell':36s} {'text':>12s} {'add':>12s} {'multiply':>12s}   CoT tok (text/add/mul)")
for f in sorted(glob.glob("results/seq*/contin_seq8k*/*/mode*/*.json")):
    p = f.split("/")
    task = "no doc" if p[2].endswith("_noctx") else ""
    mode = p[4].replace("mode", "").replace("_reason", "").replace("immediate", "no CoT").replace("rebuildrule", "CoT")
    cell = f"{p[1]:12s} {p[3]:4s} {task:6s} {mode}"
    g = {}
    for a in json.load(open(f))["results"]:
        for q in a["qa_results"]["results_per_question"]:
            m = meta[q["question_id"]]
            if m["kind"] == "seq":
                s, pf = seq_score(q["model_answer_text"], m["seq"]); k = m["step"]
            else:
                s = q.get("ruler_score") or 0; pf = s >= .99; k = "text"
            g.setdefault(k, []).append((s, pf, q.get("reasoning_tokens") or 0))
    row = "".join(f" {sum(x[0] for x in g[k]) / len(g[k]):5.2f} ({sum(x[1] for x in g[k]):3d})" for k in ("text", "add2", "mul2"))
    tok = "/".join(f"{sum(x[2] for x in g[k]) / len(g[k]):.0f}" for k in ("text", "add2", "mul2"))
    print(f"{cell:36s}{row}   {tok}")
