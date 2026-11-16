# Paired no-CoT vs CoT per cell, sequence windows: flips in "perfect" and doc-level paired bootstrap (N=10000) on mean score.
import glob, json, random, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
meta = load_meta()
def load(f):
    out = {}
    for a in json.load(open(f))["results"]:
        for q in a["qa_results"]["results_per_question"]:
            m = meta[q["question_id"]]
            if m["kind"] != "seq": continue
            s, pf = seq_score(q["model_answer_text"], m["seq"])
            out[q["question_id"]] = (m["step"], q["doc_index"], s, pf)
    return out
print(f"{'cell':16s} {'step':5s} {'perfect':>9s} {'gained':>6s} {'lost':>5s} {'score':>11s} {'diff':>6s} {'95% CI':>15s} {'p':>6s}")
for d in sorted(glob.glob("results/seq_*/contin_seq8k/*")):
    imm = glob.glob(d + "/mode*immediate*/*.json"); reb = glob.glob(d + "/mode*rebuild*/*.json")
    if not imm or not reb or d.split("/")[-1] == "1x": continue
    A, B = load(imm[0]), load(reb[0])
    for st in ("add2", "mul2", "both"):
        ids = [k for k in A if k in B and (st == "both" or A[k][0] == st)]
        docs = sorted({A[k][1] for k in ids})
        by = {doc: [k for k in ids if A[k][1] == doc] for doc in docs}
        def diff(ds):
            ks = [k for doc in ds for k in by[doc]]
            return sum(B[k][2] - A[k][2] for k in ks) / len(ks)
        obs = diff(docs); rng = random.Random(0); bs = sorted(diff([rng.choice(docs) for _ in docs]) for _ in range(10000))
        p = 2 * min(sum(b <= 0 for b in bs), sum(b >= 0 for b in bs)) / 10000
        gain = sum(B[k][3] and not A[k][3] for k in ids); lost = sum(A[k][3] and not B[k][3] for k in ids)
        cell = f"{d.split('/')[1]} {d.split('/')[-1]}"
        print(f"{cell:16s} {st:5s} {sum(A[k][3] for k in ids):3d}->{sum(B[k][3] for k in ids):3d}  {gain:6d} {lost:5d}  {sum(A[k][2] for k in ids)/len(ids):.2f}->{sum(B[k][2] for k in ids)/len(ids):.2f} {obs:+.3f} [{bs[250]:+.3f},{bs[9749]:+.3f}] {min(p,1):.3f}")
