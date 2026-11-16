# Sequences-only AM-R 32x, CoT 3 (partial run): computed-but-wrong traces: were the rule's numbers in the notes, did it hit the ceiling.
# Run from the AttentionMatching root.
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
from collections import Counter
meta = load_meta()
ARITH = re.compile(r"\d+\s*[×x*]\s*\d+\s*\)?\s*\+\s*\d+\s*=\s*\d+|\d+\s*\+\s*\d+\s*=\s*\d+")
base = "results/seqo_R/contin_seqonly8k/32x"
N = {q["question_id"]: q for a in json.load(open(glob.glob(base + "/moderebuildrule3_reason/*.partial")[0]))["results"] for q in a["qa_results"]["results_per_question"]}
c = Counter(); ex = []
for k, q in N.items():
    m = meta[k]; r = q.get("reasoning_text") or ""; a = q["model_answer_text"]
    if len(ARITH.findall(r)) < 5 or seq_score(a, m["seq"])[1]: continue
    head = r[:600]
    rule_ok = str(m["seq"][0]) in head and (m["m"] == 1 or str(m["m"]) in head) and str(m["c"]) in head
    c[("rule numbers in notes" if rule_ok else "rule numbers missing", "hit ceiling" if q.get("hit_ceiling") else "finished")] += 1
    if len(ex) < 3: ex.append((m["seq"][:6], m["m"], m["c"], r[:900], a[:200]))
print("computed but not perfect:", dict(c))
for e in ex: print("\nGOLD", e[0], "m", e[1], "c", e[2]); print("COT:", e[3]); print("ANS:", e[4])
