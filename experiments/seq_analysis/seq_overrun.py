# Sequences-only 32x, CoT 3 (partial run): does the CoT contain the gold list, did it hit the ceiling, is the answer perfect.
# Run from the AttentionMatching root.
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
from collections import Counter
meta = load_meta()
ARITH = re.compile(r"\d+\s*[×x*]\s*\d+\s*\)?\s*\+\s*\d+\s*=\s*\d+|\d+\s*\+\s*\d+\s*=\s*\d+")
def in_order(nums, gold):   # gold appears as a subsequence of the trace's numbers
    i = 0
    for x in nums:
        if i < len(gold) and x == gold[i]: i += 1
    return i == len(gold)
for d in ("seqo_R", "seqo_KVZ"):
    base = f"results/{d}/contin_seqonly8k/32x/moderebuildrule3_reason"
    N = {q["question_id"]: q for a in json.load(open(glob.glob(base + "/*.partial")[0]))["results"] for q in a["qa_results"]["results_per_question"]}
    c = Counter()
    for k, q in N.items():
        m = meta[k]; r = q.get("reasoning_text") or ""
        if len(ARITH.findall(r)) < 5: continue
        nums = [int(x) for x in re.findall(r"\d+", r)]
        good = in_order(nums, m["seq"])
        pf = seq_score(q["model_answer_text"], m["seq"])[1]
        cap = bool(q.get("hit_ceiling"))
        wrote_final = "Finally" in r or r.count(", ") > 15
        c[("CoT has all 20 right" if good else "CoT wrong", "hit ceiling" if cap else "stopped", "answer perfect" if pf else "answer wrong")] += 1
    print(d, len(N), "windows")
    for k, v in sorted(c.items()): print("  ", k, v)
