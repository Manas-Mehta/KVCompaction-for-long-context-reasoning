# Sequences-only AM-R 32x, CoT 3 (partial run): windows whose CoT holds all 20 gold numbers in order but whose answer is not perfect.
# Run from the AttentionMatching root.
import glob, json, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta, numbers
meta = load_meta()
ARITH = re.compile(r"\d+\s*[×x*]\s*\d+\s*\)?\s*\+\s*\d+\s*=\s*\d+|\d+\s*\+\s*\d+\s*=\s*\d+")
def in_order(nums, gold):
    i = 0
    for x in nums:
        if i < len(gold) and x == gold[i]: i += 1
    return i == len(gold)
base = "results/seqo_R/contin_seqonly8k/32x/moderebuildrule3_reason"
N = {q["question_id"]: q for a in json.load(open(glob.glob(base + "/*.partial")[0]))["results"] for q in a["qa_results"]["results_per_question"]}
n = 0
for k, q in N.items():
    m = meta[k]; r = q.get("reasoning_text") or ""; a = q["model_answer_text"]
    if len(ARITH.findall(r)) < 5 or not in_order([int(x) for x in re.findall(r"\d+", r)], m["seq"]): continue
    if seq_score(a, m["seq"])[1]: continue
    n += 1
    if n > 4: continue
    print(f"\n### {k} cap={q.get('hit_ceiling')} gold={m['seq']}")
    print("COT TAIL:", r[-500:].replace("\n", " | "))
    print("ANSWER:", a[:400])
