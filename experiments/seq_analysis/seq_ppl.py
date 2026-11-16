# Rule survival from gold perplexity (teacher-forced, compressed cache): the rule's digits (start, m, c) come
# before the list in the gold text, so predicting them needs memory only. rule kept = every rule digit token is
# the model's top-1 choice. Cross-tab with the no-CoT answer and, where it exists, the CoT answer.
import glob, json, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
meta = load_meta()
def split(gp):
    toks = gp["gold_token_strings"]; pos = 0; rule, lst = [], []
    colon = "".join(toks).find(":")
    for i, t in enumerate(toks):
        if any(ch.isdigit() for ch in t):
            (rule if pos < colon else lst).append(i)
        pos += len(t)
    return rule, lst
def load(f):
    return {q["question_id"]: q for a in json.load(open(f))["results"] for q in a["qa_results"]["results_per_question"] if meta[q["question_id"]]["kind"] == "seq"}
print(f"{'cell':16s} | rule kept (PPL)  floor  | rule kept & answer wrong (= CoT can fix) | rule lost & answer wrong | CoT fixed of fixable | CoT broke of perfect")
for d in sorted(glob.glob("results/seq*/contin_seq8k/*")):
    imm = glob.glob(d + "/mode*immediate*/*.json"); reb = glob.glob(d + "/mode*rebuild*/*.json")
    if not imm: continue
    A = load(imm[0]); B = load(reb[0]) if reb else None
    if "gold_perplexity" not in next(iter(A.values())): continue
    kept = floor = fixable = lostwrong = fixed = perf = broke = 0
    for k, q in A.items():
        m = meta[k]; gp = q["gold_perplexity"]
        rule, lst = split(gp)
        assert len(rule) >= 2, (k, gp["gold_token_strings"][:30])
        rk = all(gp["am_gold_rank"][i] == 1 for i in rule)
        fk = all(gp["none_gold_rank"][i] == 1 for i in rule)
        pf = seq_score(q["model_answer_text"], m["seq"])[1]
        kept += rk; floor += fk
        if rk and not pf:
            fixable += 1
            if B: fixed += seq_score(B[k]["model_answer_text"], m["seq"])[1]
        if not rk and not pf: lostwrong += 1
        if pf:
            perf += 1
            if B: broke += not seq_score(B[k]["model_answer_text"], m["seq"])[1]
    p = d.split("/"); cell = f"{p[1]} {p[3]}"
    cot = f"{fixed:3d} / {fixable:<3d}           | {broke:3d} / {perf:<3d}" if B else "(no CoT run)"
    print(f"{cell:16s} | {kept:4d} / 150       {floor:3d}   | {fixable:4d}{'':37s}| {lostwrong:4d}{'':21s}| {cot}")
