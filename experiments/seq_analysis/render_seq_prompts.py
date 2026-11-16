# Render the exact prompts of contin_seq8k with the pipeline's own functions (run on torch login node).
import json, os, sys
R = "/scratch/mm14444/AttentionMatching/official"
sys.path.insert(0, R); os.chdir(R)
from transformers import AutoTokenizer
from evaluation import qa_evaluator as Q
from evaluation.utils import format_context, format_question
from evaluation.datasets import load_mixed_data

M = "Qwen/Qwen3-4B-Instruct-2507"
tok = AutoTokenizer.from_pretrained(M)
data, floor = load_mixed_data("contin_seq8k"), load_mixed_data("contin_seq8k_noctx")
raw = [json.loads(l) for l in open("data/contin/contin_seq8k.jsonl")]
D = 3
meta = {q["qid"]: q for q in raw[D]["questions"]}
qs = data[D]["questions"]
tq = next(q for q in qs if meta[q["question_unique_id"]]["kind"] == "text")
sq = next(q for q in qs if meta[q["question_unique_id"]].get("step") == "mul2")
out = []
P = out.append
art = data[D]["article"]
P("#### DOCUMENT IN THE CACHE (format_context; article cut to 300 chars here)\n" +
  format_context(tok, art[:300] + " [... ~8k tokens ...]", model_name=M))
P("#### FLOOR: document replaced by\n" + format_context(tok, floor[D]["article"], model_name=M))
for q, name in ((tq, "TEXT window"), (sq, "SEQUENCE window (mul2)")):
    m = meta[q["question_unique_id"]]
    for mode in ("immediate", "rebuildrule"):
        os.environ.update(AM_COT_PROMPT=mode, AM_COT_MODE="reason", AM_COT_CEILING="3072")
        plan = Q._cot_plan(q)
        qc = q["question"] + Q._question_instruction(plan, q)
        fq = format_question(tok, qc, options=None, model_name=M, enable_thinking=False,
                             answer_prefix=q.get("answer_prefix", ""))
        if not plan.has_turn:
            P(f"#### {name} | no CoT | the one prompt after the document (model writes the answer)\n"
              + fq + q["forced_answer_suffix"])
        else:
            P(f"#### {name} | CoT | stage 1 prompt (model writes its CoT, cap {plan.stage1_cap})\n" + fq)
            P(f"#### {name} | CoT | stage 2 prompt (model writes the answer)\n" +
              Q._force_answer_prompt(tok, qc, "<<THE MODEL'S CoT FROM STAGE 1>>", M, q["forced_answer_suffix"],
                                     q.get("answer_format")))
    P(f"#### {name} | GOLD (the scored rest)\n" + q["ruler_outputs"][0] +
      (f"\n  gold numbers: {m['seq']}  rule: x{m['m']} + {m['c']} mod {m['mod']}" if m["kind"] == "seq" else ""))
print("\n\n".join(out))
