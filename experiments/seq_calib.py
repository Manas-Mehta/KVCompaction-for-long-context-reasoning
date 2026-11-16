"""Step-difficulty calibration for the sequence paragraphs (2026-11-11).

No document, no compression: the model is GIVEN the rule and writes the first 20 numbers, with and without
CoT, greedy. Picks the hardest step that CoT still does almost perfectly before the dataset is built.

    python experiments/seq_calib.py --dry                     # generate + self-check scoring, no model
    python experiments/seq_calib.py --model Qwen/Qwen3-4B-Instruct-2507 --out results/seq_calib

Steps (each sequence draws its own numbers):
  add2   previous + a, last two digits              a 3..9
  mul2   previous x m + c, last two digits          m 3..9, c 1..9
  mul3   previous x m + c, last three digits        m 3..9, c 1..19
  big3   previous x m + c, last three digits        m 13..47, c 1..29
Score per sequence: longest common subsequence of the number lists / 20, perfect = all 20 in order,
step accuracy = share of the model's consecutive pairs where next == rule(previous).
"""
import argparse
import json
import os
import random
import re

L = 20
STEPS = {
    "add2": dict(mod=100, m=(1, 1), c=(3, 9)),
    "mul2": dict(mod=100, m=(3, 9), c=(1, 9)),
    "mul3": dict(mod=1000, m=(3, 9), c=(1, 19)),
    "big3": dict(mod=1000, m=(13, 47), c=(1, 29)),
}


def make(step, rng):
    p = STEPS[step]
    while True:
        m, c = rng.randint(*p["m"]), rng.randint(*p["c"])
        if step == "big3" and m % 10 == 0:
            continue
        x = rng.randrange(10 if p["mod"] == 100 else 100, p["mod"])
        seq = [x]
        for _ in range(L - 1):
            seq.append((seq[-1] * m + c) % p["mod"])
        if len(set(seq)) == L:   # no repeats inside the 20 numbers
            return dict(step=step, m=m, c=c, mod=p["mod"], seq=seq)


def rule_text(s):
    keep = "two" if s["mod"] == 100 else "three"
    op = f"plus {s['c']}" if s["m"] == 1 else f"times {s['m']}, plus {s['c']}"
    return (f"A sequence of numbers starts at {s['seq'][0]}. Each number after that is the previous one {op}, "
            f"keeping only the last {keep} digits.")


def prompt(s, cot):
    q = rule_text(s) + f"\nWrite the first {L} numbers of the sequence, starting with {s['seq'][0]}."
    if cot:
        return q + ("\nWork out each number step by step. Then, on a final line starting with \"Answer:\", "
                    f"write the {L} numbers separated by commas.")
    return q + f"\nReply with only the {L} numbers, separated by commas, and nothing else."


def parse(text, cot):
    if cot:
        i = text.rfind("Answer:")
        if i < 0:
            return None
        text = text[i + len("Answer:"):]
    return [int(x) for x in re.findall(r"\d+", text)]


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def score(s, pred):
    if pred is None:
        return dict(score=0.0, perfect=False, step_acc=None, no_answer=True)
    p = pred[:L + 5]
    f = lambda x: (x * s["m"] + s["c"]) % s["mod"]
    pairs = list(zip(p[:L], p[1:L]))
    return dict(score=lcs(p, s["seq"]) / L, perfect=p[:L] == s["seq"],
                step_acc=(sum(f(a) == b for a, b in pairs) / len(pairs)) if pairs else 0.0, no_answer=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--out", default="results/seq_calib")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    rng = random.Random(0)
    items = [make(st, rng) for st in STEPS for _ in range(a.n)]

    if a.dry:
        for st in STEPS:
            s = next(x for x in items if x["step"] == st)
            print(f"--- {st}: {rule_text(s)}\n    {s['seq']}")
        s = items[-1]
        good = ", ".join(map(str, s["seq"]))
        skip = ", ".join(map(str, s["seq"][:5] + s["seq"][6:]))
        slip = s["seq"][:5] + [(s["seq"][5] + 1) % s["mod"]]
        for _ in range(L - 6):
            slip.append((slip[-1] * s["m"] + s["c"]) % s["mod"])
        for name, txt, cot in (("exact", good, False), ("one skipped", skip, False),
                               ("cot slip at #6", "work...\nAnswer: " + ", ".join(map(str, slip)), True),
                               ("cot no answer line", "work only", True)):
            print(f"{name:20s}", score(s, parse(txt, cot)))
        return

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    llm = LLM(a.model, max_model_len=8192, gpu_memory_utilization=0.85)
    res = []
    for cot in (False, True):
        msgs = [tok.apply_chat_template([{"role": "user", "content": prompt(s, cot)}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=False) for s in items]
        sp = SamplingParams(temperature=0.0, max_tokens=4096 if cot else 300)
        outs = llm.generate(msgs, sp)
        for s, o in zip(items, outs):
            t = o.outputs[0].text
            r = dict(s, cot=cot, text=t, toks=len(o.outputs[0].token_ids), capped=o.outputs[0].finish_reason == "length")
            r.update(score(s, parse(t, cot)))
            res.append(r)
    os.makedirs(a.out, exist_ok=True)
    tag = a.model.split("/")[-1]
    json.dump(res, open(f"{a.out}/{tag}.json", "w"))
    print(f"\n{tag}   (n={a.n} per step, greedy, rule given, no document)")
    print(f"{'step':6s} {'mode':7s} {'score':>6s} {'perfect':>8s} {'step acc':>9s} {'no ans':>7s} {'capped':>7s} {'toks':>6s}")
    for st in STEPS:
        for cot in (False, True):
            rs = [r for r in res if r["step"] == st and r["cot"] == cot]
            sa = [r["step_acc"] for r in rs if r["step_acc"] is not None]
            print(f"{st:6s} {'CoT' if cot else 'no CoT':7s} {sum(r['score'] for r in rs) / len(rs):6.2f} "
                  f"{sum(r['perfect'] for r in rs):5d}/{len(rs):<2d} {sum(sa) / max(1, len(sa)):9.2f} "
                  f"{sum(r['no_answer'] for r in rs):7d} {sum(r['capped'] for r in rs):7d} "
                  f"{sum(r['toks'] for r in rs) / len(rs):6.0f}")


if __name__ == "__main__":
    main()
