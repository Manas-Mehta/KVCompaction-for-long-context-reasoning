"""Score contin_seq8k result files (2026-11-11).

    python experiments/score_seq.py results/seq_1x/contin_seq8k [more result dirs or .json files ...]
    (contin_seq8k and contin_seqonly8k)

Text windows keep the evaluator's word-LCS score. Sequence windows are rescored here: the longest run of
comma-separated integers in the answer ("53, 26, 10, ..."; "and" before the last one is allowed), LCS against
the 20 gold numbers / 20; perfect = the first 20 numbers equal the gold list. Integers are compared as
numbers, so "06" == 6.
"""
import glob
import json
import os
import re
import sys

DATA = [os.path.join(os.path.dirname(__file__), "..", "official", "data", "contin", f)
        for f in ("contin_seq8k.jsonl", "contin_seqonly8k.jsonl")]   # qids do not overlap
RUN = re.compile(r"\d+(?:\s*,\s*(?:and\s+)?\d+)+")


def numbers(text):
    runs = [[int(x) for x in re.findall(r"\d+", m.group())] for m in RUN.finditer(text or "")]
    return max(runs, key=len) if runs else [int(x) for x in re.findall(r"\d+", text or "")]


def lcs(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def seq_score(answer, gold):
    p = numbers(answer)[:len(gold) + 5]
    return lcs(p, gold) / len(gold), p[:len(gold)] == gold


def load_meta():
    meta = {}
    for line in (l for d in DATA if os.path.exists(d) for l in open(d)):
        for q in json.loads(line)["questions"]:
            meta[q["qid"]] = q
    return meta


def files(args):
    for a in args:
        if a.endswith(".json"):
            yield a
        else:
            for d in sorted(glob.glob(os.path.join(a, "**", "*.json"), recursive=True)):
                if "summary" not in os.path.basename(d):
                    yield d


def main():
    meta = load_meta()
    print(f"{'file':70s} {'group':6s} {'n':>4s} {'score':>6s} {'perfect':>8s} {'CoT tok':>8s} {'capped':>7s}")
    for f in files(sys.argv[1:]):
        rows = [q for a in json.load(open(f))["results"] for q in a["qa_results"]["results_per_question"]]
        g = {}
        for q in rows:
            m = meta[q["question_id"]]
            if m["kind"] == "seq":
                s, perf = seq_score(q.get("model_answer_text", ""), m["seq"])
                key = m["step"]
            else:
                s = q.get("ruler_score") or 0.0
                perf, key = s >= 0.99, "text"
            g.setdefault(key, []).append((s, perf, q.get("reasoning_tokens") or 0, bool(q.get("hit_ceiling"))))
        for key in ("text", "add2", "mul2"):
            v = g.get(key, [])
            if v:
                print(f"{os.path.relpath(f)[-70:]:70s} {key:6s} {len(v):4d} {sum(x[0] for x in v) / len(v):6.2f} "
                      f"{sum(x[1] for x in v):4d}/{len(v):<3d} {sum(x[2] for x in v) / len(v):8.0f} "
                      f"{sum(x[3] for x in v):7d}")


if __name__ == "__main__":
    main()
