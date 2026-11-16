"""Summarize document-reconstruction (contin*) runs. Standard library only.

    python experiments/analyze_contin.py results/contin_smoke            # table
    python experiments/analyze_contin.py results/contin_smoke --examples 3

Walks <root>/<task>/<ratio>/<cell>/*.json (newest file per cell) and reports, per cell and genre:
  score    share of the true continuation's words reproduced in order (word LCS recall; the run's
           ruler_score)
  >=0.9    share of windows with score >= 0.9 (near-verbatim)
  words1   words reproduced exactly before the first mistake
  cot      mean reasoning tokens (long mode), and how many hit the ceiling
  kept     perplexity view (cells run with GOLDPPL=1): share of the gap between no document and the full
           document that the compressed cache recovers, on mean log-perplexity of the true continuation:
           (none - compressed) / (none - full). 1 = as good as the full document, 0 = no better than nothing.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict


def words(t):
    t = t.strip()
    t = re.sub(r'^```[\w+-]*\n?|\n?```\s*$', '', t)
    t = re.sub(r'^\s*(Continuation|Final answer)\s*:\s*', '', t, flags=re.I)
    return t.split()


def strip_repeat(p, prefix):
    while p and p[0] in ('...', '…'):
        p = p[1:]
    pw = prefix.split()
    for k in range(min(len(p), len(pw), 60), 2, -1):
        if p[:k] == pw[-k:]:
            return p[k:]
    return p


def prefix_words(pred, gold, prefix=""):
    n = 0
    for a, b in zip(strip_repeat(words(pred), prefix), words(gold)):
        if a != b:
            break
        n += 1
    return n


def cells(root):
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "*", "*.json"))):
        task, ratio, cell = path.split(os.sep)[-4:-1]
        yield task, ratio, cell, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--examples", type=int, default=0)
    a = ap.parse_args()
    newest = {}
    for task, ratio, cell, path in cells(a.root):
        k = (task, ratio, cell)
        if k not in newest or os.path.getmtime(path) > os.path.getmtime(newest[k]):
            newest[k] = path
    print(f"{'task':16s} {'ratio':>5s} {'cell':18s} {'genre':9s} {'n':>4s} {'score':>6s} {'>=0.9':>6s} "
          f"{'words1':>6s} {'cot':>6s} {'capped':>6s} {'kept':>6s}")
    ex = []
    for (task, ratio, cell), path in sorted(newest.items()):
        d = json.load(open(path))
        by = defaultdict(list)
        for art in d.get("results", []):
            for r in art["qa_results"]["results_per_question"]:
                g = r.get("question_id", "").split("_")[0]
                gold = (r.get("ruler_outputs") or [""])[0]
                ans = r.get("model_answer_text", "")
                gp = r.get("gold_perplexity") or {}
                by[g].append(dict(score=r.get("ruler_score") or 0.0, w1=prefix_words(ans, gold, r.get("question", "").split("Excerpt:\n", 1)[-1]),
                                  cot=r.get("reasoning_tokens") or 0, cap=bool(r.get("hit_ceiling")),
                                  lf=gp.get("full_log_perplexity"), lc=gp.get("am_log_perplexity"),
                                  ln=gp.get("none_log_perplexity")))
                by["ALL"].append(by[g][-1])
                if len(ex) < 400:
                    ex.append((task, ratio, cell, g, r.get("question", ""), gold, ans, r.get("reasoning_text") or ""))
        for g in ("academic", "legal", "code", "ALL"):
            v = by.get(g)
            if not v:
                continue
            m = lambda k: sum(x[k] for x in v) / len(v)
            pv = [x for x in v if x["lc"] is not None]
            kept = ""
            if pv:
                f_, c_, n_ = (sum(x[k] for x in pv) / len(pv) for k in ("lf", "lc", "ln"))
                kept = f"{(n_ - c_) / (n_ - f_):6.2f}" if n_ != f_ else ""
            print(f"{task:16s} {ratio:>5s} {cell:18s} {g:9s} {len(v):4d} {m('score'):6.2f} "
                  f"{sum(x['score'] >= 0.9 for x in v) / len(v):6.0%} {m('w1'):6.1f} {m('cot'):6.0f} "
                  f"{sum(x['cap'] for x in v):6d} {kept:>6s}")
    if a.examples:
        seen = defaultdict(int)
        for task, ratio, cell, g, q, gold, ans, rsn in ex:
            if seen[(task, cell, g)] >= a.examples:
                continue
            seen[(task, cell, g)] += 1
            pre = q.split("Excerpt:\n", 1)[-1]
            print(f"\n=== {task} {ratio} {cell} [{g}]\n  PREFIX: {pre[-160:]!r}\n  GOLD:   {gold[:240]!r}\n"
                  f"  ANSWER: {ans[:240]!r}" + (f"\n  COT:    {rsn[:300]!r}" if rsn else ""))


if __name__ == "__main__":
    main()
