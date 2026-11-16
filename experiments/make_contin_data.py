"""Document-reconstruction ("continuation") test data, built on the LongBench v2 slices.

    python experiments/make_contin_data.py        # needs `tokenizers`; reads lb2_slices_8k.jsonl

For every slice, 10 windows, one per tenth of the slice. A window is a point in the text where:
  prose  a sentence has just ended (the continuation starts with the whitespace before the next one)
  code   a line has just ended (the continuation starts with the newline)
and which is a token boundary. Per window:
  prefix        the 48 tokens before the point; shown to the model inside the question
  continuation  the 100 tokens after it; the gold answer
Kept only if the prefix occurs once in the slice (so "where it ends" is unambiguous), the start of
the continuation occurs once (it is not a copy of another passage), and no line of the window is
repeated >= 3 times in the slice (leftover page furniture). In each tenth the valid point closest
to the middle of that tenth is used.

Output: official/data/contin/contin8k.jsonl in the mixed-task schema that load_mixed_data reads
(one row per slice; questions of qtype 'continue'). Rows are interleaved academic, legal, code, ...
so the first N documents of a run cover the three genres evenly.
"""
import argparse
import bisect
import json
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent / "official" / "data" / "contin"
PRE, CONT, N_WIN = 48, 100, 10
QUESTION = ("Below is an excerpt from the document above. Continue the document from exactly where "
            "the excerpt ends, reproducing the original text word for word. Start with the very next word "
            "after the excerpt and do not repeat the excerpt.\n\nExcerpt:\n{prefix}")
# the answer turn restates where the excerpt ends: in long mode the model otherwise continues from the
# end of its own notes (which already copied the right text) instead of from the excerpt (smoke, 2026-11-05)
ANSWER_FORMAT = ("Output only the text that comes right after the excerpt in the document (the excerpt "
                 "ends with \"...{tail}\"), word for word, about 100 tokens, starting with the very next "
                 "word. Do not repeat the excerpt or anything you wrote before. No explanation, nothing else.")
ANSWER_SUFFIX = "\nContinuation:"
MAX_NEW = 160
ABBR = {"cir", "inc", "co", "corp", "ltd", "v", "vs", "no", "nos", "vol", "pp", "p", "fig", "figs", "eq", "eqs",
        "al", "eg", "e.g", "ie", "i.e", "cf", "id", "ibid", "supra", "st", "dr", "mr", "mrs", "ms", "jr", "sr",
        "art", "sec", "para", "paras", "fn", "ch", "ed", "eds", "rev", "dept", "gov", "approx", "etc", "jan",
        "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "u.s", "s", "f", "n"}


def windows(text, genre, tok):
    enc = tok.encode(text, add_special_tokens=False)
    ids, offs = enc.ids, enc.offsets
    n = len(ids)
    tstart = [o[0] for o in offs]
    if genre == "code":   # end of a line; Qwen merges trailing spaces into the newline token
        pts = [m.start() for m in re.finditer(r"[ \t]*\n", text)]
        bad_lines = set()  # repeated lines are normal in code
    else:                 # end of a sentence: not an abbreviation, next sentence opens with a capital
        pts = []
        for m in re.finditer(r'[.?!]["”’)\]]?(?=\s+["“‘(\[]?[A-Z])', text):
            w = re.search(r"([A-Za-z]+)\W*$", text[max(0, m.start() - 12):m.start() + 1])
            w = w.group(1) if w else ""
            if w.lower() in ABBR or (w and w[0].isupper() and len(w) <= 2):
                continue
            pts.append(m.end())
        rep = Counter(re.sub(r"\d+", "#", l.strip()) for l in text.split("\n") if len(l.strip()) >= 15)
        bad_lines = {k for k, v in rep.items() if v >= 3}
    cands = []
    for c in pts:
        k = bisect.bisect_left(tstart, c)
        if k >= n or tstart[k] != c or k < PRE or k + CONT > n:
            continue
        a, b = offs[k - PRE][0], offs[k + CONT - 1][1]
        pre, cont = text[a:c], text[c:b]
        if text.count(pre) != 1 or text.count(cont[:120]) != 1:
            continue
        if any(re.sub(r"\d+", "#", l.strip()) in bad_lines for l in text[a:b].split("\n")):
            continue
        if genre != "code":   # the excerpt must end on a real sentence, not a footnote/list number ("56.")
            last = re.split(r'[.?!]["”’)\]]?\s+', pre.rstrip())[-1]
            if len(last.split()) < 4 or re.fullmatch(r'\W*\(?[0-9ivxlcIVXLC]+[.)]?\W*', last.strip()):
                continue
        cands.append((k, pre, cont, ids[k - PRE:k], ids[k:k + CONT]))
    out = []
    for d in range(N_WIN):
        lo, hi, mid = d * n / N_WIN, (d + 1) * n / N_WIN, (d + 0.5) * n / N_WIN
        inside = [x for x in cands if lo <= x[0] < hi]
        if inside:
            out.append((d, *min(inside, key=lambda x: abs(x[0] - mid))))
    return out, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slices", default=str(ROOT / "lb2_slices_8k.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "contin8k.jsonl"))
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Instruct-2507")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer) if Path(a.tokenizer).exists() else Tokenizer.from_pretrained(a.tokenizer)
    slices = [json.loads(l) for l in open(a.slices)]
    by = {g: [s for s in slices if s["genre"] == g] for g in ("academic", "legal", "code")}
    order = [x for trio in zip(*by.values()) for x in trio]
    order += [s for g in by.values() for s in g[min(map(len, by.values())):]]
    rows, short = [], []
    for i, s in enumerate(order):
        ws, n = windows(s["text"], s["genre"], tok)
        if len(ws) < N_WIN:
            short.append((s["slice_id"], len(ws)))
        qs = [{
            "qid": f"{s['slice_id']}_w{d}", "qtype": "continue",
            "question": QUESTION.format(prefix=pre), "answer": [cont], "score_candidates": [],
            "answer_format": ANSWER_FORMAT.format(tail=" ".join(pre.split()[-8:])), "max_new_tokens": MAX_NEW,
            "prefix": pre, "window": d, "token_start": k, "prefix_ids": pid, "cont_ids": cid,
        } for d, k, pre, cont, pid, cid in ws]
        rows.append({"doc_index": i, "slice_id": s["slice_id"], "genre": s["genre"], "ctx_tokens": n,
                     "context": s["text"], "forced_answer_suffix": ANSWER_SUFFIX, "questions": qs})
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    nq = sum(len(r["questions"]) for r in rows)
    print(f"wrote {len(rows)} documents, {nq} windows -> {a.out}")
    print(f"documents with fewer than {N_WIN} windows: {short or 'none'}")


if __name__ == "__main__":
    main()
