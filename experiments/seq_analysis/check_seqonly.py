# Sanity checks for contin_seqonly8k (run from AttentionMatching root on torch).
import json, os, re, statistics, sys
from collections import Counter
sys.path.insert(0, os.path.abspath("official")); os.chdir("official")
from evaluation.datasets import load_mixed_data
os.chdir("..")
from tokenizers import Tokenizer
tok = Tokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
ntok = lambda t: len(tok.encode(t, add_special_tokens=False).ids)
rows = [json.loads(l) for l in open("official/data/contin/contin_seqonly8k.jsonl")]
qs = [q for r in rows for q in r["questions"]]
# 1. every gold sequence follows its rule, no repeats, rule text matches
for q in qs:
    s = q["seq"]; assert len(s) == 20 and len(set(s)) == 20
    assert all(s[t + 1] == (s[t] * q["m"] + q["c"]) % q["mod"] for t in range(19)), q["qid"]
    assert q["answer"][0].endswith(", ".join(map(str, s)) + "."), q["qid"]
    op = f"plus {q['c']}" if q["m"] == 1 else f"times {q['m']}, plus {q['c']}"
    assert op in q["answer"][0] and str(s[0]) in q["answer"][0].split(":")[0], q["qid"]
    assert not re.search(r"\d", q["prefix"]) and "plus" not in q["prefix"] and "times" not in q["prefix"], q["qid"]
print("1. all 600 gold sequences follow their stated rule; openings hold no digits or rule words")
# 2. balance per window position
bal = Counter((q["window"], q["step"]) for q in qs)
print("2. per window position add/mul:", sorted({(bal[(w, 'add2')], bal[(w, 'mul2')]) for w in range(20)}))
# 3. whole-document paragraph stats, all paragraphs (not only asked)
paras = [p for r in rows for p in r["context"].split("\n\n")]
assert all(len(r["context"].split("\n\n")) == r["n_paragraphs"] for r in rows)
pt = [ntok(p) for p in paras]
op_rule = [ntok(p.split(":")[0] + ":") for p in paras]
print(f"3. {len(paras)} paragraphs, median {statistics.median(pt):.0f} tokens; opening+rule median {statistics.median(op_rule):.0f} "
      f"= {sum(op_rule) / sum(pt):.0%} of the document -> openings+rules alone fit up to ~{sum(pt) / sum(op_rule):.1f}x")
steps_all = Counter("mul" if "times" in p else "add" for p in paras)
print("   all paragraphs by step:", dict(steps_all))
# 4. names: each first and last name once per document
for r in rows:
    names = [re.search(r"([A-Z][a-z]+) ([A-Z][a-z]+)(?:'s| kept| wrote| copied| chalked| lists| contains|\.)", p.split(".")[0] + ".") for p in r["context"].split("\n\n")]
    fl = [m.groups() for m in names if m]
    assert len(fl) == r["n_paragraphs"], (r["slice_id"], len(fl))
    assert len({f for f, _ in fl}) == len(fl) == len({l for _, l in fl}), r["slice_id"]
print("4. every first and last name occurs once per document")
# 5. repeated rules within a document (same m, c; different start)
rep = [sum(v - 1 for v in Counter((m.group(1), m.group(2)) for m in re.finditer(r"previous one (?:times (\d+), )?plus (\d+)", r["context"])).values()) for r in rows]
pairs_shared = 0
for r in rows:
    seen = Counter()
    for p in r["context"].split("\n\n"):
        xs = [int(x) for x in p.split(":")[-1].rstrip(".").split(", ")]
        assert len(xs) == 20
        for t in range(18): seen[(xs[t], xs[t + 1], xs[t + 2])] += 1
    pairs_shared += sum(v > 1 for v in seen.values())
print(f"5b. runs of 3 consecutive numbers shared between two paragraphs of a document: {pairs_shared} (all documents)")
print(f"5. paragraphs sharing an operation with an earlier one in the same document: median {statistics.median(rep)} of 66")
# 6. the evaluator loads it
os.chdir("official"); data = load_mixed_data("contin_seqonly8k")
print(f"6. evaluator loader: {len(data)} articles, {sum(len(d['questions']) for d in data)} questions; first question:\n")
q = data[0]["questions"][0]
print(q["question"], "\n---", q["answer_format"], "\n--- gold:", q["ruler_outputs"][0], "\n---", q["forced_answer_suffix"].strip(), q["max_new_tokens"])
d0 = load_mixed_data("contin_seqonly8k_noctx")[0]["article"]; print("--- noctx article:", d0)
print("\nwindow paragraph indices doc 0:", [q["para_index"] for q in rows[0]["questions"]], " doc 1:", [q["para_index"] for q in rows[1]["questions"]])
