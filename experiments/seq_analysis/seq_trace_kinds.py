# CoT trace kinds for the sequences-only 32x CoT 2 runs (AM-R vs KVZ-R): which rule the CoT states (right / another
# paragraph's / invented / none), computed vs listed, how often each is perfect, and what fills KVZ-R's capped traces.
# Input: the directory written by extract_seq.py.   python experiments/seq_analysis/seq_trace_kinds.py DIR
import json, re, statistics, sys
from collections import Counter
C = json.load(open(f"{sys.argv[1]}/cells.json")); T = json.load(open(f"{sys.argv[1]}/traces.json"))
DOCS = [json.loads(l) for l in open("official/data/contin/contin_seqonly8k.jsonl")]
ST = re.compile(r"(?:starts at|first is|Starting from|start(?:s|ing)? (?:with|at)|starting number is|begin(?:s|ning)? (?:with|at))\s+(\d+)", re.I)
OP = re.compile(r"(?:times|multiplied by|multiply(?:ing)?(?: it| the previous(?: number| one)?)? by)\s+(\d+),?\s*(?:and\s+)?(?:then\s+)?(?:plus|add(?:ing)?|\+)\s+(\d+)|(?:plus|add(?:ing)?)\s+(\d+)", re.I)
ARITH = re.compile(r"\d+\s*[×x*]\s*\d+\s*\)?\s*\+\s*\d+\s*=\s*\d+|\d+\s*\+\s*\d+\s*=\s*\d+")
def rule(t):
    s = ST.search(t or ""); o = OP.search(t or "")
    if not (s and o): return None
    m, c = (int(o.group(1)), int(o.group(2))) if o.group(1) else (1, int(o.group(3)))
    return int(s.group(1)), m, c
doc_rules, gold = {}, {}
for d in DOCS:
    rs = set()
    for para in d["context"].split("\n\n"):
        r = rule(para)
        if r: rs.add(r)
    doc_rules[d["doc_index"]] = rs
    for q in d["questions"]: gold[q["qid"]] = (q["seq"][0], q["m"], q["c"], d["doc_index"], q["seq"])
assert all(len(v) >= 60 for v in doc_rules.values()), [len(v) for v in doc_rules.values()][:5]
def rep_frac(t):   # share of 8-word windows that repeat an earlier one: looping
    w = t.split(); g = [" ".join(w[i:i + 8]) for i in range(0, max(0, len(w) - 8))]
    return 0 if not g else 1 - len(set(g)) / len(g)
for meth in ("R", "KVZ"):
    A = C[f"so_4b_{meth}_32x_imm"]["rows"]; B = C[f"so_4b_{meth}_32x_reb2"]["rows"]; TR = T[f"so_4b_{meth}_32x_reb2"]
    cat = Counter(); fixrate = {}; parts = Counter(); loops = []
    for k, r in B.items():
        s0, m0, c0, di, seq = gold[k]; cot = TR[k][0]
        rr = rule(cot)
        if rr == (s0, m0, c0): st = "right rule"
        elif rr in doc_rules[di]: st = "another paragraph's rule"
        elif rr: st = "invented rule"
        else: st = "no rule stated"
        if rr and rr != (s0, m0, c0):
            parts["start right"] += rr[0] == s0; parts["operation right (m, c)"] += rr[1:] == (m0, c0); parts["wrong stated"] += 1
        comp = len(ARITH.findall(cot)) >= 5
        cat[(st, "computed" if comp else "listed")] += 1
        fixrate.setdefault((st, comp), []).append(r["p"])
        loops.append(rep_frac(cot))
    n = len(B)
    print(f"\n===== 4B {'AM-R' if meth == 'R' else 'KVZ-R'} 32x, CoT 2: {n} windows; rule kept by PPL {sum(x['kp'] for x in A.values())}; hit cap {sum(x['cap'] for x in B.values())}; median CoT tokens {statistics.median(x['ct'] for x in B.values()):.0f}; looping traces (>30% repeated 8-grams) {sum(l > .3 for l in loops)}")
    print(f"   {'what the CoT stated':28s} {'computed':>9s} {'perfect':>8s} {'listed':>8s} {'perfect':>8s}")
    for st in ("right rule", "another paragraph's rule", "invented rule", "no rule stated"):
        a = fixrate.get((st, True), []); b = fixrate.get((st, False), [])
        print(f"   {st:28s} {len(a):9d} {sum(a):8d} {len(b):8d} {sum(b):8d}")
    print(f"   of {parts['wrong stated']} wrong rules: start right {parts['start right']}, operation right {parts['operation right (m, c)']}")

print("\n===== KVZ-R right rule + computed, not perfect: what happened")
B = C["so_4b_KVZ_32x_reb2"]["rows"]; TR = T["so_4b_KVZ_32x_reb2"]
def first_vals(cot):   # results of "a × m + c = r" / "a + c = r" steps, last two digits
    return [int(x) % 100 for x in re.findall(r"=\s*(\d+)(?!\s*[×x*+])", cot)]
shown = 0
for k, r in B.items():
    s0, m0, c0, di, seq = gold[k]; cot = TR[k][0]
    if rule(cot) != (s0, m0, c0) or len(ARITH.findall(cot)) < 5 or r["p"]: continue
    print(f"-- {k} cap={r['cap']} ct={r['ct']} gold={seq[:8]}...")
    if shown < 3:
        i = cot.find(str(s0)); print("   COT:", cot[:700].replace("\n", " | ")); print("   ANS:", TR[k][1][:160]); shown += 1
print("\n===== KVZ-R: what fills a capped trace (3 tails)")
n = 0
for k, r in B.items():
    if r["cap"] and n < 3:
        print(f"-- {k}: ...{TR[k][0][-400:]!r}"); n += 1
