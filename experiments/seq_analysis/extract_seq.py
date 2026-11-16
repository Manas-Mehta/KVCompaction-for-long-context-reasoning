# Extract contin_seq8k (ts) and contin_seqonly8k (so) results for the artifact. Run from the AttentionMatching root.
#   python extract_seq.py OUTDIR  -> OUTDIR/cells.json (per-window numbers), OUTDIR/traces.json (CoT / answers)
import glob, json, os, re, sys
sys.path.insert(0, "experiments")
from score_seq import seq_score, load_meta
meta = load_meta()
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
ST = re.compile(r"(?:starts at|first is|Starting from|start(?:s|ing)? (?:with|at))\s+(\d+)", re.I)
OP = re.compile(r"previous \w+,? (?:times (\d+),? plus (\d+)|plus (\d+))", re.I)
ARITH = re.compile(r"\d+\s*[×x*]\s*\d+\s*\)?\s*\+\s*\d+\s*=\s*\d+|\d+\s*\+\s*\d+\s*=\s*\d+")
MODE = {"modeimmediate": "imm", "moderebuildrule_reason": "reb", "moderebuildrule2_reason": "reb2", "moderebuildrule3_reason": "reb3"}
def rule(t):
    s, o = ST.search(t or ""), OP.search(t or "")
    if not (s and o): return None
    m, c = (int(o.group(1)), int(o.group(2))) if o.group(1) else (1, int(o.group(3)))
    return int(s.group(1)), m, c
def rule_idx(gp):
    toks = gp["gold_token_strings"]; colon = "".join(toks).find(":"); pos = 0; r = []
    for i, t in enumerate(toks):
        if any(ch.isdigit() for ch in t) and pos < colon: r.append(i)
        pos += len(t)
    return r
cells, traces = {}, {}
for f in sorted(glob.glob("results/seq*/contin_seq*/*/mode*/*.json")):
    p = f.split("/")
    if p[1].startswith("seq_calib") or p[4] not in MODE: continue
    ds = "so" if p[2].startswith("contin_seqonly8k") else "ts"
    model = "14b" if "14b" in p[1] else "4b"
    meth = p[1].rsplit("_", 1)[1]
    if meth == "1x": meth = "floor" if p[2].endswith("_noctx") else "1x"
    key = f"{ds}_{model}_{meth}_{p[3]}_{MODE[p[4]]}"
    d = json.load(open(f))
    rows, tr, ratios = {}, {}, []
    for a in d["results"]:
        try: ratios.append(float(a["article_compaction_ratio"]))
        except (TypeError, ValueError, KeyError): pass
        for q in a["qa_results"]["results_per_question"]:
            k = q["question_id"]; m = meta[k]; ans = q["model_answer_text"] or ""; r = q.get("reasoning_text") or ""
            if m["kind"] == "seq":
                s, pf = seq_score(ans, m["seq"])
            else:
                s = float(q.get("ruler_score") or 0); pf = s >= 0.99
            row = {"s": round(s, 4), "p": int(pf)}
            if MODE[p[4]] != "imm":
                row["ct"] = int(q.get("reasoning_tokens") or 0); row["cap"] = int(bool(q.get("hit_ceiling")))
                if m["kind"] == "seq":
                    rr = rule(r); g = (m["seq"][0], m["m"], m["c"])
                    row["st"] = "r" if rr == g else ("w" if rr else "n")
                    row["cp"] = int(len(ARITH.findall(r)) >= 5)
                tr[k] = [r, ans]
            else:
                if "gold_perplexity" in q and m["kind"] == "seq":
                    gp = q["gold_perplexity"]
                    row["kp"] = int(all(gp["am_gold_rank"][i] == 1 for i in rule_idx(gp)))
                tr[k] = ["", ans]
            rows[k] = row
            dec = (q.get("answer_decoding"), q.get("cot_decoding"))
    if key in cells: print("DUPLICATE", key, f)
    cells[key] = {"rows": rows, "ratio": round(sum(ratios) / len(ratios), 2) if ratios else None, "file": f, "dec": dec,
                  "ceiling": d.get("config", {}).get("cot_ceiling") if isinstance(d.get("config"), dict) else None}
    traces[key] = tr
    print(key, len(rows), cells[key]["ratio"], dec)
json.dump(cells, open(f"{OUT}/cells.json", "w"), separators=(",", ":"))
json.dump(traces, open(f"{OUT}/traces.json", "w"), separators=(",", ":"))
print("cells", len(cells), "bytes", os.path.getsize(f"{OUT}/cells.json"), os.path.getsize(f"{OUT}/traces.json"))
