"""Compact extracts of the paragraph-reconstruction (contin_para8k) runs for the results page and explorer.

    python experiments/extract_para.py results <out_dir>

<out_dir>/windows.json   one entry per paragraph: doc, genre, paragraph index, opening, gold rest, gold tokens,
                         and per model the full-cache / no-document gold ranks and log-perplexities
<out_dir>/cells.json     per cell (<model>_<cache>_<ratio>_<mode>): per paragraph score, answer, CoT, CoT tokens,
                         capped, and (immediate compressed cells) the teacher-forced gold ranks / log-ppl
<out_dir>/docs.json      per cell per document: achieved ratio and compaction time
Missing cells are skipped (a run still in progress simply does not appear).
"""
import glob
import json
import os
import sys

root, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
MODE = {"modeimmediate": "imm", "moderebuild_reason": "reb", "modeanchor_reason": "anc", "modedraftfix_reason": "dfx"}
# (model, cache, results dir) -> every <ratio>/<mode> directory under it
SETS = [("4b", "1x", "para_1x/contin_para8k"), ("4b", "floor", "para_1x/contin_para8k_noctx"),
        ("4b", "R", "para_R/contin_para8k"), ("4b", "SS", "para_SS/contin_para8k"), ("4b", "KVZ", "para_KVZ/contin_para8k"),
        ("4b", "R", "para_R_bc/contin_para8k"), ("4b", "SS", "para_SS_bc/contin_para8k"), ("4b", "KVZ", "para_KVZ_bc/contin_para8k"),
        ("14b", "1x", "para14b_1x/contin_para8k"), ("14b", "floor", "para14b_1x/contin_para8k_noctx"),
        ("14b", "KVZ", "para14b_KVZ/contin_para8k")]
windows, cells, docs = {}, {}, {}


def cap(xs):
    return [min(int(x), 99) for x in xs] if xs else None


for model, qs, sub in SETS:
    for d in sorted(glob.glob(f"{root}/{sub}/*/*")):
        ratio, mode = os.path.basename(os.path.dirname(d)), MODE.get(os.path.basename(d))
        fs = [f for f in glob.glob(f"{d}/*.json") if "summary" not in os.path.basename(f)]
        if mode is None or not fs:
            continue
        f = max(fs, key=os.path.getmtime)
        data = json.load(open(f))
        key = f"{model}_{qs}_{ratio}_{mode}"
        assert key not in cells, f"two result dirs for {key}"
        rows, drows = {}, []
        for a in data["results"]:
            rs = a["qa_results"]["results_per_question"]
            drows.append(dict(doc=rs[0].get("doc_index") if rs else a.get("article_idx"),
                              ratio=a.get("article_compaction_ratio"), t_comp=a.get("compaction_time"),
                              t_qgen=a.get("query_generation_time")))
            for q in rs:
                qid = q["question_id"]
                gp = q.get("gold_perplexity") or {}
                if qid not in windows:
                    windows[qid] = dict(doc=q.get("doc_index"), genre=qid.split("_")[0], w=int(qid.rsplit("_w", 1)[-1]),
                                        opening=q.get("question", "").split("Opening:\n", 1)[-1],
                                        gold=(q.get("ruler_outputs") or [""])[0], toks=None)
                W = windows[qid]
                if gp.get("am_gold_rank"):
                    W["toks"] = W["toks"] or gp.get("gold_token_strings")
                    if f"rf_{model}" not in W:   # full-cache / no-document ranks depend on the model only
                        W.update({f"rf_{model}": cap(gp.get("full_gold_rank")), f"rn_{model}": cap(gp.get("none_gold_rank")),
                                  f"lf_{model}": gp.get("full_log_perplexity"), f"ln_{model}": gp.get("none_log_perplexity")})
                r = dict(s=q.get("ruler_score"), a=q.get("model_answer_text", ""), c=q.get("reasoning_text") or "",
                         ct=q.get("reasoning_tokens") or 0, cap=bool(q.get("hit_ceiling")),
                         cdec=q.get("cot_decoding"), adec=q.get("answer_decoding"))
                if gp.get("am_gold_rank"):
                    r.update(rk_c=cap(gp.get("am_gold_rank")), lp_c=gp.get("am_log_perplexity"))
                rows[qid] = r
        cells[key] = dict(file=os.path.relpath(f, root), rows=rows, decoding=data.get("config", {}).get("decoding"))
        docs[key] = drows
        print(f"{key:22s} {len(rows)} paragraphs  {os.path.relpath(f, root)}")
for name, obj in (("windows", windows), ("cells", cells), ("docs", docs)):
    json.dump(obj, open(f"{out}/{name}.json", "w"))
print("paragraphs", len(windows), "cells", len(cells))
