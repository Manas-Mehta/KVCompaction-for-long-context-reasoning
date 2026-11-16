"""Compact extracts of the document-reconstruction (contin*) grid for audit and the explorer.

    python experiments/extract_contin.py results <out_dir>

<out_dir>/windows.json   one entry per window: excerpt, gold, gold tokens, genre, doc, window index
<out_dir>/cells.json     per cell (set_ratio_mode): per window answer, reasoning, score, cot tokens, capped,
                         and (immediate compressed cells) teacher-forced gold ranks / log-ppl under
                         compressed, full and no context
<out_dir>/docs.json      per cell per document: achieved ratio, compaction / query-generation time, and for
                         AM-SS the first self-study texts
"""
import glob
import json
import os
import sys

root, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)
SETS = [("1x", "contin_1x/contin8k"), ("floor", "contin_1x/contin8k_noctx"), ("R", "contin_R/contin8k"),
        ("SS", "contin_SS/contin8k"), ("KVZ", "contin_KVZ/contin8k")]
MODE = {"modeimmediate": "imm", "modelong_reason": "long"}
windows, cells, docs = {}, {}, {}


def cap(xs):
    return [min(int(x), 99) for x in xs] if xs else None


for qs, sub in SETS:
    for d in sorted(glob.glob(f"{root}/{sub}/*/*")):
        ratio, mode = os.path.basename(os.path.dirname(d)), MODE.get(os.path.basename(d))
        if mode is None:
            continue
        f = max(glob.glob(f"{d}/*.json"), key=os.path.getmtime)
        data = json.load(open(f))
        key = f"{qs}_{ratio}_{mode}"
        rows, drows = {}, []
        for a in data["results"]:
            rs = a["qa_results"]["results_per_question"]
            cs = a.get("compaction_stats") or {}
            ss = []
            for ch in cs.get("chunk_stats", []) or []:
                ss += (ch.get("self_study_texts") or [])[:3]
            drows.append(dict(doc=rs[0].get("doc_index") if rs else a.get("article_idx"),
                              ratio=a.get("article_compaction_ratio"), tensor_ratio=a.get("article_tensor_compaction_ratio"),
                              orig=a.get("original_article_tokens"), eff=a.get("effective_article_tokens"),
                              t_comp=a.get("compaction_time"), t_qgen=a.get("query_generation_time"),
                              chunks=cs.get("num_chunks"), chunking=cs.get("chunking_strategy"), ss=ss[:6]))
            for q in rs:
                qid = q["question_id"]
                if qid not in windows:
                    excerpt = q.get("question", "").split("Excerpt:\n", 1)[-1]
                    gp = q.get("gold_perplexity") or {}
                    windows[qid] = dict(doc=q.get("doc_index"), genre=qid.split("_")[0], w=int(qid.rsplit("_w", 1)[-1]),
                                        excerpt=excerpt, gold=(q.get("ruler_outputs") or [""])[0],
                                        toks=gp.get("gold_token_strings"))
                elif windows[qid]["toks"] is None and (q.get("gold_perplexity") or {}).get("gold_token_strings"):
                    windows[qid]["toks"] = q["gold_perplexity"]["gold_token_strings"]
                gp = q.get("gold_perplexity") or {}
                r = dict(s=q.get("ruler_score"), a=q.get("model_answer_text", ""), c=q.get("reasoning_text") or "",
                         ct=q.get("reasoning_tokens") or 0, cap=bool(q.get("hit_ceiling")),
                         n=q.get("num_generated_tokens"))
                if gp.get("am_gold_rank"):
                    r.update(rk_c=cap(gp.get("am_gold_rank")), rk_f=cap(gp.get("full_gold_rank")),
                             rk_n=cap(gp.get("none_gold_rank")), lp_c=gp.get("am_log_perplexity"),
                             lp_f=gp.get("full_log_perplexity"), lp_n=gp.get("none_log_perplexity"))
                rows[qid] = r
        cells[key] = dict(file=os.path.relpath(f, root), rows=rows)
        docs[key] = drows
        print(key, len(rows), "windows", os.path.basename(f))
for name, obj in (("windows", windows), ("cells", cells), ("docs", docs)):
    json.dump(obj, open(f"{out}/{name}.json", "w"))
print("windows", len(windows))
