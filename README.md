# AttentionMatching

Experiments on **Attention Matching (AM)** for fast KV-cache compaction, extending
[Fast KV Compaction via Attention Matching](https://arxiv.org/abs/2602.16284)
(Zweiger, Fu, Guo, Kim — ICML 2026).

Model: Qwen3-4B-Instruct-2507 unless noted. Compression methods: AM with repeat-prefill
queries (AM-R), AM with self-study queries (AM-SS), and the original KVzip ported into this
repo (KVZ-R, `official/compaction/compaction_methods/kvzip.py`).

## Project phases

| Phase | Question | Branch |
| --- | --- | --- |
| A (done) | Why AM collapses on RULER UUID needles at 16×: damage is spread over the document, and only needle-span damage predicts failure | `repeat-prefill-loss`, `gold-perplexity-experiment` |
| B (done) | How much CoT recovers from a compressed cache: variable chains, a combined RULER-style task, KVzip vs AM | `cot-compression-phase1` |
| C (done) | Recoverability as the evaluation: rebuild text from the compressed cache (LongBench v2 continuation, paragraph text, rule + number sequences) | `context-reconstruction` |
| D (next) | Direction 1: tokens vs layers vs KVzip at the same budget, with and without CoT (Qwen3-4B, Gemma 4). Direction 2: RestoreKV restore-token count and an autoregressive restore cache | — |

`main` is the current code. Each phase branch is kept as a marker of the code behind that phase's results; new work goes on a short branch off `main` and is merged back when its results are in.

## Layout

| Path | Purpose |
| --- | --- |
| `official/` | Vendored copy of [adamzweiger/compaction](https://github.com/adamzweiger/compaction) @ `2020f6d`. We patch this freely; changes are committed **here only** and never sent upstream. |
| `experiments/` | Our own runners, model-support patches, and analysis code. |
| `slurm/` | HPC batch scripts. |
| `env/` | Environment setup (conda / pip pins). |
| `results/` | Run outputs — **gitignored**. |

`TODO.md` is the working goal list and is intentionally **gitignored**.

### Why `official/` is a plain vendored copy

Commit `dd99b04` is an unmodified snapshot of upstream. Every change we make
shows up as a clean diff against it:

```bash
git log --oneline -- official/     # everything we changed since vendoring
```

To see upstream's own newer work, compare against a fresh clone — we do not
track them as a git remote.

## Running

All upstream entry points expect to run from the `official/` directory:

```bash
cd official
python -m evaluation.run_qa_evaluation \
  --dataset-name ruler_4k_niah_multikey_3 \
  --model-name Qwen/Qwen3-4B \
  --methods original no_context highest_attn_keys_rms_nnls2_-3_3_lsq_on-policy \
  --target-size 0.05 \
  --query-config repeat \
  --algorithm-config best
```

## Citation

```bibtex
@misc{zweiger2026fastkvcompactionattention,
      title={Fast {KV} Compaction via {Attention Matching}},
      author={Adam Zweiger and Xinghong Fu and Han Guo and Yoon Kim},
      year={2026},
      eprint={2602.16284},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2602.16284},
}
```

Upstream code is under its original license — see [`official/LICENSE`](official/LICENSE).
