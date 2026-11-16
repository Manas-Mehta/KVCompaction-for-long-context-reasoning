#!/bin/bash
# Phase 1 runner — "Trading Memory for Compute", section 5.
#
# One invocation = one cell of the surface: one dataset, one compression ratio, one
# reasoning budget, one reasoning mode. Every cell also evaluates the per-hop probes
# that ship with each document, against the same compacted cache, which is what
# produces the retained-but-latent labels.
#
# Env:
#   TASK          chain dataset name, i.e. data/chain/${TASK}.jsonl
#   TARGET_SIZE   1.0 | 0.25 | 0.125 | 0.0625 | 0.03125 | 0.015625  (1x..64x)
#   METHOD        am (attention matching) | original (uncompressed baseline)
#                 | kvzip (KVzip as published, official/compaction/compaction_methods/kvzip.py)
#   COT_BUDGET    0 | 64 | 256 | 1024   decode cap for the reasoning stage
#   COT_MODE      reason | filler       filler = padding of the same token count
#   N             documents (default 50)
#   OUTROOT       results subdir (default chain)
#   STATS         1 to log attention-reconstruction loss (needed later for §6b)
set -eo pipefail

TASK="${TASK:-chain_d4_b1_word_prose_4k_last}"
TARGET_SIZE="${TARGET_SIZE:-0.0625}"
METHOD="${METHOD:-am}"
COT_BUDGET="${COT_BUDGET:-0}"
COT_MODE="${COT_MODE:-reason}"
COT_FILLER="${COT_FILLER:- ...}"
# Method A (prompt modes): set COT_PROMPT to immediate|brief|moderate|long|rebuild|anchor|draftfix|think to run
# the model in a mode with NO hard cap. The budget is then measured, not imposed.
# COT_CEILING is a runaway guard on the reasoning stage, not a budget. When a prompt
# mode is set it overrides COT_BUDGET entirely. COT_FILLER_TARGET is the token count
# for a prompt mode's filler twin (the measured mean of its paired reason run).
COT_PROMPT="${COT_PROMPT:-}"
COT_CEILING="${COT_CEILING:-2048}"
COT_FILLER_TARGET="${COT_FILLER_TARGET:-0}"
N="${N:-50}"
MAXLEN="${MAXLEN:-16384}"
OUTROOT="${OUTROOT:-chain}"
QUERY_CONFIG="${QUERY_CONFIG:-repeat}"   # repeat-prefill (default) | self-study
STATS="${STATS:-1}"
GOLDPPL="${GOLDPPL:-0}"          # 1 = teacher-forced gold-answer NLL under compressed / full / no context (compressed cells only)
VERBOSE="${VERBOSE:-0}"
CHUNKING="${CHUNKING:-fixed}"
CHUNK_SIZE="${CHUNK_SIZE:-4096}"
CACHE_STORE="${CACHE_STORE:-}"
# Model (added 2026-11-10). Default = the anchor model, so every older submit line is unchanged.
# AM head budgets are per model: head_budget_optimization/head_budgets/<basename>/optimized_agnostic.json
MODEL="${MODEL:-Qwen/Qwen3-4B-Instruct-2507}"
# ANSWER_GREEDY=1: the scored answer is decoded greedily (the reasoning stage still samples).
# TEMP / TOP_P / TOP_K override the model's generation_config.
ANSWER_GREEDY="${ANSWER_GREEDY:-0}"
# COT_GREEDY=1: the reasoning stage is greedy too (2026-11-10; default 0 = sampled, as before).
COT_GREEDY="${COT_GREEDY:-0}"

case "$TARGET_SIZE" in
  1.0|1)      RATIO=1x ;;
  0.5)        RATIO=2x ;;
  0.25)       RATIO=4x ;;
  0.125)      RATIO=8x ;;
  0.0625)     RATIO=16x ;;
  0.03125)    RATIO=32x ;;
  0.015625)   RATIO=64x ;;
  *)          RATIO="ts${TARGET_SIZE}" ;;
esac

ALGO_CONFIG=best
BUDGET_FILE="head_budget_optimization/head_budgets/${MODEL##*/}/optimized_agnostic.json"
BUDGET_FLAGS="--precomputed-budget-path ${BUDGET_FILE} --max-ratio-per-head 0.95"
if [ "$METHOD" = "original" ]; then
  METHODS="original"
  RATIO=1x                      # no compaction happens; target-size is ignored
elif [ "$METHOD" = "kvzip" ]; then
  # KVzip chunks the context itself (2,000 tokens) and selects over the whole context, so
  # no AM chunking; it sets its own head budgets and builds no reference queries, so no
  # budget file, query config or reconstruction stats.
  METHODS="kvzip_original"
  ALGO_CONFIG=kvzip-original
  BUDGET_FLAGS=""
  CHUNKING=none
  STATS=0
else
  METHODS="highest_attn_keys_rms_nnls2_-3_3_lsq_on-policy"
fi

# Cell tag: budget/mode (legacy) or prompt-mode (method A) are part of the identity,
# so nothing clobbers anything. Must match _CotPlan.label in qa_evaluator.py.
if [ -n "$COT_PROMPT" ]; then
  if [ "$COT_PROMPT" = "immediate" ]; then CELL="mode${COT_PROMPT}"
  else CELL="mode${COT_PROMPT}_${COT_MODE}"; fi
elif [ "$COT_BUDGET" -eq 0 ]; then CELL="cot0"
else CELL="cot${COT_BUDGET}_${COT_MODE}"; fi

cd "$(dirname "$0")/../official"

# Read by evaluation/qa_evaluator.py. Section 5: decode cap + forced-answer suffix,
# and the filler control that separates re-derivation from raw added cache capacity.
export AM_COT_BUDGET="${COT_BUDGET}"
export AM_COT_MODE="${COT_MODE}"
export AM_COT_FILLER="${COT_FILLER}"
export AM_COT_PROMPT="${COT_PROMPT}"
export AM_COT_CEILING="${COT_CEILING}"
export AM_COT_FILLER_TARGET="${COT_FILLER_TARGET}"
export AM_ANSWER_GREEDY="${ANSWER_GREEDY}"
export AM_COT_GREEDY="${COT_GREEDY}"
export AM_TEMP="${TEMP:-}" AM_TOP_P="${TOP_P:-}" AM_TOP_K="${TOP_K:-}"
if [ "$METHOD" = "am" ] && [ ! -f "$BUDGET_FILE" ]; then
  echo "no AM head budgets for ${MODEL} (${BUDGET_FILE}); run head_budget_optimization first" >&2; exit 2
fi

echo "=== chain cell: ${TASK} | ${RATIO} | ${CELL} | n=${N} ==="
echo "    model=${MODEL}  method=${METHODS}  answer_greedy=${ANSWER_GREEDY}"
if [ -n "$COT_PROMPT" ]; then
  echo "    AM_COT_PROMPT=${AM_COT_PROMPT} AM_COT_MODE=${AM_COT_MODE} ceiling=${AM_COT_CEILING} filler_target=${AM_COT_FILLER_TARGET} (no hard cap)"
else
  echo "    AM_COT_BUDGET=${AM_COT_BUDGET} AM_COT_MODE=${AM_COT_MODE} (fixed cap)"
fi

python -u -m evaluation.run_qa_evaluation \
  --model-name "${MODEL}" \
  --dataset-name "${TASK}" \
  --n-articles "${N}" --start-article 0 \
  --log-dir "../results/${OUTROOT}/${TASK}/${RATIO}/${CELL}" --name "${TASK}" \
  --max-model-len "${MAXLEN}" \
  --max-new-tokens 128 \
  --batch-size "${BATCH:-20}" \
  --methods ${METHODS} \
  --target-size "${TARGET_SIZE}" \
  --query-config "${QUERY_CONFIG}" \
  --algorithm-config "${ALGO_CONFIG}" \
  ${BUDGET_FLAGS} \
  --compute-perplexity 0 \
  --compute-gold-perplexity "${GOLDPPL:-0}" \
  --chunking "${CHUNKING}" \
  --chunk-size "${CHUNK_SIZE}" \
  --compute-stats "${STATS}" \
  --verbose-logging "${VERBOSE}" \
  --cache-store-dir "${CACHE_STORE}"
