#!/bin/bash
# Paragraph-reconstruction (contin_para8k) final grid on torch. Run from the repo root on the login node.
#
#   DRYRUN=1 bash experiments/submit_para_grid.sh     # print the sbatch lines only
#   bash experiments/submit_para_grid.sh              # submit
#   SKIP="p14_1x_imm p14_1x_reb" bash ...             # submit all but these job names
#
# Time limits are ~2x the expected run time (contin8k on B200, 2026-11-05: longest 4B cell 68 min;
# 14B taken as ~3.5x the 4B), not "as long as possible": long limits are harder to schedule.
#
# Dataset: official/data/contin/contin_para8k.jsonl (experiments/make_para_data.py): 30 clean documents
# (5 fiction, 7 non-fiction, 10 CRS reports, 8 BBC news), ~8k tokens, 10 paragraphs each; the model is
# shown a paragraph's opening and rebuilds the rest (scored as words reproduced in order).
# Floor = contin_para8k_noctx (the document replaced by a one-line stand-in).
#
# Every cell runs in two modes:
#   immediate  no CoT
#   rebuild    the one reconstruction CoT prompt (qa_evaluator._PROMPT_MODE_INSTRUCTION["rebuild"])
# The scored answer is greedy (ANSWER_GREEDY=1); the CoT stage samples at 0.7 / top-p 0.8 / top-k 20
# (4B: its own defaults; 14B: set explicitly, see S14).
# COT_CEILING 2048 is a runaway guard, not a budget.
#
#   Qwen3-4B-Instruct-2507        1x, floor, AM-R / AM-SS / KVZ-R at 4x, 8x, 16x   22 jobs
#   Qwen3-14B (thinking off)      1x, floor, KVZ-R at 4x, 8x, 16x                  10 jobs
# (AM on Qwen3-14B needs head budgets that do not exist yet; KVzip sets its own.)
# Immediate compressed cells also compute the teacher-forced gold log-perplexity (GOLDPPL=1).
# VLLM_ATTENTION_BACKEND=FLASH_ATTN: vLLM's default Blackwell backend needs a compiler the nodes lack.
set -eo pipefail
N="${N:-30}"
ACCT="${ACCT:-torch_pr_219_gdurett}"
PARTS="${PARTS:-b200_gdurett}"
TASK=contin_para8k
M4=Qwen/Qwen3-4B-Instruct-2507
M14=Qwen/Qwen3-14B
# Qwen3-14B's generation_config holds its thinking-mode sampling (0.6 / top-p 0.95); with thinking off,
# Qwen recommends 0.7 / 0.8 / 20 -- the 4B-Instruct defaults -- so both models' CoT samples the same way.
S14=",TEMP=0.7,TOP_P=0.8,TOP_K=20"
n=0
submit() {   # name model task ratio method mode qcfg outroot time sbatch-extra goldppl extra-exports
  local cmd="sbatch --parsable --job-name=$1 --account=${ACCT} --partition=${PARTS} --time=$9 ${10} \
--export=ALL,VLLM_ATTENTION_BACKEND=FLASH_ATTN,MODEL=$2,TASK=$3,TARGET_SIZE=$4,METHOD=$5,COT_PROMPT=$6,\
COT_MODE=reason,COT_CEILING=2048,ANSWER_GREEDY=1,N=${N},OUTROOT=$8,QUERY_CONFIG=$7,GOLDPPL=${11:-0}${12} \
slurm/chain_torch.sh"
  case " ${SKIP:-} " in *" $1 "*) echo "skip $1"; return ;; esac
  n=$((n + 1))
  if [ -n "${DRYRUN:-}" ]; then echo "$cmd"; else echo "$1 $(eval "$cmd")"; fi
}
ratio() { case $1 in 4) echo 0.25 ;; 8) echo 0.125 ;; 16) echo 0.0625 ;; esac; }

for mode in immediate rebuild; do
  m=${mode:0:3}
  # ---- Qwen3-4B-Instruct-2507 ------------------------------------------------------------------
  t1=$([ $mode = rebuild ] && echo 01:30:00 || echo 01:00:00)
  submit "p4_1x_$m"    $M4 $TASK        1.0 original $mode repeat para_1x "$t1" "--mem=120G --cpus-per-task=12"
  submit "p4_floor_$m" $M4 ${TASK}_noctx 1.0 original $mode repeat para_1x "$t1" "--mem=120G --cpus-per-task=12"
  for r in 4 8 16; do
    t=$([ $mode = rebuild ] && echo 03:00:00 || echo 01:30:00)
    g=$([ $mode = immediate ] && echo 1 || echo 0)
    submit "p4_R_${r}_$m"   $M4 $TASK "$(ratio $r)" am    $mode repeat     para_R   "$t" "" "$g"
    submit "p4_SS_${r}_$m"  $M4 $TASK "$(ratio $r)" am    $mode self-study para_SS  "$t" "" "$g"
    submit "p4_KVZ_${r}_$m" $M4 $TASK "$(ratio $r)" kvzip $mode repeat     para_KVZ "$t" "" "$g"
  done
  # ---- Qwen3-14B (thinking off; same prompts as the 4B) -----------------------------------------
  t1=$([ $mode = rebuild ] && echo 02:30:00 || echo 01:30:00)
  submit "p14_1x_$m"    $M14 $TASK        1.0 original $mode repeat para14b_1x "$t1" "--mem=160G --cpus-per-task=12" 0 "$S14"
  submit "p14_floor_$m" $M14 ${TASK}_noctx 1.0 original $mode repeat para14b_1x "$t1" "--mem=160G --cpus-per-task=12" 0 "$S14"
  for r in 4 8 16; do
    t=$([ $mode = rebuild ] && echo 04:00:00 || echo 02:00:00)
    g=$([ $mode = immediate ] && echo 1 || echo 0)
    submit "p14_KVZ_${r}_$m" $M14 $TASK "$(ratio $r)" kvzip $mode repeat para14b_KVZ "$t" "--mem=120G" "$g" "$S14"
  done
done
echo "${n} jobs  N=${N}  account=${ACCT}  partitions=${PARTS}${DRYRUN:+  (dry run, nothing submitted)}"
