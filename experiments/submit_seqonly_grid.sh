#!/bin/bash
# Sequences-only reconstruction (contin_seqonly8k, 2026-11-12) grid on torch. Run from the repo root on the
# login node. Same machinery as experiments/submit_seq_grid.sh, except:
#   - dataset contin_seqonly8k (experiments/make_seqonly_data.py): 30 documents of 66 sequence paragraphs each,
#     20 asked per document (600 windows, 300 add / 300 multiply)
#   - methods AM-R and KVZ-R only (AM-SS dropped 2026-11-12), ratios 2x-32x
#   - CoT prompt rebuildrule2 (rule sentence first, recompute, recomputed list wins), ceiling 4096
#   - both stages greedy, as before; immediate compressed cells save the gold perplexity (rule survival)
#   - time limits ~2x the contin_seq8k measured times (twice the windows): 4B no-CoT <= 40 min, CoT <= 90;
#     14B <= 56
#   - results under seqo_* (job names o4_* / o14_*)
#
#   DRYRUN=1 bash experiments/submit_seqonly_grid.sh ; ONLY="o4_1x_imm o4_1x_reb2" bash ... ; SKIP="..." bash ...
#
#   Qwen3-4B-Instruct-2507   1x, floor, AM-R / KVZ-R at 2x, 4x, 8x, 16x, 32x   24 jobs
#   Qwen3-14B (thinking off) 1x, floor, KVZ-R at 2x-32x                        14 jobs
set -eo pipefail
N="${N:-30}"
ACCT="${ACCT:-torch_pr_219_gdurett}"
PARTS="${PARTS:-b200_gdurett}"
TASK=contin_seqonly8k
M4=Qwen/Qwen3-4B-Instruct-2507
M14=Qwen/Qwen3-14B
S14=",TEMP=0.7,TOP_P=0.8,TOP_K=20"   # inert under COT_GREEDY/ANSWER_GREEDY, kept for parity with the seq grid
n=0
submit() {   # name model task ratio method mode qcfg outroot time sbatch-extra goldppl extra-exports
  local cmd="sbatch --parsable --job-name=$1 --account=${ACCT} --partition=${PARTS} --time=$9 ${10} \
--export=ALL,VLLM_ATTENTION_BACKEND=FLASH_ATTN,MODEL=$2,TASK=$3,TARGET_SIZE=$4,METHOD=$5,COT_PROMPT=$6,\
COT_MODE=reason,COT_CEILING=${CEILING:-4096},ANSWER_GREEDY=1,COT_GREEDY=1,N=${N},OUTROOT=$8,QUERY_CONFIG=$7,GOLDPPL=${11:-0}${12} \
slurm/chain_torch.sh"
  case " ${SKIP:-} " in *" $1 "*) echo "skip $1"; return ;; esac
  if [ -n "${ONLY:-}" ]; then case " ${ONLY} " in *" $1 "*) ;; *) return ;; esac; fi
  n=$((n + 1))
  if [ -n "${DRYRUN:-}" ]; then echo "$cmd"; else echo "$1 $(eval "$cmd")"; fi
}
ratio() { case $1 in 2) echo 0.5 ;; 4) echo 0.25 ;; 8) echo 0.125 ;; 16) echo 0.0625 ;; 32) echo 0.03125 ;; esac; }

for mode in ${MODES:-immediate rebuildrule2}; do
  case $mode in immediate) m=imm ;; rebuildrule2) m=reb2 ;; rebuildrule3) m=reb3 ;; *) m=$mode ;; esac
  # ---- Qwen3-4B-Instruct-2507 ------------------------------------------------------------------
  t1=$([ $mode = immediate ] && echo 01:00:00 || echo 01:30:00)
  submit "o4_1x_$m"    $M4 $TASK        1.0 original $mode repeat seqo_1x "$t1" "--mem=120G --cpus-per-task=12"
  submit "o4_floor_$m" $M4 ${TASK}_noctx 1.0 original $mode repeat seqo_1x "$t1" "--mem=120G --cpus-per-task=12"
  for r in 2 4 8 16 32; do
    t=$([ $mode = immediate ] && echo 03:00:00 || echo 08:00:00)
    g=$([ $mode = immediate ] && echo 1 || echo 0)
    submit "o4_R_${r}_$m"   $M4 $TASK "$(ratio $r)" am    $mode repeat seqo_R   "$t" "" "$g"
    submit "o4_KVZ_${r}_$m" $M4 $TASK "$(ratio $r)" kvzip $mode repeat seqo_KVZ "$t" "" "$g"
  done
  # ---- Qwen3-14B (thinking off; same prompts as the 4B) -----------------------------------------
  t1=$([ $mode = immediate ] && echo 01:30:00 || echo 02:30:00)
  submit "o14_1x_$m"    $M14 $TASK        1.0 original $mode repeat seqo14b_1x "$t1" "--mem=160G --cpus-per-task=12" 0 "$S14"
  submit "o14_floor_$m" $M14 ${TASK}_noctx 1.0 original $mode repeat seqo14b_1x "$t1" "--mem=160G --cpus-per-task=12" 0 "$S14"
  for r in 2 4 8 16 32; do
    t=$([ $mode = immediate ] && echo 02:00:00 || echo 05:00:00)
    g=$([ $mode = immediate ] && echo 1 || echo 0)
    submit "o14_KVZ_${r}_$m" $M14 $TASK "$(ratio $r)" kvzip $mode repeat seqo14b_KVZ "$t" "--mem=120G" "$g" "$S14"
  done
done
echo "${n} jobs  N=${N}  account=${ACCT}  partitions=${PARTS}${DRYRUN:+  (dry run, nothing submitted)}"
