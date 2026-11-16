#!/bin/bash
# Sequence-paragraph reconstruction (contin_seq8k, 2026-11-11) grid on torch. Run from the repo root on the
# login node. Same grid and prompts as experiments/submit_para_grid.sh, except:
#   - dataset contin_seq8k (experiments/make_seq_data.py --steps add2,mul2): the 30 contin_para8k documents with
#     5 of 10 target paragraphs replaced by a rule + 20 numbers (76 add2 = +a, 74 mul2 = x m + c, last 2 digits)
#   - the CoT stage is greedy too (COT_GREEDY=1): the calibration (experiments/seq_calib.py) was greedy, and a
#     sampled CoT slips on 20 chained steps
#   - CoT prompt rebuildrule = the paragraph run's rebuild prompt + one sentence asking to work rule-generated
#     numbers out step by step (qa_evaluator._PROMPT_MODE_INSTRUCTION)
#   - COT_CEILING 3072 (calibration: mul2 CoT ~1,250 tokens with the rule given; recalling it costs more)
#   - time limits ~2-3x the paragraph run's measured times (2026-11-10: 4B 1x 10 min, 4B compressed no-CoT <= 58,
#     CoT <= 105; 14B <= 35), scaled for CoTs ~2x longer on the sequence windows
#   - results under seq_* (job names s4_* / s14_*), so nothing of the paragraph run is touched
#
#   DRYRUN=1 bash experiments/submit_seq_grid.sh     # print the sbatch lines only
#   bash experiments/submit_seq_grid.sh              # submit
#   ONLY="s4_1x_imm s4_1x_reb" bash ...              # submit only these job names (smoke test)
#   SKIP="..." bash ...                              # submit all but these
#   MODES=rebuildrule2 CEILING=4096 ONLY="s4_R_16_reb2 s4_KVZ_16_reb2" bash ...   # 2026-11-12 second CoT pass
#
#   Qwen3-4B-Instruct-2507        1x, floor, AM-R / AM-SS / KVZ-R at 4x, 8x, 16x   22 jobs
#   Qwen3-14B (thinking off)      1x, floor, KVZ-R at 4x, 8x, 16x                  10 jobs
# Immediate compressed cells also compute the teacher-forced gold log-perplexity (GOLDPPL=1).
set -eo pipefail
N="${N:-30}"
ACCT="${ACCT:-torch_pr_219_gdurett}"
PARTS="${PARTS:-b200_gdurett}"
TASK=contin_seq8k
M4=Qwen/Qwen3-4B-Instruct-2507
M14=Qwen/Qwen3-14B
# Qwen3-14B's generation_config holds its thinking-mode sampling (0.6 / top-p 0.95); with thinking off,
# Qwen recommends 0.7 / 0.8 / 20 -- the 4B-Instruct defaults -- so both models' CoT samples the same way.
S14=",TEMP=0.7,TOP_P=0.8,TOP_K=20"
n=0
submit() {   # name model task ratio method mode qcfg outroot time sbatch-extra goldppl extra-exports
  local cmd="sbatch --parsable --job-name=$1 --account=${ACCT} --partition=${PARTS} --time=$9 ${10} \
--export=ALL,VLLM_ATTENTION_BACKEND=FLASH_ATTN,MODEL=$2,TASK=$3,TARGET_SIZE=$4,METHOD=$5,COT_PROMPT=$6,\
COT_MODE=reason,COT_CEILING=${CEILING:-3072},ANSWER_GREEDY=1,COT_GREEDY=1,N=${N},OUTROOT=$8,QUERY_CONFIG=$7,GOLDPPL=${11:-0}${12} \
slurm/chain_torch.sh"
  case " ${SKIP:-} " in *" $1 "*) echo "skip $1"; return ;; esac
  if [ -n "${ONLY:-}" ]; then case " ${ONLY} " in *" $1 "*) ;; *) return ;; esac; fi
  n=$((n + 1))
  if [ -n "${DRYRUN:-}" ]; then echo "$cmd"; else echo "$1 $(eval "$cmd")"; fi
}
ratio() { case $1 in 4) echo 0.25 ;; 8) echo 0.125 ;; 16) echo 0.0625 ;; esac; }

for mode in ${MODES:-immediate rebuildrule}; do
  case $mode in immediate) m=imm ;; rebuildrule) m=reb ;; rebuildrule2) m=reb2 ;; *) m=$mode ;; esac
  # ---- Qwen3-4B-Instruct-2507 ------------------------------------------------------------------
  t1=$([ $mode = immediate ] && echo 00:45:00 || echo 01:00:00)
  submit "s4_1x_$m"    $M4 $TASK        1.0 original $mode repeat seq_1x "$t1" "--mem=120G --cpus-per-task=12"
  submit "s4_floor_$m" $M4 ${TASK}_noctx 1.0 original $mode repeat seq_1x "$t1" "--mem=120G --cpus-per-task=12"
  for r in 4 8 16; do
    t=$([ $mode = immediate ] && echo 02:00:00 || echo 05:00:00)
    g=$([ $mode = immediate ] && echo 1 || echo 0)
    submit "s4_R_${r}_$m"   $M4 $TASK "$(ratio $r)" am    $mode repeat     seq_R   "$t" "" "$g"
    submit "s4_SS_${r}_$m"  $M4 $TASK "$(ratio $r)" am    $mode self-study seq_SS  "$t" "" "$g"
    submit "s4_KVZ_${r}_$m" $M4 $TASK "$(ratio $r)" kvzip $mode repeat     seq_KVZ "$t" "" "$g"
  done
  # ---- Qwen3-14B (thinking off; same prompts as the 4B) -----------------------------------------
  t1=$([ $mode = immediate ] && echo 01:00:00 || echo 01:30:00)
  submit "s14_1x_$m"    $M14 $TASK        1.0 original $mode repeat seq14b_1x "$t1" "--mem=160G --cpus-per-task=12" 0 "$S14"
  submit "s14_floor_$m" $M14 ${TASK}_noctx 1.0 original $mode repeat seq14b_1x "$t1" "--mem=160G --cpus-per-task=12" 0 "$S14"
  for r in 4 8 16; do
    t=$([ $mode = immediate ] && echo 01:00:00 || echo 03:00:00)
    g=$([ $mode = immediate ] && echo 1 || echo 0)
    submit "s14_KVZ_${r}_$m" $M14 $TASK "$(ratio $r)" kvzip $mode repeat seq14b_KVZ "$t" "--mem=120G" "$g" "$S14"
  done
done
echo "${n} jobs  N=${N}  account=${ACCT}  partitions=${PARTS}${DRYRUN:+  (dry run, nothing submitted)}"
