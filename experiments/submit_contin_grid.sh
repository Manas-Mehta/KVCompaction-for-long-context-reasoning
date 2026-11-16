#!/bin/bash
# Document-reconstruction (contin8k) small grid on torch. Run from the repo root on the login node.
#
#   DRYRUN=1 bash experiments/submit_contin_grid.sh     # print the sbatch lines only
#   bash experiments/submit_contin_grid.sh              # submit
#
# 16 jobs, N documents each (default 30 = 10 academic, 10 legal, 10 code; ~297 windows):
#   1x (full cache, vLLM)  and  floor (contin8k_noctx: no document)      x {immediate, long}
#   AM-R (am/repeat), AM-SS (am/self-study), KVZ-R (kvzip)  x {16x, 64x} x {immediate, long}
# Immediate compressed cells also compute the teacher-forced gold-continuation NLL under
# compressed / full / no context (GOLDPPL=1). Greg's B200 partition first, H200 as fallback.
# VLLM_ATTENTION_BACKEND=FLASH_ATTN: vLLM's default Blackwell backend needs a compiler the nodes lack.
set -eo pipefail
N="${N:-30}"
ACCT="${ACCT:-torch_pr_219_gdurett}"
PARTS="${PARTS:-b200_gdurett,h200_courant,h200_public}"
BIG="--mem=120G --cpus-per-task=12"
n=0
submit() {   # name task ratio method mode qcfg outroot time extra goldppl
  local cmd="sbatch --parsable --job-name=$1 --account=${ACCT} --partition=${PARTS} --time=$8 $9 \
--export=ALL,VLLM_ATTENTION_BACKEND=FLASH_ATTN,TASK=$2,TARGET_SIZE=$3,METHOD=$4,COT_PROMPT=$5,COT_MODE=reason,\
COT_CEILING=2048,N=${N},OUTROOT=$7,QUERY_CONFIG=$6,GOLDPPL=${10:-0} slurm/chain_torch.sh"
  n=$((n + 1))
  if [ -n "${DRYRUN:-}" ]; then echo "$cmd"; else echo "$1 $(eval "$cmd")"; fi
}
for mode in immediate long; do
  t=$([ $mode = long ] && echo 04:00:00 || echo 02:00:00)
  submit "ct_1x_${mode:0:3}"    contin8k       1.0 original "$mode" repeat contin_1x "$t" "$BIG"
  submit "ct_floor_${mode:0:3}" contin8k_noctx 1.0 original "$mode" repeat contin_1x "$t" "$BIG"
done
for r in 16 64; do
  ts=$([ $r = 16 ] && echo 0.0625 || echo 0.015625)
  for mode in immediate long; do
    t=$([ $mode = long ] && echo 06:00:00 || echo 03:00:00)
    g=$([ $mode = immediate ] && echo 1 || echo 0)
    submit "ct_R_${r}_${mode:0:3}"   contin8k "$ts" am    "$mode" repeat     contin_R   "$t" "" "$g"
    submit "ct_SS_${r}_${mode:0:3}"  contin8k "$ts" am    "$mode" self-study contin_SS  "$t" "" "$g"
    submit "ct_KVZ_${r}_${mode:0:3}" contin8k "$ts" kvzip "$mode" repeat     contin_KVZ "$t" "" "$g"
  done
done
echo "${n} jobs  N=${N}  account=${ACCT}  partitions=${PARTS}${DRYRUN:+  (dry run, nothing submitted)}"
