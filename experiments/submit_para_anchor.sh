#!/bin/bash
# Second CoT pass on contin_para8k (2026-11-10): Qwen3-4B-Instruct-2507, AM-R / AM-SS / KVZ-R at 8x and 16x,
# the "anchor" CoT prompt (qa_evaluator._PROMPT_MODE_INSTRUCTION["anchor"]) with the reasoning decoded
# greedily (COT_GREEDY=1) as well as the answer. Compared against the existing no-CoT (immediate) cells.
# Results land next to the first pass, in .../<ratio>/modeanchor_reason (nothing is overwritten).
#
#   DRYRUN=1 bash experiments/submit_para_anchor.sh   # print the sbatch lines only
#   bash experiments/submit_para_anchor.sh            # submit
#   PROMPT=draftfix bash ...                         # the answer-first-then-fix CoT instead
#   TAG=_bc ACCT=torch_pr_219_courant PARTS=b200_courant bash ...   # a second copy elsewhere: TAG is
#        appended to every job name and OUTROOT, so the copies never share a results directory
#
# Time limits: ~2-2.5x the same cell's rebuild-CoT run on 2026-11-10 (R 61/42 min, SS 75/60, KVZ 67/54).
set -eo pipefail
N="${N:-30}"
ACCT="${ACCT:-torch_pr_219_gdurett}"
PARTS="${PARTS:-b200_gdurett}"
TASK=contin_para8k
TAG="${TAG:-}"
PROMPT="${PROMPT:-anchor}"   # CoT prompt mode: anchor | draftfix (qa_evaluator._PROMPT_MODE_INSTRUCTION)
M4=Qwen/Qwen3-4B-Instruct-2507
n=0
submit() {   # name ratio method qcfg outroot time
  local cmd="sbatch --parsable --job-name=$1${TAG} --account=${ACCT} --partition=${PARTS} --time=$6 \
--export=ALL,VLLM_ATTENTION_BACKEND=FLASH_ATTN,MODEL=${M4},TASK=${TASK},TARGET_SIZE=$2,METHOD=$3,COT_PROMPT=${PROMPT},\
COT_MODE=reason,COT_CEILING=2048,ANSWER_GREEDY=1,COT_GREEDY=1,N=${N},OUTROOT=$5${TAG},QUERY_CONFIG=$4,GOLDPPL=0 \
slurm/chain_torch.sh"
  case " ${SKIP:-} " in *" $1 "*) echo "skip $1"; return ;; esac   # SKIP="p4_R_16_dra ..." (names without TAG)
  n=$((n + 1))
  if [ -n "${DRYRUN:-}" ]; then echo "$cmd"; else echo "$1${TAG} $(eval "$cmd")"; fi
}
submit p4_R_8_${PROMPT:0:3}    0.125  am    repeat     para_R   02:30:00
submit p4_R_16_${PROMPT:0:3}   0.0625 am    repeat     para_R   01:45:00
submit p4_SS_8_${PROMPT:0:3}   0.125  am    self-study para_SS  03:00:00
submit p4_SS_16_${PROMPT:0:3}  0.0625 am    self-study para_SS  02:30:00
submit p4_KVZ_8_${PROMPT:0:3}  0.125  kvzip repeat     para_KVZ 02:30:00
submit p4_KVZ_16_${PROMPT:0:3} 0.0625 kvzip repeat     para_KVZ 02:00:00
echo "${n} jobs  N=${N}  account=${ACCT}  partitions=${PARTS}${DRYRUN:+  (dry run, nothing submitted)}"
