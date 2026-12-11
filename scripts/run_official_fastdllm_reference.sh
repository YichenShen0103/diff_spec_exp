#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -d "$1/v1/llada" ]]; then
  echo "Usage: $0 /path/to/Fast-dLLM" >&2
  exit 2
fi

repo=$(cd "$1" && pwd)
llada_dir="$repo/v1/llada"
project_root=$(cd "$(dirname "$0")/.." && pwd)
model_path=${LLADA_MODEL_PATH:-"$project_root/.local-eval/LLaDA-8B-Instruct"}
cd "$llada_dir"
tasks=${FAST_DLLM_TASKS:-gsm8k,humaneval}
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true

IFS=',' read -r -a task_list <<< "$tasks"
for task in "${task_list[@]}"; do
  case "$task" in
    gsm8k)
      python eval_llada.py --tasks gsm8k --num_fewshot 5 --limit 200 \
        --confirm_run_unsafe_code --model llada_dist \
        --model_args model_path="$model_path",gen_length=256,steps=256,block_length=32,use_cache=True,threshold=0.9,show_speed=True \
        --output_path "$llada_dir/evals_results/dlmsd_prefix_m0_retry/gsm8k" --log_samples
      python eval_llada.py --tasks gsm8k --num_fewshot 5 \
        --limit 200 --confirm_run_unsafe_code --model llada_dist \
        --model_args model_path="$model_path",gen_length=256,steps=256,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True \
        --output_path "$llada_dir/evals_results/dlmsd_dual_m0_retry/gsm8k" --log_samples
      ;;
    humaneval)
      python eval_llada.py --tasks humaneval \
        --confirm_run_unsafe_code --model llada_dist \
        --model_args model_path="$model_path",gen_length=256,steps=256,block_length=32,use_cache=True,threshold=0.9,show_speed=True \
        --output_path "$llada_dir/evals_results/dlmsd_prefix_m0_retry/humaneval" --log_samples
      python eval_llada.py --tasks humaneval \
        --confirm_run_unsafe_code --model llada_dist \
        --model_args model_path="$model_path",gen_length=256,steps=256,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True \
        --output_path "$llada_dir/evals_results/dlmsd_dual_m0_retry/humaneval" --log_samples
      ;;
    *)
      echo "Unsupported official reference task: $task" >&2
      exit 2
      ;;
  esac
done
