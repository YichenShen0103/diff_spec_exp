#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 || ! -d "$1/v1/llada" ]]; then
  echo "Usage: $0 /path/to/Fast-dLLM" >&2
  exit 2
fi

repo=$(cd "$1" && pwd)
llada_dir="$repo/v1/llada"
tasks=${FAST_DLLM_TASKS:-gsm8k,humaneval}
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=true

IFS=',' read -r -a task_list <<< "$tasks"
for task in "${task_list[@]}"; do
  case "$task" in
    gsm8k)
      accelerate launch eval_llada.py --tasks gsm8k --num_fewshot 5 --limit 200 \
        --confirm_run_unsafe_code --model llada_dist \
        --model_args model_path=GSAI-ML/LLaDA-8B-Instruct,gen_length=256,steps=256,block_length=32,use_cache=True,threshold=0.9,show_speed=True \
        --output_path "$llada_dir/evals_results/dlmsd_prefix/gsm8k" --log_samples
      accelerate launch eval_llada.py --tasks gsm8k --num_fewshot 5 \
        --confirm_run_unsafe_code --model llada_dist \
        --model_args model_path=GSAI-ML/LLaDA-8B-Instruct,gen_length=256,steps=256,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True \
        --output_path "$llada_dir/evals_results/dlmsd_dual/gsm8k" --log_samples
      ;;
    humaneval)
      accelerate launch eval_llada.py --tasks humaneval \
        --confirm_run_unsafe_code --model llada_dist \
        --model_args model_path=GSAI-ML/LLaDA-8B-Instruct,gen_length=256,steps=256,block_length=32,use_cache=True,show_speed=True \
        --output_path "$llada_dir/evals_results/dlmsd_prefix/humaneval" --log_samples
      accelerate launch eval_llada.py --tasks humaneval \
        --confirm_run_unsafe_code --model llada_dist \
        --model_args model_path=GSAI-ML/LLaDA-8B-Instruct,gen_length=256,steps=256,block_length=32,use_cache=True,dual_cache=True,threshold=0.9,show_speed=True \
        --output_path "$llada_dir/evals_results/dlmsd_dual/humaneval" --log_samples
      ;;
    *)
      echo "Unsupported official reference task: $task" >&2
      exit 2
      ;;
  esac
done
