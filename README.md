# dlm-tree-sd

Research code for retrieval-based tree speculative decoding with LLaDA-8B-Instruct.

## Environment

The reference environment uses Python 3.9 or newer, PyTorch 2.3 or newer, and Transformers 4.38.2. Install the package in the project's conda environment with `pip install -e '.[dev]'`. The model loader uses the upstream LLaDA Transformers implementation with `trust_remote_code=True`. The checkpoint is `GSAI-ML/LLaDA-8B-Instruct`.

The runner expects one CUDA device with enough memory for the bf16 checkpoint. It reads the tokenizer's EOS and EOT ids and checks them against the LLaDA v1 ids before decoding.

## M0 baselines

Run the project's vanilla baseline on the first 50 GSM8K test samples:

```bash
python scripts/run_eval.py --method configs/methods/vanilla.yaml eval.dataset=gsm8k eval.split=test eval.limit=50
```

Run threshold Fast-dLLM without a cache on the first 200 GSM8K test samples:

```bash
python scripts/run_eval.py --method configs/methods/fastdllm_none.yaml eval.dataset=gsm8k eval.split=test eval.limit=200
```

Run the same threshold baseline on all HumanEval samples:

```bash
python scripts/run_eval.py --method configs/methods/fastdllm_none.yaml eval.dataset=humaneval eval.split=test eval.limit=null
```

Output folders contain the merged `config.yaml`, `summary.json`, `git_commit.txt`, `run.log`, and `samples.jsonl`. The latter is ignored by git because benchmark sample output can be large.

Summarize completed runs and compute speedup against a baseline directory:

```bash
python scripts/summarize.py outputs/20261209_* --baseline outputs/20261209_gsm8k_vanilla_none
```

## M1 patched model and cache modes

The evaluation runner loads the in-repository LLaDA implementation so explicit RoPE
positions, boolean attention masks, selected logits rows, and rotated KV rows use the
same forward contract. Point `model.name` at a local checkpoint when one is available;
`none`, `prefix`, and `dual` cache modes are supported:

```bash
python scripts/run_eval.py --method configs/methods/fastdllm_dual.yaml \
  model.name=.local-eval/llada eval.dataset=gsm8k eval.split=test eval.limit=200
```

Run the numerical model and decoding checks with:

```bash
PYTHONPATH=src python -m pytest -q tests/ -m 'not gpu'
PYTHONPATH=src python -m pytest -q -m gpu tests/test_model_patch.py
```

Set `LLADA_CHECKPOINT` to the local model directory to run the bf16 checkpoint
equivalence test; it skips when CUDA or the checkpoint is unavailable.

## M2 gap statistics

Run the two-pass GSM8K dev analysis (threshold 0.9, no cache, 200 samples):

```bash
python scripts/run_gap_stats.py --method configs/methods/fastdllm_none.yaml
```

The script compares the first-pass outputs with the hooked replay, excludes
mismatched trajectories from gap statistics, and writes aggregate statistics
to `gap_stats.json` plus per-step/per-gap records to `gap_events.jsonl`.
First-pass outputs are cached with a config fingerprint so interrupted runs can
resume without regenerating completed samples.

## M3 fidelity

Run the fixed GSM8K dev-50 fidelity comparison with greedy Fast-dLLM,
threshold 0.9, and no KV cache:

```bash
python scripts/run_fidelity.py --method configs/methods/fastdllm_none.yaml
```

The run stores aggregate exact-vs-layout metrics in `fidelity.json`; sampled
pre-step states and per-snapshot measurements are kept locally in ignored
`snapshots.jsonl` and `fidelity_events.jsonl` files. The implemented
`simsd_chain` mask follows §8.5 of the implementation specification. The
currently published SimSD-release source targets SDAR block-causal verification
and does not expose a directly comparable LLaDA chain layout; this mismatch is
recorded as `TODO(spec)` rather than silently substituting a different design.

## Official Fast-dLLM reference

Clone [NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM) and install its `v1/requirements.txt` into a compatible environment. The upstream LLaDA evaluation commands use GSM8K 5-shot and HumanEval 0-shot prompts. GSM8K is limited to 200 examples. The project's own runner uses the prompts in the implementation specification, so retain the two result sets as separate evaluation protocols.

```bash
git clone https://github.com/NVlabs/Fast-dLLM.git /tmp/Fast-dLLM
bash scripts/run_official_fastdllm_reference.sh /tmp/Fast-dLLM
```

The script runs the upstream LLaDA evaluation for prefix cache and dual cache with threshold 0.9 on GSM8K and HumanEval. It accepts `FAST_DLLM_TASKS=gsm8k,humaneval` or a single task to narrow the run.
