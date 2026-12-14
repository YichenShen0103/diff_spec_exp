"""Interleaved GSM8K dev comparison, separate v2 tables, a single local model."""
from __future__ import annotations

import argparse
import json
import random
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from dlmsd.decoding.engine import generate
from dlmsd.eval.datasets import load_examples, load_gsm8k_train
from dlmsd.eval.gsm8k import extract_answer, is_correct
from dlmsd.eval.metrics import summarize_samples
from dlmsd.eval.runner import _load_model, _make_drafter, _prompt_ids
from dlmsd.utils.config import load_config
from dlmsd.utils.seed import seed_everything

ROOT = Path(__file__).resolve().parents[1]
# name -> base threshold, extra cap, template, allow efficient SDPA
CASES = {
    'base09': (0.9, 0, 'fork5', True),
    'base08': (0.8, 0, 'fork5', True),
    'off32': (0.9, 32, 'fork5', False),
    # 'on16': (0.9, 16, 't16', True),
    'on32': (0.9, 32, 'fork5', True),
    # 'on48': (0.9, 48, 't16', True),
    'on96': (0.9, 96, 'fork5', True),
    # 'small8_32': (0.9, 32, 'small8', True),
    # 'root6_32': (0.9, 32, 'root6', True),
}


def config_for(name, checkpoint, device, length, limit):
    tau, cap, template, efficient = CASES[name]
    method = 'ours_mix_v2' if cap else 'fastdllm_dual'
    cfg = load_config('configs/methods/' + method + '.yaml', [
        'decode.cache=dual', f'decode.gen_length={length}', f'decode.tau_base={tau}',
        f'drafter.template={template}', f'drafter.max_extra_tokens={cap}',
        'eval.dataset=gsm8k', 'eval.split=dev', f'eval.limit={limit}',
        'eval.warmup=3', 'eval.warmup_source=gsm8k_train', 'eval.warmup_start=200',
        'debug.profile=false',
    ], ROOT)
    cfg['model'].update(name=str(checkpoint), device=device)
    cfg['allow_efficient_sdp'] = efficient
    return cfg


def summarize(rows):
    summary = {}
    for name, samples in rows.items():
        s = summarize_samples(samples, 'gsm8k', name)
        s['ms_per_step'] = 1000 * s['mean_time_s'] / s['mean_nfe']
        s['p90_s'] = float(np.percentile([x['time_s'] for x in samples], 90))
        extras = [e for x in samples for e in x.get('extras_per_forward', [])]
        s['pct_steps_gt32'] = 100 * sum(e > 32 for e in extras) / max(1, len(extras))
        summary[name] = s
    print('case       acc     NFE  TPF_eff   ms/step  tok/s  s/item  p90_s  avg_E  %E>32  vs09  vs08')
    for name, s in summary.items():
        ratios = [s['tok_per_s'] / summary[b]['tok_per_s']
                  if b in summary and summary[b]['tok_per_s'] else float('nan')
                  for b in ('base09', 'base08')]
        print(f"{name:10} {s['accuracy']:.3f} {s['mean_nfe']:6.2f} {s['tpf_eff']:7.3f} "
              f"{s['ms_per_step']:8.2f} {s['tok_per_s']:6.1f} {s['mean_time_s']:7.3f} "
              f"{s['p90_s']:6.3f} {s['mean_extras_per_forward']:6.2f} {s['pct_steps_gt32']:6.1f} "
              f"{ratios[0]:5.2f} {ratios[1]:5.2f}")
    paired = {}
    if 'on32' in rows:
        for name, samples in rows.items():
            if name == 'on32':
                continue
            assert [x['id'] for x in samples] == [x['id'] for x in rows['on32']]
            pairs = list(zip(rows['on32'], samples))
            p = {
                'n': len(pairs),
                'changed_text': sum(x['output_text'] != y['output_text'] for x, y in pairs),
                'changed_answer': sum(x['prediction'] != y['prediction'] for x, y in pairs),
                'on32_only_correct': sum(x['correct'] and not y['correct'] for x, y in pairs),
                'other_only_correct': sum(y['correct'] and not x['correct'] for x, y in pairs),
                'median_s_saved_by_on32': float(np.median([y['time_s'] - x['time_s'] for x, y in pairs])),
            }
            paired[name] = p
            print('on32 vs', name, p)
    return {'cases': summary, 'on32_vs': paired}


def evaluate(configs, bundle, warm, examples, out):
    model, tokenizer, special, eos = bundle
    drafters = {name: _make_drafter(model, cfg) for name, cfg in configs.items()}
    rows = {name: [] for name in configs}
    order = list(configs)
    rng = random.Random(42)
    saved = torch.backends.cuda.mem_efficient_sdp_enabled()
    try:
        with (out / 'samples.jsonl').open('x', encoding='utf-8') as stream:
            for warming, items in ((True, warm), (False, examples)):
                for i, ex in enumerate(items):
                    prompt = _prompt_ids(tokenizer, ex, 'gsm8k')
                    rng.shuffle(order)
                    for slot, name in enumerate(order):
                        cfg = configs[name]
                        torch.backends.cuda.enable_mem_efficient_sdp(cfg['allow_efficient_sdp'])
                        # generate resets per-sample marginals. Each v2 arm keeps its own EMA tables.
                        text, metrics = generate(model, prompt, cfg, tokenizer, special, eos,
                                                 drafter=drafters[name])
                        if warming:
                            continue
                        answer = extract_answer(text)
                        record = dict(metrics, id=ex['id'], case=name, slot=slot, prompt_len=len(prompt),
                                      output_text=text, prediction=answer, correct=is_correct(answer, ex['gold']))
                        rows[name].append(record)
                        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
                        stream.flush()
                    print('warm' if warming else 'dev', i+1, '/', len(items), flush=True)
    finally:
        torch.backends.cuda.enable_mem_efficient_sdp(saved)
    summary = summarize(rows)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('.local-eval/llada'))
    parser.add_argument('--cuda', type=int, default=0)
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--length', type=int, default=512)
    parser.add_argument('--cases', nargs='+', choices=list(CASES),
                        default=['base09', 'base08', 'off32', 'on32', 'on96'])
    args = parser.parse_args()
    if not args.checkpoint.is_dir() or not 1 <= args.limit <= 200 or args.length < 1:
        parser.error('need a local checkpoint, 1–200 dev examples and positive length')
    if len(set(args.cases)) != len(args.cases):
        parser.error('duplicate case')
    torch.cuda.set_device(args.cuda)
    configs = {key: config_for(key, args.checkpoint.resolve(), f'cuda:{args.cuda}', args.length,
                               args.limit) for key in args.cases}
    first = next(iter(configs.values()))
    seed_everything(first['eval']['seed'])
    warm = load_gsm8k_train(200, 3)
    examples = load_examples('gsm8k', 'dev', args.limit)
    if len(warm) != 3 or len(examples) != args.limit:
        raise RuntimeError('incomplete GSM8K split')
    questions = {' '.join(x['question'].split()) for x in warm}
    if len(questions) != len(warm) or any(' '.join(x['question'].split()) in questions for x in examples):
        raise RuntimeError('duplicate or overlapping warmup prompts')
    out = ROOT / 'outputs' / datetime.now().strftime('dual_ab_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    manifest = dict(configs=configs, torch=torch.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(), order_seed=42, warm_ids=[x['id'] for x in warm])
    if (ROOT / '.git').exists():
        manifest['revision'] = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                              capture_output=True, text=True).stdout.strip()
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    evaluate(configs, _load_model(first), warm, examples, out)


if __name__ == '__main__':
    main()
