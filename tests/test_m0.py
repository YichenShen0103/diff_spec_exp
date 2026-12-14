import unittest
from types import SimpleNamespace

import torch

from dlmsd.decoding.vanilla import choose_commits
from dlmsd.decoding.engine import generate
from dlmsd.eval.code_exec import build_humaneval_program, extract_code
from dlmsd.eval.datasets import make_gsm8k_message, make_user_message
from dlmsd.eval.gsm8k import extract_answer, is_correct
from dlmsd.eval.metrics import summarize_samples
from dlmsd.utils.config import _parse_override


class GSM8KScoringTests(unittest.TestCase):
    def test_last_nested_boxed_answer(self):
        self.assertEqual(extract_answer(r"First \\boxed{1}, then \\boxed{\frac{2}{2}}"), r"\frac{2}{2}")

    def test_last_boxed_and_numeric_fallback(self):
        self.assertEqual(extract_answer(r"work 12; final \\boxed{1,234.}"), "1234")
        self.assertEqual(extract_answer("result was 4, then -12.5"), "-12.5")

    def test_numeric_tolerance(self):
        self.assertTrue(is_correct("1.0000001", "1"))
        self.assertFalse(is_correct(None, "1"))


class HumanEvalPromptTests(unittest.TestCase):
    def test_gsm8k_fewshot_prompt_contains_demonstration_answers(self):
        prompt = make_gsm8k_message(
            {"question": "Target?"},
            [{"question": "Example?", "answer": r"Work. \\boxed{2}"}],
        )
        self.assertLess(prompt.index("Question: Example?"), prompt.index("Question: Target?"))
        self.assertIn("Answer: Work.", prompt)
        self.assertTrue(prompt.endswith("Answer:"))

    def test_gsm8k_shots_skip_eval_and_warmup_ids_and_duplicate_text(self):
        from unittest.mock import patch
        from dlmsd.eval.datasets import load_gsm8k_demonstrations

        questions = ["eval", "warm", "  warm  ", "a", " a ", "b", "c", "d", "e"]
        train = [{"question": q, "answer": "solution"} for q in questions]
        with patch("datasets.load_dataset", return_value=train) as loader:
            shots = load_gsm8k_demonstrations(
                5, 0, [{"id": "gsm8k-dev-0", "question": "eval alias"}],
                [{"id": "gsm8k-train-1", "question": "warm"}],
            )
        loader.assert_called_once_with("openai/gsm8k", "main", split="train")
        self.assertEqual([s["question"] for s in shots], list("abcde"))

    def test_extracts_first_python_block(self):
        self.assertEqual(extract_code("text\n```python\ndef f():\n    return 1\n```\n```py\nx=2\n```"), "def f():\n    return 1")

    def test_program_uses_imports_when_completion_defines_entry_point(self):
        program = build_humaneval_program(
            "from math import sqrt\n\ndef f(x):\n    \"\"\"doc\"\"\"\n",
            "```python\ndef f(x):\n    return sqrt(x)\n```",
            "def check(candidate):\n    assert candidate(4) == 2",
            "f",
        )
        self.assertIn("from math import sqrt", program)
        self.assertNotIn('"""doc"""', program)
        self.assertTrue(program.endswith("check(f)\n"))

    def test_gsm8k_prompt_matches_spec(self):
        prompt = make_user_message({"question": "How many?"}, "gsm8k")
        self.assertEqual(prompt, "How many?\nPlease reason step by step, and put your final answer within \\boxed{}.")


class BaselineMetricTests(unittest.TestCase):
    def test_threshold_always_includes_highest_confidence(self):
        selected, tokens = choose_commits(
            torch.tensor([7, 8, 9]), torch.tensor([0.1, 0.8, 0.2]), "threshold", 0.9
        )
        self.assertEqual(selected.tolist(), [1])
        self.assertEqual(tokens.tolist(), [8])

    def test_vanilla_commits_one_and_breaks_ties_leftmost(self):
        selected, tokens = choose_commits(
            torch.tensor([7, 8, 9]), torch.tensor([0.8, 0.8, 0.1]), "vanilla_top1", 0.9
        )
        self.assertEqual(selected.tolist(), [0])
        self.assertEqual(tokens.tolist(), [7])

    def test_summary_uses_micro_averaged_tpf(self):
        summary = summarize_samples(
            [
                {"nfe": 2, "n_committed": 4, "n_eff": 3, "time_s": 1.0, "correct": True},
                {"nfe": 1, "n_committed": 2, "n_eff": 2, "time_s": 1.0, "correct": False},
            ],
            "gsm8k",
            "threshold",
        )
        self.assertAlmostEqual(summary["tpf"], 2.0)
        self.assertAlmostEqual(summary["accuracy"], 0.5)

    def test_cli_override_types(self):
        self.assertEqual(_parse_override("0.9"), 0.9)
        self.assertIsNone(_parse_override("null"))
        self.assertIs(_parse_override("false"), False)


class EngineSmokeTests(unittest.TestCase):
    class FakeModel:
        def __init__(self, token, vocab_size=8):
            self.token = token
            self.vocab_size = vocab_size

        def __call__(self, input_ids, logits_rows, use_cache=False, **kwargs):
            logits = torch.zeros((len(logits_rows), self.vocab_size), device=input_ids.device)
            logits[..., self.token] = 20.0
            return SimpleNamespace(logits=logits, attn_key_values=None)

    class FakeTokenizer:
        def decode(self, token_ids, skip_special_tokens=True):
            return ",".join(str(token) for token in token_ids)

    def _config(self, rule, gen_length=4, block_length=2, early_stop=False):
        return {
            "model": {"device": "cpu", "mask_id": 7},
            "decode": {
                "cache": "none",
                "gen_length": gen_length,
                "block_length": block_length,
                "base_rule": rule,
                "tau_base": 0.9,
                "early_stop": early_stop,
            },
        }

    def test_vanilla_runs_one_forward_per_generated_token(self):
        text, metrics = generate(
            self.FakeModel(2), [1], self._config("vanilla_top1"), self.FakeTokenizer(), {6}, 6
        )
        self.assertEqual(text, "2,2,2,2")
        self.assertEqual(metrics["nfe"], 4)
        self.assertEqual(metrics["n_committed"], 4)

    def test_threshold_runs_one_forward_per_block(self):
        text, metrics = generate(
            self.FakeModel(2), [1], self._config("threshold"), self.FakeTokenizer(), {6}, 6
        )
        self.assertEqual(text, "2,2,2,2")
        self.assertEqual(metrics["nfe"], 2)
        self.assertEqual(metrics["n_committed"], 4)

    def test_early_stop_truncates_output_at_eot(self):
        text, metrics = generate(
            self.FakeModel(3), [1], self._config("threshold", early_stop=True), self.FakeTokenizer(), {6, 3}, 6
        )
        self.assertEqual(text, "")
        self.assertEqual(metrics["nfe"], 1)
        self.assertEqual(metrics["n_committed"], 2)
        self.assertEqual(metrics["n_eff"], 0)


if __name__ == "__main__":
    unittest.main()
