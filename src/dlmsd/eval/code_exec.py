from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path


_CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", flags=re.IGNORECASE | re.DOTALL)


def extract_code(text: str) -> str:
    match = _CODE_BLOCK.search(text)
    return match.group(1).strip() if match else text.strip()


def _prompt_imports(prompt: str) -> str:
    return "\n".join(line for line in prompt.splitlines() if line.startswith(("import ", "from ")))


def build_humaneval_program(prompt: str, completion: str, test: str, entry_point: str) -> str:
    code = extract_code(completion)
    if re.search(rf"^\s*def\s+{re.escape(entry_point)}\s*\(", code, flags=re.MULTILINE):
        program = "\n".join(part for part in (_prompt_imports(prompt), code) if part)
    else:
        program = prompt + code
    return f"{program}\n\n{test}\n\ncheck({entry_point})\n"


def run_python(program: str, timeout_s: float = 10.0) -> bool:
    with tempfile.TemporaryDirectory(prefix="dlmsd-code-") as directory:
        program_path = Path(directory) / "submission.py"
        program_path.write_text(program, encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, "-I", str(program_path)],
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        return result.returncode == 0


def humaneval_correct(example: dict, completion: str, timeout_s: float = 10.0) -> bool:
    program = build_humaneval_program(
        example["prompt"], completion, example["test"], example["entry_point"]
    )
    return run_python(program, timeout_s)
