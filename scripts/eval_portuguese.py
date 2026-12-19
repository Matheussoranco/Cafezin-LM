#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from cafezin_lm import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

from compute_bits_per_byte import load_portuguese_corpus

PORTUGUESE_TASKS = {
    "core": [
        "assin_paraphrase",
        "assin_entailment",
        "belebele_por_Latn",
    ],
    "assin2": [
        "assin2_rte",
        "assin2_sts",
    ],
    "faquad": [
        "faquad_nli",
    ],
    "xnli": [
        "xnli",
    ],
    "xquad": [
        "xquad_pt",
    ],
    "flores": [
        "flores_pt-en",
        "flores_en-pt",
        "flores_pt-es",
        "flores_es-pt",
        "flores_pt-fr",
        "flores_fr-pt",
        "flores_pt-de",
        "flores_de-pt",
        "flores_pt-it",
        "flores_it-pt",
    ],
    "perplexity": [
        "wikitext_pt",
        "c4_pt",
    ],
}


def get_all_tasks(groups: list[str] | None = None) -> list[str]:
    if groups is None:
        groups = list(PORTUGUESE_TASKS.keys())
    tasks = []
    for group in groups:
        if group in PORTUGUESE_TASKS:
            tasks.extend(PORTUGUESE_TASKS[group])
    return tasks


def build_lm_eval_command(
    model_path: str,
    tasks: list[str],
    output_dir: Path,
    device: str = "cuda",
    batch_size: str | int = "auto",
    limit: int | None = None,
    num_fewshot: int | None = None,
    include_path: str | None = None,
    model_args: dict[str, Any] | None = None,
) -> list[str]:
    cmd = [
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        build_model_args(model_path, model_args),
        "--tasks",
        ",".join(tasks),
        "--device",
        device,
        "--batch_size",
        str(batch_size),
        "--output_path",
        str(output_dir),
    ]

    if limit is not None:
        cmd.extend(["--limit", str(limit)])

    if num_fewshot is not None:
        cmd.extend(["--num_fewshot", str(num_fewshot)])

    if include_path:
        cmd.extend(["--include_path", include_path])

    return cmd


def build_model_args(model_path: str, extra_args: dict[str, Any] | None = None) -> str:
    args = {
        "pretrained": model_path,
        "trust_remote_code": True,
        "dtype": "bfloat16",
    }
    if extra_args:
        args.update(extra_args)
    return ",".join(f"{k}={v}" for k, v in args.items())


def run_evaluation(
    cmd: list[str], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess:
    run_env = os.environ.copy()
    if env:
        run_env.update(env)

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, env=run_env, capture_output=False, text=True)
    return result


def extract_perplexity(results: dict[str, Any]) -> float | None:
    """Find the perplexity metric in lm_eval results, task-agnostically."""
    for task_metrics in results.get("results", {}).values():
        if not isinstance(task_metrics, dict):
            continue
        for key, value in task_metrics.items():
            if "perplexity" in key.lower() and isinstance(value, (int, float)):
                return float(value)
    return None


def compute_bits_per_utf8_byte(
    model_path: str,
    data_path: str,
    output_dir: Path,
    device: str = "cuda",
    batch_size: str | int = "auto",
    tokenizer_path: str | None = None,
) -> dict[str, float]:
    """Bits-per-UTF-8-byte: perplexity via lm_eval + byte normalization.

    lm_eval supplies the perplexity on wikitext_pt; the UTF-8 byte count comes
    from the local corpus at data_path tokenized with the model's tokenizer.
    """
    cmd = [
        "lm_eval",
        "--model",
        "hf",
        "--model_args",
        build_model_args(model_path),
        "--tasks",
        "wikitext_pt",
        "--device",
        device,
        "--batch_size",
        str(batch_size),
        "--output_path",
        str(output_dir / "perplexity"),
    ]

    result = run_evaluation(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"lm_eval perplexity run failed with return code {result.returncode}")

    results_file = output_dir / "perplexity" / "results.json"
    if not results_file.exists():
        raise FileNotFoundError(f"lm_eval results not found: {results_file}")
    perplexity = extract_perplexity(json.loads(results_file.read_text(encoding="utf-8")))
    if perplexity is None:
        raise ValueError(f"no perplexity metric found in {results_file}")

    if tokenizer_path is None:
        candidate = Path(model_path) / "tokenizer.json"
        if not candidate.exists():
            raise FileNotFoundError(
                f"tokenizer.json not found next to the model ({model_path}); pass --tokenizer-path"
            )
        tokenizer_path = str(candidate)

    tokenizer = Tokenizer(tokenizer_path)
    text = load_portuguese_corpus(data_path)
    ids = tokenizer.encode(text, eos=False)
    if not ids:
        raise ValueError(f"corpus at {data_path} produced no tokens")

    avg_bytes_per_token = len(text.encode("utf-8")) / len(ids)
    bits_per_token = math.log(perplexity) * math.log2(math.e)
    metrics = {
        "perplexity": perplexity,
        "avg_utf8_bytes_per_token": avg_bytes_per_token,
        "bits_per_token": bits_per_token,
        "bits_per_utf8_byte": bits_per_token / avg_bytes_per_token,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "bits_per_byte.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def parse_results(output_dir: Path) -> dict[str, Any]:
    results = {}
    for result_file in output_dir.rglob("results_*.json"):
        with open(result_file) as f:
            data = json.load(f)
            results.update(data.get("results", {}))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Portuguese evaluation tasks")
    parser.add_argument("--model-path", help="Path to model checkpoint")
    parser.add_argument("--output-dir", default="results/portuguese", help="Output directory")
    parser.add_argument(
        "--tasks", help="Comma-separated task names (default: all Portuguese tasks)"
    )
    parser.add_argument("--groups", help="Comma-separated task groups (default: all)")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--batch-size", default="auto", help="Batch size")
    parser.add_argument("--limit", type=int, help="Limit examples per task")
    parser.add_argument("--num-fewshot", type=int, help="Number of few-shot examples")
    parser.add_argument(
        "--include-path", help="Additional task include path (e.g., for eduagarcia fork)"
    )
    parser.add_argument("--model-args", help="Additional model args as JSON")
    parser.add_argument("--list-tasks", action="store_true", help="List available tasks and exit")
    parser.add_argument(
        "--perplexity-only", action="store_true", help="Run only perplexity evaluation"
    )
    parser.add_argument(
        "--compute-bits-per-byte", action="store_true", help="Compute bits-per-UTF-8-byte metric"
    )
    parser.add_argument(
        "--tokenizer-path", help="Path to tokenizer.json (required for --compute-bits-per-byte)"
    )
    parser.add_argument(
        "--bpb-corpus", help="Local corpus (file or dir of .txt) for bits-per-byte normalization"
    )

    args = parser.parse_args()

    if args.list_tasks:
        print("Available Portuguese task groups:")
        for group, tasks in PORTUGUESE_TASKS.items():
            print(f"  {group}: {', '.join(tasks)}")
        print("\nAll tasks:")
        all_tasks = get_all_tasks()
        print(f"  {', '.join(all_tasks)}")
        return 0

    if not args.model_path:
        parser.error("--model-path is required unless --list-tasks is used")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.tasks:
        tasks = [t.strip() for t in args.tasks.split(",")]
    elif args.groups:
        groups = [g.strip() for g in args.groups.split(",")]
        tasks = get_all_tasks(groups)
    else:
        tasks = get_all_tasks()

    print(f"Running {len(tasks)} tasks: {', '.join(tasks)}")

    model_args = json.loads(args.model_args) if args.model_args else None

    if args.perplexity_only or args.compute_bits_per_byte:
        tasks = ["wikitext_pt"]

    cmd = build_lm_eval_command(
        model_path=args.model_path,
        tasks=tasks,
        output_dir=output_dir,
        device=args.device,
        batch_size=args.batch_size,
        limit=args.limit,
        num_fewshot=args.num_fewshot,
        include_path=args.include_path,
        model_args=model_args,
    )

    result = run_evaluation(cmd)

    if args.compute_bits_per_byte:
        if not args.bpb_corpus:
            parser.error("--compute-bits-per-byte requires --bpb-corpus")
        metrics = compute_bits_per_utf8_byte(
            model_path=args.model_path,
            data_path=args.bpb_corpus,
            output_dir=output_dir,
            device=args.device,
            batch_size=args.batch_size,
            tokenizer_path=args.tokenizer_path,
        )
        print("\n=== Bits-per-UTF-8-byte ===")
        for key, value in metrics.items():
            print(f"  {key}: {value:.6f}")

    if result.returncode != 0:
        print(f"Evaluation failed with return code {result.returncode}")
        return result.returncode

    print(f"\nResults saved to {output_dir}")

    results = parse_results(output_dir)
    print("\n=== Results Summary ===")
    for task, metrics in results.items():
        print(f"\n{task}:")
        for metric, value in metrics.items():
            if isinstance(value, (int, float)):
                print(f"  {metric}: {value:.4f}")
            else:
                print(f"  {metric}: {value}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
