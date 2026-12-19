#!/usr/bin/env python

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

from cafezin_lm import Tokenizer, build_model, tiny_config


def load_portuguese_corpus(data_path: str, max_chars: int | None = None) -> str:
    path = Path(data_path)
    if path.is_file():
        text = path.read_text(encoding="utf-8")
    elif path.is_dir():
        texts = []
        for txt_file in path.glob("*.txt"):
            texts.append(txt_file.read_text(encoding="utf-8"))
        text = "\n".join(texts)
    else:
        raise ValueError(f"Data path not found: {data_path}")

    if max_chars and len(text) > max_chars:
        text = text[:max_chars]
    return text


def compute_utf8_bytes_per_token(tokenizer: Tokenizer, text: str) -> float:
    ids = tokenizer.encode(text, eos=False)
    if not ids:
        return 1.0

    # Measure the corpus's real UTF-8 byte count instead of decoding each
    # token in isolation: byte-level tokenizers split multi-byte characters
    # across tokens, and per-token decoding corrupts them into U+FFFD.
    return len(text.encode("utf-8")) / len(ids)


def compute_loglikelihood_rolling(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    text: str,
    max_seq_len: int = 2048,
    device: str = "cuda",
) -> float:
    model.eval()
    model.to(device)

    ids = tokenizer.encode(text, eos=False)
    if len(ids) < 2:
        return float("inf")

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    total_log_likelihood = 0.0
    total_tokens = 0
    n_tokens = input_ids.size(1)

    with torch.no_grad():
        # Windows overlap by one token so every target is scored exactly once:
        # window [start, end) predicts positions start+1 .. end-1, and the last
        # token of each window becomes context for the next one.
        for start in range(0, n_tokens - 1, max_seq_len):
            end = min(start + max_seq_len + 1, n_tokens)
            chunk = input_ids[:, start:end]

            logits, _ = model(chunk[:, :-1])
            targets = chunk[:, 1:]

            log_probs = torch.log_softmax(logits, dim=-1)
            token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

            total_log_likelihood += token_log_probs.sum().item()
            total_tokens += targets.numel()

    avg_nll = -total_log_likelihood / total_tokens
    perplexity = torch.exp(torch.tensor(avg_nll)).item()

    return perplexity


def compute_bits_per_utf8_byte(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    text: str,
    device: str = "cuda",
) -> dict[str, float]:
    perplexity = compute_loglikelihood_rolling(model, tokenizer, text, device=device)

    avg_bytes_per_token = compute_utf8_bytes_per_token(tokenizer, text)

    bits_per_token = math.log(perplexity) * math.log2(math.e)
    bits_per_utf8_byte = bits_per_token / avg_bytes_per_token

    return {
        "perplexity": perplexity,
        "avg_utf8_bytes_per_token": avg_bytes_per_token,
        "bits_per_token": bits_per_token,
        "bits_per_utf8_byte": bits_per_utf8_byte,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute bits-per-UTF-8-byte metric")
    parser.add_argument("--model-path", required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer-path", required=True, help="Path to tokenizer.json")
    parser.add_argument("--data-path", required=True, help="Path to Portuguese corpus")
    parser.add_argument("--output", help="Output JSON file")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--max-chars", type=int, help="Maximum characters to evaluate")
    parser.add_argument("--config", choices=["tiny", "base"], default="tiny", help="Model config")

    args = parser.parse_args()

    print(f"Loading tokenizer from {args.tokenizer_path}")
    tokenizer = Tokenizer(args.tokenizer_path)

    print(f"Loading model from {args.model_path}")
    if args.config == "tiny":
        cfg = tiny_config()
    else:
        from cafezin_lm import base_config

        cfg = base_config()

    model = build_model(cfg)
    state_dict = torch.load(args.model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=False)

    print(f"Loading corpus from {args.data_path}")
    text = load_portuguese_corpus(args.data_path, args.max_chars)
    print(f"Corpus length: {len(text)} chars")

    print("Computing bits-per-UTF-8-byte...")
    metrics = compute_bits_per_utf8_byte(model, tokenizer, text, device=args.device)

    print("\n=== Results ===")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(f"\nResults saved to {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
