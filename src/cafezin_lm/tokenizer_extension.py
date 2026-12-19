from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .tokenizer import Tokenizer

if TYPE_CHECKING:
    from .config import TextConfig


def _byte_decoder_inverse(tokenizer: Tokenizer) -> dict[str, int] | None:
    """Return the unicode-char -> byte map of a ByteLevel-style tokenizer.

    Tokenizers such as Qwen's encode spaces as "Ġ" and split multi-byte UTF-8
    characters into raw byte glyphs. The map lives in the tokenizer.json
    ``model.byte_decoder`` field (byte value -> unicode char). Returning None
    means the tokenizer has no byte fallback layer, so vocabulary strings are
    already plain text.
    """
    try:
        data = json.loads(Path(tokenizer.path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    byte_decoder = data.get("model", {}).get("byte_decoder")
    if not byte_decoder:
        return None
    inverse: dict[str, int] = {}
    for byte_value, char in byte_decoder.items():
        try:
            inverse[char] = int(byte_value)
        except (TypeError, ValueError):
            continue
    return inverse or None


def decode_candidate_text(tokenizer: Tokenizer, ids: list[int]) -> str | None:
    """Decode token ids into real text, reversing byte-level markers.

    Raw vocabulary-string concatenation yields strings like "ĠcafÃ©" that the
    byte-level pre-tokenizer never produces again, so such added tokens would
    be dead. This decodes through the tokenizer and then applies the inverse
    byte decoder when one exists. Returns None for empty/whitespace-only or
    undecodable candidates.
    """
    text = tokenizer._tokenizer.decode(ids, skip_special_tokens=True)
    if not text or not text.strip():
        return None
    inverse = _byte_decoder_inverse(tokenizer)
    if inverse is not None:
        raw = bytearray()
        for char in text:
            if char in inverse:
                raw.append(inverse[char])
            else:
                raw.extend(char.encode("utf-8"))
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
        if "\ufffd" in text:
            return None
    return text


def count_token_frequencies(tokenizer: Tokenizer, texts: list[str]) -> Counter[int]:
    freq: Counter[int] = Counter()
    for text in texts:
        ids = tokenizer.encode(text, eos=False)
        freq.update(ids)
    return freq


def mine_candidate_tokens(
    tokenizer: Tokenizer,
    corpus_texts: list[str],
    min_frequency: int = 10,
    max_candidates: int = 1000,
) -> list[tuple[str, int]]:
    hf_tok = tokenizer._tokenizer

    pair_counts: Counter[tuple[int, int]] = Counter()
    triplet_counts: Counter[tuple[int, int, int]] = Counter()

    for text in corpus_texts:
        ids = tokenizer.encode(text, eos=False)
        for i in range(len(ids) - 1):
            pair_counts[(ids[i], ids[i + 1])] += 1
        for i in range(len(ids) - 2):
            triplet_counts[(ids[i], ids[i + 1], ids[i + 2])] += 1

    candidates: list[tuple[str, int]] = []

    def _add_candidate(ids: list[int], gain: int) -> None:
        text = decode_candidate_text(tokenizer, ids)
        if text is None:
            return
        if hf_tok.token_to_id(text) is not None:
            return
        candidates.append((text, gain))

    for (a, b), freq in pair_counts.items():
        if freq >= min_frequency:
            _add_candidate([a, b], freq * 1)

    for (a, b, c), freq in triplet_counts.items():
        if freq >= min_frequency:
            _add_candidate([a, b, c], freq * 2)

    seen = set()
    unique_candidates = []
    for cand, gain in sorted(candidates, key=lambda x: -x[1]):
        if cand not in seen:
            seen.add(cand)
            unique_candidates.append((cand, gain))
            if len(unique_candidates) >= max_candidates:
                break

    return unique_candidates


def measure_tokenization_stats(tokenizer: Tokenizer, texts: list[str]) -> dict[str, float]:
    total_chars = 0
    total_tokens = 0
    for text in texts:
        total_chars += len(text.encode("utf-8"))
        ids = tokenizer.encode(text, eos=False)
        total_tokens += len(ids)
    return {
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "chars_per_token": total_chars / max(1, total_tokens),
        "tokens_per_char": total_tokens / max(1, total_chars),
    }


def compute_tokenization_gain(
    original_tokenizer: Tokenizer,
    extended_tokenizer: Tokenizer,
    heldout_texts: list[str],
) -> dict[str, float]:
    orig_stats = measure_tokenization_stats(original_tokenizer, heldout_texts)
    ext_stats = measure_tokenization_stats(extended_tokenizer, heldout_texts)

    token_reduction = orig_stats["total_tokens"] - ext_stats["total_tokens"]
    pct_reduction = 100.0 * token_reduction / max(1, orig_stats["total_tokens"])

    return {
        "original_tokens": orig_stats["total_tokens"],
        "extended_tokens": ext_stats["total_tokens"],
        "token_reduction": token_reduction,
        "pct_reduction": pct_reduction,
        "original_chars_per_token": orig_stats["chars_per_token"],
        "extended_chars_per_token": ext_stats["chars_per_token"],
    }


def _find_unmatched_tokens(work_hf, new_tokens: list[str]) -> list[str]:
    """Return added tokens that never fire when encoding their own text.

    Added tokens are matched against raw input, so a well-formed candidate
    should encode to exactly its new id. Anything else would be a dead token.
    """
    unmatched = []
    for token in new_tokens:
        tid = work_hf.token_to_id(token)
        if tid is None:
            unmatched.append(token)
            continue
        if work_hf.encode(token, add_special_tokens=False).ids != [tid]:
            unmatched.append(token)
    return unmatched


def extend_tokenizer(
    tokenizer: Tokenizer,
    new_tokens: list[str],
    output_path: str | Path,
) -> Tokenizer:
    hf_tok = tokenizer._tokenizer
    vocab = hf_tok.get_vocab(with_added_tokens=True)

    for token in new_tokens:
        if token in vocab:
            raise ValueError(f"Token {token!r} already exists in vocabulary")

    # add_tokens mutates in place; work on a reloaded copy so the caller's
    # tokenizer keeps its original vocabulary.
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "source.json"
        hf_tok.save(str(src))
        work_hf = type(hf_tok).from_file(str(src))

        num_added = work_hf.add_tokens(new_tokens)
        if num_added != len(new_tokens):
            raise RuntimeError(f"Expected to add {len(new_tokens)} tokens, added {num_added}")

        unmatched = _find_unmatched_tokens(work_hf, new_tokens)
        if unmatched:
            preview = ", ".join(repr(t) for t in unmatched[:5])
            print(
                f"warning: {len(unmatched)} added token(s) never match raw input and will be "
                f"dead tokens (e.g. {preview})"
            )

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        work_hf.save(str(output_path))

    return Tokenizer(output_path, eos_token_id=tokenizer.eos_token_id)


def decompose_token(tokenizer: Tokenizer, token: str) -> list[int]:
    ids = tokenizer.encode(token, eos=False)
    max_id = tokenizer.max_token_id
    return [tid for tid in ids if tid <= max_id]


def mean_decomposition_init(
    original_embeddings: torch.Tensor,
    tokenizer: Tokenizer,
    new_tokens: list[str],
) -> torch.Tensor:
    hidden_size = original_embeddings.shape[1]
    new_rows = torch.zeros(len(new_tokens), hidden_size, dtype=original_embeddings.dtype)

    for i, token in enumerate(new_tokens):
        subtoken_ids = decompose_token(tokenizer, token)
        if subtoken_ids:
            new_rows[i] = original_embeddings[subtoken_ids].mean(dim=0)
        else:
            new_rows[i] = original_embeddings.mean(dim=0)

    return new_rows


def new_token_items(
    original_tokenizer: Tokenizer,
    extended_tokenizer: Tokenizer,
) -> list[tuple[str, int]]:
    """New (token, id) pairs of the extended tokenizer, sorted by id.

    Embedding rows must be placed at the row index equal to the token id, so
    the order the caller supplies is irrelevant — and vocabulary dict order is
    not id order. This derives the canonical placement from the tokenizers.
    """
    orig_ids = set(original_tokenizer._tokenizer.get_vocab(with_added_tokens=True).values())
    ext_vocab = extended_tokenizer._tokenizer.get_vocab(with_added_tokens=True)
    return sorted(
        ((tok, tid) for tok, tid in ext_vocab.items() if tid not in orig_ids),
        key=lambda item: item[1],
    )


def grow_embeddings(
    model: torch.nn.Module,
    original_tokenizer: Tokenizer,
    extended_tokenizer: Tokenizer,
    new_tokens: list[str],
    embedding_attr: str = "model.language_model.embed_tokens",
) -> torch.nn.Module:
    embed_module = model
    for part in embedding_attr.split("."):
        embed_module = getattr(embed_module, part)

    if not isinstance(embed_module, torch.nn.Embedding):
        raise TypeError(f"{embedding_attr} is not an nn.Embedding")

    old_vocab_size = embed_module.weight.shape[0]

    items = new_token_items(original_tokenizer, extended_tokenizer)
    if {tok for tok, _ in items} != set(new_tokens):
        raise ValueError(
            "new_tokens does not match the token ids the extended tokenizer adds "
            "over the original tokenizer"
        )

    if original_tokenizer.vocab_size > old_vocab_size:
        raise ValueError(
            f"Tokenizer vocab size ({original_tokenizer.vocab_size}) "
            f"exceeds model embedding size ({old_vocab_size})"
        )

    # Padded embeddings (e.g. Qwen round-ups) may already hold more rows than
    # the tokenizer vocabulary; new rows still land at row == token id.
    new_vocab_size = max(old_vocab_size, extended_tokenizer.vocab_size)
    if items and items[-1][1] >= new_vocab_size:
        raise ValueError(
            f"Extended tokenizer has token id {items[-1][1]} but the embedding "
            f"matrix only reaches row {new_vocab_size - 1}"
        )

    hidden_size = embed_module.weight.shape[1]
    device = embed_module.weight.device
    dtype = embed_module.weight.dtype

    lm_head_tied = hasattr(model, "lm_head") and model.lm_head.weight is embed_module.weight

    new_weight = torch.empty(new_vocab_size, hidden_size, device=device, dtype=dtype)

    with torch.no_grad():
        new_weight[:old_vocab_size] = embed_module.weight.data

        if items:
            tokens_in_id_order = [tok for tok, _ in items]
            new_rows = mean_decomposition_init(
                embed_module.weight.data, original_tokenizer, tokens_in_id_order
            )
            for row, (_, tid) in enumerate(items):
                new_weight[tid] = new_rows[row].to(device=device, dtype=dtype)

    embed_module.weight = torch.nn.Parameter(new_weight)

    if lm_head_tied:
        model.lm_head.weight = embed_module.weight
        model.lm_head.out_features = new_vocab_size
    elif hasattr(model, "lm_head"):
        lm_head = model.lm_head
        new_lm_weight = torch.empty(new_vocab_size, hidden_size, device=device, dtype=dtype)
        with torch.no_grad():
            new_lm_weight[:old_vocab_size] = lm_head.weight.data
            if items:
                for row, (_, tid) in enumerate(items):
                    new_lm_weight[tid] = new_rows[row].to(device=device, dtype=dtype)
        lm_head.weight = torch.nn.Parameter(new_lm_weight)
        lm_head.out_features = new_vocab_size

    if hasattr(model, "cfg"):
        model.cfg.text.vocab_size = new_vocab_size

    return model


def export_extended_checkpoint(
    model: torch.nn.Module,
    extended_tokenizer: Tokenizer,
    output_dir: str | Path,
    config: TextConfig | None = None,
    dtype_override: str | None = None,
) -> dict:
    from .checkpoint import save_hf_checkpoint

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_bytes = extended_tokenizer.path.read_bytes()
    assets = {"tokenizer.json": tokenizer_bytes}

    if config is None and hasattr(model, "cfg"):
        config = model.cfg

    manifest = save_hf_checkpoint(
        model=model,
        out_dir=output_dir,
        cfg=config,
        dtype_override=dtype_override,
        tokenizer_files=assets,
    )

    return manifest


def load_extended_checkpoint(
    checkpoint_dir: str | Path,
    model_class,
    config: TextConfig | None = None,
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, Tokenizer]:
    from .checkpoint import import_config, load_hf_checkpoint
    from .tokenizer import Tokenizer

    checkpoint_dir = Path(checkpoint_dir)

    if config is None:
        config = import_config(checkpoint_dir)

    tokenizer_path = checkpoint_dir / "tokenizer.json"
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"tokenizer.json not found in {checkpoint_dir}")
    tokenizer = Tokenizer(tokenizer_path)

    model = model_class(config)
    model.to(device)

    load_hf_checkpoint(model, checkpoint_dir, assign=True)

    return model, tokenizer


def verify_round_trip(
    original_tokenizer: Tokenizer,
    extended_tokenizer: Tokenizer,
    original_model: torch.nn.Module,
    extended_model: torch.nn.Module,
    test_texts: list[str],
    tolerance: float = 1e-5,
) -> dict[str, bool]:
    results = {}

    orig_vocab = original_tokenizer._tokenizer.get_vocab(with_added_tokens=True)
    ext_vocab = extended_tokenizer._tokenizer.get_vocab(with_added_tokens=True)
    results["original_token_ids_preserved"] = all(
        ext_vocab.get(tok) == tid for tok, tid in orig_vocab.items()
    )

    encode_decode_ok = True
    for text in test_texts[:10]:
        orig_ids = original_tokenizer.encode(text, eos=False)
        ext_ids = extended_tokenizer.encode(text, eos=False)
        if orig_ids != ext_ids:
            encode_decode_ok = False
            break
        if extended_tokenizer.decode(ext_ids) != original_tokenizer.decode(orig_ids):
            encode_decode_ok = False
            break
    results["encode_decode_consistency"] = encode_decode_ok

    new_token_ids = set(ext_vocab.values()) - set(orig_vocab.values())
    new_token_decode_ok = True
    for token, tid in ext_vocab.items():
        if tid in new_token_ids:
            decoded = extended_tokenizer.decode([tid])
            if decoded != token:
                new_token_decode_ok = False
                break
    results["new_token_encode_decode"] = new_token_decode_ok

    orig_embed = original_model.model.language_model.embed_tokens.weight.data
    ext_embed = extended_model.model.language_model.embed_tokens.weight.data
    orig_vocab_size = original_tokenizer.vocab_size
    results["original_embeddings_preserved"] = torch.allclose(
        orig_embed, ext_embed[:orig_vocab_size], atol=tolerance
    )

    new_tokens = [
        tok
        for tok, tid in sorted(ext_vocab.items(), key=lambda kv: kv[1])
        if tid >= orig_vocab_size
    ]
    expected_new_rows = mean_decomposition_init(orig_embed, original_tokenizer, new_tokens)
    actual_new_rows = ext_embed[orig_vocab_size:]
    results["new_embeddings_match_mean_decomp"] = torch.allclose(
        expected_new_rows.to(device=actual_new_rows.device, dtype=actual_new_rows.dtype),
        actual_new_rows,
        atol=tolerance,
    )

    results["lm_head_tied"] = (
        extended_model.lm_head.weight is extended_model.model.language_model.embed_tokens.weight
    )

    forward_ok = True
    original_model.eval()
    extended_model.eval()
    with torch.no_grad():
        for text in test_texts[:5]:
            ids = original_tokenizer.encode(text, eos=False)
            input_ids = torch.tensor([ids], dtype=torch.long)
            orig_logits, _ = original_model(input_ids)
            ext_logits, _ = extended_model(input_ids)
            if not torch.allclose(
                orig_logits[..., :orig_vocab_size],
                ext_logits[..., :orig_vocab_size],
                atol=tolerance,
            ):
                forward_ok = False
                break
    results["forward_pass_consistency"] = forward_ok

    return results
