#!/usr/bin/env python3
"""
eval_perplexity.py — Sliding-window perplexity evaluation for TurboQuant MLX.

Compares standard MLX inference against TurboQuant KV cache and/or TurboQuant
weights on WikiText-2 (via HuggingFace `datasets`) or any local `.txt` corpus,
outputting structured JSON and a Markdown comparison table.

Pure-Python/NumPy negative-log-likelihood and sliding-window helpers are
separated from MLX model loading so they can be imported and unit-tested
without downloading model weights or requiring Apple Silicon hardware.

Usage:
    # Compare standard MLX vs TurboQuant 3-bit KV cache on WikiText-2 test
    python scripts/eval_perplexity.py \\
        --model mlx-community/Qwen2.5-14B-Instruct-4bit \\
        --kv-bits 3 \\
        --output-json results/ppl_qwen14b.json \\
        --output-md results/ppl_qwen14b.md

    # Compare standard MLX vs offline-quantised TurboQuant weights + 3-bit KV
    python scripts/eval_perplexity.py \\
        --model mlx-community/Qwen2.5-14B-Instruct-4bit \\
        --tq-model ~/tq_models/Qwen2.5-14B-tq4bit \\
        --kv-bits 3 \\
        --dataset path/to/corpus.txt
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class PerplexityResult:
    """Structured perplexity metrics for a single model configuration."""

    label: str
    perplexity: float
    mean_nll: float
    bits_per_token: float
    total_nll: float
    num_tokens: int
    num_windows: int
    elapsed_sec: float = 0.0
    peak_memory_gb: Optional[float] = None


def log_softmax_np(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log-softmax computed in float64."""
    x = np.asarray(logits, dtype=np.float64)
    if x.size == 0:
        raise ValueError("logits must not be empty")
    max_val = np.max(x, axis=axis, keepdims=True)
    shifted = x - max_val
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    return shifted - log_sum_exp


def token_nll_from_logits(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Compute per-token negative log-likelihood (in nats) from unnormalised logits.

    Parameters
    ----------
    logits  : array of shape (..., vocab_size)
    targets : integer array of shape (...) with values in [0, vocab_size)

    Returns
    -------
    nll : float64 array of shape (...) containing -log P(target | context)
    """
    logits_arr = np.asarray(logits, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.int64)

    if logits_arr.ndim < 1:
        raise ValueError("logits must have at least 1 dimension (vocab_size)")
    if logits_arr.shape[:-1] != targets_arr.shape:
        raise ValueError(
            f"Shape mismatch: logits leading dims {logits_arr.shape[:-1]} "
            f"!= targets shape {targets_arr.shape}"
        )
    if targets_arr.size == 0:
        return np.empty(targets_arr.shape, dtype=np.float64)

    vocab_size = logits_arr.shape[-1]
    if np.any((targets_arr < 0) | (targets_arr >= vocab_size)):
        raise ValueError(f"target indices out of range [0, {vocab_size})")

    log_probs = log_softmax_np(logits_arr, axis=-1)
    gathered = np.take_along_axis(log_probs, targets_arr[..., np.newaxis], axis=-1)
    return -np.squeeze(gathered, axis=-1)


def compute_perplexity(nll_sum: float, num_tokens: int) -> float:
    """Compute perplexity = exp(nll_sum / num_tokens) from total NLL in nats."""
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    mean_nll = float(nll_sum) / float(num_tokens)
    return float(math.exp(mean_nll))


def sliding_window_slices(
    total_tokens: int,
    window_size: int,
    stride: int,
) -> List[Tuple[int, int, int]]:
    """
    Generate standard sliding-window evaluation spans (begin_loc, end_loc, score_start).

    For each span:
      - Model input tokens are `tokens[begin_loc : end_loc]`
      - Scored target tokens are `tokens[score_start : end_loc]`
      - Corresponding logits inside the window are
        `logits[score_start - begin_loc - 1 : end_loc - begin_loc - 1]`

    When `1 <= stride < window_size`, every token index in `[1, total_tokens)`
    is scored exactly once with up to `window_size - 1` tokens of left context.
    """
    if total_tokens < 2:
        raise ValueError(f"Need at least 2 tokens to score perplexity, got {total_tokens}")
    if window_size < 2:
        raise ValueError(f"window_size must be >= 2, got {window_size}")
    if stride < 1 or stride > window_size:
        raise ValueError(f"stride must be in [1, window_size={window_size}], got {stride}")

    slices: List[Tuple[int, int, int]] = []
    prev_end_loc = 0
    end_loc = min(window_size, total_tokens)

    while True:
        begin_loc = max(end_loc - window_size, 0)
        score_start = max(prev_end_loc, begin_loc + 1)
        if score_start < end_loc:
            slices.append((begin_loc, end_loc, score_start))
        if end_loc >= total_tokens:
            break
        prev_end_loc = end_loc
        end_loc = min(prev_end_loc + stride, total_tokens)

    return slices


def evaluate_sliding_window_nll(
    token_ids: Sequence[int],
    logits_fn: Callable[[np.ndarray], np.ndarray],
    window_size: int = 1024,
    stride: int = 512,
    label: str = "model",
) -> PerplexityResult:
    """
    Evaluate sliding-window perplexity using an arbitrary `logits_fn`.

    Parameters
    ----------
    token_ids   : 1D sequence of integer token IDs
    logits_fn   : callable mapping 1D int array of shape (seq_len,)
                  to float array of shape (seq_len, vocab_size)
    window_size : context window length (tokens)
    stride      : step size between consecutive windows (tokens)
    label       : human-readable configuration label
    """
    tokens = np.asarray(token_ids, dtype=np.int64)
    if tokens.ndim != 1:
        raise ValueError(f"token_ids must be 1D, got shape {tokens.shape}")

    spans = sliding_window_slices(len(tokens), window_size=window_size, stride=stride)
    total_nll = 0.0
    total_scored = 0
    t0 = time.perf_counter()

    for begin_loc, end_loc, score_start in spans:
        window_tokens = tokens[begin_loc:end_loc]
        window_logits = np.asarray(logits_fn(window_tokens), dtype=np.float64)
        if window_logits.ndim != 2 or window_logits.shape[0] != len(window_tokens):
            raise ValueError(
                f"logits_fn must return shape ({len(window_tokens)}, vocab_size), "
                f"got {window_logits.shape}"
            )

        rel_logit_start = score_start - begin_loc - 1
        rel_logit_end = end_loc - begin_loc - 1
        scored_logits = window_logits[rel_logit_start:rel_logit_end]
        scored_targets = tokens[score_start:end_loc]

        nll = token_nll_from_logits(scored_logits, scored_targets)
        total_nll += float(np.sum(nll))
        total_scored += int(scored_targets.shape[0])

    elapsed = time.perf_counter() - t0
    mean_nll = total_nll / total_scored
    ppl = compute_perplexity(total_nll, total_scored)
    bpt = mean_nll / math.log(2.0)

    return PerplexityResult(
        label=label,
        perplexity=ppl,
        mean_nll=mean_nll,
        bits_per_token=bpt,
        total_nll=total_nll,
        num_tokens=total_scored,
        num_windows=len(spans),
        elapsed_sec=elapsed,
    )


def format_markdown_report(report: Dict[str, Any]) -> str:
    """Format a structured perplexity evaluation report as a Markdown summary."""
    meta = report.get("metadata", {})
    runs: List[Dict[str, Any]] = report.get("results", [])

    baseline_ppl: Optional[float] = None
    for run in runs:
        if run.get("role") == "baseline":
            baseline_ppl = float(run["perplexity"])
            break

    lines = [
        "# TurboQuant MLX Perplexity Evaluation",
        "",
        f"- **Model**: `{meta.get('model', 'unknown')}`",
        f"- **Dataset**: `{meta.get('dataset', 'unknown')}`"
        + (f" (split: `{meta['split']}`)" if meta.get("split") else ""),
        f"- **Window / Stride**: `{meta.get('window_size')}` / `{meta.get('stride')}` tokens",
        f"- **Timestamp (UTC)**: `{meta.get('timestamp_utc', '')}`",
        "",
        "| Configuration | Perplexity | Δ PPL vs Baseline | Mean NLL (nats) | Bits/Token | Scored Tokens | Time (s) | Peak Mem (GB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for run in runs:
        ppl = float(run["perplexity"])
        if baseline_ppl is not None and run.get("role") != "baseline":
            delta = ppl - baseline_ppl
            pct = (delta / baseline_ppl) * 100.0 if baseline_ppl > 0 else 0.0
            delta_str = f"{delta:+.4f} ({pct:+.2f}%)"
        else:
            delta_str = "—"

        mem = run.get("peak_memory_gb")
        mem_str = f"{mem:.2f}" if isinstance(mem, (int, float)) else "—"

        lines.append(
            f"| {run['label']} | {ppl:.4f} | {delta_str} | "
            f"{run['mean_nll']:.4f} | {run['bits_per_token']:.4f} | "
            f"{run['num_tokens']} | {run['elapsed_sec']:.1f} | {mem_str} |"
        )

    return "\n".join(lines) + "\n"


def _load_corpus_text(dataset: str, split: str) -> str:
    """Load corpus text from either WikiText-2 (HuggingFace) or a local `.txt` file."""
    path = Path(dataset)
    if path.is_file():
        return path.read_text(encoding="utf-8")

    if dataset.lower() in {"wikitext2", "wikitext-2", "wikitext-2-raw-v1"}:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise ImportError(
                "HuggingFace `datasets` is required for WikiText-2: pip install datasets"
            ) from exc
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        return "\n\n".join(text for text in ds["text"] if text)

    raise FileNotFoundError(
        f"Dataset '{dataset}' not found as a local file and not a recognised preset "
        "(use 'wikitext2' or pass a path to a local .txt file)."
    )


def _get_peak_mlx_memory_gb() -> Optional[float]:
    """Query MLX peak Metal memory in GB if supported by the installed MLX version."""
    try:
        import mlx.core as mx

        if hasattr(mx, "get_peak_memory"):
            return float(mx.get_peak_memory()) / 1e9
        if hasattr(mx, "metal") and hasattr(mx.metal, "get_peak_memory"):
            return float(mx.metal.get_peak_memory()) / 1e9
    except Exception:
        pass
    return None


def _reset_mlx_peak_memory() -> None:
    try:
        import mlx.core as mx

        if hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "reset_peak_memory"):
            mx.metal.reset_peak_memory()
    except Exception:
        pass


def _clear_mlx_cache() -> None:
    gc.collect()
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass


def _evaluate_mlx_model(
    model: Any,
    token_ids: Sequence[int],
    window_size: int,
    stride: int,
    label: str,
    kv_cache: Optional[List[Any]] = None,
) -> PerplexityResult:
    """Run sliding-window perplexity on an `mlx_lm` model (optionally with TurboQuant KV)."""
    import mlx.core as mx

    _reset_mlx_peak_memory()

    def _forward(window_tokens: np.ndarray) -> np.ndarray:
        if kv_cache is not None:
            for layer_cache in kv_cache:
                layer_cache.reset()
        x = mx.array(window_tokens.astype(np.int32))[None, :]
        logits = model(x, cache=kv_cache) if kv_cache is not None else model(x)
        mx.eval(logits)
        return np.array(logits[0].astype(mx.float32))

    result = evaluate_sliding_window_nll(
        token_ids=token_ids,
        logits_fn=_forward,
        window_size=window_size,
        stride=stride,
        label=label,
    )
    result.peak_memory_gb = _get_peak_mlx_memory_gb()
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate sliding-window perplexity: standard MLX vs TurboQuant KV/weights.",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Baseline HuggingFace model ID or local MLX model directory.",
    )
    parser.add_argument(
        "--tq-model",
        default=None,
        help="Optional offline-quantised TurboQuant model directory (from scripts/quantize_qwen.sh).",
    )
    parser.add_argument(
        "--tq-weights",
        action="store_true",
        help="Apply in-place TurboQuant weight quantisation to --model when --tq-model is not set.",
    )
    parser.add_argument(
        "--weight-bits",
        type=int,
        default=4,
        choices=[2, 3, 4, 8],
        help="Bit-width for in-place TurboQuant weights (default: 4).",
    )
    parser.add_argument(
        "--kv-bits",
        type=int,
        default=3,
        choices=[0, 3, 4],
        help="TurboQuant KV cache bit-width; set 0 to disable TQ KV cache (default: 3).",
    )
    parser.add_argument(
        "--dataset",
        default="wikitext2",
        help="Corpus to evaluate: 'wikitext2' or path to a local .txt file (default: wikitext2).",
    )
    parser.add_argument(
        "--split",
        default="test",
        help="Dataset split when using WikiText-2 (default: test).",
    )
    parser.add_argument(
        "--window-size",
        type=int,
        default=1024,
        help="Sliding-window context length in tokens (default: 1024).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=512,
        help="Sliding-window stride in tokens (default: 512).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional cap on total corpus tokens to evaluate (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip standard MLX baseline run and evaluate TurboQuant only.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional path to write structured JSON results.",
    )
    parser.add_argument(
        "--output-md",
        default=None,
        help="Optional path to write Markdown summary table.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    try:
        from mlx_lm import load as mlx_load
    except ImportError as exc:
        raise ImportError("mlx-lm is required to run perplexity evaluation: pip install mlx-lm") from exc

    from turboquant_mlx_full import (
        apply_turboquant_weights,
        load_turboquant_model,
        make_turboquant_cache,
    )

    text = _load_corpus_text(args.dataset, args.split)
    model, tokenizer = mlx_load(args.model)

    token_ids = tokenizer.encode(text)
    if args.max_tokens is not None:
        token_ids = token_ids[: args.max_tokens]
    if len(token_ids) < 2:
        raise ValueError(f"Tokenised corpus has fewer than 2 tokens ({len(token_ids)}).")

    results: List[Dict[str, Any]] = []

    if not args.skip_baseline:
        base_res = _evaluate_mlx_model(
            model=model,
            token_ids=token_ids,
            window_size=args.window_size,
            stride=args.stride,
            label="Standard MLX (baseline)",
            kv_cache=None,
        )
        entry = asdict(base_res)
        entry["role"] = "baseline"
        results.append(entry)

    # Prepare TurboQuant configuration
    tq_parts: List[str] = []
    if args.tq_model:
        del model
        _clear_mlx_cache()
        model, _ = load_turboquant_model(args.tq_model, kv_bits=None, verbose=True)
        tq_parts.append(f"TQ weights ({Path(args.tq_model).name})")
    elif args.tq_weights:
        model = apply_turboquant_weights(model, bits=args.weight_bits, verbose=True)
        tq_parts.append(f"TQ {args.weight_bits}-bit weights")

    tq_cache = None
    if args.kv_bits > 0:
        tq_cache = make_turboquant_cache(model, kv_bits=args.kv_bits)
        tq_parts.append(f"TQ {args.kv_bits}-bit KV")

    if tq_parts:
        tq_label = "TurboQuant (" + " + ".join(tq_parts) + ")"
        tq_res = _evaluate_mlx_model(
            model=model,
            token_ids=token_ids,
            window_size=args.window_size,
            stride=args.stride,
            label=tq_label,
            kv_cache=tq_cache,
        )
        entry = asdict(tq_res)
        entry["role"] = "turboquant"
        results.append(entry)

    report: Dict[str, Any] = {
        "metadata": {
            "model": args.model,
            "tq_model": args.tq_model,
            "tq_weights": args.tq_weights,
            "weight_bits": args.weight_bits if args.tq_weights else None,
            "kv_bits": args.kv_bits if args.kv_bits > 0 else None,
            "dataset": args.dataset,
            "split": args.split if not Path(args.dataset).is_file() else None,
            "window_size": args.window_size,
            "stride": args.stride,
            "max_tokens": args.max_tokens,
            "total_corpus_tokens": len(token_ids),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        "results": results,
    }

    md_summary = format_markdown_report(report)
    print("\n" + md_summary)

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report to {out_json}")

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_summary, encoding="utf-8")
        print(f"Wrote Markdown summary to {out_md}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
