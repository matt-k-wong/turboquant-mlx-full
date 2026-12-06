"""
Unit tests for sliding-window perplexity & NLL math helpers in scripts/eval_perplexity.py.

Runs cleanly in CI without downloading model weights or requiring MLX.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "eval_perplexity.py"
_SPEC = importlib.util.spec_from_file_location("eval_perplexity", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
eval_ppl = importlib.util.module_from_spec(_SPEC)
sys.modules["eval_perplexity"] = eval_ppl
_SPEC.loader.exec_module(eval_ppl)


def test_log_softmax_stability_and_normalization():
    logits = np.array([[1000.0, 1001.0, 999.0], [-500.0, -500.0, -500.0]], dtype=np.float64)
    log_probs = eval_ppl.log_softmax_np(logits, axis=-1)
    assert np.all(np.isfinite(log_probs))
    probs = np.exp(log_probs)
    np.testing.assert_allclose(np.sum(probs, axis=-1), np.ones(2), atol=1e-12)
    # Shift invariance
    shifted = eval_ppl.log_softmax_np(logits - 1000.0, axis=-1)
    np.testing.assert_allclose(log_probs, shifted, atol=1e-12)


def test_token_nll_exact_analytical_values():
    # probs = [0.25, 0.75] since exp(0)/(exp(0)+exp(ln 3)) = 1/4
    logits = np.array(
        [
            [0.0, math.log(3.0)],
            [0.0, math.log(3.0)],
        ],
        dtype=np.float64,
    )
    targets = np.array([0, 1], dtype=np.int64)
    nll = eval_ppl.token_nll_from_logits(logits, targets)
    expected = np.array([-math.log(0.25), -math.log(0.75)], dtype=np.float64)
    np.testing.assert_allclose(nll, expected, atol=1e-12)

    ppl = eval_ppl.compute_perplexity(float(np.sum(nll)), num_tokens=2)
    # geometric mean of (1/0.25, 1/0.75) = sqrt(4 * 4/3) = 4 / sqrt(3)
    assert math.isclose(ppl, 4.0 / math.sqrt(3.0), rel_tol=1e-12)


def test_token_nll_validation_errors():
    logits = np.zeros((3, 5), dtype=np.float64)
    with pytest.raises(ValueError, match="Shape mismatch"):
        eval_ppl.token_nll_from_logits(logits, np.array([0, 1]))
    with pytest.raises(ValueError, match="out of range"):
        eval_ppl.token_nll_from_logits(logits, np.array([0, 5, 1]))
    with pytest.raises(ValueError, match="out of range"):
        eval_ppl.token_nll_from_logits(logits, np.array([-1, 0, 1]))
    with pytest.raises(ValueError, match="positive"):
        eval_ppl.compute_perplexity(0.0, 0)


@pytest.mark.parametrize(
    "total_tokens,window_size,stride",
    [
        (2, 4, 2),
        (4, 4, 2),
        (10, 4, 2),
        (11, 5, 3),
        (37, 8, 5),
        (25, 6, 1),
    ],
)
def test_sliding_window_slices_exact_single_coverage(total_tokens, window_size, stride):
    spans = eval_ppl.sliding_window_slices(total_tokens, window_size, stride)
    scored_indices = []
    for begin_loc, end_loc, score_start in spans:
        assert 0 <= begin_loc < score_start < end_loc <= total_tokens
        assert end_loc - begin_loc <= window_size
        scored_indices.extend(range(score_start, end_loc))

    # Every token from index 1 to total_tokens - 1 is scored exactly once.
    assert scored_indices == list(range(1, total_tokens))


def test_sliding_window_slices_invalid_args():
    with pytest.raises(ValueError):
        eval_ppl.sliding_window_slices(1, 4, 2)
    with pytest.raises(ValueError):
        eval_ppl.sliding_window_slices(10, 1, 1)
    with pytest.raises(ValueError):
        eval_ppl.sliding_window_slices(10, 4, 0)
    with pytest.raises(ValueError):
        eval_ppl.sliding_window_slices(10, 4, 5)


def test_evaluate_sliding_window_uniform_distribution():
    vocab_size = 16
    token_ids = [i % vocab_size for i in range(50)]

    def uniform_logits(window_tokens: np.ndarray) -> np.ndarray:
        return np.zeros((len(window_tokens), vocab_size), dtype=np.float64)

    res = eval_ppl.evaluate_sliding_window_nll(
        token_ids=token_ids,
        logits_fn=uniform_logits,
        window_size=12,
        stride=5,
        label="uniform",
    )
    assert res.num_tokens == len(token_ids) - 1
    assert math.isclose(res.perplexity, float(vocab_size), rel_tol=1e-12)
    assert math.isclose(res.mean_nll, math.log(vocab_size), rel_tol=1e-12)
    assert math.isclose(res.bits_per_token, math.log2(vocab_size), rel_tol=1e-12)


def test_evaluate_sliding_window_matches_full_sequence_for_bigram_model():
    rng = np.random.default_rng(12345)
    vocab_size = 12
    # Fixed transition logits table: logits at position t depend only on token_ids[t]
    transition_logits = rng.normal(0.0, 1.5, size=(vocab_size, vocab_size))
    token_ids = rng.integers(0, vocab_size, size=63).tolist()

    def bigram_logits(window_tokens: np.ndarray) -> np.ndarray:
        return transition_logits[window_tokens]

    full_res = eval_ppl.evaluate_sliding_window_nll(
        token_ids=token_ids,
        logits_fn=bigram_logits,
        window_size=len(token_ids),
        stride=len(token_ids) - 1,
        label="full",
    )
    sliding_res = eval_ppl.evaluate_sliding_window_nll(
        token_ids=token_ids,
        logits_fn=bigram_logits,
        window_size=16,
        stride=7,
        label="sliding",
    )

    assert sliding_res.num_tokens == full_res.num_tokens == len(token_ids) - 1
    assert sliding_res.num_windows > 1
    assert math.isclose(sliding_res.total_nll, full_res.total_nll, rel_tol=1e-12)
    assert math.isclose(sliding_res.perplexity, full_res.perplexity, rel_tol=1e-12)


def test_format_markdown_report():
    report = {
        "metadata": {
            "model": "synthetic/test-model",
            "dataset": "wikitext2",
            "split": "test",
            "window_size": 1024,
            "stride": 512,
            "timestamp_utc": "2026-01-01T00:00:00+00:00",
        },
        "results": [
            {
                "role": "baseline",
                "label": "Standard MLX (baseline)",
                "perplexity": 10.0,
                "mean_nll": math.log(10.0),
                "bits_per_token": math.log2(10.0),
                "num_tokens": 1000,
                "elapsed_sec": 12.3,
                "peak_memory_gb": 8.5,
            },
            {
                "role": "turboquant",
                "label": "TurboQuant (TQ 3-bit KV)",
                "perplexity": 10.25,
                "mean_nll": math.log(10.25),
                "bits_per_token": math.log2(10.25),
                "num_tokens": 1000,
                "elapsed_sec": 14.1,
                "peak_memory_gb": None,
            },
        ],
    }
    md = eval_ppl.format_markdown_report(report)
    assert "Standard MLX (baseline)" in md
    assert "TurboQuant (TQ 3-bit KV)" in md
    assert "+0.2500 (+2.50%)" in md
    assert "| 8.50 |" in md
    assert "| — |" in md
