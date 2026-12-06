"""Unit tests for TurboQuantKVCache round-trip fidelity and mlx_lm compatibility."""

import math
import numpy as np
import mlx.core as mx
import pytest

from types import SimpleNamespace
from turboquant_mlx_full.kv_cache import TurboQuantKVCache, make_turboquant_cache


def _snr_db(orig: np.ndarray, recon: np.ndarray) -> float:
    return 10.0 * math.log10(
        float(np.mean(orig ** 2)) / (float(np.mean((orig - recon) ** 2)) + 1e-18)
    )


@pytest.mark.parametrize("bits,min_snr", [(4, 18.0), (3, 13.0)])
def test_kv_cache_roundtrip_snr(bits, min_snr):
    rng = np.random.default_rng(42 + bits)
    k = mx.array(rng.normal(0, 1.0, size=(1, 4, 16, 128)).astype(np.float16))
    v = mx.array(rng.normal(0, 1.0, size=(1, 4, 16, 128)).astype(np.float16))

    cache = TurboQuantKVCache(head_dim=128, n_kv_heads=4, bits=bits, layer_idx=3)
    assert not hasattr(cache, "bits"), "must not expose .bits (breaks mlx_lm SDPA dispatch)"

    k_out, v_out = cache.update_and_fetch(k, v)
    mx.eval(k_out, v_out)

    k_snr = _snr_db(np.array(k, dtype=np.float32), np.array(k_out, dtype=np.float32))
    v_snr = _snr_db(np.array(v, dtype=np.float32), np.array(v_out, dtype=np.float32))
    assert k_snr >= min_snr, f"{bits}-bit K SNR={k_snr:.2f} dB < {min_snr}"
    assert v_snr >= min_snr, f"{bits}-bit V SNR={v_snr:.2f} dB < {min_snr}"


@pytest.mark.parametrize("bits,min_residual_snr", [(4, 18.0), (3, 13.0)])
def test_kv_cache_high_bias_key_centering(bits, min_residual_snr):
    """Verify per-channel key centering preserves token-varying signal under massive static bias."""
    rng = np.random.default_rng(100 + bits)
    # Simulate Qwen2.5 Layer-0 static k_proj.bias (RMS ~ 70, peak ~ 300) + small token signal (RMS ~ 1.5)
    static_bias = rng.normal(0.0, 70.0, size=(1, 2, 1, 128)).astype(np.float32)
    static_bias[0, 0, 0, 0] = 315.0

    k_prefill_res = rng.normal(0.0, 1.5, size=(1, 2, 32, 128)).astype(np.float32)
    k_decode_res = rng.normal(0.0, 1.5, size=(1, 2, 1, 128)).astype(np.float32)

    k_prefill = mx.array((static_bias + k_prefill_res).astype(np.float16))
    v_prefill = mx.array(rng.normal(0.0, 0.5, size=(1, 2, 32, 128)).astype(np.float16))
    k_decode = mx.array((static_bias + k_decode_res).astype(np.float16))
    v_decode = mx.array(rng.normal(0.0, 0.5, size=(1, 2, 1, 128)).astype(np.float16))

    cache = TurboQuantKVCache(head_dim=128, n_kv_heads=2, bits=bits, layer_idx=0)
    cache.update_and_fetch(k_prefill, v_prefill)
    k_all_out, _ = cache.update_and_fetch(k_decode, v_decode)
    mx.eval(k_all_out)

    k_all_orig = np.concatenate(
        [np.array(k_prefill, dtype=np.float32), np.array(k_decode, dtype=np.float32)],
        axis=2,
    )
    k_all_rec = np.array(k_all_out, dtype=np.float32)

    # Without per-channel centering, quantization noise (~7.0) swamps the ~1.5 residual (negative SNR).
    residual_snr = _snr_db(k_all_orig - static_bias, k_all_rec - static_bias)
    assert residual_snr >= min_residual_snr, (
        f"{bits}-bit high-bias key residual SNR={residual_snr:.2f} dB < {min_residual_snr}"
    )

    # Verify reset() clears cached channel mean so a new sequence with a different bias works cleanly.
    cache.reset()
    assert cache._k_mean is None
    new_bias = -static_bias
    k_new = mx.array((new_bias + k_prefill_res).astype(np.float16))
    k_new_out, _ = cache.update_and_fetch(k_new, v_prefill)
    mx.eval(k_new_out)
    reset_residual_snr = _snr_db(
        np.array(k_new, dtype=np.float32) - new_bias,
        np.array(k_new_out, dtype=np.float32) - new_bias,
    )
    assert reset_residual_snr >= min_residual_snr


def test_make_turboquant_cache_reads_mlx_lm_args():
    """make_turboquant_cache should introspect model.args (mlx_lm convention) as well as model.config."""
    mock_model = SimpleNamespace(
        args=SimpleNamespace(
            num_hidden_layers=28,
            num_key_value_heads=2,
            num_attention_heads=12,
            hidden_size=1536,
        )
    )
    caches = make_turboquant_cache(mock_model, kv_bits=4)
    assert len(caches) == 28
    assert caches[0].n_kv_heads == 2
    assert caches[0].head_dim == 128
    assert caches[0].kv_bits == 4
    assert caches[-1].layer_idx == 27
