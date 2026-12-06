"""Unit tests for TurboQuantKVCache round-trip fidelity and mlx_lm compatibility."""

import math
import numpy as np
import mlx.core as mx
import pytest

from turboquant_mlx_full.kv_cache import TurboQuantKVCache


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
