import pytest

from edgellm import config, memory
from edgellm.memory import MemoryCeilingError


def test_guard_passes_when_ample(monkeypatch):
    monkeypatch.setattr(memory, "available_ram_gb", lambda: 16.0)
    memory.guard(5.0, "small model")  # 16 - 5 = 11 free ≥ reserve → ok


def test_guard_aborts_when_would_breach_reserve(monkeypatch):
    monkeypatch.setattr(memory, "available_ram_gb", lambda: 5.0)
    # 5 - 3 = 2 free < OS_RESERVE (4) → abort
    with pytest.raises(MemoryCeilingError):
        memory.guard(3.0, "big load")


def test_guard_aborts_above_model_budget(monkeypatch):
    monkeypatch.setattr(memory, "available_ram_gb", lambda: 100.0)  # plenty free…
    # …but the model itself exceeds the static budget ceiling → still refuse.
    with pytest.raises(MemoryCeilingError):
        memory.guard(config.SAFE_MODEL_BUDGET_GB + 1, "oversized model")


def test_fits_budget(monkeypatch):
    monkeypatch.setattr(memory, "available_ram_gb", lambda: 16.0)
    assert memory.fits_budget(5.0) is True
    assert memory.fits_budget(config.SAFE_MODEL_BUDGET_GB + 1) is False


def test_kv_cache_grows_with_tokens():
    small = memory.est_kv_cache_gb(1000)
    big = memory.est_kv_cache_gb(8000)
    assert big > small > 0
    # 8x the tokens → ~8x the cache (linear), the reason for the hard context cap.
    assert abs(big / small - 8.0) < 0.01


def test_available_ram_is_positive():
    assert memory.available_ram_gb() > 0
