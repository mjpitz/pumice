import math

import pytest

from pumice.estimate import estimate


def test_estimate_basic_math():
    r = estimate(
        total_tokens=10_000_000_000,
        tokens_per_sec=5000,
        hourly_rate_usd=18.0,
        overhead_factor=1.0,
    )
    # 10B tokens / 5000 tok/s = 2,000,000 s = 555.56 hours
    assert math.isclose(r.hours, 10_000_000_000 / 5000 / 3600, rel_tol=1e-6)
    assert math.isclose(r.cost_usd, r.hours * 18.0, rel_tol=1e-6)
    assert math.isclose(r.cost_per_1b_tokens_usd, r.cost_usd / 10.0, rel_tol=1e-6)


def test_estimate_overhead_multiplies_hours_and_cost():
    base = estimate(1_000_000_000, 1000, 10.0, overhead_factor=1.0)
    with_overhead = estimate(1_000_000_000, 1000, 10.0, overhead_factor=1.3)
    assert math.isclose(with_overhead.hours, base.hours * 1.3, rel_tol=1e-6)
    assert math.isclose(with_overhead.cost_usd, base.cost_usd * 1.3, rel_tol=1e-6)


@pytest.mark.parametrize("tps,tokens", [(0, 1_000_000), (-1, 1_000_000), (1000, 0), (1000, -1)])
def test_estimate_rejects_non_positive_inputs(tps, tokens):
    with pytest.raises(ValueError):
        estimate(tokens, tps, hourly_rate_usd=1.0)
