import math

from pumice.profile import profile


def test_tiny_profile_runs_on_cpu():
    """Exercises the full forward+backward path on a 2-layer model so CI can
    catch graph-level shape/routing bugs without a GPU."""
    report = profile(size="tiny", batch_size=2, seq_len=64)

    assert report["size"] == "tiny"
    assert report["total_params"] > 0
    assert report["active_params"] < report["total_params"]
    assert math.isfinite(report["loss"])
    assert report["forward_ms"] > 0
    assert report["backward_ms"] > 0
    assert report["tokens_per_sec"] > 0
