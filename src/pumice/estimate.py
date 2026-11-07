from dataclasses import dataclass


@dataclass
class CostEstimate:
    total_tokens: int
    tokens_per_sec: float
    hourly_rate_usd: float
    overhead_factor: float
    hours: float
    cost_usd: float
    cost_per_1b_tokens_usd: float


def estimate(
    total_tokens: int,
    tokens_per_sec: float,
    hourly_rate_usd: float,
    overhead_factor: float = 1.3,
) -> CostEstimate:
    """Project cost of a training run.

    overhead_factor is a multiplier covering restarts, slower-than-theoretical
    throughput, warmup overhead, and incidental idle time. 1.3 (30% headroom) is
    a reasonable default for spot-instance runs.
    """
    if tokens_per_sec <= 0:
        raise ValueError("tokens_per_sec must be positive")
    if total_tokens <= 0:
        raise ValueError("total_tokens must be positive")
    seconds = total_tokens / tokens_per_sec
    hours = (seconds / 3600) * overhead_factor
    cost = hours * hourly_rate_usd
    return CostEstimate(
        total_tokens=total_tokens,
        tokens_per_sec=tokens_per_sec,
        hourly_rate_usd=hourly_rate_usd,
        overhead_factor=overhead_factor,
        hours=hours,
        cost_usd=cost,
        cost_per_1b_tokens_usd=cost / (total_tokens / 1e9),
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(prog="pumice.estimate")
    parser.add_argument(
        "--tokens", type=float, required=True, help="total training tokens (e.g. 10e9)"
    )
    parser.add_argument(
        "--tps",
        type=float,
        required=True,
        help="sustained global tokens per second (measure with a short pilot run)",
    )
    parser.add_argument("--rate", type=float, required=True, help="instance USD per hour")
    parser.add_argument(
        "--overhead",
        type=float,
        default=1.3,
        help="multiplier for restarts / slowdowns (default 1.3 = 30%% headroom)",
    )
    args = parser.parse_args()

    r = estimate(int(args.tokens), args.tps, args.rate, args.overhead)
    print(f"tokens:              {r.total_tokens:,}")
    print(f"sustained tok/s:     {r.tokens_per_sec:,.0f}")
    print(f"hourly rate:         ${r.hourly_rate_usd:.2f}/hr")
    print(f"overhead factor:     {r.overhead_factor:.2f}×")
    print(f"estimated hours:     {r.hours:.1f}")
    print(f"estimated cost:      ${r.cost_usd:.2f}")
    print(f"cost per 1B tokens:  ${r.cost_per_1b_tokens_usd:.2f}")


if __name__ == "__main__":
    main()
