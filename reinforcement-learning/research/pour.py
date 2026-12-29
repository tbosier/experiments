"""Exact reference for a two-dispenser thought experiment. No simulator or learner."""

from fractions import Fraction


def interval(tail, target=200, tolerance=5):
    """Inclusive whole-mL stop readings. Tail is the amount added after release."""
    return target - tolerance - tail, target + tolerance - tail


def decide(high, p_high, cost):
    """Minimize miss probability plus the cost of one extra shutoff. Ties skip the test."""
    if not (5 <= high <= 40 and 0 <= p_high <= 1 and 0 <= cost <= 1):
        raise ValueError("high must be in [5,40], p_high and cost in [0,1]")
    low_range, high_range = interval(5), interval(high)
    if low_range[0] <= high_range[1]:
        return ("single", (low_range[0] + high_range[1]) // 2, 0)
    miss = min(p_high, 1 - p_high)
    if miss <= cost:
        return ("single", 200 - (high if p_high > Fraction(1, 2) else 5), miss)
    return ("probe", 100, cost)


def verify():
    """Check the formula against all whole-mL single stops and one feasible two-stop plan."""
    for tail in (5, 10, 14, 15, 16, 25, 40):
        for p in (Fraction(i, 10) for i in range(11)):
            for cost in (Fraction(i, 10) for i in range(11)):

                def miss(stop, tail=tail, p=p):
                    small = abs(stop + 5 - 200) > 5
                    large = abs(stop + tail - 200) > 5
                    return (1 - p) * small + p * large

                method, reading, loss = decide(tail, p, cost)
                assert loss == min(cost, min(map(miss, range(251))))
                if method == "probe":
                    for actual in (5, tail):
                        settled = reading + actual
                        remaining_stop = 200 - (settled - reading)
                        assert settled < remaining_stop
                        assert remaining_stop + actual == 200
                else:
                    assert miss(reading) == loss
    print(
        "Verified 847 combinations against every single-stop reading and the two-stop option."
    )


if __name__ == "__main__":
    verify()
    for p in [Fraction(1, 2), Fraction(19, 20)]:
        print(
            "P(long tail)",
            p,
            "decision, first stop (mL), expected loss",
            decide(25, p, Fraction(1, 10)),
        )
