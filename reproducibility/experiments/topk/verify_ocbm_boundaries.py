"""Independent finite checks for the clustered and random-cutoff propositions."""

import argparse
import json
import math
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np


def check_clusters():
    checks = 0
    for k in range(2, 7):
        first = frozenset(range(k))
        second = frozenset(range(k, 2*k))
        targets = [frozenset(a) for a in combinations(range(2*k), k)]
        for m in range(k, 2*k - 1):
            mixed = frozenset(range(k-1)) | frozenset(range(k, m+1))
            assert len(mixed) == m and not (first <= mixed or second <= mixed)
            noise_count = math.comb(m, k)
            for noise in (Fraction(1, 20), Fraction(1, 4)):
                for smoothing in (Fraction(0), Fraction(1, 10)):
                    probabilities = [
                        (1-smoothing) * ((1-noise)/2 * (a == first or a == second)
                                         + noise/noise_count * (a <= mixed)) + smoothing/len(targets)
                        for a in targets
                    ]
                    assert sum(probabilities) == 1
                    by_item = [sum(p for a, p in zip(targets, probabilities) if i in a)
                               for i in range(2*k)]
                    assert min(by_item[i] for i in mixed) > max(by_item[i] for i in set(range(2*k))-mixed)
                    baseline = sum(p for a, p in zip(targets, probabilities) if a <= mixed)
                    assert baseline == (1-smoothing)*noise + smoothing*Fraction(noise_count, len(targets))
                    # The theorem uses a single block-containing witness. For the
                    # smallest and largest budgets also enumerate the whole action family.
                    witness = first | frozenset(range(k, m))
                    best = sum(p for a, p in zip(targets, probabilities) if a <= witness)
                    if m in (k, 2*k-2):
                        best = max(sum(p for a, p in zip(targets, probabilities) if a <= c)
                                   for c in map(frozenset, combinations(range(2*k), m)))
                    assert best - baseline >= (1-smoothing)*(1-3*noise)/2
                    checks += 1
    return checks


def check_gaussian_swaps():
    nodes, weights = np.polynomial.legendre.leggauss(128)

    def integral(lower, upper, scale):
        # Integrate out the lower-valued residual analytically. Split at the
        # upper cutoff so each quadrature interval has a smooth integrand.
        limit = 12*scale
        def cdf(values, s):
            return np.array([.5*(1+math.erf(x/(s*math.sqrt(2)))) for x in values])
        def density(values, s):
            return np.exp(-.5*(values/s)**2)/(s*math.sqrt(2*math.pi))
        edges = [lower, upper, limit] if lower < upper else [lower, limit]
        value = 0.
        for a, b in zip(edges, edges[1:]):
            x = (a+b)/2 + nodes*(b-a)/2
            y = np.minimum(x, upper)
            value += (b-a)/2 * float(weights @ (density(x, scale)*cdf(y, 1)
                                              - density(x, 1)*cdf(y, scale)))
        return value

    thresholds = (-4., -2., -1., -.5, 0., .5, 1., 2., 4.)
    checks = 0
    largest_reflection_residual = 0.
    for scale in (1., 1.25, 2., 4.):
        for lower, upper in combinations(thresholds, 2):
            actual = integral(lower, upper, scale)
            reflected = integral(-upper, -lower, scale)
            error = abs(actual + reflected)
            largest_reflection_residual = max(largest_reflection_residual, error)
            assert error < 1e-12
            if upper + lower == 0:
                assert abs(actual) < 1e-12
            elif upper + lower > 0:
                assert actual >= -1e-12
            else:
                assert actual <= 1e-12
            checks += 1
    return checks, largest_reflection_residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    clustered = check_clusters()
    gaussian, reflection_error = check_gaussian_swaps()
    report = {
        "scope": "Exact finite probability arithmetic and Gaussian quadrature; no market fits or new market observations.",
        "clustered_constructions_checked": clustered,
        "gaussian_cutoff_swap_checks": gaussian,
        "max_absolute_gaussian_reflection_error": reflection_error,
        "numpy": np.__version__,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
