"""95% ranges for benchmark results, so a count like "0 of 52" is read with its uncertainty.

- Counts (k of n cases): the exact Clopper-Pearson interval. For 0 of n the upper end is the largest
  rate still consistent with seeing none (about 3.7/n; 0 of 52 -> under 6.8%).
- Means of a per-case score (e.g. ccDice): a percentile bootstrap over cases with a fixed seed, so the
  same numbers always give the same range.

Cases from one benchmark set share their 13 scans, so these ranges treat cases as independent when
they are not fully; read them as the least uncertainty there is.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta


def proportion_ci(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) range for a rate seen as k of n."""
    if n <= 0:
        raise ValueError("n must be positive")
    a = (1 - level) / 2
    low = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    high = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return low, high


def mean_ci(values, level: float = 0.95, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high): the mean of per-case values with a percentile bootstrap range."""
    x = np.asarray([v for v in values if v is not None and not np.isnan(v)], float)
    if x.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def fmt_count(k: int, n: int) -> str:
    """'48 of 52 (92%, 95% range 81-98%)'."""
    low, high = proportion_ci(k, n)
    return f"{k} of {n} ({100 * k / n:.0f}%, 95% range {100 * low:.0f}-{100 * high:.0f}%)"


def fmt_mean(values, digits: int = 3) -> str:
    """'0.991 (95% range 0.985-0.996)'."""
    m, low, high = mean_ci(values)
    return f"{m:.{digits}f} (95% range {low:.{digits}f}-{high:.{digits}f})"
