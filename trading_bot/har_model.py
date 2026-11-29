"""HAR volatility forecasting and Student-t valuation for short-dated binary markets.

Two small, dependency-free building blocks used by the Polymarket "Up or Down"
strategy (``strategies/har_updown.py``):

1. ``HarVolModel`` - a HAR-RV (heterogeneous autoregressive realized variance)
   forecaster.  It regresses the log of the variance rate realized over the next
   ``horizon_seconds`` on the logs of the variance rates realized over the last
   1, 5 and 15 minutes:

       ln(v) = b0 + b1 ln(RV1) + b5 ln(RV5) + b15 ln(RV15)

   Variance is expressed as a *rate* (variance per second) so irregularly
   sampled REST ticks work: ``sum(r_i^2) / sum(dt_i)``.  The coefficients start
   at a persistence prior (slopes sum to one) and are refit online by ridge
   regression toward that prior as realized targets mature, so the model is
   usable immediately and adapts as data accumulates.

2. ``up_probability`` - Student-t valuation of "ends above the reference level":

       p_up = 1 - T_nu[(ln(K / S) - mu) / s]

   where the scale ``s`` is set so the t distribution has the forecast variance.
   ``student_t_cdf`` is implemented with the regularized incomplete beta
   function, so no scipy is needed.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Sequence

Sample = tuple[float, float]  # (unix timestamp seconds, price)

# Per-second variance bounds.  BTC at 50% annualized vol is about 8e-9 per
# second; these bounds only stop a flat feed or a bad tick from producing
# log(0) or an absurd forecast.
MIN_VAR_RATE = 1e-11
MAX_VAR_RATE = 1e-5

HAR_WINDOWS_SECONDS = (60.0, 300.0, 900.0)


# --------------------------------------------------------------------------- #
# Student-t distribution                                                       #
# --------------------------------------------------------------------------- #

def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """I_x(a, b) for 0 <= x <= 1."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(log_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(x: float, nu: float) -> float:
    """CDF of the standard Student-t distribution with ``nu`` degrees of freedom."""
    if nu <= 0:
        raise ValueError("degrees of freedom must be positive")
    if math.isnan(x):
        raise ValueError("x must not be NaN")
    if math.isinf(x):
        return 1.0 if x > 0 else 0.0
    if x == 0.0:
        return 0.5
    tail = 0.5 * regularized_incomplete_beta(nu / (nu + x * x), nu / 2.0, 0.5)
    return 1.0 - tail if x > 0 else tail


def up_probability(
    spot: float,
    reference: float,
    variance: float,
    *,
    nu: float = 4.0,
    mu: float = 0.0,
) -> float:
    """P(final level >= reference) under a Student-t log-return model.

    ``variance`` is the forecast variance of the log return over the remaining
    time.  The t scale is chosen so the distribution's variance equals it
    (``s^2 = variance * (nu - 2) / nu``), which needs ``nu > 2``.
    """
    if spot <= 0 or reference <= 0:
        raise ValueError("spot and reference must be positive")
    if nu <= 2:
        raise ValueError("nu must be greater than 2 for a finite variance")
    if variance <= 0:
        # No remaining uncertainty: the sign of the gap decides.
        gap = math.log(reference / spot) - mu
        return 0.0 if gap > 0 else 1.0
    scale = math.sqrt(variance * (nu - 2.0) / nu)
    z = (math.log(reference / spot) - mu) / scale
    return 1.0 - student_t_cdf(z, nu)


def taker_fee_per_share(price: float, *, rate: float, exponent: float = 1.0) -> float:
    """Polymarket crypto up/down taker fee per share: ``rate * (p * (1 - p)) ** exponent``.

    The rate and exponent come from the market's own ``feeSchedule``; a market
    with fees disabled should pass ``rate=0``.
    """
    if rate <= 0 or price <= 0 or price >= 1:
        return 0.0
    return rate * (price * (1.0 - price)) ** exponent


# --------------------------------------------------------------------------- #
# Realized variance                                                            #
# --------------------------------------------------------------------------- #

def realized_variance_rate(
    samples: Sequence[Sample],
    end: float,
    window_seconds: float,
    *,
    min_returns: int = 2,
    min_coverage: float = 0.0,
) -> float | None:
    """Variance per second realized over ``(end - window_seconds, end]``.

    Uses ``sum(r^2) / sum(dt)`` over consecutive samples inside the window, so
    unevenly spaced ticks are handled.  Returns None when fewer than
    ``min_returns`` returns are available, or when the returns cover less than
    ``min_coverage`` of the window (a feed that only started 6 minutes ago has
    no genuine 15-minute variance).
    """
    start = end - window_seconds
    sum_sq = 0.0
    sum_dt = 0.0
    count = 0
    prev: Sample | None = None
    for ts, price in samples:
        if ts > end:
            break
        if ts < start or price <= 0:
            continue
        if prev is not None and ts > prev[0]:
            ret = math.log(price / prev[1])
            sum_sq += ret * ret
            sum_dt += ts - prev[0]
            count += 1
        prev = (ts, price)
    if count < min_returns or sum_dt <= 0 or sum_dt < min_coverage * window_seconds:
        return None
    return sum_sq / sum_dt


def _clamp_rate(rate: float) -> float:
    return min(MAX_VAR_RATE, max(MIN_VAR_RATE, rate))


# --------------------------------------------------------------------------- #
# HAR model                                                                    #
# --------------------------------------------------------------------------- #

def _solve_linear(matrix: list[list[float]], rhs: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting; None if singular."""
    n = len(rhs)
    a = [row[:] + [rhs[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            return None
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(col + 1, n):
            factor = a[r][col] / a[col][col]
            for c in range(col, n + 1):
                a[r][c] -= factor * a[col][c]
    out = [0.0] * n
    for r in range(n - 1, -1, -1):
        out[r] = (a[r][n] - sum(a[r][c] * out[c] for c in range(r + 1, n))) / a[r][r]
    return out


@dataclass(frozen=True)
class HarFit:
    intercept: float
    slopes: tuple[float, float, float]
    resid_var: float
    samples: int
    fitted: bool  # False while still running on the prior


class HarVolModel:
    """Online HAR-RV forecaster of the variance rate over the next ``horizon_seconds``."""

    def __init__(
        self,
        *,
        horizon_seconds: float = 300.0,
        prior_slopes: tuple[float, float, float] = (0.3, 0.4, 0.3),
        ridge: float = 20.0,
        min_fit_samples: int = 40,
        max_samples: int = 600,
        observation_spacing_seconds: float = 15.0,
        min_coverage: float = 0.6,
    ) -> None:
        self.min_coverage = min_coverage
        self.horizon_seconds = horizon_seconds
        self.prior_slopes = prior_slopes
        self.ridge = ridge
        self.min_fit_samples = min_fit_samples
        self.observation_spacing_seconds = observation_spacing_seconds
        self._pending: deque[tuple[float, tuple[float, float, float]]] = deque()
        self._train: deque[tuple[tuple[float, float, float], float]] = deque(maxlen=max_samples)
        self._fit = HarFit(0.0, prior_slopes, 0.0, 0, False)

    @property
    def fit_info(self) -> HarFit:
        return self._fit

    def features(self, samples: Sequence[Sample], now: float) -> tuple[float, float, float] | None:
        """ln of the 1, 5 and 15 minute realized variance rates, or None if any is missing."""
        logs: list[float] = []
        for window in HAR_WINDOWS_SECONDS:
            rate = realized_variance_rate(samples, now, window, min_coverage=self.min_coverage)
            if rate is None:
                return None
            logs.append(math.log(_clamp_rate(rate)))
        return (logs[0], logs[1], logs[2])

    def update(self, samples: Sequence[Sample], now: float) -> None:
        """Mature pending observations into training rows and queue a new one."""
        refit = False
        while self._pending and self._pending[0][0] + self.horizon_seconds <= now:
            t0, feats = self._pending.popleft()
            if now - t0 > 3 * self.horizon_seconds:
                continue  # we were not called for too long; the target would be stale
            target = realized_variance_rate(samples, t0 + self.horizon_seconds, self.horizon_seconds)
            if target is None:
                continue
            self._train.append((feats, math.log(_clamp_rate(target))))
            refit = True

        feats_now = self.features(samples, now)
        if feats_now is not None and (
            not self._pending
            or now - self._pending[-1][0] >= self.observation_spacing_seconds
        ):
            self._pending.append((now, feats_now))

        if refit and len(self._train) >= self.min_fit_samples:
            self._refit()

    def _refit(self) -> None:
        rows = list(self._train)
        n = len(rows)
        x_mean = [sum(r[0][j] for r in rows) / n for j in range(3)]
        y_mean = sum(r[1] for r in rows) / n
        xc = [[r[0][j] - x_mean[j] for j in range(3)] for r in rows]
        yc = [r[1] - y_mean for r in rows]
        lam = self.ridge
        a = [
            [sum(row[i] * row[j] for row in xc) + (lam if i == j else 0.0) for j in range(3)]
            for i in range(3)
        ]
        b = [
            sum(row[i] * y for row, y in zip(xc, yc)) + lam * self.prior_slopes[i]
            for i in range(3)
        ]
        slopes = _solve_linear(a, b)
        if slopes is None or not all(math.isfinite(s) for s in slopes):
            return
        intercept = y_mean - sum(slopes[j] * x_mean[j] for j in range(3))
        resid = [yc[i] - sum(slopes[j] * xc[i][j] for j in range(3)) for i in range(n)]
        resid_var = sum(r * r for r in resid) / n
        self._fit = HarFit(intercept, (slopes[0], slopes[1], slopes[2]), resid_var, n, True)

    def forecast_rate(self, feats: tuple[float, float, float]) -> float:
        """Expected variance per second over the horizon.

        Retransforms from logs with the lognormal mean correction
        ``exp(0.5 * resid_var)`` (capped so a noisy fit cannot inflate it).
        """
        fit = self._fit
        log_rate = fit.intercept + sum(s * f for s, f in zip(fit.slopes, feats))
        correction = 0.5 * min(fit.resid_var, 1.0)
        return _clamp_rate(math.exp(log_rate + correction))
