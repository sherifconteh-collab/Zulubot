"""Tests for the HAR volatility model, Student-t valuation and the Up/Down strategy."""

from __future__ import annotations

import logging
import math
import random
import unittest
from datetime import datetime, timezone
from typing import Any

from trading_bot.broker import PaperBroker
from trading_bot.config import HarUpDownConfig, RiskConfig
from trading_bot.har_model import (
    HarVolModel,
    realized_variance_rate,
    student_t_cdf,
    taker_fee_per_share,
    up_probability,
)
from trading_bot.models import PolymarketMarket, PortfolioState
from trading_bot.polymarket_broker import PolymarketBroker
from trading_bot.risk import RiskManager
from trading_bot.strategies.har_updown import (
    HarUpDownStrategy,
    kelly_fraction,
    parse_levels,
    price_at,
    time_weighted_average,
    value_window,
    walk_asks,
)

SIGMA_PER_SEC = 8e-5  # roughly 45% annualized for BTC
START = 1_795_884_600  # a 5-minute boundary
WINDOW = 300


def _walk(seed: int, start_ts: float, seconds: int, *, step: int = 5, sigma: float = SIGMA_PER_SEC,
          price: float = 100_000.0) -> list[tuple[float, float]]:
    rng = random.Random(seed)
    out = []
    for i in range(0, seconds + 1, step):
        if i:
            price *= math.exp(rng.gauss(0.0, sigma * math.sqrt(step)))
        out.append((start_ts + i, price))
    return out


class StudentTTests(unittest.TestCase):
    def test_known_quantiles(self) -> None:
        self.assertAlmostEqual(student_t_cdf(1.0, 1), 0.75, places=9)
        self.assertAlmostEqual(student_t_cdf(2.015, 5), 0.95, places=4)
        self.assertAlmostEqual(student_t_cdf(-2.776, 4), 0.025, places=4)
        self.assertAlmostEqual(student_t_cdf(0.0, 7), 0.5, places=12)

    def test_approaches_normal_for_large_df(self) -> None:
        self.assertAlmostEqual(student_t_cdf(1.96, 10_000), 0.975, places=3)

    def test_symmetry_and_infinity(self) -> None:
        self.assertAlmostEqual(student_t_cdf(1.3, 4) + student_t_cdf(-1.3, 4), 1.0, places=12)
        self.assertEqual(student_t_cdf(float("inf"), 4), 1.0)
        self.assertEqual(student_t_cdf(float("-inf"), 4), 0.0)

    def test_rejects_bad_df(self) -> None:
        with self.assertRaises(ValueError):
            student_t_cdf(0.1, 0)


class UpProbabilityTests(unittest.TestCase):
    def test_at_the_money_is_half(self) -> None:
        self.assertAlmostEqual(up_probability(100.0, 100.0, 1e-4), 0.5, places=12)

    def test_higher_reference_lowers_p_up(self) -> None:
        low = up_probability(100.0, 100.05, 1e-4)
        high = up_probability(100.0, 100.50, 1e-4)
        self.assertGreater(0.5, low)
        self.assertGreater(low, high)

    def test_gap_is_harder_to_close_when_volatility_is_low(self) -> None:
        calm = up_probability(100.0, 100.2, 1e-6)
        wild = up_probability(100.0, 100.2, 1e-4)
        self.assertLess(calm, wild)

    def test_matches_formula(self) -> None:
        nu, variance = 4.0, 4e-6
        scale = math.sqrt(variance * (nu - 2) / nu)
        expected = 1.0 - student_t_cdf(math.log(100.1 / 100.0) / scale, nu)
        self.assertAlmostEqual(up_probability(100.0, 100.1, variance, nu=nu), expected, places=12)

    def test_zero_variance_is_deterministic(self) -> None:
        self.assertEqual(up_probability(100.0, 99.0, 0.0), 1.0)
        self.assertEqual(up_probability(100.0, 101.0, 0.0), 0.0)

    def test_requires_finite_variance_df(self) -> None:
        with self.assertRaises(ValueError):
            up_probability(100.0, 100.0, 1e-4, nu=2.0)

    def test_fee_peaks_at_fifty_cents(self) -> None:
        self.assertAlmostEqual(taker_fee_per_share(0.5, rate=0.05), 0.0125)
        self.assertLess(taker_fee_per_share(0.9, rate=0.05), taker_fee_per_share(0.5, rate=0.05))
        self.assertEqual(taker_fee_per_share(0.5, rate=0.0), 0.0)


class RealizedVarianceTests(unittest.TestCase):
    def test_recovers_known_volatility(self) -> None:
        samples = _walk(1, 0, 3600, step=5)
        rate = realized_variance_rate(samples, 3600, 3600)
        self.assertIsNotNone(rate)
        self.assertAlmostEqual(rate / SIGMA_PER_SEC**2, 1.0, delta=0.2)

    def test_uneven_spacing_is_normalized_by_time(self) -> None:
        rng = random.Random(2)
        ts, price, samples = 0.0, 100_000.0, []
        for _ in range(900):
            dt = rng.choice([2.0, 5.0, 13.0])
            ts += dt
            price *= math.exp(rng.gauss(0.0, SIGMA_PER_SEC * math.sqrt(dt)))
            samples.append((ts, price))
        rate = realized_variance_rate(samples, ts, ts)
        self.assertAlmostEqual(rate / SIGMA_PER_SEC**2, 1.0, delta=0.2)

    def test_too_few_returns_is_none(self) -> None:
        self.assertIsNone(realized_variance_rate([(0.0, 100.0), (5.0, 101.0)], 5.0, 60.0))


class HarModelTests(unittest.TestCase):
    def test_prior_forecast_tracks_current_volatility(self) -> None:
        samples = _walk(3, 0, 1200)
        model = HarVolModel()
        feats = model.features(samples, 1200)
        self.assertIsNotNone(feats)
        rate = model.forecast_rate(feats)
        self.assertAlmostEqual(rate / SIGMA_PER_SEC**2, 1.0, delta=0.6)
        self.assertFalse(model.fit_info.fitted)

    def test_features_need_fifteen_minutes_of_data(self) -> None:
        self.assertIsNone(HarVolModel().features(_walk(4, 0, 400), 400))

    def test_online_fit_activates_and_stays_sane(self) -> None:
        # Alternate calm and wild regimes so volatility is genuinely predictable.
        samples: list[tuple[float, float]] = []
        price, ts = 100_000.0, 0.0
        rng = random.Random(5)
        model = HarVolModel(horizon_seconds=300, min_fit_samples=20, observation_spacing_seconds=15)
        for block in range(24):
            sigma = SIGMA_PER_SEC * (0.4 if block % 2 == 0 else 2.0)
            for _ in range(60):
                ts += 5
                price *= math.exp(rng.gauss(0.0, sigma * math.sqrt(5)))
                samples.append((ts, price))
                if ts > 900:
                    model.update(samples, ts)
        fit = model.fit_info
        self.assertTrue(fit.fitted)
        self.assertGreater(fit.samples, 20)
        self.assertTrue(all(math.isfinite(s) for s in fit.slopes))
        feats = model.features(samples, ts)
        rate = model.forecast_rate(feats)
        self.assertGreater(rate, 1e-11)
        self.assertLess(rate, 1e-6)


class PriceSeriesTests(unittest.TestCase):
    SAMPLES = [(0.0, 100.0), (10.0, 110.0), (20.0, 110.0), (40.0, 90.0)]

    def test_price_at_interpolates(self) -> None:
        self.assertEqual(price_at(self.SAMPLES, 5.0, 20), 105.0)
        self.assertEqual(price_at(self.SAMPLES, 10.0, 20), 110.0)

    def test_price_at_rejects_gaps_and_ends(self) -> None:
        self.assertIsNone(price_at(self.SAMPLES, 30.0, 5.0))
        self.assertIsNone(price_at(self.SAMPLES, -1.0, 20.0))
        self.assertIsNone(price_at(self.SAMPLES, 41.0, 20.0))

    def test_average_refuses_to_extend_a_stale_last_price(self) -> None:
        # Samples stop at 40s; an average through 300s would invent 260s of price.
        self.assertIsNone(time_weighted_average(self.SAMPLES, 0.0, 300.0, 20.0))
        self.assertIsNotNone(time_weighted_average(self.SAMPLES, 0.0, 55.0, 20.0))

    def test_average_rejects_an_outage_inside_the_window(self) -> None:
        outage = [(0.0, 100.0), (10.0, 100.0), (290.0, 100.0), (300.0, 100.0)]
        self.assertIsNone(time_weighted_average(outage, 0.0, 300.0, 20.0))

    def test_average_accepts_normal_scan_spacing(self) -> None:
        # Ticks arrive a little over 20s apart in production; that is not an outage.
        ticks = [(i * 20.2, 100.0 + i * 0.01) for i in range(0, 30)]
        self.assertIsNotNone(time_weighted_average(ticks, 0.0, 580.0, 30.0))

    def test_time_weighted_average(self) -> None:
        # Trapezoids: (100+110)/2*10 + 110*10 + (110+90)/2*20 = 1050 + 1100 + 2000
        self.assertAlmostEqual(time_weighted_average(self.SAMPLES, 0.0, 40.0, 20.0), 4150.0 / 40.0)


class ValuationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = HarUpDownConfig(enabled=True)

    def _samples(self, start_price: float, end_price: float, seconds: int) -> list[tuple[float, float]]:
        n = seconds // 5
        return [(START + i * 5, start_price + (end_price - start_price) * i / n) for i in range(n + 1)]

    def test_no_reference_returns_none(self) -> None:
        samples = [(START + 100, 100.0), (START + 105, 100.0)]
        self.assertIsNone(value_window(
            samples, window_start=START, window_seconds=WINDOW, now=START + 105,
            spot=100.0, var_rate=1e-8, config=self.cfg,
        ))

    def test_at_window_start_is_a_coin_flip(self) -> None:
        samples = [(START - 5, 100_000.0), (START, 100_000.0), (START + 5, 100_000.0)]
        val = value_window(
            samples, window_start=START, window_seconds=WINDOW, now=START + 5,
            spot=100_000.0, var_rate=6e-9, config=self.cfg,
        )
        assert val is not None
        self.assertAlmostEqual(val.p_up, 0.5, delta=0.01)

    def test_elapsed_gain_is_locked_in_under_twap(self) -> None:
        # Price rose 0.2% over the first 200s then is flat; with 100s left the average
        # is already above the reference, so Up is much likelier than under plain spot.
        samples = self._samples(100_000.0, 100_200.0, 200)
        kwargs = dict(window_start=START, window_seconds=WINDOW, now=START + 200,
                      spot=100_200.0, var_rate=6e-9)
        twap = value_window(samples, config=self.cfg, **kwargs)
        spot_cfg = HarUpDownConfig(enabled=True, settlement="spot")
        spot = value_window(samples, config=spot_cfg, **kwargs)
        assert twap is not None and spot is not None
        self.assertGreater(twap.p_up, 0.9)
        self.assertGreater(twap.p_up, spot.p_up)
        self.assertLess(twap.effective_reference, 100_000.0)  # remaining average only needs to beat this

    def test_spot_mode_uses_reference_directly(self) -> None:
        samples = self._samples(100_000.0, 99_900.0, 100)
        cfg = HarUpDownConfig(enabled=True, settlement="spot")
        val = value_window(
            samples, window_start=START, window_seconds=WINDOW, now=START + 100,
            spot=99_900.0, var_rate=6e-9, config=cfg,
        )
        assert val is not None
        self.assertEqual(val.effective_reference, val.reference)
        self.assertLess(val.p_up, 0.5)


class BookTests(unittest.TestCase):
    def test_parse_levels_sorts_and_filters(self) -> None:
        levels = [{"price": "0.47", "size": "10"}, {"price": "0.45", "size": "5"},
                  {"price": "bad", "size": "1"}, {"price": "1.2", "size": "5"}, {"price": "0.5", "size": "0"}]
        self.assertEqual(parse_levels(levels), [(0.45, 5.0), (0.47, 10.0)])
        self.assertEqual(parse_levels(None), [])

    def test_walk_asks_spans_levels_and_respects_limits(self) -> None:
        asks = [(0.40, 10.0), (0.42, 10.0), (0.60, 100.0)]
        fill = walk_asks(asks, budget=100.0, max_price=0.45, fee_rate=0.0, fee_exponent=1.0)
        assert fill is not None
        self.assertAlmostEqual(fill.shares, 20.0)
        self.assertAlmostEqual(fill.cost, 8.2)
        small = walk_asks(asks, budget=2.0, max_price=0.45, fee_rate=0.0, fee_exponent=1.0)
        assert small is not None
        self.assertAlmostEqual(small.shares, 5.0)
        self.assertIsNone(walk_asks(asks, budget=10.0, max_price=0.30, fee_rate=0.0, fee_exponent=1.0))

    def test_walk_asks_includes_fees(self) -> None:
        fill = walk_asks([(0.5, 100.0)], budget=50.0, max_price=0.6, fee_rate=0.05, fee_exponent=1.0)
        assert fill is not None
        self.assertAlmostEqual(fill.avg_price, 0.5125)

    def test_kelly(self) -> None:
        self.assertAlmostEqual(kelly_fraction(0.62, 0.57), 0.05 / 0.43)
        self.assertEqual(kelly_fraction(0.50, 0.57), 0.0)


# --------------------------------------------------------------------------- #
# Strategy                                                                     #
# --------------------------------------------------------------------------- #

class FakeFeed:
    def __init__(self, samples: list[tuple[float, float]]) -> None:
        self.samples = samples

    def record_current_prices(self) -> dict[str, float]:
        return {}

    def get_history(self, symbol: str, *, lookback_seconds: float | None = None) -> list[tuple[float, float]]:
        return list(self.samples)


def _market(slug: str, closed: bool = False, prices: str = '["0.5", "0.5"]',
            best_bid: float = 0.4, best_ask: float = 0.45) -> tuple[PolymarketMarket, dict[str, Any]]:
    market = PolymarketMarket(
        condition_id="0x01da7b2f865e4a65", question="Bitcoin Up or Down", description="",
        yes_token_id="up_token", no_token_id="down_token", yes_price=0.5, no_price=0.5,
        volume_24h=1000.0, liquidity=1000.0, tags=[], end_date="", active=True, resolved=False,
    )
    raw = {
        "slug": slug, "outcomes": '["Up", "Down"]', "closed": closed, "acceptingOrders": not closed,
        "outcomePrices": prices, "feesEnabled": True,
        "feeSchedule": {"exponent": 1, "rate": 0.05, "takerOnly": True},
        "orderMinSize": 5, "bestBid": best_bid, "bestAsk": best_ask,
    }
    return market, raw


class FakeGamma:
    def __init__(self) -> None:
        self.live: dict[str, tuple[PolymarketMarket, dict[str, Any]]] = {}
        self.settled: dict[str, tuple[PolymarketMarket, dict[str, Any]]] = {}

    def get_market_by_slug(self, slug: str, *, closed: bool = False):
        return (self.settled if closed else self.live).get(slug)


class FakeClob:
    def __init__(self, books: dict[str, list[tuple[float, float]]] | None = None) -> None:
        self.books = books or {}

    def get_orderbook(self, token_id: str) -> dict[str, Any]:
        asks = self.books.get(token_id)
        if asks is None:
            return {}
        return {"asks": [{"price": str(p), "size": str(s)} for p, s in asks], "bids": []}


class HarUpDownStrategyTests(unittest.TestCase):
    NOW_TS = START + 150  # 2.5 minutes into the window, 150s left

    def setUp(self) -> None:
        self.logger = logging.getLogger("test_har_updown")
        self.paper = PaperBroker(True, self.logger)
        self.risk = RiskManager(RiskConfig(max_position_fraction=0.10))
        self.config = HarUpDownConfig(
            enabled=True, min_history_seconds=600.0, har_min_fit_samples=10_000,
        )
        self.slug = f"btc-updown-5m-{START}"
        self.gamma = FakeGamma()
        self.gamma.live[self.slug] = _market(self.slug)
        self.now = datetime.fromtimestamp(self.NOW_TS, tz=timezone.utc)

    def _samples(self, drift_to: float | None = None) -> list[tuple[float, float]]:
        """20 minutes of data ending at NOW_TS; optional linear move in the last 150s."""
        base = _walk(11, self.NOW_TS - 1200, 1200, step=5)
        base = [(START + (t - self.NOW_TS) + 150, p) for t, p in base]
        # Re-anchor: price at window start is exactly the base price at START.
        ref = price_at(base, START, 20)
        assert ref is not None
        scale = 100_000.0 / ref
        base = [(t, p * scale) for t, p in base]
        if drift_to is not None:
            base = [(t, p) for t, p in base if t <= START]
            n, rng = 30, random.Random(99)
            base += [
                (START + 5 * i,
                 (100_000.0 + (drift_to - 100_000.0) * i / n) * math.exp(rng.gauss(0.0, SIGMA_PER_SEC * math.sqrt(5))))
                for i in range(1, n + 1)
            ]
        return base

    def _strategy(self, samples, books, *, cfg: HarUpDownConfig | None = None) -> HarUpDownStrategy:
        return HarUpDownStrategy(
            config=cfg or self.config,
            price_feed=FakeFeed(samples),
            gamma_client=self.gamma,  # type: ignore[arg-type]
            clob_client=FakeClob(books),  # type: ignore[arg-type]
            polymarket_broker=PolymarketBroker(self.paper, True, self.logger),
            logger=self.logger,
        )

    def _state(self) -> PortfolioState:
        return PortfolioState(cash=10_000.0, daily_baseline_equity=10_000.0,
                              daily_baseline_date=self.now.date().isoformat(), peak_equity=10_000.0)

    def _run(self, strategy: HarUpDownStrategy, state: PortfolioState, now: datetime | None = None) -> dict[str, Any]:
        return strategy.run_once(state, broker=self.paper, risk_manager=self.risk, now=now or self.now)

    def test_disabled_and_live_mode_do_nothing(self) -> None:
        state = self._state()
        off = self._strategy([], {}, cfg=HarUpDownConfig(enabled=False))
        self.assertEqual(self._run(off, state)["status"], "disabled")
        live = HarUpDownStrategy(
            config=self.config, price_feed=FakeFeed([]), gamma_client=self.gamma,  # type: ignore[arg-type]
            clob_client=FakeClob(), polymarket_broker=PolymarketBroker(self.paper, False, self.logger),  # type: ignore[arg-type]
            logger=self.logger,
        )
        self.assertEqual(self._run(live, state)["status"], "skipped")

    def test_buys_down_when_price_fell_and_market_still_prices_coin_flip(self) -> None:
        samples = self._samples(drift_to=99_985.0)  # -0.015% into the window
        books = {"up_token": [(0.50, 500.0)], "down_token": [(0.50, 500.0)]}
        strategy = self._strategy(samples, books)
        state = self._state()
        result = self._run(strategy, state)

        ev = result["evaluations"][0]
        self.assertLess(ev["p_up"], 0.35)
        self.assertEqual(ev["action"], "buy_down", ev)
        self.assertEqual(len(result["opens"]), 1)
        pos = next(iter(state.positions.values()))
        self.assertEqual(pos.strategy, "har_updown")
        self.assertEqual(pos.meta["outcome_label"], "Down")
        self.assertTrue(pos.meta["hold_to_settlement"])
        self.assertEqual(pos.meta["token_id"], "down_token")
        self.assertGreater(pos.entry_price, 0.50)  # fee included
        self.assertLess(pos.entry_price, 0.55)
        self.assertLessEqual(pos.quantity * pos.entry_price, self.config.max_trade_usd + 0.01)

    def test_buys_up_when_price_rose(self) -> None:
        samples = self._samples(drift_to=100_020.0)
        books = {"up_token": [(0.50, 500.0)], "down_token": [(0.50, 500.0)]}
        state = self._state()
        result = self._run(self._strategy(samples, books), state)
        self.assertEqual(result["evaluations"][0]["action"], "buy_up")
        self.assertEqual(next(iter(state.positions.values())).meta["token_id"], "up_token")

    def test_skips_when_market_already_prices_it_in(self) -> None:
        samples = self._samples(drift_to=99_985.0)
        books = {"up_token": [(0.30, 500.0)], "down_token": [(0.70, 500.0)]}
        state = self._state()
        result = self._run(self._strategy(samples, books), state)
        self.assertEqual(result["evaluations"][0]["action"], "skip")
        self.assertEqual(state.positions, {})

    def test_does_not_buy_the_same_window_twice(self) -> None:
        samples = self._samples(drift_to=99_985.0)
        books = {"up_token": [(0.50, 500.0)], "down_token": [(0.50, 500.0)]}
        strategy, state = self._strategy(samples, books), self._state()
        self._run(strategy, state)
        second = self._run(strategy, state)
        self.assertEqual(second["evaluations"][0]["reason"], "already_positioned")
        self.assertEqual(len(state.positions), 1)

    def test_thin_book_limits_size_and_slippage_can_kill_the_edge(self) -> None:
        samples = self._samples(drift_to=99_985.0)
        thin = {"up_token": [(0.50, 500.0)], "down_token": [(0.50, 6.0), (0.51, 6.0)]}
        state = self._state()
        result = self._run(self._strategy(samples, thin), state)
        self.assertEqual(result["evaluations"][0]["action"], "buy_down")
        pos = next(iter(state.positions.values()))
        self.assertLessEqual(pos.quantity, 12.001)

        worse = {"up_token": [(0.50, 500.0)], "down_token": [(0.50, 6.0), (0.90, 500.0)]}
        state2 = self._state()
        result2 = self._run(self._strategy(samples, worse), state2)
        # 0.90 is beyond max_slippage, so only the 6 shares at 0.50 are available.
        self.assertLessEqual(next(iter(state2.positions.values())).quantity, 6.001)
        self.assertEqual(result2["evaluations"][0]["action"], "buy_down")

    def test_falls_back_to_gamma_top_of_book_with_smaller_cap(self) -> None:
        samples = self._samples(drift_to=99_985.0)
        self.gamma.live[self.slug] = _market(self.slug, best_bid=0.49, best_ask=0.51)
        state = self._state()
        result = self._run(self._strategy(samples, {}), state)  # CLOB returns empty books
        self.assertEqual(result["evaluations"][0]["action"], "buy_down")
        pos = next(iter(state.positions.values()))
        self.assertEqual(pos.meta["book_source"], "gamma")
        self.assertLessEqual(pos.quantity * pos.entry_price, self.config.fallback_max_trade_usd + 0.01)

    def test_guards_warmup_stale_feed_and_kill_switch(self) -> None:
        books = {"up_token": [(0.50, 500.0)], "down_token": [(0.50, 500.0)]}
        state = self._state()
        warm = self._strategy(self._samples(drift_to=99_985.0)[-40:], books)
        self.assertEqual(self._run(warm, state)["status"], "warming_up")

        stale_samples = self._samples(drift_to=99_985.0)
        late = datetime.fromtimestamp(self.NOW_TS + 120, tz=timezone.utc)
        self.assertEqual(self._run(self._strategy(stale_samples, books), state, late)["status"], "stale_feed")

        halted = self._state()
        halted.kill_switch_engaged = True
        result = self._run(self._strategy(self._samples(drift_to=99_985.0), books), halted)
        self.assertEqual(result["opens"], [])
        self.assertEqual(result["decisions"][0]["reason"], "risk_guardrails")

    def test_window_timing_gate(self) -> None:
        books = {"up_token": [(0.50, 500.0)], "down_token": [(0.50, 500.0)]}
        early = datetime.fromtimestamp(START + 5, tz=timezone.utc)
        # The feed only holds ticks up to "now", as it would live.
        samples = [(t, p) for t, p in self._samples(drift_to=99_985.0) if t <= START + 5]
        strategy = self._strategy(samples, books)
        result = strategy.run_once(self._state(), broker=self.paper, risk_manager=self.risk, now=early)
        self.assertEqual(result["opens"], [])
        self.assertEqual(result["evaluations"][0]["reason"], "window_timing")

    def _open_position(self, strategy: HarUpDownStrategy, state: PortfolioState) -> str:
        self._run(strategy, state)
        return next(iter(state.positions))

    def test_settles_from_polymarket_resolution(self) -> None:
        samples = self._samples(drift_to=99_985.0)
        books = {"up_token": [(0.50, 500.0)], "down_token": [(0.50, 500.0)]}
        strategy, state = self._strategy(samples, books), self._state()
        symbol = self._open_position(strategy, state)
        pos = state.positions[symbol]
        cash_before = state.cash
        shares = pos.quantity

        # Not settled before the window ends.
        self.assertEqual(self._run(strategy, state)["closes"], [])

        self.gamma.settled[self.slug] = _market(self.slug, closed=True, prices='["0", "1"]')
        after = datetime.fromtimestamp(START + WINDOW + 10, tz=timezone.utc)
        late_samples = samples + [(START + WINDOW + 8, 99_840.0)]
        strategy.feed.samples = late_samples  # type: ignore[attr-defined]
        result = strategy.run_once(state, broker=self.paper, risk_manager=self.risk, now=after)
        self.assertEqual(result["closes"], [symbol])
        self.assertNotIn(symbol, state.positions)
        self.assertAlmostEqual(state.cash, cash_before + shares * 1.0, places=2)
        self.assertGreater(state.realized_pnl, 0)

    def test_losing_settlement_pays_nothing(self) -> None:
        samples = self._samples(drift_to=99_985.0)
        books = {"up_token": [(0.50, 500.0)], "down_token": [(0.50, 500.0)]}
        strategy, state = self._strategy(samples, books), self._state()
        symbol = self._open_position(strategy, state)
        cash_before = state.cash
        self.gamma.settled[self.slug] = _market(self.slug, closed=True, prices='["1", "0"]')
        after = datetime.fromtimestamp(START + WINDOW + 10, tz=timezone.utc)
        strategy.feed.samples = samples + [(START + WINDOW + 8, 100_100.0)]  # type: ignore[attr-defined]
        strategy.run_once(state, broker=self.paper, risk_manager=self.risk, now=after)
        self.assertNotIn(symbol, state.positions)
        self.assertAlmostEqual(state.cash, cash_before, places=2)
        self.assertLess(state.realized_pnl, 0)

    def test_falls_back_to_feed_when_polymarket_is_silent(self) -> None:
        samples = self._samples(drift_to=99_985.0)
        books = {"up_token": [(0.50, 500.0)], "down_token": [(0.50, 500.0)]}
        strategy, state = self._strategy(samples, books), self._state()
        symbol = self._open_position(strategy, state)
        tail = [(START + 30 * 5 + 5 * i, 99_985.0) for i in range(1, 140)]
        strategy.feed.samples = samples + [x for x in tail if x[0] <= START + WINDOW + 60]  # type: ignore[attr-defined]

        soon = datetime.fromtimestamp(START + WINDOW + 60, tz=timezone.utc)
        self.assertEqual(strategy.run_once(state, broker=self.paper, risk_manager=self.risk, now=soon)["closes"], [])
        later = datetime.fromtimestamp(START + WINDOW + 320, tz=timezone.utc)
        strategy.feed.samples = samples + tail + [(START + WINDOW + 315, 99_985.0)]  # type: ignore[attr-defined]
        result = strategy.run_once(state, broker=self.paper, risk_manager=self.risk, now=later)
        self.assertEqual(result["closes"], [symbol])
        self.assertGreater(state.realized_pnl, 0)  # Down was the right call


class ExemptionTests(unittest.TestCase):
    def test_trailing_stop_ignores_hold_to_settlement_positions(self) -> None:
        from trading_bot.models import Position

        risk = RiskManager(RiskConfig(trailing_stop_pct=0.10))
        state = PortfolioState(cash=1000.0, daily_baseline_equity=1000.0,
                               daily_baseline_date="2026-01-01", peak_equity=1000.0)
        held = Position("PM:a:YES", "prediction", "har_updown", 10.0, 0.5, 0.2, "t", {"hold_to_settlement": True})
        normal = Position("PM:b:YES", "prediction", "polymarket", 10.0, 0.5, 0.2, "t", {})
        state.positions = {held.symbol: held, normal.symbol: normal}
        state.position_high_watermarks = {held.symbol: 0.5, normal.symbol: 0.5}
        self.assertEqual(risk.check_trailing_stops(state), ["PM:b:YES"])


if __name__ == "__main__":
    unittest.main()
