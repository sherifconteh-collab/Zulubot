"""Tests for the Kalshi KXBTC15M HAR + Student-t strategy and the shared valuation changes."""

from __future__ import annotations

import logging
import math
import random
import unittest
from datetime import datetime, timezone
from typing import Any

from test_har_updown import SIGMA_PER_SEC, _walk

from trading_bot.broker import PaperBroker
from trading_bot.clients_kalshi import parse_ask_ladders
from trading_bot.config import HarUpDownConfig, HarUpDownKalshiConfig, RiskConfig
from trading_bot.models import PortfolioState
from trading_bot.risk import RiskManager
from trading_bot.strategies.har_updown import value_window, walk_asks
from trading_bot.strategies.har_updown_kalshi import KalshiHarUpDownStrategy

OPEN_TS = 1_795_884_000
CLOSE_TS = OPEN_TS + 900
NOW_TS = OPEN_TS + 450  # halfway through the window
TICKER = "KXBTC15M-26NOV281245-45"


def iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class ValuationAveragingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = HarUpDownConfig(enabled=True)
        self.flat = [(OPEN_TS + i * 5, 100_000.0) for i in range(-20, 181)]

    def _val(self, now: float, w: float | None, reference: float | None = None, samples=None):
        return value_window(
            samples or self.flat, window_start=OPEN_TS, window_seconds=900, now=now,
            spot=100_000.0, var_rate=6e-9, config=self.cfg, reference=reference, avg_window_seconds=w,
        )

    def test_variance_shrinks_with_the_averaging_window(self) -> None:
        none = self._val(OPEN_TS + 300, 0.0)
        last_minute = self._val(OPEN_TS + 300, 60.0)
        whole = self._val(OPEN_TS + 300, 900.0)
        assert none and last_minute and whole
        self.assertAlmostEqual(none.variance, 6e-9 * 600)
        self.assertAlmostEqual(last_minute.variance, 6e-9 * (600 - 60 + 20))
        self.assertGreater(none.variance, last_minute.variance)
        self.assertGreater(last_minute.variance, whole.variance)

    def test_final_minute_locks_in_elapsed_part(self) -> None:
        # Price jumped 0.1% above the reference for the first 45s of the final minute.
        samples = [(OPEN_TS + i * 5, 100_000.0) for i in range(0, 168)]
        samples += [(OPEN_TS + 840 + i * 5, 100_100.0) for i in range(0, 10)]
        val = value_window(
            samples, window_start=OPEN_TS, window_seconds=900, now=OPEN_TS + 885, spot=100_100.0,
            var_rate=6e-9, config=self.cfg, reference=100_000.0, avg_window_seconds=60.0,
        )
        assert val is not None
        self.assertLess(val.effective_reference, 100_000.0)
        self.assertGreater(val.p_up, 0.95)

    def test_explicit_reference_overrides_the_feed(self) -> None:
        low = self._val(OPEN_TS + 300, 60.0, reference=99_900.0)
        high = self._val(OPEN_TS + 300, 60.0, reference=100_100.0)
        assert low and high
        self.assertGreater(low.p_up, 0.5)
        self.assertLess(high.p_up, 0.5)


class KalshiBookTests(unittest.TestCase):
    def test_asks_are_the_other_sides_bids_mirrored(self) -> None:
        book = {"orderbook_fp": {
            "yes_dollars": [["0.4400", "30.0"], ["0.4300", "100.0"]],
            "no_dollars": [["0.5500", "20.0"], ["0.5000", "60.0"]],
        }}
        ladders = parse_ask_ladders(book)
        self.assertEqual(ladders["yes"], [(0.45, 20.0), (0.5, 60.0)])  # 1 - NO bids
        self.assertEqual(ladders["no"], [(0.56, 30.0), (0.57, 100.0)])  # 1 - YES bids

    def test_legacy_cent_layout_and_empty(self) -> None:
        ladders = parse_ask_ladders({"orderbook": {"yes": [[44, 10]], "no": [[55, 5]]}})
        self.assertEqual(ladders["yes"], [(0.45, 5.0)])
        self.assertEqual(ladders["no"], [(0.56, 10.0)])
        self.assertEqual(parse_ask_ladders({"orderbook_fp": {}}), {"yes": [], "no": []})

    def test_whole_contract_walk(self) -> None:
        fill = walk_asks([(0.50, 7.5), (0.52, 100.0)], budget=10.0, max_price=0.6,
                         fee_rate=0.07, fee_exponent=1.0, whole_shares=True)
        assert fill is not None
        self.assertEqual(fill.shares, int(fill.shares))
        self.assertLessEqual(fill.cost, 10.0)


class FakeFeed:
    def __init__(self, samples: list[tuple[float, float]]) -> None:
        self.samples = samples

    def record_current_prices(self) -> dict[str, float]:
        return {}

    def get_history(self, symbol: str, *, lookback_seconds: float | None = None):
        return list(self.samples)


class FakeKalshi:
    def __init__(self, book: dict[str, Any] | None = None, floor_strike: float = 100_000.0) -> None:
        self.market = {
            "ticker": TICKER, "open_time": iso(OPEN_TS), "close_time": iso(CLOSE_TS),
            "floor_strike": floor_strike, "result": "",
        }
        self.book = book
        self.settled_result = ""
        self.orders: list[dict[str, Any]] = []
        self.fill_count: int | None = None
        self.order_extra: dict[str, Any] = {}
        self.no_fill_fields = False
        self.fail_order = False
        self.market_calls = 0

    def get_markets(self, **kwargs: Any):
        self.market_calls += 1
        return [self.market], None

    def get_orderbook(self, ticker: str) -> dict[str, Any]:
        if self.book is None:
            raise RuntimeError("down")
        return self.book

    def get_market(self, ticker: str) -> dict[str, Any]:
        return {**self.market, "result": self.settled_result}

    def place_order(self, **kwargs: Any) -> dict[str, Any]:
        if self.fail_order:
            raise RuntimeError("rejected")
        self.orders.append(kwargs)
        if self.no_fill_fields:
            return {"order": {"order_id": "x"}}
        n = kwargs["count"] if self.fill_count is None else self.fill_count
        return {"order": {"fill_count": n, **self.order_extra}}


def _book(up_ask: float, down_ask: float, size: float = 500.0) -> dict[str, Any]:
    # Up (YES) ask = 1 - best NO bid; Down (NO) ask = 1 - best YES bid.
    return {"orderbook_fp": {
        "yes_dollars": [[f"{1 - down_ask:.4f}", str(size)]],
        "no_dollars": [[f"{1 - up_ask:.4f}", str(size)]],
    }}


class KalshiStrategyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.logger = logging.getLogger("test_har_kalshi")
        self.paper = PaperBroker(True, self.logger)
        self.risk = RiskManager(RiskConfig(max_position_fraction=0.10))
        self.config = HarUpDownKalshiConfig(enabled=True, har_min_fit_samples=10_000)
        self.now = datetime.fromtimestamp(NOW_TS, tz=timezone.utc)

    def _samples(self, drift_to: float = 100_000.0) -> list[tuple[float, float]]:
        base = _walk(21, OPEN_TS - 750, 750, step=5)  # 12.5 min before open, ends at OPEN_TS
        scale = 100_000.0 / base[-1][1]
        base = [(t, p * scale) for t, p in base]
        rng = random.Random(7)
        n = 90
        for i in range(1, n + 1):
            mean = 100_000.0 + (drift_to - 100_000.0) * i / n
            base.append((OPEN_TS + 5 * i, mean * math.exp(rng.gauss(0.0, SIGMA_PER_SEC * math.sqrt(5)))))
        return base

    def _strategy(self, samples, kalshi: FakeKalshi, *, live: bool = False,
                  cfg: HarUpDownKalshiConfig | None = None) -> KalshiHarUpDownStrategy:
        return KalshiHarUpDownStrategy(
            config=cfg or self.config, price_feed=FakeFeed(samples),
            kalshi_client=kalshi, logger=self.logger, live_trading=live,  # type: ignore[arg-type]
        )

    def _state(self, reserve: float = 0.0) -> PortfolioState:
        st = PortfolioState(cash=10_000.0, daily_baseline_equity=10_000.0,
                            daily_baseline_date=self.now.date().isoformat(), peak_equity=10_000.0)
        if reserve:
            st.cash_reserves["kalshi"] = reserve
        return st

    def _run(self, strat: KalshiHarUpDownStrategy, state: PortfolioState, now: datetime | None = None):
        return strat.run_once(state, broker=self.paper, risk_manager=self.risk, now=now or self.now)

    def test_buys_down_after_a_drop_when_the_book_is_a_coin_flip(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        state = self._state()
        result = self._run(self._strategy(samples, FakeKalshi(_book(0.50, 0.50))), state)
        ev = result["evaluations"][0]
        self.assertEqual(ev["action"], "buy_down", ev)
        self.assertLess(ev["p_up"], 0.4)
        pos = next(iter(state.positions.values()))
        self.assertEqual(pos.symbol, f"KAL:{TICKER}:NO")
        self.assertEqual(pos.meta["venue"], "kalshi")
        self.assertEqual(pos.meta["side"], "no")
        self.assertTrue(pos.meta["hold_to_settlement"])
        self.assertEqual(pos.strategy, "har_updown_kalshi")
        self.assertEqual(pos.quantity, int(pos.quantity))
        self.assertGreater(pos.entry_price, 0.50)  # fee included
        self.assertLessEqual(pos.quantity * pos.entry_price, self.config.max_trade_usd + 0.01)

    def test_buys_up_after_a_rise(self) -> None:
        samples = self._samples(drift_to=100_040.0)
        state = self._state()
        result = self._run(self._strategy(samples, FakeKalshi(_book(0.50, 0.50))), state)
        self.assertEqual(result["evaluations"][0]["action"], "buy_up")
        self.assertTrue(next(iter(state.positions)).endswith(":YES"))

    def test_skips_when_priced_in_or_basis_is_off_or_no_book(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        priced = self._run(self._strategy(samples, FakeKalshi(_book(0.33, 0.69))), self._state())
        self.assertEqual(priced["evaluations"][0]["action"], "skip")

        far = self._run(self._strategy(samples, FakeKalshi(_book(0.50, 0.50), floor_strike=101_000.0)), self._state())
        self.assertEqual(far["evaluations"][0]["reason"], "basis_too_large")

        down = self._run(self._strategy(samples, FakeKalshi(None)), self._state())
        self.assertEqual(down["evaluations"][0]["reason"], "book_unavailable")

    def test_one_position_per_window_and_market_lookup_is_cached(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        strat, state = self._strategy(samples, kalshi), self._state()
        self._run(strat, state)
        second = self._run(strat, state)
        self.assertEqual(second["evaluations"][0]["reason"], "already_positioned")
        self.assertEqual(kalshi.market_calls, 1)

    def test_guards(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        self.assertEqual(self._run(self._strategy(samples[-30:], kalshi), self._state())["status"], "warming_up")
        late = datetime.fromtimestamp(NOW_TS + 200, tz=timezone.utc)
        self.assertEqual(self._run(self._strategy(samples, kalshi), self._state(), late)["status"], "stale_feed")
        halted = self._state()
        halted.kill_switch_engaged = True
        res = self._run(self._strategy(samples, kalshi), halted)
        self.assertEqual(res["opens"], [])
        near_close = datetime.fromtimestamp(CLOSE_TS - 20, tz=timezone.utc)
        samples2 = samples + [(NOW_TS + 5 * i, 99_850.0) for i in range(1, 90)]
        res2 = self._run(self._strategy(samples2, kalshi), self._state(), near_close)
        self.assertEqual(res2["evaluations"][0]["reason"], "window_timing")
        self.assertEqual(self._run(self._strategy(samples, FakeKalshi(), cfg=HarUpDownKalshiConfig(enabled=False)),
                                   self._state())["status"], "disabled")

    def test_live_places_ioc_order_and_books_only_the_filled_contracts(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        kalshi.fill_count = 3
        state = self._state(reserve=5_000.0)
        res = self._run(self._strategy(samples, kalshi, live=True), state)
        self.assertEqual(res["evaluations"][0]["action"], "buy_down")
        order = kalshi.orders[0]
        self.assertEqual((order["side"], order["action"], order["time_in_force"]),
                         ("no", "buy", "immediate_or_cancel"))
        self.assertLessEqual(order["price_cents"], 99)
        pos = next(iter(state.positions.values()))
        self.assertEqual(pos.quantity, 3)
        self.assertEqual(pos.meta["cash_bucket"], "kalshi")
        self.assertEqual(state.cash, 10_000.0)  # paid from the Kalshi bucket

    def test_live_sizes_from_the_kalshi_bucket_when_main_cash_is_zero(self) -> None:
        # Live mode with Coinbase trading off syncs state.cash to 0; only Kalshi is funded.
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        state = self._state(reserve=5_000.0)
        state.cash = 0.0
        res = self._run(self._strategy(samples, kalshi, live=True), state)
        self.assertEqual(res["evaluations"][0]["action"], "buy_down", res["evaluations"][0])
        pos = next(iter(state.positions.values()))
        self.assertEqual(pos.meta["cash_bucket"], "kalshi")
        # Capped by the position fraction of the bucket (10% of 5,000), then max_trade_usd.
        self.assertLessEqual(pos.quantity * pos.entry_price, self.config.max_trade_usd + 0.01)
        self.assertLess(state.cash_reserves["kalshi"], 5_000.0)

    def test_live_limit_keeps_the_minimum_edge_after_fees(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        state = self._state(reserve=5_000.0)
        res = self._run(self._strategy(samples, kalshi, live=True), state)
        order = kalshi.orders[0]
        prob = res["evaluations"][0]["sides"]["Down"]["prob"]
        limit = order["price_cents"] / 100
        fee = 0.07 * limit * (1 - limit)
        self.assertGreaterEqual(prob - (limit + fee), self.config.min_edge - 1e-9)
        pos = next(iter(state.positions.values()))
        self.assertGreaterEqual(prob - pos.entry_price, self.config.min_edge - 1e-9)

    def test_live_limit_is_capped_below_the_slippage_allowance_when_edge_is_tight(self) -> None:
        # Slippage would allow 52c, but at 51c+ the edge falls under min_edge, so the limit stops at 50c.
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        tight = HarUpDownKalshiConfig(enabled=True, har_min_fit_samples=10_000, min_edge=0.1595)
        state = self._state(reserve=5_000.0)
        self._run(self._strategy(samples, kalshi, live=True, cfg=tight), state)
        self.assertEqual(kalshi.orders[0]["price_cents"], 50)

    def test_live_unfilled_or_rejected_order_books_nothing(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        for setup, reason in (("fill0", "order_not_filled"), ("fail", "order_failed")):
            kalshi = FakeKalshi(_book(0.50, 0.50))
            if setup == "fill0":
                kalshi.fill_count = 0
            else:
                kalshi.fail_order = True
            state = self._state(reserve=5_000.0)
            res = self._run(self._strategy(samples, kalshi, live=True), state)
            self.assertEqual(res["evaluations"][0]["reason"], reason)
            self.assertEqual(state.positions, {})

    def test_live_books_the_confirmed_cost_not_the_snapshot(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        kalshi.fill_count = 10
        kalshi.order_extra = {"taker_fill_cost_dollars": "5.40", "taker_fees_dollars": "0.18"}
        state = self._state(reserve=5_000.0)
        self._run(self._strategy(samples, kalshi, live=True), state)
        pos = next(iter(state.positions.values()))
        self.assertEqual(pos.quantity, 10)
        self.assertAlmostEqual(pos.entry_price, 0.558, places=3)  # (5.40 + 0.18) / 10, above the 0.50 ask

    def test_live_without_a_cost_in_the_response_books_the_worst_case(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        state = self._state(reserve=5_000.0)
        self._run(self._strategy(samples, kalshi, live=True), state)
        order = kalshi.orders[0]
        pos = next(iter(state.positions.values()))
        self.assertGreaterEqual(pos.entry_price, order["price_cents"] / 100)  # limit plus fee
        self.assertLessEqual(pos.quantity * pos.entry_price, self.config.max_trade_usd + 0.01)

    def test_live_order_with_unreadable_fill_count_books_nothing(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        kalshi.no_fill_fields = True
        state = self._state(reserve=5_000.0)
        res = self._run(self._strategy(samples, kalshi, live=True), state)
        self.assertEqual(res["evaluations"][0]["reason"], "fill_unknown")
        self.assertEqual(state.positions, {})

    def test_live_position_is_never_settled_from_the_feed(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        strat = self._strategy(samples, kalshi, live=True)
        state = self._state(reserve=5_000.0)
        self._run(strat, state)
        symbol = next(iter(state.positions))
        tail = [(NOW_TS + 5 * i, 99_850.0) for i in range(1, 140)]
        strat.feed.samples = samples + tail + [(CLOSE_TS + 315, 99_850.0)]  # type: ignore[attr-defined]
        later = datetime.fromtimestamp(CLOSE_TS + 320, tz=timezone.utc)
        res = strat.run_once(state, broker=self.paper, risk_manager=self.risk, now=later)
        self.assertEqual(res["closes"], [])
        self.assertIn(symbol, state.positions)
        kalshi.settled_result = "no"
        res = strat.run_once(state, broker=self.paper, risk_manager=self.risk, now=later)
        self.assertEqual(res["closes"], [symbol])

    def test_tick_recorded_after_now_is_included(self) -> None:
        # Ticks 20.2s apart, the newest stamped a moment after `now` (the feed fetches after
        # the service captures the time): every HAR window must still see enough returns.
        samples = _walk(31, OPEN_TS - 900, 1350, step=5)
        samples = [(OPEN_TS - 900 + i * 20.2, p) for i, (_, p) in enumerate(samples[:70])]
        now = datetime.fromtimestamp(samples[-1][0] - 0.4, tz=timezone.utc)
        res = self._strategy(samples, FakeKalshi(_book(0.50, 0.50))).run_once(
            self._state(), broker=self.paper, risk_manager=self.risk, now=now)
        self.assertNotEqual(res["status"], "insufficient_ticks")
        self.assertIn("model", res)

    def test_paper_mode_never_calls_place_order(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        self._run(self._strategy(samples, kalshi, live=False), self._state())
        self.assertEqual(kalshi.orders, [])

    def _held(self, samples, kalshi) -> tuple[KalshiHarUpDownStrategy, PortfolioState, str]:
        strat, state = self._strategy(samples, kalshi), self._state()
        self._run(strat, state)
        return strat, state, next(iter(state.positions))

    def test_settles_from_kalshi_result(self) -> None:
        for result, expect_win in (("no", True), ("yes", False)):
            samples = self._samples(drift_to=99_850.0)
            kalshi = FakeKalshi(_book(0.50, 0.50))
            strat, state, symbol = self._held(samples, kalshi)
            shares, cash_before = state.positions[symbol].quantity, state.cash
            self.assertEqual(self._run(strat, state)["closes"], [])  # not before close
            kalshi.settled_result = result
            after = datetime.fromtimestamp(CLOSE_TS + 10, tz=timezone.utc)
            strat.feed.samples = samples + [(CLOSE_TS + 8, 99_850.0)]  # type: ignore[attr-defined]
            res = strat.run_once(state, broker=self.paper, risk_manager=self.risk, now=after)
            self.assertEqual(res["closes"], [symbol])
            self.assertNotIn(symbol, state.positions)
            if expect_win:
                self.assertAlmostEqual(state.cash, cash_before + shares, places=2)
                self.assertGreater(state.realized_pnl, 0)
            else:
                self.assertAlmostEqual(state.cash, cash_before, places=2)
                self.assertLess(state.realized_pnl, 0)

    def test_live_settlement_does_not_credit_cash_the_exchange_already_paid(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        strat = self._strategy(samples, kalshi, live=True)
        state = self._state(reserve=5_000.0)
        self._run(strat, state)
        symbol = next(iter(state.positions))
        bucket_after_buy = state.cash_reserves["kalshi"]
        kalshi.settled_result = "no"  # Down wins
        after = datetime.fromtimestamp(CLOSE_TS + 10, tz=timezone.utc)
        strat.feed.samples = samples + [(CLOSE_TS + 8, 99_850.0)]  # type: ignore[attr-defined]
        res = strat.run_once(state, broker=self.paper, risk_manager=self.risk, now=after)
        self.assertEqual(res["closes"], [symbol])
        self.assertAlmostEqual(state.cash_reserves["kalshi"], bucket_after_buy, places=6)
        self.assertGreater(state.realized_pnl, 0)

    def test_falls_back_to_feed_when_kalshi_has_no_result(self) -> None:
        samples = self._samples(drift_to=99_850.0)
        kalshi = FakeKalshi(_book(0.50, 0.50))
        strat, state, symbol = self._held(samples, kalshi)
        tail = [(NOW_TS + 5 * i, 99_850.0) for i in range(1, 140)]
        strat.feed.samples = samples + tail  # type: ignore[attr-defined]
        soon = datetime.fromtimestamp(CLOSE_TS + 60, tz=timezone.utc)
        self.assertEqual(strat.run_once(state, broker=self.paper, risk_manager=self.risk, now=soon)["closes"], [])
        later = datetime.fromtimestamp(CLOSE_TS + 320, tz=timezone.utc)
        strat.feed.samples = samples + tail + [(CLOSE_TS + 315, 99_850.0)]  # type: ignore[attr-defined]
        res = strat.run_once(state, broker=self.paper, risk_manager=self.risk, now=later)
        self.assertEqual(res["closes"], [symbol])
        self.assertGreater(state.realized_pnl, 0)


if __name__ == "__main__":
    unittest.main()
