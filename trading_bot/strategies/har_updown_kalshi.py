"""Kalshi 15-minute BTC "up" strategy: HAR volatility + Student-t valuation.

Same model as ``har_updown`` (Polymarket); only the venue plumbing differs.

Market: ``KXBTC15M`` - "BTC price up in next 15 mins?".  It resolves Yes when the
average of the last 60 seconds of the CF Benchmarks BRTI before close is at
least the same average before open.  So YES is Up and NO is Down, and the final
value is a 60-second average (``avg_window_seconds``), not the whole window.

Reference price: the bot takes the window-start level from its own Coinbase feed
(average of the 60 seconds before open) so the reference and the live price come
from the same source.  Kalshi's published target price is used only as a sanity
check: when the two differ by more than ``max_basis_fraction`` the feed and the
index disagree and the window is skipped.

Kalshi only lists bids, so each side's asks are the other side's bids mirrored
(``parse_ask_ladders``).  Orders are whole contracts.  Live orders are placed
only outside paper mode with Kalshi credentials, as immediate-or-cancel limits,
and a position is booked only for the contracts the exchange reports filled.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Any, Sequence

from trading_bot.clients_kalshi import KalshiClient, order_fill_count, parse_ask_ladders
from trading_bot.config import HarUpDownKalshiConfig
from trading_bot.har_model import HarVolModel, Sample, taker_fee_per_share
from trading_bot.risk import RiskManager
from trading_bot.models import PortfolioState
from trading_bot.strategies.har_updown import (
    kelly_fraction,
    time_weighted_average,
    value_window,
    walk_asks,
)

STRATEGY_NAME = "har_updown_kalshi"
SETTLE_GRACE_SECONDS = 5.0
LOOKUP_BACKOFF_SECONDS = 10.0


def _iso_ts(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class KalshiHarUpDownStrategy:
    STRATEGY_NAME = STRATEGY_NAME

    def __init__(
        self,
        *,
        config: HarUpDownKalshiConfig,
        price_feed: Any,
        kalshi_client: KalshiClient,
        logger: logging.Logger,
        live_trading: bool = False,
    ) -> None:
        self.config = config
        self.feed = price_feed
        self.kalshi = kalshi_client
        self.live_trading = live_trading
        self.logger = logger.getChild("har_updown_kalshi")
        self.har = HarVolModel(
            horizon_seconds=300.0,
            ridge=config.har_ridge,
            min_fit_samples=config.har_min_fit_samples,
        )
        self._market: dict[str, Any] | None = None
        self._next_lookup_ts = 0.0

    # ── entry point ───────────────────────────────────────────────────

    def run_once(
        self,
        state: PortfolioState,
        *,
        broker: Any,
        risk_manager: RiskManager,
        now: datetime,
    ) -> dict[str, Any]:
        cfg = self.config
        result: dict[str, Any] = {
            "status": "ok", "venue": "kalshi", "live": self.live_trading,
            "opens": [], "closes": [], "evaluations": [], "decisions": [],
        }
        if not cfg.enabled:
            result["status"] = "disabled"
            return result

        self.feed.record_current_prices()
        samples = self.feed.get_history(cfg.product_id)
        # The feed stamps the tick when it is fetched, which is after `now` was taken; a
        # valuation time before the newest tick would drop it from every window.
        ts = max(now.timestamp(), samples[-1][0]) if samples else now.timestamp()

        result["closes"] = self._settle_positions(state, broker, samples, ts, result)

        if not samples:
            result["status"] = "no_price_data"
            return result
        self.har.update(samples, ts)

        age = ts - samples[-1][0]
        if age > cfg.max_price_age_seconds:
            result.update(status="stale_feed", feed_age_seconds=round(age, 1))
            return result
        if samples[-1][0] - samples[0][0] < cfg.min_history_seconds:
            result.update(status="warming_up", history_seconds=round(samples[-1][0] - samples[0][0], 1))
            return result
        feats = self.har.features(samples, ts)
        if feats is None:
            result["status"] = "insufficient_ticks"
            return result

        spot = samples[-1][1]
        var_rate = self.har.forecast_rate(feats)
        fit = self.har.fit_info
        result["model"] = {
            "spot": round(spot, 2),
            "annualized_vol_pct": round(math.sqrt(var_rate * 365 * 86400) * 100, 1),
            "har_fitted": fit.fitted,
            "har_samples": fit.samples,
            "har_slopes": [round(s, 3) for s in fit.slopes],
        }

        if state.kill_switch_engaged or state.halt_new_trades_for_day:
            result["decisions"].append(self._decision("*", "skip_buy", "risk_guardrails", {}))
            return result

        result["evaluations"].append(
            self._evaluate(state, risk_manager, broker, samples, ts, now, spot, var_rate, result)
        )
        return result

    # ── evaluation ────────────────────────────────────────────────────

    def _evaluate(
        self,
        state: PortfolioState,
        risk_manager: RiskManager,
        broker: Any,
        samples: Sequence[Sample],
        ts: float,
        now: datetime,
        spot: float,
        var_rate: float,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        cfg = self.config
        evaluation: dict[str, Any] = {"action": "skip"}

        def skip(reason: str) -> dict[str, Any]:
            evaluation["reason"] = reason
            return evaluation

        market = self._current_market(ts)
        if market is None:
            return skip("no_open_market")
        ticker = str(market["ticker"])
        open_ts, close_ts = _iso_ts(market.get("open_time")), _iso_ts(market.get("close_time"))
        if open_ts is None or close_ts is None or close_ts <= open_ts:
            return skip("bad_market_times")
        window = close_ts - open_ts
        evaluation["ticker"] = ticker

        elapsed, remaining = ts - open_ts, close_ts - ts
        if elapsed < cfg.min_seconds_elapsed or remaining < cfg.min_seconds_remaining:
            return skip("window_timing")
        if any(p.meta.get("ticker") == ticker for p in state.positions.values() if p.strategy == STRATEGY_NAME):
            return skip("already_positioned")
        open_count = sum(1 for p in state.positions.values() if p.strategy == STRATEGY_NAME)
        if open_count >= cfg.max_open_positions or not risk_manager.can_open_new_position(state):
            return skip("position_limit")

        gap = cfg.max_reference_gap_seconds
        reference = time_weighted_average(samples, open_ts - cfg.avg_window_seconds, open_ts, gap)
        if reference is None:
            return skip("no_reference_price")
        published = _to_float(market.get("floor_strike"))
        if published > 0:
            basis = reference / published - 1.0
            evaluation["basis_pct"] = round(basis * 100, 4)
            if abs(basis) > cfg.max_basis_fraction:
                return skip("basis_too_large")

        valuation = value_window(
            samples, window_start=open_ts, window_seconds=window, now=ts, spot=spot,
            var_rate=var_rate, config=cfg, reference=reference, avg_window_seconds=cfg.avg_window_seconds,
        )
        if valuation is None:
            return skip("no_valuation")
        evaluation.update(
            p_up=round(valuation.p_up, 4), reference=round(reference, 2),
            effective_reference=round(valuation.effective_reference, 2),
            remaining_s=round(valuation.remaining, 1),
        )

        try:
            ladders = parse_ask_ladders(self.kalshi.get_orderbook(ticker))
        except Exception as exc:
            self.logger.warning("Kalshi orderbook fetch failed for %s: %s", ticker, exc)
            return skip("book_unavailable")
        if not ladders["yes"] and not ladders["no"]:
            return skip("empty_book")

        sides: dict[str, dict[str, Any]] = {}
        for name, key, prob in (("Up", "yes", valuation.p_up), ("Down", "no", 1.0 - valuation.p_up)):
            asks = ladders[key]
            ask = asks[0][0] if asks else 1.0
            all_in = ask + taker_fee_per_share(ask, rate=cfg.fee_coefficient)
            sides[name] = {
                "ask": ask, "prob": prob, "all_in": all_in, "asks": asks,
                "edge": (prob - all_in) if asks else -1.0,
            }
        evaluation["sides"] = {
            n: {k: round(v, 4) for k, v in s.items() if isinstance(v, float)} for n, s in sides.items()
        }
        name, side = max(sides.items(), key=lambda item: item[1]["edge"])
        if not (cfg.min_entry_price <= side["ask"] <= cfg.max_entry_price):
            return skip("entry_price_out_of_range")
        if side["edge"] < cfg.min_edge:
            return skip("edge_below_threshold")
        if side["edge"] > cfg.max_edge:
            return skip("edge_implausibly_large")

        return self._enter(
            state, risk_manager, broker, now, ticker, close_ts, name, side, valuation,
            reference, open_ts, evaluation, result,
        )

    def _enter(
        self,
        state: PortfolioState,
        risk_manager: RiskManager,
        broker: Any,
        now: datetime,
        ticker: str,
        close_ts: float,
        name: str,
        side: dict[str, Any],
        valuation: Any,
        reference: float,
        open_ts: float,
        evaluation: dict[str, Any],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        cfg = self.config
        bucket = cfg.cash_bucket if self.live_trading else None

        def skip(reason: str) -> dict[str, Any]:
            evaluation["reason"] = reason
            return evaluation

        equity = broker.portfolio_equity_for_bucket(state, cash_bucket=bucket)
        budget = min(
            equity * cfg.kelly_fraction * kelly_fraction(side["prob"], side["all_in"]),
            cfg.max_trade_usd,
            # Not risk_manager.position_notional: it caps at state.cash, which is zero in live
            # mode when Coinbase trading is off even though the Kalshi bucket is funded.
            equity * risk_manager.config.max_position_fraction,
            broker.get_cash_balance(state, cash_bucket=bucket),
        )
        if budget < cfg.min_trade_usd:
            return skip("size_below_minimum")

        # The limit is the worst price we accept, so it must still leave min_edge after the
        # fee: lower it to the highest whole-cent price that does, as the order is in cents.
        limit_cents = min(99, math.ceil((side["ask"] + cfg.max_slippage) * 100))
        max_all_in = side["prob"] - cfg.min_edge
        while limit_cents > 0 and (
            limit_cents / 100 + taker_fee_per_share(limit_cents / 100, rate=cfg.fee_coefficient) > max_all_in
        ):
            limit_cents -= 1
        if limit_cents / 100 < side["ask"]:
            return skip("edge_below_threshold_at_limit")
        limit_price = limit_cents / 100
        fill = walk_asks(
            side["asks"], budget=budget, max_price=limit_price,
            fee_rate=cfg.fee_coefficient, fee_exponent=1.0, whole_shares=True,
        )
        if fill is None:
            return skip("no_liquidity")
        contracts = int(fill.shares)
        if side["prob"] - fill.avg_price < cfg.min_edge:
            return skip("slippage_kills_edge")
        # A live order can fill anywhere up to the limit, so size it to the worst price
        # and book the confirmed cost; paper fills at the walked book price.
        worst_case_price = limit_price + taker_fee_per_share(limit_price, rate=cfg.fee_coefficient)
        booked_price = fill.avg_price
        if self.live_trading:
            contracts = min(contracts, math.floor(budget / worst_case_price))
            if contracts < 1:
                return skip("size_below_minimum")

        kalshi_side = "yes" if name == "Up" else "no"
        if self.live_trading:
            try:
                order = self.kalshi.place_order(
                    ticker=ticker, side=kalshi_side, action="buy", count=contracts,
                    price_cents=limit_cents,
                    time_in_force="immediate_or_cancel",
                )
            except Exception as exc:
                self.logger.error("Kalshi order failed for %s: %s", ticker, exc)
                return skip("order_failed")
            filled = order_fill_count(order)
            if filled is None:
                # Acknowledged but unreadable: booking the full size could invent exposure.
                # Any real fill is picked up by the account sync.
                self.logger.error("Kalshi order for %s returned no fill count: %s", ticker, order)
                return skip("fill_unknown")
            if filled < 1:
                return skip("order_not_filled")
            contracts = min(contracts, filled)
            booked_price = _executed_price(order, contracts, worst_case_price)

        symbol = f"KAL:{ticker}:{kalshi_side.upper()}"
        fill_edge = side["prob"] - booked_price
        position = broker.open_position(
            state,
            symbol=symbol,
            asset_type="prediction",
            strategy=STRATEGY_NAME,
            price=booked_price,
            notional=contracts * booked_price,
            opened_at=now,
            cash_bucket=bucket,
            meta={
                "venue": "kalshi",
                "ticker": ticker,
                "side": kalshi_side,
                "hold_to_settlement": True,
                "outcome_label": name,
                "window_start": open_ts,
                "window_end": close_ts,
                "reference_price": reference,
                "model_prob": round(side["prob"], 4),
                "edge": round(fill_edge, 4),
                "contracts": contracts,
                "live": self.live_trading,
            },
        )
        if position is None:
            return skip("broker_rejected")

        evaluation.update(action=f"buy_{name.lower()}", edge=round(fill_edge, 4),
                          cost=round(contracts * booked_price, 2), contracts=contracts)
        result["opens"].append(symbol)
        result["decisions"].append(self._decision(
            symbol, f"buy_{name.lower()}", "har_student_t_edge",
            {
                "p_model": round(side["prob"], 4), "ask": round(side["ask"], 4),
                "all_in_price": round(booked_price, 4), "edge": round(fill_edge, 4),
                "remaining_s": round(valuation.remaining, 1), "live": self.live_trading,
            },
        ))
        self.logger.info(
            "%s BUY %s %s p=%.3f cost/contract=%.3f edge=%.3f contracts=%d",
            "LIVE" if self.live_trading else "PAPER", name, ticker,
            side["prob"], fill.avg_price, fill_edge, contracts,
        )
        return evaluation

    # ── settlement ────────────────────────────────────────────────────

    def _settle_positions(
        self,
        state: PortfolioState,
        broker: Any,
        samples: Sequence[Sample],
        ts: float,
        result: dict[str, Any],
    ) -> list[str]:
        closed: list[str] = []
        for symbol, pos in list(state.positions.items()):
            if pos.strategy != STRATEGY_NAME:
                continue
            end = float(pos.meta.get("window_end", 0.0))
            if end <= 0 or ts < end + SETTLE_GRACE_SECONDS:
                continue
            resolved = self._resolve_outcome(pos.meta, ts, end, samples)
            if resolved is None:
                continue
            winner, source = resolved
            held_up = pos.meta.get("side") == "yes"
            price = 1.0 if (winner == "Up") == held_up else 0.0
            proceeds = pos.quantity * price
            if broker.close_position(state, symbol=symbol, price=price, reason=f"settled:{winner}:{source}"):
                bucket = pos.meta.get("cash_bucket")
                if pos.meta.get("live") and bucket:
                    # Live cash is synced from Kalshi every cycle, so the exchange has already
                    # paid (or will pay) this settlement; crediting it again would inflate the
                    # balance the next order is sized from. Realized P&L is still recorded.
                    state.cash_reserves[bucket] = float(state.cash_reserves.get(bucket, 0.0)) - proceeds
                closed.append(symbol)
                result["decisions"].append(self._decision(
                    symbol, "settle", f"settled_{winner.lower()}", {"source": source, "price": price},
                ))
        return closed

    def _resolve_outcome(
        self, meta: dict[str, Any], ts: float, end: float, samples: Sequence[Sample]
    ) -> tuple[str, str] | None:
        try:
            market = self.kalshi.get_market(str(meta.get("ticker", "")))
        except Exception as exc:
            self.logger.warning("Kalshi settlement lookup failed for %s: %s", meta.get("ticker"), exc)
            market = {}
        outcome = str(market.get("result", "")).lower()
        if outcome in ("yes", "no"):
            return ("Up" if outcome == "yes" else "Down"), "kalshi"
        if ts - end < self.config.settle_fallback_seconds:
            return None
        if meta.get("live"):
            # The contract settles on BRTI, not our feed; a real position waits for Kalshi.
            self.logger.warning("Live position %s still awaiting Kalshi's result.", meta.get("ticker"))
            return None
        reference = float(meta.get("reference_price", 0.0))
        w = self.config.avg_window_seconds
        final = time_weighted_average(samples, end - w, end, self.config.max_reference_gap_seconds)
        if final is None or reference <= 0:
            self.logger.warning("Cannot settle %s yet: no result and no feed coverage.", meta.get("ticker"))
            return None
        return ("Up" if final >= reference else "Down"), "feed_estimate"

    # ── small helpers ─────────────────────────────────────────────────

    def _current_market(self, ts: float) -> dict[str, Any] | None:
        cached = self._market
        if cached is not None:
            open_ts, close_ts = _iso_ts(cached.get("open_time")), _iso_ts(cached.get("close_time"))
            if open_ts is not None and close_ts is not None and open_ts <= ts < close_ts:
                return cached
        if ts < self._next_lookup_ts:
            return None
        try:
            markets, _ = self.kalshi.get_markets(series_ticker=self.config.series_ticker, status="open", limit=10)
        except Exception as exc:
            self.logger.warning("Kalshi %s lookup failed: %s", self.config.series_ticker, exc)
            self._next_lookup_ts = ts + LOOKUP_BACKOFF_SECONDS
            return None
        live = []
        for m in markets:
            o, c = _iso_ts(m.get("open_time")), _iso_ts(m.get("close_time"))
            if o is not None and c is not None and o <= ts < c and m.get("ticker"):
                live.append((c, m))
        self._market = min(live, key=lambda item: item[0])[1] if live else None
        if self._market is None:
            self._next_lookup_ts = ts + LOOKUP_BACKOFF_SECONDS
        return self._market

    @staticmethod
    def _decision(symbol: str, action: str, reason: str, signals: dict[str, Any]) -> dict[str, Any]:
        return {
            "strategy": STRATEGY_NAME, "symbol": symbol, "action": action,
            "reason": reason, "signals": signals,
        }


def _executed_price(order: dict[str, Any], contracts: int, fallback: float) -> float:
    """All-in dollars per contract from an order response, or ``fallback`` if unreported.

    Only the ``*_dollars`` fields are trusted (legacy fields are in cents).  The fallback
    is the worst-case price, so an unreadable response overstates cost rather than profit.
    """
    body = order.get("order", order) if isinstance(order, dict) else {}
    cost = _to_float(body.get("taker_fill_cost_dollars")) + _to_float(body.get("maker_fill_cost_dollars"))
    fees = _to_float(body.get("taker_fees_dollars")) + _to_float(body.get("maker_fees_dollars"))
    if cost > 0 and contracts > 0:
        return min(0.99, (cost + fees) / contracts)
    return fallback


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
