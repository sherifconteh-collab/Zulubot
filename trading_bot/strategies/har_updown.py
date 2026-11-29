"""Polymarket crypto "Up or Down" strategy: HAR volatility + Student-t valuation.

Each cycle, for the window that is currently open:

1. HAR-RV forecasts the variance of BTC over the time left in the window
   (``har_model.HarVolModel``).
2. A Student-t model turns that variance into P(Up)
   (``har_model.up_probability``).  Down gets the remaining probability.
3. The edge of each side is its modeled probability minus the all-in cost of
   buying it: the real ask walked through the order book, plus the taker fee.
4. If the better side clears ``min_edge`` the strategy buys it, sized by
   fractional Kelly, and holds the position through settlement.

Settlement rule: these markets resolve "Up" when the Chainlink time-weighted
average price over the window is at or above the price at the window start.
Because that is an average, the part of the window that has already elapsed is
locked in.  With ``settlement="twap"`` (default) the model solves for the level
the *remaining* average must reach and uses the variance of an average
(``rate * remaining / 3``).  ``settlement="spot"`` uses the plain closing-price
formula instead.

Paper mode only: live Polymarket execution is not implemented in this bot.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Sequence

from trading_bot.clients_polymarket import PolymarketClobClient, PolymarketGammaClient
from trading_bot.config import HarUpDownConfig
from trading_bot.har_model import (
    HarVolModel,
    Sample,
    taker_fee_per_share,
    up_probability,
)
from trading_bot.models import PolymarketMarket, PortfolioState
from trading_bot.polymarket_broker import PolymarketBroker
from trading_bot.risk import RiskManager

STRATEGY_NAME = "har_updown"
SETTLE_GRACE_SECONDS = 5.0


# --------------------------------------------------------------------------- #
# Price-series helpers                                                         #
# --------------------------------------------------------------------------- #

def price_at(samples: Sequence[Sample], ts: float, max_gap: float) -> float | None:
    """Price at ``ts`` by linear interpolation; None unless samples bracket it closely.

    Both neighbors must be within ``max_gap`` seconds, so a window-start
    reference is never taken from a feed that was down at the start.
    """
    before: Sample | None = None
    after: Sample | None = None
    for sample in samples:
        if sample[0] <= ts:
            before = sample
        else:
            after = sample
            break
    if before is not None and before[0] == ts:
        return before[1]
    if before is None or after is None:
        return None
    if ts - before[0] > max_gap or after[0] - ts > max_gap:
        return None
    frac = (ts - before[0]) / (after[0] - before[0])
    return before[1] + frac * (after[1] - before[1])


def time_weighted_average(
    samples: Sequence[Sample], start: float, end: float, max_gap: float
) -> float | None:
    """Trapezoid time-weighted average price over ``[start, end]``."""
    if end <= start:
        return price_at(samples, start, max_gap)
    first = price_at(samples, start, max_gap)
    if first is None:
        return None
    last_sample = None
    for sample in samples:
        if sample[0] <= end:
            last_sample = sample
    if last_sample is None or end - last_sample[0] > max_gap:
        return None  # the feed stopped before `end`; do not invent the missing segment
    points: list[Sample] = [(start, first)]
    points.extend(s for s in samples if start < s[0] <= end)
    if points[-1][0] < end:
        points.append((end, last_sample[1]))
    # A feed outage inside the window would otherwise be interpolated as real prices.
    if any(t1 - t0 > 2 * max_gap for (t0, _), (t1, _) in zip(points, points[1:])):
        return None
    area = 0.0
    for (t0, p0), (t1, p1) in zip(points, points[1:]):
        area += 0.5 * (p0 + p1) * (t1 - t0)
    return area / (end - start)


# --------------------------------------------------------------------------- #
# Valuation                                                                    #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Valuation:
    p_up: float
    reference: float
    effective_reference: float
    variance: float
    elapsed: float
    remaining: float


def value_window(
    samples: Sequence[Sample],
    *,
    window_start: float,
    window_seconds: float,
    now: float,
    spot: float,
    var_rate: float,
    config: HarUpDownConfig,
    reference: float | None = None,
    avg_window_seconds: float | None = None,
) -> Valuation | None:
    """Model P(Up) for one window, or None when the reference price is unknown.

    The contract settles on the average of the price over the last
    ``avg_window_seconds`` of the window: the whole window for Polymarket
    (default for ``settlement="twap"``), the final 60 seconds for Kalshi, and 0
    for a plain closing price (``settlement="spot"``).  While more than that
    window remains, the final average has variance ``rate * (tau - w + w/3)``.
    Once inside it, the elapsed part is locked in: solve for the level the
    remaining average must reach and use ``rate * tau / 3``.
    ``reference`` overrides the window-start price taken from the feed.
    """
    elapsed = now - window_start
    remaining = window_seconds - elapsed
    if remaining <= 0 or elapsed < 0:
        return None
    gap = config.max_reference_gap_seconds
    if reference is None:
        reference = price_at(samples, window_start, gap)
    if reference is None:
        return None

    if avg_window_seconds is None:
        avg_window_seconds = 0.0 if config.settlement == "spot" else window_seconds
    w = min(max(avg_window_seconds, 0.0), window_seconds)
    drift = config.drift_per_second * remaining

    effective = reference
    if w <= 0:
        variance = var_rate * remaining
    elif remaining >= w:
        variance = var_rate * (remaining - w + w / 3.0)
    else:
        # Up iff (done * avg_done + remaining * avg_remaining) / w >= reference.
        done = w - remaining
        avg_done = time_weighted_average(samples, window_start + window_seconds - w, now, gap)
        if avg_done is None:
            return None
        effective = (reference * w - done * avg_done) / remaining
        variance = var_rate * remaining / 3.0
        if effective <= 0:
            return Valuation(1.0, reference, effective, variance, elapsed, remaining)

    p_up = up_probability(spot, effective, variance, nu=config.student_t_df, mu=drift)
    return Valuation(p_up, reference, effective, variance, elapsed, remaining)


# --------------------------------------------------------------------------- #
# Order book helpers                                                           #
# --------------------------------------------------------------------------- #

def parse_levels(levels: Any) -> list[tuple[float, float]]:
    """Parse CLOB book levels (``[{"price": "0.45", "size": "120"}]``) sorted by price."""
    parsed: list[tuple[float, float]] = []
    if not isinstance(levels, list):
        return parsed
    for level in levels:
        try:
            if isinstance(level, dict):
                price, size = float(level["price"]), float(level["size"])
            else:
                price, size = float(level[0]), float(level[1])
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        if 0 < price < 1 and size > 0:
            parsed.append((price, size))
    return sorted(parsed)


@dataclass(frozen=True)
class Fill:
    shares: float
    cost: float          # dollars including fees
    avg_price: float     # all-in dollars per share


def walk_asks(
    asks: Sequence[tuple[float, float]],
    *,
    budget: float,
    max_price: float,
    fee_rate: float,
    fee_exponent: float,
    whole_shares: bool = False,
) -> Fill | None:
    """Buy as much as ``budget`` allows from the ask side, up to ``max_price``.

    ``whole_shares`` buys integer contract counts (Kalshi).
    """
    shares = 0.0
    cost = 0.0
    for price, size in asks:
        if price > max_price:
            break
        per_share = price + taker_fee_per_share(price, rate=fee_rate, exponent=fee_exponent)
        take = min(size, (budget - cost) / per_share)
        if whole_shares:
            take = math.floor(take)
        if take <= 0:
            break
        shares += take
        cost += take * per_share
    if shares <= 0:
        return None
    return Fill(shares=shares, cost=cost, avg_price=cost / shares)


def kelly_fraction(prob: float, cost_per_share: float) -> float:
    """Kelly bankroll fraction for a $1 binary payoff bought at ``cost_per_share``."""
    if cost_per_share <= 0 or cost_per_share >= 1:
        return 0.0
    return max(0.0, (prob - cost_per_share) / (1.0 - cost_per_share))


def _json_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return []
        return decoded if isinstance(decoded, list) else []
    return []


def _fee_params(raw: dict[str, Any]) -> tuple[float, float]:
    """(rate, exponent) from a Gamma market's feeSchedule; (0, 1) when fees are off."""
    if not raw.get("feesEnabled"):
        return 0.0, 1.0
    schedule = raw.get("feeSchedule")
    if not isinstance(schedule, dict):
        return 0.0, 1.0
    try:
        return float(schedule.get("rate", 0.0)), float(schedule.get("exponent", 1.0))
    except (TypeError, ValueError):
        return 0.0, 1.0


# --------------------------------------------------------------------------- #
# Strategy                                                                     #
# --------------------------------------------------------------------------- #

class HarUpDownStrategy:
    STRATEGY_NAME = STRATEGY_NAME

    def __init__(
        self,
        *,
        config: HarUpDownConfig,
        price_feed: Any,
        gamma_client: PolymarketGammaClient,
        clob_client: PolymarketClobClient,
        polymarket_broker: PolymarketBroker,
        logger: logging.Logger,
    ) -> None:
        self.config = config
        self.feed = price_feed
        self.gamma = gamma_client
        self.clob = clob_client
        self.broker = polymarket_broker
        self.logger = logger.getChild("har_updown")
        self.har = HarVolModel(
            horizon_seconds=300.0,
            ridge=config.har_ridge,
            min_fit_samples=config.har_min_fit_samples,
        )
        self._markets: dict[str, tuple[PolymarketMarket, dict[str, Any]]] = {}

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
            "status": "ok", "opens": [], "closes": [], "evaluations": [], "decisions": [],
        }
        if not cfg.enabled:
            result["status"] = "disabled"
            return result
        if not self.broker.paper_mode:
            result.update(status="skipped", reason="polymarket_live_execution_unavailable")
            return result

        self.feed.record_current_prices()
        samples = self.feed.get_history(cfg.product_id)
        # The feed stamps the tick when it is fetched, which is after `now` was taken; a
        # valuation time before the newest tick would drop it from every window.
        ts = max(now.timestamp(), samples[-1][0]) if samples else now.timestamp()

        result["closes"] = self._settle_positions(state, samples, ts, result)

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

        for minutes in cfg.window_minutes:
            evaluation = self._evaluate_window(
                state, risk_manager, broker, samples, ts, now, spot, var_rate, minutes, result,
            )
            result["evaluations"].append(evaluation)
        self._prune_markets(ts)
        return result

    # ── per-window evaluation ─────────────────────────────────────────

    def _evaluate_window(
        self,
        state: PortfolioState,
        risk_manager: RiskManager,
        broker: Any,
        samples: Sequence[Sample],
        ts: float,
        now: datetime,
        spot: float,
        var_rate: float,
        minutes: int,
        result: dict[str, Any],
    ) -> dict[str, Any]:
        cfg = self.config
        window_seconds = minutes * 60
        start = int(ts // window_seconds) * window_seconds
        slug = f"{cfg.slug_prefix}-updown-{minutes}m-{start}"
        evaluation: dict[str, Any] = {"slug": slug, "action": "skip"}

        def skip(reason: str) -> dict[str, Any]:
            evaluation["reason"] = reason
            return evaluation

        elapsed = ts - start
        remaining = window_seconds - elapsed
        if elapsed < cfg.min_seconds_elapsed or remaining < cfg.min_seconds_remaining:
            return skip("window_timing")
        if any(p.meta.get("slug") == slug for p in state.positions.values() if p.strategy == STRATEGY_NAME):
            return skip("already_positioned")
        open_count = sum(1 for p in state.positions.values() if p.strategy == STRATEGY_NAME)
        if open_count >= cfg.max_open_positions or not risk_manager.can_open_new_position(state):
            return skip("position_limit")

        valuation = value_window(
            samples, window_start=start, window_seconds=window_seconds, now=ts,
            spot=spot, var_rate=var_rate, config=cfg,
        )
        if valuation is None:
            return skip("no_reference_price")
        evaluation.update(
            p_up=round(valuation.p_up, 4),
            reference=round(valuation.reference, 2),
            effective_reference=round(valuation.effective_reference, 2),
            remaining_s=round(valuation.remaining, 1),
        )

        found = self._market(slug)
        if found is None:
            return skip("market_not_found")
        market, raw = found
        if _json_list(raw.get("outcomes")) != ["Up", "Down"]:
            return skip("unexpected_outcomes")
        if raw.get("closed") or raw.get("acceptingOrders") is False:
            return skip("not_accepting_orders")

        fee_rate, fee_exp = _fee_params(raw)
        sides = self._price_sides(market, raw, slug, valuation.p_up, fee_rate, fee_exp)
        evaluation["sides"] = {
            name: {k: round(v, 4) for k, v in side.items() if isinstance(v, float)}
            for name, side in sides.items()
        }
        name, side = max(sides.items(), key=lambda item: item[1]["edge"])
        if not (self.config.min_entry_price <= side["ask"] <= self.config.max_entry_price):
            return skip("entry_price_out_of_range")
        if side["edge"] < cfg.min_edge:
            return skip("edge_below_threshold")
        if side["edge"] > cfg.max_edge:
            return skip("edge_implausibly_large")

        return self._enter(
            state, risk_manager, broker, now, market, raw, name, side, valuation,
            fee_rate, fee_exp, window_seconds, start, slug, evaluation, result,
        )

    def _price_sides(
        self,
        market: PolymarketMarket,
        raw: dict[str, Any],
        slug: str,
        p_up: float,
        fee_rate: float,
        fee_exp: float,
    ) -> dict[str, dict[str, Any]]:
        """Ask ladder, modeled probability and fee-inclusive edge for Up and Down."""
        up_asks = parse_levels(self.clob.get_orderbook(market.yes_token_id).get("asks"))
        down_asks = parse_levels(self.clob.get_orderbook(market.no_token_id).get("asks"))
        source = "clob"
        if not up_asks or not down_asks:
            # CLOB book unavailable: fall back to Gamma's top of book.  Buying
            # Down costs 1 - (best Up bid) because the two books mirror.
            fresh = self.gamma.get_market_by_slug(slug)
            quote = fresh[1] if fresh else raw
            try:
                best_ask, best_bid = float(quote["bestAsk"]), float(quote["bestBid"])
            except (KeyError, TypeError, ValueError):
                best_ask = best_bid = 0.0
            if 0 < best_bid <= best_ask < 1:
                up_asks = [(best_ask, math.inf)]
                down_asks = [(round(1.0 - best_bid, 6), math.inf)]
                source = "gamma"

        out: dict[str, dict[str, Any]] = {}
        for name, asks, prob in (("Up", up_asks, p_up), ("Down", down_asks, 1.0 - p_up)):
            ask = asks[0][0] if asks else 1.0
            all_in = ask + taker_fee_per_share(ask, rate=fee_rate, exponent=fee_exp)
            out[name] = {
                "ask": ask, "prob": prob, "all_in": all_in,
                "edge": (prob - all_in) if asks else -1.0,
                "asks": asks, "source": source,
            }
        return out

    def _enter(
        self,
        state: PortfolioState,
        risk_manager: RiskManager,
        broker: Any,
        now: datetime,
        market: PolymarketMarket,
        raw: dict[str, Any],
        name: str,
        side: dict[str, Any],
        valuation: Valuation,
        fee_rate: float,
        fee_exp: float,
        window_seconds: int,
        start: int,
        slug: str,
        evaluation: dict[str, Any],
        result: dict[str, Any],
    ) -> dict[str, Any]:
        cfg = self.config

        def skip(reason: str) -> dict[str, Any]:
            evaluation["reason"] = reason
            return evaluation

        equity = broker.portfolio_equity(state)
        fraction = kelly_fraction(side["prob"], side["all_in"])
        budget = min(
            equity * cfg.kelly_fraction * fraction,
            cfg.max_trade_usd,
            risk_manager.position_notional(state, equity, symbol=market.condition_id),
            state.cash,
        )
        if side["source"] == "gamma":
            budget = min(budget, cfg.fallback_max_trade_usd)
        if budget < cfg.min_trade_usd:
            return skip("size_below_minimum")

        fill = walk_asks(
            side["asks"], budget=budget, max_price=side["ask"] + cfg.max_slippage,
            fee_rate=fee_rate, fee_exponent=fee_exp,
        )
        if fill is None:
            return skip("no_liquidity")
        min_shares = float(raw.get("orderMinSize") or 0.0)
        if fill.shares < min_shares:
            return skip("below_order_min_size")
        fill_edge = side["prob"] - fill.avg_price
        if fill_edge < cfg.min_edge:
            return skip("slippage_kills_edge")

        position = self.broker.place_limit_buy(
            state,
            market=market,
            side="YES" if name == "Up" else "NO",  # yes token is the Up outcome
            price=fill.avg_price,
            notional_usd=fill.cost,
            strategy=STRATEGY_NAME,
            now=now,
            meta={
                "venue": "polymarket",
                "hold_to_settlement": True,
                "slug": slug,
                "window_start": start,
                "window_end": start + window_seconds,
                "outcome_label": name,
                "reference_price": valuation.reference,
                "model_prob": round(side["prob"], 4),
                "edge": round(fill_edge, 4),
                "book_source": side["source"],
            },
        )
        if position is None:
            return skip("broker_rejected")

        evaluation.update(action=f"buy_{name.lower()}", edge=round(fill_edge, 4),
                          cost=round(fill.cost, 2), shares=round(fill.shares, 2))
        symbol = f"PM:{market.condition_id[:8]}:{'YES' if name == 'Up' else 'NO'}"
        result["opens"].append(symbol)
        result["decisions"].append(self._decision(
            symbol, f"buy_{name.lower()}", "har_student_t_edge",
            {
                "p_model": round(side["prob"], 4), "ask": round(side["ask"], 4),
                "all_in_price": round(fill.avg_price, 4), "edge": round(fill_edge, 4),
                "remaining_s": round(valuation.remaining, 1),
            },
        ))
        self.logger.info(
            "BUY %s %s p=%.3f cost/share=%.3f edge=%.3f notional=$%.2f",
            name, slug, side["prob"], fill.avg_price, fill_edge, fill.cost,
        )
        return evaluation

    # ── settlement ────────────────────────────────────────────────────

    def _settle_positions(
        self,
        state: PortfolioState,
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
            price = 1.0 if winner == pos.meta.get("outcome_label") else 0.0
            if self.broker.place_limit_sell(
                state, symbol=symbol, price=price, reason=f"settled:{winner}:{source}",
            ):
                closed.append(symbol)
                result["decisions"].append(self._decision(
                    symbol, "settle", f"settled_{winner.lower()}", {"source": source, "price": price},
                ))
        return closed

    def _resolve_outcome(
        self, meta: dict[str, Any], ts: float, end: float, samples: Sequence[Sample]
    ) -> tuple[str, str] | None:
        found = self.gamma.get_market_by_slug(str(meta.get("slug", "")), closed=True)
        if found is not None:
            prices = [_to_float(p) for p in _json_list(found[1].get("outcomePrices"))]
            if found[1].get("closed") and len(prices) == 2:
                if prices[0] >= 0.99 and prices[1] <= 0.01:
                    return "Up", "polymarket"
                if prices[1] >= 0.99 and prices[0] <= 0.01:
                    return "Down", "polymarket"
        if ts - end < self.config.settle_fallback_seconds:
            return None
        reference = float(meta.get("reference_price", 0.0))
        start = float(meta.get("window_start", 0.0))
        gap = self.config.max_reference_gap_seconds
        estimate = (
            time_weighted_average(samples, start, end, gap)
            if self.config.settlement != "spot" else price_at(samples, end, gap)
        )
        if estimate is None or reference <= 0:
            self.logger.warning("Cannot settle %s yet: no resolution and no feed coverage.", meta.get("slug"))
            return None
        return ("Up" if estimate >= reference else "Down"), "feed_estimate"

    # ── small helpers ─────────────────────────────────────────────────

    def _market(self, slug: str) -> tuple[PolymarketMarket, dict[str, Any]] | None:
        if slug not in self._markets:
            found = self.gamma.get_market_by_slug(slug)
            if found is None:
                return None
            self._markets[slug] = found
        return self._markets[slug]

    def _prune_markets(self, ts: float) -> None:
        keep = {s: v for s, v in self._markets.items() if _slug_epoch(s) > ts - 3600}
        self._markets = keep

    @staticmethod
    def _decision(symbol: str, action: str, reason: str, signals: dict[str, Any]) -> dict[str, Any]:
        return {
            "strategy": STRATEGY_NAME, "symbol": symbol, "action": action,
            "reason": reason, "signals": signals,
        }


def _slug_epoch(slug: str) -> float:
    try:
        return float(slug.rsplit("-", 1)[1])
    except (IndexError, ValueError):
        return 0.0


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return -1.0
