from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return float(raw_value)


def _env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return int(raw_value)


_DEFAULT_SHARD_TARGETS = ((0, 60), (1, 15), (2, 10), (3, 15))


def _parse_shard_targets(raw: str) -> tuple[tuple[int, int], ...]:
    """``"0:60,1:15,2:10,3:15"`` -> ((0, 60), ...); anything malformed or not totalling 100 gives the default."""
    if not raw.strip():
        return _DEFAULT_SHARD_TARGETS
    try:
        pairs = tuple(sorted((int(a), int(b)) for a, b in (part.split(":") for part in raw.split(",") if part.strip())))
    except ValueError:
        return _DEFAULT_SHARD_TARGETS
    if not pairs or sum(p for _, p in pairs) != 100 or any(i < 0 or not 0 <= p <= 100 for i, p in pairs) \
            or len({i for i, _ in pairs}) != len(pairs):
        return _DEFAULT_SHARD_TARGETS
    return pairs


def _env_list(name: str, default: list[str]) -> list[str]:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    return [part.strip().upper() for part in raw_value.split(",") if part.strip()]


def _env_list_lower(name: str, default: list[str]) -> list[str]:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    return [part.strip().lower() for part in raw_value.split(",") if part.strip()]


def _env_float_map(name: str, default: dict[str, float]) -> dict[str, float]:
    """Parse "XRPUSDT:2.0,BTCUSDT:1.0" into {"XRPUSDT": 2.0, "BTCUSDT": 1.0}.

    Malformed entries are skipped; an empty/unset variable returns the default.
    """
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default
    parsed: dict[str, float] = {}
    for part in raw_value.split(","):
        if ":" not in part:
            continue
        key, _, value = part.partition(":")
        key = key.strip().upper()
        if not key:
            continue
        try:
            parsed[key] = float(value.strip())
        except ValueError:
            continue
    return parsed if parsed else default


def _default_storage_root() -> Path:
    explicit_root = os.getenv("BOT_STORAGE_DIR")
    if explicit_root:
        return Path(explicit_root).expanduser()
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "TradingBot"
    return PROJECT_ROOT / ".runtime"


@dataclass(frozen=True)
class RiskConfig:
    max_position_fraction: float = 0.02
    daily_halt_drawdown: float = 0.05
    kill_switch_drawdown: float = 0.15
    trailing_stop_pct: float = 0.0          # 0 = disabled; e.g. 0.10 → close when price drops 10% from peak
    max_open_positions: int = 0             # 0 = unlimited; portfolio-wide cap across all strategies
    cooldown_consecutive_losses: int = 0    # 0 = disabled; pause after N consecutive losing trades
    cooldown_periods: int = 3               # number of trade cycles to skip after cooldown triggers
    post_kill_cooldown_hours: float = 1.0   # hours to block new entries after kill switch is cleared (0 = no cooldown)


@dataclass(frozen=True)
class VolatilityConfig:
    enabled: bool = False            # opt-in; default preserves existing behaviour
    target_annual_vol: float = 0.10  # 10% annual vol target
    vol_window_days: int = 20        # rolling-std window (min history required)
    use_ewma: bool = True            # True=EWMA(decay), False=rolling std
    ewma_decay: float = 0.94         # RiskMetrics / professional-fund standard
    max_leverage: float = 2.0        # hard leverage cap (never exceed 2× capital)
    min_allocation: float = 0.20     # floor: never allocate < 20% of base notional (min leverage multiplier)
    no_trade_band: float = 0.10      # skip rebalance if allocation drift < 10%
    max_history_days: int = 60       # keep at most 60 daily prices per symbol


@dataclass(frozen=True)
class StockStrategyConfig:
    max_pe_ratio: float = 25.0
    max_pb_ratio: float = 3.5
    max_debt_to_equity: float = 0.75
    min_positive_fcf_signal: float = 0.0
    vix_buy_threshold: float = 20.0
    run_interval_days: int = 3
    max_positions: int = 5
    vix_symbol: str = "^VIX"
    # Buffett-style quality floor: return on equity. A common Buffett heuristic
    # is "companies that consistently earn high returns on equity" — he looks
    # for ROE >= 15%. Set to 0 to disable the filter.
    min_roe: float = 0.15
    # Minimum holding period for stock positions before the screener is
    # allowed to sell them due to drifting fundamentals. Protects against
    # churning good businesses on noisy readings ("our favorite holding
    # period is forever"). Hard risk events (stop-loss, kill switch, manual
    # /kill) still close positions immediately — this only gates the
    # screener's own sells.
    min_hold_days: int = 14


@dataclass(frozen=True)
class CryptoStrategyConfig:
    symbols: list[str] = field(default_factory=lambda: ["BTCUSDT", "ETHUSDT"])
    buy_fear_threshold: int = 35
    sell_fear_threshold: int = 75
    use_coinbase_pricing: bool = True
    # If True, only buy when Binance perpetual funding rate is negative.
    # Default False → treat negative funding as an informational signal so the
    # bot trades on Fear & Greed alone; avoids the dual-gate filter that
    # previously kept the strategy idle for long stretches.
    require_negative_funding: bool = False
    # Autonomous exit rules so the bot sells as it sees fit, not only when
    # Fear & Greed climbs above ``sell_fear_threshold``. Both are fractions.
    # 0.0 disables the respective rule.
    take_profit_pct: float = 0.15   # +15% from entry → take profits
    stop_loss_pct: float = 0.10     # −10% from entry → cut loss
    # Per-symbol capital weights (e.g. {"XRPUSDT": 2.0}) scale the sized
    # notional for that symbol. Missing symbols default to 1.0.
    symbol_weights: dict[str, float] = field(default_factory=dict)
    # Per-symbol exit overrides; missing symbols fall back to the globals
    # above. A 0.0 override disables that rule for the symbol.
    take_profit_overrides: dict[str, float] = field(default_factory=dict)
    stop_loss_overrides: dict[str, float] = field(default_factory=dict)
    # Skip buys when the symbol's own price is more than ``trend_tolerance_pct``
    # below its ``trend_sma_days``-day SMA — avoids buying a coin in a steep
    # downtrend just because market-wide fear is high. Fails open when there is
    # insufficient price history.
    trend_filter_enabled: bool = True
    trend_sma_days: int = 20
    trend_tolerance_pct: float = 0.05


@dataclass(frozen=True)
class CoinbaseConfig:
    api_key: str = ""
    api_secret: str = ""
    # Coinbase is a price/data source by default. Orders are only sent when this is true
    # (and PAPER_MODE=false); otherwise the crypto/rotation strategies do not run live.
    trading_enabled: bool = False


@dataclass(frozen=True)
class TelegramConfig:
    bot_token: str = ""
    chat_id: str = ""
    # Routine alerts (cycle summaries, risk banners, leads, heartbeats) are batched into one
    # message every this many hours. 0 sends each alert immediately. Replies to commands
    # (/status, /sports, ...) and a kill switch firing are always immediate.
    digest_hours: float = 24.0
    # Plain-text messages are understood by Claude (needs ANTHROPIC_API_KEY) and run the same
    # commands as the slash versions. Buying always still needs a yes/confirm.
    natural_language: bool = True
    nl_model: str = "claude-haiku-4-5-20251001"

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)


@dataclass(frozen=True)
class PriceStalenessConfig:
    enabled: bool = False
    stock_max_age_seconds: float = 900.0
    crypto_max_age_seconds: float = 180.0
    prediction_max_age_seconds: float = 300.0
    latency_max_age_seconds: float = 15.0


@dataclass(frozen=True)
class ObservabilityConfig:
    trade_audit_enabled: bool = False
    module_latency_window: int = 50
    max_stale_symbols_in_summary: int = 10


@dataclass(frozen=True)
class HttpRetryConfig:
    enabled: bool = False
    max_attempts: int = 3
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 4.0
    backoff_multiplier: float = 2.0


@dataclass(frozen=True)
class ModelPricing:
    input_cost_per_m: float
    output_cost_per_m: float


def _default_model_pricing() -> dict[str, ModelPricing]:
    return {
        "claude-haiku-4-5-20251001": ModelPricing(input_cost_per_m=0.80, output_cost_per_m=4.00),
        "claude-sonnet-4-6": ModelPricing(input_cost_per_m=3.00, output_cost_per_m=15.00),
    }


def _env_model_pricing(name: str, default: dict[str, ModelPricing]) -> dict[str, ModelPricing]:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return dict(default)
    try:
        payload = json.loads(raw_value)
    except json.JSONDecodeError:
        return dict(default)
    if not isinstance(payload, dict):
        return dict(default)

    parsed: dict[str, ModelPricing] = {}
    for model_name, values in payload.items():
        if not isinstance(model_name, str) or not isinstance(values, dict):
            continue
        try:
            parsed[model_name.strip()] = ModelPricing(
                input_cost_per_m=float(values["input_cost_per_m"]),
                output_cost_per_m=float(values["output_cost_per_m"]),
            )
        except (KeyError, TypeError, ValueError):
            continue
    return parsed or dict(default)


@dataclass(frozen=True)
class BTC5MinConfig:
    """Configuration for the 5-minute BTC spread monitor (spot vs Kalshi vs Polymarket)."""

    enabled: bool = True
    btc_symbol: str = "BTCUSDT"
    # Spread threshold (fraction) above which we act on a venue
    buy_spread_threshold: float = 0.02      # 2% spread → trade
    # Only use prediction markets expiring within this many hours
    max_strike_age_hours: float = 48.0
    min_kalshi_volume_usd: float = 3_000.0
    min_poly_volume_usd: float = 50_000.0
    # Whether to also trade spot BTC when spread is confirmed
    spot_trading_enabled: bool = True


@dataclass(frozen=True)
class HarUpDownConfig:
    """Polymarket crypto "Up or Down" strategy: HAR volatility + Student-t valuation.

    Off by default.  Each cycle values the Up and Down contracts of the current
    window, compares that with the real ask (plus the taker fee), and buys the
    side whose modeled edge clears ``min_edge``.  Positions are held to
    settlement - there is no stop-loss or take-profit.
    """

    enabled: bool = False
    product_id: str = "BTC-USD"              # Coinbase product used as the price feed
    slug_prefix: str = "btc"                 # Polymarket slug: <prefix>-updown-<N>m-<epoch>
    window_minutes: list[int] = field(default_factory=lambda: [5])
    scan_interval_seconds: float = 20.0
    price_history_seconds: float = 1500.0    # must cover 15 min of HAR input plus a 15m window
    min_history_seconds: float = 600.0       # warm-up before the first trade
    max_price_age_seconds: float = 20.0      # skip when the spot feed is stale
    max_reference_gap_seconds: float = 30.0  # window-start price must be this close to a sample; interior gaps may reach twice this
    # Valuation
    student_t_df: float = 4.0                # fat tails; must be > 2
    settlement: str = "twap"                 # twap (market rule) | spot (closing price)
    drift_per_second: float = 0.0            # mu_tau = drift_per_second * remaining seconds
    # Entry rules
    min_edge: float = 0.04                   # modeled edge per share after fees, in dollars
    max_edge: float = 0.30                   # a larger "edge" usually means a bad input, so skip
    min_entry_price: float = 0.05
    max_entry_price: float = 0.95
    min_seconds_elapsed: float = 20.0
    min_seconds_remaining: float = 30.0
    max_slippage: float = 0.02               # worst price above the best ask we will walk to
    # Sizing
    kelly_fraction: float = 0.25
    max_trade_usd: float = 100.0
    min_trade_usd: float = 5.0
    max_open_positions: int = 4
    fallback_max_trade_usd: float = 25.0     # cap when the order book is unavailable
    # Online HAR fit
    har_ridge: float = 20.0
    har_min_fit_samples: int = 40
    settle_fallback_seconds: float = 300.0   # settle from our own feed if Gamma is silent this long


@dataclass(frozen=True)
class HarUpDownKalshiConfig(HarUpDownConfig):
    """Kalshi version of the HAR + Student-t Up/Down strategy (``KXBTC15M``).

    Same model and entry rules as ``HarUpDownConfig``.  The market settles on the
    average of the last 60 seconds of the CF Benchmarks BRTI, so the final
    ``avg_window_seconds`` of the window are averaged rather than the whole window.
    Trades live only when the bot is out of paper mode and Kalshi credentials exist.
    """

    series_ticker: str = "KXBTC15M"
    avg_window_seconds: float = 60.0
    # Kalshi taker fee per contract is ceil(coefficient * P * (1 - P)); Kalshi does not
    # publish the coefficient through the API, so check it against your fee schedule.
    fee_coefficient: float = 0.07
    # Skip when our feed's window-start price differs from Kalshi's published target
    # price by more than this fraction: it means the feed and the BRTI index disagree.
    max_basis_fraction: float = 0.0015
    cash_bucket: str = "kalshi"


@dataclass(frozen=True)
class LeadsConfig:
    """Telegram lead/watchlist push controls."""
    enabled: bool = True
    max_per_message: int = 10


@dataclass(frozen=True)
class LearningConfig:
    """Controls the per-symbol performance-memory learning layer.

    The bot persists realized P&L per ``(symbol)`` and, after
    ``loser_cooldown_losses`` consecutive losing closes, benches that symbol
    for ``loser_cooldown_cycles`` strategy cycles. This is a simple, auditable
    form of online learning — no black-box ML model. A winning close resets
    both counters.
    """
    enabled: bool = True
    loser_cooldown_losses: int = 3
    loser_cooldown_cycles: int = 10


@dataclass(frozen=True)
class MarkovStrategyConfig:
    """Configuration for the Markov Chain regime-switching strategy."""

    enabled: bool = False
    # Symbols to trade when the regime signal is bullish
    symbols: list[str] = field(default_factory=lambda: ["BTCUSDT", "ETHUSDT", "XRPUSDT"])
    # Symbol whose price history drives regime detection (BTC is the market barometer)
    regime_symbol: str = "BTCUSDT"
    # Rolling return window (days) for state classification
    return_window: int = 20
    # Rolling return threshold to classify as Bull
    bull_threshold: float = 0.02
    # Rolling return threshold to classify as Bear
    bear_threshold: float = -0.02
    # signal = bull_prob - bear_prob; open long when above this
    entry_signal_threshold: float = 0.10
    # Close positions when signal drops below this
    exit_signal_threshold: float = 0.0
    # Autonomous stop-loss: close when price drops this fraction from entry
    stop_loss_pct: float = 0.10
    # Autonomous take-profit: close when price rises this fraction from entry
    take_profit_pct: float = 0.20
    # Minimum price history days before the strategy is allowed to trade
    min_history_days: int = 40
    # Laplace smoothing for transition matrix (0.0 = pure MLE)
    laplace_alpha: float = 0.1
    # Chapman-Kolmogorov forecast horizon (steps ahead; 1 = next period)
    forecast_steps: int = 1
    # Scheduler interval
    run_interval_minutes: int = 60
    # Use Coinbase pricing (True) or Binance mark price (False)
    use_coinbase_pricing: bool = True


@dataclass(frozen=True)
class SchedulerConfig:
    crypto_interval_minutes: int = 10
    btc5min_interval_minutes: int = 5
    stock_check_hour: int = 9
    polymarket_interval_minutes: int = 20
    heartbeat_interval_minutes: int = 60
    heartbeat_enabled: bool = False  # off by default — heartbeats were a spam source
    poll_interval_seconds: int = 45


@dataclass(frozen=True)
class TradingAgentsConfig:
    enabled: bool = False
    llm_provider: str = "anthropic"
    quick_model: str = "claude-haiku-4-5-20251001"  # cheap pre-screen
    deep_model: str = "claude-sonnet-4-6"           # deep analysis only when needed
    api_key: str = ""
    confirmation_mode: str = "boost"    # boost=1.5x agree / 0.5x disagree
    cache_ttl_hours: int = 6            # 6h cache avoids re-calling same market
    max_cost_per_run: float = 0.10      # hard cap per single AI call
    max_cost_per_month: float = 25.00   # hard monthly spend cap
    max_debate_rounds: int = 1
    timeout_seconds: int = 30           # short timeout to avoid blocking trades
    # Multi-analyst personas (inspired by virattt/ai-hedge-fund)
    multi_analyst_enabled: bool = False  # opt-in to multi-analyst evaluation
    selected_analysts: tuple[str, ...] = (
        "value_investor", "contrarian", "sentiment_analyst",
    )
    prompt_injection_protection_enabled: bool = False
    circuit_breaker_enabled: bool = True
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_cooldown_seconds: int = 300
    streaming_enabled: bool = False
    tool_calling_enabled: bool = False
    extended_thinking_enabled: bool = False
    thinking_budget_tokens: int = 1024
    thinking_display: str = "omitted"
    vision_enabled: bool = False
    ollama_base_url: str = "http://localhost:11434"
    boost_agree_multiplier: float = 1.5
    boost_disagree_multiplier: float = 0.5
    boost_min_confidence: float = 0.6
    require_min_confidence: float = 0.5
    analyst_buy_threshold: float = 0.2
    analyst_sell_threshold: float = -0.2
    default_input_cost_per_m: float = 3.0
    default_output_cost_per_m: float = 15.0
    estimated_input_tokens_per_call: int = 1500
    estimated_output_tokens_per_call: int = 300
    model_pricing: dict[str, ModelPricing] = field(default_factory=_default_model_pricing)


@dataclass(frozen=True)
class PolymarketStrategyConfig:
    enabled: bool = False
    market_tags: list[str] = field(default_factory=lambda: ["crypto", "finance"])
    min_volume: float = 50_000.0
    min_liquidity: float = 5_000.0
    buy_yes_threshold: float = 0.35
    buy_no_threshold: float = 0.65
    take_profit_threshold: float = 0.50
    stop_loss_threshold: float = 0.15
    max_positions: int = 5
    use_trading_agents: bool = False
    use_markov_regime_gate: bool = True  # block new entries when Markov is in bear regime


@dataclass(frozen=True)
class PolymarketConfig:
    api_key: str = ""
    api_secret: str = ""
    api_passphrase: str = ""
    private_key: str = ""


@dataclass(frozen=True)
class AltcoinRotationConfig:
    enabled: bool = True
    scout_multiplier: float = 3.0        # ratio must exceed fees × this to justify swap
    fee_pct: float = 0.006               # Coinbase taker fee ~0.6%
    check_interval_minutes: int = 30     # check every 30 minutes
    min_trade_usd: float = 1.0           # minimum $1 trade
    excluded_coins: list[str] = field(default_factory=list)  # coins to never trade
    max_coins_to_track: int = 50         # limit to top 50 by volume
    capital_allocation_pct: float = 0.60 # use 60% of total capital for rotation
    # "Never go backwards" memory expiry: remembered best coin quantities
    # older than this many cycles are ignored, so a coin crash can't lock the
    # bot out of re-entering forever. 0 = never expire (legacy behavior).
    qty_memory_cycles: int = 336         # ~1 week at 30-minute intervals


@dataclass(frozen=True)
class KalshiConfig:
    """Kalshi API credentials, shared by every Kalshi strategy."""

    key_id: str = ""                     # Kalshi API key ID
    private_key: str = ""                # Kalshi RSA private key PEM
    # Kalshi holds funds per "exchange shard" and an API order only works if its market's shard has the money.
    # With this on, the bot asks Kalshi to keep your balance split like this (percent per shard, totalling
    # 100) unless you already set your own split. Shard 0 holds most sports and GDP markets, 1 parlays,
    # 2 BTC/ETH prices and 3 NBA.
    auto_rebalance: bool = True
    shard_targets: tuple[tuple[int, int], ...] = ((0, 60), (1, 15), (2, 10), (3, 15))


@dataclass(frozen=True)
class KalshiPerpetualsConfig:
    """Configuration for the Kalshi Crypto Perpetuals strategy."""

    enabled: bool = False
    symbols: list[str] = field(default_factory=lambda: ["BTC", "ETH", "SOL", "XRP"])
    max_leverage: float = 2.0
    take_profit_pct: float = 0.05
    stop_loss_pct: float = 0.03
    trailing_stop_pct: float = 0.0
    max_positions: int = 4
    capital_allocation_pct: float = 0.20
    check_interval_minutes: int = 15
    momentum_window_minutes: int = 60
    momentum_threshold_pct: float = 0.02
    min_volume_usd: float = 100_000.0
    min_trade_usd: float = 10.0


@dataclass(frozen=True)
class KalshiSportsConfig:
    """Configuration for the Kalshi sports (game-winner) strategy."""

    enabled: bool = True
    # League keys to scan (see clients_espn.LEAGUES); leagues with no open Kalshi markets are skipped.
    leagues: list[str] = field(default_factory=lambda: [
        "nfl", "ncaaf", "ncaaf-fcs", "ncaamb", "ncaawb", "nba", "wnba", "mlb", "nhl",
        "epl", "laliga", "bundesliga", "seriea", "ligue1", "mls", "ligamx", "ucl", "uel",
    ])
    # Extra Kalshi series per league, "key=SERIES" (e.g. "nfl=KXNFLGAME"); adds to the built-in ones.
    series_overrides: list[str] = field(default_factory=list)
    check_interval_minutes: int = 30
    max_hours_ahead: float = 48.0            # only bet games starting within this window
    min_minutes_to_start: float = 5.0        # don't enter right at kickoff
    # No fixed edge/price/volume cutoffs: stakes scale with net edge vs uncertainty
    # (see trading_bot/sports_model.py). These are risk limits and cost inputs only.
    kelly_fraction: float = 0.25             # fraction of (uncertainty-shrunk) Kelly to stake
    max_position_pct: float = 0.10           # per-bet cap, % of equity
    capital_allocation_pct: float = 0.50     # total cap on open sports exposure (% of bankroll)
    max_open_bets: int = 10
    min_trade_usd: float = 1.0               # smallest stake worth the fee/attention
    home_advantage: float = 0.55             # prior P(home wins) between equal teams (record model)
    fee_rate: float = 0.07                   # Kalshi taker fee: ceil(M * rate * C * p * (1 - p)); M is read per series
    # Require a sportsbook line for the game; ESPN's predictor/records alone can't beat Kalshi's price.
    require_market_signal: bool = True
    # Stakes are a share of the *current* wallet, so wins compound automatically. After a
    # bad stretch they shrink in proportion to today's drawdown from the day's peak
    # (never below 25% of normal). Drawdown at which scaling hits its floor: 0 disables.
    drawdown_throttle: float = 0.5
    # Sports bets are independent, self-settling wagers: a kill switch / daily halt tripped
    # by other strategies (crypto, predictions, ...) must not stop them or liquidate them.
    # Sports keeps its own limits: per-bet cap, exposure budget, max open bets.
    ignore_global_halt: bool = True
    use_polymarket: bool = True              # add Polymarket's real-money price as a signal
    # Parlay *suggestions* (never auto-placed): combine up to this many model-approved
    # legs from different games. 0 disables. Kalshi combos are quoted on request, not
    # via an order book, so they are placed manually in Kalshi's parlay builder.
    parlay_max_legs: int = 4
    # Action picks: when no game has a mispricing, still bet the best-value side of the best games
    # so the bot isn't idle. They have no edge after Kalshi's fee (the fee is a small, certain
    # cost per bet), so they are kept small and capped per scan and per day.
    action_bets: bool = True
    action_bets_per_day: int = 5
    action_max_per_scan: int = 2
    action_stake_pct: float = 0.03           # per action pick, % of bankroll
    action_min_win_prob: float = 0.35        # never back a long shot just to have a bet
    # Bets you pick yourself in Telegram (/games, /bet): default stake and per-bet cap, as a
    # share of the wallet. Your call overrides the model's, so the cap is the only guard.
    user_bet_default_pct: float = 0.05
    user_bet_max_pct: float = 0.25
    # Parlays you build in Telegram (/parlay): stake share of the wallet, and how long to
    # wait for market makers to quote. A parlay is a long shot, so the default stake is small.
    user_parlay_default_pct: float = 0.02
    user_parlay_max_pct: float = 0.25
    user_parlay_max_legs: int = 10
    # Model that reads bet-slip screenshots posted to Telegram (needs ANTHROPIC_API_KEY).
    slip_model: str = "claude-sonnet-4-6"
    parlay_quote_wait_seconds: float = 20.0
    # Automatic parlays: each cycle (before kickoff) the bot builds a same-game stack of high-probability
    # player-stat legs for upcoming football games and buys it through Kalshi's market makers. There is no
    # model view on player props, so the reference price is Kalshi's own (the legs' mid prices multiplied);
    # the bot pays at most that plus ``auto_parlay_max_premium``. Hard caps below bound the damage.
    auto_parlays: bool = True                # off: KALSHI_SPORTS_AUTO_PARLAYS=false
    auto_parlay_legs: int = 4
    auto_parlay_leg_prob: float = 0.85       # target Kalshi probability of each leg
    auto_parlay_stake_pct: float = 0.02      # per parlay, % of bankroll
    auto_parlay_min_stake_usd: float = 5.0   # never smaller: market makers don't quote tiny requests
    auto_parlays_per_day: int = 3
    auto_parlay_exposure_pct: float = 0.25   # cap on open parlay cost, % of bankroll
    auto_parlay_max_premium: float = 0.30    # pay up to this much above the legs' own fair price
    auto_parlay_hours_ahead: float = 12.0    # only games starting within this window
    auto_parlay_min_minutes: float = 15.0    # leave time for quotes before kickoff
    auto_parlay_tries_per_game: int = 3      # quote requests per game per day
    auto_parlay_retry_minutes: float = 45.0  # minimum gap between quote requests for the same game
    hold_to_settlement: bool = True          # sports bets are held to the final whistle
    stop_loss_pct: float = 0.0               # only used when hold_to_settlement is False
    take_profit_pct: float = 0.0


@dataclass(frozen=True)
class FreqtradeConfig:
    enabled: bool = False
    api_server_port: int = 8080


@dataclass(frozen=True)
class LatencyArbConfig:
    """Configuration for the Kalshi latency arbitrage strategy."""

    enabled: bool = False
    symbols: list[str] = field(default_factory=lambda: ["BTC-USD", "ETH-USD"])
    momentum_window_seconds: float = 30.0
    momentum_min_threshold_pct: float = 0.30  # min 0.3% spot move to signal
    min_edge_pct: float = 0.05                # min 5% edge over contract price
    kelly_fraction: float = 0.25             # fractional Kelly multiplier
    max_position_pct: float = 0.08           # max 8% of equity per contract
    max_open_contracts: int = 4
    scan_interval_seconds: float = 2.0
    price_history_seconds: float = 120.0
    take_profit_pct: float = 0.20            # exit when price rises 20%
    stop_loss_pct: float = 0.15
    min_trade_usd: float = 1.0               # minimum position size in USD
    ai_confirmation_mode: str = "boost"      # boost | require | log_only
    max_price_age_seconds: float = 15.0      # skip stale Coinbase feed prices


@dataclass(frozen=True)
class RobinhoodConfig:
    username: str = ""
    password: str = ""
    mfa_secret: str = ""  # Base32 TOTP secret; requires pyotp installed


@dataclass(frozen=True)
class OptionsStrategyConfig:
    enabled: bool = False
    symbols: list[str] = field(default_factory=lambda: ["AAPL", "SPY", "QQQ", "TSLA", "NVDA"])
    min_dte: int = 21                    # minimum days to expiration
    max_dte: int = 60                    # maximum days to expiration
    # Only buy contracts where |delta| >= min_delta (deep in-the-money).
    # delta >= 0.70 → stock-like behavior, lower theta decay, high ITM probability.
    min_delta: float = 0.70
    max_positions: int = 5
    take_profit_pct: float = 0.50        # close when premium gains +50%
    stop_loss_pct: float = 0.50          # close when premium loses -50%
    close_at_dte: int = 7                # close when DTE drops below this
    buy_call_fear_threshold: int = 30    # buy calls when F&G < this
    buy_put_fear_threshold: int = 70     # buy puts when F&G > this
    capital_allocation_pct: float = 0.10 # fraction of total equity for options
    check_interval_minutes: int = 60
    min_volume: int = 100
    min_open_interest: int = 500
    max_iv: float = 1.50                 # skip contracts with IV > 150%


@dataclass(frozen=True)
class GdpNowcastConfig:
    """Kalshi GDP markets, bet only where a nowcast-based probability beats the price."""

    enabled: bool = True                    # still trades only with PAPER_MODE=false and Kalshi keys
    check_interval_minutes: int = 30
    series: str = "KXGDP"
    # Atlanta Fed GDPNow as published by FRED (public CSV, no key). Latest row = quarter being tracked.
    source_url: str = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDPNOW"
    max_nowcast_age_hours: float = 48.0     # reuse the last good reading this long if the source is down
    # Only act in the weeks before the release, when the nowcast is most informative.
    max_days_to_release: float = 21.0
    min_hours_to_close: float = 2.0
    # Forecast error of the nowcast against the BEA advance estimate, in percentage points. GDPNow's
    # published RMSE is about 1.2 even just before the release; it is wider earlier in the quarter.
    base_sd: float = 1.2
    sd_per_day: float = 0.015               # extra sd per day of lead beyond ``sd_free_days``
    sd_free_days: float = 7.0
    # Treat the market as an equally good forecaster: 0.5 averages model and market, so a bet needs the
    # model to disagree with the price by about twice ``min_edge``.
    model_weight: float = 0.5
    min_edge: float = 0.07                  # required edge per $1 contract after Kalshi's fee
    max_spread: float = 0.06                # skip books wider than this (a wide spread eats any edge)
    min_price: float = 0.05                 # skip extreme tails where a normal model is unreliable
    max_price: float = 0.95
    max_model_market_gap: float = 0.35      # a bigger disagreement is more likely bad data than an edge
    kelly_fraction: float = 0.25
    max_position_pct: float = 0.05          # one bet, as a share of the Kalshi bankroll
    capital_allocation_pct: float = 0.15    # all GDP exposure together
    max_positions_per_event: int = 2        # the strikes of one quarter are the same bet repeated
    min_trade_usd: float = 1.0
    exit_margin: float = 0.03               # sell early only when the bid beats our value by this much


@dataclass(frozen=True)
class CryptoMarketsConfig:
    """Kalshi crypto price ladders (BTC, ETH), bet only where a log-normal price model beats the quote."""

    enabled: bool = True                    # still trades only with PAPER_MODE=false and Kalshi keys
    check_interval_minutes: int = 10
    series: tuple[str, ...] = ("KXBTCD", "KXETHD")
    max_hours_to_close: float = 6.0         # only markets settling soon: the price model is best short-term
    min_minutes_to_close: float = 20.0
    max_candle_age_minutes: float = 20.0    # reject volatility estimates built on stale candles
    vol_multiplier: float = 1.15            # crypto has fat tails: widen the realized spread
    min_sigma_5m: float = 0.0007            # floor on the 5-minute log-return spread (0.07%)
    basis_sd: float = 0.0006                # Coinbase versus the CF Benchmarks settlement index
    max_offset_sds: float = 1.0             # our price versus the ladder's center, in model spreads
    model_weight: float = 0.5
    min_edge: float = 0.08                  # required edge per $1 contract after Kalshi's fee
    max_spread: float = 0.05
    min_price: float = 0.08
    max_price: float = 0.92
    max_model_market_gap: float = 0.25
    kelly_fraction: float = 0.20
    max_position_pct: float = 0.02          # one bet, as a share of the Kalshi bankroll
    capital_allocation_pct: float = 0.06    # all crypto-market exposure together
    max_positions_per_event: int = 2
    min_trade_usd: float = 1.0
    exit_margin: float = 0.03


@dataclass(frozen=True)
class AppConfig:
    paper_mode: bool
    initial_cash: float
    timezone: ZoneInfo
    request_timeout_seconds: int
    fmp_api_key: str
    data_dir: Path
    log_dir: Path
    state_path: Path
    trade_audit_path: Path
    log_level: str
    http_retry: HttpRetryConfig
    price_staleness: PriceStalenessConfig
    observability: ObservabilityConfig
    risk: RiskConfig
    stock: StockStrategyConfig
    crypto: CryptoStrategyConfig
    coinbase: CoinbaseConfig
    telegram: TelegramConfig
    scheduler: SchedulerConfig
    polymarket: PolymarketConfig
    polymarket_strategy: PolymarketStrategyConfig
    trading_agents: TradingAgentsConfig
    altcoin_rotation: AltcoinRotationConfig
    kalshi: KalshiConfig
    crypto_markets: CryptoMarketsConfig
    freqtrade: FreqtradeConfig
    latency_arb: LatencyArbConfig
    volatility: VolatilityConfig
    btc5min: BTC5MinConfig
    har_updown: HarUpDownConfig
    har_updown_kalshi: HarUpDownKalshiConfig
    learning: LearningConfig
    leads: LeadsConfig
    markov: MarkovStrategyConfig
    robinhood: RobinhoodConfig
    options: OptionsStrategyConfig
    kalshi_perps: KalshiPerpetualsConfig
    kalshi_sports: KalshiSportsConfig
    gdp_nowcast: GdpNowcastConfig
    protected_symbols: frozenset[str]

    @classmethod
    def load(cls) -> "AppConfig":
        storage_root = _default_storage_root()
        data_dir_env = os.getenv("BOT_DATA_DIR", "").strip()
        log_dir_env = os.getenv("BOT_LOG_DIR", "").strip()
        data_dir = Path(data_dir_env).expanduser() if data_dir_env else storage_root / "data"
        log_dir = Path(log_dir_env).expanduser() if log_dir_env else storage_root / "logs"
        trade_audit_path_env = os.getenv("TRADE_AUDIT_PATH", "").strip()
        trade_audit_path = Path(trade_audit_path_env).expanduser() if trade_audit_path_env else data_dir / "trade_audit.jsonl"
        return cls(
            paper_mode=_env_bool("PAPER_MODE", True),
            initial_cash=_env_float("INITIAL_CASH", 100_000.0),
            timezone=ZoneInfo(os.getenv("BOT_TIMEZONE", "America/New_York")),
            request_timeout_seconds=_env_int("REQUEST_TIMEOUT_SECONDS", 20),
            fmp_api_key=os.getenv("FMP_API_KEY", "").strip(),
            data_dir=data_dir,
            log_dir=log_dir,
            state_path=data_dir / "state.json",
            trade_audit_path=trade_audit_path,
            log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
            http_retry=HttpRetryConfig(
                enabled=_env_bool("HTTP_RETRY_ENABLED", False),
                max_attempts=_env_int("HTTP_RETRY_MAX_ATTEMPTS", 3),
                base_delay_seconds=_env_float("HTTP_RETRY_BASE_DELAY_SECONDS", 0.5),
                max_delay_seconds=_env_float("HTTP_RETRY_MAX_DELAY_SECONDS", 4.0),
                backoff_multiplier=_env_float("HTTP_RETRY_BACKOFF_MULTIPLIER", 2.0),
            ),
            price_staleness=PriceStalenessConfig(
                enabled=_env_bool("PRICE_STALENESS_ENABLED", False),
                stock_max_age_seconds=_env_float("PRICE_STALENESS_STOCK_MAX_AGE_SECONDS", 900.0),
                crypto_max_age_seconds=_env_float("PRICE_STALENESS_CRYPTO_MAX_AGE_SECONDS", 180.0),
                prediction_max_age_seconds=_env_float("PRICE_STALENESS_PREDICTION_MAX_AGE_SECONDS", 300.0),
                latency_max_age_seconds=_env_float("PRICE_STALENESS_LATENCY_MAX_AGE_SECONDS", 15.0),
            ),
            observability=ObservabilityConfig(
                trade_audit_enabled=_env_bool("OBS_TRADE_AUDIT_ENABLED", False),
                module_latency_window=_env_int("OBS_MODULE_LATENCY_WINDOW", 50),
                max_stale_symbols_in_summary=_env_int("OBS_MAX_STALE_SYMBOLS_IN_SUMMARY", 10),
            ),
            risk=RiskConfig(
                max_position_fraction=_env_float("MAX_POSITION_FRACTION", 0.02),
                daily_halt_drawdown=_env_float("DAILY_HALT_DRAWDOWN", 0.05),
                kill_switch_drawdown=_env_float("KILL_SWITCH_DRAWDOWN", 0.15),
                trailing_stop_pct=_env_float("TRAILING_STOP_PCT", 0.0),
                max_open_positions=_env_int("MAX_OPEN_POSITIONS", 0),
                cooldown_consecutive_losses=_env_int("COOLDOWN_CONSECUTIVE_LOSSES", 0),
                cooldown_periods=_env_int("COOLDOWN_PERIODS", 3),
                post_kill_cooldown_hours=_env_float("POST_KILL_COOLDOWN_HOURS", 1.0),
            ),
            stock=StockStrategyConfig(
                max_pe_ratio=_env_float("STOCK_MAX_PE", 25.0),
                max_pb_ratio=_env_float("STOCK_MAX_PB", 3.5),
                max_debt_to_equity=_env_float("STOCK_MAX_DEBT_TO_EQUITY", 0.75),
                min_positive_fcf_signal=_env_float("STOCK_MIN_POSITIVE_FCF_SIGNAL", 0.0),
                vix_buy_threshold=_env_float("STOCK_VIX_BUY_THRESHOLD", 20.0),
                run_interval_days=_env_int("STOCK_RUN_INTERVAL_DAYS", 3),
                max_positions=_env_int("STOCK_MAX_POSITIONS", 5),
                vix_symbol=os.getenv("STOCK_VIX_SYMBOL", "^VIX").strip() or "^VIX",
                min_roe=_env_float("STOCK_MIN_ROE", 0.15),
                min_hold_days=_env_int("STOCK_MIN_HOLD_DAYS", 14),
            ),
            crypto=CryptoStrategyConfig(
                symbols=_env_list("CRYPTO_SYMBOLS", ["BTCUSDT", "ETHUSDT", "XRPUSDT"]),
                buy_fear_threshold=_env_int("CRYPTO_BUY_FEAR_THRESHOLD", 35),
                sell_fear_threshold=_env_int("CRYPTO_SELL_FEAR_THRESHOLD", 75),
                use_coinbase_pricing=_env_bool("CRYPTO_USE_COINBASE_PRICING", True),
                require_negative_funding=_env_bool("CRYPTO_REQUIRE_NEGATIVE_FUNDING", False),
                take_profit_pct=_env_float("CRYPTO_TAKE_PROFIT_PCT", 0.15),
                stop_loss_pct=_env_float("CRYPTO_STOP_LOSS_PCT", 0.10),
                symbol_weights=_env_float_map("CRYPTO_SYMBOL_WEIGHTS", {}),
                take_profit_overrides=_env_float_map("CRYPTO_TAKE_PROFIT_OVERRIDES", {}),
                stop_loss_overrides=_env_float_map("CRYPTO_STOP_LOSS_OVERRIDES", {}),
                trend_filter_enabled=_env_bool("CRYPTO_TREND_FILTER_ENABLED", True),
                trend_sma_days=_env_int("CRYPTO_TREND_SMA_DAYS", 20),
                trend_tolerance_pct=_env_float("CRYPTO_TREND_TOLERANCE_PCT", 0.05),
            ),
            coinbase=CoinbaseConfig(
                api_key=os.getenv("COINBASE_API_KEY", "").strip(),
                api_secret=os.getenv("COINBASE_API_SECRET", "").strip(),
                trading_enabled=_env_bool("COINBASE_TRADING_ENABLED", False),
            ),
            telegram=TelegramConfig(
                bot_token=os.getenv("TELEGRAM_BOT_TOKEN", "").strip(),
                chat_id=os.getenv("TELEGRAM_CHAT_ID", "").strip(),
                digest_hours=_env_float("TELEGRAM_DIGEST_HOURS", 24.0),
                natural_language=_env_bool("TELEGRAM_NATURAL_LANGUAGE", True),
                nl_model=os.getenv("TELEGRAM_NL_MODEL", "claude-haiku-4-5-20251001").strip(),
            ),
            scheduler=SchedulerConfig(
                crypto_interval_minutes=_env_int("SCHEDULER_CRYPTO_INTERVAL_MINUTES", 10),
                btc5min_interval_minutes=int(os.getenv("BTC5MIN_INTERVAL_MINUTES") or os.getenv("SCHEDULER_BTC5MIN_INTERVAL_MINUTES") or "5"),
                stock_check_hour=_env_int("SCHEDULER_STOCK_CHECK_HOUR", 9),
                polymarket_interval_minutes=_env_int("SCHEDULER_POLYMARKET_INTERVAL_MINUTES", 20),
                heartbeat_interval_minutes=_env_int("SCHEDULER_HEARTBEAT_INTERVAL_MINUTES", 60),
                heartbeat_enabled=_env_bool("SCHEDULER_HEARTBEAT_ENABLED", False),
                poll_interval_seconds=_env_int("SCHEDULER_POLL_INTERVAL_SECONDS", 45),
            ),
            polymarket=PolymarketConfig(
                api_key=os.getenv("POLYMARKET_API_KEY", "").strip(),
                api_secret=os.getenv("POLYMARKET_API_SECRET", "").strip(),
                api_passphrase=os.getenv("POLYMARKET_API_PASSPHRASE", "").strip(),
                private_key=os.getenv("POLYMARKET_PRIVATE_KEY", "").strip(),
            ),
            polymarket_strategy=PolymarketStrategyConfig(
                enabled=_env_bool("POLYMARKET_ENABLED", False),
                market_tags=_env_list_lower("POLYMARKET_MARKET_TAGS", ["crypto", "finance"]),
                min_volume=_env_float("POLYMARKET_MIN_VOLUME", 50_000.0),
                min_liquidity=_env_float("POLYMARKET_MIN_LIQUIDITY", 5_000.0),
                buy_yes_threshold=_env_float("POLYMARKET_BUY_YES_THRESHOLD", 0.35),
                buy_no_threshold=_env_float("POLYMARKET_BUY_NO_THRESHOLD", 0.65),
                take_profit_threshold=_env_float("POLYMARKET_TAKE_PROFIT", 0.50),
                stop_loss_threshold=_env_float("POLYMARKET_STOP_LOSS", 0.15),
                max_positions=_env_int("POLYMARKET_MAX_POSITIONS", 5),
                use_trading_agents=_env_bool("POLYMARKET_USE_TRADING_AGENTS", False),
                use_markov_regime_gate=_env_bool("POLYMARKET_MARKOV_GATE", True),
            ),
            trading_agents=TradingAgentsConfig(
                enabled=_env_bool("TRADING_AGENTS_ENABLED", False),
                llm_provider=os.getenv("TRADING_AGENTS_LLM_PROVIDER", "anthropic").strip(),
                quick_model=os.getenv("TRADING_AGENTS_QUICK_MODEL", "claude-haiku-4-5-20251001").strip(),
                deep_model=os.getenv("TRADING_AGENTS_DEEP_MODEL", "claude-sonnet-4-6").strip(),
                api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
                confirmation_mode=os.getenv("TRADING_AGENTS_CONFIRMATION_MODE", "boost").strip(),
                cache_ttl_hours=_env_int("TRADING_AGENTS_CACHE_TTL_HOURS", 6),
                max_cost_per_run=_env_float("TRADING_AGENTS_MAX_COST_PER_RUN", 0.10),
                max_cost_per_month=_env_float("TRADING_AGENTS_MAX_COST_PER_MONTH", 25.00),
                max_debate_rounds=_env_int("TRADING_AGENTS_MAX_DEBATE_ROUNDS", 1),
                timeout_seconds=_env_int("TRADING_AGENTS_TIMEOUT_SECONDS", 30),
                multi_analyst_enabled=_env_bool("TRADING_AGENTS_MULTI_ANALYST", False),
                selected_analysts=tuple(
                    _env_list_lower(
                        "TRADING_AGENTS_ANALYSTS",
                        ["value_investor", "contrarian", "sentiment_analyst"],
                    )
                ),
                prompt_injection_protection_enabled=_env_bool("TRADING_AGENTS_PROMPT_GUARD_ENABLED", False),
                circuit_breaker_enabled=_env_bool("TRADING_AGENTS_CIRCUIT_BREAKER_ENABLED", True),
                circuit_breaker_failure_threshold=_env_int("TRADING_AGENTS_CIRCUIT_BREAKER_FAILURE_THRESHOLD", 3),
                circuit_breaker_cooldown_seconds=_env_int("TRADING_AGENTS_CIRCUIT_BREAKER_COOLDOWN_SECONDS", 300),
                streaming_enabled=_env_bool("TRADING_AGENTS_STREAMING_ENABLED", False),
                tool_calling_enabled=_env_bool("TRADING_AGENTS_TOOL_CALLING_ENABLED", False),
                extended_thinking_enabled=_env_bool("TRADING_AGENTS_EXTENDED_THINKING_ENABLED", False),
                thinking_budget_tokens=_env_int("TRADING_AGENTS_THINKING_BUDGET_TOKENS", 1024),
                thinking_display=os.getenv("TRADING_AGENTS_THINKING_DISPLAY", "omitted").strip().lower(),
                vision_enabled=_env_bool("TRADING_AGENTS_VISION_ENABLED", False),
                boost_agree_multiplier=_env_float("TRADING_AGENTS_BOOST_AGREE_MULTIPLIER", 1.5),
                boost_disagree_multiplier=_env_float("TRADING_AGENTS_BOOST_DISAGREE_MULTIPLIER", 0.5),
                boost_min_confidence=_env_float("TRADING_AGENTS_BOOST_MIN_CONFIDENCE", 0.6),
                require_min_confidence=_env_float("TRADING_AGENTS_REQUIRE_MIN_CONFIDENCE", 0.5),
                analyst_buy_threshold=_env_float("TRADING_AGENTS_ANALYST_BUY_THRESHOLD", 0.2),
                analyst_sell_threshold=_env_float("TRADING_AGENTS_ANALYST_SELL_THRESHOLD", -0.2),
                default_input_cost_per_m=_env_float("TRADING_AGENTS_DEFAULT_INPUT_COST_PER_M", 3.0),
                default_output_cost_per_m=_env_float("TRADING_AGENTS_DEFAULT_OUTPUT_COST_PER_M", 15.0),
                estimated_input_tokens_per_call=_env_int("TRADING_AGENTS_ESTIMATED_INPUT_TOKENS_PER_CALL", 1500),
                estimated_output_tokens_per_call=_env_int("TRADING_AGENTS_ESTIMATED_OUTPUT_TOKENS_PER_CALL", 300),
                ollama_base_url=(os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434").strip(),
                model_pricing=_env_model_pricing("TRADING_AGENTS_MODEL_PRICING_JSON", _default_model_pricing()),
            ),
            altcoin_rotation=AltcoinRotationConfig(
                enabled=_env_bool("ROTATION_ENABLED", True),
                scout_multiplier=_env_float("ROTATION_SCOUT_MULTIPLIER", 3.0),
                fee_pct=_env_float("ROTATION_FEE_PCT", 0.006),
                check_interval_minutes=_env_int("ROTATION_CHECK_INTERVAL_MINUTES", 30),
                min_trade_usd=_env_float("ROTATION_MIN_TRADE_USD", 1.0),
                excluded_coins=_env_list("ROTATION_EXCLUDED_COINS", []),
                max_coins_to_track=_env_int("ROTATION_MAX_COINS_TO_TRACK", 50),
                capital_allocation_pct=_env_float("ROTATION_CAPITAL_PCT", 0.60),
                qty_memory_cycles=_env_int("ROTATION_QTY_MEMORY_CYCLES", 336),
            ),
            kalshi=KalshiConfig(
                key_id=os.getenv("KALSHI_KEY_ID", "").strip(),
                private_key=os.getenv("KALSHI_PRIVATE_KEY", "").strip(),
                auto_rebalance=_env_bool("KALSHI_AUTO_REBALANCE", True),
                shard_targets=_parse_shard_targets(os.getenv("KALSHI_SHARD_TARGETS", "")),
            ),
            freqtrade=FreqtradeConfig(
                enabled=_env_bool("FREQTRADE_ENABLED", False),
                api_server_port=_env_int("FREQTRADE_API_SERVER_PORT", 8080),
            ),
            latency_arb=LatencyArbConfig(
                enabled=_env_bool("LATENCY_ARB_ENABLED", False),
                symbols=_env_list("LATENCY_ARB_SYMBOLS", ["BTC-USD", "ETH-USD"]),
                momentum_window_seconds=_env_float("LATENCY_ARB_MOMENTUM_WINDOW", 30.0),
                momentum_min_threshold_pct=_env_float("LATENCY_ARB_MOMENTUM_THRESHOLD", 0.30),
                min_edge_pct=_env_float("LATENCY_ARB_MIN_EDGE", 0.05),
                kelly_fraction=_env_float("LATENCY_ARB_KELLY_FRACTION", 0.25),
                max_position_pct=_env_float("LATENCY_ARB_MAX_POSITION_PCT", 0.08),
                max_open_contracts=_env_int("LATENCY_ARB_MAX_OPEN_CONTRACTS", 4),
                scan_interval_seconds=_env_float("LATENCY_ARB_SCAN_INTERVAL", 2.0),
                price_history_seconds=_env_float("LATENCY_ARB_PRICE_HISTORY", 120.0),
                take_profit_pct=_env_float("LATENCY_ARB_TAKE_PROFIT", 0.20),
                stop_loss_pct=_env_float("LATENCY_ARB_STOP_LOSS", 0.15),
                min_trade_usd=_env_float("LATENCY_ARB_MIN_TRADE_USD", 1.0),
                ai_confirmation_mode=os.getenv("LATENCY_ARB_AI_CONFIRMATION", "boost").strip().lower(),
                max_price_age_seconds=_env_float("LATENCY_ARB_MAX_PRICE_AGE_SECONDS", 15.0),
            ),
            volatility=VolatilityConfig(
                enabled=_env_bool("VOL_TARGETING_ENABLED", False),
                target_annual_vol=_env_float("VOL_TARGET_ANNUAL", 0.10),
                vol_window_days=_env_int("VOL_WINDOW_DAYS", 20),
                use_ewma=_env_bool("VOL_USE_EWMA", True),
                ewma_decay=_env_float("VOL_EWMA_DECAY", 0.94),
                max_leverage=_env_float("VOL_MAX_LEVERAGE", 2.0),
                min_allocation=_env_float("VOL_MIN_ALLOCATION", 0.20),
                no_trade_band=_env_float("VOL_NO_TRADE_BAND", 0.10),
                max_history_days=_env_int("VOL_MAX_HISTORY_DAYS", 60),
            ),
            btc5min=BTC5MinConfig(
                enabled=_env_bool("BTC5MIN_ENABLED", True),
                btc_symbol=os.getenv("BTC5MIN_SYMBOL", "BTCUSDT").strip(),
                buy_spread_threshold=_env_float("BTC5MIN_BUY_SPREAD_THRESHOLD", 0.02),
                max_strike_age_hours=_env_float("BTC5MIN_MAX_STRIKE_AGE_HOURS", 48.0),
                min_kalshi_volume_usd=_env_float("BTC5MIN_MIN_KALSHI_VOLUME_USD", 3_000.0),
                min_poly_volume_usd=_env_float("BTC5MIN_MIN_POLY_VOLUME_USD", 50_000.0),
                spot_trading_enabled=_env_bool("BTC5MIN_SPOT_TRADING_ENABLED", True),
            ),
            har_updown=HarUpDownConfig(
                enabled=_env_bool("HAR_UPDOWN_ENABLED", False),
                product_id=os.getenv("HAR_UPDOWN_PRODUCT_ID", "BTC-USD").strip(),
                slug_prefix=os.getenv("HAR_UPDOWN_SLUG_PREFIX", "btc").strip().lower(),
                window_minutes=[int(v) for v in _env_list("HAR_UPDOWN_WINDOW_MINUTES", ["5"]) if v.strip().isdigit()] or [5],
                scan_interval_seconds=_env_float("HAR_UPDOWN_SCAN_INTERVAL_SECONDS", 20.0),
                student_t_df=_env_float("HAR_UPDOWN_STUDENT_T_DF", 4.0),
                settlement=os.getenv("HAR_UPDOWN_SETTLEMENT", "twap").strip().lower(),
                drift_per_second=_env_float("HAR_UPDOWN_DRIFT_PER_SECOND", 0.0),
                min_edge=_env_float("HAR_UPDOWN_MIN_EDGE", 0.04),
                max_edge=_env_float("HAR_UPDOWN_MAX_EDGE", 0.30),
                min_entry_price=_env_float("HAR_UPDOWN_MIN_ENTRY_PRICE", 0.05),
                max_entry_price=_env_float("HAR_UPDOWN_MAX_ENTRY_PRICE", 0.95),
                min_seconds_remaining=_env_float("HAR_UPDOWN_MIN_SECONDS_REMAINING", 30.0),
                max_slippage=_env_float("HAR_UPDOWN_MAX_SLIPPAGE", 0.02),
                kelly_fraction=_env_float("HAR_UPDOWN_KELLY_FRACTION", 0.25),
                max_trade_usd=_env_float("HAR_UPDOWN_MAX_TRADE_USD", 100.0),
                min_trade_usd=_env_float("HAR_UPDOWN_MIN_TRADE_USD", 5.0),
                max_open_positions=_env_int("HAR_UPDOWN_MAX_OPEN_POSITIONS", 4),
            ),
            har_updown_kalshi=HarUpDownKalshiConfig(
                enabled=_env_bool("HAR_KALSHI_ENABLED", False),
                series_ticker=os.getenv("HAR_KALSHI_SERIES_TICKER", "KXBTC15M").strip().upper(),
                product_id=os.getenv("HAR_KALSHI_PRODUCT_ID", "BTC-USD").strip(),
                scan_interval_seconds=_env_float("HAR_KALSHI_SCAN_INTERVAL_SECONDS", 20.0),
                student_t_df=_env_float("HAR_KALSHI_STUDENT_T_DF", 4.0),
                drift_per_second=_env_float("HAR_KALSHI_DRIFT_PER_SECOND", 0.0),
                avg_window_seconds=_env_float("HAR_KALSHI_AVG_WINDOW_SECONDS", 60.0),
                fee_coefficient=_env_float("HAR_KALSHI_FEE_COEFFICIENT", 0.07),
                max_basis_fraction=_env_float("HAR_KALSHI_MAX_BASIS_FRACTION", 0.0015),
                min_edge=_env_float("HAR_KALSHI_MIN_EDGE", 0.04),
                max_edge=_env_float("HAR_KALSHI_MAX_EDGE", 0.30),
                min_entry_price=_env_float("HAR_KALSHI_MIN_ENTRY_PRICE", 0.05),
                max_entry_price=_env_float("HAR_KALSHI_MAX_ENTRY_PRICE", 0.95),
                min_seconds_remaining=_env_float("HAR_KALSHI_MIN_SECONDS_REMAINING", 45.0),
                max_slippage=_env_float("HAR_KALSHI_MAX_SLIPPAGE", 0.02),
                kelly_fraction=_env_float("HAR_KALSHI_KELLY_FRACTION", 0.25),
                max_trade_usd=_env_float("HAR_KALSHI_MAX_TRADE_USD", 100.0),
                min_trade_usd=_env_float("HAR_KALSHI_MIN_TRADE_USD", 5.0),
                max_open_positions=_env_int("HAR_KALSHI_MAX_OPEN_POSITIONS", 2),
            ),
            learning=LearningConfig(
                enabled=_env_bool("LEARNING_ENABLED", True),
                loser_cooldown_losses=_env_int("LEARNING_LOSER_COOLDOWN_LOSSES", 3),
                loser_cooldown_cycles=_env_int("LEARNING_LOSER_COOLDOWN_CYCLES", 10),
            ),
            leads=LeadsConfig(
                enabled=_env_bool("LEADS_NOTIFICATION_ENABLED", True),
                max_per_message=_env_int("LEADS_MAX_PER_MESSAGE", 10),
            ),
            markov=MarkovStrategyConfig(
                enabled=_env_bool("MARKOV_ENABLED", True),
                symbols=_env_list("MARKOV_SYMBOLS", ["BTCUSDT", "ETHUSDT", "XRPUSDT"]),
                regime_symbol=os.getenv("MARKOV_REGIME_SYMBOL", "BTCUSDT").strip(),
                return_window=_env_int("MARKOV_RETURN_WINDOW", 20),
                bull_threshold=_env_float("MARKOV_BULL_THRESHOLD", 0.02),
                bear_threshold=_env_float("MARKOV_BEAR_THRESHOLD", -0.02),
                entry_signal_threshold=_env_float("MARKOV_ENTRY_SIGNAL_THRESHOLD", 0.10),
                exit_signal_threshold=_env_float("MARKOV_EXIT_SIGNAL_THRESHOLD", 0.0),
                stop_loss_pct=_env_float("MARKOV_STOP_LOSS_PCT", 0.10),
                take_profit_pct=_env_float("MARKOV_TAKE_PROFIT_PCT", 0.20),
                min_history_days=_env_int("MARKOV_MIN_HISTORY_DAYS", 40),
                laplace_alpha=_env_float("MARKOV_LAPLACE_ALPHA", 0.1),
                forecast_steps=_env_int("MARKOV_FORECAST_STEPS", 1),
                run_interval_minutes=_env_int("MARKOV_RUN_INTERVAL_MINUTES", 60),
                use_coinbase_pricing=_env_bool("MARKOV_USE_COINBASE_PRICING", True),
            ),
            robinhood=RobinhoodConfig(
                username=os.getenv("ROBINHOOD_USERNAME", "").strip(),
                password=os.getenv("ROBINHOOD_PASSWORD", "").strip(),
                mfa_secret=os.getenv("ROBINHOOD_MFA_SECRET", "").strip(),
            ),
            options=OptionsStrategyConfig(
                enabled=_env_bool("OPTIONS_ENABLED", False),
                symbols=_env_list("OPTIONS_SYMBOLS", ["AAPL", "SPY", "QQQ", "TSLA", "NVDA"]),
                min_dte=_env_int("OPTIONS_MIN_DTE", 21),
                max_dte=_env_int("OPTIONS_MAX_DTE", 60),
                min_delta=_env_float("OPTIONS_MIN_DELTA", 0.70),
                max_positions=_env_int("OPTIONS_MAX_POSITIONS", 5),
                take_profit_pct=_env_float("OPTIONS_TAKE_PROFIT_PCT", 0.50),
                stop_loss_pct=_env_float("OPTIONS_STOP_LOSS_PCT", 0.50),
                close_at_dte=_env_int("OPTIONS_CLOSE_AT_DTE", 7),
                buy_call_fear_threshold=_env_int("OPTIONS_BUY_CALL_FEAR_THRESHOLD", 30),
                buy_put_fear_threshold=_env_int("OPTIONS_BUY_PUT_FEAR_THRESHOLD", 70),
                capital_allocation_pct=_env_float("OPTIONS_CAPITAL_ALLOCATION_PCT", 0.10),
                check_interval_minutes=_env_int("OPTIONS_CHECK_INTERVAL_MINUTES", 60),
                min_volume=_env_int("OPTIONS_MIN_VOLUME", 100),
                min_open_interest=_env_int("OPTIONS_MIN_OPEN_INTEREST", 500),
                max_iv=_env_float("OPTIONS_MAX_IV", 1.50),
            ),
            kalshi_perps=KalshiPerpetualsConfig(
                enabled=_env_bool("KALSHI_PERP_ENABLED", False),
                symbols=_env_list("KALSHI_PERP_SYMBOLS", ["BTC", "ETH", "SOL", "XRP"]),
                max_leverage=_env_float("KALSHI_PERP_MAX_LEVERAGE", 2.0),
                take_profit_pct=_env_float("KALSHI_PERP_TAKE_PROFIT_PCT", 0.05),
                stop_loss_pct=_env_float("KALSHI_PERP_STOP_LOSS_PCT", 0.03),
                trailing_stop_pct=_env_float("KALSHI_PERP_TRAILING_STOP_PCT", 0.0),
                max_positions=_env_int("KALSHI_PERP_MAX_POSITIONS", 4),
                capital_allocation_pct=_env_float("KALSHI_PERP_CAPITAL_PCT", 0.20),
                check_interval_minutes=_env_int("KALSHI_PERP_INTERVAL_MINUTES", 15),
                momentum_window_minutes=_env_int("KALSHI_PERP_MOMENTUM_WINDOW_MINUTES", 60),
                momentum_threshold_pct=_env_float("KALSHI_PERP_MOMENTUM_THRESHOLD_PCT", 0.02),
                min_volume_usd=_env_float("KALSHI_PERP_MIN_VOLUME_USD", 100_000.0),
                min_trade_usd=_env_float("KALSHI_PERP_MIN_TRADE_USD", 10.0),
            ),
            kalshi_sports=KalshiSportsConfig(
                enabled=_env_bool("KALSHI_SPORTS_ENABLED", True),
                leagues=_env_list_lower("KALSHI_SPORTS_LEAGUES", [
                    "nfl", "ncaaf", "ncaaf-fcs", "ncaamb", "ncaawb", "nba", "wnba", "mlb", "nhl",
                    "epl", "laliga", "bundesliga", "seriea", "ligue1", "mls", "ligamx", "ucl", "uel"]),
                series_overrides=_env_list_lower("KALSHI_SPORTS_SERIES", []),
                check_interval_minutes=_env_int("KALSHI_SPORTS_INTERVAL_MINUTES", 30),
                max_hours_ahead=_env_float("KALSHI_SPORTS_MAX_HOURS_AHEAD", 48.0),
                min_minutes_to_start=_env_float("KALSHI_SPORTS_MIN_MINUTES_TO_START", 5.0),
                kelly_fraction=_env_float("KALSHI_SPORTS_KELLY_FRACTION", 0.25),
                max_position_pct=_env_float("KALSHI_SPORTS_MAX_POSITION_PCT", 0.10),
                capital_allocation_pct=_env_float("KALSHI_SPORTS_CAPITAL_PCT", 0.50),
                max_open_bets=_env_int("KALSHI_SPORTS_MAX_OPEN_BETS", 10),
                min_trade_usd=_env_float("KALSHI_SPORTS_MIN_TRADE_USD", 1.0),
                home_advantage=_env_float("KALSHI_SPORTS_HOME_ADVANTAGE", 0.55),
                fee_rate=_env_float("KALSHI_SPORTS_FEE_RATE", 0.07),
                require_market_signal=_env_bool("KALSHI_SPORTS_REQUIRE_MARKET_SIGNAL", True),
                drawdown_throttle=_env_float("KALSHI_SPORTS_DRAWDOWN_THROTTLE", 0.5),
                ignore_global_halt=_env_bool("KALSHI_SPORTS_IGNORE_GLOBAL_HALT", True),
                use_polymarket=_env_bool("KALSHI_SPORTS_USE_POLYMARKET", True),
                parlay_max_legs=_env_int("KALSHI_SPORTS_PARLAY_MAX_LEGS", 4),
                action_bets=_env_bool("KALSHI_SPORTS_ACTION_BETS", True),
                action_bets_per_day=_env_int("KALSHI_SPORTS_ACTION_BETS_PER_DAY", 5),
                action_max_per_scan=_env_int("KALSHI_SPORTS_ACTION_MAX_PER_SCAN", 2),
                action_stake_pct=_env_float("KALSHI_SPORTS_ACTION_STAKE_PCT", 0.03),
                action_min_win_prob=_env_float("KALSHI_SPORTS_ACTION_MIN_WIN_PROB", 0.35),
                user_bet_default_pct=_env_float("KALSHI_SPORTS_USER_BET_DEFAULT_PCT", 0.05),
                user_bet_max_pct=_env_float("KALSHI_SPORTS_USER_BET_MAX_PCT", 0.25),
                user_parlay_default_pct=_env_float("KALSHI_SPORTS_USER_PARLAY_DEFAULT_PCT", 0.02),
                user_parlay_max_pct=_env_float("KALSHI_SPORTS_USER_PARLAY_MAX_PCT", 0.25),
                user_parlay_max_legs=_env_int("KALSHI_SPORTS_USER_PARLAY_MAX_LEGS", 10),
                slip_model=os.getenv("KALSHI_SPORTS_SLIP_MODEL", "claude-sonnet-4-6").strip(),
                parlay_quote_wait_seconds=_env_float("KALSHI_SPORTS_PARLAY_QUOTE_WAIT_SECONDS", 20.0),
                auto_parlays=_env_bool("KALSHI_SPORTS_AUTO_PARLAYS", True),
                auto_parlay_legs=_env_int("KALSHI_SPORTS_AUTO_PARLAY_LEGS", 4),
                auto_parlay_leg_prob=_env_float("KALSHI_SPORTS_AUTO_PARLAY_LEG_PROB", 0.85),
                auto_parlay_stake_pct=_env_float("KALSHI_SPORTS_AUTO_PARLAY_STAKE_PCT", 0.02),
                auto_parlay_min_stake_usd=_env_float("KALSHI_SPORTS_AUTO_PARLAY_MIN_STAKE_USD", 5.0),
                auto_parlays_per_day=_env_int("KALSHI_SPORTS_AUTO_PARLAYS_PER_DAY", 3),
                auto_parlay_exposure_pct=_env_float("KALSHI_SPORTS_AUTO_PARLAY_EXPOSURE_PCT", 0.25),
                auto_parlay_max_premium=_env_float("KALSHI_SPORTS_AUTO_PARLAY_MAX_PREMIUM", 0.30),
                auto_parlay_hours_ahead=_env_float("KALSHI_SPORTS_AUTO_PARLAY_HOURS_AHEAD", 12.0),
                auto_parlay_min_minutes=_env_float("KALSHI_SPORTS_AUTO_PARLAY_MIN_MINUTES", 15.0),
                auto_parlay_tries_per_game=_env_int("KALSHI_SPORTS_AUTO_PARLAY_TRIES_PER_GAME", 3),
                auto_parlay_retry_minutes=_env_float("KALSHI_SPORTS_AUTO_PARLAY_RETRY_MINUTES", 45.0),
                hold_to_settlement=_env_bool("KALSHI_SPORTS_HOLD_TO_SETTLEMENT", True),
                stop_loss_pct=_env_float("KALSHI_SPORTS_STOP_LOSS", 0.0),
                take_profit_pct=_env_float("KALSHI_SPORTS_TAKE_PROFIT", 0.0),
            ),
            gdp_nowcast=GdpNowcastConfig(
                enabled=_env_bool("GDP_NOWCAST_ENABLED", True),
                check_interval_minutes=_env_int("GDP_NOWCAST_INTERVAL_MINUTES", 30),
                series=os.getenv("GDP_NOWCAST_SERIES", "KXGDP").strip() or "KXGDP",
                source_url=os.getenv(
                    "GDP_NOWCAST_URL", "https://fred.stlouisfed.org/graph/fredgraph.csv?id=GDPNOW"
                ).strip(),
                max_nowcast_age_hours=_env_float("GDP_NOWCAST_MAX_AGE_HOURS", 48.0),
                max_days_to_release=_env_float("GDP_NOWCAST_MAX_DAYS_TO_RELEASE", 21.0),
                min_hours_to_close=_env_float("GDP_NOWCAST_MIN_HOURS_TO_CLOSE", 2.0),
                base_sd=_env_float("GDP_NOWCAST_BASE_SD", 1.2),
                sd_per_day=_env_float("GDP_NOWCAST_SD_PER_DAY", 0.015),
                sd_free_days=_env_float("GDP_NOWCAST_SD_FREE_DAYS", 7.0),
                model_weight=_env_float("GDP_NOWCAST_MODEL_WEIGHT", 0.5),
                min_edge=_env_float("GDP_NOWCAST_MIN_EDGE", 0.07),
                max_spread=_env_float("GDP_NOWCAST_MAX_SPREAD", 0.06),
                min_price=_env_float("GDP_NOWCAST_MIN_PRICE", 0.05),
                max_price=_env_float("GDP_NOWCAST_MAX_PRICE", 0.95),
                max_model_market_gap=_env_float("GDP_NOWCAST_MAX_MODEL_MARKET_GAP", 0.35),
                kelly_fraction=_env_float("GDP_NOWCAST_KELLY_FRACTION", 0.25),
                max_position_pct=_env_float("GDP_NOWCAST_MAX_POSITION_PCT", 0.05),
                capital_allocation_pct=_env_float("GDP_NOWCAST_CAPITAL_PCT", 0.15),
                max_positions_per_event=_env_int("GDP_NOWCAST_MAX_POSITIONS_PER_EVENT", 2),
                min_trade_usd=_env_float("GDP_NOWCAST_MIN_TRADE_USD", 1.0),
                exit_margin=_env_float("GDP_NOWCAST_EXIT_MARGIN", 0.03),
            ),
            crypto_markets=CryptoMarketsConfig(
                enabled=_env_bool("CRYPTO_MARKETS_ENABLED", True),
                check_interval_minutes=_env_int("CRYPTO_MARKETS_INTERVAL_MINUTES", 10),
                series=tuple(_env_list("CRYPTO_MARKETS_SERIES", ["KXBTCD", "KXETHD"])),
                max_hours_to_close=_env_float("CRYPTO_MARKETS_MAX_HOURS_TO_CLOSE", 6.0),
                min_minutes_to_close=_env_float("CRYPTO_MARKETS_MIN_MINUTES_TO_CLOSE", 20.0),
                vol_multiplier=_env_float("CRYPTO_MARKETS_VOL_MULTIPLIER", 1.15),
                min_edge=_env_float("CRYPTO_MARKETS_MIN_EDGE", 0.08),
                max_spread=_env_float("CRYPTO_MARKETS_MAX_SPREAD", 0.05),
                kelly_fraction=_env_float("CRYPTO_MARKETS_KELLY_FRACTION", 0.20),
                max_position_pct=_env_float("CRYPTO_MARKETS_MAX_POSITION_PCT", 0.02),
                capital_allocation_pct=_env_float("CRYPTO_MARKETS_CAPITAL_PCT", 0.06),
                max_positions_per_event=_env_int("CRYPTO_MARKETS_MAX_POSITIONS_PER_EVENT", 2),
                min_trade_usd=_env_float("CRYPTO_MARKETS_MIN_TRADE_USD", 1.0),
            ),
            protected_symbols=frozenset(
                s.strip().upper()
                for s in os.getenv("PROTECTED_SYMBOLS", "").split(",")
                if s.strip()
            ),
        )
