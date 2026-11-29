# Changelog

Every pull request adds its entry under **[Unreleased]**. A weekly workflow (`.github/workflows/release.yml`) turns it into a dated release `YYYY.M.N` and copies it to [RELEASE_NOTES.md](RELEASE_NOTES.md). See [CONTRIBUTING.md](CONTRIBUTING.md).

## [Unreleased]

### New: Polymarket "Up or Down" strategy (HAR volatility + Student-t valuation), paper mode
- New strategy `har_updown`, off by default (`HAR_UPDOWN_ENABLED=true`). Each cycle it forecasts BTC variance for the rest of the open 5-minute window with a HAR-RV model (log of the 1, 5 and 15 minute realized variance; coefficients start at a persistence prior and are refit online), values Up with a Student-t model, `p_up = 1 - T_nu[(ln(K/S) - mu) / s]`, and gives Down the rest. It compares each side's probability with the real ask walked through the order book plus the market's taker fee, buys the side whose edge clears `HAR_UPDOWN_MIN_EDGE`, sizes it by fractional Kelly under the existing risk caps, and holds to settlement with no stop-loss or take-profit.
- These markets resolve on the Chainlink 60-second time-weighted average over the window, not the closing price, so by default the model solves for the level the remaining average must reach (`HAR_UPDOWN_SETTLEMENT=twap`); `spot` gives the plain closing-price formula.
- Skips are explicit and logged: warm-up (about 10 minutes of price history after a restart), stale spot feed, no window-start reference, edge below the minimum or implausibly large (above 0.30), price outside 5c to 95c, slippage that eats the edge, and the kill switch or daily halt. Positions settle from Polymarket's resolution, falling back to the bot's own price feed if Polymarket is silent for 5 minutes.
- Runs only in paper mode; live Polymarket execution is still not implemented. New `/harupdown` Telegram command and `python -m trading_bot har_updown`.
- Kalshi version (`HAR_KALSHI_ENABLED=true`, `KXBTC15M`, "BTC price up in next 15 mins?"): same model and entry rules. Kalshi settles on the average of the last 60 seconds of the CF Benchmarks BRTI, so the model averages the final minute instead of the whole window. The window-start reference comes from the bot's own price feed (the 60 seconds before open) so the reference and live price share a source; Kalshi's published target price is used only as a check and the window is skipped if the two differ by more than 0.15%. Asks are derived from Kalshi's bid-only book, orders are whole contracts, and the fee is `ceil(HAR_KALSHI_FEE_COEFFICIENT * P * (1 - P))` (default 0.07; Kalshi does not publish it through the API, so verify it). It trades paper by default and places real immediate-or-cancel orders only with `PAPER_MODE=false` and Kalshi credentials, booking only the contracts Kalshi reports filled. New `/harkalshi` command and `python -m trading_bot har_kalshi`.
- Live Kalshi orders are sized to the worst price the limit allows and booked at the confirmed cost (the worst case when the response omits it); an order whose fill count cannot be read books nothing; and a live position waits for Kalshi's result instead of being settled from the bot's own feed.
- Fixed: Polymarket's `clobTokenIds` arrives as a JSON string and was split on commas, which broke token ids for any market that relies on that field. Trailing stops and the threshold Polymarket strategy no longer close positions flagged as held to settlement.

## [2026.11.0] — 2026-11-16

### The bot keeps your Kalshi balance on the shards it bets on
- Kalshi holds funds per exchange shard and an API order only works if its market's shard has the money; orders placed in the Kalshi app are moved for you, API orders are not. With a balance sitting on one shard (the owner's was $47.95 on the parlay shard and $0.72 on the one holding game winners, props and GDP) nearly every order was refused with `insufficient_balance` and the market series skipped for 6 hours, so the bot went quiet. Funding refusals now retry after 30 seconds so a pending rebalance cannot suppress a series for six hours.
- The bot now turns on Kalshi's own Auto-Rebalancing (`POST /portfolio/target_balance_allocation`, which Kalshi runs every 10 seconds) at start-up and re-checks every 6 hours: if no split is set, it sets 60% / 15% / 10% / 15% for shards 0 / 1 / 2 / 3, confirms it by reading it back, and says so in Telegram. A split you set yourself is never overwritten. `KALSHI_AUTO_REBALANCE=false` stops bot management only; Kalshi keeps its saved split until you disable it at kalshi.com/account/exchange-indexes; `KALSHI_SHARD_TARGETS` changes the percentages.
- `/sports` shows whether rebalancing is on, and says plainly when an order was refused because a shard is empty. A Kalshi POST that answers with an empty body is now handled instead of raising.

## [2026.10.1] — 2026-10-19

### Automatic parlays get shorter after each unanswered quote request
- `/sports` showed that every automatic parlay request got no answer at all from Kalshi's market makers ("No market maker quoted it"), so the price ceiling was not the problem. Each game's three tries now ask for a shorter parlay each time (4 legs, then 3, then 2; never below 2), since makers are likelier to price a short combo and a failed try costs nothing. `KALSHI_SPORTS_AUTO_PARLAY_LEGS` is still the starting length.

### Automatic parlays pay up to 30% over fair
- `KALSHI_SPORTS_AUTO_PARLAY_MAX_PREMIUM` now defaults to 0.30 (was 0.10) at the owner's request: with a 10% ceiling market makers almost never quoted low enough, so no parlay was bought. Each parlay is still about $5, 3 a day at most, with open parlays under 25% of the bankroll, so the expected cost is roughly $1 per parlay at the full premium. Lower the setting for fewer, cheaper parlays.

### `/sports` says why automatic parlays are not being bought
- The bot now keeps today's automatic parlay attempts and the reason each one did not fill (no maker quoted, best price offered against the ceiling, and so on), saves them with the daily session so a restart does not lose them, and `/sports` prints them: `Auto parlays today: 4 tried, 0 bought` with one line per game.
- A quote that was within the ceiling but that Kalshi refused to accept (for example because the funds sit on another shard) is now reported as refused, with Kalshi's error, instead of as "no quote at or under".

### `/gdp` says what a thin edge is up against
- A strike skipped for a small edge now reads "edge too small (+6.0c after fee, needs 7c)" instead of "edge too small after fee (+6.0c)", which looked like a positive edge being refused. The requirement comes from `GDP_NOWCAST_MIN_EDGE`.
### Crypto price markets: automatic BTC and ETH bets from a price model
- New `crypto_markets` strategy for Kalshi's hourly Bitcoin and Ethereum price ladders (`KXBTCD`, `KXETHD`), on by default (`CRYPTO_MARKETS_ENABLED`; it still trades only with `PAPER_MODE=false` and Kalshi keys). The live Coinbase price is the center, recent realized volatility sets the spread (larger of the last 3 hours and the last day, widened 15%, plus a basis allowance for the settlement index), the price at settlement is log-normal, and it buys YES or NO only when the probability, averaged 50/50 with the market's own price, beats the ask plus Kalshi's fee by 8 cents. Sizing is a fifth of the Kelly stake, at most 2% of the Kalshi bankroll per bet and 6% in total, 2 strikes per event.
- Built-in check against bad data: it fits the market's own ladder to find the price and spread the quotes imply, and bets only if its volatility is within a factor of two of the market's and its price within one model spread of the ladder's center; the spot price must also agree with the last Coinbase candle. It also needs 4 or more strikes priced between 10 and 90 cents. Missing or stale (over 20 minutes) Coinbase data, settling in under 20 minutes or over 6 hours, wide books, extreme prices, an unreadable account, a halt or the kill switch all mean no bet.
- `/cryptomarkets` shows the prices, model-versus-market spread and each near-the-money strike (read-only, no orders). `CRYPTO_MARKETS_*` settings are in `.env.example`.
- GDP and crypto share one `forecast_engine`: the checks, Kelly sizing, caps, IOC orders, fill booking and early-exit logic live in one place, and a new market type needs only a model. GDP behaviour is unchanged (its 36 tests pass untouched).

### GDP forecast bets are on by default
- `GDP_NOWCAST_ENABLED` now defaults to `true` (as for sports), so nothing needs adding to Railway's Variables. It still places real orders only with `PAPER_MODE=false` and Kalshi keys, and the retired `PREDICTION_*` variables can simply be deleted. Set `GDP_NOWCAST_ENABLED=false` to stop it.

### The long-shot prediction strategy is deleted: no bet without a forecast
- The Kalshi predictions strategy bought whichever side of a market was cheap, with no view of the true odds, and lost to fees and the favorite-longshot bias. It is removed completely: its code and tests, the `/predict` command, the `predictions` one-shot command and every `PREDICTION_*` setting (`python -m trading_bot doctor` lists any still set; deleting them from Railway is optional, nothing reads them). Positions it opened earlier stay on the account until they settle or you sell them in the Kalshi app.
- The Kalshi key settings (`KALSHI_KEY_ID`, `KALSHI_PRIVATE_KEY`) are unchanged; they now live in their own `KalshiConfig` instead of the predictions settings.
- Automatic Kalshi bets now come only from strategies with a probability model: sports and the GDP nowcast.
- README: the "Prediction markets" section is now "Other Kalshi markets: no forecast, no bet", with a table of which categories have a model, which do not and why, and what adding one takes. `/config` shows the GDP strategy.
- New `scripts/backtest_calibration.py`: read-only, public data. Reports what buying Kalshi contracts at the ask returned by price range and category on settled markets, fee included, with intervals that resample whole events. Slow because Kalshi rate-limits. Removed `scripts/probe_kalshi_markets.py`, which only previewed the deleted rule.
- `python -m trading_bot doctor` also warns when `GDP_NOWCAST_ENABLED=true` has no Kalshi key in live mode.

### GDP nowcast strategy (replaces the long-shot rule for GDP markets)
- New `gdp_nowcast` strategy for Kalshi's GDP markets, off by default (`GDP_NOWCAST_ENABLED`). It reads the Atlanta Fed's GDPNow estimate (public FRED CSV, no key), converts it into a probability for each "GDP above X%" strike using the nowcast's forecast error (wider further from the release), averages it with the market's own price, and buys YES or NO only when that probability beats the ask price plus Kalshi's fee by 7 cents. Sizing is a quarter of the Kelly stake, capped at 5% of the Kalshi bankroll per bet and 15% for all GDP bets, at most 2 strikes per quarter, hold to settlement unless the bid beats its own value by a margin.
- Fails closed: no nowcast (or older than 48 hours), a nowcast for another quarter, more than 21 days to the release, a spread over 6 cents, tail prices, a model that disagrees with the market by over 35 points, an unreadable account, a halt or the kill switch all mean no bet. GDP exposure already on the account counts toward the cap.
- `/gdp` shows the nowcast against every open strike (read-only, no orders). `GDP_NOWCAST_*` settings are in `.env.example`.
- The predictions strategy no longer scans `KXGDP`; its cheap-long-shot rule had no view of GDP and lost to fees and the favorite-longshot bias.

### README: Crypto trading and Prediction markets sections
- New "Crypto trading" section: what the crypto sentiment and altcoin rotation strategies do (Fear & Greed thresholds, trend filter, funding rate, take profit and stop loss, sizing, rotation fees and the "never go backwards" rule), the three switches needed for real Coinbase trading (`PAPER_MODE=false`, `COINBASE_TRADING_ENABLED=true`, Coinbase keys), step-by-step setup, which risk controls cover crypto, and honest expectations. The intro, contents and strategy table link to it, and it notes the Kalshi-side crypto strategies and the Markov gate.
- New "Prediction markets" section for the Kalshi predictions strategy: the categories and series it scans (economics, finance and stock indexes, crypto, politics, weather, entertainment), the long-shot threshold rule (buys the cheap, unlikely side of a market), take profit and stop loss (the stop is 15 cents, not 15 percent), sizing and limits, the guards, and an honest note that the rule has no probability model and loses a little after fees.

### Telegram digest is once a day
- `TELEGRAM_DIGEST_HOURS` now defaults to 24 (was 6): routine alerts (cycle summaries, bet and parlay alerts, risk banners, leads, heartbeats) arrive as one digest a day, headed "24-hour update". The buffer holds 120 messages (was 40) so a full day is not cut off. Replies to your commands and the kill switch firing are still immediate, a redeploy still sends what is held right away, and `/sports` shows the current picture any time. Set `TELEGRAM_DIGEST_HOURS=6` (or `0` for immediate) to change it; a value set in Railway's Variables panel overrides the default.

## [2026.10.0] — 2026-10-12

### SECURITY.md repository settings match ai-grc-platform
- The settings list now mirrors ai-grc-platform's: branch protection (reviews, stale-approval dismissal, Code Owners, required and up-to-date checks, signed commits, no bypass, restricted pushes, linear history, administrators included), the code-security features, the read-only Actions token and approval for first-time contributors. It notes two things to settle before enforcing it: one approving review while there is one maintainer, and a bypass for the weekly release bot.

### `.env.example` lists the missing rotation, prediction and stock settings
- Added `ROTATION_ENABLED`, `ROTATION_FEE_PCT`, `ROTATION_MIN_TRADE_USD`, `ROTATION_EXCLUDED_COINS`, `ROTATION_MAX_COINS_TO_TRACK`, `PREDICTION_TAKE_PROFIT`, `PREDICTION_STOP_LOSS_PCT`, `PREDICTION_MIN_TRADE_USD` and `STOCK_MIN_POSITIVE_FCF_SIGNAL`, with the code defaults. They were read by the bot but undocumented (recovered from an old unmerged branch).

### Kalshi is the source of truth, not the bot's own files
- **Exposure comes from the account.** The sports exposure budget (and `open $` in `/sports`) now uses the larger of the bot's own records and what Kalshi says is at risk in sports markets (cost of open positions). Before, a redeploy without a persistent volume reset it to $0 and the budget could be spent again. Combo (parlay) positions are only known from the bot's records. If Kalshi can't be read, the bot's records apply and the held-market guard still stops all buying.
- **No more alarm about volumes.** `/sports` and `doctor` now say plainly that without a persistent volume only the bot's own notes (today's counters, learned weights) reset on redeploy, and that your balance and holdings are read from Kalshi. The README marks the Railway Volume as optional.
- Still local: today's action-pick and parlay counters, parlay quote tries, and the learned source weights.

### `/sports` says why the "best value" action picks did or did not fire
- New line `Action picks: on, N of 5 used today (at most 2 per scan)`, or `OFF (KALSHI_SPORTS_ACTION_BETS=false)`. "No bets right now" used to be the only answer whether the picks were switched off, used up for the day, or had nothing to bet.
- The action path now records why it skipped: `action_picks_used_up_today` and `already_bet_on_game` (a game the account already holds) show up in the skip reasons instead of vanishing.

### `python -m trading_bot doctor`
- New command that checks the setup without starting the bot or touching the network: mode (paper or live), Kalshi, Telegram, Anthropic and Coinbase keys, Railway storage, keys left over from older versions, and `.env.example` placeholder text still in place. It prints "set" or "missing", never a value, and exits non-zero only for real problems (half-configured Telegram, a malformed Kalshi key, Coinbase trading without keys, Railway without `BOT_STORAGE_DIR`).

### README audit for the public release
- Strategy table now says, per strategy, whether it is on by default and what happens with `PAPER_MODE=false`: sports, predictions, latency arbitrage, perpetuals and the BTC 5-minute Kalshi leg place real Kalshi orders; crypto and rotation run only with `COINBASE_TRADING_ENABLED=true`; options go through Robinhood only with credentials; stocks, Polymarket and Markov are simulated only.
- Corrected "all live trading happens on Kalshi" and the Coinbase data-only wording, and noted that Railway's Variables panel, not `railway.toml`, decides what is actually enabled.
- Full Telegram command reference with a description for every command (added `/start`, `/ai`, `/config`, `/perps`, `/markov`, `/options`, `/backtest [range]`, `/resume force`, `/kill`).
- Replaced the long secrets table with "Which keys do you need?": almost none, and each key is listed with the feature it unlocks. `FMP_API_KEY` is gone from the docs, `.env.example` and `railway.toml` (nothing reads it any more).
- Documented the `/data` volume requirement and the Robinhood variables. No secrets or personal tokens in the README or `.env.example`.

### Storage check in `/sports`; Kalshi market probe is now a proper script
- `/sports` prints a `Storage:` line saying where the state file lives and whether that is a mounted volume. On Railway with no Volume attached the bot forgets its bets and daily counters at every redeploy (which is how a bet can be placed twice), and now says so plainly with the fix.
- The root `test_predictions.py` (a manual script, not a test) is now `scripts/probe_kalshi_markets.py`: read-only, public data only, with `--series`, `--buy-yes`, `--buy-no` and `--min-volume` options.
- SECURITY.md: repository settings are owned by the maintainers' OpenClaw agent once the repository is public.

### Never buy a market the Kalshi account already holds
- **Duplicate bets fixed at the source.** `/sports` always showed `open $0.00` and the same market was bought again (the Golden Knights bet doubled): the bot was relying on its own records of what it holds, which can be missing or late (for example after a redeploy without a persistent volume). Before any live order the sports engine and the predictions strategy now ask Kalshi what the account actually holds (`GET /portfolio/positions`) and skip any game or market already held. Hand-picked bets and parlays respect it too.
- **Fail safe.** If the account's positions can't be read in live mode, the bot places no new bets that cycle (`positions_unavailable` in `/sports`) rather than risking a duplicate.
- `KalshiClient.get_held_tickers()` is the new source of truth for what is held.

### README describes live trading accurately
- The README no longer calls Zulubot a "paper-trading bot that trades simulated money". It starts in paper mode, but with `PAPER_MODE=false` and Kalshi credentials it places real orders (sports bets, automatic parlays, predictions). Added how to confirm live mode with `/sports` and how Kalshi's per-shard funding affects which markets can be traded.

### Orders on markets Kalshi routes to an unfunded shard
- **Kalshi holds funds per exchange shard and routes each order to the shard its market lives on.** Some sports markets answered `404 insufficient_shard_balance (Exchange user not found)` or `400 insufficient_balance` even though the account total was enough. The bot now treats those as a property of the market series: it skips that series for 6 hours (instead of retrying every game) and keeps placing orders on markets that do work. Hand-picked bets are never skipped silently.
- `/sports` shows `Kalshi balance by shard: #0 $X, #1 $Y` (from Kalshi's balance breakdown) so you can see where the money is, and order errors are no longer cut off (full Kalshi message, with the market ticker).
- The earlier "stop after 3 rejected orders" now counts only non-shard failures; otherwise unfunded-shard markets, which sort first, would have blocked every cycle.

### Parlay stake floor and order-failure details
- **Automatic parlays never stake under $5** (default; `KALSHI_SPORTS_AUTO_PARLAY_MIN_STAKE_USD`): the first live attempt at about $1.50 got no market-maker quote. Open-parlay cap raised to 25% of bankroll so three $5 parlays fit, kickoff window 12 hours, and quote requests for a game are spaced 45 minutes apart (`KALSHI_SPORTS_AUTO_PARLAY_RETRY_MINUTES`) instead of burning all three tries in 90 minutes. A parlay the account can't afford is skipped with a clear reason.
- **Order failures show the order itself** in `/sports` (side, contracts, price, then Kalshi's message), and the bot stops trying more orders in a cycle after three rejections.

### Show Kalshi's real order errors; show cash in `/sports`
- Removed the fallback to Kalshi's old order endpoint. It answers `410 deprecated_v1_order_endpoint`, which hid the real V2 error behind a misleading one. V2 errors now surface as they are. `cancel_order` uses the V2 path too.
- `/sports` shows `cash $X`, what the bot believes Kalshi has available, so it can be compared with the Kalshi app when orders fail with `insufficient_balance`.

### `/sports` shows the running build
- `/sports` now prints `Build: <commit> — <message>` from Railway's deploy variables, so you can tell whether the newest code is live.

### Orders use Kalshi's current API (fixes live bets not being placed)
- **Live orders now go to Kalshi's V2 endpoint** (`POST /portfolio/events/orders`, string count and dollar price, YES-side `bid`/`ask`). Kalshi's current API spec no longer defines the legacy `POST /portfolio/orders` the bot used, so live bets could not be placed. Buying NO at p is an `ask` at 1 - p; selling is the mirror image. The legacy endpoint is only tried if V2 answers 404/405/410 (nothing was placed). All strategies that place orders benefit.
- **`/sports` now shows why an order failed** (Kalshi's HTTP status and message) and examples for unfilled parlays, instead of only counting skips.

### Automatic parlays, and `/sports` shows the mode
- **Automatic parlays (live mode, on by default):** unless `KALSHI_SPORTS_AUTO_PARLAYS=false`, each cycle the bot builds same-game stacks of player-stat legs for upcoming football games and buys them through Kalshi's market makers at or under a price ceiling, then sends a Telegram alert. Defaults: 4 legs, 2% of bankroll per parlay, 3 a day, 10% of bankroll open at once, ceiling = Kalshi's own fair price + 10%. Never runs in paper mode. Reuses the verified hand-parlay path (ceiling enforced before accepting, position read-back, an uncertain outcome stops the cycle).
- **`/sports` now says whether orders really go to Kalshi** (including `PAPER_MODE=false` with missing credentials, which runs on paper) and why nothing was bought (skip reasons).

### Paste a list of legs, no AI needed
- A typed or pasted list of legs (`Lawrence 150+ passing yards`, `Name anytime TD`, `the Eagles +16.5 spread`, ...) is read by a local parser and handled exactly like a screenshot: exact Kalshi matching, preview or one-shot placement with `bet $10`, and nothing placed unless every leg matched. Works with no Anthropic key or credit.
- **Matching fixes** (also benefit screenshots): a surname shared by two players is reported instead of guessed (the game most legs point to settles it when the slip names none), and a spread for a team is only matched in that team's own game.

### Clearer Anthropic errors in Telegram
- When the Anthropic key is out of credit, invalid, rate limited or the API is overloaded, picture and plain-text messages now say so (and what to do) instead of "I couldn't work out what you meant" or a raw API error dump. The `/` commands are unaffected.

### Open-source readiness
- **Security standards** (matching the practices in the maintainer's other public repository): `SECURITY.md` (private vulnerability reporting, threat model, controls, repository settings, incident response), `CONTRIBUTING.md`, `CODEOWNERS`, PR and issue templates, Dependabot for pip and GitHub Actions, and read-only workflow tokens with every action pinned to a commit SHA.
- **New CI:** `security.yml` (`pip-audit`, Gitleaks over full history, license check, weekly schedule), `codeql.yml`, `sbom.yml` (CycloneDX), and `scripts/security_checks.py` with tests (blocks `eval`/`exec`, `shell=True`, pickle, weak crypto, disabled TLS verification, Telegram handlers without the chat check, unpinned actions, committed tunnel URLs).
- **Fixes found by the new checks:** the explicit `/confirm` command now checks the chat ID itself (defence in depth); a non-security MD5 cache key became SHA-256; optional requirements got version bounds and the TradingAgents dependency is pinned to a commit.
- **License:** dual-licensed, matching the maintainer's other public repository: AGPL-3.0 (full text in `LICENSES/AGPL-3.0-only.txt`) or a commercial license from Conteh Consulting LLC (`LICENSE`, `NOTICE`), with a Contributor License Agreement (`CLA.md`) enforced by the CLA bot (`cla.yml`, signatures in `signatures/`).
- **README rewritten** for people: what it does, quick start, Railway deploy, Telegram commands, safety controls, how the sports model works. The full variable list lives in `.env.example`. Added a risk disclaimer.
- **Security:** `cryptography` raised to `>=50.0.2` (fixes the known advisories on 46.x/47.x; the Kalshi RSA signing path was re-tested). Removed a personal Cloudflare tunnel URL from `railway.toml` (`OLLAMA_BASE_URL` is now blank; set your own in the Railway Variables panel).

### Telegram betting, parlays and screenshots

#### New: place your own bets from Telegram (#33)
- `/games`, `/bet`, `/confirm`, `/cancel`: list upcoming games with Kalshi prices and the model's view, preview a bet on the team you name, and place it as a live Kalshi order.
- `/props`: search Kalshi's NFL player-stat markets (yards, receptions, passing TDs, anytime TD, alternate spreads).
- `/parlay`: build a Kalshi combo from teams, player stats and spreads. All legs must be in the same sport; same-game legs are allowed; up to 10 legs. The bot asks Kalshi market makers for a price and buys only at or under a price ceiling (the model's fair value, Kalshi's own prices multiplied, or your `max`).
- `/stack`: auto-build a same-game player-stat parlay, like a sportsbook same-game parlay.
- **Bet-slip screenshots:** send a picture of a slip and Claude reads the legs; the bot matches each exactly to Kalshi (or reports the nearest alternatives) and previews the parlay. A caption such as `bet $10 with this parlay` places it directly when every leg matched.
- **Plain-text chat:** type what you want ("bet $5 on the browns", "how am I doing?") instead of remembering commands. Claude only picks a command; bets are still previewed and need a yes. Pause, resume and kill stay slash-only.

#### New: small "action picks" when nothing is mispriced (#32)
- When no game has an edge after Kalshi's fee, the bot places small action bets (default up to 2 per scan and 5 per day, about 3% of bankroll each, never a side the model gives under 35%, at most half underdogs). Real mispricings still take priority and are Kelly-sized. Turn off with `KALSHI_SPORTS_ACTION_BETS=false`. Expected cost is about 2¢ per 50¢ contract; this buys action, not edge.

#### Earlier in this release line
- **Sports betting on Kalshi** with ESPN, sportsbook lines, Polymarket and Kalshi's own order book as inputs; adaptive Kelly sizing that compounds with the wallet, drawdown throttle, joint exposure fitting, and a source-accuracy model that learns from settled games. Enabled by default (`KALSHI_SPORTS_ENABLED`). All sports, including college football, NFL, college and pro basketball, baseball, hockey and soccer.
- **Real Kalshi fee schedule** (per-series multiplier, per-order rounding) and fee-aware edge (#30).
- **Sports is exempt from the global kill switch** and keeps its own limits (per-bet cap, exposure budget, max open bets).
- **Coinbase is data-only** unless `COINBASE_TRADING_ENABLED=true`; all trading is on Kalshi (#28).
- **Live safety fixes** (#28): failed orders are never booked as filled, Kalshi positions and balance are synced, settled positions are pruned, the live drawdown peak uses the same equity as the risk check, service cycles are serialised.
- **Telegram digest:** routine alerts arrive as one message every 6 hours (`TELEGRAM_DIGEST_HOURS`) (#31). The sports output says "no bet" when there is no edge (#29).

#### Configuration added
`KALSHI_SPORTS_USER_BET_DEFAULT_PCT`, `KALSHI_SPORTS_USER_BET_MAX_PCT`, `KALSHI_SPORTS_USER_PARLAY_DEFAULT_PCT`, `KALSHI_SPORTS_USER_PARLAY_MAX_PCT`, `KALSHI_SPORTS_USER_PARLAY_MAX_LEGS`, `KALSHI_SPORTS_PARLAY_QUOTE_WAIT_SECONDS`, `KALSHI_SPORTS_SLIP_MODEL`, `TELEGRAM_NATURAL_LANGUAGE`, `TELEGRAM_NL_MODEL`, and the `KALSHI_SPORTS_ACTION_*` settings. See `.env.example`.

#### Upgrade notes
- Plain-text chat and screenshot reading need `ANTHROPIC_API_KEY` on the host (the same variable the AI analysis uses). Without it the bot says so and the slash commands keep working.
- Parlays and single bets place real orders only when `PAPER_MODE=false`; parlays refuse to run in paper mode. `PAPER_MODE=true` remains the default.
- The parlay request-for-quote flow follows Kalshi's published API and has not yet been exercised against a live account. Assumption to check with the first small parlay: accepting the maker's NO bid leaves you long YES at `1 − no_bid`. The bot reads the position back from Kalshi and warns on a mismatch. Start with a small stake (about $1).
- Market makers often don't quote combos at the default ceiling; in that case nothing is bought.
