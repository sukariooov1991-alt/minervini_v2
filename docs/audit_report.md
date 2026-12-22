# Project audit report

## Scope

Minervini V2 is the authoritative base for its existing Trend Template, VCP, Pullback, card visibility and entry-monitor behavior. Stock Stage System 1.4.0 is used only as a source for selected additions (especially Weinstein Stage 1–4 and EPS data handling), not as a replacement engine. This report records the comparison with those packages and the current Python modules, dashboard card logic, persistence/strategy switching, Yahoo EPS retrieval, Longbridge quote routing, and regression suite.

## Strategy boundaries

### Minervini

- Seven mandatory Trend Template checks only; no eighth Relative Strength rule.
- Latest actual quarterly EPS growth versus the same fiscal quarter one year earlier is the only fundamentals gate.
- A confirmed VCP OR a confirmed Pullback path is sufficient after Trend Template and EPS qualification.
- Existing V2 VCP and five-condition Pullback implementations are preserved; the Stock Stage 1.4 prior-breakout retest helper is not substituted.
- Cards remain visible when any individual filter fails; the card reports the failed/waiting/confirmed status rather than hiding the symbol.
- VCP, Pullback, trade planning, and live entry alerts are in `analysis/minervini/`.
- The EPS provider now retrieves only quarterly EPS and actual earnings-release dates; revenue and analyst-estimate tables are not qualification inputs.

### Weinstein

- Independent Stage 1–4 weekly classifier based on completed weekly bars and the 30-week SMA.
- Stage 1: prior decline, sideways base, and flattening 30-week average; volume drying is diagnostic, not a mandatory gate.
- Stage 2: price above a rising 30-week average and positive 13-week trend; breakout/volume evidence is supporting context for an established advance.
- Stage 3: prior advance followed by a topping/sideways range and flattening 30-week average.
- Stage 4: price below a declining 30-week average, negative 13-week trend, and supporting lower-high/lower-low or support-break evidence.
- The 30-week structure is the source concept. Exact slope, lookback, base-width, score and threshold values are implementation heuristics and are labelled as such.
- Stage scores expose their condition weights and maximum score; each stage's weights sum to 100.

## Shared market regime

- Shared S&P 500 state appears on both cards: BULLISH, SIDEWAYS, BEARISH, or UNKNOWN.
- BULLISH uses price above rising 50/200-day SMAs and at most two active distribution days.
- BEARISH uses price below both averages or at least five active distribution days.
- SIDEWAYS is neutral, not bearish.
- Distribution days require at least a 0.2% decline on higher volume and expire after a 5% rally from the distribution close or 25 sessions.
- Stale index data returns UNKNOWN; it must not preserve an old bullish/bearish label.
- Market state and breadth are contextual only; they do not qualify or remove individual stocks.
- A simplistic one-day rise is not mislabeled as a follow-through day.

## Corrected implementation risks

1. Removed the old `weinstein_gate_passed` field/variable, which had been used as a confusing cross-strategy switch for Minervini live monitoring.
2. Strategy switching now rebuilds every visible symbol's monitor, clears stale strategy snapshots and dismissals, and returns a DATA_ERROR card instead of retaining a previous strategy result when history is missing.
3. In-flight live callbacks from a different selected strategy are rejected before they can overwrite the current card.
4. EPS-only qualification no longer depends on revenue rows; obsolete sales/revenue fundamentals evaluation was removed.
5. Yahoo quarterly fundamentals retrieval now fetches only the EPS row and actual release-date mapping, avoiding unused revenue/analyst/annual-statement requests.
6. Stale market-index data is explicitly UNKNOWN.
7. Distribution-day calculations now use a decline threshold and 5% rally expiry rather than counting every lower close on higher volume.
8. Removed the misleading one-day follow-through-day flag because it did not track the required rally-attempt context.
9. Corrected Weinstein Stage 1 score weights after volume drying-up was made diagnostic-only; score weights now total 100.
10. Removed stale UI and prompt wording that described EPS plus sales or suggested Weinstein Stage 2 opens Minervini Trend Template.

## Data and live-monitoring boundaries

- Yahoo Finance remains the historical OHLCV and reported-EPS source.
- Longbridge remains the live quote source and does not place orders.
- Shared OHLCV validation, exchange-session handling, and the market regime remain outside both strategy packages.
- VCP and Pullback are automated screening approximations of chart patterns; numeric thresholds are explicit project heuristics and do not replace visual review.
- No live external Yahoo or Longbridge smoke test is claimed by a passing CI run.

## Verification status

GitHub Actions completed successfully on the reorganization branch:

- Python compilation: passed.
- Ruff static checks: passed.
- Dashboard JavaScript syntax check: passed.
- Regression suite: **129 tests passed**.

The CI run validates the checked-in code and regression tests. It does not prove live Yahoo authentication, Longbridge account entitlements, WebSocket delivery in a production session, or historical backtest performance. No live external smoke test or backtest is claimed.
