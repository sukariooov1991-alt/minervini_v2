# Minervini strategy — implementation and source mapping

This directory documents the Minervini path only. It is independent of Weinstein.

## 1. Trend Template: seven mandatory conditions

The project uses the seven-condition subset explicitly selected for this scanner. The original eight-rule template's relative-strength condition is intentionally excluded.

1. Latest price is above the 150-day and 200-day simple moving averages.
2. The 150-day SMA is above the 200-day SMA.
3. The 200-day SMA is rising versus its value 21 trading sessions earlier.
4. The 50-day SMA is above both the 150-day and 200-day SMAs.
5. Latest price is above the 50-day SMA.
6. Latest price is at least 30% above the lowest low in the latest 252 sessions.
7. Latest price is within 25% of the highest high in the latest 252 sessions.

All seven must pass. Weekly higher-high/higher-low structure, weekly volume evidence, the 100-session preferred MA200 slope, and the weighted overall score are supporting diagnostics only. They do not add an eighth gate and do not replace a failed condition.

The live monitor recalculates price-dependent conditions from each Longbridge quote. It preserves the regular-session 52-week range and does not treat extended-hours highs/lows as regular-session extremes.

## 2. Fundamentals: earnings supported by sales

The Minervini fundamental review is not an EPS-only screen. The book's fundamentals discussion asks for strong quarterly EPS growth supported by strong quarterly sales/revenue growth, looks for acceleration over roughly one to two years, asks that strong quarterly performance translate into strong annual EPS, and evaluates expanding profit margins and earnings quality.

The scanner therefore separates mandatory qualification checks from supporting diagnostics:

**Qualification checks**
- Latest reported quarterly EPS growth versus the same fiscal quarter one year earlier; the default 20% floor is a project setting, not a universal Minervini rule.
- Latest quarterly revenue/sales growth versus the same fiscal quarter one year earlier. Revenue growth must be positive by default; the source emphasizes strong growth but does not define a universal minimum percentage.
- Positive annual EPS growth, comparing the latest four reported quarters with the preceding four.

**Supporting evidence (displayed, not silently converted into extra gates)**
- Sequential acceleration in quarterly EPS and revenue growth.
- Annual TTM revenue growth.
- Gross, operating and net profit-margin direction.
- Cash-flow support for net income when Yahoo supplies comparable operating-cash-flow data.
- A Code 33 diagnostic when EPS, sales and margins show multi-quarter acceleration.

The evaluator requires at least five valid quarterly observations for the latest YoY comparison and at least two reported annual statements for annual EPS/revenue growth. Yahoo commonly exposes fewer quarterly periods than the one-to-two-year review window; the implementation therefore fetches annual statements separately instead of inventing missing quarterly or TTM figures. It fails closed when reported revenue, sufficient history, or the actual latest report date is unavailable. It does not infer missing values or treat absent data as a pass. Yahoo's quarterly statement is the source for reported EPS, revenue and available profit lines. The actual release-date mapping remains separate from fiscal period-end dates.

All numeric cutoffs and the use of TTM as an operational annual comparison are explicit implementation choices. The book describes the desired growth characteristics and quality checks; it does not prescribe the scanner's exact universal thresholds.

## 3. VCP path

VCP is an independent setup path after the seven Trend Template conditions and EPS gate pass.

The automated detector:
- finds confirmed swing highs/lows using two bars on either side;
- constructs two to six recent contractions with strictly decreasing depths;
- applies configured total-base and final-contraction depth limits;
- checks that final-contraction average volume is below both the first contraction's average and the prior 50-bar volume average;
- requires price above SMA50; and
- confirms the breakout only when price closes above the pivot with the configured volume multiple (default 1.5x the prior 50-bar average) and the daily session is eligible.

The contraction count, 35% total-depth cap, 10% final-depth cap, and 1.5x breakout-volume threshold are transparent screening heuristics. They are not fixed numeric rules from the book. The detector is not a substitute for visual chart review of every VCP.

## 4. Pullback path

Pullback is a separate alternative to VCP. Its five configured reference conditions are:

1. A 3%-12% pullback from the highest high in the prior 20 completed bars to the current low.
2. The current low tests EMA21 or SMA50 within 2%, while the close holds at or above 99% of SMA50.
3. Average volume of the prior three bars is below 85% of the prior 50-bar average.
4. Current close is above current open and the previous bar's high.
5. Current volume is above 1.4x the prior 50-bar average.

The first three conditions describe an active pullback. All five are required for a confirmed resume signal. The numeric limits are configured screening rules, not universal numbers attributed to the author. This five-condition resume filter is distinct from the prior-breakout retest pattern in the reference package's general entry-setup utility; it remains the project's selected Pullback filter and is tested independently.

## 5. Qualification and setup logic

Minervini qualification is:

`Trend Template 7/7 AND EPS growth passed AND (VCP confirmed OR Pullback confirmed)`

VCP and Pullback do not require each other. A confirmed setup remains a setup even if a separate trade-plan calculation is invalid; invalid trade levels must not erase the technical setup diagnosis.

## 6. Shared market context

The S&P 500 market regime is displayed on both strategy cards. It is contextual and warning-only; it never silently removes or qualifies an individual stock.

- Bullish: price above the 50-day and 200-day SMAs, both averages rising, and no more than two active distribution days.
- Bearish: price below both averages or at least five active distribution days.
- Sideways: neither bullish nor bearish; it is neutral, not a bearish warning.
- A distribution day requires at least a 0.2% decline on higher volume. It expires after a 5% rally from its close or after 25 sessions.
- Stale or invalid index data must display UNKNOWN rather than a stale bullish/bearish label.
- Breadth is supporting context only; it is not a hidden qualification gate.
- The app does not label a one-day price/volume rise as a follow-through day without a documented rally-attempt context.

These market-regime cutoffs are explicit operational settings, not a substitute for a discretionary market-stage assessment.

## Explicit exclusions

- No eighth relative-strength condition in Minervini Trend Template.
- No Institutional Accumulation module or qualification field.
- EPS-only qualification is not used; quarterly sales/revenue growth supports EPS growth.
- No Weinstein Stage gate in Minervini mode.
- No automated buy/sell orders.
