# Minervini strategy-to-code audit map

This document records what the current application implements, what is an operational approximation, and what is intentionally excluded. It prevents project-specific thresholds from being presented as rules stated by Mark Minervini.

## Source references

- Stan Weinstein, *Secrets for Profiting in Bull and Bear Markets* (McGraw-Hill, 1988), the four-stage market model and 30-week moving-average framework.
- Mark Minervini, *Trade Like a Stock Market Wizard* (McGraw Hill, 2013). The publisher lists the SEPA method and the chapters on trading with the trend, fundamentals, chart analysis, and risk management: https://www.mheducation.com/highered/mhp/product/trade-like-stock-market-wizard-how-achieve-super-performance-stocks-any-market.html
- Mark Minervini, *Think & Trade Like a Champion* (Access Publishing Group, 2017). The author's books page: https://www.minervini.com/books. Its sections cover planning, risk-first trading, buying, position sizing, and selling.
- The Trend Template's 30%-above-low and 25%-below-high thresholds, and the one-month rising 200-day average, are part of the published Trend Template. The original template has an eighth relative-strength ranking criterion; that criterion is deliberately excluded from this application at the user's direction.

## Implemented technical qualification

Qualification is routed in this order: (1) classify the stock into Weinstein weekly Stage 1–4, reporting a provisional closest stage when evidence is available but inconclusive; (2) only a confirmed Stage 2 advances to the seven-condition Minervini Trend Template in minervini_v2/analysis/trend_template.py; (3) quarterly SEPA EPS/revenue growth; then (4) either VCP or Pullback. VCP/Pullback are marked NOT_REACHED until all preceding gates pass. Cards remain visible for every requested symbol, including confirmed Stage 1/3/4 diagnoses, provisional classifications, failed gates, and unavailable data.

1. Price above the 150-day and 200-day simple moving averages.
2. 150-day SMA above 200-day SMA.
3. 200-day SMA rising versus 21 trading sessions earlier (the minimum one-month test). A 100-session slope is also reported as preferred 4–5 month context, but is not a gate.
4. 50-day SMA above both 150-day and 200-day SMAs.
5. Price above the 50-day SMA.
6. Price at least 30% above the lowest low in the 252-session lookback.
7. Price no more than 25% below the highest high in the 252-session lookback.

All seven must pass. The relative-strength ranking is not calculated and is not a gate. Quarterly EPS and revenue growth is evaluated separately after the technical gates using reported financial statements; unavailable or stale reported data is explicitly marked unavailable and does not get fabricated. The weighted overall score is a project ranking aid only; its absolute-advance component measures price versus the stock's own 52-week low, not relative strength versus an index or other stocks.

Live calculations use the current quote in the moving averages. During regular trading, the current session's live high/low can update the 52-week range. Outside regular trading, the quote updates price-dependent tests and moving averages but does not contaminate regular-session 52-week extremes. If today's completed candle is already present in history, its close is replaced by the live quote rather than counting the session twice.

Weekly evidence retains a completed Friday or holiday-shortened week and excludes only an incomplete final weekly bucket.

## Context and setup diagnostics

| Area | Current code | Strategy/source status |
|---|---|---|
| Weinstein Stage 1–4 | analysis/weinstein/ | Four weekly-stage classifiers using the 30-week average. Only a uniquely confirmed Stage 2 advances to Minervini Trend Template. Breakout/transition volume evidence accepts either a single-week spike or the 2.0x four-week volume-buildup alternative, but is supporting evidence rather than a requirement for an already-established Stage 2. The core Stage 2 classification uses price above a rising simple 30-week average and a positive 13-week price trend. Weinstein also describes Mansfield's weighted 30-week chart variant; the implementation chooses the simple average because the book separately gives the explicit simple-average calculation (pages 13 and 313). The report also exposes a recent-versus-prior four-week higher-high/higher-low comparison as supporting evidence, rather than treating a single coarse range comparison as a universal hard rule. When the market index history is available, Mansfield relative strength versus that benchmark is also reported as diagnostic context only; sector-relative strength is not calculated because no sector benchmark is wired into the data pipeline. All four stage reports remain visible on every card, including non-Stage-2 and unavailable results. Numeric thresholds are screening conventions, not universal book rules. |
| SEPA fundamentals | analysis/fundamentals.py and data/yahoo_provider.py | The qualification gate uses reported quarterly diluted/basic EPS and revenue, compares the latest quarter with the same fiscal quarter one year earlier, and checks report freshness. Default 20% growth cut-offs are configurable screening defaults, not fixed Minervini rules. When the year-ago EPS base is negative but the latest EPS turns positive, growth is calculated against the absolute loss base and the gate requires at least 100% improvement, matching the book's turnaround caution. Acceleration is reported but not required by default. When Yahoo exposes enough data, trailing-four-quarter EPS/sales growth, three-year TTM EPS/sales CAGR when 16 quarters are available, gross/operating/net margins, margin changes, and recent positive EPS surprises are added as diagnostics only. Missing/ambiguous release dates cause an unavailable result rather than a fabricated pass. Yahoo analyst estimate trends/revisions are collected as optional diagnostics when available; they are not qualification gates because coverage can be inconsistent. Management guidance is not sourced. |
| Institutional accumulation clues | analysis/accumulation.py::analyze_institutional_accumulation | Diagnostic only. It reads price/volume behavior (up/down days and weeks, above-average volume, and subsequent selling pressure). It does not infer fund ownership and does not impose fund-count or ownership-percentage thresholds. |
| VCP | analysis/vcp.py | Implements the source's central pattern idea: 2–6 contractions, progressively smaller volatility, volume drying in the base, a pivot, and breakout demand. The operational defaults now require a final contraction no deeper than 10%, total base depth no greater than 35%, final-contraction average volume below the first contraction and the prior 50-bar average, and breakout volume at least 1.5x the prior 50-bar average. The 2-bar swing confirmation, 300-bar scan window, and these numeric limits are configurable detector approximations, not universal thresholds stated by Minervini. |
| Pullback | analysis/pullback.py | Separate project/user-defined five-condition reference filter. Its exact numeric tolerances are not presented as quotations or mandatory rules from Minervini's books. |
| Longbridge live quote layer | data/longbridge_provider.py and scanner.py | Quote-only monitoring; it does not submit orders. Sparse quote fields are merged, receive time determines the active session, the quote timestamp is retained as the latest-price timestamp, and cumulative volume/high/low are not allowed to move backwards except for an explicit revised-after-close event. |
| Market context | analysis/market_filter.py | Distribution-day and follow-through-day diagnostics are context only. They are not part of the seven-condition Trend Template gate and must not be represented as Minervini-specific mandatory filters. |
| Entry plan | analysis/trade_plan.py, analysis/entry_alerts.py | Produces an entry/stop/risk preview and recalculates it on live quote updates. The 2% stop buffer, 7% project risk cap, 5% buy-zone allowance, and 1.5/2.5/4 ATR target projections are application parameters, not universal numeric rules from the source. A failed trade-plan risk check does not erase a confirmed VCP/Pullback setup. |

## Risk and exit-management coverage

The books discuss risk-first planning, setting the initial stop before entry, keeping losses small (including an absolute 10% maximum suggestion), maintaining favorable win/loss ratios, moving a stop toward breakeven after a sufficiently favorable move, and using the 50-day average as a trailing stop in appropriate circumstances.

The current application calculates a technical stop preview, risk per share, reward/risk, and the 50-day average. It does **not** yet implement a full position-aware exit manager for an actual held position: it has no user-confirmed entry/quantity/portfolio position record, no persistent maximum-favorable-excursion tracking, and no complete violation-based sell workflow. ATR targets are projections, not the source's complete sell method. Do not describe this project as a complete automated implementation of every SEPA exit rule.

## Explicit exclusions and guardrails

- No relative-strength ranking or RS-line condition.
- No institutional fund-count or institutional-ownership percentage gate.
- Analyst estimate revisions/trends remain optional diagnostics rather than qualification gates; management guidance is not sourced.
- The legacy Minervini daily base classifier has been removed from the active pipeline; institutional demand/supply evidence remains diagnostic in analysis/accumulation.py.
- Weinstein Stage 1, Stage 3, and Stage 4 are successful stage classifications for diagnosis, not failed classification checks. They do not pass the Stage 2-only Trend Template gate. If the classifier cannot confirm one unique stage, it presents the closest stage as provisional without opening that gate.
- VCP and Pullback are independent setup paths after Weinstein Stage 2, the seven-condition Trend Template, and SEPA fundamentals; either path is sufficient.
- Do not add a threshold merely because it appears in a secondary screener or a third-party implementation. Distinguish source rules from application approximations.

## Code paths

- Qualification and orchestration: minervini_v2/analysis/weinstein/, minervini_v2/analysis/trend_template.py, minervini_v2/analysis/fundamentals.py, minervini_v2/analysis/pipeline.py
- Institutional accumulation diagnostics: minervini_v2/analysis/accumulation.py
- VCP and Pullback: minervini_v2/analysis/vcp.py, minervini_v2/analysis/pullback.py
- Trade plan and live recalculation: minervini_v2/analysis/trade_plan.py, minervini_v2/analysis/entry_alerts.py
- Daily OHLCV validation: minervini_v2/analysis/ohlcv_validation.py
- Yahoo history and cache: minervini_v2/data/yahoo_provider.py, minervini_v2/data/candle_store.py
- Longbridge live quotes: minervini_v2/data/longbridge_provider.py, minervini_v2/scanner.py
- API and dashboard: minervini_v2/server.py, minervini_v2/web/index.html
- Regression tests: tests/test_regressions.py, tests/test_weinstein_package_alignment.py, tests/test_ohlcv_validation.py, tests/test_pullback_regressions.py, tests/test_longbridge_sparse_quotes.py
