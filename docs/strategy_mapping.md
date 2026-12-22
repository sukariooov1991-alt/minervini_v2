# Strategy-to-code map

The dashboard exposes two independent selectable strategies. Changing the selection triggers a new backend analysis for every currently displayed symbol; results are tagged with the selected strategy and old strategy snapshots are not reused.

## Minervini

1. Trend Template: the project's seven conditions only. Relative Strength is deliberately excluded.
2. Quarterly EPS growth: the latest reported quarter is compared with the same fiscal quarter a year earlier. EPS is the only fundamentals qualification condition. Revenue, margins, estimates and other financial fields may remain diagnostics but do not gate this selection.
3. VCP and Pullback are independent setup paths. Either confirmed path is sufficient.
4. Entry/stop/target previews are calculated only for a confirmed setup and valid plan. Longbridge updates quotes and recalculates price-dependent entry models; it does not submit orders.

## Weinstein

The selected Weinstein strategy runs only the weekly Stage 1–4 classifier based on completed weekly bars and the 30-week moving average. It does not run Minervini Trend Template, EPS qualification, VCP or Pullback. Every stage diagnosis remains visible, including provisional and unavailable results.

## Shared market context

Both strategies display one shared general-market state based on the S&P 500 index history:

- BULLISH — price above 50- and 200-day averages, both averages rising, and no more than two distribution days in the configured 25-session window.
- BEARISH — price below both averages, or at least five distribution days.
- SIDEWAYS — neither bullish nor bearish rule is met.
- UNKNOWN — insufficient, invalid or stale market data.

Market state is contextual and warning-only. It does not silently qualify or disqualify a stock.

## Explicit exclusions

- Institutional accumulation diagnostic and its separate module/card are removed.
- No Minervini relative-strength ranking condition.
- No cross-strategy gating or stale result reuse when the selector changes.
- No automated orders; Longbridge remains a quote/monitoring layer.

## Key code paths

- Strategy pipeline: minervini_v2/analysis/pipeline.py
- Minervini Trend Template: minervini_v2/analysis/trend_template.py
- EPS growth: minervini_v2/analysis/fundamentals.py
- VCP / Pullback: minervini_v2/analysis/vcp.py, minervini_v2/analysis/pullback.py
- Weinstein Stage 1–4: minervini_v2/analysis/weinstein/
- Shared market state: minervini_v2/analysis/market_filter.py
- Strategy selection and cards: minervini_v2/scanner.py, minervini_v2/server.py, minervini_v2/web/index.html
- Longbridge quotes: minervini_v2/data/longbridge_provider.py
