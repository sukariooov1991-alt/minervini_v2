# Strategy-to-code map

The dashboard exposes two independent selectable strategies. Minervini V2 remains the authoritative base for its existing Trend Template, VCP, Pullback, card visibility and entry-monitor behavior. Stock Stage System 1.4.0 is used only as a source for selected additions (especially Weinstein Stage 1–4 and EPS data handling), not as a replacement for the V2 setup engine. Changing the selection triggers a new backend analysis for every currently displayed symbol; results, card snapshots, dismissals and monitor state are scoped to the selected strategy.

## Minervini

1. Trend Template: the project's seven mandatory conditions only. Relative Strength is deliberately excluded.
2. Fundamentals: quarterly EPS growth must be supported by quarterly sales/revenue growth, and annual reported EPS growth must be positive. Sequential EPS/sales acceleration, annual revenue growth, margin direction, cash-flow support and Code 33 are exposed as supporting diagnostics. Numeric cutoffs are identified as project heuristics, not quoted as universal Minervini rules.
3. VCP and Pullback are the existing V2 setup paths and remain independent. Either confirmed path is sufficient. The V2 five-condition Pullback filter is preserved; the Stock Stage 1.4 prior-breakout pivot-retest helper is not substituted for it.
4. Entry/stop/target previews are calculated only for a confirmed setup and a valid plan. Longbridge updates quotes and recalculates price-dependent entry models; it does not submit orders.

## Weinstein

The selected Weinstein strategy runs only the weekly Stage 1–4 classifier based on completed weekly bars and the 30-week moving average. It does not run Minervini Trend Template, EPS qualification, VCP or Pullback. Every stage diagnosis remains visible, including confirmed, provisional, conflicted and unavailable results. Numeric stage thresholds and score weights are transparent project heuristics, not numbers quoted as fixed rules from Weinstein.

## Shared market context

Both strategies display the same general-market state based on S&P 500 daily history:

- **BULLISH** — price above the 50- and 200-day averages, both averages rising, and no more than two active distribution days.
- **BEARISH** — price below both averages, or at least five active distribution days.
- **SIDEWAYS** — neither bullish nor bearish rule is met; this is neutral, not a bearish warning.
- **UNKNOWN** — insufficient, invalid or stale market data.

A distribution day requires at least a 0.2% index decline on higher volume. It expires after a 5% rally from its close or after 25 sessions. Breadth is supporting context only. Market state is contextual and warning-only; it does not silently qualify or disqualify a stock.

## Card visibility

A stock card remains visible when Trend Template, EPS, VCP or Pullback fails. Failed, waiting, provisional, unavailable and confirmed checks are shown as statuses on the selected strategy's card; a failed setup filter does not silently remove the symbol.

## Explicit exclusions

- Institutional Accumulation diagnostic and its separate module/card are removed.
- No Minervini relative-strength ranking condition.
- Revenue/sales growth is included as supporting evidence and a qualification check alongside EPS; it is not omitted.
- No cross-strategy gating or stale result reuse when the selector changes.
- No automated orders; Longbridge remains a quote/monitoring layer.

## Key code paths

- Shared strategy pipeline: `minervini_v2/analysis/pipeline.py`
- Minervini modules: `minervini_v2/analysis/minervini/`
- Weinstein modules: `minervini_v2/analysis/weinstein/`
- Shared market regime: `minervini_v2/analysis/market_filter.py`
- Shared OHLCV validation: `minervini_v2/analysis/ohlcv_validation.py`
- Data and quotes: `minervini_v2/data/`
- Strategy selection and cards: `minervini_v2/scanner.py`, `minervini_v2/server.py`, `minervini_v2/web/index.html`
- Tests: `tests/minervini/`, `tests/weinstein/`, `tests/shared/`
