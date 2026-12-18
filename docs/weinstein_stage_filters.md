# Weinstein Stage 1–4 diagnostics

The Minervini V2 scanner now calculates Weinstein-style weekly stage diagnostics from completed daily OHLCV candles aggregated into weekly bars.

## Integration contract

- The four Weinstein detectors are independent filters.
- Every detector result, score, condition and metric is retained in the stock result.
- Weinstein results are displayed on the stock card even when a stage is not confirmed.
- Weinstein never gates Minervini Stage 2, VCP, Pullback, trade-plan calculation, card visibility or Longbridge monitoring.
- The weekly 30-week simple moving average is the common trend reference.
- An incomplete current week is excluded. During a regular session, a partial current week is excluded while a fully completed prior week is retained.
- Detector scores are screening scores, not probabilities.

## Stage definitions

| Stage | Interpretation | Core confirmation |
|---|---|---|
| Stage 1 | Accumulation / basing | Prior decline, sideways base, prior declining 30-week average, and a flattening 30-week average |
| Stage 2 | Advancing trend | Price above a rising 30-week average and positive 13-week price trend |
| Stage 3 | Distribution / topping | Prior advance followed by a sideways/topping range and flattening 30-week average |
| Stage 4 | Declining trend | Price below a declining 30-week average and negative 13-week price trend |

Breakout, volume, support and price-structure checks are retained as additional diagnostic evidence. Their configured numeric cut-offs are project screening proxies; they are not universal numeric rules attributed to Stan Weinstein.

## Data requirements

- Stage 1 requires a longer weekly history to measure the pre-base decline and the 30-week average before the base.
- Stages 2 and 4 require at least 43 completed weekly bars by default.
- Stage 3 requires two 26-week windows by default.
- Insufficient history produces an explicit unavailable detector result. It does not prevent the other detectors from running or the stock card appearing.

## API

`analyze_weinstein_stages(daily_data, market_session=None)` returns `stage`, `label`, `is_confirmed`, `completed_weekly_bars`, `as_of_week`, `stage_results`, and `qualification_role="diagnostic_only"`.

Each entry in `stage_results` contains `available`, `is_stage`, `score`, `threshold`, `conditions`, `metrics`, and `reason`.
