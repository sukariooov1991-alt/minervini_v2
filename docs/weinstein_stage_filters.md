# Weinstein Stage 1–4 analysis and qualification gate

The Minervini V2 scanner now calculates Weinstein-style weekly stage diagnostics from completed daily OHLCV candles aggregated into weekly bars.

## Integration contract

- The four Weinstein detectors always report independently so the card can show all four stage assessments and the current classification.
- If exactly one stage is confirmed, that stage is the confirmed classification. If weekly evidence is available but no unique stage is confirmed, the classifier reports the closest stage as PROVISIONAL; a provisional label is diagnostic only and never opens a qualification gate.
- Only a confirmed Weinstein Stage 2 passes the first qualification gate and advances the stock to Minervini Trend Template.
- A confirmed Stage 1, 3 or 4, a provisional classification, or insufficient data does not advance to Trend Template.
- Every detector result, score, condition and metric is retained and displayed on the stock card.
- Failure of the Weinstein gate never removes the card or disables its diagnostic display.
- The weekly 30-week simple moving average is the common trend reference.
- A Stage 1, 3 or 4 classification is a successful stage diagnosis, not a failed Weinstein calculation. It simply does not qualify for the Stage 2-only Trend Template gate.
- An incomplete current week is excluded. During a regular session, a partial current week is excluded while a fully completed prior week is retained.
- Detector scores are screening scores, not probabilities.

## Stage definitions

| Stage | Interpretation | Core confirmation |
|---|---|---|
| Stage 1 | Accumulation / basing | Prior decline, sideways base, prior declining 30-week average, and a flattening 30-week average |
| Stage 2 | Advancing trend | Price above a rising 30-week average and positive 13-week price trend |
| Stage 3 | Distribution / topping | Prior advance followed by a sideways/topping range and flattening 30-week average |
| Stage 4 | Declining trend | Price below a declining 30-week average and negative 13-week price trend |

Breakout, volume, and price-structure checks are retained as additional diagnostic evidence. Stage 2 now explicitly reports whether the recent four-week high and low ranges both exceed the preceding four-week ranges, reflecting Weinstein's higher-high/higher-low description; this is supporting evidence, not a fabricated strict universal threshold. Their configured numeric cut-offs are project screening proxies; they are not universal numeric rules attributed to Stan Weinstein.

## Data requirements

- Stage 1 requires a longer weekly history to measure the pre-base decline and the 30-week average before the base.
- Stages 2 and 4 require at least 43 completed weekly bars by default.
- Stage 3 requires two 26-week windows by default.
- Insufficient history produces an explicit unavailable detector result. It does not prevent the other detectors from running or the stock card appearing.

## API

`analyze_weinstein_stages(daily_data, market_session=None, benchmark_data=None)` returns `stage`, `label`, `is_confirmed`, `classification_status` (CONFIRMED / PROVISIONAL / UNAVAILABLE), `completed_weekly_bars`, `as_of_week`, `stage_results`, and `qualification_role="qualification_gate"`. A provisional stage is the closest diagnostic classification only. Only a confirmed `STAGE_2` advances.

Each entry in `stage_results` contains `available`, `is_stage`, `score`, `threshold`, `conditions`, `metrics`, and `reason`. When a market benchmark is supplied, the current Mansfield relative-strength reading is also exposed as supporting diagnostic context; it is not a Weinstein gate and is not part of Minervini's seven Trend Template conditions.
