# Weinstein Stage 1–4 independent strategy

The Minervini V2 scanner now calculates Weinstein-style weekly stage diagnostics from completed daily OHLCV candles aggregated into weekly bars.

## Integration contract

- The four Weinstein detectors always report independently so the card can show all four stage assessments and the current classification.
- If exactly one stage is confirmed, that stage is the confirmed classification. If weekly evidence is available but no unique stage is confirmed, the classifier reports the closest stage as PROVISIONAL; a provisional label remains diagnostic and is not promoted to CONFIRMED.
- Weinstein selection reports the confirmed/provisional Stage 1–4 diagnosis only; it does not invoke Minervini filters.
- A confirmed Stage 1, 2, 3 or 4 is a valid Weinstein diagnosis. Provisional or unavailable data remains explicitly labelled. No Weinstein stage gates Minervini.
- Every detector result, score, condition and metric is retained and displayed on the stock card.
- No Weinstein diagnosis removes a card or disables its diagnostic display.
- The weekly 30-week simple moving average is the common trend reference.
- Every stage is a strategy outcome, not a failure to run a different strategy.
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

`analyze_weinstein_stages(daily_data, market_session=None, benchmark_data=None)` returns `stage`, `label`, `is_confirmed`, `classification_status` (CONFIRMED / PROVISIONAL / UNAVAILABLE), `completed_weekly_bars`, `as_of_week`, `stage_results`, and `qualification_role="strategy_diagnosis"`. A provisional stage is the closest diagnostic classification only. The classifier is used only for the Weinstein selection; no Minervini gate is implied.

Each entry in `stage_results` contains `available`, `is_stage`, `score`, `threshold`, `conditions`, `metrics`, and `reason`. When a market benchmark is supplied, the current Mansfield relative-strength reading is also exposed as supporting diagnostic context; it is not a Weinstein gate and is not part of Minervini's seven Trend Template conditions.
