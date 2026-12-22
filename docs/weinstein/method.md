# Weinstein Stage Analysis — implementation specification

## Purpose and routing

This module diagnoses the current Weinstein market stage for every analyzed
stock. It reports Stage 1, Stage 2, Stage 3, Stage 4, or an explicitly
unconfirmed/transition state. A stock card remains visible regardless of
the diagnosis.

Weinstein is selected as an independent strategy in the dashboard. Its output is the weekly Stage 1–4 diagnosis and supporting evidence only. It does not gate or invoke the separate Minervini Trend Template, EPS, VCP or Pullback pipeline.

## Source principles

The primary reference is Stan Weinstein, Secrets for Profiting in Bull and
Bear Markets, especially the Stage Analysis chapter and later sections on
breakout volume and resistance.

- Stage 1 — Basing area: follows a decline; price action becomes sideways;
  the 30-week moving average loses its downward slope and flattens. Volume
  during the base can be erratic. A particular drying-up pattern is not a
  mandatory Stage 1 rule.
- Stage 2 — Advancing stage: price breaks above the base/resistance and
  the 30-week moving average; the average turns upward; breakout demand is
  confirmed by meaningful volume. During an established Stage 2 advance,
  pullbacks and consolidations are normal. A new breakout/volume spike is
  therefore not required to be repeated every week.
- Stage 3 — Top area: an advance loses momentum and moves sideways;
  the 30-week average flattens; price begins moving above and below it.
  Trading is often heavier and price action sharper/choppier as distribution
  develops.
- Stage 4 — Declining stage: price breaks down from the topping/support
  area and trades below a declining 30-week average; lower highs/lows and
  negative price structure support the diagnosis.

- Mansfield relative strength versus the market benchmark is supporting context only. It does not replace the 30-week stage structure and does not add an eighth Minervini Trend Template rule.

## Source rules versus implementation heuristics

Weinstein describes chart structures, not a complete set of universal
machine-readable cutoffs. Accordingly:

- The weekly chart and 30-week moving average are core source concepts.
- Breakout above resistance and meaningful breakout-volume expansion are
  source concepts.
- Exact percentages for a flat/rising/falling slope, base width, prior
  advance/decline, lookback lengths, score weights, and score thresholds
  are project screening heuristics. They are not represented as numbers
  prescribed by Weinstein.
- The score is a transparent rule-fit score, not a probability or a
  statistical confidence estimate.
- Relative strength, volume comparisons, higher highs/lows, support breaks,
  price/average crossings, and volatility are supporting diagnostics unless
  explicitly identified as a condition in the detector.

## Data integrity

- Input is daily OHLCV; it is aggregated to weekly bars ending Friday.
- A partial current week is excluded.
- The final weekly bar is accepted only when the final scheduled NYSE
  session for that week is present, accounting for shortened holiday weeks.
- A current-date daily bar is not assumed complete during PRE/REGULAR trading
  or when session state is unknown before the regular close.
- Invalid daily OHLCV is rejected by the shared validator rather than silently
  discarded.
- A stale-cache fallback may remain visible for monitoring with a freshness
  warning, but it cannot create a new confirmed VCP/Pullback daily signal until
  the historical feed refreshes.

## Classification and qualification semantics

- Each of the four detectors reports its own conditions, metrics, and
  heuristic score.
- One unique confirmed stage produces CONFIRMED when the available stage evidence
  is sufficient to distinguish it from adjacent stages.
- If Stage 1 or Stage 3 lacks the weekly history needed for its detector and a
  rising Stage 2 30-week average is still inside the configured 3.5% flat-zone
  threshold shared by those stages, Stage 2 remains PROVISIONAL rather than
  being overstated as a confirmed Weinstein stage.
- Multiple confirmed stage detectors produce CONFLICTED; the stage is not treated as uniquely confirmed.
- A best-fit stage with unmet required conditions is
  PROVISIONAL; it is display-only.
- Insufficient/invalid weekly data produces UNAVAILABLE.
- stage2_confirmed is true only when stage == STAGE_2 and
  is_confirmed == true. This field describes Weinstein classification only; it is
  never a Minervini prerequisite.

## References

- Stan Weinstein, Secrets for Profiting in Bull and Bear Markets.
- Stage-analysis handout summarizing the four stages and 30-week MA:
  https://bullsystems.com/usergroupfiles/BullChartAuthoStrategyWeinsteinHANDOUTS.pdf
- Leavitt Brothers overview of the four stages:
  https://blog.leavittbrothers.com/?p=15403
- Havilah Research: source rules, 30-week MA, breakout and volume:
  https://havilahresearch.com/en/courses/overseas-stocks/328/

This document distinguishes source concepts from the project's engineering
choices. It is not a claim that heuristic thresholds reproduce every
qualitative judgment made by Weinstein from a chart.
