# Project structure

The codebase is organized by responsibility. Strategy-specific calculations are kept separate; shared services remain outside both strategy folders.

```text
minervini_v2/
  analysis/
    minervini/
      trend_template.py
      fundamentals.py
      vcp.py
      pullback.py
      trade_plan.py
      entry_alerts.py
    weinstein/
      _core.py
      classifier.py
      stage1.py
      stage2.py
      stage3.py
      stage4.py
    market_filter.py
    ohlcv_validation.py
    pipeline.py
  data/
    data_provider.py
    yahoo_provider.py
    candle_store.py
    longbridge_provider.py
    market_time.py
  ai/
    gemini_auditor.py
    telegram_notifier.py
  web/
    index.html
  scanner.py
  server.py

docs/
  minervini/
    method.md
  weinstein/
    method.md
    stage_filters.md
  strategy_mapping.md
  project_structure.md
  audit_report.md

tests/
  minervini/
  weinstein/
  shared/
```

## Responsibility boundaries

- `analysis/minervini/`: seven-rule Trend Template, reported quarterly EPS-only qualification, VCP, Pullback, trade planning, and Minervini entry monitoring.
- `analysis/weinstein/`: weekly Stage 1–4 diagnosis and its classifier.
- `analysis/pipeline.py`: dispatches one selected strategy; it does not make one strategy a gate for the other.
- `analysis/market_filter.py`: shared S&P 500 market regime shown on both cards.
- `analysis/ohlcv_validation.py`: shared strict daily OHLCV validation.
- `data/`: Yahoo historical/EPS data, persistent candles, exchange calendar, and Longbridge live quotes.
- `ai/`: optional Gemini audit and Telegram notifications.
- `scanner.py` / `server.py`: shared orchestration, API, persistence, and live lifecycle.
- `web/`: strategy selector and strategy-specific card sections.
- `tests/minervini/`, `tests/weinstein/`, and `tests/shared/`: tests grouped by the same responsibility boundary.

Institutional Accumulation is not part of the package. Shared market regime is not a strategy gate.
