# Minervini V2 — stock analysis scanner

A Python stock-analysis dashboard with two independent strategy selections:

- **Minervini:** seven Trend Template conditions, quarterly EPS growth, and either VCP or Pullback.
- **Weinstein:** independent weekly Stage 1–4 classification using the 30-week simple moving average.

Both cards show the shared S&P 500 general-market regime (bullish, sideways, bearish, or unknown). Market regime is informational and does not gate stock qualification.

Yahoo Finance supplies historical candles and reported quarterly EPS. Longbridge supplies live quotes and price monitoring. The application does not submit orders or execute trades.

See [Project structure](docs/project_structure.md), [Strategy mapping](docs/strategy_mapping.md), [Audit report](docs/audit_report.md), [Minervini method](docs/minervini/method.md), and [Weinstein method](docs/weinstein/method.md).
