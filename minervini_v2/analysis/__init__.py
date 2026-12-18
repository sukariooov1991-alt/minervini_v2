"""Ordered Minervini/Weinstein analysis package.

The qualification path is Weinstein -> Trend Template -> SEPA fundamentals
-> VCP or Pullback -> entry/risk plan. Accumulation and market regime remain
supporting diagnostics, not hidden qualification gates.
"""

# 1. Weinstein four-stage market classification.
from .weinstein import (
    analyze_weinstein_stages,
    detect_weinstein_stage1,
    detect_weinstein_stage2,
    detect_weinstein_stage3,
    detect_weinstein_stage4,
)

# 2. Minervini Trend Template (the project's seven-rule version; no RS rule).
from .trend_template import (
    TrendTemplateConfig,
    DEFAULT_CONFIG,
    analyze_trend_template,
    check_trend_template,
)

# 3. SEPA reported fundamentals.
from .fundamentals import evaluate_fundamentals

# Supporting accumulation evidence; diagnostic only.
from .accumulation import analyze_institutional_accumulation

# 4. Independent setup paths: either VCP or Pullback may qualify.
from .vcp import analyze_vcp, vcp_path_passed
from .pullback import detect_pullback, pullback_path_passed

# 5. Entry, stop, ATR, risk, and live alert calculations.
from .trade_plan import generate_trade_plan
from .entry_alerts import calculate_entry_alert, LiveEntryAlertMonitor

# Market regime context is informational, not an upstream gate.
from .market_filter import count_distribution_days, check_market_regime

# The pipeline orchestrates the sequence above.
from .pipeline import evaluate_stock, create_live_monitor


__all__ = [
    "analyze_weinstein_stages",
    "detect_weinstein_stage1",
    "detect_weinstein_stage2",
    "detect_weinstein_stage3",
    "detect_weinstein_stage4",
    "TrendTemplateConfig",
    "DEFAULT_CONFIG",
    "analyze_trend_template",
    "check_trend_template",
    "evaluate_fundamentals",
    "analyze_institutional_accumulation",
    "analyze_vcp",
    "vcp_path_passed",
    "detect_pullback",
    "pullback_path_passed",
    "generate_trade_plan",
    "calculate_entry_alert",
    "LiveEntryAlertMonitor",
    "count_distribution_days",
    "check_market_regime",
    "evaluate_stock",
    "create_live_monitor",
]
