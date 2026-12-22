"""Shared strategy orchestration and market context.

Strategy-specific calculations live in the independent minervini and
weinstein subpackages. Market context, OHLCV validation and pipeline
orchestration are shared.
"""
from .weinstein import (
    analyze_weinstein_stages, detect_weinstein_stage1, detect_weinstein_stage2,
    detect_weinstein_stage3, detect_weinstein_stage4,
)
from .minervini import (
    TrendTemplateConfig, DEFAULT_CONFIG, analyze_trend_template,
    check_trend_template, evaluate_eps_growth, analyze_vcp, vcp_path_passed,
    detect_pullback, pullback_path_passed, generate_trade_plan,
    calculate_entry_alert, LiveEntryAlertMonitor,
)
from .market_filter import count_distribution_days, check_market_regime
from .pipeline import evaluate_stock, create_live_monitor

__all__ = [
    "analyze_weinstein_stages", "detect_weinstein_stage1",
    "detect_weinstein_stage2", "detect_weinstein_stage3",
    "detect_weinstein_stage4", "TrendTemplateConfig", "DEFAULT_CONFIG",
    "analyze_trend_template", "check_trend_template", "evaluate_eps_growth",
    "analyze_vcp", "vcp_path_passed", "detect_pullback",
    "pullback_path_passed", "generate_trade_plan", "calculate_entry_alert",
    "LiveEntryAlertMonitor", "count_distribution_days", "check_market_regime",
    "evaluate_stock", "create_live_monitor",
]
