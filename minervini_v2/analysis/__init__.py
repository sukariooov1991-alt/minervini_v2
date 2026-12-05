"""
Minervini SEPA Analysis Package
"""

from .trend_template import (
    check_trend_template,
    is_trend_template_passed,
)

from .stage1 import find_prior_stage1_base

from .vcp import (
    analyze_vcp,
    vcp_path_passed,
)

from .pullback import (
    detect_pullback,
    filter_pullbacks,
    pullback_path_passed,
)

from .market_breadth import calculate_market_breadth

from .market_filter import (
    count_distribution_days,
    check_market_regime,
)

from .entry_alerts import (
    calculate_entry_alert,
    LiveEntryAlertMonitor,
)

from .pipeline import (
    evaluate_stock,
    create_live_monitor,
)


__all__ = [
    "check_trend_template",
    "is_trend_template_passed",
    "find_prior_stage1_base",
    "analyze_vcp",
    "vcp_path_passed",
    "detect_pullback",
    "filter_pullbacks",
    "pullback_path_passed",
    "calculate_market_breadth",
    "count_distribution_days",
    "check_market_regime",
    "calculate_entry_alert",
    "LiveEntryAlertMonitor",
    "evaluate_stock",
    "create_live_monitor",
]
