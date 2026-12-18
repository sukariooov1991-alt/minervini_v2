"""
Minervini SEPA Analysis Package
"""

from .stage2 import (
    Stage2Config, DEFAULT_CONFIG, analyze_stage2, check_stage2,
)

from .stage1 import (
    find_prior_stage1_base,
    analyze_institutional_accumulation,
    evaluate_stage1_accumulation,
)

from .vcp import (
    analyze_vcp,
    vcp_path_passed,
)

from .pullback import (
    detect_pullback,
    pullback_path_passed,
)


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

from .trade_plan import generate_trade_plan

from .weinstein import (
    analyze_weinstein_stages,
    detect_weinstein_stage1,
    detect_weinstein_stage2,
    detect_weinstein_stage3,
    detect_weinstein_stage4,
)


__all__ = [
    "find_prior_stage1_base",
    "analyze_institutional_accumulation",
    "evaluate_stage1_accumulation",
    "Stage2Config",
    "DEFAULT_CONFIG",
    "analyze_stage2",
    "check_stage2",
    "analyze_vcp",
    "vcp_path_passed",
    "detect_pullback",
    "pullback_path_passed",
    "count_distribution_days",
    "check_market_regime",
    "calculate_entry_alert",
    "LiveEntryAlertMonitor",
    "evaluate_stock",
    "create_live_monitor",
    "generate_trade_plan",
    "analyze_weinstein_stages",
    "detect_weinstein_stage1",
    "detect_weinstein_stage2",
    "detect_weinstein_stage3",
    "detect_weinstein_stage4",
]
