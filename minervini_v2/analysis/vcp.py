"""
Automatic VCP scanner based on Mark Minervini's VCP concepts.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from statistics import mean
from typing import Any, Dict, List, Sequence
import math


VERSION = "2.0.2"


@dataclass
class Bar:
    date: Any
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Swing:
    index: int
    kind: str
    price: float
    date: Any


def _number(value: Any, name: str, row_index: int) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Row {row_index}: {name} must be numeric") from None

    if not math.isfinite(result):
        raise ValueError(f"Row {row_index}: {name} must be finite")

    return result


def _load_bars(data: Any) -> List[Bar]:
    if (
        hasattr(data, "index")
        and hasattr(data.index, "dtype")
        and str(data.index.dtype).startswith("datetime64")
    ):
        data = data.copy()
        data["date"] = data.index

    rows = (
        data.to_dict("records")
        if hasattr(data, "to_dict") and hasattr(data, "columns")
        else list(data)
    )

    if len(rows) < 10:
        raise ValueError("At least 10 chronological OHLCV bars are required")

    bars: List[Bar] = []

    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            if hasattr(row, "_asdict"):
                row = row._asdict()
            else:
                raise TypeError("Each OHLCV row must be dict-like")

        missing = [
            key
            for key in ("date", "open", "high", "low", "close", "volume")
            if key not in row
        ]

        if missing:
            raise ValueError(f"Row {i} missing: {', '.join(missing)}")

        o = _number(row["open"], "open", i)
        h = _number(row["high"], "high", i)
        l = _number(row["low"], "low", i)
        c = _number(row["close"], "close", i)
        v = _number(row["volume"], "volume", i)

        if min(o, h, l, c) <= 0 or v < 0:
            raise ValueError(
                f"Row {i}: prices must be positive and volume non-negative"
            )

        if h < max(o, c, l) or l > min(o, c, h):
            raise ValueError(f"Row {i}: invalid OHLC relationship")

        bars.append(Bar(row["date"], o, h, l, c, v))

    dates = [bar.date for bar in bars]

    try:
        if len(dates) != len(set(dates)):
            raise ValueError("Duplicate trading dates are not allowed")

        if any(
            bars[i].date > bars[i + 1].date
            for i in range(len(bars) - 1)
        ):
            raise ValueError("OHLCV rows must be sorted oldest to newest")
    except TypeError as exc:
        raise ValueError(
            "Dates must be comparable and consistently typed"
        ) from exc

    return bars


def _raw_pivots(
    bars: Sequence[Bar],
    left: int,
    right: int,
) -> List[Swing]:
    points: List[Swing] = []

    for i in range(left, len(bars) - right):
        before = list(range(i - left, i))
        after = list(range(i + 1, i + right + 1))

        is_high = all(bars[i].high >= bars[j].high for j in before + after)
        is_low = all(bars[i].low <= bars[j].low for j in before + after)

        strict_high = any(bars[i].high > bars[j].high for j in before + after)
        strict_low = any(bars[i].low < bars[j].low for j in before + after)

        if is_high and strict_high:
            points.append(Swing(i, "H", bars[i].high, bars[i].date))
        elif is_low and strict_low:
            points.append(Swing(i, "L", bars[i].low, bars[i].date))

    return points


def _alternating_swings(
    bars: Sequence[Bar],
    left: int,
    right: int,
) -> List[Swing]:
    raw = _raw_pivots(bars, left, right)
    result: List[Swing] = []

    for point in raw:
        if not result:
            result.append(point)
            continue

        previous = result[-1]

        if point.kind != previous.kind:
            result.append(point)
        elif point.kind == "H" and point.price > previous.price:
            result[-1] = point
        elif point.kind == "L" and point.price < previous.price:
            result[-1] = point

    return result


def _build_contractions(
    swings: Sequence[Swing],
    bars: Sequence[Bar],
    max_first_contraction_pct: float = 35.0,
) -> List[Dict[str, Any]]:
    contractions = []

    for i in range(len(swings) - 1):
        high, low = swings[i], swings[i + 1]

        if high.kind != "H" or low.kind != "L":
            continue

        if low.index <= high.index or high.price <= 0:
            continue

        depth = (high.price - low.price) / high.price * 100.0

        if depth <= 0 or depth > max_first_contraction_pct:
            continue

        volumes = [
            bar.volume
            for bar in bars[high.index:low.index + 1]
        ]

        contractions.append({
            "number": len(contractions) + 1,
            "high_index": high.index,
            "low_index": low.index,
            "high_date": high.date,
            "low_date": low.date,
            "high_price": high.price,
            "low_price": low.price,
            "depth_pct": depth,
            "average_volume": mean(volumes) if volumes else None,
            "lowest_volume": min(volumes) if volumes else None,
        })

    return contractions


def _volume_average(
    bars: Sequence[Bar],
    end_exclusive: int,
    window: int,
) -> float | None:
    start = max(0, end_exclusive - window)
    values = [bar.volume for bar in bars[start:end_exclusive]]
    return mean(values) if values else None


def analyze_vcp(
    data: Any,
    *,
    swing_window: int = 3,
    volume_average_window: int = 50,
    lookback_bars: int = 120,
    max_first_contraction_pct: float = 35.0,
    max_final_contraction_pct: float = 15.0,
) -> Dict[str, Any]:
    bars = _load_bars(data)
    if lookback_bars > 0 and len(bars) > lookback_bars:
        bars = bars[-lookback_bars:]
    n = len(bars)

    if swing_window < 1:
        raise ValueError("swing_window must be >= 1")

    if volume_average_window < 1:
        raise ValueError("volume_average_window must be >= 1")

    swings = _alternating_swings(bars, swing_window, swing_window)
    contractions = _build_contractions(
        swings,
        bars,
        max_first_contraction_pct=max_first_contraction_pct,
    )

    depth_checks = [
        contractions[i]["depth_pct"] < contractions[i - 1]["depth_pct"]
        for i in range(1, len(contractions))
    ]

    progressively_tighter = all(depth_checks) if depth_checks else None

    volume_checks = [
        contractions[i]["average_volume"] < contractions[i - 1]["average_volume"]
        for i in range(1, len(contractions))
        if contractions[i]["average_volume"] is not None
        and contractions[i - 1]["average_volume"] not in (None, 0)
    ]

    volume_generally_contracting = (
        all(volume_checks)
        if len(volume_checks) == max(0, len(contractions) - 1)
        and len(contractions) >= 2
        else None
    )

    last_contraction = contractions[-1] if contractions else None
    final_contraction_tight = bool(
        last_contraction is not None
        and last_contraction["depth_pct"] <= max_final_contraction_pct
    )

    pivot = None
    pivot_index = None
    pivot_date = None

    if last_contraction:
        right_side_start = last_contraction["low_index"] + 1
        prior_right_side = range(right_side_start, n - 1)
        if right_side_start < n - 1:
            candidate_index = max(
                prior_right_side,
                key=lambda index: bars[index].high,
            )
            candidate_high = bars[candidate_index].high
            if candidate_high <= last_contraction["high_price"]:
                pivot_index = candidate_index
                pivot = candidate_high
                pivot_date = bars[candidate_index].date
            else:
                pivot_index = last_contraction["high_index"]
                pivot = last_contraction["high_price"]
                pivot_date = last_contraction["high_date"]
        else:
            pivot_index = last_contraction["high_index"]
            pivot = last_contraction["high_price"]
            pivot_date = last_contraction["high_date"]

    breakout_reference = _volume_average(
        bars,
        n - 1,
        volume_average_window,
    )

    breakout_evaluated = (
        pivot is not None
        and pivot_index is not None
        and n - 1 > pivot_index
    )

    breakout_close_above = (
        bars[-1].close > pivot
        if breakout_evaluated
        else None
    )

    breakout_volume_expanding = (
        bars[-1].volume > breakout_reference
        if breakout_evaluated and breakout_reference not in (None, 0)
        else None
    )

    breakout_confirmed = bool(
        breakout_close_above
        and breakout_volume_expanding
    )

    count = len(contractions)

    final_contraction_volume = (
        last_contraction["average_volume"] if last_contraction else None
    )
    final_contraction_volume_dryup = bool(
        final_contraction_volume is not None
        and breakout_reference is not None
        and breakout_reference > 0
        and final_contraction_volume < breakout_reference
    )

    if breakout_confirmed and count >= 2 and progressively_tighter and final_contraction_tight:
        state = "VCP_BREAKOUT"
    elif (
        count >= 2
        and progressively_tighter
        and final_contraction_tight
        and pivot is not None
        and final_contraction_volume_dryup
    ):
        state = "VCP_READY"
    elif count >= 2 and progressively_tighter:
        state = "VCP_FORMING"
    elif count > 0:
        state = "POSSIBLE_VCP_REQUIRES_MORE_CONTRACTION"
    else:
        state = "NO_VCP_DETECTED"

    return {
        "version": VERSION,
        "pattern_state": state,
        "contraction_count": count,
        "swings": [asdict(swing) for swing in swings],
        "contractions": contractions,
        "price_contraction": {
            "successive_depths_decrease": progressively_tighter,
            "depth_decrease_checks": depth_checks,
            "final_contraction_tight": final_contraction_tight,
        },
        "volume_contraction": {
            "average_volume_decreases_each_contraction": (
                volume_generally_contracting
            ),
            "volume_decrease_checks": volume_checks,
            "final_contraction_average_volume": final_contraction_volume,
            "reference_50_bar_average_volume": breakout_reference,
            "final_contraction_below_50_bar_average": final_contraction_volume_dryup,
        },
        "pivot": {
            "price": pivot,
            "bar_index": pivot_index,
            "date": pivot_date,
        },
        "breakout": {
            "evaluated": breakout_evaluated,
            "close_above_pivot": breakout_close_above,
            "volume_expanding_vs_reference": breakout_volume_expanding,
            "confirmed": breakout_confirmed,
        },
    }


def vcp_path_passed(vcp_result: Dict[str, Any]) -> bool:
    return vcp_result["pattern_state"] in {
        "VCP_READY",
        "VCP_BREAKOUT",
    }
