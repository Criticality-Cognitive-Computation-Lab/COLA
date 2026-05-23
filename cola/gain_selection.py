"""Helpers for selecting near-critical gain-scan candidates."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

DEFAULT_LYAPUNOV_CRITICAL_TARGET = 0.0
DEFAULT_LYAPUNOV_CRITICAL_BAND = 0.05
DEFAULT_GAIN_SELECTION_TOP_K = 3


def _safe_float(value: Any, fallback: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return fallback
    return result if math.isfinite(result) else fallback


def select_gain_scan_candidate(
    rows: Sequence[Mapping[str, Any]],
    *,
    metric_key: str,
    higher_is_better: bool,
    lyapunov_key: str = 'lambda_pre',
    top_k: int = DEFAULT_GAIN_SELECTION_TOP_K,
    critical_target: float = DEFAULT_LYAPUNOV_CRITICAL_TARGET,
    critical_band: float = DEFAULT_LYAPUNOV_CRITICAL_BAND,
    tie_break_low_keys: Sequence[str] = (),
    tie_break_high_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """Select a top-k metric candidate, preferring near-critical Lyapunov points."""
    if not rows:
        raise ValueError('rows must contain at least one scan candidate.')

    top_k = max(1, int(top_k))
    critical_target = float(critical_target)
    critical_band = abs(float(critical_band))

    def sort_key(row: Mapping[str, Any]) -> tuple[float, ...]:
        metric_fallback = float('-inf') if higher_is_better else float('inf')
        metric_value = _safe_float(row.get(metric_key), metric_fallback)
        key_parts: list[float] = [-metric_value if higher_is_better else metric_value]
        for key in tie_break_low_keys:
            key_parts.append(_safe_float(row.get(key), float('inf')))
        for key in tie_break_high_keys:
            key_parts.append(-_safe_float(row.get(key), float('-inf')))
        lyap_value = _safe_float(row.get(lyapunov_key), float('inf'))
        key_parts.append(abs(lyap_value - critical_target))
        key_parts.append(_safe_float(row.get('g'), float('inf')))
        return tuple(key_parts)

    ranked_rows = sorted(rows, key=sort_key)
    top_rows = ranked_rows[: min(top_k, len(ranked_rows))]

    critical_rows = []
    for row in top_rows:
        lyap_value = _safe_float(row.get(lyapunov_key), float('nan'))
        if math.isfinite(lyap_value) and abs(lyap_value - critical_target) <= critical_band:
            critical_rows.append(row)

    if critical_rows:
        rank_index = {id(row): idx for idx, row in enumerate(ranked_rows)}
        selected = min(
            critical_rows,
            key=lambda row: (
                abs(_safe_float(row.get(lyapunov_key), float('inf')) - critical_target),
                rank_index[id(row)],
            ),
        )
        selection_mode = 'critical_top_k'
    else:
        selected = ranked_rows[0]
        selection_mode = 'metric_best'

    return {
        'selected': selected,
        'ranked_rows': ranked_rows,
        'top_rows': top_rows,
        'critical_rows': critical_rows,
        'selection_mode': selection_mode,
        'critical_target': critical_target,
        'critical_band': critical_band,
    }
