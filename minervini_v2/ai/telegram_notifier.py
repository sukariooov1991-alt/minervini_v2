"""Optional Telegram notifications for eligible scanner candidates."""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request

logger = logging.getLogger("minervini_v2.ai.telegram")


def is_configured() -> bool:
    return bool(
        os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        and os.getenv("TELEGRAM_CHAT_ID", "").strip()
    )


def build_candidate_message(symbol: str, result: dict, audit: dict | None = None) -> str:
    stage1 = result.get("stage1") or {}
    stage2 = result.get("stage2") or {}
    trend = result.get("trend_template") or {}
    vcp = result.get("vcp") or {}
    pullback = result.get("pullback") or {}
    stage = result.get("stage", "UNKNOWN")
    setup_path = result.get("setup_path") or "WAITING"
    audit = audit or {}
    audit_status = audit.get("status", "NOT_RUN")
    headline = (
        "MINERVINI V2 — إعداد مؤكد"
        if stage == "READY_FOR_LIVE_MONITORING"
        else "MINERVINI V2 — مرشح قيد المراقبة"
    )
    trend_score = trend.get("score_text")
    if not trend_score:
        trend_score = (
            f"{trend['score']}/7"
            if trend.get("score") is not None
            else "غير متاح"
        )
    stage2_label = (
        "اجتاز"
        if stage2.get("passed")
        else "بيانات غير كافية"
        if stage2.get("status") == "INSUFFICIENT_DATA"
        else "لم يجتز"
    )
    lines = [
        headline,
        f"الرمز: {symbol}",
        f"الحالة: {stage}",
        f"المسار: {setup_path}",
        f"Stage 1 — سياق المرحلة الأولى: {'متاح للمراجعة الوصفية' if stage1.get('available') else 'بيانات غير كافية'}",
        f"Stage 2 — الصعود: {stage2_label}",
        f"Trend Template: {trend_score}",
        f"VCP: {vcp.get('pattern_state', 'غير متاح')}",
        f"Pullback: {'نشط' if pullback.get('pullback_active') else 'غير نشط'}",
        f"مراجعة Gemini: {audit_status}",
    ]
    if audit.get("scope"):
        lines.append(
            "نطاق Gemini: Trend Template وVCP وPullback فقط؛ "
            "Stage 1 وStage 2 لم تتم مراجعتهما مستقلاً."
        )
    discrepancies = audit.get("discrepancies") or []
    if discrepancies:
        lines.append("اختلافات تحتاج مراجعة:")
        lines.extend(f"- {str(item)[:300]}" for item in discrepancies[:5])
    summary = audit.get("summary")
    if summary:
        lines.append(f"ملخص Gemini: {str(summary)[:700]}")
    lines.append("هذه نتائج فنية آلية للمراجعة وليست توصية استثمارية.")
    message = "\n".join(lines)
    return message[:3900]


def send_message(message: str, timeout: float = 12.0) -> bool:
    """Send a Telegram message. Returns False when not configured or on failure."""
    if not is_configured():
        return False
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = urllib.parse.urlencode({
        "chat_id": chat_id,
        "text": str(message)[:4096],
        "disable_web_page_preview": "true",
    }).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not result.get("ok"):
            logger.warning("Telegram rejected a notification: %s", result.get("description", "unknown error"))
            return False
        return True
    except urllib.error.HTTPError as exc:
        logger.warning("Telegram HTTP error: %s", exc.code)
    except Exception as exc:
        logger.warning("Telegram notification failed: %s", exc)
    return False


def send_candidate_notification(symbol: str, result: dict, audit: dict | None = None) -> bool:
    return send_message(build_candidate_message(symbol, result, audit))
