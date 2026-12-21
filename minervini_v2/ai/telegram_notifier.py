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
    weinstein = result.get("weinstein") or {}
    trend_template = result.get("trend_template") or {}
    fundamentals = result.get("fundamentals") or {}
    vcp = result.get("vcp") or {}
    pullback = result.get("pullback") or {}
    stage = result.get("stage", "UNKNOWN")
    setup_path = (
        result.get("setup_path")
        if stage == "READY_FOR_LIVE_MONITORING"
        else (
            f"مسار سابق قيد المراقبة: {result.get('retained_setup_path')}"
            if result.get("retained_setup_path")
            else "بانتظار التأهيل"
        )
    )
    audit = audit or {}
    audit_status = audit.get("status", "NOT_RUN")
    headline = (
        "MINERVINI V2 — إعداد مؤكد"
        if stage == "READY_FOR_LIVE_MONITORING"
        else "MINERVINI V2 — مرشح قيد المراقبة"
    )
    trend_template_label = (
        "اجتاز"
        if trend_template.get("passed")
        else "لم يُشغّل لأن Weinstein لم يؤكد المرحلة الثانية"
        if trend_template.get("status") in {"NOT_REACHED", "SKIPPED", "SKIPPED_WEINSTEIN_GATE"} or not trend_template
        else "بيانات غير كافية"
        if trend_template.get("status") == "INSUFFICIENT_DATA"
        else "لم يجتز"
    )
    fundamentals_label = (
        "اجتازت"
        if fundamentals.get("passed")
        else "قيد جلب البيانات في الخلفية"
        if result.get("fundamentals_fetch_pending")
        else "لم تُشغّل بعد"
        if fundamentals.get("status") == "NOT_REACHED"
        else "البيانات غير متاحة"
        if not fundamentals.get("available")
        else "لم تجتز"
    )
    trend_template_score = trend_template.get("score_text")
    if not trend_template_score:
        trend_template_score = f"{trend_template['score']}/7" if trend_template.get("score") is not None else "غير متاح"
    pullback_state = (
        "نشط" if pullback.get("pullback_active") is True
        else "غير نشط" if pullback.get("pullback_active") is False
        else "غير متاح"
    )
    lines = [
        headline,
        f"الرمز: {symbol}",
        f"الحالة: {stage}",
        f"المسار: {setup_path}",
        f"Weinstein: {weinstein.get('stage', 'غير متاح')} — {weinstein.get('reason', 'لا يوجد تشخيص')}",
        f"Minervini Trend Template: {trend_template_label} ({trend_template_score})",
        f"SEPA Fundamentals: {fundamentals_label}",
        f"VCP: {vcp.get('pattern_state', 'غير متاح')}",
        f"Pullback: {pullback_state}",
        f"مراجعة Gemini: {audit_status}",
    ]
    if audit.get("scope"):
        lines.append(
            "نطاق Gemini: تمت مراجعة شروط Trend Template وVCP وPullback؛ "
            "تصنيف Weinstein والأساسيات SEPA لم تتم مراجعتهما مستقلاً."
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
