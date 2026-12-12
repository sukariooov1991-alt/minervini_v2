from minervini_v2.ai.telegram_notifier import build_candidate_message


def test_stage1_notification_describes_context_without_pass_fail_language():
    message = build_candidate_message(
        "TEST",
        {
            "stage": "WAITING",
            "stage1": {"available": True, "passed": False},
            "stage2": {"score": 6, "score_text": "6/7"},
        },
    )

    assert "سياق المرحلة الأولى: متاح للمراجعة الوصفية" in message
    assert "سياق المرحلة الأولى: لم يجتز" not in message


def test_stage1_notification_reports_insufficient_context_data():
    message = build_candidate_message(
        "TEST",
        {
            "stage": "STAGE2_FAILED",
            "stage1": {"available": False, "passed": False},
            "stage2": {"score": 5, "score_text": "5/7"},
        },
    )

    assert "سياق المرحلة الأولى: بيانات غير كافية" in message


def test_telegram_notification_does_not_render_none_as_trend_score():
    message = build_candidate_message(
        "TEST",
        {
            "stage": "STAGE2_FAILED",
            "stage1": {"available": False},
            "stage2": {"score": None, "score_text": None},
        },
    )

    assert "Stage 2: لم يجتز (غير متاح)" in message
    assert "None/7" not in message

def test_telegram_notification_distinguishes_insufficient_stage2_data():
    message = build_candidate_message(
        "TEST",
        {
            "stage": "STAGE2_FAILED",
            "stage1": {"available": False},
            "stage2": {"status": "INSUFFICIENT_DATA", "score": None, "score_text": "غير مكتمل"},
        },
    )

    assert "Stage 2: بيانات غير كافية" in message



def test_telegram_gemini_scope_does_not_claim_stage2_was_unreviewed():
    message = build_candidate_message(
        "TEST",
        {
            "stage": "WAITING",
            "stage1": {"available": True},
            "stage2": {"score": 7, "score_text": "7/7", "passed": True},
        },
        {
            "status": "MATCH",
            "scope": ["Stage 2", "VCP", "Pullback"],
            "summary": "Independent review completed.",
        },
    )

    assert "تمت مراجعة شروط Stage 2 وVCP وPullback" in message
    assert "Stage 1 وStage 2 لم تتم مراجعتهما" not in message
