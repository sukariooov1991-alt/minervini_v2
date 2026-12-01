# Minervini Scanner & Mobile Web UI

واجهة ويب متجاوبة للجوال (`index.html`) مرتبطة بماسح مينيرفيني (`MinerviniScanner`) عبر خادم بايثون (`minervini_v2/server.py`).

## التشغيل محلياً
```bash
pip install -r requirements.txt
python -m minervini_v2.server
```

## تخزين الشموع اليومية
- يحفظ النظام آخر **300 شمعة يومية مكتملة** لكل رمز في ملف CSV مستقل.
- مع كل فحص، تتم مزامنة البيانات مع Yahoo Finance، ودمج التواريخ الجديدة/المصححة، وإزالة التكرار، ثم الاحتفاظ بآخر 300 جلسة فقط.
- لا تُحفظ شمعة جلسة اليوم قبل إغلاق السوق.
- مسار التخزين الافتراضي: `minervini_v2/data/store`.
- يمكن تغيير المسار عبر متغير البيئة `CANDLE_STORE_DIR`.

## النشر على Render مع حفظ دائم
نظام ملفات خدمة Render العادية مؤقت؛ لذلك استمرار ملفات CSV بعد إعادة النشر أو استبدال نسخة الخدمة يتطلب **Persistent Disk**:
1. أضف Persistent Disk إلى خدمة Render واجعل Mount Path هو `/var/data`.
2. أضف متغير البيئة `CANDLE_STORE_DIR=/var/data/candles`.
3. أعد النشر. ستُحفظ ملفات الأسهم في مجلد `candles` على القرص الدائم.

إذا لم يتم ربط Persistent Disk، فسيعمل التخزين أثناء تشغيل النسخة الحالية، لكن لا يُضمن بقاء الملفات بعد إعادة النشر أو استبدال الخدمة.

## النشر على Render
1. ارفع محتويات المستودع إلى GitHub.
2. أنشئ خدمة **Web Service** على Render واربطها بمستودع GitHub.
3. سيقرأ Render إعدادات `render.yaml` تلقائياً (`pip install -r requirements.txt` و`python -m minervini_v2.server`).
