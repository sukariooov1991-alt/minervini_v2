# Minervini Scanner & Mobile Web UI

واجهة ويب متجاوبة للجوال (`index.html`) مرتبطة بماسح مينيرفيني (`MinerviniScanner`) عبر خادم بايثون (`minervini_v2/server.py`).

## التشغيل محلياً
```bash
pip install -r requirements.txt
python -m minervini_v2.server
```

## النشر على Render
1. ارفع محتويات المستودع إلى GitHub.
2. أنشئ خدمة **Web Service** على Render واربطها بمستودع GitHub.
3. سيقرأ Render إعدادات `render.yaml` تلقائياً (`pip install -r requirements.txt` و`python -m minervini_v2.server`).
