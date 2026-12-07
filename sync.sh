#!/bin/bash
cd /home/lectureseek/graduation_project_full

# 1. تفعيل البروكسي للوصول لـ GitHub
export http_proxy="socks5h://127.0.0.1:10800"
export https_proxy="socks5h://127.0.0.1:10800"

# 2. معرفة اسم البرانش الحالي
CURRENT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
echo "🔄 Syncing branch [$CURRENT_BRANCH] with GitHub..."

# 3. حفظ أي تعديلات محلية غير محفوظة مؤقتاً للوقاية من التعارضات (Conflicts)
git stash

# 4. سحب أحدث كود من GitHub
git pull origin $CURRENT_BRANCH

# 5. إرجاع التعديلات المحلية (إن وجدت)
git stash pop 2>/dev/null

# 6. تحديث المكتبات تلقائياً في البيئة الافتراضية
source venv/bin/activate
pip install --no-cache-dir --proxy socks5h://127.0.0.1:10800 -r requirements.txt

echo "✅ Sync completed successfully!"
