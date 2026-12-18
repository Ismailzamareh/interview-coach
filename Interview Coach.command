#!/bin/zsh
# مدرّب المقابلات — تشغيل الديمو بضغطة مزدوجة (يفتح في المتصفح)
# Interview Coach — double-click to start the demo (opens in the browser)

PROJECT="$HOME/Documents/3 SEMESTER/Deep Learning/project interview-coach"
cd "$PROJECT" || { echo "Project folder not found: $PROJECT"; read "?Press Enter to close"; exit 1; }

conda deactivate 2>/dev/null          # نستخدم بيئة المشروع لا بيئة conda
source .venv/bin/activate || { echo "Virtual environment .venv not found"; read "?Press Enter to close"; exit 1; }

# أول مرة فقط: مكتبات الميكروفون والخط العربي وخادم الصفحة
python -c "import sounddevice, PIL, arabic_reshaper, bidi, flask" 2>/dev/null || {
    echo "Installing demo libraries (first time only)..."
    pip install -q sounddevice pillow arabic-reshaper python-bidi flask
}

echo "Starting Interview Coach... the page opens in your browser. Ctrl+C here to stop."
echo "يعمل الديمو الآن في المتصفح. للإيقاف اضغط Ctrl+C هنا."
python -m app.web_demo

echo
read "?Press Enter to close this window / اضغط Enter للإغلاق"
