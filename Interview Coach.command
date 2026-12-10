#!/bin/zsh
# مدرّب المقابلات — تشغيل الديمو المباشر بضغطة مزدوجة
# Interview Coach — double-click to start the live demo

PROJECT="$HOME/Documents/3 SEMESTER/Deep Learning/project interview-coach"
cd "$PROJECT" || { echo "Project folder not found: $PROJECT"; read "?Press Enter to close"; exit 1; }

conda deactivate 2>/dev/null          # نستخدم بيئة المشروع لا بيئة conda
source .venv/bin/activate || { echo "Virtual environment .venv not found"; read "?Press Enter to close"; exit 1; }

# أول مرة فقط: مكتبات الميكروفون والخط العربي
python -c "import sounddevice, PIL, arabic_reshaper, bidi" 2>/dev/null || {
    echo "Installing demo libraries (first time only)..."
    pip install -q sounddevice pillow arabic-reshaper python-bidi
}

# أول مرة فقط: نسخة OpenCV التي تستطيع فتح نافذة
python -c "import cv2; cv2.namedWindow('t'); cv2.destroyAllWindows()" 2>/dev/null || {
    echo "Installing OpenCV with window support (first time only)..."
    pip uninstall -y -q opencv-python-headless opencv-contrib-python
    pip install -q opencv-contrib-python
}

echo "Starting Interview Coach... (q = quit, r = reset, space = pause)"
python -m app.live_demo

echo
read "?Press Enter to close this window / اضغط Enter للإغلاق"
