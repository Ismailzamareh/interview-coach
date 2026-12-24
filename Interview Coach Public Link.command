#!/bin/zsh
# مدرّب المقابلات — رابط عام لأي شخص (ضغطة مزدوجة)
# Interview Coach — public link for anyone (double-click)
# يشغّل الديمو بوضع --public ثم نفق Cloudflare، وينتظر حتى يجهز الرابط، وينسخه.
# Starts the demo in --public mode, opens a Cloudflare tunnel, waits until the link works, copies it.

PROJECT="$HOME/Documents/3 SEMESTER/Deep Learning/project interview-coach"
PORT=8765
LOG_TUNNEL="/tmp/interview_coach_tunnel.log"
LOG_APP="/tmp/interview_coach_app.log"

cd "$PROJECT" || { echo "Project folder not found: $PROJECT"; read "?Press Enter to close"; exit 1; }

command -v cloudflared >/dev/null || { echo "cloudflared غير مثبت. شغّل: brew install cloudflared"; read "?Press Enter to close"; exit 1; }

# 0) أوقف أي نسخة قديمة / stop old copies
pkill -f "app.web_demo" 2>/dev/null
pkill -f "cloudflared tunnel --url" 2>/dev/null
sleep 1

cleanup() {
  echo ""
  echo "إيقاف الديمو والرابط... / Stopping..."
  kill $APP_PID $TUNNEL_PID $CAFF_PID 2>/dev/null
  exit 0
}
trap cleanup INT TERM HUP

# 1) الديمو / the demo
conda deactivate 2>/dev/null
source .venv/bin/activate || { echo "Virtual environment .venv not found"; read "?Press Enter to close"; exit 1; }
echo "1/4  تشغيل الديمو... / Starting the demo..."
python -m app.web_demo --public --no-browser --port $PORT > "$LOG_APP" 2>&1 &
APP_PID=$!

for i in {1..120}; do
  curl -s "http://127.0.0.1:$PORT/api/status" >/dev/null 2>&1 && break
  kill -0 $APP_PID 2>/dev/null || { echo "الديمو توقف. آخر السجل:"; tail -20 "$LOG_APP"; read "?Press Enter to close"; exit 1; }
  sleep 1
done
echo "     الديمو يعمل على جهازك / demo running"

# 2) النفق / the tunnel
echo "2/4  فتح الرابط العام... / Opening the tunnel..."
: > "$LOG_TUNNEL"
cloudflared tunnel --no-autoupdate --url "http://127.0.0.1:$PORT" > "$LOG_TUNNEL" 2>&1 &
TUNNEL_PID=$!

URL=""
for i in {1..60}; do
  URL=$(grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' "$LOG_TUNNEL" | head -1)
  [ -n "$URL" ] && break
  sleep 1
done
[ -z "$URL" ] && { echo "لم يُنشأ الرابط. آخر السجل:"; tail -20 "$LOG_TUNNEL"; cleanup; }
HOST=${URL#https://}

# 3) انتظر حتى يجهز الاسم (بدون سؤال DNS الجهاز حتى لا يحفظ «غير موجود»)
echo "3/4  انتظار جاهزية الرابط (دقيقة إلى دقيقتين)... / Waiting for the link to go live..."
for i in {1..60}; do
  [ -n "$(dig +short "$HOST" @1.1.1.1 2>/dev/null)" ] && break
  sleep 5
done
sleep 15
for i in {1..24}; do
  [ "$(curl -s -o /dev/null -w '%{http_code}' --resolve "$HOST:443:$(dig +short "$HOST" @1.1.1.1 | head -1)" "$URL/api/status")" = "200" ] && break
  sleep 5
done

# 4) جاهز / ready
caffeinate -dims &
CAFF_PID=$!
echo -n "$URL" | pbcopy
echo ""
echo "=============================================================="
echo "  الرابط جاهز ومنسوخ — الصقه للطلاب / Link ready and copied:"
echo ""
echo "     $URL"
echo ""
echo "  اترك هذه النافذة مفتوحة. للإيقاف: Ctrl+C"
echo "  Keep this window open. Ctrl+C to stop."
echo "  إذا ظهر NXDOMAIN في المتصفح: افتح الرابط في نافذة خاصة أو من الموبايل."
echo "=============================================================="
echo ""

wait $APP_PID
cleanup
