# تشغيل الخطوة 6 على الماك (Terminal)

الخطوة 6 تستخرج من كل فيديو: الصوت، والنص، والصورة الكاملة، والوجه. تعمل على جهازك لأنها طويلة (حوالي ساعتين إلى ثلاث)، وتحفظ كل 500 مقطع، فإذا انقطع شيء نعيد نفس الأمر فتكمل.

## مرة واحدة فقط: التجهيز

```bash
brew install python@3.12 ffmpeg
cd "$HOME/Documents/3 SEMESTER/Deep Learning/project interview-coach"
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements-mac.txt
```

## التشغيل (وكل مرة بعد أي انقطاع)

```bash
cd "$HOME/Documents/3 SEMESTER/Deep Learning/project interview-coach"
source .venv/bin/activate
export KAGGLE_USERNAME="اسم_المستخدم"
read -s KAGGLE_API_TOKEN && export KAGGLE_API_TOKEN     # الصق المفتاح ثم Enter (لا يظهر على الشاشة)
caffeinate -i python -m src.icoach.run_step6 --workers 6
```

- `caffeinate -i`: يمنع الماك من النوم ما دام الأمر يعمل.
- الفيديوهات (30 GB) تُحمَّل في مجلد `raw/` داخل المشروع، ولا تُرفع إلى GitHub.
- النتائج في `data/multimodal/`: ملف لكل 500 مقطع، وملف للنص.

## ماذا ترى

```
device: mps | shards to do: 20 of 20
shard 1/20: 500 clips, 0 errors
...
Step 6 finished in ... minutes.
```

`mps` تعني أن كرت الشاشة في الماك يعمل. إذا ظهر `cpu` فالمعالج الرسومي غير مستخدم، وسيكون التشغيل أبطأ.
