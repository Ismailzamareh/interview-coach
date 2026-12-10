import os; os.environ["KERAS_BACKEND"]="torch"
# تشغيل: python -m src.icoach.test_temporal_synthetic  (من مجلد المشروع)
# اختبار على بيانات مصطنعة: الهدف يعتمد على "الاتجاه عبر الزمن"، فالمتوسط وحده لا يكفي
import numpy as np, keras
from src.icoach import temporal as TM
rng=np.random.default_rng(0)
def make(n,t):
    tt=np.linspace(0,1,t)
    trend=rng.uniform(-1,1,n)                      # الهدف يعتمد على الاتجاه عبر الزمن
    level=rng.uniform(-1,1,n)
    f=rng.normal(0,.3,(n,t,16)); f[:,:,0]+=trend[:,None]*(tt-.5)*2 + level[:,None]
    v=rng.normal(0,.3,(n,t,16)); v[:,:,0]+=level[:,None]
    y=1/(1+np.exp(-(1.5*trend+.5*level)))
    m=np.ones((n,t)); 
    return [f.astype("float32"),v.astype("float32"),m.astype("float32")], y.astype("float32")
Xtr,ytr=make(3000,16); Xte,yte=make(1000,16)
res={}
for pos,spec in [("none",False),("none",True),("table",False),("rope",False),("spectral",False),("spectral",True)]:
    m=TM.build_model(d_face=16,d_voice=16,width=32,pos=pos,spectral_branch=spec,dropout=.1)
    m.compile(keras.optimizers.Adam(3e-3),"mae")
    m.fit(Xtr,ytr,epochs=25,batch_size=64,verbose=0,validation_split=.1,
          callbacks=[keras.callbacks.EarlyStopping(patience=5,restore_best_weights=True)])
    mae=np.abs(m.predict(Xte,verbose=0).ravel()-yte).mean()
    # نفس النموذج على 8 و 32 لقطة بدون إعادة تدريب
    out=[]
    for t in (8,32):
        X2,y2=make(500,t); out.append(np.abs(m.predict(X2,verbose=0).ravel()-y2).mean())
    res[(pos,spec)]=(mae,*out, TM.count_position_params(m))
    print(pos,spec,"MAE16=%.4f MAE8=%.4f MAE32=%.4f pos_params=%d"%res[(pos,spec)],flush=True)
print("mean-only baseline MAE:", np.abs(yte-yte.mean()).mean())
