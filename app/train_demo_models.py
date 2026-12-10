"""Trains the models used by the live demo and saves them as plain numpy arrays.

Same recipe as notebook 07 (Ridge per kind of information + stacking, official split,
trained on train+val), but without the speech-text model so the demo can run live.
Also trains the same for two more viewer ratings: calm (the dataset's 'neuroticism' column,
which correlates +0.88 with interview, i.e. it measures emotional stability) and extraversion.

    python -m app.train_demo_models
"""
# يدرّب نماذج الديمو ويحفظها كمصفوفات numpy (لا تعتمد على إصدار scikit-learn)
import numpy as np, pandas as pd, json
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
import glob, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
parts=[dict(np.load(p,allow_pickle=True)) for p in sorted(glob.glob(str(ROOT/"data"/"multimodal"/"v2_shard_*.npz")))]
F={k:np.concatenate([p[k] for p in parts]) for k in ["clip","egemaps","wavlm","face_clip","scene_clip"]}
lab=pd.read_csv(ROOT/"data"/"labels.csv").set_index("clip").loc[F["clip"]].reset_index()
eg=F["egemaps"].copy(); eg=np.where(np.isnan(eg), np.nanmean(eg,0), eg)
X={"face":F["face_clip"],"scene":F["scene_clip"],"voice":F["wavlm"],"prosody":eg}
X["all"]=np.hstack([X[k] for k in ["face","scene","voice","prosody"]])
NAMES=list(X)
g=lab.youtube_id.values
tr=(lab.split=="train").values; va=(lab.split=="val").values; te=(lab.split=="test").values; trval=tr|va
ALPHAS=(1,3,10,30,100,300,1000,3000,10000,30000)
acc=lambda y,p: 1-np.abs(np.clip(p,0,1)-y).mean()
def ridge(a): return make_pipeline(StandardScaler(),Ridge(alpha=a))
def oof(Xm,y,rows,a):
    idx=np.where(rows)[0]; o=np.zeros(len(idx))
    for A,B in GroupKFold(5).split(idx,groups=g[idx]):
        o[B]=ridge(a).fit(Xm[idx[A]],y[idx[A]]).predict(Xm[idx[B]])
    return o
out={}; info={}
for target in ["interview","neuroticism","extraversion"]:
    y=lab[target].values
    alpha={n:max(ALPHAS,key=lambda a: acc(y[va],ridge(a).fit(X[n][tr],y[tr]).predict(X[n][va]))) for n in NAMES}
    # التحقق على val (تدريب على train فقط)
    O=np.column_stack([oof(X[n],y,tr,alpha[n]) for n in NAMES])
    V=np.column_stack([ridge(alpha[n]).fit(X[n][tr],y[tr]).predict(X[n][va]) for n in NAMES])
    mm=LinearRegression(positive=True).fit(O,y[tr]); val_acc=acc(y[va],mm.predict(V))
    # النموذج النهائي: train+val
    O=np.column_stack([oof(X[n],y,trval,alpha[n]) for n in NAMES])
    mm=LinearRegression(positive=True).fit(O,y[trval])
    T=[]
    for n in NAMES:
        m=ridge(alpha[n]).fit(X[n][trval],y[trval])
        sc,rg=m[0],m[1]
        out[f"{target}__{n}__mean"]=sc.mean_.astype("float32"); out[f"{target}__{n}__scale"]=sc.scale_.astype("float32")
        out[f"{target}__{n}__coef"]=rg.coef_.astype("float32"); out[f"{target}__{n}__intercept"]=np.float32(rg.intercept_)
        T.append(m.predict(X[n][te]))
    test_acc=acc(y[te],mm.predict(np.column_stack(T)))
    out[f"{target}__stack_coef"]=mm.coef_.astype("float32"); out[f"{target}__stack_intercept"]=np.float32(mm.intercept_)
    stack_oof=mm.predict(O)
    out[f"{target}__ref_pred"]=np.sort(stack_oof).astype("float32")           # للترتيب المئوي
    out[f"{target}__ref_mod_pred"]=O.astype("float32")
    info[target]={"alpha":alpha,"weights":dict(zip(NAMES,np.round(mm.coef_,3).tolist())),"val_acc":round(val_acc,4),"test_acc":round(test_acc,4)}
    print(target,info[target],flush=True)
out["egemaps_fill"]=np.nanmean(F["egemaps"],0).astype("float32")
y=lab.interview.values
q75,q25=np.quantile(y[trval],[.75,.25])
out["egemaps_top25_median"]=np.nanmedian(F["egemaps"][trval&(y>=q75)],0).astype("float32")
out["egemaps_bottom25_median"]=np.nanmedian(F["egemaps"][trval&(y<=q25)],0).astype("float32")
out["egemaps_all_median"]=np.nanmedian(F["egemaps"][trval],0).astype("float32")
out["names"]=np.array(NAMES)
(ROOT/"models").mkdir(exist_ok=True)
np.savez_compressed(ROOT/"models"/"demo_models.npz",**out)
json.dump(info,open(ROOT/"models"/"demo_models_info.json","w"),indent=1)
print("saved models/demo_models.npz")
