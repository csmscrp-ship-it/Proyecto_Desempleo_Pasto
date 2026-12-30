"""Experimento complementario: variables del hogar. Uso: python experimento_hogar.py (junto a dw_pasto.db)."""
import sqlite3,numpy as np,pandas as pd,sklearn
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import *
from xgboost import XGBClassifier
c=sqlite3.connect('dw_pasto.db')
d=pd.read_sql("select h.*,t.anio,t.mes,e.edad from hecho_persona_mes h join dim_tiempo t using(id_tiempo) join dim_edad e using(id_edad)",c)
d=d.sort_values(['anio','mes','directorio','secuencia_p','orden']).reset_index(drop=True)
y=d.desocupado
def base(d):
    e=d.edad; ed=d.id_educacion.where(d.id_educacion!=99).astype(float)
    X=pd.DataFrame({'edad':e,'mujer':(d.id_sexo==2).astype(int),'nivel':ed.fillna(ed.median())})
    X['joven']=e.between(14,28).astype(int); X['edad2']=e**2/100; X['sup']=d.id_educacion.between(8,13).astype(int)
    X['mujer_joven']=X.mujer*X.joven; X['anio']=d.anio; X['sen']=np.sin(2*np.pi*d.mes/12); X['cos']=np.cos(2*np.pi*d.mes/12)
    return X
B=base(d)
g=d.groupby(['id_tiempo','directorio','secuencia_p'])
H=B.copy()
H['primera']=(d.orden==1).astype(int); H['orden']=d.orden
H['n_pea']=g.orden.transform('size')
n=H.n_pea
for nom,col in [('edad_otros',d.edad),('nivel_otros',B.nivel),('mujeres_otros',B.mujer)]:
    s=col.groupby([d.id_tiempo,d.directorio,d.secuencia_p]).transform('sum')
    H[nom]=((s-col)/(n-1)).where(n>1,-1)
H['dif_edad']=np.where(n>1,d.edad-H.edad_otros,0)
H['primera_mujer']=H.primera*H.mujer
hog=d.directorio.astype(str)+'_'+d.secuencia_p.astype(str)
sp=StratifiedGroupKFold(5,shuffle=True,random_state=42); tr,te=next(sp.split(B,y,d.directorio))
ratio=(y[tr]==0).sum()/y[tr].sum()
M={'LR':make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000)),
 'RF':RandomForestClassifier(n_estimators=200,min_samples_leaf=30,random_state=42,n_jobs=1),
 'XGB':XGBClassifier(n_estimators=200,max_depth=3,learning_rate=.03,min_child_weight=10,subsample=.8,random_state=42,n_jobs=1)}
import json,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, shap
from sklearn.model_selection import cross_val_predict
Xtr,Xte,ytr,yte,gtr=H.iloc[tr],H.iloc[te],y.iloc[tr],y.iloc[te],d.directorio.iloc[tr]
assert not set(d.directorio.iloc[tr])&set(d.directorio.iloc[te])
cv=StratifiedGroupKFold(5,shuffle=True,random_state=42); out={'ntr':len(tr),'nte':len(te),'prev':float(yte.mean())}
def ev(cols):
    m=M['XGB']; pr=cross_val_predict(m,Xtr[cols],ytr,cv=cv,groups=gtr,method='predict_proba')[:,1]
    ths=np.linspace(.05,.4,71); th=ths[np.argmax([f1_score(ytr,pr>=t,average='macro') for t in ths])]
    m.fit(Xtr[cols],ytr); p=m.predict_proba(Xte[cols])[:,1]; yh=(p>=th).astype(int)
    tn,fp,fn,tp=confusion_matrix(yte,yh).ravel()
    top=np.argsort(-p,kind='stable')[:len(p)//5]
    return dict(th=float(th),auc=roc_auc_score(yte,p),pr=average_precision_score(yte,p),f1=f1_score(yte,yh,average='macro'),mcc=matthews_corrcoef(yte,yh),
      prec=precision_score(yte,yh),rec=recall_score(yte,yh),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),top=float(yte.iloc[top].sum()/yte.sum())),p,yh,m
out['base'],pb,yb,_=ev(list(B)); out['hogar'],ph,yh,m=ev(list(H))
rng=np.random.default_rng(42); yv=yte.values; dif=[]; au=[]; g=d.directorio.iloc[te].values
ids=np.unique(g); where={i:np.where(g==i)[0] for i in ids}
for _ in range(1000):
    i=np.concatenate([where[k] for k in rng.choice(ids,len(ids))])
    a=roc_auc_score(yv[i],ph[i]); au.append(a); dif.append(a-roc_auc_score(yv[i],pb[i]))
out['auc_ci']=list(np.percentile(au,[2.5,97.5])); out['dif_ci']=list(np.percentile(dif,[2.5,97.5]))
res=[]
for s in [42,2026]:
    c2=StratifiedGroupKFold(5,shuffle=True,random_state=s)
    for fs,X in [('Sociodemográficas',B),('Con hogar',H)]:
        for nm,mm in M.items():
            r=cross_validate(mm,X.iloc[tr],ytr,cv=c2,groups=gtr,scoring=['roc_auc','average_precision'])
            res.append([s,fs,nm,r['test_roc_auc'].mean(),r['test_average_precision'].mean()])
out['cv']=res
m.fit(Xtr,ytr)
ex=shap.TreeExplainer(m); sv=ex.shap_values(Xte)
out['shap']=sorted(zip(H.columns,np.abs(sv).mean(0).astype(float)),key=lambda a:-a[1])
shap.summary_plot(sv,Xte,show=False,max_display=10); plt.tight_layout(); plt.savefig('shap_h.png',dpi=200); plt.close()
json.dump(out,open('exp.json','w'),default=float,indent=1); print(json.dumps({k:v for k,v in out.items() if k!='cv'},default=float))
