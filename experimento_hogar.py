"""Experimento complementario: variables del hogar, GEIH Pasto 2020-2025.
Uso: python experimento_hogar.py   (junto a dw_pasto.db). Salida: experimento_hogar.json y shap_hogar.png"""
import sys, json, sqlite3, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, shap
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import *
from xgboost import XGBClassifier
c = sqlite3.connect('dw_pasto.db')
d = pd.read_sql("select h.*,t.anio,t.mes,e.edad from hecho_persona_mes h join dim_tiempo t using(id_tiempo) join dim_edad e using(id_edad)", c)
d = d.sort_values(['anio','mes','directorio','secuencia_p','orden']).reset_index(drop=True)
y = d.desocupado; e = d.edad
ed = d.id_educacion.where(d.id_educacion != 9).astype(float)
B = pd.DataFrame({'edad':e, 'mujer':(d.id_sexo==2).astype(int), 'nivel':ed.fillna(ed.median())})
B['joven'] = e.between(14,28).astype(int); B['edad2'] = e**2/100; B['sup'] = (d.id_educacion==6).astype(int)
B['mujer_joven'] = B.mujer*B.joven; B['anio'] = d.anio; B['sen'] = np.sin(2*np.pi*d.mes/12); B['cos'] = np.cos(2*np.pi*d.mes/12)
llave = [d.id_tiempo, d.directorio, d.secuencia_p]
H = B.copy(); H['primera'] = (d.orden==1).astype(int); H['orden'] = d.orden
H['n_pea'] = d.groupby(llave).orden.transform('size'); n = H.n_pea
for nom, col in [('edad_otros',e), ('nivel_otros',B.nivel), ('mujeres_otros',B.mujer)]:
    s = col.groupby(llave).transform('sum'); H[nom] = ((s-col)/(n-1)).where(n>1, -1)
H['dif_edad'] = np.where(n>1, e-H.edad_otros, 0); H['primera_mujer'] = H.primera*H.mujer
g = d.directorio
tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(B, y, g))
assert not set(g.iloc[tr]) & set(g.iloc[te])
M = {'LR': make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
     'RF': RandomForestClassifier(n_estimators=100, min_samples_leaf=30, random_state=42, n_jobs=-1),
     'XGB': XGBClassifier(n_estimators=200, max_depth=3, learning_rate=.03, min_child_weight=10, subsample=.8, random_state=42, n_jobs=1)}
etapa = sys.argv[1] if len(sys.argv) > 1 else 'todo'
if etapa in ('cv','todo'):
    res = []
    for s in [42,2026]:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=s)
        for fs, X in [('Sociodemográficas',B), ('Con hogar',H)]:
            for nm, m in M.items():
                r = cross_validate(m, X.iloc[tr], y.iloc[tr], cv=cv, groups=g.iloc[tr], scoring='roc_auc')
                res.append([s, fs, nm, r['test_score'].mean()])
    json.dump(res, open('cv_hogar.json','w'))
if etapa in ('prueba','todo'):
    yte = y.iloc[te]; cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    out = {'ntr':len(tr), 'nte':len(te), 'primera':float(y[H.primera==1].mean()), 'resto':float(y[H.primera==0].mean())}
    prob = {}
    for k, X in [('base',B), ('hogar',H)]:
        m = M['XGB']
        pr = cross_val_predict(m, X.iloc[tr], y.iloc[tr], cv=cv, groups=g.iloc[tr], method='predict_proba')[:,1]
        ths = np.linspace(.05,.4,71); th = ths[np.argmax([f1_score(y.iloc[tr], pr>=t, average='macro') for t in ths])]
        m.fit(X.iloc[tr], y.iloc[tr]); p = m.predict_proba(X.iloc[te])[:,1]; prob[k] = p; yh = (p>=th).astype(int)
        top = np.argsort(-p, kind='stable')[:len(p)//5]
        out[k] = dict(auc=roc_auc_score(yte,p), pr=average_precision_score(yte,p), f1=f1_score(yte,yh,average='macro'),
            mcc=matthews_corrcoef(yte,yh), prec=precision_score(yte,yh), rec=recall_score(yte,yh), top=float(yte.iloc[top].sum()/yte.sum()))
    rng = np.random.default_rng(42); gte = g.iloc[te].values; ids = np.unique(gte)
    donde = pd.Series(range(len(gte))).groupby(gte).apply(np.array).to_dict(); yv = yte.values; dif = []
    for _ in range(1000):
        i = np.concatenate([donde[k] for k in rng.choice(ids, len(ids))])
        dif.append(roc_auc_score(yv[i], prob['hogar'][i]) - roc_auc_score(yv[i], prob['base'][i]))
    out['dif_ci'] = list(np.percentile(dif, [2.5,97.5]))
    Xs = H.iloc[te]; sv = shap.TreeExplainer(M['XGB']).shap_values(Xs)
    shap.summary_plot(sv, Xs, show=False, max_display=10); plt.tight_layout(); plt.savefig('shap_hogar.png', dpi=200); plt.close()
    json.dump(out, open('experimento_hogar.json','w'), default=float); print(json.dumps(out, default=float))
    if etapa == 'todo': print(json.load(open('cv_hogar.json')))
