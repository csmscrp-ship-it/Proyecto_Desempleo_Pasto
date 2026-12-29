# ACA 3 - Predicción del desempleo en Pasto (GEIH 2022-2025)
# Uso en Google Colab:
#   !pip install -q xgboost shap python-docx
#   !python aca3_pipeline.py /content/Pasto_dataset_consolidado.csv
# Salida: carpeta resultados_aca3/ (tablas, figuras y seccion_8.docx)
import os, sys, time, platform, subprocess, warnings, resource
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn, xgboost, shap
from scipy import stats
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import (train_test_split, RepeatedStratifiedKFold,
    StratifiedKFold, cross_validate, GridSearchCV)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, precision_score, recall_score)
from xgboost import XGBClassifier
from docx import Document
from docx.shared import Inches
from functools import partial
warnings.filterwarnings("ignore")

SEMILLAS = [42, 2026]
MINUTOS_VERIFICACION = 30   # SUPUESTO: cámbienlo por un dato de la entidad
OUT = "resultados_aca3"
os.makedirs(OUT, exist_ok=True)

# ---------- 1. Reconstrucción persona-mes ----------
ruta = sys.argv[1] if len(sys.argv) > 1 else "Pasto_dataset_consolidado.csv"
crudo = pd.read_csv(ruta, low_memory=False)
llaves = ["DIRECTORIO", "SECUENCIA_P", "ORDEN"]
faltan = [c for c in llaves + ["archivo_origen", "AREA", "P6040", "P3271", "P3042", "OCI", "DSI", "CLASE"]
          if c not in crudo.columns]
if faltan:
    sys.exit(f"Faltan columnas en el CSV: {faltan}. Revisen el ETL (nombres en mayúscula).")
# Pasar a número ANTES de unir (hay celdas con espacios en blanco)
for c in llaves + ["AREA", "CLASE", "P6040", "P3271", "P3042", "OCI", "DSI", "PER", "PERIODO", "MES"]:
    if c in crudo:
        crudo[c] = pd.to_numeric(crudo[c], errors="coerce")
# El año sale de PER o de PERIODO (AAAAMM o AAAAMMDD); los nombres de los zip se repiten entre años
anio = pd.Series(np.nan, index=crudo.index)
for c in ["PER", "PERIODO"]:
    if c in crudo:
        v = crudo[c]
        v = v.where(v < 3000, v // 100)      # AAAAMM
        v = v.where(v < 3000, v // 100)      # AAAAMMDD
        anio = anio.fillna(v.where(v.between(2020, 2025)))
crudo["anio"] = anio
# Filas sin fecha: heredan el año solo si la misma vivienda y mes aparece fechada
mapa = crudo.dropna(subset=["anio"]).groupby(["DIRECTORIO", "MES"])["anio"].agg(["min", "max"])
mapa = mapa[mapa["min"] == mapa["max"]]["min"]
heredado = pd.Series(mapa.reindex(pd.MultiIndex.from_frame(crudo[["DIRECTORIO", "MES"]])).values, index=crudo.index)
crudo["anio"] = crudo["anio"].fillna(heredado)
sin_fecha = crudo.anio.isna()
print(f"Filas sin año identificable (se excluyen): {sin_fecha.sum():,}")
print(crudo.loc[sin_fecha, "archivo_origen"].str.split("|").str[0].value_counts().head(15).to_string())
personas = crudo[~sin_fecha].drop(columns="archivo_origen").groupby(
    ["anio", "MES"] + llaves, as_index=False).first()

flujo = [("Filas apiladas en el CSV", len(crudo)), ("Filas con año identificado", int((~sin_fecha).sum())), ("Registros persona-mes tras unir módulos", len(personas))]
d = personas[personas.anio.between(2022, 2025)]; flujo.append(("Años 2022-2025", len(d)))
d = d[d.AREA == 52];                              flujo.append(("Dominio Pasto (AREA = 52)", len(d)))
d = d[(d.OCI == 1) | (d.DSI == 1)];               flujo.append(("Población económicamente activa (OCI=1 o DSI=1)", len(d)))
flujo = pd.DataFrame(flujo, columns=["Paso", "Registros"])
print(flujo.to_string(index=False))
if len(d) < 500:
    sys.exit("Muy pocos registros: revisen AREA, OCI y DSI en el CSV.")
y = (d.DSI == 1).astype(int)
print("\nRegistros por año y mes (deben aparecer los 12 meses de 2022 a 2025):")
print(pd.crosstab(d.anio.astype(int), d.MES.astype(int)).to_string())
sin_demo = d[["P6040", "P3271", "P3042"]].isna().any(axis=1)
print(f"Tasa de desocupación muestral (sin ponderar): {y.mean():.2%}")
if sin_demo.mean() > 0.05:
    sys.exit(f"{sin_demo.mean():.1%} de la PEA sin datos demográficos: la unión por llaves no funcionó.")

# ---------- 2. Ingeniería de características ----------
e = d.P6040
X = pd.DataFrame(index=d.index)
X["edad"] = e
X["mujer"] = (d.P3271 == 2).astype(int)
X["nivel_educativo"] = d.P3042.where(d.P3042 != 99)
X["urbano"] = (d.CLASE == 1).astype(int)
BASE = list(X.columns)
X["joven"] = e.between(14, 28).astype(int)
X["edad_cuadrado"] = e**2 / 100
X["educ_superior"] = d.P3042.between(8, 13).astype(int)
X["mujer_joven"] = X.mujer * X.joven
X["anio"] = d.anio
if "MES" in d and d.MES.notna().all():
    X["mes_sen"] = np.sin(2*np.pi*d.MES/12); X["mes_cos"] = np.cos(2*np.pi*d.MES/12)
formulas = {
 "edad": ("edad = P6040", "Original"), "mujer": ("1 si P3271 = 2; 0 en otro caso", "Recodificada"),
 "nivel_educativo": ("P3042; el código 99 pasa a faltante (imputación por mediana)", "Recodificada"),
 "urbano": ("1 si CLASE = 1; 0 en otro caso", "Recodificada"),
 "joven": ("1 si 14 ≤ edad ≤ 28; 0 en otro caso", "Construida"),
 "edad_cuadrado": ("edad² / 100", "Construida"),
 "educ_superior": ("1 si 8 ≤ P3042 ≤ 13; 0 en otro caso", "Construida"),
 "mujer_joven": ("mujer × joven", "Construida"), "anio": ("año de la encuesta", "Construida"),
 "mes_sen": ("sen(2π·MES/12)", "Construida"), "mes_cos": ("cos(2π·MES/12)", "Construida")}
constantes = [c for c in X if X[c].nunique() <= 1]
X = X.drop(columns=constantes); BASE = [c for c in BASE if c in X]

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# ---------- 3. Selección de variables (solo entrenamiento) ----------
mi_func = partial(mutual_info_classif, random_state=42,
                  discrete_features=False, n_neighbors=5)
mi = mi_func(SimpleImputer(strategy="median").fit_transform(Xtr), ytr)
tabla_mi = pd.DataFrame({"Variable": Xtr.columns, "Información mutua": mi}).sort_values("Información mutua", ascending=False)

def tuberia(modelo, k="all"):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler()),
                     ("sel", SelectKBest(mi_func, k=k)), ("clf", modelo)])

ratio = (ytr == 0).sum() / (ytr == 1).sum()
modelos = {
 "Línea base": DummyClassifier(strategy="most_frequent"),
 "Regresión logística": LogisticRegression(class_weight="balanced", max_iter=2000),
 "Árbol de decisión": DecisionTreeClassifier(class_weight="balanced", max_depth=6, random_state=42),
 "Random Forest": RandomForestClassifier(class_weight="balanced", n_estimators=100, min_samples_leaf=5, random_state=42),
 "XGBoost": XGBClassifier(scale_pos_weight=ratio, n_estimators=100, max_depth=4, random_state=42, n_jobs=1),
 "MLP": MLPClassifier(hidden_layer_sizes=(32, 16), early_stopping=True, max_iter=300, random_state=42)}
# Nota: MLP no admite class_weight; se evalúa sin ponderación.

# ---------- 4. Validación cruzada 5x2 con dos semillas ----------
filas, pliegues = [], {}
for s in SEMILLAS:
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=s)
    for n, m in modelos.items():
        t = time.time()
        r = cross_validate(tuberia(m), Xtr, ytr, cv=cv, n_jobs=-1,
                           scoring={"f1": "f1_macro", "auc": "roc_auc"})
        pliegues[(s, n)] = r["test_f1"]
        filas.append([s, n, r["test_f1"].mean(), r["test_f1"].std(), r["test_auc"].mean(), time.time()-t])
        print(s, n, round(r["test_f1"].mean(), 4))
bateria = pd.DataFrame(filas, columns=["Semilla", "Modelo", "F1-macro", "DE", "AUC-ROC", "Tiempo (s)"])
orden = bateria[bateria.Semilla == 42].sort_values("F1-macro", ascending=False).Modelo.tolist()
mejor, segundo = orden[0], orden[1]
orden2 = bateria[bateria.Semilla == 2026].sort_values("F1-macro", ascending=False).Modelo.tolist()

# t corregida de Nadeau-Bengio (semilla 42)
def t_corregida(a, b, razon=0.25):
    dif = a - b
    se = np.sqrt((1/len(dif) + razon) * dif.var(ddof=1))
    if se == 0: return dif.mean(), 1.0, 0.0
    return dif.mean(), 2*stats.t.sf(abs(dif.mean()/se), len(dif)-1), se*stats.t.ppf(0.975, len(dif)-1)
pruebas = []
for n in [segundo, "Línea base"]:
    m, p, h = t_corregida(pliegues[(42, mejor)], pliegues[(42, n)])
    pruebas.append([f"{mejor} vs {n}", m, m-h, m+h, p])
pruebas = pd.DataFrame(pruebas, columns=["Comparación", "Diferencia F1", "IC95 inf", "IC95 sup", "p"])

# ---------- 5. Optimización ----------
rejillas = {
 "Random Forest": {"sel__k": [4, 6, "all"], "clf__n_estimators": [100, 200], "clf__max_depth": [6, 10, None], "clf__min_samples_leaf": [5, 20]},
 "XGBoost": {"sel__k": [4, 6, "all"], "clf__n_estimators": [100, 300], "clf__max_depth": [3, 5], "clf__learning_rate": [0.03, 0.1]},
 "Regresión logística": {"sel__k": [4, 6, "all"], "clf__C": [0.01, 0.1, 1, 10]},
 "Árbol de decisión": {"sel__k": [4, 6, "all"], "clf__max_depth": [4, 6, 10], "clf__min_samples_leaf": [5, 20, 50]},
 "MLP": {"sel__k": [4, 6, "all"], "clf__alpha": [0.0001, 0.001, 0.01], "clf__hidden_layer_sizes": [(16,), (32, 16)]}}
t = time.time()
g = GridSearchCV(tuberia(modelos[mejor]), rejillas[mejor], scoring="f1_macro", n_jobs=-1,
                 cv=StratifiedKFold(3, shuffle=True, random_state=42)).fit(Xtr, ytr)
t_grid = time.time() - t
final = g.best_estimator_
entran = list(Xtr.columns[final.named_steps["sel"].get_support()])
pred, prob = final.predict(Xte), final.predict_proba(Xte)[:, 1]

# ---------- 6. Intervalos, McNemar y ablación ----------
rng = np.random.default_rng(42); yv = yte.values; boot = []
for _ in range(1000):
    i = rng.integers(0, len(yv), len(yv)); boot.append(f1_score(yv[i], pred[i], average="macro"))
ic = np.percentile(boot, [2.5, 97.5])
base_pred = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr).predict(Xte)
b = int(((pred == yv) & (base_pred != yv)).sum()); c = int(((pred != yv) & (base_pred == yv)).sum())
p_mc = stats.binomtest(b, b+c, 0.5).pvalue if b+c else 1.0
metricas = pd.DataFrame([["F1-macro", f1_score(yv, pred, average="macro")], ["IC95 inferior", ic[0]], ["IC95 superior", ic[1]],
    ["AUC-ROC", roc_auc_score(yv, prob)], ["PR-AUC", average_precision_score(yv, prob)], ["Prevalencia en prueba", yv.mean()],
    ["Precisión (desocupado)", precision_score(yv, pred)], ["Sensibilidad (desocupado)", recall_score(yv, pred)],
    ["F1-macro línea base", f1_score(yv, base_pred, average="macro")], ["McNemar p (vs línea base)", p_mc]], columns=["Métrica", "Valor"])

grupos = {"Completo": list(X.columns), "Sin ingeniería (solo originales)": BASE,
          "Sin edad derivada": [v for v in X if v not in ("joven", "edad_cuadrado", "mujer_joven")],
          "Sin educ_superior": [v for v in X if v != "educ_superior"],
          "Sin tiempo": [v for v in X if v not in ("anio", "mes_sen", "mes_cos")]}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
abl, ref = [], None
for n, cols in grupos.items():
    m = clone(final).set_params(sel__k="all")   # mismo modelo e hiperparámetros
    s = cross_validate(m, Xtr[cols], ytr, cv=cv, scoring="f1_macro", n_jobs=-1)["test_score"]
    if ref is None: ref = s
    dm, p, _ = t_corregida(s, ref)
    abl.append([n, len(cols), s.mean(), s.std(), dm, p])
ablacion = pd.DataFrame(abl, columns=["Configuración", "N.º variables", "F1-macro", "DE", "Cambio", "p"])

# ---------- 7. Matriz, costo y errores ----------
tn, fp, fn, tp = confusion_matrix(yv, pred, labels=[0, 1]).ravel()
costo = pd.DataFrame([["Verdaderos negativos", tn], ["Falsos positivos", fp], ["Falsos negativos", fn], ["Verdaderos positivos", tp],
    ["Verificaciones necesarias (VP+FP)", tp+fp], ["Verificaciones por desocupado hallado", round((tp+fp)/max(tp, 1), 1)],
    [f"Horas en falsos positivos ({MINUTOS_VERIFICACION} min c/u)", round(fp*MINUTOS_VERIFICACION/60)]], columns=["Concepto", "Valor"])
err = Xte.assign(real=yv, pred=pred)
err["grupo_edad"] = pd.cut(err.edad, [0, 28, 59, 200], labels=["hasta 28", "29-59", "60+"])
errores = []
for var in ["grupo_edad", "mujer", "educ_superior"]:
    if var not in err: continue
    for val, gdf in err.groupby(var, observed=True):
        neg, pos = gdf[gdf.real == 0], gdf[gdf.real == 1]
        errores.append([var, str(val), len(gdf), gdf.real.mean(), neg.pred.mean() if len(neg) else np.nan,
                        (1-pos.pred).mean() if len(pos) else np.nan])
errores = pd.DataFrame(errores, columns=["Variable", "Grupo", "n", "Prevalencia", "Tasa FP", "Tasa FN"])

# ---------- 8. SHAP y figuras ----------
fondo, muestra = Xtr.sample(min(100, len(Xtr)), random_state=42), Xte.sample(min(400, len(Xte)), random_state=42)
expl = shap.Explainer(lambda a: final.predict_proba(pd.DataFrame(a, columns=X.columns))[:, 1], fondo,
                      algorithm="permutation", seed=42)
sv = expl(muestra, max_evals=max(100, 2*X.shape[1]+1))
imp = pd.DataFrame({"Variable": X.columns, "|SHAP| medio": np.abs(sv.values).mean(0)}).sort_values("|SHAP| medio", ascending=False)
shap.summary_plot(sv.values, muestra, show=False); plt.tight_layout(); plt.savefig(f"{OUT}/shap.png", dpi=200); plt.close()
plt.figure(figsize=(5, 4)); cm = np.array([[tn, fp], [fn, tp]]); plt.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    plt.text(j, i, f"{v:,}", ha="center", va="center", color="white" if v > cm.max()/2 else "black")
plt.xticks([0, 1], ["Ocupado", "Desocupado"]); plt.yticks([0, 1], ["Ocupado", "Desocupado"])
plt.xlabel("Predicho"); plt.ylabel("Real"); plt.tight_layout(); plt.savefig(f"{OUT}/matriz.png", dpi=200); plt.close()

# ---------- 9. Hardware ----------
def cmd(c):
    try: return subprocess.check_output(c, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return ""
cpu = cmd("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2").strip() or platform.processor()
ram = os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES")/1024**3
gpu = cmd("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
pico = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
hw = pd.DataFrame([["Sistema operativo", platform.platform()], ["Procesador", cpu], ["Núcleos lógicos", os.cpu_count()],
    ["RAM total (GB)", round(ram, 1)], ["Memoria pico del proceso principal (GB)", round(pico, 2)],
    ["GPU disponible", gpu or "Ninguna"], ["Python", platform.python_version()], ["scikit-learn", sklearn.__version__],
    ["XGBoost", xgboost.__version__], ["SHAP", shap.__version__], ["Tiempo GridSearchCV (s)", round(t_grid, 1)]],
    columns=["Recurso", "Valor"])

# ---------- 10. Documento ----------
tf = pd.DataFrame([[v, *formulas[v], "Sí" if v in entran else "No"] for v in X.columns],
                  columns=["Variable", "Fórmula", "Tipo", "Pasa al modelo"])
espacio = pd.DataFrame([[k.split("__")[1], str(v), str(g.best_params_[k])] for k, v in rejillas[mejor].items()],
                       columns=["Hiperparámetro", "Valores explorados", "Mejor valor"])
doc = Document()
def H(t, n=2): doc.add_heading(t, n)
def P(t): doc.add_paragraph(t)
contador = [0]
def T(df, titulo):
    contador[0] += 1
    P(f"Tabla 8-{contador[0]}. {titulo}")
    tab = doc.add_table(rows=1, cols=df.shape[1]); tab.style = "Light Grid Accent 1"
    for i, col in enumerate(df.columns): tab.rows[0].cells[i].text = str(col)
    for fila in df.itertuples(index=False):
        for cell, v in zip(tab.add_row().cells, fila):
            cell.text = (f"{v:.4f}" if abs(v) >= 0.0001 or v == 0 else f"{v:.2e}") if isinstance(v, (float, np.floating)) else str(v)
    df.to_csv(f"{OUT}/tabla_8_{contador[0]}.csv", index=False)

H("8. Desarrollo y resultados", 1)
H("8.1 Desarrollo del Objetivo 2: Predicción de la condición de desempleo")
H("8.1.1 Ingeniería y selección de características", 3)
P("Los módulos de la GEIH se unieron por DIRECTORIO, SECUENCIA_P y ORDEN para cada año y mes. La población de análisis es la económicamente activa del dominio Pasto; la variable objetivo vale 1 si DSI = 1 y 0 si OCI = 1. La unidad es persona-mes y las cifras no están ponderadas por el factor de expansión.")
T(flujo, "Flujo de construcción de la base")
T(tf, "Variables, fórmulas y resultado de la selección")
T(tabla_mi, "Información mutua calculada en el conjunto de entrenamiento")
P(f"Método: SelectKBest con información mutua, dentro del pipeline. Criterio: el número k de variables se elige con el F1-macro medio de la validación cruzada del GridSearchCV (k = {g.best_params_['sel__k']}). Pasan al modelo: {', '.join(entran)}." + (f" Se descartaron por ser constantes: {', '.join(constantes)}." if constantes else ""))
H("8.1.2 Diseño de partición, validación repetida y pipeline sin fuga", 3)
P(f"Partición estratificada 80/20 (semilla 42): {len(Xtr):,} registros de entrenamiento y {len(Xte):,} de prueba. Validación cruzada estratificada 5x2 con las semillas 42 y 2026. La imputación, el escalado y la selección se ajustan solo con los pliegues de entrenamiento. Limitación: la GEIH es por hogares y la partición es aleatoria por registro, no agrupada por hogar.")
H("8.1.3 Entrenamiento de la batería de modelos", 3)
T(bateria, "Batería de modelos con dos semillas de validación cruzada")
dif = lambda s: pliegues[(s, mejor)].mean() - pliegues[(s, segundo)].mean()
P(f"Con la semilla 42 el primero es {mejor} y el segundo {segundo} (diferencia {dif(42):.4f}). Con la semilla 2026 la diferencia entre ambos es {dif(2026):.4f} y el primer lugar es para {orden2[0]}. " + ("El primer lugar se mantiene." if orden2[0] == mejor else "El primer lugar cambia, por lo que el orden no es estable."))
H("8.1.4 Optimización de hiperparámetros", 3)
T(espacio, f"Espacio de búsqueda y mejor configuración de {mejor}")
P(f"Mejor F1-macro en validación: {g.best_score_:.4f}. La selección del modelo se hizo con la semilla 42 y la búsqueda con 3 pliegues.")
H("8.1.5 Comparación de métricas, diagnóstico y ablación", 3)
T(metricas, "Desempeño en el conjunto de prueba")
doc.add_picture(f"{OUT}/matriz.png", width=Inches(4.5)); P("Figura 8-1. Matriz de confusión en prueba.")
T(ablacion.iloc[:2], "Ablación preliminar: con y sin ingeniería de características")
H("8.1.6 Hallazgos preliminares", 3)
gan = ablacion["F1-macro"].iloc[0]
P(f"El modelo {mejor} obtiene F1-macro de {metricas.Valor[0]:.4f} (IC95 {ic[0]:.4f} a {ic[1]:.4f}) frente a {metricas.Valor[8]:.4f} de la línea base. Frente a usar solo variables originales, la ingeniería cambia el F1-macro en {gan - ablacion['F1-macro'].iloc[1]:+.4f} (p = {ablacion.p.iloc[1]:.3f}).")
H("8.2 Desarrollo del siguiente objetivo: Rigor analítico y explicabilidad")
H("8.2.1 Pruebas de hipótesis estadísticas e intervalos de confianza", 3)
T(pruebas, "Prueba t corregida de Nadeau-Bengio (validación 5x2, semilla 42)")
P(f"La prueba de McNemar compara la exactitud del modelo final con la línea base en prueba: {b} aciertos exclusivos del modelo, {c} de la línea base, p = {p_mc:.3g}. Con clases desbalanceadas, la línea base puede tener mayor exactitud, así que la hipótesis se evalúa principalmente con F1-macro.")
H("8.2.2 Tabla de ablación completa", 3); T(ablacion, "Ablación por grupos de variables")
H("8.2.3 Importancia de variables y explicabilidad con SHAP", 3)
T(imp, "Importancia media absoluta SHAP")
doc.add_picture(f"{OUT}/shap.png", width=Inches(5.5))
P(f"Figura 8-2. Valores SHAP ({len(muestra)} registros de prueba). Las tres variables con mayor contribución son {', '.join(imp.Variable.head(3))}. SHAP describe cómo decide el modelo, no relaciones causales; las variables derivadas de la edad están correlacionadas y se reparten la importancia.")
H("8.2.4 Análisis de errores", 3); T(errores, "Tasas de error por subgrupo")
H("8.2.5 Traducción de resultados a recomendaciones de política pública", 3)
T(costo, "Matriz de confusión traducida a carga de verificación")
P(f"Usando el modelo como tamizaje, la entidad revisaría {tp+fp:,} registros para encontrar {tp:,} desocupados y dejaría sin detectar {fn:,}. Los {fp:,} falsos positivos equivalen a {fp*MINUTOS_VERIFICACION/60:,.0f} horas, bajo el supuesto de {MINUTOS_VERIFICACION} minutos por verificación. Las cifras son registros persona-mes del conjunto de prueba, no personas únicas. Se recomienda usar el modelo para priorizar orientación laboral y no para negar beneficios; revisar las diferencias de error entre subgrupos antes de implementarlo; y complementar la priorización con una verificación breve.")
H("Uso de hardware y entorno de cómputo", 2)
T(hw, "Recursos utilizados")
P(f"El proyecto se ejecutó en {platform.system()} con {os.cpu_count()} núcleos lógicos y {ram:.1f} GB de RAM. Los datos son tabulares y se cargan completos en memoria. La validación cruzada y el GridSearchCV se paralelizan sobre la CPU (n_jobs = -1): cada pliegue o combinación es independiente y puede correr en un núcleo distinto. No se usó GPU para el entrenamiento, ya que la configuración de XGBoost es de CPU y los modelos de scikit-learn no la utilizan. La optimización tomó {t_grid:.1f} segundos; los tiempos por modelo aparecen en la tabla de la batería. La memoria pico reportada corresponde al proceso principal, sin los procesos paralelos.")
doc.save(f"{OUT}/seccion_8.docx")
print("\nLISTO. Envíen la carpeta", OUT, "completa (o seccion_8.docx).")
