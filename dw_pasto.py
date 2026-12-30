"""Data Warehouse (esquema estrella) de la PEA de Pasto, GEIH 2022-2025.
Uso: python dw_pasto.py Pasto_dataset_consolidado.csv
Salida: dw_pasto.db (SQLite). Mismas reglas de limpieza que aca3_pipeline.py."""
import sys, sqlite3
import numpy as np, pandas as pd

crudo = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "Pasto_dataset_consolidado.csv", low_memory=False)
llaves = ["DIRECTORIO", "SECUENCIA_P", "ORDEN"]
# 1. EXTRACCIÓN Y TRANSFORMACIÓN
for c in llaves + ["DPTO","AREA","CLASE","P6040","P3271","P3042","OCI","DSI","PER","PERIODO","MES","P6800","INGLABO"]:
    crudo[c] = pd.to_numeric(crudo[c], errors="coerce")
anio = pd.Series(np.nan, index=crudo.index)
for c in ["PER", "PERIODO"]:
    v = crudo[c]; v = v.where(v < 3000, v // 100); v = v.where(v < 3000, v // 100)
    anio = anio.fillna(v.where(v.between(2020, 2025)))
crudo["anio"] = anio
mapa = crudo.dropna(subset=["anio"]).groupby(["DIRECTORIO","MES"])["anio"].agg(["min","max"])
mapa = mapa[mapa["min"] == mapa["max"]]["min"]
crudo["anio"] = crudo["anio"].fillna(pd.Series(mapa.reindex(pd.MultiIndex.from_frame(crudo[["DIRECTORIO","MES"]])).values, index=crudo.index))
p = crudo[crudo.anio.notna()].drop(columns="archivo_origen").groupby(["anio","MES"]+llaves, as_index=False).first()
d = p[p.anio.between(2022,2025) & (p.AREA == 52) & ((p.OCI == 1) | (p.DSI == 1))].copy()
assert not ((d.OCI == 1) & (d.DSI == 1)).any(), "Persona ocupada y desocupada a la vez"
d["anio"] = d.anio.astype(int); d["MES"] = d.MES.astype(int)

# 2. DIMENSIONES
meses = "Enero Febrero Marzo Abril Mayo Junio Julio Agosto Septiembre Octubre Noviembre Diciembre".split()
d["id_tiempo"] = d.anio*100 + d.MES
dim_tiempo = d[["id_tiempo","anio","MES"]].drop_duplicates().sort_values("id_tiempo").rename(columns={"MES":"mes"})
dim_tiempo["nombre_mes"] = [meses[m-1] for m in dim_tiempo.mes]
dim_tiempo["trimestre"] = (dim_tiempo.mes-1)//3 + 1
dim_sexo = pd.DataFrame({"id_sexo":[1,2], "sexo":["Hombre","Mujer"]})
d["id_edad"] = d.P6040.astype(int)
dim_edad = pd.DataFrame({"id_edad": sorted(d.id_edad.unique())}); dim_edad["edad"] = dim_edad.id_edad
dim_edad["grupo_edad"] = np.select([dim_edad.edad <= 28, dim_edad.edad <= 59], ["Hasta 28","29 a 59"], "60 o más")
niveles = {1:"Ninguno",2:"Preescolar",3:"Básica primaria",4:"Básica secundaria",5:"Media académica",6:"Media técnica",
           7:"Normalista",8:"Técnica profesional",9:"Tecnológica",10:"Universitaria",11:"Especialización",12:"Maestría",13:"Doctorado",99:"No sabe / no informa"}
d["id_educacion"] = d.P3042.fillna(99).astype(int)
dim_educacion = pd.DataFrame([[k,v,"Sí" if 8 <= k <= 13 else ("Sin dato" if k == 99 else "No")] for k,v in niveles.items()],
                             columns=["id_educacion","nivel_educativo","educacion_superior"])
t = d[["DPTO","AREA","CLASE"]].drop_duplicates().reset_index(drop=True); t.insert(0,"id_territorio", t.index+1)
d = d.merge(t, on=["DPTO","AREA","CLASE"], how="left")
t["municipio"] = "San Juan de Pasto"
hecho = pd.DataFrame({"id_tiempo":d.id_tiempo, "id_sexo":d.P3271.astype(int), "id_edad":d.id_edad,
    "id_educacion":d.id_educacion, "id_territorio":d.id_territorio,
    "directorio":d.DIRECTORIO.astype("int64"), "secuencia_p":d.SECUENCIA_P.astype(int), "orden":d.ORDEN.astype(int),
    "ocupado":(d.OCI == 1).astype(int), "desocupado":(d.DSI == 1).astype(int),
    "horas_semana":d.P6800, "ingreso_laboral":d.INGLABO})

# 3. CARGA con integridad referencial
con = sqlite3.connect("dw_pasto.db"); con.execute("PRAGMA foreign_keys = ON")
con.executescript("""
DROP VIEW IF EXISTS vw_desocupacion; DROP TABLE IF EXISTS hecho_persona_mes;
DROP TABLE IF EXISTS dim_tiempo; DROP TABLE IF EXISTS dim_sexo; DROP TABLE IF EXISTS dim_edad;
DROP TABLE IF EXISTS dim_educacion; DROP TABLE IF EXISTS dim_territorio;
CREATE TABLE dim_tiempo(id_tiempo INTEGER PRIMARY KEY, anio INT NOT NULL, mes INT NOT NULL, nombre_mes TEXT, trimestre INT);
CREATE TABLE dim_sexo(id_sexo INTEGER PRIMARY KEY, sexo TEXT NOT NULL);
CREATE TABLE dim_edad(id_edad INTEGER PRIMARY KEY, edad INT NOT NULL, grupo_edad TEXT NOT NULL);
CREATE TABLE dim_educacion(id_educacion INTEGER PRIMARY KEY, nivel_educativo TEXT NOT NULL, educacion_superior TEXT);
CREATE TABLE dim_territorio(id_territorio INTEGER PRIMARY KEY, DPTO INT, AREA INT, CLASE INT, municipio TEXT);
CREATE TABLE hecho_persona_mes(
 id_tiempo INT NOT NULL REFERENCES dim_tiempo, id_sexo INT NOT NULL REFERENCES dim_sexo,
 id_edad INT NOT NULL REFERENCES dim_edad, id_educacion INT NOT NULL REFERENCES dim_educacion,
 id_territorio INT NOT NULL REFERENCES dim_territorio,
 directorio INT, secuencia_p INT, orden INT, ocupado INT, desocupado INT, horas_semana REAL, ingreso_laboral REAL,
 PRIMARY KEY (id_tiempo, directorio, secuencia_p, orden));
CREATE VIEW vw_desocupacion AS SELECT t.anio, t.mes, s.sexo, e.grupo_edad, ed.educacion_superior,
 h.ocupado, h.desocupado FROM hecho_persona_mes h JOIN dim_tiempo t USING(id_tiempo) JOIN dim_sexo s USING(id_sexo)
 JOIN dim_edad e USING(id_edad) JOIN dim_educacion ed USING(id_educacion);
""")
for nombre, tabla in [("dim_tiempo",dim_tiempo),("dim_sexo",dim_sexo),("dim_edad",dim_edad),
                      ("dim_educacion",dim_educacion),("dim_territorio",t),("hecho_persona_mes",hecho)]:
    tabla.to_sql(nombre, con, if_exists="append", index=False)
con.commit()

# 4. VALIDACIÓN
assert con.execute("SELECT COUNT(*) FROM hecho_persona_mes").fetchone()[0] == len(d)
assert con.execute("SELECT COUNT(*) FROM vw_desocupacion").fetchone()[0] == len(d)
assert not con.execute("PRAGMA foreign_key_check").fetchall()
for nombre in ["dim_tiempo","dim_sexo","dim_edad","dim_educacion","dim_territorio","hecho_persona_mes"]:
    print(nombre, con.execute(f"SELECT COUNT(*) FROM {nombre}").fetchone()[0])
for col in ["anio","sexo","grupo_edad","educacion_superior"]:
    print(pd.read_sql(f"SELECT {col}, COUNT(*) registros, SUM(desocupado) desocupados, ROUND(100.0*AVG(desocupado),2) tasa FROM vw_desocupacion GROUP BY {col}", con).to_string(index=False))
print(pd.read_sql("SELECT anio,mes,COUNT(*) n FROM vw_desocupacion GROUP BY anio,mes", con).pivot(index="anio",columns="mes",values="n").to_string())
print("Total desocupados %:", con.execute("SELECT 100.0*AVG(desocupado) FROM hecho_persona_mes").fetchone()[0])

# 5. SERIE OFICIAL 2020-2025 (cifras publicadas; no se calculan con los microdatos)
# Tasa de desocupación de Pasto, trimestre octubre-diciembre
OFICIAL = [(2020,14.5,"DNP-DEE con datos DANE (11,1 de 2021 más 3,4 p.p.)"),(2021,11.1,"DNP-DEE con datos DANE"),
 (2022,11.1,"DANE, comunicado diciembre 2023"),(2023,9.4,"DANE, comunicado diciembre 2023"),
 (2024,9.5,"DANE, resultados diciembre 2024"),(2025,8.2,"DNP-DEE con datos DANE, IV trimestre 2025")]
con.execute("DROP TABLE IF EXISTS hecho_tasa_oficial")
con.execute("CREATE TABLE hecho_tasa_oficial(anio INTEGER PRIMARY KEY, periodo TEXT, tasa_desocupacion REAL NOT NULL, fuente TEXT NOT NULL)")
con.executemany("INSERT INTO hecho_tasa_oficial VALUES(?, 'Oct-Dic', ?, ?)", OFICIAL); con.commit()
print(pd.read_sql("SELECT * FROM hecho_tasa_oficial", con).to_string(index=False))
