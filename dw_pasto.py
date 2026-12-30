"""Data Warehouse (esquema estrella) de la PEA de Pasto, GEIH 2020-2025.
Uso: python dw_pasto.py base_pasto_completa.csv
Salida: dw_pasto.db (SQLite). Usa la misma base que pipeline_2020_2025.py."""
import sys, sqlite3
import numpy as np, pandas as pd

# 1. EXTRACCIÓN: base persona-mes urbana ya unida y armonizada (2020-2025)
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "base_pasto_completa.csv")
assert not d.duplicated(["anio","MES","DIRECTORIO","SECUENCIA_P","ORDEN"]).any()
assert not ((d.OCI == 1) & (d.DSI == 1)).any()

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
niveles = {1:"Ninguno",2:"Preescolar",3:"Básica primaria",4:"Básica secundaria",5:"Media",6:"Superior",9:"Sin dato"}
d["id_educacion"] = d.nivel.fillna(9).astype(int)
dim_educacion = pd.DataFrame([[k,v,"Sí" if k == 6 else ("Sin dato" if k == 9 else "No")] for k,v in niveles.items()],
                             columns=["id_educacion","nivel_educativo","educacion_superior"])
t = pd.DataFrame({"id_territorio":[1], "DPTO":[52], "AREA":[52], "CLASE":[1], "municipio":["San Juan de Pasto"]})
d["id_territorio"] = 1
hecho = pd.DataFrame({"id_tiempo":d.id_tiempo, "id_sexo":d.sexo.astype(int), "id_edad":d.id_edad,
    "id_educacion":d.id_educacion, "id_territorio":d.id_territorio,
    "directorio":d.DIRECTORIO.astype("int64"), "secuencia_p":d.SECUENCIA_P.astype(int), "orden":d.ORDEN.astype(int),
    "ocupado":(d.OCI == 1).astype(int), "desocupado":(d.DSI == 1).astype(int),
    "factor_expansion":d.FEX_C18})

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
 directorio INT, secuencia_p INT, orden INT, ocupado INT, desocupado INT, factor_expansion REAL,
 PRIMARY KEY (id_tiempo, directorio, secuencia_p, orden));
CREATE VIEW vw_desocupacion AS SELECT t.anio, t.mes, s.sexo, e.grupo_edad, ed.educacion_superior,
 h.ocupado, h.desocupado, h.factor_expansion FROM hecho_persona_mes h JOIN dim_tiempo t USING(id_tiempo) JOIN dim_sexo s USING(id_sexo)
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
