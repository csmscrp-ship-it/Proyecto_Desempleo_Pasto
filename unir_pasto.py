"""Une módulos y armoniza variables (GEIH Pasto 2020-2025): genera base_pasto_completa.csv.
Uso: python unir_pasto.py pasto.csv [septiembre2021_pasto.csv]
El segundo archivo es opcional: filas de septiembre de 2021, con las mismas columnas que pasto.csv
(extraer_pasto.py no las pudo leer y se obtuvieron por separado)."""
import sys
import numpy as np, pandas as pd

d = pd.concat([pd.read_csv(r, low_memory=False, dtype=str) for r in sys.argv[1:] or ['pasto.csv']], ignore_index=True)
d['anio'] = d.archivo_origen.str.extract(r'[\\/](20\d\d)[\\/]')[0].astype(int)   # año según la carpeta
llaves = ['anio', 'MES', 'DIRECTORIO', 'SECUENCIA_P', 'ORDEN']
cols = ['AREA', 'CLASE', 'P6040', 'P6020', 'P3271', 'P6210', 'P3042', 'FEX_C', 'FEX_C18', 'OCI', 'DSI']
for c in llaves[1:] + cols:                # algunos archivos usan coma como separador de miles
    d[c] = pd.to_numeric(d[c].astype(str).str.replace(',', '', regex=False) if c in llaves else d[c], errors='coerce')

# Una fila por persona-mes: primer valor no vacío entre módulos
p = d.groupby(llaves, as_index=False)[cols].first()
p = p[(p.AREA == 52) & (p.CLASE != 2) & ((p.OCI == 1) | (p.DSI == 1))].copy()   # Pasto urbano, población activa

p['sexo'] = p.P3271.fillna(p.P6020)        # P3271 desde 2022; P6020 antes
# Nivel en la escala de P6210 (1 a 6); P3042 se agrupa: 5-7 media, 8-13 superior
mapa = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 5, 7: 5, 8: 6, 9: 6, 10: 6, 11: 6, 12: 6, 13: 6}
p['nivel'] = np.where(p.anio >= 2022, p.P3042.map(mapa), p.P6210.where(p.P6210.between(1, 6)))
p['FEX_C18'] = p.FEX_C18.fillna(p.FEX_C)   # factor de expansión (FEX_C en parte de 2020)

salida = ['anio', 'MES', 'DIRECTORIO', 'SECUENCIA_P', 'ORDEN', 'CLASE', 'P6040', 'sexo', 'nivel', 'OCI', 'DSI', 'FEX_C18']
p[salida].to_csv('base_pasto_completa.csv', index=False)
print(f'{len(p):,} registros, {p.groupby(["anio", "MES"]).ngroups} meses')
