# Desempleo en San Juan de Pasto, 2020-2025

Data Warehouse, modelos de clasificación y tablero con microdatos de la GEIH (DANE).

## Orden de ejecución
1. `python extraer_pasto.py "carpeta de microdatos"`: extrae Pasto y genera `pasto_extraido.zip` (contiene `pasto.csv`).
2. `python unir_pasto.py pasto.csv`: une los módulos y genera `base_pasto_completa.csv`.
3. `python pipeline_2020_2025.py base_pasto_completa.csv`: modelos, pruebas estadísticas y SHAP.
4. `python dw_pasto.py base_pasto_completa.csv`: Data Warehouse `dw_pasto.db`.
5. `python experimento_hogar.py`: experimento con variables del hogar (requiere `dw_pasto.db`).

El tablero es `tablero-desempleo-pasto.html`: descárgalo y ábrelo en el navegador.
Las tablas y figuras del modelo principal están en `resultados_2020_2025/`.

Nota: el extractor no leyó septiembre de 2021, que se obtuvo por separado. Sin ese archivo,
el paso 2 reproduce 75.231 de los 76.182 registros. Los microdatos no se publican.

## Historial
`01_ETL_Limpieza_Pasto.py`, `02_EDA_Modelado_Desempleo.ipynb`, `aca3_pipeline.py`, `tabla_8_*.csv`,
`experiments.csv`, `metricas_por_particion.csv`, `matriz.png`, `shap.png` y `seccion_8.docx` en la raíz
corresponden a versiones anteriores (ACA 2 y ACA 3 con 2022-2025). No son los resultados vigentes.
