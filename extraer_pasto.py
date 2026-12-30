# Extrae los registros de Pasto (AREA 52) de los microdatos GEIH 2020-2025.
# Uso en Windows:  python extraer_pasto.py   (o  python extraer_pasto.py "ruta\de\la\carpeta")
# No necesita instalar librerías y no modifica los archivos originales.
import csv, gzip, io, os, re, sys, zipfile

CARPETA = sys.argv[1] if len(sys.argv) > 1 else "Dataset 2020  - 2025"
SALIDA = os.path.join(os.path.expanduser("~"), "Downloads", "pasto_extraido.zip")
COLS = ["DIRECTORIO","SECUENCIA_P","ORDEN","HOGAR","DPTO","AREA","CLASE","MES","PER","PERIODO",
        "P6040","P6020","P3271","P6210","P6210S1","P3042","P6050","P6070","P6170",
        "OCI","DSI","INI","FT","FEX_C","FEX_C18","FEX_C_2011"]
omitidos = []
csv.field_size_limit(10**7)

def archivos():
    """Recorre carpetas y ZIP (incluso ZIP dentro de ZIP) y entrega (ruta, función que abre el CSV)."""
    def de_zip(z, ruta):
        for n in z.namelist():
            r = ruta + "|" + n
            if n.lower().endswith((".csv", ".txt")):
                yield r, (lambda z=z, n=n: z.open(n))
            elif n.lower().endswith(".zip"):
                try: yield from de_zip(zipfile.ZipFile(io.BytesIO(z.read(n))), r)
                except Exception as e: omitidos.append((r, str(e)))
            elif not n.endswith("/"):
                omitidos.append((r, "formato no leído"))
    for base, _, nombres in os.walk(CARPETA):
        for n in nombres:
            ruta = os.path.join(base, n); corta = os.path.relpath(ruta, CARPETA)
            if n.lower().endswith((".csv", ".txt")):
                yield corta, (lambda ruta=ruta: open(ruta, "rb"))
            elif n.lower().endswith(".zip"):
                try: yield from de_zip(zipfile.ZipFile(ruta), corta)
                except Exception as e: omitidos.append((corta, str(e)))
            else:
                omitidos.append((corta, "formato no leído"))

def filas(abrir):
    """Entrega cada fila como diccionario con las columnas en mayúscula."""
    with abrir() as f:
        muestra = f.read(20000)
    try: muestra.decode("utf-8-sig"); cod = "utf-8-sig"
    except UnicodeDecodeError as e: cod = "utf-8-sig" if e.start > len(muestra) - 5 else "latin-1"
    primera = muestra.decode(cod, "replace").splitlines()[0]
    sep = max([";", ",", "\t", "|"], key=primera.count)
    with abrir() as f:
        lector = csv.reader(io.TextIOWrapper(f, encoding=cod, errors="replace", newline=""), delimiter=sep)
        cab = [c.strip().strip('"').upper().lstrip("\ufeff") for c in next(lector)]
        for fila in lector:
            yield dict(zip(cab, fila))

def num(v):
    return (v or "").strip().removesuffix(".0")

if not os.path.isdir(CARPETA):
    sys.exit("No encuentro la carpeta: " + CARPETA + '\nEjecuta: python extraer_pasto.py "ruta correcta"')

lista = list(archivos())
if not lista: sys.exit("No hay archivos CSV, TXT o ZIP en la carpeta.")

print("Paso 1 de 2: identificando las viviendas de Pasto...")
claves = set()
for i, (ruta, abrir) in enumerate(lista, 1):
    print(f"  {i}/{len(lista)}", end="\r")
    try:
        for r in filas(abrir):
            if num(r.get("AREA")) == "52" and r.get("DIRECTORIO"):
                claves.add(num(r["DIRECTORIO"]))
    except Exception as e: omitidos.append((ruta, str(e)))

print("\nPaso 2 de 2: extrayendo registros...")
inventario = [["archivo", "filas_extraidas", "columnas_encontradas"]]; total = 0
with zipfile.ZipFile(SALIDA, "w", zipfile.ZIP_DEFLATED) as zout:
    with zout.open("pasto.csv", "w", force_zip64=True) as bruto:
        txt = io.TextIOWrapper(bruto, encoding="utf-8", newline="")
        w = csv.writer(txt); w.writerow(COLS + ["archivo_origen"])
        for i, (ruta, abrir) in enumerate(lista, 1):
            print(f"  {i}/{len(lista)}", end="\r")
            n = 0; vistas = []
            try:
                for r in filas(abrir):
                    if not vistas: vistas = [c for c in COLS if c in r]
                    if "ORDEN" not in r: break          # archivos de vivienda: no son de personas
                    if num(r.get("DIRECTORIO")) in claves and num(r.get("AREA")) in ("52", ""):
                        w.writerow([(r.get(c) or "").strip() for c in COLS] + [ruta]); n += 1
            except Exception as e: omitidos.append((ruta, str(e)))
            inventario.append([ruta, n, " ".join(vistas)]); total += n
        txt.flush(); txt.detach()
    for nombre, datos in [("inventario.csv", inventario), ("omitidos.csv", [["archivo","motivo"]] + omitidos)]:
        b = io.StringIO(); csv.writer(b).writerows(datos); zout.writestr(nombre, b.getvalue())
print(f"\nListo: {total:,} filas. Archivos no leídos: {len(omitidos)}")
print("Sube este archivo:", SALIDA, f"({os.path.getsize(SALIDA)/1e6:.1f} MB)")
