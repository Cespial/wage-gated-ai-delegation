"""Fase 02, tarea 2. Inventario de data/raw y data/processed: filas, columnas, años, países, clasificaciones, licencia. No lee datos al contexto.
Uso: .venv/bin/python -I scripts/02a_inventory.py  -> outputs/tables/data_inventory.csv y docs/data_inventory.md (se regenera; no editar a mano)"""
import csv, glob, gzip, hashlib, io, json, os, re, zipfile
import pandas as pd, xlrd
LIC = {  # verificado 2026-12-14 (URL); ver docs/references_verified.md §Licencias
 "ilostat": "CC BY 4.0 (desde 3 may 2023) — https://www.ilo.org/rights-and-permissions",
 "wdi": "CC BY 4.0 (+ términos de datasets; License_Type 'CC BY-4.0' en los 5 indicadores) — https://www.worldbank.org/ext/en/legal/terms-conditions/datasets",
 "adi": "CC BY 4.0 (Zenodo 10.5281/zenodo.23552918, campo license) — https://zenodo.org/api/records/23552918",
 "onet": "CC BY 4.0 — https://web.archive.org/web/20260413054034/https://www.onetcenter.org/license_db.html",
 "aei": "Datos CC BY, código MIT (README; la etiqueta HF dice 'mit') — https://huggingface.co/datasets/Anthropic/EconomicIndex/raw/main/README.md",
 "bls": "Dominio público EE. UU. — https://web.archive.org/web/20261212024131/https://www.bls.gov/bls/linksite.htm",
 "prices": "Páginas públicas; instantánea como evidencia, no se redistribuye",
 "ibs": "NO VERIFICADA (solo pide citar Hardy, Keister y Lewandowski 2018) — https://ibs.org.pl/en/resources/occupation-classifications-crosswalks-from-onet-soc-to-isco/",
 "derivado": "derivado de este proyecto (hereda licencias de sus insumos)"}
def lic(p):
    for k, s in (("ilostat", "ilostat"), ("wdi", "wdi"), ("/adi/", "adi"), ("onet", "onet"), ("/aei/", "aei"), ("oews", "bls"), ("crosswalks/ISCO", "bls"), ("prices", "prices"), ("processed", "derivado"), ("interim", "derivado")):
        if k in p: return LIC[s]
    return "NO VERIFICADA"
def resumen(d, cl=None):
    r = {"filas": len(d), "columnas": d.shape[1]}
    t = next((c for c in ("time", "anio", "year", "TIME_PERIOD") if c in d), None)
    if t is not None and pd.api.types.is_numeric_dtype(d[t]): r["anios"] = f"{int(d[t].min())}–{int(d[t].max())}"
    a = next((c for c in ("ref_area", "iso3", "Country Code") if c in d), None)
    if a: r["paises"] = d[a].nunique()
    cl = [c for c in d if c.startswith("classif")] if cl is None else cl
    if cl: r["clasificacion"] = "; ".join(sorted({re.sub(r"_[^_]*$", "", str(v)) for c in cl for v in d[c].dropna().unique()}))[:160]
    return r
F = []
def add(p, **k): F.append({"archivo": p, "MB": round(os.path.getsize(p) / 1e6, 2), "licencia": lic(p), **k})
for p in sorted(glob.glob("data/raw/ilostat/*.csv.gz")): add(p, **resumen(pd.read_csv(p, low_memory=False)))
for p in sorted(glob.glob("data/raw/ilostat/metadata/*.csv")): add(p, **resumen(pd.read_csv(p), cl=[]))
for p in sorted(glob.glob("data/raw/wdi/*.zip")):
    z = zipfile.ZipFile(p); n = [x for x in z.namelist() if x.startswith("API_")][0]; d = pd.read_csv(io.BytesIO(z.read(n)), skiprows=4)
    y = [int(c) for c in d if c.isdigit() and d[c].notna().any()]; add(p, filas=len(d), columnas=d.shape[1], anios=f"{min(y)}–{max(y)}", paises=d["Country Code"].nunique(), clasificacion=f"ISO3 + agregados; indicador {d['Indicator Code'].iat[0]}")
for p in glob.glob("data/raw/wdi/*.json"): j = json.load(open(p))[1]; add(p, filas=len(j), columnas=len(j[0]), paises=len(j), clasificacion="ISO3; incomeLevel (FY actual)")
R = "data/raw/adi/release_v2026.1/"
for f in ("adi_isco", "adi_pais", "adi_tarea"): d = pd.read_csv(R + f + ".csv"); add(R + f + ".csv", **resumen(d, cl=[]), clasificacion={"adi_isco": "ISCO-08 4 díg. (433)", "adi_pais": "ISO3; ISCO 2d/1d; grupo de ingreso WB FY2026", "adi_tarea": "O*NET 30.2 Task ID"}[f])
for f in ("ratings_sonnet.jsonl.gz", "ratings_haiku.jsonl.gz"): add(R + f, filas=sum(1 for _ in gzip.open(R + f)), clasificacion="O*NET Task ID; rúbrica v1")
add("data/raw/adi/rubrica_v1.md", clasificacion="SHA-256 " + hashlib.sha256(open("data/raw/adi/rubrica_v1.md", "rb").read()).hexdigest()[:16] + "…")
add("data/raw/adi/delegation-divide-v2026.1.zip", clasificacion="repositorio completo del ADI (código y datos derivados)")
for p in sorted(glob.glob("data/raw/onet/*.zip")):
    z = zipfile.ZipFile(p); ts = [n for n in z.namelist() if n.endswith("Task Statements.txt")][0]; d = pd.read_csv(z.open(ts), sep="\t")
    add(p, filas=len(d), columnas=d.shape[1], clasificacion=f"O*NET-SOC 2019 ({d['O*NET-SOC Code'].nunique()} ocupaciones con tareas); {len(z.namelist())} archivos; filas = Task Statements")
for p in glob.glob("data/raw/aei/**/*.csv", recursive=True): d = pd.read_csv(p); add(p, **resumen(d, cl=[]), clasificacion="; ".join(d.columns[:4]))
add("data/raw/aei/release_2026_06_26/data_documentation.md", clasificacion="documentación")
sh = xlrd.open_workbook("data/raw/crosswalks/ISCO_SOC_Crosswalk.xls").sheet_by_index(0); add("data/raw/crosswalks/ISCO_SOC_Crosswalk.xls", filas=sh.nrows - 7, columnas=sh.ncols, clasificacion="ISCO-08 ↔ SOC 2010 (BLS, ago 2012, act. jun 2015); 2 hojas")
add("data/raw/oews/oesm25all.zip", filas="ver oews_quality.json (830 ocup. detalladas nacionales)", anios="2025 (mayo)", paises=1, clasificacion="SOC 2018; NAICS; áreas EE. UU.")
for p in sorted(glob.glob("data/raw/prices/*.html")): add(p, clasificacion="HTML crudo")
for p in sorted(glob.glob("data/processed/*")):
    d = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p); add(p, **resumen(d, cl=[]))
T = pd.DataFrame(F); T.to_csv("outputs/tables/data_inventory.csv", index=False)
md = ["# Inventario de datos (generado por `scripts/02a_inventory.py`; no editar a mano)", "",
      "Fecha: 2026-12-14. Las instantáneas vivas (ILOSTAT, WDI, precios) llevan la fecha en el nombre; hashes en `data/raw/SHA256_MANIFEST.txt` (`./scripts/download_data.sh --verify`).",
      "Licencias verificadas el 14 dic 2026 (URL en la columna). `data/raw/` y `data/processed/` no se versionan (`.gitignore`).", "",
      "| Archivo | MB | Filas | Col. | Años | Países | Clasificación / nota | Licencia |", "|---|---|---|---|---|---|---|---|"]
for r in T.astype(object).where(T.notna(), "").itertuples(): md.append(f"| `{r.archivo.replace('data/raw/', '').replace('_2026-12-14', '')}` | {r.MB} | {r.filas} | {r.columnas} | {r.anios} | {r.paises} | {r.clasificacion} | {r.licencia} |")
md += ["", "Notas", "- ILOSTAT: `classif1` mezcla ISCO-08 y ISCO-88; los scripts usan solo `*_ISCO08_*`. `obs_status`: B = ruptura de serie, U = poco fiable (diccionario guardado en `data/interim/ilostat_dic_obs_status_2026-12-14.csv`). Valores de empleo en miles.",
       "- `ref_area` de ILOSTAT ya usa ISO3: los 146 países del ADI están en el diccionario de ILOSTAT y en la lista del Banco Mundial; no hubo que armonizar códigos (0 discrepancias de grupo de ingreso ADI vs WDI de hoy). 9 países del ADI no tienen ninguna serie OC2 (CMR, CUW, KOR, LCA, MDA, PRI, PRY, QAT, TCD).",
       "- EE. UU.: OEWS mayo 2025 usa SOC 2018; la equivalencia de BLS usa SOC 2010; el puente SOC 2018→2010 es el de O*NET-SOC 2019↔2010 que trae el ADI (`datos/crosswalks/onet_2010_to_2019.csv`).",
       "- Microdatos de encuestas nacionales: ninguno descargado (ver `docs/level_b_countries.md`)."]
open("docs/data_inventory.md", "w").write("\n".join(md) + "\n"); print(T[["archivo", "filas", "anios", "paises"]].to_string())
