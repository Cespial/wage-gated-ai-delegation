"""Fase 04. Pares tarea-ISCO SIN colapsar los enlaces SOC (interfaz I3) y metadatos de tarea (plan 05 §1). Solo O*NET y equivalencias: ni calificaciones,
ni salarios, ni países. La capa 2 del bootstrap necesita cada enlace; adi_pairs_isco_task.parquet ya trae el 1/k absorbido en `peso`.
Uso: .venv/bin/python -I scripts/04c_pairs_links.py --base {BLS,IBS} --out-dir DIR --autorizacion-pa1 "<cita literal de docs/decisions.md>"
  --base (PN-1, sin valor por defecto): el preregistro §5 fija BLS, pero adi_pairs_isco_task.parquet se construyó con el IBS; solo con IBS se reproduce a 1e-12.
  --autorizacion-pa1: PA-1 se resolvió el 18 dic 2026; hay que citar su línea de decisions.md y, sin ella, el script no lee nada.
Salidas: pairs_links.parquet (isco08, soc, onet_soc, task_id, w_ot, k_enlaces, imputado, isco_origen, base), tasks_meta.parquet (task_id, onet_soc, tipo_actividad), pairs_links_report.json.
Las reglas copian 02c (puente O*NET 2019 -> SOC 2010, pesos importancia x frecuencia, imputación por hermanos) y 03b (tipo de actividad)."""
import sys; sys.dont_write_bytecode = True
import argparse, glob, json, os, re, zipfile
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{ROOT}/analysis")
import wd_inputs as WI
NUEVAS = {"15-1299.04": 151199, "15-1299.05": 151199, "15-1299.06": 151199, "15-1299.07": 151199}   # 02c
MILITAR = {"0110", "0210", "0310"}
GWA = {"4.A.1": "informacion_entrada", "4.A.2": "procesos_mentales", "4.A.3": "produccion_trabajo", "4.A.4": "interaccion"}

def pesos_tarea(ts, tr):
    """Importancia x frecuencia normalizada por O*NET-SOC; tareas sin dato: mediana (02c §3)."""
    k = ["O*NET-SOC Code", "Task ID"]; im = tr[tr["Scale ID"] == "IM"].groupby(k)["Data Value"].mean().rename("imp"); ft = tr[tr["Scale ID"] == "FT"].copy()
    ft["p"] = ft["Data Value"] * pd.to_numeric(ft["Category"], errors="coerce"); ft = (ft.groupby(k).p.sum() / 100).rename("fre")
    t = ts[k].merge(im.reset_index(), how="left", on=k).merge(ft.reset_index(), how="left", on=k); t["imp"] = t.imp.fillna(t.imp.median()); t["fre"] = t.fre.fillna(t.fre.median()); t["pt"] = t.imp * t.fre
    t["pt"] /= t.groupby("O*NET-SOC Code").pt.transform("sum"); return t.rename(columns={"O*NET-SOC Code": "onet_soc", "Task ID": "task_id"})[["onet_soc", "task_id", "pt"]]

def puente(w, base):
    """w: onet19, soc10. base: soc10, isco08. Devuelve un enlace por fila: onet_soc, soc, isco08, k_enlaces, n_soc (nº de SOC 2010 del O*NET-SOC)."""
    b = base.drop_duplicates(["soc10", "isco08"]).copy(); b["k_enlaces"] = b.groupby("soc10").isco08.transform("nunique"); con = set(b.soc10)
    def r(c):
        if c in con: return c
        for k in [c // 10 * 10 + 9] + sorted(k for k in con if k // 10 == c // 10) + sorted(k for k in con if k // 100 == c // 100):
            if k in con: return k
        return c
    v = w[["onet19", "soc10"]].copy(); v["soc10"] = v.soc10.map(r); v = pd.concat([v, pd.DataFrame([(k, s) for k, s in NUEVAS.items() if k not in set(v.onet19)], columns=["onet19", "soc10"])], ignore_index=True)
    p = v.drop_duplicates(["onet19", "soc10"]).merge(b, on="soc10"); p["n_soc"] = p.groupby("onet19").soc10.transform("nunique"); p["soc"] = p.soc10.map("{:06d}".format); return p.rename(columns={"onet19": "onet_soc"})[["onet_soc", "soc", "isco08", "k_enlaces", "n_soc"]]

def enlaces(t, p, universo):
    """Une tareas y enlaces con base 1/k, normaliza por ISCO-4 e imputa los ISCO-4 del universo sin tareas con sus hermanos de 3 (o 2) dígitos."""
    L = t.merge(p, on="onet_soc"); L["w_ot"] = L.pt / L.k_enlaces / L.n_soc; L["w_ot"] /= L.groupby("isco08").w_ot.transform("sum"); L["imputado"], L["isco_origen"] = False, L.isco08
    L = L[["isco08", "soc", "onet_soc", "task_id", "w_ot", "k_enlaces", "imputado", "isco_origen"]]; hay = sorted(L.isco08.unique()); X = []
    for g in sorted(set(universo) - set(hay) - MILITAR):
        h = [x for x in hay if x[:3] == g[:3]] or [x for x in hay if x[:2] == g[:2]]
        if not h: raise WI.Rechazo(f"ISCO {g} sin hermanos de los que imputar")
        z = L[L.isco08.isin(h)].copy(); z["isco08"], z["imputado"], z["w_ot"] = g, True, z.w_ot / len(h); X.append(z)
    return pd.concat([L, *X], ignore_index=True)

def colapsar(L): return L.groupby(["isco08", "task_id"], as_index=False).agg(peso=("w_ot", "sum"), imputado=("imputado", "max"))

def diferencia(L, pares):
    """Máxima diferencia de peso frente a adi_pairs_isco_task, ISCO-4 afectados y pares en un solo lado."""
    z = colapsar(L).merge(pares, on=["isco08", "task_id"], how="outer", suffixes=("", "_ref"), indicator=True); d = (z.peso.fillna(0) - z.peso_ref.fillna(0)).abs()
    return {"max_dif": float(d.max()), "isco_afectados": sorted(z.isco08[d > 1e-12].unique()), "pares_en_un_solo_lado": int((z._merge != "both").sum()), "imputados_iguales": bool((z.imputado == z.imputado_ref)[z._merge == "both"].all())}

def tipo_actividad(ids, td, dr):
    """Regla de 03b: categoría GWA de primer nivel más frecuente entre los DWA de la tarea; empate -> menor código."""
    x = td.merge(dr[["DWA ID", "Element ID"]], on="DWA ID", how="left"); x["g"] = x["Element ID"].str[:5]; c = x.groupby(["Task ID", "g"]).size().rename("n").reset_index().sort_values(["Task ID", "n", "g"], ascending=[True, False, True])
    return pd.Series(ids).map(c.drop_duplicates("Task ID").set_index("Task ID").g.map(GWA)).fillna("sin_dwa").to_numpy()

def autorizado(cita, texto, pa="PA-1"):
    """La cita debe aparecer literalmente en una línea de decisions.md que nombre esa decisión (PA-1 no vale por PA-10...PA-18)."""
    if not cita or len(cita) < 25 or not any(cita in l and re.search(rf"\b{re.escape(pa)}\b", l) for l in texto.splitlines()): raise WI.Rechazo(f"{pa} no está resuelta en docs/decisions.md (la cita no aparece en una línea con {pa})")

VETO_SALIDA = tuple(v for v in WI.VETO_ESCRITURA if v != "data") + ("outputs/analysis", "outputs/consensus")      # N7: esas dos solo las escriben wd_run.py, 04a y 04b
def salida_nueva(d, nombres):
    """Carpeta dentro del repositorio, fuera de data/raw, de las protegidas y de las corridas (outputs/analysis, outputs/consensus); nunca sobrescribe. La usan 04c, 04d y 04e."""
    r, lit = os.path.realpath(os.path.join(ROOT, d)), os.path.normpath(os.path.join(ROOT, d))
    if not WI.bajo(r, os.path.realpath(ROOT)) or any(WI.bajo(r, os.path.realpath(f"{ROOT}/{v}")) or WI.bajo(lit, f"{ROOT}/{v}") for v in VETO_SALIDA): raise WI.Rechazo(f"salida no permitida: {d}")
    ya = [n for n in nombres if os.path.lexists(f"{r}/{n}")]
    if ya: raise WI.Rechazo(f"ya existen {ya}: no se sobrescribe")
    os.makedirs(r, exist_ok=True); return r

def main(argv=None):
    a = argparse.ArgumentParser(description="Pares tarea-ISCO por enlace SOC", allow_abbrev=False); a.add_argument("--base", required=True, choices=["BLS", "IBS"]); a.add_argument("--out-dir", required=True); a.add_argument("--autorizacion-pa1", required=True); a = a.parse_args(argv)
    try: autorizado(a.autorizacion_pa1, open(f"{ROOT}/docs/decisions.md").read()); out = salida_nueva(a.out_dir, ["pairs_links.parquet", "tasks_meta.parquet", "pairs_links_report.json"])
    except WI.Rechazo as ex: print(f"RECHAZADO: {ex}", file=sys.stderr); return 2
    os.chdir(ROOT); Z = glob.glob("data/raw/adi/zenodo/*delegation-divide-*")[0]; w = pd.read_csv(f"{Z}/datos/crosswalks/onet_2010_to_2019.csv").rename(columns={"O*NET-SOC 2010 Code": "onet10", "O*NET-SOC 2019 Code": "onet19"}); w["soc10"] = w.onet10.str.replace(r"\D", "", regex=True).str[:6].astype(int)
    if a.base == "IBS": b = pd.read_stata(f"{Z}/datos/crosswalks/ibs/soc10_isco08.dta"); b["soc10"] = b.soc10.astype(int); b["isco08"] = b.isco08.astype(str).str.zfill(4)
    else: b = pd.read_parquet("data/processed/crosswalk_isco_soc.parquet"); b["soc10"] = b.soc2010.str.replace("-", "").astype(int)
    with zipfile.ZipFile("data/raw/onet/db_30_2_text.zip") as z: ts, tr, td, dr = (pd.read_csv(z.open(f"db_30_2_text/{n}.txt"), sep="\t") for n in ("Task Statements", "Task Ratings", "Tasks to DWAs", "DWA Reference"))
    L = enlaces(pesos_tarea(ts, tr), puente(w, b), b.isco08.unique()); Q = diferencia(L, pd.read_parquet("data/processed/adi_pairs_isco_task.parquet")) | {"base": a.base, "filas": len(L), "tareas": int(L.task_id.nunique())}
    if a.base == "IBS" and (Q["max_dif"] > 1e-12 or Q["pares_en_un_solo_lado"]): print(f"NO REPRODUCE adi_pairs_isco_task: {Q}", file=sys.stderr); return 2
    X = ts.rename(columns={"O*NET-SOC Code": "onet_soc", "Task ID": "task_id"})[["task_id", "onet_soc"]]; X["tipo_actividad"] = tipo_actividad(X.task_id, td, dr); Q["sin_dwa"] = int((X.tipo_actividad == "sin_dwa").sum())
    L.assign(base=a.base).to_parquet(f"{out}/pairs_links.parquet", index=False); X.to_parquet(f"{out}/tasks_meta.parquet", index=False)
    Q |= {"sha256_script": WI.sha_archivo(os.path.abspath(__file__)), "salidas_sha256": {f: WI.sha_archivo(f"{out}/{f}") for f in ("pairs_links.parquet", "tasks_meta.parquet")}, "commit": WI.commit()}
    with open(f"{out}/pairs_links_report.json", "x") as fh: json.dump(Q, fh, indent=1, ensure_ascii=False)
    print(json.dumps(Q, ensure_ascii=False)); return 0

if __name__ == "__main__": sys.exit(main())
