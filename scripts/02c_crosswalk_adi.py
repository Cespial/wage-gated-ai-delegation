"""Fase 02, tarea 4. Equivalencia ISCO-08 <-> SOC (BLS) y agregación del ADI 4 -> 2 -> 1 dígitos; reproduce adi_isco.csv y adi_pais.csv.
Solo reproduce cifras YA publicadas del ADI. No calcula D por sexo/informalidad ni viabilidad (H1-H4).
Uso: .venv/bin/python -I scripts/02c_crosswalk_adi.py   (desde la raíz del repo)
Salidas en data/processed/: crosswalk_isco_soc, crosswalk_soc2018_isco, adi_pairs_isco_task, isco4_weights, adi_isco2, adi_isco1 (.parquet)
         outputs/tables/crosswalk_quality.json, adi_reproduction.csv
"""
import glob, json, zipfile
import numpy as np, pandas as pd, xlrd

RAW, OUT, TAB = "data/raw", "data/processed", "outputs/tables"
Z = glob.glob(f"{RAW}/adi/zenodo/*delegation-divide-*")[0]
REL = f"{RAW}/adi/release_v2026.1"
Q = {}

# ---------- 1. BLS: ISCO-08 <-> SOC 2010
def hoja(nombre, c_isco, c_soc, c_ti, c_ts):
    sh = xlrd.open_workbook(f"{RAW}/crosswalks/ISCO_SOC_Crosswalk.xls").sheet_by_name(nombre)
    f = []
    for i in range(7, sh.nrows):
        v = sh.row_values(i)
        isco = v[c_isco]; isco = f"{int(isco):04d}" if isinstance(isco, float) else str(isco).strip()
        soc = str(v[c_soc]).strip()
        if isco and soc: f.append((isco, soc, str(v[c_ti]).strip(), str(v[c_ts]).strip(), str(v[2]).strip() == "*"))
    return pd.DataFrame(f, columns=["isco08", "soc2010", "isco_title", "soc_title", "partial"])

a = hoja("ISCO-08 to 2010 SOC", 0, 3, 1, 4); b = hoja("2010 SOC to ISCO-08", 3, 0, 4, 1)
pa, pb = set(zip(a.isco08, a.soc2010)), set(zip(b.isco08, b.soc2010))
Q["bls_version"] = "ISCO-08 <-> SOC 2010 (BLS, agosto 2012, act. junio 2015)"
Q["bls_filas"] = len(a); Q["bls_pares_unicos"] = len(pa)
Q["bls_hojas_coinciden"] = pa == pb; Q["bls_pares_solo_en_una_hoja"] = sorted(map(list, pa ^ pb))[:20]
bad = a[~a.isco08.str.fullmatch(r"\d{4}") | ~a.soc2010.str.fullmatch(r"\d\d-\d{4}")]
Q["bls_codigos_a_3_digitos"] = len(bad)
x = a.drop_duplicates(["isco08", "soc2010"]).copy()
# BLS asigna dos SOC a grupos de 3 dígitos (211, 315): se expanden a sus grupos de 4 dígitos, como hace el IBS, y se marcan
u4 = sorted(pd.read_csv(f"{REL}/adi_isco.csv", dtype={"isco08": str}).isco08)
x["bls_3digit"] = x.isco08.str.len() == 3
x["isco08"] = [[c for c in u4 if c.startswith(i)] if f else [i] for i, f in zip(x.isco08, x.bls_3digit)]
x = x.explode("isco08").drop_duplicates(["isco08", "soc2010"]).reset_index(drop=True)
Q["bls_pares_tras_expandir_3d"] = len(x); pa = set(zip(x.isco08, x.soc2010))
x["k_soc"] = x.groupby("soc2010").isco08.transform("nunique"); x["k_isco"] = x.groupby("isco08").soc2010.transform("nunique")
x["w_soc_to_isco"] = 1 / x.k_soc          # base 1/k (D9)
x["w_isco_to_soc"] = 1 / x.k_isco
x["rel"] = np.select([(x.k_soc == 1) & (x.k_isco == 1), (x.k_soc == 1), (x.k_isco == 1)], ["1:1", "m_soc:1_isco", "1_soc:m_isco"], "m:m")
x["isco2"], x["isco1"] = x.isco08.str[:2], x.isco08.str[0]; x["soc_version"] = "2010"
Q["bls_n_isco"], Q["bls_n_soc"] = x.isco08.nunique(), x.soc2010.nunique()
Q["bls_rel_share_pares"] = x.rel.value_counts(normalize=True).round(4).to_dict()
Q["bls_rel_n_pares"] = x.rel.value_counts().to_dict()
for nivel, L in (("isco08", 4), ("isco2", 2), ("isco1", 1)):
    k = x.groupby("soc2010")[nivel].nunique(); Q[f"bls_soc_a_mas_de_un_isco_{L}d_pct"] = round(100 * (k > 1).mean(), 2)
Q["bls_isco_con_mas_de_un_soc_pct"] = round(100 * (x.groupby("isco08").soc2010.nunique() > 1).mean(), 2)
Q["bls_partial_pct"] = round(100 * x.partial.mean(), 2)
x.to_parquet(f"{OUT}/crosswalk_isco_soc.parquet", index=False)

# ---------- 2. Cadena del ADI (IBS) — copia de datos/construir_crosswalk.py
w = pd.read_csv(f"{Z}/datos/crosswalks/onet_2010_to_2019.csv").rename(columns={"O*NET-SOC 2010 Code": "onet10", "O*NET-SOC 2019 Code": "onet19"})
w["soc10"] = w.onet10.str.replace(r"\D", "", regex=True).str[:6].astype(int)
ibs = pd.read_stata(f"{Z}/datos/crosswalks/ibs/soc10_isco08.dta"); ibs["soc10"] = ibs.soc10.astype(int); ibs["isco08"] = ibs.isco08.astype(str).str.zfill(4)
ibs["peso_map"] = 1 / ibs.groupby("soc10").isco08.transform("nunique")
si = {(i, f"{s//10000:02d}-{s%10000:04d}") for i, s in zip(ibs.isco08, ibs.soc10)}
Q["ibs_pares"] = len(si); Q["ibs_bls_comunes"] = len(si & pa); Q["ibs_solo"] = len(si - pa); Q["bls_solo"] = len(pa - si); Q["bls_ibs_diferencias"] = sorted(map(list, pa ^ si))
Q["isco_en_bls_no_433"] = sorted(set(x.isco08) - set(pd.read_csv(f"{REL}/adi_isco.csv", dtype={"isco08": str}).isco08))

NUEVAS = {"15-1299.04": 151199, "15-1299.05": 151199, "15-1299.06": 151199, "15-1299.07": 151199}
def puente(base):
    con = set(base.soc10)
    def r(c):
        if c in con: return c
        for k in [c // 10 * 10 + 9] + sorted(k for k in con if k // 10 == c // 10) + sorted(k for k in con if k // 100 == c // 100):
            if k in con: return k
        return c
    v = w[["onet19", "soc10"]].copy(); v["rescatado"] = ~v.soc10.isin(con); v["soc10"] = v.soc10.map(r)
    v = pd.concat([v, pd.DataFrame([{"onet19": k, "soc10": s, "rescatado": True} for k, s in NUEVAS.items() if k not in set(v.onet19)])], ignore_index=True)
    p = v.drop_duplicates(["onet19", "soc10"]).merge(base[["soc10", "isco08", "peso_map"]], on="soc10")
    p["peso_map"] /= p.groupby("onet19").soc10.transform("nunique")
    return p
p_ibs = puente(ibs)
bls10 = x.assign(soc10=x.soc2010.str.replace("-", "").astype(int), peso_map=x.w_soc_to_isco)[["soc10", "isco08", "peso_map"]]
p_bls = puente(bls10)
# SOC 2018 -> ISCO-08: O*NET-SOC 2019 comparte los 6 dígitos con SOC 2018; reparto igual entre sus O*NET-SOC
fr = []
for nom, p in (("BLS", p_bls), ("IBS", p_ibs)):
    q = p.assign(soc2018=p.onet19.str[:7]); q["w"] = q.peso_map / q.groupby("soc2018").onet19.transform("nunique")
    q = q.groupby(["soc2018", "isco08"], as_index=False).agg(w=("w", "sum"), rescatado=("rescatado", "max")); q["base"] = nom
    assert np.allclose(q.groupby("soc2018").w.sum(), 1); fr.append(q)
s18 = pd.concat(fr); s18.to_parquet(f"{OUT}/crosswalk_soc2018_isco.parquet", index=False)
Q["soc2018_en_puente_bls"] = fr[0].soc2018.nunique()

# ---------- 3. Pares tarea-ISCO y reproducción de adi_isco (433)
with zipfile.ZipFile(f"{RAW}/onet/db_30_2_text.zip") as z:
    rd = lambda n: pd.read_csv(z.open(f"db_30_2_text/{n}.txt"), sep="\t")
    ts, tr = rd("Task Statements"), rd("Task Ratings")
im = tr[tr["Scale ID"] == "IM"].groupby(["O*NET-SOC Code", "Task ID"])["Data Value"].mean().rename("imp")
ft = tr[tr["Scale ID"] == "FT"].copy(); ft["p"] = ft["Data Value"] * pd.to_numeric(ft["Category"], errors="coerce")
ft = (ft.groupby(["O*NET-SOC Code", "Task ID"]).p.sum() / 100).rename("fre")
t = ts.merge(im.reset_index(), how="left", on=["O*NET-SOC Code", "Task ID"]).merge(ft.reset_index(), how="left", on=["O*NET-SOC Code", "Task ID"])
Q["onet_tareas"] = len(t); Q["onet_tareas_sin_rating_imputadas_mediana"] = int(t.imp.isna().sum())
t["imp"] = t.imp.fillna(t.imp.median()); t["fre"] = t.fre.fillna(t.fre.median()); t["pt"] = t.imp * t.fre
t["pt"] /= t.groupby("O*NET-SOC Code").pt.transform("sum")
m = t.rename(columns={"O*NET-SOC Code": "onet19", "Task ID": "task_id"}).merge(p_ibs, on="onet19"); m["peso"] = m.pt * m.peso_map
pares = m.groupby(["isco08", "task_id"], as_index=False).peso.sum(); pares["peso"] /= pares.groupby("isco08").peso.transform("sum"); pares["imputado"] = False
ex = []
for g in sorted(set(ibs.isco08) - set(pares.isco08) - {"0110", "0210", "0310"}):
    h = pares[pares.isco08.str[:3] == g[:3]]
    if h.empty: h = pares[pares.isco08.str[:2] == g[:2]]
    h = h.groupby("task_id", as_index=False).peso.sum(); h["peso"] /= h.peso.sum(); ex.append(h.assign(isco08=g, imputado=True))
pares = pd.concat([pares] + ex, ignore_index=True); Q["isco_imputados"] = [e.isco08.iat[0] for e in ex]
pares.to_parquet(f"{OUT}/adi_pairs_isco_task.parquet", index=False)
tar = pd.read_csv(f"{REL}/adi_tarea.csv", usecols=["task_id", "nivel", "share"])
z = pares.merge(tar, on="task_id", how="left"); Q["pares_sin_calificacion"] = int(z.nivel.isna().sum()); z = z[z.nivel.notna()]
z["l2"], z["l3"] = (z.nivel >= 2) * z.peso, (z.nivel == 3) * z.peso; z["sh"] = z.share * z.peso
o = z.groupby("isco08")[["l2", "l3", "sh", "peso"]].sum(); o = o[["l2", "l3", "sh"]].div(o.peso, axis=0)
I = pd.read_csv(f"{REL}/adi_isco.csv", dtype={"isco08": str}).set_index("isco08")
Q["isco_publicados"], Q["isco_reproducidos"] = len(I), int(o.index.isin(I.index).sum())
Q["isco_max_dif_l2"] = float((o.l2 - I.adi_l2).abs().max()); Q["isco_max_dif_l3"] = float((o.l3 - I.adi_l3).abs().max()); Q["isco_max_dif_share_pp"] = float((o.sh - I.adi_share).abs().max())
Q["isco_dentro_0005_l2"] = int(((o.l2 - I.adi_l2).abs() <= .005).sum())

# ---------- 4. Pesos a 4 dígitos: iguales, OES (publicado) y GEIH (recuperado de empleo_mundial)
isco = I.index.to_numpy(); P = pd.read_parquet(f"{Z}/datos/atlas/paises.parquet"); P = P[P.empleo > 0]
meta = pd.read_csv(f"{Z}/datos/atlas/paises_meta.csv").set_index("iso3"); hic = P.iso3.map(meta.ingreso_id).eq("HIC")
v_oes = pd.read_csv(f"{Z}/datos/oes/oes_isco.csv", dtype={"isco08": str}).set_index("isco08").empleo.reindex(isco).fillna(0)
em = pd.read_csv(f"{Z}/salidas/indice_isco_detalle.csv", dtype={"isco08": str}).set_index("isco08").empleo_mundial.reindex(isco)
def reparte(D, v):
    r = pd.Series(0.0, isco)
    for g, e in D.groupby("grupo").empleo.sum().items():
        u = [c for c in isco if c.startswith(g)]
        if u: s = v[u] if v[u].sum() > 0 else pd.Series(1.0, u); r[u] += e * s / s.sum()
    return r
res = em - reparte(P[hic], v_oes)                                  # empleo no-HIC a 4 díg. = e_cg · v_geih / V_g
A = P[~hic].groupby("grupo").empleo.sum(); vg = pd.Series(0.0, isco); two = pd.Series([c[:2] for c in isco], isco)
for G in "123456789":
    g2 = sorted({c[:2] for c in isco if c[0] == G}); tot = {g: res[two == g].sum() - A.get(g, 0) for g in g2}   # parte que viene de países a 1 dígito
    T = sum(tot.values())
    for g in g2: vg[two == g] = (res[two == g] / res[two == g].sum()).values * tot[g] / T
W = pd.DataFrame({"isco08": isco, "isco2": two.values, "isco1": [c[0] for c in isco], "w_equal": 1.0, "w_oes_us": v_oes.values, "w_geih_co": vg.clip(lower=0).values})
Q["geih_recuperado_min"] = float(vg.min()); Q["geih_residuo_min_personas"] = float(res.min())
for c in ("w_oes_us", "w_geih_co"): Q[f"isco4_con_peso_cero_{c}"] = int((W[c] <= 1e-12).sum())
W.to_parquet(f"{OUT}/isco4_weights.parquet", index=False); WW = W.set_index("isco08")

# ---------- 5. Reproducir adi_pais (146) con indices por ocupación PUBLICADOS
det = pd.read_csv(f"{Z}/salidas/indice_pais_detalle.csv").set_index("iso3"); pub = pd.read_csv(f"{REL}/adi_pais.csv").set_index("iso3"); R = []
for c, d in P.groupby("iso3"):
    vd = WW.w_oes_us if meta.ingreso_id[c] == "HIC" else WW.w_geih_co; r = {"iso3": c, "resolucion": pub.resolucion[c], "ingreso": pub.ingreso[c]}
    for n, v in (("d1", vd), ("eq", WW.w_equal)):
        e = reparte(d, v); r[f"l2_{n}"] = float((e * I.adi_l2).sum() / e.sum())
    r["pub_d1"], r["pub_eq"] = pub.adi_l2[c], det.adi_l2_iguales[c]; R.append(r)
R = pd.DataFrame(R); R["dif_d1"], R["dif_eq"] = (R.l2_d1 - R.pub_d1).abs(), (R.l2_eq - R.pub_eq).abs()
R.round(6).to_csv(f"{TAB}/adi_reproduction.csv", index=False)
for n in ("d1", "eq"): Q[f"pais_{n}_max_dif"] = float(R[f"dif_{n}"].max()); Q[f"pais_{n}_dentro_0005"] = int((R[f"dif_{n}"] <= .005).sum())
Q["pais_n"] = len(R); Q["pais_d1_max_dif_HIC"] = float(R[R.ingreso == "high"].dif_d1.max())

# ---------- 5b. El mismo cálculo con el empleo de las instantáneas ILOSTAT de este proyecto (año del ADI)
e2 = pd.read_csv(f"{RAW}/ilostat/EMP_TEMP_SEX_OC2_NB_A_2026-12-14.csv.gz", low_memory=False); e2 = e2[(e2.sex == "SEX_T") & e2.classif1.str.fullmatch(r"OC2_ISCO08_[1-9]\d")]
e2 = e2.assign(grupo=e2.classif1.str[-2:], empleo=e2.obs_value * 1000); S = []
for c in pub.index[pub.resolucion == "isco08_2d"]:
    d = e2[(e2.ref_area == c) & (e2.time == pub.anio[c]) & (e2.empleo > 0)]
    if d.empty: S.append((c, np.nan)); continue
    e = reparte(d, WW.w_oes_us if meta.ingreso_id[c] == "HIC" else WW.w_geih_co); S.append((c, abs((e * I.adi_l2).sum() / e.sum() - pub.adi_l2[c])))
S = pd.Series(dict(S)); Q["snapshot_2d_n"] = int(S.notna().sum()); Q["snapshot_2d_faltan"] = sorted(S.index[S.isna()])
Q["snapshot_2d_dentro_0005"] = int((S <= .005).sum()); Q["snapshot_2d_fuera"] = S[S > .005].round(4).to_dict()

# ---------- 6. ADI a 2 y 1 dígitos
def agr(L):
    f = []
    for wn in ("w_equal", "w_oes_us", "w_geih_co"):
        for g, d in W.groupby(f"isco{L}"):
            v = d[wn].to_numpy(); fb = v.sum() <= 1e-12; v = np.ones(len(d)) if fb else v; J = I.loc[d.isco08]
            f.append({f"isco{L}": g, "weights": wn, "fallback_equal": fb, "n_isco4": len(d), "n_isco4_peso_pos": int((v > 1e-12).sum()),
                      **{k: float(np.average(J[k], weights=v)) for k in ("adi_l2", "adi_l3", "adi_share")}})
    d = pd.DataFrame(f); d.to_parquet(f"{OUT}/adi_isco{L}.parquet", index=False); return d
d2, d1 = agr(2), agr(1); Q["n_isco2"], Q["n_isco1"] = d2.isco2.nunique(), d1.isco1.nunique()
Q["isco2_fallback_iguales"] = d2[d2.fallback_equal].groupby("weights").isco2.apply(list).to_dict()
pv = d2.pivot(index="isco2", columns="weights", values="adi_l2"); Q["isco2_max_rango_entre_pesos_l2"] = {"isco2": (pv.max(axis=1) - pv.min(axis=1)).idxmax(), "rango": float((pv.max(axis=1) - pv.min(axis=1)).max())}
json.dump(Q, open(f"{TAB}/crosswalk_quality.json", "w"), indent=1, ensure_ascii=False, default=lambda o: o.item())
print(json.dumps(Q, indent=1, ensure_ascii=False, default=lambda o: o.item()))
