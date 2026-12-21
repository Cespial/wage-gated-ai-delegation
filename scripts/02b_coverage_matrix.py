"""Fase 02, tarea 3. Matriz de cobertura por país del ADI con las banderas de D6. Solo existencia/calidad de datos: no cruza con delegabilidad.
Uso: .venv/bin/python -I scripts/02b_coverage_matrix.py
Salidas: data/processed/coverage_matrix.csv, outputs/tables/coverage_summary.json
Lectura de D6: 'año más reciente' = último año 2019-2025 con empleo a 2 dígitos ISCO-08 para ambos sexos (criterio estricto, d6_strict).
d6_anyyear = el año más reciente que SÍ cumple <= 5 % sin clasificar (relajación informativa; no es la regla de D6).
Sin clasificar = 1 - suma(subgrupos 01-96)/TOTAL, máximo entre SEX_T, SEX_M y SEX_F (incluye la categoría X y los huecos).
"""
import io, json, zipfile
import numpy as np, pandas as pd
RAW, S = "data/raw", "_2026-12-14"
ilo = lambda n: pd.read_csv(f"{RAW}/ilostat/{n}{S}.csv.gz", low_memory=False)
adi = pd.read_csv(f"{RAW}/adi/release_v2026.1/adi_pais.csv")[["iso3", "pais", "ingreso", "anio", "resolucion", "empleo_total"]].rename(columns={"ingreso": "ingreso_adi", "anio": "anio_adi"})
J = json.load(open(f"{RAW}/wdi/wdi_countries{S}.json"))[1]
wb = pd.DataFrame([(x["id"], x["name"], x["incomeLevel"]["value"], x["region"]["value"].strip()) for x in J], columns=["iso3", "wb_nombre", "ingreso_wdi", "region"])
M = adi.merge(wb, on="iso3", how="left").set_index("iso3"); Y0, Y1 = 2019, 2025

def dos(n):
    d = ilo(n); d = d[d.classif1.str.startswith("OC2_ISCO08_") & d.ref_area.isin(M.index)].copy(); d["g"] = d.classif1.str[11:]
    d["sub"] = d.g.str.fullmatch(r"\d\d"); return d
def calidad(d):
    """país × año: subgrupos con dato, % sin clasificar (máx T/M/F), sexos, % de celdas SEX_T marcadas U (Unreliable)"""
    k = ["ref_area", "time", "sex"]; tot = d[d.g == "TOTAL"].set_index(k).obs_value; suma = d[d["sub"]].groupby(k).obs_value.sum(); sc = (1 - suma / tot).rename("sc").reset_index()
    r = sc.pivot_table(index=["ref_area", "time"], columns="sex", values="sc")
    for s in ("SEX_T", "SEX_M", "SEX_F"):
        if s not in r: r[s] = np.nan
    o = pd.DataFrame({"sc": r[["SEX_T", "SEX_M", "SEX_F"]].max(axis=1), "ambos_sexos": r.SEX_M.notna() & r.SEX_F.notna()})
    q = d[d["sub"] & (d.sex == "SEX_T") & d.obs_value.notna()]; gq = q.groupby(["ref_area", "time"])
    o["n_sub"] = gq.size(); o["pct_U"] = (100 * gq.obs_status.apply(lambda s: s.eq("U").mean())).round(1)
    o["n_mayores"] = q[~q.g.str.startswith("0")].groupby(["ref_area", "time"]).g.apply(lambda s: s.str[0].nunique())
    return o.reset_index()

E = calidad(dos("EMP_TEMP_SEX_OC2_NB_A"))
def ult(q, pre):
    q = q[(q.time.between(Y0, Y1)) & q.ambos_sexos].sort_values("time").drop_duplicates("ref_area", keep="last").set_index("ref_area")
    M[f"{pre}_anio"] = q.time.astype("Int64"); M[f"{pre}_pct_sin_clasif"] = (100 * q.sc).round(2); M[f"{pre}_n_subgrupos"] = q.n_sub.astype("Int64"); M[f"{pre}_pct_celdas_U"] = q.pct_U
ult(E, "emp2"); M["emp2_si"] = M.emp2_anio.notna()
ok = E[E.time.between(Y0, Y1) & E.ambos_sexos & (E.sc <= .05)].sort_values("time"); M["emp2_anio_ok5pct"] = ok.drop_duplicates("ref_area", keep="last").set_index("ref_area").time.astype("Int64")
for n, pre in (("EMP_NIFL_SEX_OC2_NB_A", "inf2"), ("EES_TEES_SEX_OC2_NB_A", "asal2"), ("HOW_TEMP_SEX_OC2_NB_A", "horas2")):
    d = dos(n)
    if pre == "horas2":   # media de horas: no aplica % sin clasificar
        q = d[d["sub"] & (d.sex == "SEX_T") & d.obs_value.notna() & d.time.between(Y0, Y1)].groupby(["ref_area", "time"]).size().rename("n").reset_index().sort_values("time").drop_duplicates("ref_area", keep="last").set_index("ref_area")
        M["horas2_anio"] = q.time.astype("Int64"); M["horas2_n_subgrupos"] = q.n.astype("Int64")
    else: ult(calidad(d), pre)
    M[f"{pre}_si"] = M[f"{pre}_anio"].notna()

# --- ingresos a 1 dígito, SEX_T, moneda local; ISCO-08, grupos 1-9
def uno(n, cur=True):
    d = ilo(n); d = d[(d.classif1.str.fullmatch(r"OCU_ISCO08_[1-9]")) & d.ref_area.isin(M.index) & d.obs_value.notna() & (d.obs_value > 0)]
    if cur: d = d[d.classif2 == "CUR_TYPE_LCU"]
    return d
cel = lambda d, s="SEX_T": d[d.sex == s].groupby(["ref_area", "time"]).classif1.apply(set)
H, Mo, Ho = uno("EAR_EHRA_SEX_OCU_CUR_NB_A"), uno("EAR_EMTA_SEX_OCU_CUR_NB_A"), uno("HOW_TEMP_SEX_OCU_NB_A", False)
def cobertura(s):
    h, m, o = cel(H, s), cel(Mo, s), cel(Ho, s); mm = pd.Series({k: v & o.get(k, set()) for k, v in m.items()}, dtype=object)
    return {k: (len(h.get(k, ())), len(mm.get(k, ()))) for k in set(h.index) | set(mm.index)}
T, F, V = cobertura("SEX_T"), cobertura("SEX_F"), cobertura("SEX_M")
U = H[H.sex == "SEX_T"].groupby(["ref_area", "time"]).obs_status.apply(lambda s: round(100 * s.eq("U").mean(), 1))
def elegir(c, base, C, vent=2):
    """año con >= 8 grupos más cercano al de empleo (horario antes que mensual; empate: el más reciente); si no hay, el de más grupos en la ventana"""
    f = [(t, a, b) for (cc, t), (a, b) in C.items() if cc == c and (base is None or abs(t - base) <= vent) and (base is not None or Y0 <= t <= Y1)]
    if not f: return (pd.NA, pd.NA, pd.NA)
    z = [(t, "horario", a) for t, a, _ in f if a] + [(t, "mensual/horas", b) for t, _, b in f if b]
    if not z: return (pd.NA, pd.NA, pd.NA)
    b0 = base if base is not None else Y1; buenos = [q for q in z if q[2] >= 8]
    return min(buenos, key=lambda q: (q[1] != "horario", abs(q[0] - b0), -q[0])) if buenos else max(z, key=lambda q: (q[2], -abs(q[0] - b0)))
for pre, C in (("ear", T), ("ear_F", F), ("ear_M", V)):
    r = {c: elegir(c, None if pd.isna(M.emp2_anio[c]) else int(M.emp2_anio[c]), C) for c in M.index}
    for j, k in enumerate(("anio", "origen", "n_grupos")): M[f"{pre}_{k}"] = pd.Series({c: v[j] for c, v in r.items()}, dtype="object" if k == "origen" else "Int64")
M["ear_pct_celdas_U"] = [U.get((c, y)) if o == "horario" else np.nan for c, y, o in zip(M.index, M.ear_anio, M.ear_origen.fillna(""))]
M["ear_si"] = M.ear_n_grupos.fillna(0) > 0; M["ear_ultimo_anio_cualquiera"] = pd.Series({c: max([t for (cc, t) in T if cc == c], default=pd.NA) for c in M.index}, dtype="Int64")
q = Ho[Ho.sex == "SEX_T"].groupby("ref_area").time.max(); M["horas1_ultimo_anio"] = q.astype("Int64")

# --- WDI: tipo de cambio e IPC
def wdi(i):
    z = zipfile.ZipFile(f"{RAW}/wdi/wdi_{i}{S}.zip"); n = [x for x in z.namelist() if x.startswith("API_")][0]
    d = pd.read_csv(io.BytesIO(z.read(n)), skiprows=4).set_index("Country Code"); d = d[[c for c in d if c.isdigit()]]; d.columns = d.columns.astype(int); return d.reindex(M.index)
fx, cpi = wdi("PA.NUS.FCRF"), wdi("FP.CPI.TOTL"); ult_y = lambda d: d.apply(lambda r: r.last_valid_index(), axis=1).astype("Int64")
M["fx_ultimo_anio"], M["ipc_ultimo_anio"] = ult_y(fx), ult_y(cpi)
infl = cpi.T.pct_change(fill_method=None).T * 100
M["inflacion_max_desde_anio_ear"] = [round(float(infl.loc[c, int(y) + 1:].max()), 1) if pd.notna(y) and infl.loc[c, int(y) + 1:].notna().any() else np.nan for c, y in zip(M.index, M.ear_anio)]

# --- reglas D6
M["d6_res2d"] = M.resolucion.eq("isco08_2d"); M["d6_emp"] = M.emp2_si & (M.emp2_pct_sin_clasif <= 5); M["d6_ear"] = M.emp2_si & (M.ear_n_grupos.fillna(0) >= 8)
M["d6_strict"] = M.d6_res2d & M.d6_emp & M.d6_ear
# G1-8: informalidad a 2 dígitos con el mismo umbral de 5 % sin clasificar (H2a). G1 paso 2: asalariados/empleo y parte del empleo del ADI cubierta.
M["d6_inf"] = M.d6_strict & M.inf2_si & (M.inf2_pct_sin_clasif <= 5)
def tot(n):
    d = dos(n); return d[(d.g == "TOTAL") & (d.sex == "SEX_T")].set_index(["ref_area", "time"]).obs_value
te, ta = tot("EMP_TEMP_SEX_OC2_NB_A"), tot("EES_TEES_SEX_OC2_NB_A")
M["pct_asalariados"] = [round(100 * ta[(c, int(y))] / te[(c, int(y))], 1) if pd.notna(y) and (c, int(y)) in ta.index and (c, int(y)) in te.index else np.nan for c, y in zip(M.index, M.emp2_anio)]
alt = {}
for c in M.index:
    for y in sorted(ok[ok.ref_area == c].time.unique(), reverse=True):
        e = elegir(c, int(y), T)
        if pd.notna(e[2]) and e[2] >= 8: alt[c] = int(y); break
M["d6_anyyear_anio"] = pd.Series(alt).reindex(M.index).astype("Int64"); M["d6_anyyear"] = M.d6_res2d & M.d6_anyyear_anio.notna()
def motivo(r):
    m = []
    if not r.d6_res2d: m.append("ADI a 1 dígito")
    if not r.emp2_si: m.append("sin empleo 2d por sexo 2019-25")
    elif not r.d6_emp: m.append(f">5% sin clasificar")
    if not r.d6_ear: m.append("ingresos <8 grupos a ±2 años")
    return "; ".join(m)
M["d6_motivo_exclusion"] = M.apply(motivo, axis=1); M = M.sort_index(); M.to_csv("data/processed/coverage_matrix.csv")

G = ["low", "lower-middle", "upper-middle", "high"]; tab = M.groupby("ingreso_adi")[["emp2_si", "inf2_si", "ear_si", "horas2_si", "d6_res2d", "d6_emp", "d6_ear", "d6_strict", "d6_anyyear"]].sum().reindex(G); tab.insert(0, "n", M.ingreso_adi.value_counts())
N = M[M.d6_strict]; cov = {int(y): round(100 * float((fx.loc[N.index, y].notna() & cpi.loc[N.index, y].notna()).mean()), 1) for y in range(2020, 2026) if y in fx and y in cpi}
R = {"por_grupo": json.loads(tab.to_json(orient="index")), "total": {k: int(v) for k, v in tab.sum().items()}, "motivos": M[~M.d6_strict].d6_motivo_exclusion.value_counts().to_dict(),
     "strict_origen": N.ear_origen.value_counts().to_dict(), "strict_anio_emp": {int(k): int(v) for k, v in N.emp2_anio.value_counts().items()},
     "strict_con_informal2d": {g: int(v) for g, v in N[N.inf2_si].ingreso_adi.value_counts().items()}, "strict_ear_por_sexo_ge8": int(((N.ear_F_n_grupos >= 8) & (N.ear_M_n_grupos >= 8)).sum()),
     "strict_bajos": sorted(N.index[N.ingreso_adi == "low"]), "strict_medio_bajos": sorted(N.index[N.ingreso_adi == "lower-middle"]), "solo_anyyear": {c: int(alt[c]) for c in M.index[M.d6_anyyear & ~M.d6_strict]},
     "pct_paises_strict_con_fx_e_ipc": cov, "strict_sin_fx2024": sorted(N.index[fx.loc[N.index, 2024].isna()]), "strict_sin_ipc2024": sorted(N.index[cpi.loc[N.index, 2024].isna()]),
     "inflacion_gt50": sorted(N.index[N.inflacion_max_desde_anio_ear > 50]), "ingreso_adi_vs_wdi_difieren": int((M.ingreso_adi != M.ingreso_wdi.map({"High income": "high", "Upper middle income": "upper-middle", "Lower middle income": "lower-middle", "Low income": "low"})).sum()),
     "anio_emp2_distinto_del_adi": {c: [int(a), int(b)] for c, a, b in zip(M.index, M.anio_adi, M.emp2_anio.fillna(0)) if M.d6_res2d[c] and a != b},
     "d6_inf_por_grupo": {g: int(v) for g, v in M[M.d6_inf].ingreso_adi.value_counts().items()}, "d6_inf_total": int(M.d6_inf.sum()), "strict_inf2_gt5pct": int((N.inf2_si & (N.inf2_pct_sin_clasif > 5)).sum()),
     "strict_inf2_100pct": sorted(N.index[N.inf2_pct_sin_clasif >= 100]), "strict_pct_empleo_adi": round(100 * float(N.empleo_total.sum() / M.empleo_total.sum()), 1),
     "strict_pct_asalariados_mediana_por_grupo": {g: float(v) for g, v in N.groupby("ingreso_adi").pct_asalariados.median().items()}, "strict_asal2_gt5pct": sorted(N.index[N.asal2_pct_sin_clasif > 5]),
     "strict_pct_U_mediana": float(N.emp2_pct_celdas_U.median()), "strict_pct_U_gt30": int((N.emp2_pct_celdas_U > 30).sum())}
json.dump(R, open("outputs/tables/coverage_summary.json", "w"), indent=1, ensure_ascii=False); print(tab.to_string()); print(json.dumps({k: v for k, v in R.items() if k != "por_grupo"}, ensure_ascii=False, indent=0))
