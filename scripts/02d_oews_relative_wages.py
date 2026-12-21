"""Fase 02, traspaso 01 punto 4. Tabla r de salarios relativos (2 dígitos dentro de 1 dígito ISCO-08) desde OEWS mayo 2025, EE. UU.
Solo salarios: no usa ninguna columna del ADI. Uso: .venv/bin/python -I scripts/02d_oews_relative_wages.py
r = salario horario medio (ponderado por empleo) del subgrupo / el del gran grupo. SOC 2018 -> ISCO con data/processed/crosswalk_soc2018_isco.parquet.
Sin H_MEAN (ocupaciones solo anuales): A_MEAN/2080 (convención de BLS para jornada completa), marcado en pct_emp_anual.
"""
import json, zipfile
import numpy as np, openpyxl, pandas as pd
z = zipfile.ZipFile("data/raw/oews/oesm25all.zip"); ws = openpyxl.load_workbook(z.open("oesm25all/all_data_M_2025.xlsx"), read_only=True).worksheets[0]
it = ws.iter_rows(values_only=True); h = next(it); ix = {c: i for i, c in enumerate(h)}; F = []
for r in it:
    if str(r[ix["AREA_TYPE"]]) != "1": break                      # las filas nacionales van primero; se comprueba abajo
    if str(r[ix["NAICS"]]) == "000000" and r[ix["O_GROUP"]] == "detailed": F.append(r)
o = pd.DataFrame(F, columns=h)[["OCC_CODE", "OCC_TITLE", "OWN_CODE", "TOT_EMP", "H_MEAN", "A_MEAN"]]
assert o.OCC_CODE.is_unique and len(o) > 750, len(o)
for c in ("TOT_EMP", "H_MEAN", "A_MEAN"): o[c] = pd.to_numeric(o[c], errors="coerce")
o["anual"] = o.H_MEAN.isna() & o.A_MEAN.notna(); o["w"] = o.H_MEAN.fillna(o.A_MEAN / 2080); Q = {"oews_detalladas": len(o), "emp_total": float(o.TOT_EMP.sum()), "sin_salario": o[o.w.isna()].OCC_CODE.tolist(), "solo_anual_n": int(o.anual.sum())}
o = o[o.w.notna() & o.TOT_EMP.notna()]; X = pd.read_parquet("data/processed/crosswalk_soc2018_isco.parquet"); out = []
for base in ("BLS", "IBS"):
    x = X[X.base == base]; m = o.merge(x, left_on="OCC_CODE", right_on="soc2018"); falta = o[~o.OCC_CODE.isin(m.OCC_CODE)]
    y = x.assign(pref=x.soc2018.str[:6]); y["w"] /= y.groupby("pref").soc2018.transform("nunique")          # agregados OEWS: grupo de 5 dígitos
    f = falta.assign(pref=falta.OCC_CODE.str[:6]).merge(y, on="pref", suffixes=("", "_x")); m = pd.concat([m.rename(columns={"w_x": "wage", "w_y": "lam"}), f.rename(columns={"w": "wage", "w_x": "lam"})])
    sin = o[~o.OCC_CODE.isin(m.OCC_CODE)]; Q[f"{base}_sin_puente"] = sin.OCC_CODE.tolist(); Q[f"{base}_emp_sin_puente_pct"] = round(100 * float(sin.TOT_EMP.sum() / o.TOT_EMP.sum()), 3)
    assert np.allclose(m.groupby("OCC_CODE").lam.sum(), 1)
    m["e"] = m.TOT_EMP * m.lam; m["ew"] = m.e * m.wage; m["ea"] = m.e * m.anual; m["isco2"] = m.isco08.str[:2]
    g = m.groupby("isco2").agg(emp=("e", "sum"), ew=("ew", "sum"), ea=("ea", "sum"), n_soc=("OCC_CODE", "nunique")).reset_index(); g = g[~g.isco2.str.startswith("0")]; g["isco1"] = g.isco2.str[0]
    G = g.groupby("isco1")[["emp", "ew"]].transform("sum"); g["w2_usd"] = g.ew / g.emp; g["w1_usd"] = G.ew / G.emp; g["r"] = g.w2_usd / g.w1_usd; g["emp_share_in_1d"] = g.emp / G.emp; g["pct_emp_anual"] = 100 * g.ea / g.emp
    assert np.allclose((g.r * g.emp_share_in_1d).groupby(g.isco1).sum(), 1); out.append(g.drop(columns=["ew", "ea"]).assign(base=base))
R = pd.concat(out); R.to_parquet("data/processed/oews_relative_wages.parquet", index=False); R.round(4).to_csv("outputs/tables/oews_relative_wages.csv", index=False)
b = R[R.base == "BLS"].set_index("isco2"); i = R[R.base == "IBS"].set_index("isco2")
Q |= {"n_isco2": len(b), "isco2_sin_dato": sorted(set(pd.read_parquet("data/processed/adi_isco2.parquet", columns=["isco2"]).isco2) - set(b.index)), "max_dif_r_BLS_IBS": float((b.r - i.r).abs().max()), "r_min": [b.r.idxmin(), float(b.r.min())], "r_max": [b.r.idxmax(), float(b.r.max())], "isco2_n_soc_lt3": b.index[b.n_soc < 3].tolist()}
json.dump(Q, open("outputs/tables/oews_quality.json", "w"), indent=1); print(json.dumps(Q)); print(b[["n_soc", "w2_usd", "r", "emp_share_in_1d", "pct_emp_anual"]].round(3).to_string())
