"""Fase 04. Panel país x ISCO-2 (interfaz I5, plan 05 §2) desde ILOSTAT y WDI. PA-1 autoriza la corrida con datos reales tras aplicar H3 y H6, limitada a esto:
emite solo el panel y conteos de cobertura; no calcula exposición, viabilidad ni brechas.
Uso: .venv/bin/python -I scripts/04d_country_panel.py --anio-asalariados {empleo,propio,empleo_cercano} --out-dir DIR --autorizacion-pa1 "<cita literal de docs/decisions.md>"
  --anio-asalariados (PN-3, sin valor por defecto): asalariados del mismo año que el empleo D6; del último año propio de esa serie; o del año del
    empleo y, si falta, el propio más cercano a ± 2 años (empate: el más reciente), con bandera f_asal_anio. Exige la línea de decisions.md con PN-3 y pn3=<valor>.
    La misma regla vale para los países a 1 dígito con EES_TEES_SEX_OCU (PN-5); los que no tengan dato se listan en un_digito.sin_asalariados.
    Un país estricto sin asalariados se lista en el informe (estrictos_sin_asalariados) y wd_run.py lo rechaza hasta que haya una regla.
Salidas: country_panel.parquet y country_panel_report.json (cobertura_asalariados: por país estricto, subgrupos con dato frente a subgrupos con empleo y empleo sin dato; solo conteos;
  residuo_asalariados: por país estricto y sexo, asalariados no asignados a ningún subgrupo, FF. AA. ni sin clasificar, como fracción del TOTAL; ingreso_anio_sustituido: países cuyo año de ingreso cambia por la regla del IPC).
Año del ingreso (docs/deviations.md, 19 dic 2026): se elige solo entre años con IPC del país en WDI, a ± 2 años del empleo; lo demás igual que 02b (horario antes que mensual, el más cercano, empate al más reciente).
  Primero se comprueba que la elección sin ese filtro reproduce coverage_matrix. Si el año o el origen del total cambia: bandera f_ingreso_anio, y f_inflacion50 se recalcula desde el año nuevo con la fórmula de 02b.
Exclusiones por G1-12: motivo exacto por país en `excluidos`. Un país excluido sale del panel entero, también de la sensibilidad en PPA (PSE).
Asalariados (PN-3, segunda parte): dato ausente = 0; asal_falta_{T,M,F} marca las celdas sin dato publicado, para la sensibilidad de H3 que completa por diferencia (wd_estimands.completar_por_diferencia).
Moneda del ingreso (docs/decisions.md y docs/deviations.md, 21 dic 2026, 12:42 PM UTC-5): ILOSTAT publica CUR_TYPE_LCU en euros en las fuentes BB: de países que no usan el euro.
  Por cada serie usada (país, sexo, año, horaria o mensual; también las alternativas w1_T_horario y w1_T_mensual): tipo implícito = mediana entre grupos de CUR_TYPE_LCU / CUR_TYPE_USD.
  Si difiere del tipo nacional (WDI PA.NUS.FCRF) en más de 20 % y coincide con el del euro (fila EMU, ± 1 %), la serie está en euros: se multiplica por PA.NUS.FCRF(país, año) / PA.NUS.FCRF(EMU, año)
  y después se aplica factor_tstar sin cambios. Si difiere más de 20 % y no coincide con el euro: Rechazo.
  PPA de una serie en euros: se comprueba en qué moneda está el factor de WDI (PA.NUS.PPP) con el implícito de ILOSTAT, mediana de CUR_TYPE_LCU / CUR_TYPE_PPP. Si coincide (± 20 %) tras pasar el de WDI a euros, está en
  moneda nacional y la serie se multiplica por el mismo cociente. Si coincide directamente, WDI ya lo publica en euros (Bulgaria) y la serie no se convierte. Si no se puede decidir: Rechazo.
  Sin serie en USD o sin tipo nacional ese año no se puede comprobar: no se cambia nada y se lista. Todo queda en conversion_moneda del informe. No corrige unidades: Madagascar 2022 se conserva como está publicado.
Reglas: D6/G1-1 (90 estrictos en coverage_matrix; 88 en el panel tras G1-12 y la regla del IPC; 98 con retroceso de año antes de esas reglas; países a 1 dígito aparte), ancla D5 (EHRA, o EMTA/(horas x 52/12)), T* = 2024 (G1-12)."""
import sys; sys.dont_write_bytecode = True
import argparse, importlib.util, io, json, os, zipfile
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{ROOT}/analysis")
import wd_inputs as WI
_s = importlib.util.spec_from_file_location("c04c", f"{ROOT}/scripts/04c_pairs_links.py"); C4 = importlib.util.module_from_spec(_s); _s.loader.exec_module(C4)
TSTAR, Y0, Y1, SEM_MES = 2024, 2019, 2025, 52 / 12
TOL_NACIONAL, TOL_EURO = .20, .01      # regla de moneda del 21 dic 2026
GRUPO = {"low": "bajo", "lower-middle": "medio_bajo", "upper-middle": "medio_alto", "high": "alto"}
ARCH = {"emp2": "EMP_TEMP_SEX_OC2_NB_A", "inf2": "EMP_NIFL_SEX_OC2_NB_A", "asal2": "EES_TEES_SEX_OC2_NB_A", "horas2": "HOW_TEMP_SEX_OC2_NB_A", "emp1": "EMP_TEMP_SEX_OCU_NB_A", "horas1": "HOW_TEMP_SEX_OCU_NB_A", "ehra": "EAR_EHRA_SEX_OCU_CUR_NB_A", "emta": "EAR_EMTA_SEX_OCU_CUR_NB_A", "asal1": "EES_TEES_SEX_OCU_NB_A"}
FECHA = dict.fromkeys(ARCH, "2026-12-14") | {"asal1": "2026-12-19"}      # instantánea de cada serie; asal1 se bajó por PN-5

def serie(d, pref, cur=None):
    """{(país, sexo, año): {código: valor}} de los grupos 1-9 (sin 0, X ni TOTAL). Rechaza duplicados. cur: tipo de moneda (CUR_TYPE_*), solo valores > 0."""
    d = d[d.classif1.str.fullmatch(pref + (r"[1-9]\d" if "OC2" in pref else "[1-9]")) & d.obs_value.notna()]
    if cur: d = d[(d.classif2 == cur) & (d.obs_value > 0)]
    if d.duplicated(["ref_area", "sex", "classif1", "time"]).any(): raise WI.Rechazo(f"{pref}: más de un valor por país, sexo, grupo y año")
    o = {}
    for c, s, k, y, v in zip(d.ref_area, d.sex.str[-1], d.classif1.str[len(pref):], d.time, d.obs_value): o.setdefault((c, s, int(y)), {})[k] = float(v)
    return o

def dato(d, i, t): return float(d.loc[i, t]) if i in d.index and t in d.columns and pd.notna(d.loc[i, t]) else np.nan

def elegir_anio(EH, MM, c, s, base, cpi=None):
    """Regla de 02b: año con >= 8 grupos a ± 2 años; horario antes que mensual; el más cercano y, en empate, el más reciente. Con cpi: solo años con IPC del país en WDI."""
    z = [(y, "horario") for (a, b, y), v in EH.items() if a == c and b == s and abs(y - base) <= 2 and len(v) >= 8] + [(y, "mensual/horas") for (a, b, y), v in MM.items() if a == c and b == s and abs(y - base) <= 2 and len(v) >= 8]
    if cpi is not None: z = [q for q in z if not np.isnan(dato(cpi, c, q[0]))]
    return min(z, key=lambda q: (q[1] != "horario", abs(q[0] - base), -q[0])) if z else None

def motivo_exclusion(c, e, conv, cpi):
    """Motivo exacto por el que un país con ingreso publicado queda fuera (G1-12 y regla del año de ingreso con IPC). e: elección con IPC, o None."""
    hay = lambda d: any(not np.isnan(dato(d, c, t)) for t in d.columns); m = [x for x, d in (("sin IPC en ningún año", cpi), ("sin tipo de cambio en ningún año", conv)) if not hay(d)]
    if m: return "; ".join(m)
    return "sin IPC en el año del ingreso ni en otro año de la ventana" if e is None else "sin ningún año hasta T* con IPC y tipo de cambio a la vez"

def inflacion_max(cpi, c, y):
    """Fórmula de 02b: mayor inflación anual (%) después del año y; nan si no hay IPC posterior."""
    x = cpi.loc[[c]].T[c].pct_change(fill_method=None) * 100; x = x[x.index > y]; return float(x.max()) if x.notna().any() else np.nan

def residuo_asalariados(d, c, y, pref="OC2_ISCO08_"):
    """{sexo: (TOTAL - subgrupos - FF. AA. - sin clasificar) / TOTAL} de los asalariados a 2 dígitos del país y año. None si no hay TOTAL. Una celda ausente cuenta como 0: es lo que mide."""
    q = d[(d.ref_area == c) & (d.time == y) & d.obs_value.notna() & d.classif1.str.startswith(pref)].reset_index(drop=True); k = q.classif1.str[len(pref):]; o = {}
    for s in "TMF":
        z = q[q.sex.str[-1] == s]; n = k[z.index]; tot = z.obs_value[n == "TOTAL"].sum(); o[s] = float(1 - z.obs_value[n.str.fullmatch(r"\d\d") | (n == "X")].sum() / tot) if tot > 0 else None
    return o

def resumen_residuo(D):
    """Por sexo: países con residuo > 1, 2 y 5 %, y el máximo con su país."""
    o = {}
    for s in "TMF": v = {c: x[s] for c, x in D.items() if x[s] is not None}; m = max(v, key=v.get, default=None); o[s] = {"paises": len(v), **{f"mas_de_{u}pct": sum(x > u / 100 for x in v.values()) for u in (1, 2, 5)}, "maximo": v.get(m), "pais_maximo": m}
    return o

def anio_asalariados(A, c, y, propio, regla):
    """PN-3. A: serie de asalariados. Devuelve el año, o None si no hay ninguno con hombres, mujeres y total a ± 2 años."""
    if regla == "empleo": return y
    if regla == "propio": return y if pd.isna(propio) else int(propio)
    z = [q for q in range(y - 2, y + 3) if all((c, s, q) in A for s in "TMF")]; return min(z, key=lambda q: (abs(q - y), -q)) if z else None

def cobertura_asalariados(E, A, c, y, ya):
    """Por sexo: subgrupos con empleo, cuántos tienen dato de asalariados y fracción del empleo en los que no lo tienen (el panel los deja en 0). Un 0 publicado es un dato. Solo conteos."""
    o = {"anio_empleo": y, "anio_asal": ya}
    for s in "TMF":
        e = {k: v for k, v in E.get((c, s, y), {}).items() if v > 0}; a = A.get((c, s, ya), {}); sin = sorted(set(e) - set(a)); t = sum(e.values())
        o[s] = {"subgrupos_con_empleo": len(e), "subgrupos_con_asalariados": len(e) - len(sin), "frac_empleo_sin_dato": sum(e[k] for k in sin) / t if t else None, "subgrupos_sin_dato": sin}
    return o

def factor_tstar(c, y, conv, cpi, tstar=TSTAR):
    """Factor moneda local del año y -> US$ de T*. Sin IPC o conversión en T*: último año con ambos y luego IPC de EE. UU. (G1-12). (factor, bandera) o (nan, True)."""
    v = dato
    if np.isnan(v(cpi, c, y)): return np.nan, True
    if not np.isnan(v(cpi, c, tstar)) and not np.isnan(v(conv, c, tstar)): return v(cpi, c, tstar) / v(cpi, c, y) / v(conv, c, tstar), False
    t = [q for q in conv.columns if q < tstar and not np.isnan(v(cpi, c, q)) and not np.isnan(v(conv, c, q))]
    if not t: return np.nan, True
    q = max(t); return v(cpi, c, q) / v(cpi, c, y) / v(conv, c, q) * v(cpi, "USA", tstar) / v(cpi, "USA", q), True

def moneda_serie(lcu, usd, pil, c, y, fx, ppa, tstar=TSTAR):
    """Regla de moneda de una serie. lcu, usd, pil: {gran grupo: valor} en CUR_TYPE_LCU, _USD y _PPP. Devuelve estado ('nacional', 'euros' o 'sin_comprobar'), tipos y los factores por los que se multiplica la serie para US$ (factor) y para PPA (factor_ppa)."""
    imp = lambda d: float(np.median(q)) if (q := [lcu[g] / d[g] for g in lcu if d.get(g, 0) > 0]) else np.nan; i = imp(usd); n, e = dato(fx, c, y), dato(fx, "EMU", y)
    o = {"implicito": i, "tipo_nacional": n, "tipo_emu": e, "factor": 1.0, "factor_ppa": 1.0}
    if np.isnan(i) or np.isnan(n): return o | {"estado": "sin_comprobar", "motivo": "; ".join(m for m, z in (("sin serie CUR_TYPE_USD", i), ("sin tipo de cambio nacional ese año", n)) if np.isnan(z))}
    if abs(i / n - 1) <= TOL_NACIONAL: return o | {"estado": "nacional"}
    if np.isnan(e) or abs(i / e - 1) > TOL_EURO: raise WI.Rechazo(f"{c} {y}: el tipo implícito de ILOSTAT ({i:.5g}) no es el nacional ({n:.5g}) ni el del euro ({e:.5g})")
    if abs(dato(fx, c, tstar) / dato(fx, "EMU", tstar) - 1) <= TOL_EURO: raise WI.Rechazo(f"{c} {y}: serie en euros anterior a la entrada en el euro; el tipo de {tstar} no está en la moneda de {y}")
    ip, p = imp(pil), dato(ppa, c, y); en_euros, en_nacional = abs(ip / p - 1) <= TOL_NACIONAL, abs(ip / (p * e / n) - 1) <= TOL_NACIONAL
    if en_euros == en_nacional: raise WI.Rechazo(f"{c} {y}: serie en euros y no se puede decidir la moneda del factor PPA de WDI (ILOSTAT {ip:.5g}, WDI {p:.5g}, WDI en euros {p * e / n:.5g})")
    return o | {"estado": "euros", "factor": n / e, "factor_ppa": n / e if en_nacional else 1.0, "ppa_implicita_ilostat": ip, "ppa_wdi": p, "ppa_wdi_en": "moneda nacional" if en_nacional else "euros"}

def construir(ilo, fx, ppa, cpi, cob, anio_asal):
    """ilo: tablas con las claves de ARCH. cob: coverage_matrix (índice iso3). Devuelve (panel, informe de cobertura)."""
    if anio_asal not in WI.PN3: raise WI.Rechazo(f"falta la decisión PN-3 (año de los asalariados a 2 dígitos); la toma autor principal: --anio-asalariados {WI.PN3}")
    S = {k: serie(ilo[k], "OC2_ISCO08_") for k in ("emp2", "inf2", "asal2", "horas2")} | {k: serie(ilo[k], "OCU_ISCO08_", "CUR_TYPE_LCU" if k in ("ehra", "emta") else None) for k in ("emp1", "horas1", "asal1", "ehra", "emta")}
    USD, PIL = ({k: serie(ilo[k], "OCU_ISCO08_", f"CUR_TYPE_{m}") for k in ("ehra", "emta")} for m in ("USD", "PPP")); FU = {k: {(c, s, int(y)): f for c, s, y, f in zip(q.ref_area, q.sex.str[-1], q.time, q.source)} if "source" in (q := ilo[k]) else {} for k in ("ehra", "emta")}; MON = []
    MM = {k: {g: v / (S["horas1"][k][g] * SEM_MES) for g, v in d.items() if S["horas1"].get(k, {}).get(g, 0) > 0} for k, d in S["emta"].items()}; EH = S["ehra"]; F, X = [], {"excluidos": {}, "avisos": [], "estrictos_sin_asalariados": {}, "asalariados_de_otro_anio": {}, "cobertura_asalariados": {}, "residuo_asalariados": {}, "ingreso_anio_sustituido": {}, "un_digito": {"sin_asalariados": {}, "asalariados_de_otro_anio": {}}}
    def tot(d, pref): q = d[d.classif1 == pref + "TOTAL"]; return {(c, s, int(y)): v for c, s, y, v in zip(q.ref_area, q.sex.str[-1], q.time, q.obs_value)}
    T1 = tot(ilo["emp1"], "OCU_ISCO08_"); casos = [(c, "estricto", int(cob.emp2_anio[c])) for c in cob.index[cob.d6_strict]] + [(c, "solo_anyyear", int(cob.d6_anyyear_anio[c])) for c in cob.index[cob.d6_anyyear & ~cob.d6_strict]]
    for c in cob.index[~cob.d6_res2d]:
        y = [q for (a, s, q) in S["emp1"] if a == c and s == "T" and Y0 <= q <= Y1 and all((c, x, q) in S["emp1"] and T1.get((c, x, q), 0) > 0 and 1 - sum(S["emp1"][c, x, q].values()) / T1[c, x, q] <= .05 for x in "TMF")]
        if y and elegir_anio(EH, MM, c, "T", max(y)): casos.append((c, "un_digito", max(y)))
    for c, cj, y in casos:
        e0 = {s: elegir_anio(EH, MM, c, s, y) for s in "TMF"}; e = {s: elegir_anio(EH, MM, c, s, y, cpi) for s in "TMF"}; m = cob.loc[c]
        if e0["T"] is None: X["excluidos"][c] = "sin ancla salarial en >= 8 grupos"; continue
        if cj == "estricto" and (int(m.ear_anio), m.ear_origen) != e0["T"]: raise WI.Rechazo(f"{c}: año u origen del ingreso distinto de coverage_matrix")
        if e["T"] is None: X["excluidos"][c] = motivo_exclusion(c, None, fx, cpi); continue
        w, f_t, mon = {}, False, {}
        def euros(s, y, orig, uso):      # (factor US$, factor PPA) de la regla de moneda; cada serie se comprueba y se anota una vez
            if (s, y, orig) not in mon: q = "ehra" if orig == "horario" else "emta"; mon[s, y, orig] = {"iso3": c, "conjunto": cj, "sexo": s, "anio": y, "origen": orig, "uso": uso, "fuente": FU[q].get((c, s, y))} | moneda_serie(S[q][c, s, y], USD[q].get((c, s, y), {}), PIL[q].get((c, s, y), {}), c, y, fx, ppa)
            return mon[s, y, orig]["factor"], mon[s, y, orig]["factor_ppa"]
        for s, r in e.items():
            if r is None: w[s] = w["p" + s] = {}; continue
            z, zp = euros(s, *r, "principal"); a = (EH if r[1] == "horario" else MM)[c, s, r[0]]; (k, b), (p, _) = factor_tstar(c, r[0], fx, cpi), factor_tstar(c, r[0], ppa, cpi); w[s], w["p" + s] = {g: v * z * k for g, v in a.items()}, {g: v * zp * p for g, v in a.items()}; f_t |= b and s == "T"
        if np.isnan(list(w["T"].values())).any(): X["excluidos"][c] = motivo_exclusion(c, e["T"], fx, cpi); continue
        f_y = e["T"] != e0["T"]; infl = inflacion_max(cpi, c, e["T"][0]) if f_y else m.inflacion_max_desde_anio_ear
        if e != e0: X["ingreso_anio_sustituido"][c] = {"conjunto": cj, **{s: [e0[s], e[s]] for s in "TMF" if e[s] != e0[s]}}
        k, yT = factor_tstar(c, e["T"][0], fx, cpi)[0], e["T"][0]; hh, mm = EH.get((c, "T", yT), {}), MM.get((c, "T", yT), {})
        hh, mm = ({g: v * euros("T", yT, n, "alternativa")[0] for g, v in d.items()} for n, d in (("horario", hh), ("mensual/horas", mm))); MON += mon.values()
        d1 = cj == "un_digito"; E = S["emp1" if d1 else "emp2"]; H = S["horas1" if d1 else "horas2"]; A = S["asal1" if d1 else "asal2"]
        propio = max((q for a, s, q in A if a == c and s == "T" and Y0 <= q <= Y1 and all((c, x, q) in A for x in "MF")), default=np.nan) if d1 else m.asal2_anio; ya = anio_asalariados(A, c, y, propio, anio_asal); yi = None if pd.isna(m.inf2_anio) else int(m.inf2_anio); h2a = bool(m.d6_inf) and cj == "estricto"
        h3c = bool(all(e[s] for s in "MF")) and cj == "estricto"; cods = sorted(set().union(*(E.get((c, s, y), {}) for s in "TMF")))
        for o in cods:
            g = o[0]; f = {"iso3": c, "grupo": GRUPO[m.ingreso_adi], "conjunto": cj, "isco2": o + "_" if d1 else o, "isco1": g, "origen": e["T"][1], "anio_empleo": y, "anio_ingreso": e["T"][0], "anio_asal": np.nan if ya is None else ya, "f_asal_anio": ya is not None and ya != y, "f_ingreso_anio": f_y, "f_tstar": f_t, "f_lbn": c == "LBN", "f_inflacion50": bool(infl > 50), "f_h2a": h2a, "f_h3c": h3c,
                           "w1_T_horario": hh.get(g, np.nan) * k, "w1_T_mensual": mm.get(g, np.nan) * k, "inf": np.nan, "formal": np.nan}
            for s in "TMF": f |= {f"emp_{s}": E.get((c, s, y), {}).get(o, 0.0), f"asal_{s}": np.nan if (c, s, ya) not in A else A[c, s, ya].get(o, 0.0), f"asal_falta_{s}": o not in A.get((c, s, ya), {}), f"horas_{s}": H.get((c, s, y), {}).get(o, np.nan), f"horas1_{s}": S["horas1"].get((c, s, y), {}).get(g, np.nan), f"w1_{s}": w[s].get(g, np.nan), f"w1ppa_{s}": w["p" + s].get(g, np.nan)}
            if h2a:
                i, n = S["inf2"].get((c, "T", yi), {}).get(o, 0.0), E.get((c, "T", yi), {}).get(o, 0.0); f["inf"], f["formal"] = i, max(n - i, 0.0)
                if i > n * 1.001: X["avisos"].append(f"{c} {o}: informal > empleo")
            F.append(f)
        if e["F"] and e["M"] and e["F"] != e["M"]: X["avisos"].append(f"{c}: ingreso de mujeres y hombres de distinto año u origen")
        Z = X["un_digito"] if d1 else X
        if ya is not None and ya != y: Z["asalariados_de_otro_anio"][c] = [y, ya]
        if cj == "estricto": X["cobertura_asalariados"][c] = {"grupo": GRUPO[m.ingreso_adi], **cobertura_asalariados(E, A, c, y, ya)}; X["residuo_asalariados"][c] = residuo_asalariados(ilo["asal2"], c, ya)
        if not all((c, s, ya) in A for s in "TMF"):
            X["avisos"].append(f"{c}: sin asalariados a {1 if d1 else 2} dígito{'' if d1 else 's'} en {'± 2 años' if ya is None else ya}")
            if d1: Z["sin_asalariados"][c] = GRUPO[m.ingreso_adi]
            if cj == "estricto": X["estrictos_sin_asalariados"][c] = GRUPO[m.ingreso_adi]
    ap = lambda x: abs(x["implicito"] / x["tipo_nacional"] - 1); na = [x for x in MON if x["estado"] == "nacional"]; mx = max(na, key=ap, default=None)
    X["conversion_moneda"] = {"regla": f"implícito = mediana(CUR_TYPE_LCU / CUR_TYPE_USD); si difiere de PA.NUS.FCRF nacional en más de {TOL_NACIONAL:.0%} y coincide con EMU (± {TOL_EURO:.0%}), la serie está en euros y se multiplica por FCRF(país, año) / FCRF(EMU, año); en PPA solo si el factor PPA de WDI está en moneda nacional (comparado con el implícito de ILOSTAT, ± {TOL_NACIONAL:.0%})", "decision": "autor principal, 21 dic 2026, 12:42 PM (UTC-5), docs/decisions.md",
                              "series_revisadas": len(MON), "series_en_moneda_nacional": len(na), "max_diferencia_en_moneda_nacional": mx and mx | {"diferencia": ap(mx)}, "paises_en_euros": {u: sorted({x["iso3"] for x in MON if x["estado"] == "euros" and x["uso"] == u}) for u in ("principal", "alternativa")},
                              "ppa_wdi_ya_en_euros": sorted({x["iso3"] for x in MON if x.get("ppa_wdi_en") == "euros"}), "series_en_euros": [x for x in MON if x["estado"] == "euros"], "series_sin_comprobar": [x for x in MON if x["estado"] == "sin_comprobar"]}
    P = pd.DataFrame(F); C = P.drop_duplicates(["iso3", "conjunto"]); B = C[C.conjunto == "estricto"]
    X |= {"paises_por_conjunto": C.conjunto.value_counts().to_dict(), "estrictos_por_grupo": B.grupo.value_counts().to_dict(), "estrictos_por_origen": B.origen.value_counts().to_dict(), "banderas": {k: int(B[k].sum()) for k in (*WI.FLAGS, "f_ingreso_anio")}, "residuo_asalariados_resumen": resumen_residuo(X["residuo_asalariados"]), "h2a_por_grupo": B[B.f_h2a].grupo.value_counts().to_dict()}; return P, X

def leer_wdi(i):
    with zipfile.ZipFile(f"data/raw/wdi/wdi_{i}_2026-12-14.zip") as z: d = pd.read_csv(io.BytesIO(z.read([x for x in z.namelist() if x.startswith("API_")][0])), skiprows=4).set_index("Country Code")
    d = d[[c for c in d if c.isdigit()]]; d.columns = d.columns.astype(int); return d

def comprobar_pn3(v, texto):
    if v is None: raise WI.Rechazo(f"falta la decisión PN-3 (año de los asalariados a 2 dígitos); la toma autor principal: --anio-asalariados {WI.PN3}")
    if not WI.registrada("PN-3", "pn3", v, texto): raise WI.Rechazo(f"PN-3 no está registrada en docs/decisions.md con pn3={v}")

def main(argv=None):
    a = argparse.ArgumentParser(description="Panel de países", allow_abbrev=False); a.add_argument("--anio-asalariados", choices=WI.PN3, help="PN-3, sin valor por defecto"); a.add_argument("--out-dir", required=True); a.add_argument("--autorizacion-pa1", required=True); a = a.parse_args(argv)
    try:
        md = open(f"{ROOT}/docs/decisions.md").read(); C4.autorizado(a.autorizacion_pa1, md); comprobar_pn3(a.anio_asalariados, md); out = C4.salida_nueva(a.out_dir, ["country_panel.parquet", "country_panel_report.json"])
    except WI.Rechazo as ex: print(f"RECHAZADO: {ex}", file=sys.stderr); return 2
    os.chdir(ROOT); rutas = {k: f"data/raw/ilostat/{v}_{FECHA[k]}.csv.gz" for k, v in ARCH.items()}; falta = [f for f in rutas.values() if not os.path.isfile(f)]
    if falta: print(f"RECHAZADO: faltan instantáneas de ILOSTAT {falta}: scripts/download_data.sh --only ilostat_a (y la fecha en FECHA)", file=sys.stderr); return 2
    cob = pd.read_csv("data/processed/coverage_matrix.csv", index_col="iso3")
    try: P, X = construir({k: pd.read_csv(f, low_memory=False) for k, f in rutas.items()}, leer_wdi("PA.NUS.FCRF"), leer_wdi("PA.NUS.PPP"), leer_wdi("FP.CPI.TOTL"), cob, a.anio_asalariados)
    except WI.Rechazo as ex: print(f"RECHAZADO: {ex}", file=sys.stderr); return 2
    P.to_parquet(f"{out}/country_panel.parquet", index=False); X |= {"argumentos": vars(a), "entradas_sha256": {k: WI.sha_archivo(f) for k, f in rutas.items()}, "sha256_script": WI.sha_archivo(os.path.abspath(__file__)), "salidas_sha256": {"country_panel.parquet": WI.sha_archivo(f"{out}/country_panel.parquet")}, "commit": WI.commit()}
    with open(f"{out}/country_panel_report.json", "x") as fh: json.dump(WI.limpio(X), fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: X[k] for k in ("paises_por_conjunto", "estrictos_por_grupo", "estrictos_por_origen", "h2a_por_grupo", "banderas", "excluidos", "ingreso_anio_sustituido", "residuo_asalariados_resumen", "estrictos_sin_asalariados", "asalariados_de_otro_anio", "un_digito")} | {"conversion_moneda": {k: X["conversion_moneda"][k] for k in ("series_revisadas", "paises_en_euros")}} | {"subgrupos_sin_asalariados": {c: [v["T"]["subgrupos_con_asalariados"], v["T"]["subgrupos_con_empleo"], v["T"]["frac_empleo_sin_dato"]] for c, v in X["cobertura_asalariados"].items() if v["T"]["subgrupos_sin_dato"]}}, ensure_ascii=False)); return 0

if __name__ == "__main__": sys.exit(main())
