"""CLI del análisis (plan 05 §1, §3, §6). Modos excluyentes:
  prueba : .venv/bin/python -I analysis/wd_run.py --modo-prueba --entrada DIR --out-dir outputs/runs/prep_analysis/X [--B 200] [--pa3 ...]
  oficial: .venv/bin/python -I analysis/wd_run.py --oficial --out-dir outputs/analysis/X --<entrada> RUTA ... --pa2 ... --pn4 ...   (todas las decisiones, sin valor por defecto; B = 1.000)
El oficial exige outputs/analysis/GATE.json (tras la revisión de Fable). Salida 2 = rechazo, sin ningún cálculo; motivo en validation_report.json. No hay modo parcial.
PA-18 se exige solo con --nivel-b (n3=pa18_solo_con_nivel_b, docs/decisions.md).
PN-6 y PN-7 se piden también en prueba: no tienen valor por defecto en ningún modo. --calificador-fallido (prereg §6) solo se usa si agreement.csv registra el fallo.
Salida 3 = fallo interno, también con validation_report.json y sin resultados; si falla la escritura pueden quedar tablas sueltas, pero sin run_manifest.json la carpeta no es una corrida
(WI.leer_corrida la rechaza) y no se toca claims.jsonl."""
import sys; sys.dont_write_bytecode = True
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, hashlib, json, traceback
import numpy as np, pandas as pd
import cost_model as CM, wd_inputs as WI, wd_estimands as WE, wd_inference as INF, wd_bootstrap as BT, wd_specs as SP, wd_level_b as LB, wd_fig as FG
B_OFICIAL, B_PRUEBA = 1000, 200
EN = {"bajo": "Low income", "medio_bajo": "Lower-middle", "medio_alto": "Upper-middle", "alto": "High income"}
TABLAS = {"H1": ["H1a", "H1b", "H1b_E", "H1b_M", "H1c_pendiente"], "H2a": ["H2a"], "H3a": ["H3a"], "H3b": ["H3b", "G[bajo+medio_bajo]", "H3b_solo_bajo", "G[bajo]"], "H3c": ["H3c", "H3c_salario_comun", "H3c_E", "H3c_M"]}
H3_DIF = [*TABLAS["H3a"], *TABLAS["H3b"], *TABLAS["H3c"]]      # sensibilidad que completa asalariados por diferencia
NOTA = {"H1c_pendiente": "descriptiva; mecánica", "H2a": "replicación; población: todos los ocupados, no solo asalariados, porque la informalidad a 2 dígitos de ILOSTAT corresponde a ocupados; el eje población no cambia H2a (H5, docs/deviations.md)", "H3a": "replicación", "H3b_solo_bajo": "descriptiva ({n_bajo} países)", "G[bajo]": "descriptiva", "H3c_salario_comun": "sensibilidad"}
# claims.jsonl: columnas que identifican cada fila; GRANDES: una entrada por archivo (sus celdas se citan por archivo, fila y SHA-256)
E_ = ["salario", "estimando"]
CLAIMS = {"tests_family.csv": ["hipotesis"], "null_rule.csv": ["grupo"], "R_E_M_by_group.csv": ["salario", "grupo", "medida"], "kappa_star.csv": ["salario", "nivel", "unidad", "q"], "variance_layers.csv": [*E_, "capa"],
          "kappa_by_class.csv": ["clase", "config", "generador"], **{f"{k}.csv": E_ for k in TABLAS}, "robustness_H3_asalariados.csv": E_, **{f"robustness_{k}.csv": ["eje", "etiqueta"] for k in SP.ROBUSTEZ}, "robustness_paises_ic.csv": ["etiqueta", "estimando"], "robustness_origen_ingreso.csv": ["iso3"], "robustness_madagascar.csv": ["caso", "salario", "estimando"], "spec_summary.csv": ["estimando"]}
GRANDES = ("curve_Rc.csv", "spec_curve.csv", "R_E_M_by_country.csv", "agent_cost_by_class.parquet")
DEF_K = {"pais": "kappa*_c(q) (prereg §5)", "grupo": "kappa* de la curva media del grupo; no es kappa*_c", "grupo_mediana": "mediana de kappa*_c entre los países del grupo"}

def construir_parser():
    p = argparse.ArgumentParser(description="Análisis WD", allow_abbrev=False); g = p.add_mutually_exclusive_group(required=True); g.add_argument("--modo-prueba", action="store_true"); g.add_argument("--oficial", action="store_true")
    p.add_argument("--out-dir", required=True); p.add_argument("--entrada", help="solo prueba: carpeta con los nombres estándar"); p.add_argument("--B", type=int); p.add_argument("--factor-replicas", type=float, help="Nivel B: factor de varianza de las réplicas; obligatorio si hay celdas")
    p.add_argument("--calificador-fallido", choices=WI.PANEL, help="prereg §6: calificador que no supera el test-retest; pasa a sensibilidad y S0 usa los otros dos (P04-1)")
    for k in (*WI.ENTRADAS, *WI.OPCIONALES): p.add_argument(f"--{k.replace('_', '-')}")
    for k, (i, op, _, q) in WI.DECISIONES.items(): p.add_argument(f"--{k.replace('_', '-')}", choices=op, help=f"{i}: {q}. La decide autor principal: en oficial debe constar en docs/decisions.md como {k}=<valor>" + (" y se exige solo con --nivel-b" if k in WI.DEC_NIVEL_B else ""))
    return p

def argumentos(argv):
    p = construir_parser(); a = p.parse_args(argv); dec = {k: getattr(a, k) for k in WI.DECISIONES}; rutas = {k: getattr(a, k) for k in (*WI.ENTRADAS, *WI.OPCIONALES)}
    if a.oficial:
        falta = [f"--{k.replace('_', '-')} ({WI.DECISIONES[k][0]})" for k in WI.exigidas(bool(rutas["nivel_b"])) if dec[k] is None]
        if falta: p.error("decisiones sin valor (no hay valor por defecto): " + ", ".join(falta))
        dec = {k: v for k, v in dec.items() if v is not None}      # N3: sin Nivel B puede faltar pa18; si se da, debe constar igual en decisions.md
        if a.entrada: p.error("--entrada solo vale con --modo-prueba")
        if a.B not in (None, B_OFICIAL): p.error("oficial: B = 1.000 (prereg §6)")
        a.B = B_OFICIAL
    else:
        dec = {k: v or WI.VALORES_PRUEBA.get(k) for k, v in dec.items()}; a.B = a.B or B_PRUEBA
        if a.entrada: rutas = {k: rutas[k] or next((f for f in (f"{a.entrada}/{WI.A4.nombre(n, True)}",) if os.path.exists(WI._real(f))), None) for k, n in (WI.ENTRADAS | WI.OPCIONALES).items()}
    if a.B < 2: p.error("--B debe ser >= 2")
    if rutas["nivel_b"] and a.factor_replicas is None: p.error("--nivel-b exige --factor-replicas")
    return a, dec, rutas

def ic_tabla(x, X, ks, n_bajo): return pd.DataFrame([{"estimando": k, "estimacion": x[k], **dict(zip(("ic_lo", "ic_hi"), INF.ic95(X[k]))), "nota": NOTA.get(k, "").replace("{n_bajo}", str(n_bajo))} for k in ks])

def ic_paises(m, dec, B):
    """IC de las sensibilidades de países, incluida la obligatoria de origen horario (§4, §5), con W0 y las mismas extracciones de las capas 1-3."""
    F = []
    for n, c in SP.PAISES:
        sp = SP.R(m.s0, **c)
        try: x = WE.punto(m, sp, dec); X = BT.Bootstrap(m, sp, dec, reglas=("W0",)).correr(B)["W0"]
        except WE.NoDisponible as ex: F.append({"etiqueta": n, "estimando": "", "estado": f"no disponible: {ex}"}); continue
        F += [{"etiqueta": n, "estimando": k, "estado": "ok", "n_paises": len(x["PA"].iso), "estimacion": x["est"][k], **dict(zip(("ic_lo", "ic_hi"), INF.ic95(X[k]))), "frac_sin_valor": float(X[k].isna().mean())} for k in SP.COLS]
    return pd.DataFrame(F, columns=["etiqueta", "estimando", "estado", "n_paises", "estimacion", "ic_lo", "ic_hi", "frac_sin_valor"])

def h3_por_diferencia(m, dec, B, P, reglas=("W0", "W2")):
    """Sensibilidad de H3 (PN-3, segunda parte): asalariados completados por diferencia cuando falta exactamente un sexo, con las mismas extracciones que S0. P: {regla: punto de S0}."""
    sp = SP.R(m.s0, asalariados="por_diferencia"); X = BT.Bootstrap(m, sp, dec, reglas=reglas).correr(B); F = []
    for r in reglas:
        x = WE.punto(m, SP.R(sp, salario=r), dec); c = x["PA"].completado
        F += [{"salario": r, "estimando": k, "estimacion": x["est"][k], **dict(zip(("ic_lo", "ic_hi"), INF.ic95(X[r][k]))), "S0": P[r]["est"][k], "diferencia_con_S0": x["est"][k] - P[r]["est"][k],
               "celdas_completadas_M": c["celdas_M"], "celdas_completadas_F": c["celdas_F"], "paises_completados": len(c["paises"]), "nota": "sensibilidad: asalariados del sexo que falta = total - otro sexo"} for k in H3_DIF]
    return pd.DataFrame(F)

def madagascar(m, dec, B, P, X, reglas=("W0", "W2")):
    """robustness_madagascar.csv: S0 (sin Madagascar), Madagascar con el salario x 1.000 (factor inferido) y con el publicado, con las mismas semillas. P y X: punto y bootstrap de S0.
    n_*: países de cada muestra. regla_nula_cumple: veredicto conjunto de la regla nula (PA-7) en ese caso."""
    F = []
    for n, v in SP.MADAGASCAR:
        sp = SP.R(m.s0, implausibles=v); Z = X if v == m.s0.implausibles else BT.Bootstrap(m, sp, dec, reglas=reglas).correr(B)
        for r in reglas:
            x = P[r] if v == m.s0.implausibles else WE.punto(m, SP.R(sp, salario=r), dec); PA = x["PA"]; nula = bool(INF.regla_nula(x["est"], Z[r], dec).la_puerta_no_muerde.iat[0])
            c = {"n_paises": len(PA.iso), "n_bajo": int((PA.grupo == "bajo").sum()), "n_h2a": int(PA.sub["h2a"].sum()), "n_h3c": int(PA.sub["h3c"].sum()), "madagascar_en_la_muestra": bool(np.isin(list(WI.EXCLUSIONES), PA.iso).any()), "regla_nula_cumple": nula}
            F += [{"caso": n, "salario": r, "estimando": k, "estimacion": x["est"][k], **dict(zip(("ic_lo", "ic_hi"), INF.ic95(Z[r][k]))), "diferencia_con_S0": x["est"][k] - P[r]["est"][k], **c} for k in SP.COLS]
    return pd.DataFrame(F)

def resumen_specs(E):
    """Rango de la curva de especificaciones por hipótesis."""
    Z = E[E.estado == "ok"]; s0 = E[E.bloque == "S0"].iloc[0]; return pd.DataFrame([{"estimando": h, "S0": s0[h], "n": int(Z[h].notna().sum()), "minimo": Z[h].min(), "mediana": Z[h].median(), "maximo": Z[h].max(), "frac_mismo_lado_que_S0": float((np.sign(Z[h].dropna() - WE.NULO[h]) == np.sign(s0[h] - WE.NULO[h])).mean())} for h in INF.FAMILIA])

def calcular(I, dec, B, factor_replicas=None, fallido=None):
    """{nombre de archivo: tabla}, figuras y resumen. No lee ni escribe."""
    m = WE.Motor(I, fallido)
    if "nivel_b" in I:
        er = [f"nivel_b {p}: {e}" for p, c in I["nivel_b"].groupby("pais") for e in LB.validar_celdas(c, m.occ)]
        if er: raise WI.Rechazo(" | ".join(er))
    T, reglas = {}, ("W0", "W2"); P = {r: WE.punto(m, SP.R(m.s0, salario=r), dec) for r in reglas}; bt = BT.Bootstrap(m, m.s0, dec); X = bt.correr(B, curva=True); g = CM.REJILLA_D4; C, K, Q, N = [], [], [], []
    for r in reglas:
        PA, e = P[r]["PA"], P[r]["est"]; Rk = WE.curva(PA, P[r]["Ac"]); U = [("pais", c, Rk[i], X["curva_pais"][r][:, i]) for i, c in enumerate(PA.iso)] + [("grupo", k, v, X["curva_grupo"][r][k]) for k, v in WE.curvas_grupo(Rk, PA, dec).items()]
        for n, u, v, z in U:
            lo, hi = np.nanpercentile(z, [2.5, 97.5], axis=0) if not np.isnan(v).all() else (v, v); C.append(pd.DataFrame({"salario": r, "nivel": n, "unidad": u, "kappa": g, "R": v, "ic_lo": lo, "ic_hi": hi}))
            for q in WE.QS: k = WE.kappa_estrella(z, q); K.append({"salario": r, "nivel": n, "unidad": u, "definicion": DEF_K[n], "q": q, "kappa_estrella": WE.kappa_estrella(v, q)[0], **dict(zip(("ic_lo", "ic_hi"), INF.ic95(k))), "frac_sin_valor": float(np.isnan(k).mean())})
        for q in WE.QS:                                                              # H10: mediana de κ*_c, la cantidad por país que define el preregistro
            kc = WE.kappa_estrella(Rk, q); kb = np.stack([WE.kappa_estrella(X["curva_pais"][r][:, i], q) for i in range(len(PA.iso))], 1)
            for k, gs in WE.GR.items(): s = np.isin(PA.grupo, gs); z = np.array([WE.mediana_kappa(a[s], b[s]) for a, b in zip(kb, X["n_pais"])]); K.append({"salario": r, "nivel": "grupo_mediana", "unidad": k, "definicion": DEF_K["grupo_mediana"], "q": q, "kappa_estrella": WE.mediana_kappa(kc[s]), **dict(zip(("ic_lo", "ic_hi"), INF.ic95(z))), "frac_sin_valor": float(np.isnan(z).mean())})
        f0 = BT.fraccion_E_cero(X[r])
        for k in WE.GR:
            for s in ("D", "Dcub", "V", "R", "E", "M"): Q.append({"salario": r, "grupo": k, "medida": s, "estimacion": e[f"{s}[{k}]"], **dict(zip(("ic_lo", "ic_hi"), INF.ic95(X[r][f"{s}[{k}]"]))), "nota": "", "frac_extracciones_E_cero": f0[k]})
            Q.append({"salario": r, "grupo": k, "medida": "Rg_sobre_Eg", "estimacion": float(WE._div(np.float64(e[f"R[{k}]"]), np.float64(e[f"E[{k}]"]))), **dict(zip(("ic_lo", "ic_hi"), INF.ic95(WE._div(X[r][f"R[{k}]"].to_numpy(float), X[r][f"E[{k}]"].to_numpy(float))))),
                      "nota": "informativa: cociente de las medias del grupo; M es la media de M_c (PA-6)" if dec["pa6"] == "media_Mc" else "igual a M (pa6=cociente)", "frac_extracciones_E_cero": f0[k]})
        N.append(pd.DataFrame({"salario": r, "iso3": PA.iso, "grupo": PA.grupo, "origen": PA.origen, "esquema_isco4": PA.esq, "salario_medio": PA.wmed, **{k: v for k, v in P[r]["pais"].items()}}))
    T["curve_Rc.csv"], T["kappa_star.csv"], T["R_E_M_by_group.csv"], T["R_E_M_by_country.csv"] = pd.concat(C), pd.DataFrame(K), pd.DataFrame(Q), pd.concat(N)
    for n, ks in TABLAS.items(): T[f"{n}.csv"] = pd.concat([ic_tabla(P[r]["est"], X[r], ks, int((P[r]["PA"].grupo == "bajo").sum())).assign(salario=r) for r in reglas])
    T["tests_family.csv"] = INF.familia(P["W0"]["est"], X["W0"], P["W2"]["est"], X["W2"], dec); T["null_rule.csv"] = INF.regla_nula(P["W0"]["est"], X["W0"], dec); T["variance_layers.csv"] = BT.varianza_por_capa(bt, B, dec, total=X)
    el, j = P["W0"]["elegida"].set_index("clase"), I["ejecuciones"]; kc = P["W0"]["kc"].assign(generador="ambos"); kc["elegida"] = kc.config == kc.clase.map(el.config); kp = pd.DataFrame(X["kappa"], columns=WI.CLASES)
    kc["kappa_elegida_ic_lo"], kc["kappa_elegida_ic_hi"] = (kc.clase.map({c: float(np.percentile(v, q, method="lower" if q < 50 else "higher")) for c, v in kp.items()}) for q in (2.5, 97.5)); kc["frac_extracciones_sin_config"] = kc.clase.map(np.isinf(kp).mean())
    u = j[~j.excluida.astype(bool)].drop_duplicates(["task_id", "generador"]); kc["hinst_una_sola_estimacion"] = kc.clase.map((u.hinst_min_openai.isna() | u.hinst_min_gemma.isna()).groupby(u.clase).sum())
    G = [WE.kappas(WE.preparar_ejecuciones(j, generador=x))[1].assign(generador=x) for x in WI.GENERADORES]; T["kappa_by_class.csv"] = pd.concat([kc, *G]).drop(columns=["costo", "horas_logradas"])
    T["agent_cost_by_class.parquet"] = kc[["clase", "config", "n", "tasa_exito", "kappa", "elegible", "elegida", "kappa_elegida_ic_lo", "kappa_elegida_ic_hi"]]
    E = SP.curva_especificaciones(m, dec); T["spec_curve.csv"], T["spec_summary.csv"], T["robustness_paises_ic.csv"] = E, resumen_specs(E), ic_paises(m, dec, B); T["robustness_H3_asalariados.csv"] = h3_por_diferencia(m, dec, B, P); T["robustness_madagascar.csv"] = madagascar(m, dec, B, P, X); T |= {f"robustness_{k}.csv": v for k, v in SP.robustez(E).items()} | {"robustness_origen_ingreso.csv": SP.origen_ingreso(m, dec)}; F = {}
    c0 = T["curve_Rc.csv"]; c0 = c0[(c0.salario == "W0") & (c0.nivel == "grupo")]
    F["fig_curve_Rc.pdf"] = [dict(titulo="Viability ratio by agent cost", xlab="Agent cost per human hour (US$, log scale)", ylab="R = V / D", xlim=(.01, 100), ylim=(0, 1), log=True, series=[dict(nombre=EN[k], x=d.kappa, y=d.R, lo=d.ic_lo, hi=d.ic_hi) for k in WI.GRUPOS for d in [c0[c0.unidad == k]]])]
    s = E[E.estado == "ok"].sort_values("H1a").reset_index(drop=True); s0 = s.index[s.bloque == "S0"]; F["fig_spec_curve.pdf"] = [dict(titulo="Specification curve: R, low + lower-middle income", xlab="Specifications, sorted", ylab="R", xlim=(0, len(s)), ylim=(0, 1), ref=.5, series=[dict(nombre="All specifications", x=s.index, y=s.H1a, puntos=.9), dict(nombre="Main (S0)", x=s0, y=s.H1a[s0], puntos=4)])]
    if "nivel_b" in I:
        for pais, c in I["nivel_b"].groupby("pais"):
            q = P["W0"]["PA"]; esq = q.esq[list(q.iso).index(pais)] if pais in q.iso else "w_geih_co"; A = m.matriz(*m.consenso(m.s0.panel), "primaria", dec)[esq]
            T[f"level_b_{pais}.csv"] = LB.con_ic(c, A, m.occ, P["W0"]["kappa"], dec, factor_replicas); alt = LB.corte_alterno(dec["pn4"]); T[f"level_b_h4_{pais}.csv"] = LB.figura_h4(c, A, m.occ, dec); F[f"fig_h4_{pais}.pdf"] = paneles_h4(T[f"level_b_h4_{pais}.csv"])
            T[f"level_b_h4_{pais}_robustez_{alt}.csv"] = z = LB.figura_h4(c, A, m.occ, dec | {"pn4": alt}); F[f"fig_h4_{pais}_robustez_{alt}.pdf"] = paneles_h4(z, f", {CORTE_EN[alt]}")      # PN-4
    return T, F, P

CORTE_EN = {"mediana_empleo": "weighted-median cut", "mediana_simple": "simple-median cut"}
def paneles_h4(h, sufijo=""):
    """Dos paneles (formal, informal) de la figura H4; mismos ejes."""
    tr = sorted(h.trimestre.unique()); pos = {t: i for i, t in enumerate(tr)}; mx = float(h.empleo.max()) * 1.05; pn = []
    for fo, n in ((True, "Formal"), (False, "Informal")):
        ser = [dict(nombre=f"{'15-29' if ed == '15-29' else '35-54'}, {dl_en}", x=z.trimestre.map(pos), y=z.empleo) for ed in ("15-29", "35-54") for dl, dl_en in (("alta", "high D"), ("baja", "low D")) for z in [h[(h.formal == fo) & (h.edad == ed) & (h.delegabilidad == dl)].sort_values("trimestre")]]
        pn.append(dict(titulo=n + sufijo, xlab="Quarter", ylab="Employment", xlim=(0, max(len(tr) - 1, 1)), ylim=(0, mx), xticks=[(i, t) for i, t in enumerate(tr)][::max(1, len(tr) // 5)], series=ser))
    return pn

def claims(T, hs, hashes):
    """Una entrada por celda numérica (o veredicto) de cada tabla, y una por archivo en GRANDES. hs: {archivo: SHA-256 de la salida}."""
    b = {"script": "analysis/wd_run.py", "commit": WI.commit(), "datos": WI.GATE, "sha256_datos": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(), "fecha": WI.ahora()[:10]}; F = []
    for n, t in T.items():
        f = b | {"salida": n, "sha256_salida": hs.get(n)}; k = CLAIMS.get(n) or (["estimando"] if n.startswith("level_b_") and "_h4_" not in n else None); p = "wd." + os.path.splitext(n)[0]
        if k is None:
            if n not in GRANDES and "_h4_" not in n: raise WI.Rechazo(f"claims: tabla sin regla: {n}")
            F.append({"id": f"{p}.filas", "valor": len(t), **f}); continue
        c = [x for x in t if x not in k and (pd.api.types.is_numeric_dtype(t[x]) or pd.api.types.is_bool_dtype(t[x]) or x == "veredicto")]
        F += [{"id": ".".join([p, *(str(r[x]) for x in k), x]), "valor": r[x], **f} for r in t.to_dict("records") for x in c]
    ids = [x["id"] for x in F]
    if len(set(ids)) != len(ids): raise WI.Rechazo("claims: identificadores repetidos")
    return F

def main(argv=None):
    a, dec, rutas = argumentos(argv); modo = "oficial" if a.oficial else "prueba"; S, fa = None, a.calificador_fallido
    def informe(valido, errores, **k):
        if S is not None and not os.path.exists(f"{S.dir}/{WI.A4.nombre('validation_report.json', not a.oficial)}"): S.json("validation_report.json", {"valido": valido, "modo": modo, "calificador_fallido": fa, "errores": errores, **k})
    try:
        WI.comprobar_decisiones(dec, bool(rutas["nivel_b"]))
        if a.oficial: WI.comprobar_codigo(WI.leer_puerta(), WI.hashes_codigo())
        S = WI.Salida(a.out_dir, a.oficial); S.ruta("run_manifest.json"); S.ruta("validation_report.json"); I, L, E = WI.cargar(rutas, a.oficial, dec, fa)
        if E: raise WI.Rechazo(" | ".join(E))
        ex = WI.registro_exclusiones(I["panel"], a.oficial)      # después de validar: la entrada sigue teniendo 88 estrictos
        T, F, P = calcular(I, dec, a.B, a.factor_replicas, fa); claims(T, {}, {})      # comprueba los identificadores antes de escribir
    except WI.Rechazo as ex: print(f"RECHAZADO: {ex}", file=sys.stderr); informe(False, str(ex).split(" | ")); return 2
    except Exception as ex: traceback.print_exc(); informe(False, [f"fallo interno: {type(ex).__name__}: {ex}"]); return 3
    informe(True, [], exclusiones=ex, entradas_sha256=L.hashes, filas={k: len(v) for k, v in I.items() if isinstance(v, pd.DataFrame)})
    try: escribir(S, T, F, I, L, a, dec, modo, fa, ex); WI.leer_corrida(S.dir, a.oficial)      # N9: se relee la corrida antes de darla por buena
    except Exception as ex: traceback.print_exc(); print(f"ESCRITURA INCOMPLETA ({type(ex).__name__}): {a.out_dir} no es una corrida válida; use otra carpeta", file=sys.stderr); return 3
    if a.oficial: WI.agregar_claims(claims(T, S.hashes, L.hashes), True)
    print(f"{'' if a.oficial else WI.MARCA + ': '}{len(S.hashes)} archivos en {os.path.relpath(S.dir, os.path.realpath(WI.ROOT))}"); return 0

def escribir(S, T, F, I, L, a, dec, modo, fa, ex):
    """Tablas y figuras y, al final, run_manifest.json: es lo que convierte la carpeta en una corrida."""
    for n, t in T.items(): S.tabla(n, t.reset_index(drop=True), latex=n in ("tests_family.csv", "null_rule.csv", "kappa_by_class.csv", "R_E_M_by_group.csv"))
    for n, p in F.items(): S.binario(n, FG.figura(p, nota="" if a.oficial else "SYNTHETIC TEST DATA - NOT A RESULT"))
    e = T["spec_curve.csv"]; nd = [f"{x.eje}/{x.etiqueta}: {x.estado}" for x in e[(e.bloque == "eje") & (e.estado != "ok")].itertuples()] + ["informalidad nacional: sin serie a 2 dígitos en el inventario"]
    S.json("run_manifest.json", {"script": "analysis/wd_run.py", "modo": modo, "modo_prueba": not a.oficial, "B": a.B, "semilla": BT.SEMILLA, "calificador_fallido": fa, "panel_S0": list(WI.PANEL if fa is None else [r for r in WI.PANEL if r != fa]), "ejes_no_disponibles": nd, "exclusiones": ex,
           "decisiones": {k: {"id": WI.DECISIONES[k][0], "valor": v, "estado": "decidida (docs/decisions.md)" if a.oficial else "VALOR DE PRUEBA, NO DECIDIDO"} for k, v in dec.items()}
                         | {k: {"id": WI.DECISIONES[k][0], "valor": None, "estado": "no exigida: corrida sin --nivel-b (n3=pa18_solo_con_nivel_b)"} for k in WI.DECISIONES if k not in dec},
           "entradas": L.rutas, "entradas_sha256": L.hashes, "codigo_sha256": WI.hashes_codigo(), "salidas_sha256": dict(S.hashes), "commit": WI.commit(), "fecha": WI.ahora(), "versiones": WI.VERSIONES})
    print(f"AVISO: ejes del preregistro sin insumo, van a docs/deviations.md: {nd}", file=sys.stderr)

if __name__ == "__main__": sys.exit(main())
