"""Fase 04. Aplana la salida cruda de 03e_agent_smoke.py a una fila por ejecución (interfaz I4, plan 05 §2). No calcula κ ni viabilidad.
Uso: .venv/bin/python -I scripts/04e_agent_runs_table.py --raiz DIR --muestra CSV --precios data/processed/price_table.csv --out-dir DIR --costo-fijo JSON   (--costo-fijo solo es optativo con una muestra de prueba)
Reglas (prereg §5): costo = tokens medidos x precio de lista (cost_model.costo_ejecucion); caché de 1 h como se midió, todo a 5 min y sin caché; neto = bruto - costo fijo del
andamiaje (tarea vacía), si se mide. Entrega ausente o 30 min agotados = fallo; sin costo medido, el mayor de su clase y configuración. Una estimación de h_inst ausente: se usa la otra
y se cuenta. Instancia inválida tras tres intentos: excluida. Lo que falte por infraestructura queda en `pendientes` y la tabla NO se escribe.
--costo-fijo: {config: {input, cache_read, cache_write_corta, cache_write_larga, output}} de la tarea vacía (G2-8).
Tramo de precio de Haiku (decisiones de autor principal, 19 dic 2026, 9:04 y 10:09 AM): turno = llamada real al modelo, medida con info.uso_por_turno.resumen.prompt_medio; num_turns no se usa.
  medio <= 100.000: toda la ejecución con el tramo <= 100 mil; medio > 100.000: toda la ejecución con el tramo > 100 mil (cota superior del costo). La tabla se escribe igual.
  Medida no válida (prompt_medio null o cuadra_prompt distinto de true; reglas aprobadas por autor principal, 19 dic 2026, 11:35 AM): si el prompt TOTAL de la ejecución es <= 100.000, ninguna llamada pudo pasar
  de 100 mil y va al tramo bajo; si no, al tramo alto. Nada se supone en silencio: el informe cuenta y lista esas ejecuciones. Lo mismo con Haiku como modelo auxiliar de otra configuración.
  El costo fijo se resta con el mismo tramo de la ejecución. Sensibilidad: columnas *_otro_tramo (la misma ejecución con el tramo contrario; iguales a las aplicadas si el modelo no tiene tramos).
  Freno: si más del 5 % de las ejecuciones de Haiku caen en el tramo alto por falta de medida válida, la tabla NO se escribe (salida 3) y el informe queda con freno_tramo_haiku.falla = true. Denominador:
  ejecuciones de la configuración Haiku, de instancias no excluidas y con tokens medidos (sin las de costo imputado ni el Haiku auxiliar de Sonnet). Numerador: de esas, las de origen sin_medida_cota.
  Puerta ejecuciones_tramo_100k_prompt_medio_mayor (nombre histórico): vuelve a aplicar la regla sobre las columnas de la tabla y cuenta las ejecuciones cuyo tramo, o cuyo costo, no le corresponde, en los dos sentidos.
"""
import sys; sys.dont_write_bytecode = True
import argparse, importlib.util, json, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, f"{ROOT}/analysis")
import cost_model as CM, wd_inputs as WI
VAR = ("1h", "5m", "sin")
TRAMO, TRAMO_ALTO, TOPE = "prompt<=100k", "prompt>100k", 1e5
FRENO_PCT = 5      # % máximo de ejecuciones de Haiku en el tramo alto sin medida válida
OTRO = "_otro_tramo"
TOK = ("input", "cache_read", "cache_write_corta", "cache_write_larga", "output")

def leer(f): return json.load(open(f)) if os.path.exists(f) else None
def precio_de(precios, modelo, alto=False):
    """Fila de precio estándar: la única (base) o, si el modelo tiene tramos, la que se pide."""
    p = precios[(precios.api_id == modelo) & (precios.modalidad == "standard") & precios.tramo.isin(["base", TRAMO, TRAMO_ALTO])]
    if sorted(p.tramo) not in (["base"], [TRAMO, TRAMO_ALTO]): raise WI.Rechazo(f"{modelo}: filas de precio estándar {sorted(p.tramo)}; se esperaba 'base', o los dos tramos de 100 mil")
    return p.iloc[0] if len(p) == 1 else p[p.tramo == (TRAMO_ALTO if alto else TRAMO)].iloc[0]
def con_tramos(precios, modelo): return precio_de(precios, modelo).tramo != "base"
def prompt(u): return u["input"] + u["cache_read"] + u["cache_write_corta"] + u["cache_write_larga"]
def tramo_de(u, resumen):
    """(tramo alto, origen). resumen: info.uso_por_turno.resumen, o None si no hay medida de ese modelo."""
    m = (resumen or {}).get("prompt_medio")
    if m is not None and (resumen or {}).get("cuadra_prompt") is True: return m > TOPE, "medio"
    return prompt(u) > TOPE, "sin_medida_cota" if prompt(u) > TOPE else "sin_medida_total_bajo"
def costos(uso, p):
    corto = uso | {"cache_write_corta": uso["cache_write_corta"] + uso["cache_write_larga"], "cache_write_larga": 0}
    return np.array([CM.costo_ejecucion(uso, p), CM.costo_ejecucion(corto, p), CM.costo_ejecucion(uso, p, cache=False)])
def usos(info):
    """{modelo: tokens} desde modelUsage (incluye modelos auxiliares del CLI)."""
    o = {}
    for m, u in (info.get("modelUsage") or {}).items():
        c, l, tot = u.get("cacheCreationEphemeral5mInputTokens"), u.get("cacheCreationEphemeral1hInputTokens"), u.get("cacheCreationInputTokens") or 0
        if c is None or l is None or c + l != tot:
            q = (info.get("usage") or {}).get("cache_creation") or {}; c, l = q.get("ephemeral_5m_input_tokens"), q.get("ephemeral_1h_input_tokens")
            if tot and (c is None or l is None or c + l != tot): raise WI.Rechazo(f"{m}: escritura de caché sin desglose 5 min / 1 h")
        o[m] = dict(zip(TOK, (u.get("inputTokens") or 0, u.get("cacheReadInputTokens") or 0, c or 0, l or 0, u.get("outputTokens") or 0)))
    return o

def aplanar(raiz, muestra, precios, fijo=None, rep=1):
    """(tabla, pendientes de infraestructura, informe). muestra: task_id, clase, en_300."""
    F, pend = [], []; cf = {(c, b): costos({k: 0 for k in TOK} | fijo[c], precio_de(precios, c, b)) for c in WI.CONFIGS for b in (False, True)} if fijo else None
    for t, k in muestra[muestra.en_300.astype(bool)][["task_id", "clase"]].itertuples(index=False):
        for i, g in enumerate(WI.GENERADORES):
            d = f"{raiz}/{t}/{g}"; I = leer(f"{d}/instance.json")
            if I is None: pend.append([int(t), g, "", "instancia"]); continue
            hi = {w: (leer(f"{d}/hinst_{w}.json") or {}).get("minutes") for w in ("openai", "gemma")}; exc = bool(I.get("excluida")) or I.get("instance") is None
            if not exc and not any(hi.values()): pend.append([int(t), g, "", "h_inst"]); continue
            for c in WI.CONFIGS:
                f = dict(task_id=int(t), clase=k, generador=g, instancia=i + 1, config=c, excluida=exc, intentos=I.get("intentos"), hinst_min_openai=hi["openai"], hinst_min_gemma=hi["gemma"], checks=[], esenciales=[], accept=False, agoto_30min=False, entrega_ausente=False, costo_cli=np.nan, prompt_medio=np.nan, prompt_max=np.nan, llamadas=np.nan, cuadra_prompt=False, n_modelos=0, tramo="", tramo_origen="", tramo_total=0.0, **{x: 0 for x in TOK})
                f |= {f"costo_{b}_{v}{o}": np.nan for b in ("bruto", "neto") for v in VAR for o in ("", OTRO)}
                if exc: F.append(f); continue
                r, j = leer(f"{d}/run_{c}_r{rep}.json"), leer(f"{d}/judge_{c}_r{rep}.json")
                if r is None or j is None: pend.append([int(t), g, c, "ejecución" if r is None else "juez"]); continue
                ess = [bool(q.get("essential", False)) for q in I["instance"]["checklist"]]; V = j.get("verdict"); f["agoto_30min"], f["entrega_ausente"] = bool(r.get("timeout")), not r.get("deliverable_written"); falla = f["agoto_30min"] or f["entrega_ausente"]
                if V is None and not falla: pend.append([int(t), g, c, "juez"]); continue
                f["esenciales"], f["checks"], f["accept"] = ess, [False] * len(ess) if falla else [bool(q) for q in V["checks"]], (not falla) and bool(V["accept"])
                if len(f["checks"]) != len(ess): raise WI.Rechazo(f"{t}/{g}/{c}: la lista del juez no coincide con la de la instancia")
                if bool(j["success_v0"]) != CM.exito(f["checks"], ess, f["accept"]): raise WI.Rechazo(f"{t}/{g}/{c}: success_v0 no coincide con cost_model.exito")
                U = usos(r["info"])
                if U:
                    rs = (r["info"].get("uso_por_turno") or {}).get("resumen") or {}; tr = {m: tramo_de(u, rs if m == c else None) for m, u in U.items() if con_tramos(precios, m)}; alto = {m: m in tr and bool(tr[m][0]) for m in U}; n = lambda k: np.nan if rs.get(k) is None else float(rs[k])
                    f |= {q: sum(u[q] for u in U.values()) for q in TOK} | dict(costo_cli=r["info"].get("total_cost_usd_lista"), prompt_medio=n("prompt_medio"), prompt_max=n("prompt_max"), llamadas=n("n_turnos"), cuadra_prompt=rs.get("cuadra_prompt") is True, n_modelos=len(U), tramo_total=float(max((prompt(U[m]) for m in tr), default=0)))
                    if tr: w = max(tr, key=lambda m: (bool(tr[m][0]), m == c)); f |= dict(tramo=TRAMO_ALTO if tr[w][0] else TRAMO, tramo_origen=tr[w][1])
                    for o, z in (("", alto), (OTRO, {m: not b if m in tr else b for m, b in alto.items()})):
                        x = sum(costos(u, precio_de(precios, m, z[m])) for m, u in U.items()); f |= {f"costo_bruto_{v}{o}": float(q) for v, q in zip(VAR, x)}
                        if cf: f |= {f"costo_neto_{v}{o}": max(float(q - y), 0.0) for v, q, y in zip(VAR, x, cf[c, z.get(c, False)])}
                elif not falla: pend.append([int(t), g, c, "sin tokens medidos"]); continue
                F.append(f)
    T = pd.DataFrame(F)
    if not len(T): return T, pend, {"filas": 0, "pendientes": len(pend)}
    v = ~T.excluida; T["costo_imputado"] = v & T.costo_bruto_1h.isna()
    for c in [f"costo_{b}_{x}{o}" for b in (("bruto", "neto") if cf else ("bruto",)) for x in VAR for o in ("", OTRO)]: mx = T[v].groupby(["clase", "config"])[c].transform("max"); T.loc[v, c] = T.loc[v, c].fillna(mx)
    for r in T[v & T.costo_bruto_1h.isna()].itertuples(): pend.append([r.task_id, r.generador, r.config, "sin ningún costo medido en su clase y configuración"])
    a = T[v].drop_duplicates(["task_id", "generador"]); m = v & ~T.costo_imputado; dif = (T.costo_bruto_1h - T.costo_cli).abs() / T.costo_cli; mayor = lambda k: None if dif[k].isna().all() else float(dif[k].max())
    return T, pend, {"filas": len(T), "pendientes": len(pend), "excluidas": int(T.excluida.sum()), "costo_imputado": int(T.costo_imputado.sum()), "hinst_con_una_sola_estimacion": int((a.hinst_min_openai.isna() ^ a.hinst_min_gemma.isna()).sum()),
                     "max_dif_relativa_con_el_costo_del_cli": mayor(m & (T.tramo != TRAMO_ALTO)), "max_dif_relativa_con_el_costo_del_cli_tramo_alto": mayor(m & (T.tramo == TRAMO_ALTO)), "neto_disponible": bool(cf),
                     # la puerta (wd_inputs.validar_informes) exige 0
                     "ejecuciones_tramo_100k_prompt_medio_mayor": int(mal_tramo(T, precios).sum()), "freno_tramo_haiku": freno(T, precios), "tramo_haiku": informe_tramo(T, precios)}

def es_haiku(T, precios): return T.config.isin([c for c in WI.CONFIGS if con_tramos(precios, c)])
def mal_tramo(T, precios):
    """Ejecuciones (Haiku, o con Haiku auxiliar) cuyo tramo o costo aplicado no es el de la regla. No usa tramo_de ni tramo_origen: parte de prompt_medio, cuadra_prompt y tramo_total (prompt total del modelo con tramos)."""
    h = es_haiku(T, precios); alto = np.where(h & T.cuadra_prompt & T.prompt_medio.notna(), T.prompt_medio, T.tramo_total) > TOPE; dif = T.costo_bruto_1h - T[f"costo_bruto_1h{OTRO}"]
    return ~T.excluida & ~T.costo_imputado & (h | (T.tramo_total > 0)) & ((T.tramo != np.where(alto, TRAMO_ALTO, TRAMO)) | np.where(alto, dif < 0, dif > 0))
def freno(T, precios):
    X = T[~T.excluida & ~T.costo_imputado & es_haiku(T, precios)]; k, d = int((X.tramo_origen == "sin_medida_cota").sum()), len(X)
    return {"tope_pct": FRENO_PCT, "numerador": k, "denominador": d, "pct": 100 * k / d if d else None, "falla": 100 * k > FRENO_PCT * d, "definicion": "numerador: ejecuciones de Haiku en el tramo alto por falta de medida válida; denominador: ejecuciones de la configuración Haiku, de instancias no excluidas, con tokens medidos"}

def informe_tramo(T, precios):
    """Conteos por tramo y sensibilidad con el otro tramo, en las configuraciones con tramos de precio. Los totales en US$ son de las ejecuciones con tokens medidos; no hay ningún κ."""
    X = T[~T.excluida & es_haiku(T, precios)]; Z = X[~X.costo_imputado]; A, o = Z.tramo == TRAMO_ALTO, Z.tramo_origen; lista = lambda k: Z[k][["task_id", "generador", "config"]].values.tolist()
    suma = lambda alto: {b: float(np.where(A == alto, Z[f"costo_{b}_1h"], Z[f"costo_{b}_1h{OTRO}"]).sum()) for b in ("bruto", "neto") if Z[f"costo_{b}_1h"].notna().all()}; s = lambda x: {b: float(Z[f"costo_{b}_1h{x}"].sum()) for b in ("bruto", "neto") if Z[f"costo_{b}_1h"].notna().all()}
    aux = T[~T.excluida & ~T.config.isin(X.config.unique()) & (T.tramo != "")]
    return {"regla": "turno = llamada real al modelo (uso_por_turno.resumen.prompt_medio); medio <= 100000: tramo bajo; mayor: toda la ejecución en el tramo alto", "tope_tokens": TOPE, "ejecuciones": len(X), "tramo_bajo": int((~A).sum()), "tramo_alto": int(A.sum()), "sin_tokens_costo_imputado": int(X.costo_imputado.sum()),
            "por_origen": {k: int((o == k).sum()) for k in ("medio", "sin_medida_total_bajo", "sin_medida_cota")}, "tramo_alto_por_medio": lista(A & (o == "medio")), "sin_medida_en_tramo_alto_por_cota": lista(o == "sin_medida_cota"), "sin_medida_en_tramo_bajo_por_total": lista(o == "sin_medida_total_bajo"),
            "tramo_bajo_con_alguna_llamada_mayor_100k": int((~A & (Z.prompt_max > TOPE)).sum()), "con_mas_de_un_modelo": int((Z.n_modelos > 1).sum()), "lista_con_mas_de_un_modelo": lista(Z.n_modelos > 1), "otras_configuraciones_con_haiku_auxiliar": {"tramo_bajo": int((aux.tramo == TRAMO).sum()), "tramo_alto": int((aux.tramo == TRAMO_ALTO).sum())},
            "costo_total_usd_1h": {"aplicado": s(""), "otro_tramo": s(OTRO), "todas_en_tramo_bajo": suma(False), "todas_en_tramo_alto": suma(True)}}

def main(argv=None):
    p = argparse.ArgumentParser(description="Tabla de ejecuciones de agentes", allow_abbrev=False)
    for k in ("raiz", "muestra", "precios", "out-dir"): p.add_argument(f"--{k}", required=True)
    p.add_argument("--costo-fijo"); a = p.parse_args(argv); s = importlib.util.spec_from_file_location("c04c", f"{ROOT}/scripts/04c_pairs_links.py"); C4 = importlib.util.module_from_spec(s); s.loader.exec_module(C4)
    try:
        M = pd.read_csv(a.muestra); pr = WI.MARCA in M; suf = "_PRUEBA" if pr else ""; N = [f"agent_runs{suf}.parquet", f"agent_runs_report{suf}.json"]; out = C4.salida_nueva(a.out_dir, N)
        if pr and not WI.bajo(out, os.path.realpath(f"{ROOT}/{WI.DIR_PRUEBA}")): raise WI.Rechazo(f"muestra de prueba: solo se escribe bajo {WI.DIR_PRUEBA}")
        if not pr and not a.costo_fijo: raise WI.Rechazo("falta --costo-fijo: el costo neto del andamiaje es un eje preregistrado (G2-8)")
        fijo = json.load(open(a.costo_fijo)) if a.costo_fijo else None
        if fijo is not None and set(fijo) != set(WI.CONFIGS): raise WI.Rechazo(f"--costo-fijo debe traer exactamente {WI.CONFIGS}")
        T, pend, Q = aplanar(a.raiz, M, pd.read_csv(a.precios), fijo)
    except WI.Rechazo as ex: print(f"RECHAZADO: {ex}", file=sys.stderr); return 2
    mk = {WI.MARCA: True} if pr else {}; Q |= mk | {"lista_pendientes": pend[:200], "sha256_precios": WI.sha_archivo(a.precios), "sha256_muestra": WI.sha_archivo(a.muestra), "sha256_script": WI.sha_archivo(os.path.abspath(__file__)), "commit": WI.commit()}; fr = Q.get("freno_tramo_haiku") or {"falla": False}
    if not pend and not fr["falla"]: T.assign(**mk).to_parquet(f"{out}/{N[0]}", index=False); Q["salidas_sha256"] = {N[0]: WI.sha_archivo(f"{out}/{N[0]}")}
    with open(f"{out}/{N[1]}", "x") as fh: json.dump(WI.limpio(Q), fh, indent=1, ensure_ascii=False)
    if pend: print(f"INCOMPLETO: {len(pend)} pendientes de infraestructura; no se escribe la tabla", file=sys.stderr); return 2
    if fr["falla"]: print(f"FRENO: {fr['numerador']} de {fr['denominador']} ejecuciones de Haiku con tokens medidos ({fr['pct']:.2f} %) caen en el tramo alto por falta de medida válida; el máximo es {FRENO_PCT} %. No se escribe la tabla: revise uso_por_turno (lista en tramo_haiku.sin_medida_en_tramo_alto_por_cota del informe)", file=sys.stderr); return 3
    print(json.dumps(WI.limpio({k: v for k, v in Q.items() if k != "lista_pendientes"}), ensure_ascii=False)); return 0

if __name__ == "__main__": sys.exit(main())
