"""Pruebas de la regla del tramo de precio de Haiku en 04e_agent_runs_table.py, con datos SINTÉTICOS en carpetas temporales (del sistema y, para el programa completo, outputs/runs/prep_analysis/tmp_test_04e_*). No llama a modelos ni lee salidas reales.
Uso, desde la raíz del repositorio: .venv/bin/python -I scripts/test_04e_tramos.py"""
import sys; sys.dont_write_bytecode = True
import contextlib, importlib.util, io, json, math, os, shutil, tempfile
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); s = importlib.util.spec_from_file_location("e04", f"{ROOT}/scripts/04e_agent_runs_table.py"); E = importlib.util.module_from_spec(s); s.loader.exec_module(E)
WI, TMP, n = E.WI, tempfile.mkdtemp(prefix="np_test04e_"), 0; H, So = WI.CONFIGS; G = WI.GENERADORES
def ok(c, msg):
    global n
    if not c: raise AssertionError(msg)
    n += 1; print("ok", n, msg)
def cerca(a, b): return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
def rechaza(f, trozo):
    try: f()
    except WI.Rechazo as ex: return ok(trozo in str(ex), f"rechaza: {trozo}")
    raise AssertionError(f"no rechazó: {trozo}")
fila = lambda c, t, e: dict(api_id=c, modalidad="standard", tramo=t, entrada=e, salida=5 * e, cache_lectura=.1 * e, cache_escritura_corta=1.25 * e, cache_escritura_larga=2 * e)
P = pd.DataFrame([fila(H, "prompt<=100k", 1.), fila(H, "prompt>100k", 5.), fila(So, "base", 10.)])
def mu(tot, salida=0): return {"inputTokens": tot, "outputTokens": salida, "cacheReadInputTokens": 0, "cacheCreationInputTokens": 0, "cacheCreationEphemeral5mInputTokens": 0, "cacheCreationEphemeral1hInputTokens": 0}
def res(medio, maximo=None, cuadra=True, k=2): return {"turnos": [], "resumen": {"n_turnos": k, "prompt_max": maximo or medio, "prompt_medio": medio, "cuadra_prompt": cuadra, "cuadra_output": False}}
def info(m, tot, upt, num_turns=1, **extra): i = {"modelUsage": {m: mu(tot)} | extra, "total_cost_usd_lista": tot / 1e6, "num_turns": num_turns}; return i if upt == "falta" else i | {"uso_por_turno": upt}
def arbol(haiku, sonnet=None, timeout=()):
    """Una tarea por caso de `haiku`; el generador G[1] repite un caso neutro de 1.000 tokens."""
    d = tempfile.mkdtemp(dir=TMP)
    for t, h in enumerate(haiku, 1):
        for g in G:
            q = f"{d}/{t}/{g}"; os.makedirs(q); w = lambda f, x: json.dump(x, open(f"{q}/{f}.json", "w")); w("instance", {"instance": {"checklist": [{"check": "a", "essential": True}]}, "intentos": 1}); w("hinst_openai", {"minutes": 30}); w("hinst_gemma", {"minutes": 60})
            for c in (H, So):
                i = (h if c == H else (sonnet or info(So, 1000, res(500)))) if g == G[0] else info(c, 1000, res(500)); fin = (t, g, c) in timeout
                w(f"run_{c}_r1", {"timeout": fin, "deliverable_written": not fin, "info": {"modelUsage": None, "uso_por_turno": res(150000, cuadra=None)} if fin else i}); w(f"judge_{c}_r1", {"verdict": None if fin else {"checks": [True], "accept": True}, "success_v0": not fin})
    return d, pd.DataFrame({"task_id": range(1, len(haiku) + 1), "clase": "L3_T1", "en_300": True})
def corre(*a, fijo=None, **k): T, pend, Q = E.aplanar(*arbol(*a, **k), P, fijo); return T.set_index(["task_id", "generador", "config"]).sort_index(), pend, Q

# ---------- precios reales: los dos tramos de Haiku y una sola fila base de Sonnet
R = pd.read_csv(f"{ROOT}/data/processed/price_table.csv"); b, a = E.precio_de(R, H), E.precio_de(R, H, True); ok((b.entrada, b.salida, b.cache_lectura, b.cache_escritura_corta, b.cache_escritura_larga) == (.1, .5, .01, .125, .2) and (a.entrada, a.salida, a.cache_lectura, a.cache_escritura_corta, a.cache_escritura_larga) == (.5, 2.5, .05, .625, 1.), "price_table.csv: los dos tramos de Haiku (US$ por millón)")
ok(E.precio_de(R, So).tramo == E.precio_de(R, So, True).tramo == "base" and not E.con_tramos(R, So) and E.con_tramos(R, H), "Sonnet no tiene tramos")
rechaza(lambda: E.precio_de(P[P.tramo != "prompt>100k"], H), "los dos tramos"); rechaza(lambda: E.precio_de(pd.concat([P, P]), So), "filas de precio estándar"); rechaza(lambda: E.precio_de(P, "otro"), "filas de precio estándar")

# ---------- la regla, con el límite incluido; num_turns no interviene
T, pe, Q = corre([info(H, 200000, res(100000.)), info(H, 200002, res(100001.), num_turns=50), info(H, 900000, res(90000., 180000, k=10), num_turns=1)]); z = lambda t, c=H: T.loc[(t, G[0], c)]
ok(not pe and z(1).tramo == E.TRAMO and cerca(z(1).costo_bruto_1h, .2), "medio = 100.000: tramo bajo"); ok(z(2).tramo == E.TRAMO_ALTO and cerca(z(2).costo_bruto_1h, 5 * .200002), "medio = 100.001: toda la ejecución en el tramo alto, aunque total / num_turns sea 4.000")
ok(z(3).tramo == E.TRAMO and cerca(z(3).costo_bruto_1h, .9) and z(3).llamadas == 10 and z(3).prompt_medio == 90000, "medio de 90.000 con num_turns = 1 y una llamada de 180.000: tramo bajo"); q = Q["tramo_haiku"]
ok((q["ejecuciones"], q["tramo_bajo"], q["tramo_alto"], q["tramo_bajo_con_alguna_llamada_mayor_100k"]) == (6, 5, 1, 1) and q["tramo_alto_por_medio"] == [[2, G[0], H]], "conteos por tramo y lista de las altas"); ok(Q["ejecuciones_tramo_100k_prompt_medio_mayor"] == 0, "la comprobación de la puerta queda en 0")
ok(all(cerca(z(t).costo_bruto_1h_otro_tramo, v) for t, v in ((1, 1.), (2, .200002), (3, 4.5))) and cerca(z(1, So).costo_bruto_1h_otro_tramo, z(1, So).costo_bruto_1h), "otro tramo: el contrario en Haiku, igual en Sonnet"); c = q["costo_total_usd_1h"]; bajo = .2 + .200002 + .9 + .003
ok(cerca(c["todas_en_tramo_bajo"]["bruto"], bajo) and cerca(c["todas_en_tramo_alto"]["bruto"], 5 * bajo) and cerca(c["aplicado"]["bruto"], bajo + 4 * .200002) and cerca(c["otro_tramo"]["bruto"], 5 * bajo - 4 * .200002) and "neto" not in c["aplicado"], "sensibilidad en US$: aplicado, otro tramo y las dos cotas")
ok((T.costo_bruto_1h >= T[["costo_bruto_1h", "costo_bruto_1h_otro_tramo"]].min(axis=1)).all() and T.xs(So, level="config").tramo.eq("").all(), "Sonnet sin tramo asignado")

# ---------- sin medida válida (reglas aprobadas el 19 dic 2026): total bajo = seguro; si no, cota
casos = [info(H, 90000, res(None, 1, None)), info(H, 300000, res(None, 1, None)), info(H, 300000, res(75000., cuadra=False)), info(H, 300000, res(75000., cuadra=None)), info(H, 300000, "falta"), info(H, 300000, {"turnos": None, "resumen": None, "error": "x"}), info(H, 100000, res(50000., cuadra=False)), info(H, 300000, res(0., cuadra=False))]
T, pe, Q = corre(casos); q = Q["tramo_haiku"]; ok(not pe and z(1).tramo == E.TRAMO and z(1).tramo_origen == "sin_medida_total_bajo" and z(7).tramo == E.TRAMO, "medio null o sin cuadrar, total <= 100.000: tramo bajo, sin duda posible")
ok(all(z(t).tramo == E.TRAMO_ALTO and z(t).tramo_origen == "sin_medida_cota" and cerca(z(t).costo_bruto_1h, 1.5) for t in (2, 3, 4, 5, 6, 8)), "medio null, cuadra_prompt false o null, campo ausente o ilegible, con total mayor: cota superior")
ok(q["por_origen"] == {"medio": 8, "sin_medida_total_bajo": 2, "sin_medida_cota": 6} and q["tramo_alto_por_medio"] == [] and len(q["sin_medida_en_tramo_alto_por_cota"]) == 6 and q["sin_medida_en_tramo_bajo_por_total"] == [[1, G[0], H], [7, G[0], H]] and Q["ejecuciones_tramo_100k_prompt_medio_mayor"] == 0, "se cuentan y se listan aparte")

# ---------- Haiku como modelo auxiliar de Sonnet; costo neto; tiempo agotado
so = info(So, 500000, res(250000.)); T, _, Q = corre([info(H, 1000, res(500)), info(H, 1000, res(500))], so | {"modelUsage": {So: mu(500000), H: mu(200000)}}); ok(cerca(z(1, So).costo_bruto_1h, 5 + 1) and z(1, So).tramo == E.TRAMO_ALTO and Q["tramo_haiku"]["ejecuciones"] == 4 and Q["tramo_haiku"]["otras_configuraciones_con_haiku_auxiliar"] == {"tramo_bajo": 0, "tramo_alto": 2}, "Haiku auxiliar sin medida propia y total alto: cota; se cuenta fuera de las ejecuciones de Haiku")
T, _, _ = corre([info(H, 1000, res(500))], so); ok(cerca(z(1, So).costo_bruto_1h, 5) and z(1, So).tramo == "", "Sonnet con prompt medio de 250.000: precio base, sin tramos")
F = {H: {"input": 10000}, So: {"input": 10000}}; T, _, Q = corre([info(H, 200000, res(50000.)), info(H, 300000, res(150000.))], fijo=F); ok(cerca(z(1).costo_neto_1h, .2 - .01) and cerca(z(2).costo_neto_1h, 1.5 - .05) and cerca(z(1).costo_neto_1h_otro_tramo, 1. - .05) and cerca(z(2).costo_neto_1h_otro_tramo, .3 - .01) and cerca(z(1, So).costo_neto_1h, 0), "el costo fijo se resta con el tramo de la ejecución"); ok("neto" in Q["tramo_haiku"]["costo_total_usd_1h"]["aplicado"], "totales netos si hay costo fijo")
T, pe, Q = corre([info(H, 1000, res(500)), info(H, 300000, res(150000.))], timeout={(1, G[0], H)}); q = Q["tramo_haiku"]; ok(not pe and z(1).costo_imputado and cerca(z(1).costo_bruto_1h, 1.5) and cerca(z(1).costo_bruto_1h_otro_tramo, .3) and z(1).tramo == "", "agotó los 30 min sin tokens: mayor costo aplicado de su clase y configuración, sin tramo propio"); ok((q["ejecuciones"], q["tramo_bajo"], q["tramo_alto"], q["sin_tokens_costo_imputado"]) == (4, 2, 1, 1), "y se cuenta aparte")
# auxiliar con total bajo, y con un total propio de 300.000 junto a una medida válida baja de la ejecución de Sonnet: se usa su propio total
aux = lambda k: corre([info(H, 1000, res(500))], info(So, 5000, res(2500.)) | {"modelUsage": {So: mu(5000), H: mu(k)}}); T, _, Q = aux(100000); ok(z(1, So).tramo == E.TRAMO and z(1, So).tramo_origen == "sin_medida_total_bajo" and cerca(z(1, So).costo_bruto_1h, .05 + .1) and Q["tramo_haiku"]["otras_configuraciones_con_haiku_auxiliar"] == {"tramo_bajo": 1, "tramo_alto": 0}, "Haiku auxiliar con total = 100.000: tramo bajo")
T, _, Q = aux(300000); ok(z(1, So).tramo == E.TRAMO_ALTO and cerca(z(1, So).costo_bruto_1h, .05 + 1.5) and Q["freno_tramo_haiku"]["numerador"] == 0 and Q["freno_tramo_haiku"]["denominador"] == 2 and not Q["freno_tramo_haiku"]["falla"] and Q["ejecuciones_tramo_100k_prompt_medio_mayor"] == 0, "Haiku auxiliar en el tramo alto: no entra en el freno y la puerta lo acepta")
T, _, Q = corre([info(H, 300000, res(None, 1, None))], fijo=F); ok(cerca(z(1).costo_neto_1h, 1.5 - .05) and cerca(z(1).costo_neto_1h_otro_tramo, .3 - .01), "sin medida válida: el costo fijo también usa el tramo de la ejecución")
T, _, Q = corre([info(H, 5000, res(2500.), **{So: mu(1000)}), info(H, 1000, res(500))]); q = Q["tramo_haiku"]; ok(q["con_mas_de_un_modelo"] == 1 and q["lista_con_mas_de_un_modelo"] == [[1, G[0], H]], "ejecuciones de Haiku con más de un modelo: contadas y listadas")

# ---------- freno del 5 %: cada caso son dos ejecuciones de Haiku (dos generadores)
malo, bueno = info(H, 300000, res(None, 1, None)), info(H, 1000, res(500)); fr = lambda *a, **k: corre(*a, **k)[2]["freno_tramo_haiku"]
q = fr([malo] + [bueno] * 9); ok((q["numerador"], q["denominador"], q["falla"]) == (1, 20, False), "freno: 1 de 20 = 5 % exacto, no falla")
q = fr([malo] + [bueno] * 8); ok((q["numerador"], q["denominador"], q["falla"]) == (1, 18, True), "freno: 1 de 18 = 5,56 %, falla")
q = fr([malo] + [bueno] * 9, timeout={(2, G[0], H)}); ok((q["numerador"], q["denominador"], q["falla"]) == (1, 19, True), "freno: la ejecución sin tokens medidos no cuenta en el denominador (1 de 19)")
q = fr([info(H, 300000, res(150000.))] * 5 + [info(H, 90000, res(None, 1, None))] * 5); ok((q["numerador"], q["denominador"], q["falla"]) == (0, 20, False), "freno: no cuentan el tramo alto con medida válida ni el bajo sin medida")
PRU = tempfile.mkdtemp(prefix="tmp_test_04e_", dir=f"{ROOT}/{WI.DIR_PRUEBA}")      # 04e solo escribe dentro del repositorio; se borra al terminar
def principal(casos):
    d, M = arbol(casos); o = tempfile.mkdtemp(dir=TMP); M.assign(**{WI.MARCA: True}).to_csv(f"{o}/m.csv", index=False); P.to_csv(f"{o}/p.csv", index=False); json.dump(F, open(f"{o}/f.json", "w")); b = io.StringIO()
    with contextlib.redirect_stderr(b), contextlib.redirect_stdout(io.StringIO()): rc = E.main(["--raiz", d, "--muestra", f"{o}/m.csv", "--precios", f"{o}/p.csv", "--costo-fijo", f"{o}/f.json", "--out-dir", sal := tempfile.mkdtemp(dir=PRU)])
    return rc, b.getvalue(), os.path.exists(f"{sal}/agent_runs_PRUEBA.parquet"), json.load(open(f"{sal}/agent_runs_report_PRUEBA.json"))
rc, e, hay, q = principal([malo] + [bueno] * 9); ok(rc == 0 and hay and "salidas_sha256" in q, "programa completo con 5 % exacto: salida 0 y tabla escrita")
rc, e, hay, q = principal([malo] + [bueno] * 8); ok(rc == 3 and not hay and "FRENO: 1 de 18" in e and q["freno_tramo_haiku"]["falla"] is True and "salidas_sha256" not in q and q["tramo_haiku"]["sin_medida_en_tramo_alto_por_cota"] == [[1, G[0], H]], "programa completo por encima del 5 %: salida 3, mensaje, informe y ninguna tabla")

# ---------- la puerta detecta tramos mal aplicados, en los dos sentidos
mezcla = [info(H, 200000, res(100000.)), info(H, 300000, res(150000.)), info(H, 90000, res(None, 1, None)), malo]; T0, _, Q = corre(mezcla); ok(Q["ejecuciones_tramo_100k_prompt_medio_mayor"] == 0, "puerta: 0 con la regla bien aplicada en los cuatro casos"); T0 = T0.reset_index()
def altera(t, **k): X = T0.copy(); X.loc[(X.task_id == t) & (X.generador == G[0]) & (X.config == H), list(k)] = list(k.values()); return int(E.mal_tramo(X, P).sum())
ok(altera(2, tramo=E.TRAMO) == 1, "puerta: medio > 100.000 en el tramo bajo"); ok(altera(1, tramo=E.TRAMO_ALTO) == 1, "puerta: medida válida de 100.000 en el tramo alto"); ok(altera(3, tramo=E.TRAMO_ALTO) == altera(4, tramo=E.TRAMO) == 1, "puerta: reglas de respaldo mal aplicadas"); ok(altera(1, tramo="") == 1, "puerta: ejecución de Haiku sin tramo")
ok(altera(2, costo_bruto_1h=.3, costo_bruto_1h_otro_tramo=1.5) == altera(1, costo_bruto_1h=1., costo_bruto_1h_otro_tramo=.2) == 1, "puerta: etiqueta correcta con el costo del otro tramo")
orig = E.tramo_de; E.tramo_de = lambda u, r: (not orig(u, r)[0], orig(u, r)[1]); Q = corre(mezcla)[2]; E.tramo_de = orig; ok(Q["ejecuciones_tramo_100k_prompt_medio_mayor"] == 8, "puerta: con la regla invertida en el código se detectan las 8 ejecuciones de Haiku")
I0 = {k: {} for k in ("inf04c", "inf04d")}; m = lambda k: [x for x in WI.validar_informes(I0 | {"inf04e": {"ejecuciones_tramo_100k_prompt_medio_mayor": k}}, {}, {"pn1": None}, {}, "") if "100 mil" in x]; ok(m(0) == [] and len(m(8)) == 1, "wd_inputs.py acepta la puerta en 0 y la rechaza en 8")
json.dumps(WI.limpio(Q)); shutil.rmtree(PRU); shutil.rmtree(TMP); print(f"OK: {n} pruebas sin modelos")
