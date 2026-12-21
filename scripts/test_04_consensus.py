"""Pruebas 1-10 de 04a_consensus.py y 04b_agent_sample_new_consensus.py (plan 04 §3). Uso: .venv/bin/python -I scripts/test_04_consensus.py
Solo fixtures sintéticos y las 50 tareas del piloto; no lee la corrida de Gemma en curso ni calcula nada sobre las 18.796 tareas reales de los calificadores.
Todo se escribe en outputs/runs/prep_consensus/: los temporales se borran y quedan test08_piloto/ y test09_agentes/, marcados PRUEBA_NO_ES_RESULTADO.
"""
import sys; sys.dont_write_bytecode = True
import ast, contextlib, copy, gzip, importlib.util, io, itertools, json, os, shutil, tempfile
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
def cargar(n, f):
    s = importlib.util.spec_from_file_location(n, f"{ROOT}/scripts/{f}"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
A, B4 = cargar("a04", "04a_consensus.py"), cargar("b04", "04b_agent_sample_new_consensus.py")
PREP = "outputs/runs/prep_consensus"; TMP = tempfile.mkdtemp(prefix="tmp_test_", dir=PREP); MARCA = A.MARCA
PROTEGIDOS = [*B4.ARCH, "docs/prereg.md", "docs/decisions.md", "scripts/03b_agent_sample.py", "scripts/03c_rate.py", "scripts/03d_agreement.py", "scripts/claude_batch.sh"]
foto = lambda: {f: A.sha_archivo(f) for f in PROTEGIDOS}
n_ok = 0
def ok(c, msg):
    global n_ok
    if not c: raise AssertionError(msg)
    n_ok += 1
def correr(mod, *args):
    """main() con stdout/stderr capturados. Devuelve (código de salida, texto)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try: rc = mod.main([str(x) for x in args])
        except SystemExit as ex: rc = ex.code
    return rc, buf.getvalue()
def nueva(): return tempfile.mkdtemp(dir=TMP)

# ---------- fixtures
META = {"sonnet": {"cli_version": "cli-s"}, "openai": {"cli_version": "cli-o"}, "gemma": {"digest": A.GEMMA_DIGEST, "ollama_version": "9.9.9", "ollama_url": "http://x"}}
def registro(r, t, lv, sh, mi, ts="2026-12-01T00:00:00"):
    p = {"level": int(lv), "share_delegable": int(sh), "minutes_human": int(mi), **{k: False for k in A.KEYS if k.startswith("barrier")}, "confidence": "HIGH"}
    return {"task_id": int(t), "rater": r, "model": A.IDENT[r][0], "via": A.IDENT[r][1], "meta": copy.deepcopy(META[r]), "prompt_sha256": f"h{t}", "rubrica_sha256": A.RUB_SHA,
            "ts": ts, "intento": 0, "raw": json.dumps(p), "parsed": p, "info": {}}
def guardar(d, recs):
    os.makedirs(d, exist_ok=True)
    for x in recs: json.dump(x, open(f"{d}/{x['task_id']}.json", "w"))
IDS = list(range(900001, 900061)); rg = np.random.default_rng(1)
VAL = {r: (rg.integers(0, 4, 60), rg.integers(0, 101, 60), rg.integers(1, 500, 60)) for r in A.PANEL}
PARES = pd.DataFrame([(f"{1110 + t % 5 + 1000 * (t % 2)}", t, 1.0, False) for t in IDS], columns=["isco08", "task_id", "peso", "imputado"]); PARES["peso"] /= PARES.groupby("isco08").peso.transform("sum")
open(f"{TMP}/ids.txt", "w").write("\n".join(map(str, IDS))); PARES.to_parquet(f"{TMP}/pares.parquet")
pd.DataFrame({"isco08": sorted(PARES.isco08.unique()), "w_oes_us": 1.0, "w_geih_co": 2.0}).to_parquet(f"{TMP}/pesos.parquet")
def fixture(mut=None, quienes=A.PANEL, ts="2026-12-01T00:00:00"):
    d = nueva(); recs = {r: {t: registro(r, t, *(v[i] for v in VAL[r]), ts=ts) for i, t in enumerate(IDS)} for r in quienes}
    if mut: mut(recs)
    for r in quienes: guardar(f"{d}/{r}", recs[r].values())
    return d
def args(d, out, *extra, prueba=True, ids=None):
    return ["--ids", ids or f"{TMP}/ids.txt", "--sonnet", f"{d}/sonnet", "--openai-dir", f"{d}/openai", "--gemma-dir", f"{d}/gemma", "--pares", f"{TMP}/pares.parquet",
            "--pesos-isco4", f"{TMP}/pesos.parquet", "--out-dir", out, "--B", 50, *(["--modo-prueba"] if prueba else []), *extra]
def sin_resultados(out): return not [x for x in os.listdir(out) if not x.startswith("validation_report")]
def informe(out): return json.load(open(f"{out}/validation_report_PRUEBA.json"))
BASE = fixture()

# ---------- pruebas
def p1():
    "consenso sintético: medianas exactas"
    out = nueva(); rc, tx = correr(A, *args(BASE, out)); ok(rc == 0, tx); C = pd.read_parquet(f"{out}/consensus_3raters_PRUEBA.parquet")
    for k, c in enumerate(("nivel", "share", "minutos")):
        esp = [sorted(int(VAL[r][k][i]) for r in A.PANEL)[1] for i in range(60)]; ok(C[c].tolist() == esp, f"mediana de {c}")
    ok(C.task_id.tolist() == IDS and (C.n_calificadores == 3).all() and pd.api.types.is_integer_dtype(C.nivel), "ids, n = 3 y nivel entero")
    for r in A.PANEL: ok(C[f"nivel_{r}"].tolist() == VAL[r][0].tolist(), f"nivel_{r}")
    L = pd.read_parquet(f"{out}/ratings_long_PRUEBA.parquet"); ok(len(L) == 180 and not L.isna().any().any(), "formato largo completo")
    M = json.load(open(f"{out}/run_manifest_PRUEBA.json")); ok(all(A.sha_archivo(f"{out}/{f}") == h for f, h in M["salidas_sha256"].items()) and len(M["salidas_sha256"]) == 4, "hashes del manifiesto")
    for f in os.listdir(out):
        o = json.load(open(f"{out}/{f}")) if f.endswith(".json") else (pd.read_parquet if f.endswith(".parquet") else pd.read_csv)(f"{out}/{f}")
        ok("_PRUEBA" in f and np.all(o[MARCA]), f"marca en {f}")
    ok(pd.read_csv(f"{out}/agreement_PRUEBA.csv").cumple.isna().all(), "en prueba no se dictamina ningún criterio")
    rc, _ = correr(A, *args(BASE, out)); ok(rc == 2, "no sobrescribe una salida anterior")

def p2():
    "equivalencia con 03d y 03c; alfa y kappa vectorizados = literales"
    def fuente(f, n): return next(x for x in ast.parse(open(f).read()).body if isinstance(x, ast.FunctionDef) and x.name == n or isinstance(x, ast.Assign) and getattr(x.targets[0], "id", "") == n)
    for n in ("validate", "KEYS"): ok(ast.dump(fuente("scripts/03c_rate.py", n)) == ast.dump(fuente("scripts/04a_consensus.py", n)), f"{n} idéntico a 03c")
    ns = {"np": np, "pd": pd}; nombres = ("kappa_w", "alpha_ordinal", "spearman")
    exec(compile(ast.Module([fuente("scripts/03d_agreement.py", n) for n in nombres], []), "03d", "exec"), ns)
    g = np.random.default_rng(20261214); eq = lambda x, y: np.isclose(x, y, atol=1e-12, equal_nan=True); bien = 0
    for _ in range(200):
        n = int(g.integers(5, 60)); M = g.integers(0, 4, (n, 3)).astype(float); H = M.copy(); H[g.random(H.shape) < .15] = np.nan
        c = [eq(A.kappa_w(M[:, 0], M[:, 1]), ns["kappa_w"](M[:, 0], M[:, 1])), eq(A.alpha_ordinal(H), ns["alpha_ordinal"](H)), eq(A.spearman(H[:, 0], H[:, 1]), ns["spearman"](H[:, 0], H[:, 1]))]
        P, N = A.patrones(M[:, :2]); c.append(eq(A.kappa_vec(P, N)[0], A.kappa_w(M[:, 0], M[:, 1])))
        for X in (M, H): P, N = A.patrones(X); c.append(eq(A.alpha_vec(P, N)[0], A.alpha_ordinal(X)))
        P, N = A.patrones(M); Nb = g.multinomial(n, N / n, size=3)   # filas de bootstrap
        c.append(np.all(eq(A.alpha_vec(P, Nb), [A.alpha_ordinal(np.repeat(P, f, axis=0).astype(float)) for f in Nb]))); bien += all(c)
    ok(bien == 200, f"coinciden {bien}/200 matrices")

def p3():
    "casos límite y ejemplos a mano de kappa, alfa y Spearman"
    g = np.random.default_rng(3); x, y = g.integers(0, 4, 20000), g.integers(0, 4, 20000)
    ok(A.kappa_w(x, x) == 1, "kappa = 1 con vectores idénticos"); ok(abs(A.kappa_w(x, y)) < .03, "kappa ≈ 0 con independientes")
    ok(np.isclose(A.alpha_ordinal(np.column_stack([x, x, x])[:500].astype(float)), 1), "alfa = 1")
    # a = 0,0,1,1; b = 0,1,1,1. Pesos 1/9: observado 1/9; esperado (2·3 + 2·1)/4/9 = 2/9 -> kappa = 1/2
    ok(np.isclose(A.kappa_w([0, 0, 1, 1], [0, 1, 1, 1]), .5), "kappa a mano")
    # mismas unidades: C = [[2,1],[1,4]], n_c = (3,5), n = 8; D = (8 - 4)^2 = 16; Do = 2·16 = 32; De = 2·15·16/7 -> alfa = 1 - 7/15
    ok(np.isclose(A.alpha_ordinal(np.array([[0, 0], [0, 1], [1, 1], [1, 1]], float)), 8 / 15), "alfa a mano")
    ok(np.isclose(A.spearman([1, 2, 3, 4], [1, 3, 2, 4]), .8), "Spearman a mano")

def p4():
    "validación negativa: cada fallo sale con 2 y sin consenso"
    def en(r, f): return lambda R: f(R[r], R[r][IDS[7]])
    def pon(*ruta_, v):
        def f(_, x):
            for k in ruta_[:-1]: x = x[k]
            x[ruta_[-1]] = v
        return f
    casos = {"falta un archivo": (en("gemma", lambda R, x: R.pop(IDS[7])), "faltantes"), "id sobrante": (en("openai", lambda R, x: R.update({1: registro("openai", 1, 1, 1, 1)})), "sobrantes"),
             "parsed = None": (en("openai", pon("parsed", v=None)), "invalidas"), "nivel fuera de rango": (en("gemma", pon("parsed", "level", v=7)), "parsed_fuera_de_rango+invalidas"),
             "model distinto": (en("openai", pon("model", v="otro")), "identidad"), "digest distinto": (en("gemma", pon("meta", "digest", v="0" * 64)), "identidad"),
             "dos versiones de Ollama": (en("gemma", pon("meta", "ollama_version", v="1.0")), "version"), "dos versiones de Codex": (en("openai", pon("meta", "cli_version", v="otra")), "version"),
             "rúbrica distinta": (en("gemma", pon("rubrica_sha256", v="0" * 64)), "rubrica"), "prompt discordante": (en("gemma", pon("prompt_sha256", v="zz")), "prompt")}
    for k, (mut, tipo) in casos.items():
        d, out = fixture(mut), nueva(); rc, tx = correr(A, *args(d, out)); V = informe(out)
        ok(rc == 2 and sin_resultados(out) and set(V["n_errores_por_tipo"]) == set(tipo.split("+")), f"{k}: rc={rc}, {V['n_errores_por_tipo']}")
    d, out = fixture(), nueva(); open(f"{d}/openai/{IDS[3]}.json", "w").write('{"task_id": 9000'); rc, _ = correr(A, *args(d, out))
    ok(rc == 2 and sin_resultados(out) and "json_corrupto" in informe(out)["n_errores_por_tipo"], "JSON truncado")
    # lector .jsonl.gz del ADI: correcto, duplicado, rúbrica y modelo
    def adi(mut=None):
        L = [{"task_id": t, **registro("sonnet", t, *(v[i] for v in VAL["sonnet"]))["parsed"], "modelo": "sonnet", "rubrica_sha": A.RUB_SHA[:16], "ts": "2026-10-20T00:00:00"} for i, t in enumerate(IDS)]
        if mut: mut(L)
        f = f"{nueva()}/s.jsonl.gz"; gzip.open(f, "wt").write("\n".join(map(json.dumps, L))); return f
    for k, mut, tipo in (("ADI correcto", None, None), ("id duplicado", lambda L: L.append(L[0]), "duplicados"), ("rúbrica del ADI", lambda L: L[2].update(rubrica_sha="0" * 16), "rubrica"),
                         ("modelo del ADI", lambda L: L[2].update(modelo="haiku"), "identidad"), ("falta una fila del ADI", lambda L: L.pop(), "faltantes")):
        out = nueva(); rc, tx = correr(A, *args(BASE, out, "--sonnet", adi(mut))); ok(rc == (2 if tipo else 0) and (not tipo or sin_resultados(out) and set(informe(out)["n_errores_por_tipo"]) == {tipo}), f"{k}: {rc} {tx}")

def p5():
    "guardas de --modo-prueba, política de faltantes y corrida oficial"
    d = fixture(lambda R: R["gemma"].pop(IDS[7])); out = nueva(); rc, _ = correr(A, *args(d, out, prueba=False)); ok(rc == 2 and not os.listdir(out), "incompleta sin --modo-prueba")
    open(f"{TMP}/ids201.txt", "w").write("\n".join(map(str, range(1, 202)))); out = nueva(); rc, _ = correr(A, *args(BASE, out, ids=f"{TMP}/ids201.txt")); ok(rc == 2 and not os.listdir(out), "201 tareas en prueba")
    fuera = "outputs/runs/zz_test04_no_debe_existir"; rc, _ = correr(A, *args(BASE, fuera)); ok(rc == 2 and not os.path.exists(fuera), "out-dir fuera de prep_consensus")
    for mal in (["--faltantes", "disponibles"], ["--regla-par", "min"], ["--regla-par-continuas", "mediana"], ["--retest", "qwen=x"]): ok(correr(A, *args(BASE, nueva(), *mal))[0] == 2, f"argumentos {mal}")
    rc, _ = correr(A, *args(BASE, nueva(), "--permitir-sobrantes", prueba=False)); ok(rc == 2, "--permitir-sobrantes solo en prueba")
    nombre_falso = f"{nueva()}/gemma_ollama04022"; rc, _ = correr(A, *args(BASE, nueva(), "--gemma-dir", nombre_falso)); ok(rc == 2, "la prueba rechaza la corrida de Gemma en curso")
    def falta2(R): R["gemma"][IDS[7]]["parsed"] = None; R["gemma"].pop(IDS[8])
    d = fixture(falta2); out = nueva(); rc, tx = correr(A, *args(d, out, "--faltantes", "sin_consenso")); ok(rc == 0, tx)
    C = pd.read_parquet(f"{out}/consensus_3raters_PRUEBA.parquet").set_index("task_id"); ok(C.nivel.isna().sum() == 2 and C.nivel.isna()[IDS[7:9]].all() and (C.n_calificadores[IDS[7:9]] == 2).all(), "sin_consenso deja NaN")
    ok(json.load(open(f"{out}/run_manifest_PRUEBA.json"))["n_sin_consenso"] == 2, "se reporta n")
    out = nueva(); rc, tx = correr(A, *args(d, out, "--faltantes", "disponibles", "--regla-par", "min", "--regla-par-continuas", "mediana")); C = pd.read_parquet(f"{out}/consensus_3raters_PRUEBA.parquet").set_index("task_id")
    s, o = (VAL[r] for r in ("sonnet", "openai")); ok(C.nivel[IDS[7]] == min(s[0][7], o[0][7]) and C.share[IDS[7]] == (s[1][7] + o[1][7]) / 2 and C.nivel.notna().all(), "disponibles usa la regla de 2")
    # rama oficial, con el tamaño reducido a 60 solo en memoria; la salida se borra con TMP
    A.N_OFICIAL = 60
    try:
        out = nueva(); rc, tx = correr(A, *args(BASE, out, "--solo-validar", "--etiqueta", MARCA, prueba=False)); ok(rc == 0 and os.listdir(out) == ["validation_report.json"], f"--solo-validar {tx}")
        rc, tx = correr(A, *args(BASE, out, "--etiqueta", MARCA, prueba=False)); ok(rc == 0 and set(os.listdir(out)) == {"validation_report.json", *A.SALIDAS}, f"corrida oficial completa {tx}")
        for flt in ("detener", "sin_consenso"):
            out = nueva(); rc, _ = correr(A, *args(fixture(lambda R: R["gemma"].pop(IDS[7])), out, "--faltantes", flt, "--etiqueta", MARCA, prueba=False)); ok(rc == 2 and sin_resultados(out), f"archivo ausente detiene la oficial ({flt})")
    finally: A.N_OFICIAL = 18796
    # test-retest: brecha y bandera de 7 días
    open(f"{TMP}/rt.txt", "w").write("\n".join(map(str, IDS[:20])))
    for ts, dias, bien in (("2026-12-09T00:00:00", 8, True), ("2026-12-04T00:00:00", 3, False)):
        d, out = nueva(), nueva(); guardar(f"{d}/rt", [registro("openai", t, *(v[i] for v in VAL["openai"]), ts=ts) for i, t in enumerate(IDS[:20])])
        rc, tx = correr(A, *args(BASE, out, "--retest", f"openai={d}/rt", "--retest-ids", f"{TMP}/rt.txt")); q = pd.read_csv(f"{out}/agreement_PRUEBA.csv").query("estadistico == 'kappa_w_test_retest'").iloc[0]
        ok(rc == 0 and q.valor == 1 and q.n == 20 and q.brecha_min_dias == dias and bool(q.brecha_ok_7d) == bien, f"retest a {dias} días")
    # hallazgo 1: base .jsonl.gz con zona (mezcla de Z, +00:00 y -05:00) y retest sin zona; 05:00Z del 1 dic = 00:00 en Bogotá
    zonas = ("2026-12-01T05:00:00Z", "2026-12-01T05:00:00+00:00", "2026-12-01T00:00:00-05:00"); base = f"{nueva()}/s.jsonl.gz"
    with gzip.open(base, "wt") as fh:
        for i, t in enumerate(IDS): fh.write(json.dumps({"task_id": t, **registro("sonnet", t, *(v[i] for v in VAL["sonnet"]))["parsed"], "modelo": "sonnet", "rubrica_sha": A.RUB_SHA[:16], "ts": zonas[i % 3]}) + "\n")
    def retest_adi(ts, prueba):
        d, out = nueva(), nueva(); guardar(f"{d}/rt", [registro("sonnet", t, *(v[i] for v in VAL["sonnet"]), ts=ts) for i, t in enumerate(IDS[:20])])
        rc, tx = correr(A, *args(BASE, out, "--sonnet", base, "--retest", f"sonnet={d}/rt", "--retest-ids", f"{TMP}/rt.txt", "--etiqueta", MARCA, prueba=prueba)); ok(rc == 0, tx); s = "_PRUEBA" if prueba else ""
        return pd.read_csv(f"{out}/agreement{s}.csv").query("estadistico == 'kappa_w_test_retest'").iloc[0], json.load(open(f"{out}/run_manifest{s}.json"))["pendientes"]
    q, pend = retest_adi("2026-12-08T00:00:00", True); ok(q.brecha_min_dias == 7 and bool(q.brecha_ok_7d), f"brecha con zona: {q.brecha_min_dias}")
    ok(all(any(f"P04-{k}:" in x for x in pend) for k in range(1, 8)) and any("--faltantes detener" in x for x in pend) and any("P04-6" in x and "sin ID exacto" in x for x in pend), f"pendientes P04-1 a P04-7: {pend}")
    ok(A.ts_bogota(pd.Series(["2026-12-01T05:00:00Z", None, "no-es-fecha"])).isna().tolist() == [False, True, True], "fechas ausentes o ilegibles quedan sin fecha")
    # hallazgo 5: en la rama oficial (60 tareas solo en memoria) el criterio queda vacío si la brecha no sirve
    A.N_OFICIAL = 60
    try:
        for ts, vacio in (("2026-12-08T00:00:00", False), ("2026-12-07T23:59:59", True), (None, True)):
            q, _ = retest_adi(ts, False); ok(pd.isna(q.cumple) == vacio and pd.isna(q.cumple_objetivo) and (vacio or bool(q.cumple)), f"cumple con ts={ts}: {q.cumple}")
    finally: A.N_OFICIAL = 18796
    # hallazgo 2: versión esperada frente a observada, solo aviso
    out = nueva(); rc, _ = correr(A, *args(BASE, out)); v = {x["fuente"]: x for x in informe(out)["version_esperada_vs_observada"]}; ok(rc == 0 and v["openai"]["coincide"] is False and v["openai"]["aviso"].startswith("AVISO") and v["gemma"]["coincide"] is None, f"aviso de versión {v}")
    def buena(R):
        for x in R["openai"].values(): x["meta"]["cli_version"] = A.CODEX_ESPERADO
    out = nueva(); rc, _ = correr(A, *args(fixture(buena), out)); v = informe(out)["version_esperada_vs_observada"][0]; ok(rc == 0 and v["coincide"] is True and not v["aviso"], f"versión esperada {v}")
    # hallazgo 6: sin --piloto-ids o sin carpeta del piloto no hay excepción
    for mal in (["--piloto-ids", f"{TMP}/no_existe.txt"], ["--gemma-piloto-dir", f"{TMP}/no_existe", "--piloto-ids", f"{TMP}/rt.txt"]):
        out = nueva(); rc, tx = correr(A, *args(BASE, out, *mal)); ok(rc == 0 and informe(out)["ollama_G2b8"]["estado"].startswith("no evaluable"), f"{mal[0]}: {tx}")
    # G2b-8: versión distinta de la del piloto -> kappa entre versiones
    d = fixture(quienes=("gemma",)); p = f"{d}/gemma"; np_ = nueva()
    guardar(np_, [{**json.load(open(f"{p}/{t}.json")), "meta": {**META["gemma"], "ollama_version": "8.0"}} for t in IDS[:20]])
    out = nueva(); rc, _ = correr(A, *args(BASE, out, "--gemma-piloto-dir", np_, "--piloto-ids", f"{TMP}/rt.txt")); v = informe(out)["ollama_G2b8"]; ok(rc == 0 and v["cambio_de_version"] and v["kappa_w"] == 1 and v["n"] == 20, f"G2b-8 {v}")
    v = {x["fuente"]: x for x in informe(out)["version_esperada_vs_observada"]}["gemma"]; ok(v["esperada"] == ["8.0"] and v["observada"] == ["9.9.9"] and v["coincide"] is False, f"versión de Gemma {v}")
    out = nueva(); rc, _ = correr(A, *args(BASE, out, "--gemma-piloto-dir", np_, "--piloto-ids", f"{TMP}/rt.txt", "--solo-validar")); v = informe(out)["ollama_G2b8"]; ok(rc == 0 and "kappa_w" not in v, "--solo-validar no calcula kappa")

def p6():
    "paneles de 2 solo con regla explícita; (1,2), (2,3), (0,3)"
    out = nueva(); correr(A, *args(BASE, out)); C = pd.read_parquet(f"{out}/consensus_3raters_PRUEBA.parquet"); G = pd.read_csv(f"{out}/agreement_PRUEBA.csv")
    ok(not [c for c in C if "sin_" in c] and not G.estadistico.str.startswith("spearman").any() and set(pd.read_csv(f"{out}/Do_by_panel_PRUEBA.csv").panel) == {"panel3"}, "sin regla no hay paneles de 2")
    ok(any("P04-1" in x for x in informe(out)["pendientes"]), "se declara pendiente")
    R = {r: pd.DataFrame({c: np.array(v, float) for c in ("level", "share", "minutes")}) for r, v in (("sonnet", [1, 2, 0]), ("openai", [2, 3, 3]))}
    for rg_, esp in (("mediana", [1.5, 2.5, 1.5]), ("min", [1, 2, 0]), ("max", [2, 3, 3])):
        P = A.panel(R, ["sonnet", "openai"], rg_, rg_); ok(P.nivel.tolist() == esp and P.share.tolist() == esp, f"regla {rg_}")
    P = A.panel(R, ["sonnet", "openai"], "min", "mediana"); ok(P.nivel.tolist() == [1, 2, 0] and P.minutos.tolist() == [1.5, 2.5, 1.5], "reglas separadas para nivel y continuas")
    out = nueva(); rc, tx = correr(A, *args(BASE, out, "--regla-par", "min", "--regla-par-continuas", "mediana")); C = pd.read_parquet(f"{out}/consensus_3raters_PRUEBA.parquet"); G = pd.read_csv(f"{out}/agreement_PRUEBA.csv")
    ok(rc == 0 and C.nivel_sin_gemma.tolist() == np.minimum(VAL["sonnet"][0], VAL["openai"][0]).tolist(), "columnas de paneles de 2"); ok(G.estadistico.str.startswith("spearman_Do").sum() == 24, "6 comparaciones x 4 variantes de D_o")

def p7():
    "D_o sintético a mano; paneles idénticos dan Spearman 1"
    ids = list(range(1, 11)); oc = ["1111", "1112", "2111", "2112", "3111"]; par = pd.DataFrame({"isco08": np.repeat(oc, 2), "task_id": ids, "peso": [.25, .75] * 5, "imputado": [False] * 8 + [True] * 2})
    W = pd.DataFrame({"isco08": oc, "w_oes_us": [1, 3, 0, 0, 5], "w_geih_co": [1, 1, 1, 3, 1]}); C = pd.DataFrame({"nivel": [2, 1, 3, 2, 0, 1, 2, 2, 3, 3], "share": [40, 90, 100, 20, 50, 50, 80, 60, 10, 50]}, index=ids)
    O = A.Ocupaciones(par, W, ids); d4, cub = O.do4(A.d_tarea(C)); ok(np.allclose(d4, [.10, .40, 0, .65, .40]) and np.allclose(cub, 1), f"ISCO-4 {d4}")
    ok(np.allclose(O.do2(d4, "w_oes_us"), [.325, .325, .40]), "ISCO-2 OES, con respaldo de pesos iguales"); ok(np.allclose(O.do2(d4, "w_geih_co"), [.25, .4875, .40]), "ISCO-2 GEIH")
    ok(len(O.variantes(d4)["isco4_sin_imputados"]) == 4, "sin imputados"); ok(np.isclose(A.rho(d4, d4.copy()), 1), "Spearman 1 con paneles idénticos")
    c = np.array([2, 0, 1, 1, 1, 1, 0, 0, 1, 1]); db, _ = O.do4(A.d_tarea(C), c); ok(np.allclose(db[:3], [.40, .40, 0]) and np.isnan(db[3]), "pesos del bootstrap")
    C2 = C.astype(float); C2.loc[1, "nivel"] = np.nan; db, cb = O.do4(A.d_tarea(C2)); ok(np.isclose(db[0], 0) and np.isclose(cb[0], .75), "tarea sin consenso: se renormaliza y se informa el peso cubierto")

def p8():
    "piloto real (50 tareas) de extremo a extremo, marcado PRUEBA"
    base = f"{PREP}/test08_piloto"; shutil.rmtree(base, ignore_errors=True); r = "outputs/api_raw/ratings"; pid = "outputs/pilot/pilot50_task_ids.txt"
    com = ["--ids", pid, "--openai-dir", f"{r}/openai", "--gemma-dir", f"{r}/gemma", "--modo-prueba", "--permitir-sobrantes", "--B", 100, "--regla-par", "min", "--regla-par-continuas", "mediana"]
    for k, s in (("sonnet_cli", ["--sonnet", f"{r}/sonnet"]), ("sonnet_adi", [])):
        out = f"{base}/{k}"; rc, tx = correr(A, *com, *s, "--out-dir", out); ok(rc == 0, f"{k}: {tx}"); fs = os.listdir(out); ok(len(fs) == 6 and all("_PRUEBA" in f for f in fs), f"{k}: seis salidas marcadas")
        C = pd.read_parquet(f"{out}/consensus_3raters_PRUEBA.parquet"); ok(len(C) == 50 and (C.n_calificadores == 3).all() and C[MARCA].all(), f"{k}: 50 tareas con 3 calificadores")
        V = informe(out); ok(all(x["n_leidas"] == 50 for x in V["fuentes"].values()) and not V["fuentes"]["openai"]["avisos"]["raw_no_coincide"]["n"], f"{k}: solo se leen las 50")
    esp = {}; quiere = set(map(int, open(pid).read().split()))
    for l in gzip.open("data/raw/adi/release_v2026.1/ratings_sonnet.jsonl.gz", "rt"):
        o = json.loads(l)
        if o["task_id"] in quiere: esp[o["task_id"]] = o["level"]
    ok(dict(zip(C.task_id, C.nivel_sonnet)) == esp, "el lector del .jsonl.gz recupera los niveles del ADI")

def p9():
    "04b con consenso sintético de 18.796 tareas: invariantes, determinismo, oficiales intactos"
    ids = pd.read_csv(f"{ROOT}/{B4.ADI}", usecols=["task_id"]).task_id; g = np.random.default_rng(9); n = len(ids)
    def consenso(d, prueba=True, **cambios):
        C = pd.DataFrame({"task_id": ids, "nivel": g.integers(0, 4, n), "share": g.integers(0, 101, n).astype(float), "minutos": g.integers(1, 600, n) + .5, "n_calificadores": 3}).assign(**cambios)
        s = "_PRUEBA" if prueba else ""; m = {MARCA: True, "modo_prueba": True} if prueba else {"modo_prueba": False, "etiqueta": MARCA}
        if prueba: C[MARCA] = True
        f = f"{d}/consensus_3raters{s}.parquet"; C.to_parquet(f, index=False); json.dump({**m, "salidas_sha256": {os.path.basename(f): A.sha_archivo(f)}}, open(f"{d}/run_manifest{s}.json", "w")); return f, C
    base = f"{PREP}/test09_agentes"; shutil.rmtree(base, ignore_errors=True); antes = B4.oficiales(); ok(None not in antes.values(), "existen los cinco oficiales"); f, C = consenso(nueva())
    for col in ("nivel", "nivel+minutos+share"):
        out = f"{base}/{col.replace('+', '_')}"; rc, tx = correr(B4, "--consenso", f, "--columnas", col, "--out-dir", out, "--modo-prueba"); ok(rc == 0, tx); M = json.load(open(f"{out}/run_manifest_04b_PRUEBA.json"))
        ok(M["entradas_sha256"]["script_04b"] == A.sha_archivo("scripts/04b_agent_sample_new_consensus.py") and M["entradas_sha256"]["script_03b"] == A.sha_archivo("scripts/03b_agent_sample.py"), f"{col}: el manifiesto guarda los hashes de 04b y 03b (N5)")
        ok(all(M["comprobaciones"].values()) and M["comprobaciones"]["determinista"], f"{col}: {len(M['comprobaciones'])} comprobaciones"); fs = os.listdir(out); ok(len(fs) == 6 and all("_PRUEBA" in x for x in fs), f"{col}: salidas marcadas y sandbox borrado")
        S = pd.read_csv(f"{out}/agent_sample_newconsensus_PRUEBA.csv"); c = C.set_index("task_id").loc[S.task_id]; ok((S.nivel.to_numpy() == c.nivel.to_numpy()).all() and len(S) == 1200 and S.en_300.sum() == 300 and S[MARCA].all(), f"{col}: muestra")
        ok(bool(np.allclose(S.minutos, c.minutos)) == (col != "nivel"), f"{col}: origen de los minutos")
    def rechaza(msg, *arg): out = nueva(); rc, _ = correr(B4, *arg, "--out-dir", out); ok(rc == 2 and not os.listdir(out), msg)
    rechaza("consenso de prueba sin --modo-prueba", "--consenso", f, "--columnas", "nivel"); rechaza("--columnas es obligatorio", "--consenso", f, "--modo-prueba")
    f2, _ = consenso(nueva(), n_calificadores=2); rechaza("n_calificadores distinto de 3", "--consenso", f2, "--columnas", "nivel", "--modo-prueba")
    f3, C3 = consenso(nueva()); C3.iloc[1:].to_parquet(f3, index=False); rechaza("hash distinto del manifiesto", "--consenso", f3, "--columnas", "nivel", "--modo-prueba")
    json.dump({MARCA: True, "salidas_sha256": {os.path.basename(f3): A.sha_archivo(f3)}}, open(f"{os.path.dirname(f3)}/run_manifest_PRUEBA.json", "w")); rechaza("18.795 tareas", "--consenso", f3, "--columnas", "nivel", "--modo-prueba")
    os.remove(f"{os.path.dirname(f3)}/run_manifest_PRUEBA.json"); rechaza("sin manifiesto", "--consenso", f3, "--columnas", "nivel", "--modo-prueba")
    f4, _ = consenso(nueva(), prueba=False)
    for d in ("data/processed", "outputs/tables"): ok(correr(B4, "--consenso", f4, "--columnas", "nivel", "--out-dir", d)[0] == 2, f"rechaza {d}")
    ok(B4.oficiales() == antes, "los cinco oficiales no cambian")

def p10():
    "guardas de ruta"
    for d in ("outputs/api_raw/ratings/x", "outputs/API_RAW/ratings/x", f"{PREP}/../../api_raw/ratings/x", "outputs/sdi/x", "data/raw/x", "data/raw/adi/x", "outputs/drafts/osf/x", "/tmp/x04"):
        for pr in (True, False):
            rc, tx = correr(A, *args(BASE, d, prueba=pr)); ok(rc == 2 and "RECHAZADO" in tx and not os.path.exists(d), f"{d} (prueba={pr}): {tx}")
    enl = f"{TMP}/enlace"; os.symlink(f"{ROOT}/outputs/sdi", enl); rc, _ = correr(A, *args(BASE, f"{enl}/x")); ok(rc == 2 and not os.path.exists("outputs/sdi/x"), "enlace hacia una carpeta protegida")

if __name__ == "__main__":
    F0, fallos = foto(), 0
    try:
        for i, f in enumerate((p1, p2, p3, p4, p5, p6, p7, p8, p9, p10), 1):
            k = n_ok
            try: f(); print(f"OK     prueba {i:2d} ({n_ok - k} comprobaciones): {f.__doc__}", flush=True)
            except Exception as ex: fallos += 1; print(f"FALLA  prueba {i:2d}: {f.__doc__} -> {type(ex).__name__}: {str(ex)[:1500]}", flush=True)
    finally: shutil.rmtree(TMP, ignore_errors=True)
    F1 = foto(); intactos = F0 == F1; print(("OK    " if intactos else "FALLA ") + " SHA-256 de los archivos protegidos, antes = después:")
    for k, v in F1.items(): print(f"  {v}  {k}" + ("" if F0[k] == v else f"  CAMBIÓ (antes {F0[k]})"))
    print(f"{MARCA}: {10 - fallos}/10 pruebas correctas, {n_ok} comprobaciones"); sys.exit(1 if fallos or not intactos else 0)
