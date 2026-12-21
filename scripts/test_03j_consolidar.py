"""Pruebas de 03j_consolidar_lotes.py con carpetas SINTÉTICAS en un directorio temporal del sistema: 6 lotes x 50 tareas, registros y muestra inventados. No llama a modelos ni lee salidas reales.
Uso, desde la raíz del repositorio: .venv/bin/python -I scripts/test_03j_consolidar.py"""
import sys; sys.dont_write_bytecode = True
import contextlib, fcntl, importlib.util, io, json, os, shutil, tempfile
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def cargar(n, f): s = importlib.util.spec_from_file_location(n, f"{ROOT}/scripts/{f}"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
J, E4 = cargar("j03", "03j_consolidar_lotes.py"), cargar("e04", "04e_agent_runs_table.py"); E = J.E; TMP = os.path.realpath(tempfile.mkdtemp(prefix="np_test03j_")); B = f"{TMP}/r"; G, MO = E.GENERADORES, E.MODELOS; n = 0
def ok(c, msg):
    global n
    if not c: raise AssertionError(msg)
    n += 1; print("ok", n, msg)
def w(f, x): os.makedirs(os.path.dirname(f), exist_ok=True); fh = open(f, "w"); json.dump(x, fh); fh.close()
def lineas(i, via, k): f = f"{B}/{J.registro(i)}/{via}.jsonl"; os.makedirs(os.path.dirname(f), exist_ok=True); fh = open(f, "w"); fh.write('{"n": 1}\n' * k); fh.close()
def corre(*a):
    o, e = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e): rc = J.main(list(a), base=B)
    return rc, o.getvalue(), e.getvalue()

# ---------- mundo: 400 tareas, 300 en la muestra, u desordenada
S = pd.DataFrame({"task_id": range(1000, 1400), "titulo": "Clerk", "texto": "Do", "nivel": 2, "share": 50., "minutos": 30., "clase": "L2_T1_interaccion", "u": [(i * 7919 % 400) / 400 for i in range(400)]}); S["en_300"] = S.u < .75; m = f"{B}/{J.MUESTRA}"; os.makedirs(os.path.dirname(m)); S.to_csv(m, index=False); w(f"{os.path.dirname(m)}/run_manifest_04b.json", {"modo_prueba": False, "salidas_sha256": {os.path.basename(m): E.sha(m)}})
orden = S[S.en_300].sort_values("u").task_id.tolist(); LOTE = {i: orden[(i - 1) * 50:i * 50] for i in range(1, 7)}; ID = {"muestra_sha256": E.sha(m), "prompts_sha256": {"a": "1"}, "modelos": list(MO), "generadores": list(G), "juez": "j", "hinst": {}, "herramientas": "Read"}
def tarea(d, t):
    for g in G:
        q = f"{d}/{t}/{g}"; w(f"{q}/instance.json", {"task_id": t, "model": g, "instance": {"checklist": [{"check": "a", "essential": True}]}, "excluida": False, "intentos": 1}); [w(f"{q}/hinst_{x}.json", {"minutes": 30}) for x in ("openai", "gemma")]
        for c in MO:
            w(f"{q}/run_{c}_r1.json", {"task_id": t, "instancia": g, "model": c, "timeout": False, "deliverable_written": True, "info": {"modelUsage": {c: {"inputTokens": 10, "outputTokens": 1}}, "total_cost_usd_lista": .1, "uso_por_turno": {"resumen": {"n_turnos": 1, "prompt_max": 10, "prompt_medio": 10., "cuadra_prompt": True}}}})
            w(f"{q}/judge_{c}_r1.json", {"task_id": t, "instancia": g, "agent_model": c, "verdict": {"checks": [True], "accept": True}, "success_v0": True}); w(f"{q}/ws_{c}_r1/b.json", {"t": t})
def infra(i, **k): w(f"{B}/{J.RUNS}/lote{i:02d}_infra.json", {"lote": i, "out": J.carpeta(i), "muestra_sha256": E.sha(m), "completo": True, "corte": None, "pendientes_infra": []} | k)
def corrida(i, **k): w(f"{B}/{J.carpeta(i)}/_corrida.json", ID | {"muestra": J.MUESTRA, "lanzamientos": [{"lote": i, "versiones": {"claude": "1"}, "script_sha256": "s"}]} | k)
for i in LOTE: [tarea(f"{B}/{J.carpeta(i)}", t) for t in LOTE[i]]; corrida(i); infra(i); open(f"{B}/{J.carpeta(i)}/_en_curso.lock", "w").close(); lineas(i, "claude", 2136 if i == 1 else 250); lineas(i, "codex", 19000 if i == 1 else 350)
def foto(): return {f"{b}/{x}": (os.stat(f"{b}/{x}").st_mtime_ns, os.stat(f"{b}/{x}").st_size) for b, _, fs in os.walk(B) for x in fs}
D = f"{B}/{J.DESTINO}"; base = foto()

# ---------- dry-run
rc, o, e = corre(); inf = json.loads(o[:o.rindex("}") + 1]); ok(rc == 0 and "CORRECTO (dry-run)" in o and foto() == base and not os.path.exists(D), "por defecto solo comprueba: no escribe nada"); ok(corre("--dry-run")[0] == 0, "--dry-run explícito")
ok(inf["tareas"] == 300 and inf["tareas_repetidas"] == 0 and [x["tareas"] for x in inf["lotes"]] == [50] * 6, "300 tareas disjuntas, 50 por lote"); ok(inf["llamadas_totales"] == {"claude": 2136 + 5 * 250, "codex": 19000 + 5 * 350} and inf["lotes"][0]["piezas_claude"] == 250 and not inf["avisos"], "suma de los 6 registros, una línea por intento")
ok(inf["topes_D19"] == {"claude": 3600, "codex": 24600}, "topes de 03c"); ok([J.carpeta(1), J.carpeta(6), J.registro(1), J.registro(2)] == ["outputs/api_raw/agentes_oficial", "outputs/api_raw/agentes_oficial_lote06", "outputs/api_raw/ledger", "outputs/runs/agentes_oficial/ledger_lote02"], "rutas de la decisión")

# ---------- rechazos: cada uno altera el mundo, comprueba y lo deja como estaba
def rechazo(msg, trozo, hacer, deshacer, *a):
    hacer(); f = foto(); rc, o, e = corre(*(a or ("--dry-run",))); igual = foto() == f; deshacer(); ok(rc == 2 and "RECHAZADO" in e and trozo in e and igual and not os.path.exists(D) and not os.path.exists(f"{D}.parcial"), msg if trozo in e else f"{msg}: {rc} {e}")
def mover(a, b): return lambda: os.rename(a, b), lambda: os.rename(b, a)
c2, c3 = f"{B}/{J.carpeta(2)}", f"{B}/{J.carpeta(3)}"; t2, t3 = LOTE[2][0], LOTE[3][0]; q = f"{c2}/{t2}/{G[0]}"; X = f"{TMP}/aparte"
rechazo("tarea repetida en dos lotes", "1 tareas repetidas entre lotes", lambda: shutil.copytree(f"{c3}/{t3}", f"{c2}/{t3}"), lambda: shutil.rmtree(f"{c2}/{t3}")); rechazo("falta una tarea", "cobertura: faltan 1 de las 300", *mover(f"{c2}/{t2}", X)); rechazo("falta una carpeta", "falta la carpeta", *mover(c2, X))
rechazo("tarea ajena a la muestra", "sobran 1", lambda: os.makedirs(f"{c2}/999999"), lambda: os.rmdir(f"{c2}/999999")); rechazo("tarea cambiada de lote: cubre las 300, pero no es el lote", "lote 2: 49 tareas", lambda: os.rename(f"{c2}/{t2}", f"{c3}/{t2}"), lambda: os.rename(f"{c3}/{t2}", f"{c2}/{t2}"))
for f in (f"run_{MO[0]}_r1.json", f"judge_{MO[1]}_r1.json", "instance.json", "hinst_gemma.json", f"ws_{MO[0]}_r1"): rechazo(f"lote incompleto: sin {f}", f, *mover(f"{q}/{f}", X))
def cambia(f, txt): v = open(f).read(); return lambda: open(f, "w").write(txt if isinstance(txt, str) else json.dumps(json.loads(v) | txt)), lambda: open(f, "w").write(v)
rechazo("JSON cortado", "ilegible", *cambia(f"{q}/run_{MO[0]}_r1.json", "{")); rechazo("archivo de otra tarea", "es de otra ejecución", *cambia(f"{q}/run_{MO[0]}_r1.json", {"task_id": 1})); rechazo("juez sin veredicto", "sin veredicto", *cambia(f"{q}/judge_{MO[0]}_r1.json", {"verdict": None}))
fi, fc = f"{B}/{J.RUNS}/lote02_infra.json", f"{c2}/_corrida.json"; rechazo("03e lo dejó incompleto", "no lo dio por completo", *cambia(fi, {"completo": False, "corte": "x"})); rechazo("aún sin loteNN_infra.json", "lote02_infra.json", *mover(fi, X)); rechazo("infra de otro lote", "es de otra corrida", *cambia(fi, {"lote": 5}))
rechazo("otros prompts", "difieren ['prompts_sha256']", *cambia(fc, {"prompts_sha256": {"a": "2"}})); rechazo("otra muestra", "corrió con otra muestra", *cambia(fc, {"muestra_sha256": "x"})); rechazo("lanzamientos de otro lote", "lanzamientos de los lotes", *cambia(fc, {"lanzamientos": [{"lote": 2}, {"lote": 3}]}))
rechazo("muestra alterada", "no coincide con el hash", *cambia(m, open(m).read() + "\n"))
def reg(i, via, k): v = open(f"{B}/{J.registro(i)}/{via}.jsonl").read(); return lambda: lineas(i, via, k), lambda: open(f"{B}/{J.registro(i)}/{via}.jsonl", "w").write(v)
rechazo("tope de Claude Code: cada registro cabe, la suma no", "claude suma 3601", *reg(1, "claude", 2351)); rechazo("tope de Codex", "codex suma 24601", *reg(1, "codex", 22851)); rechazo("registro que no es del lote", "no es su registro", *reg(2, "claude", 249)); rechazo("falta un registro", "falta el registro", *mover(f"{B}/{J.registro(4)}/codex.jsonl", X))
h, u = reg(1, "claude", 2350); h(); rc, o, _ = corre(); u(); ok(rc == 0 and '"claude": 3600' in o, "3.600 exactas están dentro del tope")
h, u = mover(f"{q}/hinst_gemma.json", X); h(); i1, i2 = cambia(fi, {"completo": False, "pendientes_infra": [{"paso": "h_inst gemma"}]}); i1(); rc, o, e = corre("--aceptar-una-hinst"); ok(rc == 0 and '"instancias_con_una_sola_hinst": 1' in o, f"--aceptar-una-hinst admite y cuenta la estimación única {e}"); ok(corre()[0] == 2, "sin ese argumento se rechaza"); i2(); u()
h, u = cambia(f"{q}/instance.json", {"excluida": True, "instance": None}); h(); rc, o, _ = corre(); u(); ok(rc == 0 and '"instancias_excluidas": 1' in o, "una instancia excluida no exige ejecuciones"); h, u = cambia(fc, {"lanzamientos": [{"lote": 2, "versiones": {"claude": "2"}, "script_sha256": "s"}]}); h(); rc, o, _ = corre(); u(); ok(rc == 0 and "cambiaron las versiones" in o, "versión distinta del CLI: aviso, no rechazo")

# ---------- destino y bloqueo
for x in ("outputs/api_raw", "outputs/consensus/x", "outputs/api_raw/ledger", "outputs/api_raw/agentes_oficial/x", f"{TMP}/fuera"): rc, _, e = corre("--ejecutar", "--destino", x); ok(rc == 2 and "--destino debe ser" in e, f"destino no permitido: {x.replace(TMP, '')}")
for i in (1, 3): rc, _, e = corre("--ejecutar", "--destino", J.carpeta(i)); ok(rc == 2 and "no se sobrescribe" in e, f"el destino no puede ser el lote {i}")
with open(f"{c3}/_en_curso.lock") as lk: fcntl.flock(lk, fcntl.LOCK_EX); rc, _, e = corre("--ejecutar"); ok(rc == 2 and "lote 3: sigue corriendo" in e and not os.path.exists(f"{D}.parcial"), "con un lote corriendo no se consolida")
h, u = mover(f"{q}/run_{MO[0]}_r1.json", X); h(); rc, _, _ = corre("--ejecutar"); u(); ok(rc == 2 and not os.path.exists(D) and not os.path.exists(f"{D}.parcial"), "--ejecutar con un lote incompleto no copia nada")
try: J.main(["--ejecutar", "--dry-run"], base=B); ok(False, "excluyentes")
except SystemExit: ok(True, "--ejecutar y --dry-run son excluyentes")

# ---------- consolidación
base = foto(); rc, o, e = corre("--ejecutar"); ok(rc == 0 and {k: v for k, v in foto().items() if not k.startswith(D + "/")} == base, f"consolida sin tocar los originales {e}"); C = json.load(open(f"{D}/_consolidacion.json")); ok({x for x in os.listdir(D) if not x.startswith("_")} == {str(t) for t in orden} and not os.path.exists(f"{D}.parcial"), "las 300 tareas en el destino")
ok(C["n_archivos"] == len(C["archivos_sha256"]) == 300 * 2 * (1 + 2 + 2 * 3) and all(E.sha(f"{D}/{k}") == v for k, v in list(C["archivos_sha256"].items())[::50]), "manifiesto con el hash de cada archivo"); ok(corre("--ejecutar")[0] == 2 and corre()[0] == 2, "un destino existente no se sobrescribe")
fila = lambda c, t, p: dict(api_id=c, modalidad="standard", tramo=t, entrada=p, salida=5 * p, cache_lectura=p, cache_escritura_corta=p, cache_escritura_larga=p); P = pd.DataFrame([fila(MO[0], "prompt<=100k", 1.), fila(MO[0], "prompt>100k", 5.), fila(MO[1], "base", 10.)]); T, pend, Q = E4.aplanar(D, S, P); ok(len(T) == 1200 and not pend and T.task_id.nunique() == 300 and Q["tramo_haiku"]["tramo_bajo"] == 600, "04e lee el destino: 1.200 ejecuciones, 0 pendientes")
os.mkdir(f"{D}_b.parcial"); rc, _, e = corre("--ejecutar", "--destino", J.DESTINO + "_b"); ok(rc == 2 and "no se sobrescribe" in e, "un .parcial anterior detiene la copia"); cp = J.shutil.copytree
def mala(a, b, *x, **k):   # shutil se llama a sí misma por subcarpeta: solo altera la copia de una tarea entera
    cp(a, b, *x, **k)
    if os.path.isdir(f"{b}/{G[0]}"): open(f"{b}/{G[0]}/instance.json", "a").write(" ")
J.shutil.copytree = mala; rc, _, e = corre("--ejecutar", "--destino", J.DESTINO + "_c"); J.shutil.copytree = cp; ok(rc == 2 and "no coincide con el original" in e and not os.path.exists(f"{D}_c"), "una copia alterada se detecta y no llega al destino final")
shutil.rmtree(TMP); print(f"OK: {n} pruebas sin modelos")
