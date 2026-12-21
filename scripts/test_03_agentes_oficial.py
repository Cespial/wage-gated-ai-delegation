"""Pruebas del modo oficial de 03e_agent_smoke.py y de 03i_fixed_cost.py SIN llamar a ningún modelo: subprocess, Codex, Claude y Ollama son dobles.
Uso, desde la raíz del repositorio: .venv/bin/python -I scripts/test_03_agentes_oficial.py
Escribe en una carpeta temporal del sistema con la misma estructura que el repositorio (enlaces a scripts, analysis, prompts y data/raw), que borra al terminar."""
import sys; sys.dont_write_bytecode = True
import contextlib, glob, hashlib, importlib.util, io, json, os, shutil, subprocess, tempfile
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); TMP = os.path.realpath(tempfile.mkdtemp(prefix="np_test03_")); os.environ["NP_CLAUDE_ACCOUNTS"] = ":".join(f"{TMP}/acc{i}" for i in range(5)); os.environ["OLLAMA_URL"] = "http://127.0.0.1:9"; os.environ.pop("NP_LEDGER_DIR", None); os.environ.pop("RATER_OPENAI_MODEL", None)
def foto():
    """Salidas reales que ninguna prueba puede tocar."""
    return {f: os.stat(f).st_mtime_ns for d in ("outputs/pilot", "outputs/consensus", "outputs/api_raw/ledger", "outputs/api_raw/agents_g2b") for f in glob.glob(f"{ROOT}/{d}/**", recursive=True)}
antes = foto(); os.makedirs(f"{TMP}/r/data"); os.makedirs(f"{TMP}/r/outputs/pilot"); [os.symlink(f"{ROOT}/{d}", f"{TMP}/r/{d}") for d in ("scripts", "analysis", "prompts", "data/raw")]; os.chdir(f"{TMP}/r"); sys.argv = ["x"]
def cargar(n, f): s = importlib.util.spec_from_file_location(n, f"{ROOT}/scripts/{f}"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
E = cargar("e03", "03e_agent_smoke.py"); R = E.R; R.time.sleep = lambda s: None; E.WS_ROOT = f"{TMP}/ws"; n = 0; H, So = E.MODELOS; GPT = E.JUDGE_MODEL
def ok(c, msg):
    global n
    if not c: raise AssertionError(msg)
    n += 1; print("ok", n, msg)
def corre(*a, mod=E):
    b = io.StringIO()
    with contextlib.redirect_stdout(b), contextlib.redirect_stderr(b): rc = mod.main([str(x) for x in a])
    return rc, b.getvalue()

# ---------- dobles
N = {"claude": [], "codex": 0, "gemma": 0}; FALLA = set(); INST = {"files": [{"name": "a.txt", "content": "x"}], "instructions": "Copy a.txt to b.txt", "deliverable": "b.txt", "checklist": [{"check": "ok", "essential": True}]}
def uso(m, turnos=1, cw=100): return {"type": "result", "is_error": False, "result": "DONE", "num_turns": turnos, "total_cost_usd": .01, "usage": {"input_tokens": 2, "output_tokens": 5, "cache_read_input_tokens": 10, "cache_creation_input_tokens": cw}, "modelUsage": {m: {"inputTokens": 2, "outputTokens": 5, "cacheReadInputTokens": 10, "cacheCreationInputTokens": cw, "cacheCreationEphemeral5mInputTokens": 0, "cacheCreationEphemeral1hInputTokens": cw}}}
def msg(i, m, inp, cr, cw, out, bloque="text"): return {"type": "assistant", "parent_tool_use_id": None, "message": {"id": i, "model": m, "content": [{"type": bloque, "name": "Write"}], "usage": {"input_tokens": inp, "cache_read_input_tokens": cr, "cache_creation_input_tokens": cw, "output_tokens": out, "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": cw}}}}
def flujo(m): return [{"type": "system", "subtype": "init"}, msg("m1", m, 1, 0, 90, 1, "thinking"), msg("m1", m, 1, 0, 90, 3, "tool_use"), {"type": "user", "message": {"content": []}}, msg("m2", m, 1, 10, 10, 1)]   # 2 llamadas, 3 eventos
def fake_run(cmd, input=None, capture_output=True, text=True, env=None, cwd=None, timeout=None):
    if cmd[1:] == ["--version"]: return subprocess.CompletedProcess(cmd, 0, stdout=f"{cmd[0]} 1.0", stderr="")
    assert cmd[0] == "claude", cmd; m = cmd[cmd.index("--model") + 1]; gen = "stream-json" not in cmd; N["claude"].append((m, "gen" if gen else "agente", cmd, cwd))
    if m in FALLA: return subprocess.CompletedProcess(cmd, 1, stdout=json.dumps({"type": "result", "is_error": True, "result": "usage limit reached"}), stderr="")
    if gen: return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"result": json.dumps(INST), "usage": {}}), stderr="")
    open(f"{cwd}/b.txt", "w").write("x"); return subprocess.CompletedProcess(cmd, 0, stdout="\n".join(map(json.dumps, [*flujo(m), uso(m, 2)])), stderr="")
def fake_codex(model, prompt):
    N["codex"] += 1
    if "codex" in FALLA: raise RuntimeError("codex sin texto")
    if '"minutes"' in prompt or "minutes" in prompt and "checks" not in prompt: return '{"minutes": 30}', {"seconds": 1}
    return (json.dumps({"checks": [True], "accept": True}) if '"checks"' in prompt else json.dumps(INST)), {"seconds": 1}
def fake_gemma(model, prompt, num_ctx=0):
    N["gemma"] += 1
    if "gemma" in FALLA: raise OSError("conexión rechazada")
    return '{"minutes": 60}', {"usage": {}, "seconds": 1}
META = {"digest": E.DIGEST_GEMMA, "ollama_version": "0"}; meta0 = R.model_meta
R.subprocess.run = fake_run; R.call_codex = fake_codex; E.call_gemma_ctx = fake_gemma; R.model_meta = lambda r: dict(META) if r == "gemma" else {"cli_version": f"{r} 1.0"}
def cero(): N["claude"].clear(); N["codex"] = N["gemma"] = 0; R._ledger_n.clear(); shutil.rmtree("outputs/api_raw/ledger", ignore_errors=True)

# ---------- muestra sintética de 04b: 300 de 400, u desordenada
def muestra(d, k=0, marca=False):
    os.makedirs(d); S = pd.DataFrame({"task_id": range(1000 + k, 1400 + k), "titulo": "Clerk", "texto": "Do", "nivel": 2, "share": 50.0, "minutos": 30.0, "tipo_actividad": "x", "tercil_min": "T1", "clase": "L2_T1_interaccion", "u": [(i * 7919 % 400) / 400 for i in range(400)]}); S["en_300"] = S.u < .75
    if marca: S["PRUEBA_NO_ES_RESULTADO"] = True
    f = f"{d}/agent_sample_newconsensus.csv"; S.to_csv(f, index=False); json.dump({"modo_prueba": False, "salidas_sha256": {"agent_sample_newconsensus.csv": E.sha(f)}}, open(f"{d}/run_manifest_04b.json", "w")); return f, S
M, S = muestra("m1"); OUT, CSV = "outputs/api_raw/oficial", "outputs/runs/agentes/lote01.csv"; base = ["--oficial", "--muestra", M, "--out", OUT, "--csv", CSV, "--lote", 1]
def sin(*q): i = [base.index(x) for x in q]; return [x for j, x in enumerate(base) if not any(j in (k, k + 1) for k in i)]
def con(**k): b = list(base); [b.__setitem__(b.index(f"--{a}") + 1, v) for a, v in k.items()]; return b

# ---------- rechazos, sin llamar a nada
def rechazo(a, trozo): rc, o = corre(*a); ok(rc == 2 and "RECHAZADO" in o and trozo in o and not N["claude"] and not N["codex"] and not N["gemma"] and not os.path.exists(OUT), f"rechaza sin llamar: {trozo}" if rc == 2 and trozo in o else f"{rc} {o}")
for q in ("--out", "--csv", "--muestra", "--lote"): rechazo(sin(q), q)
rechazo([5, *base], "no admite n_tareas"); rechazo([*base, "--sin-gemma"], "--sin-gemma"); rechazo(con(lote=0), "entre 1 y 6"); rechazo(con(lote=7), "entre 1 y 6")
rechazo([5, "--muestra", M], "exige --out y --csv"); rechazo([5, "--lote", 1], "solo vale con --oficial")
os.makedirs("outputs/api_raw/agents_g2b/14806"); rechazo(con(out="outputs/api_raw/agents_g2b"), "no es de una corrida oficial")
for x in ("outputs/api_raw", "outputs/api_raw/ledger/x", "outputs/consensus/x", f"{TMP}/fuera"): rechazo(con(out=x), "--out debe ser")
for x in ("outputs/pilot/agent_smoke_runs_g2b.csv", "outputs/consensus/agentes/x.csv", "data/x.csv", f"{TMP}/x.csv"): rechazo(con(csv=x), "carpeta protegida")
os.makedirs("outputs/runs/agentes"); open("outputs/runs/agentes/otro.csv", "w").write("a\n"); rechazo(con(csv="outputs/runs/agentes/otro.csv"), "no es de este lote")
os.makedirs("sinman"); shutil.copy(M, "sinman/s.csv"); rechazo(con(muestra="sinman/s.csv"), "no tiene run_manifest_04b.json"); f2, _ = muestra("m2", 5000); open(f2, "a").write("\n"); rechazo(con(muestra=f2), "no coincide con el hash"); rechazo(con(muestra=muestra("m3", 0, True)[0]), "muestra de prueba")
META["digest"] = "0" * 64; rechazo(base, "digest de Gemma"); META["digest"] = E.DIGEST_GEMMA; R.OLLAMA_URL = "https://pod.example.net"; rechazo(base, "corre en local"); R.OLLAMA_URL = "http://127.0.0.1:9"
fm, R.model_meta = R.model_meta, lambda r: meta0(r); rechazo(base, "Gemma no disponible"); R.model_meta = fm
os.makedirs("outputs/api_raw/ledger"); open("outputs/api_raw/ledger/claude.jsonl", "w").write("{}\n" * 3400); rc, o = corre(*base); ok(rc == 2 and "no cabe en el tope" in o and not N["claude"], "el lote que no cabe en el tope no empieza"); shutil.rmtree(OUT); cero()

# ---------- lote completo
rc, o = corre(*base); orden = S[S.en_300].sort_values("u").task_id.tolist(); D = pd.read_csv(CSV); hechas = {int(x) for x in os.listdir(OUT) if x.isdigit()}
ok(rc == 0 and "COMPLETO" in o and "INCOMPLETO" not in o and len(D) == 200 and D.task_id.drop_duplicates().tolist() == orden[:50] and hechas == set(orden[:50]), "lote 1 = las 50 primeras por u, 200 ejecuciones")
g, a = [x for x in N["claude"] if x[1] == "gen"], [x for x in N["claude"] if x[1] == "agente"]; ok(len(g) == 50 and len(a) == 200 and N["codex"] == 50 + 100 + 200 and N["gemma"] == 100, f"llamadas por lote: {len(g)} + {len(a)} Claude, {N['codex']} Codex, {N['gemma']} Gemma")
ok("faltan 250 en este lote y 1500 en las 300 tareas, sin reintentos; margen 2100" in o, "plan de llamadas"); ok((D.hinst_min_openai == 30).all() and (D.hinst_min_gemma == 60).all() and D.exito_v0.all(), "h_inst de los dos estimadores y juez"); ok(not glob.glob("outputs/**/*kappa*", recursive=True) and "kappa" not in o, "sin κ de demostración"); ok(os.listdir("outputs/pilot") == [], "no escribe en outputs/pilot")
C = json.load(open(f"{OUT}/_corrida.json")); ok(C["muestra_sha256"] == E.sha(M) and len(C["lanzamientos"]) == 1 and C["lanzamientos"][0]["versiones"]["gemma_digest"] == E.DIGEST_GEMMA, "identidad y versiones de la corrida")
cero(); h = E.sha(CSV); rc, o = corre(*base); ok(rc == 0 and not N["claude"] and not N["codex"] and not N["gemma"] and E.sha(CSV) == h, "repetir un lote completo no llama a nada y da el mismo CSV")
rc, o = corre(*con(lote=2)); ok(rc == 2 and "no es de este lote" in o and E.sha(CSV) == h, "el CSV de un lote no se pisa con otro"); f4, _ = muestra("m4", 3000); rc, o = corre(*con(muestra=f4, csv="outputs/runs/agentes/z.csv")); ok(rc == 2 and "es de otra corrida" in o and "muestra_sha256" in o, "la carpeta de una muestra no admite otra")
with open(f"{OUT}/_en_curso.lock", "w") as lk: E.fcntl.flock(lk, E.fcntl.LOCK_EX); rc, o = corre(*base); ok(rc == 2 and "ya hay otra corrida" in o, "una sola corrida a la vez")
R.model_meta = lambda r: dict(META) if r == "gemma" else {"cli_version": f"{r} 2.0"}; rc, o = corre(*base); ok(rc == 0 and "AVISO: cambiaron las versiones" in o, "aviso si cambia un CLI")

# ---------- tokens por turno
for m in (H, So):
    u = json.load(open(f"{OUT}/{orden[0]}/{GPT}/run_{m}_r1.json"))["info"]["uso_por_turno"]; ok([(t["input"], t["cache_read"], t["cache_write"], t["cache_write_1h"], t["output"], t["prompt"]) for t in u["turnos"]] == [(1, 0, 90, 90, 3, 91), (1, 10, 10, 10, 1, 21)] and all(t["model"] == m for t in u["turnos"]), f"{m}: un turno por message.id, sin contar dos veces sus bloques")
    ok(u["resumen"] == {"n_turnos": 2, "prompt_max": 91, "prompt_medio": 56.0, "cuadra_prompt": True, "cuadra_output": False}, "resumen: prompt máximo y medio; cuadra con el total y avisa de la salida parcial")
ok(E.uso_por_turno([], {"input_tokens": 1}) == {"turnos": [], "resumen": {"n_turnos": 0, "prompt_max": None, "prompt_medio": None, "cuadra_prompt": None, "cuadra_output": None}}, "sin eventos por turno: None, no se inventa")
x = msg("a", H, 1, 2, 3, 4); del x["message"]["usage"]["cache_read_input_tokens"]; u = E.uso_por_turno([x, {"type": "assistant", "message": {"id": "s", "model": "<synthetic>", "usage": {"input_tokens": 0}}}, {"type": "assistant"}, 3], {"input_tokens": 1}); ok(len(u["turnos"]) == 1 and u["turnos"][0]["cache_read"] is None and u["turnos"][0]["prompt"] is None and u["resumen"]["prompt_medio"] is None and u["resumen"]["cuadra_prompt"] is None, "campo ausente = None; mensajes sintéticos o sin uso fuera")
x = msg("a", H, 1, 2, 3, 4); x["message"]["usage"]["input_tokens"] = "x"; u = E.uso_por_turno([x, x]); ok(u["turnos"] is None and "error" in u, "un uso ilegible no tumba la ejecución")
def agota(cmd, **k): raise subprocess.TimeoutExpired(cmd, 1, output=("\n".join(map(json.dumps, flujo(H))) + '\n{"type": "assi').encode())
R.subprocess.run = agota; v = E.claude_stream(H, "x", TMP, E.HERRAMIENTAS); R.subprocess.run = fake_run; ok(v["timeout"] and v["usage"] is None and E.infra_ok(v) and v["uso_por_turno"]["resumen"]["prompt_max"] == 91 and v["uso_por_turno"]["resumen"]["cuadra_prompt"] is None, "tiempo agotado: guarda los turnos vistos hasta el corte")

# ---------- cortes: por vía y modelo
def lote2(*falla): cero(); FALLA.clear(); FALLA.update(falla); return corre(*con(lote=2, csv="outputs/runs/agentes/lote02.csv"))
rc, o = lote2(H, So); ok(rc == 4 and "CORTE: 3 errores" in o and len(N["claude"]) == 20 and sum(x[0] == So for x in N["claude"]) == 15, f"todas las cuentas agotadas: corta a la tercera pieza de Sonnet; {len(N['claude'])} llamadas (4 piezas x 5 cuentas)")
rc, o = lote2(So); ok(rc == 4 and "claude/claude-sonnet-5-5" in o and len([x for x in N["claude"] if x[0] == So]) == 15, "el éxito de otro modelo no oculta un fallo continuo")
I = json.load(open("outputs/runs/agentes/lote02_infra.json")); ok(not I["completo"] and I["corte"] and I["lote"] == 2 and I["pendientes_infra"], "el corte queda escrito")
rc, o = lote2("gemma"); ok(rc == 4 and "ollama/gemma3:27b" in o and N["gemma"] == 9, "corta si Gemma no responde"); rc, o = lote2("codex"); ok(rc == 4 and "CORTE" in o and "codex/" in o, "corta si Codex no responde")
x = orden[50]; rc, o = lote2(); D = pd.read_csv("outputs/runs/agentes/lote02.csv"); ok(rc == 0 and len(D) == 200 and D.task_id.drop_duplicates().tolist() == orden[50:100] and "INFRA" not in o, "reanudar completa el lote"); ok(D.hinst_min_gemma.notna().all(), "y rellena las estimaciones que faltaban")
z = E.Racha(3); ok(E.Racha(0).pieza(("a", "b"), "noexiste", lambda: {"error": "x"}) == {"error": "x"}, "tope 0: sin corte")
def falla(): raise E.InfraError("x")
open("ya.json", "w").write("{}"); c = 0
for k in range(3):
    z.pieza(("claude", H), "ya.json", lambda: {})        # pieza ya escrita entre fallo y fallo
    try: z.pieza(("claude", H), "no.json", falla)
    except E.Corte: c = k + 1
    except E.InfraError: pass
ok(c == 3, "una pieza ya escrita no reinicia la cuenta"); z.n[("claude", H)] = 2; z.pieza(("claude", H), "nueva.json", lambda: open("nueva.json", "w").write("{}")); ok(z.n[("claude", H)] == 0, "un éxito nuevo la reinicia")
cero(); R.CAPS["claude"] = 700; os.makedirs("outputs/api_raw/ledger"); open("outputs/api_raw/ledger/claude.jsonl", "w").write("{}\n" * 450); FALLA.clear(); r0 = fake_run
def flaco(cmd, **k): return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="error") if cmd[0] == "claude" and len(N["claude"]) % 2 and not N["claude"].append(("x",)) else r0(cmd, **k)
R.subprocess.run = flaco; rc, o = corre(*con(lote=3, csv="outputs/runs/agentes/lote03.csv")); R.subprocess.run = r0; ok(rc == 4 and "CORTE: tope de llamadas" in o and sum(1 for _ in open("outputs/api_raw/ledger/claude.jsonl")) == 700, "con reintentos, nunca pasa del tope"); R.CAPS["claude"] = 3600
# encaje con 04e
E4 = cargar("e04", "04e_agent_runs_table.py"); P = pd.DataFrame([dict(api_id=m, modalidad="standard", tramo="base", entrada=1., salida=5., cache_lectura=.1, cache_escritura_corta=1.25, cache_escritura_larga=2.) for m in (H, So)]); T, pe, Q = E4.aplanar(OUT, S[S.task_id.isin(orden[:100])], P); ok(len(T) == 400 and not pe and Q["hinst_con_una_sola_estimacion"] == 0, "04e lee la carpeta oficial")
# prueba de la cadena: sigue como antes
shutil.copy(M, "data/agent_sample.csv"); E.MUESTRA_ANTERIOR = "data/agent_sample.csv"; cero(); rc, o = corre(2, "--out", "outputs/api_raw/demo", "--csv", "outputs/runs/agentes/demo.csv"); ok(rc == 0 and os.path.exists("outputs/runs/agentes/demo_kappa_demo.csv") and len(pd.read_csv("outputs/runs/agentes/demo.csv")) == 8, "modo de prueba con κ de demostración")

# ---------- 03i: costo fijo (G2-8)
F = cargar("f03", "03i_fixed_cost.py"); os.chdir(f"{TMP}/r"); R2 = F.R; CR, SA = "outputs/api_raw/fijo", "outputs/runs/agentes/costo_fijo.json"; L = []; MODO = {"m": ""}
def fake_vacia(cmd, input=None, capture_output=True, text=True, env=None, cwd=None, timeout=None):
    m = cmd[cmd.index("--model") + 1]; k = sum(x[0] == m for x in L); L.append((m, cmd, input, os.listdir(cwd)))
    if MODO["m"] == "limite": return subprocess.CompletedProcess(cmd, 1, stdout=json.dumps({"type": "result", "is_error": True, "result": "usage limit"}), stderr="")
    u = uso(m, 2 if MODO["m"] == "turnos" else 1, [900, 100, 300][k % 3]); u["total_cost_usd"] = [.09, .01, .03][k % 3]
    if MODO["m"] == "auxiliar": u["modelUsage"]["otro"] = u["modelUsage"][m]
    return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(u), stderr="")
R2.subprocess.run = fake_vacia; i = lambda *x: corre("--crudo", CR, "--salida", SA, *x, mod=F)
rc, o = i(); ok(rc == 0 and not L and "faltan 6 llamadas" in o and not os.path.exists(CR), "03i sin --ejecutar: plan de 6 llamadas y nada más")
MODO["m"] = "limite"; rc, o = i("--ejecutar"); ok(rc == 4 and len(L) == 5 and not os.path.exists(SA) and not glob.glob(f"{CR}/*/*"), "límite: se detiene tras probar las 5 cuentas, sin escribir"); L.clear(); MODO["m"] = ""
rc, o = i("--ejecutar"); J = json.load(open(SA)); ok(rc == 0 and len(L) == 6 and set(J) == set(E4.WI.CONFIGS) and all(v == {"input": 2, "cache_read": 10, "cache_write_corta": 0, "cache_write_larga": 300, "output": 5} for v in J.values()), f"formato de 04e, repetición de costo mediano: {J}")
ag = next(x for x in a if x[0] == H)[2]; va = next(x for x in L if x[0] == H); ok(va[1] == ag and va[2] == F.PROMPT_VACIO and va[3] == [], "mismo comando que el agente, directorio vacío")
T2, _, Q2 = E4.aplanar(OUT, S[S.task_id.isin(orden[:1])], P, J); ok(Q2["neto_disponible"] and T2.costo_neto_1h.notna().all(), "04e acepta el JSON"); rc, o = i("--ejecutar"); ok(rc == 2 and "no se sobrescribe" in o, "no sobrescribe")
L.clear(); SA = "outputs/runs/agentes/costo_fijo_b.json"; rc, o = i("--ejecutar"); ok(rc == 0 and not L and json.load(open(SA)) == J, "reutiliza lo medido")
for modo, t in (("turnos", "no fue una tarea vacía"), ("auxiliar", "modelos usados")): MODO["m"] = modo; CR, SA = f"outputs/api_raw/fijo_{modo}", f"outputs/runs/agentes/{modo}.json"; rc, o = i("--ejecutar"); ok(rc == 2 and t in o and not os.path.exists(SA), f"rechaza: {t}")
CR, SA = OUT, "outputs/runs/agentes/q.json"; ok("salidas de otra corrida" in i()[1], "--crudo no se mezcla con los agentes"); CR = "outputs/api_raw/q"; ok("impar" in i("--reps", 2)[1], "reps impar"); SA = "outputs/pilot/q.json"; ok("no permitida" in i()[1], "--salida protegida")
os.chdir(ROOT); shutil.rmtree(TMP); ok(foto() == antes, "las salidas reales quedan intactas"); print(f"OK: {n} pruebas sin modelos")
