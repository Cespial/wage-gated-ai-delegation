"""Fase 03, tareas 2 y 4. Andamiaje de agentes v0 y PRUEBA DE LA CADENA en pocas tareas (no es la corrida a escala: esa va después del registro en OSF).
Diseño vigente (Fable): G2-1 (κ por clase con h_inst), G2-3 (sin Bash ni web), G2-4 y G2b-5 (éxito = esenciales + accept; sensibilidad accept solo),
G2b-2 (DOS instancias por tarea, una por generador: Sonnet 5.5 por Claude Code y gpt-6.2-sol por Codex; una ejecución por instancia y configuración),
G2b-3 (Gemma num_ctx 16384 para h_inst; si prompt_eval_count + eval_count >= 16.000 se repite con 32768), G2b-4 (prompts/agent/hours_estimator_v2.md:
horas sin asistentes de IA).
Cadena por instancia: (1) generador -> archivos + instrucciones + lista de chequeo, escritos ANTES de ejecutar; (1b) dos estimaciones ciegas de minutos
(h_inst; OpenAI y Gemma; ven archivos, instrucciones y lista, nunca el entregable); (2) agente (Claude Code headless, Haiku 5.5 o Sonnet 5.5, herramientas
de archivo, sin web ni Bash, 30 min) en un directorio aislado; (3) juez OpenAI contra la lista de chequeo.
Errores (G2b bloque C-1, §5 del preregistro): los errores de infraestructura (límite de uso, CLI, respuesta inválida del juez o del estimador) NO escriben
archivo: quedan pendientes y se repiten al reanudar; no cuentan como fallo. Un agente que agota los 30 min o no escribe la entrega es FALLO (se escribe).
Una instancia inválida tras tres intentos con respuesta del modelo se escribe con instance = null y se excluye (se reporta).
fill() (C-2): sustituye los marcadores y las llaves dobles de la plantilla en UNA pasada, así el contenido insertado (p. ej. {"a":{"b":1}}) no se altera.
Uso, prueba de la cadena (pocas tareas):
  .venv/bin/python -I scripts/03e_agent_smoke.py <n_tareas> [modelos separados por coma] [repeticiones] [--muestra CSV] [--out DIR] [--csv RUTA] [--sin-gemma]
  Con --muestra hay que dar --out y --csv; sin --muestra usa la muestra anterior (data/processed/agent_sample.csv).
Uso, modo oficial (decisiones de autor principal, 19 dic 2026, 8:22 AM), por lotes de 50 tareas en el orden fijo de u:
  .venv/bin/python -I scripts/03e_agent_smoke.py --oficial --lote N --muestra CSV --out DIR --csv RUTA
  - las dos configuraciones, una ejecución por instancia (G2b-2) y h_inst de OpenAI y Gemma; no admite n_tareas, modelos, repeticiones ni --sin-gemma;
  - la muestra debe coincidir con el run_manifest_04b.json de su carpeta; --out es una carpeta nueva bajo outputs/api_raw/ o la de esta misma muestra (_corrida.json);
    --csv es un archivo nuevo, uno por lote, o el del mismo lote que se reanuda (su _infra.json lo identifica);
  - Gemma: OLLAMA_URL debe ser local y servir gemma3:27b con el digest del preregistro; se comprueba antes de la primera llamada;
  - corte: CORTE_SEGUIDAS errores de infraestructura seguidos de una misma vía y modelo detienen la corrida; una sola corrida a la vez por --out;
  - no calcula κ (sale solo de 04e y wd_run.py).
  Reanudar = repetir el mismo comando: lo ya escrito no se repite. Salida 0 = lote completo; 4 = quedan pendientes (corte, tope o infraestructura); 2 = rechazo sin llamar a nada.
Salida cruda (gitignored): <DIR>/<task_id>/<generador>/{instance.json, hinst_openai.json, hinst_gemma.json, run_<modelo>_r<k>.json, judge_<modelo>_r<k>.json, ws_<modelo>_r<k>/}
(DIR por defecto outputs/api_raw/agents_g2b). Resumen versionable: --csv (por defecto outputs/pilot/agent_smoke_runs_g2b.csv). Sin API de pago (D15).
Variables de entorno: las de 03c (NP_CLAUDE_ACCOUNTS, OLLAMA_URL, NP_LEDGER_DIR).
"""
import argparse, fcntl, hashlib, importlib.util, json, os, re, shutil, subprocess, sys, time, datetime, urllib.parse, urllib.request
import pandas as pd
spec = importlib.util.spec_from_file_location("rate", "scripts/03c_rate.py"); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
spec2 = importlib.util.spec_from_file_location("cost_model", "analysis/cost_model.py"); CM = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(CM)
PROMPTS = {"instance_generator": "instance_generator_v0", "agent_task": "agent_task_v0", "judge": "judge_v0", "hours_estimator": "hours_estimator_v2"}
GEN, AG, JU, HE = (open(f"prompts/agent/{PROMPTS[n]}.md").read() for n in ("instance_generator", "agent_task", "judge", "hours_estimator"))
PH = {n: hashlib.sha256(open(f"prompts/agent/{f}.md", "rb").read()).hexdigest() for n, f in PROMPTS.items()}
GENERADORES = ("claude-sonnet-5-5", "gpt-6.2-sol")   # G2b-2: una instancia de cada uno por tarea
JUDGE_MODEL = R.RATERS["openai"]["model"]; HINST_MODELS = {"openai": R.RATERS["openai"]["model"], "gemma": R.RATERS["gemma"]["model"]}
AGENT_TIMEOUT_S = 1800   # 30 min: agotarlos es fallo (§5)
NUM_CTX, NUM_CTX_MAX, CTX_LIMITE = 16384, 32768, 16000   # G2b-3
_a = sys.argv[1:]; _opt = lambda k, d: _a[_a.index(k) + 1] if k in _a else d
OUT = os.path.abspath(_opt("--out", "outputs/api_raw/agents_g2b")); CSV = _opt("--csv", "outputs/pilot/agent_smoke_runs_g2b.csv"); WS_ROOT = "/tmp/np_agent_ws"
MCP_EMPTY = json.dumps({"mcpServers": {}})  # aísla al agente de los conectores MCP de la cuenta (inflaban ~400 mil tokens por turno)
LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "too many requests", "quota")
HERRAMIENTAS = "Read,Write,Edit,Glob,Grep"   # andamiaje v0 (G2-3); 03i mide su costo fijo con las mismas
MODELOS = ("claude-haiku-5-5", "claude-sonnet-5-5"); MUESTRA_ANTERIOR = "data/processed/agent_sample.csv"
TAM_LOTE, N_300, CORTE_SEGUIDAS = 50, 300, 3
DIGEST_GEMMA = "6be2e2ba6843b9255820e2de2cbbe75cfdef0294ac7a531572e654d6e0eefe7d"   # prereg §6
VETO_CSV = ("outputs/pilot", "outputs/consensus", "outputs/sdi", "outputs/drafts", "outputs/prompts_local", "outputs/analysis", "data", "docs", "scripts", "analysis", "paper", "prompts")

class InfraError(RuntimeError):
    """Error de infraestructura (límite de uso, CLI, respuesta inválida del juez/estimador): no se escribe archivo y la pieza queda pendiente."""
class Rechazo(Exception):
    """Argumentos o archivos que no permiten la corrida oficial: se detiene antes de llamar a nada."""
class Corte(RuntimeError):
    """Demasiados errores de infraestructura seguidos de una misma vía y modelo."""

class Racha:
    """Errores de infraestructura seguidos por (vía, modelo). Solo un éxito NUEVO de esa misma vía y modelo la pone a cero: ni una pieza ya escrita ni el éxito de otro modelo ocultan un fallo continuo."""
    def __init__(s, tope): s.tope, s.n = tope, {}
    def pieza(s, clave, archivo, fn):
        """Ejecuta una pieza que escribe `archivo`. Si no lo escribe, cuenta como error de infraestructura."""
        if os.path.exists(archivo): return fn()
        try: r = fn()
        except InfraError as ex: s.fallo(clave, ex); raise
        if os.path.exists(archivo): s.n[clave] = 0
        elif not (isinstance(r, dict) and r.get("diferido")): s.fallo(clave, (r or {}).get("error", ""))
        return r
    def fallo(s, clave, motivo):
        s.n[clave] = s.n.get(clave, 0) + 1
        if s.tope and s.n[clave] >= s.tope: raise Corte(f"{s.n[clave]} errores de infraestructura seguidos en {'/'.join(clave)}; último: {str(motivo)[:300]}")

_PAT = re.compile(r"\{\{|\}\}|\{(\w+)\}")
def fill(tpl, **k):
    """Una sola pasada sobre la PLANTILLA: {{ -> {, }} -> }, {clave} -> valor. El texto insertado nunca se vuelve a examinar."""
    def f(m):
        if m.group(0) == "{{": return "{"
        if m.group(0) == "}}": return "}"
        return str(k[m.group(1)]) if m.group(1) in k else m.group(0)
    return _PAT.sub(f, tpl)

def parse_json(txt):
    i, j = (txt or "").find("{"), (txt or "").rfind("}")
    try: return json.loads(txt[i:j + 1])
    except Exception: return None

def dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True); R.write_atomic(path, obj)

def eventos(txt):
    """Eventos del flujo stream-json; ignora las líneas que no son JSON (p. ej. la última, cortada por el tiempo). Acepta bytes o None (TimeoutExpired)."""
    ev = []
    for l in (txt.decode("utf8", "replace") if isinstance(txt, bytes) else txt or "").splitlines():
        try: ev.append(json.loads(l))
        except Exception: pass
    return ev

TOK_TURNO = {"input": "input_tokens", "cache_read": "cache_read_input_tokens", "cache_write": "cache_creation_input_tokens", "output": "output_tokens"}
def uso_por_turno(ev, usage=None):
    """Tokens por turno. Turno = una llamada al modelo (un message.id): el CLI emite un evento 'assistant' por bloque de contenido y repite en cada uno el uso del mensaje, así que
    se agrupa por id (máximo por campo) y no se suma por evento. NO es num_turns, que en las corridas del piloto vale herramientas + 1. prompt = input + cache_read + cache_write.
    La salida por turno puede venir parcial (el evento se emite antes de cerrar el mensaje): el total válido es el de `usage`; cuadra_* compara la suma por turno con ese total
    (None si no hay total, p. ej. tiempo agotado). Un campo que el CLI no trae queda en None. Nunca lanza: un fallo de lectura no puede perder una ejecución ya hecha."""
    try:
        T = {}
        for x in ev:
            m = x.get("message") if isinstance(x, dict) and x.get("type") == "assistant" else None; u = m.get("usage") if isinstance(m, dict) else None
            if not isinstance(u, dict) or not m.get("id") or m.get("model") == "<synthetic>": continue   # <synthetic>: mensaje del propio CLI, sin llamada al modelo
            t = T.setdefault(m["id"], {"id": m["id"], "model": m.get("model"), "subagente": bool(x.get("parent_tool_use_id")), **dict.fromkeys((*TOK_TURNO, "cache_write_5m", "cache_write_1h"))}); c = u.get("cache_creation") or {}
            for k, v in [*((k, u.get(q)) for k, q in TOK_TURNO.items()), ("cache_write_5m", c.get("ephemeral_5m_input_tokens")), ("cache_write_1h", c.get("ephemeral_1h_input_tokens"))]:
                if v is not None: t[k] = max(t[k] or 0, v)
        T = list(T.values()); P = ("input", "cache_read", "cache_write")
        for t in T: t["prompt"] = sum(t[k] for k in P) if all(t[k] is not None for k in P) else None
        pr = [t["prompt"] for t in T]; hay = bool(pr) and None not in pr
        def cuadra(ks):
            if not T or not usage or any(usage.get(TOK_TURNO[k]) is None for k in ks) or any(t[k] is None for t in T for k in ks): return None
            return all(sum(t[k] for t in T) == usage[TOK_TURNO[k]] for k in ks)
        return {"turnos": T, "resumen": {"n_turnos": len(T), "prompt_max": max(pr) if hay else None, "prompt_medio": sum(pr) / len(pr) if hay else None, "cuadra_prompt": cuadra(P), "cuadra_output": cuadra(("output",))}}
    except Exception as ex: return {"turnos": None, "resumen": None, "error": f"{type(ex).__name__}: {ex}"[:300]}

def claude_stream(model, prompt, cwd, tools):
    """Agente en Claude Code. Rota cuentas ante límite o error del CLI. Devuelve info; info['timeout'] = True si agotó los 30 min."""
    e = R.env_clean(); last = None
    for _ in range(len(R.ACCOUNTS)):
        e["CLAUDE_CONFIG_DIR"] = R.ACCOUNTS[R._acc["i"]]; R.ledger_tick("claude", model); t0 = time.time()
        try:
            p = subprocess.run(["claude", "-p", "--model", model, "--output-format", "stream-json", "--verbose", "--tools", tools, "--permission-mode", "acceptEdits",
                                "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config", "--mcp-config", MCP_EMPTY, "--disable-slash-commands"],
                               input=prompt, capture_output=True, text=True, env=e, cwd=cwd, timeout=AGENT_TIMEOUT_S)
        except subprocess.TimeoutExpired as ex:
            return {"account": os.path.basename(R.ACCOUNTS[R._acc["i"]]), "seconds": time.time() - t0, "timeout": True, "is_error": None, "usage": None, "modelUsage": None,
                    "total_cost_usd_lista": None, "tools_used": [], "uso_por_turno": uso_por_turno(eventos(ex.stdout))}   # parcial: hasta el corte
        ev = eventos(p.stdout)
        res = next((x for x in reversed(ev) if isinstance(x, dict) and x.get("type") == "result"), {})
        tools_used = [c.get("name") for x in ev if isinstance(x, dict) and x.get("type") == "assistant" for c in x.get("message", {}).get("content", []) if c.get("type") == "tool_use"]
        last = {"account": os.path.basename(R.ACCOUNTS[R._acc["i"]]), "seconds": time.time() - t0, "timeout": False, "result": res.get("result", ""), "is_error": res.get("is_error"),
                "subtype": res.get("subtype"), "usage": res.get("usage"), "modelUsage": res.get("modelUsage"), "total_cost_usd_lista": res.get("total_cost_usd"),
                "num_turns": res.get("num_turns"), "duration_ms": res.get("duration_ms"), "tools_used": tools_used, "returncode": p.returncode, "stderr_tail": p.stderr[-300:],
                "uso_por_turno": uso_por_turno(ev, res.get("usage"))}
        if res and not res.get("is_error"): return last
        R._acc["i"] = (R._acc["i"] + 1) % len(R.ACCOUNTS)   # límite de uso, error del CLI o resultado ausente: otra cuenta
    return last

def infra_ok(info):
    """True si la ejecución del agente terminó sin error de infraestructura (o agotó el tiempo, que es fallo y no error)."""
    return bool(info) and (info.get("timeout") or (info.get("is_error") is False and info.get("usage") is not None))

def generate(row, gm):
    f = f"{OUT}/{row.task_id}/{gm}/instance.json"
    if os.path.exists(f): return json.load(open(f))
    pr = fill(GEN, occupation_title=row.titulo, task_text=row.texto, minutes_human=int(row.minutos))
    call = R.call_codex if gm.startswith("gpt") else R.call_claude
    txt, info, inst, respuestas = "", {}, None, 0
    for k in range(3):
        try: txt, info = call(gm, pr)
        except R.CapReached: raise
        except Exception as ex: txt, info = "", {"error": str(ex)[:800]}
        if "todas las cuentas de Claude fallaron" in str(info.get("error", "")): break   # ya se probaron todas las cuentas: repetir solo gasta el tope
        if (txt or "").strip(): respuestas += 1
        inst = parse_json(txt)
        if inst and all(x in inst for x in ("files", "instructions", "deliverable", "checklist")) and inst["checklist"]: break
        inst = None
    if inst is None and respuestas < 3:   # algún intento sin respuesta del modelo: infraestructura, no se excluye la instancia
        raise InfraError(f"generador {gm} sin respuesta: {str(info.get('error', ''))[:300]}")
    rec = {"task_id": int(row.task_id), "model": gm, "instancia": gm, "prompt_sha256": PH["instance_generator"], "ts": datetime.datetime.now().isoformat(timespec="seconds"),
           "intentos": k + 1, "raw": txt, "instance": inst, "excluida": inst is None, "info": info}
    dump(f, rec); return rec

def _ctx(inst):
    files = "\n\n".join(f"--- {x['name']} ---\n{x['content']}" for x in inst["files"])
    chk = "\n".join(f"{i}: {c['check']}" for i, c in enumerate(inst["checklist"]))
    return files, chk

def call_gemma_ctx(model, prompt, num_ctx=NUM_CTX):
    """Ollama local (OLLAMA_URL) con contexto ampliado; temperatura 0, semilla fija, sin prompt de sistema."""
    body = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0, "seed": R.SEED, "num_ctx": num_ctx}}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"{R.OLLAMA_URL}/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    return r.get("response", ""), {"cli": "ollama", "ollama_url": R.OLLAMA_URL, "usage": {"prompt_eval_count": r.get("prompt_eval_count"), "eval_count": r.get("eval_count")},
                                    "seconds": time.time() - t0, "options": body["options"]}

def estimate_hinst(row, gm, inst, who):
    """Estimación ciega de minutos humanos de la instancia (G2-1, G2b-4). Si tras tres intentos no hay minutos válidos, NO escribe archivo
    (queda pendiente) y devuelve minutes = None: h_inst usa la otra estimación y se reporta (§5)."""
    f = f"{OUT}/{row.task_id}/{gm}/hinst_{who}.json"
    if os.path.exists(f): return json.load(open(f))
    if who == "gemma" and "--sin-gemma" in _a: return {"minutes": None, "diferido": True}
    files, chk = _ctx(inst)
    pr = fill(HE, occupation_title=row.titulo, instructions=inst["instructions"], deliverable=os.path.basename(inst["deliverable"]), files=files, checklist=chk)
    mins, txt, info, ctx = None, "", {}, NUM_CTX
    for k in range(3):
        try:
            if who == "openai": txt, info = R.call_codex(HINST_MODELS[who], pr)
            else:
                txt, info = call_gemma_ctx(HINST_MODELS[who], pr, ctx); u = info["usage"]
                if ctx == NUM_CTX and (u.get("prompt_eval_count") or 0) + (u.get("eval_count") or 0) >= CTX_LIMITE:   # G2b-3
                    ctx = NUM_CTX_MAX; txt, info = call_gemma_ctx(HINST_MODELS[who], pr, ctx)
        except R.CapReached: raise
        except Exception as ex: txt, info = "", {"error": str(ex)[:600]}
        v = parse_json(txt)
        try: mins = int(v["minutes"]) if v and int(v["minutes"]) >= 1 else None
        except Exception: mins = None
        if mins: break
    if not mins: return {"minutes": None, "pendiente": True, "error": str(info.get("error", ""))[:300]}
    rec = {"task_id": int(row.task_id), "instancia": gm, "estimador": who, "model": HINST_MODELS[who], "prompt_sha256": PH["hours_estimator"], "prompt_version": PROMPTS["hours_estimator"],
           "ts": datetime.datetime.now().isoformat(timespec="seconds"), "intentos": k + 1, "raw": txt, "minutes": mins, "info": info, "ciego_al_entregable": True}
    dump(f, rec); return rec

def run_agent(row, gm, inst, model, rep):
    tag = f"{model}_r{rep}"; d = f"{OUT}/{row.task_id}/{gm}"; f = f"{d}/run_{tag}.json"
    if os.path.exists(f): return json.load(open(f))
    ws = f"{WS_ROOT}/{row.task_id}_{gm}_{tag}"; shutil.rmtree(ws, ignore_errors=True); os.makedirs(ws)
    for x in inst["files"]: open(os.path.join(ws, os.path.basename(x["name"])), "w").write(x["content"])
    pr = fill(AG, occupation_title=row.titulo, instructions=inst["instructions"], deliverable=os.path.basename(inst["deliverable"]))
    info = claude_stream(model, pr, ws, HERRAMIENTAS)
    if not infra_ok(info):   # límite de uso o error del CLI en todas las cuentas: no se guarda nada; queda pendiente
        raise InfraError(f"agente {model}: is_error={info and info.get('is_error')} subtype={info and info.get('subtype')} {str(info and info.get('result'))[:200]}")
    dpath = os.path.join(ws, os.path.basename(inst["deliverable"])); out = open(dpath).read() if os.path.exists(dpath) else None
    shutil.copytree(ws, f"{d}/ws_{tag}", dirs_exist_ok=True)
    rec = {"task_id": int(row.task_id), "instancia": gm, "model": model, "rep": rep, "prompt_sha256": PH["agent_task"], "ts": datetime.datetime.now().isoformat(timespec="seconds"),
           "timeout": bool(info.get("timeout")), "deliverable_written": out is not None, "deliverable_chars": len(out or ""), "info": info}
    dump(f, rec); return rec

def judge(row, gm, inst, run, model, rep):
    tag = f"{model}_r{rep}"; d = f"{OUT}/{row.task_id}/{gm}"; f = f"{d}/judge_{tag}.json"
    if os.path.exists(f): return json.load(open(f))
    ess = [bool(c.get("essential", False)) for c in inst["checklist"]]
    base = {"task_id": int(row.task_id), "instancia": gm, "agent_model": model, "rep": rep, "judge_model": JUDGE_MODEL, "prompt_sha256": PH["judge"],
            "ts": datetime.datetime.now().isoformat(timespec="seconds"), "n_checks": len(ess), "n_essential": sum(ess)}
    if run.get("timeout") or not run.get("deliverable_written"):   # §5: entrega ausente o 30 min agotados = fallo, sin llamar al juez
        rec = {**base, "raw": None, "verdict": None, "sin_juez": "timeout" if run.get("timeout") else "sin_entrega", "success_v0": False, "success_accept": False}
        dump(f, rec); return rec
    content = open(f"{d}/ws_{tag}/{os.path.basename(inst['deliverable'])}").read()
    files, chk = _ctx(inst)
    pr = fill(JU, occupation_title=row.titulo, instructions=inst["instructions"], files=files, deliverable=inst["deliverable"], deliverable_content=content, checklist=chk)
    v, txt, info = None, "", {}
    for k in range(3):
        try: txt, info = R.call_codex(JUDGE_MODEL, pr)
        except R.CapReached: raise
        except Exception as ex: txt, info = "", {"error": str(ex)[:600]}
        v = parse_json(txt)
        if v and isinstance(v.get("checks"), list) and len(v["checks"]) == len(ess) and "accept" in v: break
        v = None
    if v is None: raise InfraError(f"juez sin JSON válido tras 3 intentos: {str(info.get('error', ''))[:300]}")
    rec = {**base, "raw": txt, "verdict": v, "success_v0": CM.exito(v["checks"], ess, v["accept"], "esenciales_accept"),
           "success_accept": CM.exito(v["checks"], ess, v["accept"], "accept"), "info": info}
    dump(f, rec); return rec

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def bajo(p, d): p, d = os.path.realpath(p), os.path.realpath(d); return p == d or p.startswith(d + os.sep)
def leer(p): return json.load(open(p)) if os.path.exists(p) else None

def leer_muestra(ruta, oficial):
    """Las 300 tareas en el orden fijo de u. Oficial: el archivo es el que registra el run_manifest_04b.json de su carpeta."""
    S = pd.read_csv(ruta); falta = {"task_id", "titulo", "texto", "nivel", "share", "minutos", "clase", "u", "en_300"} - set(S.columns)
    if falta: raise Rechazo(f"muestra sin columnas {sorted(falta)}")
    if oficial:
        M = leer(os.path.join(os.path.dirname(os.path.abspath(ruta)), "run_manifest_04b.json"))
        if M is None: raise Rechazo("la muestra no tiene run_manifest_04b.json en su carpeta: no es una corrida de 04b")
        if M.get("modo_prueba") or "PRUEBA_NO_ES_RESULTADO" in S: raise Rechazo("muestra de prueba en modo oficial")
        if (M.get("salidas_sha256") or {}).get(os.path.basename(ruta)) != sha(ruta): raise Rechazo("la muestra no coincide con el hash de su run_manifest_04b.json")
    S = S[S.en_300.astype(bool)].sort_values(["u", "task_id"])
    if oficial and (len(S) != N_300 or not S.task_id.is_unique): raise Rechazo(f"la muestra tiene {len(S)} tareas en_300, se esperaban {N_300} distintas")
    return S

def lote(S, n, tam=TAM_LOTE):
    """Lote n (desde 1) de `tam` tareas seguidas en el orden de S."""
    total = -(-len(S) // tam)
    if not 1 <= n <= total: raise Rechazo(f"--lote debe estar entre 1 y {total}")
    return S.iloc[(n - 1) * tam:n * tam]

def comprobar_gemma():
    """Ollama local con el digest del preregistro (GET /api/tags y /api/version; no llama al modelo)."""
    if urllib.parse.urlparse(R.OLLAMA_URL).hostname not in ("127.0.0.1", "localhost", "::1"): raise Rechazo(f"OLLAMA_URL={R.OLLAMA_URL}: Gemma corre en local (decisión del 19 dic 2026)")
    try: m = R.model_meta("gemma")
    except Exception as ex: raise Rechazo(f"Gemma no disponible en OLLAMA_URL={R.OLLAMA_URL}: {type(ex).__name__}: {ex}")
    if m["digest"] != DIGEST_GEMMA: raise Rechazo(f"digest de Gemma {m['digest']}, se esperaba {DIGEST_GEMMA}")
    return m

def infra_de(csv): return os.path.splitext(csv)[0] + "_infra.json"
def comprobar_rutas(out, csv, idc, n):
    """Oficial: --out nueva, o la de esta misma corrida; --csv nuevo, o el del mismo lote. idc: identidad de la corrida (muestra, prompts, modelos)."""
    if not bajo(out, "outputs/api_raw") or os.path.realpath(out) == os.path.realpath("outputs/api_raw") or bajo(out, R.LEDGER_DIR) or bajo(out, "outputs/api_raw/ratings"): raise Rechazo(f"--out debe ser una subcarpeta propia de outputs/api_raw: {out}")
    if os.path.isdir(out) and set(os.listdir(out)) - {"_en_curso.lock"}:
        C = leer(f"{out}/_corrida.json")
        if C is None: raise Rechazo(f"{out} ya existe y no es de una corrida oficial: use una carpeta nueva")
        mal = sorted(k for k in idc if C.get(k) != idc[k])
        if mal: raise Rechazo(f"{out} es de otra corrida; difieren {mal}")
    if not csv.endswith(".csv"): raise Rechazo("--csv debe terminar en .csv")
    if not bajo(csv, ".") or any(bajo(csv, v) for v in VETO_CSV): raise Rechazo(f"--csv en carpeta protegida o fuera del repositorio: {csv}")
    I = leer(infra_de(csv))
    if (os.path.lexists(csv) or I is not None) and (I is None or (I.get("lote"), I.get("out"), I.get("muestra_sha256")) != (n, os.path.relpath(out), idc["muestra_sha256"])): raise Rechazo(f"{csv} ya existe y no es de este lote: use una ruta nueva")

def llamadas_claude(S, models, reps):
    """Llamadas de Claude Code que faltan para S, sin reintentos: instancias de Sonnet y ejecuciones de agentes sin archivo."""
    falta = lambda *p: not os.path.exists(os.path.join(OUT, *p)); n = 0
    for t in S.task_id:
        n += sum(falta(str(t), g, "instance.json") for g in GENERADORES if g.startswith("claude"))
        n += sum(falta(str(t), g, f"run_{m}_r{r}.json") for g in GENERADORES if not (leer(f"{OUT}/{t}/{g}/instance.json") or {}).get("excluida") for m in models for r in range(1, reps + 1))
    return n

def correr(S, models, reps, tope=0):
    """Recorre las tareas de S. Devuelve (filas, pendientes de infraestructura, motivo del corte o None). tope: errores seguidos que detienen la corrida (0 = sin corte)."""
    rows, infra, Z = [], [], Racha(tope); via = lambda m: ("codex" if m.startswith("gpt") else "claude", m)
    try:
        for _, row in S.iterrows():
            for gm in GENERADORES:
                d = f"{OUT}/{row.task_id}/{gm}"; pend = lambda **k: (infra.append({"task_id": int(row.task_id), "instancia": gm, **k}), print("INFRA", infra[-1], flush=True))
                try:
                    g = Z.pieza(via(gm), f"{d}/instance.json", lambda: generate(row, gm)); inst = g["instance"]
                    if not inst: rows.append({"task_id": row.task_id, "clase": row.clase, "instancia": gm, "error": "instancia inválida (excluida)"}); continue
                except InfraError as ex: pend(paso="instancia", error=str(ex)); continue
                h = {}
                for w in ("openai", "gemma"):
                    h[w] = {"minutes": None}; h[w] = Z.pieza(("codex" if w == "openai" else "ollama", HINST_MODELS[w]), f"{d}/hinst_{w}.json", lambda: estimate_hinst(row, gm, inst, w))
                    if not h[w]["minutes"] and not h[w].get("diferido"): pend(paso=f"h_inst {w}", error=h[w].get("error", ""))
                ho, hg = h["openai"], h["gemma"]; hi = float(CM.h_inst([ho["minutes"] or 0], [hg["minutes"] or 0])[0])
                for m in models:
                    for r in range(1, reps + 1):
                        try:
                            a = Z.pieza(via(m), f"{d}/run_{m}_r{r}.json", lambda: run_agent(row, gm, inst, m, r)); j = Z.pieza(via(JUDGE_MODEL), f"{d}/judge_{m}_r{r}.json", lambda: judge(row, gm, inst, a, m, r))
                        except InfraError as ex: pend(modelo=m, rep=r, error=str(ex)); continue
                        i = a["info"] or {}; mu = (i.get("modelUsage") or {}); u = i.get("usage") or {}
                        rows.append({"task_id": row.task_id, "clase": row.clase, "nivel": row.nivel, "minutos": row.minutos, "share": row.share, "instancia": gm,
                                     "hinst_min_openai": ho["minutes"], "hinst_min_gemma": hg["minutes"], "h_inst_horas": round(hi, 4), "modelo": m, "rep": r,
                                     "input": u.get("input_tokens"), "cache_write": u.get("cache_creation_input_tokens"), "cache_read": u.get("cache_read_input_tokens"),
                                     "output": u.get("output_tokens"), "modelos_usados": ";".join(mu), "costo_lista_cli_usd": i.get("total_cost_usd_lista"),
                                     "turnos": i.get("num_turns"), "herramientas": len(i.get("tools_used") or []), "segundos": round(i.get("seconds") or 0, 1), "timeout": a.get("timeout", False),
                                     "entregable": a["deliverable_written"], "exito_v0": j["success_v0"], "exito_accept": j["success_accept"], "n_checks": j["n_checks"],
                                     "juez_ok": j["verdict"] is not None, "gen_segundos": round((g.get("info") or {}).get("seconds") or 0, 1),
                                     "juez_segundos": round((j.get("info") or {}).get("seconds") or 0, 1)})
                        print(rows[-1], flush=True)
    except R.CapReached as ex: return rows, infra, f"tope de llamadas alcanzado: {ex}"
    except Corte as ex: return rows, infra, str(ex)
    return rows, infra, None

def oficial(a):
    """Corrida oficial de un lote. Todo lo que puede rechazarse se comprueba antes de la primera llamada."""
    global OUT, CSV
    if a.n_tareas is not None or a.sin_gemma: raise Rechazo("--oficial no admite n_tareas, modelos, repeticiones ni --sin-gemma")
    falta = [f"--{k}" for k in ("muestra", "out", "csv", "lote") if getattr(a, k) is None]
    if falta: raise Rechazo(f"--oficial exige {falta}")
    if JUDGE_MODEL != GENERADORES[1]: raise Rechazo(f"RATER_OPENAI_MODEL={JUDGE_MODEL}: el preregistro fija {GENERADORES[1]}")
    OUT, CSV = os.path.abspath(a.out), os.path.abspath(a.csv); S = leer_muestra(a.muestra, True); L = lote(S, a.lote)
    idc = {"muestra_sha256": sha(a.muestra), "prompts_sha256": PH, "modelos": list(MODELOS), "generadores": list(GENERADORES), "juez": JUDGE_MODEL, "hinst": HINST_MODELS, "herramientas": HERRAMIENTAS}
    comprobar_rutas(OUT, CSV, idc, a.lote); gm = comprobar_gemma(); os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.dirname(CSV), exist_ok=True)
    with open(f"{OUT}/_en_curso.lock", "w") as lk:
        try: fcntl.flock(lk, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: raise Rechazo(f"ya hay otra corrida en {a.out}")
        ver = {"claude": R.model_meta("sonnet")["cli_version"], "codex": R.model_meta("openai")["cli_version"], "ollama": gm["ollama_version"], "gemma_digest": gm["digest"]}; f = f"{OUT}/_corrida.json"; C = leer(f) or idc | {"muestra": a.muestra, "lanzamientos": []}
        previas = [x["versiones"] for x in C["lanzamientos"]]
        if previas and previas[-1] != ver: print(f"AVISO: cambiaron las versiones desde el lanzamiento anterior: {previas[-1]} -> {ver}", flush=True)
        libro = f"{R.LEDGER_DIR}/claude.jsonl"; usadas = sum(1 for _ in open(libro)) if os.path.exists(libro) else 0; pl, pt = llamadas_claude(L, MODELOS, 1), llamadas_claude(S, MODELOS, 1); margen = R.CAPS["claude"] - usadas - pt
        print(f"Lote {a.lote}: {len(L)} tareas. Claude Code: {usadas} de {R.CAPS['claude']} llamadas usadas; faltan {pl} en este lote y {pt} en las {len(S)} tareas, sin reintentos; margen {margen}", flush=True)
        if usadas + pl > R.CAPS["claude"]: raise Rechazo("el lote no cabe en el tope de Claude Code (D19)")
        C["lanzamientos"].append({"lote": a.lote, "ts": datetime.datetime.now().isoformat(timespec="seconds"), "versiones": ver, "script_sha256": sha(os.path.abspath(__file__)), "claude_usadas": usadas}); dump(f, C)
        rows, infra, corte = correr(L, MODELOS, 1, CORTE_SEGUIDAS); D = pd.DataFrame(rows); esp = len(L) * len(GENERADORES); faltan = llamadas_claude(L, MODELOS, 1)
        dump(infra_de(CSV), {"lote": a.lote, "out": os.path.relpath(OUT), "muestra_sha256": idc["muestra_sha256"], "completo": not (infra or corte), "corte": corte, "pendientes_infra": infra, "n_filas": len(D), "instancias_esperadas": esp, "llamadas_claude_pendientes": faltan})
        tmp = f"{CSV}.tmp"; D.to_csv(tmp, index=False); os.replace(tmp, CSV)
    if corte: print("CORTE:", corte, flush=True)
    print(f"Lote {a.lote}: {'COMPLETO' if not (infra or corte) else 'INCOMPLETO, repita el mismo comando para reanudar'}; {len(D)} filas, {len(infra)} pendientes de infraestructura", flush=True)
    return 4 if infra or corte else 0

def prueba(a):
    """Prueba de la cadena: las primeras n tareas. Calcula una κ de demostración."""
    global OUT, CSV
    if a.lote is not None: raise Rechazo("--lote solo vale con --oficial")
    if a.n_tareas is None: raise Rechazo("falta <n_tareas>")
    if a.muestra and not (a.out and a.csv): raise Rechazo("--muestra exige --out y --csv, para no pisar las salidas de la muestra anterior")
    if a.out: OUT = os.path.abspath(a.out)
    if a.csv: CSV = a.csv
    S = leer_muestra(a.muestra or MUESTRA_ANTERIOR, False).head(a.n_tareas); os.makedirs(OUT, exist_ok=True)
    rows, infra, corte = correr(S, a.modelos.split(","), a.repeticiones, CORTE_SEGUIDAS)
    if corte: print("CORTE:", corte, flush=True)
    D = pd.DataFrame(rows); D.to_csv(CSV, index=False)
    json.dump({"pendientes_infra": infra, "n_filas": len(D)}, open(CSV.replace(".csv", "_infra.json"), "w"), ensure_ascii=False, indent=1)
    ok = D.dropna(subset=["costo_lista_cli_usd", "h_inst_horas"]) if len(D) and "costo_lista_cli_usd" in D else D
    if len(ok):   # prueba de la cadena (pocas tareas no estiman nada): κ por clase y configuración con el costo de lista medido por el CLI
        kc = CM.kappa_clase(ok.rename(columns={"modelo": "config", "costo_lista_cli_usd": "costo", "exito_v0": "exito", "h_inst_horas": "h_inst"}))
        kc.to_csv(CSV.replace(".csv", "_kappa_demo.csv"), index=False); print(kc.to_string()); print(CM.elegir_config(kc).to_string())
    return 0

def main(argv=None):
    p = argparse.ArgumentParser(description="Agentes v0: prueba de la cadena o lote oficial", allow_abbrev=False)
    p.add_argument("n_tareas", nargs="?", type=int); p.add_argument("modelos", nargs="?", default=",".join(MODELOS)); p.add_argument("repeticiones", nargs="?", type=int, default=1)
    p.add_argument("--oficial", action="store_true"); p.add_argument("--lote", type=int); p.add_argument("--sin-gemma", action="store_true")
    for k in ("muestra", "out", "csv"): p.add_argument(f"--{k}")
    a = p.parse_args(argv)
    try: return oficial(a) if a.oficial else prueba(a)
    except Rechazo as ex: print(f"RECHAZADO: {ex}", file=sys.stderr); return 2

if __name__ == "__main__":
    sys.exit(main())
