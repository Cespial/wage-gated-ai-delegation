"""Fase 03, tarea 5. Recalificación multiproveedor con la rúbrica v1 congelada (D11, N2 de G1, D17). Sin API de pago:
  sonnet -> Claude Code headless (suscripción, rota cuentas); openai -> Codex CLI (suscripción ChatGPT); gemma, qwen -> Ollama local.
Uso: .venv/bin/python -I scripts/03c_rate.py <calificador> <archivo_task_ids> [--max N] [--retest] [--jobs N] [--out DIR]
  calificador: sonnet | openai | gemma | qwen   (IDs exactos en RATERS; los definitivos se fijan en G2)
Salida cruda (gitignored): outputs/api_raw/ratings/<calificador>[_retest]/<task_id>.json con prompt_sha256, respuesta cruda, JSON validado,
  modelo exacto, versión del CLI/digest, fecha, parámetros, tokens, segundos, reintentos. Reanudable: salta las tareas ya hechas.
Reglas D11: rúbrica literal (hash verificado), sin prompt de sistema propio, temperatura 0 donde se puede fijar, JSON validado, <= 2 reintentos.
G2b (bloque C, 15 dic 2026): (3) call_codex lee también los eventos de error del JSON de stdout y falla si no hay texto del modelo, así un límite de uso
nunca deja escrita una tarea inválida; (4) corte automático tras 3 tareas seguidas cortadas por límite, y cada intento de llamada se anota en un
registro de llamadas (NP_LEDGER_DIR) que se compara con los topes de D19 (Codex 24.600, Claude Code 3.600) antes de cada llamada.
Variables de entorno: NP_CLAUDE_ACCOUNTS (directorios de configuración de Claude Code separados por ':', por defecto ~/.claude),
OLLAMA_URL (por defecto http://localhost:11434), NP_LEDGER_DIR (por defecto outputs/api_raw/ledger).
"""
import hashlib, json, os, subprocess, sys, time, datetime, urllib.request, tempfile, threading
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
RUB = "data/raw/adi/rubrica_v1.md"; RUB_SHA = "bcd076fb705f0f363f4a7eb2c2a403f16653f22f898eeb7d83bada74a0ea0e46"
raw = open(RUB, "rb").read(); assert hashlib.sha256(raw).hexdigest() == RUB_SHA, "la rúbrica no coincide con el hash congelado"
TEMPLATE = raw.decode("utf-8")
SEED = 20261214
RATERS = {
    "sonnet": {"via": "claude", "model": "claude-sonnet-5-5"},
    "openai": {"via": "codex", "model": os.environ.get("RATER_OPENAI_MODEL", "gpt-6.2-sol")},   # provisional para el piloto (PENDIENTE Fable G2)
    "gemma": {"via": "ollama", "model": "gemma3:27b"},
    "qwen": {"via": "ollama", "model": "qwen3:14b"},
}
ACCOUNTS = [os.path.expanduser(p) for p in os.environ.get("NP_CLAUDE_ACCOUNTS", "~/.claude").split(":") if p]   # cuentas de suscripción, fuera del código
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
LEDGER_DIR = os.environ.get("NP_LEDGER_DIR", "outputs/api_raw/ledger")
CAPS = {"codex": 24600, "claude": 3600}   # D19: topes de llamadas (todos los intentos cuentan, G2b bloque C-4)

class CapReached(RuntimeError):
    """Se alcanzó el tope de llamadas de D19 para una vía: no se lanza ninguna llamada más."""

_ledger_lock = threading.Lock(); _ledger_n = {}
def ledger_tick(via, model):
    """Anota un intento de llamada (antes de lanzarla) y comprueba el tope. El conteo persiste en <NP_LEDGER_DIR>/<via>.jsonl entre corridas."""
    with _ledger_lock:
        os.makedirs(LEDGER_DIR, exist_ok=True); f = f"{LEDGER_DIR}/{via}.jsonl"
        if via not in _ledger_n: _ledger_n[via] = sum(1 for _ in open(f)) if os.path.exists(f) else 0
        if _ledger_n[via] >= CAPS[via]: raise CapReached(f"tope de {via} alcanzado: {_ledger_n[via]} >= {CAPS[via]}")
        _ledger_n[via] += 1
        with open(f, "a") as fh: fh.write(json.dumps({"ts": datetime.datetime.now().isoformat(timespec="seconds"), "model": model, "n": _ledger_n[via]}) + "\n")
KEYS = {"level": int, "share_delegable": int, "minutes_human": int, "barrier_physical": bool, "barrier_accountability": bool,
        "barrier_trust": bool, "barrier_access": bool, "confidence": str}

def prompt_for(row):
    return TEMPLATE.replace("{occupation_title}", str(row.titulo)).replace("{task_text}", str(row.texto)).replace("{{", "{").replace("}}", "}")

def validate(text):
    s = text.strip()
    if s.startswith("```"): s = s.strip("`").split("\n", 1)[1] if "\n" in s else s
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j < 0: return None
    try: d = json.loads(s[i:j + 1])
    except Exception: return None
    if set(KEYS) - set(d): return None
    try:
        if d["level"] not in (0, 1, 2, 3) or not 0 <= int(d["share_delegable"]) <= 100 or int(d["minutes_human"]) < 0: return None
        if d["confidence"] not in ("LOW", "MEDIUM", "HIGH") or any(not isinstance(d[k], bool) for k in KEYS if KEYS[k] is bool): return None
    except Exception: return None
    return {k: d[k] for k in KEYS}

def env_clean():
    e = dict(os.environ)
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY"): e.pop(k, None)
    return e

_acc = {"i": 0}
def call_claude(model, prompt):
    e = env_clean(); vio_limite = False
    for _ in range(len(ACCOUNTS)):
        e["CLAUDE_CONFIG_DIR"] = ACCOUNTS[_acc["i"]]
        ledger_tick("claude", model); t0 = time.time()
        p = subprocess.run(["claude", "-p", "--model", model, "--output-format", "json", "--tools", "", "--no-session-persistence",
                            "--setting-sources", ""], input=prompt, capture_output=True, text=True, env=e, cwd="/tmp", timeout=600)
        dt = time.time() - t0
        try: j = json.loads(p.stdout)
        except Exception: j = {"raw_stdout": p.stdout[-2000:], "stderr": p.stderr[-2000:]}
        txt = j.get("result", "") if isinstance(j, dict) else ""
        lim = any(k in (txt + p.stderr).lower() for k in ("usage limit", "rate limit", "limit reached"))
        if p.returncode != 0 or lim and not validate(txt):
            vio_limite = vio_limite or lim; _acc["i"] = (_acc["i"] + 1) % len(ACCOUNTS); continue
        u = j.get("usage", {})
        return txt, {"account": os.path.basename(ACCOUNTS[_acc["i"]]), "cli": "claude-code", "usage": u, "modelUsage": j.get("modelUsage"),
                     "total_cost_usd_lista": j.get("total_cost_usd"), "duration_ms": j.get("duration_ms"), "seconds": dt}
    raise RuntimeError("todas las cuentas de Claude fallaron" + (" (usage limit)" if vio_limite else ""))

def call_codex(model, prompt):
    """Una llamada a Codex CLI. Devuelve (texto, info) solo si el modelo devolvió texto; si no, lanza RuntimeError con stderr y los eventos de
    error del JSON de stdout (un límite de uso puede llegar por cualquiera de los dos), para que is_limit() lo detecte."""
    ledger_tick("codex", model); t0 = time.time()
    p = subprocess.run(["codex", "exec", "--ignore-user-config", "--ignore-rules", "--ephemeral", "--skip-git-repo-check", "-s", "read-only",
                        "-m", model, "--json", "-"], input=prompt, capture_output=True, text=True, env=env_clean(), cwd="/tmp", timeout=900)
    dt = time.time() - t0; txt, usage, ev, errs = "", {}, [], []
    for line in p.stdout.splitlines():
        try: o = json.loads(line)
        except Exception: continue
        if not isinstance(o, dict): continue
        typ = o.get("type") or (o.get("msg") or {}).get("type"); ev.append(typ)
        it = o.get("item") or {}
        if it.get("type") in ("agent_message", "assistant_message") and it.get("text"): txt = it["text"]
        if typ == "turn.completed": usage = o.get("usage", {})
        if it.get("type") == "error" or any(k in typ_str(typ) for k in ("error", "failed")):
            errs.append(json.dumps(o, ensure_ascii=False)[:400])
    if not txt: raise RuntimeError("codex sin texto del modelo (rc=%s): %s | eventos de error: %s" % (p.returncode, p.stderr[-600:], " ; ".join(errs)[-800:]))
    return txt, {"cli": "codex", "usage": usage, "events": ev[-12:], "error_events": errs[-3:], "seconds": dt, "stderr_tail": p.stderr[-400:]}

def typ_str(t): return str(t or "").lower()

def call_ollama(model, prompt):
    body = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0, "seed": SEED}}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"{OLLAMA_URL}/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    return r.get("response", ""), {"cli": "ollama", "usage": {"prompt_eval_count": r.get("prompt_eval_count"), "eval_count": r.get("eval_count")},
                                    "thinking_chars": len(r.get("thinking") or ""), "total_duration_s": (r.get("total_duration") or 0) / 1e9, "seconds": time.time() - t0, "options": body["options"]}

def model_meta(rater):
    c = RATERS[rater]
    if c["via"] == "ollama":
        tags = json.load(urllib.request.urlopen(f"{OLLAMA_URL}/api/tags"))["models"]
        m = next(x for x in tags if x["name"] == c["model"]); v = json.load(urllib.request.urlopen(f"{OLLAMA_URL}/api/version"))["version"]
        return {"digest": m["digest"], "details": m["details"], "ollama_version": v, "ollama_url": OLLAMA_URL}
    if c["via"] == "codex": return {"cli_version": subprocess.run(["codex", "--version"], capture_output=True, text=True).stdout.strip()}
    return {"cli_version": subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()}

LIMIT_WORDS = ("usage limit", "rate limit", "limit reached", "too many requests", "429", "quota")
_print_lock = threading.Lock()

def is_limit(info):
    s = (str(info.get("error", "")) + str(info.get("stderr_tail", ""))).lower()
    return any(k in s for k in LIMIT_WORDS)

def write_atomic(path, obj):
    """Escritura atómica: archivo temporal en el mismo directorio + os.replace. Un proceso cortado nunca deja un JSON a medias."""
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w") as fh: json.dump(obj, fh, ensure_ascii=False)
    os.replace(tmp, path)

CORTE_SEGUIDAS = 3   # G2b bloque C-4: tras 3 tareas seguidas cortadas por límite, la corrida para y deja el resto pendiente
_corte = {"seguidas": 0, "stop": threading.Event(), "motivo": None}

def _registrar_fin(limit_pendiente, motivo=None):
    with _print_lock:
        _corte["seguidas"] = _corte["seguidas"] + 1 if limit_pendiente else 0
        if motivo: _corte["motivo"] = motivo; _corte["stop"].set()
        elif _corte["seguidas"] >= CORTE_SEGUIDAS:
            _corte["motivo"] = f"{CORTE_SEGUIDAS} tareas seguidas con límite de uso"; _corte["stop"].set()

def rate_one(tid, T, rater, c, meta, fn, out):
    """Califica una tarea. Devuelve un resumen para el registro de la corrida. Solo escribe el archivo de la tarea si el modelo devolvió texto
    (válido o no) en el último intento; si no hubo texto (límite de uso, CLI caído, tiempo agotado), NO lo escribe: queda pendiente para la
    reanudación y el evento va a _limits.jsonl (límite) o _errors.jsonl (otro). Si la corrida ya se cortó, no llama al modelo."""
    f = f"{out}/{tid}.json"
    if os.path.exists(f): return {"task_id": tid, "skipped": True}
    if _corte["stop"].is_set(): return {"task_id": tid, "pendiente": True, "corte": True}
    pr = prompt_for(T.loc[tid].rename(None).to_frame().T.assign(task_id=tid).iloc[0])
    t0 = time.time(); tries, rec, limits = 0, None, 0
    while tries <= 2:
        try:
            txt, info = fn(c["model"], pr); v = validate(txt)
        except CapReached as ex:
            _registrar_fin(False, str(ex)); return {"task_id": tid, "pendiente": True, "corte": True, "error": str(ex)}
        except Exception as ex:
            txt, info, v = "", {"error": str(ex)[:1200]}, None
        if is_limit(info): limits += 1
        rec = {"task_id": tid, "rater": rater, "model": c["model"], "via": c["via"], "meta": meta, "prompt_sha256": hashlib.sha256(pr.encode()).hexdigest(),
               "rubrica_sha256": RUB_SHA, "ts": datetime.datetime.now().isoformat(timespec="seconds"), "intento": tries, "raw": txt, "parsed": v, "info": info}
        if v: break
        tries += 1
        if is_limit(info): time.sleep(30 * tries)   # espera corta ante límite de uso antes de reintentar
    wall = time.time() - t0
    if rec["parsed"] is None and not (rec["raw"] or "").strip():
        es_lim = limits > 0
        with _print_lock, open(f"{out}/{'_limits' if es_lim else '_errors'}.jsonl", "a") as fh:
            fh.write(json.dumps({"task_id": tid, "ts": rec["ts"], "intentos": tries, "n_limits": limits, "info": rec["info"]}, ensure_ascii=False) + "\n")
        _registrar_fin(es_lim)
        return {"task_id": tid, "ok": False, "pendiente": True, "limit": es_lim, "n_limits": limits, "wall_s": wall, "intentos": tries}
    rec["wall_s"] = wall; write_atomic(f, rec); _registrar_fin(False)
    with _print_lock: print(tid, rec["parsed"] and rec["parsed"]["level"], round(rec["info"].get("seconds", 0), 1), flush=True)
    return {"task_id": tid, "ok": rec["parsed"] is not None, "limit": limits > 0, "n_limits": limits, "wall_s": wall, "intentos": tries + (rec["parsed"] is not None),
            "call_s": rec["info"].get("seconds"), "error": rec["info"].get("error")}

def main():
    """Opciones: --max N (primeras N tareas), --retest, --jobs N (procesos en paralelo; por defecto 1), --out DIR (directorio de salida; por defecto
    outputs/api_raw/ratings/<calificador>[_retest]). Reanudable: las tareas con archivo final se saltan; cada archivo se escribe de forma atómica.
    Al final añade una línea a <out>/_runs.jsonl con jobs, tiempo de pared, tareas hechas, errores y eventos de límite."""
    rater, ids_file = sys.argv[1], sys.argv[2]
    arg = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    mx = int(arg("--max")) if arg("--max") else None
    jobs = int(arg("--jobs", 1))
    tag = rater + ("_retest" if "--retest" in sys.argv else "")
    ids = [int(x) for x in open(ids_file).read().split()][:mx]
    T = pd.read_csv("data/raw/adi/release_v2026.1/adi_tarea.csv", usecols=["task_id", "titulo", "texto"]).set_index("task_id")
    out = arg("--out", f"outputs/api_raw/ratings/{tag}"); os.makedirs(out, exist_ok=True)
    c = RATERS[rater]; meta = model_meta(rater); fn = {"claude": call_claude, "codex": call_codex, "ollama": call_ollama}[c["via"]]
    t0 = time.time(); ts0 = datetime.datetime.now().isoformat(timespec="seconds")
    if jobs <= 1:
        res = [rate_one(tid, T, rater, c, meta, fn, out) for tid in ids]
    else:   # hilos: cada uno lanza su propio subproceso (codex/claude) o solicitud (ollama), así que hay `jobs` procesos del CLI a la vez
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            res = list(ex.map(lambda tid: rate_one(tid, T, rater, c, meta, fn, out), ids))
    wall = time.time() - t0; hechas = [r for r in res if not r.get("skipped") and not r.get("corte")]
    run = {"ts_inicio": ts0, "rater": rater, "model": c["model"], "ids_file": ids_file, "jobs": jobs, "n_ids": len(ids), "hechas": len(hechas),
           "ok": sum(bool(r.get("ok")) for r in hechas), "fallidas": sum(not r.get("ok") for r in hechas), "con_limite": sum(bool(r.get("limit")) for r in hechas),
           "reintentos": sum(max(0, (r.get("intentos") or 1) - 1) for r in hechas), "pared_s": round(wall, 1),
           "s_por_tarea_pared": round(wall / len(hechas), 2) if hechas else None, "pendientes": sum(bool(r.get("pendiente")) for r in res),
           "cortada": _corte["stop"].is_set(), "motivo_corte": _corte["motivo"], "json_valido_pct": round(100 * sum(bool(r.get("ok")) for r in hechas) / len(hechas), 2) if hechas else None,
           "meta": meta}
    with open(f"{out}/_runs.jsonl", "a") as fh: fh.write(json.dumps(run, ensure_ascii=False) + "\n")
    print("hechas", len(hechas), json.dumps({k: v for k, v in run.items() if k != "meta"}, ensure_ascii=False))

if __name__ == "__main__":
    main()
