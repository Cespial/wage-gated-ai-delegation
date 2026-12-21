"""Fase 04. Consenso del panel de 3 calificadores (Sonnet 5.5, gpt-6.2-sol, Gemma 3 27B) y estadísticos de acuerdo (docs/prereg.md §6).
Plan: outputs/runs/prep_consensus/04_plan_fable.md §1. No usa salarios, países, sexo ni informalidad y no calcula ningún estimador de H1-H4.
Uso: .venv/bin/python -I scripts/04a_consensus.py --out-dir DIR [opciones]      (--help las lista)
Orden: validar todo -> si algo falla, salida 2 con validation_report.json y SIN consenso ni estadísticos -> consenso -> acuerdo -> manifiesto (al final).
Salidas en --out-dir: validation_report.json, consensus_3raters.parquet, ratings_long.parquet, agreement.csv, Do_by_panel.csv, run_manifest.json.
--modo-prueba: <= 200 tareas, solo bajo outputs/runs/prep_consensus/, sufijo _PRUEBA y marca PRUEBA_NO_ES_RESULTADO en cada salida.
Decisiones pendientes: el código NO elige.
  P04-1 paneles de 2: --regla-par (nivel) y --regla-par-continuas (share y minutos) van juntas; sin ellas no se calcula ningún panel de 2.
  P04-2 criterio de D_o: se emiten todas las variantes; ninguna se marca como "la" del preregistro.
  P04-3 calificación inválida: --faltantes detener (guarda por defecto, no una decisión) | sin_consenso | disponibles (exige P04-1).
        Un ARCHIVO ausente siempre detiene fuera de --modo-prueba, sea cual sea --faltantes.
D_o = Σ w·1[nivel >= 2]·share/100 / Σ w, sobre las tareas con consenso (igual a Σ w·d cuando no falta ninguna, porque Σ w = 1 por ISCO-4).
Bootstrap: tareas remuestreadas con reemplazo. kappa y alfa dependen solo del conteo de patrones de respuesta, así que se extrae ese conteo de una
multinomial (equivalente exacto). Es el IC de los estadísticos de acuerdo, no el bootstrap anidado de 4 capas del preregistro.
"""
import argparse, datetime, gzip, hashlib, itertools, json, os, subprocess, sys, tempfile
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUB_SHA = "bcd076fb705f0f363f4a7eb2c2a403f16653f22f898eeb7d83bada74a0ea0e46"
GEMMA_DIGEST = "6be2e2ba6843b9255820e2de2cbbe75cfdef0294ac7a531572e654d6e0eefe7d"
PANEL = ("sonnet", "openai", "gemma")
IDENT = {"sonnet": ("claude-sonnet-5-5", "claude"), "openai": ("gpt-6.2-sol", "codex"), "gemma": ("gemma3:27b", "ollama")}
CODEX_ESPERADO = "codex-cli 0.172.0"   # docs/prereg.md §6; solo aviso
BOGOTA = datetime.timezone(datetime.timedelta(hours=-5))
N_OFICIAL, N_PRUEBA_MAX = 18796, 200
MARCA = "PRUEBA_NO_ES_RESULTADO"
DIR_PRUEBA = "outputs/runs/prep_consensus"
PROHIBIDOS = ("outputs/api_raw", "outputs/sdi", "data/raw", "outputs/drafts", "outputs/prompts_local", "paper", "docs", "scripts", ".git", ".venv")
SALIDAS = ("consensus_3raters.parquet", "ratings_long.parquet", "agreement.csv", "Do_by_panel.csv", "run_manifest.json")

class Rechazo(Exception):
    """Argumentos o rutas no permitidos: no se escribe nada y se sale con 2."""

# ---------- copias literales de 03c_rate.py (KEYS, validate) y 03d_agreement.py (kappa_w, alpha_ordinal, spearman); la prueba 2 las compara
KEYS = {"level": int, "share_delegable": int, "minutes_human": int, "barrier_physical": bool, "barrier_accountability": bool,
        "barrier_trust": bool, "barrier_access": bool, "confidence": str}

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

def kappa_w(a, b, k=4):
    a, b = np.asarray(a, int), np.asarray(b, int); O = np.zeros((k, k))
    for x, y in zip(a, b): O[x, y] += 1
    W = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)]) / (k - 1) ** 2
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / (W * E).sum()) if (W * E).sum() > 0 else float("nan")

def alpha_ordinal(M, k=4):
    """M: unidades x calificadores con NaN para faltantes. Krippendorff (2011), métrica ordinal."""
    C = np.zeros((k, k))
    for row in M:
        v = row[~np.isnan(row)].astype(int); m = len(v)
        if m < 2: continue
        for i in range(m):
            for j in range(m):
                if i != j: C[v[i], v[j]] += 1 / (m - 1)
    n_c = C.sum(1); n = n_c.sum()
    D = np.zeros((k, k))
    for c in range(k):
        for e in range(k):
            lo, hi = min(c, e), max(c, e); D[c, e] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2
    Do = (C * D).sum(); De = (np.outer(n_c, n_c) * D).sum() / (n - 1)
    return float(1 - Do / De) if De > 0 else float("nan")

def spearman(x, y):
    x, y = pd.Series(x, dtype=float), pd.Series(y, dtype=float); ok = x.notna() & y.notna()
    return float(x[ok].rank().corr(y[ok].rank())) if ok.sum() > 2 else float("nan")

# ---------- versiones vectorizadas para el bootstrap: filas = extracciones, columnas = patrones de respuesta distintos
def patrones(M):
    """Patrones distintos de M (unidades x calificadores; NaN -> -1) y cuántas veces aparece cada uno."""
    return np.unique(np.where(np.isnan(M), -1, M).astype(int), axis=0, return_counts=True)

def kappa_vec(P, N, k=4):
    ok = (P >= 0).all(1); P, N = P[ok], np.atleast_2d(N)[:, ok]
    O = np.zeros((len(N), k * k))
    for p, (a, b) in enumerate(P): O[:, a * k + b] += N[:, p]
    O = O.reshape(-1, k, k); W = np.subtract.outer(np.arange(k), np.arange(k)) ** 2 / (k - 1) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        E = O.sum(2)[:, :, None] * O.sum(1)[:, None, :] / O.sum((1, 2))[:, None, None]
        num, den = (W * O).sum((1, 2)), (W * E).sum((1, 2))
        return np.where(den > 0, 1 - num / den, np.nan)

def alpha_vec(P, N, k=4):
    N = np.atleast_2d(N); Cp = np.zeros((len(P), k, k))
    for p, row in enumerate(P):
        v = row[row >= 0]; m = len(v)
        for i, j in itertools.permutations(range(m), 2): Cp[p, v[i], v[j]] += 1 / (m - 1)
    C = np.tensordot(N.astype(float), Cp, axes=(1, 0)); nc = C.sum(2); n = nc.sum(1); D = np.zeros_like(C)
    for c in range(k):
        for e in range(k):
            lo, hi = min(c, e), max(c, e); D[:, c, e] = (nc[:, lo:hi + 1].sum(1) - (nc[:, lo] + nc[:, hi]) / 2) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        Do = (C * D).sum((1, 2)); De = (nc[:, :, None] * nc[:, None, :] * D).sum((1, 2)) / (n - 1)
        return np.where(De > 0, 1 - Do / De, np.nan)

def ic(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return tuple(float(v) for v in np.percentile(x, [2.5, 97.5])) if len(x) else (float("nan"),) * 2

def boot_patrones(M, f, B, rng):
    P, n = patrones(M); return f(P, rng.multinomial(n.sum(), n / n.sum(), size=B))

# ---------- rutas
def ruta(p): return p if os.path.isabs(p) else os.path.join(ROOT, p)
def bajo(p, base):
    p, base = p.casefold(), base.casefold(); return p == base or p.startswith(base.rstrip("/") + "/")   # APFS no distingue mayúsculas

def comprobar_out_dir(out, modo_prueba):
    """Rechaza las carpetas protegidas (por ruta literal y resolviendo enlaces), lo que quede fuera del repositorio y, en prueba, lo que no esté en prep_consensus."""
    real_root = os.path.realpath(ROOT); lit, real = os.path.normpath(ruta(out)), os.path.realpath(ruta(out))
    if not bajo(real, real_root): raise Rechazo(f"--out-dir fuera del repositorio: {real}")
    for p in PROHIBIDOS:
        if bajo(lit, os.path.join(ROOT, p)) or bajo(real, os.path.join(real_root, p)): raise Rechazo(f"--out-dir dentro de una carpeta protegida ({p}): {out}")
    if modo_prueba and not bajo(real, os.path.join(real_root, DIR_PRUEBA)): raise Rechazo(f"--modo-prueba solo escribe bajo {DIR_PRUEBA}/")
    return real

def nombre(base, modo_prueba):
    a, b = os.path.splitext(base); return f"{a}_PRUEBA{b}" if modo_prueba else base

# ---------- lectura y validación
def sha(b): return hashlib.sha256(b).hexdigest()
def sha_archivo(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def leer_ids(f):
    v = [int(x) for x in open(f).read().split()]
    if not v or len(v) != len(set(v)): raise Rechazo(f"lista de tareas vacía o con duplicados: {f}")
    return v

def _completitud(r, vistos, ids, estricto, permitir_sobrantes, E):
    falt, sobr = sorted(set(ids) - set(vistos)), sorted(set(vistos) - set(ids))
    if falt and estricto: E.append(["faltantes", f"{r}: faltan {len(falt)} tareas, p. ej. {falt[:5]}"])
    if sobr and not permitir_sobrantes: E.append(["sobrantes", f"{r}: sobran {len(sobr)} tareas, p. ej. {sobr[:5]}"])
    return {"n_esperado": len(ids), "n_faltantes": len(falt), "faltantes_ej": falt[:20], "n_sobrantes": len(sobr), "sobrantes_ej": sobr[:20]}

def _tabla(filas, ids):
    c = ["task_id", "level", "share", "minutes", "valido", "ts", "prompt_sha256"]
    T = pd.DataFrame(filas, columns=c).set_index("task_id").reindex(ids)
    for k in ("level", "share", "minutes"): T[k] = pd.to_numeric(T[k]).astype(float)
    return T

def _json_pct(T, primer):
    n = int(T.valido.notna().sum()); v = int((T.valido == True).sum())   # noqa: E712 (columna con NaN)
    pct = 100 * v / n if n else None
    return {"n_leidas": n, "n_validas": v, "n_invalidas": n - v, "json_valido_final_pct": pct,
            "json_valido_primer_intento_pct": None if primer is None or not n else 100 * primer / n, "umbral_pct": 99.0, "cumple_final": None if pct is None else pct >= 99.0}

def leer_adi(f, ids, estricto, permitir_sobrantes, E):
    """Sonnet del ADI v2026.1 (.jsonl.gz). No trae ID exacto del modelo ni intento: se informa (P04-6)."""
    filas, vistos, dup, quiere = [], set(), [], set(ids)
    try: lineas = gzip.open(f, "rt").read().splitlines()
    except Exception as ex: E.append(["json_corrupto", f"sonnet: {f}: {ex}"]); lineas = []
    for k, l in enumerate(lineas):
        try: o = json.loads(l); t = int(o["task_id"])
        except Exception as ex: E.append(["json_corrupto", f"sonnet: línea {k + 1}: {ex}"]); continue
        if t in vistos: dup.append(t)
        vistos.add(t)
        if t not in quiere: continue
        if o.get("modelo") != "sonnet": E.append(["identidad", f"sonnet {t}: modelo={o.get('modelo')!r}"])
        if not (len(str(o.get("rubrica_sha"))) == 16 and RUB_SHA.startswith(str(o.get("rubrica_sha")))): E.append(["rubrica", f"sonnet {t}: {o.get('rubrica_sha')!r}"])
        p = validate(json.dumps(o))
        filas.append([t, p and int(p["level"]), p and float(p["share_delegable"]), p and float(p["minutes_human"]), p is not None, o.get("ts"), None])
    if dup: E.append(["duplicados", f"sonnet: {len(dup)} ids repetidos, p. ej. {dup[:5]}"]); filas = list({x[0]: x for x in filas}.values())
    T = _tabla(filas, ids)
    return T, {"fuente": f, "tipo": "adi_jsonl", "sha256": sha_archivo(f) if os.path.exists(f) else None, **_completitud("sonnet", vistos, ids, estricto, permitir_sobrantes, E),
               "n_duplicados": len(dup), **_json_pct(T, None), "modelo_declarado": "sonnet", "id_exacto_registrado": False}

def leer_carpeta(r, d, ids, estricto, permitir_sobrantes, E, etiqueta=None):
    """Carpeta de 03c_rate.py. Solo abre los archivos de `ids`; los demás se cuentan por nombre y no se leen."""
    et = etiqueta or r; modelo, via = IDENT[r]; filas, hs, primer, avisos = [], [], 0, {"raw_no_coincide": [], "tipos_no_enteros": []}
    vals = {k: {} for k in ("rater", "model", "via", "cli_version", "digest", "ollama_version", "ollama_url", "parent_model", "rubrica_sha256")}
    nombres = [x for x in os.listdir(d) if x.endswith(".json") and not x.startswith((".", "_"))] if os.path.isdir(d) else []
    raros = [x for x in nombres if not (x[:-5].isascii() and x[:-5].isdigit() and str(int(x[:-5])) == x[:-5])]
    if raros: E.append(["sobrantes", f"{et}: nombres de archivo no reconocidos {raros[:5]}"])
    vistos = {int(x[:-5]) for x in nombres if x not in raros}
    for t in (t for t in ids if t in vistos):
        b = open(f"{d}/{t}.json", "rb").read(); hs.append((t, sha(b)))
        try:
            o = json.loads(b); m = o.get("meta") or {}; crudo = o["parsed"]
            if int(o["task_id"]) != t: E.append(["identidad", f"{et} {t}: task_id interno {o['task_id']}"])
        except Exception as ex: E.append(["json_corrupto", f"{et} {t}: {type(ex).__name__}: {ex}"]); continue
        for k in vals:
            v = {"digest": m.get("digest"), "cli_version": m.get("cli_version"), "ollama_version": m.get("ollama_version"), "ollama_url": m.get("ollama_url"),
                 "parent_model": (m.get("details") or {}).get("parent_model")}.get(k) if k not in ("rater", "model", "via", "rubrica_sha256") else o.get(k)
            vals[k][str(v)] = vals[k].get(str(v), 0) + 1
        p = None if crudo is None else validate(json.dumps(crudo))
        if crudo is not None and p is None: E.append(["parsed_fuera_de_rango", f"{et} {t}: parsed no pasa validate()"])
        if "raw" in o and validate(o["raw"] or "") != p: avisos["raw_no_coincide"].append(t)
        if p and any(type(p[k]) is not int for k in ("level", "share_delegable", "minutes_human")): avisos["tipos_no_enteros"].append(t)
        primer += p is not None and o.get("intento") == 0
        filas.append([t, p and int(p["level"]), p and float(p["share_delegable"]), p and float(p["minutes_human"]), p is not None, o.get("ts"), o.get("prompt_sha256")])
    if hs:
        esp = {"rater": r, "model": modelo, "via": via, **({"digest": GEMMA_DIGEST} if r == "gemma" else {})}
        for k, v in esp.items():
            if set(vals[k]) != {v}: E.append(["identidad", f"{et}: {k} = {vals[k]}, se esperaba solo {v!r}"])
        k = "ollama_version" if r == "gemma" else "cli_version"
        if len(vals[k]) != 1 or "None" in vals[k]: E.append(["version", f"{et}: {k} debe ser única y estar registrada: {vals[k]}"])
        if set(vals["rubrica_sha256"]) != {RUB_SHA}: E.append(["rubrica", f"{et}: rubrica_sha256 = {vals['rubrica_sha256']}"])
    T = _tabla(filas, ids)
    inf = {"fuente": d, "tipo": "carpeta_03c", "sha256_manifiesto": sha("".join(f"{t} {h}\n" for t, h in sorted(hs)).encode()),
           **_completitud(et, vistos, ids, estricto, permitir_sobrantes, E), **_json_pct(T, primer), "identidad": vals,
           "avisos": {k: {"n": len(v), "ej": v[:10]} for k, v in avisos.items()}}
    return T, inf

def validar(a, ids):
    """Devuelve (calificaciones por calificador, retests, informe). informe['errores'] vacío = válido."""
    E, inf, estricto = [], {}, not (a.modo_prueba and a.faltantes != "detener"); R, X = {}, {}
    kw = dict(estricto=estricto, permitir_sobrantes=a.permitir_sobrantes, E=E)
    R["sonnet"], inf["sonnet"] = leer_carpeta("sonnet", ruta(a.sonnet), ids, **kw) if os.path.isdir(ruta(a.sonnet)) else leer_adi(ruta(a.sonnet), ids, **kw)
    R["openai"], inf["openai"] = leer_carpeta("openai", ruta(a.openai_dir), ids, **kw)
    R["gemma"], inf["gemma"] = leer_carpeta("gemma", ruta(a.gemma_dir), ids, **kw)
    if a.retest:
        rid = leer_ids(ruta(a.retest_ids))
        if set(rid) - set(ids): E.append(["retest", "--retest-ids contiene tareas que no están en --ids"])
        for r, d in a.retest: X[r], inf[f"{r}_retest"] = leer_carpeta(r, ruta(d), rid, etiqueta=f"{r}_retest", **kw)
    if a.faltantes == "detener":
        for k, v in inf.items():
            if v["n_invalidas"]: E.append(["invalidas", f"{k}: {v['n_invalidas']} calificaciones sin JSON válido (P04-3 pendiente; --faltantes detener)"])
    # mismo prompt por tarea entre todas las fuentes que lo registran (OpenAI, Gemma, Sonnet por CLI y retests)
    H = pd.DataFrame({**{k: T.prompt_sha256 for k, T in R.items()}, **{f"{k}_retest": T.prompt_sha256 for k, T in X.items()}})
    malos = H.index[H.nunique(axis=1) > 1].tolist()
    if malos: E.append(["prompt", f"prompt_sha256 distinto entre calificadores en {len(malos)} tareas, p. ej. {malos[:5]}"])
    for r in ("openai", "gemma"):
        sin = int((R[r].valido.notna() & R[r].prompt_sha256.isna()).sum())
        if sin: E.append(["prompt", f"{r}: {sin} tareas sin prompt_sha256"])
    return R, X, {"errores": E, "fuentes": inf, "n_prompt_comparados": int((H.notna().sum(axis=1) > 1).sum())}

def version_ollama(a, G, inf, calcular):
    """G2b-8: si la versión de Ollama cambió respecto del piloto, kappa entre versiones en las tareas del piloto. Con --solo-validar no calcula kappa."""
    d = ruta(a.gemma_piloto_dir)
    if not os.path.isdir(d): return {"estado": f"no evaluable: no existe la carpeta del piloto ({a.gemma_piloto_dir})"}
    try: pid = leer_ids(ruta(a.piloto_ids))
    except (Rechazo, OSError, ValueError) as ex: return {"estado": f"no evaluable: --piloto-ids ausente o ilegible ({type(ex).__name__}: {ex})"}
    comunes = [t for t in pid if t in G.index]
    if not comunes: return {"estado": "no evaluable: --ids no contiene tareas del piloto"}
    Ep = []; P, ip = leer_carpeta("gemma", d, pid, True, True, Ep)
    if Ep: return {"estado": "no evaluable: la carpeta del piloto no valida", "errores": Ep[:5]}
    vp, vn = list(ip["identidad"]["ollama_version"]), list(inf["identidad"]["ollama_version"])
    nd = ruta(a.gemma_dir); mismos = [t for t in comunes if os.path.exists(f"{nd}/{t}.json") and sha_archivo(f"{nd}/{t}.json") == sha_archivo(f"{d}/{t}.json")]
    o = {"version_piloto": vp, "version_corrida": vn, "n_tareas_piloto_en_corrida": len(comunes), "n_archivos_identicos_al_piloto": len(mismos), "cambio_de_version": vp != vn}
    if vp == vn: return {**o, "estado": "misma versión: no hace falta recalificar"}
    if not calcular: return {**o, "estado": "versiones distintas; kappa no calculado (--solo-validar)"}
    x, y = P.level.reindex(comunes), G.level.reindex(comunes); ok = x.notna() & y.notna()
    return {**o, "estado": "kappa entre versiones calculado", "n": int(ok.sum()), "kappa_w": kappa_w(x[ok], y[ok])}

def versiones(inf, g2b8):
    """Versión esperada frente a observada. Informativo: nunca añade errores. OpenAI: preregistro §6; Gemma: la del piloto (G2b-8)."""
    F = []
    for k, v in inf.items():
        r = k.removesuffix("_retest")
        if r == "sonnet": continue
        esp, campo = ([CODEX_ESPERADO], "cli_version") if r == "openai" else (g2b8.get("version_piloto"), "ollama_version")
        obs = list(v["identidad"][campo]); igual = None if not esp or not obs else set(obs) == set(esp)
        F.append({"fuente": k, "campo": campo, "esperada": esp, "observada": obs, "coincide": igual,
                  "aviso": "" if igual else "no evaluable: falta la versión esperada o la observada" if igual is None else "AVISO: la versión observada difiere de la esperada"})
    return F

def ts_bogota(s):
    """Fechas ISO -> datetime sin zona, en hora de Bogotá (UTC-5). Sin zona: ya son locales. Ausentes o ilegibles: NaT."""
    def f(x):
        try: t = pd.Timestamp(x) if isinstance(x, str) else pd.NaT
        except ValueError: return pd.NaT
        return t if t is pd.NaT or t.tzinfo is None else t.tz_convert(BOGOTA).tz_localize(None)
    return pd.Series([f(x) for x in s], index=s.index, dtype="datetime64[ns]")

def brecha_dias(base, T):
    """Brecha mínima en días entre base y retest, en las tareas válidas en ambos; NaN si falta alguna fecha."""
    ok = base.level.reindex(T.index).notna() & T.level.notna(); g = (ts_bogota(T.ts) - ts_bogota(base.ts.reindex(T.index)))[ok].dt.total_seconds() / 86400
    return float(g.min()) if len(g) and g.notna().all() else float("nan")

def pendientes(a, R, X, V):
    """Decisiones P04-1...P04-7 y el valor con el que corre esta ejecución. Solo informa; no elige ninguna."""
    P = ["PENDIENTE P04-1: " + (f"corrida con --regla-par {a.regla_par} --regla-par-continuas {a.regla_par_continuas}; requiere ratificación" if a.regla_par else
                               "sin regla para 2 calificadores; no se calculan paneles dejando uno fuera ni el Spearman de D_o"),
         "PENDIENTE P04-2: variante de D_o que sirve de criterio", f"PENDIENTE P04-3: calificación inválida; corrida con --faltantes {a.faltantes}",
         "PENDIENTE P04-4: no aplica a 04a; se fija en 04b con --columnas (minutos y share de la muestra de agentes)"]
    g = V["ollama_G2b8"]; k = g.get("kappa_w"); P.append(f"PENDIENTE P04-5: G2b-8: {g['estado']}; piloto {g.get('version_piloto')}, corrida {g.get('version_corrida')}" + ("" if k is None else f"; kappa_w = {k:.4f}, n = {g['n']}"))
    P.append("PENDIENTE P04-6: " + ("Sonnet del ADI sin ID exacto del modelo (modelo='sonnet'); falta ratificar que se acepta y se declara" if V["fuentes"]["sonnet"]["tipo"] == "adi_jsonl" else
                                    "no aplica en esta corrida: Sonnet viene de una carpeta de 03c con ID exacto"))
    for r in PANEL:
        if r not in X: P.append(f"PENDIENTE P04-7: sin test-retest de {r}"); continue
        b = brecha_dias(R[r], X[r]); P.append(f"PENDIENTE P04-7: test-retest de {r}: " + ("brecha sin evaluar (falta alguna fecha)" if np.isnan(b) else f"brecha mínima {b:.2f} días ({'cumple' if b >= 7 else 'NO cumple'} >= 7)"))
    return P

# ---------- consenso
REGLAS = {"mediana": np.nanmedian, "min": np.nanmin, "max": np.nanmax}

def panel(R, quienes, regla=None, regla_cont=None):
    """Consenso de `quienes`. 3 válidos: mediana (§6). 2 válidos: solo con reglas explícitas (P04-1). Menos, o sin regla: sin consenso (NaN)."""
    out = pd.DataFrame(index=R[quienes[0]].index); n = pd.concat([R[r].level for r in quienes], axis=1).notna().sum(axis=1).to_numpy()
    for col, src, rg in (("nivel", "level", regla), ("share", "share", regla_cont), ("minutos", "minutes", regla_cont)):
        M = np.column_stack([R[r][src].to_numpy(float) for r in quienes]); v = np.full(len(M), np.nan)
        if (n == 3).any(): v[n == 3] = np.median(M[n == 3], axis=1)
        if rg and (n == 2).any(): v[n == 2] = REGLAS[rg](M[n == 2], axis=1)
        out[col] = v
    out["n_calificadores"] = n
    return out

def paneles(a, R):
    disp = a.faltantes == "disponibles"
    P = {"panel3": panel(R, PANEL, *((a.regla_par, a.regla_par_continuas) if disp else (None, None)))}
    if a.regla_par:
        for x in PANEL: P[f"sin_{x}"] = panel(R, [r for r in PANEL if r != x], a.regla_par, a.regla_par_continuas)
    return P

# ---------- D_o
def d_tarea(C): return np.where(C.nivel.isna(), np.nan, (C.nivel >= 2) * C.share / 100)

class Ocupaciones:
    """D_o por ISCO-4 y por ISCO-2 (media ponderada de ISCO-4 con los pesos publicados del ADI: OES o GEIH; G1-10), con pesos de tarea `c` (bootstrap)."""
    def __init__(self, pares, pesos4, ids):
        p = pares[pares.task_id.isin(ids)]; pos = pd.Series(range(len(ids)), index=ids)
        self.isco = np.array(sorted(p.isco08.unique()), dtype=object); ix = {c: i for i, c in enumerate(self.isco)}
        self.o, self.t, self.w = p.isco08.map(ix).to_numpy(int), pos[p.task_id].to_numpy(int), p.peso.to_numpy(float)
        self.imput = np.isin(self.isco, p[p.imputado].isco08.unique()); self.total = pares.groupby("isco08").peso.sum().reindex(self.isco).to_numpy()
        self.isco2 = np.array([c[:2] for c in self.isco], dtype=object); self.g2 = sorted(set(self.isco2)); W4 = pesos4.set_index("isco08"); self.W2 = {}
        for k in ("w_oes_us", "w_geih_co"):
            A = np.zeros((len(self.g2), len(self.isco)))
            for i, g in enumerate(self.g2):
                s = self.isco2 == g; v = W4[k].reindex(self.isco[s]).fillna(0).to_numpy(float); A[i, s] = v if v.sum() > 1e-12 else 1.0   # respaldo de 02c: iguales
            self.W2[k] = A
    def do4(self, d, c=None):
        """(D_o por ISCO-4, peso cubierto). `c` = veces que sale cada tarea en la extracción."""
        ok = ~np.isnan(d[self.t]); w = self.w * ok * (1 if c is None else c[self.t]); m = len(self.isco)
        den = np.bincount(self.o, w, m); num = np.bincount(self.o, w * np.nan_to_num(d[self.t]), m)
        with np.errstate(divide="ignore", invalid="ignore"): return np.where(den > 0, num / den, np.nan), den / self.total
    def do2(self, v, k):
        ok = ~np.isnan(v); A = self.W2[k] * ok; s = A.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"): return np.where(s > 0, A @ np.nan_to_num(v) / s, np.nan)
    def variantes(self, v):
        return {"isco4_con_imputados": v, "isco4_sin_imputados": v[~self.imput], "isco2_w_oes_us": self.do2(v, "w_oes_us"), "isco2_w_geih_co": self.do2(v, "w_geih_co")}

def rho(x, y):
    """Spearman; sin avisos cuando un vector es constante (devuelve NaN)."""
    with np.errstate(divide="ignore", invalid="ignore"): return spearman(x, y)

def tabla_do(O, P):
    v = {k: O.do4(d_tarea(C)) for k, C in P.items()}; F = []
    for k, (d, cub) in v.items():
        F.append(pd.DataFrame({"nivel_isco": "isco4", "isco08": O.isco, "pesos_isco2": "", "panel": k, "D_o": d, "peso_cubierto": cub, "imputado": O.imput}))
        for w in O.W2: F.append(pd.DataFrame({"nivel_isco": "isco2", "isco08": O.g2, "pesos_isco2": w, "panel": k, "D_o": O.do2(d, w), "peso_cubierto": np.nan, "imputado": False}))
    return pd.concat(F, ignore_index=True)

# ---------- acuerdo
def acuerdo(a, R, X, P, O):
    rng, filas, pares = np.random.default_rng(a.semilla), [], list(itertools.combinations(PANEL, 2)); L = pd.DataFrame({r: R[r].level for r in PANEL}).astype(float)
    def fila(est, pan, v, lohi, n, umbral=None, objetivo=None, dictaminar=True, **extra):
        c = lambda u: None if u is None or not dictaminar or a.modo_prueba or np.isnan(v) else bool(v >= u)   # en prueba no se dictamina ningún criterio
        filas.append({"estadistico": est, "panel": pan, "valor": v, "ic_lo": lohi[0], "ic_hi": lohi[1], "n": n, "umbral": umbral, "cumple": c(umbral),
                      "objetivo": objetivo, "cumple_objetivo": c(objetivo), "brecha_min_dias": None, "brecha_ok_7d": None, "nota": "", **extra})
    for x, y in pares:
        M = L[[x, y]].dropna().to_numpy()
        if len(M): fila("kappa_w_cuadratico", f"{x}-{y}", kappa_w(M[:, 0], M[:, 1]), ic(boot_patrones(M, kappa_vec, a.B, rng)), len(M))
    for q in [PANEL] + pares:
        M = L[list(q)].to_numpy(); M = M[(~np.isnan(M)).sum(1) >= 2]
        if len(M): fila("alfa_krippendorff_ordinal", "-".join(q), alpha_ordinal(M), ic(boot_patrones(M, alpha_vec, a.B, rng)), len(M), *((.67, .80) if len(q) == 3 else ()))
    for r, T in X.items():
        Z = pd.DataFrame({"b": R[r].level.reindex(T.index), "r": T.level}).dropna(); M = Z[["b", "r"]].to_numpy(float)
        if not len(M): continue
        gm = brecha_dias(R[r], T)
        fila("kappa_w_test_retest", r, kappa_w(M[:, 0], M[:, 1]), ic(boot_patrones(M, kappa_vec, a.B, rng)), len(M), .80, dictaminar=gm >= 7,
             brecha_min_dias=gm, brecha_ok_7d=bool(gm >= 7), nota="" if gm >= 7 else "brecha < 7 días o sin fecha: no vale como test-retest (P04-7)")
    if a.regla_par:
        D = {k: d_tarea(C) for k, C in P.items()}; loo = [f"sin_{x}" for x in PANEL]; comp = list(itertools.combinations(loo, 2)) + [(k, "panel3") for k in loo]
        V = {k: O.variantes(O.do4(d)[0]) for k, d in D.items()}; nt = len(L); S = {(c, v): [] for c in comp for v in V["panel3"]}
        for _ in range(a.B):
            c = np.bincount(rng.integers(0, nt, nt), minlength=nt); Vb = {k: O.variantes(O.do4(d, c)[0]) for k, d in D.items()}
            for (k1, k2), v in S: S[((k1, k2), v)].append(rho(Vb[k1][v], Vb[k2][v]))
        for (k1, k2), v in S:
            x, y = V[k1][v], V[k2][v]; fila(f"spearman_Do_{v}", f"{k1}~{k2}", rho(x, y), ic(S[((k1, k2), v)]), int((~np.isnan(x) & ~np.isnan(y)).sum()), .90,
                                            nota="P04-2 pendiente: Fable fija qué variante es el criterio del preregistro")
    return pd.DataFrame(filas)

# ---------- escritura
def limpio(o):
    if isinstance(o, dict): return {str(k): limpio(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [limpio(v) for v in o]
    if isinstance(o, np.generic): o = o.item()
    return None if isinstance(o, float) and not np.isfinite(o) else o

def escribir(path, obj):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp_"); os.close(fd)
    if isinstance(obj, pd.DataFrame): obj.to_parquet(tmp, index=False) if path.endswith(".parquet") else obj.to_csv(tmp, index=False)
    else:
        with open(tmp, "w") as fh: json.dump(limpio(obj), fh, indent=1, ensure_ascii=False)
    os.chmod(tmp, 0o644); os.replace(tmp, path)

def commit():
    p = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True); return p.stdout.strip() or None

def argumentos(argv):
    p = argparse.ArgumentParser(description="Consenso de 3 calificadores", allow_abbrev=False); A = p.add_argument
    A("--out-dir", required=True); A("--ids", default="outputs/runs/all_18796_task_ids.txt")
    A("--sonnet", default="data/raw/adi/release_v2026.1/ratings_sonnet.jsonl.gz", help=".jsonl.gz del ADI o carpeta de 03c")
    A("--openai-dir", default="outputs/api_raw/ratings/openai"); A("--gemma-dir", default="outputs/api_raw/ratings/gemma_ollama04022")
    A("--retest", action="append", default=[], metavar="CALIFICADOR=DIR"); A("--retest-ids", default="outputs/runs/retest_1880_task_ids.txt")
    A("--gemma-piloto-dir", default="outputs/api_raw/ratings/gemma"); A("--piloto-ids", default="outputs/pilot/pilot50_task_ids.txt")
    A("--pares", default="data/processed/adi_pairs_isco_task.parquet"); A("--pesos-isco4", default="data/processed/isco4_weights.parquet")
    A("--etiqueta", default=""); A("--modo-prueba", action="store_true"); A("--solo-validar", action="store_true")
    A("--permitir-sobrantes", action="store_true", help="solo con --modo-prueba: ignora (sin leerlas) las tareas que no están en --ids")
    A("--regla-par", choices=list(REGLAS), help="P04-1, nivel; sin valor por defecto"); A("--regla-par-continuas", choices=list(REGLAS), help="P04-1, share y minutos; sin valor por defecto")
    A("--faltantes", choices=["detener", "sin_consenso", "disponibles"], default="detener", help="P04-3; detener es una guarda, no una decisión")
    A("--B", type=int, default=1000); A("--semilla", type=int, default=20261214)
    a = p.parse_args(argv); a.retest = [tuple(x.split("=", 1)) for x in a.retest]
    if any(len(x) != 2 or x[0] not in PANEL or not x[1] for x in a.retest) or len({x[0] for x in a.retest}) != len(a.retest): p.error("--retest debe ser sonnet|openai|gemma=DIR, una vez por calificador")
    if bool(a.regla_par) != bool(a.regla_par_continuas): p.error("--regla-par y --regla-par-continuas van juntas (P04-1)")
    if a.faltantes == "disponibles" and not a.regla_par: p.error("--faltantes disponibles exige --regla-par y --regla-par-continuas (P04-1)")
    if a.permitir_sobrantes and not a.modo_prueba: p.error("--permitir-sobrantes solo vale con --modo-prueba")
    if a.B < 1: p.error("--B debe ser >= 1")
    return a

def main(argv=None):
    a = argumentos(argv)
    try:
        out = comprobar_out_dir(a.out_dir, a.modo_prueba); ids = leer_ids(ruta(a.ids)); rutas = [nombre(s, a.modo_prueba) for s in SALIDAS]
        if a.modo_prueba and len(ids) > N_PRUEBA_MAX: raise Rechazo(f"--modo-prueba admite <= {N_PRUEBA_MAX} tareas; hay {len(ids)}")
        if a.modo_prueba and os.path.basename(os.path.realpath(ruta(a.gemma_dir))).casefold() == "gemma_ollama04022": raise Rechazo("--modo-prueba no puede usar la corrida de Gemma en curso")
        if not a.modo_prueba and len(ids) != N_OFICIAL: raise Rechazo(f"la corrida oficial exige {N_OFICIAL} tareas; hay {len(ids)} (¿falta --modo-prueba?)")
        ya = [s for s in rutas if os.path.exists(f"{out}/{s}")]
        if ya: raise Rechazo(f"--out-dir ya contiene {ya}: no se sobrescribe; use otra carpeta")
    except (Rechazo, OSError, ValueError) as ex:
        print(f"RECHAZADO: {ex}", file=sys.stderr); return 2
    marca = {MARCA: True} if a.modo_prueba else {}; R, X, V = validar(a, ids)
    if sha_archivo(ruta("data/raw/adi/rubrica_v1.md")) != RUB_SHA: V["errores"].append(["rubrica", "data/raw/adi/rubrica_v1.md no coincide con el hash congelado"])
    pares, pesos4 = pd.read_parquet(ruta(a.pares)), pd.read_parquet(ruta(a.pesos_isco4)); fuera = sorted(set(pares.task_id) - set(ids))
    if fuera and not a.modo_prueba: V["errores"].append(["pares", f"{len(fuera)} tareas de --pares no están en --ids"])
    valido = not V["errores"]
    V["ollama_G2b8"] = version_ollama(a, R["gemma"], V["fuentes"]["gemma"], calcular=valido and not a.solo_validar)
    V["version_esperada_vs_observada"] = versiones(V["fuentes"], V["ollama_G2b8"]); pend = pendientes(a, R, X, V)
    cuenta = {}
    for c, _ in V["errores"]: cuenta[c] = cuenta.get(c, 0) + 1
    rep = {**marca, "etiqueta": a.etiqueta, "valido": valido, "n_errores_por_tipo": cuenta, "n_tareas": len(ids), "pendientes": pend,
           "errores": V["errores"][:200], **{k: v for k, v in V.items() if k != "errores"}}
    os.makedirs(out, exist_ok=True); escribir(f"{out}/{nombre('validation_report.json', a.modo_prueba)}", rep)
    if not valido: print(f"VALIDACIÓN FALLIDA: {cuenta}; no se escribe consenso ni estadísticos", file=sys.stderr); return 2
    if a.solo_validar: print("validación correcta (--solo-validar: sin consenso ni estadísticos)"); return 0

    P = paneles(a, R); C = P["panel3"].copy()
    if C.nivel.notna().all() and (C.n_calificadores == 3).all(): C["nivel"] = C.nivel.astype(int)
    for r in PANEL: C[f"nivel_{r}"] = R[r].level.astype("Int64")
    for k, Q in P.items():
        if k != "panel3": C = C.join(Q[["nivel", "share", "minutos"]].add_suffix(f"_{k}"))
    largo = pd.concat([R[r][["level", "share", "minutes"]].assign(rater=r).reset_index() for r in PANEL], ignore_index=True)
    largo["level"] = largo.level.astype("Int64"); O = Ocupaciones(pares, pesos4, ids)
    T = {"consensus_3raters.parquet": C.reset_index(), "ratings_long.parquet": largo[["task_id", "rater", "level", "share", "minutes"]],
         "agreement.csv": acuerdo(a, R, X, P, O), "Do_by_panel.csv": tabla_do(O, P)}
    hs = {}
    for k, v in T.items():
        f = nombre(k, a.modo_prueba); escribir(f"{out}/{f}", v.assign(**marca)); hs[f] = sha_archivo(f"{out}/{f}")
    man = {**marca, "script": "scripts/04a_consensus.py", "sha256_script": sha_archivo(os.path.abspath(__file__)), "etiqueta": a.etiqueta, "modo_prueba": a.modo_prueba, "argumentos": vars(a),
           "n_tareas": len(ids), "n_con_3": int((C.n_calificadores == 3).sum()), "n_sin_consenso": int(C.nivel.isna().sum()),
           "entradas_sha256": {**{k: sha_archivo(ruta(getattr(a, k))) for k in ("ids", "pares", "pesos_isco4")}, "rubrica": RUB_SHA,
                               **{k: v.get("sha256") or v.get("sha256_manifiesto") for k, v in V["fuentes"].items()}},
           "salidas_sha256": hs, "pendientes": pend, "commit": commit(), "semilla": a.semilla, "B": a.B, "fecha": datetime.datetime.now().isoformat(timespec="seconds"),
           "versiones": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}}
    escribir(f"{out}/{nombre('run_manifest.json', a.modo_prueba)}", man)
    print(f"{MARCA + ': ' if a.modo_prueba else ''}escrito en {out}: {', '.join(hs)}"); return 0

if __name__ == "__main__":
    sys.exit(main())
