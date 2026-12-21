"""Fase 03. Consolida los 6 lotes oficiales de agentes (03e --oficial, decisión del 19 dic 2026, 10:09 AM) en una carpeta nueva, lista para 04e --raiz. No llama a modelos ni calcula nada.
Uso, desde la raíz del repositorio: .venv/bin/python -I scripts/03j_consolidar_lotes.py [--dry-run | --ejecutar] [--destino DIR] [--aceptar-una-hinst]
  Sin --ejecutar (o con --dry-run) solo lee, comprueba e imprime el resumen: no escribe nada.
Comprueba: (1) cada carpeta tiene exactamente las 50 tareas de su lote (orden de 03e: u, task_id), 0 repetidas entre lotes y las 300 de la muestra cubiertas; (2) cada lote está completo: las piezas que
  lee 04e (instancia, h_inst, ejecución y juez de las 2 configuraciones) y la carpeta ws_* de las ejecuciones, más completo = true en loteNN_infra.json; (3) los 6 _corrida.json tienen la misma identidad
  (muestra, prompts, modelos, herramientas) y cada carpeta solo lanzó su lote; (4) registros D19: una línea por intento, como cuenta 03c.ledger_tick, sumados el principal (lote 1; incluye las llamadas
  previas y el costo fijo) y los de los lotes 2 a 6, dentro de los topes CAPS de 03c (Claude Code 3.600, Codex 24.600).
--aceptar-una-hinst: admite una instancia con una sola estimación de h_inst (prereg §5: se usa la otra y se cuenta). Sin ella, se rechaza.
--ejecutar: además toma un bloqueo compartido sobre _en_curso.lock de cada carpeta (rechaza si un lote sigue corriendo), COPIA las carpetas de tareas a <destino>.parcial, verifica el SHA-256 de cada
  archivo, escribe _consolidacion.json y renombra a <destino>. Nunca borra, mueve ni sobrescribe: si el destino o el .parcial existen, se detiene.
04e solo necesita esta carpeta, la muestra, los precios y el costo fijo; los loteNN.csv son un resumen de control y no se consolidan.
Salida 0 = correcto; 2 = rechazado, con la lista de motivos."""
import sys; sys.dont_write_bytecode = True
import argparse, datetime, fcntl, hashlib, importlib.util, json, os, shutil
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
def _cargar(n, f):
    v, sys.argv = sys.argv, ["x"]   # 03e lee sys.argv al importarse
    try: s = importlib.util.spec_from_file_location(n, f"{ROOT}/scripts/{f}"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
    finally: sys.argv = v
E = _cargar("e03", "03e_agent_smoke.py"); R, Rechazo = E.R, E.Rechazo
MUESTRA, CRUDO, RUNS = "outputs/consensus/agentes/agent_sample_newconsensus.csv", "outputs/api_raw", "outputs/runs/agentes_oficial"
DESTINO, N_LOTES, VIAS = f"{CRUDO}/agentes_oficial_consolidado", E.N_300 // E.TAM_LOTE, ("claude", "codex")
IDENTIDAD = ("muestra_sha256", "prompts_sha256", "modelos", "generadores", "juez", "hinst", "herramientas")
def carpeta(n): return f"{CRUDO}/agentes_oficial" + (f"_lote{n:02d}" if n > 1 else "")
def registro(n): return f"{RUNS}/ledger_lote{n:02d}" if n > 1 else f"{CRUDO}/ledger"
def tareas_de(d): return {x for x in os.listdir(d) if not x.startswith("_")}

def leer(f, err):
    """JSON de f, o None con el motivo anotado."""
    try:
        with open(f) as fh: return json.load(fh)
    except FileNotFoundError: err.append(f"falta {f}")
    except ValueError as ex: err.append(f"ilegible {f}: {ex}")

def revisar_tarea(d, t, una_hinst):
    """(errores, piezas de Claude Code hechas, instancias excluidas, instancias con una sola h_inst) de la tarea t."""
    err, claude, exc, una = [], 0, 0, 0
    for g in E.GENERADORES:
        q = f"{d}/{t}/{g}"; I = leer(f"{q}/instance.json", err)
        if I is None: continue
        if str(I.get("task_id")) != t or I.get("model") != g: err.append(f"{q}/instance.json es de otra tarea o generador")
        claude += g.startswith("claude")
        if I.get("excluida"): exc += 1; continue
        if not I.get("instance"): err.append(f"{q}/instance.json sin instancia y sin excluir"); continue
        e2 = []; h = [bool((leer(f"{q}/hinst_{w}.json", e2) or {}).get("minutes")) for w in ("openai", "gemma")]; una += sum(h) == 1
        if not any(h) or not all(h) and not una_hinst: err += e2 or [f"{q}: h_inst sin minutos"]
        for m in E.MODELOS:
            r, j = leer(f"{q}/run_{m}_r1.json", err), leer(f"{q}/judge_{m}_r1.json", err); claude += r is not None
            if r is not None and (str(r.get("task_id")), r.get("instancia"), r.get("model")) != (t, g, m): err.append(f"{q}/run_{m}_r1.json es de otra ejecución")
            if j is not None and (str(j.get("task_id")), j.get("instancia"), j.get("agent_model")) != (t, g, m): err.append(f"{q}/judge_{m}_r1.json es de otra ejecución")
            if r is not None and not os.path.isdir(f"{q}/ws_{m}_r1"): err.append(f"falta {q}/ws_{m}_r1")
            if r and j and not j.get("verdict") and not (r.get("timeout") or not r.get("deliverable_written")): err.append(f"{q}/judge_{m}_r1.json sin veredicto")
    return err, claude, exc, una

def contar(base):
    """Llamadas por lote y vía: una línea = un intento (03c.ledger_tick)."""
    err, n = [], {}
    for i in range(1, N_LOTES + 1):
        for v in VIAS:
            f = f"{base}/{registro(i)}/{v}.jsonl"
            if os.path.exists(f):
                with open(f) as fh: n[i, v] = sum(1 for _ in fh)
            else: n[i, v] = 0; err.append(f"falta el registro {registro(i)}/{v}.jsonl")
    tot = {v: sum(n[i, v] for i in range(1, N_LOTES + 1)) for v in VIAS}
    return err + [f"D19: {v} suma {tot[v]} llamadas, más que el tope de {R.CAPS[v]}" for v in VIAS if tot[v] > R.CAPS[v]], n, tot

def comprobar(base, una_hinst=False):
    """(errores, informe). Solo lee."""
    S = E.leer_muestra(f"{base}/{MUESTRA}", True); sha_m = E.sha(f"{base}/{MUESTRA}"); err, lotes, dueno, ids = [], [], {}, {}; e3, n, tot = contar(base); err += e3
    for i in range(1, N_LOTES + 1):
        d, esp = f"{base}/{carpeta(i)}", {str(t) for t in E.lote(S, i).task_id}
        if not os.path.isdir(d): err.append(f"lote {i}: falta la carpeta {carpeta(i)}"); continue
        hay = tareas_de(d); [dueno.setdefault(t, []).append(i) for t in hay]
        if hay != esp: err.append(f"lote {i}: {len(hay)} tareas; faltan {len(esp - hay)} {sorted(esp - hay)[:5]}, sobran {len(hay - esp)} {sorted(hay - esp)[:5]}")
        x = [revisar_tarea(d, t, una_hinst) for t in sorted(hay & esp)]; mal = [m for y in x for m in y[0]]; piezas = sum(y[1] for y in x)
        if mal: err.append(f"lote {i}: incompleto, {len(mal)} piezas con problema; p. ej. " + "; ".join(mal[:3]).replace(f"{base}/", ""))
        if n[i, "claude"] < piezas: err.append(f"lote {i}: el registro anota {n[i, 'claude']} llamadas de Claude Code y hay {piezas} piezas: no es su registro")
        f = f"{base}/{RUNS}/lote{i:02d}_infra.json"; I = leer(f, e4 := []); err += [f"lote {i}: {m.replace(f'{base}/', '')}" for m in e4]
        if I is not None:
            if (I.get("lote"), I.get("out"), I.get("muestra_sha256")) != (i, carpeta(i), sha_m): err.append(f"lote {i}: lote{i:02d}_infra.json es de otra corrida")
            p = I.get("pendientes_infra") or []; solo_h = una_hinst and not I.get("corte") and p and all(str(z.get("paso", "")).startswith("h_inst") for z in p)
            if I.get("completo") is not True and not solo_h: err.append(f"lote {i}: 03e no lo dio por completo (corte: {I.get('corte')}; {len(p)} pendientes)")
        C = leer(f"{d}/_corrida.json", e5 := []); err += [f"lote {i}: {m.replace(f'{base}/', '')}" for m in e5]; L = (C or {}).get("lanzamientos") or []
        if C is not None:
            ids[i] = {k: C.get(k) for k in IDENTIDAD}
            if C.get("muestra_sha256") != sha_m: err.append(f"lote {i}: corrió con otra muestra")
            if {z.get("lote") for z in L} != {i}: err.append(f"lote {i}: la carpeta registra lanzamientos de los lotes {sorted({str(z.get('lote')) for z in L})}")
        lotes.append({"lote": i, "carpeta": carpeta(i), "registro": registro(i), "tareas": len(hay), "piezas_claude": piezas, "instancias_excluidas": sum(y[2] for y in x), "instancias_con_una_sola_hinst": sum(y[3] for y in x),
                      "llamadas": {v: n[i, v] for v in VIAS}, "versiones": [z.get("versiones") for k, z in enumerate(L) if k == 0 or z.get("versiones") != L[k - 1].get("versiones")], "scripts_03e_sha256": sorted({str(z.get("script_sha256")) for z in L})})
    rep = {t: v for t, v in dueno.items() if len(v) > 1}; todas = {str(t) for t in S.task_id}
    if rep: err.append(f"{len(rep)} tareas repetidas entre lotes: {dict(sorted(rep.items())[:5])}")
    if set(dueno) != todas: err.append(f"cobertura: faltan {len(todas - set(dueno))} de las {len(todas)} tareas y sobran {len(set(dueno) - todas)}")
    dif = sorted({k for a in ids.values() for k in IDENTIDAD if a[k] != ids[min(ids)][k]})
    if dif: err.append(f"los lotes no son de la misma corrida; difieren {dif}")
    ver = [v for l in lotes for v in l["versiones"]]; avisos = ["cambiaron las versiones de los CLI entre lotes o lanzamientos (ver lotes[].versiones)"] if any(v != ver[0] for v in ver) else []
    if len({s for l in lotes for s in l["scripts_03e_sha256"]}) > 1: avisos.append("los lotes corrieron con versiones distintas de 03e (ver lotes[].scripts_03e_sha256)")
    return err, {"muestra": MUESTRA, "muestra_sha256": sha_m, "tareas": len(dueno), "tareas_repetidas": len(rep), "llamadas_totales": tot, "topes_D19": {v: R.CAPS[v] for v in VIAS}, "identidad": ids.get(1), "lotes": lotes, "avisos": avisos}

def comprobar_destino(base, destino):
    d = os.path.realpath(os.path.join(base, destino)); crudo = os.path.realpath(f"{base}/{CRUDO}")
    if os.path.dirname(d) != crudo or os.path.basename(d) in ("ledger", "ratings"): raise Rechazo(f"--destino debe ser una subcarpeta directa y propia de {CRUDO}: {destino}")
    for x in (d, f"{d}.parcial"):
        if os.path.lexists(x): raise Rechazo(f"ya existe, no se sobrescribe: {os.path.relpath(x, os.path.realpath(base))}")
    return d

def bloquear(base):
    """Bloqueo compartido sobre cada carpeta: falla si 03e la tiene en uso e impide que se reanude mientras se copia."""
    L = []
    try:
        for i in range(1, N_LOTES + 1):
            L.append(open(f"{base}/{carpeta(i)}/_en_curso.lock")); fcntl.flock(L[-1], fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError as ex:
        [f.close() for f in L]; raise Rechazo(f"lote {i}: " + ("falta _en_curso.lock" if isinstance(ex, FileNotFoundError) else "sigue corriendo"))
    return L

def huellas(d):
    """{ruta relativa: sha256} de todos los archivos; un enlace simbólico se registra por su destino."""
    o = {}
    for b, ds, fs in os.walk(d):
        for x in [*fs, *(y for y in ds if os.path.islink(f"{b}/{y}"))]:
            p = f"{b}/{x}"; o[os.path.relpath(p, d)] = "enlace:" + os.readlink(p) if os.path.islink(p) else E.sha(p)
    return o

def consolidar(base, destino, inf):
    par = f"{destino}.parcial"; os.mkdir(par); M = {}
    for l in inf["lotes"]:
        for t in sorted(tareas_de(f"{base}/{l['carpeta']}")):
            o = f"{base}/{l['carpeta']}/{t}"; h = huellas(o); shutil.copytree(o, f"{par}/{t}", symlinks=True)   # falla si la tarea ya está en el destino
            if huellas(f"{par}/{t}") != h: raise Rechazo(f"la copia de la tarea {t} no coincide con el original; queda {os.path.basename(par)} sin terminar")
            M |= {f"{t}/{k}": v for k, v in h.items()}
    man = hashlib.sha256("".join(f"{v}  {k}\n" for k, v in sorted(M.items())).encode()).hexdigest()
    E.dump(f"{par}/_consolidacion.json", inf | {"ts": datetime.datetime.now().isoformat(timespec="seconds"), "script_sha256": E.sha(os.path.abspath(__file__)), "n_archivos": len(M), "sha256_manifiesto": man, "archivos_sha256": dict(sorted(M.items()))})
    if os.path.lexists(destino): raise Rechazo(f"el destino apareció durante la copia; queda {os.path.basename(par)}")
    os.rename(par, destino); return len(M), man

def main(argv=None, base=ROOT):
    p = argparse.ArgumentParser(description="Consolida los 6 lotes oficiales de agentes", allow_abbrev=False); g = p.add_mutually_exclusive_group(); g.add_argument("--dry-run", action="store_true", help="solo comprobar (por defecto)"); g.add_argument("--ejecutar", action="store_true")
    p.add_argument("--destino", default=DESTINO); p.add_argument("--aceptar-una-hinst", action="store_true"); a = p.parse_args(argv); L = []
    try:
        d = comprobar_destino(base, a.destino)
        if a.ejecutar: L = bloquear(base)
        err, inf = comprobar(base, a.aceptar_una_hinst); print(json.dumps(inf, ensure_ascii=False, indent=1))
        if err: raise Rechazo(f"{len(err)} motivos\n - " + "\n - ".join(err))
        if not a.ejecutar: print(f"CORRECTO (dry-run): no se escribió nada. Con --ejecutar se copiaría a {a.destino}"); return 0
        n, man = consolidar(base, d, inf | {"aceptar_una_hinst": a.aceptar_una_hinst})
    except (Rechazo, OSError, shutil.Error) as ex: print(f"RECHAZADO: {ex}", file=sys.stderr); return 2
    finally: [f.close() for f in L]
    print(f"CONSOLIDADO en {a.destino}: {n} archivos, manifiesto {man}"); return 0

if __name__ == "__main__": sys.exit(main())
