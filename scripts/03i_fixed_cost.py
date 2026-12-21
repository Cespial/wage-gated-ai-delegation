"""Fase 03. Costo fijo del andamiaje de agentes (G2-8): tokens de una TAREA VACÍA por configuración, con el mismo comando, herramientas y aislamiento que 03e (claude_stream).
Uso: .venv/bin/python -I scripts/03i_fixed_cost.py --crudo DIR --salida JSON [--reps 3] [--ejecutar]
  Sin --ejecutar solo imprime el plan y el número de llamadas: no llama a nada ni escribe.
Tarea vacía (PROPUESTA de Opus; el preregistro no fija texto, repeticiones ni resumen: PENDIENTE de visto bueno): directorio vacío, PROMPT_VACIO, un turno y ninguna herramienta.
Resumen: por configuración, la repetición de costo de lista mediano (reps impar), con sus cinco conteos de tokens tal como salieron; así la mezcla de lectura y escritura de caché es
  la de una corrida real y no un promedio de mezclas. Es una cota inferior del costo fijo de una ejecución de varios turnos, que vuelve a leer el andamiaje en cada turno.
Salida (formato de 04e --costo-fijo): {config: {input, cache_read, cache_write_corta, cache_write_larga, output}}; metadatos en <salida>_informe.json.
Llamadas: configuraciones x reps (6 con el valor por defecto), dentro del tope de Claude Code de D19 (registro de 03c). Reanudable por archivo en --crudo. Se detiene al primer error de infraestructura.
Salida 0 = listo (o plan impreso); 2 = rechazo; 4 = incompleto, repita el mismo comando."""
import sys; sys.dont_write_bytecode = True
import argparse, datetime, importlib.util, json, os, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
def _cargar(n, f):
    s = importlib.util.spec_from_file_location(n, f"{ROOT}/scripts/{f}"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
E, E4 = _cargar("e03", "03e_agent_smoke.py"), _cargar("e04", "04e_agent_runs_table.py")
R, CONFIGS, TOK, Rechazo = E.R, E4.WI.CONFIGS, E4.TOK, E.Rechazo
PROMPT_VACIO = "There is no work to do. Do not use any tool. Reply with one line: DONE."

def medir(config, k, crudo):
    """Una repetición. Solo escribe si la llamada terminó sin error de infraestructura."""
    f = f"{crudo}/{config}/rep{k}.json"
    if os.path.exists(f): return json.load(open(f))
    with tempfile.TemporaryDirectory(prefix="np_vacia_") as ws: info = E.claude_stream(config, PROMPT_VACIO, ws, E.HERRAMIENTAS)
    if not E.infra_ok(info) or info.get("timeout"): raise E.InfraError(f"{config} rep {k}: {str(info and info.get('result'))[:200]}")
    rec = {"config": config, "rep": k, "prompt": PROMPT_VACIO, "herramientas": E.HERRAMIENTAS, "ts": datetime.datetime.now().isoformat(timespec="seconds"), "info": info}
    E.dump(f, rec); return rec

def tokens(rec):
    """Los cinco conteos de 04e. Rechaza una repetición que no fue vacía (herramientas, varios turnos) o que usó otro modelo."""
    i, c = rec["info"], rec["config"]; u = E4.usos(i)
    if rec["prompt"] != PROMPT_VACIO or rec["herramientas"] != E.HERRAMIENTAS: raise Rechazo(f"{c} rep {rec['rep']}: medida con otro prompt u otras herramientas")
    if i.get("tools_used") or i.get("num_turns") != 1: raise Rechazo(f"{c} rep {rec['rep']}: no fue una tarea vacía (turnos {i.get('num_turns')}, herramientas {i.get('tools_used')})")
    if set(u) != {c}: raise Rechazo(f"{c} rep {rec['rep']}: modelos usados {sorted(u)}; 04e valora el costo fijo solo con el precio de {c}")
    if i.get("total_cost_usd_lista") is None: raise Rechazo(f"{c} rep {rec['rep']}: sin costo de lista")
    return {k: int(u[c][k]) for k in TOK}

def resumir(recs):
    """{config: tokens} de la repetición de costo mediano."""
    return {c: tokens(sorted(v, key=lambda r: (r["info"]["total_cost_usd_lista"] if tokens(r) else 0, r["rep"]))[len(v) // 2]) for c, v in recs.items()}

def comprobar(crudo, salida, reps):
    inf = os.path.splitext(salida)[0] + "_informe.json"
    if reps < 1 or reps % 2 == 0: raise Rechazo("--reps debe ser impar")
    if not E.bajo(crudo, "outputs/api_raw") or os.path.realpath(crudo) == os.path.realpath("outputs/api_raw") or E.bajo(crudo, R.LEDGER_DIR): raise Rechazo(f"--crudo debe ser una subcarpeta propia de outputs/api_raw: {crudo}")
    if os.path.isdir(crudo) and set(os.listdir(crudo)) - set(CONFIGS): raise Rechazo(f"{crudo} tiene salidas de otra corrida")
    if not salida.endswith(".json") or not E.bajo(salida, ".") or any(E.bajo(salida, v) for v in E.VETO_CSV): raise Rechazo(f"--salida no permitida: {salida}")
    if os.path.lexists(salida) or os.path.lexists(inf): raise Rechazo(f"ya existe, no se sobrescribe: {salida}")
    return inf

def main(argv=None):
    p = argparse.ArgumentParser(description="Costo fijo del andamiaje (G2-8)", allow_abbrev=False); p.add_argument("--crudo", required=True); p.add_argument("--salida", required=True); p.add_argument("--reps", type=int, default=3); p.add_argument("--ejecutar", action="store_true"); a = p.parse_args(argv)
    try:
        inf = comprobar(a.crudo, a.salida, a.reps); falta = sum(not os.path.exists(f"{a.crudo}/{c}/rep{k}.json") for c in CONFIGS for k in range(1, a.reps + 1))
        print(f"Plan: {len(CONFIGS)} configuraciones x {a.reps} repeticiones; faltan {falta} llamadas de Claude Code (hasta {len(R.ACCOUNTS)} intentos en la que falle, y ahí se detiene)", flush=True)
        if not a.ejecutar: print("Sin --ejecutar: no se llama a ningún modelo"); return 0
        recs = {c: [medir(c, k, a.crudo) for k in range(1, a.reps + 1)] for c in CONFIGS}; F = resumir(recs)
    except Rechazo as ex: print(f"RECHAZADO: {ex}", file=sys.stderr); return 2
    except E4.WI.Rechazo as ex: print(f"RECHAZADO: {ex}", file=sys.stderr); return 2
    except (E.InfraError, R.CapReached) as ex: print(f"INCOMPLETO: {ex}; repita el mismo comando para reanudar", file=sys.stderr); return 4
    E.dump(os.path.abspath(inf), {"que": "costo fijo del andamiaje, tarea vacía (G2-8)", "prompt": PROMPT_VACIO, "herramientas": E.HERRAMIENTAS, "reps": a.reps, "resumen": "repetición de costo de lista mediano", "script_sha256": E.sha(os.path.abspath(__file__)),
                 "script_03e_sha256": E.sha(f"{ROOT}/scripts/03e_agent_smoke.py"), "repeticiones": {c: [{"rep": r["rep"], "ts": r["ts"], "costo_lista_usd": r["info"]["total_cost_usd_lista"], **tokens(r)} for r in v] for c, v in recs.items()}})
    E.dump(os.path.abspath(a.salida), F); print(json.dumps(F)); return 0

if __name__ == "__main__": sys.exit(main())
