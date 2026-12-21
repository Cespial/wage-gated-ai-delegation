"""Prueba de concurrencia del calificador OpenAI (Codex CLI) antes de la recalificación completa (D19: bajar de ~61 h a <= 30 h).
NO es parte de la corrida oficial: las calificaciones van a outputs/api_raw/ratings/openai_concurrency/jobs<N>/ y no entran al consenso.
Uso: .venv/bin/python -I scripts/03h_concurrency_test.py [run|summary]
Muestra: 30 tareas del ADI al azar (semilla 20261215) que NO están en el piloto de 50 (outputs/pilot/pilot50_task_ids.txt), en 3 bloques de 10
asignados al azar a jobs = 1, 2, 3 (cada bloque con tareas distintas, para no reutilizar la caché del proveedor ni repetir trabajo).
Salidas: outputs/pilot/concurrency_ids_jobs<N>.txt, outputs/pilot/concurrency_test.json (resumen y proyección de horas).
"""
import glob, json, os, subprocess, sys
import numpy as np, pandas as pd
SEED, N_PER, JOBS, OUT = 20261215, 10, (1, 2, 3), "outputs/api_raw/ratings/openai_concurrency"
N_CALLS = 20676   # recalificación completa OpenAI: 18.796 + 1.880 de retest (D15, scale_estimate.json)

def make_ids():
    t = pd.read_csv("data/raw/adi/release_v2026.1/adi_tarea.csv", usecols=["task_id"]).task_id
    pilot = set(int(x) for x in open("outputs/pilot/pilot50_task_ids.txt").read().split())
    pool = np.array(sorted(set(t) - pilot)); pick = np.random.default_rng(SEED).choice(pool, N_PER * len(JOBS), replace=False)
    for k, j in enumerate(JOBS):
        open(f"outputs/pilot/concurrency_ids_jobs{j}.txt", "w").write("\n".join(map(str, pick[k * N_PER:(k + 1) * N_PER])) + "\n")
    assert not (set(pick) & pilot)

def run():
    make_ids()
    for j in JOBS:
        subprocess.run([sys.executable, "-I", "scripts/03c_rate.py", "openai", f"outputs/pilot/concurrency_ids_jobs{j}.txt", "--jobs", str(j), "--out", f"{OUT}/jobs{j}"], check=True)

def summary():
    S = {"semilla": SEED, "tareas_por_bloque": N_PER, "llamadas_recalificacion_completa": N_CALLS, "por_jobs": {}}
    for j in JOBS:
        d = f"{OUT}/jobs{j}"
        runs = [json.loads(l) for l in open(f"{d}/_runs.jsonl")] if os.path.exists(f"{d}/_runs.jsonl") else []
        recs = [json.load(open(f)) for f in glob.glob(f"{d}/[0-9]*.json")]
        lim = sum(1 for _ in open(f"{d}/_limits.jsonl")) if os.path.exists(f"{d}/_limits.jsonl") else 0
        if not runs: continue
        r = runs[-1]; call = np.array([x["info"].get("seconds", np.nan) for x in recs], float)
        thr = r["s_por_tarea_pared"]   # segundos de pared por tarea con j procesos = 1 / rendimiento
        S["por_jobs"][j] = {"tareas": r["hechas"], "json_valido": sum(x["parsed"] is not None for x in recs), "reintentos": r["reintentos"],
                            "eventos_limite": r["con_limite"] + lim, "pared_s": r["pared_s"], "s_pared_por_tarea": thr,
                            "s_llamada_mediana": round(float(np.nanmedian(call)), 1), "s_llamada_p90": round(float(np.nanpercentile(call, 90)), 1),
                            "horas_proyectadas_20676": round(N_CALLS * thr / 3600, 1),
                            "tokens_entrada_mediana": float(np.median([x["info"].get("usage", {}).get("input_tokens", np.nan) for x in recs]))}
    json.dump(S, open("outputs/pilot/concurrency_test.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(S, indent=1, ensure_ascii=False))

def claims():
    """Registra en outputs/claims.jsonl las cifras de concurrency_test.json (idempotente: reemplaza el prefijo fase03.concurrencia.)."""
    import datetime, hashlib
    f = "outputs/pilot/concurrency_test.json"; S = json.load(open(f)); h = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    new = [{"id": f"fase03.concurrencia.jobs{j}.{k}", "valor": v[k], "script": "scripts/03h_concurrency_test.py", "commit": commit, "datos": f, "sha256_datos": h,
            "fecha": datetime.date.today().isoformat()} for j, v in S["por_jobs"].items() for k in ("s_pared_por_tarea", "s_llamada_mediana", "eventos_limite", "json_valido", "horas_proyectadas_20676")]
    old = [l for l in open("outputs/claims.jsonl") if not json.loads(l)["id"].startswith("fase03.concurrencia.")]
    open("outputs/claims.jsonl", "w").write("".join(old) + "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in new)); print(len(new), "claims")

if __name__ == "__main__":
    {"run": run, "summary": summary, "claims": claims}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
    if (sys.argv[1] if len(sys.argv) > 1 else "run") == "run": summary()
