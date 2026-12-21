"""Fase 03, tarea 4. Proyección a escala desde el piloto de recalificación y la prueba de humo de agentes, en uso de suscripción
(llamadas y horas) y, para los agentes, valoración a precio de lista (dato del estudio, D15; no es gasto).
Uso: .venv/bin/python -I scripts/03f_scale_estimate.py
Entradas: outputs/pilot/rating_pilot_agreement.csv, outputs/pilot/agent_smoke_runs.csv, outputs/api_raw/agents/*/run_*.json, data/processed/price_table.csv
Salida: outputs/pilot/scale_estimate.json
Volúmenes (D11, D15-O1): recalificación completa = 18.796 tareas por calificador nuevo + 1.880 de retest; submuestra alternativa = 3.000 + 300 retest;
agentes O1 = 300 tareas x 2 modelos x 2 repeticiones = 1.200 (+ generador 300 + juez 1.200).
"""
import glob, json
import numpy as np, pandas as pd
A = pd.read_csv("outputs/pilot/rating_pilot_agreement.csv").set_index("calificador")
P = pd.read_csv("data/processed/price_table.csv"); P = P[P.modalidad == "standard"]
price = lambda mid, tramo=None: P[(P.api_id == mid) & ((P.tramo == tramo) if tramo else True)].iloc[0]
VOL = {"completa": {"sonnet": 1880, "otros": 18796 + 1880}, "submuestra_3000": {"sonnet": 300, "otros": 3000 + 300}}
out = {"recalificacion": {}, "agentes": {}}
for esc, v in VOL.items():
    for r in A.index:
        n = v["sonnet"] if r == "sonnet" else v["otros"]; s = float(A.loc[r, "segundos_mediana"])
        out["recalificacion"].setdefault(esc, {})[r] = {"llamadas": n, "segundos_mediana_piloto": s, "horas_secuenciales": round(n * s / 3600, 1),
                                                       "via": {"sonnet": "Claude Code", "openai": "Codex CLI", "gemma": "Ollama local", "qwen": "Ollama local"}[r]}
runs = []
for f in glob.glob("outputs/api_raw/agents/[0-9]*/run_*.json"):
    d = json.load(open(f)); i = d.get("info") or {}
    for m, u in (i.get("modelUsage") or {}).items():
        tramo = ("prompt<=100k" if "haiku-5-5" in m else None)
        pr = price(m, tramo)
        c = (u["inputTokens"] * pr.entrada + u["cacheReadInputTokens"] * pr.cache_lectura + u.get("cacheCreationEphemeral5mInputTokens", 0) * pr.cache_escritura_corta
             + u.get("cacheCreationEphemeral1hInputTokens", 0) * pr.cache_escritura_larga + u["outputTokens"] * pr.salida) / 1e6
        runs.append({"task_id": d["task_id"], "modelo": m, "costo_lista_usd": c, "costo_cli_usd": u.get("costUSD"), "segundos": i.get("seconds"), "turnos": i.get("num_turns"),
                     "tokens_totales": u["inputTokens"] + u["cacheReadInputTokens"] + u["cacheCreationInputTokens"] + u["outputTokens"]})
R = pd.DataFrame(runs)
S = pd.read_csv("outputs/pilot/agent_smoke_runs.csv") if glob.glob("outputs/pilot/agent_smoke_runs.csv") else pd.DataFrame()
for m, g in R.groupby("modelo"):
    ex = S[S.modelo == m].exito_v0.mean() if len(S) else np.nan
    out["agentes"][m] = {"ejecuciones_prueba": len(g), "costo_lista_mediana_usd": round(g.costo_lista_usd.median(), 4), "costo_lista_media_usd": round(g.costo_lista_usd.mean(), 4),
                         "costo_cli_coincide": bool(np.allclose(g.costo_lista_usd, g.costo_cli_usd, rtol=0.02)), "segundos_mediana": round(g.segundos.median(), 1),
                         "tokens_mediana": int(g.tokens_totales.median()), "exito_v0_tasa_prueba": None if pd.isna(ex) else round(float(ex), 2),
                         "O1_ejecuciones": 600, "O1_horas_secuenciales": round(600 * g.segundos.median() / 3600, 1),
                         "O1_valor_lista_usd_(dato,_no_gasto)": round(600 * g.costo_lista_usd.mean(), 2)}
json.dump(out, open("outputs/pilot/scale_estimate.json", "w"), indent=1, ensure_ascii=False); print(json.dumps(out, indent=1, ensure_ascii=False))
