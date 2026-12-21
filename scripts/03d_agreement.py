"""Fase 03, tarea 5. Acuerdo del piloto de recalificación (<= 50 tareas) con el ADI v2026.1 y entre calificadores.
Uso: .venv/bin/python -I scripts/03d_agreement.py [archivo_task_ids]
Entradas: outputs/api_raw/ratings/<calificador>/*.json (03c_rate.py); ADI ratings_sonnet/ratings_haiku y adi_tarea (consenso).
Salidas: outputs/pilot/rating_pilot_agreement.csv, outputs/pilot/rating_pilot_summary.json.
Métricas (D11, N2): JSON válido; kappa ponderado cuadrático (nivel 0-3) frente a Sonnet del ADI y frente al consenso del ADI;
correlación de Spearman de share y de log minutos; alfa de Krippendorff ordinal entre calificadores; segundos y tokens medianos por llamada.
Es un piloto de n <= 50: los intervalos son anchos y NO sustituye los criterios de G2 sobre la muestra completa.
"""
import glob, gzip, json, os, sys
import numpy as np, pandas as pd
IDS = sys.argv[1] if len(sys.argv) > 1 else "outputs/pilot/pilot50_task_ids.txt"
ids = [int(x) for x in open(IDS).read().split()]
RATERS = ["sonnet", "openai", "gemma", "qwen"]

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

adi = pd.read_csv("data/raw/adi/release_v2026.1/adi_tarea.csv").set_index("task_id").loc[ids]
def adi_model(m):
    d = {}
    with gzip.open(f"data/raw/adi/release_v2026.1/ratings_{m}.jsonl.gz", "rt") as f:
        for l in f:
            o = json.loads(l)
            if o["task_id"] in set(ids): d[o["task_id"]] = o
    return pd.DataFrame.from_dict(d, orient="index")
AS = adi_model("sonnet")
rows, L = [], {"adi_consenso": adi.nivel, "adi_sonnet": AS.level.reindex(ids)}
for r in RATERS:
    recs = [json.load(open(f)) for f in glob.glob(f"outputs/api_raw/ratings/{r}/*.json")]
    recs = [x for x in recs if x["task_id"] in ids]
    if not recs: continue
    P = pd.DataFrame([{"task_id": x["task_id"], **(x["parsed"] or {}), "valid": x["parsed"] is not None, "intento": x["intento"], "seconds": x["info"].get("seconds"),
                       "tok_in": (x["info"].get("usage") or {}).get("input_tokens") or (x["info"].get("usage") or {}).get("prompt_eval_count"),
                       "tok_out": (x["info"].get("usage") or {}).get("output_tokens") or (x["info"].get("usage") or {}).get("eval_count"), "model": x["model"]} for x in recs]).set_index("task_id")
    v = P[P.valid]; L[r] = v.level.reindex(ids)
    both_s = v.index.intersection(AS.index); both_c = v.index
    rows.append({"calificador": r, "modelo": P.model.iloc[0], "n": len(P), "json_valido_pct": round(100 * P.valid.mean(), 1), "reintentos": int((P.intento > 0).sum()),
                 "kappa_w_vs_adi_sonnet": round(kappa_w(v.level.loc[both_s], AS.level.loc[both_s]), 3), "kappa_w_vs_adi_consenso": round(kappa_w(v.level, adi.nivel.loc[both_c].astype(int)), 3),
                 "acuerdo_exacto_vs_adi_sonnet": round(float((v.level.loc[both_s] == AS.level.loc[both_s]).mean()), 3),
                 "sesgo_nivel_vs_adi_sonnet": round(float((v.level.loc[both_s] - AS.level.loc[both_s]).mean()), 3),
                 "spearman_share_vs_adi_sonnet": round(spearman(v.share_delegable.loc[both_s], AS.share_delegable.loc[both_s]), 3),
                 "spearman_logmin_vs_adi_sonnet": round(spearman(np.log1p(v.minutes_human.loc[both_s].astype(float)), np.log1p(AS.minutes_human.loc[both_s].astype(float))), 3),
                 "segundos_mediana": round(float(P.seconds.median()), 1), "tokens_in_mediana": float(P.tok_in.median()), "tokens_out_mediana": float(P.tok_out.median())})
A = pd.DataFrame(rows); A.to_csv("outputs/pilot/rating_pilot_agreement.csv", index=False)
LV = pd.DataFrame(L)
pan = [r for r in RATERS if r in LV]
S = {"n_tareas": len(ids), "alpha_ordinal_panel_nuevo": round(alpha_ordinal(LV[pan].to_numpy(float)), 3),
     "alpha_ordinal_panel_nuevo_mas_adi_sonnet": round(alpha_ordinal(LV[pan + ["adi_sonnet"]].to_numpy(float)), 3),
     "alpha_ordinal_dejando_uno_fuera": {r: round(alpha_ordinal(LV[[x for x in pan if x != r]].to_numpy(float)), 3) for r in pan},
     "kappa_w_sonnet_cli_vs_adi_sonnet_N2": A.set_index("calificador").kappa_w_vs_adi_sonnet.get("sonnet"),
     "criterio_N2_cumplido_(>=0.80)": bool(A.set_index("calificador").kappa_w_vs_adi_sonnet.get("sonnet", 0) >= 0.80),
     "distribucion_niveles": {c: LV[c].value_counts().sort_index().to_dict() for c in LV}}
S = json.loads(json.dumps(S, default=lambda o: int(o) if isinstance(o, (np.integer,)) else float(o)))
json.dump(S, open("outputs/pilot/rating_pilot_summary.json", "w"), indent=1, ensure_ascii=False)
print(A.to_string()); print(json.dumps(S, ensure_ascii=False))
