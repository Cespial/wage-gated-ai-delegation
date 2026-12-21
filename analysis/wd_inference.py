"""Contrastes (prereg §6) y criterios de interpretación (§7). Sin archivos ni datos: recibe estimaciones y extracciones."""
import numpy as np, pandas as pd
from wd_estimands import NULO, DIREC, BAJOS
import wd_inputs as WI
FAMILIA = tuple(NULO)

def ic95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; return tuple(np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)

def p_bilateral(x, nulo):
    """p = 2·min(p-, p+) truncado en 1, con p± = (1 + #{extracciones <= / >= nulo})/(B + 1)."""
    x = np.asarray(x, float)
    if np.isnan(x).any(): raise WI.Rechazo(f"extracciones sin valor: {int(np.isnan(x).sum())} de {len(x)}; el preregistro no define el p en ese caso")
    return float(min(1, 2 * min(1 + (x <= nulo).sum(), 1 + (x >= nulo).sum()) / (len(x) + 1)))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p, kind="stable"); m = len(p); a = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o])); out = np.empty(m); out[o] = a; return out

def romano_wolf(est, X, nulo, metodo):
    """máx-|t| descendente sobre las extracciones X (B x m), recentradas en la estimación. Devuelve (p crudos del mismo estadístico, p ajustados)."""
    est, X, nulo = np.asarray(est, float), np.asarray(X, float), np.asarray(nulo, float); se = X.std(0, ddof=1) if metodo == "estudentizado" else np.ones(X.shape[1])
    with np.errstate(divide="ignore", invalid="ignore"): t = np.where(est == nulo, 0, np.abs(est - nulo) / se); T = np.where(X == est, 0, np.abs(X - est) / se)
    B = len(X); o = np.argsort(-t, kind="stable"); adj = np.empty(len(t)); prev = 0.0
    for i, j in enumerate(o): prev = max(prev, (1 + (T[:, o[i:]].max(1) >= t[j]).sum()) / (B + 1)); adj[j] = prev
    return (1 + (T >= t).sum(0)) / (B + 1), adj

def veredicto(h, lo, hi, est_w0, est_w2, ic_m=None):
    """Tres salidas (§7) + regla de signo W0/W2 + atribución de H1a (G2b-1). Devuelve (veredicto, nota)."""
    z, d = NULO[h], DIREC[h]
    if np.isnan(lo) or np.isnan(hi): return "indeterminada", "IC no definido"
    favor, contra = (hi < z, lo > z) if d < 0 else (lo > z, hi < z)
    if contra: return "refutada", ""
    if not favor: return "indeterminada", ""
    if not (np.sign(est_w0 - z) == np.sign(est_w2 - z) == d): return "no apoyada", "el signo no se mantiene con W0 y con W2"
    if h == "H1a" and not (ic_m is not None and ic_m[1] < .5): return "apoyada", "límite de capacidad de los agentes, no puerta salarial: el IC de M no queda bajo 0,5"
    return "apoyada", ""

def familia(est, X, est_w2, X_w2, dec):
    """tests_family.csv. est: dict de estimaciones W0; X: DataFrame de extracciones W0; *_w2: lo mismo con W2. Las columnas W2 son descriptivas."""
    H = list(FAMILIA); e, D, z = np.array([est[h] for h in H]), X[H].to_numpy(float), np.array([NULO[h] for h in H])
    nan = {h: int(n) for h, n in zip(H, np.isnan(D).sum(0)) if n}
    if nan: raise WI.Rechazo(f"extracciones sin valor (de {len(D)}) en {nan}: el preregistro no define el p en ese caso; no se escribe ningún resultado")
    p = np.array([p_bilateral(D[:, j], z[j]) for j in range(len(H))]); ph = holm(p); rc, ra = romano_wolf(e, D, z, dec["pa11"]); ic_m = ic95(X["M[bajo+medio_bajo]"]); F = []
    for j, h in enumerate(H):
        lo, hi = ic95(D[:, j]); lo2, hi2 = ic95(X_w2[h]); v, nota = veredicto(h, lo, hi, est[h], est_w2[h], ic_m)
        F.append({"hipotesis": h, "rotulo": {"H2a": "replicación", "H3a": "replicación"}.get(h, ""), "estimacion": e[j], "ic_lo": lo, "ic_hi": hi, "nulo": z[j], "p": p[j], "p_holm": ph[j], "p_rw_crudo": rc[j], "p_rw": ra[j],
                  "veredicto": v, "nota": nota, "lenguaje_confirmatorio": bool(v in ("apoyada", "refutada") and ph[j] < .05),   # §7: exige además Holm
                  "signo_W0": int(np.sign(est[h] - z[j])), "signo_W2": int(np.sign(est_w2[h] - z[j])), "estimacion_W2": est_w2[h], "ic_lo_W2": lo2, "ic_hi_W2": hi2})
    return pd.DataFrame(F)

def regla_nula(est, X, dec):
    """'La puerta no muerde' si M >= 0,9 en todos los grupos (PA-7: con qué y en cuáles)."""
    G = WI.GRUPOS if dec["pa7_grupos"] == "cuatro" else ("bajo+medio_bajo", "medio_alto+alto"); F = []
    for g in G:
        m = est[f"M[{g}]"]; lo, hi = ic95(X[f"M[{g}]"]); c = m if dec["pa7_criterio"] == "puntual" else lo
        F.append({"grupo": g, "M": m, "ic_lo": lo, "ic_hi": hi, "criterio": dec["pa7_criterio"], "cumple": bool(c >= .9), "frac_extracciones_M_indefinida": float(X[f"M[{g}]"].isna().mean())})
    T = pd.DataFrame(F); T["la_puerta_no_muerde"] = bool(T.cumple.all()); return T
