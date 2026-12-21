"""Nivel B, EXPLORATORIO (prereg §3 H2b, H2c, H4; G2-9, G2-10): sin corrección por contrastes múltiples ni lenguaje confirmatorio.
Solo interfaz de celdas agregadas (level_b_cells.parquet); no procesa microdatos. Celda: pais, trimestre, isco2, formal, sexo, edad, empleo, ingreso_h (US$ de T*)
y, para la incertidumbre del diseño muestral, columnas empleo_rep_* (pesos réplica agregados por celda)."""
import numpy as np, pandas as pd
import cost_model as CM, wd_estimands as WE, wd_inputs as WI
CLAVE = ["pais", "trimestre", "isco2", "formal", "sexo", "edad"]
COLS = {"pais", "trimestre", "isco2", "formal", "sexo", "edad", "empleo", "ingreso_h"}
ROTULO = "exploratorio"

def validar_celdas(C, occ):
    E = [f"faltan columnas {sorted(COLS - set(C.columns))}"] if COLS - set(C.columns) else []
    if not E and C.duplicated(["pais", "trimestre", "isco2", "formal", "sexo", "edad"]).any(): E.append("celdas repetidas")
    if not E and not ((C.empleo >= 0).all() and (C.ingreso_h > 0).all()): E.append("empleo negativo o ingreso no positivo o faltante")
    if not E and not set(C.isco2) <= set(occ): E.append("ocupación sin exposición")
    if sum(c.startswith("empleo_rep_") for c in C) < 2: E.append("sin réplicas (empleo_rep_*): el IC del diseño muestral no se puede calcular; use los pesos réplica de la encuesta o replicas_de_grupos (estratos/UPM u hogar)")
    return E

def replicas_de_grupos(M, n_replicas, semilla):
    """Celdas con pesos réplica cuando la encuesta no los publica (prereg §6: estratos/UPM; si no se publican, agrupado por hogar).
    M: una fila por persona u hogar ya agregado, con CLAVE, empleo (peso), ingreso_h, estrato y grupo (UPM u hogar; estrato constante si no se publica).
    Bootstrap reescalado de grupos dentro del estrato: n_h - 1 extracciones con reemplazo por n_h / (n_h - 1). Devuelve (celdas, factor = 1 / n_replicas).
    El ingreso de la celda es la media ponderada y no varía entre réplicas, igual que con los pesos réplica de la encuesta."""
    U = M[["estrato", "grupo"]].drop_duplicates(); n = U.groupby("estrato").size()
    if (n < 2).any(): raise WI.Rechazo(f"estratos con un solo grupo: {list(n.index[n < 2])[:5]}")
    u = pd.MultiIndex.from_frame(U); g = u.get_indexer(pd.MultiIndex.from_frame(M[["estrato", "grupo"]])); e = M.empleo.to_numpy(float); rng = np.random.default_rng(semilla)
    G = M.groupby(CLAVE, sort=True); c = G.ngroup().to_numpy(); k = G.ngroups; C = G.size().index.to_frame(index=False); t = np.bincount(c, e, k); C["empleo"] = t; C["ingreso_h"] = np.bincount(c, e * M.ingreso_h.to_numpy(float), k) / np.where(t > 0, t, np.nan); idx = [np.flatnonzero(U.estrato.to_numpy() == h) for h in n.index]; X = {}
    for r in range(n_replicas):
        f = np.zeros(len(U))
        for j in idx: m = len(j); f[j] = rng.multinomial(m - 1, np.full(m, 1 / m)) * m / (m - 1)
        X[f"empleo_rep_{r}"] = np.bincount(c, e * f[g], k)
    return pd.concat([C, pd.DataFrame(X)], axis=1), 1 / n_replicas

def _tabla(C, A, occ, k, s, peso):
    """Por formalidad y ocupación: peso p, exposición d y viabilidad v (media de las celdas ponderada por empleo)."""
    j = pd.Index(occ).get_indexer(C.isco2); a = A[j, :WE.NK]; v = (a * CM.viable(k, C.ingreso_h.to_numpy(float)[:, None], WI.NIVEL_CLASE, s)).sum(1); e = C[peso].to_numpy(float)
    T = pd.DataFrame({"formal": C.formal.to_numpy(bool), "isco2": C.isco2.to_numpy(), "e": e, "ev": e * v, "ed": e * A[j].sum(1)}).groupby(["formal", "isco2"]).sum()
    return {f: T.loc[f] if f in T.index.get_level_values(0) else T.iloc[:0] for f in (True, False)}

def descomponer(F, I, metodo):
    """V^F - V^I = composición ocupacional + componente salarial dentro de la ocupación (suma exacta).
    metodo: 'promedio' de ambos órdenes; 'formales' / 'informales' = pesos de empleo con los que se evalúa el componente salarial.
    Si un grupo no tiene empleo en una ocupación, su v no se observa: se usa la del otro grupo (componente salarial 0 ahí)."""
    o = F.index.union(I.index); F, I = F.reindex(o).fillna(0), I.reindex(o).fillna(0); pF, pI = F.e / F.e.sum(), I.e / I.e.sum(); vF, vI = F.ev / F.e.where(F.e > 0), I.ev / I.e.where(I.e > 0); vF, vI = vF.fillna(vI), vI.fillna(vF)
    a = {"formales": (((pF - pI) * vI).sum(), (pF * (vF - vI)).sum()), "informales": (((pF - pI) * vF).sum(), (pI * (vF - vI)).sum())}
    c, w = a[metodo] if metodo != "promedio" else np.mean(list(a.values()), 0)
    return {"V_F": float((pF * vF).sum()), "V_I": float((pI * vI).sum()), "composicion": float(c), "salarial": float(w)}

def estimar(C, A, occ, k, dec, s=None, peso="empleo"):
    """H2b y H2c en un país."""
    R = {}
    for fac in (1, .5, .1):
        T = _tabla(C, A, occ, np.asarray(k) * fac, s, peso); r = {f: T[f].ev.sum() / T[f].ed.sum() for f in (True, False)}; R[fac] = r
        if fac == 1: D = descomponer(T[True], T[False], dec["pa17"])
    h2c = lambda f: (R[f][False] - R[1][False]) - (R[f][True] - R[1][True])
    return {"R_F": R[1][True], "R_I": R[1][False], "H2b": R[1][False] - R[1][True], **D, "V_F-V_I": D["V_F"] - D["V_I"], "H2c_0.5p": h2c(.5), "H2c_0.1p": h2c(.1)}

def con_ic(C, A, occ, k, dec, factor_replicas, s=None):
    """IC 95 % con pesos réplica: var = factor·Σ_r (θ_r - θ)². `factor_replicas` depende del método de la encuesta (BRR 1/R, Fay, jackknife...) y no tiene valor por defecto."""
    p = estimar(C, A, occ, k, dec, s); rep = [c for c in C if c.startswith("empleo_rep_")]; F = []
    if not rep: raise WI.Rechazo("Nivel B sin réplicas: no se publica una estimación sin IC")
    X = pd.DataFrame([estimar(C, A, occ, k, dec, s, c) for c in rep])
    for h, v in p.items():
        se = float(np.sqrt(factor_replicas * ((X[h] - v) ** 2).sum())) ; F.append({"estimando": h, "estimacion": v, "ee": se, "ic_lo": v - 1.96 * se, "ic_hi": v + 1.96 * se, "n_replicas": len(rep), "rotulo": ROTULO})
    return pd.DataFrame(F)

def corte_alterno(pn4): return "mediana_empleo" if pn4 == "mediana_simple" else "mediana_simple"      # PN-4: panel de robustez con el otro corte

def figura_h4(C, A, occ, dec):
    """Datos de la figura del apéndice: empleo por trimestre, 15-29 frente a 35-54, formal e informal, en ocupaciones de D alta y baja. Sin coeficientes ni fecha de corte."""
    d = pd.Series(A.sum(1), index=occ); e = C.groupby("isco2").empleo.sum(); x = d.reindex(e.index)
    if dec["pn4"] == "mediana_simple": corte = float(x.median())
    else: q = x.sort_values(); corte = float(q[(e[q.index].cumsum() / e.sum() >= .5)].iloc[0])
    Z = C[C.edad.isin(["15-29", "35-54"])].assign(delegabilidad=np.where(C[C.edad.isin(["15-29", "35-54"])].isco2.map(d) > corte, "alta", "baja"))
    return Z.groupby(["pais", "trimestre", "edad", "formal", "delegabilidad"], as_index=False).empleo.sum().assign(corte=dec["pn4"], rotulo="descriptivo, sin contraste")
